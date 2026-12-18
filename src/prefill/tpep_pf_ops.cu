// Fast-compiling CUDA translation unit for 4x V100 NVLink TP+EP S4 prefill.
// Stage 2 optimizations:
// - Coalesced SMEM-staged Q8S (16B-aligned Split-Q8_0) Volta TC GEMM for HC down/up
// - TP-4 GDN WY 32-row chunked TC recurrence (<4, 12, 2560>)
// - TP-4 QSA Tensor-Core G=6 attention (48 KB SMEM)
// - 3-way bucketed EP-filtered MoE routing plan (NB=1/2/4 small-M tiles) + float4 silu_mul / prep_x
// - Zero-incast parallel-load NVLink P2P AllReduce (Direct-Pull & 1-peer/CTA Full-Mesh RS+AG)
#include "prefill/tpep_pf_ops.h"
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif
#include "prefill/tpep_cublas.cuh"
#if defined(CX_ARCH_PACK_AMPERE)
#include "arch/ampere/arch_pf_ops_hook.cuh"
#include "arch/ampere/pf_attn_gdn_sm86.h"
#include "arch/ampere/pf_fitq_imma_ampere.cuh"
#include "arch/ampere/pf_imma_sm86.h"
#endif

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <vector>

#include "core/error.h"

namespace vx::gpu {
using namespace vx::kern;

namespace {

static std::atomic<const int32_t*> g_tpep_ntiles_by_dev[64]{};
static std::atomic<const int32_t*> g_tpep_t64_ntiles_by_dev[64]{};
static std::atomic<bool> g_tpep_active_by_dev[64]{};
static std::atomic<int> g_tpep_shared_dev_count[64]{};
static std::atomic<int> g_tpep_dev_cc_major[64]{};
static std::atomic<int> g_tpep_dev_cc_full[64]{};

static int pf_tpep_dev_cc(int dev) {
  if (dev < 0 || dev >= 64) return 0;
  const int cached = g_tpep_dev_cc_full[dev].load(std::memory_order_relaxed);
  if (cached > 0) return cached;
  int maj = 0, minr = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  const int cc = maj * 10 + minr;
  g_tpep_dev_cc_major[dev].store(maj, std::memory_order_relaxed);
  g_tpep_dev_cc_full[dev].store(cc, std::memory_order_relaxed);
  return cc;
}

static int pf_tpep_dev_cc_major(int dev) {
  if (dev < 0 || dev >= 64) return 0;
  const int cached = g_tpep_dev_cc_major[dev].load(std::memory_order_relaxed);
  if (cached > 0) return cached;
  return pf_tpep_dev_cc(dev) / 10;
}
struct TpSplitScratch {
  std::mutex mu;
  PfTile* tiles32 = nullptr;
  int32_t* ntiles32 = nullptr;
  int cap = 0;
};
static TpSplitScratch g_tpep_split_dev[64]{};
static TpCublasApi g_cublas_api{};
static std::mutex g_cublas_api_mu;
static TpCublasDev g_cublas_dev[64]{};

static bool pf_tpep_cublas_api_ok() {
  static const bool ok = [] {
    std::lock_guard alk(g_cublas_api_mu);
    return g_cublas_api.load();
  }();
  return ok;
}

static bool pf_tpep_imma_dense_active(int dev) {
#if defined(CX_ARCH_PACK_AMPERE)
  if (dev < 0 || dev >= 64 || pf_tpep_device_shared(dev)) return false;
  return vx::arch::ampere_pf_imma_dense::is_active(dev, pf_tpep_dev_cc(dev), pf_tpep_cublas_api_ok());
#else
  (void)dev;
  return false;
#endif
}

__global__ void __launch_bounds__(256) pf_tpep_x_to_f16_kernel(
    const float* __restrict__ raw_x, int64_t ldx, int n_tok, int K,
    __half* __restrict__ x_hi, __half* __restrict__ x_lo) {
  const int K4 = K >> 2;
  const size_t total4 = static_cast<size_t>(n_tok) * K4;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total4;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / K4);
    const int c4 = static_cast<int>(idx - static_cast<size_t>(r) * K4);
    const float4 v = *reinterpret_cast<const float4*>(raw_x + static_cast<int64_t>(r) * ldx + c4 * 4);
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    reinterpret_cast<uint2*>(x_hi)[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                     *reinterpret_cast<const uint32_t*>(&h1));
    if (x_lo) {
      const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
      const __half2 l0 = __floats2half2_rn(v.x - f0.x, v.y - f0.y);
      const __half2 l1 = __floats2half2_rn(v.z - f1.x, v.w - f1.y);
      reinterpret_cast<uint2*>(x_lo)[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&l0),
                                                       *reinterpret_cast<const uint32_t*>(&l1));
    }
  }
}

__global__ void __launch_bounds__(256) pf_tpep_apply_epi_kernel(
    float* __restrict__ y, int64_t ldy, int n_tok, int M, int epi) {
  const size_t total = static_cast<size_t>(n_tok) * M;
  if (ldy == M) {
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
      y[idx] = epilogue(epi, y[idx]);
    }
    return;
  }
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / M);
    const int m = static_cast<int>(idx - static_cast<size_t>(r) * M);
    float* p = y + static_cast<int64_t>(r) * ldy + m;
    *p = epilogue(epi, *p);
  }
}

// Vectorized contiguous EPI_SILU_DIV4 + fused FP16 x_hi write (feeds hc.up directly without a separate x_to_f16 pass).
__global__ void __launch_bounds__(256) pf_tpep_apply_epi_silu_div4_f16_kernel(
    float* __restrict__ y, __half* __restrict__ x_hi, size_t total4) {
  float4* y4 = reinterpret_cast<float4*>(y);
  uint2* yh = reinterpret_cast<uint2*>(x_hi);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total4;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    float4 v = y4[idx];
    v.x = epilogue(EPI_SILU_DIV4, v.x);
    v.y = epilogue(EPI_SILU_DIV4, v.y);
    v.z = epilogue(EPI_SILU_DIV4, v.z);
    v.w = epilogue(EPI_SILU_DIV4, v.w);
    y4[idx] = v;
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    yh[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
  }
}

// 2D zero-division Q8_S down/dense dequant to FP16 with coalesced warp-shuffled superblock scale loads.
__global__ void __launch_bounds__(256) pf_deq_q8s_down_f16_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes, int M, int K, __half* __restrict__ dst) {
  constexpr float kWScale = 64.0f;
  const int K8 = K >> 3;
  const int k8 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const bool full_warp = (((k8 & ~31) + 31) < K8);
  if (!full_warp && k8 >= K8) return;
  const int sb = k8 >> 5;
  const int b = (lane >> 2) & 7;
  const int in_b = (lane & 3) << 3;
  const int r0 = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
  const int rstep = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.y);
  for (int r = r0; r < M; r += rstep) {
    const uint8_t* sbp = w + static_cast<int64_t>(r) * row_bytes + static_cast<int64_t>(sb) * 272;
    float s;
    if (full_warp) {
      const float my_s = (lane < 8) ? (f16f(__ldg(reinterpret_cast<const uint16_t*>(sbp + 256) + lane)) * kWScale) : 0.f;
      s = __shfl_sync(0xffffffffu, my_s, b);
    } else {
      s = f16f(__ldg(reinterpret_cast<const uint16_t*>(sbp + 256) + b)) * kWScale;
    }
    const uint2 qs2 = __ldg(reinterpret_cast<const uint2*>(sbp + b * 32 + in_b));
    const int8_t* q = reinterpret_cast<const int8_t*>(&qs2);
    const __half2 h0 = __floats2half2_rn(static_cast<float>(q[0]) * s, static_cast<float>(q[1]) * s);
    const __half2 h1 = __floats2half2_rn(static_cast<float>(q[2]) * s, static_cast<float>(q[3]) * s);
    const __half2 h2 = __floats2half2_rn(static_cast<float>(q[4]) * s, static_cast<float>(q[5]) * s);
    const __half2 h3 = __floats2half2_rn(static_cast<float>(q[6]) * s, static_cast<float>(q[7]) * s);
    reinterpret_cast<uint4*>(dst)[static_cast<size_t>(r) * static_cast<size_t>(K8) + static_cast<size_t>(k8)] =
        make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                   *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  }
}

__global__ void __launch_bounds__(256) pf_deq_q8s_up_f16_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes, int M, int K, __half* __restrict__ dst) {
  constexpr float kWScale = 64.0f;
  const int K8 = K >> 3;
  const int k8 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const bool full_warp = (((k8 & ~31) + 31) < K8);
  if (!full_warp && k8 >= K8) return;
  const int k = k8 << 3;
  const int g0 = ((k8 & ~31) << 3) >> 5;
  const int b = (lane >> 2) & 7;
  const int r0 = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
  const int rstep = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.y);
  for (int r = r0; r < M; r += rstep) {
    const uint8_t* wrow = w + static_cast<int64_t>(r) * row_bytes;
    float s;
    if (full_warp) {
      const float my_s = (lane < 8) ? (f16f(__ldg(reinterpret_cast<const uint16_t*>(wrow + K) + g0 + lane)) * kWScale) : 0.f;
      s = __shfl_sync(0xffffffffu, my_s, b);
    } else {
      s = f16f(__ldg(reinterpret_cast<const uint16_t*>(wrow + K) + (k >> 5))) * kWScale;
    }
    const uint2 qs2 = __ldg(reinterpret_cast<const uint2*>(wrow + k));
    const int8_t* q = reinterpret_cast<const int8_t*>(&qs2);
    const __half2 h0 = __floats2half2_rn(static_cast<float>(q[0]) * s, static_cast<float>(q[1]) * s);
    const __half2 h1 = __floats2half2_rn(static_cast<float>(q[2]) * s, static_cast<float>(q[3]) * s);
    const __half2 h2 = __floats2half2_rn(static_cast<float>(q[4]) * s, static_cast<float>(q[5]) * s);
    const __half2 h3 = __floats2half2_rn(static_cast<float>(q[6]) * s, static_cast<float>(q[7]) * s);
    reinterpret_cast<uint4*>(dst)[static_cast<size_t>(r) * static_cast<size_t>(K8) + static_cast<size_t>(k8)] =
        make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                   *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  }
}

static inline void pf_launch_deq_q8s_f16(bool is_up, const uint8_t* w, int64_t row_bytes, int M, int K,
                                         __half* dst, cudaStream_t s) {
  const int K8 = K >> 3;
  if (M <= 0 || K8 <= 0) return;
  const int bx = (K8 >= 256) ? 256 : (((K8 + 31) / 32) * 32);
  const int by = (bx <= 64) ? (256 / bx) : 1;
  const dim3 block(static_cast<unsigned>(bx), static_cast<unsigned>(by));
  const unsigned gx = static_cast<unsigned>((K8 + bx - 1) / bx);
  const unsigned gy = static_cast<unsigned>(std::clamp((M + by - 1) / by, 1, 65535));
  if (!is_up) pf_deq_q8s_down_f16_kernel<<<dim3(gx, gy), block, 0, s>>>(w, row_bytes, M, K, dst);
  else pf_deq_q8s_up_f16_kernel<<<dim3(gx, gy), block, 0, s>>>(w, row_bytes, M, K, dst);
}

static bool pf_tpep_prof_on() {
  static const bool on = [] {
    const char* s = std::getenv("VX_PF_TPEP_PROF");
    return s && *s && std::atoi(s) > 0;
  }();
  return on;
}

static std::atomic<int> g_tpep_prof_dev{-2};
static int pf_tpep_prof_dev() {
  int cur = g_tpep_prof_dev.load(std::memory_order_relaxed);
  if (cur == -2) {
    int d = 0;
    if (cudaGetDevice(&d) == cudaSuccess) {
      g_tpep_prof_dev.compare_exchange_strong(cur, d, std::memory_order_relaxed);
    } else {
      return -1;
    }
    cur = g_tpep_prof_dev.load(std::memory_order_relaxed);
  }
  return cur;
}

struct TpProf {
  static constexpr int kMaxCats = 36;
  struct Rec { int cat; cudaEvent_t e0, e1; };
  std::mutex mu;
  int dev = 0;
  const char* names[kMaxCats] = {};
  double ms[kMaxCats] = {};
  uint64_t cnt[kMaxCats] = {};
  std::vector<Rec> recs;
  std::vector<cudaEvent_t> pool;
  bool hooked = false;

  cudaEvent_t get_ev() {
    if (!pool.empty()) { auto e = pool.back(); pool.pop_back(); return e; }
    cudaEvent_t e = nullptr;
    cudaEventCreate(&e);
    return e;
  }
  void flush_locked() {
    if (recs.empty()) return;
    int prev = 0; cudaGetDevice(&prev); cudaSetDevice(dev);
    cudaEventSynchronize(recs.back().e1);
    for (const auto& r : recs) {
      float dt = 0.f;
      if (cudaEventElapsedTime(&dt, r.e0, r.e1) == cudaSuccess) {
        ms[r.cat] += dt;
        cnt[r.cat] += 1;
      }
      pool.push_back(r.e0);
      pool.push_back(r.e1);
    }
    recs.clear();
    cudaSetDevice(prev);
  }
  void dump_and_reset(const char* tag) {
    std::lock_guard lk(mu);
    flush_locked();
    double tot = 0.0;
    for (int i = 0; i < kMaxCats; ++i) tot += ms[i];
    if (tot <= 0.0) return;
    std::fprintf(stderr, "=== TPEP_PROF [%s] dev=%d total_prof=%.1f ms ===\n", tag, dev, tot);
    for (int i = 0; i < kMaxCats; ++i) {
      if (cnt[i] == 0) continue;
      std::fprintf(stderr, "  %-20s : %7.2f ms  (%5llu calls, %6.2f us/call, %4.1f%%)\n",
                   names[i] ? names[i] : "?", ms[i], static_cast<unsigned long long>(cnt[i]),
                   ms[i] * 1000.0 / static_cast<double>(cnt[i]), 100.0 * ms[i] / tot);
      ms[i] = 0.0;
      cnt[i] = 0;
    }
  }
};

static TpProf& tp_prof() { static TpProf p; return p; }

struct ProfScope {
  bool active = false;
  int cat = 0;
  cudaStream_t st = nullptr;
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  ProfScope(int c, const char* name, cudaStream_t s) : cat(c), st(s) {
    if (!pf_tpep_prof_on()) return;
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d != pf_tpep_prof_dev()) return;
    auto& P = tp_prof();
    std::lock_guard lk(P.mu);
    P.dev = d;
    P.names[c] = name;
    if (P.recs.size() >= 8192) P.flush_locked();
    e0 = P.get_ev();
    e1 = P.get_ev();
    cudaEventRecord(e0, st);
    active = true;
  }
  ~ProfScope() {
    if (!active) return;
    cudaEventRecord(e1, st);
    auto& P = tp_prof();
    std::lock_guard lk(P.mu);
    P.recs.push_back({cat, e0, e1});
  }
};

static constexpr uint64_t kPfTpWaitNs = 20000000000ull;  // 20 s safety timeout
static constexpr int32_t kPfTpBucketMagic = 0x54504550;  // 'TPEP'

__device__ __forceinline__ unsigned long long pf_tp_gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ void pf_tp_st_vol64(uint64_t* p, uint64_t v) {
  asm volatile("st.volatile.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ uint64_t pf_tp_ld_acq_sys64(const uint64_t* p) {
  uint64_t v;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.u64 %0, [%1];\n\tmembar.sys;" : "=l"(v) : "l"(p) : "memory");
#endif
  return v;
}

__device__ __forceinline__ void pf_tp_sleep(unsigned ns) {
#if __CUDA_ARCH__ >= 700
  asm volatile("nanosleep.u32 %0;" :: "r"(ns));
#else
  (void)ns;
#endif
}

__device__ __forceinline__ float4 pf_tp_ld_cv4(const float4* p) {
  float4 v;
  asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint2 pf_tp_ld_cv_u2(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t pf_tp_ld_cv_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

static int pf_tpep_ar_mode() {
  static const int m = [] {
    const char* s = std::getenv("VX_PF_TPEP_AR_MODE");
    return (s && *s) ? std::atoi(s) : 1;  // default 1 = Full-Mesh RS+AG (2x lower NVLink traffic)
  }();
  return m;
}

// =================================================================================================
// 1. Coalesced SMEM-staged Q8S (Split-Q8_0) Volta TC GEMM for Patch 15e HC down & up
//    - hc_down (IS_UP=false, SK=true):  K=10240 (40 superblocks of 272 B = 16 u4 qs + 1 u4 d)
//      Per-warp SMEM: 32 rows x 17 u4 = 8,704 B -> 34,816 B total (>= 16,384 B SK reduction)
//    - hc_up   (IS_UP=true,  SK=false): K=320 (2 chunks x 5 groups = 10 u4 qs + 2 u4 d)
//      Per-warp SMEM: 32 rows x (11 + 2) u4 = 6,656 B -> 26,624 B total (3 CTAs/SM)
//    Bit-exact to pf_gemm_kernel<T_Q8_0>.
// =================================================================================================
static constexpr size_t kQ8sDownSmem = 4ull * 32ull * 17ull * 16ull;  // 34,816 B
static constexpr size_t kQ8sUpSmem   = 4ull * 32ull * 13ull * 16ull;  // 26,624 B

template <bool HILO>
__global__ void __launch_bounds__(kPfThreads, HILO ? 2 : 3) pf_gemm_q8s_down_kernel(const PfGemmArgs a) {
  extern __shared__ __align__(16) uint4 pf_q8s_sm[];
  __shared__ int s_x[kPfTok], s_o[kPfTok];
  __shared__ float s_s[kPfTok];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int t0 = static_cast<int>(blockIdx.y) * kPfTok;
  const int ntok = min(kPfTok, a.n_tok - t0);
  if (tid < kPfTok) {
    const int xr = tid < ntok ? t0 + tid : -1;
    s_x[tid] = xr;
    s_o[tid] = xr;
    s_s[tid] = xr >= 0 ? a.xs[xr] : 0.f;
  }
  __syncthreads();

  const int wr0 = static_cast<int>(blockIdx.x) * 32;
  if (wr0 >= a.M) return;

  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  const int my = 8 * q + j;
  const int row0 = wr0 + 8 * q;
  const int rowA = row0 + j;
  const bool rv = rowA < a.M;

  const uint4* xh4[4];
  const uint4* xl4[4];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    const int xr = s_x[8 * nb + j];
    const int64_t off = pf_x4(xr >= 0 ? xr : s_x[0], a.K);
    xh4[nb] = reinterpret_cast<const uint4*>(a.xh) + off;
    if constexpr (HILO) xl4[nb] = reinterpret_cast<const uint4*>(a.xl) + off;
  }

  const int rDa = (lane & 1) + 4 * (lane >> 4), rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2);
  const int srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);

  float acc[4][8];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nb][i] = 0.f;

  const int n_sb = a.K / 256;
  const int per = (n_sb + kPfWarps - 1) / kPfWarps;
  const int sb_lo = min(n_sb, warp * per);
  const int sb_hi = min(n_sb, sb_lo + per);

  uint4* sm_w = pf_q8s_sm + warp * (32 * 17);
  const int sub_r = lane >> 4;
  const int col16 = lane & 15;
  const int gr_d = wr0 + lane;
  const uint8_t* wbase_d = (gr_d < a.M) ? (a.w + static_cast<int64_t>(gr_d) * a.row_bytes + 256) : nullptr;

#pragma unroll 1
  for (int sb = sb_lo; sb < sb_hi; ++sb) {
    const int64_t sb_off = static_cast<int64_t>(sb) * 272;
    // 100% coalesced 256B loads: 16 lanes load 16 uint4s of one row, 2 rows per step
#pragma unroll 2
    for (int rr = 0; rr < 32; rr += 2) {
      const int r = rr + sub_r;
      const int gr = wr0 + r;
      sm_w[r * 17 + col16] = (gr < a.M)
                                 ? __ldg(reinterpret_cast<const uint4*>(a.w + static_cast<int64_t>(gr) * a.row_bytes + sb_off) + col16)
                                 : make_uint4(0u, 0u, 0u, 0u);
    }
    sm_w[lane * 17 + 16] = wbase_d ? __ldg(reinterpret_cast<const uint4*>(wbase_d + sb_off)) : make_uint4(0u, 0u, 0u, 0u);
    __syncwarp();

    const uint4 d_vec = sm_w[my * 17 + 16];
    const uint32_t d_u32[4] = {d_vec.x, d_vec.y, d_vec.z, d_vec.w};

#pragma unroll 1
    for (int b = 0; b < 8; ++b) {
      const int g = sb * 8 + b;
      const uint4* xgh[4];
      const uint4* xgl[4];
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        xgh[nb] = xh4[nb] + 32 * g;
        if constexpr (HILO) xgl[nb] = xl4[nb] + 32 * g;
      }

      const uint4 v0 = sm_w[my * 17 + 2 * b];
      const uint4 v1 = sm_w[my * 17 + 2 * b + 1];
      const uint32_t qw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
      const uint16_t dh = static_cast<uint16_t>((d_u32[b >> 1] >> (16 * (b & 1))) & 0xffffu);
      const float s0 = rv ? f16f(dh) : 0.f;

      uint32_t c[16];
#pragma unroll
      for (int k = 0; k < 8; ++k) pf_bytes_h2(qw[k] ^ 0x80808080u, kPfH1152, c[2 * k], c[2 * k + 1]);

      const float fa = __shfl_sync(0xffffffffu, s0, srcA);
      const float fb = __shfl_sync(0xffffffffu, s0, srcB);

      PfAcc sub_acc[4], sbl_acc[4];
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        pf_acc_zero(sub_acc[nb]);
        if constexpr (HILO && kPfSplitHiLo) pf_acc_zero(sbl_acc[nb]);
      }
#pragma unroll
      for (int st4 = 0; st4 < 2; ++st4) {
        const int k0 = 16 * st4;
        PfA8 a8_0, a8_1;
        pf_prep_a8(a8_0, c[k0 / 2], c[k0 / 2 + 1], c[k0 / 2 + 2], c[k0 / 2 + 3]);
        pf_prep_a8(a8_1, c[k0 / 2 + 4], c[k0 / 2 + 5], c[k0 / 2 + 6], c[k0 / 2 + 7]);
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          const uint4 xh0 = __ldg(xgh[nb] + k0);
          const uint4 xh1 = __ldg(xgh[nb] + k0 + 8);
          pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xh0, xh1);
          if constexpr (HILO) {
            const uint4 xl0 = __ldg(xgl[nb] + k0);
            const uint4 xl1 = __ldg(xgl[nb] + k0 + 8);
            PfAcc& dl = kPfSplitHiLo ? sbl_acc[nb] : sub_acc[nb];
            pf_mma4_acc(dl, a8_0, a8_1, xl0, xl1);
          }
        }
      }
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        float sub[8], sbl[8];
        pf_mma_unpack(sub, sub_acc[nb]);
        if constexpr (HILO && kPfSplitHiLo) pf_mma_unpack(sbl, sbl_acc[nb]);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          acc[nb][i] = fmaf((i & 2) ? fb : fa, (HILO && kPfSplitHiLo) ? sub[i] + sbl[i] : sub[i], acc[nb][i]);
      }
    }
    __syncwarp();
  }

  __syncthreads();
  float* red = reinterpret_cast<float*>(pf_q8s_sm);
#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) red[(warp * 32 + 8 * nb + i) * 32 + lane] = acc[nb][i];
  __syncthreads();
  if (warp != 0) return;
#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float t = red[(8 * nb + i) * 32 + lane];
#pragma unroll
      for (int w = 1; w < kPfWarps; ++w) t += red[(w * 32 + 8 * nb + i) * 32 + lane];
      acc[nb][i] = t;
    }

#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int slot = 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
      const int row = row0 + ((i & 2) ? rDb : rDa);
      if (slot >= ntok || row >= a.M) continue;
      const float v = acc[nb][i] * s_s[slot];
      const int orow = s_o[slot];
      a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
    }
}

template <bool HILO, int K_UP = 320>
__global__ void __launch_bounds__(kPfThreads, HILO ? 2 : 3) pf_gemm_q8s_up_kernel(const PfGemmArgs a) {
  extern __shared__ __align__(16) uint4 pf_q8s_sm[];
  __shared__ int s_x[kPfTok], s_o[kPfTok];
  __shared__ float s_s[kPfTok];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int t0 = static_cast<int>(blockIdx.y) * kPfTok;
  const int ntok = min(kPfTok, a.n_tok - t0);
  if (tid < kPfTok) {
    const int xr = tid < ntok ? t0 + tid : -1;
    s_x[tid] = xr;
    s_o[tid] = xr;
    s_s[tid] = xr >= 0 ? a.xs[xr] : 0.f;
  }
  __syncthreads();

  const int wr0 = static_cast<int>(blockIdx.x) * kPfRows + warp * 32;
  if (wr0 >= a.M) return;

  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  const int my = 8 * q + j;
  const int row0 = wr0 + 8 * q;
  const int rowA = row0 + j;
  const bool rv = rowA < a.M;

  const uint4* xh4[4];
  const uint4* xl4[4];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    const int xr = s_x[8 * nb + j];
    const int64_t off = pf_x4(xr >= 0 ? xr : s_x[0], a.K);
    xh4[nb] = reinterpret_cast<const uint4*>(a.xh) + off;
    if constexpr (HILO) xl4[nb] = reinterpret_cast<const uint4*>(a.xl) + off;
  }

  const int rDa = (lane & 1) + 4 * (lane >> 4), rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2);
  const int srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);

  float acc[4][8];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nb][i] = 0.f;

  constexpr int kGPerCh = (K_UP == 256) ? 4 : 5;
  constexpr int kQsStride = (K_UP == 256) ? 9 : 11;
  uint4* sm_qs = pf_q8s_sm + warp * (32 * 13);
  uint4* sm_d = sm_qs + 32 * kQsStride;

  uint32_t d_u32[5] = {};
  if constexpr (K_UP == 256) {
    const int gr = wr0 + lane;
    sm_d[lane] = (gr < a.M)
                     ? __ldg(reinterpret_cast<const uint4*>(a.w + static_cast<int64_t>(gr) * a.row_bytes + 256))
                     : make_uint4(0u, 0u, 0u, 0u);
    __syncwarp();
    const uint4 d0 = sm_d[my];
    d_u32[0] = d0.x; d_u32[1] = d0.y; d_u32[2] = d0.z; d_u32[3] = d0.w;
  } else {
    const int dr_sub = lane >> 1;
    const int dc = lane & 1;
#pragma unroll
    for (int rr = 0; rr < 32; rr += 16) {
      const int r = rr + dr_sub;
      const int gr = wr0 + r;
      sm_d[r * 2 + dc] = (gr < a.M)
                             ? __ldg(reinterpret_cast<const uint4*>(a.w + static_cast<int64_t>(gr) * a.row_bytes + 320) + dc)
                             : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncwarp();
    const uint4 d0 = sm_d[my * 2];
    const uint4 d1 = sm_d[my * 2 + 1];
    d_u32[0] = d0.x; d_u32[1] = d0.y; d_u32[2] = d0.z; d_u32[3] = d0.w; d_u32[4] = d1.x;
  }

#pragma unroll
  for (int ch = 0; ch < 2; ++ch) {
    if constexpr (K_UP == 256) {
      const int64_t ch_off = static_cast<int64_t>(ch) * 128;
      const int r_grp = lane >> 3;
      const int c8 = lane & 7;
#pragma unroll
      for (int rr = 0; rr < 32; rr += 4) {
        const int r = rr + r_grp;
        const int gr = wr0 + r;
        sm_qs[r * kQsStride + c8] = (gr < a.M)
                                        ? __ldg(reinterpret_cast<const uint4*>(a.w + static_cast<int64_t>(gr) * a.row_bytes + ch_off) + c8)
                                        : make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      const int64_t ch_off = static_cast<int64_t>(ch) * 160;
      const int r_grp = (lane < 10) ? 0 : ((lane < 20) ? 1 : ((lane < 30) ? 2 : 3));
      const int c10 = lane - r_grp * 10;
      if (r_grp < 3) {
#pragma unroll
        for (int rr = 0; rr < 32; rr += 3) {
          const int r = rr + r_grp;
          if (r < 32) {
            const int gr = wr0 + r;
            sm_qs[r * kQsStride + c10] = (gr < a.M)
                                             ? __ldg(reinterpret_cast<const uint4*>(a.w + static_cast<int64_t>(gr) * a.row_bytes + ch_off) + c10)
                                             : make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
    }
    __syncwarp();

#pragma unroll 1
    for (int b = 0; b < kGPerCh; ++b) {
      const int g = ch * kGPerCh + b;
      const uint4* xgh[4];
      const uint4* xgl[4];
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        xgh[nb] = xh4[nb] + 32 * g;
        if constexpr (HILO) xgl[nb] = xl4[nb] + 32 * g;
      }

      const uint4 v0 = sm_qs[my * kQsStride + 2 * b];
      const uint4 v1 = sm_qs[my * kQsStride + 2 * b + 1];
      const uint32_t qw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
      const uint16_t dh = static_cast<uint16_t>((d_u32[g >> 1] >> (16 * (g & 1))) & 0xffffu);
      const float s0 = rv ? f16f(dh) : 0.f;

      uint32_t c[16];
#pragma unroll
      for (int k = 0; k < 8; ++k) pf_bytes_h2(qw[k] ^ 0x80808080u, kPfH1152, c[2 * k], c[2 * k + 1]);

      const float fa = __shfl_sync(0xffffffffu, s0, srcA);
      const float fb = __shfl_sync(0xffffffffu, s0, srcB);

      PfAcc sub_acc[4], sbl_acc[4];
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        pf_acc_zero(sub_acc[nb]);
        if constexpr (HILO && kPfSplitHiLo) pf_acc_zero(sbl_acc[nb]);
      }
#pragma unroll
      for (int st4 = 0; st4 < 2; ++st4) {
        const int k0 = 16 * st4;
        PfA8 a8_0, a8_1;
        pf_prep_a8(a8_0, c[k0 / 2], c[k0 / 2 + 1], c[k0 / 2 + 2], c[k0 / 2 + 3]);
        pf_prep_a8(a8_1, c[k0 / 2 + 4], c[k0 / 2 + 5], c[k0 / 2 + 6], c[k0 / 2 + 7]);
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          const uint4 xh0 = __ldg(xgh[nb] + k0);
          const uint4 xh1 = __ldg(xgh[nb] + k0 + 8);
          pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xh0, xh1);
          if constexpr (HILO) {
            const uint4 xl0 = __ldg(xgl[nb] + k0);
            const uint4 xl1 = __ldg(xgl[nb] + k0 + 8);
            PfAcc& dl = kPfSplitHiLo ? sbl_acc[nb] : sub_acc[nb];
            pf_mma4_acc(dl, a8_0, a8_1, xl0, xl1);
          }
        }
      }
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        float sub[8], sbl[8];
        pf_mma_unpack(sub, sub_acc[nb]);
        if constexpr (HILO && kPfSplitHiLo) pf_mma_unpack(sbl, sbl_acc[nb]);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          acc[nb][i] = fmaf((i & 2) ? fb : fa, (HILO && kPfSplitHiLo) ? sub[i] + sbl[i] : sub[i], acc[nb][i]);
      }
    }
    __syncwarp();
  }

#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int slot = 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
      const int row = row0 + ((i & 2) ? rDb : rDa);
      if (slot >= ntok || row >= a.M) continue;
      const float v = acc[nb][i] * s_s[slot];
      const int orow = s_o[slot];
      a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
    }
}

// =================================================================================================
// 2. TP-4 GDN WY 32-row chunked TC recurrence (<4, 12, 2560>)
//    V4 variant splits V=128 into 4 slices of 32 cols -> dim3(12, ng, 4) = 48 CTAs on 80 SMs,
//    48,384 B SMEM <= 48 KB, 4x less V-work per CTA, bit-identical FP16 WY recurrence.
// =================================================================================================
static constexpr size_t kPfGch6V4Smem =
    (4096ull * 4 + 1024ull * 5) * sizeof(__half) + (32ull * 36 + 6ull * 32) * sizeof(float);  // 48,384 B

template <int HK, int HV, int CC>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__global__ void __launch_bounds__(256, 2) pf_gdn_gch6_tpep_v4_kernel(
#else
__global__ void __launch_bounds__(256, 1) pf_gdn_gch6_tpep_v4_kernel(
#endif
    const PfGroup* groups, const RequestSlot* slots, Pools p, int gl,
    const float* conv_out, const float* a_in, const float* b_in,
    const float* A, const float* dt_bias, Dims d, float* o_out,
    int gch_min, unsigned* flag) {
  constexpr int S_ = 128, CH = 32, NW = 8, NTH = NW * 32;
  const PfGroup g = groups[blockIdx.y];
  if (g.n < gch_min || g.n <= 0) return;
  const int64_t T = g.n;
  const int v_off = static_cast<int>(blockIdx.z) * 32;

  extern __shared__ __align__(16) unsigned char sm[];
  __half* Kh = reinterpret_cast<__half*>(sm);           // [32][128]
  __half* Qh = Kh + 4096;                               // [32][128]
  __half* Wh = Qh + 4096;                               // [32][128]
  __half* Vh = Wh + 4096;                               // [32][32]; Uh aliases Vh
  __half* Udh = Vh + 1024;                              // [32][32]
  __half* S0h = Udh + 1024;                             // [128][32]
  float* Af = reinterpret_cast<float*>(S0h + 4096);     // [32][36]; Xpart aliases Af in phase 6
  __half* Tp = reinterpret_cast<__half*>(Af + 32 * 36); // [32][32]
  __half* Tpp = Tp + 1024;                              // [32][32]
  __half* Pm = Tpp + 1024;                              // [32][32]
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
  PfAcc Sa_p[2];
#pragma unroll
  for (int rr = 0; rr < 2; ++rr)
#pragma unroll
    for (int pp = 0; pp < 2; ++pp)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int d_i = 16 * w + 8 * rr + g_m, vl = 16 * pp + 8 * hh + 2 * t_m;
        const float2 x = *reinterpret_cast<const float2*>(S + d_i * S_ + v_off + vl);
        Sa_p[rr].m[pp][2 * hh] = x.x;
        Sa_p[rr].m[pp][2 * hh + 1] = x.y;
        *reinterpret_cast<__half2*>(S0h + pf_gch6_a32(d_i, vl)) = pf_gch6_cvt2(x.x, x.y, fl, 2u);
      }
#else
  float Sa[2][8];
#pragma unroll
  for (int rr = 0; rr < 2; ++rr)
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      const int d_i = 16 * w + 8 * rr + crow + 2 * ((e >> 1) & 1);
      const int vl = 8 * qp + ccol + 4 * (e >> 2);
      const float2 x = *reinterpret_cast<const float2*>(S + d_i * S_ + v_off + vl);
      Sa[rr][e] = x.x;
      Sa[rr][e + 1] = x.y;
      *reinterpret_cast<__half2*>(S0h + pf_gch6_a32(d_i, vl)) = pf_gch6_cvt2(x.x, x.y, fl, 2u);
    }
#endif

  float4 pqk[8], pv;
  float pg = 0.0f, pb = 0.0f;
  auto fetch = [&](int64_t t0) {
    const int nt = static_cast<int>(T - t0 < CH ? T - t0 : CH);
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int idx = tid + NTH * u, part = idx >> 10, rem = idx & 1023, t = rem >> 5, d4 = rem & 31;
      pqk[u] = t < nt ? *reinterpret_cast<const float4*>(h + (t0 + t) * CC + part * HK * S_ + qh * S_ + d4 * 4)
                      : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    {
      const int t = tid >> 3, v4 = tid & 7;
      pv = t < nt ? *reinterpret_cast<const float4*>(h + (t0 + t) * CC + 2 * HK * S_ + head * S_ + v_off + v4 * 4)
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
    {
      const int t = tid >> 3, v4 = tid & 7;
      *reinterpret_cast<uint2*>(Vh + pf_gch6_a32(t, v4 * 4)) =
          make_uint2(pf_gch6_h2u(pf_gch6_cvt2(pv.x, pv.y, fl, 1u)), pf_gch6_h2u(pf_gch6_cvt2(pv.z, pv.w, fl, 1u)));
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
      gam[lane] = gm;
      dcv[lane] = __expf(lgc - x);
      bet[lane] = pb;
      bg[lane] = pb * gm;
      if (lane == 0) misc[0] = __expf(lgc);
    }
    __syncthreads();

    // ---- phase 3: K K^T (w<4), Q K^T + Oa = Q*S0[:, v_off..v_off+31] (w>=4)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    PfAcc Oa_p;
    {
      PfAcc acc_p;
      pf_acc_zero(acc_p);
      pf_acc_zero(Oa_p);
      if (w < 4) {
#pragma unroll 1
        for (int ks2 = 0; ks2 < S_ / 8; ++ks2) {
          const int k0 = ks2 * 8, k1 = k0 + 4;
          pf_gch6_k8_row_col(acc_p, pf_gch6_l128(Kh, rb * 8 + jj, k0), pf_gch6_l128(Kh, rb * 8 + jj, k1),
                             pf_gch6_l128(Kh, qp * 8 + jj, k0), pf_gch6_l128(Kh, qp * 8 + jj, k1));
        }
        const int i = rb * 8 + g_m;
        const float li = lg[i], bi = bet[i];
#pragma unroll
        for (int pp = 0; pp < 2; ++pp)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int j = 16 * pp + 8 * hh + 2 * t_m;
            Af[i * 36 + j] = j < i ? bi * __expf(li - lg[j]) * acc_p.m[pp][2 * hh] : 0.0f;
            Af[i * 36 + j + 1] = j + 1 < i ? bi * __expf(li - lg[j + 1]) * acc_p.m[pp][2 * hh + 1] : 0.0f;
          }
      } else {
#pragma unroll 1
        for (int ks2 = 0; ks2 < S_ / 8; ++ks2) {
          const int k0 = ks2 * 8, k1 = k0 + 4;
          const uint2 aq0 = pf_gch6_l128(Qh, rb * 8 + jj, k0), aq1 = pf_gch6_l128(Qh, rb * 8 + jj, k1);
          pf_gch6_k8_row_col(acc_p, aq0, aq1, pf_gch6_l128(Kh, qp * 8 + jj, k0), pf_gch6_l128(Kh, qp * 8 + jj, k1));
          pf_gch6_k8_row_row(Oa_p, aq0, aq1, pf_gch6_l32(S0h, k0 + l4, qp * 8 + 4 * hi),
                             pf_gch6_l32(S0h, k1 + l4, qp * 8 + 4 * hi));
        }
        const int i = rb * 8 + g_m;
        const float li = lg[i], gm = gam[i];
#pragma unroll
        for (int pp = 0; pp < 2; ++pp)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int j = 16 * pp + 8 * hh + 2 * t_m;
            const float p0 = j <= i ? __expf(li - lg[j]) * acc_p.m[pp][2 * hh] : 0.0f;
            const float p1 = j + 1 <= i ? __expf(li - lg[j + 1]) * acc_p.m[pp][2 * hh + 1] : 0.0f;
            *reinterpret_cast<__half2*>(Pm + pf_gch6_a32(i, j)) = __floats2half2_rn(p0, p1);
          }
#pragma unroll
        for (int pp = 0; pp < 2; ++pp)
#pragma unroll
          for (int e = 0; e < 4; ++e) Oa_p.m[pp][e] *= gm;
      }
    }
#else
    float Oa[8];
    {
      float acc[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) { acc[e] = 0.0f; Oa[e] = 0.0f; }
      if (w < 4) {
#pragma unroll 8
        for (int ks = 0; ks < S_ / 4; ++ks) {
          pf_gch6_mma_row_col(acc, pf_gch6_l128(Kh, rb * 8 + jj, ks * 4), pf_gch6_l128(Kh, qp * 8 + jj, ks * 4));
        }
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          const int i = rb * 8 + crow + 2 * ((e >> 1) & 1), j = qp * 8 + ccol + 4 * (e >> 2);
          const float li = lg[i];
          Af[i * 36 + j] = j < i ? bet[i] * __expf(li - lg[j]) * acc[e] : 0.0f;
          Af[i * 36 + j + 1] = j + 1 < i ? bet[i] * __expf(li - lg[j + 1]) * acc[e + 1] : 0.0f;
        }
      } else {
#pragma unroll 8
        for (int ks = 0; ks < S_ / 4; ++ks) {
          const uint2 aq = pf_gch6_l128(Qh, rb * 8 + jj, ks * 4);
          pf_gch6_mma_row_col(acc, aq, pf_gch6_l128(Kh, qp * 8 + jj, ks * 4));
          pf_gch6_mma_row_row(Oa, aq, pf_gch6_l32(S0h, ks * 4 + l4, qp * 8 + 4 * hi));
        }
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          const int i = rb * 8 + crow + 2 * ((e >> 1) & 1), j = qp * 8 + ccol + 4 * (e >> 2);
          const float li = lg[i];
          const float p0 = j <= i ? __expf(li - lg[j]) * acc[e] : 0.0f;
          const float p1 = j + 1 <= i ? __expf(li - lg[j + 1]) * acc[e + 1] : 0.0f;
          *reinterpret_cast<__half2*>(Pm + pf_gch6_a32(i, j)) = __floats2half2_rn(p0, p1);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) Oa[e] *= gam[rb * 8 + crow + 2 * ((e >> 1) & 1)];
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

    // ---- phase 5: prefetch next chunk; W (2 tiles/warp) -> Wh, U0 (w>=4, 1 tile)
    if (c + 1 < nch) fetch(t0 + CH);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    PfAcc Ua_p;
    {
      PfAcc Wa_p[2];
      pf_acc_zero(Ua_p);
      pf_acc_zero(Wa_p[0]);
      pf_acc_zero(Wa_p[1]);
#pragma unroll
      for (int ks2 = 0; ks2 < CH / 8; ++ks2) {
        const int k0 = ks2 * 8, k1 = k0 + 4;
        const uint2 at0 = pf_gch6_l32(Tp, rb * 8 + jj, k0), at1 = pf_gch6_l32(Tp, rb * 8 + jj, k1);
#pragma unroll
        for (int x = 0; x < 2; ++x) {
          const int n0 = (cb0 + x) * 32 + qp * 8 + 4 * hi;
          pf_gch6_k8_row_row(Wa_p[x], at0, at1, pf_gch6_l128(Kh, k0 + l4, n0), pf_gch6_l128(Kh, k1 + l4, n0));
        }
        if (w >= 4) {
          const uint2 au0 = pf_gch6_l32(Tpp, rb * 8 + jj, k0), au1 = pf_gch6_l32(Tpp, rb * 8 + jj, k1);
          pf_gch6_k8_row_row(Ua_p, au0, au1, pf_gch6_l32(Vh, k0 + l4, qp * 8 + 4 * hi),
                             pf_gch6_l32(Vh, k1 + l4, qp * 8 + 4 * hi));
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

    // ---- phase 6: U = U0 - W S0 (split K=128 across w<4 and w>=4 using dead Af as Xpart)
    {
      PfAcc Xa_p;
      pf_acc_zero(Xa_p);
      const int ks2_0 = (w < 4) ? 0 : 8;
#pragma unroll 1
      for (int ks2 = ks2_0; ks2 < ks2_0 + 8; ++ks2) {
        const int k0 = ks2 * 8, k1 = k0 + 4;
        const uint2 a0 = pf_gch6_l128(Wh, rb * 8 + jj, k0), a1 = pf_gch6_l128(Wh, rb * 8 + jj, k1);
        pf_gch6_k8_row_row(Xa_p, a0, a1, pf_gch6_l32(S0h, k0 + l4, qp * 8 + 4 * hi),
                           pf_gch6_l32(S0h, k1 + l4, qp * 8 + 4 * hi));
      }
      const int i = rb * 8 + g_m;
      if (w < 4) {
#pragma unroll
        for (int pp = 0; pp < 2; ++pp)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int vl = 16 * pp + 8 * hh + 2 * t_m;
            Af[i * 36 + vl] = Xa_p.m[pp][2 * hh];
            Af[i * 36 + vl + 1] = Xa_p.m[pp][2 * hh + 1];
          }
      }
      __syncthreads();
      if (w >= 4) {
        const float dc = dcv[i];
#pragma unroll
        for (int pp = 0; pp < 2; ++pp)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int vl = 16 * pp + 8 * hh + 2 * t_m;
            const float u0 = Ua_p.m[pp][2 * hh] - (Af[i * 36 + vl] + Xa_p.m[pp][2 * hh]);
            const float u1 = Ua_p.m[pp][2 * hh + 1] - (Af[i * 36 + vl + 1] + Xa_p.m[pp][2 * hh + 1]);
            *reinterpret_cast<__half2*>(Uh + pf_gch6_a32(i, vl)) = pf_gch6_cvt2(u0, u1, fl, 4u);
            *reinterpret_cast<__half2*>(Udh + pf_gch6_a32(i, vl)) = pf_gch6_cvt2(u0 * dc, u1 * dc, fl, 4u);
          }
      }
    }
    __syncthreads();

    // ---- phase 7: O += P U (w>=4) -> output slice v_off..v_off+31
    if (w >= 4) {
#pragma unroll
      for (int ks2 = 0; ks2 < CH / 8; ++ks2) {
        const int k0 = ks2 * 8, k1 = k0 + 4;
        const uint2 a0 = pf_gch6_l32(Pm, rb * 8 + jj, k0), a1 = pf_gch6_l32(Pm, rb * 8 + jj, k1);
        pf_gch6_k8_row_row(Oa_p, a0, a1, pf_gch6_l32(Uh, k0 + l4, qp * 8 + 4 * hi),
                           pf_gch6_l32(Uh, k1 + l4, qp * 8 + 4 * hi));
      }
      const int t = rb * 8 + g_m;
      if (t < nt) {
#pragma unroll
        for (int pp = 0; pp < 2; ++pp)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int vl = 16 * pp + 8 * hh + 2 * t_m;
            const float o0 = Oa_p.m[pp][2 * hh], o1 = Oa_p.m[pp][2 * hh + 1];
            if (!isfinite(o0) || !isfinite(o1)) fl |= 8u;
            *reinterpret_cast<float2*>(oc + ((t0 + t) * HV + head) * S_ + v_off + vl) = make_float2(o0, o1);
          }
      }
    }

    // ---- phase 8: S = gamma_C S + K^T Ud (all 8 warps, 16 rows x 32 cols per warp!)
    {
      const float gcv = misc[0];
#pragma unroll
      for (int rr = 0; rr < 2; ++rr)
#pragma unroll
        for (int pp = 0; pp < 2; ++pp)
#pragma unroll
          for (int e = 0; e < 4; ++e) Sa_p[rr].m[pp][e] *= gcv;
#pragma unroll
      for (int ks2 = 0; ks2 < CH / 8; ++ks2) {
        const int k0 = ks2 * 8, k1 = k0 + 4;
        const uint2 at00 = pf_gch6_transpose_4x4(pf_gch6_l128(Kh, k0 + l4, 16 * w + 4 * hi));
        const uint2 at01 = pf_gch6_transpose_4x4(pf_gch6_l128(Kh, k1 + l4, 16 * w + 4 * hi));
        const uint2 at10 = pf_gch6_transpose_4x4(pf_gch6_l128(Kh, k0 + l4, 16 * w + 8 + 4 * hi));
        const uint2 at11 = pf_gch6_transpose_4x4(pf_gch6_l128(Kh, k1 + l4, 16 * w + 8 + 4 * hi));
        const uint2 bt0 = pf_gch6_transpose_4x4(pf_gch6_l32(Udh, k0 + l4, qp * 8 + 4 * hi));
        const uint2 bt1 = pf_gch6_transpose_4x4(pf_gch6_l32(Udh, k1 + l4, qp * 8 + 4 * hi));
        pf_gch6_k8_row_col(Sa_p[0], at00, at01, bt0, bt1);
        pf_gch6_k8_row_col(Sa_p[1], at10, at11, bt0, bt1);
      }
#pragma unroll
      for (int rr = 0; rr < 2; ++rr)
#pragma unroll
        for (int pp = 0; pp < 2; ++pp)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int d_i = 16 * w + 8 * rr + g_m, vl = 16 * pp + 8 * hh + 2 * t_m;
            *reinterpret_cast<__half2*>(S0h + pf_gch6_a32(d_i, vl)) =
                pf_gch6_cvt2(Sa_p[rr].m[pp][2 * hh], Sa_p[rr].m[pp][2 * hh + 1], fl, 2u);
          }
    }
#else
    float Ua[8];
    {
      float Wa[2][8];
#pragma unroll
      for (int e = 0; e < 8; ++e) { Ua[e] = 0.0f; Wa[0][e] = 0.0f; Wa[1][e] = 0.0f; }
#pragma unroll
      for (int ks = 0; ks < CH / 4; ++ks) {
        const uint2 at = pf_gch6_l32(Tp, rb * 8 + jj, ks * 4);
#pragma unroll
        for (int x = 0; x < 2; ++x) {
          const int n0 = (cb0 + x) * 32 + qp * 8 + 4 * hi;
          pf_gch6_mma_row_row(Wa[x], at, pf_gch6_l128(Kh, ks * 4 + l4, n0));
        }
        if (w >= 4) {
          const uint2 au = pf_gch6_l32(Tpp, rb * 8 + jj, ks * 4);
          pf_gch6_mma_row_row(Ua, au, pf_gch6_l32(Vh, ks * 4 + l4, qp * 8 + 4 * hi));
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

    // ---- phase 6: U = U0 - W S0 (split K=128 across w<4 and w>=4 using dead Af as Xpart)
    {
      float Xa[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) Xa[e] = 0.0f;
      const int ks0 = (w < 4) ? 0 : 16;
#pragma unroll 8
      for (int ks = ks0; ks < ks0 + 16; ++ks) {
        const uint2 a = pf_gch6_l128(Wh, rb * 8 + jj, ks * 4);
        pf_gch6_mma_row_row(Xa, a, pf_gch6_l32(S0h, ks * 4 + l4, qp * 8 + 4 * hi));
      }
      if (w < 4) {
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          const int i = rb * 8 + crow + 2 * ((e >> 1) & 1), vl = qp * 8 + ccol + 4 * (e >> 2);
          Af[i * 36 + vl] = Xa[e];
          Af[i * 36 + vl + 1] = Xa[e + 1];
        }
      }
      __syncthreads();
      if (w >= 4) {
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          const int i = rb * 8 + crow + 2 * ((e >> 1) & 1), vl = qp * 8 + ccol + 4 * (e >> 2);
          const float u0 = Ua[e] - (Af[i * 36 + vl] + Xa[e]);
          const float u1 = Ua[e + 1] - (Af[i * 36 + vl + 1] + Xa[e + 1]);
          *reinterpret_cast<__half2*>(Uh + pf_gch6_a32(i, vl)) = pf_gch6_cvt2(u0, u1, fl, 4u);
          const float dc = dcv[i];
          *reinterpret_cast<__half2*>(Udh + pf_gch6_a32(i, vl)) = pf_gch6_cvt2(u0 * dc, u1 * dc, fl, 4u);
        }
      }
    }
    __syncthreads();

    // ---- phase 7: O += P U (w>=4) -> output slice v_off..v_off+31
    if (w >= 4) {
#pragma unroll
      for (int ks = 0; ks < CH / 4; ++ks) {
        const uint2 a = pf_gch6_l32(Pm, rb * 8 + jj, ks * 4);
        pf_gch6_mma_row_row(Oa, a, pf_gch6_l32(Uh, ks * 4 + l4, qp * 8 + 4 * hi));
      }
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int t = rb * 8 + crow + 2 * ((e >> 1) & 1), vl = qp * 8 + ccol + 4 * (e >> 2);
        if (t < nt) {
          if (!isfinite(Oa[e]) || !isfinite(Oa[e + 1])) fl |= 8u;
          *reinterpret_cast<float2*>(oc + ((t0 + t) * HV + head) * S_ + v_off + vl) = make_float2(Oa[e], Oa[e + 1]);
        }
      }
    }

    // ---- phase 8: S = gamma_C S + K^T Ud (all 8 warps, 16 rows x 32 cols per warp!)
    {
      const float gcv = misc[0];
#pragma unroll
      for (int rr = 0; rr < 2; ++rr)
#pragma unroll
        for (int e = 0; e < 8; ++e) Sa[rr][e] *= gcv;
#pragma unroll
      for (int ks = 0; ks < CH / 4; ++ks) {
        const uint2 a0 = pf_gch6_l128(Kh, ks * 4 + l4, 16 * w + 4 * hi);
        const uint2 a1 = pf_gch6_l128(Kh, ks * 4 + l4, 16 * w + 8 + 4 * hi);
        const uint2 b = pf_gch6_l32(Udh, ks * 4 + l4, qp * 8 + 4 * hi);
        pf_gch6_mma_col_row(Sa[0], a0, b);
        pf_gch6_mma_col_row(Sa[1], a1, b);
      }
#pragma unroll
      for (int rr = 0; rr < 2; ++rr)
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          const int d_i = 16 * w + 8 * rr + crow + 2 * ((e >> 1) & 1);
          const int vl = 8 * qp + ccol + 4 * (e >> 2);
          *reinterpret_cast<__half2*>(S0h + pf_gch6_a32(d_i, vl)) = pf_gch6_cvt2(Sa[rr][e], Sa[rr][e + 1], fl, 2u);
        }
    }
#endif
    __syncthreads();
  }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
  for (int rr = 0; rr < 2; ++rr)
#pragma unroll
    for (int pp = 0; pp < 2; ++pp)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int d_i = 16 * w + 8 * rr + g_m, vl = 16 * pp + 8 * hh + 2 * t_m;
        const float s0 = Sa_p[rr].m[pp][2 * hh], s1 = Sa_p[rr].m[pp][2 * hh + 1];
        if (!(fabsf(s0) <= 65504.0f) || !(fabsf(s1) <= 65504.0f)) fl |= kPfFlagGdnOverflow;
        *reinterpret_cast<float2*>(S + d_i * S_ + v_off + vl) = make_float2(s0, s1);
      }
#else
#pragma unroll
  for (int rr = 0; rr < 2; ++rr)
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      const int d_i = 16 * w + 8 * rr + crow + 2 * ((e >> 1) & 1);
      const int vl = 8 * qp + ccol + 4 * (e >> 2);
      if (!(fabsf(Sa[rr][e]) <= 65504.0f) || !(fabsf(Sa[rr][e + 1]) <= 65504.0f)) fl |= kPfFlagGdnOverflow;
      *reinterpret_cast<float2*>(S + d_i * S_ + v_off + vl) = make_float2(Sa[rr][e], Sa[rr][e + 1]);
    }
#endif
  if (fl && flag != nullptr) atomicOr(flag, kPfFlagGdnOverflow);
}

__global__ void __launch_bounds__(256, 1) pf_gdn_gch6_tpep_kernel(
    const PfGroup* groups, const RequestSlot* slots, Pools p, int gl,
    const float* conv_out, const float* a_in, const float* b_in,
    const float* A, const float* dt_bias, Dims d, float* o_out,
    int gch_min, unsigned* flag) {
  pf_gdn_gch6_impl<4, 12, 2560>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
}

__global__ void __launch_bounds__(256, 1) pf_gdn_gch_compact_tpep_kernel(
    const PfGroup* groups, const RequestSlot* slots, Pools p, int gl,
    const float* conv_out, const float* a_in, const float* b_in,
    const float* A, const float* dt_bias, Dims d, float* o_out,
    int gch_min, unsigned* flag) {
  pf_gdn_gch_compact_impl<4, 12, 2560>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
}

// =================================================================================================
// 3. QSA Tensor-Core Attention for G = 6 (Flash-Next TP-4) and G = 4 (Qwen4 1x / TP-4)
//    All 8 warps active in BOTH Q*K^T (rb splits K-dim 32+32 -> part[8]) AND P*V (rb splits nt=0,1)!
//    Union { k, vt } shrinks SMEM <= 31.9 KB (<= 27.6 KB for G=4) -> 3 CTAs/SM on V100!
// =================================================================================================
template <int G>
struct PfAttnSmemGF16 {
  __half qh[G][kPfAttnQRow];             // 3,168 B (G=6), 2,112 B (G=4)
  union {
    __half k[kPfAttnCh][kPfAttnKRow];    // 16,640 B
    __half vt[kPfAttnHd][34];            // 17,408 B (68 B stride -> bank-conflict-minimized STS.32)
  } kv;
  float part[8][G][kPfAttnCh + 4];       // 6,912 B (G=6), 4,608 B (G=4)
  __half sh[8][kPfAttnCh + 8];           // 640 B (80 B stride -> bank-conflict-free uint4 LDS)
  float qmax[8], alpha[8], lsum[8], mrow[8];  // 128 B
};
using PfAttnSmemG6F16 = PfAttnSmemGF16<6>;
using PfAttnSmemG4F16 = PfAttnSmemGF16<4>;
static_assert(sizeof(PfAttnSmemG6F16) <= 32768, "PfAttnSmemG6F16 must fit <= 32 KB for 3 CTAs/SM on V100");
static_assert(sizeof(PfAttnSmemG4F16) <= 32768, "PfAttnSmemG4F16 must fit <= 32 KB for 3 CTAs/SM on V100");

template <int G>
struct PfAttnSmemG {
  __half qh[G][kPfAttnQRow], ql[G][kPfAttnQRow];  // 6,336 B (G=6), 4,224 B (G=4)
  union {
    __half k[kPfAttnCh][kPfAttnKRow];    // 16,640 B
    __half vt[kPfAttnHd][34];            // 17,408 B
  } kv;
  float part[8][G][kPfAttnCh + 4];       // 6,912 B (G=6), 4,608 B (G=4)
  __half sh[8][kPfAttnCh + 8];           // 640 B
  __half sl[8][kPfAttnCh + 8];           // 640 B
  float qmax[8], alpha[8], lsum[8], mrow[8];  // 128 B
};
using PfAttnSmemG6 = PfAttnSmemG<6>;
using PfAttnSmemG4 = PfAttnSmemG<4>;
static_assert(sizeof(PfAttnSmemG6) <= 32768, "PfAttnSmemG6 must fit <= 32 KB for 3 CTAs/SM on V100");
static_assert(sizeof(PfAttnSmemG4) <= 32768, "PfAttnSmemG4 must fit <= 32 KB for 3 CTAs/SM on V100");

template <int G, vx::KvMode KM = vx::KvMode::F16, bool HILO = true>
__global__ void __launch_bounds__(256, HILO ? 2 : 3) pf_qsa_attn_tc_gn_kernel(
    const WindowHeader* hdr, const Row* rows, const RequestSlot* slots,
    Pools p, int ql, const float* q, const float* qg, const int32_t* sel,
    const int32_t* n_sel, int sel_stride, Dims d, float* att) {
  static_assert(KM == vx::KvMode::F16 || KM == vx::KvMode::Int8 || KM == vx::KvMode::Q4 ||
                    KM == vx::KvMode::K16V8 || KM == vx::KvMode::K8V4,
                "pf_qsa_attn_tc_gn_kernel supports F16, Int8, Q4, K16V8, and K8V4");
  constexpr int HD = kPfAttnHd, CH = kPfAttnCh;
  using SmemT = typename std::conditional<HILO, PfAttnSmemG<G>, PfAttnSmemGF16<G>>::type;
  extern __shared__ __align__(16) unsigned char pf_attn_raw[];
  SmemT& S = *reinterpret_cast<SmemT*>(pf_attn_raw);
  const int r = blockIdx.x, j = blockIdx.y;
  if (r >= hdr->n_rows) return;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int g = warp & 3, rb = warp >> 2;
  const int qp = (lane >> 2) & 3, jj = (lane & 3) + 4 * (lane >> 4);
  const int crow = (lane & 1) + 4 * (lane >> 4), ccol = lane & 2;
  const int h0 = j * G;
  const RequestSlot rs = slots[rows[r].req];
  const int n = n_sel[r];
  const int32_t* tok = sel + static_cast<int64_t>(r) * sel_stride;
  const int32_t* bt = p.block_table + rs.kv_table + ql * d.max_pages;
  const int64_t base_off = kv_index(d, p, ql, 0, 0, j);
  const int64_t base_off_ram = kv_base_ram(d, p, ql, j);
  const int64_t sstep = static_cast<int64_t>(d.kv_heads) * HD;
  const int pmask = d.page - 1;
  const bool p2 = (d.page > 0) && ((d.page & pmask) == 0);
  const int pshift = p2 ? (__ffs(d.page) - 1) : 0;

  uint4 pk[4], pv[4];
  const int sg = lane >> 3, sl = lane & 7;
  auto load = [&](int c0) {
    const int c = warp * 4 + sg, ci = c0 + c;
    const bool valid = (ci < n);
    long long row_base = 0;
    if (sl == 0 && valid) {
      const int ti = tok[ci];
      const int pg = p2 ? (ti >> pshift) : (ti / d.page);
      const int rem = p2 ? (ti & pmask) : (ti % d.page);
      const int page_id = page_of(bt[pg]);
      const bool rm = p.is_ram_page(page_id);
      const int tier_pid = rm ? (page_id - static_cast<int>(p.vram_pages_stride())) : page_id;
      const long long rb = static_cast<long long>(tier_pid * d.page + rem) * static_cast<long long>(sstep);
      row_base = rm ? ~rb : rb;
    }
    row_base = __shfl_sync(0xffffffffu, row_base, sg * 8);
#pragma unroll
    for (int u = 0; u < 4; ++u) pk[u] = make_uint4(0u, 0u, 0u, 0u), pv[u] = make_uint4(0u, 0u, 0u, 0u);
    if (valid) {
      const bool is_ram = (p.k_ram != nullptr) && (row_base < 0);
      const int64_t rb_dec = is_ram ? static_cast<int64_t>(~row_base) : static_cast<int64_t>(row_base);
      const int64_t e0 = (is_ram ? base_off_ram : base_off) + rb_dec + sl * 8;
      if constexpr (KvTypes<KM>::k_is_int8) {
#pragma unroll
        for (int u = 0; u < 4; ++u) pk[u] = kvq8_half8(p.k_tier_as<const int8_t>(is_ram), p.k_scale_tier(is_ram), e0 + 64 * u);
      } else if constexpr (KvTypes<KM>::k_is_q4) {
#pragma unroll
        for (int u = 0; u < 4; ++u) pk[u] = kvq4_half8(p.k_tier_as<const uint8_t>(is_ram), p.k_scale_u8_tier(is_ram), e0 + 64 * u);
      } else {
        const uint4* kp = reinterpret_cast<const uint4*>(p.k_tier_as<const __half>(is_ram) + e0);
#pragma unroll
        for (int u = 0; u < 4; ++u) pk[u] = __ldg(kp + 8 * u);
      }
      if constexpr (KvTypes<KM>::v_is_int8) {
#pragma unroll
        for (int u = 0; u < 4; ++u) pv[u] = kvq8_half8(p.v_tier_as<const int8_t>(is_ram), p.v_scale_tier(is_ram), e0 + 64 * u);
      } else if constexpr (KvTypes<KM>::v_is_q4) {
#pragma unroll
        for (int u = 0; u < 4; ++u) pv[u] = kvq4_half8(p.v_tier_as<const uint8_t>(is_ram), p.v_scale_u8_tier(is_ram), e0 + 64 * u);
      } else {
        const uint4* vp = reinterpret_cast<const uint4*>(p.v_tier_as<const __half>(is_ram) + e0);
#pragma unroll
        for (int u = 0; u < 4; ++u) pv[u] = __ldg(vp + 8 * u);
      }
    }
  };
  auto store_k = [&]() {
    const int c = warp * 4 + sg;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      uint2* kd = reinterpret_cast<uint2*>(&S.kv.k[c][u * 64 + sl * 8]);
      kd[0] = make_uint2(pk[u].x, pk[u].y), kd[1] = make_uint2(pk[u].z, pk[u].w);
    }
  };
  auto store_v = [&]() {
    const int odd = sg & 1;
    const int c_col = warp * 4 + (sg & ~1);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const uint32_t w4[4] = {pv[u].x, pv[u].y, pv[u].z, pv[u].w};
      const int d0 = u * 64 + sl * 8;
#pragma unroll
      for (int q4 = 0; q4 < 4; ++q4) {
        const uint32_t mine = odd ? (w4[q4] >> 16) : (w4[q4] & 0xffffu);
        const uint32_t send = odd ? (w4[q4] & 0xffffu) : (w4[q4] >> 16);
        const uint32_t got = __shfl_xor_sync(0xffffffffu, send, 8);
        const uint32_t packed = odd ? ((mine << 16) | got) : ((got << 16) | mine);
        *reinterpret_cast<uint32_t*>(&S.kv.vt[d0 + 2 * q4 + odd][c_col]) = packed;
      }
    }
  };
  if (n > 0) load(0);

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
  for (int i = t; i < G * HD; i += 256) {
    const int h = i / HD, dd = i % HD;
    const float x = qr[static_cast<int64_t>(h) * HD + dd] * qup;
    const __half hi = __float2half_rn(x);
    S.qh[h][dd] = hi;
    if constexpr (HILO) S.ql[h][dd] = __float2half_rn(x - __half2float(hi));
  }
  if (t < 8) S.mrow[t] = -INFINITY, S.lsum[t] = 0.f;

  // Each warp (g, rb) owns ONE output dim tile nt = rb (half the registers, 3 CTAs/SM for both 1-limb and HILO!)
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;

  for (int c0 = 0; c0 < n; c0 += CH) {
    const int nh = min(CH, n - c0);
    __syncthreads();
    store_k();
    __syncthreads();
    {
      // All 8 warps compute Q*K^T: warp (g, rb) handles 32 K-dims [g*64 + rb*32, +32)
      PfAcc acch, accl;
      pf_acc_zero(acch);
      if constexpr (HILO) pf_acc_zero(accl);
      const int cb = 4 * jj + qp;
      const int d_base = g * 64 + rb * 32;
#pragma unroll
      for (int ks2 = 0; ks2 < 4; ++ks2) {
        const int d0 = d_base + ks2 * 8;
        const uint2 kb0 = *reinterpret_cast<const uint2*>(&S.kv.k[cb][d0]);
        const uint2 kb1 = *reinterpret_cast<const uint2*>(&S.kv.k[cb][d0 + 4]);
        const uint4 ah = (jj < G) ? *reinterpret_cast<const uint4*>(&S.qh[jj][d0]) : make_uint4(0u, 0u, 0u, 0u);
        pf_mma_k8_acc(acch, ah.x, ah.y, ah.z, ah.w, kb0.x, kb0.y, kb1.x, kb1.y);
        if constexpr (HILO) {
          const uint4 al = (jj < G) ? *reinterpret_cast<const uint4*>(&S.ql[jj][d0]) : make_uint4(0u, 0u, 0u, 0u);
          pf_mma_k8_acc(accl, al.x, al.y, al.z, al.w, kb0.x, kb0.y, kb1.x, kb1.y);
        }
      }
      float th[8], tl[8];
      pf_mma_unpack(th, acch);
      if constexpr (HILO) pf_mma_unpack(tl, accl);
      const int pslot = g * 2 + rb;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = crow + 2 * ((i >> 1) & 1);
        const int cell = 4 * (ccol + 4 * (i >> 2) + (i & 1)) + qp;
        if (row < G) S.part[pslot][row][cell] = HILO ? (th[i] + tl[i]) : th[i];
      }
    }
    __syncthreads();
    store_v();
    if (c0 + CH < n) load(c0 + CH);
    if (t < 64) {
      const int rr = t >> 3, sub = t & 7;
      const int rr_safe = rr < G ? rr : 0;
      float x[4], mx = -INFINITY;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int c = sub * 4 + e;
        const float p0 = S.part[0][rr_safe][c] + S.part[1][rr_safe][c];
        const float p1 = S.part[2][rr_safe][c] + S.part[3][rr_safe][c];
        const float p2 = S.part[4][rr_safe][c] + S.part[5][rr_safe][c];
        const float p3 = S.part[6][rr_safe][c] + S.part[7][rr_safe][c];
        const float s4 = ((p0 + p1) + p2) + p3;
        x[e] = (rr < G && c < nh) ? s4 * qdown : -INFINITY;
        mx = fmaxf(mx, x[e]);
      }
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      const float m_old = S.mrow[rr], m_new = fmaxf(m_old, mx);
      float sum = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float v = (rr < G && x[e] != -INFINITY) ? exp2f(x[e] - m_new) : 0.f;
        const float pv14 = v * 16384.f;
        const __half ph = __float2half_rn(pv14);
        S.sh[rr][sub * 4 + e] = ph;
        if constexpr (HILO) S.sl[rr][sub * 4 + e] = __float2half_rn(pv14 - __half2float(ph));
        sum += v;
      }
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
      __syncwarp();
      if (sub == 0) {
        const float a = (rr < G && m_old != -INFINITY) ? exp2f(m_old - m_new) : 0.f;
        S.alpha[rr] = a;
        S.lsum[rr] = fmaf(S.lsum[rr], a, sum);
        S.mrow[rr] = m_new;
      }
    }
    __syncthreads();
    {
      // All 8 warps compute P*V using pre-converted FP16 S.sh (and S.sl in HILO): 1x uint4 LDS, 0 redundant conversions!
      PfAcc acc_vh, acc_vl;
      pf_acc_zero(acc_vh);
      if constexpr (HILO) pf_acc_zero(acc_vl);
      const int dd = g * 64 + 32 * rb + 8 * qp + jj;
#pragma unroll
      for (int ks2 = 0; ks2 < CH / 8; ++ks2) {
        const int c0k = ks2 * 8;
        const uint4 ah = *reinterpret_cast<const uint4*>(&S.sh[jj][c0k]);
        const uint32_t* vr = reinterpret_cast<const uint32_t*>(&S.kv.vt[dd][c0k]);
        const uint32_t b0 = vr[0], b1 = vr[1], b2 = vr[2], b3 = vr[3];
        pf_mma_k8_acc(acc_vh, ah.x, ah.y, ah.z, ah.w, b0, b1, b2, b3);
        if constexpr (HILO) {
          const uint4 al = *reinterpret_cast<const uint4*>(&S.sl[jj][c0k]);
          pf_mma_k8_acc(acc_vl, al.x, al.y, al.z, al.w, b0, b1, b2, b3);
        }
      }
      const float a0 = S.alpha[crow], a1 = S.alpha[crow + 2];
      float vh[8], vl[8];
      pf_mma_unpack(vh, acc_vh);
      if constexpr (HILO) pf_mma_unpack(vl, acc_vl);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        acc[i] = fmaf(acc[i], (i & 2) ? a1 : a0, (HILO ? (vh[i] + vl[i]) : vh[i]) * (1.f / 16384.f));
    }
  }
  __syncthreads();
#pragma unroll
  for (int hrow = 0; hrow < 2; ++hrow) {
    const int row = crow + 2 * hrow;
    if (row >= G) continue;
    const float l = S.lsum[row];
    const float inv = l > 0.f ? 1.f / l : 0.f;
    const int h = h0 + row;
    const float* gate = qg + static_cast<int64_t>(r) * d.q_heads * HD * 2 + static_cast<int64_t>(h) * 2 * HD + HD;
    float* out = att + static_cast<int64_t>(r) * d.q_heads * HD + static_cast<int64_t>(h) * HD;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int i = hh * 4 + hrow * 2;
      const int dd = g * 64 + 32 * rb + 8 * qp + ccol + 4 * hh;
      out[dd] = acc[i] * inv * sigmoid_f(gate[dd]);
      out[dd + 1] = acc[i + 1] * inv * sigmoid_f(gate[dd + 1]);
    }
  }
}

// =================================================================================================
// 4. 3-Way Bucketed EP-filtered MoE Routing Plan + Vectorized Dynamic silu_mul & prep_x
//    Buckets inside tiles[0 .. n_tiles[0]):
//      Bucket 0 (1..8   tok, NB=1): [0,          n_tiles[2])
//      Bucket 1 (9..16  tok, NB=2): [n_tiles[2], n_tiles[3])
//      Bucket 2 (17..32 tok, NB=4): [n_tiles[3], n_tiles[0])
//      n_tiles[1] = npos, n_tiles[4] = kPfTpBucketMagic ('TPEP')
// =================================================================================================
__global__ void pf_tpep_moe_hist_kernel(const int32_t* chosen, int n_cells, int ep_lo, int ep_hi, int32_t* cnt) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n_cells) return;
  const int e = chosen[c];
  if (e >= ep_lo && e < ep_hi) atomicAdd(cnt + (e - ep_lo), 1);
}

__global__ void __launch_bounds__(512) pf_tpep_moe_plan_kernel(
    int32_t* cnt, const uint64_t* eptr, int32_t* off, int32_t* fill,
    PfTile* tiles, int32_t* n_tiles, unsigned long long* route, int ep_lo, int n_local,
    unsigned int* flags, int32_t* order) {
  __shared__ int ws_c[16], ws_t0[16], ws_t1[16], ws_t2[16];
  __shared__ int s_tot0, s_tot1;
  const int le = threadIdx.x, lane = le & 31, w = le >> 5;
  const int nw = blockDim.x >> 5;
  const int c = le < n_local ? cnt[le] : 0;
  const int c8 = (c + 7) & ~7;
  const int n_full = c / kPfTok;
  const int rem = c - n_full * kPfTok;
  const int t0 = (rem >= 1 && rem <= 8) ? 1 : 0;
  const int t1 = (rem >= 9 && rem <= 16) ? 1 : 0;
  const int t2 = n_full + ((rem >= 17) ? 1 : 0);

  int ic = c8, i0 = t0, i1 = t1, i2 = t2;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int yc = __shfl_up_sync(0xffffffffu, ic, o);
    const int y0 = __shfl_up_sync(0xffffffffu, i0, o);
    const int y1 = __shfl_up_sync(0xffffffffu, i1, o);
    const int y2 = __shfl_up_sync(0xffffffffu, i2, o);
    if (lane >= o) ic += yc, i0 += y0, i1 += y1, i2 += y2;
  }
  if (lane == 31) ws_c[w] = ic, ws_t0[w] = i0, ws_t1[w] = i1, ws_t2[w] = i2;
  __syncthreads();

  int bc = 0, b0 = 0, b1 = 0, b2 = 0;
  for (int k = 0; k < w; ++k) bc += ws_c[k], b0 += ws_t0[k], b1 += ws_t1[k], b2 += ws_t2[k];
  if (le == blockDim.x - 1) {
    const int tot0 = b0 + i0;
    const int tot1 = b1 + i1;
    const int tot2 = b2 + i2;
    s_tot0 = tot2;
    s_tot1 = tot1;
    n_tiles[0] = tot0 + tot1 + tot2;
    n_tiles[1] = bc + ic;
    n_tiles[2] = tot2;         // end of large (17..32)
    n_tiles[3] = tot2 + tot1;  // end of medium (9..16)
    n_tiles[4] = kPfTpBucketMagic;
  }
  __syncthreads();

  // LPT (Longest-Processing-Time first) order: large (17..32) first, medium (9..16), small (1..8) last
  const int oc = bc + ic - c8;
  const int o2 = b2 + i2 - t2;
  const int o1 = s_tot0 + b1 + i1 - t1;
  const int o0 = s_tot0 + s_tot1 + b0 + i0 - t0;

  if (le < n_local) {
    off[le] = oc;
    fill[le] = 0;
    if (c > 0) {
      const int ge = ep_lo + le;
      const uint64_t wp = eptr[ge];
      if (wp == 0 && flags) atomicOr(flags, 2u);
      for (int t = 0; t < n_full; ++t) tiles[o2 + t] = PfTile{wp, oc + kPfTok * t, kPfTok};
      if (rem > 0) {
        const PfTile rtile{wp, oc + kPfTok * n_full, rem};
        if (rem <= 8) tiles[o0] = rtile;
        else if (rem <= 16) tiles[o1] = rtile;
        else tiles[o2 + n_full] = rtile;
      }
      route[ge] += static_cast<unsigned long long>(c);
      for (int i = c; i < c8; ++i) order[oc + i] = -1;
    }
    cnt[le] = 0;
  }
  (void)nw;
}

__global__ void __launch_bounds__(512) pf_tpep_moe_plan_t64_kernel(
    int32_t* cnt, const uint64_t* eptr, int32_t* off, int32_t* fill,
    PfTile* tiles, int32_t* n_tiles, unsigned long long* route, int ep_lo, int n_local,
    unsigned int* flags, int32_t* order) {
  constexpr int kTok64 = 64;
  __shared__ int ws_c[16], ws_t0[16], ws_t1[16], ws_t2[16];
  __shared__ int s_tot0, s_tot1;
  const int le = threadIdx.x, lane = le & 31, w = le >> 5;
  const int c = le < n_local ? cnt[le] : 0;
  const int c8 = (c + 7) & ~7;
  const int n_full = c / kTok64;
  const int rem = c - n_full * kTok64;
  const int t0 = (rem >= 1 && rem <= 16) ? 1 : 0;
  const int t1 = (rem >= 17 && rem <= 32) ? 1 : 0;
  const int t2 = n_full + ((rem >= 33) ? 1 : 0);

  int ic = c8, i0 = t0, i1 = t1, i2 = t2;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int yc = __shfl_up_sync(0xffffffffu, ic, o);
    const int y0 = __shfl_up_sync(0xffffffffu, i0, o);
    const int y1 = __shfl_up_sync(0xffffffffu, i1, o);
    const int y2 = __shfl_up_sync(0xffffffffu, i2, o);
    if (lane >= o) ic += yc, i0 += y0, i1 += y1, i2 += y2;
  }
  if (lane == 31) ws_c[w] = ic, ws_t0[w] = i0, ws_t1[w] = i1, ws_t2[w] = i2;
  __syncthreads();

  int bc = 0, b0 = 0, b1 = 0, b2 = 0;
  for (int k = 0; k < w; ++k) bc += ws_c[k], b0 += ws_t0[k], b1 += ws_t1[k], b2 += ws_t2[k];
  if (le == blockDim.x - 1) {
    const int tot0 = b0 + i0;
    const int tot1 = b1 + i1;
    const int tot2 = b2 + i2;
    s_tot0 = tot2;
    s_tot1 = tot1;
    n_tiles[0] = tot0 + tot1 + tot2;
    n_tiles[1] = bc + ic;
    n_tiles[2] = tot2;         // end of large (33..64)
    n_tiles[3] = tot2 + tot1;  // end of medium (17..32)
    n_tiles[4] = kPfTpBucketMagic;
  }
  __syncthreads();

  // LPT order: large (33..64) first, medium (17..32), small (1..16) last
  const int oc = bc + ic - c8;
  const int o2 = b2 + i2 - t2;
  const int o1 = s_tot0 + b1 + i1 - t1;
  const int o0 = s_tot0 + s_tot1 + b0 + i0 - t0;

  if (le < n_local) {
    off[le] = oc;
    fill[le] = 0;
    if (c > 0) {
      const int ge = ep_lo + le;
      const uint64_t wp = eptr[ge];
      if (wp == 0 && flags) atomicOr(flags, 2u);
      for (int t = 0; t < n_full; ++t) tiles[o2 + t] = PfTile{wp, oc + kTok64 * t, kTok64};
      if (rem > 0) {
        const PfTile rtile{wp, oc + kTok64 * n_full, rem};
        if (rem <= 16) tiles[o0] = rtile;
        else if (rem <= 32) tiles[o1] = rtile;
        else tiles[o2 + n_full] = rtile;
      }
      route[ge] += static_cast<unsigned long long>(c);
      for (int i = c; i < c8; ++i) order[oc + i] = -1;
    }
    cnt[le] = 0;
  }
}

__global__ void pf_tpep_split_t64_to_t32_kernel(
    const PfTile* src, const int32_t* n_src, PfTile* dst, int32_t* n_dst, int cap) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const int n = n_src[0];
  int out = 0;
  for (int i = 0; i < n; ++i) {
    const PfTile tl = src[i];
    if (tl.n <= 32) {
      if (out < cap) dst[out++] = tl;
    } else {
      if (out < cap) dst[out++] = PfTile{tl.w, tl.first, 32};
      if (out < cap) dst[out++] = PfTile{tl.w, tl.first + 32, tl.n - 32};
    }
  }
  n_dst[0] = out;
  n_dst[1] = n_src[1];
}

__global__ void pf_tpep_moe_scatter_kernel(const int32_t* chosen, int n_cells, int ep_lo, int ep_hi,
                                           const int32_t* off, int32_t* fill, int32_t* order) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n_cells) return;
  const int e = chosen[c];
  if (e >= ep_lo && e < ep_hi) {
    const int le = e - ep_lo;
    order[off[le] + atomicAdd(fill + le, 1)] = c;
  }
}

__global__ void __launch_bounds__(256) pf_tpep_silu_mul_dyn_f4_kernel(
    const float* g, const float* u, int ff4, float* h, const int32_t* n_tiles, const int32_t* order) {
  const int npos = n_tiles[1];
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (i4 >= ff4) return;
  const float4* g4 = reinterpret_cast<const float4*>(g);
  const float4* u4 = reinterpret_cast<const float4*>(u);
  float4* h4 = reinterpret_cast<float4*>(h);
  for (int r = blockIdx.y; r < npos; r += gridDim.y) {
    if (order && order[r] < 0) continue;
    const int64_t k = static_cast<int64_t>(r) * ff4 + i4;
    const float4 gv = g4[k], uv = u4[k];
    h4[k] = make_float4(silu_f(gv.x) * uv.x, silu_f(gv.y) * uv.y, silu_f(gv.z) * uv.z, silu_f(gv.w) * uv.w);
  }
}

__global__ void __launch_bounds__(256) pf_tpep_silu_mul_dyn_kernel(
    const float* g, const float* u, int ff, float* h, const int32_t* n_tiles, const int32_t* order) {
  const int npos = n_tiles[1];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= ff) return;
  for (int r = blockIdx.y; r < npos; r += gridDim.y) {
    if (order && order[r] < 0) continue;
    const int64_t k = static_cast<int64_t>(r) * ff + i;
    h[k] = silu_f(g[k]) * u[k];
  }
}

__global__ void __launch_bounds__(128) pf_tpep_prep_x_dyn_kernel(
    const float* x, int K, const int32_t* n_tiles, const int32_t* order,
    __half* xh, __half* xl, float* xs, float* xsum) {
  __shared__ float sh[4];
  const int t = blockIdx.x;
  if (t >= n_tiles[1]) return;
  if (order && order[t] < 0) {
    if (threadIdx.x == 0) xs[t] = 0.f;
    return;
  }
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* row = x + static_cast<int64_t>(t) * K;
  const float4* row4 = reinterpret_cast<const float4*>(row);
  const int K4 = K >> 2;
  float mx = 0.f;
  for (int i = tid; i < K4; i += 128) {
    const float4 v = row4[i];
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if (lane == 0) sh[warp] = mx;
  __syncthreads();
  if (tid < 4) mx = sh[tid];
  if (warp == 0) {
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    if (lane == 0) sh[0] = mx;
  }
  __syncthreads();
  mx = sh[0];
  int e = 0;
  float sc = 1.f, inv = 1.f;
  if (mx > 0.f && isfinite(mx)) {
    frexpf(mx, &e);
    const int shf = max(-110, min(110, 14 - e));
    inv = ldexpf(1.f, shf);
    sc = ldexpf(1.f, -shf);
  }
  if (tid == 0) xs[t] = sc;
  const int64_t row_base = static_cast<int64_t>(t & ~7) * K + static_cast<int64_t>(t & 7) * 8;
  for (int g = warp; g < K / 32; g += 4) {
    const int k = g * 32 + lane;
    const float v = row[k] * inv;
    const __half h = __float2half_rn(v);
    const int64_t at = row_base + static_cast<int64_t>(k >> 3) * 64 + (k & 7);
    xh[at] = h;
    if (xl) xl[at] = pf_flush(v - __half2float(h));
    float s = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) xsum[static_cast<int64_t>(t) * (K / 32) + g] = s;
  }
}

// =================================================================================================
// 5. Zero-incast Parallel-Load NVLink P2P AllReduce (Direct-Pull & 1-peer/CTA Full-Mesh RS+AG)
// =================================================================================================
__global__ void __launch_bounds__(32) pf_tpep_barrier_kernel(PfTpEpView view, int slot, uint64_t seq) {
  const int tid = threadIdx.x;
  const int rank = view.rank, world = view.world;
  const bool host = view.host_mode != 0;
  __threadfence_system();
  __syncwarp();
  if (host) {
    if (tid == 0) {
      uint64_t* pf = view.peer_flag[rank] + (static_cast<size_t>(slot) * world + rank) * kPfTpFlagStride64;
      pf_tp_st_vol64(pf, seq);
    }
  } else if (tid < world && tid != rank) {
    uint64_t* pf = view.peer_flag[tid] + (static_cast<size_t>(slot) * world + rank) * kPfTpFlagStride64;
    pf_tp_st_vol64(pf, seq);
  }
  if (tid < world && tid != rank) {
    const uint64_t* mf = view.peer_flag[rank] + (static_cast<size_t>(slot) * world + tid) * kPfTpFlagStride64;
    const unsigned long long t_end = pf_tp_gtime() + kPfTpWaitNs;
    uint32_t spins = 0;
    while (pf_tp_ld_acq_sys64(mf) != seq) {
      if (host) pf_tp_sleep(64);
      else if ((spins & 127u) == 127u) pf_tp_sleep(32);
      if ((++spins & 1023u) == 0 && pf_tp_gtime() > t_end) {
        if (view.local_timeout) atomicExch(view.local_timeout, 1ull);
        break;
      }
    }
  }
  __syncwarp();
}

__global__ void __launch_bounds__(128) pf_tpep_pull_inject_kernel(
    PfTpEpView view, int slot, int n, const float* inj, float* hyper) {
  const int r = blockIdx.y;
  const int h4 = view.H >> 2;
  const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n || idx4 >= h4) return;
  const size_t off4 = static_cast<size_t>(r) * h4 + idx4;
  float4 acc;
  if (view.world == 4) {
    // Issue rotated loads simultaneously (zero NVLink incast), sum in exact 0..3 order
    const int r0 = view.rank;
    const int p1 = (r0 + 1) & 3, p2 = (r0 + 2) & 3, p3 = (r0 + 3) & 3;
    float4 v[4];
    v[r0] = view.host_mode ? pf_tp_ld_cv4(reinterpret_cast<const float4*>(view.peer_ybuf[r0][slot]) + off4)
                           : *(reinterpret_cast<const float4*>(view.peer_ybuf[r0][slot]) + off4);
    v[p1] = pf_tp_ld_cv4(reinterpret_cast<const float4*>(view.peer_ybuf[p1][slot]) + off4);
    v[p2] = pf_tp_ld_cv4(reinterpret_cast<const float4*>(view.peer_ybuf[p2][slot]) + off4);
    v[p3] = pf_tp_ld_cv4(reinterpret_cast<const float4*>(view.peer_ybuf[p3][slot]) + off4);
    acc.x = ((v[0].x + v[1].x) + v[2].x) + v[3].x;
    acc.y = ((v[0].y + v[1].y) + v[2].y) + v[3].y;
    acc.z = ((v[0].z + v[1].z) + v[2].z) + v[3].z;
    acc.w = ((v[0].w + v[1].w) + v[2].w) + v[3].w;
  } else {
    acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < view.world; ++p) {
      const float4* src = reinterpret_cast<const float4*>(view.peer_ybuf[p][slot]) + off4;
      const float4 v = (p == view.rank && !view.host_mode) ? *src : pf_tp_ld_cv4(src);
      acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
  }
  float4* hyp4 = reinterpret_cast<float4*>(hyper + static_cast<size_t>(r) * view.HC * view.H);
  for (int sc = 0; sc < view.HC; ++sc) {
    const float g = inj[static_cast<size_t>(r) * view.HC + sc];
    float4* hp = hyp4 + static_cast<size_t>(sc) * h4 + idx4;
    float4 hv = *hp;
    hv.x = fmaf(acc.x, g, hv.x);
    hv.y = fmaf(acc.y, g, hv.y);
    hv.z = fmaf(acc.z, g, hv.z);
    hv.w = fmaf(acc.w, g, hv.w);
    *hp = hv;
  }
}

__global__ void __launch_bounds__(160) pf_tpep_rs_kernel(PfTpEpView view, int slot, int n) {
  const int r = blockIdx.y;
  const int h4 = view.H >> 2;
  const int slice4 = h4 / view.world;
  const int local4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n || local4 >= slice4) return;
  const int idx4 = view.rank * slice4 + local4;
  const size_t src_off4 = static_cast<size_t>(r) * h4 + idx4;
  float4 acc;
  if (view.world == 4) {
    const int r0 = view.rank;
    const int p1 = (r0 + 1) & 3, p2 = (r0 + 2) & 3, p3 = (r0 + 3) & 3;
    float4 v[4];
    v[r0] = view.host_mode ? pf_tp_ld_cv4(reinterpret_cast<const float4*>(view.peer_ybuf[r0][slot]) + src_off4)
                           : *(reinterpret_cast<const float4*>(view.peer_ybuf[r0][slot]) + src_off4);
    v[p1] = pf_tp_ld_cv4(reinterpret_cast<const float4*>(view.peer_ybuf[p1][slot]) + src_off4);
    v[p2] = pf_tp_ld_cv4(reinterpret_cast<const float4*>(view.peer_ybuf[p2][slot]) + src_off4);
    v[p3] = pf_tp_ld_cv4(reinterpret_cast<const float4*>(view.peer_ybuf[p3][slot]) + src_off4);
    acc.x = ((v[0].x + v[1].x) + v[2].x) + v[3].x;
    acc.y = ((v[0].y + v[1].y) + v[2].y) + v[3].y;
    acc.z = ((v[0].z + v[1].z) + v[2].z) + v[3].z;
    acc.w = ((v[0].w + v[1].w) + v[2].w) + v[3].w;
  } else {
    acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < view.world; ++p) {
      const float4* src = reinterpret_cast<const float4*>(view.peer_ybuf[p][slot]) + src_off4;
      const float4 v = (p == view.rank && !view.host_mode) ? *src : pf_tp_ld_cv4(src);
      acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
  }
  float4* dst = reinterpret_cast<float4*>(view.peer_rbuf[view.rank][slot]) + static_cast<size_t>(r) * slice4 + local4;
  *dst = acc;
}

// 1-peer-per-CTA AG+inject: blockIdx.x selects peer owner directly (zero warp divergence across peers)
__global__ void __launch_bounds__(160) pf_tpep_ag_inject_1peer_kernel(
    PfTpEpView view, int slot, int n, const float* inj, float* hyper) {
  const int r = blockIdx.y;
  const int owner = blockIdx.x;
  const int h4 = view.H >> 2;
  const int slice4 = h4 / view.world;
  const int local4 = threadIdx.x;
  if (r >= n || owner >= view.world || local4 >= slice4) return;
  const int idx4 = owner * slice4 + local4;
  const float4* src = reinterpret_cast<const float4*>(view.peer_rbuf[owner][slot]) + static_cast<size_t>(r) * slice4 + local4;
  const float4 acc = (owner == view.rank && !view.host_mode) ? *src : pf_tp_ld_cv4(src);
  float4* hyp4 = reinterpret_cast<float4*>(hyper + static_cast<size_t>(r) * view.HC * view.H);
  for (int sc = 0; sc < view.HC; ++sc) {
    const float g = inj[static_cast<size_t>(r) * view.HC + sc];
    float4* hp = hyp4 + static_cast<size_t>(sc) * h4 + idx4;
    float4 hv = *hp;
    hv.x = fmaf(acc.x, g, hv.x);
    hv.y = fmaf(acc.y, g, hv.y);
    hv.z = fmaf(acc.z, g, hv.z);
    hv.w = fmaf(acc.w, g, hv.w);
    *hp = hv;
  }
}

__global__ void __launch_bounds__(128) pf_tpep_ag_inject_kernel(
    PfTpEpView view, int slot, int n, const float* inj, float* hyper) {
  const int r = blockIdx.y;
  const int h4 = view.H >> 2;
  const int slice4 = h4 / view.world;
  const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n || idx4 >= h4) return;
  const int owner = idx4 / slice4;
  const int local4 = idx4 - owner * slice4;
  const float4* src = reinterpret_cast<const float4*>(view.peer_rbuf[owner][slot]) + static_cast<size_t>(r) * slice4 + local4;
  const float4 acc = (owner == view.rank && !view.host_mode) ? *src : pf_tp_ld_cv4(src);
  float4* hyp4 = reinterpret_cast<float4*>(hyper + static_cast<size_t>(r) * view.HC * view.H);
  for (int sc = 0; sc < view.HC; ++sc) {
    const float g = inj[static_cast<size_t>(r) * view.HC + sc];
    float4* hp = hyp4 + static_cast<size_t>(sc) * h4 + idx4;
    float4 hv = *hp;
    hv.x = fmaf(acc.x, g, hv.x);
    hv.y = fmaf(acc.y, g, hv.y);
    hv.z = fmaf(acc.z, g, hv.z);
    hv.w = fmaf(acc.w, g, hv.w);
    *hp = hv;
  }
}

__global__ void __launch_bounds__(160) pf_tpep_moe_prep_ybuf_f4_kernel(
    unsigned long long* yfx, const float* sg, const float* shared, int add_shared, int h4, int n, float* ybuf) {
  const int r = blockIdx.y;
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n || i4 >= h4) return;
  const int64_t k4 = static_cast<int64_t>(r) * h4 + i4;
  ulonglong2* yfx2 = reinterpret_cast<ulonglong2*>(yfx) + 2 * k4;
  const ulonglong2 f01 = yfx2[0], f23 = yfx2[1];
  yfx2[0] = make_ulonglong2(0ull, 0ull);
  yfx2[1] = make_ulonglong2(0ull, 0ull);
  constexpr float kScale = 1.4551915228366852e-11f;  // 2^-36
  float4 y = make_float4(
      __ll2float_rn(static_cast<long long>(f01.x)) * kScale,
      __ll2float_rn(static_cast<long long>(f01.y)) * kScale,
      __ll2float_rn(static_cast<long long>(f23.x)) * kScale,
      __ll2float_rn(static_cast<long long>(f23.y)) * kScale);
  if (add_shared) {
    const float g = sg[r];
    const float4 sh = reinterpret_cast<const float4*>(shared)[k4];
    y.x = fmaf(g, sh.x, y.x);
    y.y = fmaf(g, sh.y, y.y);
    y.z = fmaf(g, sh.z, y.z);
    y.w = fmaf(g, sh.w, y.w);
  }
  reinterpret_cast<float4*>(ybuf)[k4] = y;
}

__global__ void __launch_bounds__(256) pf_tpep_push_logits_kernel(
    PfTpEpView view, int n, const float* logits_local) {
  const int nrows4 = view.tp_head_nrows >> 2;
  const int vocab4 = view.vocab_full >> 2;
  const int off4 = view.tp_head_off >> 2;
  const size_t total4 = static_cast<size_t>(n) * nrows4;
  const float4* src4 = reinterpret_cast<const float4*>(logits_local);
  float4* dst4 = reinterpret_cast<float4*>(view.term_logits);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total4;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / nrows4);
    const int c4 = static_cast<int>(idx - static_cast<size_t>(r) * nrows4);
    dst4[static_cast<size_t>(r) * vocab4 + off4 + c4] = src4[idx];
  }
}

__global__ void __launch_bounds__(32) pf_tpep_signal_logits_kernel(PfTpEpView view, int lslot, uint64_t seq) {
  if (threadIdx.x != 0) return;
  __threadfence_system();
  uint64_t* pf = view.term_logits_flag + (static_cast<size_t>(lslot) * view.world + view.rank) * kPfTpFlagStride64;
  pf_tp_st_vol64(pf, seq);
}

__global__ void __launch_bounds__(32) pf_tpep_wait_logits_kernel(PfTpEpView view, int lslot, uint64_t seq) {
  const int tid = threadIdx.x;
  const int world = view.world;
  if (tid < world - 1) {
    const uint64_t* mf = view.term_logits_flag + (static_cast<size_t>(lslot) * world + tid) * kPfTpFlagStride64;
    const unsigned long long t_end = pf_tp_gtime() + kPfTpWaitNs;
    uint32_t spins = 0;
    while (pf_tp_ld_acq_sys64(mf) != seq) {
      if (view.host_mode) pf_tp_sleep(64);
      else if ((spins & 127u) == 127u) pf_tp_sleep(32);
      if ((++spins & 1023u) == 0 && pf_tp_gtime() > t_end) {
        if (view.local_timeout) atomicExch(view.local_timeout, 1ull);
        break;
      }
    }
  }
  __syncwarp();
}

// =================================================================================================
// 6. Sequence-Parallel HC Mix, AllGather, ReduceScatter+Inject, and End-of-Pass Hyper AllGather
// =================================================================================================
template <bool FP16_WIRE>
__global__ void __launch_bounds__(160) pf_tpep_hc_mix_sp_kernel(
    const float* __restrict__ mw, const float* __restrict__ normed, int H, int HC, int n_loc,
    float* __restrict__ wire_out, float* __restrict__ fp32_loc_out) {
  const int r = blockIdx.y;
  const int h4 = H >> 2;
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n_loc || i4 >= h4) return;
  const int hch4 = HC * h4;
  const float4* mw4 = reinterpret_cast<const float4*>(mw) + static_cast<size_t>(r) * hch4;
  const float4* nm4 = reinterpret_cast<const float4*>(normed) + static_cast<size_t>(r) * hch4;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int sc = 0; sc < HC; ++sc) {
    const float4 m = mw4[static_cast<size_t>(sc) * h4 + i4];
    const float4 x = nm4[static_cast<size_t>(sc) * h4 + i4];
    acc.x += sigmoid_f(m.x) * x.x;
    acc.y += sigmoid_f(m.y) * x.y;
    acc.z += sigmoid_f(m.z) * x.z;
    acc.w += sigmoid_f(m.w) * x.w;
  }
  const float inv_hc = 1.f / static_cast<float>(HC);
  acc.x *= inv_hc; acc.y *= inv_hc; acc.z *= inv_hc; acc.w *= inv_hc;
  const size_t o4 = static_cast<size_t>(r) * h4 + i4;
  if (fp32_loc_out) reinterpret_cast<float4*>(fp32_loc_out)[o4] = acc;
  if constexpr (FP16_WIRE) {
    const __half2 h0 = __floats2half2_rn(acc.x, acc.y);
    const __half2 h1 = __floats2half2_rn(acc.z, acc.w);
    reinterpret_cast<uint2*>(wire_out)[o4] =
        make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
  } else {
    reinterpret_cast<float4*>(wire_out)[o4] = acc;
  }
}

template <bool FP16_WIRE>
__global__ void __launch_bounds__(160) pf_tpep_ag_mixed_kernel(
    PfTpEpView view, int slot, int n, float* __restrict__ mixed,
    __half* __restrict__ x_hi_out, __half* __restrict__ x_lo_out) {
  const int h4 = view.H >> 2;
  const int peer_idx = static_cast<int>(blockIdx.x) % view.world;
  const int tile_x = static_cast<int>(blockIdx.x) / view.world;
  const int idx4 = tile_x * blockDim.x + threadIdx.x;
  const int lr = blockIdx.y;
  const int p = (view.rank + peer_idx) % view.world;
  int p_lo = 0, p_n = 0;
  pf_tpep_sp_range(p, view.world, n, p_lo, p_n);
  if (lr >= p_n || idx4 >= h4) return;
  const size_t src4 = static_cast<size_t>(lr) * h4 + idx4;
  const size_t dst4 = static_cast<size_t>(p_lo + lr) * h4 + idx4;
  if constexpr (FP16_WIRE) {
    const uint2* sp = reinterpret_cast<const uint2*>(view.peer_ybuf[p][slot]) + src4;
    const uint2 hv = (p == view.rank && !view.host_mode) ? *sp : pf_tp_ld_cv_u2(sp);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
    reinterpret_cast<float4*>(mixed)[dst4] = make_float4(f0.x, f0.y, f1.x, f1.y);
    if (x_hi_out) reinterpret_cast<uint2*>(x_hi_out)[dst4] = hv;
  } else {
    const float4* sp = reinterpret_cast<const float4*>(view.peer_ybuf[p][slot]) + src4;
    const float4 v = (p == view.rank && !view.host_mode) ? *sp : pf_tp_ld_cv4(sp);
    reinterpret_cast<float4*>(mixed)[dst4] = v;
    if (x_hi_out) {
      const __half2 h0 = __floats2half2_rn(v.x, v.y);
      const __half2 h1 = __floats2half2_rn(v.z, v.w);
      reinterpret_cast<uint2*>(x_hi_out)[dst4] =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
      if (x_lo_out) {
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        const __half2 l0 = __floats2half2_rn(v.x - f0.x, v.y - f0.y);
        const __half2 l1 = __floats2half2_rn(v.z - f1.x, v.w - f1.y);
        reinterpret_cast<uint2*>(x_lo_out)[dst4] =
            make_uint2(*reinterpret_cast<const uint32_t*>(&l0), *reinterpret_cast<const uint32_t*>(&l1));
      }
    }
  }
}

__global__ void __launch_bounds__(32) pf_tpep_ag_ffn_meta_kernel(
    PfTpEpView view, int slot, int n, int k_keep,
    int32_t* __restrict__ chosen, float* __restrict__ wts, float* __restrict__ sg) {
  const int p = (view.rank + static_cast<int>(blockIdx.x)) % view.world;
  const int lr = blockIdx.y;
  int p_lo = 0, p_n = 0;
  pf_tpep_sp_range(p, view.world, n, p_lo, p_n);
  if (lr >= p_n) return;
  const size_t rstride = static_cast<size_t>((p_n * k_keep + 31) & ~31);
  const uint32_t* p_ch = reinterpret_cast<const uint32_t*>(view.peer_rbuf[p][slot]);
  const uint32_t* p_wt = reinterpret_cast<const uint32_t*>(view.peer_rbuf[p][slot] + rstride);
  const uint32_t* p_sg = reinterpret_cast<const uint32_t*>(view.peer_rbuf[p][slot] + 2 * rstride);
  const int tid = threadIdx.x;
  for (int i = tid; i < k_keep; i += 32) {
    const size_t sidx = static_cast<size_t>(lr) * k_keep + i;
    const size_t didx = static_cast<size_t>(p_lo + lr) * k_keep + i;
    const uint32_t ch = (p == view.rank && !view.host_mode) ? p_ch[sidx] : pf_tp_ld_cv_u32(p_ch + sidx);
    const uint32_t wt = (p == view.rank && !view.host_mode) ? p_wt[sidx] : pf_tp_ld_cv_u32(p_wt + sidx);
    chosen[didx] = static_cast<int32_t>(ch);
    wts[didx] = __uint_as_float(wt);
  }
  if (tid == 0) {
    const uint32_t sgv = (p == view.rank && !view.host_mode) ? p_sg[lr] : pf_tp_ld_cv_u32(p_sg + lr);
    sg[p_lo + lr] = __uint_as_float(sgv);
  }
}

template <bool FP16_WIRE>
__global__ void __launch_bounds__(160) pf_tpep_rs_inject_kernel(
    PfTpEpView view, int slot, int n, int r_lo, int n_loc,
    const float* __restrict__ inj_loc, float* __restrict__ hy) {
  const int lr = blockIdx.y;
  const int h4 = view.H >> 2;
  const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (lr >= n_loc || idx4 >= h4) return;
  const int gr = r_lo + lr;
  const size_t off4 = static_cast<size_t>(gr) * h4 + idx4;
  float4 acc;
  auto load_peer = [&](int p) -> float4 {
    if constexpr (FP16_WIRE) {
      const uint2* sp = reinterpret_cast<const uint2*>(view.peer_ybuf[p][slot]) + off4;
      const uint2 hv = (p == view.rank && !view.host_mode) ? *sp : pf_tp_ld_cv_u2(sp);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
      return make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
      const float4* sp = reinterpret_cast<const float4*>(view.peer_ybuf[p][slot]) + off4;
      return (p == view.rank && !view.host_mode) ? *sp : pf_tp_ld_cv4(sp);
    }
  };
  if (view.world == 4) {
    const int r0 = view.rank;
    const int p1 = (r0 + 1) & 3, p2 = (r0 + 2) & 3, p3 = (r0 + 3) & 3;
    float4 v[4];
    if constexpr (FP16_WIRE) {
      v[p1] = load_peer(p1);
      v[p2] = load_peer(p2);
      v[p3] = load_peer(p3);
      v[r0] = load_peer(r0);
    } else {
      v[r0] = load_peer(r0);
      v[p1] = load_peer(p1);
      v[p2] = load_peer(p2);
      v[p3] = load_peer(p3);
    }
    acc.x = ((v[0].x + v[1].x) + v[2].x) + v[3].x;
    acc.y = ((v[0].y + v[1].y) + v[2].y) + v[3].y;
    acc.z = ((v[0].z + v[1].z) + v[2].z) + v[3].z;
    acc.w = ((v[0].w + v[1].w) + v[2].w) + v[3].w;
  } else {
    acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < view.world; ++p) {
      const float4 v = load_peer(p);
      acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
  }
  float4* hyp4 = reinterpret_cast<float4*>(hy + static_cast<size_t>(gr) * view.HC * view.H);
  for (int sc = 0; sc < view.HC; ++sc) {
    const float g = inj_loc[static_cast<size_t>(lr) * view.HC + sc];
    float4* hp = hyp4 + static_cast<size_t>(sc) * h4 + idx4;
    float4 hv = *hp;
    hv.x = fmaf(acc.x, g, hv.x);
    hv.y = fmaf(acc.y, g, hv.y);
    hv.z = fmaf(acc.z, g, hv.z);
    hv.w = fmaf(acc.w, g, hv.w);
    *hp = hv;
  }
}

__global__ void __launch_bounds__(160) pf_tpep_moe_prep_ybuf_f16_kernel(
    unsigned long long* yfx, const float* sg, const float* shared, int add_shared, int h4, int n, float* ybuf) {
  const int r = blockIdx.y;
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n || i4 >= h4) return;
  const int64_t k4 = static_cast<int64_t>(r) * h4 + i4;
  ulonglong2* yfx2 = reinterpret_cast<ulonglong2*>(yfx) + 2 * k4;
  const ulonglong2 f01 = yfx2[0], f23 = yfx2[1];
  yfx2[0] = make_ulonglong2(0ull, 0ull);
  yfx2[1] = make_ulonglong2(0ull, 0ull);
  constexpr float kScale = 1.4551915228366852e-11f;  // 2^-36
  float4 y = make_float4(
      __ll2float_rn(static_cast<long long>(f01.x)) * kScale,
      __ll2float_rn(static_cast<long long>(f01.y)) * kScale,
      __ll2float_rn(static_cast<long long>(f23.x)) * kScale,
      __ll2float_rn(static_cast<long long>(f23.y)) * kScale);
  if (add_shared) {
    const float g = sg[r];
    const float4 sh = reinterpret_cast<const float4*>(shared)[k4];
    y.x = fmaf(g, sh.x, y.x);
    y.y = fmaf(g, sh.y, y.y);
    y.z = fmaf(g, sh.z, y.z);
    y.w = fmaf(g, sh.w, y.w);
  }
  const __half2 h0 = __floats2half2_rn(y.x, y.y);
  const __half2 h1 = __floats2half2_rn(y.z, y.w);
  reinterpret_cast<uint2*>(ybuf)[k4] =
      make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

template <bool FP16_WIRE>
__global__ void __launch_bounds__(160) pf_tpep_pack_ybuf_kernel(
    const float* __restrict__ src, float* __restrict__ dst, int h4, int n) {
  const int r = blockIdx.y;
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n || i4 >= h4) return;
  const size_t k4 = static_cast<size_t>(r) * h4 + i4;
  const float4 v = reinterpret_cast<const float4*>(src)[k4];
  if constexpr (FP16_WIRE) {
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    reinterpret_cast<uint2*>(dst)[k4] =
        make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
  } else {
    reinterpret_cast<float4*>(dst)[k4] = v;
  }
}

__global__ void __launch_bounds__(256) pf_tpep_pull_logits_kernel(
    PfTpEpView view, int n, float* __restrict__ logits_local) {
  const int off4 = view.tp_head_off >> 2;
  const int vocab4 = view.vocab_full >> 2;
  const size_t total4 = static_cast<size_t>(n) * static_cast<size_t>(off4);
  const float4* src4 = reinterpret_cast<const float4*>(view.term_logits);
  float4* dst4 = reinterpret_cast<float4*>(logits_local);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total4;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / off4);
    const int c4 = static_cast<int>(idx - static_cast<size_t>(r) * off4);
    const size_t pos4 = static_cast<size_t>(r) * vocab4 + c4;
    dst4[pos4] = pf_tp_ld_cv4(src4 + pos4);
  }
}

__global__ void __launch_bounds__(160) pf_tpep_unpack_f16_to_mixed_kernel(
    const uint2* __restrict__ src_f16, int h4, int n, float* __restrict__ mixed, __half* __restrict__ x_hi_out) {
  const int r = blockIdx.y;
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n || i4 >= h4) return;
  const size_t k4 = static_cast<size_t>(r) * h4 + i4;
  const uint2 hv = src_f16[k4];
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
  reinterpret_cast<float4*>(mixed)[k4] = make_float4(f0.x, f0.y, f1.x, f1.y);
  if (x_hi_out) reinterpret_cast<uint2*>(x_hi_out)[k4] = hv;
}

__global__ void __launch_bounds__(160) pf_tpep_unpack_f16_remote_kernel(
    const uint2* __restrict__ src_f16, int h4, int n, int skip_lo, int skip_hi, float* __restrict__ mixed) {
  const int r = blockIdx.y;
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n || i4 >= h4) return;
  if (r >= skip_lo && r < skip_hi) return;
  const size_t k4 = static_cast<size_t>(r) * h4 + i4;
  const uint2 hv = src_f16[k4];
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
  reinterpret_cast<float4*>(mixed)[k4] = make_float4(f0.x, f0.y, f1.x, f1.y);
}

__global__ void __launch_bounds__(160) pf_tpep_local_inject_kernel(
    const float* __restrict__ y_loc, int H, int HC, int r_lo, int n_loc,
    const float* __restrict__ inj_loc, float* __restrict__ hy) {
  const int lr = blockIdx.y;
  const int h4 = H >> 2;
  const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (lr >= n_loc || idx4 >= h4) return;
  const float4 acc = reinterpret_cast<const float4*>(y_loc)[static_cast<size_t>(lr) * h4 + idx4];
  const int gr = r_lo + lr;
  float4* hyp4 = reinterpret_cast<float4*>(hy + static_cast<size_t>(gr) * HC * H);
  for (int sc = 0; sc < HC; ++sc) {
    const float g = inj_loc[static_cast<size_t>(lr) * HC + sc];
    float4* hp = hyp4 + static_cast<size_t>(sc) * h4 + idx4;
    float4 hv = *hp;
    hv.x = fmaf(acc.x, g, hv.x);
    hv.y = fmaf(acc.y, g, hv.y);
    hv.z = fmaf(acc.z, g, hv.z);
    hv.w = fmaf(acc.w, g, hv.w);
    *hp = hv;
  }
}

template <bool OWN_FP16, bool REM_FP16>
__global__ void __launch_bounds__(160) pf_tpep_local_add_inject_kernel(
    const float* __restrict__ own_ybuf, const float* __restrict__ rem_sum,
    int H, int HC, int r_lo, int n_loc,
    const float* __restrict__ inj_loc, float* __restrict__ hy) {
  const int lr = blockIdx.y;
  const int h4 = H >> 2;
  const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (lr >= n_loc || idx4 >= h4) return;
  const int gr = r_lo + lr;
  const size_t own_k4 = static_cast<size_t>(gr) * h4 + idx4;
  const size_t rem_k4 = static_cast<size_t>(lr) * h4 + idx4;
  float4 own_v;
  if constexpr (OWN_FP16) {
    const uint2 hv = reinterpret_cast<const uint2*>(own_ybuf)[own_k4];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
    own_v = make_float4(f0.x, f0.y, f1.x, f1.y);
  } else {
    own_v = reinterpret_cast<const float4*>(own_ybuf)[own_k4];
  }
  float4 rem_v;
  if constexpr (REM_FP16) {
    const uint2 hv = reinterpret_cast<const uint2*>(rem_sum)[rem_k4];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
    rem_v = make_float4(f0.x, f0.y, f1.x, f1.y);
  } else {
    rem_v = reinterpret_cast<const float4*>(rem_sum)[rem_k4];
  }
  const float4 acc = make_float4(own_v.x + rem_v.x, own_v.y + rem_v.y, own_v.z + rem_v.z, own_v.w + rem_v.w);
  float4* hyp4 = reinterpret_cast<float4*>(hy + static_cast<size_t>(gr) * HC * H);
  for (int sc = 0; sc < HC; ++sc) {
    const float g = inj_loc[static_cast<size_t>(lr) * HC + sc];
    float4* hp = hyp4 + static_cast<size_t>(sc) * h4 + idx4;
    float4 hv = *hp;
    hv.x = fmaf(acc.x, g, hv.x);
    hv.y = fmaf(acc.y, g, hv.y);
    hv.z = fmaf(acc.z, g, hv.z);
    hv.w = fmaf(acc.w, g, hv.w);
    *hp = hv;
  }
}

static inline float pf_f16_to_f32_scalar(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t man = h & 0x3ffu;
  uint32_t f;
  if (exp == 0) {
    if (man == 0) f = sign;
    else {
      uint32_t m = man, e = 127 - 14;
      while ((m & 0x400u) == 0) { m <<= 1; --e; }
      f = sign | (e << 23) | ((m & 0x3ffu) << 13);
    }
  } else if (exp == 31) {
    f = sign | 0x7f800000u | (man << 13);
  } else {
    f = sign | ((exp + (127 - 15)) << 23) | (man << 13);
  }
  float out;
  std::memcpy(&out, &f, 4);
  return out;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2"))) static void pf_host_rs_f32_avx2(
    float* const peer_ybuf[kPfTpMaxWorld][2], int slot, int world,
    size_t off_elems, size_t count_elems, float* dst) {
  if (world == 4) {
    const float* p0 = peer_ybuf[0][slot] + off_elems;
    const float* p1 = peer_ybuf[1][slot] + off_elems;
    const float* p2 = peer_ybuf[2][slot] + off_elems;
    const float* p3 = peer_ybuf[3][slot] + off_elems;
    size_t i = 0;
    for (; i + 8 <= count_elems; i += 8) {
      __m256 v = _mm256_add_ps(_mm256_loadu_ps(p0 + i), _mm256_loadu_ps(p1 + i));
      v = _mm256_add_ps(v, _mm256_loadu_ps(p2 + i));
      v = _mm256_add_ps(v, _mm256_loadu_ps(p3 + i));
      _mm256_storeu_ps(dst + i, v);
    }
    for (; i < count_elems; ++i) dst[i] = ((p0[i] + p1[i]) + p2[i]) + p3[i];
    return;
  }
  size_t i = 0;
  for (; i + 8 <= count_elems; i += 8) {
    __m256 v = _mm256_loadu_ps(peer_ybuf[0][slot] + off_elems + i);
    for (int p = 1; p < world; ++p) v = _mm256_add_ps(v, _mm256_loadu_ps(peer_ybuf[p][slot] + off_elems + i));
    _mm256_storeu_ps(dst + i, v);
  }
  for (; i < count_elems; ++i) {
    float v = peer_ybuf[0][slot][off_elems + i];
    for (int p = 1; p < world; ++p) v += peer_ybuf[p][slot][off_elems + i];
    dst[i] = v;
  }
}

__attribute__((target("avx2,f16c"))) static void pf_host_rs_f16_to_f32_f16c(
    float* const peer_ybuf[kPfTpMaxWorld][2], int slot, int world,
    size_t off_elems, size_t count_elems, float* dst) {
  if (world == 4) {
    const uint16_t* p0 = reinterpret_cast<const uint16_t*>(peer_ybuf[0][slot]) + off_elems;
    const uint16_t* p1 = reinterpret_cast<const uint16_t*>(peer_ybuf[1][slot]) + off_elems;
    const uint16_t* p2 = reinterpret_cast<const uint16_t*>(peer_ybuf[2][slot]) + off_elems;
    const uint16_t* p3 = reinterpret_cast<const uint16_t*>(peer_ybuf[3][slot]) + off_elems;
    size_t i = 0;
    for (; i + 8 <= count_elems; i += 8) {
      __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i)));
      __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i)));
      __m256 v2 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i)));
      __m256 v3 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i)));
      _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(v0, v1), v2), v3));
    }
    for (; i < count_elems; ++i) {
      dst[i] = ((pf_f16_to_f32_scalar(p0[i]) + pf_f16_to_f32_scalar(p1[i])) +
                pf_f16_to_f32_scalar(p2[i])) + pf_f16_to_f32_scalar(p3[i]);
    }
    return;
  }
  size_t i = 0;
  for (; i + 8 <= count_elems; i += 8) {
    __m256 s = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(reinterpret_cast<const uint16_t*>(peer_ybuf[0][slot]) + off_elems + i)));
    for (int p = 1; p < world; ++p) {
      const uint16_t* pp = reinterpret_cast<const uint16_t*>(peer_ybuf[p][slot]) + off_elems + i;
      s = _mm256_add_ps(s, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pp))));
    }
    _mm256_storeu_ps(dst + i, s);
  }
  for (; i < count_elems; ++i) {
    float s = pf_f16_to_f32_scalar(reinterpret_cast<const uint16_t*>(peer_ybuf[0][slot])[off_elems + i]);
    for (int p = 1; p < world; ++p)
      s += pf_f16_to_f32_scalar(reinterpret_cast<const uint16_t*>(peer_ybuf[p][slot])[off_elems + i]);
    dst[i] = s;
  }
}
#endif

static void pf_host_rs_dispatch(const PfTpEpView& view, int slot, size_t off_elems, size_t count_elems,
                                bool fp16_in, float* dst) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  static const bool has_avx2 = __builtin_cpu_supports("avx2");
  static const bool has_f16c = has_avx2 && __builtin_cpu_supports("f16c");
  if (fp16_in && has_f16c) {
    pf_host_rs_f16_to_f32_f16c(view.peer_ybuf, slot, view.world, off_elems, count_elems, dst);
    return;
  }
  if (!fp16_in && has_avx2) {
    pf_host_rs_f32_avx2(view.peer_ybuf, slot, view.world, off_elems, count_elems, dst);
    return;
  }
#endif
  if (fp16_in) {
    for (size_t i = 0; i < count_elems; ++i) {
      float acc = 0.f;
      for (int p = 0; p < view.world; ++p)
        acc += pf_f16_to_f32_scalar(reinterpret_cast<const uint16_t*>(view.peer_ybuf[p][slot])[off_elems + i]);
      dst[i] = acc;
    }
  } else {
    for (size_t i = 0; i < count_elems; ++i) {
      float acc = view.peer_ybuf[0][slot][off_elems + i];
      for (int p = 1; p < view.world; ++p) acc += view.peer_ybuf[p][slot][off_elems + i];
      dst[i] = acc;
    }
  }
}

static inline uint16_t pf_f32_to_f16_scalar(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  const uint32_t sign = (u >> 16) & 0x8000u;
  const uint32_t exp = (u >> 23) & 0xffu;
  const uint32_t man = u & 0x7fffffu;
  if (exp == 0xffu) return static_cast<uint16_t>(sign | 0x7c00u | (man ? 0x0200u : 0u));
  int e = static_cast<int>(exp) - 127 + 15;
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);
    uint32_t m = (man | 0x800000u) >> (14 - e);
    return static_cast<uint16_t>(sign | ((m + 1u) >> 1));
  }
  uint32_t m = man + 0x1000u;
  if (m & 0x800000u) { m = 0; ++e; if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u); }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | (m >> 13));
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2"))) static void pf_host_rs_other_f32_avx2(
    float* const peer_ybuf[kPfTpMaxWorld][2], int slot, int world, int skip_rank,
    size_t off_elems, size_t count_elems, float* dst) {
  const float* ps[kPfTpMaxWorld];
  int np = 0;
  for (int p = 0; p < world; ++p) {
    if (p != skip_rank) ps[np++] = peer_ybuf[p][slot] + off_elems;
  }
  if (np == 3) {
    const float* p0 = ps[0];
    const float* p1 = ps[1];
    const float* p2 = ps[2];
    size_t i = 0;
    for (; i + 8 <= count_elems; i += 8) {
      __m256 v = _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(p0 + i), _mm256_loadu_ps(p1 + i)),
                               _mm256_loadu_ps(p2 + i));
      _mm256_storeu_ps(dst + i, v);
    }
    for (; i < count_elems; ++i) dst[i] = (p0[i] + p1[i]) + p2[i];
    return;
  }
  size_t i = 0;
  for (; i + 8 <= count_elems; i += 8) {
    __m256 v = _mm256_loadu_ps(ps[0] + i);
    for (int k = 1; k < np; ++k) v = _mm256_add_ps(v, _mm256_loadu_ps(ps[k] + i));
    _mm256_storeu_ps(dst + i, v);
  }
  for (; i < count_elems; ++i) {
    float v = ps[0][i];
    for (int k = 1; k < np; ++k) v += ps[k][i];
    dst[i] = v;
  }
}

__attribute__((target("avx2,f16c"))) static void pf_host_rs_other_f16_to_f32_f16c(
    float* const peer_ybuf[kPfTpMaxWorld][2], int slot, int world, int skip_rank,
    size_t off_elems, size_t count_elems, float* dst) {
  const uint16_t* ps[kPfTpMaxWorld];
  int np = 0;
  for (int p = 0; p < world; ++p) {
    if (p != skip_rank) ps[np++] = reinterpret_cast<const uint16_t*>(peer_ybuf[p][slot]) + off_elems;
  }
  if (np == 3) {
    const uint16_t* p0 = ps[0];
    const uint16_t* p1 = ps[1];
    const uint16_t* p2 = ps[2];
    size_t i = 0;
    for (; i + 8 <= count_elems; i += 8) {
      __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i)));
      __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i)));
      __m256 v2 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i)));
      _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_add_ps(v0, v1), v2));
    }
    for (; i < count_elems; ++i) {
      dst[i] = (pf_f16_to_f32_scalar(p0[i]) + pf_f16_to_f32_scalar(p1[i])) + pf_f16_to_f32_scalar(p2[i]);
    }
    return;
  }
  size_t i = 0;
  for (; i + 8 <= count_elems; i += 8) {
    __m256 s = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ps[0] + i)));
    for (int k = 1; k < np; ++k)
      s = _mm256_add_ps(s, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ps[k] + i))));
    _mm256_storeu_ps(dst + i, s);
  }
  for (; i < count_elems; ++i) {
    float s = pf_f16_to_f32_scalar(ps[0][i]);
    for (int k = 1; k < np; ++k) s += pf_f16_to_f32_scalar(ps[k][i]);
    dst[i] = s;
  }
}

__attribute__((target("avx2,f16c"))) static void pf_host_rs_other_f16_to_f16_f16c(
    float* const peer_ybuf[kPfTpMaxWorld][2], int slot, int world, int skip_rank,
    size_t off_elems, size_t count_elems, uint16_t* dst) {
  const uint16_t* ps[kPfTpMaxWorld];
  int np = 0;
  for (int p = 0; p < world; ++p) {
    if (p != skip_rank) ps[np++] = reinterpret_cast<const uint16_t*>(peer_ybuf[p][slot]) + off_elems;
  }
  if (np == 3) {
    const uint16_t* p0 = ps[0];
    const uint16_t* p1 = ps[1];
    const uint16_t* p2 = ps[2];
    size_t i = 0;
    for (; i + 8 <= count_elems; i += 8) {
      __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i)));
      __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i)));
      __m256 v2 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i)));
      __m256 sum = _mm256_add_ps(_mm256_add_ps(v0, v1), v2);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm256_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i < count_elems; ++i) {
      const float s = (pf_f16_to_f32_scalar(p0[i]) + pf_f16_to_f32_scalar(p1[i])) + pf_f16_to_f32_scalar(p2[i]);
      dst[i] = pf_f32_to_f16_scalar(s);
    }
    return;
  }
  size_t i = 0;
  for (; i + 8 <= count_elems; i += 8) {
    __m256 s = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ps[0] + i)));
    for (int k = 1; k < np; ++k)
      s = _mm256_add_ps(s, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ps[k] + i))));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm256_cvtps_ph(s, _MM_FROUND_TO_NEAREST_INT));
  }
  for (; i < count_elems; ++i) {
    float s = pf_f16_to_f32_scalar(ps[0][i]);
    for (int k = 1; k < np; ++k) s += pf_f16_to_f32_scalar(ps[k][i]);
    dst[i] = pf_f32_to_f16_scalar(s);
  }
}
#endif

static void pf_host_rs_other_dispatch(const PfTpEpView& view, int slot, size_t off_elems, size_t count_elems,
                                      bool fp16_in, bool fp16_out, void* dst) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  static const bool has_avx2 = __builtin_cpu_supports("avx2");
  static const bool has_f16c = has_avx2 && __builtin_cpu_supports("f16c");
  if (fp16_in && fp16_out && has_f16c) {
    pf_host_rs_other_f16_to_f16_f16c(view.peer_ybuf, slot, view.world, view.rank, off_elems, count_elems,
                                     reinterpret_cast<uint16_t*>(dst));
    return;
  }
  if (fp16_in && !fp16_out && has_f16c) {
    pf_host_rs_other_f16_to_f32_f16c(view.peer_ybuf, slot, view.world, view.rank, off_elems, count_elems,
                                     reinterpret_cast<float*>(dst));
    return;
  }
  if (!fp16_in && !fp16_out && has_avx2) {
    pf_host_rs_other_f32_avx2(view.peer_ybuf, slot, view.world, view.rank, off_elems, count_elems,
                               reinterpret_cast<float*>(dst));
    return;
  }
#endif
  if (fp16_in) {
    for (size_t i = 0; i < count_elems; ++i) {
      float acc = 0.f;
      for (int p = 0; p < view.world; ++p) {
        if (p == view.rank) continue;
        acc += pf_f16_to_f32_scalar(reinterpret_cast<const uint16_t*>(view.peer_ybuf[p][slot])[off_elems + i]);
      }
      if (fp16_out) reinterpret_cast<uint16_t*>(dst)[i] = pf_f32_to_f16_scalar(acc);
      else reinterpret_cast<float*>(dst)[i] = acc;
    }
  } else {
    for (size_t i = 0; i < count_elems; ++i) {
      float acc = 0.f;
      for (int p = 0; p < view.world; ++p) {
        if (p == view.rank) continue;
        acc += view.peer_ybuf[p][slot][off_elems + i];
      }
      if (fp16_out) reinterpret_cast<uint16_t*>(dst)[i] = pf_f32_to_f16_scalar(acc);
      else reinterpret_cast<float*>(dst)[i] = acc;
    }
  }
}

struct PfHostDmaDev {
  std::mutex mu;
  std::atomic<bool> init{false};
  cudaStream_t s_d2h = nullptr;
  cudaStream_t s_h2d = nullptr;
  cudaEvent_t ev_ready = nullptr;
  cudaEvent_t ev_d2h[2] = {nullptr, nullptr};
  cudaEvent_t ev_h2d = nullptr;
};
PfHostDmaDev g_host_dma_dev[64][kPfTpMaxWorld];

static PfHostDmaDev* pf_host_dma_ctx(int rank) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return nullptr;
  if (pf_tpep_device_shared(dev)) return nullptr;
  if (rank < 0 || rank >= kPfTpMaxWorld) return nullptr;
  auto& D = g_host_dma_dev[dev][rank];
  if (!D.init.load(std::memory_order_acquire)) {
    std::lock_guard lk(D.mu);
    if (!D.init.load(std::memory_order_relaxed)) {
      VX_CK(cudaStreamCreateWithFlags(&D.s_d2h, cudaStreamNonBlocking));
      VX_CK(cudaStreamCreateWithFlags(&D.s_h2d, cudaStreamNonBlocking));
      VX_CK(cudaEventCreateWithFlags(&D.ev_ready, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&D.ev_d2h[0], cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&D.ev_d2h[1], cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&D.ev_h2d, cudaEventDisableTiming));
      D.init.store(true, std::memory_order_release);
    }
  }
  return &D;
}

static int pf_host_pipe_slices(int n, bool is_rs) {
  static const int env_s = [] {
    const char* e = std::getenv("VX_PF_TPEP_HOST_PIPE_S");
    return (e && *e) ? std::atoi(e) : 0;
  }();
  if (env_s > 0) return std::clamp(env_s, 1, 16);
  if (is_rs) {
    if (n >= 1024) return 8;
    if (n >= 512) return 4;
    if (n >= 256) return 2;
    return 1;
  }
  if (n >= 1024) return 4;
  if (n >= 512) return 2;
  return 1;
}

static bool pf_host_rs_fp16_out_enabled(bool fp16_w) {
  if (!fp16_w) return false;
  static const int on = [] {
    const char* e = std::getenv("VX_PF_TPEP_HOST_RS_FP16_OUT");
    return (e && *e) ? std::atoi(e) : 1;
  }();
  return on != 0;
}

static inline void pf_host_sync_barrier(const PfTpEpView& view, cudaStream_t s) {
  VX_CK(cudaStreamSynchronize(s));
  view.host_barrier_fn(view.host_barrier_ctx);
}

__global__ void __launch_bounds__(256) pf_tpep_ag_hyper_kernel(
    PfTpEpView view, int r0, int n, float* __restrict__ hyper_base) {
  const int hch4 = (view.HC * view.H) >> 2;
  const int n_peers = view.world - 1;
  const int peer_idx = static_cast<int>(blockIdx.x) % n_peers;
  const int tile_x = static_cast<int>(blockIdx.x) / n_peers;
  const int idx4 = tile_x * blockDim.x + threadIdx.x;
  const int lr = blockIdx.y;
  const int p = (view.rank + 1 + peer_idx) % view.world;
  int p_lo = 0, p_n = 0;
  pf_tpep_sp_range(p, view.world, n, p_lo, p_n);
  if (lr >= p_n || idx4 >= hch4) return;
  const size_t off4 = static_cast<size_t>(r0 + p_lo + lr) * hch4 + idx4;
  reinterpret_cast<float4*>(hyper_base)[off4] =
      pf_tp_ld_cv4(reinterpret_cast<const float4*>(view.peer_hyper[p]) + off4);
}

}  // namespace

// =================================================================================================
// Public host launch wrappers
// =================================================================================================
void pf_tpep_init_kernel_attrs(int optin_smem) {
  if (optin_smem >= static_cast<int>(kPfGch6Smem))
    VX_CK(cudaFuncSetAttribute(pf_gdn_gch6_tpep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kPfGch6Smem)));
  if (optin_smem >= static_cast<int>(kPfGch6V4Smem)) {
    VX_CK(cudaFuncSetAttribute(pf_gdn_gch6_tpep_v4_kernel<4, 12, 2560>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kPfGch6V4Smem)));
    VX_CK(cudaFuncSetAttribute(pf_gdn_gch6_tpep_v4_kernel<4, 8, 2048>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kPfGch6V4Smem)));
    VX_CK(cudaFuncSetAttribute(pf_gdn_gch6_tpep_v4_kernel<8, 16, 4096>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kPfGch6V4Smem)));
    VX_CK(cudaFuncSetAttribute(pf_gdn_gch6_tpep_v4_kernel<16, 32, 8192>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kPfGch6V4Smem)));
    VX_CK(cudaFuncSetAttribute(pf_gdn_gch6_tpep_v4_kernel<16, 48, 10240>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kPfGch6V4Smem)));
  }
  if (optin_smem >= static_cast<int>(kPfGchCompactSmem))
    VX_CK(cudaFuncSetAttribute(pf_gdn_gch_compact_tpep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kPfGchCompactSmem)));
  if (optin_smem >= static_cast<int>(sizeof(PfAttnSmemG6))) {
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_gn_kernel<6, vx::KvMode::F16, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG6))));
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_gn_kernel<6, vx::KvMode::Int8, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG6))));
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_gn_kernel<6, vx::KvMode::Q4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG6))));
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_gn_kernel<6, vx::KvMode::K16V8, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG6))));
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_gn_kernel<6, vx::KvMode::K8V4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG6))));
  }
  if (optin_smem >= static_cast<int>(sizeof(PfAttnSmemG6F16))) {
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_gn_kernel<6, vx::KvMode::F16, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG6F16))));
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_gn_kernel<6, vx::KvMode::Int8, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG6F16))));
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_gn_kernel<6, vx::KvMode::Q4, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG6F16))));
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_gn_kernel<6, vx::KvMode::K16V8, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG6F16))));
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_gn_kernel<6, vx::KvMode::K8V4, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG6F16))));
  }
  if (optin_smem >= static_cast<int>(sizeof(PfAttnSmemG4))) {
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_gn_kernel<4, vx::KvMode::F16, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG4))));
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_gn_kernel<4, vx::KvMode::Int8, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG4))));
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_gn_kernel<4, vx::KvMode::Q4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG4))));
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_gn_kernel<4, vx::KvMode::K16V8, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG4))));
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_gn_kernel<4, vx::KvMode::K8V4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG4))));
  }
  if (optin_smem >= static_cast<int>(sizeof(PfAttnSmemG4F16))) {
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_gn_kernel<4, vx::KvMode::F16, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG4F16))));
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_gn_kernel<4, vx::KvMode::Int8, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG4F16))));
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_gn_kernel<4, vx::KvMode::Q4, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG4F16))));
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_gn_kernel<4, vx::KvMode::K16V8, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG4F16))));
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_gn_kernel<4, vx::KvMode::K8V4, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG4F16))));
  }
#if defined(CX_ARCH_PACK_AMPERE)
  vx::arch::ampere_pf_ops::ensure_qsa_ampere_smem_attrs(optin_smem);
#endif
}

void pf_tpep_prof_set_dev(int dev) {
  if (!pf_tpep_prof_on() || dev < 0) return;
  g_tpep_prof_dev.store(dev, std::memory_order_relaxed);
}

void pf_tpep_prof_dump(const char* tag) {
  if (!pf_tpep_prof_on()) return;
  tp_prof().dump_and_reset(tag ? tag : "run_finish");
}

void* pf_tpep_prof_begin(int cat, const char* name, cudaStream_t s) {
  if (!pf_tpep_prof_on()) return nullptr;
  int d = 0;
  if (cudaGetDevice(&d) != cudaSuccess || d != pf_tpep_prof_dev()) return nullptr;
  return new ProfScope(cat, name, s);
}
void pf_tpep_prof_end(void* tok) {
  delete static_cast<ProfScope*>(tok);
}

TpCublasApi& pf_tpep_cublas_api() { return g_cublas_api; }
TpCublasDev& pf_tpep_cublas_dev(int dev) { return g_cublas_dev[dev]; }

bool pf_tpep_cublas_enabled(bool hilo) {
  static const int on = [] {
    const char* s = std::getenv("VX_PF_TPEP_CUBLAS");
    return (s && *s) ? std::atoi(s) : 1;
  }();
  static const int on_hilo = [] {
    const char* s = std::getenv("VX_PF_TPEP_CUBLAS_HILO");
    return (s && *s) ? std::atoi(s) : 1;
  }();
  if (!on) return false;
  return hilo ? (on_hilo != 0) : true;
}

void pf_tpep_cublas_invalidate_x(int dev) {
  if (dev >= 0 && dev < 64) {
    std::lock_guard<std::mutex> lk(g_cublas_dev[dev].op_mu);
    g_cublas_dev[dev].last_raw_x = nullptr;
    g_cublas_dev[dev].x_hi_ext = nullptr;
  }
#if defined(CX_ARCH_PACK_AMPERE)
  vx::arch::ampere_pf_imma_dense::invalidate_x_cache(dev);
#endif
}

void pf_tpep_cublas_mark_tpep_active(int dev) {
  if (dev >= 0 && dev < 64) g_tpep_active_by_dev[dev].store(true, std::memory_order_relaxed);
}

void pf_tpep_cublas_set_active(int dev, bool active) {
  if (dev >= 0 && dev < 64) g_tpep_active_by_dev[dev].store(active, std::memory_order_relaxed);
}

bool pf_tpep_cublas_is_tpep_active(int dev) {
  return (dev >= 0 && dev < 64) && g_tpep_active_by_dev[dev].load(std::memory_order_relaxed);
}

void pf_tpep_clear_moe_ntiles(int dev) {
  if (dev >= 0 && dev < 64) {
    g_tpep_ntiles_by_dev[dev].store(nullptr, std::memory_order_relaxed);
    g_tpep_t64_ntiles_by_dev[dev].store(nullptr, std::memory_order_relaxed);
  }
}

void pf_tpep_shared_device_enter(int dev) {
  if (dev >= 0 && dev < 64) {
    g_tpep_shared_dev_count[dev].fetch_add(1, std::memory_order_acq_rel);
    pf_tpep_cublas_invalidate_x(dev);
  }
}

void pf_tpep_shared_device_leave(int dev) {
  if (dev >= 0 && dev < 64) {
    g_tpep_shared_dev_count[dev].fetch_sub(1, std::memory_order_acq_rel);
  }
}

bool pf_tpep_device_shared(int dev) {
  return (dev >= 0 && dev < 64) && g_tpep_shared_dev_count[dev].load(std::memory_order_acquire) > 0;
}

static int g_cublas_tier[64] = {};  // 0: tight (<416 MiB, preserves IMMA MoE headroom), 1: mid (416..512 MiB), 2: roomy (>=512 MiB)

bool pf_tpep_cublas_ensure_ready_locked(int dev, size_t w_elems, size_t x_elems, bool need_lo, cudaStream_t s) {
  if (dev < 0 || dev >= 64) return false;
  if (pf_tpep_dev_cc_major(dev) < 7 || pf_tpep_device_shared(dev)) return false;
  if (w_elems > (64ull << 20)) return false;  // cap W_fp16 at 128 MB max (always skips lm_head)
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return false;
  auto& D = g_cublas_dev[dev];
  if (!D.init_done.load(std::memory_order_acquire)) {
    std::lock_guard lk(D.init_mu);
    if (!D.init_done.load(std::memory_order_relaxed)) {
      bool api_ok = false;
      {
        std::lock_guard alk(g_cublas_api_mu);
        api_ok = g_cublas_api.load();
      }
      if (api_ok) {
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        if (free_b >= (18ull << 20)) {
          if (g_cublas_api.create_fn(&D.handle) == 0) {
            if (g_cublas_api.set_math_fn) g_cublas_api.set_math_fn(D.handle, TpCublasApi::MATH_TC);
            const int tier = (free_b >= (512ull << 20)) ? 2 : ((free_b >= (416ull << 20)) ? 1 : 0);
            g_cublas_tier[dev] = tier;
            const size_t ws_b = (tier >= 2) ? (32ull << 20)
                                : ((tier == 1) ? (16ull << 20)
                                   : ((free_b >= (64ull << 20)) ? (4ull << 20)
                                      : ((free_b >= (36ull << 20)) ? (2ull << 20) : (1ull << 20))));
            if (g_cublas_api.set_ws_fn) {
              if (cudaMalloc(&D.ws, ws_b) == cudaSuccess) {
                D.ws_bytes = ws_b;
                D.ws_bound = false;
              } else {
                (void)cudaGetLastError();
              }
            }
            D.usable = true;
          }
        }
      }
      D.init_done.store(true, std::memory_order_release);
    }
  }
  if (!D.usable) return false;
  const int tier = g_cublas_tier[dev];
  const size_t max_w_e = (tier >= 2) ? (64ull << 20) : ((tier == 1) ? (36ull << 20) : (8ull << 20));
  if (w_elems > max_w_e) return false;
  constexpr size_t kGuardB = (32ull << 20);
  constexpr size_t kMinSliceE = 128ull * 2560ull;  // 640 KB min row-slice buffer (128+ rows @ K=2560)
  const size_t kMaxXSliceE = (tier >= 2) ? (128ull << 20) : ((tier == 1) ? (16ull << 20) : (8ull << 20));
  if (x_elems > kMaxXSliceE) x_elems = kMaxXSliceE;
  if (w_elems > D.w_cap) {
    size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    const size_t want_e = (free_b >= (48ull << 20))
                              ? std::max(w_elems, static_cast<size_t>(3072ull * 2560ull))
                              : w_elems;
    const size_t req_e = (want_e * sizeof(__half) + kGuardB <= free_b) ? want_e : w_elems;
    const size_t req_b = req_e * sizeof(__half);
    if (free_b < req_b + kGuardB && D.w_f16 != nullptr &&
        free_b + D.w_cap * sizeof(__half) >= req_b + kGuardB) {
      (void)cudaStreamSynchronize(s);
      cudaFree(D.w_f16);
      D.w_f16 = nullptr;
      D.w_cap = 0;
      cudaMemGetInfo(&free_b, &tot_b);
    }
    if (free_b < req_b + kGuardB) return false;
    __half* nw = nullptr;
    if (cudaMalloc(&nw, req_b) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (D.w_f16) cudaFree(D.w_f16);
    D.w_f16 = nw;
    D.w_cap = req_e;
  }
  const size_t min_x_need = std::min(x_elems, kMinSliceE);
  if (x_elems > D.x_cap) {
    size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    size_t req_e = x_elems;
    const size_t reserve_lo_b = (need_lo && D.xlo_cap == 0) ? (min_x_need * sizeof(__half)) : 0ull;
    if (free_b < req_e * sizeof(__half) + kGuardB + reserve_lo_b) {
      // Tight VRAM (e.g. rank 3 at 32K ctx): keep existing slice if adequate, or allocate largest fitting slice
      if (D.x_cap >= min_x_need) {
        req_e = 0;  // keep existing D.x_hi; prepare_x_and_gemm will row-slice cleanly
      } else {
        const size_t avail_b = (free_b > kGuardB + reserve_lo_b) ? (free_b - kGuardB - reserve_lo_b) : 0ull;
        const size_t budget_b = (need_lo && D.xlo_cap == 0) ? (avail_b / 2ull) : avail_b;
        const size_t fit_e = (budget_b / sizeof(__half)) & ~size_t(1023);
        if (fit_e < min_x_need) return false;
        req_e = std::min(x_elems, fit_e);
      }
    }
    if (req_e > D.x_cap) {
      const size_t req_b = req_e * sizeof(__half);
      if (free_b < req_b + kGuardB && D.x_hi != nullptr &&
          free_b + D.x_cap * sizeof(__half) >= req_b + kGuardB) {
        (void)cudaStreamSynchronize(s);
        cudaFree(D.x_hi);
        D.x_hi = nullptr;
        D.x_cap = 0;
        if (!D.x_hi_ext) D.last_raw_x = nullptr;
        cudaMemGetInfo(&free_b, &tot_b);
      }
      if (free_b >= req_b + kGuardB) {
        __half* nx = nullptr;
        if (cudaMalloc(&nx, req_b) == cudaSuccess) {
          if (D.x_hi) cudaFree(D.x_hi);
          D.x_hi = nx;
          D.x_cap = req_e;
          if (!D.x_hi_ext) D.last_raw_x = nullptr;
        } else {
          (void)cudaGetLastError();
        }
      }
    }
    if (D.x_cap < min_x_need) return false;
  }
  if (need_lo && x_elems > D.xlo_cap) {
    size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    size_t req_e = std::min(x_elems, D.x_cap);
    if (free_b < req_e * sizeof(__half) + kGuardB) {
      if (D.xlo_cap >= min_x_need) {
        req_e = 0;
      } else {
        const size_t avail_b = (free_b > kGuardB) ? (free_b - kGuardB) : 0ull;
        const size_t fit_e = (avail_b / sizeof(__half)) & ~size_t(1023);
        if (fit_e < min_x_need) return false;
        req_e = std::min(req_e, fit_e);
      }
    }
    if (req_e > D.xlo_cap) {
      const size_t req_b = req_e * sizeof(__half);
      if (free_b < req_b + kGuardB && D.x_lo != nullptr &&
          free_b + D.xlo_cap * sizeof(__half) >= req_b + kGuardB) {
        (void)cudaStreamSynchronize(s);
        cudaFree(D.x_lo);
        D.x_lo = nullptr;
        D.xlo_cap = 0;
        D.last_raw_x = nullptr;
        D.x_hi_ext = nullptr;
        cudaMemGetInfo(&free_b, &tot_b);
      }
      if (free_b >= req_b + kGuardB) {
        __half* nl = nullptr;
        if (cudaMalloc(&nl, req_b) == cudaSuccess) {
          if (D.x_lo) cudaFree(D.x_lo);
          D.x_lo = nl;
          D.xlo_cap = req_e;
          D.last_raw_x = nullptr;
          D.x_hi_ext = nullptr;
        } else {
          (void)cudaGetLastError();
        }
      }
    }
    if (D.xlo_cap < min_x_need) return false;
  }
  return true;
}

bool pf_tpep_cublas_ensure_ready(int dev, size_t w_elems, size_t x_elems, bool need_lo, cudaStream_t s) {
  if (dev < 0 || dev >= 64) return false;
  std::lock_guard<std::mutex> lk(g_cublas_dev[dev].op_mu);
  return pf_tpep_cublas_ensure_ready_locked(dev, w_elems, x_elems, need_lo, s);
}

static inline void pf_tpep_cublas_bind_stream_locked(TpCublasDev& D, cudaStream_t s) {
  auto& api = g_cublas_api;
  if (!D.ws_bound || D.ws_stream != s) {
    // cublasSetStream resets user workspace; bind stream first, then re-attach workspace.
    api.set_stream_fn(D.handle, s);
    if (api.set_ws_fn && D.ws && D.ws_bytes > 0) {
      api.set_ws_fn(D.handle, D.ws, D.ws_bytes);
    }
    D.ws_stream = s;
    D.ws_bound = true;
  }
}

// Vectorized FP16xFP16 -> FP32 FMA narrow-M kernels + fused epilogue (replaces padded cuBLAS TC + separate epi pass).
__global__ void __launch_bounds__(256, 4) pf_f16_narrow_m4_epi_kernel(
    const __half* __restrict__ w_f16, const __half* __restrict__ x_hi,
    int n_tok, int M, int K, float alpha, float* __restrict__ y, int64_t ldy, int epi) {
  __shared__ __align__(16) uint4 sm_x[4][64];
  __shared__ float sm_red[4][4];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r = warp & 3;
  const int hk = warp >> 2;
  const int t0 = static_cast<int>(blockIdx.x) * 4;
  const int K8 = K >> 3;
  const int lt = tid >> 6;
  const int lk8 = tid & 63;
  const int gt = t0 + lt;
  const uint4* x_src = (gt < n_tok) ? (reinterpret_cast<const uint4*>(x_hi) + static_cast<size_t>(gt) * static_cast<size_t>(K8)) : nullptr;
  const uint4* w_src = (r < M) ? (reinterpret_cast<const uint4*>(w_f16) + static_cast<size_t>(r) * static_cast<size_t>(K8)) : nullptr;
  const int sl = hk * 32 + lane;
  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
  for (int k8_base = 0; k8_base < K8; k8_base += 64) {
    const int gx8 = k8_base + lk8;
    sm_x[lt][lk8] = (x_src && gx8 < K8) ? __ldg(x_src + gx8) : make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();
    const int wk8 = k8_base + sl;
    if (w_src && wk8 < K8) {
      const uint4 wv = __ldg(w_src + wk8);
      const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
      const float2 w45 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
      const float2 w67 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
      auto dot_tok = [&](int tt, float acc) -> float {
        const uint4 xv = sm_x[tt][sl];
        const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
        const float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
        const float2 x45 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
        const float2 x67 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
        acc = fmaf(w01.x, x01.x, acc); acc = fmaf(w01.y, x01.y, acc);
        acc = fmaf(w23.x, x23.x, acc); acc = fmaf(w23.y, x23.y, acc);
        acc = fmaf(w45.x, x45.x, acc); acc = fmaf(w45.y, x45.y, acc);
        acc = fmaf(w67.x, x67.x, acc); acc = fmaf(w67.y, x67.y, acc);
        return acc;
      };
      acc0 = dot_tok(0, acc0);
      acc1 = dot_tok(1, acc1);
      acc2 = dot_tok(2, acc2);
      acc3 = dot_tok(3, acc3);
    }
    __syncthreads();
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, o);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, o);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, o);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, o);
  }
  if (hk == 1 && lane == 0) {
    sm_red[r][0] = acc0;
    sm_red[r][1] = acc1;
    sm_red[r][2] = acc2;
    sm_red[r][3] = acc3;
  }
  __syncthreads();
  if (hk == 0 && r < M && lane == 0) {
    const float v[4] = {acc0 + sm_red[r][0], acc1 + sm_red[r][1], acc2 + sm_red[r][2], acc3 + sm_red[r][3]};
#pragma unroll
    for (int tt = 0; tt < 4; ++tt) {
      if (t0 + tt < n_tok) y[static_cast<int64_t>(t0 + tt) * ldy + r] = epilogue(epi, v[tt] * alpha);
    }
  }
}

__global__ void __launch_bounds__(256, 4) pf_f16_narrow_m16_epi_kernel(
    const __half* __restrict__ w_f16, const __half* __restrict__ x_hi,
    int n_tok, int M, int K, float alpha, float* __restrict__ y, int64_t ldy, int epi) {
  __shared__ __align__(16) uint4 sm_x[8][32];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int t0 = static_cast<int>(blockIdx.x) * 8;
  const int K8 = K >> 3;
  const int gt = t0 + warp;
  const uint4* x_src = (gt < n_tok) ? (reinterpret_cast<const uint4*>(x_hi) + static_cast<size_t>(gt) * static_cast<size_t>(K8)) : nullptr;
  const int r0 = warp;
  const int r1 = warp + 8;
  const uint4* w_src0 = (r0 < M) ? (reinterpret_cast<const uint4*>(w_f16) + static_cast<size_t>(r0) * static_cast<size_t>(K8)) : nullptr;
  const uint4* w_src1 = (r1 < M) ? (reinterpret_cast<const uint4*>(w_f16) + static_cast<size_t>(r1) * static_cast<size_t>(K8)) : nullptr;
  float a0[8] = {}, a1[8] = {};
  for (int k8_base = 0; k8_base < K8; k8_base += 32) {
    const int gx8 = k8_base + lane;
    sm_x[warp][lane] = (x_src && gx8 < K8) ? __ldg(x_src + gx8) : make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();
    if (gx8 < K8) {
      float2 w0_01 = {}, w0_23 = {}, w0_45 = {}, w0_67 = {};
      float2 w1_01 = {}, w1_23 = {}, w1_45 = {}, w1_67 = {};
      if (w_src0) {
        const uint4 wv = __ldg(w_src0 + gx8);
        w0_01 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
        w0_23 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
        w0_45 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
        w0_67 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
      }
      if (w_src1) {
        const uint4 wv = __ldg(w_src1 + gx8);
        w1_01 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
        w1_23 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
        w1_45 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
        w1_67 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
      }
#pragma unroll
      for (int tt = 0; tt < 8; ++tt) {
        const uint4 xv = sm_x[tt][lane];
        const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
        const float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
        const float2 x45 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
        const float2 x67 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
        if (w_src0) {
          float s = a0[tt];
          s = fmaf(w0_01.x, x01.x, s); s = fmaf(w0_01.y, x01.y, s);
          s = fmaf(w0_23.x, x23.x, s); s = fmaf(w0_23.y, x23.y, s);
          s = fmaf(w0_45.x, x45.x, s); s = fmaf(w0_45.y, x45.y, s);
          s = fmaf(w0_67.x, x67.x, s); s = fmaf(w0_67.y, x67.y, s);
          a0[tt] = s;
        }
        if (w_src1) {
          float s = a1[tt];
          s = fmaf(w1_01.x, x01.x, s); s = fmaf(w1_01.y, x01.y, s);
          s = fmaf(w1_23.x, x23.x, s); s = fmaf(w1_23.y, x23.y, s);
          s = fmaf(w1_45.x, x45.x, s); s = fmaf(w1_45.y, x45.y, s);
          s = fmaf(w1_67.x, x67.x, s); s = fmaf(w1_67.y, x67.y, s);
          a1[tt] = s;
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int tt = 0; tt < 8; ++tt) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      if (w_src0) a0[tt] += __shfl_xor_sync(0xffffffffu, a0[tt], o);
      if (w_src1) a1[tt] += __shfl_xor_sync(0xffffffffu, a1[tt], o);
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int tt = 0; tt < 8; ++tt) {
      if (t0 + tt < n_tok) {
        if (w_src0) y[static_cast<int64_t>(t0 + tt) * ldy + r0] = epilogue(epi, a0[tt] * alpha);
        if (w_src1) y[static_cast<int64_t>(t0 + tt) * ldy + r1] = epilogue(epi, a1[tt] * alpha);
      }
    }
  }
}

static bool pf_narrow_m_env_on() {
  static const bool on = [] {
    const char* e = std::getenv("VX_PF_NARROW_M");
    return (!e || !*e) ? true : (std::atoi(e) != 0);
  }();
  return on;
}

static bool pf_try_launch_f16_narrow_m_epi(const __half* w_f16, const __half* x_hi,
                                           int n_tok, int M, int K, float alpha,
                                           float* y, int64_t ldy, int epi, cudaStream_t s) {
  if (!pf_narrow_m_env_on() || !w_f16 || !x_hi || !y) return false;
  if (M < 1 || M > 16 || K < 256 || (K & 7) != 0 || n_tok <= 0 || epi == EPI_SILU_DIV4) return false;
  if ((reinterpret_cast<uintptr_t>(w_f16) & 15u) != 0u || (reinterpret_cast<uintptr_t>(x_hi) & 15u) != 0u) return false;
  if (M <= 4) {
    const unsigned g = static_cast<unsigned>((n_tok + 3) / 4);
    pf_f16_narrow_m4_epi_kernel<<<g, 256, 0, s>>>(w_f16, x_hi, n_tok, M, K, alpha, y, ldy, epi);
  } else {
    const unsigned g = static_cast<unsigned>((n_tok + 7) / 8);
    pf_f16_narrow_m16_epi_kernel<<<g, 256, 0, s>>>(w_f16, x_hi, n_tok, M, K, alpha, y, ldy, epi);
  }
  return true;
}

// Fused exact-FP32-weight x cached-FP16-x_hi narrow-M kernel (supports single matrix or alpha+beta pair in 1 X read).
template <int B_TOK, int MAX_RPW>
__global__ void __launch_bounds__(256, 3) pf_f32_narrow_f16x_kernel(
    const float* __restrict__ w1, int64_t ldw1,
    const float* __restrict__ w2, int64_t ldw2,
    const __half* __restrict__ x_hi, int n_tok, int M, int K,
    float* __restrict__ y1, int64_t ldy1,
    float* __restrict__ y2, int64_t ldy2) {
  __shared__ __align__(16) uint4 sm_x[B_TOK][32];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int t0 = static_cast<int>(blockIdx.x) * B_TOK;
  const int K8 = K >> 3;
  const int total_rows = w2 ? (2 * M) : M;
  const int lt = tid >> 5;
  const int lk8 = tid & 31;
  const int gt = t0 + lt;
  const uint4* x_src = (lt < B_TOK && gt < n_tok)
                           ? (reinterpret_cast<const uint4*>(x_hi) + static_cast<size_t>(gt) * static_cast<size_t>(K8))
                           : nullptr;
  float acc[MAX_RPW][B_TOK];
#pragma unroll
  for (int ri = 0; ri < MAX_RPW; ++ri)
#pragma unroll
    for (int tt = 0; tt < B_TOK; ++tt) acc[ri][tt] = 0.f;

  for (int k8_base = 0; k8_base < K8; k8_base += 32) {
    const int gx8 = k8_base + lk8;
    if (lt < B_TOK) {
      sm_x[lt][lk8] = (x_src && gx8 < K8) ? __ldg(x_src + gx8) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    const int wk8 = k8_base + lane;
    if (wk8 < K8) {
#pragma unroll
      for (int ri = 0; ri < MAX_RPW; ++ri) {
        const int r = warp + ri * 8;
        if (r < total_rows) {
          const float* wrow = (r < M) ? (w1 + static_cast<int64_t>(r) * ldw1)
                                      : (w2 + static_cast<int64_t>(r - M) * ldw2);
          const float4* wf4 = reinterpret_cast<const float4*>(wrow) + static_cast<size_t>(wk8) * 2u;
          const float4 wa = __ldg(wf4);
          const float4 wb = __ldg(wf4 + 1);
#pragma unroll
          for (int tt = 0; tt < B_TOK; ++tt) {
            const uint4 xv = sm_x[tt][lane];
            const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
            const float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
            const float2 x45 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
            const float2 x67 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
            float s = acc[ri][tt];
            s = fmaf(wa.x, x01.x, s); s = fmaf(wa.y, x01.y, s);
            s = fmaf(wa.z, x23.x, s); s = fmaf(wa.w, x23.y, s);
            s = fmaf(wb.x, x45.x, s); s = fmaf(wb.y, x45.y, s);
            s = fmaf(wb.z, x67.x, s); s = fmaf(wb.w, x67.y, s);
            acc[ri][tt] = s;
          }
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int ri = 0; ri < MAX_RPW; ++ri) {
    const int r = warp + ri * 8;
    if (r < total_rows) {
#pragma unroll
      for (int tt = 0; tt < B_TOK; ++tt) {
        float s = acc[ri][tt];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0 && t0 + tt < n_tok) {
          if (r < M) y1[static_cast<int64_t>(t0 + tt) * ldy1 + r] = s;
          else y2[static_cast<int64_t>(t0 + tt) * ldy2 + (r - M)] = s;
        }
      }
    }
  }
}

static bool pf_f32_pair_env_on() {
  static const bool on = [] {
    const char* e = std::getenv("VX_PF_F32_PAIR");
    return (!e || !*e) ? true : (std::atoi(e) != 0);
  }();
  return on;
}

static bool pf_launch_f32_narrow_f16x(const uint8_t* w1, int64_t rb1, const uint8_t* w2, int64_t rb2,
                                      const __half* x_hi, int n_tok, int M, int K,
                                      float* y1, int64_t ldy1, float* y2, int64_t ldy2, cudaStream_t s) {
  if (!pf_f32_pair_env_on() || !w1 || !x_hi || !y1 || M <= 0 || M > 48 || K <= 0 || (K & 7) != 0 || n_tok <= 0)
    return false;
  if ((rb1 & 15) != 0 || (reinterpret_cast<uintptr_t>(w1) & 15u) != 0u || (reinterpret_cast<uintptr_t>(x_hi) & 15u) != 0u)
    return false;
  if (w2 != nullptr) {
    if (!y2 || (rb2 & 15) != 0 || (reinterpret_cast<uintptr_t>(w2) & 15u) != 0u) return false;
  }
  const int total_rows = w2 ? (2 * M) : M;
  const float* wf1 = reinterpret_cast<const float*>(w1);
  const float* wf2 = reinterpret_cast<const float*>(w2);
  const int64_t ldw1 = rb1 >> 2;
  const int64_t ldw2 = rb2 >> 2;
  if (total_rows <= 16) {
    if (n_tok >= 1024) {
      const unsigned g = static_cast<unsigned>((n_tok + 7) / 8);
      pf_f32_narrow_f16x_kernel<8, 2><<<g, 256, 0, s>>>(wf1, ldw1, wf2, ldw2, x_hi, n_tok, M, K, y1, ldy1, y2, ldy2);
    } else {
      const unsigned g = static_cast<unsigned>((n_tok + 3) / 4);
      pf_f32_narrow_f16x_kernel<4, 2><<<g, 256, 0, s>>>(wf1, ldw1, wf2, ldw2, x_hi, n_tok, M, K, y1, ldy1, y2, ldy2);
    }
    return true;
  }
  if (total_rows <= 32) {
    const unsigned g = static_cast<unsigned>((n_tok + 3) / 4);
    pf_f32_narrow_f16x_kernel<4, 4><<<g, 256, 0, s>>>(wf1, ldw1, wf2, ldw2, x_hi, n_tok, M, K, y1, ldy1, y2, ldy2);
    return true;
  }
  if (total_rows <= 64) {
    const unsigned g = static_cast<unsigned>((n_tok + 3) / 4);
    pf_f32_narrow_f16x_kernel<4, 8><<<g, 256, 0, s>>>(wf1, ldw1, wf2, ldw2, x_hi, n_tok, M, K, y1, ldy1, y2, ldy2);
    return true;
  }
  if (total_rows <= 96) {
    const unsigned g = static_cast<unsigned>((n_tok + 3) / 4);
    pf_f32_narrow_f16x_kernel<4, 12><<<g, 256, 0, s>>>(wf1, ldw1, wf2, ldw2, x_hi, n_tok, M, K, y1, ldy1, y2, ldy2);
    return true;
  }
  return false;
}

void pf_tpep_cublas_prepare_x_and_gemm_locked(TpCublasDev& D, const PfGemmArgs& a, const __half* w_f16,
                                              bool hilo, cudaStream_t s, float alpha, bool out_f16) {
  auto& api = g_cublas_api;
  pf_tpep_cublas_bind_stream_locked(D, s);
  const float one = 1.0f, zero = 0.0f;
  const int c_type = (out_f16 && !hilo) ? TpCublasApi::R_16F : TpCublasApi::R_32F;
  const size_t need_e = static_cast<size_t>(a.n_tok) * static_cast<size_t>(a.K);
  const size_t avail_cap = hilo ? std::min(D.x_cap, D.xlo_cap) : D.x_cap;
  const bool ext_hit = (!hilo && D.x_hi_ext != nullptr &&
                        D.last_raw_x == a.raw_x && D.last_ldx == a.raw_ldx &&
                        D.last_K == a.K && D.last_n == a.n_tok && D.last_stream == s);
  if (ext_hit || avail_cap >= need_e) {
    const bool hit = ext_hit || (D.last_raw_x == a.raw_x && D.last_ldx == a.raw_ldx &&
                                 D.last_K == a.K && D.last_n == a.n_tok &&
                                 D.last_stream == s && (!hilo || D.last_hilo));
    const __half* b_ptr = ext_hit ? D.x_hi_ext : D.x_hi;
    if (!hit) {
      const size_t total4 = static_cast<size_t>(a.n_tok) * static_cast<size_t>(a.K >> 2);
      const unsigned g = static_cast<unsigned>(std::clamp<size_t>((total4 + 255) / 256, 1, 65535));
      pf_tpep_x_to_f16_kernel<<<g, 256, 0, s>>>(a.raw_x, a.raw_ldx, a.n_tok, a.K, D.x_hi, hilo ? D.x_lo : nullptr);
      D.last_raw_x = a.raw_x;
      D.x_hi_ext = nullptr;
      D.last_ldx = a.raw_ldx;
      D.last_K = a.K;
      D.last_n = a.n_tok;
      D.last_hilo = hilo;
      D.last_stream = s;
      b_ptr = D.x_hi;
    }
    if (!hilo && c_type == TpCublasApi::R_32F &&
        pf_try_launch_f16_narrow_m_epi(w_f16, b_ptr, a.n_tok, a.M, a.K, alpha, a.y, a.ldy, a.epi, s)) {
      if (a.y == D.last_raw_x) {
        D.last_raw_x = nullptr;
        D.x_hi_ext = nullptr;
      }
      return;
    }
    int rc = api.gemm_ex_fn(D.handle, TpCublasApi::OP_T, TpCublasApi::OP_N,
                            a.M, a.n_tok, a.K, &alpha,
                            w_f16, TpCublasApi::R_16F, a.K,
                            b_ptr, TpCublasApi::R_16F, a.K,
                            &zero, a.y, c_type, static_cast<int>(a.ldy),
                            TpCublasApi::COMPUTE_32F, TpCublasApi::GEMM_DEFAULT_TC);
    if (rc != 0) fail("prefill tp_ep: cublasGemmEx(hi) failed rc={}", rc);
    if (hilo) {
      rc = api.gemm_ex_fn(D.handle, TpCublasApi::OP_T, TpCublasApi::OP_N,
                          a.M, a.n_tok, a.K, &alpha,
                          w_f16, TpCublasApi::R_16F, a.K,
                          D.x_lo, TpCublasApi::R_16F, a.K,
                          &one, a.y, TpCublasApi::R_32F, static_cast<int>(a.ldy),
                          TpCublasApi::COMPUTE_32F, TpCublasApi::GEMM_DEFAULT_TC);
      if (rc != 0) fail("prefill tp_ep: cublasGemmEx(lo) failed rc={}", rc);
    }
  } else {
    // Tight-VRAM row-sliced cuBLAS path: never falls back to slow non-cuBLAS on tight ranks
    D.last_raw_x = nullptr;
    D.x_hi_ext = nullptr;
    const int max_r = std::max(1, static_cast<int>(avail_cap / static_cast<size_t>(a.K)));
    for (int r0 = 0; r0 < a.n_tok; r0 += max_r) {
      const int nr = std::min(max_r, a.n_tok - r0);
      const float* xr = a.raw_x + static_cast<size_t>(r0) * static_cast<size_t>(a.raw_ldx);
      void* yr = (c_type == TpCublasApi::R_16F)
                     ? static_cast<void*>(reinterpret_cast<__half*>(a.y) + static_cast<size_t>(r0) * static_cast<size_t>(a.ldy))
                     : static_cast<void*>(a.y + static_cast<size_t>(r0) * static_cast<size_t>(a.ldy));
      const size_t total4 = static_cast<size_t>(nr) * static_cast<size_t>(a.K >> 2);
      const unsigned g = static_cast<unsigned>(std::clamp<size_t>((total4 + 255) / 256, 1, 65535));
      pf_tpep_x_to_f16_kernel<<<g, 256, 0, s>>>(xr, a.raw_ldx, nr, a.K, D.x_hi, hilo ? D.x_lo : nullptr);
      int rc = api.gemm_ex_fn(D.handle, TpCublasApi::OP_T, TpCublasApi::OP_N,
                              a.M, nr, a.K, &alpha,
                              w_f16, TpCublasApi::R_16F, a.K,
                              D.x_hi, TpCublasApi::R_16F, a.K,
                              &zero, yr, c_type, static_cast<int>(a.ldy),
                              TpCublasApi::COMPUTE_32F, TpCublasApi::GEMM_DEFAULT_TC);
      if (rc != 0) fail("prefill tp_ep: cublasGemmEx(hi slice) failed rc={}", rc);
      if (hilo) {
        rc = api.gemm_ex_fn(D.handle, TpCublasApi::OP_T, TpCublasApi::OP_N,
                            a.M, nr, a.K, &alpha,
                            w_f16, TpCublasApi::R_16F, a.K,
                            D.x_lo, TpCublasApi::R_16F, a.K,
                            &one, yr, TpCublasApi::R_32F, static_cast<int>(a.ldy),
                            TpCublasApi::COMPUTE_32F, TpCublasApi::GEMM_DEFAULT_TC);
        if (rc != 0) fail("prefill tp_ep: cublasGemmEx(lo slice) failed rc={}", rc);
      }
    }
  }
  if (a.epi != EPI_NONE && c_type == TpCublasApi::R_32F) {
    const size_t tot = static_cast<size_t>(a.n_tok) * static_cast<size_t>(a.M);
    if (a.epi == EPI_SILU_DIV4 && !hilo && !ext_hit && D.x_hi_ext == nullptr &&
        a.ldy == a.M && (a.M & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(a.y) & 15u) == 0u &&
        D.x_hi != nullptr && D.x_cap >= tot && a.y != D.last_raw_x) {
      const size_t tot4 = tot >> 2;
      const unsigned g4 = static_cast<unsigned>(std::clamp<size_t>((tot4 + 255) / 256, 1, 65535));
      pf_tpep_apply_epi_silu_div4_f16_kernel<<<g4, 256, 0, s>>>(a.y, D.x_hi, tot4);
      D.last_raw_x = a.y;
      D.x_hi_ext = nullptr;
      D.last_ldx = a.ldy;
      D.last_K = a.M;
      D.last_n = a.n_tok;
      D.last_hilo = false;
      D.last_stream = s;
      return;
    }
    const unsigned g = static_cast<unsigned>(std::clamp<size_t>((tot + 255) / 256, 1, 65535));
    pf_tpep_apply_epi_kernel<<<g, 256, 0, s>>>(a.y, a.ldy, a.n_tok, a.M, a.epi);
  }
  if (a.y == D.last_raw_x) {
    D.last_raw_x = nullptr;
    D.x_hi_ext = nullptr;
  }
}

void pf_tpep_cublas_prepare_x_and_gemm(TpCublasDev& D, const PfGemmArgs& a, const __half* w_f16,
                                       bool hilo, cudaStream_t s, float alpha, bool out_f16) {
  std::lock_guard<std::mutex> lk(D.op_mu);
  pf_tpep_cublas_prepare_x_and_gemm_locked(D, a, w_f16, hilo, s, alpha, out_f16);
}

// Fast 1-row FP32 vector dot product (e.g., shg: M=1, K=2048) reading cached FP16 x_hi (half BW!) or float4 raw_x.
__global__ void __launch_bounds__(256, 4) pf_f32_vec1_dot_f16x_kernel(
    const float* __restrict__ w, const __half* __restrict__ x_hi, int n_tok, int K, float* __restrict__ y, int64_t ldy) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int tok = static_cast<int>(blockIdx.x) * 8 + warp;
  if (tok >= n_tok) return;
  const int k4 = K >> 2;
  const float4* w4 = reinterpret_cast<const float4*>(w);
  const uint2* x4 = reinterpret_cast<const uint2*>(x_hi + static_cast<int64_t>(tok) * K);
  float acc = 0.f;
  for (int i4 = lane; i4 < k4; i4 += 32) {
    const float4 wv = __ldg(w4 + i4);
    const uint2 xv = __ldg(x4 + i4);
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
    acc = fmaf(wv.x, f01.x, fmaf(wv.y, f01.y, fmaf(wv.z, f23.x, fmaf(wv.w, f23.y, acc))));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) y[static_cast<int64_t>(tok) * ldy] = acc;
}

__global__ void __launch_bounds__(256, 4) pf_f32_vec1_dot_f32x_kernel(
    const float* __restrict__ w, const float* __restrict__ raw_x, int64_t raw_ldx, int n_tok, int K,
    float* __restrict__ y, int64_t ldy) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int tok = static_cast<int>(blockIdx.x) * 8 + warp;
  if (tok >= n_tok) return;
  const int k4 = K >> 2;
  const float4* w4 = reinterpret_cast<const float4*>(w);
  const float4* x4 = reinterpret_cast<const float4*>(raw_x + static_cast<int64_t>(tok) * raw_ldx);
  float acc = 0.f;
  for (int i4 = lane; i4 < k4; i4 += 32) {
    const float4 wv = __ldg(w4 + i4);
    const float4 xv = __ldg(x4 + i4);
    acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) y[static_cast<int64_t>(tok) * ldy] = acc;
}

bool pf_tpep_cublas_try_f32_dense(const PfGemmArgs& a, cudaStream_t s) {
  static const int env_mode = [] {
    const char* e = std::getenv("VX_PF_F32_CUBLAS");
    return (e && *e) ? std::atoi(e) : 1;
  }();
  if (env_mode == 0 || a.hilo || a.sm61_dp4a == 0 || a.n_tok < 16 || (a.row_bytes & 3) != 0) return false;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return false;
  if (a.M == 1 && a.epi == EPI_NONE && (a.K & 3) == 0 && (a.raw_ldx & 3) == 0 && a.raw_x && a.w && a.y &&
      (reinterpret_cast<uintptr_t>(a.w) & 15u) == 0u && (reinterpret_cast<uintptr_t>(a.raw_x) & 15u) == 0u) {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && pf_tpep_cublas_is_tpep_active(dev)) {
      auto& D = g_cublas_dev[dev];
      std::lock_guard<std::mutex> op_lk(D.op_mu);
      const bool hit = (D.last_raw_x == a.raw_x && D.last_ldx == a.raw_ldx &&
                        D.last_K == a.K && D.last_n == a.n_tok && D.last_stream == s);
      const __half* x_ptr = hit ? (D.x_hi_ext ? D.x_hi_ext : D.x_hi) : nullptr;
      const unsigned g = static_cast<unsigned>((a.n_tok + 7) / 8);
      if (x_ptr != nullptr) {
        pf_f32_vec1_dot_f16x_kernel<<<g, 256, 0, s>>>(reinterpret_cast<const float*>(a.w), x_ptr, a.n_tok, a.K, a.y, a.ldy);
      } else {
        pf_f32_vec1_dot_f32x_kernel<<<g, 256, 0, s>>>(reinterpret_cast<const float*>(a.w), a.raw_x, a.raw_ldx, a.n_tok, a.K, a.y, a.ldy);
      }
      if (a.y == D.last_raw_x) { D.last_raw_x = nullptr; D.x_hi_ext = nullptr; }
      return true;
    }
  }
  if (a.M >= 2 && a.M <= 48 && a.epi == EPI_NONE && (a.K & 7) == 0 && a.raw_x && a.w && a.y) {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 &&
        !pf_tpep_device_shared(dev) && pf_tpep_cublas_is_tpep_active(dev)) {
      auto& D = g_cublas_dev[dev];
      std::lock_guard<std::mutex> op_lk(D.op_mu);
      const bool hit = (D.last_raw_x == a.raw_x && D.last_ldx == a.raw_ldx &&
                        D.last_K == a.K && D.last_n == a.n_tok && D.last_stream == s);
      const __half* x_ptr = hit ? (D.x_hi_ext ? D.x_hi_ext : D.x_hi) : nullptr;
      if (x_ptr != nullptr &&
          pf_launch_f32_narrow_f16x(a.w, a.row_bytes, nullptr, 0, x_ptr, a.n_tok, a.M, a.K, a.y, a.ldy, nullptr, 0, s)) {
        if (a.y == D.last_raw_x) { D.last_raw_x = nullptr; D.x_hi_ext = nullptr; }
        return true;
      }
    }
  }
  if (a.M < 4 || a.n_tok < 32) return false;
  const int lda = static_cast<int>(a.row_bytes >> 2);
  if (lda < a.K || a.raw_ldx < a.K || a.ldy < a.M) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  const int cc_maj = pf_tpep_dev_cc_major(dev);
  if (cc_maj < 7 || pf_tpep_device_shared(dev)) return false;
  auto& D = g_cublas_dev[dev];
  std::lock_guard<std::mutex> op_lk(D.op_mu);
  if (!pf_tpep_cublas_ensure_ready_locked(dev, 0, 0, false, s)) {
#if defined(CX_ARCH_PACK_AMPERE)
    if (pf_tpep_cublas_is_tpep_active(dev) &&
        vx::arch::ampere_pf_imma_dense::try_launch_f32_dense(a, s, pf_tpep_dev_cc(dev))) {
      if (a.y == D.last_raw_x) { D.last_raw_x = nullptr; D.x_hi_ext = nullptr; }
      return true;
    }
#endif
    return false;
  }
  auto& api = g_cublas_api;
  pf_tpep_cublas_bind_stream_locked(D, s);
  const float one = 1.0f, zero = 0.0f;
  const int compute_t = (!a.exact_f32 && env_mode >= 2 && cc_maj >= 8) ? TpCublasApi::COMPUTE_32F_FAST_TF32 : TpCublasApi::COMPUTE_32F;
  const int rc = api.gemm_ex_fn(D.handle, TpCublasApi::OP_T, TpCublasApi::OP_N,
                                a.M, a.n_tok, a.K, &one,
                                a.w, TpCublasApi::R_32F, lda,
                                a.raw_x, TpCublasApi::R_32F, static_cast<int>(a.raw_ldx),
                                &zero, a.y, TpCublasApi::R_32F, static_cast<int>(a.ldy),
                                compute_t, TpCublasApi::GEMM_DEFAULT);
  if (rc != 0) return false;
  if (a.epi != EPI_NONE) {
    const size_t tot = static_cast<size_t>(a.n_tok) * static_cast<size_t>(a.M);
    const unsigned g = static_cast<unsigned>(std::clamp<size_t>((tot + 255) / 256, 1, 65535));
    pf_tpep_apply_epi_kernel<<<g, 256, 0, s>>>(a.y, a.ldy, a.n_tok, a.M, a.epi);
  }
  if (a.y == D.last_raw_x) {
    D.last_raw_x = nullptr;
    D.x_hi_ext = nullptr;
  }
  return true;
}

bool pf_tpep_f32_pair_f16x(int dev, const uint8_t* w1, int64_t rb1, const uint8_t* w2, int64_t rb2,
                           const float* raw_x, int64_t raw_ldx, int n_tok, int M, int K,
                           float* y1, int64_t ldy1, float* y2, int64_t ldy2, cudaStream_t s) {
  ProfScope ps(34, "f32_pair_f16x", s);
  if (!pf_f32_pair_env_on() || dev < 0 || dev >= 64 || !w1 || !w2 || !raw_x || !y1 || !y2) return false;
  if (n_tok < 16 || M < 1 || M > 48 || K <= 0 || (K & 7) != 0 || (raw_ldx & 3) != 0) return false;
  if (pf_tpep_device_shared(dev) || !pf_tpep_cublas_is_tpep_active(dev) || !pf_tpep_cublas_enabled(false)) return false;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return false;
  auto& D = g_cublas_dev[dev];
  std::lock_guard<std::mutex> op_lk(D.op_mu);
  const bool hit = (D.last_raw_x == raw_x && D.last_ldx == raw_ldx &&
                    D.last_K == K && D.last_n == n_tok && D.last_stream == s);
  const __half* x_ptr = hit ? (D.x_hi_ext ? D.x_hi_ext : D.x_hi) : nullptr;
  if (!x_ptr) return false;
  if (!pf_launch_f32_narrow_f16x(w1, rb1, w2, rb2, x_ptr, n_tok, M, K, y1, ldy1, y2, ldy2, s)) return false;
  if (y1 == D.last_raw_x || y2 == D.last_raw_x) {
    D.last_raw_x = nullptr;
    D.x_hi_ext = nullptr;
  }
  VX_CK(cudaGetLastError());
  return true;
}

#if defined(CX_ARCH_PACK_AMPERE)
static void pf_tpep_cublas_sync_after_imma(int dev, const float* raw_x, const void* y_dst) {
  if (dev < 0 || dev >= 64) return;
  auto& D = g_cublas_dev[dev];
  std::lock_guard<std::mutex> lk(D.op_mu);
  if (D.last_raw_x == y_dst || (D.x_hi_ext != nullptr && D.last_raw_x != raw_x)) {
    D.last_raw_x = nullptr;
    D.x_hi_ext = nullptr;
  }
}
#endif

void pf_launch_hc_q8s(const PfGemmArgs& a, bool is_up, dim3 grid, cudaStream_t s) {
  ProfScope ps(is_up ? 1 : 0, is_up ? "hc_q8s_up" : "hc_q8s_down", s);
  const bool hilo = (a.hilo != 0) && (a.xl != nullptr);
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  const bool capturing = (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
  int dev = 0;
  const bool dev_ok = (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64);
#if defined(CX_ARCH_PACK_AMPERE)
  if (!hilo && dev_ok && !pf_tpep_device_shared(dev) && pf_tpep_cublas_is_tpep_active(dev) &&
      vx::arch::ampere_pf_imma_dense::try_launch_hc_q8s(
          a, is_up, nullptr, s, pf_tpep_dev_cc(dev), pf_tpep_cublas_api_ok())) {
    pf_tpep_cublas_sync_after_imma(dev, a.raw_x, a.y);
    VX_CK(cudaGetLastError());
    return;
  }
#endif
  if (!capturing && dev_ok) {
    if (!pf_tpep_device_shared(dev) && pf_tpep_cublas_is_tpep_active(dev) && pf_tpep_cublas_enabled(hilo) &&
        a.raw_x && a.n_tok >= 16 && (a.K & 7) == 0 && (a.raw_ldx & 3) == 0) {
      const size_t w_e = static_cast<size_t>(a.M) * static_cast<size_t>(a.K);
      const size_t x_e = static_cast<size_t>(a.n_tok) * static_cast<size_t>(a.K);
      auto& D = g_cublas_dev[dev];
      std::lock_guard<std::mutex> op_lk(D.op_mu);
      if (pf_tpep_cublas_ensure_ready_locked(dev, w_e, x_e, hilo, s)) {
        pf_launch_deq_q8s_f16(is_up, a.w, a.row_bytes, a.M, a.K, D.w_f16, s);
        pf_tpep_cublas_prepare_x_and_gemm_locked(D, a, D.w_f16, hilo, s, 1.0f / 64.0f);
        VX_CK(cudaGetLastError());
        return;
      }
    }
  }
#if defined(CX_ARCH_PACK_AMPERE)
  if (vx::arch::ampere_pf_ops::try_launch_hc_q8s_ampere(pf_tpep_dev_cc_major(dev), a, is_up, hilo, grid, s)) {
    VX_CK(cudaGetLastError());
    return;
  }
#endif
  if (!is_up) {
    const dim3 sk_grid(static_cast<unsigned>((a.M + 31) / 32), grid.y);
    if (hilo) pf_gemm_q8s_down_kernel<true><<<sk_grid, kPfThreads, kQ8sDownSmem, s>>>(a);
    else pf_gemm_q8s_down_kernel<false><<<sk_grid, kPfThreads, kQ8sDownSmem, s>>>(a);
  } else {
    if (a.K == 256) {
      if (hilo) pf_gemm_q8s_up_kernel<true, 256><<<grid, kPfThreads, kQ8sUpSmem, s>>>(a);
      else pf_gemm_q8s_up_kernel<false, 256><<<grid, kPfThreads, kQ8sUpSmem, s>>>(a);
    } else {
      if (hilo) pf_gemm_q8s_up_kernel<true, 320><<<grid, kPfThreads, kQ8sUpSmem, s>>>(a);
      else pf_gemm_q8s_up_kernel<false, 320><<<grid, kPfThreads, kQ8sUpSmem, s>>>(a);
    }
  }
  VX_CK(cudaGetLastError());
}

bool pf_hc_up_q8s_f16_out(int dev, const PfGemmArgs& a, __half* y_f16, cudaStream_t s) {
  ProfScope ps(1, "hc_q8s_up", s);
  if (dev < 0 || dev >= 64 || !y_f16 || a.hilo != 0 || !a.raw_x || a.n_tok < 16 || (a.K & 7) != 0 || (a.raw_ldx & 3) != 0)
    return false;
  if (pf_tpep_device_shared(dev) || !pf_tpep_cublas_is_tpep_active(dev)) return false;
#if defined(CX_ARCH_PACK_AMPERE)
  if (vx::arch::ampere_pf_imma_dense::try_launch_hc_q8s(
          a, true, y_f16, s, pf_tpep_dev_cc(dev), pf_tpep_cublas_api_ok())) {
    pf_tpep_cublas_sync_after_imma(dev, a.raw_x, y_f16);
    VX_CK(cudaGetLastError());
    return true;
  }
#endif
  if (!pf_tpep_cublas_enabled(false)) return false;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return false;
  const size_t w_e = static_cast<size_t>(a.M) * static_cast<size_t>(a.K);
  const size_t x_e = static_cast<size_t>(a.n_tok) * static_cast<size_t>(a.K);
  auto& D = g_cublas_dev[dev];
  std::lock_guard<std::mutex> op_lk(D.op_mu);
  if (!pf_tpep_cublas_ensure_ready_locked(dev, w_e, x_e, false, s)) return false;
  pf_launch_deq_q8s_f16(true, a.w, a.row_bytes, a.M, a.K, D.w_f16, s);
  PfGemmArgs af = a;
  af.y = reinterpret_cast<float*>(y_f16);
  pf_tpep_cublas_prepare_x_and_gemm_locked(D, af, D.w_f16, false, s, 1.0f / 64.0f, /*out_f16=*/true);
  VX_CK(cudaGetLastError());
  return true;
}

bool pf_hc_up_mix_q8s_f16_fused(int dev, const exec::WindowHeader* hdr, const PfGemmArgs& a,
                                const __half* normed_f16, Dims d, float* mixed, cudaStream_t s) {
  if (dev < 0 || dev >= 64 || !normed_f16 || !mixed || a.hilo != 0 || !a.raw_x || a.n_tok < 16) return false;
  if (pf_tpep_device_shared(dev) || !pf_tpep_cublas_is_tpep_active(dev)) return false;
#if defined(CX_ARCH_PACK_AMPERE)
  if (!pf_tpep_imma_dense_active(dev)) return false;
  ProfScope ps(1, "hc_q8s_up_mix", s);
  const int32_t* d_nr = hdr ? &hdr->n_rows : nullptr;
  if (vx::arch::ampere_pf_imma_dense::try_launch_hc_q8s_up_mix(
          a, d_nr, normed_f16, d.H, d.HC, mixed, s, pf_tpep_dev_cc(dev), pf_tpep_cublas_api_ok())) {
    pf_tpep_cublas_invalidate_x(dev);
    VX_CK(cudaGetLastError());
    return true;
  }
#else
  (void)hdr; (void)d; (void)s;
#endif
  return false;
}

void pf_launch_gdn_gch_tpep(bool use_gch6, dim3 grid, cudaStream_t s,
                            const PfGroup* groups, const exec::RequestSlot* slots, Pools p, int gl,
                            const float* conv_out, const float* a_in, const float* b_in,
                            const float* A, const float* dt_bias, Dims d, float* o_out,
                            int gch_min, unsigned* flag, int max_group_rows) {
  int dev = 0; if (cudaGetDevice(&dev) == cudaSuccess) pf_tpep_cublas_invalidate_x(dev);
  ProfScope ps(2, "gdn_gch6_tpep", s);
#if defined(CX_ARCH_PACK_AMPERE)
  if (use_gch6 && max_group_rows > 0 && !pf_tpep_device_shared(dev) &&
      vx::arch::ampere_pf_ops::try_launch_gdn_ampere(
          dev, pf_tpep_dev_cc_major(dev), grid, s, groups, slots, p, gl,
          conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag, max_group_rows)) {
    VX_CK(cudaGetLastError());
    return;
  }
#else
  (void)max_group_rows;
#endif
  if (use_gch6) {
    const dim3 g4(grid.x, grid.y, 4u);
    if (d.k_heads == 4 && d.v_heads == 12 && d.conv_dim == 2560)
      pf_gdn_gch6_tpep_v4_kernel<4, 12, 2560><<<g4, 256, kPfGch6V4Smem, s>>>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
    else if (d.k_heads == 4 && d.v_heads == 8 && d.conv_dim == 2048)
      pf_gdn_gch6_tpep_v4_kernel<4, 8, 2048><<<g4, 256, kPfGch6V4Smem, s>>>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
    else if (d.k_heads == 8 && d.v_heads == 16 && d.conv_dim == 4096)
      pf_gdn_gch6_tpep_v4_kernel<8, 16, 4096><<<g4, 256, kPfGch6V4Smem, s>>>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
    else if (d.k_heads == 16 && d.v_heads == 32 && d.conv_dim == 8192)
      pf_gdn_gch6_tpep_v4_kernel<16, 32, 8192><<<g4, 256, kPfGch6V4Smem, s>>>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
    else if (d.k_heads == 8 && d.v_heads == 24 && d.conv_dim == 5120)
      pf_gdn_gch6_tpep_v4_kernel<8, 24, 5120><<<g4, 256, kPfGch6V4Smem, s>>>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
    else if (d.k_heads == 16 && d.v_heads == 48 && d.conv_dim == 10240)
      pf_gdn_gch6_tpep_v4_kernel<16, 48, 10240><<<g4, 256, kPfGch6V4Smem, s>>>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
    else
      pf_gdn_gch6_tpep_kernel<<<grid, 256, kPfGch6Smem, s>>>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
  } else {
    pf_gdn_gch_compact_tpep_kernel<<<grid, 256, kPfGchCompactSmem, s>>>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
  }
  VX_CK(cudaGetLastError());
}

bool pf_tpep_try_launch_qsa_attn_ampere(int cc_major, int optin_smem, bool is_dense_causal, int n_rows, cudaStream_t s,
                                        const exec::WindowHeader* hdr, const exec::Row* rows,
                                        const exec::RequestSlot* slots, Pools p, int ql,
                                        const float* q, const float* qg, const int32_t* sel, const int32_t* n_sel,
                                        int sel_stride, Dims d, float* att, bool hilo) {
#if defined(CX_ARCH_PACK_AMPERE)
  if (!vx::arch::ampere_pf_ops::pf_ampere_qsa_enabled()) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess) pf_tpep_cublas_invalidate_x(dev);
  ProfScope ps(is_dense_causal ? 6 : 3, is_dense_causal ? "qsa_fa2_ampere" : "qsa_sparse_ampere", s);
  {
    vx::arch::ampere_pf_attn_sm86::QsaSm86Params qp{};
    qp.hdr = hdr;
    qp.rows = rows;
    qp.slots = slots;
    qp.k = p.k;
    qp.v = p.v;
    qp.k_scale = p.k_scale;
    qp.v_scale = p.v_scale;
    qp.k_ram = p.k_ram;
    qp.v_ram = p.v_ram;
    qp.k_scale_ram = p.k_scale_ram;
    qp.v_scale_ram = p.v_scale_ram;
    qp.block_table = p.block_table;
    qp.n_pages_total = static_cast<int>(p.n_pages_total);
    qp.n_vram_pages = static_cast<int>(p.vram_pages_stride());
    qp.n_ram_pages = static_cast<int>(p.n_ram_pages);
    qp.kv_mode = p.kv_mode;
    qp.ql = ql;
    qp.q_heads = d.q_heads;
    qp.kv_heads = d.kv_heads;
    qp.hd = d.hd;
    qp.page = d.page;
    qp.max_pages = d.max_pages;
    qp.q = q;
    qp.qg = qg;
    qp.sel = sel;
    qp.n_sel = n_sel;
    qp.sel_stride = sel_stride;
    qp.att = att;
    if (vx::arch::ampere_pf_attn_sm86::try_launch_qsa_sm86(
            dev, cc_major, optin_smem, is_dense_causal, n_rows, hilo, qp, s)) {
      VX_CK(cudaGetLastError());
      return true;
    }
  }
  if (vx::arch::ampere_pf_ops::try_launch_qsa_ampere(
          cc_major, optin_smem, is_dense_causal, n_rows, s, hdr, rows, slots, p, ql,
          q, qg, sel, n_sel, sel_stride, d, att, hilo)) {
    VX_CK(cudaGetLastError());
    return true;
  }
  return false;
#else
  (void)cc_major; (void)optin_smem; (void)is_dense_causal; (void)n_rows; (void)s;
  (void)hdr; (void)rows; (void)slots; (void)p; (void)ql; (void)q; (void)qg;
  (void)sel; (void)n_sel; (void)sel_stride; (void)d; (void)att; (void)hilo;
  return false;
#endif
}

bool pf_tpep_qsa_attn_tc_g6_supported(vx::KvMode kv_mode, int cc_major, int optin_smem) {
  const char* env = std::getenv("VX_PF_TPEP_ATTN_TC_G6");
  const bool on = !env || !*env || std::atoi(env) != 0;
  return on && (kv_mode == vx::KvMode::F16 || kv_mode == vx::KvMode::Int8 || kv_mode == vx::KvMode::Q4 ||
                kv_mode == vx::KvMode::K16V8 || kv_mode == vx::KvMode::K8V4) &&
         cc_major >= 7 && optin_smem >= static_cast<int>(sizeof(PfAttnSmemG6));
}

bool pf_tpep_qsa_attn_tc_g4_supported(vx::KvMode kv_mode, int cc_major, int optin_smem) {
  return (kv_mode == vx::KvMode::F16 || kv_mode == vx::KvMode::Int8 || kv_mode == vx::KvMode::Q4 ||
          kv_mode == vx::KvMode::K16V8 || kv_mode == vx::KvMode::K8V4) &&
         cc_major >= 7 && optin_smem >= static_cast<int>(sizeof(PfAttnSmemG4));
}

bool pf_tpep_sp_enabled() {
  static const int on = [] {
    const char* s = std::getenv("VX_PF_TPEP_SP");
    return (s && *s) ? std::atoi(s) : 1;
  }();
  return on != 0;
}

bool pf_tpep_fp16_wire_enabled(bool hilo) {
  if (hilo) return false;  // lossless hilo ALWAYS uses FP32 NVLink wire
  static const int on = [] {
    const char* s = std::getenv("VX_PF_TPEP_FP16_WIRE");
    return (s && *s) ? std::atoi(s) : 1;  // opt-in pf_hi defaults to FP16 wire
  }();
  return on != 0;
}

bool pf_tpep_cublas_fmt_supported(uint32_t type) {
  if (!pf_tpep_cublas_api_ok()) return false;
  switch (type) {
    case T_Q8_0: case T_BF16: case T_F16:
    case T_Q6_K: case T_Q4_K: case T_Q5_K: case T_IQ4_XS:
    case T_IQ4_NL: case T_Q4_0: case T_Q5_0:
      return true;
    default:
      return false;
  }
}

bool pf_tpep_can_skip_prep_dense_ex(int dev, bool hilo, int n_tok, int K, size_t max_w_elems,
                                    bool all_native_ok, bool all_cublas_ok, cudaStream_t s) {
  if (dev < 0 || dev >= 64 || pf_tpep_device_shared(dev)) return false;
  if (pf_tpep_dev_cc_major(dev) < 7 || !pf_tpep_cublas_is_tpep_active(dev)) return false;
  if (n_tok < 16 || (K & 31) != 0) return false;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return false;
#if defined(CX_ARCH_PACK_AMPERE)
  if (!hilo && all_native_ok && pf_tpep_imma_dense_active(dev) &&
      vx::arch::ampere_pf_imma_dense::ensure_x_ws(dev, n_tok, K)) {
    return true;
  }
#else
  (void)all_native_ok;
#endif
  if (all_cublas_ok && pf_tpep_cublas_enabled(hilo) &&
      pf_tpep_cublas_ensure_ready(dev, max_w_elems, static_cast<size_t>(n_tok) * static_cast<size_t>(K), hilo, s)) {
    return true;
  }
  return false;
}

bool pf_tpep_can_hc_f16_io(int dev, int n_tok, int K, int up_k, size_t max_w_elems,
                           bool down_native_ok, bool up_native_ok, bool all_cublas_ok, cudaStream_t s) {
  if (up_k <= 0 || (up_k & 31) != 0) return false;
  // Single source of truth: HC FP16 I/O is permitted iff BOTH down(+inject) and up can skip prep_dense().
  return pf_tpep_can_skip_prep_dense_ex(dev, false, n_tok, K, max_w_elems, down_native_ok, all_cublas_ok, s) &&
         pf_tpep_can_skip_prep_dense_ex(dev, false, n_tok, up_k, max_w_elems, up_native_ok, all_cublas_ok, s);
}

void pf_ampere_gdn_bind_ext_ws(int dev, const PfGdnAmpereExtWs* ws) {
#if defined(CX_ARCH_PACK_AMPERE)
  vx::arch::ampere_pf_ops::bind_ext_gdn_ws(dev, ws ? ws->base : nullptr, ws ? ws->bytes : 0);
#else
  (void)dev; (void)ws;
#endif
}

void pf_ampere_q8_imma_bind_ext_ws(int dev, const PfQ8ImmaExtWs* ws) {
#if defined(CX_ARCH_PACK_AMPERE)
  vx::arch::ampere_pf_imma_dense::bind_ext_ws(dev, ws ? ws->base : nullptr, ws ? ws->bytes : 0);
#else
  (void)dev; (void)ws;
#endif
}

void pf_ampere_q8_imma_set_ext_protected(int dev, bool protect) {
#if defined(CX_ARCH_PACK_AMPERE)
  vx::arch::ampere_pf_imma_dense::set_ext_ws_protected(dev, protect);
#else
  (void)dev; (void)protect;
#endif
}

bool pf_tpep_try_gdn_conv_ampere(int dev, int cc_major, const exec::WindowHeader* hdr, const exec::Row* rows,
                                 const int32_t* gfirst, const exec::RequestSlot* slots, kern::Pools p, int gl,
                                 const float* qkv, const float* conv_w, kern::Dims d, int n_rows,
                                 float* conv_out, cudaStream_t s) {
  (void)dev; (void)cc_major; (void)hdr; (void)rows; (void)gfirst; (void)slots;
  (void)p; (void)gl; (void)qkv; (void)conv_w; (void)d; (void)n_rows; (void)conv_out; (void)s;
  return false;
}

void pf_launch_qsa_attn_tc_g6(dim3 grid, cudaStream_t s, const exec::WindowHeader* hdr, const exec::Row* rows,
                              const exec::RequestSlot* slots, Pools p, int ql, const float* q, const float* qg,
                              const int32_t* sel, const int32_t* n_sel, int sel_stride, Dims d, float* att,
                              bool hilo) {
  int dev = 0; if (cudaGetDevice(&dev) == cudaSuccess) pf_tpep_cublas_invalidate_x(dev);
  ProfScope ps(3, "qsa_attn_tc_g6", s);
  const bool use_1limb = !hilo;
  if (p.kv_mode == vx::KvMode::F16) {
    if (use_1limb) pf_qsa_attn_tc_gn_kernel<6, vx::KvMode::F16, false><<<grid, 256, sizeof(PfAttnSmemG6F16), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
    else pf_qsa_attn_tc_gn_kernel<6, vx::KvMode::F16, true><<<grid, 256, sizeof(PfAttnSmemG6), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
  } else if (p.kv_mode == vx::KvMode::Int8) {
    if (use_1limb) pf_qsa_attn_tc_gn_kernel<6, vx::KvMode::Int8, false><<<grid, 256, sizeof(PfAttnSmemG6F16), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
    else pf_qsa_attn_tc_gn_kernel<6, vx::KvMode::Int8, true><<<grid, 256, sizeof(PfAttnSmemG6), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
  } else if (p.kv_mode == vx::KvMode::Q4) {
    if (use_1limb) pf_qsa_attn_tc_gn_kernel<6, vx::KvMode::Q4, false><<<grid, 256, sizeof(PfAttnSmemG6F16), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
    else pf_qsa_attn_tc_gn_kernel<6, vx::KvMode::Q4, true><<<grid, 256, sizeof(PfAttnSmemG6), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
  } else if (p.kv_mode == vx::KvMode::K16V8) {
    if (use_1limb) pf_qsa_attn_tc_gn_kernel<6, vx::KvMode::K16V8, false><<<grid, 256, sizeof(PfAttnSmemG6F16), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
    else pf_qsa_attn_tc_gn_kernel<6, vx::KvMode::K16V8, true><<<grid, 256, sizeof(PfAttnSmemG6), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
  } else if (p.kv_mode == vx::KvMode::K8V4) {
    if (use_1limb) pf_qsa_attn_tc_gn_kernel<6, vx::KvMode::K8V4, false><<<grid, 256, sizeof(PfAttnSmemG6F16), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
    else pf_qsa_attn_tc_gn_kernel<6, vx::KvMode::K8V4, true><<<grid, 256, sizeof(PfAttnSmemG6), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
  } else {
    fail("prefill: pf_qsa_attn_tc_g6 unsupported kv mode");
  }
  VX_CK(cudaGetLastError());
}

void pf_launch_qsa_attn_tc_g4(dim3 grid, cudaStream_t s, const exec::WindowHeader* hdr, const exec::Row* rows,
                              const exec::RequestSlot* slots, Pools p, int ql, const float* q, const float* qg,
                              const int32_t* sel, const int32_t* n_sel, int sel_stride, Dims d, float* att,
                              bool hilo) {
  int dev = 0; if (cudaGetDevice(&dev) == cudaSuccess) pf_tpep_cublas_invalidate_x(dev);
  ProfScope ps(3, "qsa_attn_tc_g4", s);
  const bool use_1limb = !hilo;
  if (p.kv_mode == vx::KvMode::F16) {
    if (use_1limb) pf_qsa_attn_tc_gn_kernel<4, vx::KvMode::F16, false><<<grid, 256, sizeof(PfAttnSmemG4F16), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
    else pf_qsa_attn_tc_gn_kernel<4, vx::KvMode::F16, true><<<grid, 256, sizeof(PfAttnSmemG4), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
  } else if (p.kv_mode == vx::KvMode::Int8) {
    if (use_1limb) pf_qsa_attn_tc_gn_kernel<4, vx::KvMode::Int8, false><<<grid, 256, sizeof(PfAttnSmemG4F16), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
    else pf_qsa_attn_tc_gn_kernel<4, vx::KvMode::Int8, true><<<grid, 256, sizeof(PfAttnSmemG4), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
  } else if (p.kv_mode == vx::KvMode::Q4) {
    if (use_1limb) pf_qsa_attn_tc_gn_kernel<4, vx::KvMode::Q4, false><<<grid, 256, sizeof(PfAttnSmemG4F16), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
    else pf_qsa_attn_tc_gn_kernel<4, vx::KvMode::Q4, true><<<grid, 256, sizeof(PfAttnSmemG4), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
  } else if (p.kv_mode == vx::KvMode::K16V8) {
    if (use_1limb) pf_qsa_attn_tc_gn_kernel<4, vx::KvMode::K16V8, false><<<grid, 256, sizeof(PfAttnSmemG4F16), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
    else pf_qsa_attn_tc_gn_kernel<4, vx::KvMode::K16V8, true><<<grid, 256, sizeof(PfAttnSmemG4), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
  } else if (p.kv_mode == vx::KvMode::K8V4) {
    if (use_1limb) pf_qsa_attn_tc_gn_kernel<4, vx::KvMode::K8V4, false><<<grid, 256, sizeof(PfAttnSmemG4F16), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
    else pf_qsa_attn_tc_gn_kernel<4, vx::KvMode::K8V4, true><<<grid, 256, sizeof(PfAttnSmemG4), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
  } else {
    fail("prefill: pf_qsa_attn_tc_g4 unsupported kv mode");
  }
  VX_CK(cudaGetLastError());
}

bool pf_tpep_is_bucketed_ntiles(const int32_t* n_tiles) {
  if (!n_tiles) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  if (pf_tpep_device_shared(dev)) return false;
  return g_tpep_ntiles_by_dev[dev].load(std::memory_order_relaxed) == n_tiles;
}

bool pf_tpep_is_t64_ntiles(const int32_t* n_tiles) {
  if (!n_tiles) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  if (pf_tpep_device_shared(dev)) return false;
  return g_tpep_t64_ntiles_by_dev[dev].load(std::memory_order_relaxed) == n_tiles;
}

void pf_tpep_split_t64_to_t32(PfGemmArgs& a, dim3& grid, cudaStream_t s) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
  const int need = std::max(64, static_cast<int>(grid.y) * 2);
  auto& S = g_tpep_split_dev[dev];
  PfTile* tiles32 = nullptr;
  int32_t* ntiles32 = nullptr;
  int cap = 0;
  {
    std::lock_guard lk(S.mu);
    if (!S.ntiles32) VX_CK(cudaMalloc(&S.ntiles32, 8 * sizeof(int32_t)));
    if (S.cap < need) {
      if (S.tiles32) {
        (void)cudaFree(S.tiles32);
        S.tiles32 = nullptr;
        S.cap = 0;
      }
      VX_CK(cudaMalloc(&S.tiles32, static_cast<size_t>(need) * sizeof(PfTile)));
      S.cap = need;
    }
    tiles32 = S.tiles32;
    ntiles32 = S.ntiles32;
    cap = S.cap;
  }
  pf_tpep_split_t64_to_t32_kernel<<<1, 1, 0, s>>>(a.tiles, a.n_tiles, tiles32, ntiles32, cap);
  a.tiles = tiles32;
  a.n_tiles = ntiles32;
  grid.y = static_cast<unsigned>(std::min<int>(cap, static_cast<int>(grid.y) * 2));
}

void pf_tpep_moe_plan(const int32_t* chosen, int cells, int ep_lo, int ep_hi, const uint64_t* eptr,
                      int32_t* cnt, int32_t* off, int32_t* fill, PfTile* tiles, int32_t* n_tiles,
                      unsigned long long* route, unsigned int* flags, int32_t* order, cudaStream_t s,
                      bool allow_t64) {
  ProfScope ps(4, "moe_plan", s);
  const int n_local = ep_hi - ep_lo;
  if (n_local <= 0 || n_local > 512) fail("prefill tp_ep: unsupported local expert count {}", n_local);
  static const int env_t64 = [] {
    const char* e = std::getenv("VX_PF_TPEP_MOE_T64");
    return (e && *e) ? std::atoi(e) : 1;
  }();
  const bool use_t64 = allow_t64 && (env_t64 != 0);
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
    if (!pf_tpep_device_shared(dev)) {
      g_tpep_ntiles_by_dev[dev].store(n_tiles, std::memory_order_relaxed);
      g_tpep_t64_ntiles_by_dev[dev].store(use_t64 ? n_tiles : nullptr, std::memory_order_relaxed);
    }
    pf_tpep_cublas_invalidate_x(dev);
  }
  const int bdim = n_local <= 128 ? 128 : (n_local <= 256 ? 256 : 512);
  pf_tpep_moe_hist_kernel<<<(cells + 255) / 256, 256, 0, s>>>(chosen, cells, ep_lo, ep_hi, cnt);
  if (use_t64) {
    pf_tpep_moe_plan_t64_kernel<<<1, bdim, 0, s>>>(cnt, eptr, off, fill, tiles, n_tiles, route, ep_lo, n_local, flags, order);
  } else {
    pf_tpep_moe_plan_kernel<<<1, bdim, 0, s>>>(cnt, eptr, off, fill, tiles, n_tiles, route, ep_lo, n_local, flags, order);
  }
  pf_tpep_moe_scatter_kernel<<<(cells + 255) / 256, 256, 0, s>>>(chosen, cells, ep_lo, ep_hi, off, fill, order);
  VX_CK(cudaGetLastError());
}

void pf_tpep_silu_mul_dyn(const float* g, const float* u, int ff, float* h, int max_npos,
                          const int32_t* n_tiles, const int32_t* order, cudaStream_t s) {
  if (max_npos <= 0) return;
  ProfScope ps(5, "silu_mul_dyn", s);
  if ((ff & 3) == 0) {
    const int ff4 = ff >> 2;
    const int bdim = ff4 <= 160 ? 160 : 256;
    pf_tpep_silu_mul_dyn_f4_kernel<<<dim3((ff4 + bdim - 1) / bdim, std::min(max_npos, 65535)), bdim, 0, s>>>(g, u, ff4, h, n_tiles, order);
  } else {
    pf_tpep_silu_mul_dyn_kernel<<<dim3((ff + 255) / 256, std::min(max_npos, 65535)), 256, 0, s>>>(g, u, ff, h, n_tiles, order);
  }
  VX_CK(cudaGetLastError());
}

void pf_tpep_prep_x_dyn(const float* x, int K, int max_npos, const int32_t* n_tiles, const int32_t* order,
                        __half* xh, __half* xl, float* xs, float* xsum, cudaStream_t s) {
  if (max_npos <= 0) return;
  ProfScope ps(6, "prep_x_dyn", s);
  pf_tpep_prep_x_dyn_kernel<<<max_npos, 128, 0, s>>>(x, K, n_tiles, order, xh, xl, xs, xsum);
  VX_CK(cudaGetLastError());
}

void pf_tpep_hc_mix_sp(const float* mw, const float* normed, Dims d, int n_loc,
                       float* wire_out, float* fp32_loc_out, bool hilo, cudaStream_t s) {
  if (n_loc <= 0) return;
  const int h4 = d.H >> 2;
  const int bdim = (h4 % 160 == 0) ? 160 : 128;
  const dim3 g((h4 + bdim - 1) / bdim, n_loc);
  if (pf_tpep_fp16_wire_enabled(hilo))
    pf_tpep_hc_mix_sp_kernel<true><<<g, bdim, 0, s>>>(mw, normed, d.H, d.HC, n_loc, wire_out, fp32_loc_out);
  else
    pf_tpep_hc_mix_sp_kernel<false><<<g, bdim, 0, s>>>(mw, normed, d.H, d.HC, n_loc, wire_out, fp32_loc_out);
  VX_CK(cudaGetLastError());
}

void pf_tpep_ag_mixed(const PfTpEpView& view, int slot, uint64_t seq, int n, float* mixed,
                      bool hilo, cudaStream_t s) {
  if (n <= 0) return;
  const int h4 = view.H >> 2;
  const int bdim = (h4 % 160 == 0) ? 160 : 128;
  const int max_n_loc = (n + view.world - 1) / view.world;
  const int fslot = static_cast<int>(seq & 3ull);
  const bool fp16_w = pf_tpep_fp16_wire_enabled(hilo);
  __half* x_hi_out = nullptr;
  __half* x_lo_out = nullptr;
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
    auto& D = g_cublas_dev[dev];
    std::lock_guard<std::mutex> op_lk(D.op_mu);
    const size_t x_e = static_cast<size_t>(n) * static_cast<size_t>(view.H);
    if (!pf_tpep_device_shared(dev) && pf_tpep_dev_cc_major(dev) >= 7 &&
        pf_tpep_cublas_is_tpep_active(dev) && pf_tpep_cublas_enabled(hilo) && D.usable && D.x_hi && D.x_cap >= x_e &&
        (!hilo || (D.x_lo && D.xlo_cap >= x_e))) {
      x_hi_out = D.x_hi;
      x_lo_out = hilo ? D.x_lo : nullptr;
      D.last_raw_x = mixed;
      D.x_hi_ext = nullptr;
      D.last_ldx = view.H;
      D.last_K = view.H;
      D.last_n = n;
      D.last_hilo = hilo;
      D.last_stream = s;
    } else {
      D.last_raw_x = nullptr;
      D.x_hi_ext = nullptr;
    }
  }
  if (view.host_mode != 0 && view.host_barrier_fn) {
    int r_lo = 0, n_loc = 0;
    pf_tpep_sp_range(view.rank, view.world, n, r_lo, n_loc);
    const size_t row_b = static_cast<size_t>(view.H) * (fp16_w ? 2ull : 4ull);
    char* hcat = reinterpret_cast<char*>(view.host_red_buf[slot]);
    PfHostDmaDev* D = pf_host_dma_ctx(view.rank);
    __half* f16_stage = x_hi_out;
    if (fp16_w && !f16_stage && dev >= 0 && dev < 64 && !pf_tpep_device_shared(dev)) {
      auto& CD = g_cublas_dev[dev];
      std::lock_guard<std::mutex> op_lk(CD.op_mu);
      if (CD.x_hi && CD.x_cap >= static_cast<size_t>(n) * static_cast<size_t>(view.H)) {
        f16_stage = CD.x_hi;
        CD.last_raw_x = nullptr;
        CD.x_hi_ext = nullptr;
      }
    }
    const bool can_pipe = (D != nullptr) && (!fp16_w || f16_stage != nullptr);
    const int S = pf_host_pipe_slices(n, false);
    if (can_pipe) {
      VX_CK(cudaEventRecord(D->ev_ready, s));
      VX_CK(cudaStreamWaitEvent(D->s_d2h, D->ev_ready, 0));
      // Unpack/copy own n_loc rows on compute stream s (overlaps with D2H on s_d2h, saves 25% H2D)
      if (n_loc > 0) {
        if (fp16_w) {
          pf_tpep_unpack_f16_to_mixed_kernel<<<dim3((h4 + bdim - 1) / bdim, n_loc), bdim, 0, s>>>(
              reinterpret_cast<const uint2*>(view.local_ybuf[slot]), h4, n_loc,
              mixed + static_cast<size_t>(r_lo) * view.H,
              x_hi_out ? (x_hi_out + static_cast<size_t>(r_lo) * view.H) : nullptr);
        } else {
          VX_CK(cudaMemcpyAsync(mixed + static_cast<size_t>(r_lo) * view.H, view.local_ybuf[slot],
                                static_cast<size_t>(n_loc) * row_b, cudaMemcpyDeviceToDevice, s));
        }
      }
      char* dst_base = fp16_w ? reinterpret_cast<char*>(f16_stage) : reinterpret_cast<char*>(mixed);
      for (int k = 0; k <= S; ++k) {
        if (k < S) {
          const int k_lo = (n_loc * k) / S;
          const int k_cnt = (n_loc * (k + 1)) / S - k_lo;
          if (k_cnt > 0) {
            VX_CK(cudaMemcpyAsync(hcat + static_cast<size_t>(r_lo + k_lo) * row_b,
                                  reinterpret_cast<const char*>(view.local_ybuf[slot]) + static_cast<size_t>(k_lo) * row_b,
                                  static_cast<size_t>(k_cnt) * row_b, cudaMemcpyDeviceToHost, D->s_d2h));
          }
          VX_CK(cudaEventRecord(D->ev_d2h[k & 1], D->s_d2h));
        }
        if (k > 0) {
          const int kp = k - 1;
          VX_CK(cudaEventSynchronize(D->ev_d2h[kp & 1]));
          view.host_barrier_fn(view.host_barrier_ctx);
          for (int q = 0; q < view.world; ++q) {
            if (q == view.rank) continue;
            int q_lo = 0, q_n = 0;
            pf_tpep_sp_range(q, view.world, n, q_lo, q_n);
            const int k_lo = (q_n * kp) / S;
            const int k_cnt = (q_n * (kp + 1)) / S - k_lo;
            if (k_cnt > 0) {
              const size_t off_b = static_cast<size_t>(q_lo + k_lo) * row_b;
              VX_CK(cudaMemcpyAsync(dst_base + off_b, hcat + off_b,
                                    static_cast<size_t>(k_cnt) * row_b, cudaMemcpyHostToDevice, D->s_h2d));
            }
          }
        }
      }
      VX_CK(cudaEventRecord(D->ev_h2d, D->s_h2d));
      VX_CK(cudaStreamWaitEvent(s, D->ev_h2d, 0));
      if (fp16_w) {
        pf_tpep_unpack_f16_remote_kernel<<<dim3((h4 + bdim - 1) / bdim, n), bdim, 0, s>>>(
            reinterpret_cast<const uint2*>(f16_stage), h4, n, r_lo, r_lo + n_loc, mixed);
      } else if (dev >= 0 && dev < 64) {
        pf_tpep_cublas_invalidate_x(dev);
      }
      VX_CK(cudaGetLastError());
      return;
    }
    // Non-pipelined fallback: still executes exact S slice barriers so every rank calls host_barrier_fn S times
    // even when one rank has tighter VRAM (f16_stage == nullptr) than its peers.
    if (D != nullptr) {
      VX_CK(cudaEventRecord(D->ev_ready, s));
      VX_CK(cudaStreamWaitEvent(D->s_d2h, D->ev_ready, 0));
    }
    for (int k = 0; k <= S; ++k) {
      if (k < S) {
        const int k_lo = (n_loc * k) / S;
        const int k_cnt = (n_loc * (k + 1)) / S - k_lo;
        if (k_cnt > 0) {
          VX_CK(cudaMemcpyAsync(hcat + static_cast<size_t>(r_lo + k_lo) * row_b,
                                reinterpret_cast<const char*>(view.local_ybuf[slot]) + static_cast<size_t>(k_lo) * row_b,
                                static_cast<size_t>(k_cnt) * row_b, cudaMemcpyDeviceToHost, D ? D->s_d2h : s));
        }
        if (D != nullptr) VX_CK(cudaEventRecord(D->ev_d2h[k & 1], D->s_d2h));
      }
      if (k > 0) {
        const int kp = k - 1;
        if (D != nullptr) VX_CK(cudaEventSynchronize(D->ev_d2h[kp & 1]));
        else VX_CK(cudaStreamSynchronize(s));
        view.host_barrier_fn(view.host_barrier_ctx);
      }
    }
    if (fp16_w) {
      if (n_loc > 0) {
        pf_tpep_unpack_f16_to_mixed_kernel<<<dim3((h4 + bdim - 1) / bdim, n_loc), bdim, 0, s>>>(
            reinterpret_cast<const uint2*>(view.local_ybuf[slot]), h4, n_loc,
            mixed + static_cast<size_t>(r_lo) * view.H,
            x_hi_out ? (x_hi_out + static_cast<size_t>(r_lo) * view.H) : nullptr);
      }
      if (r_lo > 0) {
        VX_CK(cudaMemcpyAsync(view.local_ybuf[slot], hcat, static_cast<size_t>(r_lo) * row_b, cudaMemcpyHostToDevice, s));
        pf_tpep_unpack_f16_to_mixed_kernel<<<dim3((h4 + bdim - 1) / bdim, r_lo), bdim, 0, s>>>(
            reinterpret_cast<const uint2*>(view.local_ybuf[slot]), h4, r_lo, mixed, x_hi_out);
      }
      const int tail_lo = r_lo + n_loc;
      const int tail_n = n - tail_lo;
      if (tail_n > 0) {
        VX_CK(cudaMemcpyAsync(view.local_ybuf[slot], hcat + static_cast<size_t>(tail_lo) * row_b,
                              static_cast<size_t>(tail_n) * row_b, cudaMemcpyHostToDevice, s));
        pf_tpep_unpack_f16_to_mixed_kernel<<<dim3((h4 + bdim - 1) / bdim, tail_n), bdim, 0, s>>>(
            reinterpret_cast<const uint2*>(view.local_ybuf[slot]), h4, tail_n,
            mixed + static_cast<size_t>(tail_lo) * view.H,
            x_hi_out ? (x_hi_out + static_cast<size_t>(tail_lo) * view.H) : nullptr);
      }
    } else {
      if (n_loc > 0) {
        VX_CK(cudaMemcpyAsync(mixed + static_cast<size_t>(r_lo) * view.H, view.local_ybuf[slot],
                              static_cast<size_t>(n_loc) * row_b, cudaMemcpyDeviceToDevice, s));
      }
      if (r_lo > 0) {
        VX_CK(cudaMemcpyAsync(mixed, hcat, static_cast<size_t>(r_lo) * row_b, cudaMemcpyHostToDevice, s));
      }
      const int tail_lo = r_lo + n_loc;
      const int tail_n = n - tail_lo;
      if (tail_n > 0) {
        VX_CK(cudaMemcpyAsync(mixed + static_cast<size_t>(tail_lo) * view.H, hcat + static_cast<size_t>(tail_lo) * row_b,
                              static_cast<size_t>(tail_n) * row_b, cudaMemcpyHostToDevice, s));
      }
      if (dev >= 0 && dev < 64) pf_tpep_cublas_invalidate_x(dev);
    }
    VX_CK(cudaGetLastError());
    return;
  }
  { ProfScope ps(7, "ar_bar1", s); pf_tpep_barrier_kernel<<<1, 32, 0, s>>>(view, fslot, seq); }
  {
    ProfScope ps(10, "sp_ag_mixed", s);
    const int tiles_x = (h4 + bdim - 1) / bdim;
    const dim3 g(static_cast<unsigned>(view.world * tiles_x), max_n_loc);
    if (fp16_w) pf_tpep_ag_mixed_kernel<true><<<g, bdim, 0, s>>>(view, slot, n, mixed, x_hi_out, nullptr);
    else pf_tpep_ag_mixed_kernel<false><<<g, bdim, 0, s>>>(view, slot, n, mixed, x_hi_out, x_lo_out);
  }
  VX_CK(cudaGetLastError());
}

void pf_tpep_ag_ffn(const PfTpEpView& view, int slot, uint64_t seq, int n, int k_keep, float* mixed,
                    int32_t* chosen, float* wts, float* sg, bool hilo, cudaStream_t s) {
  if (n <= 0) return;
  const int h4 = view.H >> 2;
  const int bdim = (h4 % 160 == 0) ? 160 : 128;
  const int max_n_loc = (n + view.world - 1) / view.world;
  const int fslot = static_cast<int>(seq & 3ull);
  const bool fp16_w = pf_tpep_fp16_wire_enabled(hilo);
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess) pf_tpep_cublas_invalidate_x(dev);
  if (view.host_mode != 0 && view.host_barrier_fn) {
    int r_lo = 0, n_loc = 0;
    pf_tpep_sp_range(view.rank, view.world, n, r_lo, n_loc);
    const size_t row_b = static_cast<size_t>(view.H) * (fp16_w ? 2ull : 4ull);
    char* hcat = reinterpret_cast<char*>(view.host_red_buf[slot]);
    PfHostDmaDev* D = pf_host_dma_ctx(view.rank);
    __half* f16_stage = nullptr;
    if (fp16_w && dev >= 0 && dev < 64 && !pf_tpep_device_shared(dev)) {
      auto& CD = g_cublas_dev[dev];
      std::lock_guard<std::mutex> op_lk(CD.op_mu);
      if (CD.x_hi && CD.x_cap >= static_cast<size_t>(n) * static_cast<size_t>(view.H)) {
        f16_stage = CD.x_hi;
        CD.last_raw_x = nullptr;
        CD.x_hi_ext = nullptr;
      }
    }
    const bool can_pipe = (D != nullptr) && (!fp16_w || f16_stage != nullptr);
    const int S = pf_host_pipe_slices(n, false);
    if (can_pipe) {
      VX_CK(cudaEventRecord(D->ev_ready, s));
      VX_CK(cudaStreamWaitEvent(D->s_d2h, D->ev_ready, 0));
      if (n_loc > 0) {
        if (fp16_w) {
          pf_tpep_unpack_f16_to_mixed_kernel<<<dim3((h4 + bdim - 1) / bdim, n_loc), bdim, 0, s>>>(
              reinterpret_cast<const uint2*>(view.local_ybuf[slot]), h4, n_loc,
              mixed + static_cast<size_t>(r_lo) * view.H, nullptr);
        } else {
          VX_CK(cudaMemcpyAsync(mixed + static_cast<size_t>(r_lo) * view.H, view.local_ybuf[slot],
                                static_cast<size_t>(n_loc) * row_b, cudaMemcpyDeviceToDevice, s));
        }
      }
      char* dst_base = fp16_w ? reinterpret_cast<char*>(f16_stage) : reinterpret_cast<char*>(mixed);
      for (int k = 0; k <= S; ++k) {
        if (k < S) {
          if (k == 0 && n_loc > 0) {
            const size_t rstride = static_cast<size_t>((n_loc * k_keep + 31) & ~31);
            VX_CK(cudaMemcpyAsync(view.host_meta_ch[slot] + static_cast<size_t>(r_lo) * k_keep, view.local_rbuf[slot],
                                  static_cast<size_t>(n_loc) * k_keep * sizeof(int32_t), cudaMemcpyDeviceToHost, D->s_d2h));
            VX_CK(cudaMemcpyAsync(view.host_meta_wt[slot] + static_cast<size_t>(r_lo) * k_keep, view.local_rbuf[slot] + rstride,
                                  static_cast<size_t>(n_loc) * k_keep * sizeof(float), cudaMemcpyDeviceToHost, D->s_d2h));
            VX_CK(cudaMemcpyAsync(view.host_meta_sg[slot] + static_cast<size_t>(r_lo), view.local_rbuf[slot] + 2 * rstride,
                                  static_cast<size_t>(n_loc) * sizeof(float), cudaMemcpyDeviceToHost, D->s_d2h));
          }
          const int k_lo = (n_loc * k) / S;
          const int k_cnt = (n_loc * (k + 1)) / S - k_lo;
          if (k_cnt > 0) {
            VX_CK(cudaMemcpyAsync(hcat + static_cast<size_t>(r_lo + k_lo) * row_b,
                                  reinterpret_cast<const char*>(view.local_ybuf[slot]) + static_cast<size_t>(k_lo) * row_b,
                                  static_cast<size_t>(k_cnt) * row_b, cudaMemcpyDeviceToHost, D->s_d2h));
          }
          VX_CK(cudaEventRecord(D->ev_d2h[k & 1], D->s_d2h));
        }
        if (k > 0) {
          const int kp = k - 1;
          VX_CK(cudaEventSynchronize(D->ev_d2h[kp & 1]));
          view.host_barrier_fn(view.host_barrier_ctx);
          if (kp == 0) {
            VX_CK(cudaMemcpyAsync(chosen, view.host_meta_ch[slot], static_cast<size_t>(n) * k_keep * sizeof(int32_t), cudaMemcpyHostToDevice, D->s_h2d));
            VX_CK(cudaMemcpyAsync(wts, view.host_meta_wt[slot], static_cast<size_t>(n) * k_keep * sizeof(float), cudaMemcpyHostToDevice, D->s_h2d));
            VX_CK(cudaMemcpyAsync(sg, view.host_meta_sg[slot], static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice, D->s_h2d));
          }
          for (int q = 0; q < view.world; ++q) {
            if (q == view.rank) continue;
            int q_lo = 0, q_n = 0;
            pf_tpep_sp_range(q, view.world, n, q_lo, q_n);
            const int k_lo = (q_n * kp) / S;
            const int k_cnt = (q_n * (kp + 1)) / S - k_lo;
            if (k_cnt > 0) {
              const size_t off_b = static_cast<size_t>(q_lo + k_lo) * row_b;
              VX_CK(cudaMemcpyAsync(dst_base + off_b, hcat + off_b,
                                    static_cast<size_t>(k_cnt) * row_b, cudaMemcpyHostToDevice, D->s_h2d));
            }
          }
        }
      }
      VX_CK(cudaEventRecord(D->ev_h2d, D->s_h2d));
      VX_CK(cudaStreamWaitEvent(s, D->ev_h2d, 0));
      if (fp16_w) {
        pf_tpep_unpack_f16_remote_kernel<<<dim3((h4 + bdim - 1) / bdim, n), bdim, 0, s>>>(
            reinterpret_cast<const uint2*>(f16_stage), h4, n, r_lo, r_lo + n_loc, mixed);
      }
      VX_CK(cudaGetLastError());
      return;
    }
    // Non-pipelined fallback: still executes exact S slice barriers so every rank calls host_barrier_fn S times.
    if (D != nullptr) {
      VX_CK(cudaEventRecord(D->ev_ready, s));
      VX_CK(cudaStreamWaitEvent(D->s_d2h, D->ev_ready, 0));
    }
    for (int k = 0; k <= S; ++k) {
      if (k < S) {
        cudaStream_t ds = D ? D->s_d2h : s;
        if (k == 0 && n_loc > 0) {
          const size_t rstride = static_cast<size_t>((n_loc * k_keep + 31) & ~31);
          VX_CK(cudaMemcpyAsync(view.host_meta_ch[slot] + static_cast<size_t>(r_lo) * k_keep, view.local_rbuf[slot],
                                static_cast<size_t>(n_loc) * k_keep * sizeof(int32_t), cudaMemcpyDeviceToHost, ds));
          VX_CK(cudaMemcpyAsync(view.host_meta_wt[slot] + static_cast<size_t>(r_lo) * k_keep, view.local_rbuf[slot] + rstride,
                                static_cast<size_t>(n_loc) * k_keep * sizeof(float), cudaMemcpyDeviceToHost, ds));
          VX_CK(cudaMemcpyAsync(view.host_meta_sg[slot] + static_cast<size_t>(r_lo), view.local_rbuf[slot] + 2 * rstride,
                                static_cast<size_t>(n_loc) * sizeof(float), cudaMemcpyDeviceToHost, ds));
        }
        const int k_lo = (n_loc * k) / S;
        const int k_cnt = (n_loc * (k + 1)) / S - k_lo;
        if (k_cnt > 0) {
          VX_CK(cudaMemcpyAsync(hcat + static_cast<size_t>(r_lo + k_lo) * row_b,
                                reinterpret_cast<const char*>(view.local_ybuf[slot]) + static_cast<size_t>(k_lo) * row_b,
                                static_cast<size_t>(k_cnt) * row_b, cudaMemcpyDeviceToHost, ds));
        }
        if (D != nullptr) VX_CK(cudaEventRecord(D->ev_d2h[k & 1], D->s_d2h));
      }
      if (k > 0) {
        const int kp = k - 1;
        if (D != nullptr) VX_CK(cudaEventSynchronize(D->ev_d2h[kp & 1]));
        else VX_CK(cudaStreamSynchronize(s));
        view.host_barrier_fn(view.host_barrier_ctx);
      }
    }
    if (fp16_w) {
      if (n_loc > 0) {
        pf_tpep_unpack_f16_to_mixed_kernel<<<dim3((h4 + bdim - 1) / bdim, n_loc), bdim, 0, s>>>(
            reinterpret_cast<const uint2*>(view.local_ybuf[slot]), h4, n_loc,
            mixed + static_cast<size_t>(r_lo) * view.H, nullptr);
      }
      if (r_lo > 0) {
        VX_CK(cudaMemcpyAsync(view.local_ybuf[slot], hcat, static_cast<size_t>(r_lo) * row_b, cudaMemcpyHostToDevice, s));
        pf_tpep_unpack_f16_to_mixed_kernel<<<dim3((h4 + bdim - 1) / bdim, r_lo), bdim, 0, s>>>(
            reinterpret_cast<const uint2*>(view.local_ybuf[slot]), h4, r_lo, mixed, nullptr);
      }
      const int tail_lo = r_lo + n_loc;
      const int tail_n = n - tail_lo;
      if (tail_n > 0) {
        VX_CK(cudaMemcpyAsync(view.local_ybuf[slot], hcat + static_cast<size_t>(tail_lo) * row_b,
                              static_cast<size_t>(tail_n) * row_b, cudaMemcpyHostToDevice, s));
        pf_tpep_unpack_f16_to_mixed_kernel<<<dim3((h4 + bdim - 1) / bdim, tail_n), bdim, 0, s>>>(
            reinterpret_cast<const uint2*>(view.local_ybuf[slot]), h4, tail_n,
            mixed + static_cast<size_t>(tail_lo) * view.H, nullptr);
      }
    } else {
      if (n_loc > 0) {
        VX_CK(cudaMemcpyAsync(mixed + static_cast<size_t>(r_lo) * view.H, view.local_ybuf[slot],
                              static_cast<size_t>(n_loc) * row_b, cudaMemcpyDeviceToDevice, s));
      }
      if (r_lo > 0) {
        VX_CK(cudaMemcpyAsync(mixed, hcat, static_cast<size_t>(r_lo) * row_b, cudaMemcpyHostToDevice, s));
      }
      const int tail_lo = r_lo + n_loc;
      const int tail_n = n - tail_lo;
      if (tail_n > 0) {
        VX_CK(cudaMemcpyAsync(mixed + static_cast<size_t>(tail_lo) * view.H, hcat + static_cast<size_t>(tail_lo) * row_b,
                              static_cast<size_t>(tail_n) * row_b, cudaMemcpyHostToDevice, s));
      }
    }
    VX_CK(cudaMemcpyAsync(chosen, view.host_meta_ch[slot], static_cast<size_t>(n) * k_keep * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(wts, view.host_meta_wt[slot], static_cast<size_t>(n) * k_keep * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(sg, view.host_meta_sg[slot], static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaGetLastError());
    return;
  }
  { ProfScope ps(7, "ar_bar1", s); pf_tpep_barrier_kernel<<<1, 32, 0, s>>>(view, fslot, seq); }
  {
    ProfScope ps(10, "sp_ag_mixed", s);
    const int tiles_x = (h4 + bdim - 1) / bdim;
    const dim3 g(static_cast<unsigned>(view.world * tiles_x), max_n_loc);
    if (fp16_w) pf_tpep_ag_mixed_kernel<true><<<g, bdim, 0, s>>>(view, slot, n, mixed, nullptr, nullptr);
    else pf_tpep_ag_mixed_kernel<false><<<g, bdim, 0, s>>>(view, slot, n, mixed, nullptr, nullptr);
    pf_tpep_ag_ffn_meta_kernel<<<dim3(view.world, max_n_loc), 32, 0, s>>>(view, slot, n, k_keep, chosen, wts, sg);
  }
  VX_CK(cudaGetLastError());
}

static void pf_tpep_host_dma_rs_inject(const PfTpEpView& view, int slot, int n, int r_lo, int n_loc,
                                       bool fp16_w, const float* inj_loc, float* hy, cudaStream_t s,
                                       bool repro_or_exact) {
  const size_t row_in_b = static_cast<size_t>(view.H) * (fp16_w ? 2ull : 4ull);
  const bool rs_fp16_out = pf_host_rs_fp16_out_enabled(fp16_w);
  const size_t row_out_b = static_cast<size_t>(view.H) * (rs_fp16_out ? 2ull : 4ull);
  const size_t rbuf_cap_b = static_cast<size_t>(view.ar_cap_rows) * static_cast<size_t>(view.H / std::max(1, view.world)) * sizeof(float);
  const int max_n_loc = (n + std::max(1, view.world) - 1) / std::max(1, view.world);
  PfHostDmaDev* D = pf_host_dma_ctx(view.rank);
  // Use rank-invariant group_pipe_ok (independent of per-rank D != nullptr) so every rank takes the exact same
  // S-barrier cadence even in mixed shared/unshared GPU layouts. In Reproducible/Exact modes, bypass the local-last
  // reduction order so every rank sums peers in fixed 0..world-1 order.
  const bool group_pipe_ok = !repro_or_exact && (view.local_rbuf[slot] != nullptr) && (view.world >= 2) &&
                             (static_cast<size_t>(max_n_loc) * row_out_b <= rbuf_cap_b);
  if (group_pipe_ok) {
    const int S = pf_host_pipe_slices(n, true);
    cudaStream_t st_d2h = D ? D->s_d2h : s;
    cudaStream_t st_h2d = D ? D->s_h2d : s;
    if (D != nullptr) {
      VX_CK(cudaEventRecord(D->ev_ready, s));
      VX_CK(cudaStreamWaitEvent(D->s_d2h, D->ev_ready, 0));
    }
    const char* src_y = reinterpret_cast<const char*>(view.local_ybuf[slot]);
    char* dst_y = reinterpret_cast<char*>(view.peer_ybuf[view.rank][slot]);
    char* hred = reinterpret_cast<char*>(view.host_red_buf[slot]);
    char* dev_rem = reinterpret_cast<char*>(view.local_rbuf[slot]);
    for (int k = 0; k <= S; ++k) {
      if (k < S) {
        if (S == 1) {
          if (r_lo > 0) {
            VX_CK(cudaMemcpyAsync(dst_y, src_y, static_cast<size_t>(r_lo) * row_in_b, cudaMemcpyDeviceToHost, st_d2h));
          }
          const int tail_lo = r_lo + n_loc;
          const int tail_n = n - tail_lo;
          if (tail_n > 0) {
            const size_t off_b = static_cast<size_t>(tail_lo) * row_in_b;
            VX_CK(cudaMemcpyAsync(dst_y + off_b, src_y + off_b, static_cast<size_t>(tail_n) * row_in_b, cudaMemcpyDeviceToHost, st_d2h));
          }
        } else {
          for (int q = 0; q < view.world; ++q) {
            if (q == view.rank) continue;
            int q_lo = 0, q_n = 0;
            pf_tpep_sp_range(q, view.world, n, q_lo, q_n);
            const int k_lo = (q_n * k) / S;
            const int k_cnt = (q_n * (k + 1)) / S - k_lo;
            if (k_cnt > 0) {
              const size_t off_b = static_cast<size_t>(q_lo + k_lo) * row_in_b;
              VX_CK(cudaMemcpyAsync(dst_y + off_b, src_y + off_b, static_cast<size_t>(k_cnt) * row_in_b, cudaMemcpyDeviceToHost, st_d2h));
            }
          }
        }
        if (D != nullptr) VX_CK(cudaEventRecord(D->ev_d2h[k & 1], D->s_d2h));
      }
      if (k > 0) {
        const int kp = k - 1;
        if (D != nullptr) VX_CK(cudaEventSynchronize(D->ev_d2h[kp & 1]));
        else VX_CK(cudaStreamSynchronize(s));
        view.host_barrier_fn(view.host_barrier_ctx);
        const int p_lo = (n_loc * kp) / S;
        const int p_cnt = (n_loc * (kp + 1)) / S - p_lo;
        if (p_cnt > 0) {
          const size_t off_e = static_cast<size_t>(r_lo + p_lo) * static_cast<size_t>(view.H);
          const size_t cnt_e = static_cast<size_t>(p_cnt) * static_cast<size_t>(view.H);
          char* my_red = hred + static_cast<size_t>(r_lo + p_lo) * row_out_b;
          pf_host_rs_other_dispatch(view, slot, off_e, cnt_e, fp16_w, rs_fp16_out, my_red);
          VX_CK(cudaMemcpyAsync(dev_rem + static_cast<size_t>(p_lo) * row_out_b, my_red,
                                static_cast<size_t>(p_cnt) * row_out_b, cudaMemcpyHostToDevice, st_h2d));
        }
      }
    }
    if (D != nullptr) {
      VX_CK(cudaEventRecord(D->ev_h2d, D->s_h2d));
      VX_CK(cudaStreamWaitEvent(s, D->ev_h2d, 0));
    }
    if (n_loc > 0) {
      const int h4 = view.H >> 2;
      const int bdim = (h4 % 160 == 0) ? 160 : 128;
      const dim3 g((h4 + bdim - 1) / bdim, n_loc);
      if (fp16_w && rs_fp16_out)
        pf_tpep_local_add_inject_kernel<true, true><<<g, bdim, 0, s>>>(view.local_ybuf[slot], view.local_rbuf[slot], view.H, view.HC, r_lo, n_loc, inj_loc, hy);
      else if (fp16_w && !rs_fp16_out)
        pf_tpep_local_add_inject_kernel<true, false><<<g, bdim, 0, s>>>(view.local_ybuf[slot], view.local_rbuf[slot], view.H, view.HC, r_lo, n_loc, inj_loc, hy);
      else
        pf_tpep_local_add_inject_kernel<false, false><<<g, bdim, 0, s>>>(view.local_ybuf[slot], view.local_rbuf[slot], view.H, view.HC, r_lo, n_loc, inj_loc, hy);
    }
    VX_CK(cudaGetLastError());
    return;
  }
  VX_CK(cudaMemcpyAsync(view.peer_ybuf[view.rank][slot], view.local_ybuf[slot],
                        static_cast<size_t>(n) * row_in_b, cudaMemcpyDeviceToHost, s));
  pf_host_sync_barrier(view, s);
  if (n_loc > 0) {
    const size_t off_e = static_cast<size_t>(r_lo) * static_cast<size_t>(view.H);
    const size_t cnt_e = static_cast<size_t>(n_loc) * static_cast<size_t>(view.H);
    float* my_red = view.host_red_buf[slot] + off_e;
    pf_host_rs_dispatch(view, slot, off_e, cnt_e, fp16_w, my_red);
    VX_CK(cudaMemcpyAsync(view.local_ybuf[slot], my_red, cnt_e * sizeof(float), cudaMemcpyHostToDevice, s));
    const int h4 = view.H >> 2;
    const int bdim = (h4 % 160 == 0) ? 160 : 128;
    pf_tpep_local_inject_kernel<<<dim3((h4 + bdim - 1) / bdim, n_loc), bdim, 0, s>>>(
        view.local_ybuf[slot], view.H, view.HC, r_lo, n_loc, inj_loc, hy);
  }
  VX_CK(cudaGetLastError());
}

void pf_tpep_rs_inject(const PfTpEpView& view, int slot, uint64_t seq, int n, const float* inj_loc,
                       float* hy, bool hilo, cudaStream_t s, bool repro_or_exact) {
  if (n <= 0) return;
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess) pf_tpep_cublas_invalidate_x(dev);
  int r_lo = 0, n_loc = 0;
  pf_tpep_sp_range(view.rank, view.world, n, r_lo, n_loc);
  if (view.host_mode != 0 && view.host_barrier_fn) {
    pf_tpep_host_dma_rs_inject(view, slot, n, r_lo, n_loc, pf_tpep_fp16_wire_enabled(hilo), inj_loc, hy, s, repro_or_exact);
    return;
  }
  const int fslot = static_cast<int>(seq & 3ull);
  { ProfScope ps(7, "ar_bar1", s); pf_tpep_barrier_kernel<<<1, 32, 0, s>>>(view, fslot, seq); }
  if (n_loc > 0) {
    ProfScope ps(8, "sp_rs_inj", s);
    const int h4 = view.H >> 2;
    const int bdim = (h4 % 160 == 0) ? 160 : 128;
    pf_tpep_rs_inject_kernel<false><<<dim3((h4 + bdim - 1) / bdim, n_loc), bdim, 0, s>>>(
        view, slot, n, r_lo, n_loc, inj_loc, hy);
  }
  VX_CK(cudaGetLastError());
}

void pf_tpep_moe_combine_rs_inject(const PfTpEpView& view, int slot, uint64_t seq, int n,
                                   unsigned long long* yfx, const float* sg, const float* shared,
                                   int sh_sharded, const float* inj_loc, float* hy, bool hilo, cudaStream_t s,
                                   bool repro_or_exact) {
  if (n <= 0) return;
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess) pf_tpep_cublas_invalidate_x(dev);
  const int add_sh = (sh_sharded != 0 || view.rank == 0) ? 1 : 0;
  const int h4 = view.H >> 2;
  const int bdim = (h4 % 160 == 0) ? 160 : 128;
  const bool fp16_w = pf_tpep_fp16_wire_enabled(hilo);
  const bool dma_host = (view.host_mode != 0 && view.host_barrier_fn != nullptr);
  float* prep_dst = dma_host ? view.local_ybuf[slot] : view.peer_ybuf[view.rank][slot];
  {
    ProfScope ps(12, "moe_prep_ybuf", s);
    if (fp16_w)
      pf_tpep_moe_prep_ybuf_f16_kernel<<<dim3((h4 + bdim - 1) / bdim, n), bdim, 0, s>>>(
          yfx, sg, shared, add_sh, h4, n, prep_dst);
    else
      pf_tpep_moe_prep_ybuf_f4_kernel<<<dim3((h4 + bdim - 1) / bdim, n), bdim, 0, s>>>(
          yfx, sg, shared, add_sh, h4, n, prep_dst);
  }
  int r_lo = 0, n_loc = 0;
  pf_tpep_sp_range(view.rank, view.world, n, r_lo, n_loc);
  if (dma_host) {
    pf_tpep_host_dma_rs_inject(view, slot, n, r_lo, n_loc, fp16_w, inj_loc, hy, s, repro_or_exact);
    return;
  }
  const int fslot = static_cast<int>(seq & 3ull);
  { ProfScope ps(7, "ar_bar1", s); pf_tpep_barrier_kernel<<<1, 32, 0, s>>>(view, fslot, seq); }
  if (n_loc > 0) {
    ProfScope ps(8, "sp_rs_inj", s);
    if (fp16_w)
      pf_tpep_rs_inject_kernel<true><<<dim3((h4 + bdim - 1) / bdim, n_loc), bdim, 0, s>>>(
          view, slot, n, r_lo, n_loc, inj_loc, hy);
    else
      pf_tpep_rs_inject_kernel<false><<<dim3((h4 + bdim - 1) / bdim, n_loc), bdim, 0, s>>>(
          view, slot, n, r_lo, n_loc, inj_loc, hy);
  }
  VX_CK(cudaGetLastError());
}

void pf_tpep_pack_ybuf(const float* src, float* dst, int H, int n, bool fp16_wire, cudaStream_t s) {
  if (n <= 0) return;
  if (fp16_wire && src == dst) fail("prefill: pf_tpep_pack_ybuf FP16 pack cannot alias src and dst");
  const int h4 = H >> 2;
  const int bdim = (h4 % 160 == 0) ? 160 : 128;
  const dim3 g((h4 + bdim - 1) / bdim, n);
  if (fp16_wire) pf_tpep_pack_ybuf_kernel<true><<<g, bdim, 0, s>>>(src, dst, h4, n);
  else pf_tpep_pack_ybuf_kernel<false><<<g, bdim, 0, s>>>(src, dst, h4, n);
  VX_CK(cudaGetLastError());
}

void pf_tpep_allgather_hyper(const PfTpEpView& view, uint64_t seq0, int r0, int n, float* hyper_base, cudaStream_t s) {
  if (n <= 0 || view.world <= 1) return;
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess) pf_tpep_cublas_invalidate_x(dev);
  const int fslot0 = static_cast<int>(seq0 & 3ull);
  const int fslot1 = static_cast<int>((seq0 + 1ull) & 3ull);
  const int hch4 = (view.HC * view.H) >> 2;
  const int max_n_loc = (n + view.world - 1) / view.world;
  const int tiles_x = (hch4 + 255) / 256;
  if (view.host_mode != 0 && view.host_barrier_fn) {
    const size_t hch_b = static_cast<size_t>(view.HC) * static_cast<size_t>(view.H) * sizeof(float);
    char* hhyp = reinterpret_cast<char*>(view.peer_hyper[0]);
    char* dhyp = reinterpret_cast<char*>(hyper_base);
    int r_lo = 0, n_loc = 0;
    pf_tpep_sp_range(view.rank, view.world, n, r_lo, n_loc);
    if (n_loc > 0) {
      VX_CK(cudaMemcpyAsync(hhyp + static_cast<size_t>(r0 + r_lo) * hch_b,
                            dhyp + static_cast<size_t>(r0 + r_lo) * hch_b,
                            static_cast<size_t>(n_loc) * hch_b, cudaMemcpyDeviceToHost, s));
    }
    pf_host_sync_barrier(view, s);
    for (int p = 0; p < view.world; ++p) {
      if (p == view.rank) continue;
      int p_lo = 0, p_n = 0;
      pf_tpep_sp_range(p, view.world, n, p_lo, p_n);
      if (p_n > 0) {
        VX_CK(cudaMemcpyAsync(dhyp + static_cast<size_t>(r0 + p_lo) * hch_b,
                              hhyp + static_cast<size_t>(r0 + p_lo) * hch_b,
                              static_cast<size_t>(p_n) * hch_b, cudaMemcpyHostToDevice, s));
      }
    }
    pf_host_sync_barrier(view, s);
    return;
  }
  pf_tpep_barrier_kernel<<<1, 32, 0, s>>>(view, fslot0, seq0);
  pf_tpep_ag_hyper_kernel<<<dim3(static_cast<unsigned>((view.world - 1) * tiles_x), max_n_loc), 256, 0, s>>>(
      view, r0, n, hyper_base);
  pf_tpep_barrier_kernel<<<1, 32, 0, s>>>(view, fslot1, seq0 + 1ull);
  VX_CK(cudaGetLastError());
}

void pf_tpep_allreduce_inject(const PfTpEpView& view, int slot, uint64_t seq, int n,
                              const float* inj, float* hyper, cudaStream_t s) {
  if (n <= 0) return;
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess) pf_tpep_cublas_invalidate_x(dev);
  const int h4 = view.H >> 2;
  if (view.host_mode != 0 && view.host_barrier_fn) {
    const size_t tot_e = static_cast<size_t>(n) * static_cast<size_t>(view.H);
    VX_CK(cudaMemcpyAsync(view.peer_ybuf[view.rank][slot], view.local_ybuf[slot],
                          tot_e * sizeof(float), cudaMemcpyDeviceToHost, s));
    pf_host_sync_barrier(view, s);
    int r_lo = 0, n_loc = 0;
    pf_tpep_sp_range(view.rank, view.world, n, r_lo, n_loc);
    if (n_loc > 0) {
      const size_t off_e = static_cast<size_t>(r_lo) * static_cast<size_t>(view.H);
      const size_t cnt_e = static_cast<size_t>(n_loc) * static_cast<size_t>(view.H);
      pf_host_rs_dispatch(view, slot, off_e, cnt_e, false, view.host_red_buf[slot] + off_e);
    }
    view.host_barrier_fn(view.host_barrier_ctx);
    VX_CK(cudaMemcpyAsync(view.local_ybuf[slot], view.host_red_buf[slot],
                          tot_e * sizeof(float), cudaMemcpyHostToDevice, s));
    const int bdim = (h4 % 160 == 0) ? 160 : 128;
    pf_tpep_local_inject_kernel<<<dim3((h4 + bdim - 1) / bdim, n), bdim, 0, s>>>(
        view.local_ybuf[slot], view.H, view.HC, 0, n, inj, hyper);
    pf_host_sync_barrier(view, s);
    VX_CK(cudaGetLastError());
    return;
  }
  const int mode = pf_tpep_ar_mode();
  const bool can_rs_ag = (mode == 1) && (view.peer_rbuf[view.rank][slot] != nullptr) && (h4 % view.world == 0);
  if (can_rs_ag) {
    const int slice4 = h4 / view.world;
    const int rs_bdim = std::min(160, ((slice4 + 31) / 32) * 32);
    { ProfScope ps(7, "ar_bar1", s); pf_tpep_barrier_kernel<<<1, 32, 0, s>>>(view, slot, seq); }
    { ProfScope ps(8, "ar_rs", s); pf_tpep_rs_kernel<<<dim3((slice4 + rs_bdim - 1) / rs_bdim, n), rs_bdim, 0, s>>>(view, slot, n); }
    { ProfScope ps(9, "ar_bar2", s); pf_tpep_barrier_kernel<<<1, 32, 0, s>>>(view, 2 + slot, seq); }
    {
      ProfScope ps(10, "ar_ag_inj", s);
      if (slice4 <= 160) {
        const int ag_bdim = ((slice4 + 31) / 32) * 32;
        pf_tpep_ag_inject_1peer_kernel<<<dim3(view.world, n), ag_bdim, 0, s>>>(view, slot, n, inj, hyper);
      } else {
        pf_tpep_ag_inject_kernel<<<dim3((h4 + 127) / 128, n), 128, 0, s>>>(view, slot, n, inj, hyper);
      }
    }
  } else {
    { ProfScope ps(7, "ar_bar1", s); pf_tpep_barrier_kernel<<<1, 32, 0, s>>>(view, slot, seq); }
    { ProfScope ps(11, "ar_pull_inj", s); pf_tpep_pull_inject_kernel<<<dim3((h4 + 127) / 128, n), 128, 0, s>>>(view, slot, n, inj, hyper); }
  }
  VX_CK(cudaGetLastError());
}

void pf_tpep_moe_combine_allreduce_inject(const PfTpEpView& view, int slot, uint64_t seq, int n,
                                          unsigned long long* yfx, const float* sg, const float* shared,
                                          int sh_sharded, const float* inj, float* hyper, cudaStream_t s) {
  if (n <= 0) return;
  const int add_sh = (sh_sharded != 0 || view.rank == 0) ? 1 : 0;
  const int h4 = view.H >> 2;
  const int bdim = (h4 % 160 == 0) ? 160 : 128;
  const bool dma_host = (view.host_mode != 0 && view.host_barrier_fn != nullptr);
  {
    ProfScope ps(12, "moe_prep_ybuf", s);
    pf_tpep_moe_prep_ybuf_f4_kernel<<<dim3((h4 + bdim - 1) / bdim, n), bdim, 0, s>>>(
        yfx, sg, shared, add_sh, h4, n, dma_host ? view.local_ybuf[slot] : view.peer_ybuf[view.rank][slot]);
  }
  pf_tpep_allreduce_inject(view, slot, seq, n, inj, hyper, s);
}

void pf_tpep_gather_logits(const PfTpEpView& view, int lslot, uint64_t seq, int n,
                           float* logits_local, cudaStream_t s) {
  if (n <= 0) return;
  if (view.host_mode != 0 && view.host_barrier_fn) {
    if (view.rank < view.world - 1) {
      VX_CK(cudaMemcpy2DAsync(view.term_logits + view.tp_head_off, static_cast<size_t>(view.vocab_full) * sizeof(float),
                              logits_local, static_cast<size_t>(view.tp_head_nrows) * sizeof(float),
                              static_cast<size_t>(view.tp_head_nrows) * sizeof(float), static_cast<size_t>(n),
                              cudaMemcpyDeviceToHost, s));
      pf_host_sync_barrier(view, s);
      if (pf_tpep_prof_on() && view.rank == 0) tp_prof().dump_and_reset("pass_end");
    } else {
      pf_host_sync_barrier(view, s);
      if (logits_local && view.tp_head_off > 0) {
        VX_CK(cudaMemcpy2DAsync(logits_local, static_cast<size_t>(view.vocab_full) * sizeof(float),
                                view.term_logits, static_cast<size_t>(view.vocab_full) * sizeof(float),
                                static_cast<size_t>(view.tp_head_off) * sizeof(float), static_cast<size_t>(n),
                                cudaMemcpyHostToDevice, s));
      }
    }
    VX_CK(cudaGetLastError());
    return;
  }
  if (view.rank < view.world - 1) {
    const size_t total4 = static_cast<size_t>(n) * static_cast<size_t>(view.tp_head_nrows >> 2);
    const unsigned g = static_cast<unsigned>(std::clamp<size_t>((total4 + 1023) / 1024, 1, 80));
    pf_tpep_push_logits_kernel<<<g, 256, 0, s>>>(view, n, logits_local);
    pf_tpep_signal_logits_kernel<<<1, 32, 0, s>>>(view, lslot, seq);
    if (pf_tpep_prof_on() && view.rank == 0) tp_prof().dump_and_reset("pass_end");
  } else {
    pf_tpep_wait_logits_kernel<<<1, 32, 0, s>>>(view, lslot, seq);
    if (view.host_mode != 0 && logits_local && view.tp_head_off > 0) {
      const size_t total4 = static_cast<size_t>(n) * static_cast<size_t>(view.tp_head_off >> 2);
      const unsigned g = static_cast<unsigned>(std::clamp<size_t>((total4 + 1023) / 1024, 1, 80));
      pf_tpep_pull_logits_kernel<<<g, 256, 0, s>>>(view, n, logits_local);
    }
  }
  VX_CK(cudaGetLastError());
}

// =================================================================================================
// Ampere+ (sm_80+) cuBLAS Grouped-Batched FP16 Tensor Core FITQ MoE Prefill Fast Path (--opt-in pf_hi)
// =================================================================================================
namespace {

struct PfFitqCublasMoeDev {
  std::mutex mu;
  __half* w_f16 = nullptr;
  size_t w_cap = 0;
  __half* w_dn_f16 = nullptr;
  size_t w_dn_cap = 0;
  __half* x_f16 = nullptr;
  size_t x_cap = 0;
  float* gu_f32 = nullptr;
  size_t gu_cap = 0;
  __half* h_f16 = nullptr;
  size_t h_cap = 0;
  int32_t* inv_pos = nullptr;
  size_t inv_cap = 0;
  uint64_t* d_eptr_act = nullptr;
  void** d_A = nullptr;
  void** d_B = nullptr;
  void** d_C = nullptr;
  void** d_A_dn = nullptr;
  void** d_B_dn = nullptr;
  void** d_C_dn = nullptr;
  int32_t* h_cnt = nullptr;
  int32_t* h_off = nullptr;
  uint64_t* h_eptr = nullptr;
  uint64_t* h_eptr_act = nullptr;
  void** h_A = nullptr;
  void** h_B = nullptr;
  void** h_C = nullptr;
  void** h_A_dn = nullptr;
  void** h_B_dn = nullptr;
  void** h_C_dn = nullptr;
  cudaStream_t aux_stream = nullptr;
  cudaEvent_t ev_eptr_ready = nullptr;
  cudaEvent_t ev_dn_ready = nullptr;
  bool host_ready = false;
  int last_n_act = 0;
};

__global__ void pf_fitq_cublas_or_flag_kernel(unsigned int* flags, unsigned int bit) {
  if (flags) atomicOr(flags, bit);
}

static PfFitqCublasMoeDev g_fitq_moe_dev[64];

__global__ void __launch_bounds__(256, 4) pf_fitq_cublas_gather_rot_f16_kernel(
    const float* __restrict__ raw_x, int64_t raw_ldx,
    const int32_t* __restrict__ order, const int32_t* __restrict__ n_tiles,
    int npos, int cells, int H, int k_keep,
    __half* __restrict__ x_f16, int32_t* __restrict__ inv_pos) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lim = n_tiles ? min(npos, n_tiles[1]) : npos;
  const int pos = static_cast<int>(blockIdx.x) * 8 + warp;
  if (pos >= lim) return;
  const int cell = order[pos];
  if (cell < 0 || cell >= cells) return;
  if (lane == 0) inv_pos[cell] = pos;
  const int tok = cell / k_keep;
  const float* src = raw_x + static_cast<int64_t>(tok) * raw_ldx;
  __half* dst = x_f16 + static_cast<int64_t>(pos) * H;
  const int nb = H >> 7;
  for (int b = 0; b < nb; ++b) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(src + b * 128) + lane);
    float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
    pf_fwht128_sign_reg(v0, v1, v2, v3, lane);
    const __half2 h01 = __floats2half2_rn(v0, v1);
    const __half2 h23 = __floats2half2_rn(v2, v3);
    reinterpret_cast<uint2*>(dst + b * 128)[lane] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h01),
        *reinterpret_cast<const uint32_t*>(&h23));
  }
}

__device__ __forceinline__ uint32_t pf_ld_cs_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
  uint32_t v;
  asm("ld.global.cs.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
#else
  return *p;
#endif
}

// Fast zero-SMEM, zero-64bit-div, zero-I2F, software-pipelined warp-shuffle FITQ_T5 dequantizer
// (streaming cs loads preserve L2 for cuBLAS FP16 GEMM, PRMT 2^23+b eliminates I2F bottleneck).
__global__ void __launch_bounds__(256, 6) pf_deq_fitq_t5_experts_rot_f16_kernel(
    const uint64_t* __restrict__ eptr_act, int64_t w_off, int64_t row_bytes,
    int M, int nb, int nb_shift, __half* __restrict__ dst_f16) {
  using Tr = quant::fitq::Traits<quant::fitq::kFITQ_T5>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int W = Tr::kW128;
  constexpr float kBiasSub = 8388608.0f + Tr::kCentre;
  const int g = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(eptr_act[g]) + w_off;
  __half* dst_g = dst_f16 + static_cast<int64_t>(g) * static_cast<int64_t>(M) * static_cast<int64_t>(nb << 7);
  const int expert_blks = M * nb;
  const int stride = static_cast<int>(gridDim.x) * 8;
  const int nb_mask = nb - 1;
  const bool pow2_nb = (nb_shift >= 0);

  // Precompute lane-constant shuffle indices for Traits<kFITQ_T5>::decode_step
  const int bp = (lane + 29) & 31;
  const int wi = bp >> 2;
  const int wi_next = (wi + 1) & 7;
  const int bo = bp & 3;
  const uint32_t perm_sel = (bo == 1) ? 0x6543u : ((bo == 2) ? 0x5432u : 0x4321u);
  const uint32_t k0 = quant::fitq::k_fitq0(lane);
  const uint32_t k1 = quant::fitq::k_fitq1(lane);
  const int fg = lane >> 3;
  const int fs = lane & 7;
  const int wf_i0 = 8 + 3 * fg;
  const int wf_i1 = wf_i0 + 1;
  const int wf_i2 = wf_i0 + 2;

  auto load_blk = [&](int bi_cur, uint32_t& raw_out, bool& odd_out) {
    const int row = pow2_nb ? (bi_cur >> nb_shift) : (bi_cur / nb);
    const int b = pow2_nb ? (bi_cur & nb_mask) : (bi_cur - row * nb);
    const uint8_t* blk = base + static_cast<int64_t>(row) * row_bytes + static_cast<int64_t>(b) * BB;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(blk);
    odd_out = (addr & 2u) != 0u;
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
    const bool last_blk = (bi_cur + 1 == expert_blks);
    raw_out = 0u;
    if (lane <= W) {
      if (lane == W && !odd_out && last_blk) {
        raw_out = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s4 + W)));
      } else {
        raw_out = pf_ld_cs_u32(s4 + lane);
      }
    }
  };

  int bi = static_cast<int>(blockIdx.x) * 8 + warp;
  if (bi >= expert_blks) return;
  uint32_t raw_v = 0u;
  bool odd = false;
  load_blk(bi, raw_v, odd);

#pragma unroll 1
  for (; bi < expert_blks; bi += stride) {
    uint32_t raw_nxt = 0u;
    bool odd_nxt = false;
    const int bi_nxt = bi + stride;
    if (bi_nxt < expert_blks) {
      load_blk(bi_nxt, raw_nxt, odd_nxt);
    }

    const uint32_t raw_next = __shfl_down_sync(0xFFFFFFFFu, raw_v, 1);
    const uint32_t r0 = __shfl_sync(0xFFFFFFFFu, raw_v, 0);
    const float d = quant::fitq::f16_to_f32(static_cast<uint16_t>(odd ? (r0 >> 16) : (r0 & 0xFFFFu)));
    const uint32_t w_lane = odd ? raw_next : __funnelshift_r(raw_v, raw_next, 16);

    uint32_t x = __shfl_sync(0xFFFFFFFFu, w_lane, wi);
    const uint32_t wn = __shfl_sync(0xFFFFFFFFu, w_lane, wi_next);
    if (bo != 0) {
      x = __byte_perm(wn, x, perm_sel);
    }
    const uint32_t A = x * k0;
    const uint32_t B = x * k1;
    const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
    const uint32_t wf0 = __shfl_sync(0xFFFFFFFFu, w_lane, wf_i0);
    const uint32_t wf1 = __shfl_sync(0xFFFFFFFFu, w_lane, wf_i1);
    const uint32_t wf2 = __shfl_sync(0xFFFFFFFFu, w_lane, wf_i2);
    uint32_t fv;
    if (fs < 6) {
      const uint32_t wf = (fs < 2) ? wf0 : ((fs < 4) ? wf1 : wf2);
      fv = ((fs & 1) ? (wf >> 3) : wf) & 0x07070707u;
    } else if (fs == 6) {
      fv = ((wf0 >> 6) & 0x03030303u) | ((wf1 >> 4) & 0x04040404u);
    } else {
      fv = ((wf1 >> 7) & 0x01010101u) | ((wf2 >> 5) & 0x06060606u);
    }
    const uint32_t q = (cv << 2) + 7u * fv;

    const float v0 = __fmul_rn(__int_as_float(__byte_perm(q, 0x4B000000u, 0x7540u)) - kBiasSub, d);
    const float v1 = __fmul_rn(__int_as_float(__byte_perm(q, 0x4B000000u, 0x7541u)) - kBiasSub, d);
    const float v2 = __fmul_rn(__int_as_float(__byte_perm(q, 0x4B000000u, 0x7542u)) - kBiasSub, d);
    const float v3 = __fmul_rn(__int_as_float(__byte_perm(q, 0x4B000000u, 0x7543u)) - kBiasSub, d);
    const __half2 h01 = __floats2half2_rn(v0, v1);
    const __half2 h23 = __floats2half2_rn(v2, v3);
    __half* dst = dst_g + static_cast<int64_t>(bi) * 128;
    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&h01);
    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&h23);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(reinterpret_cast<uint2*>(dst) + lane), "r"(u0), "r"(u1));
#else
    reinterpret_cast<uint2*>(dst)[lane] = make_uint2(u0, u1);
#endif

    raw_v = raw_nxt;
    odd = odd_nxt;
  }
}

template <int FTYPE>
__global__ void __launch_bounds__(256, 6) pf_deq_fitq_experts_rot_f16_kernel(
    const uint64_t* __restrict__ eptr_act, int64_t w_off, int64_t row_bytes,
    int M, int nb, int nb_shift, __half* __restrict__ dst_f16) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int W = Tr::kW128;
  __shared__ uint32_t sm_w[8][21];  // odd stride eliminates SMEM bank conflicts
  const int g = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(eptr_act[g]) + w_off;
  __half* dst_g = dst_f16 + static_cast<int64_t>(g) * static_cast<int64_t>(M) * static_cast<int64_t>(nb << 7);
  const int expert_blks = M * nb;
  const int stride = static_cast<int>(gridDim.x) * 8;
  const int nb_mask = nb - 1;
  const bool pow2_nb = (nb_shift >= 0);
  for (int bi = static_cast<int>(blockIdx.x) * 8 + warp; bi < expert_blks; bi += stride) {
    const int row = pow2_nb ? (bi >> nb_shift) : (bi / nb);
    const int b = pow2_nb ? (bi & nb_mask) : (bi - row * nb);
    const uint8_t* blk = base + static_cast<int64_t>(row) * row_bytes + static_cast<int64_t>(b) * BB;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(blk);
    const bool odd = (addr & 2u) != 0u;
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
    const bool last_blk = (bi + 1 == expert_blks);
    uint32_t raw_v = 0u;
    if (lane <= W) {
      if (lane == W && !odd && last_blk) {
        raw_v = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s4 + W)));
      } else {
        raw_v = __ldg(s4 + lane);
      }
    }
    const uint32_t raw_next = __shfl_down_sync(0xFFFFFFFFu, raw_v, 1);
    const uint32_t r0 = __shfl_sync(0xFFFFFFFFu, raw_v, 0);
    const float d = quant::fitq::f16_to_f32(static_cast<uint16_t>(odd ? (r0 >> 16) : (r0 & 0xFFFFu)));
    if (lane < W) {
      sm_w[warp][lane] = odd ? raw_next : __funnelshift_r(raw_v, raw_next, 16);
    }
    __syncwarp();
    const uint32_t q = Tr::decode_step(sm_w[warp], lane);
    const float v0 = __fmul_rn(__fsub_rn(static_cast<float>(q & 0xFFu), Tr::kCentre), d);
    const float v1 = __fmul_rn(__fsub_rn(static_cast<float>((q >> 8) & 0xFFu), Tr::kCentre), d);
    const float v2 = __fmul_rn(__fsub_rn(static_cast<float>((q >> 16) & 0xFFu), Tr::kCentre), d);
    const float v3 = __fmul_rn(__fsub_rn(static_cast<float>((q >> 24) & 0xFFu), Tr::kCentre), d);
    const __half2 h01 = __floats2half2_rn(v0, v1);
    const __half2 h23 = __floats2half2_rn(v2, v3);
    __half* dst = dst_g + static_cast<int64_t>(bi) * 128;
    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&h01);
    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&h23);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(reinterpret_cast<uint2*>(dst) + lane), "r"(u0), "r"(u1));
#else
    reinterpret_cast<uint2*>(dst)[lane] = make_uint2(u0, u1);
#endif
  }
}

static void launch_deq_fitq_experts_rot_f16(uint32_t ftype, const uint64_t* eptr_act, int64_t w_off,
                                            int64_t row_bytes, int n_act, int M, int K,
                                            __half* dst_f16, cudaStream_t s) {
  const int nb = K >> 7;
  int nb_shift = -1;
  if (nb > 0 && (nb & (nb - 1)) == 0) {
    nb_shift = 0;
    while ((1 << nb_shift) < nb) ++nb_shift;
  }
  const int expert_blks = M * nb;
  const unsigned gx = static_cast<unsigned>(std::clamp<int>((expert_blks + 7) / 8, 1, 65535));
  const dim3 grid(gx, static_cast<unsigned>(n_act));
  switch (static_cast<int>(ftype)) {
    case quant::fitq::kFITQ_T2:
      pf_deq_fitq_experts_rot_f16_kernel<quant::fitq::kFITQ_T2><<<grid, 256, 0, s>>>(eptr_act, w_off, row_bytes, M, nb, nb_shift, dst_f16); break;
    case quant::fitq::kFITQ_T2P5:
      pf_deq_fitq_experts_rot_f16_kernel<quant::fitq::kFITQ_T2P5><<<grid, 256, 0, s>>>(eptr_act, w_off, row_bytes, M, nb, nb_shift, dst_f16); break;
    case quant::fitq::kFITQ_T3:
      pf_deq_fitq_experts_rot_f16_kernel<quant::fitq::kFITQ_T3><<<grid, 256, 0, s>>>(eptr_act, w_off, row_bytes, M, nb, nb_shift, dst_f16); break;
    case quant::fitq::kFITQ_T3P5:
      pf_deq_fitq_experts_rot_f16_kernel<quant::fitq::kFITQ_T3P5><<<grid, 256, 0, s>>>(eptr_act, w_off, row_bytes, M, nb, nb_shift, dst_f16); break;
    case quant::fitq::kFITQ_T4:
      pf_deq_fitq_experts_rot_f16_kernel<quant::fitq::kFITQ_T4><<<grid, 256, 0, s>>>(eptr_act, w_off, row_bytes, M, nb, nb_shift, dst_f16); break;
    case quant::fitq::kFITQ_T5:
      pf_deq_fitq_t5_experts_rot_f16_kernel<<<grid, 256, 0, s>>>(eptr_act, w_off, row_bytes, M, nb, nb_shift, dst_f16); break;
    default:
      fail("prefill: unsupported FITQ type {} in cuBLAS MoE dequant", ftype);
  }
}

__global__ void __launch_bounds__(256, 4) pf_fitq_cublas_silu_rot_f16_kernel(
    const __half* __restrict__ gu_f16, const int32_t* __restrict__ order,
    const int32_t* __restrict__ n_tiles, int npos, int ff, __half* __restrict__ h_f16) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lim = n_tiles ? min(npos, n_tiles[1]) : npos;
  const int pos = static_cast<int>(blockIdx.x) * 8 + warp;
  if (pos >= lim || order[pos] < 0) return;
  const __half* g_row = gu_f16 + static_cast<int64_t>(pos) * (2 * ff);
  const __half* u_row = g_row + ff;
  __half* h_row = h_f16 + static_cast<int64_t>(pos) * ff;
  const int nb = ff >> 7;
  for (int b = 0; b < nb; ++b) {
    const uint2 gu2 = __ldg(reinterpret_cast<const uint2*>(g_row + b * 128) + lane);
    const uint2 uu2 = __ldg(reinterpret_cast<const uint2*>(u_row + b * 128) + lane);
    const float2 g01 = __half22float2(*reinterpret_cast<const __half2*>(&gu2.x));
    const float2 g23 = __half22float2(*reinterpret_cast<const __half2*>(&gu2.y));
    const float2 u01 = __half22float2(*reinterpret_cast<const __half2*>(&uu2.x));
    const float2 u23 = __half22float2(*reinterpret_cast<const __half2*>(&uu2.y));
    float v0 = __fdividef(g01.x, 1.0f + __expf(-g01.x)) * u01.x;
    float v1 = __fdividef(g01.y, 1.0f + __expf(-g01.y)) * u01.y;
    float v2 = __fdividef(g23.x, 1.0f + __expf(-g23.x)) * u23.x;
    float v3 = __fdividef(g23.y, 1.0f + __expf(-g23.y)) * u23.y;
    pf_fwht128_sign_reg(v0, v1, v2, v3, lane);
    const __half2 h01 = __floats2half2_rn(v0, v1);
    const __half2 h23 = __floats2half2_rn(v2, v3);
    reinterpret_cast<uint2*>(h_row + b * 128)[lane] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h01),
        *reinterpret_cast<const uint32_t*>(&h23));
  }
}

__global__ void __launch_bounds__(256, 4) pf_combine_direct_f16_kernel(
    const exec::WindowHeader* hdr, int n_f, int k_keep,
    const __half* __restrict__ y_f16, const int32_t* __restrict__ inv_pos,
    const float* __restrict__ wts, const float* __restrict__ sg,
    const float* __restrict__ shared, const float* __restrict__ inj,
    Dims d, float* __restrict__ hyper) {
  const int r = static_cast<int>(blockIdx.y);
  const int h4 = d.H >> 2;
  const int i4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (r >= n_f || (hdr && r >= hdr->n_rows) || i4 >= h4) return;
  const int64_t row_off4 = static_cast<int64_t>(r) * h4 + i4;
  const float g = sg[r];
  const float4 sh = __ldg(reinterpret_cast<const float4*>(shared) + row_off4);
  float4 y = make_float4(g * sh.x, g * sh.y, g * sh.z, g * sh.w);
  const int base_c = r * k_keep;
  for (int k = 0; k < k_keep; ++k) {
    const int pos = inv_pos[base_c + k];
    if (pos >= 0) {
      const float wk = wts[base_c + k];
      const uint2 h4u = __ldg(reinterpret_cast<const uint2*>(y_f16 + static_cast<int64_t>(pos) * d.H) + i4);
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h4u.x));
      const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h4u.y));
      y.x = fmaf(wk, f01.x, y.x);
      y.y = fmaf(wk, f01.y, y.y);
      y.z = fmaf(wk, f23.x, y.z);
      y.w = fmaf(wk, f23.y, y.w);
    }
  }
  const int hch4 = d.HCH >> 2;
  float4* hy4 = reinterpret_cast<float4*>(hyper) + static_cast<int64_t>(r) * hch4;
  for (int s = 0; s < d.HC; ++s) {
    const float ij = inj[r * d.HC + s];
    float4 cur = hy4[static_cast<int64_t>(s) * h4 + i4];
    cur.x = fmaf(y.x, ij, cur.x);
    cur.y = fmaf(y.y, ij, cur.y);
    cur.z = fmaf(y.z, ij, cur.z);
    cur.w = fmaf(y.w, ij, cur.w);
    hy4[static_cast<int64_t>(s) * h4 + i4] = cur;
  }
}

__global__ void __launch_bounds__(256, 4) pf_fitq_cublas_to_yfx_kernel(
    int n_f, int k_keep, const __half* __restrict__ y_f16, const int32_t* __restrict__ inv_pos,
    const float* __restrict__ wts, int H, unsigned long long* __restrict__ yfx) {
  const int r = static_cast<int>(blockIdx.y);
  const int h4 = H >> 2;
  const int i4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (r >= n_f || i4 >= h4) return;
  float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
  const int base_c = r * k_keep;
  for (int k = 0; k < k_keep; ++k) {
    const int pos = inv_pos[base_c + k];
    if (pos >= 0) {
      const float wk = wts[base_c + k];
      const uint2 h4u = __ldg(reinterpret_cast<const uint2*>(y_f16 + static_cast<int64_t>(pos) * H) + i4);
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h4u.x));
      const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h4u.y));
      y.x = fmaf(wk, f01.x, y.x);
      y.y = fmaf(wk, f01.y, y.y);
      y.z = fmaf(wk, f23.x, y.z);
      y.w = fmaf(wk, f23.y, y.w);
    }
  }
  constexpr float kFxScale = 68719476736.0f;  // 2^36 (exact inverse of 2^-36 in pf_tpep_moe_prep_ybuf_f4_kernel)
  const int64_t k4 = static_cast<int64_t>(r) * h4 + i4;
  ulonglong2* dst2 = reinterpret_cast<ulonglong2*>(yfx) + 2 * k4;
  dst2[0] = make_ulonglong2(static_cast<unsigned long long>(__float2ll_rn(y.x * kFxScale)),
                            static_cast<unsigned long long>(__float2ll_rn(y.y * kFxScale)));
  dst2[1] = make_ulonglong2(static_cast<unsigned long long>(__float2ll_rn(y.z * kFxScale)),
                            static_cast<unsigned long long>(__float2ll_rn(y.w * kFxScale)));
}

// Track B1 + v4: Single-read register-resident float4 prefill HC norm with fused cuBLAS x_hi FP16 write.
// When skip_f32 is true, skips the 134 MB FP32 normed write and writes ONLY 67 MB FP16 to x_hi (or normed_f16).
__global__ void __launch_bounds__(256, 4) pf_hc_norm_f16_kernel(
    const exec::WindowHeader* hdr, const float* __restrict__ hyper, const float* __restrict__ w,
    Dims d, float* __restrict__ normed, __half* __restrict__ x_hi, bool skip_f32 = false) {
  __shared__ float sh[32];
  const int s = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= hdr->n_rows) return;
  const int n4 = d.H >> 2;
  const int64_t off4 = (static_cast<int64_t>(r) * d.HCH + static_cast<int64_t>(s) * d.H) >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(hyper) + off4;
  const float4* w4 = reinterpret_cast<const float4*>(w + static_cast<int64_t>(s) * d.H);
  float4* y4 = (!skip_f32 && normed) ? (reinterpret_cast<float4*>(normed) + off4) : nullptr;
  uint2* yh = x_hi ? (reinterpret_cast<uint2*>(x_hi) + off4) : nullptr;
  float ss = 0.f;
  if (n4 <= 1024) {
    float4 rv[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int i4 = static_cast<int>(threadIdx.x) + k * 256;
      if (i4 < n4) {
        const float4 v = __ldg(x4 + i4);
        rv[k] = v;
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
      }
    }
    ss = block_sum(ss, sh);
    const float rr = rsqrtf(ss / static_cast<float>(d.H) + d.eps);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int i4 = static_cast<int>(threadIdx.x) + k * 256;
      if (i4 < n4) {
        const float4 v = rv[k];
        const float4 wv = __ldg(w4 + i4);
        const float4 o = make_float4(v.x * rr * wv.x, v.y * rr * wv.y, v.z * rr * wv.z, v.w * rr * wv.w);
        if (y4) y4[i4] = o;
        if (yh) {
          const __half2 h01 = __floats2half2_rn(o.x, o.y);
          const __half2 h23 = __floats2half2_rn(o.z, o.w);
          yh[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                              *reinterpret_cast<const uint32_t*>(&h23));
        }
      }
    }
  } else {
    for (int i4 = static_cast<int>(threadIdx.x); i4 < n4; i4 += 256) {
      const float4 v = __ldg(x4 + i4);
      ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    ss = block_sum(ss, sh);
    const float rr = rsqrtf(ss / static_cast<float>(d.H) + d.eps);
    for (int i4 = static_cast<int>(threadIdx.x); i4 < n4; i4 += 256) {
      const float4 v = __ldg(x4 + i4);
      const float4 wv = __ldg(w4 + i4);
      const float4 o = make_float4(v.x * rr * wv.x, v.y * rr * wv.y, v.z * rr * wv.z, v.w * rr * wv.w);
      if (y4) y4[i4] = o;
      if (yh) {
        const __half2 h01 = __floats2half2_rn(o.x, o.y);
        const __half2 h23 = __floats2half2_rn(o.z, o.w);
        yh[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                            *reinterpret_cast<const uint32_t*>(&h23));
      }
    }
  }
}

// Ampere v3/v4 Mega-Fused Prefill Inject + Next HC Norm + cuBLAS x_hi write (d.H <= 4096):
// Eliminates pf_inject_v4_kernel launch AND saves 268 MB/layer of hyper HBM round-trip traffic!
__global__ void __launch_bounds__(256, 4) pf_inject_hc_norm_f16_kernel(
    const exec::WindowHeader* hdr, const float* __restrict__ y, const float* __restrict__ inj,
    const float* __restrict__ w, Dims d, float* __restrict__ hyper,
    float* __restrict__ normed, __half* __restrict__ x_hi, bool skip_f32 = false) {
  __shared__ float sh[32];
  const int s = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= hdr->n_rows) return;
  const int n4 = d.H >> 2;
  const int64_t off4 = (static_cast<int64_t>(r) * d.HCH + static_cast<int64_t>(s) * d.H) >> 2;
  float4* hy4 = reinterpret_cast<float4*>(hyper) + off4;
  const float4* y_in4 = reinterpret_cast<const float4*>(y) + static_cast<int64_t>(r) * n4;
  const float4* w4 = reinterpret_cast<const float4*>(w + static_cast<int64_t>(s) * d.H);
  float4* nm4 = (!skip_f32 && normed) ? (reinterpret_cast<float4*>(normed) + off4) : nullptr;
  uint2* yh = x_hi ? (reinterpret_cast<uint2*>(x_hi) + off4) : nullptr;
  const float ij = __ldg(inj + static_cast<int64_t>(r) * d.HC + s);
  float ss = 0.f;
  float4 rv[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i4 = static_cast<int>(threadIdx.x) + k * 256;
    if (i4 < n4) {
      const float4 cur = hy4[i4];
      const float4 yv = __ldg(y_in4 + i4);
      const float4 nv = make_float4(fmaf(yv.x, ij, cur.x), fmaf(yv.y, ij, cur.y),
                                    fmaf(yv.z, ij, cur.z), fmaf(yv.w, ij, cur.w));
      hy4[i4] = nv;
      rv[k] = nv;
      ss = fmaf(nv.x, nv.x, fmaf(nv.y, nv.y, fmaf(nv.z, nv.z, fmaf(nv.w, nv.w, ss))));
    }
  }
  ss = block_sum(ss, sh);
  const float rr = rsqrtf(ss / static_cast<float>(d.H) + d.eps);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i4 = static_cast<int>(threadIdx.x) + k * 256;
    if (i4 < n4) {
      const float4 nv = rv[k];
      const float4 wv = __ldg(w4 + i4);
      const float4 o = make_float4(nv.x * rr * wv.x, nv.y * rr * wv.y, nv.z * rr * wv.z, nv.w * rr * wv.w);
      if (nm4) nm4[i4] = o;
      if (yh) {
        const __half2 h01 = __floats2half2_rn(o.x, o.y);
        const __half2 h23 = __floats2half2_rn(o.z, o.w);
        yh[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                            *reinterpret_cast<const uint32_t*>(&h23));
      }
    }
  }
}

// Ampere v4 Mega-Fused MoE Direct Combine + Inject + Next Layer HC Norm (d.H <= 4096, d.HC <= 4):
// Reads y_f16 ONCE per token, updates hyper[4 streams], and writes next layer's normed_f16 (0 hyper round-trip!).
__global__ void __launch_bounds__(256, 3) pf_combine_direct_hc_norm_f16_kernel(
    const exec::WindowHeader* hdr, int n_f, int k_keep,
    const __half* __restrict__ y_f16, const int32_t* __restrict__ inv_pos,
    const float* __restrict__ wts, const float* __restrict__ sg,
    const float* __restrict__ shared, const float* __restrict__ inj,
    const float* __restrict__ next_nw, Dims d,
    float* __restrict__ hyper, float* __restrict__ normed, __half* __restrict__ x_hi, bool skip_f32) {
  __shared__ float sh[32];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= n_f || (hdr && r >= hdr->n_rows)) return;
  const int h4 = d.H >> 2;
  const float g = __ldg(sg + r);
  const float4* sh4 = reinterpret_cast<const float4*>(shared) + static_cast<int64_t>(r) * h4;
  const int base_c = r * k_keep;

  __shared__ int s_pos[16];
  __shared__ float s_wt[16];
  const int kk = min(k_keep, 16);
  if (static_cast<int>(threadIdx.x) < kk) {
    s_pos[threadIdx.x] = __ldg(inv_pos + base_c + threadIdx.x);
    s_wt[threadIdx.x] = __ldg(wts + base_c + threadIdx.x);
  }
  __syncthreads();

  float4 y[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int i4 = static_cast<int>(threadIdx.x) + t * 256;
    if (i4 < h4) {
      const float4 sv = __ldg(sh4 + i4);
      float4 acc = make_float4(g * sv.x, g * sv.y, g * sv.z, g * sv.w);
      for (int k = 0; k < kk; ++k) {
        const int pos = s_pos[k];
        if (pos >= 0) {
          const float wk = s_wt[k];
          const uint2 h4u = __ldg(reinterpret_cast<const uint2*>(y_f16 + static_cast<int64_t>(pos) * d.H) + i4);
          const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h4u.x));
          const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h4u.y));
          acc.x = fmaf(wk, f01.x, acc.x);
          acc.y = fmaf(wk, f01.y, acc.y);
          acc.z = fmaf(wk, f23.x, acc.z);
          acc.w = fmaf(wk, f23.y, acc.w);
        }
      }
      y[t] = acc;
    }
  }

  const int hch4 = d.HCH >> 2;
  for (int s = 0; s < d.HC; ++s) {
    const int64_t off4 = static_cast<int64_t>(r) * hch4 + static_cast<int64_t>(s) * h4;
    float4* hy4 = reinterpret_cast<float4*>(hyper) + off4;
    const float4* nw4 = reinterpret_cast<const float4*>(next_nw + static_cast<int64_t>(s) * d.H);
    float4* nm4 = (!skip_f32 && normed) ? (reinterpret_cast<float4*>(normed) + off4) : nullptr;
    uint2* yh = x_hi ? (reinterpret_cast<uint2*>(x_hi) + off4) : nullptr;
    const float ij = __ldg(inj + static_cast<int64_t>(r) * d.HC + s);
    float ss = 0.f;
    float4 nv[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int i4 = static_cast<int>(threadIdx.x) + t * 256;
      if (i4 < h4) {
        const float4 cur = hy4[i4];
        const float4 v = make_float4(fmaf(y[t].x, ij, cur.x), fmaf(y[t].y, ij, cur.y),
                                     fmaf(y[t].z, ij, cur.z), fmaf(y[t].w, ij, cur.w));
        hy4[i4] = v;
        nv[t] = v;
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
      }
    }
    ss = block_sum(ss, sh);
    const float rr = rsqrtf(ss / static_cast<float>(d.H) + d.eps);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int i4 = static_cast<int>(threadIdx.x) + t * 256;
      if (i4 < h4) {
        const float4 v = nv[t];
        const float4 wv = __ldg(nw4 + i4);
        const float4 o = make_float4(v.x * rr * wv.x, v.y * rr * wv.y, v.z * rr * wv.z, v.w * rr * wv.w);
        if (nm4) nm4[i4] = o;
        if (yh) {
          const __half2 h01 = __floats2half2_rn(o.x, o.y);
          const __half2 h23 = __floats2half2_rn(o.z, o.w);
          yh[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                              *reinterpret_cast<const uint32_t*>(&h23));
        }
      }
    }
  }
}

// Vectorized float4 SiLU(g)*u with fused cuBLAS x_hi FP16 cache write (skip_f32 drops dead FP32 hs write!).
__global__ void __launch_bounds__(256, 4) pf_silu_mul_f16_kernel(
    const exec::WindowHeader* hdr, const float* __restrict__ g, const float* __restrict__ u,
    int fs4, int n_lim, float* __restrict__ hs, __half* __restrict__ x_hi, bool skip_f32 = false) {
  const int n_live = hdr ? min(hdr->n_rows, n_lim) : n_lim;
  const int64_t tot4 = static_cast<int64_t>(n_live) * fs4;
  const int64_t step = static_cast<int64_t>(gridDim.x) * 256;
  const float4* g4 = reinterpret_cast<const float4*>(g);
  const float4* u4 = reinterpret_cast<const float4*>(u);
  float4* h4 = (!skip_f32 && hs) ? reinterpret_cast<float4*>(hs) : nullptr;
  uint2* yh = reinterpret_cast<uint2*>(x_hi);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; idx < tot4; idx += step) {
    const float4 gv = __ldg(g4 + idx);
    const float4 uv = __ldg(u4 + idx);
    const float4 o = make_float4(
        __fdividef(gv.x, 1.f + __expf(-gv.x)) * uv.x,
        __fdividef(gv.y, 1.f + __expf(-gv.y)) * uv.y,
        __fdividef(gv.z, 1.f + __expf(-gv.z)) * uv.z,
        __fdividef(gv.w, 1.f + __expf(-gv.w)) * uv.w);
    if (h4) h4[idx] = o;
    if (yh) {
      const __half2 h01 = __floats2half2_rn(o.x, o.y);
      const __half2 h23 = __floats2half2_rn(o.z, o.w);
      yh[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                           *reinterpret_cast<const uint32_t*>(&h23));
    }
  }
}

__global__ void __launch_bounds__(256, 4) pf_hc_mix_f16_kernel(
    const exec::WindowHeader* hdr, const float* __restrict__ mw, const float* __restrict__ normed,
    Dims d, float* __restrict__ mixed, __half* __restrict__ x_hi) {
  const int r = static_cast<int>(blockIdx.y);
  const int h4 = d.H >> 2;
  const int i4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (r >= hdr->n_rows || i4 >= h4) return;
  const int hch4 = d.HCH >> 2;
  const float4* mw4 = reinterpret_cast<const float4*>(mw) + static_cast<int64_t>(r) * hch4;
  const float4* nm4 = reinterpret_cast<const float4*>(normed) + static_cast<int64_t>(r) * hch4;
  float mx = 0.f, my = 0.f, mz = 0.f, mw_v = 0.f;
  for (int s = 0; s < d.HC; ++s) {
    const int64_t k4 = static_cast<int64_t>(s) * h4 + i4;
    const float4 m = __ldg(mw4 + k4);
    const float4 n = __ldg(nm4 + k4);
    mx = fmaf(__fdividef(1.f, 1.f + __expf(-m.x)), n.x, mx);
    my = fmaf(__fdividef(1.f, 1.f + __expf(-m.y)), n.y, my);
    mz = fmaf(__fdividef(1.f, 1.f + __expf(-m.z)), n.z, mz);
    mw_v = fmaf(__fdividef(1.f, 1.f + __expf(-m.w)), n.w, mw_v);
  }
  const float inv_hc = 1.f / static_cast<float>(d.HC);
  const float4 out = make_float4(mx * inv_hc, my * inv_hc, mz * inv_hc, mw_v * inv_hc);
  const int64_t o4 = static_cast<int64_t>(r) * h4 + i4;
  reinterpret_cast<float4*>(mixed)[o4] = out;
  if (x_hi) {
    const __half2 h01 = __floats2half2_rn(out.x, out.y);
    const __half2 h23 = __floats2half2_rn(out.z, out.w);
    reinterpret_cast<uint2*>(x_hi)[o4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                                    *reinterpret_cast<const uint32_t*>(&h23));
  }
}

// Ampere v4 Full-FP16 IO HC mix: reads 67 MB mw_f16 + 67 MB normed_f16 (half the HBM traffic of FP32!)
__global__ void __launch_bounds__(256, 4) pf_hc_mix_f16_io_kernel(
    const exec::WindowHeader* hdr, const __half* __restrict__ mw_f16, const __half* __restrict__ normed_f16,
    Dims d, float* __restrict__ mixed, __half* __restrict__ x_hi) {
  const int r = static_cast<int>(blockIdx.y);
  const int h4 = d.H >> 2;
  const int i4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (r >= hdr->n_rows || i4 >= h4) return;
  const int hch4 = d.HCH >> 2;
  const uint2* mw4 = reinterpret_cast<const uint2*>(mw_f16) + static_cast<int64_t>(r) * hch4;
  const uint2* nm4 = reinterpret_cast<const uint2*>(normed_f16) + static_cast<int64_t>(r) * hch4;
  float mx = 0.f, my = 0.f, mz = 0.f, mw_v = 0.f;
  for (int s = 0; s < d.HC; ++s) {
    const int64_t k4 = static_cast<int64_t>(s) * h4 + i4;
    const uint2 mu = __ldg(mw4 + k4);
    const uint2 nu = __ldg(nm4 + k4);
    const float2 m01 = __half22float2(*reinterpret_cast<const __half2*>(&mu.x));
    const float2 m23 = __half22float2(*reinterpret_cast<const __half2*>(&mu.y));
    const float2 n01 = __half22float2(*reinterpret_cast<const __half2*>(&nu.x));
    const float2 n23 = __half22float2(*reinterpret_cast<const __half2*>(&nu.y));
    mx = fmaf(__fdividef(1.f, 1.f + __expf(-m01.x)), n01.x, mx);
    my = fmaf(__fdividef(1.f, 1.f + __expf(-m01.y)), n01.y, my);
    mz = fmaf(__fdividef(1.f, 1.f + __expf(-m23.x)), n23.x, mz);
    mw_v = fmaf(__fdividef(1.f, 1.f + __expf(-m23.y)), n23.y, mw_v);
  }
  const float inv_hc = 1.f / static_cast<float>(d.HC);
  const float4 out = make_float4(mx * inv_hc, my * inv_hc, mz * inv_hc, mw_v * inv_hc);
  const int64_t o4 = static_cast<int64_t>(r) * h4 + i4;
  reinterpret_cast<float4*>(mixed)[o4] = out;
  if (x_hi) {
    const __half2 h01 = __floats2half2_rn(out.x, out.y);
    const __half2 h23 = __floats2half2_rn(out.z, out.w);
    reinterpret_cast<uint2*>(x_hi)[o4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                                    *reinterpret_cast<const uint32_t*>(&h23));
  }
}

// Ampere v4 Zero-Sync Warp-Vectorized GDN Out-Norm (d.vd == 128: 1 warp = 1 head, 32 lanes x float4 = 128,
// 8 heads/CTA, 0 __syncthreads(), 0 SMEM, coalesced uint2 FP16 store, optional skip dead FP32 ob2 write!).
__global__ void __launch_bounds__(256, 4) pf_gdn_out_norm_f16_warp_kernel(
    const exec::WindowHeader* hdr, const float* __restrict__ o, const float* __restrict__ z,
    const float* __restrict__ w, Dims d, int n_lim, float* __restrict__ y, __half* __restrict__ x_hi, bool skip_f32) {
  const int n_live = hdr ? min(hdr->n_rows, n_lim) : n_lim;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t head_glob = static_cast<int64_t>(blockIdx.x) * 8 + warp;
  const int64_t total_heads = static_cast<int64_t>(n_live) * static_cast<int64_t>(d.v_heads);
  if (head_glob >= total_heads) return;
  const int64_t k4 = head_glob * 32 + lane;
  const float4 v = __ldg(reinterpret_cast<const float4*>(o) + k4);
  float ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  const float rr = rsqrtf(ss * (1.0f / 128.0f) + d.eps);
  const float4 wv = __ldg(reinterpret_cast<const float4*>(w) + lane);
  const float4 zv = __ldg(reinterpret_cast<const float4*>(z) + k4);
  const float4 out = make_float4(
      v.x * rr * wv.x * __fdividef(1.f, 1.f + __expf(-zv.x)),
      v.y * rr * wv.y * __fdividef(1.f, 1.f + __expf(-zv.y)),
      v.z * rr * wv.z * __fdividef(1.f, 1.f + __expf(-zv.z)),
      v.w * rr * wv.w * __fdividef(1.f, 1.f + __expf(-zv.w)));
  if (!skip_f32 && y) reinterpret_cast<float4*>(y)[k4] = out;
  if (x_hi) {
    const __half2 h01 = __floats2half2_rn(out.x, out.y);
    const __half2 h23 = __floats2half2_rn(out.z, out.w);
    reinterpret_cast<uint2*>(x_hi)[k4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                                    *reinterpret_cast<const uint32_t*>(&h23));
  }
}

__global__ void __launch_bounds__(128, 8) pf_gdn_out_norm_f16_kernel(
    const exec::WindowHeader* hdr, const float* __restrict__ o, const float* __restrict__ z,
    const float* __restrict__ w, Dims d, float* __restrict__ y, __half* __restrict__ x_hi) {
  __shared__ float sh[32];
  const int head = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  const int j = static_cast<int>(threadIdx.x);
  if (r >= hdr->n_rows) return;
  const int64_t k = static_cast<int64_t>(r) * d.v_heads * d.vd + head * d.vd + j;
  const float v = __ldg(o + k);
  const float ss = block_sum(v * v, sh);
  const float rr = 1.f / sqrtf(ss / static_cast<float>(d.vd) + d.eps);
  const float out = v * rr * __ldg(w + j) * __fdividef(1.f, 1.f + __expf(-__ldg(z + k)));
  y[k] = out;
  if (x_hi) x_hi[k] = __float2half_rn(out);
}

__global__ void __launch_bounds__(256, 4) pf_inject_v4_kernel(
    const exec::WindowHeader* hdr, const float* __restrict__ y, const float* __restrict__ inj,
    Dims d, float* __restrict__ hyper) {
  const int r = static_cast<int>(blockIdx.y);
  const int h4 = d.H >> 2;
  const int i4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (r >= hdr->n_rows || i4 >= h4) return;
  const float4 v = __ldg(reinterpret_cast<const float4*>(y) + static_cast<int64_t>(r) * h4 + i4);
  const int hch4 = d.HCH >> 2;
  float4* hy4 = reinterpret_cast<float4*>(hyper) + static_cast<int64_t>(r) * hch4;
  for (int s = 0; s < d.HC; ++s) {
    const float ij = inj[r * d.HC + s];
    float4 cur = hy4[static_cast<int64_t>(s) * h4 + i4];
    cur.x = fmaf(v.x, ij, cur.x);
    cur.y = fmaf(v.y, ij, cur.y);
    cur.z = fmaf(v.z, ij, cur.z);
    cur.w = fmaf(v.w, ij, cur.w);
    hy4[static_cast<int64_t>(s) * h4 + i4] = cur;
  }
}

static __half* pf_tpep_cublas_acquire_xhi(int dev, const float* raw_x, int64_t raw_ldx,
                                          int n_tok, int K, cudaStream_t s) {
  if (dev < 0 || dev >= 64 || !raw_x || n_tok <= 0 || K <= 0 || (K & 3) != 0) return nullptr;
  if (pf_tpep_device_shared(dev) || !pf_tpep_cublas_is_tpep_active(dev)) return nullptr;
#if defined(CX_ARCH_PACK_AMPERE)
  if (pf_tpep_imma_dense_active(dev)) {
    __half* dst = vx::arch::ampere_pf_imma_dense::acquire_x_f16(dev, raw_x, raw_ldx, n_tok, K, s);
    if (dst && pf_tpep_cublas_enabled(false)) {
      auto& D = g_cublas_dev[dev];
      std::lock_guard<std::mutex> lk(D.op_mu);
      D.last_raw_x = raw_x;
      D.x_hi_ext = dst;
      D.last_ldx = raw_ldx;
      D.last_K = K;
      D.last_n = n_tok;
      D.last_hilo = false;
      D.last_stream = s;
    }
    return dst;
  }
#endif
  if (!pf_tpep_cublas_enabled(false)) return nullptr;
  const size_t need_e = static_cast<size_t>(n_tok) * static_cast<size_t>(K);
  auto& D = g_cublas_dev[dev];
  std::lock_guard<std::mutex> lk(D.op_mu);
  if (!pf_tpep_cublas_ensure_ready_locked(dev, 0, need_e, false, s)) return nullptr;
  if (D.x_cap < need_e || !D.x_hi) return nullptr;
  D.last_raw_x = raw_x;
  D.x_hi_ext = nullptr;
  D.last_ldx = raw_ldx;
  D.last_K = K;
  D.last_n = n_tok;
  D.last_hilo = false;
  D.last_stream = s;
  return D.x_hi;
}

static bool pf_tpep_cublas_register_xhi_ext(int dev, const float* raw_x, __half* ext_f16,
                                            int64_t raw_ldx, int n_tok, int K, cudaStream_t s) {
  if (dev < 0 || dev >= 64 || !raw_x || !ext_f16 || n_tok <= 0 || K <= 0 || (K & 3) != 0) return false;
  if (pf_tpep_device_shared(dev) || !pf_tpep_cublas_is_tpep_active(dev)) return false;
#if defined(CX_ARCH_PACK_AMPERE)
  if (pf_tpep_imma_dense_active(dev)) {
    vx::arch::ampere_pf_imma_dense::register_ext_f16(dev, raw_x, ext_f16, raw_ldx, n_tok, K, s);
    if (pf_tpep_cublas_enabled(false)) {
      auto& D = g_cublas_dev[dev];
      std::lock_guard<std::mutex> lk(D.op_mu);
      D.last_raw_x = raw_x;
      D.x_hi_ext = ext_f16;
      D.last_ldx = raw_ldx;
      D.last_K = K;
      D.last_n = n_tok;
      D.last_hilo = false;
      D.last_stream = s;
    }
    return true;
  }
#endif
  if (!pf_tpep_cublas_enabled(false)) return false;
  auto& D = g_cublas_dev[dev];
  std::lock_guard<std::mutex> lk(D.op_mu);
  D.last_raw_x = raw_x;
  D.x_hi_ext = ext_f16;
  D.last_ldx = raw_ldx;
  D.last_K = K;
  D.last_n = n_tok;
  D.last_hilo = false;
  D.last_stream = s;
  return true;
}

static bool pf_fitq_cublas_env_on() {
  static const bool on = [] {
    const char* e = std::getenv("VX_PF_FITQ_CUBLAS");
    return (!e || !*e) ? true : (std::atoi(e) != 0);
  }();
  return on;
}

static bool pf_fitq_cublas_ensure_ws(PfFitqCublasMoeDev& S, int n_expert, int H, int ff, int npos, int cells) {
  constexpr size_t kMaxE = 512;
  if (!S.host_ready) {
    if (cudaMalloc(&S.d_eptr_act, kMaxE * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&S.d_A, kMaxE * sizeof(void*)) != cudaSuccess ||
        cudaMalloc(&S.d_B, kMaxE * sizeof(void*)) != cudaSuccess ||
        cudaMalloc(&S.d_C, kMaxE * sizeof(void*)) != cudaSuccess ||
        cudaMalloc(&S.d_A_dn, kMaxE * sizeof(void*)) != cudaSuccess ||
        cudaMalloc(&S.d_B_dn, kMaxE * sizeof(void*)) != cudaSuccess ||
        cudaMalloc(&S.d_C_dn, kMaxE * sizeof(void*)) != cudaSuccess ||
        cudaMallocHost(&S.h_cnt, kMaxE * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&S.h_off, kMaxE * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&S.h_eptr, kMaxE * sizeof(uint64_t)) != cudaSuccess ||
        cudaMallocHost(&S.h_eptr_act, kMaxE * sizeof(uint64_t)) != cudaSuccess ||
        cudaMallocHost(&S.h_A, kMaxE * sizeof(void*)) != cudaSuccess ||
        cudaMallocHost(&S.h_B, kMaxE * sizeof(void*)) != cudaSuccess ||
        cudaMallocHost(&S.h_C, kMaxE * sizeof(void*)) != cudaSuccess ||
        cudaMallocHost(&S.h_A_dn, kMaxE * sizeof(void*)) != cudaSuccess ||
        cudaMallocHost(&S.h_B_dn, kMaxE * sizeof(void*)) != cudaSuccess ||
        cudaMallocHost(&S.h_C_dn, kMaxE * sizeof(void*)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    S.host_ready = true;
  }
  const size_t w_need = static_cast<size_t>(n_expert) * static_cast<size_t>(2 * ff) * static_cast<size_t>(H);
  const size_t x_need = static_cast<size_t>(npos) * static_cast<size_t>(H);
  const size_t gu_need = std::max(static_cast<size_t>(npos) * static_cast<size_t>(2 * ff),
                                  (static_cast<size_t>(npos) * static_cast<size_t>(H) + 1) / 2);
  const size_t h_need = static_cast<size_t>(npos) * static_cast<size_t>(ff);
  const size_t inv_need = static_cast<size_t>(cells);
  size_t add_bytes = 0;
  if (S.w_cap < w_need) add_bytes += w_need * sizeof(__half);
  if (S.x_cap < x_need) add_bytes += x_need * sizeof(__half);
  if (S.gu_cap < gu_need) add_bytes += gu_need * sizeof(float);
  if (S.h_cap < h_need) add_bytes += h_need * sizeof(__half);
  if (S.inv_cap < inv_need) add_bytes += inv_need * sizeof(int32_t);
  if (add_bytes > 0) {
    size_t free_b = 0, tot_b = 0;
    if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess || free_b < add_bytes + (1ULL << 30)) {
      (void)cudaGetLastError();
      return false;
    }
    auto grow = [&](auto*& ptr, size_t& cap, size_t need) -> bool {
      if (cap >= need) return true;
      using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
      T* np = nullptr;
      if (cudaMalloc(&np, need * sizeof(T)) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      if (ptr) (void)cudaFree(ptr);
      ptr = np;
      cap = need;
      return true;
    };
    if (!grow(S.w_f16, S.w_cap, w_need) || !grow(S.x_f16, S.x_cap, x_need) ||
        !grow(S.gu_f32, S.gu_cap, gu_need) || !grow(S.h_f16, S.h_cap, h_need) ||
        !grow(S.inv_pos, S.inv_cap, inv_need)) {
      return false;
    }
  }
  // Opportunistic separate down-weight buffer + non-blocking aux stream for overlapping deq(Down) with grouped GEMM(GU)
  // on roomy VRAM (80 GB A100); skipped gracefully on tight VRAM without affecting correctness or fallback.
  const size_t w_dn_need = static_cast<size_t>(n_expert) * static_cast<size_t>(H) * static_cast<size_t>(ff);
  if (S.w_dn_cap < w_dn_need) {
    size_t free_b = 0, tot_b = 0;
    if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess &&
        free_b >= w_dn_need * sizeof(__half) + (3ULL << 30)) {
      __half* nd = nullptr;
      if (cudaMalloc(&nd, w_dn_need * sizeof(__half)) == cudaSuccess) {
        if (S.w_dn_f16) (void)cudaFree(S.w_dn_f16);
        S.w_dn_f16 = nd;
        S.w_dn_cap = w_dn_need;
      } else {
        (void)cudaGetLastError();
      }
    }
  }
  if (S.w_dn_f16 && !S.aux_stream) {
    if (cudaStreamCreateWithFlags(&S.aux_stream, cudaStreamNonBlocking) != cudaSuccess) {
      (void)cudaGetLastError();
      S.aux_stream = nullptr;
    }
  }
  if (S.aux_stream && !S.ev_eptr_ready) {
    if (cudaEventCreateWithFlags(&S.ev_eptr_ready, cudaEventDisableTiming) != cudaSuccess) {
      (void)cudaGetLastError();
      S.ev_eptr_ready = nullptr;
    }
  }
  if (S.aux_stream && !S.ev_dn_ready) {
    if (cudaEventCreateWithFlags(&S.ev_dn_ready, cudaEventDisableTiming) != cudaSuccess) {
      (void)cudaGetLastError();
      S.ev_dn_ready = nullptr;
    }
  }
  return true;
}

#if defined(CX_ARCH_PACK_AMPERE)
static vx::arch::ampere_pf_imma::PfFitqImmaDev g_fitq_imma_dev[64];
static std::atomic<bool> g_fitq_moe_used_imma[64]{};
#endif

}  // namespace

bool pf_ampere_fitq_imma_env_enabled(int dev) {
#if defined(CX_ARCH_PACK_AMPERE)
  return vx::arch::ampere_pf_imma::env_enabled(dev);
#else
  (void)dev;
  return false;
#endif
}

void pf_ampere_fitq_imma_bind_ext_ws(int dev, const PfFitqImmaExtWs* ws) {
#if defined(CX_ARCH_PACK_AMPERE)
  if (dev < 0 || dev >= 64) return;
  auto& SI = g_fitq_imma_dev[dev];
  std::lock_guard<std::mutex> lk(SI.mu);
  if (ws && ws->xq && ws->hq && ws->y_f16 && ws->inv_pos && ws->chunks && ws->meta) {
    SI.ext_xq = reinterpret_cast<vx::arch::ampere_pf_imma::PfFitqAct128*>(ws->xq);
    SI.ext_xq_cap = ws->xq_bytes / sizeof(vx::arch::ampere_pf_imma::PfFitqAct128);
    SI.ext_hq = reinterpret_cast<vx::arch::ampere_pf_imma::PfFitqAct128*>(ws->hq);
    SI.ext_hq_cap = ws->hq_bytes / sizeof(vx::arch::ampere_pf_imma::PfFitqAct128);
    SI.ext_y_f16 = ws->y_f16;
    SI.ext_y_cap = ws->y_elems;
    SI.ext_inv_pos = ws->inv_pos;
    SI.ext_inv_cap = ws->inv_elems;
    SI.ext_chunks = reinterpret_cast<vx::arch::ampere_pf_imma::PfImmaChunk*>(ws->chunks);
    SI.ext_chunks_cap = ws->chunks_cap;
    SI.ext_meta = ws->meta;
  } else {
    SI.ext_xq = nullptr; SI.ext_xq_cap = 0;
    SI.ext_hq = nullptr; SI.ext_hq_cap = 0;
    SI.ext_y_f16 = nullptr; SI.ext_y_cap = 0;
    SI.ext_inv_pos = nullptr; SI.ext_inv_cap = 0;
    SI.ext_chunks = nullptr; SI.ext_chunks_cap = 0;
    SI.ext_meta = nullptr;
    SI.act_xq = SI.xq;
    SI.act_hq = SI.hq;
    SI.act_y_f16 = SI.y_f16;
    SI.act_inv_pos = SI.inv_pos;
    SI.act_chunks = SI.chunks;
    SI.act_chunks_cap = SI.chunks_cap;
    SI.act_meta = SI.meta;
  }
#else
  (void)dev; (void)ws;
#endif
}

bool pf_ampere_fitq_cublas_moe_available(int dev, int cc_major, uint32_t t_gu, uint32_t t_down,
                                         int n_f, int n_local, int H, int ff, int k_keep, int npos) {
  if (dev < 0 || dev >= 64 || cc_major < 8) return false;
  if (pf_tpep_device_shared(dev)) return false;
  if (n_f <= 0 || n_local <= 0 || n_local > 512 || H <= 0 || ff <= 0 || k_keep <= 0 || npos <= 0) return false;
  if ((H & 127) != 0 || (ff & 127) != 0) return false;
  if (!quant::fitq::is_fitq(static_cast<int>(t_gu)) || !quant::fitq::is_fitq(static_cast<int>(t_down))) return false;
#if defined(CX_ARCH_PACK_AMPERE)
  if (vx::arch::ampere_pf_imma::env_enabled(dev)) {
    auto& SI = g_fitq_imma_dev[dev];
    std::lock_guard<std::mutex> lk(SI.mu);
    if (vx::arch::ampere_pf_imma::ensure_ws(SI, dev, n_local, H, ff, n_f, npos, n_f * k_keep)) return true;
  }
#endif
  if (!pf_fitq_cublas_env_on() || n_f < 64) return false;
  if (!g_cublas_api.load() || !g_cublas_api.gemm_grouped_batched_ex_fn) return false;
  auto& D = g_cublas_dev[dev];
  {
    std::lock_guard<std::mutex> lk(D.op_mu);
    if (!pf_tpep_cublas_ensure_ready_locked(dev, 0, 0, false, nullptr)) return false;
  }
  auto& S = g_fitq_moe_dev[dev];
  std::lock_guard<std::mutex> lk(S.mu);
  return pf_fitq_cublas_ensure_ws(S, n_local, H, ff, npos, n_f * k_keep);
}

bool pf_ampere_fitq_cublas_moe_run(int dev, uint32_t t_gu, uint32_t t_down,
                                   const float* raw_x, int64_t raw_ldx,
                                   const int32_t* fill_cnt, const int32_t* off, const int32_t* order,
                                   const int32_t* n_tiles,
                                   const uint64_t* eptr, int ep_lo, int64_t slab_gu, int64_t gu_row, int64_t down_row,
                                   int n_f, int n_local, int H, int ff, int k_keep, int npos,
                                   unsigned int* d_flags, cudaStream_t s) {
  if (dev < 0 || dev >= 64 || !raw_x || slab_gu != static_cast<int64_t>(ff) * gu_row) return false;
#if defined(CX_ARCH_PACK_AMPERE)
  if (vx::arch::ampere_pf_imma::env_enabled(dev)) {
    ProfScope ps_imma(4, "fitq_imma_moe", s);
    auto& SI = g_fitq_imma_dev[dev];
    std::lock_guard<std::mutex> lk_i(SI.mu);
    const int cells = n_f * k_keep;
    if (vx::arch::ampere_pf_imma::ensure_ws(SI, dev, n_local, H, ff, n_f, npos, cells)) {
      const bool sm86_opt = vx::arch::ampere_pf_imma::use_sm86_opt(pf_tpep_dev_cc(dev));
      VX_CK(cudaMemsetAsync(SI.act_inv_pos, 0xFF, static_cast<size_t>(cells) * sizeof(int32_t), s));
      vx::arch::ampere_pf_imma::pf_fitq_imma_quant_x_tok_kernel<<<static_cast<unsigned>((n_f + 7) / 8), 256, 0, s>>>(
          raw_x, raw_ldx, n_f, H, SI.act_xq);
      vx::arch::ampere_pf_imma::launch_build_chunks(
          sm86_opt, s, fill_cnt, off, eptr, ep_lo, n_local, SI.act_chunks_cap, SI.act_chunks, SI.act_meta, d_flags);
      vx::arch::ampere_pf_imma::pf_fitq_imma_build_inv_pos_from_chunks_kernel<<<static_cast<unsigned>(std::max(1, SI.num_sms)), 256, 0, s>>>(
          SI.act_chunks, SI.act_meta, order, cells, SI.act_inv_pos);
      const unsigned grid_gu = static_cast<unsigned>(std::max(1, SI.num_sms * 2));
      vx::arch::ampere_pf_imma::launch_gu_fused(
          sm86_opt, t_gu, grid_gu, s, SI.act_chunks, SI.act_meta, SI.act_xq, order, k_keep, slab_gu, gu_row, H, ff, SI.act_hq);
      const unsigned grid_dn = static_cast<unsigned>(std::max(1, SI.num_sms * 2));
      vx::arch::ampere_pf_imma::launch_down(
          sm86_opt, t_down, grid_dn, s, SI.act_chunks, SI.act_meta, SI.act_hq, 2 * slab_gu, down_row, H, ff, SI.act_y_f16);
      g_fitq_moe_used_imma[dev].store(true, std::memory_order_release);
      VX_CK(cudaGetLastError());
      return true;
    }
  }
  g_fitq_moe_used_imma[dev].store(false, std::memory_order_release);
#endif
  auto& api = g_cublas_api;
  if (!api.gemm_grouped_batched_ex_fn) return false;
  cudaStreamCaptureStatus cap_run = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap_run) == cudaSuccess && cap_run != cudaStreamCaptureStatusNone) return false;
  auto& D = g_cublas_dev[dev];
  auto& S = g_fitq_moe_dev[dev];
  std::lock_guard<std::mutex> lk_s(S.mu);
  const int cells = n_f * k_keep;
  if (!pf_fitq_cublas_ensure_ws(S, n_local, H, ff, npos, cells)) return false;

  // Step 1: Copy fill_cnt/off/eptr[ep_lo..ep_lo+n_local) to pinned host while GPU runs inv_pos clear + gather+rot128(X)
  // NOTE: pf_[tpep_]moe_plan zeroes cnt[] and pf_[tpep_]moe_scatter accumulates exact per-expert counts into fill[].
  VX_CK(cudaMemsetAsync(S.inv_pos, 0xFF, static_cast<size_t>(cells) * sizeof(int32_t), s));
  VX_CK(cudaMemcpyAsync(S.h_cnt, fill_cnt, static_cast<size_t>(n_local) * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
  VX_CK(cudaMemcpyAsync(S.h_off, off, static_cast<size_t>(n_local) * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
  VX_CK(cudaMemcpyAsync(S.h_eptr, eptr + ep_lo, static_cast<size_t>(n_local) * sizeof(uint64_t), cudaMemcpyDeviceToHost, s));
  pf_fitq_cublas_gather_rot_f16_kernel<<<(npos + 7) / 8, 256, 0, s>>>(
      raw_x, raw_ldx, order, n_tiles, npos, cells, H, k_keep, S.x_f16, S.inv_pos);
  VX_CK(cudaStreamSynchronize(s));

  int n_act = 0;
  int transa[512], transb[512], m_arr[512], n_arr[512], k_arr[512];
  int lda_arr[512], ldb_arr[512], ldc_arr[512], grp_sz[512];
  float alpha_arr[512], beta_arr[512];
  bool any_missing = false;
  for (int e = 0; e < n_local; ++e) {
    const int c = S.h_cnt[e];
    if (c <= 0) continue;
    if (S.h_eptr[e] == 0ull) {
      any_missing = true;
      continue;
    }
    S.h_eptr_act[n_act] = S.h_eptr[e];
    transa[n_act] = TpCublasApi::OP_T;
    transb[n_act] = TpCublasApi::OP_N;
    m_arr[n_act] = 2 * ff;
    n_arr[n_act] = c;
    k_arr[n_act] = H;
    lda_arr[n_act] = H;
    ldb_arr[n_act] = H;
    ldc_arr[n_act] = 2 * ff;
    grp_sz[n_act] = 1;
    alpha_arr[n_act] = 1.0f;
    beta_arr[n_act] = 0.0f;
    S.h_A[n_act] = S.w_f16 + static_cast<size_t>(n_act) * static_cast<size_t>(2 * ff) * static_cast<size_t>(H);
    S.h_B[n_act] = S.x_f16 + static_cast<size_t>(S.h_off[e]) * static_cast<size_t>(H);
    S.h_C[n_act] = reinterpret_cast<__half*>(S.gu_f32) + static_cast<size_t>(S.h_off[e]) * static_cast<size_t>(2 * ff);
    ++n_act;
  }
  if (any_missing && d_flags) {
    pf_fitq_cublas_or_flag_kernel<<<1, 1, 0, s>>>(d_flags, 2u);
  }
  S.last_n_act = n_act;
  if (n_act == 0) return true;

  // Step 2: Upload active expert pointers & GEMM pointer tables (~8 KB), dequant stacked [gate; up] -> FP16.
  // When w_dn_f16 + aux_stream are available (80 GB A100), overlap deq(Down) on aux_stream concurrently with
  // Tensor-Core compute-bound grouped GEMM(GU) + SiLU_rot on stream s (hiding ~25-35 ms/pass of deq(Down)!).
  static const bool overlap_env = [] {
    const char* e = std::getenv("VX_PF_FITQ_OVERLAP");
    return (e && *e) ? (std::atoi(e) != 0) : false;
  }();
  const bool overlap_dn = overlap_env && S.w_dn_f16 &&
                          S.w_dn_cap >= static_cast<size_t>(n_act) * static_cast<size_t>(H) * static_cast<size_t>(ff) &&
                          S.aux_stream && S.ev_eptr_ready && S.ev_dn_ready;
  __half* y_f16 = reinterpret_cast<__half*>(S.gu_f32);
  __half* w_dn_dst = overlap_dn ? S.w_dn_f16 : S.w_f16;

  VX_CK(cudaMemcpyAsync(S.d_eptr_act, S.h_eptr_act, static_cast<size_t>(n_act) * sizeof(uint64_t), cudaMemcpyHostToDevice, s));
  VX_CK(cudaMemcpyAsync(S.d_A, S.h_A, static_cast<size_t>(n_act) * sizeof(void*), cudaMemcpyHostToDevice, s));
  VX_CK(cudaMemcpyAsync(S.d_B, S.h_B, static_cast<size_t>(n_act) * sizeof(void*), cudaMemcpyHostToDevice, s));
  VX_CK(cudaMemcpyAsync(S.d_C, S.h_C, static_cast<size_t>(n_act) * sizeof(void*), cudaMemcpyHostToDevice, s));
  launch_deq_fitq_experts_rot_f16(t_gu, S.d_eptr_act, 0, gu_row, n_act, 2 * ff, H, S.w_f16, s);

  if (overlap_dn) {
    // Launch deq(Down) on aux_stream right after deq(GU) completes so it runs strictly in parallel with GU GEMM!
    VX_CK(cudaEventRecord(S.ev_eptr_ready, s));
    VX_CK(cudaStreamWaitEvent(S.aux_stream, S.ev_eptr_ready, 0));
    launch_deq_fitq_experts_rot_f16(t_down, S.d_eptr_act, 2 * slab_gu, down_row, n_act, H, ff, w_dn_dst, S.aux_stream);
    VX_CK(cudaEventRecord(S.ev_dn_ready, S.aux_stream));
  }

  // Step 3: Grouped FP16 Tensor Core GEMM for stacked [gate; up] -> FP16 (COMPUTE_32F accumulation; cuBLAS requires Ctype=R_16F on sm_80)
  {
    std::lock_guard<std::mutex> lk_d(D.op_mu);
    pf_tpep_cublas_bind_stream_locked(D, s);
    const int rc = api.gemm_grouped_batched_ex_fn(
        D.handle, transa, transb, m_arr, n_arr, k_arr,
        alpha_arr, S.d_A, TpCublasApi::R_16F, lda_arr,
        S.d_B, TpCublasApi::R_16F, ldb_arr,
        beta_arr, S.d_C, TpCublasApi::R_16F, ldc_arr,
        n_act, grp_sz, TpCublasApi::COMPUTE_32F);
    if (rc != 0) fail("prefill: cublasGemmGroupedBatchedEx(gate_up) failed rc={}", rc);
  }

  // Step 4: Fused SiLU(gate)*up + block-128 FWHT rotation -> h_f16
  pf_fitq_cublas_silu_rot_f16_kernel<<<(npos + 7) / 8, 256, 0, s>>>(
      reinterpret_cast<const __half*>(S.gu_f32), order, n_tiles, npos, ff, S.h_f16);

  // Step 5: Dequant down -> FP16 (already overlapped on aux_stream if overlap_dn) + Grouped FP16 Tensor Core GEMM -> y_f16
  int g = 0;
  for (int e = 0; e < n_local; ++e) {
    const int c = S.h_cnt[e];
    if (c <= 0 || S.h_eptr[e] == 0ull) continue;
    m_arr[g] = H;
    k_arr[g] = ff;
    lda_arr[g] = ff;
    ldb_arr[g] = ff;
    ldc_arr[g] = H;
    S.h_A_dn[g] = w_dn_dst + static_cast<size_t>(g) * static_cast<size_t>(H) * static_cast<size_t>(ff);
    S.h_B_dn[g] = S.h_f16 + static_cast<size_t>(S.h_off[e]) * static_cast<size_t>(ff);
    S.h_C_dn[g] = y_f16 + static_cast<size_t>(S.h_off[e]) * static_cast<size_t>(H);
    ++g;
  }
  VX_CK(cudaMemcpyAsync(S.d_A_dn, S.h_A_dn, static_cast<size_t>(n_act) * sizeof(void*), cudaMemcpyHostToDevice, s));
  VX_CK(cudaMemcpyAsync(S.d_B_dn, S.h_B_dn, static_cast<size_t>(n_act) * sizeof(void*), cudaMemcpyHostToDevice, s));
  VX_CK(cudaMemcpyAsync(S.d_C_dn, S.h_C_dn, static_cast<size_t>(n_act) * sizeof(void*), cudaMemcpyHostToDevice, s));
  if (overlap_dn) {
    VX_CK(cudaStreamWaitEvent(s, S.ev_dn_ready, 0));
  } else {
    launch_deq_fitq_experts_rot_f16(t_down, S.d_eptr_act, 2 * slab_gu, down_row, n_act, H, ff, w_dn_dst, s);
  }

  {
    std::lock_guard<std::mutex> lk_d(D.op_mu);
    pf_tpep_cublas_bind_stream_locked(D, s);
    const int rc = api.gemm_grouped_batched_ex_fn(
        D.handle, transa, transb, m_arr, n_arr, k_arr,
        alpha_arr, S.d_A_dn, TpCublasApi::R_16F, lda_arr,
        S.d_B_dn, TpCublasApi::R_16F, ldb_arr,
        beta_arr, S.d_C_dn, TpCublasApi::R_16F, ldc_arr,
        n_act, grp_sz, TpCublasApi::COMPUTE_32F);
    if (rc != 0) fail("prefill: cublasGemmGroupedBatchedEx(down) failed rc={}", rc);
  }
  VX_CK(cudaGetLastError());
  return true;
}

void pf_ampere_fitq_cublas_combine(int dev, const exec::WindowHeader* hdr, int n_f, int k_keep,
                                   const float* wts, const float* sg, const float* shared,
                                   const float* inj, Dims d, float* hyper, cudaStream_t s) {
  ProfScope ps_comb(5, "fitq_combine", s);
  const __half* y_f16 = nullptr;
  const int32_t* inv_pos = nullptr;
#if defined(CX_ARCH_PACK_AMPERE)
  if (g_fitq_moe_used_imma[dev].load(std::memory_order_acquire)) {
    auto& SI = g_fitq_imma_dev[dev];
    y_f16 = SI.act_y_f16;
    inv_pos = SI.act_inv_pos;
  } else
#endif
  {
    auto& S = g_fitq_moe_dev[dev];
    y_f16 = reinterpret_cast<const __half*>(S.gu_f32);
    inv_pos = S.inv_pos;
  }
  const int h4 = d.H >> 2;
  pf_combine_direct_f16_kernel<<<dim3((h4 + 255) / 256, n_f), 256, 0, s>>>(
      hdr, n_f, k_keep, y_f16, inv_pos, wts, sg, shared, inj, d, hyper);
  VX_CK(cudaGetLastError());
}

void pf_ampere_fitq_cublas_combine_hc_norm(int dev, const exec::WindowHeader* hdr, int n_f, int k_keep,
                                           const float* wts, const float* sg, const float* shared,
                                           const float* inj, const float* next_nw, Dims d,
                                           float* hyper, float* normed, bool want_xhi, bool normed_as_f16,
                                           cudaStream_t s) {
  if (n_f <= 0) return;
  ProfScope ps_comb(5, "fitq_combine", s);
  pf_tpep_cublas_invalidate_x(dev);
  const __half* y_f16 = nullptr;
  const int32_t* inv_pos = nullptr;
#if defined(CX_ARCH_PACK_AMPERE)
  if (g_fitq_moe_used_imma[dev].load(std::memory_order_acquire)) {
    auto& SI = g_fitq_imma_dev[dev];
    y_f16 = SI.act_y_f16;
    inv_pos = SI.act_inv_pos;
  } else
#endif
  {
    auto& S = g_fitq_moe_dev[dev];
    y_f16 = reinterpret_cast<const __half*>(S.gu_f32);
    inv_pos = S.inv_pos;
  }
  __half* x_hi = nullptr;
  bool skip_f32 = false;
  if (normed_as_f16 && want_xhi &&
      pf_tpep_cublas_register_xhi_ext(dev, normed, reinterpret_cast<__half*>(normed), d.HCH, n_f, d.HCH, s)) {
    x_hi = reinterpret_cast<__half*>(normed);
    skip_f32 = true;
  } else if (want_xhi) {
    x_hi = pf_tpep_cublas_acquire_xhi(dev, normed, d.HCH, n_f, d.HCH, s);
  }
  pf_combine_direct_hc_norm_f16_kernel<<<static_cast<unsigned>(n_f), 256, 0, s>>>(
      hdr, n_f, k_keep, y_f16, inv_pos, wts, sg, shared, inj, next_nw, d, hyper, normed, x_hi, skip_f32);
  VX_CK(cudaGetLastError());
}

void pf_ampere_fitq_cublas_to_yfx(int dev, int n_f, int k_keep, const float* wts, int H,
                                  unsigned long long* yfx, cudaStream_t s) {
  const __half* y_f16 = nullptr;
  const int32_t* inv_pos = nullptr;
#if defined(CX_ARCH_PACK_AMPERE)
  if (g_fitq_moe_used_imma[dev].load(std::memory_order_acquire)) {
    auto& SI = g_fitq_imma_dev[dev];
    y_f16 = SI.act_y_f16;
    inv_pos = SI.act_inv_pos;
  } else
#endif
  {
    auto& S = g_fitq_moe_dev[dev];
    y_f16 = reinterpret_cast<const __half*>(S.gu_f32);
    inv_pos = S.inv_pos;
  }
  const int h4 = H >> 2;
  pf_fitq_cublas_to_yfx_kernel<<<dim3((h4 + 255) / 256, n_f), 256, 0, s>>>(
      n_f, k_keep, y_f16, inv_pos, wts, H, yfx);
  VX_CK(cudaGetLastError());
}

void pf_tpep_rebind_normed_f16(int dev, const float* normed, int HCH, int n_tok, cudaStream_t s) {
  (void)pf_tpep_cublas_register_xhi_ext(dev, normed, const_cast<__half*>(reinterpret_cast<const __half*>(normed)),
                                        HCH, n_tok, HCH, s);
}

bool pf_tpep_kcheck_hc_ext_cache(int dev, double* down_rel_out, double* inj_rel_out, double* up_rel_out) {
  if (dev < 0 || dev >= 64) return false;
  if (!pf_tpep_cublas_api_ok() || pf_tpep_device_shared(dev)) return false;
  struct ActiveGuard {
    int dev;
    bool prev;
    ~ActiveGuard() { pf_tpep_cublas_set_active(dev, prev); }
  } active_guard{dev, pf_tpep_cublas_is_tpep_active(dev)};
  pf_tpep_cublas_set_active(dev, true);
  if (!pf_tpep_cublas_enabled(false)) return false;
  const int n_tok = 16, K = 256, M_dn = 32, M_inj = 4, M_up = 256;
  const size_t w_max = static_cast<size_t>(M_up) * static_cast<size_t>(K);
  const size_t x_max = static_cast<size_t>(n_tok) * static_cast<size_t>(K);
  auto& D = g_cublas_dev[dev];
  {
    std::lock_guard<std::mutex> lk(D.op_mu);
    if (!pf_tpep_cublas_ensure_ready_locked(dev, w_max, x_max, false, nullptr)) return false;
  }
  auto make_f16_vec = [](size_t n, uint32_t seed, float scale) {
    std::vector<__half> v(n);
    uint32_t st = seed;
    for (size_t i = 0; i < n; ++i) {
      st = st * 1664525u + 1013904223u;
      const float r = (static_cast<float>((st >> 8) & 0xFFFFu) / 32768.0f - 1.0f) * scale;
      v[i] = __float2half_rn(r);
    }
    return v;
  };
  const std::vector<__half> h_x16 = make_f16_vec(static_cast<size_t>(n_tok) * K, 0x11223344u, 1.25f);
  std::vector<float> h_x32(h_x16.size());
  for (size_t i = 0; i < h_x16.size(); ++i) h_x32[i] = __half2float(h_x16[i]);
  const std::vector<__half> h_wdn = make_f16_vec(static_cast<size_t>(M_dn) * K, 0x22334455u, 0.25f);
  const std::vector<__half> h_winj = make_f16_vec(static_cast<size_t>(M_inj) * K, 0x33445566u, 0.25f);
  const std::vector<__half> h_wup = make_f16_vec(static_cast<size_t>(M_up) * M_dn, 0x44556677u, 0.25f);

  float *d_x32 = nullptr, *d_dn_ref = nullptr, *d_inj_ref = nullptr, *d_up_ref = nullptr;
  float *d_dn_got = nullptr, *d_inj_got = nullptr, *d_up_got = nullptr;
  __half *d_x16 = nullptr, *d_wdn = nullptr, *d_winj = nullptr, *d_wup = nullptr;
  auto cleanup = [&]() {
    pf_tpep_cublas_invalidate_x(dev);
    if (d_x32) cudaFree(d_x32);
    if (d_x16) cudaFree(d_x16);
    if (d_wdn) cudaFree(d_wdn);
    if (d_winj) cudaFree(d_winj);
    if (d_wup) cudaFree(d_wup);
    if (d_dn_ref) cudaFree(d_dn_ref);
    if (d_inj_ref) cudaFree(d_inj_ref);
    if (d_up_ref) cudaFree(d_up_ref);
    if (d_dn_got) cudaFree(d_dn_got);
    if (d_inj_got) cudaFree(d_inj_got);
    if (d_up_got) cudaFree(d_up_got);
  };
  VX_CK(cudaMalloc(&d_x32, h_x32.size() * sizeof(float)));
  // Match real `normed` buffer allocation size (FP32 capacity) so even a regression cache-miss cannot read OOB.
  VX_CK(cudaMalloc(&d_x16, h_x16.size() * sizeof(float)));
  VX_CK(cudaMemset(d_x16, 0, h_x16.size() * sizeof(float)));
  VX_CK(cudaMalloc(&d_wdn, h_wdn.size() * sizeof(__half)));
  VX_CK(cudaMalloc(&d_winj, h_winj.size() * sizeof(__half)));
  VX_CK(cudaMalloc(&d_wup, h_wup.size() * sizeof(__half)));
  VX_CK(cudaMalloc(&d_dn_ref, static_cast<size_t>(n_tok) * M_dn * sizeof(float)));
  VX_CK(cudaMalloc(&d_inj_ref, static_cast<size_t>(n_tok) * M_inj * sizeof(float)));
  VX_CK(cudaMalloc(&d_up_ref, static_cast<size_t>(n_tok) * M_up * sizeof(float)));
  VX_CK(cudaMalloc(&d_dn_got, static_cast<size_t>(n_tok) * M_dn * sizeof(float)));
  VX_CK(cudaMalloc(&d_inj_got, static_cast<size_t>(n_tok) * M_inj * sizeof(float)));
  VX_CK(cudaMalloc(&d_up_got, static_cast<size_t>(n_tok) * M_up * sizeof(float)));
  VX_CK(cudaMemcpy(d_x32, h_x32.data(), h_x32.size() * sizeof(float), cudaMemcpyHostToDevice));
  VX_CK(cudaMemcpy(d_x16, h_x16.data(), h_x16.size() * sizeof(__half), cudaMemcpyHostToDevice));
  VX_CK(cudaMemcpy(d_wdn, h_wdn.data(), h_wdn.size() * sizeof(__half), cudaMemcpyHostToDevice));
  VX_CK(cudaMemcpy(d_winj, h_winj.data(), h_winj.size() * sizeof(__half), cudaMemcpyHostToDevice));
  VX_CK(cudaMemcpy(d_wup, h_wup.data(), h_wup.size() * sizeof(__half), cudaMemcpyHostToDevice));

  auto run_seq = [&](const float* raw_x, bool bind_ext, float* y_dn, float* y_inj, float* y_up) -> bool {
    pf_tpep_cublas_invalidate_x(dev);
    if (bind_ext) {
      if (!pf_tpep_cublas_register_xhi_ext(dev, raw_x, d_x16, K, n_tok, K, nullptr)) return false;
      std::lock_guard<std::mutex> lk(D.op_mu);
      if (D.x_hi_ext != d_x16 || D.last_raw_x != raw_x) return false;
    }
    PfGemmArgs ad{};
    ad.M = M_dn; ad.K = K; ad.n_tok = n_tok; ad.raw_x = raw_x; ad.raw_ldx = K; ad.y = y_dn; ad.ldy = M_dn;
    ad.epi = EPI_SILU_DIV4;
    pf_tpep_cublas_prepare_x_and_gemm(D, ad, d_wdn, false, nullptr, 1.0f, false);

    PfGemmArgs ai{};
    ai.M = M_inj; ai.K = K; ai.n_tok = n_tok; ai.raw_x = raw_x; ai.raw_ldx = K; ai.y = y_inj; ai.ldy = M_inj;
    ai.epi = EPI_2SIGMOID_DIV4;
    pf_tpep_cublas_prepare_x_and_gemm(D, ai, d_winj, false, nullptr, 1.0f, false);

    PfGemmArgs au{};
    au.M = M_up; au.K = M_dn; au.n_tok = n_tok; au.raw_x = y_dn; au.raw_ldx = M_dn; au.y = y_up; au.ldy = M_up;
    au.epi = EPI_NONE;
    pf_tpep_cublas_prepare_x_and_gemm(D, au, d_wup, false, nullptr, 1.0f, false);
    return true;
  };
  if (!run_seq(d_x32, false, d_dn_ref, d_inj_ref, d_up_ref) ||
      !run_seq(reinterpret_cast<const float*>(d_x16), true, d_dn_got, d_inj_got, d_up_got)) {
    cleanup();
    return false;
  }
  VX_CK(cudaDeviceSynchronize());

  auto rel_l2 = [](const float* d_a, const float* d_b, size_t n) -> double {
    std::vector<float> a(n), b(n);
    VX_CK(cudaMemcpy(a.data(), d_a, n * sizeof(float), cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(b.data(), d_b, n * sizeof(float), cudaMemcpyDeviceToHost));
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const double diff = static_cast<double>(a[i]) - static_cast<double>(b[i]);
      num += diff * diff;
      den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return std::sqrt(num / std::max(den, 1e-30));
  };
  if (down_rel_out) *down_rel_out = rel_l2(d_dn_got, d_dn_ref, static_cast<size_t>(n_tok) * M_dn);
  if (inj_rel_out) *inj_rel_out = rel_l2(d_inj_got, d_inj_ref, static_cast<size_t>(n_tok) * M_inj);
  if (up_rel_out) *up_rel_out = rel_l2(d_up_got, d_up_ref, static_cast<size_t>(n_tok) * M_up);

  cleanup();
  return true;
}

void pf_hc_norm_f16_fused(int dev, const exec::WindowHeader* hdr, const float* hyper, const float* w,
                          Dims d, int n, float* normed, bool want_xhi, cudaStream_t s, bool normed_as_f16) {
  if (n <= 0) return;
  ProfScope ps_gl(27, "glue_hc_norm", s);
  pf_tpep_cublas_invalidate_x(dev);
  __half* x_hi = nullptr;
  bool skip_f32 = false;
  if (normed_as_f16 && want_xhi &&
      pf_tpep_cublas_register_xhi_ext(dev, normed, reinterpret_cast<__half*>(normed), d.HCH, n, d.HCH, s)) {
    x_hi = reinterpret_cast<__half*>(normed);
    skip_f32 = true;
  } else if (want_xhi) {
    x_hi = pf_tpep_cublas_acquire_xhi(dev, normed, d.HCH, n, d.HCH, s);
  }
  pf_hc_norm_f16_kernel<<<dim3(d.HC, n), 256, 0, s>>>(hdr, hyper, w, d, normed, x_hi, skip_f32);
  VX_CK(cudaGetLastError());
}

void pf_inject_hc_norm_f16_fused(int dev, const exec::WindowHeader* hdr, const float* y, const float* inj,
                                 const float* w, Dims d, int n, float* hyper, float* normed,
                                 bool want_xhi, cudaStream_t s, bool normed_as_f16) {
  if (n <= 0) return;
  ProfScope ps_gl(28, "glue_inj_norm", s);
  pf_tpep_cublas_invalidate_x(dev);
  __half* x_hi = nullptr;
  bool skip_f32 = false;
  if (normed_as_f16 && want_xhi &&
      pf_tpep_cublas_register_xhi_ext(dev, normed, reinterpret_cast<__half*>(normed), d.HCH, n, d.HCH, s)) {
    x_hi = reinterpret_cast<__half*>(normed);
    skip_f32 = true;
  } else if (want_xhi) {
    x_hi = pf_tpep_cublas_acquire_xhi(dev, normed, d.HCH, n, d.HCH, s);
  }
  pf_inject_hc_norm_f16_kernel<<<dim3(d.HC, n), 256, 0, s>>>(hdr, y, inj, w, d, hyper, normed, x_hi, skip_f32);
  VX_CK(cudaGetLastError());
}

void pf_silu_mul_f16_fused(int dev, const exec::WindowHeader* hdr, const float* g, const float* u,
                           int fs, int n, float* hs, bool want_xhi, cudaStream_t s, bool skip_f32) {
  if (n <= 0 || fs <= 0) return;
  ProfScope ps_gl(29, "glue_silu_mul", s);
  pf_tpep_cublas_invalidate_x(dev);
  __half* x_hi = want_xhi ? pf_tpep_cublas_acquire_xhi(dev, hs, fs, n, fs, s) : nullptr;
  const int fs4 = fs >> 2;
  const size_t tot4 = static_cast<size_t>(n) * static_cast<size_t>(fs4);
  const unsigned grid = static_cast<unsigned>(std::clamp<size_t>((tot4 + 255) / 256, 1, 65535));
  pf_silu_mul_f16_kernel<<<grid, 256, 0, s>>>(hdr, g, u, fs4, n, hs, x_hi, skip_f32 && (x_hi != nullptr));
  VX_CK(cudaGetLastError());
}

void pf_hc_mix_f16_fused(int dev, const exec::WindowHeader* hdr, const float* mw, const float* normed,
                         Dims d, int n, float* mixed, bool want_xhi, cudaStream_t s, bool io_f16) {
  if (n <= 0) return;
  ProfScope ps_gl(30, "glue_hc_mix", s);
  pf_tpep_cublas_invalidate_x(dev);
  __half* x_hi = want_xhi ? pf_tpep_cublas_acquire_xhi(dev, mixed, d.H, n, d.H, s) : nullptr;
  const int h4 = d.H >> 2;
  if (io_f16) {
    pf_hc_mix_f16_io_kernel<<<dim3((h4 + 255) / 256, n), 256, 0, s>>>(
        hdr, reinterpret_cast<const __half*>(mw), reinterpret_cast<const __half*>(normed), d, mixed, x_hi);
  } else {
    pf_hc_mix_f16_kernel<<<dim3((h4 + 255) / 256, n), 256, 0, s>>>(hdr, mw, normed, d, mixed, x_hi);
  }
  VX_CK(cudaGetLastError());
}

void pf_gdn_out_norm_f16_fused(int dev, const exec::WindowHeader* hdr, const float* o, const float* z,
                               const float* w, Dims d, int n, float* ob2, bool want_xhi, cudaStream_t s,
                               bool skip_f32) {
  if (n <= 0) return;
  ProfScope ps_gl(31, "glue_gdn_norm", s);
  pf_tpep_cublas_invalidate_x(dev);
  const int K = d.v_heads * d.vd;
  __half* x_hi = want_xhi ? pf_tpep_cublas_acquire_xhi(dev, ob2, K, n, K, s) : nullptr;
  if (d.vd == 128) {
    const int64_t total_heads = static_cast<int64_t>(n) * static_cast<int64_t>(d.v_heads);
    const unsigned grid = static_cast<unsigned>((total_heads + 7) / 8);
    pf_gdn_out_norm_f16_warp_kernel<<<grid, 256, 0, s>>>(hdr, o, z, w, d, n, ob2, x_hi, skip_f32 && (x_hi != nullptr));
  } else {
    pf_gdn_out_norm_f16_kernel<<<dim3(d.v_heads, n), 128, 0, s>>>(hdr, o, z, w, d, ob2, x_hi);
  }
  VX_CK(cudaGetLastError());
}

void pf_inject_v4_fused(const exec::WindowHeader* hdr, const float* y, const float* inj,
                        Dims d, int n, float* hyper, cudaStream_t s) {
  if (n <= 0) return;
  const int h4 = d.H >> 2;
  pf_inject_v4_kernel<<<dim3((h4 + 255) / 256, n), 256, 0, s>>>(hdr, y, inj, d, hyper);
  VX_CK(cudaGetLastError());
}

bool pf_ampere_q8_imma_try_dense(const kern::PfGemmArgs& a, cudaStream_t s, int cc) {
  return pf_ampere_dense_imma_try(T_Q8_0, a, s, cc);
}

bool pf_ampere_dense_imma_try(uint32_t type, const kern::PfGemmArgs& a, cudaStream_t s, int cc) {
#if defined(CX_ARCH_PACK_AMPERE)
  if (a.hilo != 0) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  if (pf_tpep_device_shared(dev) || !pf_tpep_cublas_is_tpep_active(dev)) return false;
  if (vx::arch::ampere_pf_imma_dense::try_launch_dense(type, a, s, cc, pf_tpep_cublas_api_ok())) {
    pf_tpep_cublas_sync_after_imma(dev, a.raw_x, a.y);
    return true;
  }
  return false;
#else
  (void)type; (void)a; (void)s; (void)cc;
  return false;
#endif
}

}  // namespace vx::gpu
