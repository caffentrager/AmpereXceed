// S7 multi-card as an engine track (engine hook v1): the pipeline-stage hand-off. Included once by src/gpu/tracks.cuh,
// after S3, inside the engine's translation unit. A pipeline stage is an engine whose Config::track_opts["s7"] holds
// "stage=K;stages=N" (src/multi/multi_engine.cpp sets it); for any other engine the track does nothing.
// Steps taken over (Decode and attached Tree graph windows):
//   Input  stage 0     : timestamp, then the engine's own input copy + embedding (returns false)
//          stage K > 0 : input copy (rows, groups) + wait for stage K-1's flag + its HC streams -> hyper
//   Head   stage < N-1 : send hyper (rows [0, n)) into stage K+1's inbox (P2P stores), system fence, flag
//   Output stage < N-1 : nothing (no head); last stage: timestamp, then the engine's output copy (returns false)
// S3's Input / Head / Output steps run first (window-begin kernel, grade-2 refills on its side stream, side-stream join):
// a stage's refills overlap the other stages' work (staggered prefetch across stages).
// Protocol (flat posted-store hand-off): every CTA stores its part with plain global stores,
// GPU-scope fence, CTA barrier, last CTA (atomic counter) does a system-scope fence and writes the flag = the window
// epoch. The receiver spins on an acquire.sys load of the flag and reads the inbox with .cv loads (L1 bypass). Two
// inbox slots by epoch parity. The flag holds the epoch, never reset: a stage waits for its own window's epoch.
// Tree attachment: S2 prepares private metadata in begin_window and aliases the main header/HC to E.d_hdr/E.hyper.
// A non-first stage consumes Input here, so S2 must not defer that metadata preparation to its Input callback.
// The link carries HC + epoch only: the attached S2 verifier keeps allow_pruning=false (no pruning-mask transport).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <fstream>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <vector>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

#include "multi/multi_engine.h"
#include "multi/peer_lifetime.h"
#include "multi/stage.h"

namespace vx::gpu {
namespace s7track {

constexpr int kFlagStride = 32;    // 128 B between uint32_t flags (separate L2 lines)
constexpr int kFlagStride64 = 16;  // 128 B between uint64_t flags (separate L2 lines)
constexpr int kTpPushSlots = 4;    // 4-slot ping-pong ring (3 full cross-GPU barriers before reuse)
constexpr int kMaxTpEpPeers = 64;
constexpr unsigned long long kWaitNs = 20ull * 1000 * 1000 * 1000;  // a stage gives up after 20 s without data
constexpr int kStamps = 8;  // per window: input, data seen, copied, send start / output, send end; [5] = receive timeout (sticky)

struct TpEpView {
  int rank = 0;
  int world = 1;
  int n_layers = 0;
  int rows_cap = 0;
  int H = 0;
  int vocab = 0;
  int ll8_rows_cap = 0;
  uint32_t host = 0;
  float* peer_data[kMaxTpEpPeers];          // legacy EP-only: [2][n_layers][rows_cap * H]
  uint32_t* peer_flag[kMaxTpEpPeers];       // legacy EP-only: [2][n_layers * kFlagStride]
  float* peer_push_data[kMaxTpEpPeers];     // Direct PUSH: [kTpPushSlots][world][rows_cap * H]
  uint64_t* peer_push_flag[kMaxTpEpPeers];  // Direct PUSH: [kTpPushSlots][world][kFlagStride64]
  uint2* peer_ll8[kMaxTpEpPeers];           // Zero-fence LL8: [kTpPushSlots][world][ll8_rows_cap * H]
  float* terminal_logits_s1 = nullptr;      // terminal rank S1 logits [rows_cap * vocab] (P2P)
  float* terminal_logits_s2 = nullptr;      // terminal rank S2 logits [rows_cap * vocab] (P2P)
  float* terminal_logits_mtp = nullptr;     // terminal rank S2 MTP compact logits [rows_cap * mtp_vocab] (P2P)
  float* terminal_logits_hbox = nullptr;    // host-mailbox logits [2][rows_cap * vocab] (host fallback)
  uint64_t* terminal_logits_flag = nullptr; // terminal rank flags [6][world][kFlagStride64] (2 epochs x {main argmax, logits, MTP top1})
  uint4* terminal_top1 = nullptr;           // terminal rank tiny [4][world][kTop1RowsCap] (16 KB P2P) for dist argmax & MTP top1
  float* tp_red_data = nullptr;             // shared host-L3 reduced output [kTpPushSlots][rows_cap * H]
  uint64_t* tp_red_flag = nullptr;          // shared host-L3 done flags [kTpPushSlots][kFlagStride64]
};
static constexpr int kTop1RowsCap = 128;

// Receiver side, in the receiving card's memory: where its inbox is - its own VRAM (P2P link, same card) or pinned host
// memory (host-mailbox link, boards without P2P). Read by the receive kernel at run time, so linking can switch it.
struct Inbox {
  const float* data[2];
  const uint32_t* flag[2];
  uint32_t* seen[2];   // VRAM words the receiving CTAs wait on when the flag is in host memory (relay, below)
  uint32_t host;       // 1 = data / flag are in the host mailbox
};
// Sender side, in the sending card's memory: the peer inbox (receiver's VRAM or the host mailbox) and the last-CTA counters.
struct Link {
  float* data[2];
  uint32_t* flag[2];
  uint32_t ctr[2];
};

__device__ __forceinline__ unsigned long long s7_gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
__device__ __forceinline__ void __nanosleep(unsigned int) { asm volatile("" ::: "memory"); }
#endif
__device__ __forceinline__ uint32_t s7_ld_acq_sys(const uint32_t* p) {
  uint32_t v;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.u32 %0, [%1];\n\tmembar.sys;" : "=r"(v) : "l"(p) : "memory");
#endif
  return v;
}
__device__ __forceinline__ void s7_st_vol(uint32_t* p, uint32_t v) { asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ uint32_t s7_ld_acq_gpu(const uint32_t* p) {
  uint32_t v;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.u32 %0, [%1];\n\tmembar.gl;" : "=r"(v) : "l"(p) : "memory");
#endif
  return v;
}
__device__ __forceinline__ void s7_st_rel_gpu(uint32_t* p, uint32_t v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
  asm volatile("membar.gl;\n\tst.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}
__device__ __forceinline__ float4 s7_ld_cv4(const float4* p) {
  float4 v;
  asm volatile("ld.global.cv.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float s7_ld_cv_f32(const float* p) {
  float v;
  asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void s7_st4(float4* p, float4 v) {
  asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ uint64_t s7_ld_acq_sys64(const uint64_t* p) {
  uint64_t v;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.u64 %0, [%1];\n\tmembar.sys;" : "=l"(v) : "l"(p) : "memory");
#endif
  return v;
}
__device__ __forceinline__ void s7_st_vol64(uint64_t* p, uint64_t v) {
  asm volatile("st.volatile.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ uint64_t s7_ld_acq_gpu64(const uint64_t* p) {
  uint64_t v;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.u64 %0, [%1];\n\tmembar.gl;" : "=l"(v) : "l"(p) : "memory");
#endif
  return v;
}
__device__ __forceinline__ void s7_st_rel_gpu64(uint64_t* p, uint64_t v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  asm volatile("st.release.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
#else
  asm volatile("membar.gl;\n\tst.volatile.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
#endif
}

__device__ __forceinline__ void s7_st_u2_vol(uint2* p, uint2 v) {
  asm volatile("st.volatile.global.v2.u32 [%0], {%1,%2};" ::"l"(p), "r"(v.x), "r"(v.y) : "memory");
}
__device__ __forceinline__ uint2 s7_ld_u2_vol(const uint2* p) {
  uint2 v;
  asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v;
}
// Release/acquire LL16 packet helpers (PTX ISA §8.2.4 / §8.4.2 / §8.9):
// Write the 3 FP32 payload words first, then publish sequence tag (.w) with system-scope release;
// receivers spin on .w with system-scope acquire before reading payload words.
__device__ __forceinline__ void s7_st_ll16_pkt(uint4* p, uint4 v) {
  uint32_t* u = reinterpret_cast<uint32_t*>(p);
  asm volatile("st.global.v2.u32 [%0], {%1,%2};" ::"l"(u), "r"(v.x), "r"(v.y) : "memory");
  asm volatile("st.global.u32 [%0], %1;" ::"l"(u + 2), "r"(v.z) : "memory");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(u + 3), "r"(v.w) : "memory");
#else
  asm volatile("membar.sys;\n\tst.volatile.global.u32 [%0], %1;" ::"l"(u + 3), "r"(v.w) : "memory");
#endif
}
__device__ __forceinline__ uint32_t s7_ld_ll16_seq_acq(const uint4* p) {
  const uint32_t* u = reinterpret_cast<const uint32_t*>(p);
  uint32_t seq;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(seq) : "l"(u + 3) : "memory");
#else
  asm volatile("ld.volatile.global.u32 %0, [%1];\n\tmembar.sys;" : "=r"(seq) : "l"(u + 3) : "memory");
#endif
  return seq;
}
__device__ __forceinline__ uint3 s7_ld_ll16_payload(const uint4* p) {
  const uint32_t* u = reinterpret_cast<const uint32_t*>(p);
  uint3 out;
  asm volatile("ld.global.cv.v2.u32 {%0,%1}, [%2];" : "=r"(out.x), "=r"(out.y) : "l"(u) : "memory");
  asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(out.z) : "l"(u + 2) : "memory");
  return out;
}
__device__ __forceinline__ float4 s7_round_h4(float4 v) {
  const __half2 lo = __floats2half2_rn(v.x, v.y);
  const __half2 hi = __floats2half2_rn(v.z, v.w);
  const float2 fl = __half22float2(lo);
  const float2 fh = __half22float2(hi);
  return make_float4(fl.x, fl.y, fh.x, fh.y);
}
__device__ __forceinline__ float4 s7_st_h4_ret(uint2* p, float4 v) {
  const __half2 lo = __floats2half2_rn(v.x, v.y);
  const __half2 hi = __floats2half2_rn(v.z, v.w);
  const uint2 u = make_uint2(*reinterpret_cast<const uint32_t*>(&lo),
                             *reinterpret_cast<const uint32_t*>(&hi));
  asm volatile("st.global.v2.u32 [%0], {%1,%2};" ::"l"(p), "r"(u.x), "r"(u.y) : "memory");
  const float2 fl = __half22float2(lo);
  const float2 fh = __half22float2(hi);
  return make_float4(fl.x, fl.y, fh.x, fh.y);
}
__device__ __forceinline__ void s7_st_h4(uint2* p, float4 v) {
  (void)s7_st_h4_ret(p, v);
}
__device__ __forceinline__ float4 s7_ld_cv_h4(const uint2* p) {
  uint2 u;
  asm volatile("ld.global.cv.v2.u32 {%0,%1}, [%2];" : "=r"(u.x), "=r"(u.y) : "l"(p));
  const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}
__device__ __forceinline__ void s7_st_h8(uint4* p, float4 a, float4 b) {
  const __half2 h0 = __floats2half2_rn(a.x, a.y);
  const __half2 h1 = __floats2half2_rn(a.z, a.w);
  const __half2 h2 = __floats2half2_rn(b.x, b.y);
  const __half2 h3 = __floats2half2_rn(b.z, b.w);
  const uint4 u = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                             *reinterpret_cast<const uint32_t*>(&h1),
                             *reinterpret_cast<const uint32_t*>(&h2),
                             *reinterpret_cast<const uint32_t*>(&h3));
  asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(u.x), "r"(u.y), "r"(u.z), "r"(u.w) : "memory");
}
__device__ __forceinline__ void s7_ld_cv_h8(const uint4* p, float4& a, float4& b) {
  uint4 u;
  asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(p));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
  a = make_float4(f0.x, f0.y, f1.x, f1.y);
  b = make_float4(f2.x, f2.y, f3.x, f3.y);
}
__device__ __forceinline__ uint64_t tp_push_seq(uint32_t epoch, int sync_id) {
  return (static_cast<uint64_t>(epoch) << 12) | static_cast<uint64_t>(sync_id + 1);
}
__device__ __forceinline__ uint64_t tp_red_pkt(uint32_t epoch, int sync_id, uint32_t n4, uint32_t fmode) {
  return (tp_push_seq(epoch, sync_id) << 23) | (static_cast<uint64_t>(fmode & 3u) << 21) | (static_cast<uint64_t>(n4) & 0x1FFFFFull);
}
// 1-CTA zero-atomic GPU -> Host L3 CPU reducer -> GPU barrier (only 1 write + 1 poll per GPU!)
__device__ __forceinline__ int tp_push_cpu_signal_and_wait(const TpEpView* tv, int slot, uint64_t pkt,
                                                           uint32_t* ctr, uint64_t* seen, unsigned long long* st) {
  const int rank = tv->rank, world = tv->world;
  __threadfence_system();
  __syncthreads();
  if (gridDim.x == 1) {
    __shared__ int s_to;
    if (threadIdx.x == 0) {
      s_to = 0;
      uint64_t* pf = tv->peer_push_flag[rank] + (static_cast<size_t>(slot) * world + rank) * kFlagStride64;
      s7_st_vol64(pf, pkt);
      const uint64_t* rf = tv->tp_red_flag + static_cast<size_t>(slot) * kFlagStride64;
      const unsigned long long t_end = s7_gtime() + kWaitNs;
      uint32_t spins = 0;
      while (s7_ld_acq_sys64(rf) != pkt) {
        __nanosleep(32);
        if ((++spins & 1023u) == 0 && s7_gtime() > t_end) {
          s_to = 1;
          break;
        }
      }
    }
    __syncthreads();
    if (s_to) {
      if (threadIdx.x == 0) st[5] = 1ull;
      return 1;
    }
    return 0;
  }
  __shared__ int s_last, s_to;
  if (threadIdx.x == 0) {
    s_last = (atomicAdd(&ctr[slot], 1u) == gridDim.x - 1) ? 1 : 0;
    s_to = 0;
  }
  __syncthreads();
  if (s_last && threadIdx.x == 0) {
    ctr[slot] = 0u;
    uint64_t* pf = tv->peer_push_flag[rank] + (static_cast<size_t>(slot) * world + rank) * kFlagStride64;
    s7_st_vol64(pf, pkt);
  }
  if (blockIdx.x == 0) {
    if (threadIdx.x == 0) {
      const uint64_t* rf = tv->tp_red_flag + static_cast<size_t>(slot) * kFlagStride64;
      const unsigned long long t_end = s7_gtime() + kWaitNs;
      uint32_t spins = 0;
      while (s7_ld_acq_sys64(rf) != pkt) {
        __nanosleep(32);
        if ((++spins & 1023u) == 0 && s7_gtime() > t_end) {
          s_to = 1;
          break;
        }
      }
      if (!s_to) s7_st_rel_gpu64(seen + slot * kFlagStride64, pkt);
    }
    __syncthreads();
  } else {
    if (threadIdx.x == 0) {
      const unsigned long long t_end = s7_gtime() + kWaitNs;
      uint32_t spins = 0;
      while (s7_ld_acq_gpu64(seen + slot * kFlagStride64) != pkt) {
        __nanosleep(32);
        if ((++spins & 1023u) == 0 && s7_gtime() > t_end) {
          s_to = 1;
          break;
        }
      }
    }
    __syncthreads();
  }
  if (s_to) {
    if (blockIdx.x == 0 && threadIdx.x == 0) st[5] = 1ull;
    return 1;
  }
  return 0;
}
__device__ __forceinline__ uint32_t tp_ll8_seq(uint32_t epoch, int sync_id) {
  return ((epoch & 0x3fffffu) << 10) | static_cast<uint32_t>((sync_id + 1) & 0x3ff);
}

// System-scope drain -> parallel peer flag signal -> parallel local VRAM flag wait.
// Returns 0 on success, 1 on timeout (sets st[5] = 1).
__device__ __forceinline__ int tp_push_signal_and_wait(const TpEpView* tv, int slot, uint64_t seq, uint32_t* ctr,
                                                       uint64_t* seen, unsigned long long* st) {
  const int rank = tv->rank, world = tv->world;
  const bool host = tv->host != 0;
  __threadfence_system();
  __syncthreads();
  if (gridDim.x == 1) {
    if (host) {
      if (threadIdx.x == 0) {
        uint64_t* pf = tv->peer_push_flag[rank] + (static_cast<size_t>(slot) * world + rank) * kFlagStride64;
        s7_st_vol64(pf, seq);
      }
    } else if (static_cast<int>(threadIdx.x) < world && static_cast<int>(threadIdx.x) != rank) {
      uint64_t* pf = tv->peer_push_flag[threadIdx.x] + (static_cast<size_t>(slot) * world + rank) * kFlagStride64;
      s7_st_vol64(pf, seq);
    }
    __shared__ int s_to;
    if (threadIdx.x == 0) s_to = 0;
    __syncthreads();
    if (static_cast<int>(threadIdx.x) < world && static_cast<int>(threadIdx.x) != rank) {
      const uint64_t* mf = tv->peer_push_flag[rank] + (static_cast<size_t>(slot) * world + threadIdx.x) * kFlagStride64;
      const unsigned long long t_end = s7_gtime() + kWaitNs;
      uint32_t spins = 0;
      while (s7_ld_acq_sys64(mf) != seq) {
        if (host) __nanosleep(32);
        else if ((spins & 127u) == 127u) __nanosleep(32);
        if ((++spins & 1023u) == 0 && s7_gtime() > t_end) {
          atomicExch(&s_to, 1);
          break;
        }
      }
    }
    __syncthreads();
    if (s_to) {
      if (threadIdx.x == 0) st[5] = 1ull;
      return 1;
    }
    return 0;
  }
  __shared__ int s_last, s_to;
  if (threadIdx.x == 0) {
    s_last = (atomicAdd(&ctr[slot], 1u) == gridDim.x - 1) ? 1 : 0;
    s_to = 0;
  }
  __syncthreads();
  if (s_last) {
    if (threadIdx.x == 0) ctr[slot] = 0u;
    if (host) {
      if (threadIdx.x == 0) {
        uint64_t* pf = tv->peer_push_flag[rank] + (static_cast<size_t>(slot) * world + rank) * kFlagStride64;
        s7_st_vol64(pf, seq);
      }
    } else if (static_cast<int>(threadIdx.x) < world && static_cast<int>(threadIdx.x) != rank) {
      uint64_t* pf = tv->peer_push_flag[threadIdx.x] + (static_cast<size_t>(slot) * world + rank) * kFlagStride64;
      s7_st_vol64(pf, seq);
    }
  }
  if (blockIdx.x == 0) {
    if (static_cast<int>(threadIdx.x) < world && static_cast<int>(threadIdx.x) != rank) {
      const uint64_t* mf = tv->peer_push_flag[rank] + (static_cast<size_t>(slot) * world + threadIdx.x) * kFlagStride64;
      const unsigned long long t_end = s7_gtime() + kWaitNs;
      uint32_t spins = 0;
      while (s7_ld_acq_sys64(mf) != seq) {
        if (host) __nanosleep(32);
        else if ((spins & 127u) == 127u) __nanosleep(32);
        if ((++spins & 1023u) == 0 && s7_gtime() > t_end) {
          atomicExch(&s_to, 1);
          break;
        }
      }
    }
    __syncthreads();
    if (!s_to && threadIdx.x == 0) s7_st_rel_gpu64(seen + slot * kFlagStride64, seq);
  } else {
    if (threadIdx.x == 0) {
      const unsigned long long t_end = s7_gtime() + kWaitNs;
      uint32_t spins = 0;
      while (s7_ld_acq_gpu64(seen + slot * kFlagStride64) != seq) {
        __nanosleep(32);
        if ((++spins & 1023u) == 0 && s7_gtime() > t_end) {
          s_to = 1;
          break;
        }
      }
    }
    __syncthreads();
  }
  if (s_to) {
    if (blockIdx.x == 0 && threadIdx.x == 0) st[5] = 1ull;
    return 1;
  }
  return 0;
}

// 1) HC down + inject all-reduce + fused EPI_SILU_DIV4 / EPI_2SIGMOID_DIV4
__global__ void __launch_bounds__(256) tp_push_allreduce_hc_down_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, float* t320, int hc_rank, float* inj,
    int has_inject, Dims d, uint32_t* ctr, uint64_t* seen, unsigned long long* st) {
  const int n = hdr->n_rows;
  const int rank = tv->rank, world = tv->world;
  const int slot = sync_id & (kTpPushSlots - 1);
  const uint64_t seq = tp_push_seq(hdr->epoch, sync_id);
  const size_t stride4 = static_cast<size_t>(tv->rows_cap) * static_cast<size_t>(tv->H) / 4;
  const int r4 = hc_rank / 4;
  const int i4 = d.HC / 4;
  const int row4 = r4 + (has_inject ? i4 : 0);
  const size_t n4 = static_cast<size_t>(n) * static_cast<size_t>(row4);
  float4* t320_4 = reinterpret_cast<float4*>(t320);
  float4* inj_4 = reinterpret_cast<float4*>(inj);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / static_cast<size_t>(row4));
    const int c4 = static_cast<int>(idx % static_cast<size_t>(row4));
    const float4 v = (c4 < r4) ? t320_4[static_cast<size_t>(r) * r4 + c4]
                               : inj_4[static_cast<size_t>(r) * i4 + (c4 - r4)];
    if (tv->host != 0u) {
      float4* dst = reinterpret_cast<float4*>(tv->peer_push_data[rank]) + (static_cast<size_t>(slot) * world + rank) * stride4;
      s7_st4(dst + idx, v);  // hc_down is tiny (~8 KB) & row_len=324 -> always exact FP32
    } else {
      for (int p = 0; p < world; ++p) {
        if (p == rank) continue;
        float4* dst = reinterpret_cast<float4*>(tv->peer_push_data[p]) + (static_cast<size_t>(slot) * world + rank) * stride4;
        s7_st4(dst + idx, v);
      }
    }
  }
  const bool use_cpu = (tv->host & 4u) != 0u && tv->tp_red_data != nullptr;
  if (use_cpu) {
    const uint64_t pkt = tp_red_pkt(hdr->epoch, sync_id, static_cast<uint32_t>(n4), 0u);
    if (tp_push_cpu_signal_and_wait(tv, slot, pkt, ctr, seen, st)) return;
  } else {
    if (tp_push_signal_and_wait(tv, slot, seq, ctr, seen, st)) return;
  }
  const float4* my_base = reinterpret_cast<const float4*>(tv->peer_push_data[rank]) + static_cast<size_t>(slot) * world * stride4;
  const float4* red_base = use_cpu ? (reinterpret_cast<const float4*>(tv->tp_red_data) + static_cast<size_t>(slot) * stride4) : nullptr;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / static_cast<size_t>(row4));
    const int c4 = static_cast<int>(idx % static_cast<size_t>(row4));
    float4 acc;
    if (use_cpu) {
      acc = s7_ld_cv4(red_base + idx);
    } else {
      const float4 self_v = (c4 < r4) ? t320_4[static_cast<size_t>(r) * r4 + c4]
                                      : inj_4[static_cast<size_t>(r) * i4 + (c4 - r4)];
      acc = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int p = 0; p < world; ++p) {
        const float4 v = (p == rank) ? self_v : s7_ld_cv4(my_base + static_cast<size_t>(p) * stride4 + idx);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
      }
    }
    if (c4 < r4) {
      acc.x = kern::silu_f(acc.x / 4.f);
      acc.y = kern::silu_f(acc.y / 4.f);
      acc.z = kern::silu_f(acc.z / 4.f);
      acc.w = kern::silu_f(acc.w / 4.f);
      t320_4[static_cast<size_t>(r) * r4 + c4] = acc;
    } else {
      acc.x = 2.f * kern::sigmoid_f(acc.x / 4.f);
      acc.y = 2.f * kern::sigmoid_f(acc.y / 4.f);
      acc.z = 2.f * kern::sigmoid_f(acc.z / 4.f);
      acc.w = 2.f * kern::sigmoid_f(acc.w / 4.f);
      inj_4[static_cast<size_t>(r) * i4 + (c4 - r4)] = acc;
    }
  }
}

// 2) HC mix partial (sum over local s_local streams) + all-reduce + divide by HC -> mixed
__global__ void __launch_bounds__(256) tp_push_allreduce_hc_mix_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, const float* mw, const float* normed,
    int s_local, Dims d, uint32_t* ctr, uint64_t* seen, unsigned long long* st, float* mixed) {
  const int n = hdr->n_rows;
  const int rank = tv->rank, world = tv->world;
  const int slot = sync_id & (kTpPushSlots - 1);
  const uint64_t seq = tp_push_seq(hdr->epoch, sync_id);
  const size_t stride4 = static_cast<size_t>(tv->rows_cap) * static_cast<size_t>(tv->H) / 4;
  const int h4 = d.H / 4;
  const size_t n4 = static_cast<size_t>(n) * static_cast<size_t>(h4);
  float4* my_base = reinterpret_cast<float4*>(tv->peer_push_data[rank]) + static_cast<size_t>(slot) * world * stride4;
  float4* my_self = my_base + static_cast<size_t>(rank) * stride4;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / static_cast<size_t>(h4));
    const int c4 = static_cast<int>(idx % static_cast<size_t>(h4));
    float4 part = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int ls = 0; ls < s_local; ++ls) {
      const size_t k4 = (static_cast<size_t>(r) * s_local + ls) * h4 + c4;
      const float4 mv = reinterpret_cast<const float4*>(mw)[k4];
      const float4 nv = reinterpret_cast<const float4*>(normed)[k4];
      part.x = fmaf(kern::sigmoid_f(mv.x), nv.x, part.x);
      part.y = fmaf(kern::sigmoid_f(mv.y), nv.y, part.y);
      part.z = fmaf(kern::sigmoid_f(mv.z), nv.z, part.z);
      part.w = fmaf(kern::sigmoid_f(mv.w), nv.w, part.w);
    }
    if (tv->host != 0u) {
      if (tv->host & 2u) s7_st_h4(reinterpret_cast<uint2*>(my_self) + idx, part);
      else s7_st4(my_self + idx, part);
    } else {
      my_self[idx] = part;
      for (int p = 0; p < world; ++p) {
        if (p == rank) continue;
        float4* dst = reinterpret_cast<float4*>(tv->peer_push_data[p]) + (static_cast<size_t>(slot) * world + rank) * stride4;
        s7_st4(dst + idx, part);
      }
    }
  }
  const bool h_f16 = (tv->host & 2u) != 0u;
  const bool h_f16_out_f32 = (tv->host & 8u) != 0u;
  const bool use_cpu = (tv->host & 4u) != 0u && tv->tp_red_data != nullptr;
  if (use_cpu) {
    const uint32_t fmode = h_f16 ? (h_f16_out_f32 ? 2u : 1u) : 0u;
    const uint64_t pkt = tp_red_pkt(hdr->epoch, sync_id, static_cast<uint32_t>(n4), fmode);
    if (tp_push_cpu_signal_and_wait(tv, slot, pkt, ctr, seen, st)) return;
  } else {
    if (tp_push_signal_and_wait(tv, slot, seq, ctr, seen, st)) return;
  }
  const float inv_hc = 1.f / static_cast<float>(d.HC);
  float4* out4 = reinterpret_cast<float4*>(mixed);
  const float4* red_base = use_cpu ? (reinterpret_cast<const float4*>(tv->tp_red_data) + static_cast<size_t>(slot) * stride4) : nullptr;
  const bool red_out_f16 = h_f16 && !h_f16_out_f32;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    float4 acc;
    if (use_cpu) {
      acc = red_out_f16 ? s7_ld_cv_h4(reinterpret_cast<const uint2*>(red_base) + idx) : s7_ld_cv4(red_base + idx);
    } else {
      acc = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int p = 0; p < world; ++p) {
        const float4 v = h_f16 ? s7_ld_cv_h4(reinterpret_cast<const uint2*>(my_base + static_cast<size_t>(p) * stride4) + idx)
                               : ((p == rank) ? my_self[idx] : s7_ld_cv4(my_base + static_cast<size_t>(p) * stride4 + idx));
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
      }
    }
    acc.x *= inv_hc; acc.y *= inv_hc; acc.z *= inv_hc; acc.w *= inv_hc;
    out4[idx] = acc;
  }
}

// 3) GDN / QSA output all-reduce + fused HC residual inject into hyper
__global__ void __launch_bounds__(256) tp_push_allreduce_inject_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, const float* ybuf, const float* inj,
    Dims d, uint32_t* ctr, uint64_t* seen, unsigned long long* st, float* hyper) {
  const int n = hdr->n_rows;
  const int rank = tv->rank, world = tv->world;
  const int slot = sync_id & (kTpPushSlots - 1);
  const uint64_t seq = tp_push_seq(hdr->epoch, sync_id);
  const size_t stride4 = static_cast<size_t>(tv->rows_cap) * static_cast<size_t>(tv->H) / 4;
  const int h4 = d.H / 4;
  const size_t n4 = static_cast<size_t>(n) * static_cast<size_t>(h4);
  const float4* y4 = reinterpret_cast<const float4*>(ybuf);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float4 v = y4[idx];
    if (tv->host != 0u) {
      float4* dst = reinterpret_cast<float4*>(tv->peer_push_data[rank]) + (static_cast<size_t>(slot) * world + rank) * stride4;
      if (tv->host & 2u) s7_st_h4(reinterpret_cast<uint2*>(dst) + idx, v);
      else s7_st4(dst + idx, v);
    } else {
      for (int p = 0; p < world; ++p) {
        if (p == rank) continue;
        float4* dst = reinterpret_cast<float4*>(tv->peer_push_data[p]) + (static_cast<size_t>(slot) * world + rank) * stride4;
        s7_st4(dst + idx, v);
      }
    }
  }
  const bool h_f16 = (tv->host & 2u) != 0u;
  const bool use_cpu = (tv->host & 4u) != 0u && tv->tp_red_data != nullptr;
  if (use_cpu) {
    const uint64_t pkt = tp_red_pkt(hdr->epoch, sync_id, static_cast<uint32_t>(n4), h_f16 ? 1u : 0u);
    if (tp_push_cpu_signal_and_wait(tv, slot, pkt, ctr, seen, st)) return;
  } else {
    if (tp_push_signal_and_wait(tv, slot, seq, ctr, seen, st)) return;
  }
  const float4* my_base = reinterpret_cast<const float4*>(tv->peer_push_data[rank]) + static_cast<size_t>(slot) * world * stride4;
  const float4* red_base = use_cpu ? (reinterpret_cast<const float4*>(tv->tp_red_data) + static_cast<size_t>(slot) * stride4) : nullptr;
  float4* hyp4 = reinterpret_cast<float4*>(hyper);
  const size_t hch4 = static_cast<size_t>(d.HCH) / 4;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / static_cast<size_t>(h4));
    const int c4 = static_cast<int>(idx % static_cast<size_t>(h4));
    float4 acc;
    if (use_cpu) {
      acc = h_f16 ? s7_ld_cv_h4(reinterpret_cast<const uint2*>(red_base) + idx) : s7_ld_cv4(red_base + idx);
    } else {
      const float4 self_v = h_f16 ? s7_round_h4(y4[idx]) : y4[idx];
      acc = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int p = 0; p < world; ++p) {
        const float4 v = (p == rank) ? self_v
                         : (h_f16 ? s7_ld_cv_h4(reinterpret_cast<const uint2*>(my_base + static_cast<size_t>(p) * stride4) + idx)
                                  : s7_ld_cv4(my_base + static_cast<size_t>(p) * stride4 + idx));
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
      }
    }
    for (int s = 0; s < d.HC; ++s) {
      const float g = inj[r * d.HC + s];
      float4* hp = hyp4 + static_cast<size_t>(r) * hch4 + static_cast<size_t>(s) * h4 + c4;
      float4 hv = *hp;
      hv.x = fmaf(acc.x, g, hv.x);
      hv.y = fmaf(acc.y, g, hv.y);
      hv.z = fmaf(acc.z, g, hv.z);
      hv.w = fmaf(acc.w, g, hv.w);
      *hp = hv;
    }
  }
}

// 4) MoE routed partial + optional sharded shared-expert partial all-reduce + fused HC residual inject
__global__ void __launch_bounds__(256) tp_push_allreduce_moe_inject_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, const uint64_t* cell_ptr, const float* dbuf,
    const float* wts, const float* sg, const float* shared, int sh_sharded, const float* inj, Dims d,
    uint32_t* ctr, uint64_t* seen, unsigned long long* st, float* hyper) {
  const int n = hdr->n_rows;
  const int rank = tv->rank, world = tv->world;
  const int slot = sync_id & (kTpPushSlots - 1);
  const uint64_t seq = tp_push_seq(hdr->epoch, sync_id);
  const size_t stride4 = static_cast<size_t>(tv->rows_cap) * static_cast<size_t>(tv->H) / 4;
  const int h4 = d.H / 4;
  const size_t n4 = static_cast<size_t>(n) * static_cast<size_t>(h4);
  float4* my_base = reinterpret_cast<float4*>(tv->peer_push_data[rank]) + static_cast<size_t>(slot) * world * stride4;
  float4* my_self = my_base + static_cast<size_t>(rank) * stride4;
  const float4* dbuf4 = reinterpret_cast<const float4*>(dbuf);
  const float4* sh4 = reinterpret_cast<const float4*>(shared);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / static_cast<size_t>(h4));
    const int c4 = static_cast<int>(idx % static_cast<size_t>(h4));
    float4 part = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < d.n_used; ++k) {
      const int c = r * d.n_used + k;
      if (cell_ptr[c] != 0ull) {
        const float w = wts[c];
        const float4 dv = dbuf4[static_cast<size_t>(c) * h4 + c4];
        part.x = fmaf(w, dv.x, part.x);
        part.y = fmaf(w, dv.y, part.y);
        part.z = fmaf(w, dv.z, part.z);
        part.w = fmaf(w, dv.w, part.w);
      }
    }
    if (sh_sharded) {
      const float g = sg[r];
      const float4 sv = sh4[idx];
      part.x = fmaf(g, sv.x, part.x);
      part.y = fmaf(g, sv.y, part.y);
      part.z = fmaf(g, sv.z, part.z);
      part.w = fmaf(g, sv.w, part.w);
    }
    if (tv->host != 0u) {
      if (tv->host & 2u) s7_st_h4(reinterpret_cast<uint2*>(my_self) + idx, part);
      else s7_st4(my_self + idx, part);
    } else {
      my_self[idx] = part;
      for (int p = 0; p < world; ++p) {
        if (p == rank) continue;
        float4* dst = reinterpret_cast<float4*>(tv->peer_push_data[p]) + (static_cast<size_t>(slot) * world + rank) * stride4;
        s7_st4(dst + idx, part);
      }
    }
  }
  const bool h_f16 = (tv->host & 2u) != 0u;
  const bool use_cpu = (tv->host & 4u) != 0u && tv->tp_red_data != nullptr;
  if (use_cpu) {
    const uint64_t pkt = tp_red_pkt(hdr->epoch, sync_id, static_cast<uint32_t>(n4), h_f16 ? 1u : 0u);
    if (tp_push_cpu_signal_and_wait(tv, slot, pkt, ctr, seen, st)) return;
  } else {
    if (tp_push_signal_and_wait(tv, slot, seq, ctr, seen, st)) return;
  }
  const float4* red_base = use_cpu ? (reinterpret_cast<const float4*>(tv->tp_red_data) + static_cast<size_t>(slot) * stride4) : nullptr;
  float4* hyp4 = reinterpret_cast<float4*>(hyper);
  const size_t hch4 = static_cast<size_t>(d.HCH) / 4;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / static_cast<size_t>(h4));
    const int c4 = static_cast<int>(idx % static_cast<size_t>(h4));
    float4 acc;
    if (use_cpu) {
      acc = h_f16 ? s7_ld_cv_h4(reinterpret_cast<const uint2*>(red_base) + idx) : s7_ld_cv4(red_base + idx);
    } else {
      acc = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int p = 0; p < world; ++p) {
        const float4 v = h_f16 ? s7_ld_cv_h4(reinterpret_cast<const uint2*>(my_base + static_cast<size_t>(p) * stride4) + idx)
                               : ((p == rank) ? my_self[idx] : s7_ld_cv4(my_base + static_cast<size_t>(p) * stride4 + idx));
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
      }
    }
    if (!sh_sharded) {
      const float g = sg[r];
      const float4 sv = sh4[idx];
      acc.x = fmaf(g, sv.x, acc.x);
      acc.y = fmaf(g, sv.y, acc.y);
      acc.z = fmaf(g, sv.z, acc.z);
      acc.w = fmaf(g, sv.w, acc.w);
    }
    for (int s = 0; s < d.HC; ++s) {
      const float g = inj[r * d.HC + s];
      float4* hp = hyp4 + static_cast<size_t>(r) * hch4 + static_cast<size_t>(s) * h4 + c4;
      float4 hv = *hp;
      hv.x = fmaf(acc.x, g, hv.x);
      hv.y = fmaf(acc.y, g, hv.y);
      hv.z = fmaf(acc.z, g, hv.z);
      hv.w = fmaf(acc.w, g, hv.w);
      *hp = hv;
    }
  }
}


// 4a) Pure PCIe 1-CTA Zero-Atomic AllReduce + 80-SM Local VRAM Combine / Inject / SS4 Split!
//     Separates PCIe traffic (<<<1, 256>>>, continuous pipelined 128-bit bursts, zero inter-CTA atomics,
//     zero per-row __syncthreads()) from HBM-heavy MoE combine & HC inject/SS4 (all 80 SMs at ~900 GB/s).
__global__ void __launch_bounds__(256) tp_pcie_ar_1cta_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id,
    const float* ybuf_in, float* ybuf_out,
    uint32_t* ctr, uint64_t* seen, unsigned long long* st) {
  const int n = hdr->n_rows;
  if (n <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int rank = tv->rank, world = tv->world;
  const int slot = sync_id & (kTpPushSlots - 1);
  const size_t h4 = static_cast<size_t>(tv->H) >> 2;
  const size_t stride4 = static_cast<size_t>(tv->rows_cap) * h4;
  const size_t n4 = static_cast<size_t>(n) * h4;
  const bool h_f16 = (tv->host & 2u) != 0u;
  const bool h_f16_out_f32 = (tv->host & 8u) != 0u;
  const bool use_cpu = (tv->host & 4u) != 0u && tv->tp_red_data != nullptr;

  const float4* y4 = reinterpret_cast<const float4*>(ybuf_in);
  float4* my_dst = reinterpret_cast<float4*>(tv->peer_push_data[rank]) +
                   (static_cast<size_t>(slot) * world + rank) * stride4;
  if (h_f16 && ((n4 & 1u) == 0u)) {
    const size_t n8 = n4 >> 1;
    uint4* dst8 = reinterpret_cast<uint4*>(my_dst);
    for (size_t i = static_cast<size_t>(tid); i < n8; i += 256) {
      s7_st_h8(dst8 + i, y4[2 * i], y4[2 * i + 1]);
    }
  } else if (h_f16) {
    uint2* dst4 = reinterpret_cast<uint2*>(my_dst);
    for (size_t i = static_cast<size_t>(tid); i < n4; i += 256) {
      s7_st_h4(dst4 + i, y4[i]);
    }
  } else {
    for (size_t i = static_cast<size_t>(tid); i < n4; i += 256) {
      s7_st4(my_dst + i, y4[i]);
    }
  }

  if (use_cpu) {
    const uint32_t fmode = h_f16 ? (h_f16_out_f32 ? 2u : 1u) : 0u;
    const uint64_t pkt = tp_red_pkt(hdr->epoch, sync_id, static_cast<uint32_t>(n4), fmode);
    if (tp_push_cpu_signal_and_wait(tv, slot, pkt, ctr, seen, st)) return;
  } else {
    const uint64_t seq = tp_push_seq(hdr->epoch, sync_id);
    if (tp_push_signal_and_wait(tv, slot, seq, ctr, seen, st)) return;
  }

  float4* out4 = reinterpret_cast<float4*>(ybuf_out);
  if (use_cpu) {
    const float4* red_base = reinterpret_cast<const float4*>(tv->tp_red_data) + static_cast<size_t>(slot) * stride4;
    const bool out_f16 = h_f16 && !h_f16_out_f32;
    if (out_f16 && ((n4 & 1u) == 0u)) {
      const size_t n8 = n4 >> 1;
      const uint4* red8 = reinterpret_cast<const uint4*>(red_base);
      for (size_t i = static_cast<size_t>(tid); i < n8; i += 256) {
        float4 a, b;
        s7_ld_cv_h8(red8 + i, a, b);
        out4[2 * i] = a;
        out4[2 * i + 1] = b;
      }
    } else if (out_f16) {
      const uint2* red4 = reinterpret_cast<const uint2*>(red_base);
      for (size_t i = static_cast<size_t>(tid); i < n4; i += 256) {
        out4[i] = s7_ld_cv_h4(red4 + i);
      }
    } else {
      for (size_t i = static_cast<size_t>(tid); i < n4; i += 256) {
        out4[i] = s7_ld_cv4(red_base + i);
      }
    }
  } else {
    const float4* my_base = reinterpret_cast<const float4*>(tv->peer_push_data[rank]) +
                            static_cast<size_t>(slot) * world * stride4;
    if (h_f16 && ((n4 & 1u) == 0u)) {
      const size_t n8 = n4 >> 1;
      for (size_t i = static_cast<size_t>(tid); i < n8; i += 256) {
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 self_a = s7_round_h4(y4[2 * i]);
        const float4 self_b = s7_round_h4(y4[2 * i + 1]);
        for (int p = 0; p < world; ++p) {
          float4 pa, pb;
          if (p == rank) { pa = self_a; pb = self_b; }
          else s7_ld_cv_h8(reinterpret_cast<const uint4*>(my_base + static_cast<size_t>(p) * stride4) + i, pa, pb);
          a.x += pa.x; a.y += pa.y; a.z += pa.z; a.w += pa.w;
          b.x += pb.x; b.y += pb.y; b.z += pb.z; b.w += pb.w;
        }
        out4[2 * i] = a;
        out4[2 * i + 1] = b;
      }
    } else if (h_f16) {
      for (size_t i = static_cast<size_t>(tid); i < n4; i += 256) {
        const float4 self_v = s7_round_h4(y4[i]);
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int p = 0; p < world; ++p) {
          const float4 v = (p == rank) ? self_v : s7_ld_cv_h4(reinterpret_cast<const uint2*>(my_base + static_cast<size_t>(p) * stride4) + i);
          acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        out4[i] = acc;
      }
    } else {
      for (size_t i = static_cast<size_t>(tid); i < n4; i += 256) {
        const float4 self_v = y4[i];
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int p = 0; p < world; ++p) {
          const float4 v = (p == rank) ? self_v : s7_ld_cv4(my_base + static_cast<size_t>(p) * stride4 + i);
          acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        out4[i] = acc;
      }
    }
  }
}

__global__ void __launch_bounds__(64) tp_local_moe_combine_kernel(
    const exec::WindowHeader* hdr, const uint64_t* __restrict__ cell_ptr, const float* __restrict__ dbuf,
    const float* __restrict__ wts, const float* __restrict__ sg, const float* __restrict__ shared,
    int sh_sharded, int n_used, int H, float* __restrict__ ybuf_out) {
  const int r = static_cast<int>(blockIdx.y);
  const int n = hdr->n_rows;
  const int h4 = H >> 2;
  const int c4 = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
  if (r >= n || c4 >= h4) return;
  const float4* dbuf4 = reinterpret_cast<const float4*>(dbuf);
  float4 part = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int k = 0; k < n_used; ++k) {
    const int c = r * n_used + k;
    if (cell_ptr[c] != 0ull) {
      const float w = wts[c];
      const float4 dv = dbuf4[static_cast<size_t>(c) * h4 + c4];
      part.x = fmaf(w, dv.x, part.x);
      part.y = fmaf(w, dv.y, part.y);
      part.z = fmaf(w, dv.z, part.z);
      part.w = fmaf(w, dv.w, part.w);
    }
  }
  if (sh_sharded) {
    const float g = sg[r];
    const float4 sv = reinterpret_cast<const float4*>(shared)[static_cast<size_t>(r) * h4 + c4];
    part.x = fmaf(g, sv.x, part.x);
    part.y = fmaf(g, sv.y, part.y);
    part.z = fmaf(g, sv.z, part.z);
    part.w = fmaf(g, sv.w, part.w);
  }
  reinterpret_cast<float4*>(ybuf_out)[static_cast<size_t>(r) * h4 + c4] = part;
}

__global__ void __launch_bounds__(64) tp_local_inject_kernel(
    const exec::WindowHeader* hdr, const float* __restrict__ ybuf, const float* __restrict__ inj,
    Dims d, float* __restrict__ hyper) {
  const int r = static_cast<int>(blockIdx.y);
  const int n = hdr->n_rows;
  const int h4 = d.H >> 2;
  const int c4 = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
  if (r >= n || c4 >= h4) return;
  const float4 acc = reinterpret_cast<const float4*>(ybuf)[static_cast<size_t>(r) * h4 + c4];
  float4* hyp4 = reinterpret_cast<float4*>(hyper);
  const size_t hch4 = static_cast<size_t>(d.HCH) >> 2;
  for (int s = 0; s < d.HC; ++s) {
    const float g = inj[r * d.HC + s];
    float4* hp = hyp4 + static_cast<size_t>(r) * hch4 + static_cast<size_t>(s) * h4 + c4;
    float4 hv = *hp;
    hv.x = fmaf(acc.x, g, hv.x);
    hv.y = fmaf(acc.y, g, hv.y);
    hv.z = fmaf(acc.z, g, hv.z);
    hv.w = fmaf(acc.w, g, hv.w);
    *hp = hv;
  }
}

template <int H_DIM = 2560>
__global__ void __launch_bounds__(256) tp_local_inject_ss4_kernel(
    const exec::WindowHeader* hdr, const float* __restrict__ ybuf, const float* __restrict__ inj,
    float* __restrict__ hyper, const float* __restrict__ next_nw, float* __restrict__ hyp4s, int ss_slot) {
  constexpr int C_BLKS = H_DIM / 256;
  const int bid = static_cast<int>(blockIdx.x);
  const int r = bid / C_BLKS, c_blk = bid % C_BLKS;
  if (r >= hdr->n_rows) return;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int i = c_blk * 256 + tid;
  const float acc = ybuf[static_cast<size_t>(r) * H_DIM + i];
  __shared__ float ws[4][8];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const float g = inj[r * 4 + s];
    const size_t off = (static_cast<size_t>(r) * 4 + s) * H_DIM + i;
    float* hp = hyper + off;
    const float hv = fmaf(acc, g, *hp);
    *hp = hv;
    hyp4s[off] = hv * __ldg(next_nw + static_cast<size_t>(s) * H_DIM + i);
    float ss = hv * hv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) ws[s][warp] = ss;
  }
  __syncthreads();
  if (tid < 32) {
    const int s = tid >> 3, w = tid & 7;
    float tot = ws[s][w];
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (w == 0) vx::kern::dense::p15::g_q8s_ss4[ss_slot][(r * 4 + s) * C_BLKS + c_blk] = tot;
  }
}

// Wave 2A: Pure-PCIe Multi-SM Zero-Bounce AllReduce (eliminates 1-SM MSHR starvation & tp_ar_vram bounce!)
//   1) tp_pcie_push_ybuf_kernel / tp_pcie_moe_combine_push_kernel: dim3(bpr, R), 64 threads -> coalesced 256B/512B PCIe D2H bursts across all SMs
//   2) tp_pcie_sync_1warp_kernel: <<<1, 32>>> -> zero-atomic fence + flag signal + HostL3Reducer poll
//   3) tp_pcie_pull_inject[_ss4]_kernel: 10*R CTAs -> parallel PCIe H2D reads directly from tp_red_data into SMEM + fused inject + SS4!
__global__ void __launch_bounds__(64) tp_pcie_push_ybuf_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, const float* __restrict__ ybuf) {
  const int r = static_cast<int>(blockIdx.y);
  const int n = hdr->n_rows;
  const int h4 = tv->H >> 2;
  const int c4 = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
  if (r >= n || c4 >= h4) return;
  const int rank = tv->rank, world = tv->world;
  const int slot = sync_id & (kTpPushSlots - 1);
  const size_t stride4 = static_cast<size_t>(tv->rows_cap) * static_cast<size_t>(h4);
  const size_t idx4 = static_cast<size_t>(r) * static_cast<size_t>(h4) + static_cast<size_t>(c4);
  const float4 v = reinterpret_cast<const float4*>(ybuf)[idx4];
  float4* my_dst = reinterpret_cast<float4*>(tv->peer_push_data[rank]) +
                   (static_cast<size_t>(slot) * world + rank) * stride4;
  if ((tv->host & 2u) != 0u) s7_st_h4(reinterpret_cast<uint2*>(my_dst) + idx4, v);
  else s7_st4(my_dst + idx4, v);
}

__global__ void __launch_bounds__(64) tp_pcie_moe_combine_push_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id,
    const uint64_t* __restrict__ cell_ptr, const float* __restrict__ dbuf,
    const float* __restrict__ wts, const float* __restrict__ sg,
    const float* __restrict__ shared, int sh_sharded, int n_used) {
  const int r = static_cast<int>(blockIdx.y);
  const int n = hdr->n_rows;
  const int h4 = tv->H >> 2;
  const int c4 = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
  if (r >= n || c4 >= h4) return;
  const float4* dbuf4 = reinterpret_cast<const float4*>(dbuf);
  float4 part = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int k = 0; k < n_used; ++k) {
    const int c = r * n_used + k;
    if (cell_ptr[c] != 0ull) {
      const float w = wts[c];
      const float4 dv = dbuf4[static_cast<size_t>(c) * h4 + c4];
      part.x = fmaf(w, dv.x, part.x);
      part.y = fmaf(w, dv.y, part.y);
      part.z = fmaf(w, dv.z, part.z);
      part.w = fmaf(w, dv.w, part.w);
    }
  }
  if (sh_sharded) {
    const float g = sg[r];
    const float4 sv = reinterpret_cast<const float4*>(shared)[static_cast<size_t>(r) * h4 + c4];
    part.x = fmaf(g, sv.x, part.x);
    part.y = fmaf(g, sv.y, part.y);
    part.z = fmaf(g, sv.z, part.z);
    part.w = fmaf(g, sv.w, part.w);
  }
  const int rank = tv->rank, world = tv->world;
  const int slot = sync_id & (kTpPushSlots - 1);
  const size_t stride4 = static_cast<size_t>(tv->rows_cap) * static_cast<size_t>(h4);
  const size_t idx4 = static_cast<size_t>(r) * static_cast<size_t>(h4) + static_cast<size_t>(c4);
  float4* my_dst = reinterpret_cast<float4*>(tv->peer_push_data[rank]) +
                   (static_cast<size_t>(slot) * world + rank) * stride4;
  if ((tv->host & 2u) != 0u) s7_st_h4(reinterpret_cast<uint2*>(my_dst) + idx4, part);
  else s7_st4(my_dst + idx4, part);
}

__global__ void __launch_bounds__(32) tp_pcie_sync_1warp_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, unsigned long long* st) {
  const int n = hdr->n_rows;
  if (n <= 0 || threadIdx.x != 0) return;
  const int rank = tv->rank, world = tv->world;
  const int slot = sync_id & (kTpPushSlots - 1);
  const size_t n4 = static_cast<size_t>(n) * (static_cast<size_t>(tv->H) >> 2);
  const bool h_f16 = (tv->host & 2u) != 0u;
  const bool h_f16_out_f32 = (tv->host & 8u) != 0u;
  const uint32_t fmode = h_f16 ? (h_f16_out_f32 ? 2u : 1u) : 0u;
  const uint64_t pkt = tp_red_pkt(hdr->epoch, sync_id, static_cast<uint32_t>(n4), fmode);
  __threadfence_system();
  uint64_t* pf = tv->peer_push_flag[rank] + (static_cast<size_t>(slot) * world + rank) * kFlagStride64;
  s7_st_vol64(pf, pkt);
  const uint64_t* rf = tv->tp_red_flag + static_cast<size_t>(slot) * kFlagStride64;
  const unsigned long long t_end = s7_gtime() + kWaitNs;
  uint32_t spins = 0;
  while (s7_ld_acq_sys64(rf) != pkt) {
    __nanosleep(32);
    if ((++spins & 1023u) == 0 && s7_gtime() > t_end) {
      st[5] = 1ull;
      return;
    }
  }
}

__global__ void __launch_bounds__(64) tp_pcie_pull_inject_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id,
    const float* __restrict__ inj, Dims d, float* __restrict__ hyper) {
  const int r = static_cast<int>(blockIdx.y);
  const int n = hdr->n_rows;
  const int h4 = d.H >> 2;
  const int c4 = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
  if (r >= n || c4 >= h4) return;
  const int slot = sync_id & (kTpPushSlots - 1);
  const size_t stride4 = static_cast<size_t>(tv->rows_cap) * static_cast<size_t>(h4);
  const size_t idx4 = static_cast<size_t>(r) * static_cast<size_t>(h4) + static_cast<size_t>(c4);
  const float4* red_base = reinterpret_cast<const float4*>(tv->tp_red_data) + static_cast<size_t>(slot) * stride4;
  const bool out_f16 = ((tv->host & 2u) != 0u) && ((tv->host & 8u) == 0u);
  const float4 acc = out_f16 ? s7_ld_cv_h4(reinterpret_cast<const uint2*>(red_base) + idx4)
                             : s7_ld_cv4(red_base + idx4);
  float4* hyp4 = reinterpret_cast<float4*>(hyper);
  const size_t hch4 = static_cast<size_t>(d.HCH) >> 2;
  for (int s = 0; s < d.HC; ++s) {
    const float g = inj[r * d.HC + s];
    float4* hp = hyp4 + static_cast<size_t>(r) * hch4 + static_cast<size_t>(s) * h4 + c4;
    float4 hv = *hp;
    hv.x = fmaf(acc.x, g, hv.x);
    hv.y = fmaf(acc.y, g, hv.y);
    hv.z = fmaf(acc.z, g, hv.z);
    hv.w = fmaf(acc.w, g, hv.w);
    *hp = hv;
  }
}

template <int H_DIM = 2560>
__global__ void __launch_bounds__(256) tp_pcie_pull_inject_ss4_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id,
    const float* __restrict__ inj, float* __restrict__ hyper,
    const float* __restrict__ next_nw, float* __restrict__ hyp4s, int ss_slot) {
  constexpr int C_BLKS = H_DIM / 256;
  constexpr size_t H4 = static_cast<size_t>(H_DIM >> 2);
  const int bid = static_cast<int>(blockIdx.x);
  const int r = bid / C_BLKS, c_blk = bid % C_BLKS;
  if (r >= hdr->n_rows) return;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  __shared__ __align__(16) float s_acc[256];
  if (tid < 64) {
    const int slot = sync_id & (kTpPushSlots - 1);
    const size_t stride4 = static_cast<size_t>(tv->rows_cap) * H4;
    const float4* red_base = reinterpret_cast<const float4*>(tv->tp_red_data) + static_cast<size_t>(slot) * stride4;
    const size_t idx4 = static_cast<size_t>(r) * H4 + static_cast<size_t>(c_blk) * 64ull + static_cast<size_t>(tid);
    const bool out_f16 = ((tv->host & 2u) != 0u) && ((tv->host & 8u) == 0u);
    const float4 v = out_f16 ? s7_ld_cv_h4(reinterpret_cast<const uint2*>(red_base) + idx4)
                             : s7_ld_cv4(red_base + idx4);
    reinterpret_cast<float4*>(s_acc)[tid] = v;
  }
  __syncthreads();
  const int i = c_blk * 256 + tid;
  const float acc = s_acc[tid];
  __shared__ float ws[4][8];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const float g = inj[r * 4 + s];
    const size_t off = (static_cast<size_t>(r) * 4 + s) * H_DIM + i;
    float* hp = hyper + off;
    const float hv = fmaf(acc, g, *hp);
    *hp = hv;
    hyp4s[off] = hv * __ldg(next_nw + static_cast<size_t>(s) * H_DIM + i);
    float ss = hv * hv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) ws[s][warp] = ss;
  }
  __syncthreads();
  if (tid < 32) {
    const int s = tid >> 3, w = tid & 7;
    float tot = ws[s][w];
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (w == 0) vx::kern::dense::p15::g_q8s_ss4[ss_slot][(r * 4 + s) * C_BLKS + c_blk] = tot;
  }
}

// 4b) PCIe 1-CTA Zero-Atomic Shared-Host Push + Optional Host-L3 AVX2/F16C Reduce + 128-bit FP16 Wire + Fused SS4!
//     <<<1, 256>>>: ZERO inter-CTA atomics, single __threadfence_system(), 100% 128-bit coalesced PCIe bursts,
//     10 KB shared-memory row staging -> 1x PCIe read when Host-L3 reducer active (3x less PCIe read traffic)!
__global__ void __launch_bounds__(256) tp_push_allreduce_inject_ss4_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, const float* __restrict__ ybuf,
    const float* __restrict__ inj, uint32_t* ctr, uint64_t* seen, unsigned long long* st,
    float* __restrict__ hyper, const float* __restrict__ next_nw, float* __restrict__ hyp4s, int ss_slot) {
  const int n = hdr->n_rows;
  if (n <= 0) return;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int rank = tv->rank, world = tv->world;
  const int slot = sync_id & (kTpPushSlots - 1);
  const size_t stride4 = static_cast<size_t>(tv->rows_cap) * static_cast<size_t>(tv->H) / 4;
  const size_t n4 = static_cast<size_t>(n) * 640;
  const bool h_f16 = (tv->host & 2u) != 0u;
  const bool use_cpu = (tv->host & 4u) != 0u && tv->tp_red_data != nullptr;

  const float4* y4 = reinterpret_cast<const float4*>(ybuf);
  float4* my_dst = reinterpret_cast<float4*>(tv->peer_push_data[rank]) + (static_cast<size_t>(slot) * world + rank) * stride4;
  if (h_f16) {
    const size_t n8 = n4 >> 1;
    uint4* dst8 = reinterpret_cast<uint4*>(my_dst);
    for (size_t i = static_cast<size_t>(tid); i < n8; i += 256) {
      s7_st_h8(dst8 + i, y4[2 * i], y4[2 * i + 1]);
    }
  } else {
    for (size_t i = static_cast<size_t>(tid); i < n4; i += 256) {
      s7_st4(my_dst + i, y4[i]);
    }
  }

  if (use_cpu) {
    const uint64_t pkt = tp_red_pkt(hdr->epoch, sync_id, static_cast<uint32_t>(n4), h_f16 ? 1u : 0u);
    if (tp_push_cpu_signal_and_wait(tv, slot, pkt, ctr, seen, st)) return;
  } else {
    const uint64_t seq = tp_push_seq(hdr->epoch, sync_id);
    if (tp_push_signal_and_wait(tv, slot, seq, ctr, seen, st)) return;
  }

  __shared__ float s_row[2560];
  __shared__ float ws[4][8];
  const float4* my_base = reinterpret_cast<const float4*>(tv->peer_push_data[rank]) + static_cast<size_t>(slot) * world * stride4;
  const float4* red_base = use_cpu ? (reinterpret_cast<const float4*>(tv->tp_red_data) + static_cast<size_t>(slot) * stride4) : nullptr;
  float4* s_row4 = reinterpret_cast<float4*>(s_row);

  for (int r = 0; r < n; ++r) {
    const size_t row_off4 = static_cast<size_t>(r) * 640;
    if (use_cpu) {
      if (h_f16) {
        const uint4* red8 = reinterpret_cast<const uint4*>(red_base) + (row_off4 >> 1);
        for (int c8 = tid; c8 < 320; c8 += 256) {
          float4 a, b;
          s7_ld_cv_h8(red8 + c8, a, b);
          s_row4[2 * c8] = a;
          s_row4[2 * c8 + 1] = b;
        }
      } else {
        for (int c4 = tid; c4 < 640; c4 += 256) {
          s_row4[c4] = s7_ld_cv4(red_base + row_off4 + c4);
        }
      }
    } else if (h_f16) {
      for (int c8 = tid; c8 < 320; c8 += 256) {
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int p = 0; p < world; ++p) {
          float4 pa, pb;
          if (p == rank) {
            pa = s7_round_h4(y4[row_off4 + 2 * c8]);
            pb = s7_round_h4(y4[row_off4 + 2 * c8 + 1]);
          } else {
            s7_ld_cv_h8(reinterpret_cast<const uint4*>(my_base + static_cast<size_t>(p) * stride4) + (row_off4 >> 1) + c8, pa, pb);
          }
          a.x += pa.x; a.y += pa.y; a.z += pa.z; a.w += pa.w;
          b.x += pb.x; b.y += pb.y; b.z += pb.z; b.w += pb.w;
        }
        s_row4[2 * c8] = a;
        s_row4[2 * c8 + 1] = b;
      }
    } else {
      for (int c4 = tid; c4 < 640; c4 += 256) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int p = 0; p < world; ++p) {
          const float4 v = (p == rank) ? y4[row_off4 + c4] : s7_ld_cv4(my_base + static_cast<size_t>(p) * stride4 + row_off4 + c4);
          acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        s_row4[c4] = acc;
      }
    }
    __syncthreads();
    const float g0 = inj[r * 4 + 0], g1 = inj[r * 4 + 1], g2 = inj[r * 4 + 2], g3 = inj[r * 4 + 3];
    const float g_arr[4] = {g0, g1, g2, g3};
    for (int c_blk = 0; c_blk < 10; ++c_blk) {
      const int i = c_blk * 256 + tid;
      const float acc = s_row[i];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const size_t off = (static_cast<size_t>(r) * 4 + s) * 2560 + i;
        float* hp = hyper + off;
        const float hv = fmaf(acc, g_arr[s], *hp);
        *hp = hv;
        hyp4s[off] = hv * __ldg(next_nw + static_cast<size_t>(s) * 2560 + i);
        float ss = hv * hv;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) ws[s][warp] = ss;
      }
      __syncthreads();
      if (tid < 32) {
        const int s = tid >> 3, w = tid & 7;
        float tot = ws[s][w];
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (w == 0) vx::kern::dense::p15::g_q8s_ss4[ss_slot][(r * 4 + s) * 10 + c_blk] = tot;
      }
      __syncthreads();
    }
  }
}

__global__ void __launch_bounds__(256) tp_push_allreduce_moe_inject_ss4_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, const uint64_t* __restrict__ cell_ptr,
    const float* __restrict__ dbuf, const float* __restrict__ wts, const float* __restrict__ sg,
    const float* __restrict__ shared, int sh_sharded, const float* __restrict__ inj, int n_used,
    uint32_t* ctr, uint64_t* seen, unsigned long long* st,
    float* __restrict__ hyper, const float* __restrict__ next_nw, float* __restrict__ hyp4s, int ss_slot) {
  const int n = hdr->n_rows;
  if (n <= 0) return;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int rank = tv->rank, world = tv->world;
  const int slot = sync_id & (kTpPushSlots - 1);
  const size_t stride4 = static_cast<size_t>(tv->rows_cap) * static_cast<size_t>(tv->H) / 4;
  const size_t n4 = static_cast<size_t>(n) * 640;
  const bool h_f16 = (tv->host & 2u) != 0u;
  const bool use_cpu = (tv->host & 4u) != 0u && tv->tp_red_data != nullptr;

  const float4* dbuf4 = reinterpret_cast<const float4*>(dbuf);
  const float4* sh4 = reinterpret_cast<const float4*>(shared);
  float4* my_dst = reinterpret_cast<float4*>(tv->peer_push_data[rank]) + (static_cast<size_t>(slot) * world + rank) * stride4;

  auto calc_part4 = [&](int r, int c4) -> float4 {
    float4 part = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < n_used; ++k) {
      const int c = r * n_used + k;
      if (cell_ptr[c] != 0ull) {
        const float w = wts[c];
        const float4 dv = dbuf4[static_cast<size_t>(c) * 640 + c4];
        part.x = fmaf(w, dv.x, part.x);
        part.y = fmaf(w, dv.y, part.y);
        part.z = fmaf(w, dv.z, part.z);
        part.w = fmaf(w, dv.w, part.w);
      }
    }
    if (sh_sharded) {
      const float g = sg[r];
      const float4 sv = sh4[static_cast<size_t>(r) * 640 + c4];
      part.x = fmaf(g, sv.x, part.x);
      part.y = fmaf(g, sv.y, part.y);
      part.z = fmaf(g, sv.z, part.z);
      part.w = fmaf(g, sv.w, part.w);
    }
    return part;
  };

  if (h_f16) {
    uint4* dst8 = reinterpret_cast<uint4*>(my_dst);
    for (int r = 0; r < n; ++r) {
      const size_t ro8 = static_cast<size_t>(r) * 320;
      for (int c8 = tid; c8 < 320; c8 += 256) {
        const float4 a = calc_part4(r, 2 * c8);
        const float4 b = calc_part4(r, 2 * c8 + 1);
        s7_st_h8(dst8 + ro8 + c8, a, b);
      }
    }
  } else {
    for (int r = 0; r < n; ++r) {
      const size_t ro4 = static_cast<size_t>(r) * 640;
      for (int c4 = tid; c4 < 640; c4 += 256) {
        s7_st4(my_dst + ro4 + c4, calc_part4(r, c4));
      }
    }
  }

  if (use_cpu) {
    const uint64_t pkt = tp_red_pkt(hdr->epoch, sync_id, static_cast<uint32_t>(n4), h_f16 ? 1u : 0u);
    if (tp_push_cpu_signal_and_wait(tv, slot, pkt, ctr, seen, st)) return;
  } else {
    const uint64_t seq = tp_push_seq(hdr->epoch, sync_id);
    if (tp_push_signal_and_wait(tv, slot, seq, ctr, seen, st)) return;
  }

  __shared__ float s_row[2560];
  __shared__ float ws[4][8];
  const float4* my_base = reinterpret_cast<const float4*>(tv->peer_push_data[rank]) + static_cast<size_t>(slot) * world * stride4;
  const float4* red_base = use_cpu ? (reinterpret_cast<const float4*>(tv->tp_red_data) + static_cast<size_t>(slot) * stride4) : nullptr;
  float4* s_row4 = reinterpret_cast<float4*>(s_row);

  for (int r = 0; r < n; ++r) {
    const size_t row_off4 = static_cast<size_t>(r) * 640;
    if (use_cpu) {
      if (h_f16) {
        const uint4* red8 = reinterpret_cast<const uint4*>(red_base) + (row_off4 >> 1);
        for (int c8 = tid; c8 < 320; c8 += 256) {
          float4 a, b;
          s7_ld_cv_h8(red8 + c8, a, b);
          s_row4[2 * c8] = a;
          s_row4[2 * c8 + 1] = b;
        }
      } else {
        for (int c4 = tid; c4 < 640; c4 += 256) {
          s_row4[c4] = s7_ld_cv4(red_base + row_off4 + c4);
        }
      }
    } else if (h_f16) {
      for (int c8 = tid; c8 < 320; c8 += 256) {
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int p = 0; p < world; ++p) {
          float4 pa, pb;
          s7_ld_cv_h8(reinterpret_cast<const uint4*>(my_base + static_cast<size_t>(p) * stride4) + (row_off4 >> 1) + c8, pa, pb);
          a.x += pa.x; a.y += pa.y; a.z += pa.z; a.w += pa.w;
          b.x += pb.x; b.y += pb.y; b.z += pb.z; b.w += pb.w;
        }
        s_row4[2 * c8] = a;
        s_row4[2 * c8 + 1] = b;
      }
    } else {
      for (int c4 = tid; c4 < 640; c4 += 256) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int p = 0; p < world; ++p) {
          const float4 v = s7_ld_cv4(my_base + static_cast<size_t>(p) * stride4 + row_off4 + c4);
          acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        s_row4[c4] = acc;
      }
    }
    __syncthreads();
    const float g0 = inj[r * 4 + 0], g1 = inj[r * 4 + 1], g2 = inj[r * 4 + 2], g3 = inj[r * 4 + 3];
    const float g_arr[4] = {g0, g1, g2, g3};
    const float sg_r = sh_sharded ? 0.f : sg[r];
    for (int c_blk = 0; c_blk < 10; ++c_blk) {
      const int i = c_blk * 256 + tid;
      float acc = s_row[i];
      if (!sh_sharded) acc = fmaf(sg_r, shared[static_cast<size_t>(r) * 2560 + i], acc);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const size_t off = (static_cast<size_t>(r) * 4 + s) * 2560 + i;
        float* hp = hyper + off;
        const float hv = fmaf(acc, g_arr[s], *hp);
        *hp = hv;
        hyp4s[off] = hv * __ldg(next_nw + static_cast<size_t>(s) * 2560 + i);
        float ss = hv * hv;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) ws[s][warp] = ss;
      }
      __syncthreads();
      if (tid < 32) {
        const int s = tid >> 3, w = tid & 7;
        float tot = ws[s][w];
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (w == 0) vx::kern::dense::p15::g_q8s_ss4[ss_slot][(r * 4 + s) * 10 + c_blk] = tot;
      }
      __syncthreads();
    }
  }
}

// ---- Zero-fence multi-CTA LL8 NVLink Direct-PUSH All-Reduce (100% bit-exact FP32, 8B atomic {val, seq}) ----
// Eliminates __threadfence_system(), separate flag RTT, atomicAdd, and cross-CTA barrier (4.06 us vs 10.56 us on 4x V100).

__global__ void __launch_bounds__(256) tp_ll8_allreduce_hc_down_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, float* t320, int hc_rank, float* inj,
    int has_inject, Dims d, unsigned long long* st) {
  const int n = hdr->n_rows;
  const int row_len = hc_rank + (has_inject ? d.HC : 0);
  const size_t total = static_cast<size_t>(n) * static_cast<size_t>(row_len);
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / static_cast<size_t>(row_len));
  const int c = static_cast<int>(idx % static_cast<size_t>(row_len));
  const float val = (c < hc_rank) ? t320[static_cast<size_t>(r) * hc_rank + c]
                                  : inj[static_cast<size_t>(r) * d.HC + (c - hc_rank)];
  const int rank = tv->rank, world = tv->world;
  const int slot = sync_id & (kTpPushSlots - 1);
  const uint32_t seq = tp_ll8_seq(hdr->epoch, sync_id);
  const size_t stride = static_cast<size_t>(tv->ll8_rows_cap) * static_cast<size_t>(tv->H);
  const uint2 pkt = make_uint2(__float_as_uint(val), seq);
  if (tv->host != 0u) {
    s7_st_u2_vol(tv->peer_ll8[rank] + (static_cast<size_t>(slot) * world + rank) * stride + idx, pkt);
  } else {
    for (int p = 0; p < world; ++p) {
      if (p == rank) continue;
      s7_st_u2_vol(tv->peer_ll8[p] + (static_cast<size_t>(slot) * world + rank) * stride + idx, pkt);
    }
  }
  uint2* my_base = tv->peer_ll8[rank] + static_cast<size_t>(slot) * world * stride;
  const bool host = tv->host != 0;
  float acc = 0.f;
  unsigned long long t_end = 0ull;
  for (int p = 0; p < world; ++p) {
    if (p == rank) {
      acc += val;
    } else {
      const uint2* mp = my_base + static_cast<size_t>(p) * stride + idx;
      uint2 rv;
      uint32_t spins = 0;
      while ((rv = s7_ld_u2_vol(mp)).y != seq) {
        if (host) __nanosleep(32);
        if ((++spins & 16383u) == 0u) {
          if (!t_end) t_end = s7_gtime() + kWaitNs;
          else if (s7_gtime() > t_end) { st[5] = 1ull; return; }
        }
      }
      acc += __uint_as_float(rv.x);
    }
  }
  if (c < hc_rank) {
    t320[static_cast<size_t>(r) * hc_rank + c] = kern::silu_f(acc * 0.25f);
  } else {
    inj[static_cast<size_t>(r) * d.HC + (c - hc_rank)] = 2.f * kern::sigmoid_f(acc * 0.25f);
  }
}

__global__ void __launch_bounds__(256) tp_ll8_allreduce_hc_mix_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, const float* mw, const float* normed,
    int s_local, Dims d, unsigned long long* st, float* mixed) {
  const int n = hdr->n_rows;
  const int H = d.H;
  const size_t total = static_cast<size_t>(n) * static_cast<size_t>(H);
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / static_cast<size_t>(H));
  const int i = static_cast<int>(idx % static_cast<size_t>(H));
  float part = 0.f;
  for (int ls = 0; ls < s_local; ++ls) {
    const size_t k = (static_cast<size_t>(r) * s_local + ls) * H + i;
    part += (1.f / (1.f + expf(-mw[k]))) * normed[k];
  }
  const int rank = tv->rank, world = tv->world;
  const int slot = sync_id & (kTpPushSlots - 1);
  const uint32_t seq = tp_ll8_seq(hdr->epoch, sync_id);
  const size_t stride = static_cast<size_t>(tv->ll8_rows_cap) * static_cast<size_t>(H);
  const uint2 pkt = make_uint2(__float_as_uint(part), seq);
  if (tv->host != 0u) {
    s7_st_u2_vol(tv->peer_ll8[rank] + (static_cast<size_t>(slot) * world + rank) * stride + idx, pkt);
  } else {
    for (int p = 0; p < world; ++p) {
      if (p == rank) continue;
      s7_st_u2_vol(tv->peer_ll8[p] + (static_cast<size_t>(slot) * world + rank) * stride + idx, pkt);
    }
  }
  uint2* my_base = tv->peer_ll8[rank] + static_cast<size_t>(slot) * world * stride;
  const bool host = tv->host != 0;
  float acc = 0.f;
  unsigned long long t_end = 0ull;
  for (int p = 0; p < world; ++p) {
    if (p == rank) {
      acc += part;
    } else {
      const uint2* mp = my_base + static_cast<size_t>(p) * stride + idx;
      uint2 rv;
      uint32_t spins = 0;
      while ((rv = s7_ld_u2_vol(mp)).y != seq) {
        if (host) __nanosleep(32);
        if ((++spins & 16383u) == 0u) {
          if (!t_end) t_end = s7_gtime() + kWaitNs;
          else if (s7_gtime() > t_end) { st[5] = 1ull; return; }
        }
      }
      acc += __uint_as_float(rv.x);
    }
  }
  mixed[idx] = acc / static_cast<float>(d.HC);
}

__global__ void __launch_bounds__(256) tp_ll8_allreduce_inject_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, const float* ybuf, const float* inj,
    Dims d, unsigned long long* st, float* hyper) {
  const int n = hdr->n_rows;
  const int H = d.H;
  const size_t total = static_cast<size_t>(n) * static_cast<size_t>(H);
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / static_cast<size_t>(H));
  const int i = static_cast<int>(idx % static_cast<size_t>(H));
  const float val = ybuf[idx];
  const int rank = tv->rank, world = tv->world;
  const int slot = sync_id & (kTpPushSlots - 1);
  const uint32_t seq = tp_ll8_seq(hdr->epoch, sync_id);
  const size_t stride = static_cast<size_t>(tv->ll8_rows_cap) * static_cast<size_t>(H);
  const uint2 pkt = make_uint2(__float_as_uint(val), seq);
  if (tv->host != 0u) {
    s7_st_u2_vol(tv->peer_ll8[rank] + (static_cast<size_t>(slot) * world + rank) * stride + idx, pkt);
  } else {
    for (int p = 0; p < world; ++p) {
      if (p == rank) continue;
      s7_st_u2_vol(tv->peer_ll8[p] + (static_cast<size_t>(slot) * world + rank) * stride + idx, pkt);
    }
  }
  uint2* my_base = tv->peer_ll8[rank] + static_cast<size_t>(slot) * world * stride;
  const bool host = tv->host != 0;
  float acc = 0.f;
  unsigned long long t_end = 0ull;
  for (int p = 0; p < world; ++p) {
    if (p == rank) {
      acc += val;
    } else {
      const uint2* mp = my_base + static_cast<size_t>(p) * stride + idx;
      uint2 rv;
      uint32_t spins = 0;
      while ((rv = s7_ld_u2_vol(mp)).y != seq) {
        if (host) __nanosleep(32);
        if ((++spins & 16383u) == 0u) {
          if (!t_end) t_end = s7_gtime() + kWaitNs;
          else if (s7_gtime() > t_end) { st[5] = 1ull; return; }
        }
      }
      acc += __uint_as_float(rv.x);
    }
  }
  for (int s = 0; s < d.HC; ++s) {
    float* hp = hyper + (static_cast<size_t>(r) * d.HC + s) * H + i;
    *hp = fmaf(acc, inj[r * d.HC + s], *hp);
  }
}

__global__ void __launch_bounds__(256) tp_ll8_allreduce_moe_inject_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, const uint64_t* cell_ptr,
    const float* dbuf, const float* wts, const float* sg, const float* shared, int sh_sharded,
    const float* inj, Dims d, unsigned long long* st, float* hyper) {
  const int n = hdr->n_rows;
  const int H = d.H;
  const size_t total = static_cast<size_t>(n) * static_cast<size_t>(H);
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / static_cast<size_t>(H));
  const int i = static_cast<int>(idx % static_cast<size_t>(H));
  float part = 0.f;
  for (int k = 0; k < d.n_used; ++k) {
    const int c = r * d.n_used + k;
    if (cell_ptr[c] != 0ull) part = fmaf(wts[c], dbuf[static_cast<int64_t>(c) * H + i], part);
  }
  if (sh_sharded) part = fmaf(sg[r], shared[idx], part);
  const int rank = tv->rank, world = tv->world;
  const int slot = sync_id & (kTpPushSlots - 1);
  const uint32_t seq = tp_ll8_seq(hdr->epoch, sync_id);
  const size_t stride = static_cast<size_t>(tv->ll8_rows_cap) * static_cast<size_t>(H);
  const uint2 pkt = make_uint2(__float_as_uint(part), seq);
  if (tv->host != 0u) {
    s7_st_u2_vol(tv->peer_ll8[rank] + (static_cast<size_t>(slot) * world + rank) * stride + idx, pkt);
  } else {
    for (int p = 0; p < world; ++p) {
      if (p == rank) continue;
      s7_st_u2_vol(tv->peer_ll8[p] + (static_cast<size_t>(slot) * world + rank) * stride + idx, pkt);
    }
  }
  uint2* my_base = tv->peer_ll8[rank] + static_cast<size_t>(slot) * world * stride;
  const bool host = tv->host != 0;
  float acc = 0.f;
  unsigned long long t_end = 0ull;
  for (int p = 0; p < world; ++p) {
    if (p == rank) {
      acc += part;
    } else {
      const uint2* mp = my_base + static_cast<size_t>(p) * stride + idx;
      uint2 rv;
      uint32_t spins = 0;
      while ((rv = s7_ld_u2_vol(mp)).y != seq) {
        if (host) __nanosleep(32);
        if ((++spins & 16383u) == 0u) {
          if (!t_end) t_end = s7_gtime() + kWaitNs;
          else if (s7_gtime() > t_end) { st[5] = 1ull; return; }
        }
      }
      acc += __uint_as_float(rv.x);
    }
  }
  if (!sh_sharded) acc = fmaf(sg[r], shared[idx], acc);
  for (int s = 0; s < d.HC; ++s) {
    float* hp = hyper + (static_cast<size_t>(r) * d.HC + s) * H + i;
    *hp = fmaf(acc, inj[r * d.HC + s], *hp);
  }
}



// Patch 15d-A: 10*R-CTA Zero-Duplicate Fused AllReduce-[MoE]-Inject + ss4 + hyp4s (STACK:0!)
//   Exact same 10*R CTAs & 1x NVLink push/poll as tp_ll8_allreduce_[moe_]inject_kernel -> ~0 us overhead,
//   eliminating 95/97 hc_norm launches across R=1..16!
struct Ss4FastPeer {
  int rank;
  int host;
  int rows_cap;
  uint2* p0;
  uint2* p1;
  uint2* p2;
  uint2* p3;
};

__device__ __forceinline__ uint2* ss4_fp_at(const Ss4FastPeer& fp, int p) {
  return p == 0 ? fp.p0 : (p == 1 ? fp.p1 : (p == 2 ? fp.p2 : fp.p3));
}

template <int H_DIM = 2560, int WORLD = 4>
__global__ void __launch_bounds__(256) tp_ll8_allreduce_inject_ss4_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, const float* __restrict__ ybuf,
    const float* __restrict__ inj, unsigned long long* st, float* __restrict__ hyper,
    const float* __restrict__ next_nw, float* __restrict__ hyp4s, int ss_slot) {
  constexpr int C_BLKS = H_DIM / 256;
  const int n = hdr->n_rows;
  const int r = static_cast<int>(blockIdx.x) / C_BLKS;
  const int c_blk = static_cast<int>(blockIdx.x) % C_BLKS;
  if (r >= n) return;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int i = c_blk * 256 + tid;
  const size_t idx = static_cast<size_t>(r) * H_DIM + i;
  const float val = ybuf[idx];
  const int rank = tv->rank;
  const bool is_host = (tv->host != 0u);
  const int slot = sync_id & (kTpPushSlots - 1);
  const uint32_t seq = tp_ll8_seq(hdr->epoch, sync_id);
  const size_t stride = static_cast<size_t>(tv->ll8_rows_cap) * H_DIM;
  const uint2 pkt = make_uint2(__float_as_uint(val), seq);
  const size_t off_s = (static_cast<size_t>(slot) * WORLD + rank) * stride + idx;
  if (is_host) {
    s7_st_u2_vol(tv->peer_ll8[rank] + off_s, pkt);
  } else {
#pragma unroll
    for (int p = 0; p < WORLD; ++p) {
      if (p != rank) s7_st_u2_vol(tv->peer_ll8[p] + off_s, pkt);
    }
  }
  const uint2* my_base = tv->peer_ll8[rank] + static_cast<size_t>(slot) * WORLD * stride + idx;
  float acc = 0.f;
  unsigned long long t_end = 0ull;
  bool timed_out = false;
#pragma unroll
  for (int p = 0; p < WORLD; ++p) {
    if (p == rank) {
      acc += val;
      continue;
    }
    const uint2* mp = my_base + static_cast<size_t>(p) * stride;
    uint2 rv;
    uint32_t spins = 0;
    while ((rv = s7_ld_u2_vol(mp)).y != seq) {
      if (is_host) __nanosleep(256);
      if ((++spins & 16383u) == 0u) {
        if (!t_end) t_end = s7_gtime() + kWaitNs;
        else if (s7_gtime() > t_end) { st[5] = 1ull; timed_out = true; break; }
      }
    }
    if (timed_out) break;
    acc += __uint_as_float(rv.x);
  }
  if (__syncthreads_or(timed_out)) return;
  __shared__ float ws[4][8];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const size_t off = (static_cast<size_t>(r) * 4 + s) * H_DIM + i;
    float* hp = hyper + off;
    const float hv = fmaf(acc, inj[r * 4 + s], *hp);
    *hp = hv;
    hyp4s[off] = hv * __ldg(next_nw + static_cast<size_t>(s) * H_DIM + i);
    float ss = hv * hv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) ws[s][warp] = ss;
  }
  __syncthreads();
  if (tid < 32) {
    const int s = tid >> 3, w = tid & 7;
    float tot = ws[s][w];
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (w == 0) vx::kern::dense::p15::g_q8s_ss4[ss_slot][(r * 4 + s) * C_BLKS + c_blk] = tot;
  }
}

template <int H_DIM = 2560, int WORLD = 4>
__global__ void __launch_bounds__(256) tp_ll8_allreduce_moe_inject_ss4_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, const uint64_t* __restrict__ cell_ptr,
    const float* __restrict__ dbuf, const float* __restrict__ wts, const float* __restrict__ sg,
    const float* __restrict__ shared, int sh_sharded, const float* __restrict__ inj, int n_used,
    unsigned long long* st, float* __restrict__ hyper,
    const float* __restrict__ next_nw, float* __restrict__ hyp4s, int ss_slot) {
  constexpr int C_BLKS = H_DIM / 256;
  const int n = hdr->n_rows;
  const int r = static_cast<int>(blockIdx.x) / C_BLKS;
  const int c_blk = static_cast<int>(blockIdx.x) % C_BLKS;
  if (r >= n) return;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int i = c_blk * 256 + tid;
  const size_t idx = static_cast<size_t>(r) * H_DIM + i;
  float part = 0.f;
  for (int k = 0; k < n_used; ++k) {
    const int c = r * n_used + k;
    if (cell_ptr[c] != 0ull) part = fmaf(wts[c], dbuf[static_cast<int64_t>(c) * H_DIM + i], part);
  }
  if (sh_sharded) part = fmaf(sg[r], shared[idx], part);
  const int rank = tv->rank;
  const bool is_host = (tv->host != 0u);
  const int slot = sync_id & (kTpPushSlots - 1);
  const uint32_t seq = tp_ll8_seq(hdr->epoch, sync_id);
  const size_t stride = static_cast<size_t>(tv->ll8_rows_cap) * H_DIM;
  const uint2 pkt = make_uint2(__float_as_uint(part), seq);
  const size_t off_s = (static_cast<size_t>(slot) * WORLD + rank) * stride + idx;
  if (is_host) {
    s7_st_u2_vol(tv->peer_ll8[rank] + off_s, pkt);
  } else {
#pragma unroll
    for (int p = 0; p < WORLD; ++p) {
      if (p != rank) s7_st_u2_vol(tv->peer_ll8[p] + off_s, pkt);
    }
  }
  const uint2* my_base = tv->peer_ll8[rank] + static_cast<size_t>(slot) * WORLD * stride + idx;
  float acc = 0.f;
  unsigned long long t_end = 0ull;
  bool timed_out = false;
#pragma unroll
  for (int p = 0; p < WORLD; ++p) {
    if (p == rank) {
      acc += part;
      continue;
    }
    const uint2* mp = my_base + static_cast<size_t>(p) * stride;
    uint2 rv;
    uint32_t spins = 0;
    while ((rv = s7_ld_u2_vol(mp)).y != seq) {
      if (is_host) __nanosleep(256);
      if ((++spins & 16383u) == 0u) {
        if (!t_end) t_end = s7_gtime() + kWaitNs;
        else if (s7_gtime() > t_end) { st[5] = 1ull; timed_out = true; break; }
      }
    }
    if (timed_out) break;
    acc += __uint_as_float(rv.x);
  }
  if (__syncthreads_or(timed_out)) return;
  if (!sh_sharded) acc = fmaf(sg[r], shared[idx], acc);
  __shared__ float ws[4][8];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const size_t off = (static_cast<size_t>(r) * 4 + s) * H_DIM + i;
    float* hp = hyper + off;
    const float hv = fmaf(acc, inj[r * 4 + s], *hp);
    *hp = hv;
    hyp4s[off] = hv * __ldg(next_nw + static_cast<size_t>(s) * H_DIM + i);
    float ss = hv * hv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) ws[s][warp] = ss;
  }
  __syncthreads();
  if (tid < 32) {
    const int s = tid >> 3, w = tid & 7;
    float tot = ws[s][w];
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (w == 0) vx::kern::dense::p15::g_q8s_ss4[ss_slot][(r * 4 + s) * C_BLKS + c_blk] = tot;
  }
}

// Wave 3 NVLink LL16 (128-bit st.volatile.global.v4.u32 / ld.volatile.global.v4.u32):
// Packs 3 FP32 values + 32-bit seq tag per 16B atomic NVLink transaction -> 3x fewer volatile pushes/polls,
// bit-identical FP32 rank-ordered reduction, zero extra VRAM (reuses 16B-aligned peer_ll8 buffer with 33% slack).
// Runtime tv->host != 0u fallback uses single-copy-atomic 8B uint2 {val, seq} with __nanosleep() if
// link_tp_ep_stages() downgraded to host_mailbox after CUDA Graph capture.
__device__ __forceinline__ bool tp_ll16_host_allreduce3(
    const TpEpView* tv, uint32_t epoch, int sync_id, size_t base, size_t total,
    const float (&v)[3], float (&a)[3], unsigned long long* st) {
  const int rank = tv->rank, world = tv->world;
  const int slot = sync_id & (kTpPushSlots - 1);
  const uint32_t seq = tp_ll8_seq(epoch, sync_id);
  const size_t stride = static_cast<size_t>(tv->ll8_rows_cap) * static_cast<size_t>(tv->H);
  uint2* const hbuf = tv->peer_ll8[rank];
  const size_t my_off = (static_cast<size_t>(slot) * world + rank) * stride;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const size_t idx = base + k;
    if (idx < total) {
      s7_st_u2_vol(hbuf + my_off + idx, make_uint2(__float_as_uint(v[k]), seq));
    }
  }
  unsigned long long t_end = 0ull;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    a[k] = 0.f;
    const size_t idx = base + k;
    if (idx < total) {
      const uint2* const slot_base = hbuf + static_cast<size_t>(slot) * world * stride + idx;
      float acc = 0.f;
      for (int p = 0; p < world; ++p) {
        if (p == rank) {
          acc += v[k];
        } else {
          const uint2* mp = slot_base + static_cast<size_t>(p) * stride;
          uint2 rv;
          uint32_t spins = 0;
          while ((rv = s7_ld_u2_vol(mp)).y != seq) {
            __nanosleep(32);
            if ((++spins & 16383u) == 0u) {
              if (!t_end) t_end = s7_gtime() + kWaitNs;
              else if (s7_gtime() > t_end) { st[5] = 1ull; return false; }
            }
          }
          acc += __uint_as_float(rv.x);
        }
      }
      a[k] = acc;
    }
  }
  return true;
}

__global__ void __launch_bounds__(256) tp_ll16_allreduce_hc_down_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, float* t320, int hc_rank, float* inj,
    int has_inject, Dims d, unsigned long long* st) {
  const int n = hdr->n_rows;
  const int row_len = hc_rank + (has_inject ? d.HC : 0);
  const size_t total = static_cast<size_t>(n) * static_cast<size_t>(row_len);
  const size_t pkt_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t base = pkt_idx * 3;
  if (base >= total) return;
  float v[3] = {0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const size_t idx = base + k;
    if (idx < total) {
      const int r = static_cast<int>(idx / static_cast<size_t>(row_len));
      const int c = static_cast<int>(idx % static_cast<size_t>(row_len));
      v[k] = (c < hc_rank) ? t320[static_cast<size_t>(r) * hc_rank + c]
                           : inj[static_cast<size_t>(r) * d.HC + (c - hc_rank)];
    }
  }
  float a[3];
  if (__builtin_expect(tv->host != 0u, 0)) {
    if (!tp_ll16_host_allreduce3(tv, hdr->epoch, sync_id, base, total, v, a, st)) return;
  } else {
    const int rank = tv->rank, world = tv->world;
    const int slot = sync_id & (kTpPushSlots - 1);
    const uint32_t seq = tp_ll8_seq(hdr->epoch, sync_id);
    const size_t stride_u4 = (static_cast<size_t>(tv->ll8_rows_cap) * static_cast<size_t>(tv->H)) >> 1;
    const uint4 pkt = make_uint4(__float_as_uint(v[0]), __float_as_uint(v[1]), __float_as_uint(v[2]), seq);
    const size_t off_s = (static_cast<size_t>(slot) * world + rank) * stride_u4 + pkt_idx;
    for (int p = 0; p < world; ++p) {
      if (p == rank) continue;
      s7_st_ll16_pkt(reinterpret_cast<uint4*>(tv->peer_ll8[p]) + off_s, pkt);
    }
    const uint4* my_base = reinterpret_cast<const uint4*>(tv->peer_ll8[rank]) +
                           static_cast<size_t>(slot) * world * stride_u4 + pkt_idx;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f;
    unsigned long long t_end = 0ull;
    for (int p = 0; p < world; ++p) {
      if (p == rank) {
        a0 += v[0]; a1 += v[1]; a2 += v[2];
      } else {
        const uint4* mp = my_base + static_cast<size_t>(p) * stride_u4;
        uint32_t spins = 0;
        while (s7_ld_ll16_seq_acq(mp) != seq) {
          if ((++spins & 16383u) == 0u) {
            if (!t_end) t_end = s7_gtime() + kWaitNs;
            else if (s7_gtime() > t_end) { st[5] = 1ull; return; }
          }
        }
        const uint3 rv = s7_ld_ll16_payload(mp);
        a0 += __uint_as_float(rv.x);
        a1 += __uint_as_float(rv.y);
        a2 += __uint_as_float(rv.z);
      }
    }
    a[0] = a0; a[1] = a1; a[2] = a2;
  }
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const size_t idx = base + k;
    if (idx < total) {
      const int r = static_cast<int>(idx / static_cast<size_t>(row_len));
      const int c = static_cast<int>(idx % static_cast<size_t>(row_len));
      if (c < hc_rank) t320[static_cast<size_t>(r) * hc_rank + c] = kern::silu_f(a[k] * 0.25f);
      else inj[static_cast<size_t>(r) * d.HC + (c - hc_rank)] = 2.f * kern::sigmoid_f(a[k] * 0.25f);
    }
  }
}

__global__ void __launch_bounds__(256) tp_ll16_allreduce_hc_mix_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, const float* mw, const float* normed,
    int s_local, Dims d, unsigned long long* st, float* mixed) {
  const int n = hdr->n_rows;
  const int H = d.H;
  const size_t total = static_cast<size_t>(n) * static_cast<size_t>(H);
  const size_t pkt_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t base = pkt_idx * 3;
  if (base >= total) return;
  float v[3] = {0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const size_t idx = base + k;
    if (idx < total) {
      const int r = static_cast<int>(idx / static_cast<size_t>(H));
      const int i = static_cast<int>(idx % static_cast<size_t>(H));
      float part = 0.f;
      for (int ls = 0; ls < s_local; ++ls) {
        const size_t off = (static_cast<size_t>(r) * s_local + ls) * H + i;
        part += (1.f / (1.f + expf(-mw[off]))) * normed[off];
      }
      v[k] = part;
    }
  }
  float a[3];
  if (__builtin_expect(tv->host != 0u, 0)) {
    if (!tp_ll16_host_allreduce3(tv, hdr->epoch, sync_id, base, total, v, a, st)) return;
  } else {
    const int rank = tv->rank, world = tv->world;
    const int slot = sync_id & (kTpPushSlots - 1);
    const uint32_t seq = tp_ll8_seq(hdr->epoch, sync_id);
    const size_t stride_u4 = (static_cast<size_t>(tv->ll8_rows_cap) * static_cast<size_t>(H)) >> 1;
    const uint4 pkt = make_uint4(__float_as_uint(v[0]), __float_as_uint(v[1]), __float_as_uint(v[2]), seq);
    const size_t off_s = (static_cast<size_t>(slot) * world + rank) * stride_u4 + pkt_idx;
    for (int p = 0; p < world; ++p) {
      if (p == rank) continue;
      s7_st_ll16_pkt(reinterpret_cast<uint4*>(tv->peer_ll8[p]) + off_s, pkt);
    }
    const uint4* my_base = reinterpret_cast<const uint4*>(tv->peer_ll8[rank]) +
                           static_cast<size_t>(slot) * world * stride_u4 + pkt_idx;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f;
    unsigned long long t_end = 0ull;
    for (int p = 0; p < world; ++p) {
      if (p == rank) {
        a0 += v[0]; a1 += v[1]; a2 += v[2];
      } else {
        const uint4* mp = my_base + static_cast<size_t>(p) * stride_u4;
        uint32_t spins = 0;
        while (s7_ld_ll16_seq_acq(mp) != seq) {
          if ((++spins & 16383u) == 0u) {
            if (!t_end) t_end = s7_gtime() + kWaitNs;
            else if (s7_gtime() > t_end) { st[5] = 1ull; return; }
          }
        }
        const uint3 rv = s7_ld_ll16_payload(mp);
        a0 += __uint_as_float(rv.x);
        a1 += __uint_as_float(rv.y);
        a2 += __uint_as_float(rv.z);
      }
    }
    a[0] = a0; a[1] = a1; a[2] = a2;
  }
  const float inv_hc = 1.f / static_cast<float>(d.HC);
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const size_t idx = base + k;
    if (idx < total) mixed[idx] = a[k] * inv_hc;
  }
}

__global__ void __launch_bounds__(256) tp_ll16_allreduce_inject_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, const float* ybuf, const float* inj,
    Dims d, unsigned long long* st, float* hyper) {
  const int n = hdr->n_rows;
  const int H = d.H;
  const size_t total = static_cast<size_t>(n) * static_cast<size_t>(H);
  const size_t pkt_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t base = pkt_idx * 3;
  if (base >= total) return;
  const float v[3] = {
      ybuf[base],
      (base + 1 < total) ? ybuf[base + 1] : 0.f,
      (base + 2 < total) ? ybuf[base + 2] : 0.f,
  };
  float a[3];
  if (__builtin_expect(tv->host != 0u, 0)) {
    if (!tp_ll16_host_allreduce3(tv, hdr->epoch, sync_id, base, total, v, a, st)) return;
  } else {
    const int rank = tv->rank, world = tv->world;
    const int slot = sync_id & (kTpPushSlots - 1);
    const uint32_t seq = tp_ll8_seq(hdr->epoch, sync_id);
    const size_t stride_u4 = (static_cast<size_t>(tv->ll8_rows_cap) * static_cast<size_t>(H)) >> 1;
    const uint4 pkt = make_uint4(__float_as_uint(v[0]), __float_as_uint(v[1]), __float_as_uint(v[2]), seq);
    const size_t off_s = (static_cast<size_t>(slot) * world + rank) * stride_u4 + pkt_idx;
    for (int p = 0; p < world; ++p) {
      if (p == rank) continue;
      s7_st_ll16_pkt(reinterpret_cast<uint4*>(tv->peer_ll8[p]) + off_s, pkt);
    }
    const uint4* my_base = reinterpret_cast<const uint4*>(tv->peer_ll8[rank]) +
                           static_cast<size_t>(slot) * world * stride_u4 + pkt_idx;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f;
    unsigned long long t_end = 0ull;
    for (int p = 0; p < world; ++p) {
      if (p == rank) {
        a0 += v[0]; a1 += v[1]; a2 += v[2];
      } else {
        const uint4* mp = my_base + static_cast<size_t>(p) * stride_u4;
        uint32_t spins = 0;
        while (s7_ld_ll16_seq_acq(mp) != seq) {
          if ((++spins & 16383u) == 0u) {
            if (!t_end) t_end = s7_gtime() + kWaitNs;
            else if (s7_gtime() > t_end) { st[5] = 1ull; return; }
          }
        }
        const uint3 rv = s7_ld_ll16_payload(mp);
        a0 += __uint_as_float(rv.x);
        a1 += __uint_as_float(rv.y);
        a2 += __uint_as_float(rv.z);
      }
    }
    a[0] = a0; a[1] = a1; a[2] = a2;
  }
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const size_t idx = base + k;
    if (idx < total) {
      const int r = static_cast<int>(idx / static_cast<size_t>(H));
      const int i = static_cast<int>(idx % static_cast<size_t>(H));
      for (int s = 0; s < d.HC; ++s) {
        float* hp = hyper + (static_cast<size_t>(r) * d.HC + s) * H + i;
        *hp = fmaf(a[k], inj[r * d.HC + s], *hp);
      }
    }
  }
}

__global__ void __launch_bounds__(256) tp_ll16_allreduce_moe_inject_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, const uint64_t* cell_ptr,
    const float* dbuf, const float* wts, const float* sg, const float* shared, int sh_sharded,
    const float* inj, Dims d, unsigned long long* st, float* hyper) {
  const int n = hdr->n_rows;
  const int H = d.H;
  const size_t total = static_cast<size_t>(n) * static_cast<size_t>(H);
  const size_t pkt_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t base = pkt_idx * 3;
  if (base >= total) return;
  float v[3] = {0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const size_t idx = base + k;
    if (idx < total) {
      const int r = static_cast<int>(idx / static_cast<size_t>(H));
      const int i = static_cast<int>(idx % static_cast<size_t>(H));
      float part = 0.f;
      for (int m = 0; m < d.n_used; ++m) {
        const int c = r * d.n_used + m;
        if (cell_ptr[c] != 0ull) part = fmaf(wts[c], dbuf[static_cast<int64_t>(c) * H + i], part);
      }
      if (sh_sharded) part = fmaf(sg[r], shared[idx], part);
      v[k] = part;
    }
  }
  float a[3];
  if (__builtin_expect(tv->host != 0u, 0)) {
    if (!tp_ll16_host_allreduce3(tv, hdr->epoch, sync_id, base, total, v, a, st)) return;
  } else {
    const int rank = tv->rank, world = tv->world;
    const int slot = sync_id & (kTpPushSlots - 1);
    const uint32_t seq = tp_ll8_seq(hdr->epoch, sync_id);
    const size_t stride_u4 = (static_cast<size_t>(tv->ll8_rows_cap) * static_cast<size_t>(H)) >> 1;
    const uint4 pkt = make_uint4(__float_as_uint(v[0]), __float_as_uint(v[1]), __float_as_uint(v[2]), seq);
    const size_t off_s = (static_cast<size_t>(slot) * world + rank) * stride_u4 + pkt_idx;
    for (int p = 0; p < world; ++p) {
      if (p == rank) continue;
      s7_st_ll16_pkt(reinterpret_cast<uint4*>(tv->peer_ll8[p]) + off_s, pkt);
    }
    const uint4* my_base = reinterpret_cast<const uint4*>(tv->peer_ll8[rank]) +
                           static_cast<size_t>(slot) * world * stride_u4 + pkt_idx;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f;
    unsigned long long t_end = 0ull;
    for (int p = 0; p < world; ++p) {
      if (p == rank) {
        a0 += v[0]; a1 += v[1]; a2 += v[2];
      } else {
        const uint4* mp = my_base + static_cast<size_t>(p) * stride_u4;
        uint32_t spins = 0;
        while (s7_ld_ll16_seq_acq(mp) != seq) {
          if ((++spins & 16383u) == 0u) {
            if (!t_end) t_end = s7_gtime() + kWaitNs;
            else if (s7_gtime() > t_end) { st[5] = 1ull; return; }
          }
        }
        const uint3 rv = s7_ld_ll16_payload(mp);
        a0 += __uint_as_float(rv.x);
        a1 += __uint_as_float(rv.y);
        a2 += __uint_as_float(rv.z);
      }
    }
    a[0] = a0; a[1] = a1; a[2] = a2;
  }
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const size_t idx = base + k;
    if (idx < total) {
      const int r = static_cast<int>(idx / static_cast<size_t>(H));
      const int i = static_cast<int>(idx % static_cast<size_t>(H));
      float acc = a[k];
      if (!sh_sharded) acc = fmaf(sg[r], shared[idx], acc);
      for (int s = 0; s < d.HC; ++s) {
        float* hp = hyper + (static_cast<size_t>(r) * d.HC + s) * H + i;
        *hp = fmaf(acc, inj[r * d.HC + s], *hp);
      }
    }
  }
}

template <int H_DIM = 2560, int WORLD = 4, bool EAGER = false>
__global__ void __launch_bounds__(256) tp_ll16_allreduce_inject_ss4_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, const float* __restrict__ ybuf,
    const float* __restrict__ inj, unsigned long long* st, float* __restrict__ hyper,
    const float* __restrict__ next_nw, float* __restrict__ hyp4s, int ss_slot) {
  static_assert(WORLD == 2 || WORLD == 4, "tp_ll16_allreduce_inject_ss4_kernel supports WORLD=2 or WORLD=4");
  constexpr int C_BLKS = H_DIM / 256;
  const int n = hdr->n_rows;
  const int r = static_cast<int>(blockIdx.x) / C_BLKS;
  const int c_blk = static_cast<int>(blockIdx.x) % C_BLKS;
  if (r >= n) return;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int i = c_blk * 256 + tid;
  const size_t idx = static_cast<size_t>(r) * H_DIM + i;
  const float val = ybuf[idx];
  float acc = 0.f;
  if (__builtin_expect(tv->host != 0u, 0)) {
    const int rank = tv->rank;
    const int slot = sync_id & (kTpPushSlots - 1);
    const uint32_t seq = tp_ll8_seq(hdr->epoch, sync_id);
    const size_t stride = static_cast<size_t>(tv->ll8_rows_cap) * H_DIM;
    const uint2 pkt = make_uint2(__float_as_uint(val), seq);
    s7_st_u2_vol(tv->peer_ll8[rank] + (static_cast<size_t>(slot) * WORLD + rank) * stride + idx, pkt);
    const uint2* my_base = tv->peer_ll8[rank] + static_cast<size_t>(slot) * WORLD * stride + idx;
    unsigned long long t_end = 0ull;
    bool timed_out = false;
#pragma unroll
    for (int p = 0; p < WORLD; ++p) {
      if (p == rank) { acc += val; continue; }
      const uint2* mp = my_base + static_cast<size_t>(p) * stride;
      uint2 rv;
      uint32_t spins = 0;
      while ((rv = s7_ld_u2_vol(mp)).y != seq) {
        __nanosleep(256);
        if ((++spins & 16383u) == 0u) {
          if (!t_end) t_end = s7_gtime() + kWaitNs;
          else if (s7_gtime() > t_end) { st[5] = 1ull; timed_out = true; break; }
        }
      }
      if (timed_out) break;
      acc += __uint_as_float(rv.x);
    }
    if (__syncthreads_or(timed_out)) return;
  } else {
    __shared__ float sh_v[258];
    sh_v[tid] = val;
    if (tid < 2) sh_v[256 + tid] = 0.f;
    __syncthreads();
    bool timed_out = false;
    if (tid < 86) {
      const int rank = tv->rank;
      const int slot = sync_id & (kTpPushSlots - 1);
      const uint32_t seq = tp_ll8_seq(hdr->epoch, sync_id);
      const size_t stride_u4 = (static_cast<size_t>(tv->ll8_rows_cap) * H_DIM) >> 1;
      const size_t pkt_idx = static_cast<size_t>(r * C_BLKS + c_blk) * 86 + tid;
      const float v0 = sh_v[3 * tid];
      const float v1 = sh_v[3 * tid + 1];
      const float v2 = sh_v[3 * tid + 2];
      const uint4 pkt = make_uint4(__float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), seq);
      const size_t off_s = (static_cast<size_t>(slot) * WORLD + rank) * stride_u4 + pkt_idx;
      if (rank != 0) s7_st_ll16_pkt(reinterpret_cast<uint4*>(tv->peer_ll8[0]) + off_s, pkt);
      if (rank != 1) s7_st_ll16_pkt(reinterpret_cast<uint4*>(tv->peer_ll8[1]) + off_s, pkt);
      if constexpr (WORLD > 2) {
        if (rank != 2) s7_st_ll16_pkt(reinterpret_cast<uint4*>(tv->peer_ll8[2]) + off_s, pkt);
        if (rank != 3) s7_st_ll16_pkt(reinterpret_cast<uint4*>(tv->peer_ll8[3]) + off_s, pkt);
      }
      const uint4* my_base = reinterpret_cast<const uint4*>(tv->peer_ll8[rank]) +
                             static_cast<size_t>(slot) * WORLD * stride_u4 + pkt_idx;
      // EAGER: issue acquire seq loads concurrently across peers, then read payload strictly after acquire.
      uint32_t first_seq[WORLD];
      if constexpr (EAGER) {
#pragma unroll
        for (int p = 0; p < WORLD; ++p) {
          if (p != rank) first_seq[p] = s7_ld_ll16_seq_acq(my_base + static_cast<size_t>(p) * stride_u4);
        }
      }
      float a0 = 0.f, a1 = 0.f, a2 = 0.f;
      unsigned long long t_end = 0ull;
#pragma unroll
      for (int p = 0; p < WORLD; ++p) {
        if (p == rank) {
          a0 += v0; a1 += v1; a2 += v2;
          continue;
        }
        const uint4* mp = my_base + static_cast<size_t>(p) * stride_u4;
        uint32_t got_seq = EAGER ? first_seq[p] : s7_ld_ll16_seq_acq(mp);
        uint32_t spins = 0;
        while (got_seq != seq) {
          got_seq = s7_ld_ll16_seq_acq(mp);
          if ((++spins & 16383u) == 0u) {
            if (!t_end) t_end = s7_gtime() + kWaitNs;
            else if (s7_gtime() > t_end) { st[5] = 1ull; timed_out = true; break; }
          }
        }
        if (timed_out) break;
        const uint3 rv = s7_ld_ll16_payload(mp);
        a0 += __uint_as_float(rv.x);
        a1 += __uint_as_float(rv.y);
        a2 += __uint_as_float(rv.z);
      }
      if (!timed_out) {
        sh_v[3 * tid] = a0;
        sh_v[3 * tid + 1] = a1;
        sh_v[3 * tid + 2] = a2;
      }
    }
    if (__syncthreads_or(timed_out)) return;
    acc = sh_v[tid];
  }
  __shared__ float ws[4][8];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const size_t off = (static_cast<size_t>(r) * 4 + s) * H_DIM + i;
    float* hp = hyper + off;
    const float hv = fmaf(acc, inj[r * 4 + s], *hp);
    *hp = hv;
    hyp4s[off] = hv * __ldg(next_nw + static_cast<size_t>(s) * H_DIM + i);
    float ss = hv * hv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) ws[s][warp] = ss;
  }
  __syncthreads();
  if (tid < 32) {
    const int s = tid >> 3, w = tid & 7;
    float tot = ws[s][w];
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (w == 0) vx::kern::dense::p15::g_q8s_ss4[ss_slot][(r * 4 + s) * C_BLKS + c_blk] = tot;
  }
}

template <int H_DIM = 2560, int WORLD = 4, bool EAGER = false>
__global__ void __launch_bounds__(256) tp_ll16_allreduce_moe_inject_ss4_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, const uint64_t* __restrict__ cell_ptr,
    const float* __restrict__ dbuf, const float* __restrict__ wts, const float* __restrict__ sg,
    const float* __restrict__ shared, int sh_sharded, const float* __restrict__ inj, int n_used,
    unsigned long long* st, float* __restrict__ hyper,
    const float* __restrict__ next_nw, float* __restrict__ hyp4s, int ss_slot) {
  static_assert(WORLD == 2 || WORLD == 4, "tp_ll16_allreduce_moe_inject_ss4_kernel supports WORLD=2 or WORLD=4");
  constexpr int C_BLKS = H_DIM / 256;
  const int n = hdr->n_rows;
  const int r = static_cast<int>(blockIdx.x) / C_BLKS;
  const int c_blk = static_cast<int>(blockIdx.x) % C_BLKS;
  if (r >= n) return;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int i = c_blk * 256 + tid;
  const size_t idx = static_cast<size_t>(r) * H_DIM + i;
  float part = 0.f;
  if constexpr (EAGER) {
    if (n_used == 8) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int c = r * 8 + k;
        if (cell_ptr[c] != 0ull) part = fmaf(wts[c], dbuf[static_cast<int64_t>(c) * H_DIM + i], part);
      }
    } else if (n_used == 10) {
#pragma unroll
      for (int k = 0; k < 10; ++k) {
        const int c = r * 10 + k;
        if (cell_ptr[c] != 0ull) part = fmaf(wts[c], dbuf[static_cast<int64_t>(c) * H_DIM + i], part);
      }
    } else {
      for (int k = 0; k < n_used; ++k) {
        const int c = r * n_used + k;
        if (cell_ptr[c] != 0ull) part = fmaf(wts[c], dbuf[static_cast<int64_t>(c) * H_DIM + i], part);
      }
    }
  } else {
    for (int k = 0; k < n_used; ++k) {
      const int c = r * n_used + k;
      if (cell_ptr[c] != 0ull) part = fmaf(wts[c], dbuf[static_cast<int64_t>(c) * H_DIM + i], part);
    }
  }
  if (sh_sharded) part = fmaf(sg[r], shared[idx], part);
  float acc = 0.f;
  if (__builtin_expect(tv->host != 0u, 0)) {
    const int rank = tv->rank;
    const int slot = sync_id & (kTpPushSlots - 1);
    const uint32_t seq = tp_ll8_seq(hdr->epoch, sync_id);
    const size_t stride = static_cast<size_t>(tv->ll8_rows_cap) * H_DIM;
    const uint2 pkt = make_uint2(__float_as_uint(part), seq);
    s7_st_u2_vol(tv->peer_ll8[rank] + (static_cast<size_t>(slot) * WORLD + rank) * stride + idx, pkt);
    const uint2* my_base = tv->peer_ll8[rank] + static_cast<size_t>(slot) * WORLD * stride + idx;
    unsigned long long t_end = 0ull;
    bool timed_out = false;
#pragma unroll
    for (int p = 0; p < WORLD; ++p) {
      if (p == rank) { acc += part; continue; }
      const uint2* mp = my_base + static_cast<size_t>(p) * stride;
      uint2 rv;
      uint32_t spins = 0;
      while ((rv = s7_ld_u2_vol(mp)).y != seq) {
        __nanosleep(256);
        if ((++spins & 16383u) == 0u) {
          if (!t_end) t_end = s7_gtime() + kWaitNs;
          else if (s7_gtime() > t_end) { st[5] = 1ull; timed_out = true; break; }
        }
      }
      if (timed_out) break;
      acc += __uint_as_float(rv.x);
    }
    if (__syncthreads_or(timed_out)) return;
  } else {
    __shared__ float sh_v[258];
    sh_v[tid] = part;
    if (tid < 2) sh_v[256 + tid] = 0.f;
    __syncthreads();
    bool timed_out = false;
    if (tid < 86) {
      const int rank = tv->rank;
      const int slot = sync_id & (kTpPushSlots - 1);
      const uint32_t seq = tp_ll8_seq(hdr->epoch, sync_id);
      const size_t stride_u4 = (static_cast<size_t>(tv->ll8_rows_cap) * H_DIM) >> 1;
      const size_t pkt_idx = static_cast<size_t>(r * C_BLKS + c_blk) * 86 + tid;
      const float v0 = sh_v[3 * tid];
      const float v1 = sh_v[3 * tid + 1];
      const float v2 = sh_v[3 * tid + 2];
      const uint4 pkt = make_uint4(__float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), seq);
      const size_t off_s = (static_cast<size_t>(slot) * WORLD + rank) * stride_u4 + pkt_idx;
      if (rank != 0) s7_st_ll16_pkt(reinterpret_cast<uint4*>(tv->peer_ll8[0]) + off_s, pkt);
      if (rank != 1) s7_st_ll16_pkt(reinterpret_cast<uint4*>(tv->peer_ll8[1]) + off_s, pkt);
      if constexpr (WORLD > 2) {
        if (rank != 2) s7_st_ll16_pkt(reinterpret_cast<uint4*>(tv->peer_ll8[2]) + off_s, pkt);
        if (rank != 3) s7_st_ll16_pkt(reinterpret_cast<uint4*>(tv->peer_ll8[3]) + off_s, pkt);
      }
      const uint4* my_base = reinterpret_cast<const uint4*>(tv->peer_ll8[rank]) +
                             static_cast<size_t>(slot) * WORLD * stride_u4 + pkt_idx;
      uint32_t first_seq[WORLD];
      if constexpr (EAGER) {
#pragma unroll
        for (int p = 0; p < WORLD; ++p) {
          if (p != rank) first_seq[p] = s7_ld_ll16_seq_acq(my_base + static_cast<size_t>(p) * stride_u4);
        }
      }
      float a0 = 0.f, a1 = 0.f, a2 = 0.f;
      unsigned long long t_end = 0ull;
#pragma unroll
      for (int p = 0; p < WORLD; ++p) {
        if (p == rank) {
          a0 += v0; a1 += v1; a2 += v2;
          continue;
        }
        const uint4* mp = my_base + static_cast<size_t>(p) * stride_u4;
        uint32_t got_seq = EAGER ? first_seq[p] : s7_ld_ll16_seq_acq(mp);
        uint32_t spins = 0;
        while (got_seq != seq) {
          got_seq = s7_ld_ll16_seq_acq(mp);
          if ((++spins & 16383u) == 0u) {
            if (!t_end) t_end = s7_gtime() + kWaitNs;
            else if (s7_gtime() > t_end) { st[5] = 1ull; timed_out = true; break; }
          }
        }
        if (timed_out) break;
        const uint3 rv = s7_ld_ll16_payload(mp);
        a0 += __uint_as_float(rv.x);
        a1 += __uint_as_float(rv.y);
        a2 += __uint_as_float(rv.z);
      }
      if (!timed_out) {
        sh_v[3 * tid] = a0;
        sh_v[3 * tid + 1] = a1;
        sh_v[3 * tid + 2] = a2;
      }
    }
    if (__syncthreads_or(timed_out)) return;
    acc = sh_v[tid];
  }
  if (!sh_sharded) acc = fmaf(sg[r], shared[idx], acc);
  __shared__ float ws[4][8];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const size_t off = (static_cast<size_t>(r) * 4 + s) * H_DIM + i;
    float* hp = hyper + off;
    const float hv = fmaf(acc, inj[r * 4 + s], *hp);
    *hp = hv;
    hyp4s[off] = hv * __ldg(next_nw + static_cast<size_t>(s) * H_DIM + i);
    float ss = hv * hv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) ws[s][warp] = ss;
  }
  __syncthreads();
  if (tid < 32) {
    const int s = tid >> 3, w = tid & 7;
    float tot = ws[s][w];
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (w == 0) vx::kern::dense::p15::g_q8s_ss4[ss_slot][(r * 4 + s) * C_BLKS + c_blk] = tot;
  }
}

// Patch 8: Fused LL8 NVLink AllReduce + Inject + next-layer hc_norm_fp16 (dim3(4, R), 256 threads/CTA).
// Each stream CTA (s in 0..3, r in 0..n-1) pushes disjoint quarter [s*640, (s+1)*640) to peers, polls local my_base
// (L2-cached!), updates hyper[r, s, :] in registers, and writes rr, xn (FP32), g_hc_xnh[hc_slot], g_hc_xnscl[hc_slot].
__global__ void __launch_bounds__(256, 4) tp_ll8_allreduce_inject_hcnorm_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, const float* __restrict__ ybuf,
    const float* __restrict__ inj, const float* __restrict__ nw, Dims d, unsigned long long* st,
    float* __restrict__ hyper, float* __restrict__ rr_out, float* __restrict__ xn, int ldn, int hc_slot) {
  const int s = blockIdx.x, r = blockIdx.y;
  const int n = hdr->n_rows;
  if (r >= n) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int H = d.H;  // 2560
  const int n4 = H >> 2;  // 640
  const int rank = tv->rank, world = tv->world;
  const int slot = sync_id & (kTpPushSlots - 1);
  const uint32_t seq = tp_ll8_seq(hdr->epoch, sync_id);
  const size_t stride = static_cast<size_t>(tv->ll8_rows_cap) * static_cast<size_t>(H);
  const size_t r_off = static_cast<size_t>(r) * static_cast<size_t>(H);

  // Phase 1: Disjoint 640-elem quarter NVLink push (all 4*R CTAs push in parallel, 0 duplicate writes!)
  const int q0 = s * 640;
  for (int off = tid; off < 640; off += 256) {
    const size_t idx = r_off + static_cast<size_t>(q0 + off);
    const uint2 pkt = make_uint2(__float_as_uint(ybuf[idx]), seq);
    for (int p = 0; p < world; ++p) {
      if (p == rank) continue;
      s7_st_u2_vol(tv->peer_ll8[p] + (static_cast<size_t>(slot) * world + rank) * stride + idx, pkt);
    }
  }

  // Phase 2: Poll peers + Inject + RMSNorm in registers (ZERO hyper re-read!)
  const uint2* my_base = tv->peer_ll8[rank] + static_cast<size_t>(slot) * world * stride + r_off;
  const bool host = tv->host != 0;
  const float inj_s = inj[r * 4 + s];
  const float* yr = ybuf + r_off;
  float* hr = hyper + (static_cast<size_t>(r) * 4 + static_cast<size_t>(s)) * H;
  const float* nr = nw + static_cast<size_t>(s) * H;
  float* xo = xn + static_cast<size_t>(r) * static_cast<size_t>(ldn) + static_cast<size_t>(s) * H;
  __half* xh = vx::kern::dense::hc_tc::g_hc_xnh[hc_slot] + (static_cast<size_t>(r) * 4 + static_cast<size_t>(s)) * H;
  unsigned long long t_end = 0ull;
  bool timed_out = false;

  auto poll_upd = [&](int i4, float& ss) -> float4 {
    const float4 yv = __ldg(reinterpret_cast<const float4*>(yr) + i4);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int p = 0; p < world; ++p) {
      if (p == rank) {
        a0 += yv.x; a1 += yv.y; a2 += yv.z; a3 += yv.w;
        continue;
      }
      const uint2* mp = my_base + static_cast<size_t>(p) * stride + 4 * i4;
      float pv[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        uint2 rv;
        uint32_t spins = 0;
        while ((rv = s7_ld_u2_vol(mp + c)).y != seq) {
          if (host) __nanosleep(32);
          if ((++spins & 16383u) == 0u) {
            if (!t_end) t_end = s7_gtime() + kWaitNs;
            else if (s7_gtime() > t_end) { st[5] = 1ull; timed_out = true; rv.x = 0u; break; }
          }
        }
        pv[c] = __uint_as_float(rv.x);
      }
      a0 += pv[0]; a1 += pv[1]; a2 += pv[2]; a3 += pv[3];
    }
    const float4 h0 = *reinterpret_cast<const float4*>(hr + 4 * i4);
    const float4 hv = make_float4(fmaf(a0, inj_s, h0.x), fmaf(a1, inj_s, h0.y), fmaf(a2, inj_s, h0.z), fmaf(a3, inj_s, h0.w));
    *reinterpret_cast<float4*>(hr + 4 * i4) = hv;
    ss = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, ss))));
    return hv;
  };

  float ss = 0.f;
  float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = make_float4(0.f, 0.f, 0.f, 0.f), v2 = make_float4(0.f, 0.f, 0.f, 0.f);
  if (tid < n4) v0 = poll_upd(tid, ss);
  if (tid + 256 < n4) v1 = poll_upd(tid + 256, ss);
  if (tid + 512 < n4) v2 = poll_upd(tid + 512, ss);
  (void)timed_out;

  ss = vx::kern::group_sum<32>(ss);
  __shared__ float wsum[8], wmax[8], r_sh, inv_sh;
  if (lane == 0) wsum[warp] = ss;
  __syncthreads();
  if (tid < 8) {
    float tot = wsum[tid];
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffu, tot, o);
    if (tid == 0) {
      const float rv = rsqrtf(tot / static_cast<float>(H) + d.eps);
      r_sh = rv;
      if (rr_out) rr_out[r * 4 + s] = rv;
    }
  }
  __syncthreads();
  const float rv = r_sh;
  float am = 0.f;
  auto nrm = [&](int i4, float4& v) {
    const float4 w = __ldg(reinterpret_cast<const float4*>(nr) + i4);
    v = make_float4(v.x * rv * w.x, v.y * rv * w.y, v.z * rv * w.z, v.w * rv * w.w);
    *reinterpret_cast<float4*>(xo + 4 * i4) = v;
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  };
  if (tid < n4) nrm(tid, v0);
  if (tid + 256 < n4) nrm(tid + 256, v1);
  if (tid + 512 < n4) nrm(tid + 512, v2);
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  if (lane == 0) wmax[warp] = am;
  __syncthreads();
  if (tid < 8) {
    float m = wmax[tid];
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffu, m, o));
    if (tid == 0) {
      int e = 0;
      if (m > 0.f && isfinite(m)) frexpf(m, &e);
      e = max(min(e, 120), -110);
      vx::kern::dense::hc_tc::g_hc_xnscl[hc_slot][r * 4 + s] = ldexpf(1.f, e - 14);
      inv_sh = ldexpf(1.f, 14 - e);
    }
  }
  __syncthreads();
  const float iv = inv_sh;
  auto st_h4 = [&](int i4, float4 v) {
    const __half2 h0 = __floats2half2_rn(v.x * iv, v.y * iv);
    const __half2 h1 = __floats2half2_rn(v.z * iv, v.w * iv);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h0);
    u.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(xh + 4 * i4) = u;
  };
  if (tid < n4) st_h4(tid, v0);
  if (tid + 256 < n4) st_h4(tid + 256, v1);
  if (tid + 512 < n4) st_h4(tid + 512, v2);
}

__global__ void __launch_bounds__(256, 4) tp_ll8_allreduce_moe_inject_hcnorm_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, const uint64_t* __restrict__ cell_ptr,
    const float* __restrict__ dbuf, const float* __restrict__ wts, const float* __restrict__ sg,
    const float* __restrict__ shared, int sh_sharded, const float* __restrict__ inj,
    const float* __restrict__ nw, Dims d, unsigned long long* st, float* __restrict__ hyper,
    float* __restrict__ rr_out, float* __restrict__ xn, int ldn, int hc_slot) {
  const int s = blockIdx.x, r = blockIdx.y;
  const int n = hdr->n_rows;
  if (r >= n) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int H = d.H;  // 2560
  const int n4 = H >> 2;  // 640
  const int rank = tv->rank, world = tv->world;
  const int slot = sync_id & (kTpPushSlots - 1);
  const uint32_t seq = tp_ll8_seq(hdr->epoch, sync_id);
  const size_t stride = static_cast<size_t>(tv->ll8_rows_cap) * static_cast<size_t>(H);
  const size_t r_off = static_cast<size_t>(r) * static_cast<size_t>(H);
  const float sg_r = sg[r];

  // Phase 1: Disjoint 640-elem quarter expert combine + push to ALL world ranks (including own local slot p==rank!)
  // Each GPU reads dbuf ONLY ONCE across all 4 stream CTAs; local slot p==rank is coherent via L2 volatile ld/st.
  const int q0 = s * 640;
  for (int off = tid; off < 640; off += 256) {
    const int i = q0 + off;
    const size_t idx = r_off + static_cast<size_t>(i);
    float part = 0.f;
    for (int k = 0; k < d.n_used; ++k) {
      const int c = r * d.n_used + k;
      if (cell_ptr[c] != 0ull) part = fmaf(wts[c], dbuf[static_cast<int64_t>(c) * H + i], part);
    }
    if (sh_sharded) part = fmaf(sg_r, shared[idx], part);
    const uint2 pkt = make_uint2(__float_as_uint(part), seq);
    for (int p = 0; p < world; ++p)
      s7_st_u2_vol(tv->peer_ll8[p] + (static_cast<size_t>(slot) * world + rank) * stride + idx, pkt);
  }

  // Phase 2: Poll all world slots in local my_base (L2-cached) + optional unsharded shared + Inject + RMSNorm
  const uint2* my_base = tv->peer_ll8[rank] + static_cast<size_t>(slot) * world * stride + r_off;
  const bool host = tv->host != 0;
  const float inj_s = inj[r * 4 + s];
  const float* sh_r = shared + r_off;
  float* hr = hyper + (static_cast<size_t>(r) * 4 + static_cast<size_t>(s)) * H;
  const float* nr = nw + static_cast<size_t>(s) * H;
  float* xo = xn + static_cast<size_t>(r) * static_cast<size_t>(ldn) + static_cast<size_t>(s) * H;
  __half* xh = vx::kern::dense::hc_tc::g_hc_xnh[hc_slot] + (static_cast<size_t>(r) * 4 + static_cast<size_t>(s)) * H;
  unsigned long long t_end = 0ull;
  bool timed_out = false;

  auto poll_upd = [&](int i4, float& ss) -> float4 {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int p = 0; p < world; ++p) {
      const uint2* mp = my_base + static_cast<size_t>(p) * stride + 4 * i4;
      float pv[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        uint2 rv;
        uint32_t spins = 0;
        while ((rv = s7_ld_u2_vol(mp + c)).y != seq) {
          if (host) __nanosleep(32);
          if ((++spins & 16383u) == 0u) {
            if (!t_end) t_end = s7_gtime() + kWaitNs;
            else if (s7_gtime() > t_end) { st[5] = 1ull; timed_out = true; rv.x = 0u; break; }
          }
        }
        pv[c] = __uint_as_float(rv.x);
      }
      a0 += pv[0]; a1 += pv[1]; a2 += pv[2]; a3 += pv[3];
    }
    if (!sh_sharded) {
      const float4 shv = __ldg(reinterpret_cast<const float4*>(sh_r) + i4);
      a0 = fmaf(sg_r, shv.x, a0); a1 = fmaf(sg_r, shv.y, a1); a2 = fmaf(sg_r, shv.z, a2); a3 = fmaf(sg_r, shv.w, a3);
    }
    const float4 h0 = *reinterpret_cast<const float4*>(hr + 4 * i4);
    const float4 hv = make_float4(fmaf(a0, inj_s, h0.x), fmaf(a1, inj_s, h0.y), fmaf(a2, inj_s, h0.z), fmaf(a3, inj_s, h0.w));
    *reinterpret_cast<float4*>(hr + 4 * i4) = hv;
    ss = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, ss))));
    return hv;
  };

  float ss = 0.f;
  float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = make_float4(0.f, 0.f, 0.f, 0.f), v2 = make_float4(0.f, 0.f, 0.f, 0.f);
  if (tid < n4) v0 = poll_upd(tid, ss);
  if (tid + 256 < n4) v1 = poll_upd(tid + 256, ss);
  if (tid + 512 < n4) v2 = poll_upd(tid + 512, ss);
  (void)timed_out;

  ss = vx::kern::group_sum<32>(ss);
  __shared__ float wsum[8], wmax[8], r_sh, inv_sh;
  if (lane == 0) wsum[warp] = ss;
  __syncthreads();
  if (tid < 8) {
    float tot = wsum[tid];
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffu, tot, o);
    if (tid == 0) {
      const float rv = rsqrtf(tot / static_cast<float>(H) + d.eps);
      r_sh = rv;
      if (rr_out) rr_out[r * 4 + s] = rv;
    }
  }
  __syncthreads();
  const float rv = r_sh;
  float am = 0.f;
  auto nrm = [&](int i4, float4& v) {
    const float4 w = __ldg(reinterpret_cast<const float4*>(nr) + i4);
    v = make_float4(v.x * rv * w.x, v.y * rv * w.y, v.z * rv * w.z, v.w * rv * w.w);
    *reinterpret_cast<float4*>(xo + 4 * i4) = v;
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  };
  if (tid < n4) nrm(tid, v0);
  if (tid + 256 < n4) nrm(tid + 256, v1);
  if (tid + 512 < n4) nrm(tid + 512, v2);
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  if (lane == 0) wmax[warp] = am;
  __syncthreads();
  if (tid < 8) {
    float m = wmax[tid];
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffu, m, o));
    if (tid == 0) {
      int e = 0;
      if (m > 0.f && isfinite(m)) frexpf(m, &e);
      e = max(min(e, 120), -110);
      vx::kern::dense::hc_tc::g_hc_xnscl[hc_slot][r * 4 + s] = ldexpf(1.f, e - 14);
      inv_sh = ldexpf(1.f, 14 - e);
    }
  }
  __syncthreads();
  const float iv = inv_sh;
  auto st_h4 = [&](int i4, float4 v) {
    const __half2 h0 = __floats2half2_rn(v.x * iv, v.y * iv);
    const __half2 h1 = __floats2half2_rn(v.z * iv, v.w * iv);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h0);
    u.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(xh + 4 * i4) = u;
  };
  if (tid < n4) st_h4(tid, v0);
  if (tid + 256 < n4) st_h4(tid + 256, v1);
  if (tid + 512 < n4) st_h4(tid + 512, v2);
}

// 5a) Vocab-parallel LM head: non-terminal ranks push [n, head_nrows] to terminal logits (or host mailbox)
__global__ void __launch_bounds__(256) tp_push_logits_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, const float* logits_local,
    int head_off, int head_nrows, int vocab, int use_s2, uint32_t* ctr) {
  const int n = hdr->n_rows;
  const int sl = static_cast<int>(hdr->epoch & 1u);
  const int fsl = sl * 3 + 1;  // disjoint flag/ctr slot from main argmax (0) and MTP top-1 (2)
  const uint64_t seq = tp_push_seq(hdr->epoch, sync_id);
  const size_t row4 = static_cast<size_t>(head_nrows) / 4;
  const size_t v4 = static_cast<size_t>(vocab) / 4;
  const size_t off4 = static_cast<size_t>(head_off) / 4;
  const size_t n4 = static_cast<size_t>(n) * row4;
  const float4* src4 = reinterpret_cast<const float4*>(logits_local);
  float* raw_dst = tv->host
      ? (tv->terminal_logits_hbox + static_cast<size_t>(sl) * static_cast<size_t>(tv->rows_cap) * static_cast<size_t>(vocab))
      : (use_s2 == 2 ? tv->terminal_logits_mtp : (use_s2 ? tv->terminal_logits_s2 : tv->terminal_logits_s1));
  float4* dst4 = reinterpret_cast<float4*>(raw_dst);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t r = idx / row4;
    const size_t c4 = idx % row4;
    s7_st4(dst4 + r * v4 + off4 + c4, src4[idx]);
  }
  __threadfence_system();
  __syncthreads();
  if (gridDim.x == 1) {
    if (threadIdx.x == 0) {
      uint64_t* pf = tv->terminal_logits_flag + (static_cast<size_t>(fsl) * tv->world + tv->rank) * kFlagStride64;
      s7_st_vol64(pf, seq);
    }
    return;
  }
  if (threadIdx.x == 0 && atomicAdd(&ctr[fsl], 1u) == gridDim.x - 1) {
    ctr[fsl] = 0u;
    uint64_t* pf = tv->terminal_logits_flag + (static_cast<size_t>(fsl) * tv->world + tv->rank) * kFlagStride64;
    s7_st_vol64(pf, seq);
  }
}

// 5b) Vocab-parallel LM head: terminal rank copies own slice + waits for peers (and copies from host mailbox if host)
__global__ void __launch_bounds__(256) tp_wait_logits_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id, const float* logits_local,
    int head_off, int head_nrows, int vocab, float* dst_logits, uint64_t* seen, unsigned long long* st) {
  const int n = hdr->n_rows;
  const int rank = tv->rank, world = tv->world;
  const int sl = static_cast<int>(hdr->epoch & 1u);
  const int fsl = sl * 3 + 1;
  const uint64_t seq = tp_push_seq(hdr->epoch, sync_id);
  const bool host = tv->host != 0;
  const size_t row4 = static_cast<size_t>(head_nrows) / 4;
  const size_t v4 = static_cast<size_t>(vocab) / 4;
  const size_t off4 = static_cast<size_t>(head_off) / 4;
  const size_t n4 = static_cast<size_t>(n) * row4;
  const float4* src4 = reinterpret_cast<const float4*>(logits_local);
  float4* dst4 = reinterpret_cast<float4*>(dst_logits);
  // Copy terminal rank's own shard while peers push over NVLink
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t r = idx / row4;
    const size_t c4 = idx % row4;
    dst4[r * v4 + off4 + c4] = src4[idx];
  }
  if (!host && blockIdx.x > 0) return;  // P2P: only block 0 waits on peer flags before next kernel on stream
  __shared__ int s_to;
  if (threadIdx.x == 0) s_to = 0;
  __syncthreads();
  if (blockIdx.x == 0) {
    if (static_cast<int>(threadIdx.x) < world && static_cast<int>(threadIdx.x) != rank) {
      const uint64_t* mf = tv->terminal_logits_flag + (static_cast<size_t>(fsl) * world + threadIdx.x) * kFlagStride64;
      const unsigned long long t_end = s7_gtime() + kWaitNs;
      uint32_t spins = 0;
      while (s7_ld_acq_sys64(mf) != seq) {
        if (host) __nanosleep(32);
        else if ((spins & 127u) == 127u) __nanosleep(32);
        if ((++spins & 1023u) == 0 && s7_gtime() > t_end) {
          atomicExch(&s_to, 1);
          break;
        }
      }
    }
    __syncthreads();
    if (host && !s_to && threadIdx.x == 0) s7_st_rel_gpu64(seen + fsl * kFlagStride64, seq);
  } else {
    if (threadIdx.x == 0) {
      const unsigned long long t_end = s7_gtime() + kWaitNs;
      uint32_t spins = 0;
      while (s7_ld_acq_gpu64(seen + fsl * kFlagStride64) != seq) {
        __nanosleep(32);
        if ((++spins & 1023u) == 0 && s7_gtime() > t_end) {
          s_to = 1;
          break;
        }
      }
    }
    __syncthreads();
  }
  if (s_to) {
    if (blockIdx.x == 0 && threadIdx.x == 0) st[5] = 1ull;
    return;
  }
  if (!host) return;
  // Host-mailbox fallback: copy non-terminal peers' shards [0, off4) from pinned host buffer into dst_logits
  const float4* hsrc4 = reinterpret_cast<const float4*>(
      tv->terminal_logits_hbox + static_cast<size_t>(sl) * static_cast<size_t>(tv->rows_cap) * static_cast<size_t>(vocab));
  const size_t p_n4 = static_cast<size_t>(n) * off4;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < p_n4;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t r = idx / off4;
    const size_t c4 = idx % off4;
    dst4[r * v4 + c4] = s7_ld_cv4(hsrc4 + r * v4 + c4);
  }
}

// 5c) Patch 9b: Distributed MTP Top-1 + Exact Softmax (K=1, compact ascending vocab).
// Replaces 256 KB NVLink gather + topk_fast_a + topk_fast_b with 1 kernel + 48 B NVLink push!
__global__ void __launch_bounds__(1024, 1) tp_mtp_top1_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id,
    const float* __restrict__ logits_local, int head_off, int head_nrows,
    const int32_t* __restrict__ vocab_ids, int32_t* __restrict__ out_tok, float* __restrict__ out_p,
    uint32_t* ctr, unsigned long long* st) {
  __shared__ float sm_v[32];
  __shared__ int sm_i[32];
  __shared__ float sm_m;
  __shared__ int sm_idx;
  __shared__ int sm_to;
  const int n = hdr->n_rows;
  const int r = static_cast<int>(blockIdx.x);
  if (r >= n || r >= kTop1RowsCap) return;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, w = tid >> 5;
  const float* z = logits_local + static_cast<int64_t>(r) * head_nrows;

  float bv = -INFINITY;
  int bi = 0x7fffffff;
  float vreg[16];
  const bool cached = (head_nrows <= 16384 && (head_nrows & 3) == 0);
  if (cached) {
    const int n4 = head_nrows >> 2;
    const float4* z4 = reinterpret_cast<const float4*>(z);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c4 = tid + u * 1024;
      if (c4 < n4) {
        const float4 f = z4[c4];
        vreg[u * 4 + 0] = f.x;
        vreg[u * 4 + 1] = f.y;
        vreg[u * 4 + 2] = f.z;
        vreg[u * 4 + 3] = f.w;
        const int base_i = head_off + (c4 << 2);
        if (f.x > bv || (f.x == bv && base_i < bi)) { bv = f.x; bi = base_i; }
        if (f.y > bv || (f.y == bv && base_i + 1 < bi)) { bv = f.y; bi = base_i + 1; }
        if (f.z > bv || (f.z == bv && base_i + 2 < bi)) { bv = f.z; bi = base_i + 2; }
        if (f.w > bv || (f.w == bv && base_i + 3 < bi)) { bv = f.w; bi = base_i + 3; }
      } else {
        vreg[u * 4 + 0] = -INFINITY;
        vreg[u * 4 + 1] = -INFINITY;
        vreg[u * 4 + 2] = -INFINITY;
        vreg[u * 4 + 3] = -INFINITY;
      }
    }
  } else {
    for (int i = tid; i < head_nrows; i += 1024) {
      const float val = z[i];
      const int gi = head_off + i;
      if (val > bv || (val == bv && gi < bi)) { bv = val; bi = gi; }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { sm_v[w] = bv; sm_i[w] = bi; }
  __syncthreads();
  if (w == 0) {
    float wv = sm_v[lane];
    int wi = sm_i[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, wi, o);
      if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
    }
    if (lane == 0) { sm_m = wv; sm_idx = wi; sm_to = 0; }
  }
  __syncthreads();
  const float m_loc = sm_m;

  float se = 0.f;
  if (isfinite(m_loc)) {
    if (cached) {
      const int n4 = head_nrows >> 2;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        if (tid + u * 1024 < n4) {
          const float v0 = vreg[u * 4 + 0];
          const float v1 = vreg[u * 4 + 1];
          const float v2 = vreg[u * 4 + 2];
          const float v3 = vreg[u * 4 + 3];
          se += isfinite(v0) ? expf(v0 - m_loc) : 0.f;
          se += isfinite(v1) ? expf(v1 - m_loc) : 0.f;
          se += isfinite(v2) ? expf(v2 - m_loc) : 0.f;
          se += isfinite(v3) ? expf(v3 - m_loc) : 0.f;
        }
      }
    } else {
      for (int i = tid; i < head_nrows; i += 1024) {
        const float v = z[i];
        se += isfinite(v) ? expf(v - m_loc) : 0.f;
      }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) se += __shfl_xor_sync(0xffffffffu, se, o);
  if (lane == 0) sm_v[w] = se;
  __syncthreads();
  float s_loc = 0.f;
  if (w == 0) {
    float ws = sm_v[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, o);
    s_loc = ws;
  }

  const int rank = tv->rank, world = tv->world;
  const int sl = static_cast<int>(hdr->epoch & 1u);
  const int fsl = sl * 3 + 2;  // disjoint flag/ctr slot for MTP top-1
  const uint64_t seq = tp_push_seq(hdr->epoch, sync_id);
  uint4* base = tv->terminal_top1 + static_cast<size_t>(2 * world * kTop1RowsCap);

  if (rank < world - 1) {
    if (tid == 0) {
      const float4 item = make_float4(m_loc, s_loc, __int_as_float(sm_idx), 0.f);
      s7_st4(reinterpret_cast<float4*>(base + (static_cast<size_t>(sl) * world + rank) * kTop1RowsCap + r), item);
    }
    __threadfence_system();
    if (tid == 0) {
      if (n == 1 || atomicAdd(&ctr[fsl], 1u) == static_cast<uint32_t>(n - 1)) {
        if (n > 1) ctr[fsl] = 0u;
        uint64_t* pf = tv->terminal_logits_flag + (static_cast<size_t>(fsl) * world + rank) * kFlagStride64;
        s7_st_vol64(pf, seq);
      }
    }
    return;
  }

  // Terminal rank: wait on 3 peer flags, merge 4 pairs in 1 thread -> exact global top-1 token & probability
  if (tid < world && tid != rank) {
    const uint64_t* mf = tv->terminal_logits_flag + (static_cast<size_t>(fsl) * world + tid) * kFlagStride64;
    const unsigned long long t_end = s7_gtime() + kWaitNs;
    uint32_t spins = 0;
    while (s7_ld_acq_sys64(mf) != seq) {
      if ((spins & 127u) == 127u) __nanosleep(32);
      if ((++spins & 1023u) == 0 && s7_gtime() > t_end) {
        atomicExch(&sm_to, 1);
        break;
      }
    }
  }
  __syncthreads();
  if (sm_to) {
    if (r == 0 && tid == 0) st[5] = 1ull;
    return;
  }
  if (tid == 0) {
    float pm[kMaxTpEpPeers], ps[kMaxTpEpPeers];
    int pi[kMaxTpEpPeers];
    pm[rank] = m_loc;
    ps[rank] = s_loc;
    pi[rank] = sm_idx;
    for (int p = 0; p < world; ++p) {
      if (p == rank) continue;
      const float4 rawf = s7_ld_cv4(reinterpret_cast<const float4*>(
          base + (static_cast<size_t>(sl) * world + p) * kTop1RowsCap + r));
      pm[p] = rawf.x;
      ps[p] = rawf.y;
      pi[p] = __float_as_int(rawf.z);
    }
    float gm = -INFINITY;
    int gi = 0x7fffffff;
    for (int p = 0; p < world; ++p) {
      if (pm[p] > gm || (pm[p] == gm && pi[p] < gi)) { gm = pm[p]; gi = pi[p]; }
    }
    double gsum = 0.0;
    if (isfinite(gm)) {
      for (int p = 0; p < world; ++p) {
        if (isfinite(pm[p]) && isfinite(ps[p])) {
          gsum += static_cast<double>(ps[p]) * exp(static_cast<double>(pm[p]) - static_cast<double>(gm));
        }
      }
    }
    const int safe_gi = (gi >= 0 && gi < 0x7fffffff) ? gi : 0;
    out_tok[r] = vocab_ids ? vocab_ids[safe_gi] : safe_gi;
    out_p[r] = (gsum > 0.0 && isfinite(gsum)) ? static_cast<float>(1.0 / gsum) : 0.f;
  }
}

// 5d) Patch 9b: Distributed Main Head Argmax (eliminates 7.95 MB NVLink logits gather on every window!)
__global__ void __launch_bounds__(256) tp_main_argmax_part_kernel(
    const exec::WindowHeader* hdr, const float* __restrict__ logits_local, int head_off, int head_nrows,
    float* __restrict__ am_v, int32_t* __restrict__ am_i) {
  __shared__ float sv[8];
  __shared__ int si[8];
  const int r = static_cast<int>(blockIdx.y);
  if (r >= hdr->n_rows) return;
  const int b = static_cast<int>(blockIdx.x), nb = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, w = tid >> 5;
  const float* z = logits_local + static_cast<int64_t>(r) * head_nrows;
  const int n4 = head_nrows >> 2;
  const float4* z4 = reinterpret_cast<const float4*>(z);
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int c4 = b * 256 + tid; c4 < n4; c4 += nb * 256) {
    const float4 f = z4[c4];
    const int base_i = head_off + (c4 << 2);
    if (isfinite(f.x) && (f.x > bv || (f.x == bv && base_i < bi))) { bv = f.x; bi = base_i; }
    if (isfinite(f.y) && (f.y > bv || (f.y == bv && base_i + 1 < bi))) { bv = f.y; bi = base_i + 1; }
    if (isfinite(f.z) && (f.z > bv || (f.z == bv && base_i + 2 < bi))) { bv = f.z; bi = base_i + 2; }
    if (isfinite(f.w) && (f.w > bv || (f.w == bv && base_i + 3 < bi))) { bv = f.w; bi = base_i + 3; }
  }
  const int tail = n4 << 2;
  if (b == 0) {
    for (int i = tail + tid; i < head_nrows; i += 256) {
      const float val = z[i];
      const int gi = head_off + i;
      if (isfinite(val) && (val > bv || (val == bv && gi < bi))) { bv = val; bi = gi; }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (isfinite(ov) && (ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
  }
  if (lane == 0) { sv[w] = bv; si[w] = bi; }
  __syncthreads();
  if (w == 0) {
    float wv = lane < 8 ? sv[lane] : -INFINITY;
    int wi = lane < 8 ? si[lane] : 0x7fffffff;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, wi, o);
      if (isfinite(ov) && (ov > wv || (ov == wv && oi < wi))) { wv = ov; wi = oi; }
    }
    if (lane == 0) {
      am_v[r * nb + b] = wv;
      am_i[r * nb + b] = wi;
    }
  }
}

__global__ void __launch_bounds__(32) tp_main_argmax_merge_kernel(
    const exec::WindowHeader* hdr, const TpEpView* tv, int sync_id,
    const float* __restrict__ am_v, const int32_t* __restrict__ am_i, int nparts,
    int32_t* __restrict__ d_out, float* __restrict__ d_maxv, uint32_t* ctr, unsigned long long* st) {
  const int n = hdr->n_rows;
  const int r = static_cast<int>(blockIdx.x);
  if (r >= n || r >= kTop1RowsCap) return;
  const int lane = static_cast<int>(threadIdx.x);
  float bv = lane < nparts ? am_v[r * nparts + lane] : -INFINITY;
  int bi = lane < nparts ? am_i[r * nparts + lane] : 0x7fffffff;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (isfinite(ov) && (ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
  }
  const int rank = tv->rank, world = tv->world;
  const int sl = static_cast<int>(hdr->epoch & 1u);
  const int fsl = sl * 3;  // disjoint flag/ctr slot for main argmax
  const uint64_t seq = tp_push_seq(hdr->epoch, sync_id);
  uint4* base = tv->terminal_top1;  // Main head region [0 .. 2*world*kTop1RowsCap)

  if (rank < world - 1) {
    if (lane == 0) {
      const float4 item = make_float4(bv, __int_as_float(bi), 0.f, 0.f);
      s7_st4(reinterpret_cast<float4*>(base + (static_cast<size_t>(sl) * world + rank) * kTop1RowsCap + r), item);
    }
    __threadfence_system();
    if (lane == 0) {
      if (n == 1 || atomicAdd(&ctr[fsl], 1u) == static_cast<uint32_t>(n - 1)) {
        if (n > 1) ctr[fsl] = 0u;
        uint64_t* pf = tv->terminal_logits_flag + (static_cast<size_t>(fsl) * world + rank) * kFlagStride64;
        s7_st_vol64(pf, seq);
      }
    }
    return;
  }

  int timed_out = 0;
  for (int p = lane; p < world; p += 32) {
    if (p == rank) continue;
    const uint64_t* mf = tv->terminal_logits_flag + (static_cast<size_t>(fsl) * world + p) * kFlagStride64;
    const unsigned long long t_end = s7_gtime() + kWaitNs;
    uint32_t spins = 0;
    while (s7_ld_acq_sys64(mf) != seq) {
      if ((spins & 127u) == 127u) __nanosleep(32);
      if ((++spins & 1023u) == 0 && s7_gtime() > t_end) {
        timed_out = 1;
        break;
      }
    }
    if (timed_out) break;
  }
  if (__any_sync(0xffffffffu, timed_out != 0)) {
    if (r == 0 && lane == 0) st[5] = 1ull;
    return;
  }
  if (lane == 0) {
    float gm = -INFINITY;
    int gi = 0x7fffffff;
    if (isfinite(bv) && (bv > gm || (bv == gm && bi < gi))) { gm = bv; gi = bi; }
    for (int p = 0; p < world; ++p) {
      if (p == rank) continue;
      const float4 rawf = s7_ld_cv4(reinterpret_cast<const float4*>(
          base + (static_cast<size_t>(sl) * world + p) * kTop1RowsCap + r));
      const float pv = rawf.x;
      const int pi = __float_as_int(rawf.y);
      if (isfinite(pv) && (pv > gm || (pv == gm && pi < gi))) { gm = pv; gi = pi; }
    }
    d_out[r] = (gi >= 0 && gi < 0x7fffffff && isfinite(gm)) ? gi : -1;
    if (d_maxv) d_maxv[r] = gm;
  }
}

__global__ void s7_stamp_kernel(unsigned long long* st, int i) { st[i] = s7_gtime(); }

__global__ void __launch_bounds__(256) tp_ep_plan_kernel(const exec::WindowHeader* hdr, int layer, const int32_t* chosen,
                                                         const uint64_t* vram_ptr, const uint64_t* host_ptr,
                                                         uint32_t expert_bytes, Dims d, uint64_t* cell_ptr,
                                                         kern::MoeStats* stats) {
  const int n_cells = hdr->n_rows * d.n_used;
  uint32_t own = 0, miss = 0;
  for (int c = static_cast<int>(threadIdx.x); c < n_cells; c += static_cast<int>(blockDim.x)) {
    const int ex = chosen[c];
    const int64_t idx = static_cast<int64_t>(layer) * d.n_expert + ex;
    const uint64_t vp = vram_ptr ? vram_ptr[idx] : 0ull;
    const uint64_t hp = (!vp && host_ptr) ? host_ptr[idx] : 0ull;
    const uint64_t p = vp ? vp : hp;
    cell_ptr[c] = p;
    if (p) {
      ++own;
      if (!vp) ++miss;
    }
  }
  __shared__ uint32_t s_own, s_miss;
  if (threadIdx.x == 0) {
    s_own = 0;
    s_miss = 0;
  }
  __syncthreads();
  if (own) atomicAdd(&s_own, own);
  if (miss) atomicAdd(&s_miss, miss);
  __syncthreads();
  if (threadIdx.x == 0 && stats) {
    stats[layer].cells += static_cast<unsigned long long>(s_own);
    stats[layer].misses += static_cast<unsigned long long>(s_miss);
    stats[layer].miss_bytes += static_cast<unsigned long long>(s_miss) * expert_bytes;
    stats[layer].windows += 1ull;
  }
}

__global__ void __launch_bounds__(256) tp_ep_publish_partial_kernel(const exec::WindowHeader* hdr, const TpEpView* tv,
                                                                    int layer, const uint64_t* cell_ptr, const float* dbuf,
                                                                    const float* wts, Dims d, uint32_t* ctr) {
  const uint32_t ep = hdr->epoch;
  const int n = hdr->n_rows, sl = static_cast<int>(ep & 1u);
  const size_t plane = static_cast<size_t>(sl) * static_cast<size_t>(tv->n_layers) + static_cast<size_t>(layer);
  float* dst = tv->peer_data[tv->rank] + plane * static_cast<size_t>(tv->rows_cap) * static_cast<size_t>(d.H);
  uint32_t* my_flag = tv->peer_flag[tv->rank] + plane * kFlagStride;
  const size_t total = static_cast<size_t>(n) * static_cast<size_t>(d.H);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / static_cast<size_t>(d.H));
    const int i = static_cast<int>(idx % static_cast<size_t>(d.H));
    float part = 0.f;
    for (int k = 0; k < d.n_used; ++k) {
      const int c = r * d.n_used + k;
      if (cell_ptr[c] != 0ull) part += wts[c] * dbuf[static_cast<int64_t>(c) * d.H + i];
    }
    dst[idx] = part;
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0 && atomicAdd(&ctr[plane], 1u) == gridDim.x - 1) {
    ctr[plane] = 0;
    __threadfence_system();
    s7_st_vol(my_flag, ep);
  }
}

__global__ void __launch_bounds__(256) tp_ep_reduce_combine_kernel(const exec::WindowHeader* hdr, const TpEpView* tv,
                                                                   int layer, const float* sg, const float* shared,
                                                                   const float* inj, Dims d, uint32_t* seen,
                                                                   unsigned long long* st, float* hyper) {
  const uint32_t ep = hdr->epoch;
  const int n = hdr->n_rows, sl = static_cast<int>(ep & 1u);
  const size_t plane = static_cast<size_t>(sl) * static_cast<size_t>(tv->n_layers) + static_cast<size_t>(layer);
  const size_t flag_off = plane * kFlagStride;
  const size_t data_off = plane * static_cast<size_t>(tv->rows_cap) * static_cast<size_t>(d.H);
  const bool host = tv->host != 0;
  __shared__ int s_to;
  if (threadIdx.x == 0) {
    int to = 0;
    const unsigned long long t_end = s7_gtime() + kWaitNs;
    if (blockIdx.x == 0) {
      for (int p = 0; p < tv->world && !to; ++p) {
        if (p == tv->rank) continue;
        const uint32_t* pf = tv->peer_flag[p] + flag_off;
        uint32_t spins = 0;
        while (s7_ld_acq_sys(pf) != ep) {
          __nanosleep(host ? 256 : 64);
          if ((++spins & 255u) == 0 && s7_gtime() > t_end) {
            to = 1;
            break;
          }
        }
      }
      if (!to) s7_st_rel_gpu(seen + flag_off, ep);
    } else {
      uint32_t spins = 0;
      while (s7_ld_acq_gpu(seen + flag_off) != ep) {
        __nanosleep(64);
        if ((++spins & 1023u) == 0 && s7_gtime() > t_end) {
          to = 1;
          break;
        }
      }
    }
    s_to = to;
  }
  __syncthreads();
  if (s_to) {
    if (blockIdx.x == 0 && threadIdx.x == 0) st[5] = 1ull;
    return;
  }
  const size_t total = static_cast<size_t>(n) * static_cast<size_t>(d.H);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / static_cast<size_t>(d.H));
    const int i = static_cast<int>(idx % static_cast<size_t>(d.H));
    float y = 0.f;
    for (int p = 0; p < tv->world; ++p) {
      const float* src = tv->peer_data[p] + data_off;
      y += (p == tv->rank && !host) ? src[idx] : s7_ld_cv_f32(src + idx);
    }
    y += sg[r] * shared[idx];
    for (int s = 0; s < d.HC; ++s) hyper[static_cast<int64_t>(r) * d.HCH + s * d.H + i] += y * inj[r * d.HC + s];
  }
}

__device__ __forceinline__ float tp_ep_test_val(int rank, uint32_t ep, size_t idx) {
  return static_cast<float>(rank + 1) * 0.25f + static_cast<float>((idx + (ep & 7u)) & 255u) * 0.015625f;
}

__global__ void __launch_bounds__(256) tp_ep_test_publish_kernel(const TpEpView* tv, size_t total, uint32_t ep, uint32_t* ctr) {
  const int sl = static_cast<int>(ep & 1u);
  const size_t plane = static_cast<size_t>(sl) * static_cast<size_t>(tv->n_layers);
  float* dst = tv->peer_data[tv->rank] + plane * static_cast<size_t>(tv->rows_cap) * static_cast<size_t>(tv->H);
  uint32_t* my_flag = tv->peer_flag[tv->rank] + plane * kFlagStride;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x)
    dst[i] = tp_ep_test_val(tv->rank, ep, i);
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0 && atomicAdd(&ctr[plane], 1u) == gridDim.x - 1) {
    ctr[plane] = 0;
    __threadfence_system();
    s7_st_vol(my_flag, ep);
  }
}

__global__ void __launch_bounds__(256) tp_ep_test_verify_kernel(const TpEpView* tv, size_t total, uint32_t ep, uint32_t* seen,
                                                                unsigned long long* st, uint32_t* bad) {
  const int sl = static_cast<int>(ep & 1u);
  const size_t plane = static_cast<size_t>(sl) * static_cast<size_t>(tv->n_layers);
  const size_t flag_off = plane * kFlagStride;
  const size_t data_off = plane * static_cast<size_t>(tv->rows_cap) * static_cast<size_t>(tv->H);
  const bool host = tv->host != 0;
  __shared__ int s_to;
  if (threadIdx.x == 0) {
    int to = 0;
    const unsigned long long t_end = s7_gtime() + kWaitNs;
    if (blockIdx.x == 0) {
      for (int p = 0; p < tv->world && !to; ++p) {
        if (p == tv->rank) continue;
        const uint32_t* pf = tv->peer_flag[p] + flag_off;
        uint32_t spins = 0;
        while (s7_ld_acq_sys(pf) != ep) {
          __nanosleep(host ? 256 : 64);
          if ((++spins & 255u) == 0 && s7_gtime() > t_end) {
            to = 1;
            break;
          }
        }
      }
      if (!to) s7_st_rel_gpu(seen + flag_off, ep);
    } else {
      uint32_t spins = 0;
      while (s7_ld_acq_gpu(seen + flag_off) != ep) {
        __nanosleep(64);
        if ((++spins & 1023u) == 0 && s7_gtime() > t_end) {
          to = 1;
          break;
        }
      }
    }
    s_to = to;
  }
  __syncthreads();
  if (s_to) {
    if (blockIdx.x == 0 && threadIdx.x == 0) st[5] = 1ull;
    return;
  }
  uint32_t b = 0;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    float got = 0.f, expect = 0.f;
    for (int p = 0; p < tv->world; ++p) {
      const float* src = tv->peer_data[p] + data_off;
      got += (p == tv->rank && !host) ? src[i] : s7_ld_cv_f32(src + i);
      expect += tp_ep_test_val(p, ep, i);
    }
    if (got != expect) ++b;
  }
  if (b) atomicAdd(bad, b);
}

bool s7_opt_on() {
  static const bool on = [] {
    const char* s = std::getenv("VX_S7_OPT");
    return !s || !*s || std::atoi(s) != 0;
  }();
  return on;
}

// Stage K > 0, first kernel of the window after the input copy: wait for the previous stage's flag, then its rows.
__global__ void __launch_bounds__(256) s7_recv_kernel(const exec::WindowHeader* hdr, const Inbox* ib, float* hyper, int hch,
                                                      uint32_t* done_ctr, unsigned long long* st) {
  const uint32_t ep = hdr->epoch;
  const int n = hdr->n_rows, sl = static_cast<int>(ep & 1u);
  const bool host = ib->host != 0;
  const uint32_t* flag = blockIdx.x != 0 ? ib->seen[sl] : ib->flag[sl];
  const float4* src = reinterpret_cast<const float4*>(ib->data[sl]);
  float4* dst = reinterpret_cast<float4*>(hyper);
  const size_t n4 = static_cast<size_t>(n) * static_cast<size_t>(hch) / 4;
  if (blockIdx.x == 0 && threadIdx.x == 0) st[0] = s7_gtime();
  __shared__ int s_to;
  if (threadIdx.x == 0) {
    int to = 0;
    const unsigned long long t_end = s7_gtime() + kWaitNs;
    uint32_t spins = 0;
    if (blockIdx.x == 0) {
      while (s7_ld_acq_sys(flag) != ep) {
        __nanosleep(host ? 256 : 64);
        if ((++spins & 255u) == 0 && s7_gtime() > t_end) {
          to = 1;
          break;
        }
      }
      if (!to) s7_st_rel_gpu(ib->seen[sl], ep);
    } else {
      while (s7_ld_acq_gpu(flag) != ep) {
        __nanosleep(64);
        if ((++spins & 1023u) == 0 && s7_gtime() > t_end) {
          to = 1;
          break;
        }
      }
    }
    s_to = to;
  }
  __syncthreads();
  if (s_to) {
    if (blockIdx.x == 0 && threadIdx.x == 0) st[5] = 1ull;  // host-mapped: a plain store (no PCIe atomics)
    return;
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) st[1] = s7_gtime();
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += static_cast<size_t>(gridDim.x) * blockDim.x)
    dst[i] = s7_ld_cv4(src + i);
  __syncthreads();
  if (threadIdx.x == 0 && atomicAdd(&done_ctr[sl], 1u) == gridDim.x - 1) {
    done_ctr[sl] = 0;
    st[2] = s7_gtime();
  }
}

// Stage K < N-1, at the head step: rows [0, n) of hyper into the next stage's inbox, then the flag.
__global__ void __launch_bounds__(256) s7_send_kernel(const exec::WindowHeader* hdr, const float* hyper, int hch, Link* link,
                                                      unsigned long long* st) {
  const uint32_t ep = hdr->epoch;
  const int n = hdr->n_rows, sl = static_cast<int>(ep & 1u);
  if (blockIdx.x == 0 && threadIdx.x == 0) st[3] = s7_gtime();
  float4* dst = reinterpret_cast<float4*>(link->data[sl]);
  const float4* src = reinterpret_cast<const float4*>(hyper);
  const size_t n4 = static_cast<size_t>(n) * static_cast<size_t>(hch) / 4;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += static_cast<size_t>(gridDim.x) * blockDim.x)
    s7_st4(dst + i, src[i]);
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0 && atomicAdd(&link->ctr[sl], 1u) == gridDim.x - 1) {
    link->ctr[sl] = 0;
    __threadfence_system();
    s7_st_vol(link->flag[sl], ep);
    st[4] = s7_gtime();
  }
}

// Link check (outside the graphs): the pattern value of (epoch, float index).
__device__ __forceinline__ float s7_pattern(uint32_t ep, size_t i) {
  uint32_t h = ep * 2654435761u ^ static_cast<uint32_t>(i) * 40503u ^ static_cast<uint32_t>(i >> 32) * 0x9E3779B9u;
  h ^= h >> 15;
  return static_cast<float>(h & 0xFFFFFu) - 524288.f;
}
__global__ void s7_fill_pattern_kernel(float* p, size_t n, uint32_t ep) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
    p[i] = s7_pattern(ep, i);
}
__global__ void s7_count_bad_kernel(const float* p, size_t n, uint32_t ep, uint32_t* bad) {
  uint32_t b = 0;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
    b += p[i] != s7_pattern(ep, i);
  if (b) atomicAdd(bad, b);
}

inline uint32_t tp_host_flags() {
  static const uint32_t f = [] {
    uint32_t v = 1u;
    const char* f16 = std::getenv("VX_TP_HOST_FP16");
    const int f16v = (f16 && *f16) ? std::atoi(f16) : 0;
    if (f16v != 0) v |= 2u;
    if (f16v == 2) v |= 8u;
    const char* cr = std::getenv("VX_TP_HOST_CPU_REDUCE");
    const bool cr_on = (!cr || !*cr) ? true : (std::atoi(cr) != 0);
    if (cr_on) v |= 4u;
    return v;
  }();
  return f;
}

static inline float s7_f16_to_f32_scalar(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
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
static inline uint16_t s7_f32_to_f16_scalar(float x) {
  uint32_t f;
  std::memcpy(&f, &x, 4);
  const uint16_t sign = static_cast<uint16_t>((f >> 16) & 0x8000u);
  const uint32_t raw_exp = (f >> 23) & 0xffu;
  const uint32_t man = f & 0x7fffffu;
  if (raw_exp == 0xffu) return static_cast<uint16_t>(sign | (man ? 0x7e00u : 0x7c00u));
  int32_t exp = static_cast<int32_t>(raw_exp) - 127 + 15;
  if (exp <= 0) return sign;
  uint32_t mant = (man + 0x1000u) >> 13;
  if (mant >= 0x400u) {
    mant = 0u;
    ++exp;
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant & 0x3ffu));
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2"))) static void host_reduce_fp32_avx2(
    const float* base, size_t stride, int world, size_t n_elems, float* out) {
  if (world == 4) {
    const float* p0 = base;
    const float* p1 = base + stride;
    const float* p2 = base + 2 * stride;
    const float* p3 = base + 3 * stride;
    size_t i = 0;
    for (; i + 8 <= n_elems; i += 8) {
      __m256 v = _mm256_add_ps(_mm256_loadu_ps(p0 + i), _mm256_loadu_ps(p1 + i));
      v = _mm256_add_ps(v, _mm256_loadu_ps(p2 + i));
      v = _mm256_add_ps(v, _mm256_loadu_ps(p3 + i));
      _mm256_storeu_ps(out + i, v);
    }
    for (; i < n_elems; ++i) out[i] = ((p0[i] + p1[i]) + p2[i]) + p3[i];
    return;
  }
  size_t i = 0;
  for (; i + 8 <= n_elems; i += 8) {
    __m256 v = _mm256_loadu_ps(base + i);
    for (int p = 1; p < world; ++p) v = _mm256_add_ps(v, _mm256_loadu_ps(base + static_cast<size_t>(p) * stride + i));
    _mm256_storeu_ps(out + i, v);
  }
  for (; i < n_elems; ++i) {
    float v = base[i];
    for (int p = 1; p < world; ++p) v += base[static_cast<size_t>(p) * stride + i];
    out[i] = v;
  }
}

__attribute__((target("avx2,f16c"))) static void host_reduce_fp16_to_fp32_f16c_range(
    const float* base, size_t stride, int world, size_t lo, size_t hi, float* out) {
  if (world == 4) {
    const uint16_t* p0 = reinterpret_cast<const uint16_t*>(base);
    const uint16_t* p1 = reinterpret_cast<const uint16_t*>(base + stride);
    const uint16_t* p2 = reinterpret_cast<const uint16_t*>(base + 2 * stride);
    const uint16_t* p3 = reinterpret_cast<const uint16_t*>(base + 3 * stride);
    size_t i = lo;
    for (; i + 8 <= hi; i += 8) {
      __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i)));
      __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i)));
      __m256 v2 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i)));
      __m256 v3 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i)));
      _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(v0, v1), v2), v3));
    }
    for (; i < hi; ++i) {
      out[i] = ((s7_f16_to_f32_scalar(p0[i]) + s7_f16_to_f32_scalar(p1[i])) +
                s7_f16_to_f32_scalar(p2[i])) + s7_f16_to_f32_scalar(p3[i]);
    }
    return;
  }
  size_t i = lo;
  for (; i + 8 <= hi; i += 8) {
    __m256 s = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(reinterpret_cast<const uint16_t*>(base) + i)));
    for (int p = 1; p < world; ++p) {
      const uint16_t* pp = reinterpret_cast<const uint16_t*>(base + static_cast<size_t>(p) * stride);
      s = _mm256_add_ps(s, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pp + i))));
    }
    _mm256_storeu_ps(out + i, s);
  }
  for (; i < hi; ++i) {
    float s = s7_f16_to_f32_scalar(reinterpret_cast<const uint16_t*>(base)[i]);
    for (int p = 1; p < world; ++p)
      s += s7_f16_to_f32_scalar(reinterpret_cast<const uint16_t*>(base + static_cast<size_t>(p) * stride)[i]);
    out[i] = s;
  }
}

__attribute__((target("avx2,f16c"))) static void host_reduce_fp16_f16c_range(
    const float* base, size_t stride, int world, size_t lo, size_t hi, float* out_raw) {
  uint16_t* out = reinterpret_cast<uint16_t*>(out_raw);
  if (world == 4) {
    const uint16_t* p0 = reinterpret_cast<const uint16_t*>(base);
    const uint16_t* p1 = reinterpret_cast<const uint16_t*>(base + stride);
    const uint16_t* p2 = reinterpret_cast<const uint16_t*>(base + 2 * stride);
    const uint16_t* p3 = reinterpret_cast<const uint16_t*>(base + 3 * stride);
    size_t i = lo;
    for (; i + 8 <= hi; i += 8) {
      __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i)));
      __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i)));
      __m256 v2 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i)));
      __m256 v3 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i)));
      __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(v0, v1), v2), v3);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), _mm256_cvtps_ph(s, _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i < hi; ++i) {
      const float s = ((s7_f16_to_f32_scalar(p0[i]) + s7_f16_to_f32_scalar(p1[i])) +
                       s7_f16_to_f32_scalar(p2[i])) + s7_f16_to_f32_scalar(p3[i]);
      out[i] = s7_f32_to_f16_scalar(s);
    }
    return;
  }
  size_t i = lo;
  for (; i + 8 <= hi; i += 8) {
    __m256 s = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(reinterpret_cast<const uint16_t*>(base) + i)));
    for (int p = 1; p < world; ++p) {
      const uint16_t* pp = reinterpret_cast<const uint16_t*>(base + static_cast<size_t>(p) * stride);
      s = _mm256_add_ps(s, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pp + i))));
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), _mm256_cvtps_ph(s, _MM_FROUND_TO_NEAREST_INT));
  }
  for (; i < hi; ++i) {
    float s = s7_f16_to_f32_scalar(reinterpret_cast<const uint16_t*>(base)[i]);
    for (int p = 1; p < world; ++p)
      s += s7_f16_to_f32_scalar(reinterpret_cast<const uint16_t*>(base + static_cast<size_t>(p) * stride)[i]);
    out[i] = s7_f32_to_f16_scalar(s);
  }
}
#endif

static std::vector<int> parse_gpu_local_cpus(int gpu_dev) {
  std::vector<int> cpus;
#if defined(__linux__)
  if (gpu_dev < 0) return cpus;
  char bdf[32] = {};
  if (cudaDeviceGetPCIBusId(bdf, sizeof(bdf), gpu_dev) != cudaSuccess) return cpus;
  for (char* p = bdf; *p; ++p) if (*p >= 'A' && *p <= 'F') *p = static_cast<char>(*p - 'A' + 'a');
  std::ifstream f(std::string("/sys/bus/pci/devices/") + bdf + "/local_cpulist");
  std::string line;
  if (!std::getline(f, line)) return cpus;
  std::stringstream ss(line);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    const size_t dash = tok.find('-');
    if (dash == std::string::npos) {
      const int c = std::atoi(tok.c_str());
      if (c >= 0) cpus.push_back(c);
    } else {
      const int a = std::atoi(tok.substr(0, dash).c_str());
      const int b = std::atoi(tok.substr(dash + 1).c_str());
      for (int c = a; c <= b; ++c) if (c >= 0) cpus.push_back(c);
    }
  }
#else
  (void)gpu_dev;
#endif
  return cpus;
}

static void pin_current_thread_cpus(const std::vector<int>& cpus, int pick_idx) {
#if defined(__linux__)
  if (cpus.empty()) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  if (pick_idx >= 0) {
    // Prefer distinct SMT/secondary CPUs inside GPU's local NUMA node to stay inside L3 & avoid rank-worker conflict
    const int cpu = cpus[static_cast<size_t>(pick_idx) % cpus.size()];
    if (cpu >= 0 && cpu < CPU_SETSIZE) CPU_SET(cpu, &set);
  } else {
    for (int cpu : cpus) if (cpu >= 0 && cpu < CPU_SETSIZE) CPU_SET(cpu, &set);
  }
  (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
  (void)cpus; (void)pick_idx;
#endif
}

// True NUMA-local pinned host allocator: bypasses CUDA's pre-allocated /dev/nvidiactl slab (which inherits
// whatever random NUMA node initialized the CUDA context!) by allocating a fresh anonymous VMA via mmap(),
// binding it strictly to gpu_dev's local NUMA node via SYS_mbind, faulting all pages locally via memset(),
// and pinning those exact physical NUMA-local pages via cudaHostRegister(Portable | Mapped).
inline std::mutex& numa_mmap_mutex() {
  static std::mutex m;
  return m;
}
inline std::unordered_map<void*, size_t>& numa_mmap_sizes() {
  static std::unordered_map<void*, size_t> tbl;
  return tbl;
}

static inline cudaError_t numa_pinned_alloc(void** out, size_t bytes, int gpu_dev) {
  *out = nullptr;
  if (bytes == 0) return cudaSuccess;
#if defined(__linux__) && defined(SYS_mbind)
  const long raw_psz = sysconf(_SC_PAGESIZE);
  const size_t psz = (raw_psz > 0) ? static_cast<size_t>(raw_psz) : 4096ull;
  if (bytes > std::numeric_limits<size_t>::max() - (psz - 1ull)) return cudaErrorMemoryAllocation;
  const size_t aligned = (bytes + psz - 1ull) & ~(psz - 1ull);
  void* p = mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p != MAP_FAILED) {
    int node = -1;
    if (gpu_dev >= 0) {
      char bdf[32] = {};
      if (cudaDeviceGetPCIBusId(bdf, sizeof(bdf), gpu_dev) == cudaSuccess) {
        for (char* q = bdf; *q; ++q) if (*q >= 'A' && *q <= 'F') *q = static_cast<char>(*q - 'A' + 'a');
        std::ifstream nf(std::string("/sys/bus/pci/devices/") + bdf + "/numa_node");
        if (nf) nf >> node;
      }
    }
    if (node >= 0 && node < 64) {
      unsigned long nodemask = (1UL << static_cast<unsigned>(node));
      // MPOL_BIND=2, MPOL_PREFERRED=1; MPOL_MF_STRICT(1)|MPOL_MF_MOVE(2)=3
      if (syscall(SYS_mbind, p, aligned, 2UL, &nodemask, 65UL, 3UL) != 0) {
        (void)syscall(SYS_mbind, p, aligned, 1UL, &nodemask, 65UL, 2UL);
      }
    }
    std::memset(p, 0, aligned);
    const cudaError_t reg_err = cudaHostRegister(p, aligned, cudaHostRegisterPortable | cudaHostRegisterMapped);
    if (reg_err == cudaSuccess) {
      try {
        std::lock_guard<std::mutex> lk(numa_mmap_mutex());
        numa_mmap_sizes()[p] = aligned;
      } catch (...) {
        (void)cudaHostUnregister(p);
        munmap(p, aligned);
        throw;
      }
      *out = p;
      return cudaSuccess;
    }
    (void)cudaGetLastError();
    munmap(p, aligned);
  }
#else
  (void)gpu_dev;
#endif
  const cudaError_t e = cudaHostAlloc(out, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
  if (e == cudaSuccess && *out) std::memset(*out, 0, bytes);
  return e;
}

static inline cudaError_t numa_pinned_free(void* ptr) {
  if (!ptr) return cudaSuccess;
#if defined(__linux__) && defined(SYS_mbind)
  size_t aligned = 0;
  {
    std::lock_guard<std::mutex> lk(numa_mmap_mutex());
    auto it = numa_mmap_sizes().find(ptr);
    if (it != numa_mmap_sizes().end()) {
      aligned = it->second;
      numa_mmap_sizes().erase(it);
    }
  }
  if (aligned > 0) {
    const cudaError_t e = cudaHostUnregister(ptr);
    munmap(ptr, aligned);
    return e;
  }
#endif
  return cudaFreeHost(ptr);
}

template <typename T>
static inline cudaError_t numa_pinned_alloc_t(T** out, size_t elems, int gpu_dev) {
  if (elems > std::numeric_limits<size_t>::max() / sizeof(T)) {
    *out = nullptr;
    return cudaErrorMemoryAllocation;
  }
  return numa_pinned_alloc(reinterpret_cast<void**>(out), elems * sizeof(T), gpu_dev);
}

template <typename T>
static inline cudaError_t numa_pinned_free_t(T*& ptr) {
  if (!ptr) return cudaSuccess;
  T* tmp = ptr;
  ptr = nullptr;
  return numa_pinned_free(static_cast<void*>(tmp));
}

struct HostL3Reducer {
  static constexpr int kMaxThreads = 4;
  int world = 0;
  size_t stride = 0;
  const float* h_in = nullptr;
  float* h_out = nullptr;
  volatile uint64_t* h_in_flag = nullptr;
  volatile uint64_t* h_out_flag = nullptr;
  int n_threads = 1;
  std::vector<int> local_cpus;
  bool use_avx2 = false;
  bool use_f16c = false;
  std::atomic<bool> stop{false};

  // Lock-free cacheline-padded worker broadcast for R>=4 parallel L3 reduction
  struct alignas(64) Job {
    const float* src = nullptr;
    float* dst = nullptr;
    size_t n_elems = 0;
    uint32_t fmode = 0;
  } job{};
  alignas(64) std::atomic<uint64_t> job_gen{0};
  alignas(64) std::atomic<int> done_cnt{0};

  std::thread th;
  std::vector<std::thread> workers;

  HostL3Reducer(int w, size_t st_floats, const float* in_buf, float* out_buf,
                uint64_t* in_fl, uint64_t* out_fl, int gpu_dev = -1)
      : world(w), stride(st_floats), h_in(in_buf), h_out(out_buf), h_in_flag(in_fl), h_out_flag(out_fl) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    use_avx2 = __builtin_cpu_supports("avx2");
    use_f16c = use_avx2 && __builtin_cpu_supports("f16c");
#endif
    local_cpus = parse_gpu_local_cpus(gpu_dev);
    const char* env_nt = std::getenv("VX_HOST_REDUCE_THREADS");
    int req_nt = (env_nt && *env_nt) ? std::atoi(env_nt) : 4;
    if (req_nt < 1) req_nt = 1;
    if (req_nt > kMaxThreads) req_nt = kMaxThreads;
    if (!local_cpus.empty() && static_cast<int>(local_cpus.size()) < req_nt)
      req_nt = static_cast<int>(local_cpus.size());
    n_threads = req_nt;
    try {
      for (int wi = 1; wi < n_threads; ++wi) {
        workers.emplace_back([this, wi] { run_worker(wi); });
      }
      th = std::thread([this] { run(); });
    } catch (...) {
      stop.store(true, std::memory_order_release);
      if (th.joinable()) th.join();
      for (auto& w : workers)
        if (w.joinable()) w.join();
      throw;
    }
  }
  ~HostL3Reducer() {
    stop.store(true, std::memory_order_release);
    if (th.joinable()) th.join();
    for (auto& w : workers) if (w.joinable()) w.join();
  }
  static inline void cpu_pause() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    _mm_pause();
#endif
  }
  void reduce_slice(const float* src_slot, float* dst_slot, uint32_t fmode, size_t lo, size_t hi) const {
    if (lo >= hi) return;
    if (fmode == 2u) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
      if (use_f16c) {
        host_reduce_fp16_to_fp32_f16c_range(src_slot, stride, world, lo, hi, dst_slot);
        return;
      }
#endif
      for (size_t i = lo; i < hi; ++i) {
        float acc = 0.f;
        for (int p = 0; p < world; ++p)
          acc += s7_f16_to_f32_scalar(reinterpret_cast<const uint16_t*>(src_slot + static_cast<size_t>(p) * stride)[i]);
        dst_slot[i] = acc;
      }
    } else if (fmode == 1u) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
      if (use_f16c) {
        host_reduce_fp16_f16c_range(src_slot, stride, world, lo, hi, dst_slot);
        return;
      }
#endif
      uint16_t* out16 = reinterpret_cast<uint16_t*>(dst_slot);
      for (size_t i = lo; i < hi; ++i) {
        float acc = 0.f;
        for (int p = 0; p < world; ++p)
          acc += s7_f16_to_f32_scalar(reinterpret_cast<const uint16_t*>(src_slot + static_cast<size_t>(p) * stride)[i]);
        out16[i] = s7_f32_to_f16_scalar(acc);
      }
    } else {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
      if (use_avx2) {
        host_reduce_fp32_avx2(src_slot + lo, stride, world, hi - lo, dst_slot + lo);
        return;
      }
#endif
      for (size_t i = lo; i < hi; ++i) {
        float acc = src_slot[i];
        for (int p = 1; p < world; ++p) acc += src_slot[static_cast<size_t>(p) * stride + i];
        dst_slot[i] = acc;
      }
    }
  }
  void run_worker(int wi) {
    if (!local_cpus.empty()) {
      // Pick from upper half of local_cpulist (e.g. SMT siblings or spare local cores) so all 4 threads stay in GPU's L3!
      const int base = static_cast<int>(local_cpus.size()) >= n_threads
                           ? static_cast<int>(local_cpus.size()) - n_threads
                           : 0;
      pin_current_thread_cpus(local_cpus, base + wi);
    }
    uint64_t seen_gen = 0;
    uint64_t idle_spins = 0;
    while (!stop.load(std::memory_order_relaxed)) {
      const uint64_t g = job_gen.load(std::memory_order_acquire);
      if (g == seen_gen) {
        if (++idle_spins < 2000000ull) cpu_pause();
        else std::this_thread::sleep_for(std::chrono::microseconds(50));
        continue;
      }
      idle_spins = 0;
      seen_gen = g;
      const size_t n_elems = job.n_elems;
      const size_t chunk = ((n_elems + static_cast<size_t>(n_threads) - 1) / static_cast<size_t>(n_threads) + 7ull) & ~7ull;
      const size_t lo = std::min(n_elems, static_cast<size_t>(wi) * chunk);
      const size_t hi = std::min(n_elems, lo + chunk);
      reduce_slice(job.src, job.dst, job.fmode, lo, hi);
      done_cnt.fetch_add(1, std::memory_order_release);
    }
  }
  void run() {
    if (!local_cpus.empty()) {
      const int base = static_cast<int>(local_cpus.size()) >= n_threads
                           ? static_cast<int>(local_cpus.size()) - n_threads
                           : 0;
      pin_current_thread_cpus(local_cpus, base);
    }
    uint64_t last_done[kTpPushSlots] = {};
    int hint = 0;
    uint64_t idle_spins = 0;
    uint64_t cur_gen = 0;
    while (!stop.load(std::memory_order_relaxed)) {
      int found = -1;
      uint64_t pkt = 0;
      for (int off = 0; off < kTpPushSlots; ++off) {
        const int sl = (hint + off) & (kTpPushSlots - 1);
        const uint64_t f0 = h_in_flag[(static_cast<size_t>(sl) * world + 0) * kFlagStride64];
        if (f0 != 0ull && f0 != last_done[sl]) {
          found = sl;
          pkt = f0;
          break;
        }
      }
      if (found < 0) {
        if (++idle_spins < 2000000ull) cpu_pause();
        else std::this_thread::sleep_for(std::chrono::microseconds(50));
        continue;
      }
      idle_spins = 0;
      bool ready = true;
      for (int p = 1; p < world; ++p) {
        while (h_in_flag[(static_cast<size_t>(found) * world + p) * kFlagStride64] != pkt) {
          if (stop.load(std::memory_order_relaxed)) { ready = false; break; }
          cpu_pause();
        }
        if (!ready) break;
      }
      if (!ready) break;
      std::atomic_thread_fence(std::memory_order_acquire);
      const size_t n_elems = static_cast<size_t>(pkt & 0x1FFFFFull) * 4;
      const uint32_t fmode = static_cast<uint32_t>((pkt >> 21) & 3ull);
      const float* src_slot = h_in + static_cast<size_t>(found) * static_cast<size_t>(world) * stride;
      float* dst_slot = h_out + static_cast<size_t>(found) * stride;
      if (n_elems > 0 && n_elems <= stride) {
        if (n_threads > 1 && n_elems >= 10240ull) {
          job.src = src_slot;
          job.dst = dst_slot;
          job.n_elems = n_elems;
          job.fmode = fmode;
          done_cnt.store(0, std::memory_order_relaxed);
          job_gen.store(++cur_gen, std::memory_order_release);
          const size_t chunk = ((n_elems + static_cast<size_t>(n_threads) - 1) / static_cast<size_t>(n_threads) + 7ull) & ~7ull;
          reduce_slice(src_slot, dst_slot, fmode, 0, std::min(n_elems, chunk));
          const int need = n_threads - 1;
          while (done_cnt.load(std::memory_order_acquire) < need) {
            if (stop.load(std::memory_order_relaxed)) break;
            cpu_pause();
          }
        } else {
          reduce_slice(src_slot, dst_slot, fmode, 0, n_elems);
        }
      }
      std::atomic_thread_fence(std::memory_order_release);
      h_out_flag[static_cast<size_t>(found) * kFlagStride64] = pkt;
      last_done[found] = pkt;
      hint = (found + 1) & (kTpPushSlots - 1);
    }
  }
};

struct Stage {
  std::shared_ptr<multi::PeerLifetime> lifetime;
  std::shared_ptr<multi::PeerBinding> incoming, outgoing;
  std::vector<std::shared_ptr<multi::PeerBinding>> peer_bindings;
  cudaStream_t pp_stream = nullptr;  // Engine-owned main stream survives S7 release; S4 owns its own stream lifetime
  std::vector<void*> probe_allocs;  // failed/partial check_link allocations; release only after peer drain
  int k = 0, n = 1;
  int rows_cap = 40;
  int grid = 16;                       // CTAs of the receive / send kernels
  size_t slot_floats = 0;              // rows_cap x HCH
  float* inbox = nullptr;              // [2][slot_floats] (stage K > 0), VRAM
  uint32_t* inflag = nullptr;          // [2 * kFlagStride]
  Inbox* inview = nullptr;             // device: where the receive kernel reads (VRAM inbox, or the host mailbox below)
  Inbox h_inview{};                    // host mirror of inview
  uint32_t* seen = nullptr;            // VRAM [2 * kFlagStride]: relay words of the host mailbox
  float* hbox = nullptr;               // incoming host mailbox (pinned, mapped, portable): [2][slot_floats] + flags
  uint32_t* hflag = nullptr;
  float* out_hbox = nullptr;           // outgoing broadcast host mailbox (Hybrid pp -> tp_ep): [2][slot_floats] + flags
  uint32_t* out_hflag = nullptr;
  bool host_link = false;              // this stage's incoming link is the host mailbox
  bool nvlink_clique = false;          // verified all-pairs direct NVLink + native atomic P2P across TP+EP group
  Link* link = nullptr;                // device (stage K < N-1)
  Link h_link{};                       // host mirror of link
  uint32_t* done_ctr = nullptr;        // device [2]
  bool tp_ep = false;
  bool pp_in = false;
  bool pp_out = false;
  bool pp_in_host_link = false;
  size_t pp_slot_floats = 0;
  int pp_grid = 16;
  bool tpep_published = false;
  int n_layers = 0;
  int H = 0;
  float* tpep_data = nullptr;          // [2][n_layers][rows_cap * H], VRAM
  uint32_t* tpep_flag = nullptr;       // [2 * n_layers * kFlagStride], VRAM
  uint32_t* tpep_seen = nullptr;       // [2 * n_layers * kFlagStride], VRAM
  uint32_t* tpep_ctr = nullptr;        // [2 * n_layers], VRAM
  TpEpView* tpep_view = nullptr;       // device TpEpView
  TpEpView h_tpep{};                   // host mirror of tpep_view
  float* tpep_hbox = nullptr;          // host mailbox fallback for TpEp
  uint32_t* tpep_hflag = nullptr;
  float* tp_push_data = nullptr;       // [kTpPushSlots][world][rows_cap * H], VRAM
  uint64_t* tp_push_flag = nullptr;    // [kTpPushSlots][world][kFlagStride64], VRAM
  uint64_t* tp_push_seen = nullptr;    // [kTpPushSlots * kFlagStride64], VRAM
  uint32_t* tp_push_ctr = nullptr;     // [kTpPushSlots], VRAM
  float* tp_ar_vram = nullptr;         // [rows_cap * H], VRAM (PCIe split AR staging)
  int ll8_rows_cap = 0;
  uint2* tp_ll8 = nullptr;             // [kTpPushSlots][world][ll8_rows_cap * H], VRAM (zero-fence LL8)
  uint2* tp_ll8_hbox = nullptr;        // host mailbox fallback for LL8
  float* tp_push_hbox = nullptr;       // host mailbox fallback for Direct PUSH
  uint64_t* tp_push_hflag = nullptr;
  float* tp_red_hbox = nullptr;        // shared host-L3 reduced output [kTpPushSlots][slot_floats]
  uint64_t* tp_red_hflag = nullptr;    // shared host-L3 done flags [kTpPushSlots][kFlagStride64]
  std::unique_ptr<HostL3Reducer> host_reducer;
  uint64_t* tp_logits_flag = nullptr;  // terminal rank [6][world][kFlagStride64], VRAM
  uint64_t* tp_logits_seen = nullptr;  // terminal rank [6 * kFlagStride64], VRAM
  uint4* tp_top1_buf = nullptr;        // terminal rank [4][world][kTop1RowsCap], VRAM (16 KB P2P)
  uint4* tp_top1_hbox = nullptr;       // terminal rank host-mailbox fallback [4][world][kTop1RowsCap]
  uint32_t* tp_logits_ctr = nullptr;   // sender rank [6], VRAM
  float* tp_logits_hbox = nullptr;     // terminal rank host mailbox [2][rows_cap * vocab]
  uint64_t* tp_logits_hflag = nullptr; // terminal rank host flags [6][world][kFlagStride64]
  int vocab = 0;
  unsigned long long* stamps = nullptr;      // pinned, mapped: the kernels write the window's stamps here
  unsigned long long* stamps_dev = nullptr;  // its device address
  multi::StageTimes acc;
};
std::mutex g_stages_mu;
std::vector<std::pair<const Engine::Impl*, Stage*>> g_stages;
Stage* stage_of(const Engine::Impl& e) {
  std::lock_guard<std::mutex> lk(g_stages_mu);
  for (auto& [k, v] : g_stages)
    if (k == &e) {
      if (v->lifetime->identity().engine != e.engine_id) fail("s7: stale engine address in stage registry");
      return v;
    }
  return nullptr;
}

bool tp_ep_active(const Engine::Impl& e) {
  Stage* s = stage_of(e);
  return s && s->tp_ep;
}

void tp_ep_plan_cells(Engine::Impl& e, const exec::WindowHeader* hdr, int layer, const int32_t* chosen,
                      uint64_t* cell_ptr, cudaStream_t st) {
  const uint32_t eb = static_cast<uint32_t>(e.L[static_cast<size_t>(layer)].blob);
  tp_ep_plan_kernel<<<1, 256, 0, st>>>(hdr, layer, chosen, e.d_vram_ptr, e.d_host_ptr, eb, e.D, cell_ptr, e.stats);
  e.ck();
}

void tp_ep_publish_partial(Engine::Impl& e, const exec::WindowHeader* hdr, int layer, int R, const uint64_t* cell_ptr,
                           const float* dbuf, const float* wts, cudaStream_t st) {
  (void)R;
  Stage* s = stage_of(e);
  if (!s || !s->tp_ep) fail("s7: tp_ep_publish_partial called on non-tp_ep engine");
  tp_ep_publish_partial_kernel<<<s->grid, 256, 0, st>>>(hdr, s->tpep_view, layer, cell_ptr, dbuf, wts, e.D, s->tpep_ctr);
  e.ck();
}

void tp_ep_reduce_combine(Engine::Impl& e, const exec::WindowHeader* hdr, int layer, int R, const float* sg,
                          const float* shared, const float* inj, float* hyper, cudaStream_t st) {
  (void)R;
  Stage* s = stage_of(e);
  if (!s || !s->tp_ep) fail("s7: tp_ep_reduce_combine called on non-tp_ep engine");
  tp_ep_reduce_combine_kernel<<<s->grid, 256, 0, st>>>(hdr, s->tpep_view, layer, sg, shared, inj, e.D, s->tpep_seen,
                                                       s->stamps_dev, hyper);
  e.ck();
}

inline bool tp_ll8_enabled(const Stage* s, int R) {
  static const int env = [] {
    const char* v = std::getenv("VX_TP_LL8");
    return (!v || !*v) ? -1 : (std::atoi(v) != 0 ? 1 : 0);
  }();
  if (!s || !s->tp_ll8 || R <= 0 || R > s->ll8_rows_cap) return false;
  if (env >= 0) return env != 0;
  // Auto: zero-fence LL8 on direct P2P/NVLink; 1-write shared-host Push+SS4 on PCIe host_mailbox
  return s->h_tpep.host == 0u;
}

inline bool tp_ll8_hcnorm_on() {
  static const int env = [] {
    const char* e = std::getenv("VX_LL8_HCNORM");
    return (e && *e) ? (e[0] != '0' ? 1 : 0) : 0;
  }();
  return env != 0;
}

inline bool tp_ll16_eager() {
  static const bool on = [] {
    if (const char* v = std::getenv("VX_TP_LL16_EAGER"); v && *v) return std::atoi(v) != 0;
    if (const char* v = std::getenv("VX_VTQ_LL16_EAGER"); v && *v) return std::atoi(v) != 0;
    return true;
  }();
  return on;
}

inline bool tp_ll16_enabled(const Stage* s, int R) {
  static const int env = [] {
    const char* v = std::getenv("VX_TP_LL16");
    return (!v || !*v) ? 0 : (std::atoi(v) != 0 ? 1 : 0);
  }();
  if (env == 0 || !tp_ll8_enabled(s, R)) return false;
  if (s->h_tpep.host != 0u || tp_ll8_hcnorm_on()) return false;
  // Verified all-pairs direct NVLink + native atomic P2P is strictly required (never enable 16B single-flag over PCIe P2P).
  if (!s->nvlink_clique) return false;
  if ((s->h_tpep.H & 1) != 0 || s->h_tpep.H < 6) return false;
  if ((reinterpret_cast<uintptr_t>(s->tp_ll8) & 15u) != 0u) return false;
  for (int p = 0; p < s->h_tpep.world; ++p) {
    if (s->h_tpep.peer_ll8[p] && (reinterpret_cast<uintptr_t>(s->h_tpep.peer_ll8[p]) & 15u) != 0u) return false;
  }
  return true;
}

inline int tp_push_grid(int R, int elems_per_row, bool host = false) {
  if (host) return 1;  // 1-CTA zero-atomic fast path minimizes PCIe __threadfence_system() contention!
  const size_t n4 = static_cast<size_t>(R) * static_cast<size_t>(elems_per_row) / 4;
  if (n4 <= 2560) return 1;  // R <= 4 for H=2560, R <= 31 for HC_down: single-CTA zero-atomic fast path
  return static_cast<int>(std::clamp<size_t>((n4 + 1023) / 1024, 2, 8));
}

void tp_push_allreduce_hc_down(Engine::Impl& e, const exec::WindowHeader* hdr, int sync_id, int R,
                               float* t320, int hc_rank, float* inj, int has_inject, cudaStream_t st) {
  Stage* s = stage_of(e);
  if (!s || !s->tp_ep) fail("s7: tp_push_allreduce_hc_down on non-tp_ep engine");
  if (R <= 0 || R > s->rows_cap) fail("s7: tp_push_allreduce_hc_down R={} exceeds rows_cap={}", R, s->rows_cap);
  const int row_len = hc_rank + (has_inject ? e.D.HC : 0);
  if (row_len > e.D.H) fail("s7: tp_push_allreduce_hc_down row_len={} exceeds H={}", row_len, e.D.H);
  if ((hc_rank & 3) != 0 || (has_inject && (e.D.HC & 3) != 0))
    fail("s7: tp_push_allreduce_hc_down requires hc_rank ({}) and HC ({}) divisible by 4", hc_rank, e.D.HC);
  if (tp_ll16_enabled(s, R) && row_len <= e.D.H) {
    const size_t n_pkts = (static_cast<size_t>(R) * static_cast<size_t>(row_len) + 2) / 3;
    const int g = static_cast<int>((n_pkts + 255) / 256);
    tp_ll16_allreduce_hc_down_kernel<<<g, 256, 0, st>>>(hdr, s->tpep_view, sync_id, t320, hc_rank, inj, has_inject, e.D, s->stamps_dev);
    e.ck();
    return;
  }
  if (tp_ll8_enabled(s, R) && row_len <= e.D.H) {
    const int g = static_cast<int>((static_cast<size_t>(R) * static_cast<size_t>(row_len) + 255) / 256);
    tp_ll8_allreduce_hc_down_kernel<<<g, 256, 0, st>>>(hdr, s->tpep_view, sync_id, t320, hc_rank, inj, has_inject, e.D, s->stamps_dev);
    e.ck();
    return;
  }
  const int g = tp_push_grid(R, row_len, s->h_tpep.host != 0u);
  tp_push_allreduce_hc_down_kernel<<<g, 256, 0, st>>>(
      hdr, s->tpep_view, sync_id, t320, hc_rank, inj, has_inject, e.D, s->tp_push_ctr, s->tp_push_seen, s->stamps_dev);
  e.ck();
}

void tp_push_allreduce_hc_mix(Engine::Impl& e, const exec::WindowHeader* hdr, int sync_id, int R,
                              const float* mw, const float* normed, int s_local, float* mixed, cudaStream_t st) {
  Stage* s = stage_of(e);
  if (!s || !s->tp_ep) fail("s7: tp_push_allreduce_hc_mix on non-tp_ep engine");
  if (R <= 0 || R > s->rows_cap) fail("s7: tp_push_allreduce_hc_mix R={} exceeds rows_cap={}", R, s->rows_cap);
  if (tp_ll16_enabled(s, R)) {
    const size_t n_pkts = (static_cast<size_t>(R) * static_cast<size_t>(e.D.H) + 2) / 3;
    const int g = static_cast<int>((n_pkts + 255) / 256);
    tp_ll16_allreduce_hc_mix_kernel<<<g, 256, 0, st>>>(hdr, s->tpep_view, sync_id, mw, normed, s_local, e.D, s->stamps_dev, mixed);
    e.ck();
    return;
  }
  if (tp_ll8_enabled(s, R)) {
    const int g = static_cast<int>((static_cast<size_t>(R) * static_cast<size_t>(e.D.H) + 255) / 256);
    tp_ll8_allreduce_hc_mix_kernel<<<g, 256, 0, st>>>(hdr, s->tpep_view, sync_id, mw, normed, s_local, e.D, s->stamps_dev, mixed);
    e.ck();
    return;
  }
  const int g = tp_push_grid(R, e.D.H, s->h_tpep.host != 0u);
  tp_push_allreduce_hc_mix_kernel<<<g, 256, 0, st>>>(
      hdr, s->tpep_view, sync_id, mw, normed, s_local, e.D, s->tp_push_ctr, s->tp_push_seen, s->stamps_dev, mixed);
  e.ck();
}

void tp_push_allreduce_inject(Engine::Impl& e, const exec::WindowHeader* hdr, int sync_id, int R,
                              const float* ybuf, const float* inj, float* hyper, cudaStream_t st) {
  Stage* s = stage_of(e);
  if (!s || !s->tp_ep) fail("s7: tp_push_allreduce_inject on non-tp_ep engine");
  if (R <= 0 || R > s->rows_cap) fail("s7: tp_push_allreduce_inject R={} exceeds rows_cap={}", R, s->rows_cap);
  if (tp_ll16_enabled(s, R)) {
    const size_t n_pkts = (static_cast<size_t>(R) * static_cast<size_t>(e.D.H) + 2) / 3;
    const int g = static_cast<int>((n_pkts + 255) / 256);
    tp_ll16_allreduce_inject_kernel<<<g, 256, 0, st>>>(hdr, s->tpep_view, sync_id, ybuf, inj, e.D, s->stamps_dev, hyper);
    e.ck();
    return;
  }
  if (tp_ll8_enabled(s, R)) {
    const int g = static_cast<int>((static_cast<size_t>(R) * static_cast<size_t>(e.D.H) + 255) / 256);
    tp_ll8_allreduce_inject_kernel<<<g, 256, 0, st>>>(hdr, s->tpep_view, sync_id, ybuf, inj, e.D, s->stamps_dev, hyper);
    e.ck();
    return;
  }
  static const int pcie_msm_min_r = [] {
    const char* v = std::getenv("VX_PCIE_MULTI_SM_MIN_R");
    return (v && *v) ? std::atoi(v) : 1;
  }();
  if (s->h_tpep.host != 0u && s->tp_ar_vram && R >= 1 && R <= s->rows_cap && (e.D.H % 4) == 0) {
    const unsigned bpr = static_cast<unsigned>(((e.D.H >> 2) + 63) / 64);
    if ((s->h_tpep.host & 4u) != 0u && R >= pcie_msm_min_r) {
      tp_pcie_push_ybuf_kernel<<<dim3(bpr, static_cast<unsigned>(R)), 64, 0, st>>>(hdr, s->tpep_view, sync_id, ybuf);
      tp_pcie_sync_1warp_kernel<<<1, 32, 0, st>>>(hdr, s->tpep_view, sync_id, s->stamps_dev);
      tp_pcie_pull_inject_kernel<<<dim3(bpr, static_cast<unsigned>(R)), 64, 0, st>>>(hdr, s->tpep_view, sync_id, inj, e.D, hyper);
    } else {
      tp_pcie_ar_1cta_kernel<<<1, 256, 0, st>>>(
          hdr, s->tpep_view, sync_id, ybuf, s->tp_ar_vram, s->tp_push_ctr, s->tp_push_seen, s->stamps_dev);
      tp_local_inject_kernel<<<dim3(bpr, static_cast<unsigned>(R)), 64, 0, st>>>(hdr, s->tp_ar_vram, inj, e.D, hyper);
    }
    e.ck();
    return;
  }
  const int g = tp_push_grid(R, e.D.H, s->h_tpep.host != 0u);
  tp_push_allreduce_inject_kernel<<<g, 256, 0, st>>>(
      hdr, s->tpep_view, sync_id, ybuf, inj, e.D, s->tp_push_ctr, s->tp_push_seen, s->stamps_dev, hyper);
  e.ck();
}

void tp_push_allreduce_moe_inject(Engine::Impl& e, const exec::WindowHeader* hdr, int sync_id, int R,
                                  const uint64_t* cell_ptr, const float* dbuf, const float* wts,
                                  const float* sg, const float* shared, int sh_sharded, const float* inj,
                                  float* hyper, cudaStream_t st) {
  Stage* s = stage_of(e);
  if (!s || !s->tp_ep) fail("s7: tp_push_allreduce_moe_inject on non-tp_ep engine");
  if (R <= 0 || R > s->rows_cap) fail("s7: tp_push_allreduce_moe_inject R={} exceeds rows_cap={}", R, s->rows_cap);
  if (tp_ll16_enabled(s, R)) {
    const size_t n_pkts = (static_cast<size_t>(R) * static_cast<size_t>(e.D.H) + 2) / 3;
    const int g = static_cast<int>((n_pkts + 255) / 256);
    tp_ll16_allreduce_moe_inject_kernel<<<g, 256, 0, st>>>(
        hdr, s->tpep_view, sync_id, cell_ptr, dbuf, wts, sg, shared, sh_sharded, inj, e.D, s->stamps_dev, hyper);
    e.ck();
    return;
  }
  if (tp_ll8_enabled(s, R)) {
    const int g = static_cast<int>((static_cast<size_t>(R) * static_cast<size_t>(e.D.H) + 255) / 256);
    tp_ll8_allreduce_moe_inject_kernel<<<g, 256, 0, st>>>(
        hdr, s->tpep_view, sync_id, cell_ptr, dbuf, wts, sg, shared, sh_sharded, inj, e.D, s->stamps_dev, hyper);
    e.ck();
    return;
  }
  static const int pcie_msm_min_r = [] {
    const char* v = std::getenv("VX_PCIE_MULTI_SM_MIN_R");
    return (v && *v) ? std::atoi(v) : 1;
  }();
  if (s->h_tpep.host != 0u && s->tp_ar_vram && R >= 1 && R <= s->rows_cap && (e.D.H % 4) == 0) {
    const unsigned bpr = static_cast<unsigned>(((e.D.H >> 2) + 63) / 64);
    if ((s->h_tpep.host & 4u) != 0u && sh_sharded != 0 && R >= pcie_msm_min_r) {
      tp_pcie_moe_combine_push_kernel<<<dim3(bpr, static_cast<unsigned>(R)), 64, 0, st>>>(
          hdr, s->tpep_view, sync_id, cell_ptr, dbuf, wts, sg, shared, sh_sharded, e.D.n_used);
      tp_pcie_sync_1warp_kernel<<<1, 32, 0, st>>>(hdr, s->tpep_view, sync_id, s->stamps_dev);
      tp_pcie_pull_inject_kernel<<<dim3(bpr, static_cast<unsigned>(R)), 64, 0, st>>>(hdr, s->tpep_view, sync_id, inj, e.D, hyper);
    } else {
      const int include_sh = (sh_sharded != 0 || s->h_tpep.rank == 0) ? 1 : 0;
      tp_local_moe_combine_kernel<<<dim3(bpr, static_cast<unsigned>(R)), 64, 0, st>>>(
          hdr, cell_ptr, dbuf, wts, sg, shared, include_sh, e.D.n_used, e.D.H, s->tp_ar_vram);
      tp_pcie_ar_1cta_kernel<<<1, 256, 0, st>>>(
          hdr, s->tpep_view, sync_id, s->tp_ar_vram, s->tp_ar_vram, s->tp_push_ctr, s->tp_push_seen, s->stamps_dev);
      tp_local_inject_kernel<<<dim3(bpr, static_cast<unsigned>(R)), 64, 0, st>>>(hdr, s->tp_ar_vram, inj, e.D, hyper);
    }
    e.ck();
    return;
  }
  const int g = tp_push_grid(R, e.D.H, s->h_tpep.host != 0u);
  tp_push_allreduce_moe_inject_kernel<<<g, 256, 0, st>>>(
      hdr, s->tpep_view, sync_id, cell_ptr, dbuf, wts, sg, shared, sh_sharded, inj, e.D,
      s->tp_push_ctr, s->tp_push_seen, s->stamps_dev, hyper);
  e.ck();
}


inline bool ss4_ll8_view_ready(const Stage* s) {
  return s != nullptr && (s->h_tpep.world == 2 || s->h_tpep.world == 4) && s->ll8_rows_cap > 0 && s->tpep_view != nullptr;
}

bool tp_push_allreduce_inject_hcnorm(Engine::Impl& e, const exec::WindowHeader* hdr, int sync_id, int R,
                                     const float* ybuf, const float* inj, float* hyper,
                                     const float* next_nw, float* rr_out, float* xn, int ldn, cudaStream_t st,
                                     bool ss4_mode) {
  Stage* s = stage_of(e);
  if (!s || !s->tp_ep) fail("s7: tp_push_allreduce_inject_hcnorm on non-tp_ep engine");
  if (R <= 0 || R > s->rows_cap) fail("s7: tp_push_allreduce_inject_hcnorm R={} exceeds rows_cap={}", R, s->rows_cap);
  if (ss4_mode) {
    if (vx::kern::dense::p15::ss4_on() && tp_ll8_enabled(s, R) && next_nw && xn &&
        (e.D.H == 2560 || e.D.H == 2048) && e.D.HC == 4 && R >= 1 && R <= 16 && ss4_ll8_view_ready(s)) {
      const int ss_slot = vx::kern::dense::tc2_slot(st);
      const bool w2 = (s->h_tpep.world == 2);
      if (tp_ll16_enabled(s, R)) {
        const bool eager = !w2 && s->nvlink_clique && tp_ll16_eager();
        if (e.D.H == 2048) {
          if (w2) tp_ll16_allreduce_inject_ss4_kernel<2048, 2><<<8 * R, 256, 0, st>>>(hdr, s->tpep_view, sync_id, ybuf, inj, s->stamps_dev, hyper, next_nw, xn, ss_slot);
          else if (eager) tp_ll16_allreduce_inject_ss4_kernel<2048, 4, true><<<8 * R, 256, 0, st>>>(hdr, s->tpep_view, sync_id, ybuf, inj, s->stamps_dev, hyper, next_nw, xn, ss_slot);
          else tp_ll16_allreduce_inject_ss4_kernel<2048, 4><<<8 * R, 256, 0, st>>>(hdr, s->tpep_view, sync_id, ybuf, inj, s->stamps_dev, hyper, next_nw, xn, ss_slot);
        } else {
          if (w2) tp_ll16_allreduce_inject_ss4_kernel<2560, 2><<<10 * R, 256, 0, st>>>(hdr, s->tpep_view, sync_id, ybuf, inj, s->stamps_dev, hyper, next_nw, xn, ss_slot);
          else if (eager) tp_ll16_allreduce_inject_ss4_kernel<2560, 4, true><<<10 * R, 256, 0, st>>>(hdr, s->tpep_view, sync_id, ybuf, inj, s->stamps_dev, hyper, next_nw, xn, ss_slot);
          else tp_ll16_allreduce_inject_ss4_kernel<2560, 4><<<10 * R, 256, 0, st>>>(hdr, s->tpep_view, sync_id, ybuf, inj, s->stamps_dev, hyper, next_nw, xn, ss_slot);
        }
      } else if (w2) {
        if (e.D.H == 2048) {
          tp_ll8_allreduce_inject_ss4_kernel<2048, 2><<<8 * R, 256, 0, st>>>(
              hdr, s->tpep_view, sync_id, ybuf, inj, s->stamps_dev, hyper, next_nw, xn, ss_slot);
        } else {
          tp_ll8_allreduce_inject_ss4_kernel<2560, 2><<<10 * R, 256, 0, st>>>(
              hdr, s->tpep_view, sync_id, ybuf, inj, s->stamps_dev, hyper, next_nw, xn, ss_slot);
        }
      } else if (e.D.H == 2048) {
        tp_ll8_allreduce_inject_ss4_kernel<2048, 4><<<8 * R, 256, 0, st>>>(
            hdr, s->tpep_view, sync_id, ybuf, inj, s->stamps_dev, hyper, next_nw, xn, ss_slot);
      } else {
        tp_ll8_allreduce_inject_ss4_kernel<2560, 4><<<10 * R, 256, 0, st>>>(
            hdr, s->tpep_view, sync_id, ybuf, inj, s->stamps_dev, hyper, next_nw, xn, ss_slot);
      }
      e.ck();
      return true;
    }
    static const int pcie_msm_min_r = [] {
      const char* v = std::getenv("VX_PCIE_MULTI_SM_MIN_R");
      return (v && *v) ? std::atoi(v) : 1;
    }();
    if (vx::kern::dense::p15::ss4_on() && s->h_tpep.host != 0u && s->tp_ar_vram && next_nw && xn &&
        (e.D.H == 2560 || e.D.H == 2048) && e.D.HC == 4 && R >= 1 && R <= 16 && R <= s->rows_cap) {
      const int ss_slot = vx::kern::dense::tc2_slot(st);
      const int c_blks = e.D.H / 256;
      if ((s->h_tpep.host & 4u) != 0u && R >= pcie_msm_min_r) {
        tp_pcie_push_ybuf_kernel<<<dim3(static_cast<unsigned>(c_blks), static_cast<unsigned>(R)), 64, 0, st>>>(
            hdr, s->tpep_view, sync_id, ybuf);
        tp_pcie_sync_1warp_kernel<<<1, 32, 0, st>>>(hdr, s->tpep_view, sync_id, s->stamps_dev);
        if (e.D.H == 2048)
          tp_pcie_pull_inject_ss4_kernel<2048><<<8 * R, 256, 0, st>>>(hdr, s->tpep_view, sync_id, inj, hyper, next_nw, xn, ss_slot);
        else
          tp_pcie_pull_inject_ss4_kernel<2560><<<10 * R, 256, 0, st>>>(hdr, s->tpep_view, sync_id, inj, hyper, next_nw, xn, ss_slot);
      } else {
        tp_pcie_ar_1cta_kernel<<<1, 256, 0, st>>>(
            hdr, s->tpep_view, sync_id, ybuf, s->tp_ar_vram, s->tp_push_ctr, s->tp_push_seen, s->stamps_dev);
        if (e.D.H == 2048)
          tp_local_inject_ss4_kernel<2048><<<8 * R, 256, 0, st>>>(hdr, s->tp_ar_vram, inj, hyper, next_nw, xn, ss_slot);
        else
          tp_local_inject_ss4_kernel<2560><<<10 * R, 256, 0, st>>>(hdr, s->tp_ar_vram, inj, hyper, next_nw, xn, ss_slot);
      }
      e.ck();
      return true;
    }
    tp_push_allreduce_inject(e, hdr, sync_id, R, ybuf, inj, hyper, st);
    return false;
  }
  if (tp_ll8_hcnorm_on() && tp_ll8_enabled(s, R) && next_nw && e.D.H == 2560 && e.D.HC == 4 && R >= 1 && R <= 8) {
    const int hc_slot = vx::kern::dense::tc2_slot(st);
    tp_ll8_allreduce_inject_hcnorm_kernel<<<dim3(4, static_cast<unsigned>(R)), 256, 0, st>>>(
        hdr, s->tpep_view, sync_id, ybuf, inj, next_nw, e.D, s->stamps_dev, hyper, rr_out, xn, ldn, hc_slot);
    e.ck();
    return true;
  }
  tp_push_allreduce_inject(e, hdr, sync_id, R, ybuf, inj, hyper, st);
  return false;
}

bool tp_push_allreduce_moe_inject_hcnorm(Engine::Impl& e, const exec::WindowHeader* hdr, int sync_id, int R,
                                         const uint64_t* cell_ptr, const float* dbuf, const float* wts,
                                         const float* sg, const float* shared, int sh_sharded, const float* inj,
                                         float* hyper, const float* next_nw, float* rr_out, float* xn, int ldn,
                                         cudaStream_t st, bool ss4_mode) {
  Stage* s = stage_of(e);
  if (!s || !s->tp_ep) fail("s7: tp_push_allreduce_moe_inject_hcnorm on non-tp_ep engine");
  if (R <= 0 || R > s->rows_cap) fail("s7: tp_push_allreduce_moe_inject_hcnorm R={} exceeds rows_cap={}", R, s->rows_cap);
  if (ss4_mode) {
    if (vx::kern::dense::p15::ss4_on() && tp_ll8_enabled(s, R) && next_nw && xn &&
        (e.D.H == 2560 || e.D.H == 2048) && e.D.HC == 4 && R >= 1 && R <= 16 && ss4_ll8_view_ready(s)) {
      const int ss_slot = vx::kern::dense::tc2_slot(st);
      const bool w2 = (s->h_tpep.world == 2);
      if (tp_ll16_enabled(s, R)) {
        const bool eager = !w2 && s->nvlink_clique && tp_ll16_eager();
        if (e.D.H == 2048) {
          if (w2) tp_ll16_allreduce_moe_inject_ss4_kernel<2048, 2><<<8 * R, 256, 0, st>>>(hdr, s->tpep_view, sync_id, cell_ptr, dbuf, wts, sg, shared, sh_sharded, inj, e.D.n_used, s->stamps_dev, hyper, next_nw, xn, ss_slot);
          else if (eager) tp_ll16_allreduce_moe_inject_ss4_kernel<2048, 4, true><<<8 * R, 256, 0, st>>>(hdr, s->tpep_view, sync_id, cell_ptr, dbuf, wts, sg, shared, sh_sharded, inj, e.D.n_used, s->stamps_dev, hyper, next_nw, xn, ss_slot);
          else tp_ll16_allreduce_moe_inject_ss4_kernel<2048, 4><<<8 * R, 256, 0, st>>>(hdr, s->tpep_view, sync_id, cell_ptr, dbuf, wts, sg, shared, sh_sharded, inj, e.D.n_used, s->stamps_dev, hyper, next_nw, xn, ss_slot);
        } else {
          if (w2) tp_ll16_allreduce_moe_inject_ss4_kernel<2560, 2><<<10 * R, 256, 0, st>>>(hdr, s->tpep_view, sync_id, cell_ptr, dbuf, wts, sg, shared, sh_sharded, inj, e.D.n_used, s->stamps_dev, hyper, next_nw, xn, ss_slot);
          else if (eager) tp_ll16_allreduce_moe_inject_ss4_kernel<2560, 4, true><<<10 * R, 256, 0, st>>>(hdr, s->tpep_view, sync_id, cell_ptr, dbuf, wts, sg, shared, sh_sharded, inj, e.D.n_used, s->stamps_dev, hyper, next_nw, xn, ss_slot);
          else tp_ll16_allreduce_moe_inject_ss4_kernel<2560, 4><<<10 * R, 256, 0, st>>>(hdr, s->tpep_view, sync_id, cell_ptr, dbuf, wts, sg, shared, sh_sharded, inj, e.D.n_used, s->stamps_dev, hyper, next_nw, xn, ss_slot);
        }
      } else if (w2) {
        if (e.D.H == 2048) {
          tp_ll8_allreduce_moe_inject_ss4_kernel<2048, 2><<<8 * R, 256, 0, st>>>(
              hdr, s->tpep_view, sync_id, cell_ptr, dbuf, wts, sg, shared, sh_sharded, inj, e.D.n_used,
              s->stamps_dev, hyper, next_nw, xn, ss_slot);
        } else {
          tp_ll8_allreduce_moe_inject_ss4_kernel<2560, 2><<<10 * R, 256, 0, st>>>(
              hdr, s->tpep_view, sync_id, cell_ptr, dbuf, wts, sg, shared, sh_sharded, inj, e.D.n_used,
              s->stamps_dev, hyper, next_nw, xn, ss_slot);
        }
      } else if (e.D.H == 2048) {
        tp_ll8_allreduce_moe_inject_ss4_kernel<2048, 4><<<8 * R, 256, 0, st>>>(
            hdr, s->tpep_view, sync_id, cell_ptr, dbuf, wts, sg, shared, sh_sharded, inj, e.D.n_used,
            s->stamps_dev, hyper, next_nw, xn, ss_slot);
      } else {
        tp_ll8_allreduce_moe_inject_ss4_kernel<2560, 4><<<10 * R, 256, 0, st>>>(
            hdr, s->tpep_view, sync_id, cell_ptr, dbuf, wts, sg, shared, sh_sharded, inj, e.D.n_used,
            s->stamps_dev, hyper, next_nw, xn, ss_slot);
      }
      e.ck();
      return true;
    }
    static const int pcie_msm_min_r = [] {
      const char* v = std::getenv("VX_PCIE_MULTI_SM_MIN_R");
      return (v && *v) ? std::atoi(v) : 1;
    }();
    if (vx::kern::dense::p15::ss4_on() && s->h_tpep.host != 0u && s->tp_ar_vram && next_nw && xn &&
        (e.D.H == 2560 || e.D.H == 2048) && e.D.HC == 4 && R >= 1 && R <= 16 && R <= s->rows_cap) {
      const int ss_slot = vx::kern::dense::tc2_slot(st);
      const unsigned bpr = static_cast<unsigned>(((e.D.H >> 2) + 63) / 64);
      if ((s->h_tpep.host & 4u) != 0u && sh_sharded != 0 && R >= pcie_msm_min_r) {
        tp_pcie_moe_combine_push_kernel<<<dim3(bpr, static_cast<unsigned>(R)), 64, 0, st>>>(
            hdr, s->tpep_view, sync_id, cell_ptr, dbuf, wts, sg, shared, sh_sharded, e.D.n_used);
        tp_pcie_sync_1warp_kernel<<<1, 32, 0, st>>>(hdr, s->tpep_view, sync_id, s->stamps_dev);
        if (e.D.H == 2048)
          tp_pcie_pull_inject_ss4_kernel<2048><<<8 * R, 256, 0, st>>>(hdr, s->tpep_view, sync_id, inj, hyper, next_nw, xn, ss_slot);
        else
          tp_pcie_pull_inject_ss4_kernel<2560><<<10 * R, 256, 0, st>>>(hdr, s->tpep_view, sync_id, inj, hyper, next_nw, xn, ss_slot);
      } else {
        const int include_sh = (sh_sharded != 0 || s->h_tpep.rank == 0) ? 1 : 0;
        tp_local_moe_combine_kernel<<<dim3(bpr, static_cast<unsigned>(R)), 64, 0, st>>>(
            hdr, cell_ptr, dbuf, wts, sg, shared, include_sh, e.D.n_used, e.D.H, s->tp_ar_vram);
        tp_pcie_ar_1cta_kernel<<<1, 256, 0, st>>>(
            hdr, s->tpep_view, sync_id, s->tp_ar_vram, s->tp_ar_vram, s->tp_push_ctr, s->tp_push_seen, s->stamps_dev);
        if (e.D.H == 2048)
          tp_local_inject_ss4_kernel<2048><<<8 * R, 256, 0, st>>>(hdr, s->tp_ar_vram, inj, hyper, next_nw, xn, ss_slot);
        else
          tp_local_inject_ss4_kernel<2560><<<10 * R, 256, 0, st>>>(hdr, s->tp_ar_vram, inj, hyper, next_nw, xn, ss_slot);
      }
      e.ck();
      return true;
    }
    tp_push_allreduce_moe_inject(e, hdr, sync_id, R, cell_ptr, dbuf, wts, sg, shared, sh_sharded, inj, hyper, st);
    return false;
  }
  if (tp_ll8_hcnorm_on() && tp_ll8_enabled(s, R) && next_nw && e.D.H == 2560 && e.D.HC == 4 && R >= 1 && R <= 8) {
    const int hc_slot = vx::kern::dense::tc2_slot(st);
    tp_ll8_allreduce_moe_inject_hcnorm_kernel<<<dim3(4, static_cast<unsigned>(R)), 256, 0, st>>>(
        hdr, s->tpep_view, sync_id, cell_ptr, dbuf, wts, sg, shared, sh_sharded, inj, next_nw, e.D, s->stamps_dev,
        hyper, rr_out, xn, ldn, hc_slot);
    e.ck();
    return true;
  }
  tp_push_allreduce_moe_inject(e, hdr, sync_id, R, cell_ptr, dbuf, wts, sg, shared, sh_sharded, inj, hyper, st);
  return false;
}

void tp_push_gather_logits(Engine::Impl& e, const exec::WindowHeader* hdr, int sync_id, int R,
                           const float* logits_local, int head_off, int head_nrows, int vocab,
                           float* dst_logits, int use_s2, cudaStream_t st) {
  Stage* s = stage_of(e);
  if (!s || !s->tp_ep) fail("s7: tp_push_gather_logits on non-tp_ep engine");
  if (R <= 0 || R > s->rows_cap) fail("s7: tp_push_gather_logits R={} exceeds rows_cap={}", R, s->rows_cap);
  const size_t n4 = static_cast<size_t>(R) * static_cast<size_t>(head_nrows) / 4;
  const int g = static_cast<int>(std::clamp<size_t>((n4 + 1023) / 1024, 1, 16));
  if (s->k < s->n - 1) {
    tp_push_logits_kernel<<<g, 256, 0, st>>>(
        hdr, s->tpep_view, sync_id, logits_local, head_off, head_nrows, vocab, use_s2, s->tp_logits_ctr);
  } else {
    tp_wait_logits_kernel<<<g, 256, 0, st>>>(
        hdr, s->tpep_view, sync_id, logits_local, head_off, head_nrows, vocab, dst_logits, s->tp_logits_seen, s->stamps_dev);
  }
  e.ck();
}

bool tp_mtp_top1_supported(const Engine::Impl& e) {
  static const bool on = [] {
    const char* ev = std::getenv("VX_TP_MTP_TOP1");
    return !(ev && *ev && ev[0] == '0');
  }();
  if (!on) return false;
  Stage* s = stage_of(e);
  return s && s->tp_ep;
}

bool tp_main_argmax_supported(const Engine::Impl& e) {
  static const bool on = [] {
    const char* ev = std::getenv("VX_TP_MAIN_ARGMAX");
    return !(ev && *ev && ev[0] == '0');
  }();
  if (!on) return false;
  Stage* s = stage_of(e);
  return s && s->tp_ep;
}

void tp_push_mtp_top1(Engine::Impl& e, const exec::WindowHeader* hdr, int sync_id, int R,
                      const float* logits_local, int head_off, int head_nrows, const int32_t* vocab_ids,
                      int32_t* out_tok, float* out_p, cudaStream_t st) {
  Stage* s = stage_of(e);
  if (!s || !s->tp_ep) fail("s7: tp_push_mtp_top1 on non-tp_ep engine");
  if (R <= 0 || R > kTop1RowsCap) fail("s7: tp_push_mtp_top1 R={} outside [1, {}]", R, kTop1RowsCap);
  tp_mtp_top1_kernel<<<R, 1024, 0, st>>>(
      hdr, s->tpep_view, sync_id, logits_local, head_off, head_nrows, vocab_ids, out_tok, out_p,
      s->tp_logits_ctr, s->stamps_dev);
  e.ck();
}

void tp_push_main_argmax(Engine::Impl& e, const exec::WindowHeader* hdr, int sync_id, int R,
                         const float* logits_local, int head_off, int head_nrows,
                         float* am_v, int32_t* am_i, int32_t* d_out, float* d_maxv, cudaStream_t st) {
  Stage* s = stage_of(e);
  if (!s || !s->tp_ep) fail("s7: tp_push_main_argmax on non-tp_ep engine");
  if (R <= 0 || R > kTop1RowsCap) fail("s7: tp_push_main_argmax R={} outside [1, {}]", R, kTop1RowsCap);
  constexpr int kParts = 16;
  tp_main_argmax_part_kernel<<<dim3(kParts, R), 256, 0, st>>>(hdr, logits_local, head_off, head_nrows, am_v, am_i);
  e.ck();
  tp_main_argmax_merge_kernel<<<R, 32, 0, st>>>(
      hdr, s->tpep_view, sync_id, am_v, am_i, kParts, d_out, d_maxv, s->tp_logits_ctr, s->stamps_dev);
  e.ck();
}

bool tp_ep_moe_step(Engine::Impl& e, int l, int R, bool timed, cudaStream_t s, void*) {
  if (!tp_ep_active(e)) return false;
  const LayerW& w = e.L[static_cast<size_t>(l)];
  const int s0 = e.stamp_base(l);
  const int fs = w.gate_sh.nrows;
  static const int sh_at = [] {
    const char* ev = std::getenv("VX_TP_SH_AT");
    return (ev && *ev) ? std::atoi(ev) : 0;
  }();
  const bool sh_ovl = e.tp_dense_active && e.tp_sh_st != nullptr;
  auto fork_sh = [&] {
    VX_CK(cudaEventRecord(e.tp_ev0, s));
    VX_CK(cudaStreamWaitEvent(e.tp_sh_st, e.tp_ev0, 0));
    e.on_tp_side([&] {
      e.launch_moe_shared_work(w, fs, R, true);
      VX_CK(cudaEventRecord(e.tp_ev1, e.tp_sh_st));
    });
  };
  if (sh_ovl && sh_at == 0) fork_sh();
  const int C_s1 = R * e.D.n_used;
  const int ep_n = e.tp_ep_hi - e.tp_ep_lo;
  const int rp_gum =
      (kern::dense::p15::fused_rp_on() && e.cfg.sel.mode == kern::Mode::Default && !e.cfg.sel.require_batch_invariance &&
       !w.exp_tp && e.n_ram == 0 && (ep_n > 0 && ep_n <= 512) && R >= 1 && R <= 16 &&
       e.hc3_sc[0].groups && e.pick("hc3_expert", kern::kAnyFormat, e.sel_rows(R)) &&
       (kern::lane::is_nl3(static_cast<int>(w.t_gu)) || kern::lane::is_nl4(static_cast<int>(w.t_gu)) ||
        e.need("expert_gate_up", static_cast<uint32_t>(kern::lane::base(static_cast<int>(w.t_gu))), e.sel_rows(R))->impl == "dense2") &&
       e.need("expert_down", w.t_down, e.sel_rows(R))->impl == "dense2" &&
       kern::dense::expert_down2_supported(static_cast<int>(w.t_down), e.D, w.down_row))
          ? kern::hc3::fused_rp_gum(static_cast<int>(w.t_gu), static_cast<int>(w.t_down), e.D, C_s1, l, true)
          : 0;
  const bool will_fused_rp = rp_gum > 0;
  const bool inline_shg =
      will_fused_rp && w.shg.nrows == 1 && w.shg.ncols == e.D.H &&
      kern::hc3::can_inline_shg(w.shg.d, static_cast<int>(w.shg.type), e.D.H);
  if (inline_shg) {
    e.gemv({{&w.router, e.rlog, e.D.n_expert, kern::EPI_NONE}}, e.mixed, e.D.H, R);
  } else {
    e.gemv({{&w.router, e.rlog, e.D.n_expert, kern::EPI_NONE},
            {&w.shg, e.shl, 1, kern::EPI_NONE}}, e.mixed, e.D.H, R);
  }
  if (sh_ovl && sh_at == 1) fork_sh();
  bool fused_rp = false;
  if (will_fused_rp) {
    kern::hc3::launch_fused_route_prep_ep4(
        R, e.d_hdr, e.rlog, e.shl, l, e.d_vram_ptr, e.tp_ep_lo, ep_n,
        e.chosen, e.wts, e.sg, e.cell_ptr, e.stats, e.hc3_sc[0], e.mixed, e.D, s,
        vx::quant::fitq::is_fitq(static_cast<int>(w.t_gu)),
        inline_shg ? w.shg.d : nullptr, inline_shg ? static_cast<int>(w.shg.type) : T_F32, rp_gum == 2);
    e.ck();
    fused_rp = true;
  } else if (e.cfg.sel.mode != kern::Mode::Exact) {
    const uint32_t eb = static_cast<uint32_t>(w.blob);
    kern::dense::launch_moe_route2(
        R, e.d_hdr, e.rlog, e.shl, e.D, e.chosen, e.wts, e.sg, e.fast_fp32_math_flag(), s,
        l, e.d_vram_ptr, e.d_host_ptr, eb, e.cell_ptr, e.stats);
    e.ck();
  } else {
    kern::moe_route_kernel<<<R, 512, 0, s>>>(e.d_hdr, e.rlog, e.shl, e.D, e.chosen, e.wts, e.sg, e.fast_fp32_math_flag());
    e.ck();
    tp_ep_plan_cells(e, e.d_hdr, l, e.chosen, e.cell_ptr, s);
  }
  if (sh_ovl && sh_at >= 2) fork_sh();
  e.stamp(timed, s0 + 2);
  e.stamp(timed, s0 + 3);
  e.launch_experts(w, R, s, nullptr, fused_rp);
  e.stamp(timed, s0 + 4);
  if (e.tp_dense_active) {
    if (sh_ovl) {
      VX_CK(cudaStreamWaitEvent(s, e.tp_ev1, 0));
    } else {
      e.gemv({{&w.gate_sh, e.gs, fs, kern::EPI_NONE},
              {&w.up_sh, e.us, fs, kern::EPI_NONE}}, e.mixed, e.D.H, R);
      kern::silu_mul_kernel<<<dim3((fs + 255) / 256, R), 256, 0, s>>>(e.d_hdr, e.gs, e.us, fs, e.hs);
      e.ck();
      e.gemv({{&w.down_sh, e.ds, e.D.H, kern::EPI_NONE}}, e.hs, fs, R);
    }
    const int sh_sharded = (static_cast<size_t>(l) < e.tp_sh_sharded.size() && e.tp_sh_sharded[static_cast<size_t>(l)]) ? 1 : 0;
    const HcW* next_h = nullptr;
    if (l + 1 < static_cast<int>(e.L.size())) {
      if (l + 1 != e.ple_layer) next_h = &e.L[static_cast<size_t>(l + 1)].hc_attn;
    } else if (e.le == e.n_model_layers) {
      next_h = &e.hc_out;
    }
    if (next_h && e.hc_q8s_will_run(*next_h)) {
      e.s1_hc_prenormed = tp_push_allreduce_moe_inject_hcnorm(
          e, e.d_hdr, e.tp_sync_moe(l), R, e.cell_ptr, e.dbuf, e.wts, e.sg, e.ds, sh_sharded, e.inj, e.hyper,
          next_h->norm, e.rr, e.normed, e.D.HCH, s, true);
    } else if (next_h && e.hc_tc_will_run(*next_h, R)) {
      e.s1_hc_prenormed = tp_push_allreduce_moe_inject_hcnorm(
          e, e.d_hdr, e.tp_sync_moe(l), R, e.cell_ptr, e.dbuf, e.wts, e.sg, e.ds, sh_sharded, e.inj, e.hyper,
          next_h->norm, e.rr, e.normed, e.D.HCH, s, false);
    } else {
      tp_push_allreduce_moe_inject(e, e.d_hdr, e.tp_sync_moe(l), R, e.cell_ptr, e.dbuf, e.wts, e.sg, e.ds, sh_sharded, e.inj, e.hyper, s);
    }
    e.stamp(timed, s0 + 5);
    return true;
  }
  tp_ep_publish_partial(e, e.d_hdr, l, R, e.cell_ptr, e.dbuf, e.wts, s);
  e.gemv({{&w.gate_sh, e.gs, fs, kern::EPI_NONE},
          {&w.up_sh, e.us, fs, kern::EPI_NONE}}, e.mixed, e.D.H, R);
  kern::silu_mul_kernel<<<dim3((fs + 255) / 256, R), 256, 0, s>>>(e.d_hdr, e.gs, e.us, fs, e.hs);
  e.ck();
  e.gemv({{&w.down_sh, e.ds, e.D.H, kern::EPI_NONE}}, e.hs, fs, R);
  tp_ep_reduce_combine(e, e.d_hdr, l, R, e.sg, e.ds, e.inj, e.hyper, s);
  e.stamp(timed, s0 + 5);
  return true;
}

exec::DrainState query_peer_stream(int device, cudaStream_t stream) {
  if (!stream) return exec::DrainState::Complete;
  int previous = 0;
  if (cudaGetDevice(&previous) != cudaSuccess) return exec::DrainState::Failed;
  if (cudaSetDevice(device) != cudaSuccess) return exec::DrainState::Failed;
  const cudaError_t result = cudaStreamQuery(stream);
  const cudaError_t restore = cudaSetDevice(previous);
  if (restore != cudaSuccess) return exec::DrainState::Failed;
  if (result == cudaSuccess) return exec::DrainState::Complete;
  return result == cudaErrorNotReady ? exec::DrainState::Pending : exec::DrainState::Failed;
}

exec::DrainState query_peer_streams(Engine::Impl& e, const Stage& s) {
  // A standalone Prefiller may drain and destroy cs/ks before Engine::close.
  // Keep only the Engine-owned stream; ask S4 and an attached S2 owner for their proof.
  auto result = query_peer_stream(e.cfg.device, s.pp_stream);
  if (result != exec::DrainState::Complete) return result;
  int previous = 0;
  if (cudaGetDevice(&previous) != cudaSuccess) return exec::DrainState::Failed;
  if (cudaSetDevice(e.cfg.device) != cudaSuccess) return exec::DrainState::Failed;
  try {
    for (const Track* t : e.active) {
      const std::string name(t->name);
      if (name != "s4" && !(name == "s2" && e.cfg.spec_stage)) continue;
      result = t->drain ? t->drain(e) : exec::DrainState::Missing;
      if (result != exec::DrainState::Complete) break;
    }
  } catch (...) {
    cudaSetDevice(previous);
    throw;
  }
  if (cudaSetDevice(previous) != cudaSuccess) return exec::DrainState::Failed;
  return result;
}

void require_submission(Stage& s) {
  if (s.tp_ep) {
    if (!s.tpep_published) fail("s7: incomplete tp_ep peer links");
    if (s.pp_in && !s.incoming) fail("s7: incomplete hybrid pp->tp_ep incoming link");
    if (s.pp_out && s.k == s.n - 1 && !s.outgoing) fail("s7: incomplete hybrid tp_ep->next outgoing link");
  } else {
    if ((s.k > 0 && !s.incoming) || (s.k + 1 < s.n && !s.outgoing)) fail("s7: incomplete pipeline links");
  }
  s.lifetime->require_submission();
}

template <class T>
T* probe_alloc(Stage& s, size_t bytes) {
  s.probe_allocs.push_back(nullptr);  // reserve ownership before the CUDA allocation
  VX_CK_ALLOC(cudaMalloc(&s.probe_allocs.back(), bytes));
  return static_cast<T*>(s.probe_allocs.back());
}
void probe_free(Stage& s, void* pointer) {
  for (void*& owned : s.probe_allocs) {
    if (owned == pointer) {
      VX_CK(cudaFree(owned));
      owned = nullptr;
      return;
    }
  }
  fail("s7: unowned link-check allocation");
}

std::map<std::string, std::string> parse(const std::string& src) {
  std::map<std::string, std::string> m;
  std::stringstream ss(src);
  std::string kv;
  while (std::getline(ss, kv, ';')) {
    const size_t q = kv.find('=');
    if (q == std::string::npos) m[kv] = "1";
    else m[kv.substr(0, q)] = kv.substr(q + 1);
  }
  return m;
}

// Allocate the stage inbox/link before S3 fixes its actual placement budget.
// S1 calls this preparation hook before placement; no peer or graph is published here.
void prepare_load(Engine::Impl& e) {
  const auto it = e.cfg.track_opts.find("s7");
  if (it == e.cfg.track_opts.end()) return;
  const auto o = parse(it->second);
  auto parse_s7_i = [](const char* k, const std::string& sv) -> int {
    size_t pos = 0;
    int v = 0;
    try {
      v = std::stoi(sv, &pos);
    } catch (const std::exception&) {
      fail("s7: invalid integer '{}' for {}", sv, k);
    }
    if (pos != sv.size()) fail("s7: invalid integer '{}' for {}", sv, k);
    return v;
  };
  const int n = o.count("stages") ? parse_s7_i("stages", o.at("stages")) : 1;
  const int k = o.count("stage") ? parse_s7_i("stage", o.at("stage")) : 0;
  const bool tp_ep = o.count("mode") && o.at("mode") == "tp_ep";
  const bool pp_in = tp_ep && o.count("pp_in") && parse_s7_i("pp_in", o.at("pp_in")) != 0;
  const bool pp_out = tp_ep && o.count("pp_out") && parse_s7_i("pp_out", o.at("pp_out")) != 0;
  const bool opt_host = tp_ep && o.count("host") && parse_s7_i("host", o.at("host")) != 0;
  const bool opt_nvlink = tp_ep && o.count("nvlink") && parse_s7_i("nvlink", o.at("nvlink")) != 0;
  if (n <= 1) return;
  if (k < 0 || k >= n) fail("s7: stage {} of {}", k, n);
  if (tp_ep) {
    if (n > kMaxTpEpPeers) fail("s7: tp_ep world {} exceeds kMaxTpEpPeers {}", n, kMaxTpEpPeers);
    const bool lb_ok = pp_in ? (!e.first_stage && e.lb > 0) : (e.first_stage && e.lb == 0);
    const bool le_ok = pp_out ? (e.le < e.n_model_layers && !e.last_stage)
                              : (e.le == e.n_model_layers && ((k == n - 1) == e.last_stage));
    if (!lb_ok || !le_ok)
      fail("s7: tp_ep rank {} of {} holds invalid layer span [{}, {}) of {} (pp_in={} pp_out={})",
           k, n, e.lb, e.le, e.n_model_layers, pp_in ? 1 : 0, pp_out ? 1 : 0);
  } else {
    if ((k == 0) != e.first_stage || (k == n - 1) != e.last_stage)
      fail("s7: stage {} of {} holds model layers [{}, {}) of {} (first / last stage mismatch)", k, n, e.lb, e.le, e.n_model_layers);
  }
  if (e.D.HCH % 4) fail("s7: HC streams of {} floats are not float4 rows", e.D.HCH);
  if (stage_of(e)) fail("s7: duplicate stage load");
  auto owned = std::make_unique<Stage>();
  Stage* s = owned.get();
  s->pp_stream = e.st;  // check_link also uses this original Engine-owned stream
  // S1 engine_id is unique for this Impl lifetime; serialized lane 0.
  s->lifetime = std::make_shared<multi::PeerLifetime>(multi::PeerIdentity{e.engine_id, e.engine_id, 0},
      [&e] { e.begin_close_runtime(); }, [&e, s] { return query_peer_streams(e, *s); });
  try {
  s->k = k, s->n = n, s->rows_cap = tp_ep ? std::max(e.rows_cap, 8) : e.rows_cap;
  s->tp_ep = tp_ep;
  s->pp_in = pp_in;
  s->pp_out = pp_out;
  uint64_t bytes = 0;
  if (tp_ep) {
    if (pp_in || pp_out) {
      s->pp_slot_floats = static_cast<size_t>(e.rows_cap) * static_cast<size_t>(e.D.HCH);
      const size_t pf4 = std::max<size_t>(1, s->pp_slot_floats / 4);
      s->pp_grid = static_cast<int>(std::clamp<size_t>((pf4 + 1023) / 1024, 4, 32));
    }
    if (pp_in) {
      s->inview = e.dalloc<Inbox>(1, &bytes);
      s->seen = e.dalloc<uint32_t>(2 * kFlagStride, &bytes);
      s->done_ctr = e.dalloc<uint32_t>(2, &bytes);
    }
    if (pp_out && k == n - 1) {
      s->link = e.dalloc<Link>(1, &bytes);
    }
    s->n_layers = static_cast<int>(e.L.size());
    s->H = e.D.H;
    s->slot_floats = static_cast<size_t>(s->rows_cap) * static_cast<size_t>(e.D.H);
    const size_t f4 = std::max<size_t>(1, s->slot_floats / 4);
    s->grid = static_cast<int>(std::clamp<size_t>((f4 + 511) / 512, 4, 32));
    const size_t total_planes = 2 * static_cast<size_t>(s->n_layers);
    s->tpep_data = e.dalloc<float>(total_planes * s->slot_floats, &bytes);
    s->tpep_flag = e.dalloc<uint32_t>(total_planes * kFlagStride, &bytes);
    s->tpep_seen = e.dalloc<uint32_t>(total_planes * kFlagStride, &bytes);
    s->tpep_ctr = e.dalloc<uint32_t>(total_planes, &bytes);
    s->tpep_view = e.dalloc<TpEpView>(1, &bytes);
    s->vocab = e.D.vocab;
    const size_t push_data_elems = static_cast<size_t>(kTpPushSlots) * static_cast<size_t>(n) * s->slot_floats;
    const size_t push_flag_elems = static_cast<size_t>(kTpPushSlots) * static_cast<size_t>(n) * kFlagStride64;
    s->tp_push_data = e.dalloc<float>(push_data_elems, &bytes);
    s->tp_push_flag = e.dalloc<uint64_t>(push_flag_elems, &bytes);
    s->tp_push_seen = e.dalloc<uint64_t>(static_cast<size_t>(kTpPushSlots) * kFlagStride64, &bytes);
    s->tp_push_ctr = e.dalloc<uint32_t>(kTpPushSlots, &bytes);
    s->tp_ar_vram = e.dalloc<float>(s->slot_floats, &bytes);
    s->ll8_rows_cap = std::min(s->rows_cap, 128);
    const size_t ll8_elems = static_cast<size_t>(kTpPushSlots) * static_cast<size_t>(n) *
                             static_cast<size_t>(s->ll8_rows_cap) * static_cast<size_t>(s->H);
    s->tp_ll8 = e.dalloc<uint2>(ll8_elems, &bytes);
    if (k == n - 1) {
      s->tp_logits_flag = e.dalloc<uint64_t>(6 * static_cast<size_t>(n) * kFlagStride64, &bytes);
      s->tp_logits_seen = e.dalloc<uint64_t>(6 * kFlagStride64, &bytes);
      s->tp_top1_buf = e.dalloc<uint4>(4 * static_cast<size_t>(n) * kTop1RowsCap, &bytes);
    } else {
      s->tp_logits_ctr = e.dalloc<uint32_t>(6, &bytes);
    }
    s->h_tpep.rank = k;
    s->h_tpep.world = n;
    s->h_tpep.n_layers = s->n_layers;
    s->h_tpep.rows_cap = s->rows_cap;
    s->h_tpep.H = s->H;
    s->h_tpep.vocab = s->vocab;
    s->h_tpep.ll8_rows_cap = s->ll8_rows_cap;
    s->host_link = opt_host;
    s->nvlink_clique = opt_nvlink && !opt_host;
    s->h_tpep.host = opt_host ? tp_host_flags() : 0u;
    s->h_tpep.tp_red_data = nullptr;
    s->h_tpep.tp_red_flag = nullptr;
    for (int p = 0; p < kMaxTpEpPeers; ++p) {
      s->h_tpep.peer_data[p] = nullptr;
      s->h_tpep.peer_flag[p] = nullptr;
      s->h_tpep.peer_push_data[p] = nullptr;
      s->h_tpep.peer_push_flag[p] = nullptr;
      s->h_tpep.peer_ll8[p] = nullptr;
    }
    s->h_tpep.peer_data[k] = s->tpep_data;
    s->h_tpep.peer_flag[k] = s->tpep_flag;
    s->h_tpep.peer_push_data[k] = s->tp_push_data;
    s->h_tpep.peer_push_flag[k] = s->tp_push_flag;
    s->h_tpep.peer_ll8[k] = s->tp_ll8;
    s->h_tpep.terminal_logits_s1 = (k == n - 1) ? e.logits : nullptr;
    s->h_tpep.terminal_logits_s2 = nullptr;
    s->h_tpep.terminal_logits_hbox = nullptr;
    s->h_tpep.terminal_logits_flag = s->tp_logits_flag;
    s->h_tpep.terminal_top1 = s->tp_top1_buf;
    VX_CK(cudaMemcpy(s->tpep_view, &s->h_tpep, sizeof(TpEpView), cudaMemcpyHostToDevice));
    e.tp_ep_moe_fn = &tp_ep_moe_step;
    e.tp_ep_ctx = s;
  } else {
    s->slot_floats = static_cast<size_t>(e.rows_cap) * static_cast<size_t>(e.D.HCH);
    // CTAs: enough for ~4 float4 per thread on the largest window, between 4 and 32 (a few dozen KB per row: latency, not
    // link bandwidth, sets the hop time at small windows)
    const size_t f4 = s->slot_floats / 4;
    s->grid = static_cast<int>(std::clamp<size_t>((f4 + 1023) / 1024, 4, 32));
    if (k > 0) {
      s->inbox = e.dalloc<float>(2 * s->slot_floats, &bytes);
      s->inflag = e.dalloc<uint32_t>(2 * kFlagStride, &bytes);
      s->inview = e.dalloc<Inbox>(1, &bytes);
      s->seen = e.dalloc<uint32_t>(2 * kFlagStride, &bytes);
      s->h_inview.data[0] = s->inbox;
      s->h_inview.data[1] = s->inbox + s->slot_floats;
      s->h_inview.flag[0] = s->inflag;
      s->h_inview.flag[1] = s->inflag + kFlagStride;
      s->h_inview.seen[0] = s->seen;
      s->h_inview.seen[1] = s->seen + kFlagStride;
      VX_CK(cudaMemcpy(s->inview, &s->h_inview, sizeof(Inbox), cudaMemcpyHostToDevice));
    }
    if (k < n - 1) s->link = e.dalloc<Link>(1, &bytes);
    s->done_ctr = e.dalloc<uint32_t>(2, &bytes);
  }
  VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&s->stamps), kStamps * sizeof(unsigned long long), cudaHostAllocMapped));
  std::memset(s->stamps, 0, kStamps * sizeof(unsigned long long));
  VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&s->stamps_dev), s->stamps, 0));
  e.ledger_extra(std::format("s7 {} {}/{} buffers", tp_ep ? "tp_ep" : "stage", k, n), bytes);
  {
    std::lock_guard<std::mutex> lk(g_stages_mu);
    g_stages.emplace_back(&e, s);
  }
  owned.release();
  } catch (...) {
    // Not yet published/captured: no kernel can refer to this host allocation.
    e.tp_ep_moe_fn = nullptr;
    e.tp_ep_ctx = nullptr;
    if (s->stamps) cudaFreeHost(s->stamps);
    throw;
  }
}

void on_load(Engine::Impl& e) {
  // Legacy complete constructors may not use deferred preparation. Finalization reuses the early allocations.
  if (!stage_of(e)) prepare_load(e);
}

void begin_window(Engine::Impl& e, const WindowIn&) {
  if (Stage* s = stage_of(e)) require_submission(*s);
}

void begin_close(Engine::Impl& e) {
  if (Stage* s = stage_of(e)) s->lifetime->begin_close();
}

exec::DrainState drain(Engine::Impl& e) {
  Stage* s = stage_of(e);
  return s ? s->lifetime->drain() : exec::DrainState::Complete;  // non-PP engine owns nothing here
}

bool step(Step st, StepCtx& c) {
  Stage* s = stage_of(c.e);
  if (!s) return false;
  Engine::Impl& e = c.e;
  if (!s->lifetime->accepts_work()) fail("s7: cannot capture or submit steps while closing");
  if (s->tp_ep) {
    switch (st) {
      case Step::Input:
        if (s->pp_in) {
          VX_CK(cudaMemcpyAsync(e.d_in, e.h_in,
                                (s7_opt_on() && (c.kind == WindowKind::Tree || e.ple_layer < 0)) ? e.embd_off : e.in_bytes,
                                cudaMemcpyHostToDevice, c.st));
          s7_recv_kernel<<<s->pp_grid, 256, 0, c.st>>>(e.d_hdr, s->inview, e.hyper, e.D.HCH, s->done_ctr, s->stamps_dev);
          e.ck();
          return true;
        }
        s7_stamp_kernel<<<1, 1, 0, c.st>>>(s->stamps_dev, 0);
        e.ck();
        return false;  // every TP+EP rank runs its own input copy + embedding
      case Step::Head:
        if (s->pp_out) {
          if (s->k == s->n - 1) {
            s7_send_kernel<<<s->pp_grid, 256, 0, c.st>>>(e.d_hdr, e.hyper, e.D.HCH, s->link, s->stamps_dev);
            e.ck();
          } else {
            s7_stamp_kernel<<<1, 1, 0, c.st>>>(s->stamps_dev, 3);
            e.ck();
          }
          return true;
        }
        return e.tp_dense_active ? false : (s->k < s->n - 1);  // TP-dense: all ranks run vocab-parallel LM head
      case Step::Output:
        if (s->pp_out) return true;
        s7_stamp_kernel<<<1, 1, 0, c.st>>>(s->stamps_dev, 3);
        e.ck();
        return s->k < s->n - 1;  // only terminal rank copies head outputs out
      default:
        return false;
    }
  }
  switch (st) {
    case Step::Input:
      if (s->k == 0) {
        s7_stamp_kernel<<<1, 1, 0, c.st>>>(s->stamps_dev, 0);
        e.ck();
        return false;  // the engine's input copy and embedding
      }
      VX_CK(cudaMemcpyAsync(e.d_in, e.h_in,
                            (s7_opt_on() && (c.kind == WindowKind::Tree || e.ple_layer < 0)) ? e.embd_off : e.in_bytes,
                            cudaMemcpyHostToDevice, c.st));
      s7_recv_kernel<<<s->grid, 256, 0, c.st>>>(e.d_hdr, s->inview, e.hyper, e.D.HCH, s->done_ctr, s->stamps_dev);
      e.ck();
      return true;
    case Step::Head:
      if (s->k == s->n - 1) return false;
      s7_send_kernel<<<s->grid, 256, 0, c.st>>>(e.d_hdr, e.hyper, e.D.HCH, s->link, s->stamps_dev);
      e.ck();
      return true;
    case Step::Output:
      if (s->k == s->n - 1) {
        s7_stamp_kernel<<<1, 1, 0, c.st>>>(s->stamps_dev, 3);
        e.ck();
        return false;  // the engine's output copy
      }
      return true;  // no head on this stage: nothing to copy out
    default:
      return false;
  }
}

void end_window(Engine::Impl& e, const WindowIn&, StepOut&) {
  Stage* s = stage_of(e);
  if (!s) return;
  const unsigned long long* t = s->stamps;
  auto d = [](unsigned long long a, unsigned long long b) { return b > a ? static_cast<double>(b - a) * 1e-3 : 0.0; };
  multi::StageTimes& a = s->acc;
  ++a.windows;
  if (s->tp_ep) {
    if (s->stamps[5]) {
      s->stamps[5] = 0;
      ++a.errors;
      fail("s7: tp_ep rank {} got timeout (pp_in={} / MoE all-reduce) within {} s (window epoch {})",
           s->k, s->pp_in ? 1 : 0, kWaitNs / 1000000000ull, e.epoch);
    }
    if (s->pp_in) {
      a.wait_us += d(t[0], t[1]);
      a.recv_us += d(t[1], t[2]);
      a.busy_us += d(t[2], t[3]);
    } else {
      a.busy_us += d(t[0], t[3]);
    }
    if (s->pp_out && s->k == s->n - 1) a.send_us += d(t[3], t[4]);
    return;
  }
  if (s->stamps[5]) {  // the receive kernel gave up: the window's results are garbage
    s->stamps[5] = 0;
    ++a.errors;
    fail("s7: stage {} got no HC streams from stage {} within {} s (window epoch {})", s->k, s->k - 1, kWaitNs / 1000000000ull, e.epoch);
  }
  if (s->k == 0) {
    a.busy_us += d(t[0], t[3]);
  } else {
    a.wait_us += d(t[0], t[1]);
    a.recv_us += d(t[1], t[2]);
    a.busy_us += d(t[2], t[3]);
  }
  if (s->k < s->n - 1) a.send_us += d(t[3], t[4]);
}

// the engine goes away before the process (start-up trial): its device buffers are the engine's; the stamps are ours
void on_unload(Engine::Impl& e) {
  Stage* s = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_stages_mu);
    for (size_t i = 0; i < g_stages.size(); ++i)
      if (g_stages[i].first == &e) {
        s = g_stages[i].second;
        if (s->lifetime->identity().engine != e.engine_id) fail("s7: stale unload identity");
        if (s->lifetime->drain() != exec::DrainState::Complete) fail("s7: unload before peer completion");
        g_stages.erase(g_stages.begin() + static_cast<std::ptrdiff_t>(i));
        break;
      }
  }
  if (!s) return;
  int prev_dev = -1;
  const bool got_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
  if (!got_prev) (void)cudaGetLastError();
  const bool switched = (!got_prev || prev_dev != e.cfg.device);
  if (switched && cudaSetDevice(e.cfg.device) != cudaSuccess) (void)cudaGetLastError();
  e.tp_ep_moe_fn = nullptr;
  e.tp_ep_ctx = nullptr;
  s->host_reducer.reset();
  for (void*& p : s->probe_allocs) if (p) { (void)cudaFree(p); p = nullptr; }
  if (s->stamps) { (void)cudaFreeHost(s->stamps); s->stamps = nullptr; }
  (void)numa_pinned_free_t(s->hbox);
  (void)numa_pinned_free_t(s->hflag);
  (void)numa_pinned_free_t(s->out_hbox);
  (void)numa_pinned_free_t(s->out_hflag);
  (void)numa_pinned_free_t(s->tpep_hbox);
  (void)numa_pinned_free_t(s->tpep_hflag);
  (void)numa_pinned_free_t(s->tp_push_hbox);
  (void)numa_pinned_free_t(s->tp_push_hflag);
  (void)numa_pinned_free_t(s->tp_red_hbox);
  (void)numa_pinned_free_t(s->tp_red_hflag);
  (void)numa_pinned_free_t(s->tp_ll8_hbox);
  (void)numa_pinned_free_t(s->tp_logits_hbox);
  (void)numa_pinned_free_t(s->tp_top1_hbox);
  (void)numa_pinned_free_t(s->tp_logits_hflag);
  s->lifetime->release();  // terminal identity survives in a still-live peer's binding
  s->incoming.reset();
  s->outgoing.reset();
  s->peer_bindings.clear();
  delete s;
  if (got_prev && switched) (void)cudaSetDevice(prev_dev);
}

const Track kS7Track{"s7", nullptr, nullptr, &on_load, &step, &begin_window, &end_window, nullptr, nullptr, nullptr,
                     &on_unload, &begin_close, &drain, exec::kReleasePipeline, &prepare_load};
VX_TRACK(kS7Track);

}  // namespace s7track
}  // namespace vx::gpu

namespace vx::multi {
using gpu::s7track::Stage;
using gpu::s7track::stage_of;

bool stage_info(const gpu::Engine& e, int* k, int* n) {
  const Stage* s = stage_of(const_cast<gpu::Engine&>(e).impl());
  if (!s) return false;
  if (k) *k = s->k;
  if (n) *n = s->n;
  return true;
}

struct S7DevGuard {
  int prev = -1;
  S7DevGuard() {
    if (cudaGetDevice(&prev) != cudaSuccess) {
      (void)cudaGetLastError();
      prev = -1;
    }
  }
  ~S7DevGuard() noexcept {
    if (prev >= 0) (void)cudaSetDevice(prev);
  }
};

void link_stages(gpu::Engine& from, gpu::Engine& to, bool host_mailbox) {
  S7DevGuard dev_guard;
  using gpu::s7track::kFlagStride;
  Stage* a = stage_of(from.impl());
  Stage* b = stage_of(to.impl());
  const bool a_is_tpep_out = a && a->tp_ep && a->pp_out && a->link;
  const bool a_is_pp = a && !a->tp_ep && a->link;
  if ((!a_is_pp && !a_is_tpep_out) || !b || b->tp_ep || !b->inbox)
    fail("s7: link_stages needs a sender stage (PP or pp_out tp_ep) and receiver PP stage");
  if (a_is_pp && b->k != a->k + 1) fail("s7: link_stages needs stages K and K+1");
  const size_t a_floats = a_is_tpep_out ? a->pp_slot_floats : a->slot_floats;
  if (a_floats != b->slot_floats) fail("s7: stages {} and {} size their windows differently ({} vs {} floats)", a->k, b->k, a_floats, b->slot_floats);
  const bool same_edge_downgrade =
      a->outgoing && a->outgoing == b->incoming && !b->host_link && host_mailbox;
  if ((a->outgoing || b->incoming) && !same_edge_downgrade)
    fail("s7: rebinding a pipeline edge is unsupported; close and build a new pipeline");
  // Retain both endpoint identities before the first host allocation or pointer publication.
  auto edge = same_edge_downgrade ? a->outgoing : PeerBinding::bind(a->lifetime, b->lifetime);
  a->outgoing = edge;
  b->incoming = edge;

  float* dd = b->inbox;
  uint32_t* df = b->inflag;
  if (host_mailbox) {
    // pinned, mapped, portable: one address for the host and every card (UVA); written by the sender's GPU over its link,
    // read by the receiver's GPU over its own (~6 us per hop at T = 1)
    VX_CK(cudaSetDevice(to.device()));
    if (!b->hbox) {
      VX_CK_ALLOC(gpu::s7track::numa_pinned_alloc_t(&b->hbox, 2 * b->slot_floats, to.device()));
      VX_CK_ALLOC(gpu::s7track::numa_pinned_alloc_t(&b->hflag, 2 * kFlagStride, to.device()));
    } else {
      std::memset(b->hflag, 0, 2 * kFlagStride * sizeof(uint32_t));
    }
    VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dd), b->hbox, 0));
    VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&df), b->hflag, 0));
  }
  for (int s = 0; s < 2; ++s) {
    a->h_link.data[s] = dd + static_cast<size_t>(s) * b->slot_floats;
    a->h_link.flag[s] = df + static_cast<size_t>(s) * kFlagStride;
    b->h_inview.data[s] = a->h_link.data[s];
    b->h_inview.flag[s] = a->h_link.flag[s];
    b->h_inview.seen[s] = b->seen + static_cast<size_t>(s) * kFlagStride;
  }
  b->h_inview.host = host_mailbox ? 1u : 0u;
  b->host_link = host_mailbox;
  VX_CK(cudaSetDevice(to.device()));
  if (same_edge_downgrade && b->seen) {
    VX_CK(cudaMemset(b->seen, 0, 2 * kFlagStride * sizeof(uint32_t)));
  }
  VX_CK(cudaMemcpy(b->inview, &b->h_inview, sizeof(b->h_inview), cudaMemcpyHostToDevice));
  VX_CK(cudaSetDevice(from.device()));
  VX_CK(cudaMemcpy(a->link, &a->h_link, sizeof(a->h_link), cudaMemcpyHostToDevice));
  if (!same_edge_downgrade) edge->publish();
}

bool host_link(const gpu::Engine& to) {
  const Stage* b = stage_of(const_cast<gpu::Engine&>(to).impl());
  return b && b->host_link;
}

std::string check_link(gpu::Engine& from, gpu::Engine& to) {
  S7DevGuard dev_guard;
  using namespace gpu::s7track;
  Stage* a = stage_of(from.impl());
  Stage* b = stage_of(to.impl());
  if (!a || !b || !a->link || !b->inbox) return "not a linked pair of stages";
  // This path has real submissions outside begin_run; the same binding owns them.
  if (!a->outgoing || a->outgoing != b->incoming || !a->outgoing->published()) return "link is not published";
  a->lifetime->require_submission();
  b->lifetime->require_submission();
  gpu::Engine::Impl& ea = from.impl();
  gpu::Engine::Impl& eb = to.impl();
  // epochs far from any window's (windows count from 1); both slots, the largest window
  std::string err;
  for (uint32_t ep : {0x7ffffff0u, 0x7ffffff1u}) {
    const int n = ea.rows_cap;
    exec::WindowHeader h{n, n, ep, 0};
    exec::WindowHeader *ha = nullptr, *hb = nullptr;
    float *src = nullptr, *dst = nullptr;
    uint32_t* bad = nullptr;
    const size_t nf = static_cast<size_t>(n) * ea.D.HCH;
    VX_CK(cudaSetDevice(from.device()));
    ha = probe_alloc<exec::WindowHeader>(*a, sizeof h);
    src = probe_alloc<float>(*a, nf * 4);
    VX_CK(cudaMemcpy(ha, &h, sizeof h, cudaMemcpyHostToDevice));
    s7_fill_pattern_kernel<<<64, 256, 0, ea.st>>>(src, nf, ep);
    VX_CK(cudaGetLastError());
    VX_CK(cudaStreamSynchronize(ea.st));
    VX_CK(cudaSetDevice(to.device()));
    hb = probe_alloc<exec::WindowHeader>(*b, sizeof h);
    dst = probe_alloc<float>(*b, nf * 4);
    bad = probe_alloc<uint32_t>(*b, 4);
    VX_CK(cudaMemset(bad, 0, 4));
    VX_CK(cudaMemset(dst, 0, nf * 4));
    VX_CK(cudaMemcpy(hb, &h, sizeof h, cudaMemcpyHostToDevice));
    b->stamps[5] = 0;
    const int a_grid = a->tp_ep ? a->pp_grid : a->grid;
    if (from.device() == to.device()) {
      VX_CK(cudaSetDevice(from.device()));
      s7_send_kernel<<<a_grid, 256, 0, ea.st>>>(ha, src, ea.D.HCH, a->link, a->stamps_dev);
      VX_CK(cudaGetLastError());
      (void)cudaStreamQuery(ea.st);
      s7_recv_kernel<<<b->grid, 256, 0, eb.st>>>(hb, b->inview, dst, eb.D.HCH, b->done_ctr, b->stamps_dev);
      VX_CK(cudaGetLastError());
    } else {
      // the receiver first (it spins), then the sender
      s7_recv_kernel<<<b->grid, 256, 0, eb.st>>>(hb, b->inview, dst, eb.D.HCH, b->done_ctr, b->stamps_dev);
      VX_CK(cudaGetLastError());
      (void)cudaStreamQuery(eb.st);
      VX_CK(cudaSetDevice(from.device()));
      s7_send_kernel<<<a_grid, 256, 0, ea.st>>>(ha, src, ea.D.HCH, a->link, a->stamps_dev);
      VX_CK(cudaGetLastError());
      (void)cudaStreamQuery(ea.st);
    }
    VX_CK(cudaStreamSynchronize(ea.st));
    VX_CK(cudaSetDevice(to.device()));
    VX_CK(cudaStreamSynchronize(eb.st));
    s7_count_bad_kernel<<<64, 256, 0, eb.st>>>(dst, nf, ep, bad);
    VX_CK(cudaGetLastError());
    uint32_t nbad = 0;
    VX_CK(cudaMemcpyAsync(&nbad, bad, 4, cudaMemcpyDeviceToHost, eb.st));
    VX_CK(cudaStreamSynchronize(eb.st));
    const uint32_t to_cnt = static_cast<uint32_t>(b->stamps[5]);
    b->stamps[5] = 0;
    if (to_cnt || nbad)
      err += std::format("stage {} -> {} slot {}: {} timeouts, {} of {} floats wrong; ", a->k, b->k, ep & 1u, to_cnt, nbad, nf);
    probe_free(*b, hb);
    probe_free(*b, dst);
    probe_free(*b, bad);
    VX_CK(cudaSetDevice(from.device()));
    probe_free(*a, ha);
    probe_free(*a, src);
  }
  a->acc = {};
  b->acc = {};
  return err;
}

uint32_t stage_epoch(const gpu::Engine& e) { return const_cast<gpu::Engine&>(e).impl().epoch; }

int stage_max_decode_rows(const gpu::Engine& e) {
  const auto& b = const_cast<gpu::Engine&>(e).impl().buckets;
  return b.empty() ? const_cast<gpu::Engine&>(e).impl().rows_cap : b.back();
}

void set_stage_wavefront(gpu::Engine& e, bool on) { e.impl().s7_wavefront = on; }

void validate_stage_submission(gpu::Engine& e) {
  if (Stage* s = stage_of(e.impl())) gpu::s7track::require_submission(*s);
}

StageTimes take_stage_times(gpu::Engine& e) {
  Stage* s = stage_of(e.impl());
  if (!s) return {};
  StageTimes t = s->acc;
  s->acc = {};
  return t;
}

void link_tp_ep_stages(const std::vector<gpu::Engine*>& stages, bool host_mailbox) {
  S7DevGuard dev_guard;
  using gpu::s7track::kFlagStride;
  using gpu::s7track::TpEpView;
  const int world = static_cast<int>(stages.size());
  if (world <= 1) return;
  if (world > gpu::s7track::kMaxTpEpPeers) fail("s7: link_tp_ep_stages world {} > {}", world, gpu::s7track::kMaxTpEpPeers);
  std::vector<Stage*> st(static_cast<size_t>(world), nullptr);
  for (int k = 0; k < world; ++k) {
    st[static_cast<size_t>(k)] = stage_of(stages[static_cast<size_t>(k)]->impl());
    Stage* s = st[static_cast<size_t>(k)];
    if (!s || !s->tp_ep || s->k != k || s->n != world)
      fail("s7: link_tp_ep_stages requires tp_ep stages 0..{}", world - 1);
    if (k > 0 && (s->rows_cap != st[0]->rows_cap || s->n_layers != st[0]->n_layers || s->H != st[0]->H))
      fail("s7: tp_ep rank {} shape mismatch against rank 0", k);
  }
  const bool downgrade = st[0]->tpep_published && !st[0]->host_link && host_mailbox;
  if (st[0]->tpep_published && !downgrade)
    fail("s7: rebinding tp_ep peers is unsupported; close and build a new engine");

  std::vector<std::shared_ptr<PeerBinding>> new_edges;
  if (!downgrade) {
    for (int a = 0; a < world; ++a)
      for (int b = a + 1; b < world; ++b) {
        auto edge = PeerBinding::bind(st[static_cast<size_t>(a)]->lifetime, st[static_cast<size_t>(b)]->lifetime);
        st[static_cast<size_t>(a)]->peer_bindings.push_back(edge);
        st[static_cast<size_t>(b)]->peer_bindings.push_back(edge);
        new_edges.push_back(edge);
      }
  }

  using gpu::s7track::kFlagStride64;
  using gpu::s7track::kTpPushSlots;
  std::vector<float*> data_ptrs(static_cast<size_t>(world), nullptr);
  std::vector<uint32_t*> flag_ptrs(static_cast<size_t>(world), nullptr);
  std::vector<float*> push_data_ptrs(static_cast<size_t>(world), nullptr);
  std::vector<uint64_t*> push_flag_ptrs(static_cast<size_t>(world), nullptr);
  std::vector<uint2*> ll8_ptrs(static_cast<size_t>(world), nullptr);
  std::vector<float*> red_data_ptrs(static_cast<size_t>(world), nullptr);
  std::vector<uint64_t*> red_flag_ptrs(static_cast<size_t>(world), nullptr);
  float* term_logits_s1 = stages[static_cast<size_t>(world - 1)]->impl().logits;
  float* term_logits_hbox = nullptr;
  uint64_t* term_logits_flag = nullptr;
  const size_t total_planes = 2 * static_cast<size_t>(st[0]->n_layers);
  const size_t push_data_elems = static_cast<size_t>(kTpPushSlots) * static_cast<size_t>(world) * st[0]->slot_floats;
  const size_t push_flag_elems = static_cast<size_t>(kTpPushSlots) * static_cast<size_t>(world) * kFlagStride64;
  const size_t logits_flag_elems = 6 * static_cast<size_t>(world) * kFlagStride64;
  const int numa_dev = stages.empty() ? -1 : stages[0]->device();
  for (int k = 0; k < world; ++k) {
    Stage* s = st[static_cast<size_t>(k)];
    VX_CK(cudaSetDevice(stages[static_cast<size_t>(k)]->device()));
    if (host_mailbox) {
      if (!s->tpep_hbox) {
        VX_CK_ALLOC(gpu::s7track::numa_pinned_alloc_t(&s->tpep_hbox, total_planes * s->slot_floats, numa_dev));
        VX_CK_ALLOC(gpu::s7track::numa_pinned_alloc_t(&s->tpep_hflag, total_planes * kFlagStride, numa_dev));
      }
      const size_t ll8_elems = static_cast<size_t>(kTpPushSlots) * static_cast<size_t>(world) *
                               static_cast<size_t>(s->ll8_rows_cap) * static_cast<size_t>(s->H);
      // Allocate ONE single shared NUMA-local host-RAM ring buffer on rank 0 (4x smaller L3 footprint, zero cross-die IF hops!)
      Stage* s0 = st[0];
      const size_t red_data_elems = static_cast<size_t>(kTpPushSlots) * s0->slot_floats;
      const size_t red_flag_elems = static_cast<size_t>(kTpPushSlots) * kFlagStride64;
      if (k == 0) {
        s0->host_reducer.reset();
        if (!s0->tp_push_hbox) {
          VX_CK_ALLOC(gpu::s7track::numa_pinned_alloc_t(&s0->tp_push_hbox, push_data_elems, numa_dev));
          VX_CK_ALLOC(gpu::s7track::numa_pinned_alloc_t(&s0->tp_push_hflag, push_flag_elems, numa_dev));
        }
        if (!s0->tp_red_hbox) {
          VX_CK_ALLOC(gpu::s7track::numa_pinned_alloc_t(&s0->tp_red_hbox, red_data_elems, numa_dev));
          VX_CK_ALLOC(gpu::s7track::numa_pinned_alloc_t(&s0->tp_red_hflag, red_flag_elems, numa_dev));
        }
        if (!s0->tp_ll8_hbox && ll8_elems > 0) {
          VX_CK_ALLOC(gpu::s7track::numa_pinned_alloc_t(&s0->tp_ll8_hbox, ll8_elems, numa_dev));
        }
        std::memset(s0->tp_push_hbox, 0, push_data_elems * sizeof(float));
        std::memset(s0->tp_red_hbox, 0, red_data_elems * sizeof(float));
        std::memset(s0->tp_push_hflag, 0, push_flag_elems * sizeof(uint64_t));
        std::memset(s0->tp_red_hflag, 0, red_flag_elems * sizeof(uint64_t));
        if (s0->tp_ll8_hbox) std::memset(s0->tp_ll8_hbox, 0, ll8_elems * sizeof(uint2));
      }
      std::memset(s->tpep_hflag, 0, total_planes * kFlagStride * sizeof(uint32_t));
      VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&data_ptrs[static_cast<size_t>(k)]), s->tpep_hbox, 0));
      VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&flag_ptrs[static_cast<size_t>(k)]), s->tpep_hflag, 0));
      VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&push_data_ptrs[static_cast<size_t>(k)]), s0->tp_push_hbox, 0));
      VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&push_flag_ptrs[static_cast<size_t>(k)]), s0->tp_push_hflag, 0));
      VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&red_data_ptrs[static_cast<size_t>(k)]), s0->tp_red_hbox, 0));
      VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&red_flag_ptrs[static_cast<size_t>(k)]), s0->tp_red_hflag, 0));
      if (s0->tp_ll8_hbox) VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&ll8_ptrs[static_cast<size_t>(k)]), s0->tp_ll8_hbox, 0));
      if (k == world - 1) {
        const size_t lbox_elems = 2 * static_cast<size_t>(s->rows_cap) * static_cast<size_t>(s->vocab);
        if (!s->tp_logits_hbox) {
          VX_CK_ALLOC(gpu::s7track::numa_pinned_alloc_t(&s->tp_logits_hbox, lbox_elems, numa_dev));
          VX_CK_ALLOC(gpu::s7track::numa_pinned_alloc_t(&s->tp_logits_hflag, logits_flag_elems, numa_dev));
        }
        std::memset(s->tp_logits_hflag, 0, logits_flag_elems * sizeof(uint64_t));
        VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&term_logits_hbox), s->tp_logits_hbox, 0));
        VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&term_logits_flag), s->tp_logits_hflag, 0));
      }
    } else {
      VX_CK(cudaMemset(s->tpep_flag, 0, total_planes * kFlagStride * sizeof(uint32_t)));
      VX_CK(cudaMemset(s->tp_push_flag, 0, push_flag_elems * sizeof(uint64_t)));
      if (s->tp_ll8) {
        const size_t ll8_elems = static_cast<size_t>(kTpPushSlots) * static_cast<size_t>(world) *
                                 static_cast<size_t>(s->ll8_rows_cap) * static_cast<size_t>(s->H);
        VX_CK(cudaMemset(s->tp_ll8, 0, ll8_elems * sizeof(uint2)));
      }
      data_ptrs[static_cast<size_t>(k)] = s->tpep_data;
      flag_ptrs[static_cast<size_t>(k)] = s->tpep_flag;
      push_data_ptrs[static_cast<size_t>(k)] = s->tp_push_data;
      push_flag_ptrs[static_cast<size_t>(k)] = s->tp_push_flag;
      ll8_ptrs[static_cast<size_t>(k)] = s->tp_ll8;
      if (k == world - 1) {
        VX_CK(cudaMemset(s->tp_logits_flag, 0, logits_flag_elems * sizeof(uint64_t)));
        term_logits_flag = s->tp_logits_flag;
      }
    }
    VX_CK(cudaMemset(s->tpep_seen, 0, total_planes * kFlagStride * sizeof(uint32_t)));
    VX_CK(cudaMemset(s->tpep_ctr, 0, total_planes * sizeof(uint32_t)));
    VX_CK(cudaMemset(s->tp_push_seen, 0, static_cast<size_t>(kTpPushSlots) * kFlagStride64 * sizeof(uint64_t)));
    VX_CK(cudaMemset(s->tp_push_ctr, 0, kTpPushSlots * sizeof(uint32_t)));
    if (k == world - 1) VX_CK(cudaMemset(s->tp_logits_seen, 0, 6 * kFlagStride64 * sizeof(uint64_t)));
    else VX_CK(cudaMemset(s->tp_logits_ctr, 0, 6 * sizeof(uint32_t)));
  }

  for (int k = 0; k < world; ++k) {
    Stage* s = st[static_cast<size_t>(k)];
    s->h_tpep.host = host_mailbox ? gpu::s7track::tp_host_flags() : 0u;
    s->h_tpep.tp_red_data = red_data_ptrs[static_cast<size_t>(k)];
    s->h_tpep.tp_red_flag = red_flag_ptrs[static_cast<size_t>(k)];
    for (int p = 0; p < world; ++p) {
      s->h_tpep.peer_data[p] = data_ptrs[static_cast<size_t>(p)];
      s->h_tpep.peer_flag[p] = flag_ptrs[static_cast<size_t>(p)];
      s->h_tpep.peer_push_data[p] = push_data_ptrs[static_cast<size_t>(p)];
      s->h_tpep.peer_push_flag[p] = push_flag_ptrs[static_cast<size_t>(p)];
      if (!host_mailbox && ll8_ptrs[static_cast<size_t>(p)] &&
          (reinterpret_cast<uintptr_t>(ll8_ptrs[static_cast<size_t>(p)]) & 15u) != 0u) {
        fail("s7: peer_ll8[{}] is not 16-byte aligned", p);
      }
      s->h_tpep.peer_ll8[p] = ll8_ptrs[static_cast<size_t>(p)];
    }
    uint4* term_top1_ptr = st[static_cast<size_t>(world - 1)]->tp_top1_buf;
    VX_CK(cudaSetDevice(stages[static_cast<size_t>(k)]->device()));
    if (host_mailbox) {
      Stage* ts = st[static_cast<size_t>(world - 1)];
      if (!ts->tp_top1_hbox) {
        VX_CK_ALLOC(gpu::s7track::numa_pinned_alloc_t(&ts->tp_top1_hbox,
                                  4 * static_cast<size_t>(world) * gpu::s7track::kTop1RowsCap,
                                  numa_dev));
      }
      VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&term_top1_ptr), ts->tp_top1_hbox, 0));
    }
    s->h_tpep.terminal_logits_s1 = term_logits_s1;
    s->h_tpep.terminal_logits_hbox = term_logits_hbox;
    s->h_tpep.terminal_logits_flag = term_logits_flag;
    s->h_tpep.terminal_top1 = term_top1_ptr;
    s->host_link = host_mailbox;
    if (host_mailbox) s->nvlink_clique = false;
    VX_CK(cudaMemcpy(s->tpep_view, &s->h_tpep, sizeof(TpEpView), cudaMemcpyHostToDevice));
    s->tpep_published = true;
  }
  if (host_mailbox && (st[0]->h_tpep.host & 4u) != 0u && st[0]->tp_push_hbox && st[0]->tp_red_hbox) {
    st[0]->host_reducer = std::make_unique<gpu::s7track::HostL3Reducer>(
        world, st[0]->slot_floats, st[0]->tp_push_hbox, st[0]->tp_red_hbox,
        st[0]->tp_push_hflag, st[0]->tp_red_hflag, stages[0]->device());
  }
  for (auto& edge : new_edges) edge->publish();
}

void link_tp_ep_stages(const std::vector<std::unique_ptr<gpu::Engine>>& stages, bool host_mailbox) {
  std::vector<gpu::Engine*> ptrs;
  ptrs.reserve(stages.size());
  for (const auto& s : stages) ptrs.push_back(s.get());
  link_tp_ep_stages(ptrs, host_mailbox);
}

std::string check_tp_ep_links(const std::vector<gpu::Engine*>& stages) {
  S7DevGuard dev_guard;
  using namespace gpu::s7track;
  const int world = static_cast<int>(stages.size());
  if (world <= 1) return {};
  std::vector<Stage*> st(static_cast<size_t>(world), nullptr);
  for (int k = 0; k < world; ++k) {
    st[static_cast<size_t>(k)] = stage_of(stages[static_cast<size_t>(k)]->impl());
    Stage* s = st[static_cast<size_t>(k)];
    if (!s || !s->tp_ep || !s->tpep_published) return "tp_ep stages are not linked/published";
    s->lifetime->require_submission();
  }
  std::string err;
  const size_t nf = st[0]->slot_floats;
  const size_t total_planes = 2 * static_cast<size_t>(st[0]->n_layers);
  for (uint32_t ep : {0x7ffffff0u, 0x7ffffff1u}) {
    std::vector<uint32_t*> bad(static_cast<size_t>(world), nullptr);
    for (int k = 0; k < world; ++k) {
      Stage* s = st[static_cast<size_t>(k)];
      VX_CK(cudaSetDevice(stages[static_cast<size_t>(k)]->device()));
      bad[static_cast<size_t>(k)] = probe_alloc<uint32_t>(*s, sizeof(uint32_t));
      VX_CK(cudaMemset(bad[static_cast<size_t>(k)], 0, sizeof(uint32_t)));
      s->stamps[5] = 0;
    }
    // Launch all publishers + WDDM stream flushes first so same-device ranks / WDDM / CUDA_LAUNCH_BLOCKING never deadlock.
    for (int k = 0; k < world; ++k) {
      Stage* s = st[static_cast<size_t>(k)];
      gpu::Engine::Impl& ek = stages[static_cast<size_t>(k)]->impl();
      VX_CK(cudaSetDevice(stages[static_cast<size_t>(k)]->device()));
      tp_ep_test_publish_kernel<<<s->grid, 256, 0, ek.st>>>(s->tpep_view, nf, ep, s->tpep_ctr);
      VX_CK(cudaGetLastError());
      (void)cudaStreamQuery(ek.st);
    }
    for (int k = 0; k < world; ++k) {
      Stage* s = st[static_cast<size_t>(k)];
      gpu::Engine::Impl& ek = stages[static_cast<size_t>(k)]->impl();
      VX_CK(cudaSetDevice(stages[static_cast<size_t>(k)]->device()));
      tp_ep_test_verify_kernel<<<s->grid, 256, 0, ek.st>>>(s->tpep_view, nf, ep, s->tpep_seen, s->stamps_dev,
                                                           bad[static_cast<size_t>(k)]);
      VX_CK(cudaGetLastError());
      (void)cudaStreamQuery(ek.st);
    }
    for (int k = 0; k < world; ++k) {
      Stage* s = st[static_cast<size_t>(k)];
      gpu::Engine::Impl& ek = stages[static_cast<size_t>(k)]->impl();
      VX_CK(cudaSetDevice(stages[static_cast<size_t>(k)]->device()));
      uint32_t nbad = 0;
      VX_CK(cudaMemcpyAsync(&nbad, bad[static_cast<size_t>(k)], sizeof(uint32_t), cudaMemcpyDeviceToHost, ek.st));
      VX_CK(cudaStreamSynchronize(ek.st));
      const uint32_t to_cnt = static_cast<uint32_t>(s->stamps[5]);
      s->stamps[5] = 0;
      if (to_cnt || nbad)
        err += std::format("tp_ep rank {} slot {}: {} timeouts, {} of {} floats wrong; ", k, ep & 1u, to_cnt, nbad, nf);
      probe_free(*s, bad[static_cast<size_t>(k)]);
    }
  }
  for (int k = 0; k < world; ++k) {
    Stage* s = st[static_cast<size_t>(k)];
    VX_CK(cudaSetDevice(stages[static_cast<size_t>(k)]->device()));
    if (s->host_link && s->tpep_hflag)
      std::memset(s->tpep_hflag, 0, total_planes * kFlagStride * sizeof(uint32_t));
    else if (s->tpep_flag)
      VX_CK(cudaMemset(s->tpep_flag, 0, total_planes * kFlagStride * sizeof(uint32_t)));
    VX_CK(cudaMemset(s->tpep_seen, 0, total_planes * kFlagStride * sizeof(uint32_t)));
    VX_CK(cudaMemset(s->tpep_ctr, 0, total_planes * sizeof(uint32_t)));
    s->acc = {};
  }
  return err;
}

std::string check_tp_ep_links(const std::vector<std::unique_ptr<gpu::Engine>>& stages) {
  std::vector<gpu::Engine*> ptrs;
  ptrs.reserve(stages.size());
  for (const auto& s : stages) ptrs.push_back(s.get());
  return check_tp_ep_links(ptrs);
}

void link_pp_to_tpep(gpu::Engine& from, const std::vector<gpu::Engine*>& dsts) {
  S7DevGuard dev_guard;
  using gpu::s7track::kFlagStride;
  using gpu::s7track::Inbox;
  using gpu::s7track::Link;
  Stage* a = stage_of(from.impl());
  const bool a_ok = a && a->link && (!a->tp_ep || a->pp_out);
  if (!a_ok || dsts.empty())
    fail("s7: link_pp_to_tpep requires a sender stage (PP or pp_out tp_ep) and >= 1 tp_ep receiver");
  if (a->outgoing) fail("s7: rebinding hybrid pp->tp_ep edge is unsupported");
  const size_t a_floats = a->tp_ep ? a->pp_slot_floats : a->slot_floats;
  std::vector<Stage*> bs;
  bs.reserve(dsts.size());
  for (gpu::Engine* de : dsts) {
    Stage* b = stage_of(de->impl());
    if (!b || !b->tp_ep || !b->pp_in || !b->inview || !b->seen || !b->done_ctr)
      fail("s7: link_pp_to_tpep receiver is not a pp_in tp_ep stage");
    if (b->incoming) fail("s7: hybrid receiver already has an incoming link");
    if (b->pp_slot_floats != a_floats)
      fail("s7: hybrid slot_floats mismatch sender {} != receiver {}", a_floats, b->pp_slot_floats);
    bs.push_back(b);
  }
  // 1-to-W broadcast over a single pinned, mapped, portable host mailbox owned by `from`.
  // s7_recv_kernel is strictly read-only on ib->flag/data (each rank updates only its local ib->seen).
  std::vector<std::shared_ptr<PeerBinding>> edges;
  edges.reserve(bs.size());
  for (Stage* b : bs) {
    auto edge = PeerBinding::bind(a->lifetime, b->lifetime);
    a->peer_bindings.push_back(edge);
    b->incoming = edge;
    edges.push_back(edge);
  }
  a->outgoing = edges.front();
  VX_CK(cudaSetDevice(from.device()));
  if (!a->out_hbox) {
    VX_CK_ALLOC(gpu::s7track::numa_pinned_alloc_t(&a->out_hbox, 2 * a_floats, from.device()));
    VX_CK_ALLOC(gpu::s7track::numa_pinned_alloc_t(&a->out_hflag, 2 * kFlagStride, from.device()));
  }
  std::memset(a->out_hflag, 0, 2 * kFlagStride * sizeof(uint32_t));
  float* dd = nullptr;
  uint32_t* df = nullptr;
  VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dd), a->out_hbox, 0));
  VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&df), a->out_hflag, 0));
  for (int sl = 0; sl < 2; ++sl) {
    a->h_link.data[sl] = dd + static_cast<size_t>(sl) * a_floats;
    a->h_link.flag[sl] = df + static_cast<size_t>(sl) * kFlagStride;
  }
  VX_CK(cudaMemcpy(a->link, &a->h_link, sizeof(Link), cudaMemcpyHostToDevice));
  for (size_t i = 0; i < dsts.size(); ++i) {
    Stage* b = bs[i];
    for (int sl = 0; sl < 2; ++sl) {
      b->h_inview.data[sl] = a->h_link.data[sl];
      b->h_inview.flag[sl] = a->h_link.flag[sl];
      b->h_inview.seen[sl] = b->seen + static_cast<size_t>(sl) * kFlagStride;
    }
    b->h_inview.host = 1u;
    b->pp_in_host_link = true;
    VX_CK(cudaSetDevice(dsts[i]->device()));
    VX_CK(cudaMemset(b->seen, 0, 2 * kFlagStride * sizeof(uint32_t)));
    VX_CK(cudaMemcpy(b->inview, &b->h_inview, sizeof(Inbox), cudaMemcpyHostToDevice));
  }
  for (auto& edge : edges) edge->publish();
}

std::string check_pp_to_tpep(gpu::Engine& from, const std::vector<gpu::Engine*>& dsts) {
  S7DevGuard dev_guard;
  using namespace gpu::s7track;
  Stage* a = stage_of(from.impl());
  if (!a || !a->link || !a->outgoing || !a->outgoing->published() || dsts.empty())
    return "hybrid pp->tp_ep sender link not published";
  a->lifetime->require_submission();
  std::vector<Stage*> bs;
  bs.reserve(dsts.size());
  for (gpu::Engine* de : dsts) {
    Stage* b = stage_of(de->impl());
    if (!b || !b->inview || !b->incoming || !b->incoming->published())
      return "hybrid pp->tp_ep receiver link not published";
    b->lifetime->require_submission();
    bs.push_back(b);
  }
  gpu::Engine::Impl& ea = from.impl();
  std::string err;
  for (uint32_t ep : {0x7ffffff0u, 0x7ffffff1u}) {
    const int n = ea.rows_cap;
    exec::WindowHeader h{n, n, ep, 0};
    const size_t nf = static_cast<size_t>(n) * ea.D.HCH;
    VX_CK(cudaSetDevice(from.device()));
    auto* ha = probe_alloc<exec::WindowHeader>(*a, sizeof h);
    auto* src = probe_alloc<float>(*a, nf * sizeof(float));
    VX_CK(cudaMemcpy(ha, &h, sizeof h, cudaMemcpyHostToDevice));
    s7_fill_pattern_kernel<<<64, 256, 0, ea.st>>>(src, nf, ep);
    VX_CK(cudaGetLastError());
    VX_CK(cudaStreamSynchronize(ea.st));
    std::vector<exec::WindowHeader*> hbs(dsts.size(), nullptr);
    std::vector<float*> dst_bufs(dsts.size(), nullptr);
    std::vector<uint32_t*> bads(dsts.size(), nullptr);
    for (size_t i = 0; i < dsts.size(); ++i) {
      gpu::Engine::Impl& eb = dsts[i]->impl();
      VX_CK(cudaSetDevice(dsts[i]->device()));
      hbs[i] = probe_alloc<exec::WindowHeader>(*bs[i], sizeof h);
      dst_bufs[i] = probe_alloc<float>(*bs[i], nf * sizeof(float));
      bads[i] = probe_alloc<uint32_t>(*bs[i], 4);
      VX_CK(cudaMemset(bads[i], 0, 4));
      VX_CK(cudaMemset(dst_bufs[i], 0, nf * sizeof(float)));
      VX_CK(cudaMemcpy(hbs[i], &h, sizeof h, cudaMemcpyHostToDevice));
      bs[i]->stamps[5] = 0;
      if (dsts[i]->device() != from.device()) {
        s7_recv_kernel<<<bs[i]->pp_grid, 256, 0, eb.st>>>(hbs[i], bs[i]->inview, dst_bufs[i], eb.D.HCH, bs[i]->done_ctr, bs[i]->stamps_dev);
        VX_CK(cudaGetLastError());
        (void)cudaStreamQuery(eb.st);
      }
    }
    VX_CK(cudaSetDevice(from.device()));
    const int a_grid = a->tp_ep ? a->pp_grid : a->grid;
    s7_send_kernel<<<a_grid, 256, 0, ea.st>>>(ha, src, ea.D.HCH, a->link, a->stamps_dev);
    VX_CK(cudaGetLastError());
    (void)cudaStreamQuery(ea.st);
    for (size_t i = 0; i < dsts.size(); ++i) {
      if (dsts[i]->device() == from.device()) {
        gpu::Engine::Impl& eb = dsts[i]->impl();
        VX_CK(cudaSetDevice(dsts[i]->device()));
        s7_recv_kernel<<<bs[i]->pp_grid, 256, 0, eb.st>>>(hbs[i], bs[i]->inview, dst_bufs[i], eb.D.HCH, bs[i]->done_ctr, bs[i]->stamps_dev);
        VX_CK(cudaGetLastError());
        (void)cudaStreamQuery(eb.st);
      }
    }
    VX_CK(cudaSetDevice(from.device()));
    VX_CK(cudaStreamSynchronize(ea.st));
    for (size_t i = 0; i < dsts.size(); ++i) {
      gpu::Engine::Impl& eb = dsts[i]->impl();
      VX_CK(cudaSetDevice(dsts[i]->device()));
      VX_CK(cudaStreamSynchronize(eb.st));
      s7_count_bad_kernel<<<64, 256, 0, eb.st>>>(dst_bufs[i], nf, ep, bads[i]);
      VX_CK(cudaGetLastError());
      uint32_t nbad = 0;
      VX_CK(cudaMemcpyAsync(&nbad, bads[i], 4, cudaMemcpyDeviceToHost, eb.st));
      VX_CK(cudaStreamSynchronize(eb.st));
      const uint32_t to_cnt = static_cast<uint32_t>(bs[i]->stamps[5]);
      bs[i]->stamps[5] = 0;
      if (to_cnt || nbad)
        err += std::format("hybrid pp stage {} -> tp_ep rank {} slot {}: {} timeouts, {} of {} floats wrong; ",
                           a->k, bs[i]->k, ep & 1u, to_cnt, nbad, nf);
      probe_free(*bs[i], hbs[i]);
      probe_free(*bs[i], dst_bufs[i]);
      probe_free(*bs[i], bads[i]);
    }
    VX_CK(cudaSetDevice(from.device()));
    probe_free(*a, ha);
    probe_free(*a, src);
  }
  a->acc = {};
  for (Stage* b : bs) b->acc = {};
  return err;
}

void bind_tp_ep_logits(MultiEngine& me, float* s2_logits) {
  S7DevGuard dev_guard;
  using namespace gpu::s7track;
  if (!me.has_terminal_tp_ep()) return;
  for (size_t k = me.tp_begin(); k < me.n_stages(); ++k) {
    gpu::Engine& eng = me.stage(k);
    Stage* s = stage_of(eng.impl());
    if (!s || !s->tp_ep) continue;
    s->h_tpep.terminal_logits_s2 = s2_logits;
    VX_CK(cudaSetDevice(eng.device()));
    VX_CK(cudaMemcpy(s->tpep_view, &s->h_tpep, sizeof(TpEpView), cudaMemcpyHostToDevice));
  }
}

void bind_tp_ep_mtp_logits(MultiEngine& me, float* s2_mtp_logits) {
  S7DevGuard dev_guard;
  using namespace gpu::s7track;
  if (!me.has_terminal_tp_ep()) return;
  for (size_t k = me.tp_begin(); k < me.n_stages(); ++k) {
    gpu::Engine& eng = me.stage(k);
    Stage* s = stage_of(eng.impl());
    if (!s || !s->tp_ep) continue;
    s->h_tpep.terminal_logits_mtp = s2_mtp_logits;
    VX_CK(cudaSetDevice(eng.device()));
    VX_CK(cudaMemcpy(s->tpep_view, &s->h_tpep, sizeof(TpEpView), cudaMemcpyHostToDevice));
  }
}

}  // namespace vx::multi
