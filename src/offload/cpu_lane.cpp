// 4b CPU worker lane (S3), see cpu_lane.h. Implements worker thread pinning, spin/park backoff, and the shared-memory
// claim / take / done completion protocol (offload/shared.h).
#include "offload/cpu_lane.h"
#include "offload/hobbit.h"
#include "core/error.h"
#include "core/ggml_types.h"
#include "kern/expert_lane_layout.h"  // lane::is_lane / is_nl3 (CpuLane::accepts)
#include "offload/layer_drain_owner.h"
#include "quant/dequant.h"
#include "quant/fitq.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <set>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define VX_E2_Q8 1
#if defined(_MSC_VER)
#pragma warning(disable : 4068 4100 4189 4244 4267 4324 4456 4458 4702)
#endif
#include "offload/e2cpu/vx_kernels_avx2.hpp"  // int8-activation expert kernels (CpuLaneConfig::act_q8)
#include "offload/e2cpu/vx_r4_avx2.hpp"       // R4 gate/up with int8 activations (sign-magnitude form)
#define VX_PAUSE() _mm_pause()
#if defined(__GNUC__)
#include <cpuid.h>
#define VX_RDPRU 1
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER)
#include <intrin.h>
#define VX_PAUSE() __yield()
#else
#define VX_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#endif
#else
#define VX_PAUSE() ((void)0)
#endif
#if defined(__linux__)
#include <linux/futex.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <ctime>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <synchapi.h>
#endif

namespace vx::offload {

#if defined(VX_E2_Q8)
#if defined(__GNUC__) || defined(__clang__)
#define VX_LANE_AVX2 __attribute__((target("avx2,fma,f16c")))
#else
#define VX_LANE_AVX2
#endif
namespace {
namespace e2 = ::vx::cpu;
// rows [t0, t0 + tc) of a quantized activation block set (E2 kernels take 1..4 rows per call)
e2::ActQ act_rows(const e2::ActQ& a, int t0, int tc) {
  e2::ActQ v = a;
  v.T = tc;
  v.q = a.q + static_cast<size_t>(t0) * a.n;
  v.d = a.d + static_cast<size_t>(t0) * (a.n / a.blk);
  v.bs = a.bs + static_cast<size_t>(t0) * (a.n / 64) * 8;
  return v;
}
// per worker thread: x (rows x d_model) and h (rows x chunk) as int8 blocks, gate / up results, h, down outputs
struct E2Scratch {
  e2::ActBuf xq, hq;
  std::vector<float> gu, h, y;
  int rows, H, nn;
  E2Scratch(int r, int h_, int n) : xq(r, h_), hq(r, n), gu(2 * static_cast<size_t>(r) * n), h(static_cast<size_t>(r) * n),
                                    y(static_cast<size_t>(r) * h_), rows(r), H(h_), nn(n) {}
};

VX_LANE_AVX2 void q8_silu_mul_avx2(const float* g, const float* u, float* h, int n) {
  int i = 0;
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 zero = _mm256_setzero_ps();
  const __m256 exp_hi = _mm256_set1_ps(88.3762626647949f);
  const __m256 exp_lo = _mm256_set1_ps(-88.3762626647949f);
  const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
  const __m256 c1 = _mm256_set1_ps(-0.693359375f);
  const __m256 c2 = _mm256_set1_ps(2.12194440e-4f);
  const __m256 p0 = _mm256_set1_ps(1.9875691500e-4f);
  const __m256 p1 = _mm256_set1_ps(1.3981999507e-3f);
  const __m256 p2 = _mm256_set1_ps(8.3334519073e-3f);
  const __m256 p3 = _mm256_set1_ps(4.1665795894e-2f);
  const __m256 p4 = _mm256_set1_ps(1.6666665459e-1f);
  const __m256 p5 = _mm256_set1_ps(5.0000001201e-1f);
  const __m256i bias = _mm256_set1_epi32(0x7f);
  for (; i + 8 <= n; i += 8) {
    const __m256 vg = _mm256_loadu_ps(g + i);
    const __m256 vu = _mm256_loadu_ps(u + i);
    const __m256 nx = _mm256_min_ps(exp_hi, _mm256_max_ps(exp_lo, _mm256_sub_ps(zero, vg)));
    const __m256 fx = _mm256_round_ps(_mm256_mul_ps(nx, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = _mm256_fmadd_ps(fx, c2, _mm256_fmadd_ps(fx, c1, nx));
    __m256 y = _mm256_fmadd_ps(p0, r, p1);
    y = _mm256_fmadd_ps(y, r, p2);
    y = _mm256_fmadd_ps(y, r, p3);
    y = _mm256_fmadd_ps(y, r, p4);
    y = _mm256_fmadd_ps(y, r, p5);
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(r, r), _mm256_add_ps(r, one));
    const __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), bias), 23));
    const __m256 ex = _mm256_mul_ps(y, pow2n);
    _mm256_storeu_ps(h + i, _mm256_mul_ps(_mm256_div_ps(vg, _mm256_add_ps(one, ex)), vu));
  }
  for (; i < n; ++i) h[i] = g[i] / (1.f + std::exp(-g[i])) * u[i];
}

VX_LANE_AVX2 void q8_cvt_f32_to_f64_avx2(const float* src, double* dst, int H) {
  int i = 0;
  for (; i + 8 <= H; i += 8) {
    _mm256_storeu_pd(dst + i, _mm256_cvtps_pd(_mm_loadu_ps(src + i)));
    _mm256_storeu_pd(dst + i + 4, _mm256_cvtps_pd(_mm_loadu_ps(src + i + 4)));
  }
  for (; i < H; ++i) dst[i] = src[i];
}

VX_LANE_AVX2 int sum_partials_avx2(const double* const* p, uint32_t nch, float* s, int H) {
  int i0 = 0;
  for (; i0 + 32 <= H; i0 += 32) {
    const double* p0 = p[0] + i0;
    __m256d a0 = _mm256_loadu_pd(p0 + 0), a1 = _mm256_loadu_pd(p0 + 4);
    __m256d a2 = _mm256_loadu_pd(p0 + 8), a3 = _mm256_loadu_pd(p0 + 12);
    __m256d a4 = _mm256_loadu_pd(p0 + 16), a5 = _mm256_loadu_pd(p0 + 20);
    __m256d a6 = _mm256_loadu_pd(p0 + 24), a7 = _mm256_loadu_pd(p0 + 28);
    for (uint32_t cc = 1; cc < nch; ++cc) {
      const double* pc = p[cc] + i0;
      a0 = _mm256_add_pd(a0, _mm256_loadu_pd(pc + 0));
      a1 = _mm256_add_pd(a1, _mm256_loadu_pd(pc + 4));
      a2 = _mm256_add_pd(a2, _mm256_loadu_pd(pc + 8));
      a3 = _mm256_add_pd(a3, _mm256_loadu_pd(pc + 12));
      a4 = _mm256_add_pd(a4, _mm256_loadu_pd(pc + 16));
      a5 = _mm256_add_pd(a5, _mm256_loadu_pd(pc + 20));
      a6 = _mm256_add_pd(a6, _mm256_loadu_pd(pc + 24));
      a7 = _mm256_add_pd(a7, _mm256_loadu_pd(pc + 28));
    }
    _mm_storeu_ps(s + i0 + 0, _mm256_cvtpd_ps(a0));
    _mm_storeu_ps(s + i0 + 4, _mm256_cvtpd_ps(a1));
    _mm_storeu_ps(s + i0 + 8, _mm256_cvtpd_ps(a2));
    _mm_storeu_ps(s + i0 + 12, _mm256_cvtpd_ps(a3));
    _mm_storeu_ps(s + i0 + 16, _mm256_cvtpd_ps(a4));
    _mm_storeu_ps(s + i0 + 20, _mm256_cvtpd_ps(a5));
    _mm_storeu_ps(s + i0 + 24, _mm256_cvtpd_ps(a6));
    _mm_storeu_ps(s + i0 + 28, _mm256_cvtpd_ps(a7));
  }
  return i0;
}
}  // namespace
#endif

namespace {
inline uint32_t ld_acq(const uint32_t* p) { return std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(p)).load(std::memory_order_acquire); }
inline void st_rel(uint32_t* p, uint32_t v) { std::atomic_ref<uint32_t>(*p).store(v, std::memory_order_release); }
inline uint64_t xorshift(uint64_t& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}
double now_us() { return static_cast<double>(platform::now_ns()) * 1e-3; }
#if defined(VX_RDPRU)
// AMD RDPRU (CPUID 8000_0008 EBX bit 4): ECX 0 = MPERF, 1 = APERF of the CPU running the thread, readable in user mode
bool rdpru_ok() {
  unsigned a = 0, b = 0, c = 0, d = 0;
  return __get_cpuid(0x80000008u, &a, &b, &c, &d) && (b & (1u << 4));
}
inline uint64_t rdpru(uint32_t id) {
  uint32_t lo, hi;
  __asm__ volatile(".byte 0x0f, 0x01, 0xfd" : "=a"(lo), "=d"(hi) : "c"(id));
  return (static_cast<uint64_t>(hi) << 32) | lo;
}
#endif
// worker statistics: each field has one writer (its worker); stats() reads them while the workers run (C08)
template <class T>
inline T rd(const T& f) { return std::atomic_ref<T>(const_cast<T&>(f)).load(std::memory_order_relaxed); }
template <class T>
inline void wr(T& f, T v) { std::atomic_ref<T>(f).store(v, std::memory_order_relaxed); }
template <class T>
inline void bump(T& f, T d) { wr(f, static_cast<T>(rd(f) + d)); }
// sched_log records: several writers per field (relaxed; 0 = unset for the minimum)
inline void dg_min(uint64_t& f, uint64_t v) {
  std::atomic_ref<uint64_t> a(f);
  uint64_t o = a.load(std::memory_order_relaxed);
  while ((o == 0 || v < o) && !a.compare_exchange_weak(o, v, std::memory_order_relaxed)) {}
}
inline void dg_max(uint64_t& f, uint64_t v) {
  std::atomic_ref<uint64_t> a(f);
  uint64_t o = a.load(std::memory_order_relaxed);
  while (v > o && !a.compare_exchange_weak(o, v, std::memory_order_relaxed)) {}
}
}  // namespace

CpuLane::CpuLane(const CpuLaneConfig& cfg, View host, std::vector<LayerFmt> layers, int n_expert, std::vector<HostExpert> experts,
                 int d_model, int d_ff)
    : cfg_(cfg), v_(host), L_(std::move(layers)), E_(n_expert), H_(d_model), FF_(d_ff), NC_(d_ff / cpu::kChunk), ex_(std::move(experts)),
      isa_(cpu::select_isa()) {
  cfg_.delay_max_us = std::isfinite(cfg_.delay_max_us) ? std::clamp(cfg_.delay_max_us, 0.0, 1e6) : 0.0;
  cfg_.delay_prob = std::isfinite(cfg_.delay_prob) ? std::clamp(cfg_.delay_prob, 0.0, 1.0) : 0.0;
  cfg_.e_slow_us = std::isfinite(cfg_.e_slow_us) ? std::clamp(cfg_.e_slow_us, 0.0, 1e6) : 0.0;
  cfg_.sim_ram_gbs = (std::isfinite(cfg_.sim_ram_gbs) && cfg_.sim_ram_gbs > 0.0) ? std::clamp(cfg_.sim_ram_gbs, 0.01, 1e6) : 0.0;
  cfg_.q8_pf_down = std::clamp(cfg_.q8_pf_down, 0, 4096);
  // chunk geometry: a layer without one (nc 0) uses max(64, down block_elems) so block-aligned down slices never return -1
  NC_ = 0;
  const int total_w = static_cast<int>(cfg_.p_cpus.size()) +
                      (cfg_.e_take_grade0 ? static_cast<int>(cfg_.e_cpus.size()) : 0);
  const int cap_nc = v_.L.NC > 0 ? std::min<int>(kMaxChunks, v_.L.NC) : kMaxChunks;
  for (LayerFmt& f : L_) {
    if (f.nc <= 0) {
      const auto ti = ggml_type_info(f.t_down);
      if (f.nc < 0 && total_w >= 1) {
        const int want = (f.nc == -2) ? (2 * total_w) : total_w;
        int bs = cpu::kChunk;
        const long off32 = cpu::down_col_offset(f.t_down, 32);
        if (off32 > 0 && (off32 % 2) == 0 && (FF_ % 32) == 0) bs = 32;
        if (ti && static_cast<int>(ti->block_elems) > bs && (FF_ % static_cast<int>(ti->block_elems)) == 0)
          bs = static_cast<int>(ti->block_elems);
        if (bs > 0 && (FF_ % bs) == 0) {
          const int nb = FF_ / bs;
          const int n = std::clamp(want, 1, std::min(nb, cap_nc));
          f.nc = n;
          int at = 0;
          for (int c = 0; c < n; ++c) {
            f.cb[c] = static_cast<uint16_t>(at);
            at += bs * (nb / n + (c < (nb % n) ? 1 : 0));
          }
          f.cb[n] = static_cast<uint16_t>(at);
        }
      }
      if (f.nc <= 0) {
        int c_step = std::max<int>(cpu::kChunk, ti ? static_cast<int>(ti->block_elems) : cpu::kChunk);
        if (c_step <= 0 || (FF_ % c_step) != 0) c_step = FF_;
        f.nc = std::min(cap_nc, std::max(1, FF_ / c_step));
        for (int c = 0; c <= f.nc; ++c) f.cb[c] = static_cast<uint16_t>(c * (FF_ / f.nc));
        f.cb[f.nc] = static_cast<uint16_t>(FF_);
      }
    }
    NC_ = std::max(NC_, f.nc);
    const int gu_t = static_cast<int>(f.t_gu);
    const bool l4_fmt = kern::lane::is_lane(gu_t);
    const bool nl_fmt = kern::lane::is_nl3(gu_t) || kern::lane::is_nl4(gu_t);
    const int base_gu = kern::lane::base(gu_t);
    if ((l4_fmt || nl_fmt) && (H_ != 2560 || (l4_fmt && f.gu_row != 10LL * kern::lane::block_bytes(base_gu))))
      fail("cpu_lane: lane/NL3/NL4 layer type {} requires H == 2560 and canonical gu_row (got H={}, gu_row={})",
           f.t_gu, H_, f.gu_row);
    for (int c = 0; c < f.nc; ++c) {
      const int cn0 = f.cb[c], cnn = f.cb[c + 1] - cn0;
      if ((l4_fmt || nl_fmt) && (cnn <= 0 || (cn0 & 3) != 0 || (cnn & 3) != 0))
        fail("cpu_lane: lane/NL3/NL4 chunk {} requires 4-row alignment (n0={}, nn={})", c, cn0, cnn);
      max_nn_ = std::max(max_nn_, cnn);
    }
  }
  const int n = static_cast<int>(cfg_.p_cpus.size() + cfg_.e_cpus.size());
  for (int i = 0; i < n; ++i) {
    auto w = std::make_unique<Worker>();
    w->id = i;
    w->e_core = i >= static_cast<int>(cfg_.p_cpus.size());
    if (!w->e_core) w->numa_node = cfg_.p_cpus[static_cast<size_t>(i)].numa_node;
    else w->numa_node = cfg_.e_cpus[static_cast<size_t>(i) - cfg_.p_cpus.size()].numa_node;
    w->rng = cfg_.seed * 0x9E3779B97F4A7C15ull + static_cast<uint64_t>(i) + 1;
    w->xbuf.resize(static_cast<size_t>(v_.L.IR) * H_);
    w->hbuf.resize(static_cast<size_t>(v_.L.IR) * max_nn_);
    wk_.push_back(std::move(w));
  }
}

void CpuLane::set_expert_numa_nodes(std::vector<int8_t> nodes) {
  expert_numa_ = std::move(nodes);
  const char* env = std::getenv("VX_NUMA_LOCAL_QUEUE");
  const int mode = (env && *env) ? std::atoi(env) : -1;
  if (mode == 0 || expert_numa_.empty()) {
    numa_queue_on_ = false;
    return;
  }
  if (mode > 0) {
    numa_queue_on_ = true;
    return;
  }
  std::set<int> w_nodes;
  for (const auto& w : wk_) {
    if (w->numa_node >= 0) w_nodes.insert(w->numa_node);
  }
  std::set<int> e_nodes;
  for (int8_t nd : expert_numa_) {
    if (nd >= 0) {
      e_nodes.insert(static_cast<int>(nd));
      if (e_nodes.size() >= 2) break;
    }
  }
  numa_queue_on_ = (w_nodes.size() >= 2 && e_nodes.size() >= 2);
}

CpuLane::~CpuLane() { stop(); }

void CpuLane::start() {
  if (!threads_.empty()) return;
  stop_.store(false);
  try {
    for (auto& w : wk_) threads_.emplace_back([this, p = w.get()] { run(p); });
  } catch (...) {
    stop();
    throw;
  }
}

void CpuLane::stop() {
  if (threads_.empty()) return;
  stop_.store(true);
#if defined(__linux__)
  if (cfg_.wake && v_.base) {
    std::atomic_ref<uint32_t>(v_.g()->window_open).store(1u, std::memory_order_release);
    syscall(SYS_futex, &v_.g()->window_open, FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
  }
#elif defined(_WIN32)
  if (cfg_.wake && v_.base) {
    std::atomic_ref<uint32_t>(v_.g()->window_open).store(1u, std::memory_order_release);
    WakeByAddressAll(&v_.g()->window_open);
  }
#endif
  for (auto& t : threads_) t.join();
  threads_.clear();
}

std::string CpuLane::describe() const {
  const int def_step = (!L_.empty() && L_[0].nc > 0) ? (L_[0].cb[1] - L_[0].cb[0]) : cpu::kChunk;
  const int def_nc = (!L_.empty() && L_[0].nc > 0) ? L_[0].nc : (FF_ / cpu::kChunk);
  std::string s = std::format("cpu lane: {} workers ({} P, {} E), isa {}, accumulation {}, chunk {} neurons x {} chunks", wk_.size(),
                              cfg_.p_cpus.size(), cfg_.e_cpus.size(), cpu::isa_name(isa_), cfg_.accum == cpu::Accum::F64 ? "f64" : cfg_.accum == cpu::Accum::F32D ? "f32d" : "f32", def_step, def_nc);
  // chunk geometry (s3:nc) when it is not uniform across layers
  bool plain = true;
  for (const LayerFmt& f : L_)
    for (int c = 0; c <= f.nc; ++c) plain &= f.cb[c] == c * def_step && f.nc == def_nc;
  if (!plain) {
    std::vector<std::string> shapes;
    for (const LayerFmt& f : L_) {
      std::string sh = std::format("{}:", f.nc);
      for (int c = 0; c < f.nc; ++c) sh += std::format("{}{}", c ? "/" : "", f.cb[c + 1] - f.cb[c]);
      if (std::find(shapes.begin(), shapes.end(), sh) == shapes.end()) shapes.push_back(sh);
    }
    s += ", geometry";
    for (const auto& sh : shapes) s += " " + sh;
  }
  if (cfg_.act_q8 || cfg_.act_q8_fitq) {
    bool any_fitq = false;
    if (cfg_.act_q8_fitq) {
      for (const LayerFmt& f : L_) {
        const uint32_t base_gu = static_cast<uint32_t>(kern::lane::base(static_cast<int>(f.t_gu)));
        if (fitq_q8_layer(base_gu, f.t_down, H_)) {
          any_fitq = true;
          break;
        }
      }
    }
#if defined(VX_E2_Q8)
    static const bool hybrid_dn_desc = [] {
      const char* s_h = std::getenv("VX_E2_HYBRID_DOWN");
      return !s_h || !*s_h || std::atoi(s_h) != 0;
    }();
    bool any_e2 = false;
    if (cfg_.act_q8) {
      for (const LayerFmt& f : L_) {
        const uint32_t base_gu = static_cast<uint32_t>(kern::lane::base(static_cast<int>(f.t_gu)));
        if ((e2_q8_gu(base_gu, cfg_.act_q8_nl3, cfg_.act_q8_b32) || hybrid_dn_desc) && e2_q8_dn(f.t_down)) {
          any_e2 = true;
          break;
        }
      }
    }
    const bool e2_on = cfg_.act_q8 && cpu::is_x86_simd(isa_) && (L_.empty() || any_e2);
    const bool fitq_on = cfg_.act_q8_fitq && cpu::is_x86_simd(isa_) && any_fitq;
    if (e2_on && fitq_on)
      s += ", activations int8 (E2+FITQ kernels; lossy)";
    else if (e2_on)
      s += ", activations int8 (E2 kernels; lossy)";
    else if (fitq_on)
      s += ", activations int8 (FITQ AVX2; lossy)";
    else
      s += ", activations fp32 (int8 policy active, no x86 SIMD/eligible layers)";
#else
    if (cfg_.act_q8_fitq && cpu::is_x86_simd(isa_) && any_fitq)
      s += ", activations int8 (FITQ AVX2; lossy)";
    else
      s += ", activations int8 requested but not built (fp32 path)";
#endif
  }
  if (!cfg_.p_cpus.empty()) {
    s += ", cpus";
    for (const auto& c : cfg_.p_cpus) s += std::format(" {}", c.id);
  }
  if (numa_queue_on_) s += ", numa_local_queue=on";
  return s;
}

CpuLaneStats CpuLane::stats() const {
  CpuLaneStats s;
  for (const auto& w : wk_) {
    s.chunks += rd(w->st.chunks);
    s.skipped += rd(w->st.skipped);
    s.items_summed += rd(w->st.items_summed);
    s.late_writes += rd(w->st.late_writes);
    s.q8_chunks += rd(w->st.q8_chunks);
    s.r4_chunks += rd(w->st.r4_chunks);
    s.cc_chunks += rd(w->st.cc_chunks);
    s.numa_local_chunks += rd(w->st.numa_local_chunks);
    s.numa_steal_chunks += rd(w->st.numa_steal_chunks);
    s.dq_chunks += rd(w->st.dq_chunks), s.dq_skipped += rd(w->st.dq_skipped), s.dq_items += rd(w->st.dq_items);
    s.dq_busy_us += rd(w->st.dq_busy_us);
    {
      const double ap = rd(w->st.aperf) - (w->id < 64 ? base_ap_[w->id] : 0.0), mp = rd(w->st.mperf) - (w->id < 64 ? base_mp_[w->id] : 0.0);
      if (mp > 0) {
        s.aperf += ap, s.mperf += mp;
        const double r = ap / mp;
        s.ratio_min = s.ratio_min > 0 ? std::min(s.ratio_min, r) : r;
        s.ratio_max = std::max(s.ratio_max, r);
      }
    }
    s.busy_us += rd(w->st.busy_us);
    for (int t = 0; t < 64; ++t) {
      const uint64_t n = rd(w->st.chunk_n[t]);
      if (n) {
        s.chunk_us[t] = (s.chunk_us[t] * static_cast<double>(s.chunk_n[t]) + rd(w->st.chunk_us[t]) * static_cast<double>(n)) /
                        static_cast<double>(s.chunk_n[t] + n);
        s.chunk_rt_us[t] = (s.chunk_rt_us[t] * static_cast<double>(s.chunk_n[t]) + rd(w->st.chunk_rt_us[t]) * static_cast<double>(n)) /
                           static_cast<double>(s.chunk_n[t] + n);
        s.chunk_n[t] += n;
      }
    }
    if (const uint64_t n = rd(w->st.sum_n)) {
      s.sum_us = (s.sum_us * static_cast<double>(s.sum_n) + rd(w->st.sum_us) * static_cast<double>(n)) / static_cast<double>(s.sum_n + n);
      s.sum_n += n;
    }
  }
  s.chunks -= base_.chunks, s.skipped -= base_.skipped, s.items_summed -= base_.items_summed, s.late_writes -= base_.late_writes;
  s.q8_chunks -= base_.q8_chunks, s.r4_chunks -= base_.r4_chunks, s.cc_chunks -= base_.cc_chunks;
  s.numa_local_chunks -= base_.numa_local_chunks, s.numa_steal_chunks -= base_.numa_steal_chunks;
  s.busy_us -= base_.busy_us;
  s.dq_chunks -= base_.dq_chunks, s.dq_skipped -= base_.dq_skipped, s.dq_items -= base_.dq_items, s.dq_busy_us -= base_.dq_busy_us;
  for (int t = 0; t < 64; ++t) s.chunk_n[t] -= base_.chunk_n[t];
  s.sum_n -= base_.sum_n;
  return s;
}

void CpuLane::reset_stats() {
  base_ = {};
  for (int i = 0; i < 64; ++i) base_ap_[i] = base_mp_[i] = 0.0;
  for (const auto& w : wk_)
    if (w->id < 64) base_ap_[w->id] = rd(w->st.aperf), base_mp_[w->id] = rd(w->st.mperf);
  base_ = stats();
}

bool CpuLane::accepts(uint32_t type, Role role) {
  const int t = static_cast<int>(type);
  if (kern::lane::is_lane(t)) return role == Role::GateUp;  // L4 grid (48-50): R4 or canonical_row gather in compute_chunk
  if (kern::lane::is_nl3(t) || kern::lane::is_nl4(t)) return role == Role::GateUp;   // NL3 51-53 / NL4 56-57: gate / up only
  return cpu::fast_gu(type) || cpu::fast_down(type) || quant::dequant_supported(type);  // a fast kernel or the scalar one
}

int CpuLane::compute_chunk(int layer, int expert, int chunk, const float* x, int ldx, int T, double* out, int ldo, float* hbuf,
                           bool allow_hobbit_q4) const {
  if (layer < 0 || static_cast<size_t>(layer) >= L_.size() || expert < 0 || expert >= E_ || T < 0)
    fail("cpu_lane: compute_chunk out of bounds (layer={}, expert={}, T={})", layer, expert, T);
  LayerFmt f = L_[static_cast<size_t>(layer)];
  if (chunk < 0 || chunk >= f.nc)
    fail("cpu_lane: compute_chunk chunk={} out of bounds [0, {})", chunk, f.nc);
  HostExpert he = ex_[static_cast<size_t>(layer) * E_ + expert];
  if (live_) he.blob = live_[static_cast<size_t>(layer) * E_ + expert].load(std::memory_order_acquire);  // S5 tier
  if (allow_hobbit_q4 && cfg_.hobbit_q4 && he.hobbit_q4_blob && (H_ % 32) == 0 && (FF_ % 32) == 0) {
    he.blob = he.hobbit_q4_blob;
    he.r4_codes = nullptr;
    he.r4_hdr = nullptr;
    he.down_cc = nullptr;
    f.t_gu = 2u;   // GGML Q4_0
    f.t_down = 2u;
    f.gu_row = hobbit::q4_0_row_bytes(H_);
    f.down_row = hobbit::q4_0_row_bytes(FF_);
    f.slab_gu = static_cast<int64_t>(FF_) * f.gu_row;
    f.slab_down = static_cast<int64_t>(H_) * f.down_row;
    f.blob = 2 * f.slab_gu + f.slab_down;
  }
  if (!he.blob)
    fail("cpu_lane: null expert blob for layer {} expert {}", layer, expert);
  const int n0 = f.cb[chunk], nn = f.cb[chunk + 1] - n0;  // the chunk's neurons (ChunkGeom)
  const bool l4_gu = kern::lane::is_lane(static_cast<int>(f.t_gu));
  const bool nl_gu = kern::lane::is_nl3(static_cast<int>(f.t_gu)) || kern::lane::is_nl4(static_cast<int>(f.t_gu));
  const uint32_t base_gu = static_cast<uint32_t>(kern::lane::base(static_cast<int>(f.t_gu)));
  if ((l4_gu || nl_gu) &&
      (H_ != 2560 || nn <= 0 || (n0 & 3) != 0 || (nn & 3) != 0 ||
       (l4_gu && f.gu_row != 10LL * kern::lane::block_bytes(static_cast<int>(base_gu)))))
    fail("cpu_lane: lane/NL3/NL4 compute_chunk invalid geometry (type={}, H={}, n0={}, nn={}, gu_row={})",
         f.t_gu, H_, n0, nn, f.gu_row);
  const uint8_t* raw_gate = he.blob + static_cast<size_t>(n0) * f.gu_row;
  const uint8_t* raw_up = he.blob + f.slab_gu + static_cast<size_t>(n0) * f.gu_row;
  if (!he.r4_codes && l4_gu) {
    thread_local std::vector<uint8_t> l4_canon;
    const size_t rb = static_cast<size_t>(f.gu_row);
    l4_canon.resize(2 * static_cast<size_t>(nn) * rb);
    for (int r = 0; r < nn; ++r) {
      kern::lane::canonical_row(static_cast<int>(base_gu), he.blob, n0 + r, l4_canon.data() + static_cast<size_t>(r) * rb);
      kern::lane::canonical_row(static_cast<int>(base_gu), he.blob + f.slab_gu, n0 + r,
                                l4_canon.data() + static_cast<size_t>(nn + r) * rb);
    }
    raw_gate = l4_canon.data();
    raw_up = l4_canon.data() + static_cast<size_t>(nn) * rb;
  }
  // down weights of this chunk: the chunk-contiguous copy (HostExpert::down_cc: chunk c = its column slice of every
  // row, rows back to back, at d_model x the bytes of the columns before it) or the chunk's column slice of the slab
  const long dcol = cpu::down_col_offset(f.t_down, n0), dslice = cpu::down_col_offset(f.t_down, nn);
  if (dcol < 0 || dslice < 0)
    fail("cpu_lane: unaligned down chunk offset (type {}, n0 {}, nn {})", f.t_down, n0, nn);
  const uint8_t* down = he.down_cc ? he.down_cc + static_cast<size_t>(H_) * static_cast<size_t>(dcol) : he.blob + 2 * f.slab_gu + dcol;
  const size_t drb = he.down_cc ? static_cast<size_t>(dslice) : static_cast<size_t>(f.down_row);
  int path = he.down_cc ? kPathCc : 0;
#if defined(VX_E2_Q8)
  const auto gq = static_cast<e2::QType>(base_gu), dq = static_cast<e2::QType>(f.t_down);
  if (cpu::is_x86_simd(isa_) && cfg_.act_q8 && e2_q8_gu(base_gu, cfg_.act_q8_nl3, cfg_.act_q8_b32) && e2_q8_dn(f.t_down) &&
      (!he.r4_codes || e2::avx2::r4_q8_ok(gq))) {  // lossy int8 activations
    path |= kPathQ8;
    thread_local std::unique_ptr<E2Scratch> sc;
    if (!sc || sc->rows < T || sc->H != H_ || sc->nn < nn) sc = std::make_unique<E2Scratch>(std::max(T, kItemRows), H_, max_nn_);
    e2::quantize_act(x, ldx, T, H_, e2::act_kind(gq), sc->xq.a);
    float* g = sc->gu.data();
    float* u = g + static_cast<size_t>(T) * nn;
    if (he.r4_codes) {  // R4 copy: sign-magnitude form, bit-identical to the grid kernel on the raw rows
      path |= kPathR4;
      const int hb = cpu::r4_header_bytes(base_gu);
      const size_t cb = static_cast<size_t>(FF_) * H_ / 2, hbb = static_cast<size_t>(FF_) * (H_ / 256) * hb;
      const uint8_t* gc = he.r4_codes + static_cast<size_t>(n0) * H_ / 2;
      const uint8_t* gh = he.r4_hdr + static_cast<size_t>(n0) * (H_ / 256) * hb;
      for (int t0 = 0; t0 < T; t0 += 4) {
        const e2::ActQ v = act_rows(sc->xq.a, t0, std::min(4, T - t0));
        e2::avx2::rows_dot_r4(gq, gc, gh, nn, H_, v, g + static_cast<size_t>(t0) * nn, nn);
        e2::avx2::rows_dot_r4(gq, gc + cb, gh + hbb, nn, H_, v, u + static_cast<size_t>(t0) * nn, nn);
      }
    } else {
      const uint8_t* gate = raw_gate;
      const uint8_t* up = raw_up;
      for (int t0 = 0; t0 < T; t0 += 4) {
        const e2::ActQ v = act_rows(sc->xq.a, t0, std::min(4, T - t0));
        e2::avx2::rows_dot(gq, e2::avx2::kDefaultVar, gate, static_cast<size_t>(f.gu_row), nn, H_, v, g + static_cast<size_t>(t0) * nn, nn);
        e2::avx2::rows_dot(gq, e2::avx2::kDefaultVar, up, static_cast<size_t>(f.gu_row), nn, H_, v, u + static_cast<size_t>(t0) * nn, nn);
      }
    }
    float* h = sc->h.data();
    q8_silu_mul_avx2(g, u, h, T * nn);
    e2::quantize_act(h, nn, T, nn, e2::act_kind(dq), sc->hq.a);
    float* y = sc->y.data();
    for (int t0 = 0; t0 < T; t0 += 4)
      e2::avx2::rows_dot(dq, e2::avx2::kDefaultVar, down, drb, H_, nn, act_rows(sc->hq.a, t0, std::min(4, T - t0)),
                         y + static_cast<size_t>(t0) * H_, H_, he.down_cc ? 0 : cfg_.q8_pf_down);
    for (int t = 0; t < T; ++t) {
      double* dst = out + static_cast<size_t>(t) * ldo;
      const float* src = y + static_cast<size_t>(t) * H_;
      q8_cvt_f32_to_f64_avx2(src, dst, H_);
    }
    (void)hbuf;
    return path;
  }
#endif
  cpu::GuWeights gw;
  gw.type = base_gu;
  if (he.r4_codes) {  // fp32 R4: the same exact weights and FMA order as the raw rows (bit-equal)
    path |= kPathR4;
    const int hb = cpu::r4_header_bytes(base_gu);
    const size_t cb = static_cast<size_t>(FF_) * H_ / 2, hbb = static_cast<size_t>(FF_) * (H_ / 256) * hb;
    gw.r4 = true;
    gw.gate = he.r4_codes + static_cast<size_t>(n0) * H_ / 2;
    gw.up = he.r4_codes + cb + static_cast<size_t>(n0) * H_ / 2;
    gw.gate_hdr = he.r4_hdr + static_cast<size_t>(n0) * (H_ / 256) * hb;
    gw.up_hdr = he.r4_hdr + hbb + static_cast<size_t>(n0) * (H_ / 256) * hb;
  } else {
    gw.gate = raw_gate;
    gw.up = raw_up;
    gw.rb = static_cast<size_t>(f.gu_row);
    gw.gate_mat = he.blob, gw.up_mat = he.blob + f.slab_gu, gw.row0 = n0;  // NL3: L4 rows by index (gu_scalar)
  }
  const bool fitq_i8_allowed =
      cfg_.act_q8_fitq && fitq_cpu_i8_env_on() && cfg_.accum == cpu::Accum::F32 && cpu::is_x86_simd(isa_);
  const bool use_fitq_i8_gu =
      fitq_i8_allowed && !gw.r4 && quant::fitq::is_fitq(static_cast<int>(base_gu)) && (H_ % 128) == 0;
  if (use_fitq_i8_gu) {
    path |= kPathQ8;
    cpu::chunk_gate_up_q8(isa_, gw, nn, H_, x, ldx, T, hbuf, nn);
  } else {
    cpu::chunk_gate_up(isa_, gw, nn, H_, x, ldx, T, hbuf, nn, cfg_.accum);
  }
#if defined(VX_E2_Q8)
  static const bool hybrid_q8_dn = [] {
    const char* s_h = std::getenv("VX_E2_HYBRID_DOWN");
    return !s_h || !*s_h || std::atoi(s_h) != 0;
  }();
  if (hybrid_q8_dn && cpu::is_x86_simd(isa_) && cfg_.act_q8 && e2_q8_dn(f.t_down)) {
    const auto dq_kind = e2::act_kind(dq);
    if ((nn % e2::act_blk(dq_kind)) == 0) {
      path |= kPathQ8;
      thread_local std::unique_ptr<E2Scratch> sc;
      if (!sc || sc->rows < T || sc->H != H_ || sc->nn < nn)
        sc = std::make_unique<E2Scratch>(std::max(T, kItemRows), H_, max_nn_);
      e2::quantize_act(hbuf, nn, T, nn, dq_kind, sc->hq.a);
      float* y = sc->y.data();
      for (int t0 = 0; t0 < T; t0 += 4)
        e2::avx2::rows_dot(dq, e2::avx2::kDefaultVar, down, drb, H_, nn,
                           act_rows(sc->hq.a, t0, std::min(4, T - t0)),
                           y + static_cast<size_t>(t0) * H_, H_, he.down_cc ? 0 : cfg_.q8_pf_down);
      for (int t = 0; t < T; ++t) {
        double* dst = out + static_cast<size_t>(t) * ldo;
        const float* src = y + static_cast<size_t>(t) * H_;
        q8_cvt_f32_to_f64_avx2(src, dst, H_);
      }
      return path;
    }
  }
#endif
  const bool use_fitq_i8_dn =
      fitq_i8_allowed && quant::fitq::is_fitq(static_cast<int>(f.t_down)) && (nn % 128) == 0;
  if (use_fitq_i8_dn) {
    path |= kPathQ8;
    cpu::chunk_down_q8(isa_, f.t_down, down, drb, H_, nn, hbuf, nn, T, out, ldo);
  } else {
    cpu::chunk_down(isa_, f.t_down, down, drb, H_, nn, hbuf, nn, T, out, ldo, cfg_.accum);
  }
  return path;
}

void CpuLane::maybe_delay(Worker* w) {
  if (cfg_.delay_max_us <= 0 || cfg_.delay_prob <= 0) return;
  const uint64_t r = xorshift(w->rng);
  if (static_cast<double>(r % 1000000) * 1e-6 >= cfg_.delay_prob) return;
  const double us = static_cast<double>(xorshift(w->rng) % 1000000) * 1e-6 * cfg_.delay_max_us;
  const double t0 = now_us();
  while (now_us() - t0 < us && !stop_.load(std::memory_order_relaxed)) VX_PAUSE();
}

void CpuLane::process(Worker* w, int a, uint32_t pub, uint32_t unit, bool retired) {
  const AreaHdr* h = v_.hdr(a);
  const uint32_t nch = h->n_chunks;
  const uint32_t expected = h->n_units;
  const uint64_t generation = h->area_generation;
  if (!nch || nch > static_cast<uint32_t>(NC_) || nch > static_cast<uint32_t>(v_.L.NC) || unit >= expected || h->n_items > kMaxItems) {
    bump(w->st.late_writes, uint64_t{1});
    if (drain_) drain_->report_fault(a, pub, generation, kDrainBadShape);
    return;
  }
  const int k = static_cast<int>(unit / nch), c = static_cast<int>(unit % nch);
  if (k < 0 || k >= static_cast<int>(h->n_items) || k >= kMaxItems) {
    bump(w->st.late_writes, uint64_t{1});
    if (drain_) drain_->report_fault(a, pub, generation, kDrainBadShape);
    return;
  }
  const int j = h->slot[k];
  if (j < 0 || j >= kMaxItems) {
    bump(w->st.late_writes, uint64_t{1});
    if (drain_) drain_->report_fault(a, pub, generation, kDrainBadShape);
    return;
  }
  exec::WorkDesc* d = v_.desc(a, j, c);
  const ItemRec* it = v_.item(a, j);
  if (it->pub != pub) {
    // not a unit of this publication (the GPU closes the claim word before it rewrites an area, so this does not happen;
    // if it ever does, touching the slot's words would corrupt another publication's item): count it, write nothing
    bump(w->st.late_writes, uint64_t{1});
    return;
  }
  const uint32_t t = d->ticket;
  const int T = it->n_rows;
  if (T < 0 || T > v_.L.IR || T > kItemRows || it->layer < 0 || static_cast<size_t>(it->layer) >= L_.size() ||
      c < 0 || c >= L_[static_cast<size_t>(it->layer)].nc || it->expert < 0 || it->expert >= E_) {
    bump(w->st.late_writes, uint64_t{1});
    if (drain_) drain_->report_fault(a, pub, generation, kDrainBadShape);
    return;
  }
  CpuPubDiag* dg = nullptr;  // sched_log: this publication's record, if the window thread opened it
  if (diag_ && !retired) {
    CpuPubDiag& r = diag_[pub % kDiagPubs];
    if (std::atomic_ref<uint64_t>(r.tag).load(std::memory_order_acquire) == pub) dg = &r, dg_min(r.claim_min, platform::now_ns());
  }
  maybe_delay(w);  // a producer that starts late
  bool faulted = has_fault();
  bool skipped = retired || faulted || exec::vx_reached(ld_acq(&d->take), t);
  if (!skipped) {
    try {
      const uint64_t c0 = dg ? platform::now_ns() : 0;
      const double t0 = now_us();
      const exec::WorkRow* rows = v_.rows(a, j);
      for (int r = 0; r < T; ++r) {
        if (rows[r].row < 0 || rows[r].row >= v_.L.MR)
          fail("cpu_lane: row {} out of range [0, {})", rows[r].row, v_.L.MR);
        std::memcpy(w->xbuf.data() + static_cast<size_t>(r) * H_, v_.x(a, rows[r].row), sizeof(float) * H_);
      }
      // partial rows of this chunk: partial(a, j, r, c) for r = 0..T-1, stride NC * H between rows
      const bool allow_hobbit = (it->flags & kItemFlagHobbitLow4) != 0u;
      const int path = compute_chunk(it->layer, it->expert, c, w->xbuf.data(), H_, T, v_.partial(a, j, 0, c), static_cast<int>(v_.L.NC) * H_, w->hbuf.data(), allow_hobbit);
      if (cfg_.sim_ram_gbs > 0) {
        const LayerFmt& lf_mc = L_[it->layer];
        const double ch_bytes = static_cast<double>(lf_mc.blob) / std::max(1, lf_mc.nc);
        const double raw_bus_ns = ch_bytes / cfg_.sim_ram_gbs;
        const uint64_t bus_ns = static_cast<uint64_t>(std::isfinite(raw_bus_ns) ? std::clamp(raw_bus_ns, 0.0, 1e12) : 0.0);
        const uint64_t t0_ns = static_cast<uint64_t>(t0 * 1e3);
        uint64_t cur = mc_cursor_ns_.load(std::memory_order_relaxed), target;
        do {
          const uint64_t base = std::max(cur, t0_ns);
          target = base + bus_ns;
        } while (!mc_cursor_ns_.compare_exchange_weak(cur, target, std::memory_order_relaxed));
        while (platform::now_ns() < target && !stop_.load(std::memory_order_relaxed)) VX_PAUSE();
      }
      if (w->e_core && cfg_.e_slow_us > 0.0) {
        const uint64_t target_ns = platform::now_ns() + static_cast<uint64_t>(cfg_.e_slow_us * 1e3);
        while (platform::now_ns() < target_ns && !stop_.load(std::memory_order_relaxed)) VX_PAUSE();
      }
      const double dt = now_us() - t0;
      if (dg) {
        const uint64_t c1 = platform::now_ns();
        dg_min(dg->start_min, c0), dg_max(dg->end_max, c1), dg_max(dg->item_last_end[k], c1);
        std::atomic_ref<uint64_t>(dg->busy_ns).fetch_add(c1 - c0, std::memory_order_relaxed);
        std::atomic_ref<uint32_t>(dg->chunks).fetch_add(1u, std::memory_order_relaxed);
      }
      bump(w->st.busy_us, dt);
      if (path & kPathQ8) bump(w->st.q8_chunks, uint64_t{1});
      if (path & kPathR4) bump(w->st.r4_chunks, uint64_t{1});
      if (path & kPathCc) bump(w->st.cc_chunks, uint64_t{1});
      const LayerFmt& lf = L_[it->layer];
      const uint32_t ty = lf.t_gu & 63;
      const double per = dt / std::max(1, T) * cpu::kChunk / std::max(1, lf.cb[c + 1] - lf.cb[c]);  // per 64-neuron chunk
      const double rt = dt * cpu::kChunk / std::max(1, lf.cb[c + 1] - lf.cb[c]);  // wall-clock chunk time across all rows
      static const bool dyn_ewma_clamp = [] {
        const char* s = std::getenv("VX_CPU_EWMA_CLAMP");
        return !s || !*s || std::atoi(s) != 0;
      }();
      const double cap_per = dyn_ewma_clamp ? (w->st.chunk_n[ty] ? std::max(350.0, 3.0 * w->st.chunk_us[ty]) : 2500.0) : 350.0;
      const double cap_rt = dyn_ewma_clamp ? (w->st.chunk_n[ty] ? std::max(350.0 * std::max(1, T), 3.0 * w->st.chunk_rt_us[ty]) : 2500.0 * std::max(1, T))
                                           : 350.0 * std::max(1, T);
      const double per_c = std::min(per, cap_per);
      const double rt_c = std::min(rt, cap_rt);
      wr(w->st.chunk_us[ty], w->st.chunk_n[ty] ? 0.9 * w->st.chunk_us[ty] + 0.1 * per_c : per_c);
      wr(w->st.chunk_rt_us[ty], w->st.chunk_n[ty] ? 0.9 * w->st.chunk_rt_us[ty] + 0.1 * rt_c : rt_c);
      bump(w->st.chunk_n[ty], uint64_t{1});
      bump(w->st.chunks, uint64_t{1});
      maybe_delay(w);  // a late producer: finished, but its done word arrives late
      if (d->ticket != t || it->pub != pub) bump(w->st.late_writes, uint64_t{1});  // the slot moved on while we computed (drain broken)
    } catch (...) {
      record_worker_fault(std::current_exception());
      skipped = true;
      faulted = true;
      bump(w->st.skipped, uint64_t{1});
      if (dg) std::atomic_ref<uint32_t>(dg->skipped).fetch_add(1u, std::memory_order_relaxed);
    }
  } else {
    bump(w->st.skipped, uint64_t{1});
    if (dg) std::atomic_ref<uint32_t>(dg->skipped).fetch_add(1u, std::memory_order_relaxed);
  }
  if (!skipped && !faulted && !has_fault()) st_rel(&v_.done_chunk(a, j, c)->by_cpu, t);
  // item aggregation: the last finisher sums the partials in chunk order, then publishes the item word
  std::atomic_ref<uint64_t> ag(*v_.agg(a, j));
  uint64_t o = ag.load(std::memory_order_acquire), nv;
  uint32_t done, skip;
  do {
    const bool same = static_cast<uint32_t>(o >> 32) == t;
    done = (same ? static_cast<uint32_t>((o >> 16) & 0xffff) : 0u) + 1;
    skip = (same ? static_cast<uint32_t>(o & 0xffff) : 0u) + (skipped ? 1u : 0u);
    nv = agg_pack(t, done, skip);
  } while (!ag.compare_exchange_weak(o, nv, std::memory_order_acq_rel, std::memory_order_acquire));
  if (done == nch) {
    if (skip == 0) {
      const double s0 = now_us();
      // Vectorized 256-value block accumulation, chunk by chunk: each output element still sums its partials in chunk
      // order in double and rounds to float once (bits unchanged), using SIMD vector additions across columns
      const double* p[kMaxChunks];
      for (int r = 0; r < T; ++r) {
        float* s = v_.sum(a, j, r);
        for (uint32_t cc = 0; cc < nch; ++cc) p[cc] = v_.partial(a, j, r, static_cast<int>(cc));
        int i0 = 0;
#if defined(VX_E2_Q8)
        if (cpu::is_x86_simd(isa_)) i0 = sum_partials_avx2(p, nch, s, H_);
#endif
        for (int i = i0; i < H_; ++i) {
          double acc = p[0][i];
          for (uint32_t cc = 1; cc < nch; ++cc) acc += p[cc][i];
          s[i] = static_cast<float>(acc);
        }
      }
      bump(w->st.items_summed, uint64_t{1});
      const double ds = now_us() - s0;
      wr(w->st.sum_us, w->st.sum_n ? 0.9 * w->st.sum_us + 0.1 * ds : ds);
      bump(w->st.sum_n, uint64_t{1});
    }
    if (skip == 0 && !faulted && !has_fault()) st_rel(&v_.done_item(a, j)->by_cpu, t);
    // Always publish slot-drain completion (by_gpu word on done_item) once all nch chunks finish
    // or are skipped/faulted, so k_plan/k_route_plan can safely reuse item slot j on future windows.
    st_rel(&v_.done_item(a, j)->by_gpu, t);
    if (dg) {
      std::atomic_ref<uint64_t>(dg->item_done[k]).store(platform::now_ns(), std::memory_order_relaxed);
      std::atomic_ref<uint16_t>(dg->item_rows[k]).store(static_cast<uint16_t>(T), std::memory_order_relaxed);
    }
  }
  // Final generation check also rejects a stale worker after same-pub reuse/wrap.
  if (ld_acq(&h->prog) != pub || h->area_generation != generation) {
    bump(w->st.late_writes, uint64_t{1});
    if (drain_) drain_->report_fault(a, pub, generation, kDrainStaleFin);
    return;
  }
  if (retired && drain_) drain_->retired_unit(a, pub, generation);
  // LAST area access is the successful fin CAS. Nothing below it reads metadata, source or partial buffers.
  // The GPU reuse publisher / host endpoint acquires this existing word; no worker-side post-fin finalizer.
  // finished with the area: the GPU may republish it once every unit of this publication is counted here
  std::atomic_ref<uint64_t> fn(*v_.fin(a));
  uint64_t f = fn.load(std::memory_order_acquire);
  for (;;) {
    // A stale finisher must never replace another publication's completion word.
    // Retired units follow the same path after GPU choices are final or a stopped-GPU close.
    if (static_cast<uint32_t>(f >> 32) != pub || static_cast<uint32_t>(f) >= expected) {
      bump(w->st.late_writes, uint64_t{1});
      if (drain_) drain_->report_fault(a, pub, generation,
          static_cast<uint32_t>(f >> 32) != pub ? kDrainStaleFin : kDrainOvercount);
      return;  // preserve the other generation; never manufacture completion
    }
    if (fn.compare_exchange_weak(f, f + 1, std::memory_order_acq_rel, std::memory_order_acquire)) break;
  }
}

bool CpuLane::try_one_numa(Worker* w, uint32_t g) {
  auto lock_area = [&](int a) {
    while (area_q_[a].lock.test_and_set(std::memory_order_acquire)) VX_PAUSE();
  };
  auto unlock_area = [&](int a) {
    area_q_[a].lock.clear(std::memory_order_release);
  };
  auto sync_area_locked = [&](int a, uint32_t p, const AreaHdr* h) {
    AreaNumaQueue& aq = area_q_[a];
    if (aq.pub == p && aq.generation == h->area_generation) return;
    aq.pub = p;
    aq.generation = h->area_generation;
    aq.n_units = h->n_units;
    aq.n_chunks = h->n_chunks;
    aq.n_items = std::min<uint32_t>(h->n_items, kMaxItems);
    aq.taken_bits[0] = aq.taken_bits[1] = aq.taken_bits[2] = aq.taken_bits[3] = 0;
    for (uint32_t k = 0; k < aq.n_items; ++k) {
      if (h->slot[k] >= kMaxItems) {
        aq.item_node[k] = -1;
        continue;
      }
      const ItemRec* it = v_.item(a, h->slot[k]);
      const size_t eidx = (it->layer >= 0 && it->expert >= 0)
                              ? (static_cast<size_t>(it->layer) * static_cast<size_t>(E_) + static_cast<size_t>(it->expert))
                              : expert_numa_.size();
      aq.item_node[k] = (eidx < expert_numa_.size()) ? expert_numa_[eidx] : int8_t{-1};
    }
  };

  int best = -1;
  uint32_t best_p = 0;
  for (int a = 0; a < kAreas; ++a) {
    const uint32_t p = ld_acq(&v_.hdr(a)->prog);
    if (p == 0 || !exec::vx_reached(g, p)) continue;
    if (drain_ && ld_acq(&v_.hdr(a)->close_request) == 1) {
      uint32_t ret_units[kMaxItems * kMaxChunks];
      uint32_t n_ret = 0;
      bool closed = false;
      lock_area(a);
      LayerDrainOwner::CloseBatch batch;
      if (drain_->try_close(a, p, batch)) {
        if (batch.first < batch.end) {
          const AreaHdr* h = v_.hdr(a);
          sync_area_locked(a, p, h);
          AreaNumaQueue& aq = area_q_[a];
          const uint32_t lim = std::min<uint32_t>(batch.end, kMaxItems * kMaxChunks);
          for (uint32_t u = 0; u < lim; ++u) {
            const uint64_t bit = uint64_t{1} << (u & 63u);
            if (!(aq.taken_bits[u >> 6] & bit)) {
              aq.taken_bits[u >> 6] |= bit;
              ret_units[n_ret++] = u;
            }
          }
        }
        closed = true;
      }
      unlock_area(a);
      if (closed) {
        for (uint32_t i = 0; i < n_ret; ++i) process(w, a, p, ret_units[i], true);
        return true;
      }
    }
    const uint64_t c = std::atomic_ref<uint64_t>(*v_.claim(a)).load(std::memory_order_acquire);
    if (static_cast<uint32_t>(c >> 32) != p || static_cast<uint32_t>(c) >= v_.hdr(a)->n_units) continue;
    if (best < 0 || static_cast<int32_t>(p - best_p) < 0) best = a, best_p = p;
  }
  if (best < 0) return false;
  if (w->e_core && !cfg_.e_take_grade0) return false;
  maybe_delay(w);

  uint32_t chosen_u = 0;
  bool local_hit = false;
  lock_area(best);
  {
    const AreaHdr* h = v_.hdr(best);
    if (ld_acq(&h->prog) != best_p) {
      unlock_area(best);
      return true;
    }
    const uint32_t n = h->n_units;
    if (!n || n > kMaxItems * kMaxChunks || !h->n_chunks || h->n_items > kMaxItems) {
      unlock_area(best);
      return false;
    }
    std::atomic_ref<uint64_t> cl(*v_.claim(best));
    uint64_t c = cl.load(std::memory_order_acquire);
    for (;;) {
      if (static_cast<uint32_t>(c >> 32) != best_p || static_cast<uint32_t>(c) >= n) {
        unlock_area(best);
        return true;
      }
      if (w->e_core && cfg_.e_tail_guard && !cfg_.p_cpus.empty() &&
          static_cast<uint32_t>(c) + static_cast<uint32_t>(cfg_.p_cpus.size()) >= n) {
        unlock_area(best);
        return false;
      }
      if (cl.compare_exchange_weak(c, c + 1, std::memory_order_acq_rel, std::memory_order_acquire)) break;
    }
    sync_area_locked(best, best_p, h);
    AreaNumaQueue& aq = area_q_[best];
    bool picked = false;
    if (w->numa_node >= 0) {
      for (uint32_t k = 0; k < aq.n_items && !picked; ++k) {
        if (aq.item_node[k] != static_cast<int8_t>(w->numa_node)) continue;
        const uint32_t base_u = k * aq.n_chunks;
        for (uint32_t ch = 0; ch < aq.n_chunks; ++ch) {
          const uint32_t u = base_u + ch;
          if (u >= n) break;
          const uint64_t bit = uint64_t{1} << (u & 63u);
          if (!(aq.taken_bits[u >> 6] & bit)) {
            aq.taken_bits[u >> 6] |= bit;
            chosen_u = u;
            local_hit = true;
            picked = true;
            break;
          }
        }
      }
    }
    if (!picked) {
      for (uint32_t u = 0; u < n; ++u) {
        const uint64_t bit = uint64_t{1} << (u & 63u);
        if (!(aq.taken_bits[u >> 6] & bit)) {
          aq.taken_bits[u >> 6] |= bit;
          chosen_u = u;
          picked = true;
          break;
        }
      }
    }
    if (!picked) chosen_u = static_cast<uint32_t>(c);
  }
  unlock_area(best);
  if (local_hit) bump(w->st.numa_local_chunks, uint64_t{1});
  else bump(w->st.numa_steal_chunks, uint64_t{1});
  process(w, best, best_p, chosen_u);
  return true;
}

bool CpuLane::try_one(Worker* w, uint32_t g) {
  if (numa_queue_on_) return try_one_numa(w, g);
  int best = -1;
  uint32_t best_p = 0;
  for (int a = 0; a < kAreas; ++a) {
    const uint32_t p = ld_acq(&v_.hdr(a)->prog);
    if (p == 0 || !exec::vx_reached(g, p)) continue;  // never published, or being rewritten for a newer publication
    if (drain_) {
      LayerDrainOwner::CloseBatch batch;
      if (drain_->try_close(a, p, batch)) {
        for (uint32_t u = batch.first; u < batch.end; ++u) process(w, a, p, u, true);
        return true;
      }
    }
    const uint64_t c = std::atomic_ref<uint64_t>(*v_.claim(a)).load(std::memory_order_acquire);
    if (static_cast<uint32_t>(c >> 32) != p || static_cast<uint32_t>(c) >= v_.hdr(a)->n_units) continue;
    if (best < 0 || static_cast<int32_t>(p - best_p) < 0) best = a, best_p = p;
  }
  if (best < 0) return false;
  if (w->e_core && !cfg_.e_take_grade0) return false;
  std::atomic_ref<uint64_t> cl(*v_.claim(best));
  uint64_t c = cl.load(std::memory_order_acquire);
  maybe_delay(w);  // test knob: widens the window in which the GPU may start rewriting the area (claim word closed first)
  const uint32_t n = v_.hdr(best)->n_units;
  for (;;) {
    if (static_cast<uint32_t>(c >> 32) != best_p || static_cast<uint32_t>(c) >= n) return true;  // taken by others: rescan
    if (w->e_core && cfg_.e_tail_guard && !cfg_.p_cpus.empty() &&
        static_cast<uint32_t>(c) + static_cast<uint32_t>(cfg_.p_cpus.size()) >= n)
      return false;  // leave the tail wave of chunks to fast P-cores so a slow E-core never stalls k_join
    if (cl.compare_exchange_weak(c, c + 1, std::memory_order_acq_rel, std::memory_order_acquire)) break;
  }
  process(w, best, best_p, static_cast<uint32_t>(c));
  return true;
}

// Deferred tail-expert queue (offload/defer_queue.h): claim one chunk from the oldest open slot when try_one found no
// primary area unit, up to dq_.max_workers concurrent workers; cancelled slots count as skipped so the slot drains.
bool CpuLane::try_dq(Worker* w) {
  if (w->e_core) return false;
  const uint32_t head = ld_acq(dq_.head);
  if (w->dq_idle && head == w->dq_seen) return false;  // nothing published since this worker's last empty scan
  if (dq_active_.load(std::memory_order_relaxed) >= dq_.max_workers) return false;
  int best = -1;
  uint32_t bt = 0;
  for (int s = 0; s < dq_.n; ++s) {
    DqSlot* q = dq_.slot + s;
    const uint64_t c = std::atomic_ref<uint64_t>(q->claim).load(std::memory_order_acquire);
    const uint32_t t = static_cast<uint32_t>(c >> 32);
    if (t == 0 || static_cast<int>(static_cast<uint32_t>(c)) >= q->nch) continue;
    if (best < 0 || static_cast<int32_t>(t - bt) < 0) best = s, bt = t;
  }
  if (best < 0) {
    w->dq_idle = true, w->dq_seen = head;
    return false;
  }
  w->dq_idle = false;
  DqSlot* q = dq_.slot + best;
  std::atomic_ref<uint64_t> cl(q->claim);
  uint64_t c = cl.load(std::memory_order_acquire);
  for (;;) {
    if (static_cast<uint32_t>(c >> 32) != bt || static_cast<int>(static_cast<uint32_t>(c)) >= q->nch) return true;  // rescan
    if (cl.compare_exchange_weak(c, c + 1, std::memory_order_acq_rel, std::memory_order_acquire)) break;
  }
  dq_active_.fetch_add(1, std::memory_order_relaxed);
  const int ch = static_cast<int>(static_cast<uint32_t>(c)), nch = q->nch;
  maybe_delay(w);  // test knob (s3:delay_us): a chunk that starts late, so the carry cancels more slots
  bool skipped = ld_acq(&q->cancel) == bt || has_fault();
  double* part = dq_.part + static_cast<size_t>(best) * dq_.NC * H_;
  if (!skipped) {
    try {
      const double t0 = now_us();
      if (ch < 0 || ch >= dq_.NC || nch <= 0 || nch > dq_.NC || q->layer < 0 ||
          static_cast<size_t>(q->layer) >= L_.size() || q->expert < 0 || q->expert >= E_)
        fail("cpu_lane: dq slot out of range (ch={}, nch={}, layer={}, expert={})", ch, nch, q->layer, q->expert);
      std::memcpy(w->xbuf.data(), dq_.x + static_cast<size_t>(best) * H_, sizeof(float) * H_);
      const bool allow_hobbit = (q->flags & static_cast<uint32_t>(kItemFlagHobbitLow4)) != 0u;
      compute_chunk(q->layer, q->expert, ch, w->xbuf.data(), H_, 1, part + static_cast<size_t>(ch) * H_, H_, w->hbuf.data(), allow_hobbit);
      bump(w->st.dq_busy_us, now_us() - t0);
      bump(w->st.dq_chunks, uint64_t{1});
      maybe_delay(w);  // a late producer: its done word arrives after the carry looked
    } catch (...) {
      record_worker_fault(std::current_exception());
      skipped = true;
      bump(w->st.dq_skipped, uint64_t{1});
    }
  } else {
    bump(w->st.dq_skipped, uint64_t{1});
  }
  std::atomic_ref<uint64_t> ag(q->agg);
  uint64_t o = ag.load(std::memory_order_acquire), nv;
  uint32_t cnt, sk;
  do {
    const bool same = static_cast<uint32_t>(o >> 32) == bt;
    cnt = (same ? static_cast<uint32_t>((o >> 16) & 0xffff) : 0u) + 1;
    sk = (same ? static_cast<uint32_t>(o & 0xffff) : 0u) + (skipped ? 1u : 0u);
    nv = (static_cast<uint64_t>(bt) << 32) | (static_cast<uint64_t>(cnt) << 16) | sk;
  } while (!ag.compare_exchange_weak(o, nv, std::memory_order_acq_rel, std::memory_order_acquire));
  if (static_cast<int>(cnt) == nch && sk == 0) {  // the last chunk: the cell's output, partials summed in chunk order
    float* r = dq_.res + static_cast<size_t>(best) * H_;
    for (int i = 0; i < H_; ++i) {
      double acc = part[i];
      for (int k = 1; k < nch; ++k) acc += part[static_cast<size_t>(k) * H_ + i];
      r[i] = static_cast<float>(acc);
    }
    st_rel(&q->done, bt);
    bump(w->st.dq_items, uint64_t{1});
  }
  // the chunk's last access of the slot: k_plan rewrites it only once fin counts every chunk
  std::atomic_ref<uint64_t> fn(q->fin);
  uint64_t f = fn.load(std::memory_order_acquire);
  for (;;) {
    if (static_cast<uint32_t>(f >> 32) != bt) {
      bump(w->st.late_writes, uint64_t{1});
      break;
    }
    if (fn.compare_exchange_weak(f, f + 1, std::memory_order_acq_rel, std::memory_order_acquire)) break;
  }
  dq_active_.fetch_sub(1, std::memory_order_relaxed);
  return true;
}

void CpuLane::record_worker_fault(std::exception_ptr ep) noexcept {
  if (!ep) return;
  std::lock_guard<std::mutex> lk(fault_mu_);
  if (!worker_exc_) worker_exc_ = std::move(ep);
  worker_fault_.store(true, std::memory_order_release);
}

void CpuLane::rethrow_if_faulted() {
  if (!worker_fault_.load(std::memory_order_acquire)) return;
  std::exception_ptr ep;
  {
    std::lock_guard<std::mutex> lk(fault_mu_);
    ep = worker_exc_;
    worker_exc_ = nullptr;
    worker_fault_.store(false, std::memory_order_release);
  }
  if (ep) std::rethrow_exception(ep);
}

void CpuLane::run(Worker* w) {
  try {
  const auto& cpus = cfg_.p_cpus;
  if (!w->e_core && w->id < static_cast<int>(cpus.size())) platform::pin_current_thread(cpus[static_cast<size_t>(w->id)]);
  else if (w->e_core) platform::pin_current_thread(cfg_.e_cpus[static_cast<size_t>(w->id) - cpus.size()]);
  {
    // Reallocate and first-touch worker activation scratch buffers on this worker's pinned core / local NUMA node.
    std::vector<float> lx(w->xbuf.size(), 0.f);
    std::vector<float> lh(w->hbuf.size(), 0.f);
    w->xbuf.swap(lx);
    w->hbuf.swap(lh);
  }
#if defined(__linux__)
  if (cfg_.wake) prctl(PR_SET_TIMERSLACK, 1000UL, 0, 0, 0);  // keep a 50 us nap near 50 us instead of ~100 us (default slack 50 us)
#endif
  double idle_since = now_us();
#if defined(VX_RDPRU)
  // Sample this pinned core's APERF / MPERF counters since worker start every 64 loop iterations
  const bool clk = rdpru_ok();
  const uint64_t a0 = clk ? rdpru(1) : 0, m0 = clk ? rdpru(0) : 0;
  uint32_t turns = 0;
  auto clk_update = [&] {
    if (!clk) return;
    const uint64_t m = rdpru(0), a = rdpru(1);
    wr(w->st.mperf, static_cast<double>(m - m0));
    wr(w->st.aperf, static_cast<double>(a - a0));
  };
#endif
  static const bool s7_opt = [] {
    const char* s = std::getenv("VX_S7_OPT");
    return !s || !*s || std::atoi(s) != 0;
  }();
  while (!stop_.load(std::memory_order_relaxed)) {
#if defined(VX_RDPRU)
    if ((++turns & 63) == 0) clk_update();
#endif
    const uint32_t g = ld_acq(&v_.g()->prog);
    if (try_one(w, g) || (dq_.slot && try_dq(w))) {
      idle_since = now_us();
      continue;
    }
    if (ld_acq(&v_.g()->sleep) != 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      continue;
    }
    const uint32_t wo = ld_acq(&v_.g()->window_open);
    if (cfg_.spin_window && wo == 1u) {  // inside an active stage window: spin without sleeping
      for (int i = 0; i < 16; ++i) VX_PAUSE();
      idle_since = now_us();
      continue;
    }
    if (s7_opt && cfg_.spin_window && wo == 2u) {  // armed stage waiting for previous stage's handoff: yield without sleeping
      for (int i = 0; i < 4; ++i) VX_PAUSE();
      std::this_thread::yield();
      continue;
    }
#if defined(__linux__)
    if (s7_opt && cfg_.spin_window && cfg_.wake && wo == 0u) {
      // wo == 0u: stage idle (50 ms wait, woken by host FUTEX_WAKE_PRIVATE into 1u or armed 2u)
      timespec ts{0, 50000000};
      syscall(SYS_futex, &v_.g()->window_open, FUTEX_WAIT_PRIVATE, wo, &ts, nullptr, 0);
      if (ld_acq(&v_.g()->window_open) != 0u) idle_since = now_us();
      continue;
    }
#elif defined(_WIN32)
    if (s7_opt && cfg_.spin_window && cfg_.wake && wo == 0u) {
      uint32_t expected = 0u;
      WaitOnAddress(const_cast<uint32_t*>(&v_.g()->window_open), &expected, sizeof(uint32_t), 50);
      if (ld_acq(&v_.g()->window_open) != 0u) idle_since = now_us();
      continue;
    }
#endif
    if (now_us() - idle_since < cfg_.spin_us) {
      for (int i = 0; i < 16; ++i) VX_PAUSE();
    } else {
#if defined(__linux__)
      if (cfg_.wake && ld_acq(&v_.g()->window_open) == 0) {
        // Between windows, wait on window_open itself; before_launch stores 1 and wakes the workers,
        // which then spin again (spin_us) through the window's first layers instead of finishing a 50 us nap
        timespec ts{0, 50000};
        syscall(SYS_futex, &v_.g()->window_open, FUTEX_WAIT_PRIVATE, 0u, &ts, nullptr, 0);
        if (ld_acq(&v_.g()->window_open) != 0) idle_since = now_us();
        continue;
      }
#elif defined(_WIN32)
      if (cfg_.wake && ld_acq(&v_.g()->window_open) == 0) {
        uint32_t expected = 0u;
        WaitOnAddress(const_cast<uint32_t*>(&v_.g()->window_open), &expected, sizeof(uint32_t), 1);
        if (ld_acq(&v_.g()->window_open) != 0) idle_since = now_us();
        continue;
      }
#endif
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
#if defined(VX_RDPRU)
  clk_update();
#endif
  } catch (...) {
    record_worker_fault(std::current_exception());
  }
}

}  // namespace vx::offload
