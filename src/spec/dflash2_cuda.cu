// Separate fast-compiling CUDA translation unit for DFlash2 tap capture & live 4+1 / 4+2 GPU block-diffusion drafting.
#include "spec/dflash2_bridge.h"
#include "spec/dflash2_pin.h"
#include "spec/solo_lookahead.h"
#include "spec/dflash2_engine.cuh"
#include "spec/drafter_file.h"
#include "platform/platform.h"

#include <cuda_fp16.h>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#if defined(__linux__)
#include <execinfo.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#include <immintrin.h>
#endif

#include "exec/window.h"
#include "gguf/gguf.h"

namespace vx::spec::dflash2 {
namespace {

struct D2DevGuard {
  int prev = -1;
  D2DevGuard() {
    if (cudaGetDevice(&prev) != cudaSuccess) {
      (void)cudaGetLastError();
      prev = -1;
    }
  }
  ~D2DevGuard() { if (prev >= 0) (void)cudaSetDevice(prev); }
};

inline void d2_ck(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error(std::string("dflash2: ") + what + ": " + cudaGetErrorString(err));
  }
}

inline void cpu_pause() {
#if defined(_MSC_VER)
  _mm_pause();
#elif defined(__x86_64__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield");
#endif
}

}  // namespace

TapConfig resolve_tap_config(int hidden_size, int target_body_layers) {
  TapConfigInputs in;
  in.hidden_size = hidden_size;
  in.target_body_layers = target_body_layers;
  if (const char* ev = std::getenv("VX_DFLASH2_TAP_MODE"); ev && *ev) in.env_tap_mode = ev;
  if (const char* ev = std::getenv("VX_DFLASH2_TAP_LAYERS"); ev && *ev) in.env_tap_layers = ev;
  D2Config cfg;
  if (const auto md = vx::platform::env_utf8("VX_DFLASH2_MODEL"); md && !md->empty()) {
    if (parse_d2_config_json(*md, cfg)) {
      in.have_model_cfg = true;
      in.cfg_has_tap_attn_mix = cfg.has_tap_attn_mix;
      in.cfg_tap_attn_mix = cfg.tap_attn_mix;
      in.cfg_tap_layers = cfg.tap_layers;
    }
  }
  return resolve_tap_config_from_inputs(in);
}

namespace {

inline int tap_row_layers() {
  return tap_dump_enabled() ? (kNumTapLayers + 1) : kNumTapLayers;
}

inline int64_t steady_now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

__global__ void tap_hc4_mean_kernel(const exec::WindowHeader* hdr, int max_rows,
                                    const float* __restrict__ hyper, int H, int HC,
                                    int slot, int row_layers, __half* __restrict__ tap_buf) {
  const int r = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (r >= hdr->n_rows || r >= max_rows || i >= H) return;
  const float* base = hyper + static_cast<int64_t>(r) * static_cast<int64_t>(HC) * static_cast<int64_t>(H) + i;
  float sum = 0.0f;
  if (HC == 4) {
    sum = 0.25f * (base[0] + base[H] + base[2 * H] + base[3 * H]);
  } else {
    for (int s = 0; s < HC; ++s) sum += base[static_cast<int64_t>(s) * H];
    sum /= static_cast<float>(HC);
  }
  tap_buf[(static_cast<int64_t>(r) * row_layers + slot) * H + i] = __float2half_rn(sum);
}

__global__ void tap_hc4_mean_plain_kernel(int n_rows, int max_rows,
                                          const float* __restrict__ hyper, int H, int HC,
                                          int slot, int row_layers, __half* __restrict__ tap_buf) {
  const int r = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (r >= n_rows || r >= max_rows || i >= H) return;
  const float* base = hyper + static_cast<int64_t>(r) * static_cast<int64_t>(HC) * static_cast<int64_t>(H) + i;
  float sum = 0.0f;
  if (HC == 4) {
    sum = 0.25f * (base[0] + base[H] + base[2 * H] + base[3 * H]);
  } else {
    for (int s = 0; s < HC; ++s) sum += base[static_cast<int64_t>(s) * H];
    sum /= static_cast<float>(HC);
  }
  tap_buf[(static_cast<int64_t>(r) * row_layers + slot) * H + i] = __float2half_rn(sum);
}

__global__ void tap_mixed_kernel(const exec::WindowHeader* hdr, int max_rows,
                                 const float* __restrict__ mixed, int H,
                                 int slot, int row_layers, __half* __restrict__ tap_buf) {
  const int r = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (r >= hdr->n_rows || r >= max_rows || i >= H) return;
  tap_buf[(static_cast<int64_t>(r) * row_layers + slot) * H + i] =
      __float2half_rn(mixed[static_cast<int64_t>(r) * H + i]);
}

__global__ void tap_mixed_plain_kernel(int row_offset, int n_rows, int max_rows,
                                       const float* __restrict__ mixed, int H,
                                       int slot, int row_layers, __half* __restrict__ tap_buf) {
  const int r = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int dst_r = row_offset + r;
  if (r >= n_rows || dst_r < 0 || dst_r >= max_rows || i >= H) return;
  tap_buf[(static_cast<int64_t>(dst_r) * row_layers + slot) * H + i] =
      __float2half_rn(mixed[static_cast<int64_t>(r) * H + i]);
}

__global__ void tap_final_mixed_kernel(const exec::WindowHeader* hdr, int max_rows,
                                       const float* __restrict__ mixed, int H,
                                       int row_layers, __half* __restrict__ tap_buf) {
  const int r = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (r >= hdr->n_rows || r >= max_rows || i >= H) return;
  tap_buf[(static_cast<int64_t>(r) * row_layers + kNumTapLayers) * H + i] =
      __float2half_rn(mixed[static_cast<int64_t>(r) * H + i]);
}

__global__ void tap_final_mixed_plain_kernel(int n_rows, int max_rows,
                                             const float* __restrict__ mixed, int H,
                                             int row_layers, __half* __restrict__ tap_buf) {
  const int r = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (r >= n_rows || r >= max_rows || i >= H) return;
  tap_buf[(static_cast<int64_t>(r) * row_layers + kNumTapLayers) * H + i] =
      __float2half_rn(mixed[static_cast<int64_t>(r) * H + i]);
}

// 1-thread CUDA-Graph-safe system-fence signal right after Layer 45 tap completes on target GPU.
// When *armed != 0, flushes all prior L45 tap writes to HBM2/PCIe visibility and publishes *done = v.
__global__ void d2_l45_signal_kernel(const volatile uint64_t* armed, volatile uint64_t* done) {
  const uint64_t v = *armed;
  if (v != 0ULL) {
    __threadfence_system();
    *done = v;
  }
}

struct TapRecordHeader {
  char magic[8];        // "D2TAP01\0" (5 layers) or "D2TAP02\0" (5 layers + final mixed)
  int32_t hidden_size;  // 2560
  int32_t num_layers;   // 5 or 6
  int32_t prompt_len;   // number of prefill tokens
  int32_t total_taps;   // number of tapped rows (positions 0 .. total_taps-1)
  int32_t total_tokens; // total tokens including final bonus token
  int32_t reserved;
};

struct ReqTapBuf {
  int seq_id = -1;
  int prompt_len = 0;
  std::vector<int32_t> tap_pos;
  std::vector<int32_t> tap_tok;
  std::vector<uint16_t> tap_fp16;
  std::vector<std::pair<int32_t, int32_t>> bonus;
  std::vector<int32_t> mtp_pos;
  std::vector<uint16_t> mtp_fp16;
};

// Lightweight longest-suffix extension on history + draft (CPU < 5 us)
int find_recent_kgram(const int32_t* seq, int L, int min_k, int& out_k) {
  out_k = 0;
  if (L <= min_k) return -1;
  const int k_max = std::min(16, L - 1);
  const int32_t last_tok = seq[L - 1];
  if (min_k >= 2 && L >= 3) {
    const int32_t prev_tok = seq[L - 2];
    int match_ends[512];
    int n_ends = 0;
    bool overflow = false;
    for (int e = L - 2; e >= min_k - 1; --e) {
      if (seq[e] == last_tok && seq[e - 1] == prev_tok) {
        if (n_ends < 512) match_ends[n_ends++] = e;
        else { overflow = true; break; }
      }
    }
    if (!overflow) {
      if (n_ends == 0) return -1;
      for (int k = k_max; k >= min_k; --k) {
        const int32_t first_tok = seq[L - k];
        for (int ei = 0; ei < n_ends; ++ei) {
          const int j = match_ends[ei] - k + 1;
          if (j < 0) break;
          if (seq[j] == first_tok &&
              (k <= 2 || std::memcmp(seq + j, seq + (L - k), static_cast<size_t>(k - 2) * sizeof(int32_t)) == 0)) {
            out_k = k;
            return j;
          }
        }
      }
      return -1;
    }
  }
  for (int k = k_max; k >= min_k; --k) {
    const int32_t first_tok = seq[L - k];
    for (int j = L - k - 1; j >= 0; --j) {
      if (seq[j + k - 1] == last_tok && seq[j] == first_tok &&
          std::memcmp(seq + j, seq + (L - k), static_cast<size_t>(k) * sizeof(int32_t)) == 0) {
        out_k = k;
        return j;
      }
    }
  }
  return -1;
}

// General-purpose 2-token-verified PLD + DFlash2 tail stabilizer (0-malloc stack fast-path, 100% bit-identical):
bool stabilize_pld_tail(const int32_t* hist, int hist_len, int32_t root_token, int32_t eos_token,
                        int M, int32_t* raw_toks, float* raw_probs,
                        int32_t* raw_alt_toks, float* raw_alt_probs, uint32_t& out_pld_mask) {
  out_pld_mask = 0;
  if (!hist || hist_len < 10 || M < 6) return false;
  const int max_cap = hist_len + 1 + M;
  int32_t seq_stk[4160];
  std::vector<int32_t> seq_heap;
  int32_t* seq = seq_stk;
  if (max_cap > 4160) {
    seq_heap.resize(static_cast<size_t>(max_cap));
    seq = seq_heap.data();
  }
  std::memcpy(seq, hist, static_cast<size_t>(hist_len) * sizeof(int32_t));
  seq[hist_len] = root_token;

  int best_p = -1;
  int best_j = -1;
  int best_k = 0;
  for (int p = 1; p <= std::min(5, M - 3); ++p) {
    if (p >= 2 && raw_probs[p - 1] < 0.70f) break;
    if (eos_token >= 0 && raw_toks[p - 1] == eos_token) return false;
    seq[hist_len + p] = raw_toks[p - 1];
    const int seq_len = hist_len + 1 + p;
    int km = 0;
    int jm = find_recent_kgram(seq, seq_len, 4, km);
    if (jm < 0) continue;
    const int c0 = jm + km;
    if (c0 + 1 >= seq_len - 1) continue;
    const int32_t h0 = seq[c0];
    const int32_t h1 = seq[c0 + 1];
    const bool agree0 = (h0 == raw_toks[p]);
    const bool agree1 = (h1 == raw_toks[p + 1] || h1 == raw_alt_toks[p + 1]);
    if (agree0 && (agree1 || km >= 7)) {
      best_p = p;
      best_j = jm;
      best_k = km;
      break;
    }
  }
  if (best_p < 0) return false;

  for (int i = 0; i < best_p; ++i) seq[hist_len + 1 + i] = raw_toks[i];
  int seq_len = hist_len + 1 + best_p;
  int cur_pos = best_j + best_k;
  const int orig_limit = hist_len + 1;
  bool changed = false;

  for (int m = best_p; m < M; ++m) {
    if (cur_pos >= orig_limit) {
      int km2 = 0;
      int jm2 = find_recent_kgram(seq, seq_len, 5, km2);
      if (jm2 < 0 || jm2 + km2 >= orig_limit) break;
      cur_pos = jm2 + km2;
    }
    const int32_t h_tok = seq[cur_pos];
    if (raw_toks[m] == h_tok) {
      if (raw_probs[m] < 0.86f) raw_probs[m] = std::max(raw_probs[m], 0.86f);
      seq[seq_len++] = h_tok;
      ++cur_pos;
      changed = true;
    } else if (raw_probs[m] >= 0.72f) {
      if (h_tok >= 0 && raw_alt_probs[m] < 0.24f) {
        raw_alt_toks[m] = h_tok;
        raw_alt_probs[m] = 0.24f;
      }
      seq[seq_len++] = raw_toks[m];
      if (eos_token >= 0 && raw_toks[m] == eos_token) break;
      if (cur_pos + 1 < orig_limit && m + 1 < M &&
          (seq[cur_pos + 1] == raw_toks[m + 1] ||
           seq[cur_pos + 1] == raw_alt_toks[m + 1])) {
        ++cur_pos;
      } else {
        int km2 = 0;
        int jm2 = find_recent_kgram(seq, seq_len, 4, km2);
        if (jm2 >= 0 && jm2 + km2 < orig_limit) {
          cur_pos = jm2 + km2;
        } else {
          break;
        }
      }
    } else {
      const int32_t orig_tok = raw_toks[m];
      const float orig_prob = raw_probs[m];
      raw_toks[m] = h_tok;
      raw_probs[m] = std::max(raw_probs[m], 0.82f);
      if (orig_tok >= 0 && orig_tok != h_tok) {
        raw_alt_toks[m] = orig_tok;
        raw_alt_probs[m] = std::max(raw_alt_probs[m], std::max(0.32f, orig_prob));
        if (m < 31) out_pld_mask |= (1u << m);
      }
      seq[seq_len++] = h_tok;
      ++cur_pos;
      changed = true;
      if (eos_token >= 0 && h_tok == eos_token) break;
    }
  }
  return changed;
}

void apply_suffix_extend(const int32_t* hist, int hist_len, int32_t root_token, int32_t eos_token,
                         int max_total, std::vector<int32_t>& draft, std::vector<float>& qvals, int bkt_rows = 16) {
  if (!hist || hist_len < 4 || static_cast<int>(draft.size()) >= max_total) return;
  static const int cliff_k = [] {
    const char* e = std::getenv("VX_DFLASH2_SFX_CLIFF_K");
    return (e && *e) ? std::atoi(e) : 5;
  }();
  static const int no_self_cliff = [] {
    const char* e = std::getenv("VX_DFLASH2_SFX_NOSELF");
    return (!e || !*e) ? 1 : std::atoi(e);
  }();
  const int orig_lim = hist_len + 1;
  const int same_bkt_cap = (bkt_rows > 1) ? std::min(max_total, bkt_rows - 1) : max_total;
  std::vector<int32_t> seq;
  seq.reserve(static_cast<size_t>(hist_len) + 1 + static_cast<size_t>(max_total));
  seq.insert(seq.end(), hist, hist + hist_len);
  seq.push_back(root_token);
  seq.insert(seq.end(), draft.begin(), draft.end());
  while (static_cast<int>(draft.size()) < max_total) {
    if (eos_token >= 0 && !draft.empty() && draft.back() == eos_token) break;
    const int cur_sz = static_cast<int>(draft.size());
    const bool at_cliff = (cur_sz == same_bkt_cap && same_bkt_cap < max_total);
    const int req_min_k = at_cliff ? cliff_k : 3;
    if (req_min_k > 12) break;
    const int L = static_cast<int>(seq.size());
    bool matched = false;
    const int k_max = std::min(12, L - 1);
    for (int k = k_max; k >= req_min_k && !matched; --k) {
      for (int j = L - k - 1; j >= 0; --j) {
        if (at_cliff && no_self_cliff && (j + k >= orig_lim)) continue;
        if (std::memcmp(&seq[static_cast<size_t>(j)], &seq[static_cast<size_t>(L - k)],
                        static_cast<size_t>(k) * sizeof(int32_t)) == 0) {
          const int32_t nxt = seq[static_cast<size_t>(j + k)];
          draft.push_back(nxt);
          qvals.push_back(0.85f);
          seq.push_back(nxt);
          matched = true;
          break;
        }
      }
    }
    if (!matched) break;
  }
}

int pin_thread_to_device_numa(int dev, const char* env_name) {
#if !defined(__linux__)
  (void)dev;
  (void)env_name;
  return -1;
#else
  int req_cpu = -1;
  if (env_name) {
    if (const char* ec = std::getenv(env_name); ec && *ec) {
      req_cpu = std::atoi(ec);
      if (req_cpu == -2) return -1; // explicitly disabled
    }
  }
  cpu_set_t cs;
  CPU_ZERO(&cs);
  int first_cpu = -1;
  int count = 0;
  if (req_cpu >= 0 && req_cpu < CPU_SETSIZE) {
    CPU_SET(req_cpu, &cs);
    first_cpu = req_cpu;
    count = 1;
  } else {
    char bus_id[64] = {};
    if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), dev) == cudaSuccess) {
      std::string pci(bus_id);
      for (char& ch : pci) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      if (pci.size() > 12 && pci.rfind("0000", 0) == 0 && pci[8] == ':') pci = pci.substr(4);
      std::ifstream f("/sys/bus/pci/devices/" + pci + "/local_cpulist");
      std::string line;
      if (f && std::getline(f, line) && !line.empty()) {
        // Pin to the entire NUMA-local CPU mask (e.g. "24-31,88-95") rather than only the
        // first core, so an IRQ thread (e.g. PCIe aerdrv) on core 0 of the node cannot starve
        // the DFlash2 worker thread.
        const char* p = line.c_str();
        while (*p) {
          while (*p == ' ' || *p == ',' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
          if (!*p) break;
          char* end1 = nullptr;
          long lo = std::strtol(p, &end1, 10);
          if (end1 == p) break;
          long hi = lo;
          p = end1;
          if (*p == '-') {
            ++p;
            char* end2 = nullptr;
            long v = std::strtol(p, &end2, 10);
            if (end2 != p) { hi = v; p = end2; }
          }
          if (hi < lo) std::swap(lo, hi);
          for (long c = lo; c <= hi; ++c) {
            if (c >= 0 && c < CPU_SETSIZE) {
              CPU_SET(static_cast<int>(c), &cs);
              if (first_cpu < 0) first_cpu = static_cast<int>(c);
              ++count;
            }
          }
        }
      }
    }
  }
  if (count > 0 && pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs) == 0) {
    return first_cpu;
  }
  return -1;
#endif
}

} // namespace

static inline void d2_spin_sync_stream(DFlash2Engine* eng, const char* tag) {
  if (!eng || !eng->st) return;
  if (eng->sync_ev && cudaEventRecord(eng->sync_ev, eng->st) == cudaSuccess) {
    while (true) {
      const cudaError_t q = cudaEventQuery(eng->sync_ev);
      if (q == cudaSuccess) return;
      if (q != cudaErrorNotReady) d2_ck(q, tag);
      cpu_pause();
    }
  }
  d2_ck(cudaStreamSynchronize(eng->st), tag);
}

struct Session {
  int target_device = 0;
  int draft_device = 0;
  int draft_device2 = -1; // Optional 2nd DFlash2 GPU (aux GPU 1 in 4+2 hybrid)
  int H = 2560;
  int vocab = 248320;
  int max_reqs = 1;
  int max_ctx = 4096;
  int block_size = 16;
  int cutoff_mode = 2; // 2 = bucket-aware expected-throughput argmax, 1 = cum path_q, 0 = legacy marginal
  float cutoff = 0.40f;
  float min_p0 = 0.30f;
  float gamma = 1.65f;
  float gamma_relax = 1.20f;
  float gamma_hyb = 0.85f;      // Tuned for Soft-KL calibrated Gen-2 Strict Greedy (+0.4 tok/s, tau=3.977, wall<24s!)
  float gamma_hyb_relax = 1.00f;
  float t0_ms = 7.45f;          // Linear TP+EP-4 model intercept (when VX_DFLASH2_LEGACY_COST=0)
  float trow_ms = 1.10f;        // Linear TP+EP-4 model slope (when VX_DFLASH2_LEGACY_COST=0)
  bool legacy_cost = true;      // Default ON: bucket-stepped R=4/8/16 cost model (beats linear on R=16 amortization!)
  float agree_pow = 1.0f;       // VX_DFLASH2_AGREE_POW: strict pq_init = pow(base_pq, agree_pow) in try_handoff
  float agree_pow_relax = 0.60f;// VX_DFLASH2_AGREE_POW_RELAX: relax pq_init = pow(base_pq, agree_pow_relax) (+2.4 tok/s!)
  int c2_fa_mode = 1;           // VX_DFLASH2_C2_FA: 0=off, 1=fallback-only (never preempt c2a!), 2=preempt c2a (legacy)
  float c2_fa_min_p = 0.25f;    // VX_DFLASH2_C2_FA_P: strict min mtp_next_p for Case-2b full-accept lookahead
  float c2_fa_min_pr = 0.10f;   // VX_DFLASH2_C2_FA_PR: relax min mtp_next_p for Case-2b full-accept lookahead
  int agree_mode = 0;  // 0 = exact all-prefix match, 1 = last-2 match (for handoff)
  int min_ext = 2;     // minimum extra tokens (best_k - mtp_len) required for handoff takeover (1 when mtp_len >= 7)
  int wait_at_d = 0;   // if > 0 and nonblock_handoff, spin up to max_wait_us when mtp_len >= wait_at_d
  int max_wait_us = 350;
  int a1_wait_us = 0;  // VX_DFLASH2_A1_WAIT_US: targeted spin-wait at d>=2 ONLY when aux GPU 1 spec hit is in-flight!
  int w0_wait_us = 0;  // VX_DFLASH2_W0_WAIT_US: targeted spin-wait at d>=4 ONLY when aux GPU 0 is nearly done!
  int w0_wait_d = 4;   // VX_DFLASH2_W0_WAIT_D: depth threshold for w0_wait_us (default 4 -> ~1.54 ms vs 1.60 ms!)
  bool nonblock_handoff = true; // 1 = zero-wait polling across MTP passes
  bool async_prefetch = true;
  bool worker_on = true;        // dedicated aux GPU 0 worker thread -> ~0.005 ms main-thread commit overhead
  bool early_l45_on = true;     // Layer-45 Early-Tap Streaming (overlaps D2H + ingest with L46-47 + Head!)
  bool verify_early = false;    // Debug env VX_DFLASH2_VERIFY_EARLY=1: bit-exact check early vs post-verify tap
  bool spec_a1_on = true;       // 4+2 A1 speculative lookahead launched right after Layer-45 pre-ingest!
  int spec_a1_mode = 2;         // 1 = full-accept only, 2 = full-accept + divergence-point lookahead
  bool early_gate_on = false;   // Optional confidence-gated early handoff defer (VX_DFLASH2_EARLY_GATE)
  int early_gate_max_d = 4;     // Apply confidence gate for mtp_len < early_gate_max_d
  float early_gate_p1_d2 = 0.88f;
  float early_gate_p2_d2 = 0.78f;
  float early_gate_p1_d3 = 0.75f;
  float early_gate_p2_d3 = 0.60f;
  bool use_suffix = false;
  bool solo_lookahead = false;
  float solo_min_p = 0.35f;
  float r16_fa_reach = 0.0f;
  int w2_batch_max = 3;
  int w0_batch_max = 3;
  bool round_stats = false;
  double verify_totals[17]{}, draft_wait_total = 0;
  unsigned verify_counts[17]{}, draft_wait_count = 0;
  bool bucket_pad = true;
  bool b3_on = true;
  bool b12_on = true;
  static int padded_bucket_rows(int rows, bool b3, bool b12) {
    return (rows <= 2) ? 2 : (b3 && rows == 3) ? 3 : (rows <= 4) ? 4 : (rows <= 8) ? 8 : (b12 && rows <= 12) ? 12 : 16;
  }
  bool use_q8 = true;
  bool is_dmtp = false;
  bool dmtp_full = false;
  bool dmtp_p2p_env = true;
  bool dmtp_p2p_ok = false;
  bool dmtp_early_kick = true;
  bool dmtp_bucket_cost = true;
  bool dmtp_ewma_on = true;
  int offload_adapt_env = -1;   // VX_DFLASH2_OFFLOAD_ADAPT: -1=auto (exp_cov < 0.85), 0=off, 1=force on
  bool dmtp_tree_explicit = false;
  bool d2_tree_explicit = false;
  int dmtp_tree_mode = 1;       // 0=off, 1=strict+relax free-slot top-2 branches, 2=strict-only
  float dmtp_tree_min_ev = 0.04f;
  int d2_tree_mode = 0;         // VX_DFLASH2_TREE: 0=off (pure chain), 1=free-slot top-2 sibling branches on B<=16!
  float d2_tree_min_ev = 0.05f; // VX_DFLASH2_TREE_MIN_EV: minimum EV for free-slot rank-2 sibling branch
  bool d2d_same_dev = false;    // 4+0 co-resident: direct HBM2 D2D tap staging (0 PCIe!)
  bool d2d_same_dev_env = true;
  float gamma_dmtp = 1.00f;
  float gamma_dmtp_relax = 0.85f;
  float dmtp_min_t1_p = 0.55f;
  float dmtp_min_t1_p_relax = 0.40f;
  float dmtp_r2_ms = 8.80f;
  float dmtp_r3_ms = 9.30f;
  float dmtp_r4_ms = 9.80f;
  float dmtp_r8_ms = 13.20f;
  float dmtp_r12_ms = 15.35f;
  float dmtp_r16_ms = 17.50f;
  DmtpBucketEwma dmtp_ewma;
  DmtpBucketEwma dmtp_batch_ewma;
  cudaEvent_t dmtp_hid_ev = nullptr;
  bool dmtp_hid_need_h2d = true;
  int dmtp_hid_req = -1;
  bool dmtp_hid_need_h2d_slot[kMaxBatchReqs] = {};
  bool dmtp_hid_staged_slot[kMaxBatchReqs] = {};
  float dmtp_batch_base_ms = 0.0f;
  float dmtp_batch_slope_ms = 0.45f;
  bool batch_slope_env_set = false;
  double batch_win_ms_ewma = 0.0;
  double batch_rows_ewma = 0.0;
  int batch_ewma_n = 0;
  int dmtp_batch_min_cap = 4;  // Auto-fallback to Native MTP when N > 1 and cap < 4 (N>=4 @ R=16)
  struct DmtpJob {
    uint64_t seq = 0;
    int req = -1;
    int32_t root = -1;
    int pos = 0;
    int32_t t1_tok = -1;
    int B = 8;
    int guard_on = 0;
    bool need_h2d = true;
    bool want_topi = false;
  };
  struct DmtpResult {
    bool valid = false;
    bool has_topi = false;
    int req = -1;
    int32_t root = -1;
    int pos = 0;
    int32_t t1_tok = -1;
    int B = 8;
    int guard_on = 0;
    int32_t toks[16] = {};
    float probs[16] = {};
    int32_t alt_toks[16] = {};
    float alt_probs[16] = {};
    int32_t topi[16 * 16] = {};
    double draft_ms = 0.0;
    double wait_ingest_ms = 0.0;
  };
  DmtpJob dmtp_job{};
  DmtpResult dmtp_res{};
  uint64_t dmtp_submitted_seq = 0;
  std::atomic<uint64_t> dmtp_job_seq{0};
  std::atomic<uint64_t> dmtp_done_seq{0};
  std::string tap_dir;
  std::string model_dir;
  std::string vocab_file;

  std::unique_ptr<DFlash2Engine> engine;  // Primary drafter (aux GPU 0, exact)
  std::unique_ptr<DFlash2Engine> engine2; // Secondary drafter (aux GPU 1, speculative lookahead in 4+2)
  std::atomic<int> active_live_req{-1};
  bool multi_bypass = false;      // Set by external on_window_disarm(s, true, ...) during N>=2 serving windows
  bool dmtp_multi_bypass = false; // Zero-overhead bypass during N>=2 DMTP auto-fallback windows (cap < dmtp_batch_min_cap)
  // Per-slot contiguity tracking: guarantees live DFlash2/DMTP KV covers [0 .. slot_kv_end[req]) with no holes.
  // Invalidated on Radix/snapshot restore to pos > 0, N>=2 single-slot bypass, or non-contiguous commits.
  std::vector<uint8_t> slot_kv_valid;
  std::vector<int> slot_kv_end;
  TapConfig tap_cfg;
  std::unique_ptr<std::atomic<int32_t>[]> req_guard_on;
  int req_guard_cap = 0;

  int req_guard(int req) const {
    return (req_guard_on && req >= 0 && req < req_guard_cap)
        ? req_guard_on[static_cast<size_t>(req)].load(std::memory_order_acquire)
        : 0;
  }

  bool slot_valid(int req) const {
    return req >= 0 && req < static_cast<int>(slot_kv_valid.size()) &&
           slot_kv_valid[static_cast<size_t>(req)] != 0;
  }

  std::mutex mu;
  int next_seq_id = 0;
  std::vector<ReqTapBuf> req_taps;
  uint16_t* h_stage = nullptr;
  int stage_cap_rows = 0;
  static constexpr int kRingSlots = 16;
  static constexpr uint64_t kRingMask = 15ULL;
  static constexpr int kDecMaxRows = 32;
  uint16_t* h_stage_dec[kRingSlots] = {};
  uint16_t* d_stage_dec[kRingSlots] = {};
  cudaStream_t copy_st = nullptr;
  cudaEvent_t ready_ev = nullptr;
  cudaEvent_t copy_done_ev[kRingSlots] = {};
  int pending_copy_slot = -1;
  cudaEvent_t ingest_done_ev = nullptr;
  cudaEvent_t tap_copy_done_ev = nullptr;
  cudaEvent_t ingest_done_ev2 = nullptr;
  cudaEvent_t draft_done_ev = nullptr;
  bool ingest_inflight = false;
  bool draft_inflight = false;
  int pending_req = -1;
  int32_t pending_root = -1;
  int pending_pos = -1;
  int pending_B = 16;
  int pending_guard_on = 0;

  // ---- Layer-45 Early-Tap Streaming state (zero-copy mapped host counters + double-buffered host/device staging) ----
  volatile uint64_t* h_l45_armed = nullptr;
  uint64_t* d_l45_armed = nullptr;
  volatile uint64_t* h_l45_done = nullptr;
  uint64_t* d_l45_done = nullptr;
  cudaStream_t early_copy_st = nullptr; // owned exclusively by Worker 0 (on target_device)
  uint16_t* h_stage_early[2] = {nullptr, nullptr};
  uint16_t* d_stage_early[2] = {nullptr, nullptr};
  uint16_t* h_stage_verify = nullptr;
  bool early_preingested[2] = {false, false};

  struct EarlyMeta {
    uint64_t seq = 0;
    int req = -1;
    int base_pos = 0;
    int n_rows = 0;
    int32_t positions[16] = {};
    int32_t tokens[16] = {};
    const void* d_tap_buf = nullptr;
    int spec_B = 16;
    int32_t mtp_next_tok = -1;
    float mtp_next_p = 0.0f;
    bool is_relaxed = false;
    bool is_chain = true;
    int guard_on = 0;
  };
  struct EarlySpec {
    uint64_t seq = 0;
    bool has_spec = false;
    bool b2_pending = false;
    int n_spec = 0;
    int spec_case = 0; // 1 = full-accept(d2), 2 = divergence-point(d2), 3 = full-accept(mtp)
    int spec_pos = -1;
    int32_t spec_root = -1;
    int32_t spec_root2 = -1; // 2nd-best candidate at spec_pos (for oracle & dual-hypothesis!)
    int spec_cases[4] = {};
    int spec_pos_arr[4] = {-1, -1, -1, -1};
    int32_t spec_root_arr[4] = {-1, -1, -1, -1};
    int32_t spec_root2_arr[4] = {-1, -1, -1, -1};
    int spec_B = 16;
    int guard_on = 0;
  };
  struct EarlyPlan {
    uint64_t seq = 0;
    bool b2_pending = false;
    bool w2_writes_spec = false;
    int b2_fa_pos = -1;
    int w0_n = 0;
    int w0_pos[4] = {-1, -1, -1, -1};
    int32_t w0_root[4] = {-1, -1, -1, -1};
    int pre_w2_n = 0;
    int pre_w2_pos[4] = {-1, -1, -1, -1};
    int32_t pre_w2_root[4] = {-1, -1, -1, -1};
  };
  EarlyMeta early_meta[2]{};
  EarlySpec early_spec[2]{};
  EarlyPlan early_plan[2]{};      // written by Worker 0 before early_copied_seq release, read by main thread in on_bonus_token!
  uint64_t l45_seq_gen = 0;       // main-thread monotonic generator
  uint64_t armed_l45_seq = 0;     // active armed seq for current in-flight target verify window (0 if disarmed)
  uint64_t last_armed_l45_seq = 0;// last seq ever armed (for drain on reset/prefill)
  std::atomic<uint64_t> early_copied_seq{0};
  std::atomic<uint64_t> early_ingested_seq{0};
  std::atomic<uint64_t> early_failed_seq{0};
  std::atomic<bool> w0_kv_invalidated{false};
  std::atomic<int64_t> early_l45_ns[2]{};

  // Worker-0 private last completed DFlash2 block prediction (ALWAYS ready 7-12 ms before next Layer 45!)
  bool w0_pred_valid = false;
  int w0_pred_req = -1;
  int w0_pred_pos = -1;
  int32_t w0_pred_root = -1;
  int w0_pred_M = 0;
  int32_t w0_pred_toks[16] = {};
  int32_t w0_pred_toks2[16] = {};
  float w0_pred_prob[16]{};
  float w0_pred_alt_prob[16]{};
  SoloTicket w0_ticket{};
  int w0_n_tickets = 0;
  SoloTicket w0_tickets[4]{};
  unsigned w0_attempts = 0, w0_hits = 0;
  uint64_t w0_pending_a1_pred_lseq = 0;
  int w0_pending_a1_pred_idx = 0;
  struct LatestProp {
    bool valid = false;
    int req = -1;
    int pos = -1;
    int32_t root = -1;
    int M = 0;
    uint32_t pld_mask = 0;
    int32_t pld_fa_tok = -1;
    int32_t pld_fa2_tok = -1;
    int32_t toks[16] = {};
    int32_t toks2[16] = {};
    float prob[16] = {};
    float alt_prob[16] = {};
  };
  LatestProp prop_ring[4]{};
  std::atomic<uint64_t> latest_prop_seq{0};

  // Lock-free ring-buffered dedicated aux GPU 0 worker pipeline (zero main-thread aux GPU 0 CUDA calls!)
  struct StagedCommit {
    bool valid = false;
    int slot = 0;
    int req = -1;
    int count = 0;
    int32_t positions[kDecMaxRows] = {};
    uint64_t early_l45_seq = 0;
    bool has_copy_ev = true;
    bool src_is_dev = false;
    int64_t commit_ns = 0;
  } staged_commit;

  struct WorkerJob {
    uint64_t seq = 0;
    int slot = 0;
    int req = -1;
    int count = 0;
    int32_t positions[kDecMaxRows] = {};
    int bonus_pos = -1;
    int32_t bonus_tok = -1;
    int block_size = 16;
    int guard_on = 0;
    bool do_draft = false;
    bool was_a1_hit = false;
    int a1_hit_idx = 0;
    bool has_copy_ev = true;
    bool src_is_dev = false;
    uint64_t early_l45_seq = 0;
  };
  struct WorkerResult {
    bool valid = false;
    int req = -1;
    int32_t root = -1;
    int pos = -1;
    int B = 16;
    int guard_on = 0;
    int32_t toks[16] = {};
    int32_t toks2[16] = {};
    float probs[16] = {};
    float probs2[16] = {};
    double worker_ms = 0.0;
    int64_t finish_ns = 0;
  };
  WorkerJob jobs[kRingSlots]{};
  WorkerResult results[kRingSlots]{};
  WorkerResult w0_ahead{};
  WorkerResult w0_ahead_multi[4]{};
  uint64_t slot_seq[kRingSlots] = {};
  uint64_t submitted_seq = 0;
  uint64_t expected_seq = 0;
  uint64_t last_counted_seq = 0;
  bool expected_from_spec = false;
  uint64_t expected_spec_l45_seq = 0;
  int expected_spec_idx = 0;
  int64_t expected_commit_ns = 0;
  int expected_req = -1;
  int32_t expected_root = -1;
  int expected_pos = -1;
  int expected_B = 16;

  std::atomic<uint64_t> job_seq{0};
  std::atomic<uint64_t> done_seq{0};
  std::atomic<bool> worker_stop{false};
  std::atomic<bool> worker_sleeping{false};
  std::mutex wake_mu;
  std::condition_variable wake_cv;
  std::thread worker_thr;
  std::atomic<int> worker_pinned_cpu{-1};

  // ---- Secondary GPU (A1) dedicated worker pipeline (pushed exclusively by Worker 0) ----
  struct W2Cmd {
    uint64_t cmd_seq = 0;
    int kind = 0; // 1 = early ingest (h_stage_early[eslot]) + optional spec draft; 2 = fallback ingest (h_stage_dec[slot])
    uint64_t early_seq = 0;
    int slot = 0;
    int req = -1;
    int base_pos = 0;
    int count = 0;
    int32_t positions[kDecMaxRows] = {};
    bool do_spec = false;
    int n_spec = 0;
    int spec_pos = -1;
    int32_t spec_root = -1;
    int spec_pos_arr[4] = {-1, -1, -1, -1};
    int32_t spec_root_arr[4] = {-1, -1, -1, -1};
    bool do_b2_fa = false;
    int32_t b2_last_tok = -1;
    int b2_fa_pos = -1;
    float b2_reach = 0.0f;
    int b2_batch_cap = 2;
    int spec_B = 16;
    int guard_on = 0;
  };
  W2Cmd w2_cmds[2]{};
  WorkerResult spec_results[2]{};
  WorkerResult spec_results_multi[2][4]{};
  uint64_t w2_slot_seq[2] = {0, 0};
  uint64_t early_buf_w2_seq[2] = {0, 0};
  uint64_t w2_submitted_seq = 0;
  std::atomic<uint64_t> w2_job_seq{0};
  std::atomic<uint64_t> w2_done_seq{0};
  std::atomic<uint64_t> spec_done_seq{0};
  std::atomic<uint64_t> w2_b2_done_seq{0};
  std::atomic<bool> w2_stop{false};
  std::atomic<bool> w2_dead{false};
  std::atomic<bool> w2_sleeping{false};
  std::mutex w2_wake_mu;
  std::condition_variable w2_wake_cv;
  std::thread worker2_thr;
  std::atomic<int> worker2_pinned_cpu{-1};

  // Worker-0 private early-tap cursors (accessed only by Worker 0)
  uint64_t w0_l45_seq = 0;
  uint64_t w0_l45_ok_seq = 0;

  uint64_t total_commits = 0;
  uint64_t total_tap_rows = 0;
  uint64_t total_dumped_reqs = 0;
  uint64_t total_drafts = 0;
  uint64_t total_proposed_toks = 0;
  uint64_t total_handoff_checks = 0;
  uint64_t total_handoff_agreed = 0;
  uint64_t total_handoff_notready = 0;
  uint64_t total_handoff_hits = 0;
  uint64_t total_handoff_ext_toks = 0;
  uint64_t total_handoff_d_sum = 0;
  uint64_t total_worker_jobs = 0;
  uint64_t total_l45_hits = 0;
  uint64_t total_l45_lead_cnt = 0;
  uint64_t total_early_mismatches = 0;
  std::atomic<uint64_t> total_a1_spec_armed{0};
  std::atomic<uint64_t> total_a1_c1_armed{0};
  std::atomic<uint64_t> total_a1_c2_armed{0};
  std::atomic<uint64_t> total_a1_c2b_armed{0};
  uint64_t total_a1_spec_hits = 0;
  uint64_t total_a1_c1_hits = 0;
  uint64_t total_a1_c2_hits = 0;
  uint64_t total_a1_c2b_hits = 0;
  uint64_t total_a1_miss_same_pos = 0;
  uint64_t total_a1_top2_oracle = 0;
  uint64_t total_a1_miss_short_pos = 0;
  uint64_t total_a1_miss_long_pos = 0;
  uint64_t total_a1_c2_fullacc = 0;
  uint64_t total_a1_spec_used = 0;
  // Updated across worker0 / worker2, read after wait_worker_idle().
  std::atomic<unsigned> req_arm{0}, req_case1{0}, req_ingest2{0};
  unsigned req_hit = 0, req_used = 0;
  unsigned req_short = 0, req_same = 0, req_long = 0;
  bool owns_pool_lease = false;
  int aux_alt_mode = -1; // -1 = auto (on when engine2 active, off when solo), 0 = forced off, 1 = forced on
  bool aux_alt_enabled() const { return aux_alt_mode >= 0 ? (aux_alt_mode != 0) : (engine2 != nullptr); }
  uint64_t total_handoff_deferred = 0;
  // Zero-overhead forensic handoff acceptance audit (bucketed by mtp_len: 0=d<=2, 1=d3, 2=d4, 3=d>=5)
  bool pending_ho_valid = false;
  int pending_ho_req = -1;
  int pending_ho_pos = -1;
  int pending_ho_d = 0;
  int pending_ho_ext = 0;
  uint64_t ho_d_cnt[4] = {};
  uint64_t ho_d_prop[4] = {};
  uint64_t ho_d_acc[4] = {};
  uint64_t ho_d_mtp_fail[4] = {};
  uint64_t ho_d_full[4] = {};
  double total_draft_ms = 0.0;
  double total_ingest_ms = 0.0;
  double total_handoff_wait_ms = 0.0;
  double total_worker_ms = 0.0;
  double total_l45_lead_ms = 0.0;
  double total_a1_after_commit_ms = 0.0;
  uint64_t total_dmtp_drafts = 0;
  uint64_t total_dmtp_ext_toks = 0;
  uint64_t total_dmtp_skipped_low_t1 = 0;
  uint64_t total_dmtp_early_hits = 0;
  double total_dmtp_ms = 0.0;
  double total_dmtp_wait_ms = 0.0;
  uint64_t total_dmtp_batch_calls = 0;
  uint64_t total_dmtp_batch_reqs = 0;
  uint64_t total_dmtp_batch_ext_toks = 0;
  double total_dmtp_batch_ms = 0.0;
  uint64_t total_dmtp_tree_branches = 0;
  uint64_t total_l45_gather_hits = 0;

  void flush_staged_commit_unlocked() {
    if (!staged_commit.valid) return;
    if (worker_on && worker_thr.joinable()) {
      const uint64_t fseq = ++submitted_seq;
      const int fslot = static_cast<int>(fseq & kRingMask);
      auto& fj = jobs[fslot];
      fj.seq = fseq;
      fj.slot = fslot;
      fj.req = staged_commit.req;
      fj.count = staged_commit.count;
      std::memcpy(fj.positions, staged_commit.positions, static_cast<size_t>(fj.count) * sizeof(int32_t));
      fj.bonus_pos = -1;
      fj.bonus_tok = -1;
      fj.do_draft = false;
      fj.was_a1_hit = false;
      fj.has_copy_ev = staged_commit.has_copy_ev;
      fj.src_is_dev = staged_commit.src_is_dev;
      fj.early_l45_seq = staged_commit.early_l45_seq;
      slot_seq[fslot] = fseq;
      staged_commit.valid = false;
      job_seq.store(fseq, std::memory_order_seq_cst);
      wake_worker0();
    } else {
      staged_commit.valid = false;
    }
  }

  void wait_dmtp_idle() {
    if (worker_thr.joinable() && dmtp_submitted_seq > 0) {
      const uint64_t dtgt = dmtp_submitted_seq;
      if (dmtp_done_seq.load(std::memory_order_acquire) < dtgt) {
        wake_worker0();
        while (dmtp_done_seq.load(std::memory_order_acquire) < dtgt) {
          cpu_pause();
        }
      }
    }
  }

  void wait_worker_idle() {
    if (worker_thr.joinable()) {
      wake_worker0();
      const uint64_t tgt = submitted_seq;
      while (done_seq.load(std::memory_order_acquire) < tgt) {
        cpu_pause();
      }
      wait_dmtp_idle();
      if (early_l45_on && last_armed_l45_seq > 0 && h_l45_done) {
        const uint64_t d = *h_l45_done;
        if (d > 0) {
          if (early_ingested_seq.load(std::memory_order_acquire) < d) {
            wake_worker0();
            while (early_ingested_seq.load(std::memory_order_acquire) < d) {
              wake_worker0();
              cpu_pause();
            }
          }
        }
      }
    }
    if (worker2_thr.joinable() && !w2_dead.load(std::memory_order_acquire)) {
      const uint64_t tgt2 = w2_job_seq.load(std::memory_order_acquire);
      while (!w2_dead.load(std::memory_order_acquire) &&
             w2_done_seq.load(std::memory_order_acquire) < tgt2) {
        cpu_pause();
      }
    }
  }

  void wake_worker0() {
    if (worker_sleeping.load(std::memory_order_seq_cst)) {
      std::lock_guard<std::mutex> wlk(wake_mu);
      wake_cv.notify_one();
    }
  }

  void push_w2_cmd(const W2Cmd& c_in) {
    if (!engine2 || !worker2_thr.joinable() || w2_dead.load(std::memory_order_acquire)) return;
    const uint64_t cseq = ++w2_submitted_seq;
    const int cslot = static_cast<int>(cseq & 1ULL);
    if (w2_slot_seq[cslot] > 0) {
      while (!w2_dead.load(std::memory_order_acquire) &&
             w2_done_seq.load(std::memory_order_acquire) < w2_slot_seq[cslot]) {
        cpu_pause();
      }
    }
    if (w2_dead.load(std::memory_order_acquire)) return;
    w2_cmds[cslot] = c_in;
    w2_cmds[cslot].cmd_seq = cseq;
    w2_slot_seq[cslot] = cseq;
    w2_job_seq.store(cseq, std::memory_order_seq_cst);
    if (w2_sleeping.load(std::memory_order_seq_cst)) {
      std::lock_guard<std::mutex> lk(w2_wake_mu);
      w2_wake_cv.notify_one();
    }
  }

  // Worker-0 helper: copy all n_rows from target d_tap_buf via early_copy_st, wake aux GPU 1, and pre-ingest on aux GPU 0!
  void do_early_l45_w0(uint64_t lseq) {
    if (lseq <= w0_l45_seq) return;
    const int eslot = static_cast<int>(lseq & 1ULL);
    const EarlyMeta em = early_meta[eslot];
    if (em.seq != lseq || !em.d_tap_buf || em.n_rows <= 0 || em.n_rows > 16) {
      w0_l45_seq = lseq;
      early_failed_seq.store(lseq, std::memory_order_release);
      early_copied_seq.store(lseq, std::memory_order_release);
      early_ingested_seq.store(lseq, std::memory_order_release);
      return;
    }
    early_l45_ns[eslot].store(steady_now_ns(), std::memory_order_release);

    // Wait for any previous aux GPU 1 command still reading the SAME h_stage_early[eslot] (~15 ms ago -> 0 ns!)
    if (engine2 && !w2_dead.load(std::memory_order_acquire) && early_buf_w2_seq[eslot] > 0) {
      while (!w2_dead.load(std::memory_order_acquire) &&
             w2_done_seq.load(std::memory_order_acquire) < early_buf_w2_seq[eslot]) {
        cpu_pause();
      }
    }

    const size_t row_bytes = static_cast<size_t>(kNumTapLayers) * static_cast<size_t>(H) * sizeof(uint16_t);
    {
      D2DevGuard l45_dev_guard;
      d2_ck(cudaSetDevice(target_device), "do_early_l45_w0 cudaSetDevice(target)");
      if (d2d_same_dev && d_stage_early[eslot]) {
        d2_ck(cudaMemcpyAsync(d_stage_early[eslot], em.d_tap_buf,
                              static_cast<size_t>(em.n_rows) * row_bytes, cudaMemcpyDeviceToDevice, early_copy_st),
              "do_early_l45_w0 cudaMemcpyAsync D2D");
        if (verify_early && h_stage_early[eslot]) {
          d2_ck(cudaMemcpyAsync(h_stage_early[eslot], em.d_tap_buf,
                                static_cast<size_t>(em.n_rows) * row_bytes, cudaMemcpyDeviceToHost, early_copy_st),
                "do_early_l45_w0 verify cudaMemcpyAsync D2H");
        }
      } else {
        d2_ck(cudaMemcpyAsync(h_stage_early[eslot], em.d_tap_buf,
                              static_cast<size_t>(em.n_rows) * row_bytes, cudaMemcpyDeviceToHost, early_copy_st),
              "do_early_l45_w0 cudaMemcpyAsync");
      }
      d2_ck(cudaStreamSynchronize(early_copy_st), "do_early_l45_w0 cudaStreamSynchronize(early_copy_st)");
    }
    d2_ck(cudaSetDevice(draft_device), "do_early_l45_w0 cudaSetDevice(draft)");

    // Harvest any previous A1-hit prediction (completed ~9 ms ago!) and synthesize A1 speculative lookahead RIGHT HERE!
    if (w0_pending_a1_pred_lseq > 0 &&
        spec_done_seq.load(std::memory_order_acquire) >= w0_pending_a1_pred_lseq) {
      const int pidx = std::clamp(w0_pending_a1_pred_idx, 0, 3);
      const auto& sr = spec_results_multi[w0_pending_a1_pred_lseq & 1ULL][pidx];
      if (sr.valid) {
        w0_pred_valid = true;
        w0_pred_req = sr.req;
        w0_pred_pos = sr.pos;
        w0_pred_root = sr.root;
        w0_pred_M = std::clamp(sr.B - 1, 0, 15);
        if (w0_pred_M > 0) {
          std::copy_n(sr.probs, w0_pred_M, w0_pred_prob);
          std::copy_n(sr.probs2, w0_pred_M, w0_pred_alt_prob);
          std::memcpy(w0_pred_toks, sr.toks, static_cast<size_t>(w0_pred_M) * sizeof(int32_t));
          std::memcpy(w0_pred_toks2, sr.toks2, static_cast<size_t>(w0_pred_M) * sizeof(int32_t));
        }
      }
      w0_pending_a1_pred_lseq = 0;
    }

    EarlySpec sp{};
    sp.seq = lseq;
    sp.spec_B = em.spec_B;
    sp.guard_on = em.guard_on;
    const bool multi_slot_e = (engine && engine->kv_slots > 1);
    const bool w2_can_run = (em.is_chain && engine2 && (!multi_slot_e || em.req == 0) && !w2_dead.load(std::memory_order_acquire));
    const bool w2_avail = (w2_can_run && spec_a1_on);
    const bool w0_avail = (em.is_chain && solo_lookahead && !is_dmtp && engine->kv_slots == 1 &&
                           draft_device != target_device && em.spec_B >= 2 &&
                           engine->graph_exec[em.spec_B] != nullptr);

    // Prefer lock-free latest post-PLD proposal snapshot from propose() (100% accurate even right after A1 hits!)
    int pred_M = 0;
    uint32_t pred_pld_mask = 0;
    int32_t pred_pld_fa_tok = -1;
    int32_t pred_pld_fa2_tok = -1;
    int32_t pred_toks[16] = {};
    int32_t pred_toks2[16] = {};
    float pred_prob[16] = {};
    float pred_alt_prob[16] = {};
    bool pred_ok = false;
    const uint64_t lp_seq = latest_prop_seq.load(std::memory_order_acquire);
    if (lp_seq > 0) {
      const LatestProp snap = prop_ring[lp_seq & 3ULL];
      if (snap.valid && snap.req == em.req && snap.pos == em.base_pos && snap.root == em.tokens[0] && snap.M > 0) {
        pred_ok = true;
        pred_M = snap.M;
        pred_pld_mask = snap.pld_mask;
        pred_pld_fa_tok = snap.pld_fa_tok;
        pred_pld_fa2_tok = snap.pld_fa2_tok;
        std::memcpy(pred_toks, snap.toks, sizeof(pred_toks));
        std::memcpy(pred_toks2, snap.toks2, sizeof(pred_toks2));
        std::memcpy(pred_prob, snap.prob, sizeof(pred_prob));
        std::memcpy(pred_alt_prob, snap.alt_prob, sizeof(pred_alt_prob));
      }
    }
    if (!pred_ok && w0_pred_valid && w0_pred_req == em.req && w0_pred_pos == em.base_pos &&
        w0_pred_root == em.tokens[0] && w0_pred_M > 0) {
      pred_ok = true;
      pred_M = w0_pred_M;
      std::memcpy(pred_toks, w0_pred_toks, sizeof(pred_toks));
      std::memcpy(pred_toks2, w0_pred_toks2, sizeof(pred_toks2));
      std::memcpy(pred_prob, w0_pred_prob, sizeof(pred_prob));
      std::memcpy(pred_alt_prob, w0_pred_alt_prob, sizeof(pred_alt_prob));
    }

    int n_w0_batch = 0;
    int32_t w0_positions[4] = {-1, -1, -1, -1};
    int32_t w0_roots[4] = {-1, -1, -1, -1};
    if (em.is_chain) {
      w0_n_tickets = 0;
    }

    struct DivCand {
      int pos;
      int32_t root;
      int32_t root2;
      float sc;
    };
    DivCand cands[20]{};
    int nc = 0;
    float last_r16_reach = 0.0f;
    int cliff_pos = -1;
    int32_t cliff_root = -1;

    if (em.is_chain && (w2_avail || w0_avail) && pred_ok) {
      float reach = 1.0f;
      int div_j = -1;
      for (int j = 0; j < em.n_rows - 1; ++j) {
        if (j >= pred_M || em.tokens[j + 1] != pred_toks[j]) {
          div_j = j;
          break;
        }
        const float p = std::clamp(pred_prob[j], 1e-4f, 0.999f);
        const float q = std::max(0.0f, pred_alt_prob[j]);
        const bool is_pld_ov = ((pred_pld_mask >> j) & 1u) != 0;
        float p_acc = p;
        float cond_q = 0.0f;
        if (is_pld_ov) {
          // PLD template override site: DFlash2's original top-1 (pred_toks2[j]) is the primary template-edit target!
          const float fail_p = std::clamp(0.55f * q, 0.16f, 0.42f);
          p_acc = 1.0f - fail_p;
          cond_q = 0.88f;
        } else if (em.is_relaxed) {
          if (p >= 0.74f) p_acc = 0.992f;
          else if (p >= 0.50f) p_acc = 0.88f + 0.46f * (p - 0.50f);
          else if (p >= 0.30f) p_acc = 0.68f + 1.00f * (p - 0.30f);
          else p_acc = std::pow(p, 0.55f);
          cond_q = std::min(1.0f, q / std::max(1e-3f, 1.0f - p));
        } else {
          p_acc = (p >= 0.86f) ? 0.985f : std::pow(p, 0.78f);
          cond_q = std::min(1.0f, q / std::max(1e-3f, 1.0f - p));
        }

        if (aux_alt_enabled() && q > 0.0f && pred_toks2[j] >= 0 && pred_toks2[j] != em.tokens[j + 1] &&
            em.base_pos + j + 2 < max_ctx) {
          if (!is_pld_ov && j > 0 && ((pred_pld_mask >> (j - 1)) & 1u) != 0u && q >= 0.15f) {
            cliff_pos = em.base_pos + j + 1;
            cliff_root = pred_toks2[j];
          }
          float sc = reach * (1.0f - p_acc) * cond_q;
          // On r16, high-confidence early tokens (j < 6, p >= 0.55) rarely terminate; focus on the true j >= 6 termination zone!
          if (em.n_rows == 16 && j < 6 && p >= 0.55f && !is_pld_ov) sc *= 0.25f;
          if (sc > 0.0f && nc < 16) {
            cands[nc++] = {em.base_pos + j + 1, pred_toks2[j], -1, sc};
          }
        }
        reach *= p_acc;
      }

      if (div_j >= 0 && div_j < pred_M && em.base_pos + div_j + 2 < max_ctx &&
          pred_toks[div_j] >= 0 && pred_toks[div_j] != em.tokens[div_j + 1] && nc < 17) {
        cands[nc++] = {em.base_pos + div_j + 1, pred_toks[div_j], pred_toks2[div_j],
                       reach * std::max(0.10f, pred_prob[div_j])};
      }

      auto sort_cands = [&]() {
        for (int a = 0; a < nc; ++a) {
          for (int b = a + 1; b < nc; ++b) {
            if (cands[b].sc > cands[a].sc) std::swap(cands[a], cands[b]);
          }
        }
      };

      struct PickCand {
        int pos;
        int32_t root;
        int32_t root2;
        int scase;
      };
      PickCand picks[12]{};
      int np = 0;
      auto add_pick = [&](int p, int32_t r, int32_t r2, int scase) {
        if (np >= 12 || p <= 0 || p + 1 >= max_ctx || r < 0) return;
        for (int q = 0; q < np; ++q) {
          if (picks[q].pos == p && picks[q].root == r) return;
        }
        picks[np++] = {p, r, r2, scase};
      };

      if (div_j < 0 && em.n_rows - 1 < pred_M) {
        // Short bucket (r8 / r12): #1 is Full-Accept top-1 (83-100% hit), followed by sorted alt/divergence candidates!
        const int p_cand = em.base_pos + em.n_rows;
        const int32_t r_cand = pred_toks[em.n_rows - 1];
        const int32_t r2_end = pred_toks2[em.n_rows - 1];
        add_pick(p_cand, r_cand, r2_end, 1);
        const float q_end = pred_alt_prob[em.n_rows - 1];
        if (aux_alt_enabled() && q_end > 0.0f && r2_end >= 0 && r2_end != r_cand && p_cand + 1 < max_ctx && nc < 20) {
          cands[nc++] = {p_cand, r2_end, -1, reach * q_end};
        }
        sort_cands();
        for (int k = 0; k < nc; ++k) {
          add_pick(cands[k].pos, cands[k].root, cands[k].root2, 2);
        }
      } else {
        // Full r16 bucket: preserve v28's EXACT top-2 choices for picks[0..1], then fill picks[2..] with remaining cands + fa_tok + fa2_tok!
        sort_cands();
        const int p_fa16 = em.base_pos + em.n_rows;
        if (em.n_rows >= 16 && div_j < 0 && reach >= 0.32f && pred_pld_fa_tok >= 0 && p_fa16 + 1 < max_ctx) {
          add_pick(p_fa16, pred_pld_fa_tok, -1, 1);
        } else if (nc > 0) {
          add_pick(cands[0].pos, cands[0].root, cands[0].root2, 2);
        }
        static const float w0_fa2_max_sc = [] {
          const char* e = std::getenv("VX_DFLASH2_W0_FA2_MAX_SC");
          return (e && *e) ? std::atof(e) : 0.65f;
        }();
        float second_sc = 0.0f;
        for (int k = 0; k < nc; ++k) {
          if (np > 0 && cands[k].pos == picks[0].pos && cands[k].root == picks[0].root) continue;
          second_sc = cands[k].sc;
          break;
        }
        if (em.n_rows >= 16 && !(np > 0 && picks[0].pos == p_fa16) && p_fa16 + 1 < max_ctx &&
            pred_pld_fa2_tok >= 0 && second_sc < w0_fa2_max_sc) {
          add_pick(p_fa16, pred_pld_fa2_tok, -1, 1);
        }
        for (int k = 0; k < nc; ++k) {
          add_pick(cands[k].pos, cands[k].root, cands[k].root2, 2);
        }
        if (em.n_rows >= 16 && div_j < 0 && p_fa16 + 1 < max_ctx) {
          if (pred_pld_fa_tok >= 0) add_pick(p_fa16, pred_pld_fa_tok, -1, 1);
          if (pred_pld_fa2_tok >= 0) add_pick(p_fa16, pred_pld_fa2_tok, -1, 1);
        }
      }

      const int w2_cap = w2_avail ? std::clamp(w2_batch_max, 1, 4) : 0;
      const int w0_cap = w0_avail ? std::clamp(w0_batch_max, 1, 4) : 0;
      static const bool b2_force_no_fa1 = [] {
        const char* e = std::getenv("VX_DFLASH2_B2_FORCE_NO_FA1");
        return (e && *e) ? (std::atoi(e) != 0) : false;
      }();
      const int p_fa16_chk = em.base_pos + em.n_rows;
      bool has_fa16_top = false;
      for (int k = 0; k < std::min(np, w2_cap + w0_cap); ++k) {
        if (picks[k].pos == p_fa16_chk) { has_fa16_top = true; break; }
      }
      if (b2_force_no_fa1 && pred_pld_fa_tok < 0) has_fa16_top = false;
      const bool use_b2_fa = (r16_fa_reach > 0.0f && w2_avail && em.n_rows >= 16 &&
                              div_j < 0 && !has_fa16_top && reach >= r16_fa_reach &&
                              em.tokens[em.n_rows - 1] >= 0 && p_fa16_chk + 1 < max_ctx);
      last_r16_reach = reach;
      static const bool w2_cliff_on = [] {
        const char* e = std::getenv("VX_DFLASH2_W2_CLIFF");
        return (!e || !*e) ? true : (std::atoi(e) != 0);
      }();
      static const int r16_w2_min_j = [] {
        const char* e = std::getenv("VX_DFLASH2_R16_W2_MIN_J");
        return (e && *e) ? std::atoi(e) : 10;
      }();
      auto in_w0 = [&](int p, int32_t r) {
        for (int q = 0; q < n_w0_batch; ++q) {
          if (w0_positions[q] == p && w0_roots[q] == r) return true;
        }
        return false;
      };
      auto in_w2 = [&](int p, int32_t r, int lim) {
        for (int q = 0; q < lim; ++q) {
          if (sp.spec_pos_arr[q] == p && sp.spec_root_arr[q] == r) return true;
        }
        return false;
      };
      auto add_w2_cand = [&](int p, int32_t r, int32_t r2, int scase, int cap) {
        if (sp.n_spec >= cap || p <= 0 || p + 1 >= max_ctx || r < 0) return;
        if (in_w0(p, r) || in_w2(p, r, sp.n_spec)) return;
        const int idx = sp.n_spec++;
        sp.spec_cases[idx] = scase;
        sp.spec_pos_arr[idx] = p;
        sp.spec_root_arr[idx] = r;
        sp.spec_root2_arr[idx] = r2;
        if (!use_b2_fa) {
          if (scase == 1) total_a1_c1_armed.fetch_add(1, std::memory_order_relaxed);
          else total_a1_c2_armed.fetch_add(1, std::memory_order_relaxed);
        }
      };
      if (use_b2_fa) {
        for (int k = 0; k < np && n_w0_batch < w0_cap; ++k) {
          w0_positions[n_w0_batch] = picks[k].pos;
          w0_roots[n_w0_batch] = picks[k].root;
          ++n_w0_batch;
        }
        if (w2_cliff_on && cliff_pos > 0 && cliff_root >= 0) {
          add_w2_cand(cliff_pos, cliff_root, -1, 2, 4);
        }
        if (em.n_rows >= 16 && r16_w2_min_j > 0) {
          for (int k = n_w0_batch; k < np && sp.n_spec < 4; ++k) {
            if (picks[k].pos - em.base_pos - 1 >= r16_w2_min_j) {
              add_w2_cand(picks[k].pos, picks[k].root, picks[k].root2, picks[k].scase, 4);
            }
          }
        }
        for (int k = n_w0_batch; k < np && sp.n_spec < 4; ++k) {
          add_w2_cand(picks[k].pos, picks[k].root, picks[k].root2, picks[k].scase, 4);
        }
        sp.b2_pending = true;
      } else {
        // Step A: Preserve EXACT baseline interleaved assignment so w0[0..1] and w2[0] never lose a single hit!
        for (int k = 0; k < np; ++k) {
          if (sp.n_spec >= w2_cap && n_w0_batch >= w0_cap) break;
          if (sp.n_spec < w2_cap && (sp.n_spec <= n_w0_batch || n_w0_batch >= w0_cap)) {
            add_w2_cand(picks[k].pos, picks[k].root, picks[k].root2, picks[k].scase, w2_cap);
          } else if (n_w0_batch < w0_cap) {
            if (!in_w2(picks[k].pos, picks[k].root, sp.n_spec) && !in_w0(picks[k].pos, picks[k].root)) {
              w0_positions[n_w0_batch] = picks[k].pos;
              w0_roots[n_w0_batch] = picks[k].root;
              ++n_w0_batch;
            }
          }
        }
        // Step B: On r16 (b2=0), upgrade w2[1] (never w2[0]!) to post-PLD cliff (e.g. lseq=21 325:11!) or j >= r16_w2_min_j!
        if (em.n_rows >= 16 && w2_cap >= 2) {
          int rep_pos = -1;
          int32_t rep_root = -1, rep_root2 = -1;
          int rep_case = 2;
          if (w2_cliff_on && cliff_pos > 0 && cliff_root >= 0 &&
              !in_w0(cliff_pos, cliff_root) && !in_w2(cliff_pos, cliff_root, 1)) {
            rep_pos = cliff_pos;
            rep_root = cliff_root;
          } else if (r16_w2_min_j > 0 && sp.n_spec >= 2 &&
                     (sp.spec_pos_arr[1] - em.base_pos - 1) < r16_w2_min_j) {
            for (int k = 0; k < np; ++k) {
              if ((picks[k].pos - em.base_pos - 1) >= r16_w2_min_j &&
                  !in_w0(picks[k].pos, picks[k].root) && !in_w2(picks[k].pos, picks[k].root, 1)) {
                rep_pos = picks[k].pos;
                rep_root = picks[k].root;
                rep_root2 = picks[k].root2;
                rep_case = picks[k].scase;
                break;
              }
            }
          }
          if (rep_pos > 0 && rep_root >= 0) {
            if (sp.n_spec < 2) sp.n_spec = 2;
            sp.spec_cases[1] = rep_case;
            sp.spec_pos_arr[1] = rep_pos;
            sp.spec_root_arr[1] = rep_root;
            sp.spec_root2_arr[1] = rep_root2;
          }
        }
      }

      if (!sp.b2_pending && sp.n_spec > 0) {
        sp.has_spec = true;
        sp.spec_case = sp.spec_cases[0];
        sp.spec_pos = sp.spec_pos_arr[0];
        sp.spec_root = sp.spec_root_arr[0];
        sp.spec_root2 = sp.spec_root2_arr[0];
        req_arm.fetch_add(1, std::memory_order_relaxed);
        if (sp.spec_case == 1) req_case1.fetch_add(1, std::memory_order_relaxed);
        total_a1_spec_armed.fetch_add(1, std::memory_order_relaxed);
      }
      if (sp.b2_pending) {
        total_a1_c2b_armed.fetch_add(1, std::memory_order_relaxed);
        total_a1_spec_armed.fetch_add(1, std::memory_order_relaxed);
      }
    }
    const bool w2_fallback_b2 = (w2_can_run && !is_dmtp && spec_a1_on && !sp.b2_pending && !sp.has_spec &&
                                 em.n_rows >= 2 && (em.base_pos + em.n_rows + 1 < max_ctx) && em.spec_B >= 2);
    EarlyPlan ep{};
    ep.seq = lseq;
    ep.b2_pending = w2_can_run && sp.b2_pending;
    ep.w2_writes_spec = w2_can_run && (sp.b2_pending || w2_fallback_b2);
    ep.b2_fa_pos = em.base_pos + em.n_rows;
    ep.w0_n = (w0_avail && n_w0_batch > 0) ? std::clamp(n_w0_batch, 0, 4) : 0;
    for (int q = 0; q < ep.w0_n; ++q) {
      ep.w0_pos[q] = w0_positions[q];
      ep.w0_root[q] = w0_roots[q];
    }
    ep.pre_w2_n = std::clamp(sp.n_spec, 0, 4);
    for (int q = 0; q < ep.pre_w2_n; ++q) {
      ep.pre_w2_pos[q] = sp.spec_pos_arr[q];
      ep.pre_w2_root[q] = sp.spec_root_arr[q];
    }
    early_plan[eslot] = ep;
    early_spec[eslot] = sp;
    early_preingested[eslot] = em.is_chain;
    early_copied_seq.store(lseq, std::memory_order_release);

    if (w2_can_run) {
      static const int env_b2_batch2 = [] {
        const char* e = std::getenv("VX_DFLASH2_B2_BATCH");
        return (e && *e) ? std::clamp(std::atoi(e), 1, 4) : 2;
      }();
      W2Cmd cmd{};
      cmd.kind = 1;
      cmd.early_seq = lseq;
      cmd.slot = eslot;
      cmd.req = em.req;
      cmd.base_pos = em.base_pos;
      cmd.count = em.n_rows;
      std::memcpy(cmd.positions, em.positions, static_cast<size_t>(em.n_rows) * sizeof(int32_t));
      cmd.do_b2_fa = sp.b2_pending;
      if (sp.b2_pending) {
        cmd.b2_last_tok = em.tokens[em.n_rows - 1];
        cmd.b2_fa_pos = em.base_pos + em.n_rows;
        cmd.b2_reach = last_r16_reach;
        cmd.b2_batch_cap = std::min(std::clamp(w2_batch_max, 1, 4), env_b2_batch2);
        cmd.do_spec = false;
        cmd.n_spec = sp.n_spec;
        std::copy_n(sp.spec_pos_arr, 4, cmd.spec_pos_arr);
        std::copy_n(sp.spec_root_arr, 4, cmd.spec_root_arr);
      } else {
        cmd.do_spec = sp.has_spec;
        cmd.n_spec = sp.n_spec;
        cmd.spec_pos = sp.has_spec ? sp.spec_pos : (em.base_pos + em.n_rows);
        cmd.spec_root = sp.has_spec ? sp.spec_root : (w2_fallback_b2 ? (-2 - em.tokens[em.n_rows - 1]) : -1);
        std::copy_n(sp.spec_pos_arr, 4, cmd.spec_pos_arr);
        std::copy_n(sp.spec_root_arr, 4, cmd.spec_root_arr);
      }
      cmd.spec_B = em.spec_B;
      cmd.guard_on = em.guard_on;
      push_w2_cmd(cmd);
      early_buf_w2_seq[eslot] = w2_submitted_seq;
    }

    if (em.is_chain) {
      const int kv_slot = (multi_slot_e && em.req >= 0 && em.req < engine->kv_slots) ? em.req : 0;
      if (multi_slot_e) {
        active_live_req = em.req;
      } else if (active_live_req != em.req) {
        engine->reset();
        active_live_req = em.req;
      }
      engine->slot_ctx_len[kv_slot] = em.base_pos;
      if (kv_slot == 0) engine->ctx_len = em.base_pos;
      if (d2d_same_dev && d_stage_early[eslot]) {
        engine->ingest_context_device(d_stage_early[eslot], em.positions, em.n_rows, kv_slot);
      } else {
        engine->ingest_context_host(h_stage_early[eslot], em.positions, em.n_rows, kv_slot);
      }
      d2_spin_sync_stream(engine.get(), "do_early_l45_w0 cudaStreamSynchronize(engine)");
      if (w0_avail && n_w0_batch > 0) {
        if (n_w0_batch == 1) {
          engine->ctx_len = w0_positions[0];
          engine->slot_ctx_len[0] = w0_positions[0];
        }
        if (engine->launch_draft_batch_lookahead_async(n_w0_batch, w0_roots, w0_positions, em.spec_B, em.guard_on)) {
          ++w0_attempts;
          d2_spin_sync_stream(engine.get(), "w0 batch alt lookahead");
          const int M_la = em.spec_B - 1;
          for (int b = 0; b < n_w0_batch; ++b) {
            auto& wa = w0_ahead_multi[b];
            for (int m = 0; m < M_la; ++m) {
              wa.toks[m] = engine->h_out_toks[b * 32 + m];
              wa.toks2[m] = engine->h_out_toks[b * 32 + 16 + m];
              wa.probs[m] = engine->h_out_probs[b * 32 + m];
              wa.probs2[m] = engine->h_out_probs[b * 32 + 16 + m];
            }
            w0_tickets[b] = {lseq, em.req, w0_roots[b], w0_positions[b], em.spec_B, em.guard_on};
          }
          w0_n_tickets = n_w0_batch;
          w0_ahead = w0_ahead_multi[0];
          w0_ticket = w0_tickets[0];
        }
      }
    }

    w0_l45_seq = lseq;
    w0_l45_ok_seq = lseq;
    early_ingested_seq.store(lseq, std::memory_order_release);
  }

  void worker2_loop() {
    worker2_pinned_cpu = pin_thread_to_device_numa(draft_device2, "VX_DFLASH2_WORKER2_CPU");
    if (cudaError_t se = cudaSetDevice(draft_device2); se != cudaSuccess) {
      (void)cudaGetLastError();
      std::fprintf(stderr, "dflash2: worker2 cudaSetDevice(%d) failed: %s\n", draft_device2, cudaGetErrorString(se));
      spec_done_seq.store(std::numeric_limits<uint64_t>::max(), std::memory_order_release);
      w2_done_seq.store(std::numeric_limits<uint64_t>::max(), std::memory_order_release);
      w2_dead.store(true, std::memory_order_release);
      return;
    }
    uint64_t last_cseq = 0;
    while (true) {
      uint64_t cur = w2_job_seq.load(std::memory_order_acquire);
      if (cur == last_cseq) {
        auto spin_t0 = std::chrono::steady_clock::now();
        while ((cur = w2_job_seq.load(std::memory_order_acquire)) == last_cseq) {
          if (w2_stop.load(std::memory_order_acquire)) return;
          if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - spin_t0).count() > 25.0) {
            std::unique_lock<std::mutex> lk(w2_wake_mu);
            w2_sleeping.store(true, std::memory_order_seq_cst);
            w2_wake_cv.wait(lk, [&] {
              return w2_stop.load(std::memory_order_seq_cst) ||
                     w2_job_seq.load(std::memory_order_seq_cst) != last_cseq;
            });
            w2_sleeping.store(false, std::memory_order_seq_cst);
            cur = w2_job_seq.load(std::memory_order_acquire);
            break;
          }
          cpu_pause();
        }
      }
      if (cur == last_cseq) {
        if (w2_stop.load(std::memory_order_acquire)) return;
        continue;
      }
      while (last_cseq < cur) {
        ++last_cseq;
        const int cslot = static_cast<int>(last_cseq & 1ULL);
        const W2Cmd cmd = w2_cmds[cslot];
        auto tw0 = std::chrono::steady_clock::now();
        try {
          if (cmd.kind == 1) {
            for (int b = 0; b < 4; ++b) spec_results_multi[cmd.early_seq & 1ULL][b].valid = false;
            spec_results[cmd.early_seq & 1ULL].valid = false;
            engine2->ctx_len = cmd.base_pos;
            engine2->slot_ctx_len[0] = cmd.base_pos;
            engine2->ingest_context_host(h_stage_early[cmd.slot], cmd.positions, cmd.count);
            req_ingest2.fetch_add(1, std::memory_order_relaxed);
            int n_eff = cmd.do_spec ? std::clamp(cmd.n_spec, 0, 4) : 0;
            int32_t eff_positions[4] = {-1, -1, -1, -1};
            int32_t eff_roots[4] = {-1, -1, -1, -1};
            if (n_eff > 0) {
              std::copy_n(cmd.spec_pos_arr, n_eff, eff_positions);
              std::copy_n(cmd.spec_root_arr, n_eff, eff_roots);
            }
            static const float b2_top2_reach = [] {
              const char* e = std::getenv("VX_DFLASH2_B2_TOP2_REACH");
              return (e && *e) ? std::atof(e) : 0.95f;
            }();
            if (!is_dmtp && cmd.do_b2_fa && cmd.b2_last_tok >= 0 && cmd.count >= 2 &&
                cmd.b2_fa_pos + 1 < max_ctx && cmd.spec_B >= 2) {
              const int prev_end = cmd.base_pos + cmd.count;
              engine2->ctx_len = prev_end - 1;
              engine2->slot_ctx_len[0] = prev_end - 1;
              engine2->launch_draft_block_async(cmd.b2_last_tok, prev_end - 1, 2, cmd.guard_on);
              d2_spin_sync_stream(engine2.get(), "worker2 bonus B2");
              engine2->ctx_len = prev_end;
              engine2->slot_ctx_len[0] = prev_end;
              const int32_t b2_root = engine2->h_out_toks[0];
              const int32_t b2_root2 = engine2->h_out_toks[16];
              n_eff = 0;
              int eff_cases[4] = {0, 0, 0, 0};
              const int cap_b2 = std::clamp(cmd.b2_batch_cap, 1, 4);
              const auto& ep_w2 = early_plan[cmd.early_seq & 1ULL];
              auto push_eff = [&](int p, int32_t r, int scase) {
                if (n_eff >= cap_b2 || p <= 0 || p + 1 >= max_ctx || r < 0) return;
                if (ep_w2.seq == cmd.early_seq) {
                  for (int q = 0; q < ep_w2.w0_n; ++q) {
                    if (ep_w2.w0_pos[q] == p && ep_w2.w0_root[q] == r) return;
                  }
                }
                for (int q = 0; q < n_eff; ++q) {
                  if (eff_positions[q] == p && eff_roots[q] == r) return;
                }
                eff_positions[n_eff] = p;
                eff_roots[n_eff] = r;
                eff_cases[n_eff] = scase;
                ++n_eff;
              };
              push_eff(cmd.b2_fa_pos, b2_root, 3);
              if (cmd.b2_reach >= b2_top2_reach && b2_root2 >= 0 && b2_root2 != b2_root) {
                push_eff(cmd.b2_fa_pos, b2_root2, 3);
              }
              for (int s_i = 0; s_i < std::clamp(cmd.n_spec, 0, 4) && n_eff < cap_b2; ++s_i) {
                push_eff(cmd.spec_pos_arr[s_i], cmd.spec_root_arr[s_i], 2);
              }
              if (b2_root2 >= 0 && b2_root2 != b2_root) {
                push_eff(cmd.b2_fa_pos, b2_root2, 3);
              }
              auto& esp = early_spec[cmd.early_seq & 1ULL];
              esp.seq = cmd.early_seq;
              esp.n_spec = n_eff;
              esp.spec_case = (n_eff > 0) ? eff_cases[0] : 0;
              esp.spec_pos = (n_eff > 0) ? eff_positions[0] : -1;
              esp.spec_root = (n_eff > 0) ? eff_roots[0] : -1;
              esp.spec_root2 = b2_root2;
              for (int b = 0; b < n_eff; ++b) {
                esp.spec_cases[b] = eff_cases[b];
                esp.spec_pos_arr[b] = eff_positions[b];
                esp.spec_root_arr[b] = eff_roots[b];
                esp.spec_root2_arr[b] = (b == 0) ? b2_root2 : -1;
              }
              esp.spec_B = cmd.spec_B;
              esp.guard_on = cmd.guard_on;
              std::atomic_thread_fence(std::memory_order_release);
              esp.has_spec = (n_eff > 0);
              if (n_eff > 0) req_arm.fetch_add(1, std::memory_order_relaxed);
              w2_b2_done_seq.store(cmd.early_seq, std::memory_order_release);
            } else if (!is_dmtp && n_eff == 0 && cmd.spec_root <= -2 && cmd.count >= 2 && cmd.spec_pos + 1 < max_ctx && cmd.spec_B >= 2) {
              const int32_t last_tok = -2 - cmd.spec_root;
              engine2->ctx_len = cmd.base_pos + cmd.count - 1;
              engine2->slot_ctx_len[0] = engine2->ctx_len;
              engine2->launch_draft_block_async(last_tok, engine2->ctx_len, 2, cmd.guard_on);
              d2_spin_sync_stream(engine2.get(), "worker2 bonus B2");
              const int32_t b2_root = engine2->h_out_toks[0];
              if (b2_root >= 0) {
                auto& esp = early_spec[cmd.early_seq & 1ULL];
                esp.seq = cmd.early_seq;
                esp.n_spec = 1;
                esp.spec_case = 3;
                esp.spec_pos = cmd.spec_pos;
                esp.spec_root = b2_root;
                esp.spec_root2 = engine2->h_out_toks[16];
                esp.spec_cases[0] = 3;
                esp.spec_pos_arr[0] = cmd.spec_pos;
                esp.spec_root_arr[0] = b2_root;
                esp.spec_root2_arr[0] = engine2->h_out_toks[16];
                esp.spec_B = cmd.spec_B;
                esp.guard_on = cmd.guard_on;
                std::atomic_thread_fence(std::memory_order_release);
                esp.has_spec = true;
                req_arm.fetch_add(1, std::memory_order_relaxed);
                n_eff = 1;
                eff_positions[0] = cmd.spec_pos;
                eff_roots[0] = b2_root;
              }
              w2_b2_done_seq.store(cmd.early_seq, std::memory_order_release);
            } else {
              w2_b2_done_seq.store(cmd.early_seq, std::memory_order_release);
            }
            if (!is_dmtp && n_eff > 0 && eff_roots[0] >= 0 && eff_positions[0] > 0 &&
                eff_positions[0] + 1 < max_ctx && cmd.spec_B >= 2) {
              const int max_nb_fit = std::max(1, engine2->max_batch_rows / cmd.spec_B);
              if (n_eff > max_nb_fit) n_eff = max_nb_fit;
              if (n_eff == 1) {
                engine2->ctx_len = eff_positions[0];
                engine2->slot_ctx_len[0] = eff_positions[0];
              }
              if (engine2->launch_draft_batch_lookahead_async(n_eff, eff_roots, eff_positions, cmd.spec_B, cmd.guard_on)) {
                d2_spin_sync_stream(engine2.get(), "worker2 batch draft cudaStreamSynchronize");
                const int M = cmd.spec_B - 1;
                const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                const int64_t fns = steady_now_ns();
                for (int b = 0; b < n_eff; ++b) {
                  WorkerResult& sr = spec_results_multi[cmd.early_seq & 1ULL][b];
                  for (int m = 0; m < M; ++m) {
                    sr.toks[m] = engine2->h_out_toks[b * 32 + m];
                    sr.toks2[m] = engine2->h_out_toks[b * 32 + 16 + m];
                    sr.probs[m] = engine2->h_out_probs[b * 32 + m];
                    sr.probs2[m] = engine2->h_out_probs[b * 32 + 16 + m];
                  }
                  sr.B = cmd.spec_B;
                  sr.req = cmd.req;
                  sr.root = eff_roots[b];
                  sr.pos = eff_positions[b];
                  sr.guard_on = cmd.guard_on;
                  sr.valid = true;
                  sr.worker_ms = wms;
                  sr.finish_ns = fns;
                }
                spec_results[cmd.early_seq & 1ULL] = spec_results_multi[cmd.early_seq & 1ULL][0];
                spec_done_seq.store(cmd.early_seq, std::memory_order_release);
              } else {
                d2_spin_sync_stream(engine2.get(), "worker2 ingest cudaStreamSynchronize");
              }
            } else {
              d2_spin_sync_stream(engine2.get(), "worker2 ingest cudaStreamSynchronize");
            }
          } else if (cmd.kind == 2) {
            engine2->ctx_len = cmd.base_pos;
            engine2->ingest_context_host(h_stage_dec[cmd.slot], cmd.positions, cmd.count);
            d2_ck(cudaStreamSynchronize(engine2->st), "worker2 dec ingest cudaStreamSynchronize");
          }
        } catch (const std::exception& e) {
          std::fprintf(stderr, "dflash2: worker2 error: %s\n", e.what());
          if (cmd.kind == 1) {
            w2_b2_done_seq.store(cmd.early_seq, std::memory_order_release);
            for (int b = 0; b < 4; ++b) spec_results_multi[cmd.early_seq & 1ULL][b].valid = false;
            spec_results[cmd.early_seq & 1ULL].valid = false;
            spec_done_seq.store(cmd.early_seq, std::memory_order_release);
          }
        } catch (...) {
          if (cmd.kind == 1) {
            w2_b2_done_seq.store(cmd.early_seq, std::memory_order_release);
            for (int b = 0; b < 4; ++b) spec_results_multi[cmd.early_seq & 1ULL][b].valid = false;
            spec_results[cmd.early_seq & 1ULL].valid = false;
            spec_done_seq.store(cmd.early_seq, std::memory_order_release);
          }
        }
        w2_done_seq.store(last_cseq, std::memory_order_release);
      }
    }
  }

  void worker_loop() {
    worker_pinned_cpu = pin_thread_to_device_numa(draft_device, "VX_DFLASH2_WORKER_CPU");
    cudaSetDevice(draft_device);
    uint64_t last_seq = 0;
    uint64_t last_dmtp_seq = 0;
    while (true) {
      auto poll_l45 = [&]() -> uint64_t {
        if (!early_l45_on || !h_l45_done) return 0ULL;
        const uint64_t v = *h_l45_done;
        if (v > w0_l45_seq) {
          std::atomic_thread_fence(std::memory_order_acquire);
          return v;
        }
        return 0ULL;
      };

      // Load dmtp_job_seq BEFORE job_seq (reverse of producer's job_seq -> dmtp_job_seq store order)
      // so a DMTP draft job can never be observed ahead of the context-ingest job that precedes it.
      uint64_t cur_dmtp = dmtp_job_seq.load(std::memory_order_acquire);
      uint64_t cur = job_seq.load(std::memory_order_acquire);
      uint64_t cur_l45 = poll_l45();
      if (cur == last_seq && cur_l45 == 0ULL && cur_dmtp == last_dmtp_seq) {
        auto spin_t0 = std::chrono::steady_clock::now();
        while (true) {
          cur_dmtp = dmtp_job_seq.load(std::memory_order_acquire);
          cur = job_seq.load(std::memory_order_acquire);
          cur_l45 = poll_l45();
          if (cur != last_seq || cur_l45 != 0ULL || cur_dmtp != last_dmtp_seq) break;
          if (worker_stop.load(std::memory_order_acquire)) return;
          if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - spin_t0).count() > 25.0) {
            std::unique_lock<std::mutex> lk(wake_mu);
            worker_sleeping.store(true, std::memory_order_seq_cst);
            wake_cv.wait(lk, [&] {
              return worker_stop.load(std::memory_order_seq_cst) ||
                     job_seq.load(std::memory_order_seq_cst) != last_seq ||
                     dmtp_job_seq.load(std::memory_order_seq_cst) != last_dmtp_seq ||
                     (early_l45_on && h_l45_done && *h_l45_done > w0_l45_seq) ||
                     (early_l45_on && h_l45_armed && *h_l45_armed > w0_l45_seq);
            });
            worker_sleeping.store(false, std::memory_order_seq_cst);
            cur_dmtp = dmtp_job_seq.load(std::memory_order_acquire);
            cur = job_seq.load(std::memory_order_acquire);
            cur_l45 = poll_l45();
            break;
          }
          cpu_pause();
        }
      }
      if (cur_l45 != 0ULL) {
        try {
          do_early_l45_w0(cur_l45);
        } catch (const std::exception& e) {
          std::fprintf(stderr, "dflash2: worker0 early_l45 error: %s\n", e.what());
          w0_l45_seq = cur_l45;
          early_failed_seq.store(cur_l45, std::memory_order_release);
          w0_kv_invalidated.store(true, std::memory_order_release);
          if (engine && engine->kv_slots > 1) engine->reset_slot(0);
          else if (engine) engine->reset();
          active_live_req = -1;
          w0_pred_valid = false;
          early_copied_seq.store(cur_l45, std::memory_order_release);
          early_ingested_seq.store(cur_l45, std::memory_order_release);
        } catch (...) {
          w0_l45_seq = cur_l45;
          early_failed_seq.store(cur_l45, std::memory_order_release);
          w0_kv_invalidated.store(true, std::memory_order_release);
          if (engine && engine->kv_slots > 1) engine->reset_slot(0);
          else if (engine) engine->reset();
          active_live_req = -1;
          w0_pred_valid = false;
          early_copied_seq.store(cur_l45, std::memory_order_release);
          early_ingested_seq.store(cur_l45, std::memory_order_release);
        }
      }
      if (cur == last_seq && cur_dmtp == last_dmtp_seq) {
        if (worker_stop.load(std::memory_order_acquire)) return;
        continue;
      }
      while (last_seq < cur) {
        ++last_seq;
        const int slot = static_cast<int>(last_seq & kRingMask);
        const WorkerJob j = jobs[slot];
        auto tw0 = std::chrono::steady_clock::now();
        bool need_wait_w2_fb = false;
        uint64_t w2_fb_seq = 0;
        WorkerResult& res = results[slot];
        try {
          const bool multi_slot_w = (engine && engine->kv_slots > 1);
          const int kv_slot = (multi_slot_w && j.req >= 0 && j.req < engine->kv_slots) ? j.req : 0;
          if (j.early_l45_seq > 0) {
            if (w0_l45_seq < j.early_l45_seq) {
              do_early_l45_w0(j.early_l45_seq);
            }
            if (w0_l45_ok_seq < j.early_l45_seq || !early_preingested[j.early_l45_seq & 1ULL]) {
              // VX-12: early ingest failed or was skipped; never advance logical ctx_len over uningested KV.
              w0_kv_invalidated.store(true, std::memory_order_release);
              if (multi_slot_w) {
                engine->reset_slot(0);
              } else {
                engine->reset();
              }
              active_live_req = -1;
              res.valid = false;
              w0_pred_valid = false;
              throw std::runtime_error("early_l45 ingest did not succeed; slot 0 invalidated");
            }
            // All accepted prefix rows [base_pos .. bonus_pos - 1] are ALREADY in aux GPU 0 KV cache!
            const int exact_ctx = (j.bonus_pos >= 0) ? j.bonus_pos : (j.positions[j.count - 1] + 1);
            engine->ctx_len = exact_ctx;
            engine->slot_ctx_len[0] = exact_ctx;
          } else {
            if (j.has_copy_ev && copy_done_ev[slot]) {
              if (j.src_is_dev) {
                d2_ck(cudaStreamWaitEvent(engine->st, copy_done_ev[slot], 0), "worker0 copy_done_ev wait");
              } else {
                d2_ck(cudaEventSynchronize(copy_done_ev[slot]), "worker0 copy_done_ev");
              }
            }
            if (multi_slot_w) {
              // Each request owns its dedicated KV slot in multi-slot mode; never wipe other slots.
              active_live_req = j.req;
            } else if (active_live_req != j.req) {
              engine->reset();
              active_live_req = j.req;
            }
            if (engine2 && (!multi_slot_w || j.req == 0) && !w2_dead.load(std::memory_order_acquire)) {
              W2Cmd cmd{};
              cmd.kind = 2;
              cmd.slot = slot;
              cmd.req = j.req;
              cmd.base_pos = j.positions[0];
              cmd.count = j.count;
              std::memcpy(cmd.positions, j.positions, static_cast<size_t>(j.count) * sizeof(int32_t));
              push_w2_cmd(cmd);
              need_wait_w2_fb = true;
              w2_fb_seq = w2_submitted_seq;
            }
            engine->slot_ctx_len[kv_slot] = j.positions[0];
            if (kv_slot == 0) engine->ctx_len = j.positions[0];
            if (j.src_is_dev && d_stage_dec[slot]) {
              engine->ingest_context_device(d_stage_dec[slot], j.positions, j.count, kv_slot);
            } else {
              engine->ingest_context_host(h_stage_dec[slot], j.positions, j.count, kv_slot);
            }
          }

          if (j.do_draft && j.bonus_tok >= 0 && j.bonus_pos == engine->ctx_len &&
              j.bonus_pos + 1 < max_ctx && j.block_size >= 2) {
            const int M = j.block_size - 1;
            int hit_w0 = -1;
            if (solo_lookahead) {
              for (int b = 0; b < w0_n_tickets; ++b) {
                if (w0_tickets[b].matches(j.early_l45_seq, j.req, j.bonus_tok,
                                          j.bonus_pos, j.block_size, j.guard_on)) {
                  hit_w0 = b;
                  break;
                }
              }
            }
            if (hit_w0 >= 0) {
              ++w0_hits;
              res = w0_ahead_multi[hit_w0];
            } else {
              engine->launch_draft_block_async(j.bonus_tok, j.bonus_pos, j.block_size, j.guard_on);
              d2_spin_sync_stream(engine.get(), "worker0 draft cudaStreamSynchronize");
              for (int m = 0; m < M; ++m) {
                res.toks[m] = engine->h_out_toks[m];
                res.toks2[m] = engine->h_out_toks[16 + m];
                res.probs[m] = engine->h_out_probs[m];
                res.probs2[m] = engine->h_out_probs[16 + m];
              }
            }
            w0_n_tickets = 0;
            w0_ticket = {};
            res.B = j.block_size;
            res.req = j.req;
            res.root = j.bonus_tok;
            res.pos = j.bonus_pos;
            res.guard_on = j.guard_on;
            res.valid = true;
            w0_pred_valid = true;
            w0_pred_req = j.req;
            w0_pred_pos = j.bonus_pos;
            w0_pred_root = j.bonus_tok;
            w0_pred_M = std::clamp(M, 0, 15);
            if (w0_pred_M > 0) {
              std::copy_n(res.probs, w0_pred_M, w0_pred_prob);
              std::copy_n(res.probs2, w0_pred_M, w0_pred_alt_prob);
              std::memcpy(w0_pred_toks, res.toks, static_cast<size_t>(w0_pred_M) * sizeof(int32_t));
              std::memcpy(w0_pred_toks2, res.toks2, static_cast<size_t>(w0_pred_M) * sizeof(int32_t));
            }
            w0_pending_a1_pred_lseq = 0;
          } else {
            w0_n_tickets = 0;
            w0_ticket = {};
            if (j.early_l45_seq == 0) d2_ck(cudaStreamSynchronize(engine->st), "worker0 ingest cudaStreamSynchronize");
            res.valid = false;
            if (j.was_a1_hit && j.early_l45_seq > 0) {
              w0_pending_a1_pred_lseq = j.early_l45_seq;
              w0_pending_a1_pred_idx = j.a1_hit_idx;
            }
          }
        } catch (const std::exception& e) {
          std::fprintf(stderr, "dflash2: worker0 job error: %s\n", e.what());
          res.valid = false;
          w0_pred_valid = false;
        } catch (...) {
          res.valid = false;
          w0_pred_valid = false;
        }
        if (need_wait_w2_fb) {
          while (!w2_dead.load(std::memory_order_acquire) &&
                 w2_done_seq.load(std::memory_order_acquire) < w2_fb_seq) {
            cpu_pause();
          }
        }
        res.worker_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        res.finish_ns = steady_now_ns();
        done_seq.store(last_seq, std::memory_order_release);
      }
      cur_dmtp = dmtp_job_seq.load(std::memory_order_acquire);
      if (last_dmtp_seq < cur_dmtp) {
        // Re-check job_seq after loading dmtp_job_seq so any newly published context ingest runs first.
        if (last_seq < job_seq.load(std::memory_order_acquire)) continue;
      }
      while (last_dmtp_seq < cur_dmtp) {
        ++last_dmtp_seq;
        const DmtpJob dj = dmtp_job;
        DmtpResult dr{};
        auto td0 = std::chrono::steady_clock::now();
        try {
          const bool dmtp_multi_w = (engine && is_dmtp && engine->kv_slots > 1);
          const bool slot_ok = dmtp_multi_w
              ? (dj.req == 0 && engine->slot_ctx_len[0] == dj.pos)
              : (engine && active_live_req == dj.req && engine->ctx_len == dj.pos);
          if (engine && is_dmtp && dj.seq == last_dmtp_seq && slot_ok &&
              dj.pos + 1 < max_ctx && dj.B >= 3 && dj.t1_tok >= 0) {
            if (dmtp_multi_w) engine->ctx_len = engine->slot_ctx_len[0];
            engine->run_draft_block_dmtp_staged(dj.root, dj.t1_tok, dj.pos, dj.B,
                                                dj.need_h2d, dmtp_hid_ev, dr.toks, dr.probs, dj.guard_on,
                                                dr.alt_toks, dr.alt_probs, dj.want_topi ? dr.topi : nullptr);
            dr.valid = true;
            dr.has_topi = dj.want_topi;
            dr.req = dj.req;
            dr.root = dj.root;
            dr.pos = dj.pos;
            dr.t1_tok = dj.t1_tok;
            dr.B = dj.B;
            dr.guard_on = dj.guard_on;
            dr.draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
          }
        } catch (const std::exception& e) {
          std::fprintf(stderr, "dflash2: worker0 dmtp error: %s\n", e.what());
          dr.valid = false;
        } catch (...) {
          dr.valid = false;
        }
        dmtp_res = dr;
        dmtp_done_seq.store(last_dmtp_seq, std::memory_order_release);
      }
    }
  }

  bool trace_on = false;

  static void crash_handler(int sig) {
#if defined(__linux__)
    void* arr[32];
    const int n = backtrace(arr, 32);
    const char msg[] = "\n=== dflash2 CRASH BACKTRACE ===\n";
    if (write(STDERR_FILENO, msg, sizeof(msg) - 1) < 0) {}
    backtrace_symbols_fd(arr, n, STDERR_FILENO);
    _exit(128 + sig);
#else
    (void)sig;
#endif
  }

  void ensure_stage(int rows) {
    if (rows <= stage_cap_rows) return;
    if (engine || engine2) {
      int p = -1; cudaGetDevice(&p);
      if (engine) {
        cudaSetDevice(draft_device);
        cudaStreamSynchronize(engine->st);
      }
      if (engine2 && !w2_dead.load(std::memory_order_acquire)) {
        if (cudaSetDevice(draft_device2) != cudaSuccess || cudaStreamSynchronize(engine2->st) != cudaSuccess) {
          w2_dead.store(true, std::memory_order_release);
          (void)cudaGetLastError();
        }
      }
      if (p >= 0) cudaSetDevice(p);
    }
    if (h_stage) {
      cudaFreeHost(h_stage);
      h_stage = nullptr;
    }
    stage_cap_rows = std::max(rows, 64);
    const size_t bytes = static_cast<size_t>(stage_cap_rows) * static_cast<size_t>(tap_row_layers()) *
                         static_cast<size_t>(H) * sizeof(uint16_t);
    cudaError_t e = cudaMallocHost(&h_stage, bytes);
    if (e != cudaSuccess) {
      stage_cap_rows = 0;
      throw std::runtime_error(std::string("dflash2: cudaMallocHost failed: ") + cudaGetErrorString(e));
    }
  }

  void flush_req_tap(int req) {
    if (tap_dir.empty() || req < 0 || req >= static_cast<int>(req_taps.size())) return;
    auto& rt = req_taps[static_cast<size_t>(req)];
    if (rt.tap_pos.empty()) return;
    const std::filesystem::path dir_path = vx::platform::utf8_path(tap_dir);
    std::filesystem::create_directories(dir_path);
    const int sid = (rt.seq_id >= 0) ? rt.seq_id : next_seq_id++;
    const std::filesystem::path tap_path = dir_path / ("req_" + std::to_string(sid) + ".d2tap");
    const std::string path = vx::platform::path_to_utf8(tap_path);
    int max_p = -1;
    for (int32_t p : rt.tap_pos) if (p > max_p) max_p = p;
    for (const auto& [bp, bt] : rt.bonus) if (bp > max_p) max_p = bp;
    const int total_toks = max_p + 1;
    std::vector<int32_t> full_toks(static_cast<size_t>(std::max(0, total_toks)), -1);
    for (size_t i = 0; i < rt.tap_pos.size(); ++i) {
      if (rt.tap_pos[i] >= 0 && rt.tap_pos[i] < total_toks) full_toks[static_cast<size_t>(rt.tap_pos[i])] = rt.tap_tok[i];
    }
    for (const auto& [bp, bt] : rt.bonus) {
      if (bp >= 0 && bp < total_toks && full_toks[static_cast<size_t>(bp)] < 0) full_toks[static_cast<size_t>(bp)] = bt;
    }

    const int nlayers = tap_row_layers();
    TapRecordHeader hdr{};
    std::memcpy(hdr.magic, (nlayers > kNumTapLayers) ? "D2TAP02\0" : "D2TAP01\0", 8);
    hdr.hidden_size = H;
    hdr.num_layers = nlayers;
    hdr.prompt_len = rt.prompt_len;
    hdr.total_taps = static_cast<int32_t>(rt.tap_pos.size());
    hdr.total_tokens = total_toks;
    hdr.reserved = 0;

    std::ofstream f(tap_path, std::ios::binary | std::ios::trunc);
    if (f) {
      f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
      f.write(reinterpret_cast<const char*>(full_toks.data()), static_cast<std::streamsize>(full_toks.size() * sizeof(int32_t)));
      f.write(reinterpret_cast<const char*>(rt.tap_pos.data()), static_cast<std::streamsize>(rt.tap_pos.size() * sizeof(int32_t)));
      f.write(reinterpret_cast<const char*>(rt.tap_fp16.data()), static_cast<std::streamsize>(rt.tap_fp16.size() * sizeof(uint16_t)));
      f.flush();
      ++total_dumped_reqs;
      std::fprintf(stderr, "dflash2: dumped %s (magic=%.7s layers=%d prompt=%d taps=%d total_tokens=%d)\n",
                   path.c_str(), hdr.magic, hdr.num_layers, hdr.prompt_len, hdr.total_taps, hdr.total_tokens);
    } else {
      std::fprintf(stderr, "dflash2: failed to open %s for writing\n", path.c_str());
    }
    if (mtp_hid_dump_enabled() && !rt.mtp_pos.empty() && total_toks > 0 && H > 0) {
      std::vector<uint16_t> aligned(static_cast<size_t>(total_toks) * static_cast<size_t>(H), 0);
      std::vector<uint8_t> valid(static_cast<size_t>(total_toks), 0);
      int n_valid = 0;
      for (size_t i = 0; i < rt.mtp_pos.size(); ++i) {
        const int32_t p = rt.mtp_pos[i];
        if (p >= 0 && p < total_toks) {
          if (!valid[static_cast<size_t>(p)]) ++n_valid;
          valid[static_cast<size_t>(p)] = 1;
          std::memcpy(aligned.data() + static_cast<size_t>(p) * static_cast<size_t>(H),
                      rt.mtp_fp16.data() + i * static_cast<size_t>(H),
                      static_cast<size_t>(H) * sizeof(uint16_t));
        }
      }
      const std::filesystem::path mtp_path = dir_path / ("req_" + std::to_string(sid) + ".mtphid");
      std::ofstream mf_out(mtp_path, std::ios::binary | std::ios::trunc);
      if (mf_out) {
        const char magic[8] = {'M','T','P','H','I','D','1','\0'};
        const int32_t mhdr[4] = {H, total_toks, n_valid, rt.prompt_len};
        mf_out.write(magic, 8);
        mf_out.write(reinterpret_cast<const char*>(mhdr), sizeof(mhdr));
        mf_out.write(reinterpret_cast<const char*>(valid.data()), static_cast<std::streamsize>(valid.size()));
        mf_out.write(reinterpret_cast<const char*>(aligned.data()), static_cast<std::streamsize>(aligned.size() * sizeof(uint16_t)));
        mf_out.flush();
      }
    }
    rt = {};
  }
};

bool live_enabled() {
  static const bool on = [] {
    const auto s = vx::platform::env_utf8("VX_DFLASH2_MODEL");
    return s && !s->empty();
  }();
  return on;
}

bool tap_dump_enabled() {
  static const bool on = [] {
    const auto s = vx::platform::env_utf8("VX_DFLASH2_TAP_DIR");
    return s && !s->empty();
  }();
  return on;
}

bool mtp_hid_dump_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("VX_DFLASH2_DUMP_MTP_HID");
    return tap_dump_enabled() && s && *s && std::atoi(s) != 0;
  }();
  return on;
}

TapConfig session_tap_config(const Session* s) {
  return s ? s->tap_cfg : TapConfig{};
}

bool enabled() {
  return live_enabled() || tap_dump_enabled();
}

void* alloc_tap_buffer(int device, int max_rows, int hidden_size) {
  if (!enabled() || max_rows <= 0 || hidden_size <= 0) return nullptr;
  D2DevGuard dev_guard;
  if (cudaError_t se = cudaSetDevice(device); se != cudaSuccess) {
    (void)cudaGetLastError();
    std::fprintf(stderr, "dflash2: cudaSetDevice(%d) failed in alloc_tap_buffer: %s\n", device, cudaGetErrorString(se));
    return nullptr;
  }
  void* ptr = nullptr;
  const size_t bytes = static_cast<size_t>(max_rows) * static_cast<size_t>(tap_row_layers()) *
                       static_cast<size_t>(hidden_size) * sizeof(uint16_t);
  cudaError_t e = cudaMalloc(&ptr, bytes);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    std::fprintf(stderr, "dflash2: cudaMalloc(%zu) on dev %d failed: %s\n", bytes, device, cudaGetErrorString(e));
    return nullptr;
  }
  if (cudaError_t me = cudaMemset(ptr, 0, bytes); me != cudaSuccess) {
    (void)cudaGetLastError();
    std::fprintf(stderr, "dflash2: cudaMemset(%zu) on dev %d failed: %s\n", bytes, device, cudaGetErrorString(me));
    (void)cudaFree(ptr);
    (void)cudaGetLastError();
    return nullptr;
  }
  return ptr;
}

void free_tap_buffer(int device, void* ptr) {
  if (!ptr) return;
  D2DevGuard dev_guard;
  if (cudaSetDevice(device) != cudaSuccess) {
    (void)cudaGetLastError();
    return;
  }
  if (cudaFree(ptr) != cudaSuccess) (void)cudaGetLastError();
}

void enqueue_tap_hc4_mean(int tap_slot, const exec::WindowHeader* d_hdr, int R_bucket,
                          const float* hyper, int H, int HC,
                          void* tap_buf, int max_rows, cudaStream_t st) {
  if (!tap_buf || !d_hdr || !hyper || R_bucket <= 0) return;
  if (tap_slot < 0 || tap_slot >= kNumTapLayers) return;
  const dim3 grid(static_cast<unsigned>((H + 255) / 256), static_cast<unsigned>(R_bucket));
  tap_hc4_mean_kernel<<<grid, 256, 0, st>>>(d_hdr, max_rows, hyper, H, HC, tap_slot, tap_row_layers(),
                                            static_cast<__half*>(tap_buf));
}

void enqueue_tap_hc4_mean_plain(int tap_slot, int n_rows,
                                const float* hyper, int H, int HC,
                                void* tap_buf, int max_rows, cudaStream_t st) {
  if (!tap_buf || !hyper || n_rows <= 0) return;
  if (tap_slot < 0 || tap_slot >= kNumTapLayers) return;
  const dim3 grid(static_cast<unsigned>((H + 255) / 256), static_cast<unsigned>(n_rows));
  tap_hc4_mean_plain_kernel<<<grid, 256, 0, st>>>(n_rows, max_rows, hyper, H, HC, tap_slot, tap_row_layers(),
                                                  static_cast<__half*>(tap_buf));
}

void enqueue_tap_mixed(int tap_slot, const exec::WindowHeader* d_hdr, int R_bucket,
                       const float* mixed, int H,
                       void* tap_buf, int max_rows, cudaStream_t st) {
  if (!tap_buf || !d_hdr || !mixed || R_bucket <= 0) return;
  if (tap_slot < 0 || tap_slot >= kNumTapLayers) return;
  const dim3 grid(static_cast<unsigned>((H + 255) / 256), static_cast<unsigned>(R_bucket));
  tap_mixed_kernel<<<grid, 256, 0, st>>>(d_hdr, max_rows, mixed, H, tap_slot, tap_row_layers(),
                                         static_cast<__half*>(tap_buf));
}

void enqueue_tap_mixed_plain(int tap_slot, int row_offset, int n_rows,
                             const float* mixed, int H,
                             void* tap_buf, int max_rows, cudaStream_t st) {
  if (!tap_buf || !mixed || n_rows <= 0) return;
  if (tap_slot < 0 || tap_slot >= kNumTapLayers) return;
  const dim3 grid(static_cast<unsigned>((H + 255) / 256), static_cast<unsigned>(n_rows));
  tap_mixed_plain_kernel<<<grid, 256, 0, st>>>(row_offset, n_rows, max_rows, mixed, H, tap_slot, tap_row_layers(),
                                               static_cast<__half*>(tap_buf));
}

void enqueue_tap_final_mixed(const exec::WindowHeader* d_hdr, int R_bucket,
                             const float* mixed, int H,
                             void* tap_buf, int max_rows, cudaStream_t st) {
  if (!tap_dump_enabled() || !tap_buf || !d_hdr || !mixed || R_bucket <= 0) return;
  const dim3 grid(static_cast<unsigned>((H + 255) / 256), static_cast<unsigned>(R_bucket));
  tap_final_mixed_kernel<<<grid, 256, 0, st>>>(d_hdr, max_rows, mixed, H, tap_row_layers(),
                                               static_cast<__half*>(tap_buf));
}

void enqueue_tap_final_mixed_plain(int n_rows, const float* mixed, int H,
                                   void* tap_buf, int max_rows, cudaStream_t st) {
  if (!tap_dump_enabled() || !tap_buf || !mixed || n_rows <= 0) return;
  const dim3 grid(static_cast<unsigned>((H + 255) / 256), static_cast<unsigned>(n_rows));
  tap_final_mixed_plain_kernel<<<grid, 256, 0, st>>>(n_rows, max_rows, mixed, H, tap_row_layers(),
                                                     static_cast<__half*>(tap_buf));
}

void enqueue_l45_signal(Session* s, cudaStream_t st) {
  if (!s || !s->early_l45_on || !s->d_l45_armed || !s->d_l45_done) return;
  d2_l45_signal_kernel<<<1, 1, 0, st>>>(s->d_l45_armed, s->d_l45_done);
}

static inline void disarm_l45_only(Session* s) {
  if (!s || !s->early_l45_on || !s->h_l45_armed) return;
  s->armed_l45_seq = 0;
  *s->h_l45_armed = 0ULL;
  std::atomic_thread_fence(std::memory_order_release);
}

static void wait_prev_early_copy(Session* s) {
  if (!s) return;
  if (s->early_l45_on && s->worker_thr.joinable() && s->h_l45_done &&
      s->last_armed_l45_seq > 0 && *s->h_l45_done >= s->last_armed_l45_seq) {
    while (s->early_copied_seq.load(std::memory_order_acquire) < s->last_armed_l45_seq) {
      s->wake_worker0();
      cpu_pause();
    }
  }
  if (s->pending_copy_slot >= 0) {
    const int ps = s->pending_copy_slot;
    s->pending_copy_slot = -1;
    if (ps < Session::kRingSlots && s->copy_done_ev[ps]) {
      D2DevGuard dg;
      if (cudaSetDevice(s->target_device) == cudaSuccess) {
        (void)cudaEventSynchronize(s->copy_done_ev[ps]);
      }
    }
  }
}

void on_window_disarm(Session* s, bool is_multi, bool skip_dmtp_multi) {
  if (!s) return;
  s->multi_bypass = is_multi;
  s->dmtp_multi_bypass = skip_dmtp_multi;
  disarm_l45_only(s);
  wait_prev_early_copy(s);
}

static void drain_slow_ingest(Session* s) {
  if (!s || !s->ingest_inflight) return;
  D2DevGuard dev_guard;
  if (s->engine && s->ingest_done_ev) {
    if (cudaSetDevice(s->draft_device) == cudaSuccess) (void)cudaEventSynchronize(s->ingest_done_ev);
  }
  if (s->engine2 && s->ingest_done_ev2) {
    if (cudaSetDevice(s->draft_device2) == cudaSuccess) (void)cudaEventSynchronize(s->ingest_done_ev2);
  }
  s->ingest_inflight = false;
}

void on_window_begin(Session* s, int req, const void* d_tap_buf, int base_pos,
                     int n_rows, const int32_t* row_tokens, const int* row_positions,
                     int32_t mtp_next_tok, float mtp_next_p, bool is_relaxed, bool is_chain) {
  if (!s) return;
  s->multi_bypass = false;
  s->dmtp_multi_bypass = false;
  // Always drain previous window's early D2H/D2D copy before target overwrites d_tap_buf, even on disarm early returns.
  wait_prev_early_copy(s);
  if (!s->early_l45_on || !s->h_l45_armed || !d_tap_buf || n_rows <= 0 || n_rows > 16 ||
      !row_tokens || !row_positions) {
    disarm_l45_only(s);
    return;
  }
  drain_slow_ingest(s);
  const bool multi_slot = (s->engine && s->engine->kv_slots > 1);
  if (!s->slot_valid(req) || base_pos < 0 || base_pos > s->slot_kv_end[static_cast<size_t>(req)] ||
      base_pos + n_rows > s->max_ctx) {
    disarm_l45_only(s);
    return;
  }
  if (multi_slot ? (req != 0) : (s->active_live_req != req)) {
    disarm_l45_only(s);
    return;
  }

  // Wait for the older early_meta slot (2 windows ago, ~15 ms earlier -> 0 ns!) before reusing slot
  const uint64_t next_lseq = ++s->l45_seq_gen;
  const int eslot = static_cast<int>(next_lseq & 1ULL);
  if (next_lseq > 2) {
    const uint64_t prev_same_slot = next_lseq - 2;
    if (*s->h_l45_done >= prev_same_slot) {
      while (s->early_ingested_seq.load(std::memory_order_acquire) < prev_same_slot) {
        cpu_pause();
      }
    }
  }

  auto& em = s->early_meta[eslot];
  em.seq = next_lseq;
  em.req = req;
  em.base_pos = base_pos;
  em.n_rows = n_rows;
  em.d_tap_buf = d_tap_buf;
  em.spec_B = s->block_size;
  em.mtp_next_tok = mtp_next_tok;
  em.mtp_next_p = mtp_next_p;
  em.is_relaxed = is_relaxed;
  em.is_chain = is_chain;
  em.guard_on = s->req_guard(req);
  for (int j = 0; j < n_rows; ++j) {
    em.positions[j] = row_positions[j];
    em.tokens[j] = row_tokens[j];
  }

  s->armed_l45_seq = next_lseq;
  s->last_armed_l45_seq = next_lseq;
  std::atomic_thread_fence(std::memory_order_release);
  *s->h_l45_armed = next_lseq;
  std::atomic_thread_fence(std::memory_order_seq_cst);
  s->wake_worker0();
}

namespace {

std::vector<int> parse_dflash2_device_env_checked(int ndev) {
  std::vector<int> dlist;
  const char* dd = std::getenv("VX_DFLASH2_DEVICE");
  if (!dd || !*dd) return dlist;
  const char* p = dd;
  while (true) {
    while (*p == ' ' || *p == '\t') ++p;
    errno = 0;
    char* endp = nullptr;
    const long val = std::strtol(p, &endp, 10);
    if (endp == p || errno == ERANGE) {
      throw std::runtime_error("dflash2: invalid VX_DFLASH2_DEVICE='" + std::string(dd) + "'");
    }
    while (*endp == ' ' || *endp == '\t') ++endp;
    if (*endp != '\0' && *endp != ',') {
      throw std::runtime_error("dflash2: invalid VX_DFLASH2_DEVICE='" + std::string(dd) + "'");
    }
    if (val < 0 || val >= static_cast<long>(ndev)) {
      throw std::runtime_error("dflash2: VX_DFLASH2_DEVICE entry " + std::to_string(val) +
                               " out of range [0, " + std::to_string(ndev) + ")");
    }
    dlist.push_back(static_cast<int>(val));
    if (*endp == '\0') break;
    p = endp + 1;
  }
  return dlist;
}

struct D2ReplicaPool {
  std::mutex mu;
  std::vector<int> dlist;
  std::vector<int> active;
  size_t cursor = 0;

  int acquire_locked(const std::vector<int>& cur_dlist) {
    if (cur_dlist.empty()) return -1;
    if (dlist != cur_dlist) {
      dlist = cur_dlist;
      active.assign(dlist.size(), 0);
      cursor = 0;
    }
    const size_t n = dlist.size();
    if (n == 1) {
      ++active[0];
      return dlist[0];
    }
    size_t best = cursor % n;
    for (size_t k = 1; k < n; ++k) {
      const size_t idx = (cursor + k) % n;
      if (active[idx] < active[best]) best = idx;
    }
    ++active[best];
    cursor = (best + 1) % n;
    return dlist[best];
  }

  void release_locked(int dev) {
    if (dev < 0 || dlist.empty() || active.size() != dlist.size()) return;
    size_t best = dlist.size();
    for (size_t i = 0; i < dlist.size(); ++i) {
      if (dlist[i] == dev && active[i] > 0 && (best == dlist.size() || active[i] > active[best])) {
        best = i;
      }
    }
    if (best < dlist.size()) --active[best];
  }
};

D2ReplicaPool& d2_replica_pool() {
  static D2ReplicaPool pool;
  return pool;
}

}  // namespace

int acquire_replica_draft_device() {
  if (!live_enabled()) return -1;
  const char* dd = std::getenv("VX_DFLASH2_DEVICE");
  if (!dd || !*dd) return -1;
  int ndev = 1;
  D2_CK(cudaGetDeviceCount(&ndev));
  const std::vector<int> dlist = parse_dflash2_device_env_checked(ndev);
  if (dlist.empty()) return -1;
  auto& pool = d2_replica_pool();
  std::lock_guard<std::mutex> lk(pool.mu);
  return pool.acquire_locked(dlist);
}

void release_replica_draft_device(int draft_device) {
  if (draft_device < 0) return;
  auto& pool = d2_replica_pool();
  std::lock_guard<std::mutex> lk(pool.mu);
  pool.release_locked(draft_device);
}

ScopedPinnedDraftDevice::ScopedPinnedDraftDevice(int dev) : prev(tls_pinned_draft_device()) {
  tls_pinned_draft_device() = dev;
}

ScopedPinnedDraftDevice::~ScopedPinnedDraftDevice() {
  tls_pinned_draft_device() = prev;
}

Session* create_session(const gguf::ModelFiles& mf, int target_device, int hidden_size,
                        int vocab_size, int max_req_slots, int max_context,
                        int target_body_layers,
                        const ModelFootprintHint& model_hint_override,
                        int target_ep_world,
                        const DraftPlanOverride& draft_plan,
                        const std::vector<int>& tp_group_devices) {
  if (!enabled()) return nullptr;
  int prev = -1;
  cudaGetDevice(&prev);
  struct DevGuard {
    int prev_dev;
    ~DevGuard() { if (prev_dev >= 0) cudaSetDevice(prev_dev); }
  } dev_guard{prev};

  std::unique_ptr<Session, decltype(&destroy_session)> s_guard(new Session(), &destroy_session);
  Session* s = s_guard.get();
  s->target_device = target_device;
  s->H = hidden_size;
  s->vocab = vocab_size;
  s->max_reqs = std::max(1, max_req_slots);
  s->max_ctx = std::max(4096, max_context);
  s->req_guard_cap = std::max(64, s->max_reqs);
  s->req_guard_on = std::make_unique<std::atomic<int32_t>[]>(static_cast<size_t>(s->req_guard_cap));
  for (int i = 0; i < s->req_guard_cap; ++i) s->req_guard_on[static_cast<size_t>(i)].store(0, std::memory_order_relaxed);
  int body_layers = target_body_layers;
  if (body_layers <= 0) {
    if (const auto* arch_kv = mf.kv("general.architecture"); arch_kv && arch_kv->type == gguf::ValueType::STRING) {
      const std::string arch = arch_kv->as_string();
      if (const auto* bc_kv = mf.kv(arch + ".block_count"); bc_kv && bc_kv->is_int()) {
        int n_all = static_cast<int>(bc_kv->as_int());
        int n_nextn = 0;
        if (const auto* nn_kv = mf.kv(arch + ".nextn_predict_layers"); nn_kv && nn_kv->is_int()) {
          n_nextn = std::max(0, static_cast<int>(nn_kv->as_int()));
        }
        body_layers = std::max(0, n_all - n_nextn);
      }
    }
  }
  s->tap_cfg = resolve_tap_config(hidden_size, body_layers);
  auto parse_env_f = [](const char* k, float def, float lo, float hi) -> float {
    const char* v = std::getenv(k);
    if (!v || !*v) return def;
    char* end = nullptr;
    const float x = std::strtof(v, &end);
    if (end == v || !std::isfinite(x)) return def;
    return std::clamp(x, lo, hi);
  };
  if (const auto td = vx::platform::env_utf8("VX_DFLASH2_TAP_DIR"); td && !td->empty()) s->tap_dir = *td;
  if (const auto md = vx::platform::env_utf8("VX_DFLASH2_MODEL"); md && !md->empty()) s->model_dir = *md;
  bool vocab_explicit_off = false;
  if (const auto vf = vx::platform::env_utf8("VX_DFLASH2_VOCAB"); vf && !vf->empty()) {
    const std::string_view sv(*vf);
    if (sv == "none" || sv == "full" || sv == "off" || sv == "0") {
      vocab_explicit_off = true;
    } else {
      s->vocab_file = *vf;
    }
  }
  bool bs_explicit = false;
  if (const char* bs = std::getenv("VX_DFLASH2_BLOCK"); bs && *bs) {
    s->block_size = std::clamp(std::atoi(bs), 2, 16);
    bs_explicit = true;
  }
  if (const char* b3 = std::getenv("VX_BUCKET3"); b3 && *b3) s->b3_on = (b3[0] != '0');
  if (const char* b12 = std::getenv("VX_BUCKET12"); b12 && *b12) s->b12_on = (b12[0] != '0');
  if (const char* df = std::getenv("VX_DMTP_FULL"); df && *df) s->dmtp_full = (std::atoi(df) != 0);
  s->gamma_dmtp = parse_env_f("VX_DMTP_GAMMA", s->gamma_dmtp, 0.05f, 10.0f);
  s->gamma_dmtp_relax = parse_env_f("VX_DMTP_GAMMA_RELAX", s->gamma_dmtp_relax, 0.05f, 10.0f);
  if (s->H == 2048) {
    s->dmtp_min_t1_p = 0.45f;
    s->dmtp_r2_ms = 6.10f;
    s->dmtp_r3_ms = 6.40f;
    s->dmtp_r4_ms = 6.75f;
    s->dmtp_r8_ms = 8.40f;
    s->dmtp_r12_ms = 11.55f;
    s->dmtp_r16_ms = 12.20f;
    s->dmtp_batch_min_cap = 3;  // Qwen4 N=4 @ R=16: allow batched DMTP entry at cap=3 (block_size B=8)
  }
  s->dmtp_min_t1_p = parse_env_f("VX_DMTP_MIN_T1_P", s->dmtp_min_t1_p, 0.0f, 1.0f);
  s->dmtp_min_t1_p_relax = parse_env_f("VX_DMTP_MIN_T1_P_RELAX", s->dmtp_min_t1_p_relax, 0.0f, 1.0f);
  if (const char* dbc = std::getenv("VX_DMTP_BUCKET_COST"); dbc && *dbc) s->dmtp_bucket_cost = (std::atoi(dbc) != 0);
  if (const char* dew = std::getenv("VX_DMTP_EWMA"); dew && *dew) s->dmtp_ewma_on = (std::atoi(dew) != 0);
  if (const char* doa = std::getenv("VX_DFLASH2_OFFLOAD_ADAPT"); doa && *doa) s->offload_adapt_env = (std::atoi(doa) != 0) ? 1 : 0;
  if (const char* dtr = std::getenv("VX_DMTP_TREE"); dtr && *dtr) { s->dmtp_tree_mode = std::clamp(std::atoi(dtr), 0, 2); s->dmtp_tree_explicit = true; }
  s->dmtp_tree_min_ev = parse_env_f("VX_DMTP_TREE_MIN_EV", s->dmtp_tree_min_ev, 0.0f, 1.0f);
  if (const char* d2tr = std::getenv("VX_DFLASH2_TREE"); d2tr && *d2tr) { s->d2_tree_mode = std::clamp(std::atoi(d2tr), 0, 2); s->d2_tree_explicit = true; }
  s->d2_tree_min_ev = parse_env_f("VX_DFLASH2_TREE_MIN_EV", s->d2_tree_min_ev, 0.0f, 1.0f);
  if (const char* dd2d = std::getenv("VX_DMTP_D2D"); dd2d && *dd2d) s->d2d_same_dev_env = (std::atoi(dd2d) != 0);
  const bool lock_r2 = (std::getenv("VX_DMTP_R2_MS") != nullptr && *std::getenv("VX_DMTP_R2_MS") != '\0');
  const bool lock_r3 = (std::getenv("VX_DMTP_R3_MS") != nullptr && *std::getenv("VX_DMTP_R3_MS") != '\0');
  const bool lock_r4 = (std::getenv("VX_DMTP_R4_MS") != nullptr && *std::getenv("VX_DMTP_R4_MS") != '\0');
  const bool lock_r8 = (std::getenv("VX_DMTP_R8_MS") != nullptr && *std::getenv("VX_DMTP_R8_MS") != '\0');
  const bool lock_r12 = (std::getenv("VX_DMTP_R12_MS") != nullptr && *std::getenv("VX_DMTP_R12_MS") != '\0');
  const bool lock_r16 = (std::getenv("VX_DMTP_R16_MS") != nullptr && *std::getenv("VX_DMTP_R16_MS") != '\0');
  s->dmtp_r2_ms = parse_env_f("VX_DMTP_R2_MS", s->dmtp_r2_ms, 0.01f, 1e4f);
  s->dmtp_r3_ms = parse_env_f("VX_DMTP_R3_MS", s->dmtp_r3_ms, 0.01f, 1e4f);
  s->dmtp_r4_ms = parse_env_f("VX_DMTP_R4_MS", s->dmtp_r4_ms, 0.01f, 1e4f);
  s->dmtp_r8_ms = parse_env_f("VX_DMTP_R8_MS", s->dmtp_r8_ms, 0.01f, 1e4f);
  s->dmtp_r12_ms = parse_env_f("VX_DMTP_R12_MS", s->dmtp_r12_ms, 0.01f, 1e4f);
  s->dmtp_r16_ms = parse_env_f("VX_DMTP_R16_MS", s->dmtp_r16_ms, 0.01f, 1e4f);
  if (const char* vei = std::getenv("VX_VTQ_EWMA_INIT"); vei && std::atoi(vei) == 1) {
    if (!lock_r2) s->dmtp_r2_ms = 7.10f;
    if (!lock_r3) s->dmtp_r3_ms = 7.45f;
    if (!lock_r4) s->dmtp_r4_ms = 7.90f;
    if (!lock_r8) s->dmtp_r8_ms = 8.38f;
    if (!lock_r12) s->dmtp_r12_ms = 10.25f;
    if (!lock_r16) s->dmtp_r16_ms = 12.12f;
  }
  s->dmtp_ewma.init(s->dmtp_r2_ms, s->dmtp_r3_ms, s->dmtp_r4_ms, s->dmtp_r8_ms, s->dmtp_r16_ms,
                    lock_r2, lock_r3, lock_r4, lock_r8, lock_r16, s->dmtp_r12_ms, lock_r12);
  s->dmtp_batch_ewma.init(s->dmtp_r2_ms, s->dmtp_r3_ms, s->dmtp_r4_ms, s->dmtp_r8_ms, s->dmtp_r16_ms,
                          lock_r2, lock_r3, lock_r4, lock_r8, lock_r16, s->dmtp_r12_ms, lock_r12);
  if (const char* dp2p = std::getenv("VX_DMTP_P2P"); dp2p && *dp2p) s->dmtp_p2p_env = (std::atoi(dp2p) != 0);
  if (const char* dek = std::getenv("VX_DMTP_EARLY_KICK"); dek && *dek) s->dmtp_early_kick = (std::atoi(dek) != 0);
  s->dmtp_batch_base_ms = parse_env_f("VX_DMTP_BATCH_BASE", s->dmtp_batch_base_ms, 0.0f, 1e4f);
  if (const char* dbs = std::getenv("VX_DMTP_BATCH_SLOPE"); dbs && *dbs) s->batch_slope_env_set = true;
  s->dmtp_batch_slope_ms = parse_env_f("VX_DMTP_BATCH_SLOPE", s->dmtp_batch_slope_ms, 0.0f, 1e4f);
  if (const char* dbm = std::getenv("VX_DMTP_BATCH_MIN_CAP"); dbm && *dbm) s->dmtp_batch_min_cap = std::max(2, std::atoi(dbm));
  if (const char* cm = std::getenv("VX_DFLASH2_CUTOFF_MODE"); cm && *cm) s->cutoff_mode = std::atoi(cm);
  s->cutoff = parse_env_f("VX_DFLASH2_CUTOFF", s->cutoff, 0.0f, 1.0f);
  s->min_p0 = parse_env_f("VX_DFLASH2_MIN_P0", s->min_p0, 0.0f, 1.0f);
  s->gamma = parse_env_f("VX_DFLASH2_GAMMA", s->gamma, 0.05f, 10.0f);
  s->gamma_relax = parse_env_f("VX_DFLASH2_GAMMA_RELAX", s->gamma_relax, 0.05f, 10.0f);
  s->gamma_hyb = parse_env_f("VX_DFLASH2_GAMMA_HYB", s->gamma_hyb, 0.05f, 10.0f);
  s->gamma_hyb_relax = parse_env_f("VX_DFLASH2_GAMMA_HYB_RELAX", s->gamma_hyb_relax, 0.05f, 10.0f);
  s->t0_ms = parse_env_f("VX_DFLASH2_T0", s->t0_ms, 0.01f, 1e4f);
  s->trow_ms = parse_env_f("VX_DFLASH2_TROW", s->trow_ms, 0.0f, 1e4f);
  if (const char* lc = std::getenv("VX_DFLASH2_LEGACY_COST"); lc && *lc) s->legacy_cost = (std::atoi(lc) != 0);
  s->agree_pow = parse_env_f("VX_DFLASH2_AGREE_POW", s->agree_pow, 0.01f, 10.0f);
  s->agree_pow_relax = parse_env_f("VX_DFLASH2_AGREE_POW_RELAX", s->agree_pow_relax, 0.01f, 10.0f);
  if (const char* cf = std::getenv("VX_DFLASH2_C2_FA"); cf && *cf) s->c2_fa_mode = std::atoi(cf);
  if (const char* aa = std::getenv("VX_DFLASH2_AUX_ALT"); aa && *aa) s->aux_alt_mode = (std::atoi(aa) != 0) ? 1 : 0;
  s->c2_fa_min_p = parse_env_f("VX_DFLASH2_C2_FA_P", s->c2_fa_min_p, 0.0f, 1.0f);
  s->c2_fa_min_pr = parse_env_f("VX_DFLASH2_C2_FA_PR", s->c2_fa_min_pr, 0.0f, 1.0f);
  if (const char* ag = std::getenv("VX_DFLASH2_AGREE"); ag && *ag) s->agree_mode = std::atoi(ag);
  if (const char* me = std::getenv("VX_DFLASH2_MIN_EXT"); me && *me) s->min_ext = std::max(0, std::atoi(me));
  if (const char* wd = std::getenv("VX_DFLASH2_WAIT_AT_D"); wd && *wd) s->wait_at_d = std::max(0, std::atoi(wd));
  if (const char* mw = std::getenv("VX_DFLASH2_MAX_WAIT_US"); mw && *mw) s->max_wait_us = std::max(0, std::atoi(mw));
  if (const char* aw = std::getenv("VX_DFLASH2_A1_WAIT_US"); aw && *aw) s->a1_wait_us = std::max(0, std::atoi(aw));
  if (const char* ww = std::getenv("VX_DFLASH2_W0_WAIT_US"); ww && *ww) s->w0_wait_us = std::max(0, std::atoi(ww));
  if (const char* wwd = std::getenv("VX_DFLASH2_W0_WAIT_D"); wwd && *wwd) s->w0_wait_d = std::max(2, std::atoi(wwd));
  bool nb_explicit = false;
  if (const char* nb = std::getenv("VX_DFLASH2_NONBLOCK"); nb && *nb) {
    s->nonblock_handoff = (std::atoi(nb) != 0);
    nb_explicit = true;
  }
  if (const char* ap = std::getenv("VX_DFLASH2_ASYNC"); ap && *ap) s->async_prefetch = (std::atoi(ap) != 0);
  bool worker_explicit = false;
  if (const char* wk = std::getenv("VX_DFLASH2_WORKER"); wk && *wk) {
    s->worker_on = (std::atoi(wk) != 0);
    worker_explicit = true;
  }
  if (const char* el = std::getenv("VX_DFLASH2_EARLY_L45"); el && *el) s->early_l45_on = (std::atoi(el) != 0);
  if (const char* ve = std::getenv("VX_DFLASH2_VERIFY_EARLY"); ve && *ve) s->verify_early = (std::atoi(ve) != 0);
  if (const char* sa = std::getenv("VX_DFLASH2_SPEC_A1"); sa && *sa) s->spec_a1_on = (std::atoi(sa) != 0);
  if (const char* sm = std::getenv("VX_DFLASH2_SPEC_MODE"); sm && *sm) s->spec_a1_mode = std::atoi(sm);
  if (const char* eg = std::getenv("VX_DFLASH2_EARLY_GATE"); eg && *eg) s->early_gate_on = (std::atoi(eg) != 0);
  if (const char* ed = std::getenv("VX_DFLASH2_EARLY_GATE_D"); ed && *ed) s->early_gate_max_d = std::atoi(ed);
  s->early_gate_p1_d2 = parse_env_f("VX_DFLASH2_EG_P1_D2", s->early_gate_p1_d2, 0.0f, 1.0f);
  s->early_gate_p2_d2 = parse_env_f("VX_DFLASH2_EG_P2_D2", s->early_gate_p2_d2, 0.0f, 1.0f);
  s->early_gate_p1_d3 = parse_env_f("VX_DFLASH2_EG_P1_D3", s->early_gate_p1_d3, 0.0f, 1.0f);
  s->early_gate_p2_d3 = parse_env_f("VX_DFLASH2_EG_P2_D3", s->early_gate_p2_d3, 0.0f, 1.0f);
  if (const char* sf = std::getenv("VX_DFLASH2_SUFFIX"); sf && *sf) s->use_suffix = (std::atoi(sf) != 0);
  if (const char* sl = std::getenv("VX_DFLASH2_SOLO_LOOKAHEAD")) s->solo_lookahead = std::atoi(sl) == 1;
  s->solo_min_p = parse_env_f("VX_DFLASH2_SOLO_MIN_P", s->solo_min_p, 0.0f, 1.0f);
  s->r16_fa_reach = parse_env_f("VX_DFLASH2_R16_FA_REACH", s->r16_fa_reach, 0.0f, 1.0f);
  if (const char* wb2 = std::getenv("VX_DFLASH2_W2_BATCH"); wb2 && *wb2) s->w2_batch_max = std::clamp(std::atoi(wb2), 1, 4);
  if (const char* wb0 = std::getenv("VX_DFLASH2_W0_BATCH"); wb0 && *wb0) s->w0_batch_max = std::clamp(std::atoi(wb0), 1, 4);
  if (const char* rs = std::getenv("VX_DFLASH2_ROUND_STATS")) s->round_stats = std::atoi(rs) == 1;
  if (const char* bp = std::getenv("VX_DFLASH2_BPAD"); bp && *bp) s->bucket_pad = (std::atoi(bp) != 0);
  if (const char* q8 = std::getenv("VX_DFLASH2_Q8"); q8 && *q8) s->use_q8 = (std::atoi(q8) != 0);
  if (const char* tr = std::getenv("VX_DFLASH2_TRACE"); tr && std::atoi(tr) != 0) {
    s->trace_on = true;
  }

  s->req_taps.resize(static_cast<size_t>(s->max_reqs));
  s->slot_kv_valid.assign(static_cast<size_t>(s->max_reqs), 1);
  s->slot_kv_end.assign(static_cast<size_t>(s->max_reqs), 0);
  D2_CK(cudaSetDevice(target_device));
  D2_CK(cudaStreamCreateWithFlags(&s->copy_st, cudaStreamNonBlocking));
  D2_CK(cudaEventCreateWithFlags(&s->ready_ev, cudaEventDisableTiming));
  for (int sl = 0; sl < Session::kRingSlots; ++sl) {
    D2_CK(cudaEventCreateWithFlags(&s->copy_done_ev[sl], cudaEventDisableTiming));
    const size_t dec_bytes = static_cast<size_t>(Session::kDecMaxRows) * kNumTapLayers * static_cast<size_t>(s->H) * sizeof(uint16_t);
    D2_CK(cudaMallocHost(&s->h_stage_dec[sl], dec_bytes));
  }
  s->ensure_stage(64);

  if (!s->model_dir.empty()) {
    int ndev = 1;
    D2_CK(cudaGetDeviceCount(&ndev));
    // Default to Same-GPU Zero-Copy on target_device (avoids silently touching another GPU during 1x GPU runs
    // and avoids PCIe host bounce during 2x/4x TP+EP). Set VX_DFLASH2_DEVICE=<id> to place on a separate GPU.
    s->draft_device = target_device;
    const std::vector<int> dlist = parse_dflash2_device_env_checked(ndev);
    const int pinned_dev = tls_pinned_draft_device();
    if (pinned_dev >= 0) {
      if (pinned_dev >= ndev) {
        throw std::runtime_error("dflash2: pinned draft device " + std::to_string(pinned_dev) +
                                 " out of range [0, " + std::to_string(ndev) + ")");
      }
      s->draft_device = pinned_dev;
    } else if (!dlist.empty()) {
      auto& pool = d2_replica_pool();
      std::lock_guard<std::mutex> lk(pool.mu);
      s->draft_device = pool.acquire_locked(dlist);
      s->owns_pool_lease = (s->draft_device >= 0);
    }
    if (const char* d2 = std::getenv("VX_DFLASH2_DEVICE2"); d2 && *d2) {
      const int v2 = std::atoi(d2);
      const bool in_dlist = std::find(dlist.begin(), dlist.end(), v2) != dlist.end();
      if (v2 >= 0 && v2 < ndev && v2 != s->draft_device && v2 != target_device && !in_dlist) {
        s->draft_device2 = v2;
      }
    }
    if (!nb_explicit && s->draft_device2 < 0) {
      // Single-drafter (4+1) hybrid mode: ~0.33 ms wait at d=2 captures 100% of d=2 handoffs (+8.5 tok/s).
      s->nonblock_handoff = false;
    }
    // Build dynamic ModelFootprintHint from the target GGUF/stage so drafter VRAM tiering (host_emb, host_cb,
    // q4, 128k vs 64k) adapts automatically to actual loaded model size vs GPU VRAM (no hardcoded GB walls).
    ModelFootprintHint base_model_hint = model_hint_override;
    const int ep_div = std::max(1, target_ep_world);
    if (base_model_hint.total_model_vram_bytes == 0) {
      uint64_t dense_b = 0, exp_b = 0;
      for (const auto* ti : mf.tensors()) {
        if (!ti) continue;
        const std::string_view nm(ti->name);
        if (nm.find("token_embd") != std::string_view::npos || nm.find("ple") != std::string_view::npos) continue;
        if (nm.find("_exps") != std::string_view::npos || nm.find("ffn_gate_exp") != std::string_view::npos ||
            nm.find("ffn_up_exp") != std::string_view::npos || nm.find("ffn_down_exp") != std::string_view::npos) {
          exp_b += ti->nbytes;
        } else {
          dense_b += ti->nbytes;
        }
      }
      int tp_div = ep_div;
      if (const char* ew = std::getenv("VX_TP_EP_WORLD"); ew && *ew) tp_div = std::max(tp_div, std::atoi(ew));
      base_model_hint.dense_bytes = dense_b / static_cast<uint64_t>(tp_div);
      base_model_hint.routed_expert_bytes = exp_b / static_cast<uint64_t>(tp_div);
      base_model_hint.total_model_vram_bytes = base_model_hint.dense_bytes + base_model_hint.routed_expert_bytes;
    }
    auto is_dedicated_aux_dev = [&](int d_dev) -> bool {
      if (!tp_group_devices.empty()) {
        return std::find(tp_group_devices.begin(), tp_group_devices.end(), d_dev) == tp_group_devices.end();
      }
      return d_dev != s->target_device && ep_div <= 1;
    };
    auto hint_for_draft_dev = [&](int d_dev) -> ModelFootprintHint {
      // Dedicated auxiliary card (outside target / TP group): holds only the drafter, zero target weights.
      if (is_dedicated_aux_dev(d_dev)) {
        ModelFootprintHint aux{};
        aux.total_model_vram_bytes = 1ULL;
        aux.non_draft_overhead_bytes = 512'000'000ULL;
        return aux;
      }
      return base_model_hint;
    };
    auto plan_for_draft_dev = [&](int d_dev) -> DraftPlanOverride {
      if (!is_dedicated_aux_dev(d_dev)) return draft_plan;
      DraftPlanOverride aux_ov{};
      aux_ov.prefer_en_vocab = draft_plan.prefer_en_vocab;
      return aux_ov;
    };
    const ModelFootprintHint model_hint = hint_for_draft_dev(s->draft_device);
    const DraftPlanOverride plan_ov1 = plan_for_draft_dev(s->draft_device);
    const bool auto_vocab_enable = s->vocab_file.empty() && !vocab_explicit_off;
    bool prefer_128k = true;
    std::filesystem::path gdir;
    if (auto_vocab_enable) {
      // Auto-discover EN+KO 128K compact vocab or 64K fallback from resolved VramBudgetPlan or dynamic model footprint.
      if (plan_ov1.active) {
        prefer_128k = plan_ov1.prefer_128k;
      } else {
        cudaDeviceProp dprop{};
        const uint64_t phys_b = (cudaGetDeviceProperties(&dprop, s->draft_device) == cudaSuccess)
                                    ? static_cast<uint64_t>(dprop.totalGlobalMem)
                                    : 0ULL;
        const uint64_t eff_vram_b = effective_draft_vram_bytes(s->draft_device, phys_b);
        prefer_128k = auto_prefer_128k_vocab(eff_vram_b, model_hint);
      }
      gdir = mf.shards().empty() ? std::filesystem::path() : mf.shards().front().path.parent_path();
    }
    auto resolve_unique_gguf_tensor_name = [](const gguf::ModelFiles& f, const std::string& base) -> std::string {
      const bool has_w = f.tensor(base + ".weight") != nullptr;
      const bool has_b = f.tensor(base) != nullptr;
      if (has_w && has_b) {
        throw std::runtime_error("dflash2: duplicate GGUF tensor aliases '" + base + "' and '" + base + ".weight'");
      }
      if (has_w) return base + ".weight";
      if (has_b) return base;
      return {};
    };
    auto make_gguf_loc = [&](const std::string& base, const char* fallback_base) -> GgufTensorLoc {
      std::string tname = resolve_unique_gguf_tensor_name(mf, base);
      if (tname.empty() && fallback_base) tname = resolve_unique_gguf_tensor_name(mf, fallback_base);
      const auto* ti = tname.empty() ? nullptr : mf.tensor(tname);
      if (!ti || ti->shard < 0 || ti->shard >= static_cast<int>(mf.shards().size())) {
        throw std::runtime_error("dflash2: missing target GGUF tensor " + base + "[.weight]");
      }
      GgufTensorLoc loc;
      loc.file_path = mf.shards()[static_cast<size_t>(ti->shard)].path;
      loc.ggml_type = static_cast<int32_t>(ti->type);
      loc.data_offset = ti->abs_offset;
      loc.nbytes = ti->nbytes;
      loc.dims = ti->shape;
      loc.mapped_ptr = mf.tensor_data(*ti);
      return loc;
    };
    const GgufTensorLoc emb_loc = make_gguf_loc("token_embd", nullptr);
    const GgufTensorLoc out_loc = make_gguf_loc("output", "token_embd");

    auto t0 = std::chrono::steady_clock::now();
    s->engine = std::make_unique<DFlash2Engine>();
    s->engine->init(s->draft_device, s->model_dir, emb_loc, out_loc, s->vocab_file, s->use_q8, s->max_ctx, s->max_reqs,
                    s->vocab, gdir, auto_vocab_enable, prefer_128k, model_hint, plan_ov1);
    s->vocab_file = s->engine->resolved_vocab_file;
    bool cfg_has_bs = false;
    if (!bs_explicit) {
      D2Config cfg;
      if (parse_d2_config_json(s->model_dir, cfg) && cfg.has_block_size &&
          cfg.block_size >= 2 && cfg.block_size <= 16) {
        s->block_size = cfg.block_size;
        cfg_has_bs = true;
      }
    }
    s->is_dmtp = s->engine->is_dmtp;
    if (s->is_dmtp) {
      if (!bs_explicit && !cfg_has_bs) s->block_size = 8;
      s->spec_a1_on = false;
      D2_CK(cudaSetDevice(target_device));
      D2_CK(cudaEventCreateWithFlags(&s->dmtp_hid_ev, cudaEventDisableTiming));
      if (s->dmtp_p2p_env) {
        if (s->draft_device == target_device) {
          s->dmtp_p2p_ok = true;
        } else {
          int c1 = 0, c2 = 0;
          if (cudaDeviceCanAccessPeer(&c1, target_device, s->draft_device) == cudaSuccess &&
              cudaDeviceCanAccessPeer(&c2, s->draft_device, target_device) == cudaSuccess &&
              c1 != 0 && c2 != 0) {
            s->dmtp_p2p_ok = true;
          }
        }
      }
    }
    D2_CK(cudaSetDevice(s->draft_device));
    D2_CK(cudaEventCreateWithFlags(&s->ingest_done_ev, cudaEventDisableTiming));
    D2_CK(cudaEventCreateWithFlags(&s->tap_copy_done_ev, cudaEventDisableTiming));
    D2_CK(cudaEventCreateWithFlags(&s->draft_done_ev, cudaEventDisableTiming));

    if (!worker_explicit && s->draft_device == target_device && s->draft_device2 < 0) {
      // Same-GPU Zero-Copy direct mode for standalone DFlash2 and DMTP: skip worker thread wakeup,
      // 16-slot staging ring, and concurrent same-GPU stream contention (keep async worker + early_l45
      // only for dedicated aux-GPU or dual-GPU drafter topologies where true cross-GPU overlap exists).
      s->worker_on = false;
      s->early_l45_on = false;
    }
    if (s->worker_on && s->async_prefetch && s->tap_dir.empty()) {
      s->d2d_same_dev = (s->d2d_same_dev_env && s->draft_device == target_device && s->draft_device2 < 0);
      if (s->d2d_same_dev) {
        D2_CK(cudaSetDevice(target_device));
        const size_t dec_bytes = static_cast<size_t>(Session::kDecMaxRows) * kNumTapLayers * static_cast<size_t>(s->H) * sizeof(uint16_t);
        for (int sl = 0; sl < Session::kRingSlots; ++sl) {
          D2_CK(cudaMalloc(&s->d_stage_dec[sl], dec_bytes));
        }
      }
      // Set up Layer-45 Early-Tap zero-copy signal & staging on target_device
      if (s->early_l45_on) {
        D2_CK(cudaSetDevice(target_device));
        void* p_armed = nullptr;
        void* p_done = nullptr;
        cudaError_t e1 = cudaHostAlloc(&p_armed, sizeof(uint64_t), cudaHostAllocMapped);
        cudaError_t e2 = cudaHostAlloc(&p_done, sizeof(uint64_t), cudaHostAllocMapped);
        if (e1 == cudaSuccess) s->h_l45_armed = static_cast<volatile uint64_t*>(p_armed);
        if (e2 == cudaSuccess) s->h_l45_done = static_cast<volatile uint64_t*>(p_done);
        cudaError_t e3 = (e1 == cudaSuccess) ? cudaHostGetDevicePointer(&s->d_l45_armed, p_armed, 0) : e1;
        cudaError_t e4 = (e2 == cudaSuccess) ? cudaHostGetDevicePointer(&s->d_l45_done, p_done, 0) : e2;
        if (e1 == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess && e4 == cudaSuccess) {
          *s->h_l45_armed = 0ULL;
          *s->h_l45_done = 0ULL;
          D2_CK(cudaStreamCreateWithFlags(&s->early_copy_st, cudaStreamNonBlocking));
          const size_t ebytes = 16ULL * kNumTapLayers * static_cast<size_t>(s->H) * sizeof(uint16_t);
          D2_CK(cudaMallocHost(&s->h_stage_early[0], ebytes));
          D2_CK(cudaMallocHost(&s->h_stage_early[1], ebytes));
          if (s->d2d_same_dev) {
            D2_CK(cudaMalloc(&s->d_stage_early[0], ebytes));
            D2_CK(cudaMalloc(&s->d_stage_early[1], ebytes));
          }
          if (s->verify_early) D2_CK(cudaMallocHost(&s->h_stage_verify, ebytes));
        } else {
          std::fprintf(stderr, "dflash2: warning: mapped host signal failed, disabling early_l45\n");
          s->early_l45_on = false;
        }
      }

      if (!s->is_dmtp && s->engine && s->max_ctx >= 18 && s->engine->max_block >= 16 && s->engine->kActiveVocab > 0) {
        D2_CK(cudaSetDevice(s->draft_device));
        s->engine->ctx_len = 1;
        s->engine->slot_ctx_len[0] = 1;
        s->engine->launch_draft_block_async(0, 1, 16, 0);
        D2_CK(cudaStreamSynchronize(s->engine->st));
        int32_t da4[4] = {0, 0, 0, 0}, dp4[4] = {1, 1, 1, 1};
        for (int nb_pc : {2, 3, 4}) {
          if (s->engine->max_batch_rows >= nb_pc * 16) {
            s->engine->launch_draft_batch_lookahead_async(nb_pc, da4, dp4, 16, 0);
            D2_CK(cudaStreamSynchronize(s->engine->st));
          }
        }
        s->engine->reset();
      }
      // Optional 2nd DFlash2 GPU (e.g. A1 in 4+2 hybrid!)
      if (s->draft_device2 >= 0) {
        s->engine2 = std::make_unique<DFlash2Engine>();
        s->engine2->init(s->draft_device2, s->model_dir, emb_loc, out_loc, s->vocab_file, s->use_q8, s->max_ctx, 1,
                         s->vocab, {}, false, true, hint_for_draft_dev(s->draft_device2),
                         plan_for_draft_dev(s->draft_device2));
        D2_CK(cudaSetDevice(s->draft_device2));
        if (!s->is_dmtp && s->max_ctx >= 18 && s->engine2->max_block >= 16 && s->engine2->kActiveVocab > 0) {
          s->engine2->ctx_len = 1;
          s->engine2->slot_ctx_len[0] = 1;
          s->engine2->launch_draft_block_async(0, 1, 2, 0);
          D2_CK(cudaStreamSynchronize(s->engine2->st));
          s->engine2->launch_draft_block_async(0, 1, 16, 0);
          D2_CK(cudaStreamSynchronize(s->engine2->st));
          int32_t da4[4] = {0, 0, 0, 0}, dp4[4] = {1, 1, 1, 1};
          for (int nb_pc : {2, 3, 4}) {
            if (s->engine2->max_batch_rows >= nb_pc * 16) {
              s->engine2->launch_draft_batch_lookahead_async(nb_pc, da4, dp4, 16, 0);
              D2_CK(cudaStreamSynchronize(s->engine2->st));
            }
          }
          s->engine2->reset();
        }
        D2_CK(cudaEventCreateWithFlags(&s->ingest_done_ev2, cudaEventDisableTiming));
        s->worker2_thr = std::thread([s] { s->worker2_loop(); });
      }
      s->worker_thr = std::thread([s] { s->worker_loop(); });
    } else {
      s->worker_on = false;
      s->early_l45_on = false;
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const auto& tl = s->tap_cfg.layers;
    std::fprintf(stderr,
                 "dflash2: LIVE engine loaded on dev=%d dev2=%d (target_dev=%d) model='%s' tap=%s(%d,%d,%d,%d,%d) max_ctx=%d(ring=%d) dmtp=%d(slots=%d,p2p=%d,ek=%d,bkt=%d,t1=%.2f/%.2f) head=%d q8=%d q4=%d host_emb=%d host_cb=%d B=%d cm=%d gamma=%.2f/%.2f hyb=%.2f/%.2f dmtp_g=%.2f/%.2f(full=%d) cost=%.2f+%.2fr(leg=%d) async=%d worker=%d l45=%d spec_a1=%d(m%d) nb=%d handoff_d=%d agree=%d min_ext=%d in %.2fs\n",
                 s->draft_device, s->draft_device2, target_device, s->model_dir.c_str(),
                 s->tap_cfg.attn_mix ? "attn_mix" : "hc4_mean",
                 tl[0], tl[1], tl[2], tl[3], tl[4],
                 s->max_ctx, s->engine->kv_ring_cap, s->is_dmtp ? 1 : 0,
                 s->engine->kv_slots,
                 s->dmtp_p2p_ok ? 1 : 0, s->dmtp_early_kick ? 1 : 0, s->dmtp_bucket_cost ? 1 : 0,
                 s->dmtp_min_t1_p, s->dmtp_min_t1_p_relax,
                 s->engine->vocab_head,
                 s->use_q8 ? 1 : 0, s->engine->quant_q4_mode, s->engine->emb_is_host_mapped ? 1 : 0,
                 s->engine->cb_is_host_mapped ? 1 : 0,
                 s->block_size, s->cutoff_mode, s->gamma, s->gamma_relax,
                 s->gamma_hyb, s->gamma_hyb_relax, s->gamma_dmtp, s->gamma_dmtp_relax, s->dmtp_full ? 1 : 0,
                 s->t0_ms, s->trow_ms, s->legacy_cost ? 1 : 0,
                 s->async_prefetch ? 1 : 0, s->worker_on ? 1 : 0,
                 s->early_l45_on ? 1 : 0, (s->engine2 && s->spec_a1_on) ? 1 : 0, s->spec_a1_mode,
                 s->nonblock_handoff ? 1 : 0, hybrid_handoff_depth(), s->agree_mode, s->min_ext, sec);
  } else {
    s->worker_on = false;
    s->early_l45_on = false;
    std::fprintf(stderr, "dflash2: tap-only session created (target_dev=%d H=%d vocab=%d layers=%d tap_dir='%s')\n",
                 target_device, hidden_size, vocab_size, tap_row_layers(), s->tap_dir.c_str());
  }

  return s_guard.release();
}

bool destroy_session(Session* s) {
  if (!s) return true;
  disarm_l45_only(s);
  if (s->worker_thr.joinable()) {
    s->wait_worker_idle();
    s->worker_stop.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(s->wake_mu);
      s->wake_cv.notify_all();
    }
    s->worker_thr.join();
  }
  if (s->worker2_thr.joinable()) {
    s->w2_stop.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(s->w2_wake_mu);
      s->w2_wake_cv.notify_all();
    }
    s->worker2_thr.join();
  }
  {
    std::lock_guard<std::mutex> lk(s->mu);
    for (int r = 0; r < static_cast<int>(s->req_taps.size()); ++r) s->flush_req_tap(r);
  }
  bool drained2 = true;
  if (s->engine2) {
    int p = -1;
    const bool got_p = (cudaGetDevice(&p) == cudaSuccess);
    drained2 = (cudaSetDevice(s->draft_device2) == cudaSuccess);
    if (drained2 && s->engine2->st) drained2 = (cudaStreamSynchronize(s->engine2->st) == cudaSuccess);
    if (drained2) {
      if (s->ingest_done_ev2) { (void)cudaEventDestroy(s->ingest_done_ev2); s->ingest_done_ev2 = nullptr; }
      s->engine2.reset();
    } else {
      (void)cudaGetLastError();
      std::fprintf(stderr, "dflash2: draft_device2 drain failed during destroy; retaining allocations\n");
      (void)s->engine2.release();
      s->ingest_done_ev2 = nullptr;
    }
    if (got_p && p >= 0) (void)cudaSetDevice(p);
  }
  bool drained1 = true;
  if (s->engine) {
    int p = -1;
    const bool got_p = (cudaGetDevice(&p) == cudaSuccess);
    drained1 = (cudaSetDevice(s->draft_device) == cudaSuccess);
    if (drained1 && s->engine->st) drained1 = (cudaStreamSynchronize(s->engine->st) == cudaSuccess);
    if (drained1) {
      if (s->ingest_done_ev) { (void)cudaEventDestroy(s->ingest_done_ev); s->ingest_done_ev = nullptr; }
      if (s->tap_copy_done_ev) { (void)cudaEventDestroy(s->tap_copy_done_ev); s->tap_copy_done_ev = nullptr; }
      if (s->draft_done_ev) { (void)cudaEventDestroy(s->draft_done_ev); s->draft_done_ev = nullptr; }
      s->engine.reset();
    } else {
      (void)cudaGetLastError();
      std::fprintf(stderr, "dflash2: draft_device drain failed during destroy; retaining allocations\n");
      (void)s->engine.release();
      s->ingest_done_ev = nullptr;
      s->tap_copy_done_ev = nullptr;
      s->draft_done_ev = nullptr;
    }
    if (got_p && p >= 0) (void)cudaSetDevice(p);
  }
  int prev = -1;
  const bool got_prev = (cudaGetDevice(&prev) == cudaSuccess);
  bool target_drained = (cudaSetDevice(s->target_device) == cudaSuccess);
  if (target_drained && s->early_copy_st) target_drained = (cudaStreamSynchronize(s->early_copy_st) == cudaSuccess);
  if (target_drained && s->copy_st) target_drained = (cudaStreamSynchronize(s->copy_st) == cudaSuccess);
  const bool all_drained = target_drained && drained1 && drained2;
  if (target_drained) {
    if (s->early_copy_st) (void)cudaStreamDestroy(s->early_copy_st);
    for (int sl = 0; sl < Session::kRingSlots; ++sl) {
      if (s->copy_done_ev[sl]) (void)cudaEventDestroy(s->copy_done_ev[sl]);
    }
    if (s->h_l45_armed) (void)cudaFreeHost(const_cast<uint64_t*>(s->h_l45_armed));
    if (s->h_l45_done) (void)cudaFreeHost(const_cast<uint64_t*>(s->h_l45_done));
    if (s->ready_ev) (void)cudaEventDestroy(s->ready_ev);
    if (s->copy_st) (void)cudaStreamDestroy(s->copy_st);
  } else {
    (void)cudaGetLastError();
    std::fprintf(stderr, "dflash2: target_device copy streams drain failed during destroy; retaining DMA buffers\n");
  }
  if (all_drained) {
    for (int sl = 0; sl < 2; ++sl) {
      if (s->h_stage_early[sl]) (void)cudaFreeHost(s->h_stage_early[sl]);
      if (s->d_stage_early[sl]) (void)cudaFree(s->d_stage_early[sl]);
    }
    for (int sl = 0; sl < Session::kRingSlots; ++sl) {
      if (s->h_stage_dec[sl]) (void)cudaFreeHost(s->h_stage_dec[sl]);
      if (s->d_stage_dec[sl]) (void)cudaFree(s->d_stage_dec[sl]);
    }
    if (s->h_stage_verify) (void)cudaFreeHost(s->h_stage_verify);
    if (s->dmtp_hid_ev) { (void)cudaEventDestroy(s->dmtp_hid_ev); s->dmtp_hid_ev = nullptr; }
    if (s->h_stage) (void)cudaFreeHost(s->h_stage);
  } else if (target_drained) {
    std::fprintf(stderr, "dflash2: draft_device drain failed during destroy; retaining cross-device DMA buffers\n");
  }
  if (got_prev && prev >= 0) (void)cudaSetDevice(prev);
  if (drained1 && s->owns_pool_lease && s->draft_device >= 0) {
    release_replica_draft_device(s->draft_device);
    s->owns_pool_lease = false;
  }
  delete s;
  return target_drained;
}

void reset_req(Session* s, int req) {
  if (!s) return;
  std::lock_guard<std::mutex> lk(s->mu);
  if (req < 0 || req >= static_cast<int>(s->req_taps.size())) return;
  const bool multi_slot = (s->engine && s->engine->kv_slots > 1);
  disarm_l45_only(s);
  if (!multi_slot) {
    s->multi_bypass = false;
    s->staged_commit.valid = false;
    s->pending_ho_valid = false;
    s->expected_seq = 0;
    s->expected_from_spec = false;
    s->expected_spec_l45_seq = 0;
    s->expected_req = -1;
  } else {
    if (s->staged_commit.valid && s->staged_commit.req == req) {
      s->staged_commit.valid = false;
    } else {
      s->flush_staged_commit_unlocked();
    }
    if (s->pending_ho_valid && s->pending_ho_req == req) s->pending_ho_valid = false;
    if (s->expected_req == req) {
      s->expected_seq = 0;
      s->expected_from_spec = false;
      s->expected_spec_l45_seq = 0;
      s->expected_req = -1;
    }
  }
  s->wait_worker_idle();
  if (!multi_slot) {
    if (s->round_stats && s->draft_wait_count) {
      std::fprintf(stderr, "d2round: drafts=%u wait_total_ms=%.4f solo=%u/%u",
                   s->draft_wait_count, s->draft_wait_total, s->w0_hits, s->w0_attempts);
      if (s->engine2) std::fprintf(stderr, " aux_ingest=%u aux_arm=%u aux_hit=%u aux_used=%u aux_c1=%u aux_short=%u aux_same=%u aux_long=%u aux_dead=%d",
              s->req_ingest2.load(std::memory_order_relaxed), s->req_arm.load(std::memory_order_relaxed),
              s->req_hit, s->req_used, s->req_case1.load(std::memory_order_relaxed),
              s->req_short, s->req_same, s->req_long,
              int(s->w2_dead.load(std::memory_order_acquire)));
      for (int r = 1; r <= 16; ++r) {
        if (s->verify_counts[r]) std::fprintf(stderr, " r%d=%u/%.4f", r, s->verify_counts[r], s->verify_totals[r]);
      }
      std::fprintf(stderr, "\n");
    }
    s->w0_ticket = {};
    s->w0_n_tickets = 0;
    for (auto& tk : s->w0_tickets) tk = {};
    s->expected_spec_idx = 0;
    s->w0_pending_a1_pred_idx = 0;
    s->req_arm.store(0, std::memory_order_relaxed);
    s->req_case1.store(0, std::memory_order_relaxed);
    s->req_ingest2.store(0, std::memory_order_relaxed);
    s->req_hit = s->req_used = s->req_short = s->req_same = s->req_long = 0;
    s->w0_hits = s->w0_attempts = s->draft_wait_count = 0;
    s->draft_wait_total = 0;
    std::fill_n(s->verify_counts, 17, 0u);
    std::fill_n(s->verify_totals, 17, 0.0);
    s->w0_pred_valid = false;
    s->w0_pending_a1_pred_lseq = 0;
    for (auto& pr : s->prop_ring) pr.valid = false;
  }
  if (!multi_slot || s->dmtp_res.req == req) s->dmtp_res.valid = false;
  if (!multi_slot || s->dmtp_job.req == req) s->dmtp_job = {};
  if (s->dmtp_hid_req == req) s->dmtp_hid_req = -1;
  if (req >= 0 && req < kMaxBatchReqs) s->dmtp_hid_staged_slot[req] = false;
  s->flush_req_tap(req);
  s->req_taps[static_cast<size_t>(req)] = {};
  s->req_taps[static_cast<size_t>(req)].seq_id = s->next_seq_id++;
  s->slot_kv_valid[static_cast<size_t>(req)] = 1;
  s->slot_kv_end[static_cast<size_t>(req)] = 0;
  if (s->engine) {
    if (multi_slot) {
      if (req < s->engine->kv_slots) {
        {
          D2DevGuard dev_guard;
          if (cudaSetDevice(s->draft_device) == cudaSuccess) {
            if ((s->draft_inflight || s->ingest_inflight) && cudaStreamSynchronize(s->engine->st) != cudaSuccess)
              (void)cudaGetLastError();
          } else {
            (void)cudaGetLastError();
          }
          s->engine->reset_slot(req);
          if (s->engine2 && !s->w2_dead.load(std::memory_order_acquire) && (s->ingest_inflight || req == 0)) {
            if (cudaSetDevice(s->draft_device2) == cudaSuccess) {
              if (s->engine2->st && cudaStreamSynchronize(s->engine2->st) != cudaSuccess) {
                s->w2_dead.store(true, std::memory_order_release);
                (void)cudaGetLastError();
              } else if (req == 0) {
                s->engine2->reset();
              }
            } else {
              s->w2_dead.store(true, std::memory_order_release);
              (void)cudaGetLastError();
            }
          }
        }
        s->ingest_inflight = false;
        s->draft_inflight = false;
        if (s->pending_req == req) s->pending_req = -1;
        if (s->active_live_req == req) s->active_live_req = -1;
      }
    } else if (s->active_live_req < 0 || s->active_live_req == req) {
      {
        D2DevGuard dev_guard;
        if (cudaSetDevice(s->draft_device) == cudaSuccess) {
          if ((s->draft_inflight || s->ingest_inflight) && cudaStreamSynchronize(s->engine->st) != cudaSuccess)
            (void)cudaGetLastError();
        } else {
          (void)cudaGetLastError();
        }
        s->engine->reset();
        if (s->engine2 && !s->w2_dead.load(std::memory_order_acquire)) {
          if (cudaSetDevice(s->draft_device2) == cudaSuccess) {
            if (cudaStreamSynchronize(s->engine2->st) != cudaSuccess) {
              s->w2_dead.store(true, std::memory_order_release);
              (void)cudaGetLastError();
            } else {
              s->engine2->reset();
            }
          } else {
            s->w2_dead.store(true, std::memory_order_release);
            (void)cudaGetLastError();
          }
        }
      }
      s->ingest_inflight = false;
      s->draft_inflight = false;
      s->pending_req = -1;
      s->active_live_req = -1;
    }
  }
}

void invalidate_req(Session* s, int req) {
  if (!s) return;
  std::lock_guard<std::mutex> lk(s->mu);
  if (req < 0 || req >= static_cast<int>(s->slot_kv_valid.size())) return;
  const bool multi_slot = (s->engine && s->engine->kv_slots > 1);
  disarm_l45_only(s);
  if (s->staged_commit.valid && s->staged_commit.req == req) {
    s->staged_commit.valid = false;
  } else {
    s->flush_staged_commit_unlocked();
  }
  if (s->pending_ho_valid && s->pending_ho_req == req) s->pending_ho_valid = false;
  if (s->expected_req == req) {
    s->expected_seq = 0;
    s->expected_from_spec = false;
    s->expected_spec_l45_seq = 0;
    s->expected_req = -1;
  }
  s->wait_worker_idle();
  if (!multi_slot || s->dmtp_res.req == req) s->dmtp_res.valid = false;
  if (!multi_slot || s->dmtp_job.req == req) s->dmtp_job = {};
  if (s->dmtp_hid_req == req) s->dmtp_hid_req = -1;
  if (req >= 0 && req < kMaxBatchReqs) s->dmtp_hid_staged_slot[req] = false;
  if (!multi_slot) {
    s->w0_pred_valid = false;
    s->w0_pending_a1_pred_lseq = 0;
    for (auto& pr : s->prop_ring) pr.valid = false;
  }
  s->slot_kv_valid[static_cast<size_t>(req)] = 0;
  s->slot_kv_end[static_cast<size_t>(req)] = 0;
  if (s->engine) {
    if (multi_slot) {
      if (req < s->engine->kv_slots) {
        {
          D2DevGuard dev_guard;
          if (cudaSetDevice(s->draft_device) == cudaSuccess) {
            if ((s->draft_inflight || s->ingest_inflight) && cudaStreamSynchronize(s->engine->st) != cudaSuccess)
              (void)cudaGetLastError();
          } else {
            (void)cudaGetLastError();
          }
          s->engine->reset_slot(req);
          if (s->engine2 && !s->w2_dead.load(std::memory_order_acquire) && (s->ingest_inflight || req == 0)) {
            if (cudaSetDevice(s->draft_device2) == cudaSuccess) {
              if (s->engine2->st && cudaStreamSynchronize(s->engine2->st) != cudaSuccess) {
                s->w2_dead.store(true, std::memory_order_release);
                (void)cudaGetLastError();
              } else if (req == 0) {
                s->engine2->reset();
              }
            } else {
              s->w2_dead.store(true, std::memory_order_release);
              (void)cudaGetLastError();
            }
          }
        }
        s->ingest_inflight = false;
        s->draft_inflight = false;
        if (s->pending_req == req) s->pending_req = -1;
        if (s->active_live_req == req) s->active_live_req = -1;
      }
    } else if (s->active_live_req == req) {
      {
        D2DevGuard dev_guard;
        if (cudaSetDevice(s->draft_device) == cudaSuccess) {
          if ((s->draft_inflight || s->ingest_inflight) && cudaStreamSynchronize(s->engine->st) != cudaSuccess)
            (void)cudaGetLastError();
        } else {
          (void)cudaGetLastError();
        }
        s->engine->reset();
        if (s->engine2 && !s->w2_dead.load(std::memory_order_acquire)) {
          if (cudaSetDevice(s->draft_device2) == cudaSuccess) {
            if (cudaStreamSynchronize(s->engine2->st) != cudaSuccess) {
              s->w2_dead.store(true, std::memory_order_release);
              (void)cudaGetLastError();
            } else {
              s->engine2->reset();
            }
          } else {
            s->w2_dead.store(true, std::memory_order_release);
            (void)cudaGetLastError();
          }
        }
      }
      s->ingest_inflight = false;
      s->draft_inflight = false;
      s->pending_req = -1;
      s->active_live_req = -1;
    }
  }
}

void on_commit(Session* s, int req, const void* d_tap_buf,
               const int* rows, const int* positions, const int32_t* tokens, int count,
               bool is_prefill, cudaStream_t target_stream) {
  if (!s || !d_tap_buf || !positions || count <= 0) return;
  if (req < 0 || req >= static_cast<int>(s->req_taps.size())) return;
  if (!s->tap_dir.empty() && !tokens) return;
  if (rows) {
    for (int j = 0; j < count; ++j) {
      if (rows[j] < 0) return;
    }
  }
  const int p0_chk = positions[0];
  bool pos_contig = (p0_chk >= 0);
  for (int j = 1; j < count && pos_contig; ++j) {
    if (positions[j] != p0_chk + j) pos_contig = false;
  }
  if (!pos_contig) {
    s->slot_kv_valid[static_cast<size_t>(req)] = 0;
    s->slot_kv_end[static_cast<size_t>(req)] = 0;
    disarm_l45_only(s);
    return;
  }

  const int row_layers = tap_row_layers();
  const size_t row_elems = static_cast<size_t>(row_layers) * static_cast<size_t>(s->H);
  const size_t row_bytes = row_elems * sizeof(uint16_t);
  const auto* src_base = static_cast<const uint16_t*>(d_tap_buf);

  const bool multi_slot = (s->engine && s->engine->kv_slots > 1);

  // Zero-overhead bypass during N>=2 multi-user serving windows:
  // - single-slot DFlash2 is N==1 only (`multi_bypass`);
  // - multi-slot DFlash2/DMTP keeps all active slots synced when batched drafting is active,
  //   and bypasses with zero D2H/ingest overhead during Native-MTP auto-fallback (`dmtp_multi_bypass`).
  if (s->worker_on && !is_prefill && s->tap_dir.empty() &&
      ((!multi_slot && s->multi_bypass) || (multi_slot && s->dmtp_multi_bypass))) {
    s->slot_kv_valid[static_cast<size_t>(req)] = 0;
    s->slot_kv_end[static_cast<size_t>(req)] = 0;
    if (!multi_slot) {
      s->staged_commit.valid = false;
      s->pending_ho_valid = false;
      s->active_live_req = -1;
    }
    return;
  }
  // Fast-path A: lock-free async offload to dedicated aux GPU 0 (+ optional aux GPU 1) worker thread (N==1 slot 0)
  if (s->worker_on && !is_prefill && count <= Session::kDecMaxRows && s->tap_dir.empty() &&
      (!multi_slot || (!s->multi_bypass && req == 0))) {
    if (s->w0_kv_invalidated.exchange(false, std::memory_order_acq_rel)) {
      if (s->slot_valid(req)) {
        s->slot_kv_valid[static_cast<size_t>(req)] = 0;
        s->slot_kv_end[static_cast<size_t>(req)] = 0;
      }
      s->active_live_req = -1;
    }
    const int p0 = positions[0];
    const int p_last = positions[count - 1];
    if (!s->slot_valid(req) || p0 < 0 || p0 > s->slot_kv_end[static_cast<size_t>(req)] || p_last >= s->max_ctx ||
        (!multi_slot && s->active_live_req != req && p0 > 0)) {
      s->slot_kv_valid[static_cast<size_t>(req)] = 0;
      s->slot_kv_end[static_cast<size_t>(req)] = 0;
      disarm_l45_only(s);
      return;
    }
    auto ti0 = std::chrono::steady_clock::now();
    const int64_t commit_now_ns = steady_now_ns();
    // Ensure any prior slow-path ingest_context_host() H2D DMA on h_pos_tmp has completed before worker0/worker2 touch it.
    drain_slow_ingest(s);
    // Flush any dangling staged commit (shouldn't occur in normal decode since on_bonus_token follows)
    s->flush_staged_commit_unlocked();

    const uint64_t next_seq = s->submitted_seq + 1;
    const int slot = static_cast<int>(next_seq & Session::kRingMask);
    if (s->slot_seq[slot] > 0) {
      while (s->done_seq.load(std::memory_order_acquire) < s->slot_seq[slot]) {
        cpu_pause();
      }
    }

    // Check whether Layer-45 Early-Tap Streaming ALREADY pre-copied (and for chains, pre-ingested) all accepted rows!
    uint64_t matched_early_seq = 0;
    bool gathered_from_early = false;
    bool has_copy_ev = true;
    bool src_is_dev = false;
    if (s->early_l45_on && s->armed_l45_seq > 0 && s->h_l45_done) {
      const uint64_t lseq = s->armed_l45_seq;
      const int eslot = static_cast<int>(lseq & 1ULL);
      const auto& em = s->early_meta[eslot];
      bool contig0 = (rows == nullptr);
      bool all_in_range = true;
      if (!contig0) {
        contig0 = true;
        for (int j = 0; j < count; ++j) {
          if (rows[j] < 0 || rows[j] >= em.n_rows) { all_in_range = false; contig0 = false; break; }
          if (rows[j] != j) contig0 = false;
        }
      }
      if (all_in_range && em.seq == lseq && em.req == req && count <= em.n_rows &&
          positions[0] == em.base_pos && *s->h_l45_done >= lseq &&
          s->early_failed_seq.load(std::memory_order_acquire) < lseq) {
        if (em.is_chain && contig0) {
          matched_early_seq = lseq;
          has_copy_ev = false;
          ++s->total_l45_hits;
          const int64_t l45_ns = s->early_l45_ns[eslot].load(std::memory_order_acquire);
          if (l45_ns > 0 && commit_now_ns >= l45_ns) {
            s->total_l45_lead_ms += static_cast<double>(commit_now_ns - l45_ns) * 1e-6;
            ++s->total_l45_lead_cnt;
          }
          // Optional bit-exact verification mode (VX_DFLASH2_VERIFY_EARLY=1)
          if (s->verify_early && s->h_stage_verify) {
            while (s->early_copied_seq.load(std::memory_order_acquire) < lseq) {
              cpu_pause();
            }
            D2DevGuard dev_guard;
            bool v_ok = (dev_guard.prev == s->target_device || cudaSetDevice(s->target_device) == cudaSuccess);
            if (v_ok) v_ok = (cudaEventRecord(s->ready_ev, target_stream) == cudaSuccess);
            if (v_ok) v_ok = (cudaStreamWaitEvent(s->copy_st, s->ready_ev, 0) == cudaSuccess);
            if (v_ok) v_ok = (cudaMemcpyAsync(s->h_stage_verify, src_base, static_cast<size_t>(count) * row_bytes,
                                              cudaMemcpyDeviceToHost, s->copy_st) == cudaSuccess);
            if (v_ok) v_ok = (cudaStreamSynchronize(s->copy_st) == cudaSuccess);
            if (!v_ok) {
              (void)cudaGetLastError();
              ++s->total_early_mismatches;
            } else if (std::memcmp(s->h_stage_verify, s->h_stage_early[eslot],
                                   static_cast<size_t>(count) * row_bytes) != 0) {
              ++s->total_early_mismatches;
            }
          }
        } else {
          // Tree window or non-contiguous branch hit: all rows were ALREADY copied at Layer 45!
          // Gather accepted rows from early staging (L2 memcpy or same-GPU D2D) with zero target_stream wait!
          while (s->early_copied_seq.load(std::memory_order_acquire) < lseq) {
            cpu_pause();
          }
          if (s->early_failed_seq.load(std::memory_order_acquire) < lseq) {
            if (s->d2d_same_dev && s->d_stage_early[eslot] && s->d_stage_dec[slot]) {
              D2DevGuard dev_guard;
              bool cp_ok = (dev_guard.prev == s->target_device || cudaSetDevice(s->target_device) == cudaSuccess);
              for (int j = 0; j < count && cp_ok; ++j) {
                const int rj = rows ? rows[j] : j;
                cp_ok = (cudaMemcpyAsync(s->d_stage_dec[slot] + static_cast<size_t>(j) * row_elems,
                                         s->d_stage_early[eslot] + static_cast<size_t>(rj) * row_elems,
                                         row_bytes, cudaMemcpyDeviceToDevice, s->copy_st) == cudaSuccess);
              }
              if (cp_ok) cp_ok = (cudaEventRecord(s->copy_done_ev[slot], s->copy_st) == cudaSuccess);
              if (cp_ok) {
                s->pending_copy_slot = slot;
                gathered_from_early = true;
                has_copy_ev = true;
                src_is_dev = true;
              } else {
                (void)cudaGetLastError();
              }
            } else {
              uint16_t* dst_buf = s->h_stage_dec[slot];
              const uint16_t* esrc = s->h_stage_early[eslot];
              for (int j = 0; j < count; ++j) {
                const int rj = rows ? rows[j] : j;
                std::memcpy(dst_buf + static_cast<size_t>(j) * row_elems,
                            esrc + static_cast<size_t>(rj) * row_elems, row_bytes);
              }
              gathered_from_early = true;
              has_copy_ev = false;
              src_is_dev = false;
            }
            if (gathered_from_early) {
              ++s->total_l45_hits;
              ++s->total_l45_gather_hits;
              const int64_t l45_ns = s->early_l45_ns[eslot].load(std::memory_order_acquire);
              if (l45_ns > 0 && commit_now_ns >= l45_ns) {
                s->total_l45_lead_ms += static_cast<double>(commit_now_ns - l45_ns) * 1e-6;
                ++s->total_l45_lead_cnt;
              }
            }
          }
        }
      }
      disarm_l45_only(s);
    }

    if (matched_early_seq == 0 && !gathered_from_early) {
      // Fallback: copy accepted rows from target GPU d_tap_buf via copy_st (D2D when 4+0 co-resident, else D2H)
      D2DevGuard dev_guard;
      bool cp_ok = (dev_guard.prev == s->target_device || cudaSetDevice(s->target_device) == cudaSuccess);
      if (cp_ok) cp_ok = (cudaEventRecord(s->ready_ev, target_stream) == cudaSuccess);
      if (cp_ok) cp_ok = (cudaStreamWaitEvent(s->copy_st, s->ready_ev, 0) == cudaSuccess);

      bool contig = (rows == nullptr);
      int r0 = 0;
      if (!contig) {
        r0 = rows[0];
        contig = true;
        for (int j = 1; j < count; ++j) {
          if (rows[j] != r0 + j) { contig = false; break; }
        }
      }
      const bool use_d2d = (s->d2d_same_dev && s->d_stage_dec[slot] != nullptr);
      uint16_t* dst_buf = use_d2d ? s->d_stage_dec[slot] : s->h_stage_dec[slot];
      const cudaMemcpyKind ckind = use_d2d ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
      if (cp_ok) {
        if (contig) {
          cp_ok = (cudaMemcpyAsync(dst_buf, src_base + static_cast<size_t>(r0) * row_elems,
                                   static_cast<size_t>(count) * row_bytes, ckind, s->copy_st) == cudaSuccess);
        } else {
          for (int j = 0; j < count && cp_ok; ++j) {
            cp_ok = (cudaMemcpyAsync(dst_buf + static_cast<size_t>(j) * row_elems,
                                     src_base + static_cast<size_t>(rows[j]) * row_elems,
                                     row_bytes, ckind, s->copy_st) == cudaSuccess);
          }
        }
      }
      if (cp_ok) {
        cp_ok = (cudaEventRecord(s->copy_done_ev[slot], s->copy_st) == cudaSuccess);
        if (cp_ok) {
          s->pending_copy_slot = slot;
          has_copy_ev = true;
          src_is_dev = use_d2d;
        }
      }
      if (!cp_ok) {
        (void)cudaGetLastError();
        s->slot_kv_valid[static_cast<size_t>(req)] = 0;
        s->slot_kv_end[static_cast<size_t>(req)] = 0;
        return;
      }
    }

    s->staged_commit.valid = true;
    s->staged_commit.slot = slot;
    s->staged_commit.req = req;
    s->staged_commit.count = count;
    s->staged_commit.early_l45_seq = matched_early_seq;
    s->staged_commit.has_copy_ev = has_copy_ev;
    s->staged_commit.src_is_dev = src_is_dev;
    s->staged_commit.commit_ns = commit_now_ns;
    std::memcpy(s->staged_commit.positions, positions, static_cast<size_t>(count) * sizeof(int32_t));
    s->slot_kv_end[static_cast<size_t>(req)] = p_last + 1;
    if (s->pending_ho_valid) {
      if (s->pending_ho_req == req && positions[0] == s->pending_ho_pos) {
        const int acc_draft = std::max(0, count - 1);
        const int b = (s->pending_ho_d <= 2) ? 0 : (s->pending_ho_d == 3 ? 1 : (s->pending_ho_d == 4 ? 2 : 3));
        ++s->ho_d_cnt[b];
        s->ho_d_prop[b] += static_cast<uint64_t>(s->pending_ho_ext);
        if (acc_draft < s->pending_ho_d) {
          ++s->ho_d_mtp_fail[b];
        } else {
          s->ho_d_acc[b] += static_cast<uint64_t>(std::min(s->pending_ho_ext, acc_draft - s->pending_ho_d));
        }
        if (acc_draft >= s->pending_ho_d + s->pending_ho_ext) ++s->ho_d_full[b];
      }
      s->pending_ho_valid = false;
    }
    ++s->total_commits;
    s->total_tap_rows += static_cast<uint64_t>(count);
    s->total_ingest_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
    return;
  }

  // Fast-path B: lock-free async multi-slot commit (N>=2 concurrent requests or tail N=1 on slot > 0).
  // Overlaps D2H/D2D tap copy + CUDA-Graphed per-slot ingest on Worker 0 with Target Pass-0 MTP!
  if (s->worker_on && !is_prefill && count <= Session::kDecMaxRows && s->tap_dir.empty() &&
      multi_slot && !s->dmtp_multi_bypass && req >= 0 && req < s->engine->kv_slots && req < kMaxBatchReqs) {
    if (s->w0_kv_invalidated.exchange(false, std::memory_order_acq_rel)) {
      if (s->slot_valid(0)) {
        s->slot_kv_valid[0] = 0;
        s->slot_kv_end[0] = 0;
      }
    }
    const int p0 = positions[0];
    const int p_last = positions[count - 1];
    if (!s->slot_valid(req) || p0 < 0 || p0 > s->slot_kv_end[static_cast<size_t>(req)] || p_last >= s->max_ctx) {
      s->slot_kv_valid[static_cast<size_t>(req)] = 0;
      s->slot_kv_end[static_cast<size_t>(req)] = 0;
      disarm_l45_only(s);
      return;
    }
    auto ti0 = std::chrono::steady_clock::now();
    drain_slow_ingest(s);
    s->flush_staged_commit_unlocked();
    disarm_l45_only(s);

    const uint64_t seq = s->submitted_seq + 1;
    const int slot = static_cast<int>(seq & Session::kRingMask);
    if (s->slot_seq[slot] > 0) {
      while (s->done_seq.load(std::memory_order_acquire) < s->slot_seq[slot]) {
        cpu_pause();
      }
    }
    const bool use_d2d = (s->d2d_same_dev && s->d_stage_dec[slot] != nullptr);
    uint16_t* dst_buf = use_d2d ? s->d_stage_dec[slot] : s->h_stage_dec[slot];
    const cudaMemcpyKind ckind = use_d2d ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
    {
      D2DevGuard dev_guard;
      bool cp_ok = (dev_guard.prev == s->target_device || cudaSetDevice(s->target_device) == cudaSuccess);
      if (cp_ok) cp_ok = (cudaEventRecord(s->ready_ev, target_stream) == cudaSuccess);
      if (cp_ok) cp_ok = (cudaStreamWaitEvent(s->copy_st, s->ready_ev, 0) == cudaSuccess);
      bool contig = (rows == nullptr);
      int r0 = 0;
      if (!contig) {
        r0 = rows[0];
        contig = true;
        for (int j = 1; j < count; ++j) {
          if (rows[j] != r0 + j) { contig = false; break; }
        }
      }
      if (cp_ok) {
        if (contig) {
          cp_ok = (cudaMemcpyAsync(dst_buf, src_base + static_cast<size_t>(r0) * row_elems,
                                   static_cast<size_t>(count) * row_bytes, ckind, s->copy_st) == cudaSuccess);
        } else {
          for (int j = 0; j < count && cp_ok; ++j) {
            cp_ok = (cudaMemcpyAsync(dst_buf + static_cast<size_t>(j) * row_elems,
                                     src_base + static_cast<size_t>(rows[j]) * row_elems,
                                     row_bytes, ckind, s->copy_st) == cudaSuccess);
          }
        }
      }
      if (cp_ok) cp_ok = (cudaEventRecord(s->copy_done_ev[slot], s->copy_st) == cudaSuccess);
      if (!cp_ok) {
        (void)cudaGetLastError();
        s->slot_kv_valid[static_cast<size_t>(req)] = 0;
        s->slot_kv_end[static_cast<size_t>(req)] = 0;
        return;
      }
      s->pending_copy_slot = slot;
    }

    s->submitted_seq = seq;
    auto& j = s->jobs[slot];
    j.seq = seq;
    j.slot = slot;
    j.req = req;
    j.count = count;
    std::memcpy(j.positions, positions, static_cast<size_t>(count) * sizeof(int32_t));
    j.bonus_pos = -1;
    j.bonus_tok = -1;
    j.do_draft = false;
    j.was_a1_hit = false;
    j.has_copy_ev = true;
    j.src_is_dev = use_d2d;
    j.early_l45_seq = 0;
    s->slot_seq[slot] = seq;
    s->slot_kv_end[static_cast<size_t>(req)] = p_last + 1;
    s->job_seq.store(seq, std::memory_order_seq_cst);
    s->wake_worker0();

    ++s->total_commits;
    s->total_tap_rows += static_cast<uint64_t>(count);
    s->total_ingest_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
    return;
  }

  std::lock_guard<std::mutex> lk(s->mu);
  disarm_l45_only(s);
  if (!multi_slot || is_prefill) s->multi_bypass = false;
  if (is_prefill) s->dmtp_multi_bypass = false;
  s->flush_staged_commit_unlocked();
  s->pending_ho_valid = false;
  s->expected_seq = 0;
  s->expected_from_spec = false;
  s->expected_spec_l45_seq = 0;
  s->wait_worker_idle();
  if (multi_slot && req >= s->engine->kv_slots && s->tap_dir.empty()) return;

  bool do_live_ingest = (s->engine != nullptr) &&
                        (!multi_slot || (req >= 0 && req < s->engine->kv_slots && req < kMaxBatchReqs));
  const int p0 = positions[0];
  const int p_last = positions[count - 1];
  if (do_live_ingest) {
    if (is_prefill && p0 == 0 && p_last < s->max_ctx) {
      s->slot_kv_valid[static_cast<size_t>(req)] = 1;
      s->slot_kv_end[static_cast<size_t>(req)] = 0;
    } else if (!s->slot_valid(req) || p0 < 0 || p0 > s->slot_kv_end[static_cast<size_t>(req)] || p_last >= s->max_ctx) {
      s->slot_kv_valid[static_cast<size_t>(req)] = 0;
      s->slot_kv_end[static_cast<size_t>(req)] = 0;
      do_live_ingest = false;
    } else if (!multi_slot && s->active_live_req != req && p0 > 0) {
      s->slot_kv_valid[static_cast<size_t>(req)] = 0;
      s->slot_kv_end[static_cast<size_t>(req)] = 0;
      do_live_ingest = false;
    }
  }
  if (!do_live_ingest && s->tap_dir.empty()) return;

  // Same-GPU Zero-Copy fast path: when draft_device == target_device (1x GPU or 2x/4x TP+EP last rank)
  // and tap dumping is off, copy taps directly D2D on engine->st with zero PCIe D2H/H2D bounce!
  if (do_live_ingest && s->draft_device == s->target_device && !s->engine2 && s->tap_dir.empty()) {
    auto ti0 = std::chrono::steady_clock::now();
    D2DevGuard dev_guard;
    auto abort_zc = [&]() {
      (void)cudaGetLastError();
      s->ingest_inflight = false;
      s->draft_inflight = false;
      s->slot_kv_valid[static_cast<size_t>(req)] = 0;
    };
    const int kv_slot = multi_slot ? req : 0;
    if (multi_slot) {
      if (is_prefill && positions[0] == 0) {
        if (cudaSetDevice(s->draft_device) != cudaSuccess ||
            (s->draft_inflight && cudaStreamSynchronize(s->engine->st) != cudaSuccess)) {
          abort_zc();
          return;
        }
        s->draft_inflight = false;
        s->engine->reset_slot(kv_slot);
      } else if (positions[0] > 0 && !s->engine->kv_ring_covers(kv_slot, positions[0])) {
        s->slot_kv_valid[static_cast<size_t>(req)] = 0;
        s->slot_kv_end[static_cast<size_t>(req)] = 0;
        s->engine->reset_slot(kv_slot);
        return;
      }
      if (kv_slot >= 0 && kv_slot < kMaxBatchReqs) s->engine->slot_ctx_len[kv_slot] = positions[0];
      if (kv_slot == 0) s->engine->ctx_len = positions[0];
      s->active_live_req = req;
    } else if (s->active_live_req != req || (is_prefill && positions[0] == 0)) {
      if (cudaSetDevice(s->draft_device) != cudaSuccess ||
          (s->draft_inflight && cudaStreamSynchronize(s->engine->st) != cudaSuccess)) {
        abort_zc();
        return;
      }
      s->draft_inflight = false;
      s->pending_req = -1;
      s->engine->reset();
      s->active_live_req = req;
    }
    try {
      s->engine->ingest_context_device(src_base, rows, row_layers, positions, count, kv_slot,
                                       target_stream, s->ready_ev, s->tap_copy_done_ev);
    } catch (...) {
      abort_zc();
      return;
    }
    if (cudaSetDevice(s->draft_device) != cudaSuccess) {
      abort_zc();
      return;
    }
    if (s->ingest_done_ev) {
      if (cudaEventRecord(s->ingest_done_ev, s->engine->st) != cudaSuccess) {
        abort_zc();
        return;
      }
      // Wait ONLY for the ~5 us D2D copy from d_tap_buf (tap_copy_done_ev) instead of the full 5-layer ingest,
      // allowing target_stream to safely reuse d_tap_buf while DFlash2 ingest runs concurrently on engine->st.
      if (target_stream) {
        cudaEvent_t wait_ev = s->tap_copy_done_ev ? s->tap_copy_done_ev : s->ingest_done_ev;
        if (cudaStreamWaitEvent(target_stream, wait_ev, 0) != cudaSuccess) {
          abort_zc();
          return;
        }
      }
      s->ingest_inflight = true;
    }
    if (is_prefill) {
      if (cudaStreamSynchronize(s->engine->st) != cudaSuccess) {
        abort_zc();
        return;
      }
      s->engine->pos_ring_used = 0;
      s->ingest_inflight = false;
    }
    s->slot_kv_end[static_cast<size_t>(req)] = p_last + 1;
    s->total_ingest_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
    ++s->total_commits;
    s->total_tap_rows += static_cast<uint64_t>(count);
    return;
  }

  if (s->trace_on) {
    std::fprintf(stderr, "d2trace: on_commit req=%d count=%d prefill=%d pos0=%d\n",
                 req, count, is_prefill ? 1 : 0, count > 0 ? positions[0] : -1);
    std::fflush(stderr);
  }
  s->ensure_stage(count);

  D2DevGuard dev_guard;
  auto abort_commit_cuda = [&]() {
    (void)cudaGetLastError();
    s->ingest_inflight = false;
    s->draft_inflight = false;
    s->slot_kv_valid[static_cast<size_t>(req)] = 0;
  };
  if (s->ingest_inflight) {
    bool sync_ok = true;
    if (s->engine && s->ingest_done_ev) {
      if (cudaSetDevice(s->draft_device) != cudaSuccess || cudaEventSynchronize(s->ingest_done_ev) != cudaSuccess)
        sync_ok = false;
    }
    if (s->engine2 && !s->w2_dead.load(std::memory_order_acquire) && s->ingest_done_ev2) {
      if (cudaSetDevice(s->draft_device2) != cudaSuccess || cudaEventSynchronize(s->ingest_done_ev2) != cudaSuccess) {
        s->w2_dead.store(true, std::memory_order_release);
        (void)cudaGetLastError();
      }
    }
    s->ingest_inflight = false;
    if (!sync_ok) {
      abort_commit_cuda();
      return;
    }
  }
  bool cp_ok = (cudaSetDevice(s->target_device) == cudaSuccess);
  if (cp_ok) cp_ok = (cudaEventRecord(s->ready_ev, target_stream) == cudaSuccess);
  if (cp_ok) cp_ok = (cudaStreamWaitEvent(s->copy_st, s->ready_ev, 0) == cudaSuccess);

  bool contig = (rows == nullptr);
  int r0 = 0;
  if (!contig) {
    r0 = rows[0];
    contig = true;
    for (int j = 1; j < count; ++j) {
      if (rows[j] != r0 + j) { contig = false; break; }
    }
  }
  if (cp_ok) {
    if (contig) {
      cp_ok = (cudaMemcpyAsync(s->h_stage, src_base + static_cast<size_t>(r0) * row_elems,
                               static_cast<size_t>(count) * row_bytes, cudaMemcpyDeviceToHost, s->copy_st) == cudaSuccess);
    } else {
      for (int j = 0; j < count && cp_ok; ++j) {
        cp_ok = (cudaMemcpyAsync(s->h_stage + static_cast<size_t>(j) * row_elems,
                                 src_base + static_cast<size_t>(rows[j]) * row_elems,
                                 row_bytes, cudaMemcpyDeviceToHost, s->copy_st) == cudaSuccess);
      }
    }
  }
  if (cp_ok) cp_ok = (cudaStreamSynchronize(s->copy_st) == cudaSuccess);
  if (!cp_ok) {
    abort_commit_cuda();
    return;
  }

  // Immediately enqueue context ingest on draft GPU(s) (both aux GPU 0 and aux GPU 1 stay 100% synced on prefill!)
  if (do_live_ingest) {
    auto ti0 = std::chrono::steady_clock::now();
    const int kv_slot = multi_slot ? req : 0;
    if (multi_slot) {
      if (is_prefill && positions[0] == 0) {
        if (cudaSetDevice(s->draft_device) != cudaSuccess ||
            (s->draft_inflight && cudaStreamSynchronize(s->engine->st) != cudaSuccess)) {
          abort_commit_cuda();
          return;
        }
        s->draft_inflight = false;
        s->engine->reset_slot(kv_slot);
        if (kv_slot == 0 && s->engine2 && !s->w2_dead.load(std::memory_order_acquire)) {
          if (cudaSetDevice(s->draft_device2) != cudaSuccess || cudaStreamSynchronize(s->engine2->st) != cudaSuccess) {
            s->w2_dead.store(true, std::memory_order_release);
            (void)cudaGetLastError();
          } else {
            s->engine2->reset();
          }
          (void)cudaSetDevice(s->draft_device);
        }
      } else if (positions[0] > 0 && !s->engine->kv_ring_covers(kv_slot, positions[0])) {
        s->slot_kv_valid[static_cast<size_t>(req)] = 0;
        s->slot_kv_end[static_cast<size_t>(req)] = 0;
        s->engine->reset_slot(kv_slot);
        return;
      }
      if (kv_slot >= 0 && kv_slot < kMaxBatchReqs) s->engine->slot_ctx_len[kv_slot] = positions[0];
      if (kv_slot == 0) s->engine->ctx_len = positions[0];
      s->active_live_req = req;
    } else if (s->active_live_req != req || (is_prefill && positions[0] == 0)) {
      if (cudaSetDevice(s->draft_device) != cudaSuccess ||
          (s->draft_inflight && cudaStreamSynchronize(s->engine->st) != cudaSuccess)) {
        abort_commit_cuda();
        return;
      }
      s->draft_inflight = false;
      s->pending_req = -1;
      s->engine->reset();
      if (s->engine2 && !s->w2_dead.load(std::memory_order_acquire)) {
        if (cudaSetDevice(s->draft_device2) != cudaSuccess || cudaStreamSynchronize(s->engine2->st) != cudaSuccess) {
          s->w2_dead.store(true, std::memory_order_release);
          (void)cudaGetLastError();
        } else {
          s->engine2->reset();
        }
      }
      s->active_live_req = req;
    }
    const uint16_t* ingest_ptr = s->h_stage;
    std::vector<uint16_t> packed5;
    if (row_layers > kNumTapLayers) {
      const size_t elems5 = static_cast<size_t>(kNumTapLayers) * static_cast<size_t>(s->H);
      packed5.resize(static_cast<size_t>(count) * elems5);
      for (int j = 0; j < count; ++j) {
        std::memcpy(packed5.data() + static_cast<size_t>(j) * elems5,
                    s->h_stage + static_cast<size_t>(j) * row_elems,
                    elems5 * sizeof(uint16_t));
      }
      ingest_ptr = packed5.data();
    }
    bool eng0_launched = false;
    bool eng2_launched = false;
    struct Packed5SyncGuard {
      Session* ss;
      bool need_sync;
      bool* l0;
      bool* l2;
      ~Packed5SyncGuard() {
        if (!need_sync) return;
        if (*l0 && ss->engine && cudaSetDevice(ss->draft_device) == cudaSuccess) {
          (void)cudaStreamSynchronize(ss->engine->st);
        }
        if (*l2 && ss->engine2 && !ss->w2_dead.load(std::memory_order_acquire) &&
            cudaSetDevice(ss->draft_device2) == cudaSuccess) {
          if (cudaStreamSynchronize(ss->engine2->st) != cudaSuccess) {
            ss->w2_dead.store(true, std::memory_order_release);
          }
        }
        (void)cudaGetLastError();
      }
    } p5_guard{s, !packed5.empty(), &eng0_launched, &eng2_launched};

    try {
      s->engine->ingest_context_host(ingest_ptr, positions, count, kv_slot);
      eng0_launched = true;
    } catch (...) {
      abort_commit_cuda();
      return;
    }
    if (cudaSetDevice(s->draft_device) != cudaSuccess) {
      abort_commit_cuda();
      return;
    }
    if (s->ingest_done_ev) {
      if (cudaEventRecord(s->ingest_done_ev, s->engine->st) != cudaSuccess) {
        abort_commit_cuda();
        return;
      }
      s->ingest_inflight = true;
    }
    if (s->engine2 && (!multi_slot || kv_slot == 0) && !s->w2_dead.load(std::memory_order_acquire)) {
      try {
        s->engine2->ctx_len = positions[0];
        s->engine2->slot_ctx_len[0] = positions[0];
        s->engine2->ingest_context_host(ingest_ptr, positions, count, 0);
        eng2_launched = true;
        if (s->ingest_done_ev2) {
          if (cudaSetDevice(s->draft_device2) != cudaSuccess ||
              cudaEventRecord(s->ingest_done_ev2, s->engine2->st) != cudaSuccess) {
            s->w2_dead.store(true, std::memory_order_release);
            (void)cudaGetLastError();
          } else {
            s->ingest_inflight = true;
          }
        }
      } catch (...) {
        s->w2_dead.store(true, std::memory_order_release);
        (void)cudaGetLastError();
      }
    }
    if (is_prefill || !packed5.empty()) {
      if (cudaSetDevice(s->draft_device) != cudaSuccess || cudaStreamSynchronize(s->engine->st) != cudaSuccess) {
        abort_commit_cuda();
        return;
      }
      eng0_launched = false;
      s->ingest_inflight = false;
      if (eng2_launched && s->engine2 && !s->w2_dead.load(std::memory_order_acquire)) {
        if (cudaSetDevice(s->draft_device2) != cudaSuccess || cudaStreamSynchronize(s->engine2->st) != cudaSuccess) {
          s->w2_dead.store(true, std::memory_order_release);
          (void)cudaGetLastError();
        }
      }
      eng2_launched = false;
    }
    s->slot_kv_end[static_cast<size_t>(req)] = p_last + 1;
    s->total_ingest_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
  }

  ++s->total_commits;
  s->total_tap_rows += static_cast<uint64_t>(count);

  if (!s->tap_dir.empty()) {
    auto& rt = s->req_taps[static_cast<size_t>(req)];
    if (rt.seq_id < 0) rt.seq_id = s->next_seq_id++;
    if (is_prefill) {
      for (int j = 0; j < count; ++j) {
        if (positions[j] + 1 > rt.prompt_len) rt.prompt_len = positions[j] + 1;
      }
    }
    const size_t old_sz = rt.tap_fp16.size();
    rt.tap_fp16.resize(old_sz + static_cast<size_t>(count) * row_elems);
    std::memcpy(rt.tap_fp16.data() + old_sz, s->h_stage, static_cast<size_t>(count) * row_bytes);
    for (int j = 0; j < count; ++j) {
      rt.tap_pos.push_back(positions[j]);
      rt.tap_tok.push_back(tokens[j]);
    }
  }
}

void on_commit_batch(Session* s, const void* d_tap_buf, const CommitItem* items, int n_items,
                     bool is_prefill, cudaStream_t target_stream) {
  if (!s || !d_tap_buf || !items || n_items <= 0) return;
  if (n_items == 1) {
    const auto& it = items[0];
    on_commit(s, it.req, d_tap_buf, it.rows, it.positions, it.tokens, it.count, is_prefill, target_stream);
    return;
  }
  const bool multi_slot = (s->engine && s->engine->kv_slots > 1);
  // Coalesce N >= 2 decode commits into a single GPU pass on same-GPU zero-copy sessions.
  if (is_prefill || !multi_slot || s->worker_on || s->draft_device != s->target_device ||
      s->engine2 || !s->tap_dir.empty()) {
    for (int i = 0; i < n_items; ++i) {
      const auto& it = items[i];
      on_commit(s, it.req, d_tap_buf, it.rows, it.positions, it.tokens, it.count, is_prefill, target_stream);
    }
    return;
  }

  std::lock_guard<std::mutex> lk(s->mu);
  disarm_l45_only(s);
  s->flush_staged_commit_unlocked();
  s->pending_ho_valid = false;
  s->expected_seq = 0;
  s->expected_from_spec = false;
  s->expected_spec_l45_seq = 0;
  s->wait_worker_idle();
  if (!s->engine) return;

  std::vector<int> flat_rows;
  std::vector<int32_t> flat_pos;
  std::vector<int32_t> flat_slots;
  std::vector<int> valid_reqs;
  std::vector<int> valid_end;
  valid_reqs.reserve(static_cast<size_t>(n_items));
  valid_end.reserve(static_cast<size_t>(n_items));

  for (int i = 0; i < n_items; ++i) {
    const auto& it = items[i];
    const int req = it.req;
    if (!it.positions || it.count <= 0) continue;
    if (req < 0 || req >= static_cast<int>(s->req_taps.size())) continue;
    if (req >= s->engine->kv_slots || req >= kMaxBatchReqs) continue;
    bool rows_ok = true;
    if (it.rows) {
      for (int j = 0; j < it.count; ++j) {
        if (it.rows[j] < 0) { rows_ok = false; break; }
      }
    }
    if (!rows_ok) continue;
    const int p0 = it.positions[0];
    const int p_last = it.positions[it.count - 1];
    bool pos_contig = (p0 >= 0);
    for (int j = 1; j < it.count && pos_contig; ++j) {
      if (it.positions[j] != p0 + j) pos_contig = false;
    }
    if (!pos_contig || !s->slot_valid(req) || p0 > s->slot_kv_end[static_cast<size_t>(req)] || p_last >= s->max_ctx) {
      s->slot_kv_valid[static_cast<size_t>(req)] = 0;
      s->slot_kv_end[static_cast<size_t>(req)] = 0;
      continue;
    }
    if (p0 > 0 && !s->engine->kv_ring_covers(req, p0)) {
      s->slot_kv_valid[static_cast<size_t>(req)] = 0;
      s->slot_kv_end[static_cast<size_t>(req)] = 0;
      s->engine->reset_slot(req);
      continue;
    }
    s->engine->slot_ctx_len[req] = p0;
    if (req == 0) s->engine->ctx_len = p0;
    s->active_live_req = req;
    for (int j = 0; j < it.count; ++j) {
      flat_rows.push_back(it.rows ? it.rows[j] : j);
      flat_pos.push_back(it.positions[j]);
      flat_slots.push_back(req);
    }
    valid_reqs.push_back(req);
    valid_end.push_back(p_last + 1);
  }
  if (flat_pos.empty()) return;

  auto ti0 = std::chrono::steady_clock::now();
  D2DevGuard dev_guard;
  auto abort_batch = [&]() {
    (void)cudaGetLastError();
    s->ingest_inflight = false;
    s->draft_inflight = false;
    for (int r : valid_reqs) s->slot_kv_valid[static_cast<size_t>(r)] = 0;
  };
  const int row_layers = tap_row_layers();
  const auto* src_base = static_cast<const uint16_t*>(d_tap_buf);
  try {
    s->engine->ingest_context_batch_device(src_base, flat_rows.data(), row_layers,
                                           flat_pos.data(), flat_slots.data(),
                                           static_cast<int>(flat_pos.size()),
                                           target_stream, s->ready_ev, s->tap_copy_done_ev);
  } catch (...) {
    abort_batch();
    return;
  }
  if (cudaSetDevice(s->draft_device) != cudaSuccess) {
    abort_batch();
    return;
  }
  if (s->ingest_done_ev) {
    if (cudaEventRecord(s->ingest_done_ev, s->engine->st) != cudaSuccess) {
      abort_batch();
      return;
    }
    if (target_stream) {
      cudaEvent_t wait_ev = s->tap_copy_done_ev ? s->tap_copy_done_ev : s->ingest_done_ev;
      if (cudaStreamWaitEvent(target_stream, wait_ev, 0) != cudaSuccess) {
        abort_batch();
        return;
      }
    }
    s->ingest_inflight = true;
  }
  for (size_t i = 0; i < valid_reqs.size(); ++i) {
    s->slot_kv_end[static_cast<size_t>(valid_reqs[i])] = valid_end[i];
  }
  s->total_ingest_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
  s->total_commits += static_cast<uint64_t>(valid_reqs.size());
  s->total_tap_rows += static_cast<uint64_t>(flat_pos.size());
}

void on_bonus_token(Session* s, int req, int pos, int32_t token) {
  if (!s) return;
  if (s->worker_on && s->staged_commit.valid && s->staged_commit.req == req) {
    const uint64_t seq = ++s->submitted_seq;
    const int slot = static_cast<int>(seq & Session::kRingMask);
    auto& j = s->jobs[slot];
    j.seq = seq;
    j.slot = slot;
    j.req = req;
    j.count = s->staged_commit.count;
    j.early_l45_seq = s->staged_commit.early_l45_seq;
    j.has_copy_ev = s->staged_commit.has_copy_ev;
    j.src_is_dev = s->staged_commit.src_is_dev;
    std::memcpy(j.positions, s->staged_commit.positions, static_cast<size_t>(j.count) * sizeof(int32_t));
    j.bonus_pos = pos;
    j.bonus_tok = token;
    j.block_size = s->block_size;
    j.guard_on = s->req_guard(req);

    // Check whether aux GPU 1 ALREADY launched a bit-exact speculative draft_block at Layer 45 (t ≈ -1.05 ms)!
    bool a1_hit = false;
    int a1_hit_idx = 0;
    if (s->engine2 && !s->w2_dead.load(std::memory_order_acquire) && j.early_l45_seq > 0 && token >= 0 &&
        pos + 1 < s->max_ctx && j.block_size >= 2 &&
        ([&]() -> bool {
          if (s->early_failed_seq.load(std::memory_order_acquire) >= j.early_l45_seq) return false;
          if (s->early_copied_seq.load(std::memory_order_acquire) >= j.early_l45_seq) return true;
          const auto tec0 = std::chrono::steady_clock::now();
          while (s->early_copied_seq.load(std::memory_order_acquire) < j.early_l45_seq &&
                 s->early_failed_seq.load(std::memory_order_acquire) < j.early_l45_seq) {
            if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tec0).count() >= 0.35) break;
            cpu_pause();
          }
          return s->early_failed_seq.load(std::memory_order_acquire) < j.early_l45_seq &&
                 s->early_copied_seq.load(std::memory_order_acquire) >= j.early_l45_seq;
        })()) {
      const auto& ep = s->early_plan[j.early_l45_seq & 1ULL];
      bool w0_will_hit = false;
      bool w2_can_match = true;
      if (ep.seq == j.early_l45_seq) {
        for (int q = 0; q < ep.w0_n; ++q) {
          if (ep.w0_pos[q] == pos && ep.w0_root[q] == token) {
            w0_will_hit = true;
            break;
          }
        }
        if (ep.b2_pending) {
          w2_can_match = (pos == ep.b2_fa_pos);
          if (!w2_can_match) {
            for (int q = 0; q < ep.pre_w2_n; ++q) {
              if (ep.pre_w2_pos[q] == pos && ep.pre_w2_root[q] == token) {
                w2_can_match = true;
                break;
              }
            }
          }
        }
      }
      bool w2_ready = (!ep.w2_writes_spec || s->w2_b2_done_seq.load(std::memory_order_acquire) >= j.early_l45_seq);
      if (!w0_will_hit && w2_can_match && !w2_ready && ep.b2_pending) {
        auto tb0 = std::chrono::steady_clock::now();
        static const double b2_wait_cap = [] {
          const char* e = std::getenv("VX_DFLASH2_B2_WAIT_MS");
          return (e && *e) ? std::atof(e) : 0.90;
        }();
        while (s->w2_b2_done_seq.load(std::memory_order_acquire) < j.early_l45_seq) {
          if (s->w2_dead.load(std::memory_order_acquire)) break;
          if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count() >= b2_wait_cap) break;
          cpu_pause();
        }
        w2_ready = (s->w2_b2_done_seq.load(std::memory_order_acquire) >= j.early_l45_seq);
      }
      if (!w0_will_hit && w2_ready && s->early_failed_seq.load(std::memory_order_acquire) < j.early_l45_seq) {
        const auto& sp = s->early_spec[j.early_l45_seq & 1ULL];
      if (sp.seq == j.early_l45_seq && sp.has_spec && sp.n_spec > 0 &&
          sp.spec_B == j.block_size && sp.guard_on == j.guard_on) {
        int hit_b = -1;
        for (int b = 0; b < sp.n_spec; ++b) {
          if (sp.spec_pos_arr[b] == pos && sp.spec_root_arr[b] == token) {
            hit_b = b;
            break;
          }
        }
        if (hit_b >= 0) {
          a1_hit = true;
          a1_hit_idx = hit_b;
          ++s->total_a1_spec_hits; ++s->req_hit;
          const int scase = sp.spec_cases[hit_b];
          if (scase == 1) ++s->total_a1_c1_hits;
          else if (scase == 2) ++s->total_a1_c2_hits;
          else if (scase == 3) ++s->total_a1_c2b_hits;
        } else if (sp.spec_pos == pos) {
          ++s->total_a1_miss_same_pos; ++s->req_same;
          if (sp.spec_root2 == token) ++s->total_a1_top2_oracle;
        } else if (pos < sp.spec_pos) {
          ++s->total_a1_miss_short_pos; ++s->req_short;
        } else {
          ++s->total_a1_miss_long_pos; ++s->req_long;
          const auto& em = s->early_meta[j.early_l45_seq & 1ULL];
          if (em.seq == j.early_l45_seq && pos == em.base_pos + em.n_rows) ++s->total_a1_c2_fullacc;
        }
      }
      }
    }

    j.do_draft = (!s->is_dmtp && !a1_hit && token >= 0 && pos + 1 < s->max_ctx && j.block_size >= 2);
    j.was_a1_hit = a1_hit;
    j.a1_hit_idx = a1_hit_idx;
    s->slot_seq[slot] = seq;
    const int64_t cns = s->staged_commit.commit_ns;
    s->staged_commit.valid = false;

    s->expected_seq = seq;
    s->expected_from_spec = a1_hit;
    s->expected_spec_l45_seq = a1_hit ? j.early_l45_seq : 0;
    s->expected_spec_idx = a1_hit ? a1_hit_idx : 0;
    s->expected_commit_ns = cns;
    s->expected_req = req;
    s->expected_root = token;
    s->expected_pos = pos;
    s->expected_B = j.block_size;

    s->job_seq.store(seq, std::memory_order_seq_cst);
    s->wake_worker0();
    return;
  }

  std::lock_guard<std::mutex> lk(s->mu);
  if (s->worker_on) {
    if (s->staged_commit.valid) s->flush_staged_commit_unlocked();
    s->wait_worker_idle();
  }
  if (!s->tap_dir.empty() && req >= 0 && req < static_cast<int>(s->req_taps.size())) {
    s->req_taps[static_cast<size_t>(req)].bonus.emplace_back(pos, token);
  }
  const bool bonus_slot_ok = (s->engine && s->engine->kv_slots > 1)
      ? (req == 0 && !s->multi_bypass && pos == s->engine->slot_ctx_len[0])
      : (s->engine && s->active_live_req == req && pos == s->engine->ctx_len);
  if (s->engine && !s->is_dmtp && s->async_prefetch && s->slot_valid(req) && bonus_slot_ok && token >= 0 &&
      pos + 1 < s->max_ctx && s->block_size >= 2) {
    if (s->engine->kv_slots > 1) s->engine->ctx_len = s->engine->slot_ctx_len[0];
    D2DevGuard dev_guard;
    if (cudaSetDevice(s->draft_device) != cudaSuccess) {
      (void)cudaGetLastError();
      s->draft_inflight = false;
      s->pending_req = -1;
      return;
    }
    if (s->draft_inflight && s->draft_done_ev) {
      const cudaError_t se = cudaEventSynchronize(s->draft_done_ev);
      s->draft_inflight = false;
      if (se != cudaSuccess) {
        (void)cudaGetLastError();
        s->pending_req = -1;
        return;
      }
    }
    const int g_on = s->req_guard(req);
    s->engine->launch_draft_block_async(token, pos, s->block_size, g_on);
    if (s->draft_done_ev) {
      if (cudaEventRecord(s->draft_done_ev, s->engine->st) != cudaSuccess) {
        (void)cudaGetLastError();
        s->draft_inflight = false;
        s->pending_req = -1;
        return;
      }
      s->draft_inflight = true;
    }
    s->pending_req = req;
    s->pending_root = token;
    s->pending_pos = pos;
    s->pending_B = s->block_size;
    s->pending_guard_on = g_on;
  }
}

int hybrid_handoff_depth() {
  static const int v = [] {
    const char* s = std::getenv("VX_DFLASH2_HANDOFF_D");
    return (s && *s) ? std::max(1, std::atoi(s)) : 2;
  }();
  return v;
}

bool is_dmtp(const Session* s) { return s && s->is_dmtp; }

bool checkpoint_is_dmtp(const std::string& model_dir) {
  if (model_dir.empty()) return false;
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path p = vx::platform::utf8_path(model_dir);
  fs::path st_path;
  if (fs::is_regular_file(p, ec)) {
    st_path = p;
  } else {
    if (fs::exists(p / "metrics_dmtp.json", ec)) return true;
    if (fs::is_regular_file(p / "model.safetensors", ec)) st_path = p / "model.safetensors";
    else if (fs::is_regular_file(p / "model-00001-of-00001.safetensors", ec)) st_path = p / "model-00001-of-00001.safetensors";
    else return true;  // Unknown/missing layout: fail-safe to true so @embedded MTP is not skipped.
  }
  std::ifstream in(st_path, std::ios::binary);
  if (!in) return true;
  uint64_t hdr_len = 0;
  in.read(reinterpret_cast<char*>(&hdr_len), 8);
  if (!in || hdr_len == 0 || hdr_len > (32ULL << 20)) return true;
  std::string hdr(static_cast<size_t>(hdr_len), '\0');
  in.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
  if (!in) return true;
  return hdr.find("\"mtp_prefix_conditioner.linear_fc.weight\"") != std::string::npos;
}

float dmtp_min_t1_p(const Session* s, bool is_relaxed) {
  if (!s || !s->is_dmtp || s->dmtp_full) return 0.0f;
  return std::max(0.0f, is_relaxed ? s->dmtp_min_t1_p_relax : s->dmtp_min_t1_p);
}

void note_dmtp_skip_low_t1(Session* s) {
  if (s) ++s->total_dmtp_skipped_low_t1;
}

bool capture_dmtp_hidden(Session* s, int req, const float* d_mixed_row, int hidden_dim, cudaStream_t target_st) {
  if (!s || !s->engine || !s->is_dmtp || !d_mixed_row || hidden_dim != s->engine->kH) return false;
  if (!s->slot_valid(req)) return false;
  D2DevGuard dev_guard;
  if (cudaSetDevice(s->target_device) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  // Ensure any previous background DMTP draft on Worker 0 finished reading d_mtp_hid/h_mtp_hid (~10 ms ago -> 0 ns).
  s->wait_dmtp_idle();
  const size_t bytes = static_cast<size_t>(s->engine->kH) * sizeof(float);
  bool need_h2d = true;
  if (s->dmtp_p2p_ok) {
    cudaError_t err = (s->draft_device == s->target_device)
        ? cudaMemcpyAsync(s->engine->d_mtp_hid, d_mixed_row, bytes, cudaMemcpyDeviceToDevice, target_st)
        : cudaMemcpyPeerAsync(s->engine->d_mtp_hid, s->draft_device, d_mixed_row, s->target_device, bytes, target_st);
    if (err == cudaSuccess) {
      need_h2d = false;
    } else {
      (void)cudaGetLastError();
      s->dmtp_p2p_ok = false;
    }
  }
  if (need_h2d) {
    if (cudaMemcpyAsync(s->engine->h_mtp_hid, d_mixed_row, bytes, cudaMemcpyDeviceToHost, target_st) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  if (s->dmtp_hid_ev) {
    if (cudaEventRecord(s->dmtp_hid_ev, target_st) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  s->dmtp_hid_need_h2d = need_h2d;
  s->dmtp_hid_req = req;
  if (req >= 0 && req < kMaxBatchReqs) {
    s->dmtp_hid_need_h2d_slot[req] = need_h2d;
    s->dmtp_hid_staged_slot[req] = true;
  }
  return true;
}

int dmtp_max_batch_slots(const Session* s) {
  if (!s || !s->engine || !s->is_dmtp) return 0;
  return s->engine->kv_slots;
}

int dmtp_batch_min_cap(const Session* s) {
  if (!s) return 4;
  return s->dmtp_batch_min_cap;
}

void on_mtp_hid_rows(Session* s, const int* reqs, const int* positions,
                     const float* d_mixed, int n_rows, int hidden_size, cudaStream_t st) {
  if (!s || !mtp_hid_dump_enabled() || !reqs || !positions || !d_mixed || n_rows <= 0 || hidden_size != s->H) return;
  std::lock_guard<std::mutex> lk(s->mu);
  std::vector<float> h_f32(static_cast<size_t>(n_rows) * static_cast<size_t>(hidden_size));
  {
    D2DevGuard dev_guard;
    if (cudaSetDevice(s->target_device) != cudaSuccess ||
        cudaMemcpyAsync(h_f32.data(), d_mixed, h_f32.size() * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      (void)cudaGetLastError();
      return;
    }
  }

  for (int r = 0; r < n_rows; ++r) {
    const int req = reqs[r];
    if (req < 0 || req >= static_cast<int>(s->req_taps.size())) continue;
    auto& rt = s->req_taps[static_cast<size_t>(req)];
    if (rt.seq_id < 0) rt.seq_id = s->next_seq_id++;
    rt.mtp_pos.push_back(positions[r]);
    const size_t old_sz = rt.mtp_fp16.size();
    rt.mtp_fp16.resize(old_sz + static_cast<size_t>(hidden_size));
    const float* src = h_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(hidden_size);
    uint16_t* dst = rt.mtp_fp16.data() + old_sz;
    for (int i = 0; i < hidden_size; ++i) {
      const __half hv = f32_to_fp16_host(src[i]);
      std::memcpy(dst + i, &hv, sizeof(uint16_t));
    }
  }
}

bool capture_dmtp_hidden_slot(Session* s, int req, const float* d_mixed_row,
                              int hidden_dim, cudaStream_t target_st) {
  if (!s || !s->engine || !s->is_dmtp || !d_mixed_row || hidden_dim != s->engine->kH) return false;
  if (req < 0 || req >= s->engine->kv_slots || req >= kMaxBatchReqs || !s->slot_valid(req)) return false;
  D2DevGuard dev_guard;
  if (cudaSetDevice(s->target_device) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  s->wait_dmtp_idle();
  const size_t bytes = static_cast<size_t>(s->engine->kH) * sizeof(float);
  const size_t off = static_cast<size_t>(req) * static_cast<size_t>(s->engine->kH);
  bool need_h2d = true;
  if (s->dmtp_p2p_ok) {
    cudaError_t err = (s->draft_device == s->target_device)
        ? cudaMemcpyAsync(s->engine->d_mtp_hid + off, d_mixed_row, bytes, cudaMemcpyDeviceToDevice, target_st)
        : cudaMemcpyPeerAsync(s->engine->d_mtp_hid + off, s->draft_device, d_mixed_row, s->target_device, bytes, target_st);
    if (err == cudaSuccess) {
      need_h2d = false;
    } else {
      (void)cudaGetLastError();
      s->dmtp_p2p_ok = false;
    }
  }
  if (need_h2d) {
    if (cudaMemcpyAsync(s->engine->h_mtp_hid + off, d_mixed_row, bytes, cudaMemcpyDeviceToHost, target_st) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  if (s->dmtp_hid_ev) {
    if (cudaEventRecord(s->dmtp_hid_ev, target_st) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  s->dmtp_hid_need_h2d_slot[req] = need_h2d;
  s->dmtp_hid_staged_slot[req] = true;
  if (req == 0) {
    s->dmtp_hid_need_h2d = need_h2d;
    s->dmtp_hid_req = 0;
  }
  return true;
}

bool kick_dmtp_async(Session* s, int req, int32_t root_token, int root_pos, int32_t t1_token) {
  if (!s || !s->engine || !s->is_dmtp || !s->worker_on || !s->dmtp_early_kick) return false;
  if (!s->slot_valid(req) || s->dmtp_hid_req != req || t1_token < 0 || root_pos + 1 >= s->max_ctx) return false;
  const int B = std::clamp(s->block_size, 2, 16);
  if (B < 3) return false;
  if (s->staged_commit.valid) s->flush_staged_commit_unlocked();
  s->wait_dmtp_idle();
  const uint64_t dseq = ++s->dmtp_submitted_seq;
  s->dmtp_job.seq = dseq;
  s->dmtp_job.req = req;
  s->dmtp_job.root = root_token;
  s->dmtp_job.pos = root_pos;
  s->dmtp_job.t1_tok = t1_token;
  s->dmtp_job.B = B;
  s->dmtp_job.guard_on = s->req_guard(req);
  s->dmtp_job.need_h2d = s->dmtp_hid_need_h2d;
  s->dmtp_job.want_topi = false;
  s->dmtp_job_seq.store(dseq, std::memory_order_seq_cst);
  s->wake_worker0();
  return true;
}

void set_offload_coverage(Session* s, double exp_cov) {
  if (!s) return;
  std::lock_guard<std::mutex> lk(s->mu);
  const bool force_on = (s->offload_adapt_env == 1);
  const bool force_off = (s->offload_adapt_env == 0);
  s->dmtp_ewma.configure_offload(exp_cov, force_on, force_off);
  s->dmtp_batch_ewma.configure_offload(exp_cov, force_on, force_off);
}

void observe_verify_ms(Session* s, int n_reqs, int r_bucket, double verify_ms, int live_rows) {
  if (s && s->round_stats && n_reqs == 1 && r_bucket >= 1 && r_bucket <= 16) {
    ++s->verify_counts[r_bucket];
    s->verify_totals[r_bucket] += verify_ms;
  }
  if (!s || !s->dmtp_ewma_on || r_bucket < 2 || r_bucket > 128) return;
  if (n_reqs <= 1) {
    if (r_bucket <= 16) s->dmtp_ewma.observe(r_bucket, verify_ms, live_rows);
  } else {
    if (r_bucket <= 16) s->dmtp_batch_ewma.observe(r_bucket, verify_ms, live_rows);
    if (verify_ms > 0.1 && verify_ms < 5000.0) {
      const double obs_rows = static_cast<double>(live_rows > 0 ? live_rows : r_bucket);
      if (s->batch_ewma_n == 0) {
        s->batch_win_ms_ewma = verify_ms;
        s->batch_rows_ewma = obs_rows;
      } else {
        constexpr double kAlpha = 0.25;
        s->batch_win_ms_ewma = (1.0 - kAlpha) * s->batch_win_ms_ewma + kAlpha * verify_ms;
        s->batch_rows_ewma = (1.0 - kAlpha) * s->batch_rows_ewma + kAlpha * obs_rows;
      }
      if (s->batch_ewma_n < 1000000) ++s->batch_ewma_n;
    }
  }
}

bool propose_dmtp_chain(Session* s, int req, int32_t root_token, int root_pos,
                        int32_t t1_token, float t1_prob,
                        int cap, int32_t eos_token, bool is_relaxed,
                        std::vector<int32_t>& out_ext_tokens,
                        std::vector<float>& out_ext_q,
                        double* out_ms,
                        std::vector<DmtpFreeSlotBranch>* out_branches,
                        int max_verify_rows,
                        int max_save_branches,
                        const std::vector<int>* verify_buckets,
                        std::vector<int32_t>* out_topi) {
  if (out_ms) *out_ms = 0.0;
  out_ext_tokens.clear();
  out_ext_q.clear();
  if (out_branches) out_branches->clear();
  if (out_topi) out_topi->clear();
  if (!s || !s->engine || !s->is_dmtp || !s->slot_valid(req) || t1_token < 0 || s->dmtp_hid_req != req) {
    return false;
  }
  if (s->staged_commit.valid) s->flush_staged_commit_unlocked();
  if (eos_token >= 0 && t1_token == eos_token) return true;
  const int B = std::clamp(s->block_size, 2, 16);
  const int M = B - 2; // For B=8: rows 1..6 predict T2..T7 (6 continuation tokens after T1 -> 7 total drafts = R=8)
  const int lim_cap = std::min(M, std::max(0, cap - 1));
  if (lim_cap <= 0) return true;

  auto t0 = std::chrono::steady_clock::now();
  double wait_ms = 0.0;
  double draft_exec_ms = 0.0;
  int32_t raw_toks[16] = {};
  float raw_probs[16] = {};
  int32_t raw_alt_toks[16] = {};
  float raw_alt_probs[16] = {};
  int32_t raw_topi[16 * 16] = {};
  for (int m = 0; m < 16; ++m) { raw_toks[m] = -1; raw_alt_toks[m] = -1; }
  const bool want_topi = (out_topi != nullptr);

  const int cur_guard = s->req_guard(req);
  if (s->worker_on && s->worker_thr.joinable()) {
    const bool early_match = (s->dmtp_submitted_seq > 0 &&
                              s->dmtp_job.req == req && s->dmtp_job.root == root_token &&
                              s->dmtp_job.pos == root_pos && s->dmtp_job.t1_tok == t1_token &&
                              s->dmtp_job.B == B && s->dmtp_job.guard_on == cur_guard &&
                              (!want_topi || s->dmtp_job.want_topi));
    if (early_match) {
      ++s->total_dmtp_early_hits;
    } else {
      s->wait_dmtp_idle();
      const uint64_t dseq = ++s->dmtp_submitted_seq;
      s->dmtp_job.seq = dseq;
      s->dmtp_job.req = req;
      s->dmtp_job.root = root_token;
      s->dmtp_job.pos = root_pos;
      s->dmtp_job.t1_tok = t1_token;
      s->dmtp_job.B = B;
      s->dmtp_job.guard_on = cur_guard;
      s->dmtp_job.need_h2d = s->dmtp_hid_need_h2d;
      s->dmtp_job.want_topi = want_topi;
      s->dmtp_job_seq.store(dseq, std::memory_order_seq_cst);
      s->wake_worker0();
    }
    const uint64_t dtgt = s->dmtp_submitted_seq;
    while (s->dmtp_done_seq.load(std::memory_order_acquire) < dtgt) {
      cpu_pause();
    }
    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!s->dmtp_res.valid || s->dmtp_res.req != req || s->dmtp_res.root != root_token ||
        s->dmtp_res.pos != root_pos || s->dmtp_res.t1_tok != t1_token ||
        s->dmtp_res.guard_on != cur_guard || (want_topi && !s->dmtp_res.has_topi)) {
      return false;
    }
    for (int m = 0; m < M; ++m) {
      raw_toks[m] = s->dmtp_res.toks[m];
      raw_probs[m] = s->dmtp_res.probs[m];
      raw_alt_toks[m] = s->dmtp_res.alt_toks[m];
      raw_alt_probs[m] = s->dmtp_res.alt_probs[m];
    }
    if (want_topi) {
      std::memcpy(raw_topi, s->dmtp_res.topi, static_cast<size_t>(M) * 16 * sizeof(int32_t));
    }
    draft_exec_ms = s->dmtp_res.draft_ms;
    wait_ms = wall_ms;
    if (out_ms) *out_ms = wall_ms;
  } else {
    const bool dmtp_multi = (s->engine->kv_slots > 1);
    const bool slot_ok = dmtp_multi
        ? (req == 0 && s->engine->slot_ctx_len[0] == root_pos)
        : (s->active_live_req == req && s->engine->ctx_len == root_pos);
    if (!slot_ok || root_pos + 1 >= s->max_ctx) {
      return false;
    }
    if (dmtp_multi) s->engine->ctx_len = s->engine->slot_ctx_len[0];
    {
      D2DevGuard dev_guard;
      s->engine->run_draft_block_dmtp_staged(root_token, t1_token, root_pos, B,
                                             s->dmtp_hid_need_h2d, s->dmtp_hid_ev, raw_toks, raw_probs, cur_guard,
                                             raw_alt_toks, raw_alt_probs, want_topi ? raw_topi : nullptr);
    }
    draft_exec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    wait_ms = draft_exec_ms;
    if (out_ms) *out_ms = draft_exec_ms;
  }

  int lim = 0;
  while (lim < lim_cap && raw_toks[lim] >= 0) ++lim;
  if (lim <= 0) return false;  // Depleted (e.g. vocab/guard mask): fall back cleanly to Native MTP!
  DmtpBucketCostParams cp;
  cp.dmtp_full = want_topi || s->dmtp_full;
  cp.cutoff_mode = s->cutoff_mode;
  cp.dmtp_bucket_cost = s->dmtp_bucket_cost;
  cp.legacy_cost = s->legacy_cost;
  cp.b12_on = s->b12_on;
  if (s->dmtp_ewma_on) {
    s->dmtp_ewma.fill_params(cp);
  } else {
    cp.r2_ms = s->dmtp_r2_ms;
    cp.r3_ms = s->dmtp_r3_ms;
    cp.r4_ms = s->dmtp_r4_ms;
    cp.r8_ms = s->dmtp_r8_ms;
    cp.r12_ms = s->dmtp_r12_ms;
    cp.r16_ms = s->dmtp_r16_ms;
  }
  cp.t0_ms = s->t0_ms;
  cp.trow_ms = s->trow_ms;
  cp.gamma = is_relaxed ? s->gamma_dmtp_relax : s->gamma_dmtp;
  cp.cutoff = s->cutoff;
  cp.draft_wait_ms = (s->total_dmtp_drafts >= 4)
      ? (s->total_dmtp_wait_ms / static_cast<double>(s->total_dmtp_drafts))
      : wait_ms;
  const int n_ext = choose_dmtp_ext_len(cp, t1_prob, raw_toks, raw_probs, lim, eos_token);

  out_ext_tokens.reserve(static_cast<size_t>(n_ext));
  out_ext_q.reserve(static_cast<size_t>(n_ext));
  for (int k = 0; k < n_ext; ++k) {
    out_ext_tokens.push_back(raw_toks[k]);
    out_ext_q.push_back(raw_probs[k]);
  }
  if (want_topi) {
    out_topi->assign(raw_topi, raw_topi + static_cast<size_t>(M) * 16);
  }

  // Free-Slot Top-2 Tree Branching: fill unused slots inside the ALREADY-CHOSEN verify bucket at 0.00 ms extra verify cost!
  // Under S3 PCIe offload, extra rows trigger extra expert misses (not free), so gate unless explicitly enabled via env.
  const bool allow_dmtp_tree = (s->dmtp_tree_mode > 0) && (!cp.offload_mode || s->dmtp_tree_explicit);
  if (!want_topi && out_branches && n_ext > 0 && max_save_branches > 0 && allow_dmtp_tree &&
      (!is_relaxed || s->dmtp_tree_mode == 1)) {
    const int base_rows = 2 + n_ext;
    int bkt_rows = base_rows;
    if (verify_buckets && !verify_buckets->empty()) {
      for (int b : *verify_buckets) {
        if (b >= base_rows) { bkt_rows = b; break; }
      }
    } else {
      bkt_rows = (base_rows <= 2) ? 2 : (base_rows == 3 ? 3 : (base_rows <= 4 ? 4 : (base_rows <= 8 ? 8 : (s->b12_on && base_rows <= 12 ? 12 : 16))));
    }
    if (max_verify_rows > 0) bkt_rows = std::min(bkt_rows, max_verify_rows);
    *out_branches = choose_dmtp_free_slot_branches(
        t1_prob, raw_toks, raw_probs, raw_alt_toks, raw_alt_probs,
        n_ext, bkt_rows, max_save_branches, cp.gamma, s->dmtp_tree_min_ev, eos_token);
    s->total_dmtp_tree_branches += static_cast<uint64_t>(out_branches->size());
  }

  ++s->total_dmtp_drafts;
  s->total_dmtp_ext_toks += static_cast<uint64_t>(n_ext);
  s->total_dmtp_ms += draft_exec_ms;
  s->total_dmtp_wait_ms += wait_ms;
  return true;
}

int select_grammar_cutoff(const Session* s, const std::vector<float>& probs,
                          bool is_dmtp_mode, float t1_prob, int cap) {
  const int lim = std::min(static_cast<int>(probs.size()), std::max(0, cap));
  if (!s || lim <= 0 || s->cutoff_mode != 2) return lim;
  DmtpBucketCostParams cp;
  cp.b12_on = s->b12_on;
  if (s->dmtp_ewma_on) {
    s->dmtp_ewma.fill_params(cp);
  } else {
    cp.r2_ms = s->dmtp_r2_ms; cp.r3_ms = s->dmtp_r3_ms; cp.r4_ms = s->dmtp_r4_ms;
    cp.r8_ms = s->dmtp_r8_ms; cp.r12_ms = s->dmtp_r12_ms; cp.r16_ms = s->dmtp_r16_ms;
  }
  auto bkt_ms = [&](int rows) -> double { return eval_bucket_cost_ms(cp, rows); };
  const int base_rows = is_dmtp_mode ? 2 : 1;
  const double dms_est = is_dmtp_mode
      ? ((s->total_dmtp_drafts >= 4) ? (s->total_dmtp_wait_ms / static_cast<double>(s->total_dmtp_drafts)) : 0.8)
      : ((s->total_drafts >= 4) ? (s->total_draft_ms / static_cast<double>(s->total_drafts)) : 0.8);
  double pq = is_dmtp_mode ? static_cast<double>(std::clamp(t1_prob, 1e-6f, 1.0f)) : 1.0;
  double e_tau = is_dmtp_mode ? (1.0 + pq) : 1.0;
  double best_score = e_tau / (bkt_ms(base_rows) + dms_est + 0.30);
  int best_k = 0;
  for (int k = 1; k <= lim; ++k) {
    pq *= static_cast<double>(std::clamp(probs[static_cast<size_t>(k - 1)], 1e-6f, 1.0f));
    e_tau += pq;
    const double score = e_tau / (bkt_ms(k + base_rows) + dms_est + 0.30);
    if (score > best_score) {
      best_score = score;
      best_k = k;
    }
  }
  if (best_k <= 0) return std::min(lim, is_dmtp_mode ? 2 : 3);
  if (s->bucket_pad && !cp.offload_mode) {
    const int rows = best_k + base_rows;
    const int bkt = Session::padded_bucket_rows(rows, s->b3_on, s->b12_on);
    return std::min(lim, std::max(best_k, bkt - base_rows));
  }
  return best_k;
}

bool propose_dmtp_batch(Session* s, const std::vector<DmtpBatchReq>& reqs,
                        std::vector<std::vector<int32_t>>& out_ext_tokens,
                        std::vector<std::vector<float>>& out_ext_q,
                        std::vector<uint8_t>& out_handled,
                        double* out_ms,
                        int max_total_rows) {
  if (out_ms) *out_ms = 0.0;
  out_ext_tokens.assign(reqs.size(), {});
  out_ext_q.assign(reqs.size(), {});
  out_handled.assign(reqs.size(), 0);
  if (!s || !s->engine || !s->is_dmtp || reqs.empty()) return false;

  if (s->staged_commit.valid) s->flush_staged_commit_unlocked();
  s->wait_worker_idle();

  std::vector<size_t> valid_idx;
  valid_idx.reserve(reqs.size());
  bool seen_slot[kMaxBatchReqs] = {};
  bool any_handled = false;
  int early_handled_rows = 0;
  int skipped_reqs = 0;
  for (size_t i = 0; i < reqs.size(); ++i) {
    const auto& r = reqs[i];
    if (r.req < 0 || r.req >= s->engine->kv_slots || r.req >= kMaxBatchReqs || !s->slot_valid(r.req) ||
        seen_slot[r.req] || r.t1_token < 0 || !s->dmtp_hid_staged_slot[r.req]) {
      ++skipped_reqs;
      continue;
    }
    if (r.eos_token >= 0 && r.t1_token == r.eos_token) {
      out_handled[i] = 1;
      any_handled = true;
      early_handled_rows += 2;
      s->dmtp_hid_staged_slot[r.req] = false;
      continue;
    }
    if (r.cap <= 1 || s->block_size <= 2) {
      out_handled[i] = 1;
      any_handled = true;
      early_handled_rows += 2;
      s->dmtp_hid_staged_slot[r.req] = false;
      continue;
    }
    if (r.root_pos + 1 >= s->max_ctx || s->engine->slot_ctx_len[r.req] != r.root_pos ||
        static_cast<int>(valid_idx.size()) >= kMaxBatchReqs) {
      ++skipped_reqs;
      continue;
    }
    seen_slot[r.req] = true;
    valid_idx.push_back(i);
  }
  if (valid_idx.empty()) return any_handled;

  const int n_batch = static_cast<int>(valid_idx.size());
  const int max_b = s->engine->max_batch_rows / n_batch;
  if (max_b < 3) return any_handled;
  const int B = std::clamp(std::min(s->block_size, max_b), 2, 16);
  const int M_per = B - 2;
  if (M_per <= 0) return any_handled;

  int32_t slots[kMaxBatchReqs] = {};
  int32_t anchors[kMaxBatchReqs] = {};
  int32_t t1_toks[kMaxBatchReqs] = {};
  int32_t start_pos[kMaxBatchReqs] = {};
  int32_t ctx_lens[kMaxBatchReqs] = {};
  int32_t guard_arr[kMaxBatchReqs] = {};
  bool need_h2d[kMaxBatchReqs] = {};
  int max_ext_req = 1;
  for (int b = 0; b < n_batch; ++b) {
    const auto& r = reqs[valid_idx[static_cast<size_t>(b)]];
    slots[b] = r.req;
    anchors[b] = r.root_token;
    t1_toks[b] = r.t1_token;
    start_pos[b] = r.root_pos;
    ctx_lens[b] = s->engine->slot_ctx_len[r.req];
    guard_arr[b] = s->req_guard(r.req);
    need_h2d[b] = s->dmtp_hid_need_h2d_slot[r.req];
    s->dmtp_hid_staged_slot[r.req] = false;
    max_ext_req = std::max(max_ext_req, std::min(M_per, std::max(1, r.cap - 1)));
  }

  int32_t raw_toks[kMaxBatchReqs * 16] = {};
  float raw_probs[kMaxBatchReqs * 16] = {};
  bool ran_ok = false;
  double exec_ms = 0.0;
  {
    D2DevGuard dev_guard;
    auto t0 = std::chrono::steady_clock::now();
    ran_ok = s->engine->draft_batch_dmtp(n_batch, slots, anchors, t1_toks, start_pos, ctx_lens,
                                         need_h2d, B, s->dmtp_hid_ev, raw_toks, raw_probs, guard_arr,
                                         max_ext_req);
    if (ran_ok && !s->engine2) s->ingest_inflight = false;
    exec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  if (out_ms) *out_ms = exec_ms;
  if (!ran_ok) return any_handled;

  // Deduct rows already committed to early-handled (2 rows each) or skipped fallback entries
  // so valid_idx extensions strictly stay within max_total_rows.
  const int skip_share = (max_total_rows > 0 && !reqs.empty())
                             ? std::max(2, max_total_rows / static_cast<int>(reqs.size()))
                             : 2;
  const int eff_budget = (max_total_rows > 0)
                             ? std::max(0, max_total_rows - early_handled_rows - skipped_reqs * skip_share)
                             : 0;

  std::vector<int> chosen_ext(static_cast<size_t>(n_batch), 0);
  if (n_batch >= 2 && s->dmtp_bucket_cost) {
    std::vector<DmtpBatchItemPolicy> pitems(static_cast<size_t>(n_batch));
    int sum_cap_rows = 2 * n_batch;
    for (int b = 0; b < n_batch; ++b) {
      const auto& r = reqs[valid_idx[static_cast<size_t>(b)]];
      const int32_t* rtok = raw_toks + b * 16;
      const float* rprob = raw_probs + b * 16;
      const int lim_cap = std::min(max_ext_req, std::max(0, r.cap - 1));
      int lim = 0;
      while (lim < lim_cap && rtok[lim] >= 0) ++lim;
      pitems[static_cast<size_t>(b)] = {
          r.t1_prob, rtok, rprob, lim, r.eos_token,
          r.is_relaxed ? s->gamma_dmtp_relax : s->gamma_dmtp};
      sum_cap_rows += lim;
    }
    const int eff_max_rows = (max_total_rows > 0) ? std::min(eff_budget, sum_cap_rows) : sum_cap_rows;
    chosen_ext = choose_dmtp_batch_ext_lens(pitems, s->dmtp_batch_ewma, eff_max_rows, exec_ms,
                                            s->dmtp_full, s->cutoff_mode, s->cutoff);
  } else {
    int rem_ext = (max_total_rows > 0) ? std::max(0, eff_budget - 2 * n_batch) : std::numeric_limits<int>::max();
    for (int b = 0; b < n_batch; ++b) {
      const auto& r = reqs[valid_idx[static_cast<size_t>(b)]];
      const int32_t* rtok = raw_toks + b * 16;
      const float* rprob = raw_probs + b * 16;
      int lim_cap = std::min(max_ext_req, std::max(0, r.cap - 1));
      if (max_total_rows > 0) lim_cap = std::min(lim_cap, rem_ext);
      int lim = 0;
      while (lim < lim_cap && rtok[lim] >= 0) ++lim;
      DmtpBucketCostParams cp;
      cp.dmtp_full = s->dmtp_full;
      cp.cutoff_mode = s->cutoff_mode;
      cp.dmtp_bucket_cost = s->dmtp_bucket_cost;
      cp.legacy_cost = s->legacy_cost;
      if (s->dmtp_ewma_on) {
        s->dmtp_ewma.fill_params(cp);
      } else {
        cp.r2_ms = s->dmtp_r2_ms;
        cp.r3_ms = s->dmtp_r3_ms;
        cp.r4_ms = s->dmtp_r4_ms;
        cp.r8_ms = s->dmtp_r8_ms;
        cp.r16_ms = s->dmtp_r16_ms;
      }
      cp.t0_ms = s->t0_ms;
      cp.trow_ms = s->trow_ms;
      cp.gamma = r.is_relaxed ? s->gamma_dmtp_relax : s->gamma_dmtp;
      cp.cutoff = s->cutoff;
      cp.draft_wait_ms = exec_ms;
      const int ext_b = choose_dmtp_ext_len(cp, r.t1_prob, rtok, rprob, lim, r.eos_token);
      chosen_ext[static_cast<size_t>(b)] = ext_b;
      if (max_total_rows > 0) rem_ext = std::max(0, rem_ext - ext_b);
    }
  }

  uint64_t batch_ext_sum = 0;
  for (int b = 0; b < n_batch; ++b) {
    const size_t idx = valid_idx[static_cast<size_t>(b)];
    const int32_t* rtok = raw_toks + b * 16;
    const float* rprob = raw_probs + b * 16;
    const int n_ext = chosen_ext[static_cast<size_t>(b)];
    auto& et = out_ext_tokens[idx];
    auto& eq = out_ext_q[idx];
    et.reserve(static_cast<size_t>(n_ext));
    eq.reserve(static_cast<size_t>(n_ext));
    for (int k = 0; k < n_ext; ++k) {
      et.push_back(rtok[k]);
      eq.push_back(rprob[k]);
    }
    out_handled[idx] = 1;
    batch_ext_sum += static_cast<uint64_t>(n_ext);
  }

  ++s->total_dmtp_batch_calls;
  s->total_dmtp_batch_reqs += static_cast<uint64_t>(n_batch);
  s->total_dmtp_batch_ext_toks += batch_ext_sum;
  s->total_dmtp_batch_ms += exec_ms;
  return true;
}

int standalone_max_batch_slots(const Session* s) {
  if (!s || !s->engine || s->is_dmtp) return 0;
  return s->engine->kv_slots;
}

bool propose_standalone_batch(Session* s, const std::vector<DraftReq>& reqs,
                              std::vector<std::vector<int32_t>>& out_tokens,
                              std::vector<std::vector<float>>& out_q,
                              std::vector<uint8_t>& out_handled,
                              double* out_ms,
                              std::vector<std::vector<int32_t>>* out_topi,
                              std::vector<DmtpFreeSlotBranch>* out_branches0,
                              int max_verify_rows,
                              int max_save_branches) {
  if (out_ms) *out_ms = 0.0;
  out_tokens.assign(reqs.size(), {});
  out_q.assign(reqs.size(), {});
  out_handled.assign(reqs.size(), 0);
  if (out_topi) out_topi->assign(reqs.size(), {});
  if (out_branches0) out_branches0->clear();
  if (!s || !s->engine || s->is_dmtp || reqs.empty()) return false;

  // Fast single-request path on slot 0 uses CUDA-Graph replay inside propose_chain().
  // Grammar-guided requests use draft_batch_standalone() so they also read back top-16 candidate IDs (448 B).
  if (reqs.size() == 1 && reqs[0].req == 0 && (!reqs[0].has_grammar || !out_topi)) {
    if (propose_chain(s, reqs[0], out_tokens[0], out_q[0], out_ms,
                      out_branches0, max_verify_rows, max_save_branches)) {
      out_handled[0] = 1;
      return true;
    }
    return false;
  }

  std::lock_guard<std::mutex> lk(s->mu);
  if (s->staged_commit.valid) s->flush_staged_commit_unlocked();
  s->wait_worker_idle();
  if (s->draft_inflight) {
    D2DevGuard dg;
    const bool sync_ok = (cudaSetDevice(s->draft_device) == cudaSuccess) &&
                         ((s->draft_done_ev ? cudaEventSynchronize(s->draft_done_ev)
                                            : cudaStreamSynchronize(s->engine->st)) == cudaSuccess);
    s->draft_inflight = false;
    if (!sync_ok) {
      (void)cudaGetLastError();
      return false;
    }
  }

  std::vector<size_t> valid_idx;
  valid_idx.reserve(reqs.size());
  bool seen_slot[kMaxBatchReqs] = {};
  int max_cap_seen = 0;
  for (size_t i = 0; i < reqs.size(); ++i) {
    const auto& r = reqs[i];
    if (r.req < 0 || r.req >= s->engine->kv_slots || r.req >= kMaxBatchReqs || !s->slot_valid(r.req)) continue;
    if (seen_slot[r.req]) continue;
    const int cap = std::min(15, std::max(r.max_draft, r.burst_max_draft));
    if (cap <= 0) {
      out_handled[i] = 1;
      continue;
    }
    if (r.root_pos < 0 || r.root_pos + 1 >= s->max_ctx || s->engine->slot_ctx_len[r.req] != r.root_pos) continue;
    if (static_cast<int>(valid_idx.size()) >= kMaxBatchReqs) break;
    seen_slot[r.req] = true;
    valid_idx.push_back(i);
    if (cap > max_cap_seen) max_cap_seen = cap;
  }
  if (valid_idx.empty()) return false;

  const int n_batch = static_cast<int>(valid_idx.size());
  const int max_b = s->engine->max_batch_rows / n_batch;
  const int max_blk = std::min(16, s->engine->max_block);
  if (max_b < 2 || max_blk < 2) return false;
  const int B = std::clamp(std::min({s->block_size, max_blk, max_b, max_cap_seen + 1}), 2, max_blk);
  const int M_per = B - 1;
  if (M_per <= 0) return false;

  int32_t slots[kMaxBatchReqs] = {};
  int32_t anchors[kMaxBatchReqs] = {};
  int32_t start_pos[kMaxBatchReqs] = {};
  int32_t ctx_lens[kMaxBatchReqs] = {};
  int32_t guard_arr[kMaxBatchReqs] = {};
  for (int b = 0; b < n_batch; ++b) {
    const auto& r = reqs[valid_idx[static_cast<size_t>(b)]];
    slots[b] = r.req;
    anchors[b] = r.root_token;
    start_pos[b] = r.root_pos;
    ctx_lens[b] = s->engine->slot_ctx_len[r.req];
    guard_arr[b] = s->req_guard(r.req);
  }

  bool any_grammar = false;
  for (int b = 0; b < n_batch; ++b) {
    if (reqs[valid_idx[static_cast<size_t>(b)]].has_grammar) { any_grammar = true; break; }
  }
  int32_t raw_toks[kMaxBatchReqs * 16] = {};
  float raw_probs[kMaxBatchReqs * 16] = {};
  std::vector<int32_t> raw_topi;
  if (any_grammar && out_topi) raw_topi.resize(static_cast<size_t>(n_batch * M_per * kTopK));
  bool ran_ok = false;
  double exec_ms = 0.0;
  {
    D2DevGuard dev_guard;
    auto t0 = std::chrono::steady_clock::now();
    ran_ok = s->engine->draft_batch_standalone(n_batch, slots, anchors, start_pos, ctx_lens,
                                               B, raw_toks, raw_probs, guard_arr,
                                               raw_topi.empty() ? nullptr : raw_topi.data());
    if (ran_ok && !s->engine2) s->ingest_inflight = false;
    exec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  if (out_ms) *out_ms = exec_ms;
  if (!ran_ok) return false;

  double r2_ms = s->dmtp_r2_ms, r3_ms = s->dmtp_r3_ms, r4_ms = s->dmtp_r4_ms, r8_ms = s->dmtp_r8_ms, r12_ms = s->dmtp_r12_ms, r16_ms = s->dmtp_r16_ms;
  if (s->dmtp_ewma_on) {
    DmtpBucketCostParams cp;
    s->dmtp_ewma.fill_params(cp);
    r2_ms = cp.r2_ms; r3_ms = cp.r3_ms; r4_ms = cp.r4_ms; r8_ms = cp.r8_ms; r12_ms = cp.r12_ms; r16_ms = cp.r16_ms;
  }

  const double dms_per_req = exec_ms / static_cast<double>(n_batch);
  uint64_t batch_tok_sum = 0;
  for (int b = 0; b < n_batch; ++b) {
    const size_t idx = valid_idx[static_cast<size_t>(b)];
    const auto& r = reqs[idx];
    const int32_t* rtok = raw_toks + b * 16;
    const float* rprob = raw_probs + b * 16;
    const int raw_cap = std::min(M_per, std::max(r.max_draft, r.burst_max_draft));
    int cap = 0;
    while (cap < raw_cap && rtok[cap] >= 0) ++cap;
    int n_emit = 0;
    if (r.has_grammar) {
      // Grammar-guided caller inspects all cap positions with top-16 candidates + FSM forced-token completion.
      for (int k = 0; k < cap; ++k) {
        ++n_emit;
        if (r.eos_token >= 0 && rtok[k] == r.eos_token) break;
      }
    } else if (s->cutoff_mode == 2) {
      const double g = static_cast<double>(
          r.relaxed_now ? s->gamma_relax : (r.prose_now ? s->gamma : s->gamma_relax));
      auto target_ms_est = [s, n_batch, r2_ms, r3_ms, r4_ms, r8_ms, r12_ms, r16_ms](int rows) -> double {
        if (n_batch == 1 && s->dmtp_bucket_cost) {
          if (rows <= 2) return r2_ms + 0.04 * static_cast<double>(rows);
          if (rows <= 3) return r3_ms + 0.04 * static_cast<double>(rows - 2);
          if (rows <= 4) return r4_ms + 0.04 * static_cast<double>(rows - 3);
          if (rows <= 8) return r8_ms + 0.05 * static_cast<double>(rows - 4);
          if (s->b12_on && rows <= 12) return r12_ms + 0.05 * static_cast<double>(rows - 8);
          return r16_ms + 0.05 * static_cast<double>(rows - 8);
        }
        const double slope = (n_batch == 1)
            ? static_cast<double>(s->trow_ms)
            : ((!s->batch_slope_env_set && s->batch_ewma_n >= 4 && s->batch_rows_ewma >= 1.0)
                   ? std::clamp(0.35 * (s->batch_win_ms_ewma / s->batch_rows_ewma), 0.04, 0.45)
                   : static_cast<double>(s->dmtp_batch_slope_ms));
        const double base = (n_batch == 1)
            ? static_cast<double>(s->t0_ms)
            : ((s->dmtp_batch_base_ms > 0.0f)
                   ? static_cast<double>(s->dmtp_batch_base_ms)
                   : ((!s->batch_slope_env_set && s->batch_ewma_n >= 4)
                          ? std::clamp((s->batch_win_ms_ewma - slope * s->batch_rows_ewma) / static_cast<double>(n_batch),
                                       0.5, 25.0)
                          : ((10.0 + 0.4 * static_cast<double>(n_batch)) / static_cast<double>(n_batch))));
        return base + slope * static_cast<double>(rows);
      };
      double pq = 1.0;
      double e_tau = 1.0;
      double best_score = 1.0 / (target_ms_est(1) + dms_per_req + 0.15);
      int best_k = 0;
      for (int k = 1; k <= cap; ++k) {
        const float pk = std::clamp(rprob[k - 1], 1e-6f, 1.0f);
        if (k == 1 && pk < s->min_p0) break;
        pq *= static_cast<double>(pk);
        e_tau += std::pow(pq, g);
        const double score = e_tau / (target_ms_est(k + 1) + dms_per_req + 0.15);
        if (score > best_score) {
          best_score = score;
          best_k = k;
        }
        if (r.eos_token >= 0 && rtok[k - 1] == r.eos_token) break;
      }
      n_emit = best_k;
      if (n_batch == 1 && s->bucket_pad && n_emit > 0) {
        const int rows = n_emit + 1;
        const int bkt_rows = Session::padded_bucket_rows(rows, s->b3_on, s->b12_on);
        const int pad_lim = std::min(cap, bkt_rows - 1);
        while (n_emit < pad_lim) {
          if (r.eos_token >= 0 && n_emit > 0 && rtok[n_emit - 1] == r.eos_token) break;
          ++n_emit;
        }
      }
    } else {
      float pq = 1.0f;
      for (int k = 0; k < cap; ++k) {
        const float pk = std::clamp(rprob[k], 1e-6f, 1.0f);
        if (k == 0 && pk < s->min_p0) break;
        pq *= pk;
        if (s->cutoff_mode == 1 ? (pq < s->cutoff) : (pk < s->cutoff)) break;
        ++n_emit;
        if (r.eos_token >= 0 && rtok[k] == r.eos_token) break;
      }
    }
    auto& ot = out_tokens[idx];
    auto& oq = out_q[idx];
    ot.reserve(static_cast<size_t>(n_emit));
    oq.reserve(static_cast<size_t>(n_emit));
    for (int k = 0; k < n_emit; ++k) {
      ot.push_back(rtok[k]);
      oq.push_back(rprob[k]);
    }
    if (out_topi && !raw_topi.empty() && r.has_grammar) {
      const int32_t* src = raw_topi.data() + static_cast<size_t>(b * M_per * kTopK);
      (*out_topi)[idx].assign(src, src + static_cast<size_t>(M_per * kTopK));
    }
    out_handled[idx] = 1;
    batch_tok_sum += static_cast<uint64_t>(n_emit);
  }
  ++s->total_drafts;
  s->total_proposed_toks += batch_tok_sum;
  s->total_draft_ms += exec_ms;
  return true;
}

int try_handoff(Session* s, int req, int32_t root_token, int root_pos,
                const int32_t* mtp_toks, int mtp_len, double mtp_pq,
                int cap, int32_t eos_token, bool is_relaxed,
                std::vector<int32_t>& out_ext_tokens,
                std::vector<float>& out_ext_q,
                double* out_wait_ms) {
  if (out_wait_ms) *out_wait_ms = 0.0;
  out_ext_tokens.clear();
  out_ext_q.clear();
  if (!s || !s->engine || !s->slot_valid(req) || !mtp_toks || mtp_len <= 0) return -1;
  if (eos_token >= 0 && mtp_toks[mtp_len - 1] == eos_token) return -1;
  const int lim = std::min(15, cap);
  if (mtp_len >= lim) return -1;

  int32_t raw_toks[16] = {};
  float raw_probs[16] = {};
  int B = s->block_size;
  double wms = 0.0;

  if (s->worker_on) {
    // Zero-CUDA-API, lock-free atomic check against aux GPU 1 (spec hit!) or aux GPU 0 (exact)!
    if (s->expected_req != req || s->expected_root != root_token || s->expected_pos != root_pos) {
      return -1;
    }
    if (s->expected_from_spec) {
      const uint64_t lseq = s->expected_spec_l45_seq;
      if (lseq == 0) return -1;
      if (s->w2_dead.load(std::memory_order_acquire)) return -1;
      if (s->nonblock_handoff) {
        if (s->spec_done_seq.load(std::memory_order_acquire) < lseq) {
          const int eff_wait_us = (s->a1_wait_us > 0 && mtp_len >= 2)
                                      ? s->a1_wait_us
                                      : ((s->wait_at_d > 0 && mtp_len >= s->wait_at_d) ? s->max_wait_us : 0);
          if (eff_wait_us > 0) {
            auto t0 = std::chrono::steady_clock::now();
            const double lim_ms = static_cast<double>(eff_wait_us) * 1e-3;
            while (s->spec_done_seq.load(std::memory_order_acquire) < lseq) {
              if (s->w2_dead.load(std::memory_order_acquire)) return -1;
              if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() >= lim_ms) {
                ++s->total_handoff_notready;
                return 0;
              }
              cpu_pause();
            }
            wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
          } else {
            ++s->total_handoff_notready;
            return 0;
          }
        }
      } else {
        auto t0 = std::chrono::steady_clock::now();
        while (s->spec_done_seq.load(std::memory_order_acquire) < lseq) {
          if (s->w2_dead.load(std::memory_order_acquire)) return -1;
          cpu_pause();
        }
        wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      }
      if (s->w2_dead.load(std::memory_order_acquire)) return -1;
      const auto& res = s->spec_results_multi[lseq & 1ULL][std::clamp(s->expected_spec_idx, 0, 3)];
      if (!res.valid || res.req != req || res.root != root_token || res.pos != root_pos ||
          res.guard_on != s->req_guard(req)) return -1;
      B = res.B;
      const int M_copy = std::min(B - 1, lim);
      for (int m = 0; m < M_copy; ++m) {
        raw_toks[m] = res.toks[m];
        raw_probs[m] = res.probs[m];
      }
      if (s->last_counted_seq != s->expected_seq) {
        s->last_counted_seq = s->expected_seq;
        ++s->total_a1_spec_used; ++s->req_used;
        if (s->expected_commit_ns > 0) {
          s->total_a1_after_commit_ms += static_cast<double>(res.finish_ns - s->expected_commit_ns) * 1e-6;
        }
        ++s->total_handoff_checks;
      }
      if (out_wait_ms) *out_wait_ms = wms;
      s->total_handoff_wait_ms += wms;
    } else {
      const uint64_t exp = s->expected_seq;
      if (exp == 0) return -1;
      if (s->nonblock_handoff) {
        if (s->done_seq.load(std::memory_order_acquire) < exp) {
          const int eff_wait_us = (s->w0_wait_us > 0 && mtp_len >= s->w0_wait_d)
                                      ? s->w0_wait_us
                                      : ((s->wait_at_d > 0 && mtp_len >= s->wait_at_d) ? s->max_wait_us : 0);
          if (eff_wait_us > 0) {
            auto t0 = std::chrono::steady_clock::now();
            const double lim_ms = static_cast<double>(eff_wait_us) * 1e-3;
            while (s->done_seq.load(std::memory_order_acquire) < exp) {
              if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() >= lim_ms) {
                ++s->total_handoff_notready;
                return 0;
              }
              cpu_pause();
            }
            wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
          } else {
            ++s->total_handoff_notready;
            return 0; // ~1 ns return -> retry on next MTP pass!
          }
        }
      } else {
        auto t0 = std::chrono::steady_clock::now();
        while (s->done_seq.load(std::memory_order_acquire) < exp) {
          cpu_pause();
        }
        wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      }
      const auto& res = s->results[exp & Session::kRingMask];
      if (!res.valid || res.req != req || res.root != root_token || res.pos != root_pos ||
          res.guard_on != s->req_guard(req)) return -1;
      B = res.B;
      const int M_copy = std::min(B - 1, lim);
      for (int m = 0; m < M_copy; ++m) {
        raw_toks[m] = res.toks[m];
        raw_probs[m] = res.probs[m];
      }
      if (s->last_counted_seq != exp) {
        s->last_counted_seq = exp;
        ++s->total_worker_jobs;
        s->total_worker_ms += res.worker_ms;
        ++s->total_handoff_checks;
      }
      if (out_wait_ms) *out_wait_ms = wms;
      s->total_handoff_wait_ms += wms;
    }
  } else {
    std::lock_guard<std::mutex> lk(s->mu);
    if (s->active_live_req != req) return -1;
    if (!(s->draft_inflight && s->pending_req == req && s->pending_root == root_token &&
          s->pending_pos == root_pos && s->pending_guard_on == s->req_guard(req))) {
      return -1;
    }
    D2DevGuard dev_guard;
    auto t0 = std::chrono::steady_clock::now();
    if (cudaSetDevice(s->draft_device) != cudaSuccess) {
      (void)cudaGetLastError();
      s->draft_inflight = false;
      return -1;
    }
    if (s->nonblock_handoff && s->draft_done_ev) {
      cudaError_t qerr = cudaEventQuery(s->draft_done_ev);
      if (qerr == cudaErrorNotReady) {
        ++s->total_handoff_notready;
        return 0;
      }
      if (qerr != cudaSuccess) {
        (void)cudaGetLastError();
        s->draft_inflight = false;
        return -1;
      }
    } else {
      const cudaError_t serr = s->draft_done_ev ? cudaEventSynchronize(s->draft_done_ev)
                                                : cudaStreamSynchronize(s->engine->st);
      if (serr != cudaSuccess) {
        (void)cudaGetLastError();
        s->draft_inflight = false;
        return -1;
      }
    }
    s->draft_inflight = false;
    ++s->total_handoff_checks;
    B = s->pending_B;
    const int M_copy = std::min(B - 1, lim);
    for (int m = 0; m < M_copy; ++m) {
      raw_toks[m] = s->engine->h_out_toks[m];
      raw_probs[m] = s->engine->h_out_probs[m];
    }
    wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (out_wait_ms) *out_wait_ms = wms;
    s->total_handoff_wait_ms += wms;
  }

  const int M_raw = std::min(B - 1, lim);
  int M = 0;
  while (M < M_raw && raw_toks[M] >= 0) ++M;
  if (M <= mtp_len) return 1;

  // Check prefix agreement between target-native MTP and DFlash2!
  bool agreed = true;
  if (s->agree_mode == 1 && mtp_len >= 2) {
    agreed = (raw_toks[mtp_len - 2] == mtp_toks[mtp_len - 2] &&
              raw_toks[mtp_len - 1] == mtp_toks[mtp_len - 1]);
  } else {
    for (int j = 0; j < mtp_len; ++j) {
      if (raw_toks[j] != mtp_toks[j]) { agreed = false; break; }
    }
  }
  if (!agreed) return 1;

  // Adaptive Early-Takeover Defer Gate (VX_DFLASH2_EARLY_GATE=1):
  // When A1 or fast 01 finishes at mtp_len == 2..3 while MTP itself is still confident (mtp_pq >= 0.45),
  // only take over immediately if DFlash2 is rock-solid certain on the next 2 tokens;
  // otherwise defer 1 MTP pass (0.35 ms) to verify agreement and avoid losing 3-4 accepted tokens (-14 ms)!
  if (s->early_gate_on && mtp_len < s->early_gate_max_d && mtp_pq >= 0.45) {
    const float p_next = raw_probs[mtp_len];
    const float p_next2 = (mtp_len + 1 < M) ? (p_next * raw_probs[mtp_len + 1]) : p_next;
    const float req_p1 = (mtp_len <= 2) ? s->early_gate_p1_d2 : s->early_gate_p1_d3;
    const float req_p2 = (mtp_len <= 2) ? s->early_gate_p2_d2 : s->early_gate_p2_d3;
    if (p_next < req_p1 || p_next2 < req_p2) {
      ++s->total_handoff_deferred;
      return 0;
    }
  }
  ++s->total_handoff_agreed;

  // Agreed! Conditioned on exact target-native MTP prefix match, choose optimal k* in [mtp_len .. M]
  auto target_ms_est = [s](int rows) -> double {
    if (s->legacy_cost) {
      if (rows <= 4) return 8.20 + 0.90 * rows;
      if (rows <= 8) return 12.20 + 0.52 * rows;
      return 16.50 + 0.42 * rows;
    }
    return static_cast<double>(s->t0_ms) + static_cast<double>(s->trow_ms) * static_cast<double>(rows);
  };
  const double dms_spent = s->legacy_cost ? (0.35 * mtp_len + wms + 0.30) : (0.385 * mtp_len + wms);
  const double g_eff = static_cast<double>(is_relaxed ? s->gamma_hyb_relax : s->gamma_hyb);
  const double base_pq = std::clamp(mtp_pq, 0.25, 0.99);
  double e_tau = 1.0 + static_cast<double>(mtp_len) * std::pow(base_pq, 0.35);
  double best_score = e_tau / (target_ms_est(mtp_len + 1) + dms_spent);
  int best_k = mtp_len;
  const float ap_eff = is_relaxed ? s->agree_pow_relax : s->agree_pow;
  double pq = (ap_eff == 1.0f) ? base_pq : std::pow(base_pq, static_cast<double>(ap_eff));
  for (int k = mtp_len + 1; k <= M; ++k) {
    pq *= static_cast<double>(std::max(1e-6f, raw_probs[k - 1]));
    e_tau += std::pow(pq, g_eff);
    const double score = e_tau / (target_ms_est(k + 1) + dms_spent);
    if (score > best_score) {
      best_score = score;
      best_k = k;
    }
    if (eos_token >= 0 && raw_toks[k - 1] == eos_token) break;
  }

  const int eff_min_ext = (mtp_len >= 7) ? std::min(1, s->min_ext) : s->min_ext;
  if (best_k - mtp_len < eff_min_ext) return 1;

  for (int m = mtp_len; m < best_k; ++m) {
    out_ext_tokens.push_back(raw_toks[m]);
    out_ext_q.push_back(raw_probs[m]);
    if (eos_token >= 0 && raw_toks[m] == eos_token) break;
  }
  s->pending_ho_valid = true;
  s->pending_ho_req = req;
  s->pending_ho_pos = root_pos;
  s->pending_ho_d = mtp_len;
  s->pending_ho_ext = static_cast<int>(out_ext_tokens.size());
  ++s->total_handoff_hits;
  s->total_handoff_ext_toks += static_cast<uint64_t>(out_ext_tokens.size());
  s->total_handoff_d_sum += static_cast<uint64_t>(mtp_len);
  return 2;
}

bool propose_chain(Session* s, const DraftReq& req,
                   std::vector<int32_t>& out_tokens,
                   std::vector<float>& out_q,
                   double* out_ms,
                   std::vector<DmtpFreeSlotBranch>* out_branches,
                   int max_verify_rows,
                   int max_save_branches) {
  if (out_ms) *out_ms = 0.0;
  if (out_branches) out_branches->clear();
  if (!s || !s->engine || !s->slot_valid(req.req)) return false;
  std::lock_guard<std::mutex> lk(s->mu);
  if (s->staged_commit.valid) {
    s->flush_staged_commit_unlocked();
    s->wait_worker_idle();
  }
  if (s->engine->kv_slots <= 1 && s->active_live_req != req.req) return false;
  if (s->engine->kv_slots > 1 && req.req != 0) return false;
  if (req.root_pos < 0 || req.root_pos + 1 >= s->max_ctx) return false;
  const int cap = std::min(15, std::max(req.max_draft, req.burst_max_draft));
  if (cap <= 0) return false;

  D2DevGuard dev_guard;
  auto t0 = std::chrono::steady_clock::now();
  const int B = std::min(s->block_size, cap + 1);
  int M = B - 1;
  if (s->trace_on) {
    std::fprintf(stderr, "d2trace: propose_chain req=%d root=%d pos=%d cap=%d B=%d\n",
                 req.req, req.root_token, req.root_pos, cap, B);
    std::fflush(stderr);
  }
  int32_t raw_toks[16] = {};
  float raw_probs[16] = {};
  int32_t raw_alt_toks[16] = {};
  float raw_alt_probs[16] = {};
  for (int m = 0; m < 16; ++m) raw_alt_toks[m] = -1;
  const int cur_guard = s->req_guard(req.req);
  if (s->worker_on && s->expected_from_spec && s->expected_spec_l45_seq > 0 &&
      !s->w2_dead.load(std::memory_order_acquire) &&
      s->expected_req == req.req && s->expected_root == req.root_token &&
      s->expected_pos == req.root_pos && s->expected_B >= B) {
    const uint64_t lseq = s->expected_spec_l45_seq;
    while (s->spec_done_seq.load(std::memory_order_acquire) < lseq) {
      if (s->w2_dead.load(std::memory_order_acquire)) break;
      cpu_pause();
    }
    const auto& res = s->spec_results_multi[lseq & 1ULL][std::clamp(s->expected_spec_idx, 0, 3)];
    if (!s->w2_dead.load(std::memory_order_acquire) && res.valid &&
        res.req == req.req && res.pos == req.root_pos && res.root == req.root_token &&
        res.guard_on == cur_guard) {
      for (int m = 0; m < M; ++m) {
        raw_toks[m] = res.toks[m];
        raw_probs[m] = res.probs[m];
        raw_alt_toks[m] = res.toks2[m];
        raw_alt_probs[m] = res.probs2[m];
      }
      ++s->total_a1_spec_used; ++s->req_used;
    } else {
      s->wait_worker_idle();
      if (s->engine->kv_slots > 1) s->engine->ctx_len = s->engine->slot_ctx_len[0];
      if (s->engine->ctx_len != req.root_pos || req.root_pos + 1 >= s->max_ctx) return false;
      s->engine->draft_block(req.root_token, req.root_pos, B, raw_toks, raw_probs, /*use_selector=*/true, cur_guard,
                             raw_alt_toks, raw_alt_probs);
    }
  } else if (s->worker_on && s->expected_seq > 0 && s->expected_req == req.req &&
      s->expected_root == req.root_token && s->expected_pos == req.root_pos && s->expected_B >= B) {
    const uint64_t exp = s->expected_seq;
    while (s->done_seq.load(std::memory_order_acquire) < exp) {
      cpu_pause();
    }
    const auto& res = s->results[exp & Session::kRingMask];
    if (res.valid && res.guard_on == cur_guard) {
      for (int m = 0; m < M; ++m) {
        raw_toks[m] = res.toks[m];
        raw_probs[m] = res.probs[m];
        raw_alt_toks[m] = res.toks2[m];
        raw_alt_probs[m] = res.probs2[m];
      }
      ++s->total_worker_jobs;
      s->total_worker_ms += res.worker_ms;
    } else {
      s->wait_worker_idle();
      if (s->engine->kv_slots > 1) s->engine->ctx_len = s->engine->slot_ctx_len[0];
      if (s->engine->ctx_len != req.root_pos || req.root_pos + 1 >= s->max_ctx) return false;
      s->engine->draft_block(req.root_token, req.root_pos, B, raw_toks, raw_probs, /*use_selector=*/true, cur_guard,
                             raw_alt_toks, raw_alt_probs);
    }
  } else if (s->draft_inflight && s->pending_req == req.req && s->pending_root == req.root_token &&
      s->pending_pos == req.root_pos && s->pending_B >= B && s->pending_guard_on == cur_guard) {
    if (s->worker_on) s->wait_worker_idle();
    if (cudaSetDevice(s->draft_device) != cudaSuccess ||
        (s->draft_done_ev ? cudaEventSynchronize(s->draft_done_ev) : cudaStreamSynchronize(s->engine->st)) != cudaSuccess) {
      (void)cudaGetLastError();
      s->draft_inflight = false;
      return false;
    }
    s->draft_inflight = false;
    s->engine->pos_ring_used = 0;
    for (int m = 0; m < M; ++m) {
      raw_toks[m] = s->engine->h_out_toks[m];
      raw_probs[m] = s->engine->h_out_probs[m];
      raw_alt_toks[m] = s->engine->h_out_toks[16 + m];
      raw_alt_probs[m] = s->engine->h_out_probs[16 + m];
    }
  } else {
    s->wait_worker_idle();
    if (s->draft_inflight) {
      const bool sync_ok = (cudaSetDevice(s->draft_device) == cudaSuccess) &&
                           ((s->draft_done_ev ? cudaEventSynchronize(s->draft_done_ev) : cudaStreamSynchronize(s->engine->st)) == cudaSuccess);
      s->draft_inflight = false;
      if (!sync_ok) {
        (void)cudaGetLastError();
        return false;
      }
    }
    if (s->engine->kv_slots > 1) s->engine->ctx_len = s->engine->slot_ctx_len[0];
    if (s->engine->ctx_len != req.root_pos || req.root_pos + 1 >= s->max_ctx) return false;
    s->engine->draft_block(req.root_token, req.root_pos, B, raw_toks, raw_probs, /*use_selector=*/true, cur_guard,
                           raw_alt_toks, raw_alt_probs);
  }
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (s->trace_on) {
    std::fprintf(stderr, "d2trace: draft_block done ms=%.2f t0=%d p0=%.3f\n", ms, raw_toks[0], raw_probs[0]);
    std::fflush(stderr);
  }
  if (s->round_stats) {
    ++s->draft_wait_count;
    s->draft_wait_total += ms;
  }

  int valid_M = 0;
  while (valid_M < M && raw_toks[valid_M] >= 0) ++valid_M;
  const bool depleted = (valid_M < M);
  M = valid_M;
  if (M <= 0) {
    out_tokens.clear();
    out_q.clear();
    return false;
  }
  uint32_t pld_mask = 0;
  if (!depleted && s->use_suffix && req.allow_suffix && req.hist && req.hist_len >= 10) {
    (void)stabilize_pld_tail(req.hist, req.hist_len, req.root_token, req.eos_token,
                             M, raw_toks, raw_probs, raw_alt_toks, raw_alt_probs, pld_mask);
  }


  int n_conf = M;
  bool offload_mode_now = false;
  if (s->cutoff_mode == 2) {
    DmtpBucketCostParams cp;
    cp.b12_on = s->b12_on;
    if (s->dmtp_ewma_on) {
      s->dmtp_ewma.fill_params(cp);
    } else {
      cp.r2_ms = s->dmtp_r2_ms; cp.r3_ms = s->dmtp_r3_ms; cp.r4_ms = s->dmtp_r4_ms;
      cp.r8_ms = s->dmtp_r8_ms; cp.r12_ms = s->dmtp_r12_ms; cp.r16_ms = s->dmtp_r16_ms;
    }
    offload_mode_now = cp.offload_mode;
    auto target_ms_est = [s, &cp](int rows) -> double {
      if (s->dmtp_bucket_cost) {
        if (cp.offload_mode) return eval_bucket_cost_ms(cp, rows);
        if (rows <= 2) return static_cast<double>(cp.r2_ms) + 0.04 * static_cast<double>(rows);
        if (rows <= 3) return static_cast<double>(cp.r3_ms) + 0.04 * static_cast<double>(rows - 2);
        if (rows <= 4) return static_cast<double>(cp.r4_ms) + 0.04 * static_cast<double>(rows - 3);
        if (rows <= 8) return static_cast<double>(cp.r8_ms) + 0.05 * static_cast<double>(rows - 4);
        if (s->b12_on && rows <= 12) return static_cast<double>(cp.r12_ms) + 0.05 * static_cast<double>(rows - 8);
        return static_cast<double>(cp.r16_ms) + 0.05 * static_cast<double>(rows - 8);
      }
      if (s->legacy_cost) {
        if (rows <= 4) return 8.20 + 0.90 * rows;
        if (rows <= 8) return 12.20 + 0.52 * rows;
        return 16.50 + 0.42 * rows;
      }
      return static_cast<double>(s->t0_ms) + static_cast<double>(s->trow_ms) * static_cast<double>(rows);
    };
    static const double env_dms_est = [] {
      const char* e = std::getenv("VX_DFLASH2_DMS_EST");
      return (e && *e) ? std::atof(e) : -1.0;
    }();
    const double raw_dms = (s->total_drafts >= 4)
        ? (s->total_draft_ms / static_cast<double>(s->total_drafts))
        : ms;
    const double dms_cap = offload_mode_now ? 12.0 : 1.25;
    const double dms_est = (env_dms_est >= 0.0) ? env_dms_est : std::min(dms_cap, raw_dms);
    // Lossless (!relaxed_now): preserve proven prose_now ? gamma(1.65) : gamma_relax(1.20) calibration.
    // Relaxed (relaxed_now): prose windows (R=0.10) have higher acceptance, so avoid strict gamma=1.65 truncation
    // and use gamma_relax (1.20 on offload, 0.85 * gamma_relax = 1.02 on all-VRAM).
    const double g_eff = static_cast<double>(
        req.relaxed_now
            ? (req.prose_now ? (offload_mode_now ? s->gamma_relax : 0.85f * s->gamma_relax) : s->gamma_relax)
            : (req.prose_now ? s->gamma : s->gamma_relax));
    double best_score = 1.0 / (target_ms_est(1) + dms_est + 0.30);
    int best_k = 0;
    double e_tau = 1.0;
    double pq = 1.0;
    const int lim = std::min(M, cap);
    for (int k = 1; k <= lim; ++k) {
      pq *= static_cast<double>(std::max(1e-6f, raw_probs[k - 1]));
      e_tau += std::pow(pq, g_eff);
      const double score = e_tau / (target_ms_est(k + 1) + dms_est + 0.30);
      if (score > best_score) {
        best_score = score;
        best_k = k;
      }
      if (req.eos_token >= 0 && raw_toks[k - 1] == req.eos_token) break;
    }
    n_conf = best_k;
  } else if (s->cutoff_mode == 1) {
    n_conf = 0;
    float pq = 1.0f;
    for (int m = 0; m < M; ++m) {
      const float pm = raw_probs[m];
      pq *= pm;
      if (m == 0) {
        if (s->min_p0 > 0.0f && pm < s->min_p0) break;
      } else {
        if (s->cutoff > 0.0f && pq < s->cutoff) break;
      }
      ++n_conf;
      if (req.eos_token >= 0 && raw_toks[m] == req.eos_token) break;
    }
    if (s->min_p0 <= 0.0f && n_conf < 1) n_conf = 1;
  } else if (s->cutoff > 0.0f) {
    n_conf = 0;
    for (int m = 0; m < M; ++m) {
      if (m >= 1 && raw_probs[m] < s->cutoff) break;
      ++n_conf;
      if (req.eos_token >= 0 && raw_toks[m] == req.eos_token) break;
    }
    if (n_conf < 1) n_conf = 1;
  }

  int take = std::min({n_conf, M, cap});
  int bkt_rows = take + 1;
  if (s->bucket_pad && n_conf > 0) {
    bkt_rows = Session::padded_bucket_rows(n_conf + 1, s->b3_on, s->b12_on);
    if (max_verify_rows > 0) bkt_rows = std::min(bkt_rows, max_verify_rows);
  }

  std::vector<DmtpFreeSlotBranch> chosen_br;
  const bool allow_d2_tree = (s->d2_tree_mode > 0) && (!offload_mode_now || s->d2_tree_explicit);
  if (allow_d2_tree && (!req.relaxed_now || s->d2_tree_mode == 1) &&
      out_branches && max_save_branches > 0 && take > 0 && !req.has_grammar) {
    const int free_slots = std::min(std::max(0, bkt_rows - (1 + take)), max_save_branches);
    if (free_slots > 0) {
      const float g_br = req.relaxed_now
                             ? (req.prose_now ? (offload_mode_now ? s->gamma_relax : 0.85f * s->gamma_relax) : s->gamma_relax)
                             : (req.prose_now ? s->gamma : s->gamma_relax);
      std::vector<DmtpFreeSlotBranch> cands;
      cands.reserve(static_cast<size_t>(take));
      double reach_p = 1.0;
      for (int k = 0; k < take; ++k) {
        const int32_t alt_t = raw_alt_toks[k];
        const float alt_p = raw_alt_probs[k];
        if (alt_t >= 0 && alt_t != raw_toks[k] && alt_p > 0.0f && std::isfinite(alt_p)) {
          const double pq = reach_p * static_cast<double>(std::clamp(alt_p, 1e-6f, 1.0f));
          const double ev = std::pow(pq, static_cast<double>(std::clamp(g_br, 0.25f, 4.0f)));
          if (ev >= static_cast<double>(s->d2_tree_min_ev)) {
            DmtpFreeSlotBranch br;
            br.chain_ext_idx = k;
            br.token = alt_t;
            br.path_q = static_cast<float>(pq);
            br.ev = static_cast<float>(ev);
            cands.push_back(br);
          }
        }
        if (req.eos_token >= 0 && raw_toks[k] == req.eos_token) break;
        reach_p *= static_cast<double>(std::clamp(raw_probs[k], 1e-6f, 1.0f));
      }
      if (!cands.empty()) {
        std::stable_sort(cands.begin(), cands.end(), [](const DmtpFreeSlotBranch& a, const DmtpFreeSlotBranch& b) {
          return a.ev > b.ev;
        });
        const int nb_take = std::min(free_slots, static_cast<int>(cands.size()));
        chosen_br.assign(cands.begin(), cands.begin() + nb_take);
        std::sort(chosen_br.begin(), chosen_br.end(), [](const DmtpFreeSlotBranch& a, const DmtpFreeSlotBranch& b) {
          return a.chain_ext_idx < b.chain_ext_idx;
        });
      }
    }
  }

  if (s->bucket_pad && n_conf > 0) {
    const int rem_bcap = std::max(take, (bkt_rows - 1) - static_cast<int>(chosen_br.size()));
    take = std::min({rem_bcap, M, cap});
  }

  out_tokens.clear();
  out_q.clear();
  out_tokens.reserve(static_cast<size_t>(cap));
  out_q.reserve(static_cast<size_t>(cap));
  for (int m = 0; m < take; ++m) {
    out_tokens.push_back(raw_toks[m]);
    out_q.push_back(raw_probs[m]);
    if (req.eos_token >= 0 && raw_toks[m] == req.eos_token) break;
  }

  const int max_sfx_cap = std::max(0, cap - static_cast<int>(chosen_br.size()));
  if (!depleted && s->use_suffix && req.allow_suffix && static_cast<int>(out_tokens.size()) < max_sfx_cap && n_conf >= 3) {
    apply_suffix_extend(req.hist, req.hist_len, req.root_token, req.eos_token, max_sfx_cap, out_tokens, out_q, bkt_rows);
  }
  if (s->engine->kv_slots <= 1 && M > 0) {
    int32_t fa_nxt = -1;
    int32_t fa2_nxt = -1;
    if (static_cast<int>(out_tokens.size()) >= 15 && req.hist && req.hist_len >= 6) {
      const int L = req.hist_len + 1 + 15;
      int32_t fseq_stk[4160];
      std::vector<int32_t> fseq_heap;
      int32_t* fseq = fseq_stk;
      if (L > 4160) {
        fseq_heap.resize(static_cast<size_t>(L));
        fseq = fseq_heap.data();
      }
      std::memcpy(fseq, req.hist, static_cast<size_t>(req.hist_len) * sizeof(int32_t));
      fseq[req.hist_len] = req.root_token;
      std::memcpy(fseq + req.hist_len + 1, out_tokens.data(), 15 * sizeof(int32_t));
      const int orig_lim = req.hist_len + 1;
      for (int k = std::min(12, L - 1); k >= 3 && (fa_nxt < 0 || fa2_nxt < 0); --k) {
        const int32_t first_tok = fseq[L - k];
        const int32_t last_tok = fseq[L - 1];
        for (int j = L - k - 1; j >= 0; --j) {
          if (j + k < orig_lim && fseq[j + k - 1] == last_tok && fseq[j] == first_tok &&
              std::memcmp(fseq + j, fseq + (L - k), static_cast<size_t>(k) * sizeof(int32_t)) == 0) {
            if (fa2_nxt < 0) fa2_nxt = fseq[j + k];
            if (k >= 4 && fa_nxt < 0) fa_nxt = fseq[j + k];
            break;
          }
        }
      }
    }
    const uint64_t next_pseq = s->latest_prop_seq.load(std::memory_order_relaxed) + 1ULL;
    auto& snap = s->prop_ring[next_pseq & 3ULL];
    snap.valid = true;
    snap.req = req.req;
    snap.pos = req.root_pos;
    snap.root = req.root_token;
    snap.M = std::clamp(M, 0, 15);
    snap.pld_mask = pld_mask;
    snap.pld_fa_tok = fa_nxt;
    snap.pld_fa2_tok = fa2_nxt;
    std::copy_n(raw_probs, snap.M, snap.prob);
    std::copy_n(raw_alt_probs, snap.M, snap.alt_prob);
    std::memcpy(snap.toks, raw_toks, static_cast<size_t>(snap.M) * sizeof(int32_t));
    std::memcpy(snap.toks2, raw_alt_toks, static_cast<size_t>(snap.M) * sizeof(int32_t));
    s->latest_prop_seq.store(next_pseq, std::memory_order_release);
  }
  if (out_branches && !chosen_br.empty()) {
    *out_branches = std::move(chosen_br);
    s->total_dmtp_tree_branches += static_cast<uint64_t>(out_branches->size());
  }

  if (out_ms) *out_ms = ms;
  ++s->total_drafts;
  s->total_proposed_toks += static_cast<uint64_t>(out_tokens.size());
  s->total_draft_ms += ms;
  return true;
}

void reset_stats(Session* s) {
  if (!s) return;
  std::lock_guard<std::mutex> lk(s->mu);
  s->total_commits = 0;
  s->total_tap_rows = 0;
  s->total_drafts = 0;
  s->total_proposed_toks = 0;
  s->total_handoff_checks = 0;
  s->total_handoff_agreed = 0;
  s->total_handoff_notready = 0;
  s->total_handoff_hits = 0;
  s->total_handoff_ext_toks = 0;
  s->total_handoff_d_sum = 0;
  s->total_worker_jobs = 0;
  s->total_l45_hits = 0;
  s->total_l45_lead_cnt = 0;
  s->total_early_mismatches = 0;
  s->total_a1_spec_armed.store(0, std::memory_order_relaxed);
  s->total_a1_c1_armed.store(0, std::memory_order_relaxed);
  s->total_a1_c2_armed.store(0, std::memory_order_relaxed);
  s->total_a1_c2b_armed.store(0, std::memory_order_relaxed);
  s->total_a1_spec_hits = 0;
  s->total_a1_c1_hits = 0;
  s->total_a1_c2_hits = 0;
  s->total_a1_c2b_hits = 0;
  s->total_a1_miss_same_pos = 0;
  s->total_a1_top2_oracle = 0;
  s->total_a1_miss_short_pos = 0;
  s->total_a1_miss_long_pos = 0;
  s->total_a1_c2_fullacc = 0;
  s->total_a1_spec_used = 0;
  s->total_handoff_deferred = 0;
  s->pending_ho_valid = false;
  for (int b = 0; b < 4; ++b) {
    s->ho_d_cnt[b] = 0;
    s->ho_d_prop[b] = 0;
    s->ho_d_acc[b] = 0;
    s->ho_d_mtp_fail[b] = 0;
    s->ho_d_full[b] = 0;
  }
  s->total_draft_ms = 0.0;
  s->total_ingest_ms = 0.0;
  s->total_handoff_wait_ms = 0.0;
  s->total_worker_ms = 0.0;
  s->total_l45_lead_ms = 0.0;
  s->total_a1_after_commit_ms = 0.0;
  s->total_dmtp_drafts = 0;
  s->total_dmtp_ext_toks = 0;
  s->total_dmtp_skipped_low_t1 = 0;
  s->total_dmtp_early_hits = 0;
  s->total_dmtp_ms = 0.0;
  s->total_dmtp_wait_ms = 0.0;
  s->total_dmtp_batch_calls = 0;
  s->total_dmtp_batch_reqs = 0;
  s->total_dmtp_batch_ext_toks = 0;
  s->total_dmtp_batch_ms = 0.0;
  s->total_dmtp_tree_branches = 0;
  s->total_l45_gather_hits = 0;
}

std::string stats_report(Session* s) {
  if (!s) return {};
  std::lock_guard<std::mutex> lk(s->mu);
  if (s->total_commits == 0 && s->total_drafts == 0 && s->total_handoff_checks == 0 &&
      s->total_dmtp_drafts == 0 && s->total_dmtp_skipped_low_t1 == 0 &&
      s->total_dmtp_batch_calls == 0) return {};
  std::ostringstream os;
  os << "dflash2: commits=" << s->total_commits << " tap_rows=" << s->total_tap_rows
     << " dumped=" << s->total_dumped_reqs;
  if (s->total_commits > 0 && s->total_ingest_ms > 0.0) {
    os << " avg_main_commit_ms=" << (s->total_ingest_ms / static_cast<double>(s->total_commits));
  }
  if (s->total_l45_hits > 0 || s->verify_early) {
    os << " l45_hits=" << s->total_l45_hits;
    if (s->total_l45_gather_hits > 0) os << "(g=" << s->total_l45_gather_hits << ")";
    os << " avg_l45_lead_ms=" << (s->total_l45_lead_cnt > 0 ? s->total_l45_lead_ms / static_cast<double>(s->total_l45_lead_cnt) : 0.0);
    if (s->verify_early) os << " early_mismatch=" << s->total_early_mismatches;
  }
  const uint64_t a1_armed = s->total_a1_spec_armed.load(std::memory_order_relaxed);
  if (a1_armed > 0 || s->engine2) {
    os << " a1_spec=" << s->total_a1_spec_hits << "/" << a1_armed
       << "(c1=" << s->total_a1_c1_hits << "/" << s->total_a1_c1_armed.load(std::memory_order_relaxed)
       << ",c2=" << s->total_a1_c2_hits << "/" << s->total_a1_c2_armed.load(std::memory_order_relaxed)
       << ",c2b=" << s->total_a1_c2b_hits << "/" << s->total_a1_c2b_armed.load(std::memory_order_relaxed)
       << ",miss_sp=" << s->total_a1_miss_same_pos
       << "(top2=" << s->total_a1_top2_oracle << ")"
       << ",sh=" << s->total_a1_miss_short_pos
       << ",lg=" << s->total_a1_miss_long_pos
       << "(fa=" << s->total_a1_c2_fullacc << "))"
       << " a1_used=" << s->total_a1_spec_used
       << " a1_after_commit_ms=" << (s->total_a1_spec_used > 0 ? s->total_a1_after_commit_ms / static_cast<double>(s->total_a1_spec_used) : 0.0)
       << " w2cpu=" << s->worker2_pinned_cpu;
  }
  if (s->total_worker_jobs > 0) {
    os << " avg_worker_ms=" << (s->total_worker_ms / static_cast<double>(s->total_worker_jobs))
       << " wcpu=" << s->worker_pinned_cpu;
  }
  if (s->total_drafts > 0) {
    os << " drafts=" << s->total_drafts
       << " avg_prop=" << (static_cast<double>(s->total_proposed_toks) / static_cast<double>(s->total_drafts))
       << " avg_draft_ms=" << (s->total_draft_ms / static_cast<double>(s->total_drafts));
  }
  if (s->total_dmtp_drafts > 0 || s->total_dmtp_skipped_low_t1 > 0 || s->total_dmtp_batch_calls > 0) {
    os << " dmtp_drafts=" << s->total_dmtp_drafts
       << " dmtp_skip_t1=" << s->total_dmtp_skipped_low_t1
       << " dmtp_early=" << s->total_dmtp_early_hits
       << " dmtp_p2p=" << (s->dmtp_p2p_ok ? 1 : 0)
       << " d2d=" << (s->d2d_same_dev ? 1 : 0);
    if (s->total_dmtp_tree_branches > 0) os << " dmtp_tree_br=" << s->total_dmtp_tree_branches;
    if (s->total_dmtp_drafts > 0) {
      os << " dmtp_avg_ext=" << (static_cast<double>(s->total_dmtp_ext_toks) / static_cast<double>(s->total_dmtp_drafts))
         << " dmtp_avg_ms=" << (s->total_dmtp_ms / static_cast<double>(s->total_dmtp_drafts))
         << " dmtp_wait_ms=" << (s->total_dmtp_wait_ms / static_cast<double>(s->total_dmtp_drafts));
    }
    if (s->dmtp_ewma_on) {
      DmtpBucketCostParams ep;
      s->dmtp_ewma.fill_params(ep);
      os << " ewma_r=[" << ep.r2_ms << "/" << ep.r3_ms << "/" << ep.r4_ms << "/" << ep.r8_ms << "/" << ep.r12_ms << "/" << ep.r16_ms << "]";
    }
    if (s->total_dmtp_batch_calls > 0) {
      os << " dmtp_batch_calls=" << s->total_dmtp_batch_calls
         << " dmtp_batch_reqs=" << s->total_dmtp_batch_reqs
         << " dmtp_batch_avg_ext=" << (s->total_dmtp_batch_reqs > 0 ? static_cast<double>(s->total_dmtp_batch_ext_toks) / static_cast<double>(s->total_dmtp_batch_reqs) : 0.0)
         << " dmtp_batch_avg_ms=" << (s->total_dmtp_batch_ms / static_cast<double>(s->total_dmtp_batch_calls));
    }
  }
  if (s->total_handoff_checks > 0 || s->total_handoff_notready > 0) {
    os << " handoff=" << s->total_handoff_hits << "/" << s->total_handoff_agreed << "/" << s->total_handoff_checks
       << " defer=" << s->total_handoff_deferred
       << " poll_nr=" << s->total_handoff_notready
       << " avg_d=" << (s->total_handoff_hits > 0 ? static_cast<double>(s->total_handoff_d_sum) / static_cast<double>(s->total_handoff_hits) : 0.0)
       << " avg_ext=" << (s->total_handoff_hits > 0 ? static_cast<double>(s->total_handoff_ext_toks) / static_cast<double>(s->total_handoff_hits) : 0.0)
       << " avg_wait_ms=" << (s->total_handoff_checks > 0 ? s->total_handoff_wait_ms / static_cast<double>(s->total_handoff_checks) : 0.0);
    const uint64_t ho_tot = s->ho_d_cnt[0] + s->ho_d_cnt[1] + s->ho_d_cnt[2] + s->ho_d_cnt[3];
    if (ho_tot > 0) {
      static const char* kLbl[4] = {"d2", "d3", "d4", "d5+"};
      os << " ho_audit=[";
      for (int b = 0; b < 4; ++b) {
        if (b > 0) os << " ";
        os << kLbl[b] << ":" << s->ho_d_cnt[b] << "("
           << s->ho_d_acc[b] << "/" << s->ho_d_prop[b]
           << ",mf=" << s->ho_d_mtp_fail[b]
           << ",fa=" << s->ho_d_full[b] << ")";
      }
      os << "]";
    }
  }
  return os.str();
}

void set_lang_guard_mask(Session* s, const uint32_t* ban_bits, size_t n_words,
                         const uint32_t* soft_bits, size_t n_soft_words) {
  if (!s) return;
  std::lock_guard<std::mutex> lk(s->mu);
  s->flush_staged_commit_unlocked();
  s->wait_worker_idle();
  if (s->engine) s->engine->set_lang_guard_mask(ban_bits, n_words, soft_bits, n_soft_words);
  if (s->engine2 && !s->w2_dead.load(std::memory_order_acquire)) {
    s->engine2->set_lang_guard_mask(ban_bits, n_words, soft_bits, n_soft_words);
  }
}

void set_slot_lang_guard(Session* s, int req, bool on) {
  set_slot_lang_guard_code(s, req, on ? 1 : 0);
}

void set_slot_lang_guard_code(Session* s, int req, int32_t code) {
  if (!s || !s->req_guard_on) return;
  if (req >= 0 && req < s->req_guard_cap) {
    s->req_guard_on[static_cast<size_t>(req)].store(code, std::memory_order_release);
  }
}

} // namespace vx::spec::dflash2
