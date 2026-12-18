// Prefill executor. Included once at the end of src/gpu/engine.cu
// (after engine_impl.cuh / engine_api.cuh): it works on Engine::Impl's weights, request slots and state pools, and calls
// the S1 row kernels (src/kern/ops.cuh) next to the prefill kernels (src/kern/pf_gemm.cuh, pf_ops.cuh).
//
// One pass = up to `chunk` rows (consecutive tokens of one or more requests) through all 48 layers. Per layer the rows
// are processed in sub-chunks of `sub` rows (temporary buffers), in order, so GDN state, rings and KV written by a
// sub-chunk are there for the next one. RAM-backed experts form a contiguous range of the pinned pool. Each run
// holds the current VRAM placement and packs only its non-resident spans into stream buffer (layer mod bufs), while
// the compute stream works on earlier layers. Events order buffer reuse; the full RAM capacity stays allocated.
#include <cmath>
#include <climits>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <chrono>
#include <thread>
#include <exception>
#include <atomic>
#include <condition_variable>
#include "exec/close_coordinator.h"

#include "core/parallel.h"
#include "kern/pf_gemm.cuh"
#include "kern/pf_idx.cuh"
#include "kern/pf_ops.cuh"
#include "offload/moe_stage.h"
#include "prefill/host_plan.h"
#include "arch/arch_hooks.h"
#include "prefill/prefill.h"
#include "prefill/tpep_pf_ops.h"
#include "spec/dflash2_bridge.h"
#include "tier/expert_tier.h"

namespace vx::gpu {
using namespace vx::kern;

void pf_init_gemm_tables();
void pf_preload_gemm_kernels();
bool pf_fitq_t64_available(int cc_major);
void pf_launch(uint32_t type, const PfGemmArgs& a, dim3 grid, cudaStream_t s);

namespace {

// gather rows `idx` of src (row stride n floats) into dst
__global__ void pf_gather_kernel(const float* src, const int32_t* idx, int n, float* dst) {
  const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[static_cast<int64_t>(r) * n + i] = src[static_cast<int64_t>(idx[r]) * n + i];
}

constexpr int kPfMaxGroups = 64;  // groups per sub-chunk

// Registry entries of the prefill kernels (Unverified until reference checks grade them; a mode that
// excludes Unverified entries refuses to run the prefill, a --verify run may). Separate op names from the decode
// kernels: a prefill row and a decode row are different paths, each checked against the reference on its own.
constexpr int kPfRmax = 1 << 24;
static bool pf_hi_default_on() {
  const char* s = std::getenv("VX_PF_HI_DEFAULT");
  return s && *s && std::atoi(s) > 0;
}
static bool pf_far_default_on() {
  const char* s = std::getenv("VX_PF_FAR");
  return s && *s && std::atoi(s) > 0;
}
static int pf_lastdead_env() {
  const char* s = std::getenv("VX_PF_LASTDEAD");
  if (!s || !*s) return -1;
  return std::atoi(s) > 0 ? 1 : 0;
}
void register_prefill(Registry& reg) {
  kern::register_s4_prefill_entries(reg, kPfRmax, pf_far_default_on(), pf_hi_default_on());
  vx::arch::register_arch_pack_entries(reg);
}

struct PrepBuf {
  __half *h = nullptr, *l = nullptr;
  float *s = nullptr, *sum = nullptr;
  const float* raw_x = nullptr;
  int64_t raw_ldx = 0;
};

std::atomic<uint64_t> pf_next_owner_generation{1};

}  // namespace

// S7 pipelined S4 prefill (VX_PF_PP=1, spec::internal::run_hch_prefill_pp): every stage engine runs its own executor (its
// layers [lb, le)) on its own host thread, and a pass flows stage to stage. A non-first stage starts a pass by copying the
// previous stage's residual streams (hyper, rows x HCH fp32) instead of the embedding; a non-last stage ends it there (no
// head, no HCH). Each stage has one hyper: before stage k writes pass p + 1 into it (embedding or copy), its stream waits
// until stage k + 1 has copied pass p. The host waits until an event is recorded before another stream waits on it (a wait
// on a never-recorded event would not wait).
struct PfPipe {
  struct Stage {
    Prefiller::Impl* ex = nullptr;  // sender executor of this macro-stage group (single stage or last rank of TP+EP group)
    int device = 0;                 // sender CUDA device
    float* h_stage[2] = {nullptr, nullptr};  // double-buffered NUMA-local pinned host staging when host_link=true
    std::vector<cudaEvent_t> out_ready;  // [pass] this group's hyper (or h_stage[p&1]) holds the pass's output
    std::vector<std::vector<cudaEvent_t>> in_done_ranks;  // [rank][pass] each rank in this group has copied the previous group's output
    int out_rec = -1;
    std::vector<int> in_rec_ranks;  // [rank] the last pass whose in_done_ranks[r][p] was recorded
    bool all_in_rec_at_least(int p) const {
      if (in_rec_ranks.empty()) return false;
      for (int r : in_rec_ranks)
        if (r < p) return false;
      return true;
    }
  };
  std::vector<Stage> st;
  int passes = 0;
  bool host_link = false;
  bool balanced_passes = false;
  std::mutex m;
  std::condition_variable cv;
  bool abort = false;
  void wait_rec(int k, bool out, int p) {
    std::unique_lock lk(m);
    cv.wait(lk, [&] { return abort || (out ? (st[k].out_rec >= p) : st[k].all_in_rec_at_least(p)); });
    if (abort) fail("prefill pipeline: another stage failed");
  }
  void mark(int k, bool out, int p) {
    {
      std::lock_guard lk(m);
      if (out) st[k].out_rec = p;
      else if (!st[k].in_rec_ranks.empty()) st[k].in_rec_ranks[0] = p;
    }
    cv.notify_all();
  }
  void mark_in(int k, int r, int p) {
    {
      std::lock_guard lk(m);
      st[k].in_rec_ranks[static_cast<size_t>(r)] = p;
    }
    cv.notify_all();
  }
  void stop() {
    {
      std::lock_guard lk(m);
      abort = true;
    }
    cv.notify_all();
  }
};

// TP+EP S4 prefill host coordinator (VX_PF_TPEP=1, spec::internal::run_hch_prefill_tpep):
// all TP+EP ranks execute the same passes/sub-chunks in lockstep over NVLink P2P AllReduce.
struct PfTpEp {
  int world = 0;
  int logit_rows = 1;
  bool allow_last_dead = false;
  std::mutex m;
  std::condition_variable cv;
  int arrived = 0;
  uint64_t gen = 0;
  bool abort = false;
  void host_barrier() {
    std::unique_lock lk(m);
    if (abort) fail("prefill tp_ep: another rank failed");
    const uint64_t my_gen = gen;
    if (++arrived == world) {
      arrived = 0;
      ++gen;
      cv.notify_all();
    } else {
      cv.wait(lk, [&] { return abort || gen != my_gen; });
      if (abort) fail("prefill tp_ep: another rank failed");
    }
  }
  void stop() {
    {
      std::lock_guard lk(m);
      abort = true;
    }
    cv.notify_all();
  }
};

struct Prefiller::Impl {
  Engine::Impl& I;
  PfConfig cfg;
  const Dims& D;
  cudaStream_t cs = nullptr, ks = nullptr;  // compute, copy
  std::vector<void*> allocs;
  std::vector<size_t> alloc_bytes;  // bytes of each allocation, same order
  uint64_t ws_bytes = 0;
  // Workspace lending (s3:ws_lend): the large buffers lent to S3's VRAM market between runs (fixed after the constructor)
  std::vector<std::pair<void*, size_t>> ws_regions;
  bool ws_lent = false;
  static constexpr size_t kWsLendMin = 4ull << 20;
  std::string note;

  // pass-sized
  int C = 0, S = 0, nsub_max = 0;
  float* hyper = nullptr;
  PfPipe* pp = nullptr;  // S7 pipelined / Hybrid prefill: this executor is in group pp_k of a pipelined run (null = whole engine)
  int pp_k = -1;
  int pp_rank = 0;
  bool pp_is_sender = true;
  // Persistent NUMA-local pinned host staging buffers for PP/Hybrid host_link hops (freed on release_resources()).
  float* pp_h_stage[2] = {nullptr, nullptr};
  size_t pp_h_stage_bytes[2] = {0, 0};
  // Persistent NUMA-local pinned host staging buffers for TP+EP / Hybrid host_link collectives (freed on release_resources()).
  struct TpEpHostStaging {
    int world = 0;
    int numa_dev = -1;
    size_t y_cap = 0, h_cap = 0, tl_cap = 0, mc_cap = 0, mw_cap = 0, ms_cap = 0;
    float* ybuf[kPfTpMaxWorld][2] = {};
    float* red[2] = {};
    int32_t* meta_ch[2] = {};
    float* meta_wt[2] = {};
    float* meta_sg[2] = {};
    float* hyper = nullptr;
    float* term_logits = nullptr;
    void cleanup() {
      for (int k = 0; k < kPfTpMaxWorld; ++k)
        for (int s = 0; s < 2; ++s) (void)s7track::numa_pinned_free_t(ybuf[k][s]);
      for (int s = 0; s < 2; ++s) {
        (void)s7track::numa_pinned_free_t(red[s]);
        (void)s7track::numa_pinned_free_t(meta_ch[s]);
        (void)s7track::numa_pinned_free_t(meta_wt[s]);
        (void)s7track::numa_pinned_free_t(meta_sg[s]);
      }
      (void)s7track::numa_pinned_free_t(hyper);
      (void)s7track::numa_pinned_free_t(term_logits);
      world = 0;
      numa_dev = -1;
      y_cap = h_cap = tl_cap = mc_cap = mw_cap = ms_cap = 0;
    }
    void detach() {
      for (int k = 0; k < kPfTpMaxWorld; ++k)
        for (int s = 0; s < 2; ++s) ybuf[k][s] = nullptr;
      for (int s = 0; s < 2; ++s) {
        red[s] = nullptr;
        meta_ch[s] = nullptr;
        meta_wt[s] = nullptr;
        meta_sg[s] = nullptr;
      }
      hyper = nullptr;
      term_logits = nullptr;
      world = 0;
      numa_dev = -1;
      y_cap = h_cap = tl_cap = mc_cap = mw_cap = ms_cap = 0;
    }
    void ensure(int n_world, size_t y_elems, size_t h_elems, size_t tl_elems,
                size_t mc_elems, size_t mw_elems, size_t ms_elems, int dev) {
      if (numa_dev != -1 && numa_dev != dev) cleanup();
      numa_dev = dev;
      if (world != n_world || y_cap < y_elems) {
        for (int k = 0; k < kPfTpMaxWorld; ++k)
          for (int s = 0; s < 2; ++s) (void)s7track::numa_pinned_free_t(ybuf[k][s]);
        for (int s = 0; s < 2; ++s) (void)s7track::numa_pinned_free_t(red[s]);
        y_cap = 0;
        world = n_world;
        for (int k = 0; k < n_world; ++k) {
          VX_CK(s7track::numa_pinned_alloc_t(&ybuf[k][0], y_elems, dev));
          VX_CK(s7track::numa_pinned_alloc_t(&ybuf[k][1], y_elems, dev));
        }
        for (int s = 0; s < 2; ++s) VX_CK(s7track::numa_pinned_alloc_t(&red[s], y_elems, dev));
        y_cap = y_elems;
      }
      if (mc_cap < mc_elems) {
        for (int s = 0; s < 2; ++s) (void)s7track::numa_pinned_free_t(meta_ch[s]);
        mc_cap = 0;
        for (int s = 0; s < 2; ++s) VX_CK(s7track::numa_pinned_alloc_t(&meta_ch[s], mc_elems, dev));
        mc_cap = mc_elems;
      }
      if (mw_cap < mw_elems) {
        for (int s = 0; s < 2; ++s) (void)s7track::numa_pinned_free_t(meta_wt[s]);
        mw_cap = 0;
        for (int s = 0; s < 2; ++s) VX_CK(s7track::numa_pinned_alloc_t(&meta_wt[s], mw_elems, dev));
        mw_cap = mw_elems;
      }
      if (ms_cap < ms_elems) {
        for (int s = 0; s < 2; ++s) (void)s7track::numa_pinned_free_t(meta_sg[s]);
        ms_cap = 0;
        for (int s = 0; s < 2; ++s) VX_CK(s7track::numa_pinned_alloc_t(&meta_sg[s], ms_elems, dev));
        ms_cap = ms_elems;
      }
      if (h_elems > 0 && (!hyper || h_cap < h_elems)) {
        (void)s7track::numa_pinned_free_t(hyper);
        h_cap = 0;
        VX_CK(s7track::numa_pinned_alloc_t(&hyper, h_elems, dev));
        h_cap = h_elems;
      }
      if (tl_elems > 0 && (!term_logits || tl_cap < tl_elems)) {
        (void)s7track::numa_pinned_free_t(term_logits);
        tl_cap = 0;
        VX_CK(s7track::numa_pinned_alloc_t(&term_logits, tl_elems, dev));
        tl_cap = tl_elems;
      }
    }
  };
  TpEpHostStaging tpep_h_stage;
  float* ensure_pp_h_stage(int idx, size_t need_bytes) {
    if (idx < 0 || idx > 1 || need_bytes == 0) return nullptr;
    if (pp_h_stage[idx] && pp_h_stage_bytes[idx] >= need_bytes) return pp_h_stage[idx];
    if (pp_h_stage[idx]) {
      (void)s7track::numa_pinned_free_t(pp_h_stage[idx]);
      pp_h_stage_bytes[idx] = 0;
    }
    const size_t n_floats = (need_bytes + sizeof(float) - 1) / sizeof(float);
    VX_CK(s7track::numa_pinned_alloc_t(&pp_h_stage[idx], n_floats, I.cfg.device));
    pp_h_stage_bytes[idx] = n_floats * sizeof(float);
    return pp_h_stage[idx];
  }
  void detach_pp_h_stage() {
    pp_h_stage[0] = pp_h_stage[1] = nullptr;
    pp_h_stage_bytes[0] = pp_h_stage_bytes[1] = 0;
  }
  PfTpEp* tpep = nullptr;  // TP+EP lockstep prefill coordinator (non-null during run_hch_prefill_tpep)
  PfTpEpView tpep_view{};
  uint64_t tpep_seq = 0, tpep_lseq = 0;
  float* ybuf_ar[2] = {nullptr, nullptr};
  float* rbuf_ar[2] = {nullptr, nullptr};
  uint64_t* tpep_flag = nullptr;
  uint64_t* tpep_lflag = nullptr;
  unsigned long long* tpep_timeout = nullptr;
  size_t cpos_cap = 0;
  int n_ep_local = 0;
  // VX_PF_HCH_ASYNC=1: the last stage's HCH snapshot [C][HCH] and its consumer job (one at a time)
  float* hsnap = nullptr;
  uint16_t* d2_pf_tap = nullptr;  // DFlash2/DMTP S4 prefill 5-layer HC-mean tap buffer [C, 5, H] fp16 (last_stage only)
  int d2_pf_tap_rows = 0;
  std::thread hjob;
  std::exception_ptr hjob_err;
  std::vector<cudaEvent_t> hsnap_readers;  // the job's consumer streams after their last read of hsnap
  cudaEvent_t hsnap_ready = nullptr;
  double hjob_wait_s = 0;
  static bool hch_async_env() {
    static const bool on = [] { const char* s = std::getenv("VX_PF_HCH_ASYNC"); return s && *s && std::atoi(s) > 0; }();
    return on;
  }
  // VX_S4_MTP_BATCH: a row header for the MTP kernels (n_rows = S; the grids bound the rows) and the
  // next-token embedding row of a view's last row (the next pass's first token) in mapped pinned memory (mtp_xemb = its device
  // address)
  exec::WindowHeader* mtp_hdr = nullptr;
  uint8_t* mtp_xemb = nullptr;
  uint8_t* mtp_xemb_h = nullptr;
  cudaEvent_t mtp_xemb_ev = nullptr;
  static bool mtp_batch_env() {
    static const bool on = [] { const char* s = std::getenv("VX_S4_MTP_BATCH"); return !s || !*s || std::atoi(s) > 0; }();
    return on;
  }
  // pinned pass input: [headers][rows][gfirst][groups][logit idx][embd raw][ple raw], one copy per pass
  size_t in_bytes = 0, off_rows = 0, off_gfirst = 0, off_groups = 0, off_lidx = 0, off_embd = 0, off_ple = 0;
  size_t embd_stride = 0, ple_stride = 0;
  ThreadPool pool{8};  // host rows of a pass (embedding reads / PLE row IDs; the PLE reader has one caller)
  uint8_t* h_in = nullptr;
  uint8_t* d_in = nullptr;
  cudaEvent_t ev_in = nullptr;  // pass input copied: the pinned buffer may be rewritten

  // sub-chunk-sized
  float *normed = nullptr, *mw = nullptr, *t320 = nullptr, *inj = nullptr, *mixed = nullptr, *ybuf = nullptr;
  float *rlog = nullptr, *shl = nullptr, *wts = nullptr, *sg = nullptr;
  int32_t* chosen = nullptr;
  PrepBuf PA, PB, PG;  // PG: PA's rows gathered into expert order (one row per cell position)
  // scratch union (HC/PLE / GDN / QSA / MoE never live at once)
  uint8_t* scratch = nullptr;
  uint8_t* q8_imma_ws = nullptr;
  bool fitq_imma_ws_on = false;
  bool ext_q8_aliases_pa = false;
  bool pa_prepped_live = false;
  PfFitqImmaExtWs ext_fitq_ws{};
  PfGdnAmpereExtWs ext_gdn_ws{};
  PfQ8ImmaExtWs ext_q8_ws{};
  float *qkvb, *zb, *ab_a, *ab_b, *conv_out, *ob, *ob2;
  float *qg, *kb, *vb, *iqb, *rkb, *q_out, *iq_out, *att;
  float *gbuf, *ubuf, *hbuf, *gs, *us, *hs, *ds;
  unsigned long long* yfx = nullptr;
  float* sigb = nullptr;
  // indexer: exact scores (v1 and the fallback of v2), the certified tensor-core path (v2)
  float* scores = nullptr;
  int32_t *sel = nullptr, *n_sel = nullptr;
  IdxStore ist;
  __half* q16 = nullptr;
  float *qn = nullptr, *tlo = nullptr, *samp = nullptr;
  int samp_stride = 0;
  int32_t *icnt = nullptr, *ineed = nullptr;
  int2* cand = nullptr;
  unsigned* iflag = nullptr;
  std::vector<int> conv;  // [request slot][QSA layer] blocks already in the fp16 store (this run)
  // MoE plan
  int32_t *cnt = nullptr, *off = nullptr, *fill = nullptr, *order = nullptr, *n_tiles = nullptr;
  PfTile* tiles = nullptr;
  int max_tiles = 0;
  uint64_t* eptr = nullptr;
  uint64_t* d_vtab = nullptr;  // mixed windows: [layer][expert] residency table for the decode rows' plan kernel
  unsigned long long* d_route = nullptr;
  unsigned int* d_flags = nullptr;
  float* gdn_state_bak = nullptr;
  unsigned int* gch_flag = nullptr;
  unsigned int* d_gch_fallbacks = nullptr;
  uint64_t total_gch_fallbacks_ = 0;
  // head
  float *lhyper = nullptr, *logits = nullptr, *am_v = nullptr;
  int32_t *am_i = nullptr, *d_next = nullptr;
  int32_t* h_next = nullptr;
  // stamps
  unsigned long long* d_stamps = nullptr;
  int max_stamps = 0;

  // streaming
  std::vector<int64_t> layer_bytes;  // bytes actually copied for each layer in the current held snapshot
  std::vector<std::vector<pf_host::StreamCopy>> layer_copies;
  std::vector<uint64_t> stream_vram_host;
  std::vector<int64_t> stream_offsets_host;  // retained through cancellation if an upload fails after submission
  uint64_t* d_stream_vram = nullptr;  // [layer][expert] the same held snapshot used to omit copies
  int64_t* d_soff = nullptr;  // [layer][expert] packed destination offset, -1 = use the held VRAM address
  uint64_t sbuf_bytes = 0;
  std::vector<uint8_t*> sbuf;
  std::vector<cudaEvent_t> ev_ready, ev_free;
  std::vector<uint64_t> route_host;
  const uint64_t owner_engine_id = I.engine_id;
  const uint64_t owner_generation = pf_next_owner_generation.fetch_add(1, std::memory_order_relaxed);
  uint64_t run_epoch = 0, buffer_generation = 0;
  bool closing = false, released = false, close_failed = false;
  std::atomic<bool> hjob_active{false};
  std::atomic<bool> hjob_close_failed{false};
  std::atomic<bool> pre_active{false};
  int times_level = 0;  // VX_PF_TIMES (engine executor): 1 = a 'prefill times' line per run, 2 = + per-phase stamps
  bool prep_ahead = [] {  // read here: the engine's executor and a tool's Prefiller both honour it
    const char* v = std::getenv("VX_PF_PREP_AHEAD");
    return v && std::atoi(v) > 0;
  }();
  bool prep_defer = [] {  // S4 breakthrough 3: defer pre_start until Layer 0 is enqueued onto cs (default 1)
    const char* v = std::getenv("VX_PF_PREP_DEFER");
    return !v || !*v || std::atoi(v) != 0;
  }();
  struct PrePass {
    int pi = -1;  // the pass whose rows the helper fills / filled into buf[pi & 1]; -1 = none
    std::thread th;
    std::exception_ptr err;
    uint8_t* buf[2] = {nullptr, nullptr};  // pinned [embedding rows][PLE rows] of a pass, by pass parity
    size_t cap[2] = {0, 0};
    cudaEvent_t up[2] = {nullptr, nullptr};  // the upload from buf[k] is done
    bool up_live[2] = {false, false};
    std::vector<std::pair<size_t, int32_t>> start;  // per piece: the history size and last EOS the helper started from
    double helper_s = 0;                            // helper time of the run (off the window thread)
    ~PrePass() {
      if (th.joinable()) th.join();  // declared after pool: joined while the pool it uses still exists
    }
  } pre;
  offload::MoeStage* placement_owner = nullptr;  // bound to this engine, never current_stage()/broadcast hold
  tier::ExpertTier* tier_owner = nullptr;       // same engine owner; S4 drains before S5 releases it
  static constexpr size_t tier_host_bytes = pf_host::kTierPrefillHostBytes / 2;
  uint8_t* tier_host[2]{};
  cudaEvent_t tier_host_done[2]{};
  bool tier_host_live[2]{};
  unsigned tier_host_next = 0;
  std::vector<cudaEvent_t> reader_done;          // owned events after external GPU readers' last enqueued read
  bool placement_held = false;  // includes prefill yields: no S3 eviction while queued prefill work may read the table
  const Track* ride_track = nullptr;
  bool ride_open = false, ride_submitted = false;
  cudaStream_t ride_saved_st = nullptr;

  static cudaError_t pf_mem_get_info(const Engine::Impl& I, size_t* free_bytes, size_t* total_bytes) {
    const cudaError_t st = cudaMemGetInfo(free_bytes, total_bytes);
    if (st == cudaSuccess) {
      const uint64_t sim_tot = (I.cfg.sim_vram_applied && I.cfg.card.vram > 0)
                                   ? I.cfg.card.vram
                                   : sim_vram_bytes_for_device(I.cfg.device, *total_bytes);
      if (sim_tot > 0 && sim_tot < *total_bytes) {
        const size_t used_b = *total_bytes > *free_bytes ? *total_bytes - *free_bytes : 0;
        *total_bytes = static_cast<size_t>(sim_tot);
        *free_bytes = *total_bytes > used_b ? *total_bytes - used_b : 0;
      }
    }
    return st;
  }

  template <class T>
  T* alloc(size_t n) {
    void* p = nullptr;
    const size_t b = (n * sizeof(T) + 511) / 256 * 256;
    allocs.reserve(allocs.size() + 1);  // allocation failure precedes CUDA ownership
    if (I.cfg.sim_vram_applied && I.cfg.card.vram > 0) {
      size_t sim_free = 0, sim_total = 0;
      const cudaError_t info_st = pf_mem_get_info(I, &sim_free, &sim_total);
      if (info_st == cudaSuccess && b > sim_free) {
        throw PfWorkspaceOom(std::format(
            "prefill: simulated VRAM cap exceeded: requested {} bytes, allocated {} bytes in {} buffers, "
            "chunk {} sub {} context {} slots {}, stream {} x {} bytes; free {} / total {} bytes (meminfo {})",
            b, ws_bytes, allocs.size(), C, S, I.cfg.max_context, I.cfg.max_requests, cfg.bufs,
            sbuf_bytes, sim_free, sim_total, cudaGetErrorString(info_st)));
      }
    }
    const cudaError_t status = cudaMalloc(&p, b);
    if (status != cudaSuccess) {
      (void)cudaGetLastError();  // the failed call's (non-sticky) error would fail the next launch check: clear it
      size_t free_bytes = 0, total_bytes = 0;
      const cudaError_t info_status = pf_mem_get_info(I, &free_bytes, &total_bytes);
      const std::string msg = std::format(
          "prefill: cudaMalloc {}: requested {} bytes, allocated {} bytes in {} buffers, "
          "chunk {} sub {} context {} slots {}, stream {} x {} bytes; free {} / total {} bytes (meminfo {})",
          cudaGetErrorString(status), b, ws_bytes, allocs.size(), C, S, I.cfg.max_context, I.cfg.max_requests, cfg.bufs,
          sbuf_bytes, free_bytes, total_bytes, cudaGetErrorString(info_status));
      if (status == cudaErrorMemoryAllocation) throw PfWorkspaceOom(msg);  // pf_executor retries with a smaller workspace
      fail_device(I.cfg.device, "{}", msg);
    }
    allocs.push_back(p);
    alloc_bytes.push_back(b);
    VX_CK(cudaMemset(p, 0, b));
    ws_bytes += b;
    return static_cast<T*>(p);
  }

  Impl(Engine::Impl& e, const PfConfig& c, offload::MoeStage* owner, tier::ExpertTier* source)
      : I(e), cfg(c), D(e.D), placement_owner(owner), tier_owner(source) {
    if (!I.cfg.prefill_allowed) fail("prefill: this engine admits Decode windows only");
    if (tier_owner && !placement_owner) fail("prefill: tier requires the same engine's S3 placement owner");
    bool gpu_started = false;
    try {
    if (cfg.sub < 1 || cfg.sub > 4128) fail("prefill: sub-chunk {} outside 1..4128", cfg.sub);
    if (cfg.chunk < 1) fail("prefill: chunk {}", cfg.chunk);
    if (cfg.sel_rows < 1) fail("prefill: sel_rows {} must be >= 1", cfg.sel_rows);
    if (cfg.bufs < 1 || cfg.bufs > 3) fail("prefill: 1..3 stream buffers");
    const int qg = D.q_heads / D.kv_heads;
    if (D.q_heads != D.kv_heads * qg ||
        (qg != 2 && qg != 3 && qg != 4 && qg != 8 && (qg % kPfHeadsPerCta) != 0))
      fail("prefill: GQA group {} not supported (expected 2, 3, 4, 8, or a multiple of {})", qg, kPfHeadsPerCta);
    VX_CK(cudaSetDevice(I.cfg.device));
    gpu_started = true;
    optin_smem = 49152;
    cudaDeviceGetAttribute(&optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, I.cfg.device);
    if (const char* es = std::getenv("VX_SIM_SMEM_KB"); es && std::atoi(es) > 0)
      optin_smem = std::min(optin_smem, std::atoi(es) * 1024);
    check_registry();
    VX_CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    VX_CK(cudaStreamCreateWithFlags(&ks, cudaStreamNonBlocking));
    C = std::min(cfg.chunk, I.cfg.max_context);
    S = std::min(cfg.sub, C);
    cfg.logit_rows = std::max(1, std::min(cfg.logit_rows, S));  // the head runs through the sub-chunk buffers
    nsub_max = (C + S - 1) / S;
    setup_stream();
    alloc_workspace();
    size_t free_bytes = 0, total_bytes = 0;
    const cudaError_t info_status = pf_mem_get_info(I, &free_bytes, &total_bytes);
    std::fflush(stdout);
    std::fprintf(stderr, "prefill workspace: %llu bytes, chunk %d sub %d context %d slots %d, "
                 "stream %d x %llu bytes, free %llu / total %llu bytes (meminfo %s)\n",
                 static_cast<unsigned long long>(ws_bytes), C, S, I.cfg.max_context, I.cfg.max_requests,
                 cfg.bufs, static_cast<unsigned long long>(sbuf_bytes), static_cast<unsigned long long>(free_bytes),
                 static_cast<unsigned long long>(total_bytes), cudaGetErrorString(info_status));
    route_host.assign(I.L.size() * static_cast<size_t>(D.n_expert), 0);
    VX_CK(cudaDeviceSynchronize());  // the setup copies (legacy stream) are done before any kernel on cs
    if (optin_smem >= static_cast<int>(kPfScoreSmem))
      VX_CK(cudaFuncSetAttribute(pf_qsa_scores_kernel<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kPfScoreSmem)));
    if (optin_smem >= static_cast<int>(pf_attn_smem(I.sel_stride, 6) + 6400))
      VX_CK(set_pf_qsa_attn_max_smem(I.P.kv_mode, static_cast<int>(pf_attn_smem(I.sel_stride, 6))));
    if (optin_smem >= static_cast<int>(sizeof(PfAttnSmem)))
      VX_CK(set_pf_qsa_attn_tc_max_smem(I.P.kv_mode, static_cast<int>(sizeof(PfAttnSmem))));
    if (optin_smem >= static_cast<int>(kPfGch6Smem)) {
      VX_CK(cudaFuncSetAttribute(pf_gdn_gch6_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kPfGch6Smem)));
      VX_CK(cudaFuncSetAttribute(pf_gdn_gch6_q4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kPfGch6Smem)));
      VX_CK(cudaFuncSetAttribute(pf_gdn_gch6_q4_tp2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kPfGch6Smem)));
      VX_CK(cudaFuncSetAttribute(pf_gdn_gch6_q4_tp4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kPfGch6Smem)));
    }
    if (optin_smem >= static_cast<int>(kPfGchCompactSmem)) {
      VX_CK(cudaFuncSetAttribute(pf_gdn_gch_compact_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kPfGchCompactSmem)));
      VX_CK(cudaFuncSetAttribute(pf_gdn_gch_compact_q4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kPfGchCompactSmem)));
      VX_CK(cudaFuncSetAttribute(pf_gdn_gch_compact_q4_tp2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kPfGchCompactSmem)));
      VX_CK(cudaFuncSetAttribute(pf_gdn_gch_compact_q4_tp4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kPfGchCompactSmem)));
    }
    pf_tpep_init_kernel_attrs(optin_smem);
    } catch (...) {
      try {
        // Setup uses the legacy stream too. Device completion is required before partial-init cleanup.
        if (gpu_started) VX_CK(cudaDeviceSynchronize());
        begin_close();
        release_resources();
      } catch (const std::exception& cleanup_error) {
        std::fprintf(stderr, "prefill: partial initialization completion not proven (%s); retaining allocations\n", cleanup_error.what());
        released = true;
        close_failed = true;
      }
      throw;
    }
  }


  cudaError_t last_drain_err = cudaSuccess;
  const char* last_drain_where = "none";
  void require_open() const {
    if (closing || released || close_failed || hjob_close_failed.load(std::memory_order_acquire) || !I.close_ctl.accepts_work())
      fail("prefill: engine {} is closing/closed", owner_engine_id);
  }
  void begin_close() { closing = true; }  // no waits, no service stop, no buffer release
  exec::DrainState drain() {
    if (released) return exec::DrainState::Complete;
    if (hjob_active.load(std::memory_order_acquire) || pre_active.load(std::memory_order_acquire))
      return exec::DrainState::Pending;
    if (close_failed || hjob_close_failed.load(std::memory_order_acquire)) {
      close_failed = true;
      return exec::DrainState::Failed;
    }
    if (!closing) return exec::DrainState::Missing;
    bool pending = false;
    for (const auto& [st, label] : {std::pair{cs, "cs"}, std::pair{ks, "ks"}}) {
      if (!st) continue;
      const cudaError_t r = cudaStreamQuery(st);
      if (r == cudaErrorNotReady) pending = true;
      else if (r != cudaSuccess) {
        last_drain_err = r;
        last_drain_where = label;
        close_failed = true;
        return exec::DrainState::Failed;
      }
    }
    for (auto event : reader_done) {
      const cudaError_t r = cudaEventQuery(event);
      if (r == cudaErrorNotReady) pending = true;
      else if (r != cudaSuccess) {
        last_drain_err = r;
        last_drain_where = "reader_done";
        close_failed = true;
        return exec::DrainState::Failed;
      }
    }
    for (auto event : hsnap_readers) {
      const cudaError_t r = cudaEventQuery(event);
      if (r == cudaErrorNotReady) pending = true;
      else if (r != cudaSuccess) {
        last_drain_err = r;
        last_drain_where = "hsnap_readers";
        close_failed = true;
        return exec::DrainState::Failed;
      }
    }
    return pending ? exec::DrainState::Pending : exec::DrainState::Complete;
  }
  // Called after a consumer's last read is enqueued, including when its callback throws.
  // The serialized control owner keeps the stream alive; S4 owns the completion event.
  void retain_reader(cudaStream_t consumer) {
    require_open();
    if (!consumer) fail("prefill: external reader needs an explicit stream");
    close_failed = true;  // the consumer has already read/enqueued: failed completion registration is not proof of zero readers
    reader_done.reserve(reader_done.size() + 1);
    cudaEvent_t done = nullptr;
    VX_CK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    const cudaError_t r = cudaEventRecord(done, consumer);
    if (r != cudaSuccess) { close_failed = true; cudaEventDestroy(done); VX_CK(r); }
    reader_done.push_back(done);
    close_failed = false;
  }
  void finish_readers() {
    if (close_failed) fail("prefill: external reader completion already failed");
    close_failed = true;
    for (auto event : reader_done) VX_CK(cudaEventSynchronize(event));
    for (auto event : reader_done) VX_CK(cudaEventDestroy(event));
    reader_done.clear();
    close_failed = false;
  }
  // Called by on_unload only AFTER S1 has all owners' Complete (including S3 CPU/side and S5 IO).
  // Standalone Prefiller destruction uses the same own-stream proof while its Engine remains alive.
  // the helper's thread done; its error, if any, fails the run (rethrown here)
  void pre_join() {
    if (pre.th.joinable()) pre.th.join();
    if (pre.err) {
      const std::exception_ptr e = pre.err;
      pre.err = nullptr;
      pre.pi = -1;
      std::rethrow_exception(e);
    }
  }
  void pre_drop() {  // cancel / close: wait, forget the rows and any error
    if (pre.th.joinable()) pre.th.join();
    pre.err = nullptr;
    pre.pi = -1;
  }
  void release_resources() {
    if (released) return;
    struct DevRestoreGuard {
      int prev = -1;
      DevRestoreGuard() noexcept { (void)cudaGetDevice(&prev); }
      ~DevRestoreGuard() noexcept { if (prev >= 0) (void)cudaSetDevice(prev); }
    } dev_guard;
    (void)cudaSetDevice(I.cfg.device);
    if (drain() != exec::DrainState::Complete)
      fail("prefill: release before proven own-reader completion (where={}, err={} {})",
           last_drain_where, static_cast<int>(last_drain_err), cudaGetErrorString(last_drain_err));
    pre_drop();
    close_failed = true;  // a CUDA free failure must not be retried as a successful unload
    if (ride_saved_st) I.st = ride_saved_st;
    ride_saved_st = nullptr;
    if (ride_open) {
      if (ride_submitted) { try { ride_end(); } catch (...) { ride_abort(false); } }
      else ride_abort(false);
    }
    if (placement_held && placement_owner) { try { placement_owner->hold(false); } catch (...) {} }
    placement_held = false;
    run_.reset();
    for (auto event : reader_done) (void)cudaEventDestroy(event);
    reader_done.clear();
    for (auto event : ev_ready) (void)cudaEventDestroy(event);
    for (auto event : ev_free) (void)cudaEventDestroy(event);
    ev_ready.clear(); ev_free.clear();
    if (ev_in) (void)cudaEventDestroy(ev_in);
    ev_in = nullptr;
    try { hjob_join(); } catch (...) {}
    for (auto ev : hsnap_readers) (void)cudaEventDestroy(ev);
    hsnap_readers.clear();
    if (hsnap_ready) (void)cudaEventDestroy(hsnap_ready);
    hsnap_ready = nullptr;
    if (mtp_xemb_ev) (void)cudaEventDestroy(mtp_xemb_ev);
    if (mtp_xemb_h) (void)cudaFreeHost(mtp_xemb_h);
    mtp_xemb_ev = nullptr, mtp_xemb_h = nullptr;
    // Workspace lending: the market forgets the lent slots and uncarves freed buffer addresses before cudaFree (kReleasePrefill < kReleaseOffload)
    if (placement_owner) {
      try {
        if (ws_lent) placement_owner->ws_reclaim();
        placement_owner->ws_uncarve();
      } catch (...) {}
    }
    ws_lent = false;
    for (int k = 0; k < 2; ++k) {
      if (pre.up[k]) (void)cudaEventDestroy(pre.up[k]);
      if (pre.buf[k]) (void)cudaFreeHost(pre.buf[k]);
      pre.up[k] = nullptr, pre.buf[k] = nullptr, pre.cap[k] = 0, pre.up_live[k] = false;
    }
    for (void* ptr : allocs) (void)cudaFree(ptr);
    allocs.clear();
    if (!device_shared()) {
      pf_ampere_fitq_imma_bind_ext_ws(I.cfg.device, nullptr);
      pf_ampere_gdn_bind_ext_ws(I.cfg.device, nullptr);
      pf_ampere_q8_imma_bind_ext_ws(I.cfg.device, nullptr);
    }
    ext_fitq_ws = {};
    ext_gdn_ws = {};
    ext_q8_ws = {};
    fitq_imma_ws_on = false;
    ext_q8_aliases_pa = false;
    pa_prepped_live = false;
    q8_imma_ws = nullptr;
    if (d_in) (void)cudaFree(d_in);
    if (h_in) (void)cudaFreeHost(h_in);
    if (h_next) (void)cudaFreeHost(h_next);
    d_in = h_in = nullptr; h_next = nullptr;
    for (auto& event : tier_host_done) {
      if (event) (void)cudaEventDestroy(event);
      event = nullptr;
    }
    for (auto& ptr : tier_host) {
      if (ptr) (void)cudaFreeHost(ptr);
      ptr = nullptr;
    }
    for (int k = 0; k < 2; ++k) {
      if (pp_h_stage[k]) (void)s7track::numa_pinned_free_t(pp_h_stage[k]);
      pp_h_stage_bytes[k] = 0;
    }
    tpep_h_stage.cleanup();
    try { kern::release_qsa_select_scratch(I.cfg.device, cs); } catch (...) {}
    if (cs) (void)cudaStreamDestroy(cs);
    if (ks) (void)cudaStreamDestroy(ks);
    cs = ks = nullptr;
    placement_owner = nullptr;
    tier_owner = nullptr;
    released = true; close_failed = false;
  }
  void close_owned() {
    if (released) return;
    struct DevRestoreGuard {
      int prev = -1;
      DevRestoreGuard() noexcept { (void)cudaGetDevice(&prev); }
      ~DevRestoreGuard() noexcept { if (prev >= 0) (void)cudaSetDevice(prev); }
    } dev_guard;
    VX_CK(cudaSetDevice(I.cfg.device));
    begin_close();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (true) {
      const auto state = drain();
      if (state == exec::DrainState::Complete) break;
      if (state != exec::DrainState::Pending || std::chrono::steady_clock::now() >= deadline)
        fail("prefill: close completion not proven; resources retained (state={}, where={}, err={} {})",
             static_cast<int>(state), last_drain_where, static_cast<int>(last_drain_err), cudaGetErrorString(last_drain_err));
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    release_resources();
  }
  ~Impl() {
    if (released) return;
    try { close_owned(); }
    catch (const std::exception& e) {
      std::fprintf(stderr, "prefill: close completion not proven during destruction (%s); retaining allocations\n", e.what());
      released = true;
      close_failed = true;
      (void)run_.release();
      if (hjob.joinable()) {
        if (!hjob_active.load(std::memory_order_acquire)) hjob.join();
        else hjob.detach();
      }
      if (pre.th.joinable()) pre.th.join();
    } catch (...) {
      std::fprintf(stderr, "prefill: close completion not proven during destruction; retaining allocations\n");
      released = true;
      close_failed = true;
      (void)run_.release();
      if (hjob.joinable()) {
        if (!hjob_active.load(std::memory_order_acquire)) hjob.join();
        else hjob.detach();
      }
      if (pre.th.joinable()) pre.th.join();
    }
  }

  // QSA attention on tensor cores: fp16, int8, q4, k16v8, or k8v4 KV, head dim 256, GQA group in {12, 8, 6, 4, 2}
  bool attn_tc() const {
    const bool supported = (I.P.kv_mode == KvMode::F16 || I.P.kv_mode == KvMode::Int8 || I.P.kv_mode == KvMode::Q4 ||
                            I.P.kv_mode == KvMode::K16V8 || I.P.kv_mode == KvMode::K8V4);
    const int qg = D.q_heads / std::max(1, D.kv_heads);
    const bool qg_ok = (D.q_heads == D.kv_heads * qg) && (qg == 12 || qg == 8 || qg == 6 || qg == 4 || qg == 2);
    return cfg.attn_tc && attn_tc_ok && supported && I.cfg.card.cc_major >= 7 &&
           optin_smem >= static_cast<int>(sizeof(PfAttnSmem)) && D.hd == kPfAttnHd && qg_ok;
  }
  bool attn_tc_ok = false;
  bool gdn_gch_ok = false;
  int optin_smem = 49152;
  void launch_qsa_scores(const exec::Row* rb, int nr, int nb, int ql, const float* iqr, const Dims& d_qsa,
                         const int32_t* need = nullptr) {
    if (optin_smem >= static_cast<int>(kPfScoreSmem))
      pf_qsa_scores_kernel<64><<<dim3((nb + 63) / 64, (nr + 15) / 16), 256, kPfScoreSmem, cs>>>(
          rb, nr, I.d_slots, I.P, ql, iqr, d_qsa, scores, D.max_blocks, need);
    else
      pf_qsa_scores_kernel<16><<<dim3((nb + 15) / 16, (nr + 15) / 16), 256, pf_score_smem(16), cs>>>(
          rb, nr, I.d_slots, I.P, ql, iqr, d_qsa, scores, D.max_blocks, need);
  }
  void launch_pf_idx_certified(const exec::Row* rb, int n_rows, int nb_max, int ql, const float* iqr, const Dims& D_qsa) {
    pf_idx_q16_kernel<<<n_rows, 128, 0, cs>>>(iqr, n_rows, D_qsa, q16, qn, iflag);
    VX_CK(cudaMemsetAsync(icnt, 0, sizeof(int32_t) * static_cast<size_t>(n_rows), cs));
    const int ns = (nb_max + kIdxStride - 1) / kIdxStride;
    const int eff_rank = idx_eff_rank(D_qsa.ix_top_blocks);
    const unsigned gx = static_cast<unsigned>((n_rows + 63) / 64);
    if (ns >= eff_rank) {
      const int ts = (ns + 31) / 32;
      pf_idx_gemm_kernel<true><<<dim3(gx, static_cast<unsigned>(std::min(ts, 160))), 256, 0, cs>>>(
          rb, n_rows, I.d_slots, ql, ist, q16, qn, tlo, samp, samp_stride, icnt, cand, ts);
    }
    pf_idx_thresh_kernel<<<n_rows, 256, 0, cs>>>(rb, n_rows, samp, samp_stride, tlo, D_qsa.ix_top_blocks, iflag + 1);
    const int tm = (nb_max + 31) / 32;
    pf_idx_gemm_kernel<false><<<dim3(gx, static_cast<unsigned>(std::min(tm, 160))), 256, 0, cs>>>(
        rb, n_rows, I.d_slots, ql, ist, q16, qn, tlo, samp, samp_stride, icnt, cand, tm);
    pf_idx_select_kernel<<<n_rows, 256, 0, cs>>>(rb, n_rows, I.d_slots, I.P, ql, ist, qn, iqr, tlo, icnt, cand, iflag,
                                                 D_qsa, sel, n_sel, I.sel_stride, ineed, iflag + 1);
    const unsigned fb_gy = static_cast<unsigned>(std::clamp((nb_max + 31) / 32, 1, 8));
    pf_idx_scores_fb_kernel<<<dim3(static_cast<unsigned>(n_rows), fb_gy), 256, 0, cs>>>(
        rb, n_rows, I.d_slots, I.P, ql, iqr, D_qsa, scores, D.max_blocks, ineed, iflag + 1);
    pf_idx_select_fb_kernel<<<n_rows, 1024, 0, cs>>>(rb, n_rows, scores, ineed, D_qsa, sel, n_sel, I.sel_stride, iflag + 1);
    VX_CK(cudaGetLastError());
  }
  void check_registry() {
    if (!I.reg.find("pf_moe_fx", kAnyFormat, 1, I.cfg.card, Selection{Mode::Default, {}, true, {}})) register_prefill(I.reg);
    const uint32_t kv_fmt = kv_format_of(I.P.kv_mode);
    const Selection kv_sel = effective_selection_for_kv(I.cfg);
    attn_tc_ok = (I.P.kv_mode == KvMode::F16 || I.P.kv_mode == KvMode::Int8 || I.P.kv_mode == KvMode::Q4 ||
                  I.P.kv_mode == KvMode::K16V8 || I.P.kv_mode == KvMode::K8V4) &&
                 I.reg.find("pf_qsa_attn_tc", kv_fmt, 2048, I.cfg.card, kv_sel) != nullptr;
    const Entry* e_gch = I.P.n_gdn > 0 ? I.reg.find("pf_gdn_gch", kAnyFormat, 2048, I.cfg.card, I.cfg.sel) : nullptr;
    gdn_gch_ok = e_gch != nullptr;
    const bool use_hilo = eff_hilo();
    const char* gop = use_hilo ? "pf_gemm_hilo" : "pf_gemm_hi";
    std::vector<std::pair<std::string, uint32_t>> need;
    for (const auto& w : I.L) {
      for (const W* m : {&w.hc_attn.down, &w.hc_attn.up, &w.hc_attn.inject, &w.qkv, &w.z, &w.alpha, &w.beta, &w.out, &w.q, &w.k, &w.v,
                         &w.o, &w.iq, &w.ik, &w.router, &w.shg, &w.gate_sh, &w.up_sh, &w.down_sh})
        if (m->d) need.push_back({gop, m->type});
      need.push_back({gop, w.t_gu});
      need.push_back({gop, w.t_down});
    }
    if (I.last_stage || (I.tp_dense_active && I.le == I.n_model_layers)) need.push_back({gop, I.head.type});  // S7: last stage or terminal vocab-sharded TP+EP
    if (I.ple_layer >= 0) need.push_back({gop, I.ple_key.type}), need.push_back({gop, I.ple_value.type});
    for (const char* op : {"pf_gdn_conv", "pf_gdn_loop", "pf_qsa_prep", "pf_qsa_scores", "pf_ple", "pf_moe_fx"})
      need.push_back({op, kAnyFormat});
    if (gdn_gch_ok) need.push_back({"pf_gdn_gch", kAnyFormat});
    need.push_back({attn_tc() ? "pf_qsa_attn_tc" : "pf_qsa_attn", attn_tc() ? kv_fmt : kAnyFormat});
    std::sort(need.begin(), need.end());
    need.erase(std::unique(need.begin(), need.end()), need.end());
    std::string missing;
    Selection sel = effective_selection_for_kv(I.cfg);
    for (auto& f : sel.opt_in) {
      if (f == "pf-hi") f = "pf_hi";
      else if (f == "pf-far") f = "pf_far";
    }
    if (!cfg.hilo && sel.mode == Mode::Default && !sel.require_batch_invariance) sel.opt_in.push_back("pf_hi");
    for (const auto& [op, fmt] : need) {
      const Entry* e = I.reg.find(op, fmt, 2048, I.cfg.card, sel);
      if (!e) missing += std::format(" {}/{}", op, format_name(fmt));
      else grades += std::format(" {}/{}:{}", op, format_name(fmt),
                                 e->grade(2048) == Precision::Exact ? "exact" : e->grade(2048) == Precision::Lossy ? "lossy" : "unverified");
    }
    if (!missing.empty()) fail("prefill: no registry entry allowed in this mode for{} (Unverified entries run only with --verify)", missing);
    if (!use_hilo && I.cfg.sel.mode != Mode::Exact) {
      const bool auto_sm80 = pf_host::pf_hi_auto_default(I.cfg.card.cc_major, I.cfg.card.cc_minor, I.cfg.sel) &&
                             !I.cfg.sel.has_opt_in("pf_hi");
      I.record_lossy(auto_sm80 ? "pf-hi (default sm_80+)" : "pf-hi (opt-in)");
    }
    if (I.cfg.sel.mode == Mode::Default && !I.cfg.sel.require_batch_invariance &&
        I.reg.find("pf_moe_far", kAnyFormat, 2048, I.cfg.card, I.cfg.sel) != nullptr) {
      I.record_lossy("pf-far (opt-in)");
    }
    const float eff_tau = (cfg.route_tau >= 0.f) ? cfg.route_tau : I.cfg.sel.route_tau;
    if (eff_tau > 0.f && I.cfg.sel.mode == Mode::Default && !I.cfg.sel.require_batch_invariance &&
        I.reg.find("pf_moe_tau", kAnyFormat, 2048, I.cfg.card, I.cfg.sel) != nullptr) {
      I.record_lossy("route-tau (opt-in)");
    }
    if (e_gch && I.cfg.sel.mode != Mode::Exact && e_gch->grade(2048) != Precision::Exact) {
      const char* s_gch = std::getenv("VX_PF_GDN_GCH");
      const int gch_min_cfg = (s_gch && *s_gch) ? std::atoi(s_gch) : 128;
      if (gch_min_cfg > 0) I.record_lossy("pf-gdn-gch");
    }
  }
  std::string grades;

  // ---- expert streaming: full capacity at construction, current held non-resident spans at each run ----------------
  int ep_slice_lo(int l) const {
    return ((I.tp_dense_active || I.cfg.ep_world > 1) && !I.L[l].exp_tp && I.tp_ep_hi > I.tp_ep_lo) ? I.tp_ep_lo : 0;
  }
  int ep_slice_hi(int l) const {
    return ((I.tp_dense_active || I.cfg.ep_world > 1) && !I.L[l].exp_tp && I.tp_ep_hi > I.tp_ep_lo) ? I.tp_ep_hi : D.n_expert;
  }
  void setup_stream() {
    const int NL = static_cast<int>(I.L.size()), E = D.n_expert;
    if (tier_owner && (tier_owner->n_layers() != NL || tier_owner->n_expert() != E))
      fail("prefill: tier shape differs from this engine's local layers/experts");
    std::vector<uint64_t> vp(static_cast<size_t>(NL) * E), hp(vp.size());
    VX_CK(cudaMemcpy(vp.data(), I.d_vram_ptr, vp.size() * 8, cudaMemcpyDeviceToHost));
    if (!tier_owner) VX_CK(cudaMemcpy(hp.data(), I.d_host_ptr, hp.size() * 8, cudaMemcpyDeviceToHost));
    std::vector<int64_t> soff(vp.size(), -1);
    layer_bytes.assign(NL, 0);
    layer_copies.resize(NL);
    const uint64_t base = reinterpret_cast<uint64_t>(I.ram_pool_dev);
    for (int l = 0; l < NL; ++l) {
      const int e_lo = ep_slice_lo(l), e_hi = ep_slice_hi(l);
      const size_t n_e = static_cast<size_t>(e_hi - e_lo);
      const size_t first = static_cast<size_t>(l) * E + static_cast<size_t>(e_lo);
      if (tier_owner && (tier_owner->blob(l) != static_cast<uint64_t>(I.L[l].blob) || static_cast<uint64_t>(I.L[l].blob) > tier_host_bytes))
        fail("prefill: tier blob differs from layer {} or exceeds the caller staging buffer", l);
      const auto held = std::span<const uint64_t>(vp.data() + first, n_e);
      const auto plan = tier_owner
                            ? pf_host::tier_stream_layer(held, I.L[l].blob, false)
                            : (!I.ram_pool && I.ram_expert_host.size() == vp.size())
                                  ? pf_host::chunked_stream_layer(
                                        held, std::span<const uint8_t* const>(I.ram_expert_host.data() + first, n_e),
                                        I.L[l].blob, false)
                                  : pf_host::stream_layer(held, std::span<const uint64_t>(hp.data() + first, n_e), base,
                                                          I.L[l].blob, false);
      layer_bytes[l] = plan.bytes;
      layer_copies[l] = plan.copies;
      std::copy(plan.offsets.begin(), plan.offsets.end(), soff.begin() + static_cast<std::ptrdiff_t>(first));
      sbuf_bytes = std::max<uint64_t>(sbuf_bytes, static_cast<uint64_t>(plan.bytes));
    }
    d_soff = alloc<int64_t>(soff.size());
    d_stream_vram = alloc<uint64_t>(vp.size());
    VX_CK(cudaMemcpy(d_soff, soff.data(), soff.size() * 8, cudaMemcpyHostToDevice));
    sbuf_bytes = (sbuf_bytes + 255) / 256 * 256;
    if (sbuf_bytes)
      for (int b = 0; b < cfg.bufs; ++b) sbuf.push_back(alloc<uint8_t>(sbuf_bytes));
    ev_ready.resize(cfg.bufs);
    ev_free.resize(cfg.bufs);
    for (int b = 0; b < cfg.bufs; ++b) {
      VX_CK(cudaEventCreateWithFlags(&ev_ready[b], cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&ev_free[b], cudaEventDisableTiming));
    }
    if (tier_owner) for (int h = 0; h < 2; ++h) {
      VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&tier_host[h]), tier_host_bytes, cudaHostAllocDefault));
      VX_CK(cudaEventCreateWithFlags(&tier_host_done[h], cudaEventDisableTiming));
    }
  }
  void refresh_stream() {
    // The serialized engine owner has acquired S3's nested hold. A nonzero VRAM address stays valid until release.
    // Later zero->nonzero publications do not change S4's copy/consumer choice: both use this same snapshot.
    const int NL = static_cast<int>(I.L.size()), E = D.n_expert;
    auto& vp = stream_vram_host;
    auto& soff = stream_offsets_host;
    vp.resize(static_cast<size_t>(NL) * E);
    soff.assign(vp.size(), -1);
    std::vector<uint64_t> hp(vp.size());
    VX_CK(cudaMemcpy(vp.data(), I.d_vram_ptr, vp.size() * 8, cudaMemcpyDeviceToHost));
    if (!tier_owner) VX_CK(cudaMemcpy(hp.data(), I.d_host_ptr, hp.size() * 8, cudaMemcpyDeviceToHost));
    const uint64_t base = reinterpret_cast<uint64_t>(I.ram_pool_dev);
    for (int l = 0; l < NL; ++l) {
      const int e_lo = ep_slice_lo(l), e_hi = ep_slice_hi(l);
      const size_t n_e = static_cast<size_t>(e_hi - e_lo);
      const size_t first = static_cast<size_t>(l) * E + static_cast<size_t>(e_lo);
      const auto held = std::span<const uint64_t>(vp.data() + first, n_e);
      const auto plan = tier_owner
                            ? pf_host::tier_stream_layer(held, I.L[l].blob, true)
                            : (!I.ram_pool && I.ram_expert_host.size() == vp.size())
                                  ? pf_host::chunked_stream_layer(
                                        held, std::span<const uint8_t* const>(I.ram_expert_host.data() + first, n_e),
                                        I.L[l].blob, true)
                                  : pf_host::stream_layer(held, std::span<const uint64_t>(hp.data() + first, n_e), base,
                                                          I.L[l].blob, true);
      if (static_cast<uint64_t>(plan.bytes) > sbuf_bytes) fail("prefill: held stream exceeds its allocated capacity");
      layer_bytes[l] = plan.bytes;
      layer_copies[l] = plan.copies;
      std::copy(plan.offsets.begin(), plan.offsets.end(), soff.begin() + static_cast<std::ptrdiff_t>(first));
    }
    // Upload on the consumer's nonblocking stream. Host sources stay owned through any error/cancel drain.
    // A synchronous legacy-stream H2D alone does not establish this producer/consumer completion boundary.
    VX_CK(cudaMemcpyAsync(d_stream_vram, vp.data(), vp.size() * 8, cudaMemcpyHostToDevice, cs));
    VX_CK(cudaMemcpyAsync(d_soff, soff.data(), soff.size() * 8, cudaMemcpyHostToDevice, cs));
    VX_CK(cudaStreamSynchronize(cs));
  }

  size_t pass_input_cap_bytes(int max_rows, int max_nsub) const {
    auto up = [](size_t v) { return (v + 255) / 256 * 256; };
    const size_t mr = static_cast<size_t>(std::max(1, max_rows));
    const size_t mn = static_cast<size_t>(std::max(1, max_nsub));
    const size_t max_hhv = 1 + 4 * mn + (mr / std::max<size_t>(1, cfg.sel_rows) + static_cast<size_t>(kPfMaxGroups) * mn) +
                           (mr / std::max<size_t>(1, cfg.logit_rows) + 4);
    const size_t o_rows = up(sizeof(exec::WindowHeader) * max_hhv);
    const size_t o_gf = o_rows + up(sizeof(exec::Row) * mr);
    const size_t o_gr = o_gf + up(4 * mr);
    const size_t o_li = o_gr + up(sizeof(PfGroup) * kPfMaxGroups * mn);
    const size_t o_em = o_li + up(4 * mr + 4);
    const size_t o_pl = o_em + up(embd_stride * mr);
    return o_pl + up(ple_stride * mr) + 256;
  }

  void ensure_pass_input(size_t new_bytes) {
    new_bytes = (new_bytes + 255) / 256 * 256;
    if (new_bytes <= in_bytes) return;
    if (I.cfg.sim_vram_applied && I.cfg.card.vram > 0) {
      size_t sim_free = 0, sim_total = 0;
      const cudaError_t info_st = pf_mem_get_info(I, &sim_free, &sim_total);
      const size_t delta = new_bytes - in_bytes;
      if (info_st == cudaSuccess && delta > sim_free)
        throw PfWorkspaceOom(std::format("prefill: simulated VRAM cap exceeded for pass input ({} bytes, free {} bytes)",
                                         new_bytes, sim_free));
    }
    uint8_t* new_h = nullptr;
    uint8_t* new_d = nullptr;
    const cudaError_t eh = cudaHostAlloc(reinterpret_cast<void**>(&new_h), new_bytes, cudaHostAllocDefault);
    if (eh != cudaSuccess) {
      (void)cudaGetLastError();
      if (eh == cudaErrorMemoryAllocation) throw PfWorkspaceOom("prefill workspace: pass input host buffer out of memory");
      VX_CK_ALLOC(eh);
    }
    const cudaError_t ed = cudaMalloc(reinterpret_cast<void**>(&new_d), new_bytes);
    if (ed != cudaSuccess) {
      (void)cudaGetLastError();
      cudaFreeHost(new_h);
      if (ed == cudaErrorMemoryAllocation) throw PfWorkspaceOom("prefill workspace: pass input device buffer out of memory");
      VX_CK_ALLOC(ed);
    }
    if (d_in) VX_CK(cudaFree(d_in));
    if (h_in) VX_CK(cudaFreeHost(h_in));
    ws_bytes += (new_bytes - in_bytes);
    h_in = new_h;
    d_in = new_d;
    in_bytes = new_bytes;
  }

  void alloc_workspace() {
    const size_t s = static_cast<size_t>(S), cells = s * D.n_used;
    const int low = I.L[0].hc_attn.down.nrows, qq = D.q_heads * D.hd, fs = I.L[0].gate_sh.nrows;
    hyper = alloc<float>(static_cast<size_t>(C) * D.HCH);
    if (hch_async_env() && I.last_stage) hsnap = alloc<float>(static_cast<size_t>(C) * D.HCH);
    if (I.last_stage && ::vx::spec::dflash2::enabled() && !::vx::spec::dflash2::tap_dump_enabled()) {
      d2_pf_tap = alloc<uint16_t>(static_cast<size_t>(C) * static_cast<size_t>(::vx::spec::dflash2::kNumTapLayers) *
                                  static_cast<size_t>(D.H));
      d2_pf_tap_rows = C;
    }
    embd_stride = static_cast<size_t>((I.embd_row_bytes + 16 + 15) / 16 * 16);
    ple_stride = (I.d_ple_tab != nullptr)
        ? static_cast<size_t>((I.ple_rows * static_cast<int64_t>(sizeof(int64_t)) + 15) / 16 * 16)
        : static_cast<size_t>((I.ple_rows * I.ple_row_bytes + 16 + 15) / 16 * 16);
    VX_CK(cudaEventCreateWithFlags(&ev_in, cudaEventDisableTiming));
    ensure_pass_input(pass_input_cap_bytes(C, nsub_max));
    if (mtp_batch_env() && (I.last_stage || (I.tp_dense_active && I.le == I.n_model_layers))) {  // VX_S4_MTP_BATCH: last stage or terminal lockstep TP+EP MTP
      mtp_hdr = alloc<exec::WindowHeader>(1);
      const exec::WindowHeader mh{S, 0, 0, 0};
      VX_CK(cudaMemcpy(mtp_hdr, &mh, sizeof(mh), cudaMemcpyHostToDevice));
      // Read the row from mapped host memory so H2D on cs does not wait behind the expert copies on the copy engine
      VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&mtp_xemb_h), embd_stride, cudaHostAllocMapped | cudaHostAllocPortable));
      VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mtp_xemb), mtp_xemb_h, 0));
      VX_CK(cudaEventCreateWithFlags(&mtp_xemb_ev, cudaEventDisableTiming));
      VX_CK(cudaEventRecord(mtp_xemb_ev, cs));
      // Load the batch's kernels eagerly at setup so lazy module loading does not wait behind expert copies at the first view
      cudaFuncAttributes fa{};
      for (const void* f : {reinterpret_cast<const void*>(&::vx::spec::dev::mtp_embed_norm_kernel),
                            reinterpret_cast<const void*>(&::vx::spec::dev::mtp_enorm_kernel),
                            reinterpret_cast<const void*>(&::vx::spec::dev::mtp_hnorm_kernel),
                            reinterpret_cast<const void*>(&::vx::spec::dev::mtp_combine_kernel), reinterpret_cast<const void*>(&embed_kernel),
                            reinterpret_cast<const void*>(&hc_norm_kernel), reinterpret_cast<const void*>(&hc_mix_kernel),
                            reinterpret_cast<const void*>(&pf_mtp_ring_kernel),
                            reinterpret_cast<const void*>(&pf_gdn_save_state_kernel),
                            reinterpret_cast<const void*>(&pf_gdn_gch6_kernel),
                            reinterpret_cast<const void*>(&pf_gdn_gch_compact_kernel),
                            reinterpret_cast<const void*>(&pf_gdn_fallback_loop_kernel),
                            reinterpret_cast<const void*>(&qsa_select_part_topk_kernel),
                            reinterpret_cast<const void*>(&qsa_select_merge_kernel),
                            reinterpret_cast<const void*>(&pf_prep_x_kernel)})
        VX_CK(cudaFuncGetAttributes(&fa, f));
      VX_CK(preload_pf_kv_kernels(I.P.kv_mode));
      pf_preload_gemm_kernels();
    }
    // sub-chunk buffers (normed, mw, sigb always live inside scratch hc_ple union)
    const int ep_tw = std::max(1, I.cfg.ep_world);
    const bool tpep_sp_ws = I.tp_dense_active && pf_tpep_sp_enabled() && ep_tw >= 2 && (D.H % (4 * ep_tw) == 0);
    t320 = alloc<float>(s * low);
    inj = alloc<float>(s * D.HC);
    mixed = alloc<float>(s * D.H);
    ybuf = alloc<float>(s * D.H);
    ybuf_ar[0] = ybuf;
    rlog = alloc<float>(s * D.n_expert);
    shl = alloc<float>(s);
    chosen = alloc<int32_t>(cells);
    wts = alloc<float>(cells);
    sg = alloc<float>(s);
    const bool use_hilo_ws = eff_hilo();
    const size_t kmax_full = static_cast<size_t>(std::max({qq, D.v_heads * D.vd, D.H}));
    const size_t kmax = static_cast<size_t>(std::max<size_t>(D.HCH, kmax_full));
    size_t pa_elems = pf_x_rows(s) * kmax;
    size_t pa_sum_elems = s * kmax / 32;
    pa_hch_cap = static_cast<int>(s);
    if (tpep_sp_ws) {
      const size_t tw = static_cast<size_t>(ep_tw);
      const size_t s_sp = std::max<size_t>(std::max<size_t>(32, static_cast<size_t>(cfg.logit_rows)), (s + tw - 1) / tw + 8);
      pa_elems = std::max(pf_x_rows(s) * kmax_full, pf_x_rows(s_sp) * static_cast<size_t>(D.HCH));
      pa_sum_elems = std::max(s * kmax_full / 32, s_sp * static_cast<size_t>(D.HCH) / 32);
      pa_hch_cap = static_cast<int>(std::min(s, s_sp));
    }
    PA.h = alloc<__half>(pa_elems);  // B-fragment order: whole 8-row blocks (pf_x4)
    PA.l = use_hilo_ws ? alloc<__half>(pa_elems) : nullptr;
    PA.s = alloc<float>(s);
    PA.sum = alloc<float>(pa_sum_elems);
    // rows by expert-run position: the cells plus at most 7 pad positions per local expert
    const bool ep_local_ok = (I.tp_dense_active || I.cfg.ep_world > 1) && I.tp_ep_hi > I.tp_ep_lo && (I.L.empty() || !I.L[0].exp_tp);
    n_ep_local = ep_local_ok ? (I.tp_ep_hi - I.tp_ep_lo) : D.n_expert;
    const size_t cpos = cells + 8 * static_cast<size_t>(n_ep_local);
    cpos_cap = cpos;
    auto all_layers_fitq = [&]() -> bool {
      if (I.L.empty() || (D.H & 127) != 0 || (D.ff & 127) != 0 || D.n_expert <= 0 || D.n_expert > 512) return false;
      for (const auto& lw : I.L) {
        if (!quant::fitq::is_fitq(static_cast<int>(lw.t_gu)) || !quant::fitq::is_fitq(static_cast<int>(lw.t_down))) return false;
        if (lw.slab_gu != static_cast<int64_t>(D.ff) * (lw.slab_gu / D.ff)) return false;
      }
      return true;
    };
    const bool dev_ok = (I.cfg.device >= 0 && I.cfg.device < 64);
    const bool dev_shared_alloc = device_shared();
    const bool gdn_shape_ok = I.P.n_gdn > 0 && D.kd == 128 && D.vd == 128 &&
                              D.k_heads > 0 && D.v_heads > 0 && (D.v_heads % D.k_heads) == 0;
    const bool fitq_model_ok = (s <= 32767) && all_layers_fitq();
    const pf_host::PfArchWsPolicy ws_pol = pf_host::pf_arch_ws_policy(
        I.cfg.card.cc_major, I.cfg.card.cc_minor, use_hilo_ws || pf_repro_or_exact(),
        dev_shared_alloc, fitq_model_ok, gdn_shape_ok);
    fitq_imma_ws_on = dev_ok && ws_pol.fitq_imma_ws && pf_ampere_fitq_imma_env_enabled(I.cfg.device);
    if (!fitq_imma_ws_on) {
      PB.h = alloc<__half>(pf_x_rows(cpos) * D.ff);
      PB.l = use_hilo_ws ? alloc<__half>(pf_x_rows(cpos) * D.ff) : nullptr;
      PB.s = alloc<float>(cpos);
      PB.sum = alloc<float>(cpos * D.ff / 32);
      PG.h = alloc<__half>(pf_x_rows(cpos) * D.H);
      PG.l = use_hilo_ws ? alloc<__half>(pf_x_rows(cpos) * D.H) : nullptr;
      PG.s = alloc<float>(cpos);
      PG.sum = alloc<float>(cpos * D.H / 32);
    }
    auto align256 = [](size_t b) -> size_t { return (b + 255ull) & ~255ull; };
    if (dev_ok && ws_pol.q8_imma_ws) {
      // Reuse PA.h (67.1 MiB at s=4096, kmax=8192) which is unused when native Ampere dense kernels skip prep_dense().
      // Saves 37.75 MiB VRAM AND gives 2x headroom so FP16 X (2B/elem) and acquire_x_f16 succeed at K=8192!
      const size_t q8_x_bytes = align256(s * kmax) + align256(s * (kmax >> 5) * sizeof(float)) + 4096ull;
      const size_t pa_h_bytes = pa_elems * sizeof(__half);
      if (PA.h && pa_h_bytes >= q8_x_bytes) {
        q8_imma_ws = nullptr;
        ext_q8_ws.base = PA.h;
        ext_q8_ws.bytes = pa_h_bytes;
        ext_q8_aliases_pa = true;
      } else {
        const size_t alloc_b = std::max<size_t>(q8_x_bytes, align256(s * kmax * sizeof(__half)) + size_t{4096});
        q8_imma_ws = alloc<uint8_t>(alloc_b);
        ext_q8_ws.base = q8_imma_ws;
        ext_q8_ws.bytes = alloc_b;
        ext_q8_aliases_pa = false;
      }
    }
    // scratch union: hc_ple (normed+mw+sigb), gdn (with Ampere GDN ws & ob2 alias), qsa, moe (with FITQ IMMA ws)
    size_t gdn = 0, qsa = 0, moe = 0, hc_ple = 0;
    auto carve = [&](size_t& tot, size_t n) {
      const size_t o = tot;
      tot += align256(n * 4);
      return o;
    };
    auto carve_bytes = [&](size_t& tot, size_t b) {
      const size_t o = tot;
      tot += align256(b);
      return o;
    };
    const size_t o_normed = carve(hc_ple, s * D.HCH);
    const size_t norm_end = hc_ple;
    const size_t o_mw = carve(hc_ple, s * D.HCH);
    const size_t o_sig = carve(hc_ple, s * D.HC);

    // GDN scratch: zb/aa/ab stay live; conv_out dies after recurrence so ob2 aliases it;
    // qkvb dies after conv+hist so Ampere GDN workspace + ob share the tail slot after conv_out.
    const size_t o_z = carve(gdn, s * D.v_heads * D.vd);
    const size_t o_aa = carve(gdn, s * D.v_heads);
    const size_t o_ab = carve(gdn, s * D.v_heads);
    const size_t o_co = carve(gdn, s * D.conv_dim);
    const size_t o_ob2 = (static_cast<size_t>(D.v_heads) * static_cast<size_t>(D.vd) <= static_cast<size_t>(D.conv_dim))
                             ? o_co
                             : carve(gdn, s * D.v_heads * D.vd);
    const size_t gdn_tail = gdn;
    const size_t o_qkv = gdn_tail;
    const size_t qkv_end = gdn_tail + align256(s * D.conv_dim * 4);
    size_t gdn_amp_off = gdn_tail;
    size_t gdn_amp_sz = 0;
    if (dev_ok && ws_pol.gdn_amp_ws) {
      const size_t nch = (s + 31) / 32;
      gdn_amp_sz = align256(static_cast<size_t>(D.v_heads) * nch * 4096ull * sizeof(__half)) +
                   align256(static_cast<size_t>(D.v_heads) * nch * 4096ull * sizeof(__half)) +
                   align256(static_cast<size_t>(D.v_heads) * nch * 1024ull * sizeof(__half)) +
                   align256(static_cast<size_t>(D.k_heads) * nch * 4096ull * sizeof(__half)) +
                   align256(static_cast<size_t>(D.k_heads) * nch * 4096ull * sizeof(__half)) +
                   align256(static_cast<size_t>(D.v_heads) * nch * 68ull * sizeof(float));
    }
    const size_t o_ob = gdn_tail + align256(gdn_amp_sz);
    const size_t rec_end = o_ob + align256(s * D.v_heads * D.vd * 4);
    gdn = std::max(qkv_end, rec_end);

    const size_t o_qg = carve(qsa, s * qq * 2), o_kb = carve(qsa, s * D.kv_heads * D.hd), o_vb = carve(qsa, s * D.kv_heads * D.hd),
                 o_iq = carve(qsa, s * D.ix_heads * D.ix_dim), o_rk = carve(qsa, s * D.ix_dim), o_qo = carve(qsa, s * qq),
                 o_io = carve(qsa, s * D.ix_heads * D.ix_dim), o_att = carve(qsa, s * qq);

    size_t o_g = 0, o_u = 0, o_h = 0, o_gs = 0, o_us = 0, o_hs = 0, o_ds = 0;
    size_t o_imma_xq = 0, o_imma_hq = 0, o_imma_y = 0, o_imma_inv = 0, o_imma_ch = 0, o_imma_meta = 0;
    size_t imma_xq_b = 0, imma_hq_b = 0, imma_y_e = 0, imma_inv_e = 0;
    int imma_ch_cap = 0;
    if (fitq_imma_ws_on) {
      // Temp region [0 .. moe_tmp): FITQ IMMA (xq+hq) and Shared Expert (gs+us+hs) have disjoint lifetimes
      // and both die before combine_hc_norm writes normed at [0 .. norm_end).
      size_t t_imma = 0;
      imma_xq_b = s * static_cast<size_t>(D.H >> 7) * 144ull;
      imma_hq_b = cpos * static_cast<size_t>(D.ff >> 7) * 144ull;
      o_imma_xq = carve_bytes(t_imma, imma_xq_b);
      o_imma_hq = carve_bytes(t_imma, imma_hq_b);
      size_t t_sh = 0;
      o_gs = carve(t_sh, s * fs);
      o_us = carve(t_sh, s * fs);
      o_hs = carve(t_sh, s * fs);
      moe = std::max({t_imma, t_sh, norm_end});
      // Persistent-through-combine region (>= norm_end): y_f16, ds, inv_pos, chunks, meta never overlap normed!
      imma_y_e = cpos * static_cast<size_t>(D.H);
      imma_inv_e = cells;
      imma_ch_cap = std::max(64, static_cast<int>((cpos + 63) / 64) + n_ep_local + 16);
      o_imma_y = carve_bytes(moe, imma_y_e * sizeof(__half));
      o_ds = carve(moe, s * D.H);
      o_imma_inv = carve_bytes(moe, imma_inv_e * sizeof(int32_t));
      o_imma_ch = carve_bytes(moe, static_cast<size_t>(imma_ch_cap) * 16ull);
      o_imma_meta = carve_bytes(moe, 16ull * sizeof(int32_t));
    } else {
      o_g = carve(moe, cpos * D.ff);
      o_u = carve(moe, cpos * D.ff);
      o_h = o_g;
      o_gs = carve(moe, s * fs);
      o_us = carve(moe, s * fs);
      o_hs = carve(moe, s * fs);
      moe = std::max(moe, norm_end);  // ensure ds never overlaps normed during combine_hc_norm
      o_ds = carve(moe, s * D.H);
    }

    scratch = alloc<uint8_t>(std::max({gdn, qsa, moe, hc_ple}));
    auto at = [&](size_t o) { return reinterpret_cast<float*>(scratch + o); };
    normed = at(o_normed);
    mw = at(o_mw);
    sigb = at(o_sig);
    qkvb = at(o_qkv), zb = at(o_z), ab_a = at(o_aa), ab_b = at(o_ab), conv_out = at(o_co), ob = at(o_ob), ob2 = at(o_ob2);
    qg = at(o_qg), kb = at(o_kb), vb = at(o_vb), iqb = at(o_iq), rkb = at(o_rk), q_out = at(o_qo), iq_out = at(o_io), att = at(o_att);
    gbuf = fitq_imma_ws_on ? nullptr : at(o_g);
    ubuf = fitq_imma_ws_on ? nullptr : at(o_u);
    hbuf = fitq_imma_ws_on ? nullptr : at(o_h);
    gs = at(o_gs), us = at(o_us), hs = at(o_hs), ds = at(o_ds);
    if (gdn_amp_sz > 0) {
      ext_gdn_ws.base = scratch + gdn_amp_off;
      ext_gdn_ws.bytes = gdn_amp_sz;
    }
    if (fitq_imma_ws_on) {
      ext_fitq_ws.xq = scratch + o_imma_xq;
      ext_fitq_ws.xq_bytes = imma_xq_b;
      ext_fitq_ws.hq = scratch + o_imma_hq;
      ext_fitq_ws.hq_bytes = imma_hq_b;
      ext_fitq_ws.y_f16 = reinterpret_cast<__half*>(scratch + o_imma_y);
      ext_fitq_ws.y_elems = imma_y_e;
      ext_fitq_ws.inv_pos = reinterpret_cast<int32_t*>(scratch + o_imma_inv);
      ext_fitq_ws.inv_elems = imma_inv_e;
      ext_fitq_ws.chunks = scratch + o_imma_ch;
      ext_fitq_ws.chunks_cap = imma_ch_cap;
      ext_fitq_ws.meta = reinterpret_cast<int32_t*>(scratch + o_imma_meta);
    }
    // the fixed-point sums start at zero and every combine clears them, so they live outside the scratch union
    // (omitted on single-GPU FITQ IMMA where combine reads y_f16 directly)
    if (!fitq_imma_ws_on || I.tp_dense_active || I.cfg.ep_world > 1) {
      yfx = alloc<unsigned long long>(s * D.H);
    }
    // indexer
    scores = alloc<float>(static_cast<size_t>(cfg.sel_rows) * D.max_blocks);
    sel = alloc<int32_t>(static_cast<size_t>(cfg.sel_rows) * I.sel_stride);
    n_sel = alloc<int32_t>(cfg.sel_rows);
    if (cfg.idx_tc) {
      ist.max_blocks = D.max_blocks;
      ist.n_qsa = I.n_qsa;
      const size_t nstore = I.reqs.size() * static_cast<size_t>(I.n_qsa) * D.max_blocks;
      ist.p16 = alloc<__half>(nstore * 128);
      ist.pn = alloc<float>(nstore);
      q16 = alloc<__half>(static_cast<size_t>(cfg.sel_rows) * 512);
      qn = alloc<float>(cfg.sel_rows);
      tlo = alloc<float>(cfg.sel_rows);
      samp_stride = D.max_blocks / kIdxStride + 32;
      samp = alloc<float>(static_cast<size_t>(cfg.sel_rows) * samp_stride);
      icnt = alloc<int32_t>(cfg.sel_rows);
      ineed = alloc<int32_t>(cfg.sel_rows);
      cand = alloc<int2>(static_cast<size_t>(cfg.sel_rows) * kIdxCap);
      iflag = alloc<unsigned>(2);
    }
    // MoE plan
    cnt = alloc<int32_t>(D.n_expert);
    off = alloc<int32_t>(D.n_expert);
    fill = alloc<int32_t>(D.n_expert);
    order = alloc<int32_t>(cpos);
    VX_CK(cudaMemset(order, 0xff, cpos * 4));  // -1: positions never written read as pads
    max_tiles = static_cast<int>((cells + kPfTok - 1) / kPfTok) + n_ep_local;
    tiles = alloc<PfTile>(max_tiles);
    n_tiles = alloc<int32_t>(8);  // [0]=tiles, [1]=npos, [2..7]=reserved for Stage 2 small-M buckets
    eptr = alloc<uint64_t>(D.n_expert);
    d_route = alloc<unsigned long long>(I.L.size() * static_cast<size_t>(D.n_expert));
    d_flags = alloc<unsigned int>(2);
    d_gch_fallbacks = d_flags + 1;
    if (I.P.n_gdn > 0) {
      gdn_state_bak = alloc<float>(I.reqs.size() * static_cast<size_t>(D.v_heads) * D.kd * D.vd);
      gch_flag = alloc<unsigned int>(1);
    }
    if (I.tp_dense_active || I.cfg.ep_world > 1) {
      const int tw = std::max(1, I.cfg.ep_world);
      ybuf_ar[1] = alloc<float>(s * D.H);
      if (I.tp_dense_active && D.H % (4 * tw) == 0) {
        rbuf_ar[0] = alloc<float>(s * static_cast<size_t>(D.H / tw));
        rbuf_ar[1] = alloc<float>(s * static_cast<size_t>(D.H / tw));
      }
      tpep_flag = alloc<uint64_t>(4ull * static_cast<size_t>(tw) * kPfTpFlagStride64);
      tpep_lflag = alloc<uint64_t>(2ull * static_cast<size_t>(tw) * kPfTpFlagStride64);
      tpep_timeout = alloc<unsigned long long>(1);
    }
    // head
    lhyper = alloc<float>(static_cast<size_t>(cfg.logit_rows) * D.HCH);
    const bool has_head_here = I.last_stage || (I.tp_dense_active && I.le == I.n_model_layers && I.head.nrows > 0);
    const size_t logits_cols = !has_head_here
                                   ? 1u
                                   : ((I.tp_dense_active && !I.last_stage) ? static_cast<size_t>(I.head.nrows)
                                                                           : static_cast<size_t>(D.vocab));
    logits = alloc<float>(static_cast<size_t>(cfg.logit_rows) * logits_cols);
    am_v = alloc<float>(static_cast<size_t>(cfg.logit_rows) * Engine::Impl::kArgmaxParts);
    am_i = alloc<int32_t>(static_cast<size_t>(cfg.logit_rows) * Engine::Impl::kArgmaxParts);
    d_next = alloc<int32_t>(cfg.logit_rows);
    VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&h_next), cfg.logit_rows * sizeof(int32_t), cudaHostAllocDefault));
    max_stamps = (static_cast<int>(I.L.size()) * nsub_max * kStampsPerSub + 16) * 64;  // up to 64 passes
    d_stamps = alloc<unsigned long long>(static_cast<size_t>(max_stamps));
    if (cfg.workspace_gb >= 0 && static_cast<double>(ws_bytes) > cfg.workspace_gb * 1e9)
      fail("prefill: workspace {:.2f} GB exceeds the cap {:.2f} GB", ws_bytes / 1e9, cfg.workspace_gb);
  }

  int pa_hch_cap = 0;

  // PLE n-gram table rows of position `token_pos` (stored at `hist[hist_idx]`), the last EOS strictly before it given: the hashing
  // of Engine::Impl::ple_rows_for (ref: ple), with the position explicit so rows of a pass can be filled in parallel
  void ple_row_ids(const std::vector<int32_t>& hist, int hist_idx, int token_pos, int last_eos, int64_t* ids) const {
    if (I.ple_ngram > 8) fail("prefill: ple_ngram {} exceeds 8", I.ple_ngram);
    const int seg_len = token_pos - (last_eos + 1);
    int64_t shifted[8];
    for (int s = 0; s < I.ple_ngram; ++s)
      shifted[s] = (seg_len >= s && hist_idx >= s && hist_idx - s < static_cast<int>(hist.size()))
                       ? hist[static_cast<size_t>(hist_idx - s)]
                       : I.eos;
    int head_i = 0;
    for (int n = 2; n <= I.ple_ngram; ++n) {
      uint64_t m = static_cast<uint64_t>(shifted[0]) * static_cast<uint64_t>(I.ple_mult[0]);
      for (int k = 1; k < n; ++k) m ^= static_cast<uint64_t>(shifted[k]) * static_cast<uint64_t>(I.ple_mult[k]);
      for (int h = 0; h < I.ple_heads_per; ++h, ++head_i) {
        const int64_t mod = I.ple_sizes[head_i];
        int64_t r = static_cast<int64_t>(m) % mod;
        if (r < 0) r += mod;
        ids[head_i] = r + I.ple_off[head_i];
      }
    }
  }

  // ---- launch helpers ----------------------------------------------------------------------------------------------
  bool eff_hilo() const {
    if (!cfg.hilo) return false;
    if (I.cfg.card.cc_major < 7 && I.cfg.sel.mode == Mode::Default && !I.cfg.sel.require_batch_invariance) {
      const char* s = std::getenv("VX_PF_SM61_HILO");
      const bool sm61_hilo = !s || !*s || std::atoi(s) != 0;
      if (!sm61_hilo) return false;
    }
    return true;
  }
  int fast_fp32_math() const {
    return (I.cfg.sel.mode == Mode::Default && !I.cfg.sel.require_batch_invariance && kern::fast_fp32_math_env_on()) ? 1 : 0;
  }
  bool pf_f32_tc_active() const {
    const char* s = std::getenv("VX_PF_F32_TC");
    if (!s || !*s || std::atoi(s) == 0) return false;
    if (I.cfg.sel.mode != Mode::Default || I.cfg.sel.require_batch_invariance) return false;
    for (const auto& d : I.cfg.sel.disable) {
      if (d == "pf_f32_tc" || d == "pf-f32-tc") return false;
    }
    const Entry* e = I.reg.find("pf_gemm_hilo", T_F32, 1, I.cfg.card, I.cfg.sel);
    return e && e->impl == "tc22";
  }
  void release_pa_ext_ws() {
    if (ext_q8_aliases_pa && pa_prepped_live) {
      pa_prepped_live = false;
      if (!device_shared()) pf_ampere_q8_imma_set_ext_protected(I.cfg.device, false);
    }
  }
  void prep(const float* x, int64_t ldx, int K, int n, PrepBuf& pb, int hilo_override = -1) {
    if (K % 32) fail("prefill: GEMM input width {} not a multiple of 32", K);
    pf_tpep_cublas_invalidate_x(I.cfg.device);
    pb.raw_x = x;
    pb.raw_ldx = ldx;
    if (pb.h == PA.h) {
      pf_tpep_cublas_invalidate_x(I.cfg.device);
      if (ext_q8_aliases_pa) {
        pa_prepped_live = true;
        if (!device_shared()) pf_ampere_q8_imma_set_ext_protected(I.cfg.device, true);
      }
    }
    const bool need_lo = hilo_override >= 0 ? (hilo_override != 0) : eff_hilo();
    pf_prep_x_kernel<<<n, 256, 0, cs>>>(x, ldx, K, n, pb.h, need_lo ? pb.l : nullptr, pb.s, pb.sum);
    VX_CK(cudaGetLastError());
  }
  bool pf_repro_or_exact() const {
    return I.cfg.sel.mode != Mode::Default || I.cfg.sel.require_batch_invariance;
  }
  bool device_shared() const {
    return I.cfg.shared_device || pf_tpep_device_shared(I.cfg.device);
  }
  bool pf_fast_sm70() const {
    return I.cfg.card.cc_major >= 7 && I.cfg.sel.mode == Mode::Default &&
           !I.cfg.sel.require_batch_invariance && !I.cfg.sel.verify;
  }
  bool w_native_dense_ok(const W& w, bool is_hc_up = false) const {
    if (!w.d || w.nrows <= 0 || w.ncols <= 0 || (w.ncols & 31) != 0) return false;
    const auto addr = reinterpret_cast<uintptr_t>(w.d);
    if (w.hc_q8s) {
      if ((addr & 15u) != 0 || (w.row_bytes & 15) != 0) return false;
      if (!is_hc_up)
        return ((w.ncols & 255) == 0) && (w.row_bytes >= static_cast<int64_t>(w.ncols >> 8) * 272);
      return ((w.ncols & 63) == 0) && w.ncols <= 320 &&
             (w.row_bytes >= static_cast<int64_t>(w.ncols) + static_cast<int64_t>(w.ncols >> 5) * 2);
    }
    if (w.type == T_Q8_0)
      return ((addr & 1u) == 0) && ((w.row_bytes & 1) == 0) &&
             (w.row_bytes >= static_cast<int64_t>(w.ncols >> 5) * 34);
    if (w.type == T_BF16 || w.type == T_F16)
      return ((addr & 15u) == 0) && ((w.row_bytes & 15) == 0) &&
             (w.row_bytes >= static_cast<int64_t>(w.ncols) * 2);
    return false;
  }
  bool w_cublas_dense_ok(const W& w) const {
    if (!w.d || w.nrows <= 0 || w.ncols <= 0 || (w.ncols & 31) != 0) return false;
    return w.hc_q8s || pf_tpep_cublas_fmt_supported(w.type);
  }
  bool w_native_or_f32_ok(const W& w) const {
    return w_native_dense_ok(w) || (w.type == T_F32 && !pf_f32_tc_active());
  }
  bool w_cublas_or_f32_ok(const W& w) const {
    return w_cublas_dense_ok(w) || (w.type == T_F32 && !pf_f32_tc_active());
  }
  bool prep_dense(const float* x, int64_t ldx, int K, int n, PrepBuf& pb, size_t max_w_elems,
                  bool all_native_ok, bool all_cublas_ok, bool preserve_ag_x = false) {
    if (K % 32) fail("prefill: GEMM input width {} not a multiple of 32", K);
    if (pb.h == PA.h) release_pa_ext_ws();
    if (!preserve_ag_x) pf_tpep_cublas_invalidate_x(I.cfg.device);
    if ((ldx & 3) == 0 && !device_shared() &&
        ((tpep && I.cfg.card.cc_major >= 7 && !pf_repro_or_exact()) || pf_fast_sm70()) &&
        pf_tpep_can_skip_prep_dense_ex(I.cfg.device, eff_hilo(), n, K, max_w_elems,
                                       all_native_ok, all_cublas_ok, cs)) {
      pb.raw_x = x;
      pb.raw_ldx = ldx;
      return true;
    }
    prep(x, ldx, K, n, pb);
    return false;
  }
  PfGemmArgs args(const W& w, const PrepBuf& pb) const {
    PfGemmArgs a;
    a.w = w.d;
    a.row_bytes = w.row_bytes;
    a.M = w.nrows;
    a.K = w.ncols;
    a.raw_x = pb.raw_x;
    a.raw_ldx = pb.raw_ldx;
    a.xh = pb.h, a.xl = pb.l, a.xs = pb.s, a.xsum = pb.sum;
    a.hilo = eff_hilo() ? 1 : 0;
    a.exact_f32 = pf_f32_tc_active() ? 0 : 1;
    a.sm61_dp4a = pf_repro_or_exact() ? 0 : -1;
    a.flags = d_flags;
    return a;
  }
  void gemm(const W& w, const PrepBuf& pb, int n, float* y, int ldy, int epi = EPI_NONE) {
    const bool has_lora = (w.lora_slot >= 0 && pb.raw_x != nullptr);
    PfGemmArgs a = args(w, pb);
    a.n_tok = n;
    a.y = y;
    a.ldy = ldy;
    a.epi = has_lora ? EPI_NONE : epi;
    const dim3 grid(static_cast<unsigned>((w.nrows + kPfRows - 1) / kPfRows), static_cast<unsigned>((n + kPfTok - 1) / kPfTok));
    if (w.hc_q8s) {
      pf_launch_hc_q8s(a, w.nrows > w.ncols, grid, cs);
    } else {
      pf_launch(w.type, a, grid, cs);
    }
    if (has_lora) {
      I.apply_lora_on_stream(w.lora_slot, pb.raw_x, static_cast<int>(pb.raw_ldx), y, ldy, n, cs);
      if (epi != EPI_NONE) {
        I.apply_deferred_epi_on_stream(nullptr, y, w.nrows, ldy, n, epi, cs);
      }
    }
  }
  // 7 stamps per (layer, sub-chunk): start | PLE | HC attn | attention + inject | HC ffn + router + plan | experts |
  // shared + combine
  static constexpr int kStampsPerSub = 7;
  void stamp(int& k) {
    if (!cfg.timing) return;
    if (k >= max_stamps) return;
    stamp_kernel<<<1, 1, 0, cs>>>(d_stamps, k++);
  }

  struct Sub {           // one sub-chunk of a pass
    int r0 = 0, n = 0;   // rows [r0, r0 + n) of the pass
    int ng = 0;          // groups
    bool far = false;    // FAR v2: every row in this sub-chunk is >= far_keep before the request end
    bool very_far = false;  // FAR v2: every row in this sub-chunk is >= far_keep2 before the request end (64K+)
    int ffn_r0 = 0, ffn_n = 0;  // active rows on terminal layer when !has_hch_consumer
    std::vector<PfGroup> groups;
  };
  struct SelBlock {      // indexer row block: rows [r0, r0 + n) of the pass (one group), largest block count
    int r0 = 0, n = 0, nb = 0, hdr = 0, req = 0;
  };

  bool can_hc_f16_io(const HcW& h, int n) const {
    if (h.up.lora_slot >= 0 || h.down.lora_slot >= 0 || (h.has_inject && h.inject.lora_slot >= 0)) return false;
    if (pf_repro_or_exact() || eff_hilo() || dbg || n < 16 || (D.H & 3) != 0 || (D.HCH & 31) != 0) return false;
    if (pa_hch_cap > 0 && n > pa_hch_cap) return false;
    if (!h.down.hc_q8s || !h.up.hc_q8s || (h.up.ncols & 31) != 0) return false;
    if (device_shared()) return false;
    if (!((tpep && I.cfg.card.cc_major >= 7) || pf_fast_sm70())) return false;
    const bool down_native = w_native_dense_ok(h.down, false) && (!h.has_inject || w_native_dense_ok(h.inject, false));
    const bool up_native = w_native_dense_ok(h.up, true);
    const bool all_cublas = w_cublas_dense_ok(h.down) && w_cublas_dense_ok(h.up) &&
                            (!h.has_inject || w_cublas_dense_ok(h.inject));
    const size_t w_max = std::max({
        static_cast<size_t>(h.down.nrows) * static_cast<size_t>(h.down.ncols),
        static_cast<size_t>(h.up.nrows) * static_cast<size_t>(h.up.ncols),
        h.has_inject ? static_cast<size_t>(h.inject.nrows) * static_cast<size_t>(h.inject.ncols) : size_t(0)});
    return pf_tpep_can_hc_f16_io(I.cfg.device, n, D.HCH, h.up.ncols, w_max,
                                 down_native, up_native, all_cublas, cs);
  }
  // HC mixing of rows [0, n) of `hy` (one sub-chunk) into `mixed` (and `inj` with an inject matrix)
  void hc_mix(const HcW& h, const exec::WindowHeader* hdr, const float* hy, int n,
              bool skip_norm = false, bool norm_is_f16 = false) {
    const bool fast_glue = !pf_repro_or_exact() && ((D.H & 3) == 0);
    const bool want_xhi = fast_glue && !eff_hilo();
    const bool down_native = w_native_dense_ok(h.down, false) && (!h.has_inject || w_native_dense_ok(h.inject, false));
    const bool down_cublas = w_cublas_dense_ok(h.down) && (!h.has_inject || w_cublas_dense_ok(h.inject));
    const size_t w_down_max = std::max(
        static_cast<size_t>(h.down.nrows) * static_cast<size_t>(h.down.ncols),
        h.has_inject ? static_cast<size_t>(h.inject.nrows) * static_cast<size_t>(h.inject.ncols) : size_t(0));
    const int step = (pa_hch_cap > 0 && n > pa_hch_cap) ? pa_hch_cap : n;
    const bool use_f16_io = skip_norm ? norm_is_f16 : (want_xhi && (step == n) && can_hc_f16_io(h, n));
    release_pa_ext_ws();
    if (!skip_norm) {
      if (fast_glue) {
        pf_hc_norm_f16_fused(I.cfg.device, hdr, hy, h.norm, D, n, normed, want_xhi && (step == n), cs, use_f16_io);
      } else {
        hc_norm_kernel<<<dim3(D.HC, n), 256, 0, cs>>>(hdr, hy, h.norm, D, normed);
        VX_CK(cudaGetLastError());
      }
    } else if (norm_is_f16 && want_xhi && (step == n)) {
      pf_tpep_rebind_normed_f16(I.cfg.device, normed, D.HCH, n, cs);
    }
    for (int off = 0; off < n; off += step) {
      const int m = std::min(step, n - off);
      const bool keep_norm_xhi = want_xhi && (step == n) && (off == 0);
      prep_dense(normed + static_cast<size_t>(off) * D.HCH, D.HCH, D.HCH, m, PA, w_down_max,
                 down_native, down_cublas, keep_norm_xhi);
      gemm(h.down, PA, m, t320 + static_cast<size_t>(off) * h.down.nrows, h.down.nrows, EPI_SILU_DIV4);
      if (h.has_inject) gemm(h.inject, PA, m, inj + static_cast<size_t>(off) * D.HC, D.HC, EPI_2SIGMOID_DIV4);
    }
    const bool up_native = w_native_dense_ok(h.up, true);
    const bool up_cublas = w_cublas_dense_ok(h.up);
    prep_dense(t320, h.down.nrows, h.down.nrows, n, PA,
               static_cast<size_t>(h.up.nrows) * static_cast<size_t>(h.up.ncols), up_native, up_cublas);
    bool fused_up_mix = false;
    if (fast_glue && use_f16_io && h.up.hc_q8s && D.HC == 4 && (D.H & 31) == 0) {
      PfGemmArgs a_up = args(h.up, PA);
      a_up.n_tok = n;
      a_up.ldy = D.HCH;
      fused_up_mix = pf_hc_up_mix_q8s_f16_fused(
          I.cfg.device, hdr, a_up, reinterpret_cast<const __half*>(normed), D, mixed, cs);
    }
    if (!fused_up_mix) {
      bool mw_is_f16 = false;
      if (use_f16_io && h.up.hc_q8s) {
        PfGemmArgs a_up = args(h.up, PA);
        a_up.n_tok = n;
        a_up.ldy = D.HCH;
        mw_is_f16 = pf_hc_up_q8s_f16_out(I.cfg.device, a_up, reinterpret_cast<__half*>(mw), cs);
        if (!mw_is_f16) fail("prefill: hc_up_q8s_f16_out failed after can_hc_f16_io succeeded");
      } else {
        gemm(h.up, PA, n, mw, D.HCH);
      }
      release_pa_ext_ws();
      if (fast_glue) {
        pf_hc_mix_f16_fused(I.cfg.device, hdr, mw, normed, D, n, mixed, want_xhi, cs, mw_is_f16 && use_f16_io);
      } else {
        hc_mix_kernel<<<dim3((D.H + 255) / 256, n), 256, 0, cs>>>(hdr, mw, normed, D, mixed);
        VX_CK(cudaGetLastError());
      }
    }
  }
  // Sequence-Parallel HC mixing for TP+EP rank slice [0, n_loc) -> wire_out (and optional fp32_loc_out)
  void hc_mix_sp(const HcW& h, const exec::WindowHeader* hdr, const float* hy_loc, int n_loc,
                 float* wire_out, float* fp32_loc_out) {
    const bool fast_glue = !pf_repro_or_exact() && ((D.H & 3) == 0);
    const bool want_xhi = fast_glue && !eff_hilo();
    release_pa_ext_ws();
    if (fast_glue) {
      pf_hc_norm_f16_fused(I.cfg.device, hdr, hy_loc, h.norm, D, n_loc, normed, want_xhi, cs);
    } else {
      hc_norm_kernel<<<dim3(D.HC, n_loc), 256, 0, cs>>>(hdr, hy_loc, h.norm, D, normed);
      VX_CK(cudaGetLastError());
    }
    const bool down_native = w_native_dense_ok(h.down, false) && (!h.has_inject || w_native_dense_ok(h.inject, false));
    const bool down_cublas = w_cublas_dense_ok(h.down) && (!h.has_inject || w_cublas_dense_ok(h.inject));
    const size_t w_down_max = std::max(
        static_cast<size_t>(h.down.nrows) * static_cast<size_t>(h.down.ncols),
        h.has_inject ? static_cast<size_t>(h.inject.nrows) * static_cast<size_t>(h.inject.ncols) : size_t(0));
    prep_dense(normed, D.HCH, D.HCH, n_loc, PA, w_down_max, down_native, down_cublas, want_xhi);
    gemm(h.down, PA, n_loc, t320, h.down.nrows, EPI_SILU_DIV4);
    if (h.has_inject) gemm(h.inject, PA, n_loc, inj, D.HC, EPI_2SIGMOID_DIV4);
    const bool up_native = w_native_dense_ok(h.up, true);
    const bool up_cublas = w_cublas_dense_ok(h.up);
    prep_dense(t320, h.down.nrows, h.down.nrows, n_loc, PA,
               static_cast<size_t>(h.up.nrows) * static_cast<size_t>(h.up.ncols), up_native, up_cublas);
    gemm(h.up, PA, n_loc, mw, D.HCH);
    pf_tpep_hc_mix_sp(mw, normed, D, n_loc, wire_out, fp32_loc_out, eff_hilo(), cs);
  }

  // ---- one pass ----------------------------------------------------------------------------------------------------
  struct Piece {  // a request's rows in a pass
    int ri = 0;    // index into the run's request list
    int t0 = 0, n = 0;
  };

  // ---- a run: requests packed into passes, kept as a resumable state ---------------------------------------------------
  // run_begin() validates and packs; run_advance(k) enqueues the next k layers (a pass's host input and embedding before
  // its first layer, its head after its last) and, with wait, returns once they ran, so the GPU is free for other windows
  // until the next call (V100 cannot preempt a running kernel: layer boundaries are the yield points); run_finish()
  // collects the results. run() = begin + advance(all) + finish enqueues exactly what one call did before.
  struct Run {
    std::vector<PfRequest>* reqs = nullptr;
    std::vector<PfDecodeRow>* dec = nullptr;
    bool advance = true;  // update the requests' position / history (direct API); false = engine hook v1 window
    bool failed = false, ride_collected = false, fast_cublas_on = false;
    struct Saved {
      int req, pos;
      size_t hist;
      int last_eos;
    };
    std::vector<Saved> saved;
    PfTimes T;
    double t_start = 0, host_s = 0;
    double hch_host_s = 0;                 // VX_PF_TIMES: host time inside HCH consumer callbacks (S2's MTP ingestion)
    uint64_t hch_calls = 0, hch_rows = 0;  //   their count and the rows they took
    // VX_S4_MTP_BATCH: views run by mtp_batch_view, their rows (ingested / left pending), sub-chunks, GPU spans
    uint64_t mtp_views = 0, mtp_rows = 0, mtp_known = 0, mtp_blocks = 0;
    std::vector<cudaEvent_t> mtp_ev;  // [view]: start, end on cs
    std::vector<cudaEvent_t> idx_ev;  // [sub-chunk QSA]: start, end of pf_idx on cs
    double t_logits = 0;  // the last pass's head logits are on the host (since t_start)
    bool ahead = false;                    // VX_PF_PREP_AHEAD in this advance() call (it runs every layer left)
    int pre_passes = 0;                    //   passes whose rows came from the helper
    double tier_read_s = 0;
    uint64_t tier_batches = 0, tier_read_bytes = 0;
    uint64_t prev_gch_fb = 0;
    tier::TierStats tier_start;
    int CR = 0, SR = 0, NL = 0, total_layers = 0, dR = 0, stamp_i = 0;
    std::vector<StepRow> drows_h;  // decode rows riding on the first pass
    std::vector<std::vector<Piece>> passes;
    std::vector<cudaEvent_t> evc0, evc1, evw0, evw1;  // per (pass, layer): copy start / end, compute wait start / end
    std::vector<cudaEvent_t> evl, evp;                // per (pass, layer): layer end; per pass: first layer start
    cudaEvent_t ev_gpu0 = nullptr, ev_gpu1 = nullptr;
    size_t pi = 0;  // cursor: pass, next layer
    int l = 0;
    bool in_pass = false;
    // the pass being read
    int rows = 0, nsub = 0, lhdr0 = 0, lffn_hdr0 = 0;
    bool last_dead_opt = false;
    bool any_d2_taps = false;
    bool d2_tap_attn_mix = false;
    std::array<int, 5> d2_tap_layers = {5, 15, 25, 35, 45};
    bool prev_moe_fused_norm = false;
    bool prev_moe_norm_f16 = false;
    std::vector<int> piece_first;
    std::vector<exec::Row> hrv;
    std::vector<Sub> subs;
    std::vector<uint8_t> sp_dirty;
    std::vector<SelBlock> selb;
    std::vector<int32_t> lrows;
    bool ride = false;
    cudaStream_t saved_st = nullptr;
    const exec::WindowHeader* dh = nullptr;
    const exec::Row* drows_d = nullptr;
    const int32_t* dgf = nullptr;
    const PfGroup* dgr = nullptr;
    const int32_t* dli = nullptr;
    // Multimodal vision injection + 3D interleaved M-RoPE temporary device state (allocated only when vision_spans present)
    bool has_vision = false;
    int vis_req_idx = -1;
    int vis_req_slot = -1;
    int32_t vis_mrope_delta = 0;
    int vis_device = -1;
    Pools* vis_owner_pools = nullptr;
    float* d_vis_emb = nullptr;
    int32_t* d_vis_idx = nullptr;
    int32_t* d_mtp_vis_idx = nullptr;
    int32_t* d_mrope_pos = nullptr;
    std::vector<int32_t> vis_tok_idx;
    std::vector<int32_t> h_vis_idx;
    std::vector<int32_t> h_mtp_vis_idx;
    void cleanup_vision() noexcept {
      if (vis_owner_pools) {
        vis_owner_pools->mrope_pos = nullptr;
        vis_owner_pools->mrope_req = -1;
        vis_owner_pools->mrope_base = 0;
        vis_owner_pools->mrope_len = 0;
        vis_owner_pools->mrope_prev_delta = 0;
        vis_owner_pools = nullptr;
      }
      if (d_vis_emb || d_vis_idx || d_mtp_vis_idx || d_mrope_pos) {
        int prev = -1;
        const bool got = (cudaGetDevice(&prev) == cudaSuccess);
        if (vis_device >= 0 && (!got || prev != vis_device)) (void)cudaSetDevice(vis_device);
        if (d_vis_emb) { (void)cudaFree(d_vis_emb); d_vis_emb = nullptr; }
        if (d_vis_idx) { (void)cudaFree(d_vis_idx); d_vis_idx = nullptr; }
        if (d_mtp_vis_idx) { (void)cudaFree(d_mtp_vis_idx); d_mtp_vis_idx = nullptr; }
        if (d_mrope_pos) { (void)cudaFree(d_mrope_pos); d_mrope_pos = nullptr; }
        if (got && vis_device >= 0 && prev != vis_device) (void)cudaSetDevice(prev);
      }
      has_vision = false;
    }
    ~Run() {
      cleanup_vision();
      for (const auto* list : {&evc0, &evc1, &evw0, &evw1, &evl, &evp, &mtp_ev, &idx_ev})
        for (auto e : *list) if (e) cudaEventDestroy(e);
      if (ev_gpu0) cudaEventDestroy(ev_gpu0);
      if (ev_gpu1) cudaEventDestroy(ev_gpu1);
    }
  };
  std::unique_ptr<Run> run_;

  bool pp_double_buf() const { return !tpep && pp && run_ && run_->CR > 0 && run_->CR * 2 <= C; }
  float* pass_hyper(int p) const {
    return hyper + (pp_double_buf() ? static_cast<size_t>(p & 1) * static_cast<size_t>(run_->CR) * D.HCH : 0);
  }
  float* cur_hyper() const { return run_ ? pass_hyper(static_cast<int>(run_->pi)) : hyper; }

  // ---- decode rows through the engine's decode steps (engine hook v1) -----------------------------------------------
  // The rows a Mixed pass carries and the layer diagnosis run Engine::step's steps (kind Decode: S1's built-in or the
  // track that serves the step, e.g. S3's Moe - so their bits are a decode window's), launched eagerly on the prefill's
  // compute stream; the engine's stream member points at cs meanwhile (the built-in steps launch on it). `held` =
  // StepCtx::held_experts: the [layer][expert] device addresses the pass holds (cache or stream buffer).
  WindowIn ride_w;
  int ride_stage(const std::vector<StepRow>& rows) {
    if (ride_open) fail("prefill: previous decode ride has not drained");
    ride_w = WindowIn{};
    ride_w.kind = WindowKind::Decode;
    for (const auto& r : rows)
      ride_w.rows.push_back({r.req, I.reqs[r.req].pos, 0, -1, r.token, exec::kRowCommit | (r.want_logits ? exec::kRowLogits : 0u)});
    I.check_rows(ride_w);
    if (I.kv_pool.enabled) {
      I.ensure_window_kv_pages(ride_w);
      VX_CK(cudaStreamSynchronize(I.st));
    }
    I.fill_inputs(ride_w);
    const int n = static_cast<int>(rows.size());
    int R = I.buckets.back();
    for (int b : I.buckets)
      if (b >= n) {
        R = b;
        break;
      }
    if (n > R) fail("prefill: {} decode rows, the largest decode bucket is {}", n, R);
    return R;
  }
  StepCtx ride_ctx(int R, int layer, const uint64_t* held) {
    StepCtx c{I, WindowKind::Decode, R, layer, false, cs};
    c.held_experts = held;
    return c;
  }
  void ride_input(int R) {
    // The outer Mixed window does not open S3. Open its inner Decode window exactly once, on cs,
    // after fill_inputs (epoch/input preparation) and before S3's window-begin GPU step reads HostCtl.
    // Other tracks receive the outer window from S1; only S3 owns this inner offload lifetime.
    ride_track = nullptr;
    for (const Track* t : I.active)
      if (std::strcmp(t->name, "s3") == 0) { ride_track = t; break; }
    if (ride_track && ride_track->begin_window) ride_track->begin_window(I, ride_w);
    ride_open = true;
    ride_submitted = false;
    StepCtx c = ride_ctx(R, -1, nullptr);
    I.run_step(Step::Input, c);
  }
  struct CublasPauseGuard {
    int dev = -1;
    bool restore = false;
    CublasPauseGuard(int d, bool active) : dev(d), restore(active) {
      if (restore) {
        pf_tpep_cublas_set_active(dev, false);
        pf_tpep_cublas_invalidate_x(dev);
      }
    }
    ~CublasPauseGuard() {
      if (restore) {
        pf_tpep_cublas_set_active(dev, true);
        pf_tpep_cublas_invalidate_x(dev);
      }
    }
  };
  void ride_layer(int l, int R, const uint64_t* held) {  // the body of Engine::Impl::enqueue_window for layer l
    CublasPauseGuard pause(I.cfg.device, run_ && run_->fast_cublas_on);
    StepCtx c = ride_ctx(R, l, held);
    if (l == I.ple_layer) I.run_step(Step::Ple, c);
    I.run_step(Step::HcAttn, c);
    I.fused_inject = false;
    I.run_step(I.L[static_cast<size_t>(l)].kind == model::LayerKind::GDN ? Step::Gdn : Step::Qsa, c);
    I.run_step(Step::Inject, c);
    I.fused_inject = false;
    I.run_step(Step::HcFfn, c);
    I.run_step(Step::Moe, c);
  }
  void ride_head(int R) {
    CublasPauseGuard pause(I.cfg.device, run_ && run_->fast_cublas_on);
    StepCtx c = ride_ctx(R, -1, nullptr);
    I.run_step(Step::Head, c);
    I.run_step(Step::Output, c);
    ride_submitted = true;
  }
  void ride_end() {
    if (!ride_open) return;
    StepOut ignored;
    if (ride_track && ride_track->end_window) ride_track->end_window(I, ride_w, ignored);
    ride_open = false;
    ride_submitted = false;
    ride_track = nullptr;
  }
  void ride_abort(bool pre_launch = false) noexcept {
    if (!ride_open) return;
    if (ride_track && ride_track->abort_window) {
      try { ride_track->abort_window(I, pre_launch); } catch (...) {}
    }
    ride_open = false;
    ride_submitted = false;
    ride_track = nullptr;
  }
  // after the stream sync: the rows' next tokens and logits; advance = the direct API (in the window path the engine
  // advances the committed rows after run_window)
  void ride_collect(std::vector<int32_t>& next, std::vector<std::vector<float>>* lg, bool advance) {
    const int n = static_cast<int>(ride_w.rows.size());
    next.assign(I.h_out, I.h_out + n);
    if (lg) {
      lg->assign(static_cast<size_t>(n), {});
      for (int i = 0; i < n; ++i) {
        if (!(ride_w.rows[static_cast<size_t>(i)].flags & exec::kRowLogits)) continue;
        (*lg)[static_cast<size_t>(i)].resize(static_cast<size_t>(D.vocab));
        VX_CK(cudaMemcpy((*lg)[static_cast<size_t>(i)].data(), I.logits + static_cast<size_t>(i) * D.vocab, static_cast<size_t>(D.vocab) * 4,
                         cudaMemcpyDeviceToHost));
      }
    }
    if (advance)
      for (const auto& r : ride_w.rows) {
        auto& q = I.reqs[r.req];
        q.hist.push_back(r.token);
        if (r.token == I.eos) q.last_eos = q.pos;
        ++q.pos;
      }
  }

  void run_begin(std::vector<PfRequest>& reqs, int chunk_run, int sub_run, std::vector<PfDecodeRow>* dec, bool advance = true) {
    require_open();
    if (run_) fail("prefill: a run is in progress");
    VX_CK(cudaSetDevice(I.cfg.device));
    // Reject before request-state edits, S3 begin_window, allocation or transfer submission.
    if (tier_owner && dec && !dec->empty()) fail("prefill: SSD tier supports pure Prefill only, not Mixed decode rows");
    for (const auto& r : reqs) check_hch_consumer(r.hch);
    if (dec) for (const auto& r : *dec) check_hch_consumer(r.hch);
    std::vector<int> ctx(reqs.size());
    for (size_t i = 0; i < reqs.size(); ++i) {
      auto& r = reqs[i];
      if (r.req < 0 || r.req >= static_cast<int>(I.reqs.size()) || !I.reqs[r.req].used)
        fail_request(r.req, "prefill: request {} is not open", r.req);
      if (r.tokens.empty()) fail_request(r.req, "prefill: request {} has no tokens", r.req);
      for (auto t : r.tokens)
        if (t < 0 || t >= D.vocab) fail_request(r.req, "prefill: token {} outside the vocabulary", t);
      ctx[i] = I.reqs[r.req].pos;
      if (ctx[i] + static_cast<int>(r.tokens.size()) > I.cfg.max_context)
        fail_request(r.req, "prefill: request {} needs {} positions, the context is {}", r.req, ctx[i] + r.tokens.size(), I.cfg.max_context);
      for (size_t k = 0; k < i; ++k)
        if (reqs[k].req == r.req) fail_request(r.req, "prefill: request {} twice", r.req);
    }
    if (dec && !dec->empty()) {
      for (const auto& d : *dec)
        for (const auto& r : reqs)
          if (r.req == d.req) fail_request(d.req, "prefill: request {} both in the prefill and as a decode row", d.req);
    }
    pre_drop();  // no helper rows survive into another run
    pre.helper_s = 0;
    run_ = std::make_unique<Run>();
    ++run_epoch;
    Run& R = *run_;
    R.failed = true;  // any partial begin (including initial tier read/H2D) requires cancel/close
    R.reqs = &reqs;
    R.dec = dec;
    R.advance = advance;
    if (!advance)  // engine hook v1 window: the requests' state as it was, restored at the end (the engine advances)
      for (const auto& r : reqs) R.saved.push_back({r.req, I.reqs[r.req].pos, I.reqs[r.req].hist.size(), I.reqs[r.req].last_eos});
    R.t_start = static_cast<double>(platform::now_ns()) * 1e-9;
    if (tier_owner) R.tier_start = tier_owner->stats();
    const bool shared_dev = device_shared();
    R.fast_cublas_on = !shared_dev && (((tpep != nullptr) && I.cfg.card.cc_major >= 7 && !pf_repro_or_exact()) || pf_fast_sm70());
    if (!shared_dev) {
      // Keep device-global cuBLAS prefill routing off outside run_advance() so interleaved decode steps never use it.
      pf_tpep_cublas_set_active(I.cfg.device, false);
      pf_tpep_cublas_invalidate_x(I.cfg.device);
      if (!R.fast_cublas_on) pf_tpep_clear_moe_ntiles(I.cfg.device);
    }
    // Engine::open_request zeroes the request state with cudaMemset on the legacy stream, which has no order with the
    // non-blocking compute stream: wait for it
    VX_CK(cudaDeviceSynchronize());
    // Workspace lending (s3:ws_lend): the buffers were the VRAM market's since the last run - take them back (S3 drops its copies in
    // slot order and rewrites the table) and zero them as at allocation, before the residency snapshot and any copy
    if (ws_lent) {
      placement_owner->ws_reclaim();
      I.expert_vram_bytes = placement_owner->vram_bytes();
      for (const auto& r : ws_regions) VX_CK(cudaMemset(r.first, 0, r.second));
      VX_CK(cudaDeviceSynchronize());
      ws_lent = false;
    }
    R.CR = chunk_run > 0 ? std::min(chunk_run, C) : C;  // rows per pass in this run
    R.SR = sub_run > 0 ? std::min(sub_run, S) : S;      // rows per sub-chunk in this run
    // decode rows riding on the first pass: the decode window's host side now (Engine::Impl::stage)
    if (dec && !dec->empty()) {
      for (const auto& d : *dec) R.drows_h.push_back({d.req, d.token, d.want_logits});
      R.dR = ride_stage(R.drows_h);
      if (!d_vtab) d_vtab = alloc<uint64_t>(I.L.size() * static_cast<size_t>(D.n_expert));
    }
    VX_CK(cudaMemsetAsync(d_flags, 0, 8, cs));
    if (cfg.idx_tc) {
      conv.assign(I.reqs.size() * static_cast<size_t>(I.n_qsa), 0);
      VX_CK(cudaMemsetAsync(iflag, 0, 8, cs));
    }
    for (auto& r : reqs) {
      r.logits.clear();
      r.next = -1;
    }
    // Optional multimodal vision spans: pack FP32 embeddings + exact 3D interleaved M-RoPE schedule.
    {
      int vis_ri = -1;
      for (size_t i = 0; i < reqs.size(); ++i) {
        if (!reqs[i].vision_spans.empty()) {
          if (vis_ri >= 0) fail("prefill: at most one multimodal request per prefill batch is supported");
          vis_ri = static_cast<int>(i);
        }
      }
      if (vis_ri >= 0) {
        const auto& vrq = reqs[static_cast<size_t>(vis_ri)];
        const int seq_len = static_cast<int>(vrq.tokens.size());
        const int start_kv = ctx[static_cast<size_t>(vis_ri)];
        const int prev_delta = I.slot_rope_delta_of(vrq.req);
        const auto sched = vision::compute_mrope_schedule(seq_len, vrq.vision_spans, start_kv, start_kv + prev_delta);

        size_t total_vis = 0;
        for (const auto& sp : vrq.vision_spans) {
          if (!sp.embeds || sp.hidden_dim != D.H ||
              sp.embeds->size() != static_cast<size_t>(sp.n_tokens) * static_cast<size_t>(D.H)) {
            fail("prefill: vision span embedding shape mismatch (got {}x{}, model H={})",
                 sp.n_tokens, sp.hidden_dim, D.H);
          }
          total_vis += static_cast<size_t>(sp.n_tokens);
        }
        std::vector<float> flat_emb(total_vis * static_cast<size_t>(D.H));
        R.vis_tok_idx.assign(static_cast<size_t>(seq_len), -1);
        size_t vcur = 0;
        for (const auto& sp : vrq.vision_spans) {
          std::memcpy(flat_emb.data() + vcur * static_cast<size_t>(D.H),
                      sp.embeds->data(),
                      static_cast<size_t>(sp.n_tokens) * static_cast<size_t>(D.H) * sizeof(float));
          for (int k = 0; k < sp.n_tokens; ++k) {
            R.vis_tok_idx[static_cast<size_t>(sp.token_offset + k)] = static_cast<int32_t>(vcur + static_cast<size_t>(k));
          }
          vcur += static_cast<size_t>(sp.n_tokens);
        }

        R.vis_device = I.cfg.device;
        R.vis_req_idx = vis_ri;
        R.vis_req_slot = vrq.req;
        R.vis_mrope_delta = sched.mrope_delta;
        if (!flat_emb.empty()) {
          VX_CK_ALLOC(cudaMalloc(&R.d_vis_emb, flat_emb.size() * sizeof(float)));
          VX_CK(cudaMemcpyAsync(R.d_vis_emb, flat_emb.data(), flat_emb.size() * sizeof(float), cudaMemcpyHostToDevice, cs));
        }
        VX_CK_ALLOC(cudaMalloc(&R.d_vis_idx, static_cast<size_t>(std::max(1, C)) * sizeof(int32_t)));
        VX_CK_ALLOC(cudaMalloc(&R.d_mtp_vis_idx, static_cast<size_t>(std::max(1, S)) * sizeof(int32_t)));
        VX_CK_ALLOC(cudaMalloc(&R.d_mrope_pos, sched.pos3d.size() * sizeof(int32_t)));
        VX_CK(cudaMemcpyAsync(R.d_mrope_pos, sched.pos3d.data(), sched.pos3d.size() * sizeof(int32_t), cudaMemcpyHostToDevice, cs));
        VX_CK(cudaStreamSynchronize(cs));

        I.P.mrope_pos = R.d_mrope_pos;
        I.P.mrope_req = vrq.req;
        I.P.mrope_base = start_kv;
        I.P.mrope_len = seq_len;
        I.P.mrope_prev_delta = prev_delta;
        R.vis_owner_pools = &I.P;
        R.has_vision = true;
      }
    }
    if (I.kv_pool.enabled) {
      for (size_t i = 0; i < reqs.size(); ++i)
        I.ensure_kv_pages(reqs[i].req, ctx[i] + static_cast<int>(reqs[i].tokens.size()), ctx[i]);
      VX_CK(cudaStreamSynchronize(I.st));
    }
    {
      int pass_lim = R.CR;
      const bool bal_passes = pp ? pp->balanced_passes : ((I.tp_dense_active && !pf_repro_or_exact()) || pf_fast_sm70());
      if (bal_passes && R.CR > 0) {
        size_t total_toks = 0;
        for (const auto& rq : reqs) total_toks += rq.tokens.size();
        if (total_toks > static_cast<size_t>(R.CR)) {
          const size_t np = (total_toks + static_cast<size_t>(R.CR) - 1) / static_cast<size_t>(R.CR);
          const size_t bal = (total_toks + np - 1) / np;
          const size_t bal8 = (bal + 7) & ~size_t(7);
          const size_t cand = std::min<size_t>(static_cast<size_t>(R.CR), std::max<size_t>(bal, bal8));
          if (!pp || ((total_toks + cand - 1) / cand == np)) pass_lim = static_cast<int>(cand);
          else if ((total_toks + bal - 1) / bal == np) pass_lim = static_cast<int>(bal);
        }
      }
      std::vector<Piece> cur;
      int fill_rows = 0;
      for (size_t i = 0; i < reqs.size(); ++i) {
        int t = 0;
        const int n = static_cast<int>(reqs[i].tokens.size());
        while (t < n) {
          const int take = std::min(n - t, pass_lim - fill_rows);
          cur.push_back({static_cast<int>(i), t, take});
          t += take;
          fill_rows += take;
          if (fill_rows == pass_lim) R.passes.push_back(cur), cur.clear(), fill_rows = 0;
        }
      }
      if (!cur.empty()) R.passes.push_back(cur);
    }
    if (R.passes.size() > 64 && cfg.timing) fail("prefill: timing keeps 64 passes at most");
    R.T.passes = static_cast<int>(R.passes.size());
    R.NL = static_cast<int>(I.L.size());
    R.total_layers = R.T.passes * R.NL;
    // events for the breakdown
    R.evc0.resize(R.total_layers), R.evc1.resize(R.total_layers), R.evw0.resize(R.total_layers), R.evw1.resize(R.total_layers);
    for (int g = 0; g < R.total_layers; ++g) {
      VX_CK(cudaEventCreate(&R.evc0[g]));
      VX_CK(cudaEventCreate(&R.evc1[g]));
      VX_CK(cudaEventCreate(&R.evw0[g]));
      VX_CK(cudaEventCreate(&R.evw1[g]));
    }
    VX_CK(cudaEventCreate(&R.ev_gpu0));
    VX_CK(cudaEventCreate(&R.ev_gpu1));
    R.evl.resize(R.total_layers), R.evp.resize(R.passes.size());
    for (auto& e : R.evl) VX_CK(cudaEventCreate(&e));
    for (auto& e : R.evp) VX_CK(cudaEventCreate(&e));
    // Keep the current VRAM addresses valid across every pass and prefill yield. S3's nested holds count.
    if (placement_owner) placement_owner->hold(true);
    placement_held = true;
    refresh_stream();  // refresh after every intervening decode; never reuse an earlier run's residency snapshot
    for (int g = 0; g < cfg.bufs; ++g) run_copy(g);
    VX_CK(cudaEventRecord(R.ev_gpu0, cs));
    R.failed = false;
  }
  // The packed non-resident spans of (pass, layer) g, on the copy stream.
  void run_copy(int g) {
    Run& R = *run_;
    if (g >= R.total_layers || sbuf.empty()) return;
    const int p_idx = g / R.NL, l = g % R.NL, b = g % cfg.bufs;
    (void)p_idx;
    if (g >= cfg.bufs) VX_CK(cudaStreamWaitEvent(ks, ev_free[b], 0));
    VX_CK(cudaEventRecord(R.evc0[g], ks));
    if (tier_owner) {
      const size_t blob = static_cast<size_t>(I.L[l].blob), first = static_cast<size_t>(l) * D.n_expert;
      const size_t batch_items = tier_host_bytes / blob;  // setup validated 0 < blob <= staging capacity
      std::vector<std::pair<size_t, uint8_t*>> jobs;
      jobs.reserve(std::min(batch_items, static_cast<size_t>(D.n_expert)));
      int e = 0;
      while (e < D.n_expert) {
        const unsigned h = tier_host_next;
        // The CPU must not overwrite a source still read by H2D. Device ev_free alone cannot prove this.
        if (tier_host_live[h]) VX_CK(cudaEventSynchronize(tier_host_done[h]));
        jobs.clear();
        for (; e < D.n_expert && jobs.size() < batch_items; ++e)
          if (stream_offsets_host[first + e] >= 0)
            jobs.emplace_back(first + e, tier_host[h] + jobs.size() * blob);
        if (jobs.empty()) continue;
        const auto read_start = platform::now_ns();
        tier_owner->read_into(jobs, {});  // synchronous source fill; no CUDA or tier reentry under the S5 mutex
        R.tier_read_s += static_cast<double>(platform::now_ns() - read_start) * 1e-9;
        ++R.tier_batches;
        R.tier_read_bytes += jobs.size() * blob;
        for (const auto& [item, source] : jobs)
          VX_CK(cudaMemcpyAsync(sbuf[b] + stream_offsets_host[item], source, blob, cudaMemcpyHostToDevice, ks));
        // On any enqueue/event failure, existing cancel/close drains ks before freeing either host buffer.
        VX_CK(cudaEventRecord(tier_host_done[h], ks));
        tier_host_live[h] = true;
        tier_host_next ^= 1;
      }
    } else if (!I.ram_pool && !I.ram_expert_host.empty()) {
      for (const auto& copy : layer_copies[l])
        VX_CK(cudaMemcpyAsync(sbuf[b] + copy.destination,
                              reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(copy.source)),
                              static_cast<size_t>(copy.bytes), cudaMemcpyHostToDevice, ks));
    } else {
      for (const auto& copy : layer_copies[l])
        VX_CK(cudaMemcpyAsync(sbuf[b] + copy.destination, static_cast<const uint8_t*>(I.ram_pool) + copy.source, static_cast<size_t>(copy.bytes),
                              cudaMemcpyHostToDevice, ks));
    }
    VX_CK(cudaEventRecord(R.evc1[g], ks));
    VX_CK(cudaEventRecord(ev_ready[b], ks));
    R.T.link_bytes += static_cast<double>(layer_bytes[l]);
  }
  // P: the helper fills pass pn's embedding and PLE rows (called after pass pn - 1's upload: the requests hold that
  // pass's history). The pass_begin fill on copies of the requests' history, positions and last EOS.
  void pre_start(int pn) {
    Run& R = *run_;
    const auto& ps = R.passes[pn];
    int rows = 0;
    for (size_t k = 0; k < ps.size(); ++k) {
      rows += ps[k].n;
      for (size_t j = 0; j < k; ++j)  // a request twice in one pass: its second piece would start from the first's commit
        if ((*R.reqs)[ps[j].ri].req == (*R.reqs)[ps[k].ri].req) return;
    }
    const int kb = pn & 1;
    const size_t eb = embd_stride * static_cast<size_t>(rows), bytes = eb + ple_stride * static_cast<size_t>(rows);
    if (pre.up_live[kb]) VX_CK(cudaEventSynchronize(pre.up[kb]));  // pass pn - 2's upload from this buffer
    pre.up_live[kb] = false;
    if (bytes > pre.cap[kb]) {
      if (pre.buf[kb]) VX_CK(cudaFreeHost(pre.buf[kb]));
      pre.buf[kb] = nullptr, pre.cap[kb] = 0;
      VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&pre.buf[kb]), bytes + bytes / 4, cudaHostAllocDefault));
      pre.cap[kb] = bytes + bytes / 4;
    }
    if (!pre.up[kb]) VX_CK(cudaEventCreateWithFlags(&pre.up[kb], cudaEventDisableTiming));
    struct In {
      const int32_t* tok;
      int n, pos, last_eos;
      std::vector<int32_t> hist;
      size_t first;
    };
    std::vector<In> in;
    pre.start.clear();
    size_t first = 0;
    for (const auto& pc : ps) {
      const auto& rq = (*R.reqs)[pc.ri];
      const auto& q = I.reqs[rq.req];
      in.push_back({rq.tokens.data() + pc.t0, pc.n, q.pos, q.last_eos, q.hist, first});
      pre.start.push_back({q.hist.size(), q.last_eos});
      first += static_cast<size_t>(pc.n);
    }
    uint8_t* const buf = pre.buf[kb];
    pre.pi = pn;
    pre_active.store(true, std::memory_order_release);
    try {
      pre.th = std::thread([this, in = std::move(in), buf, eb, rows]() mutable {
        struct ActiveGuard {
          std::atomic<bool>& flag;
          ~ActiveGuard() { flag.store(false, std::memory_order_release); }
        } active_guard{pre_active};
        try {
          const auto t0 = platform::now_ns();
          const bool ple = I.ple_layer >= 0;
          const size_t ple_count = ple ? static_cast<size_t>(rows) * I.ple_rows : 0;
          std::vector<int64_t> pids(ple_count);
          std::vector<uint8_t*> pdst(ple_count);
          for (auto& p : in) {
            const size_t h0 = p.hist.size();
            const int p0 = p.pos;
            std::vector<int32_t> eos_before(p.n);
            for (int i = 0; i < p.n; ++i) {
              const int32_t tok = p.tok[i];
              p.hist.push_back(tok);
              eos_before[i] = p.last_eos;
              if (tok == I.eos) p.last_eos = p.pos;
              ++p.pos;
            }
            pool.parallel_for(p.n, [&](int64_t b, int64_t e, int) {
              for (int64_t i = b; i < e; ++i) {
                const size_t r = p.first + static_cast<size_t>(i);
                std::memcpy(buf + embd_stride * r, I.embd_host + static_cast<uint64_t>(p.tok[i]) * I.embd_row_bytes,
                            static_cast<size_t>(I.embd_row_bytes));
                if (ple) {
                  const size_t f = r * static_cast<size_t>(I.ple_rows);
                  ple_row_ids(p.hist, static_cast<int>(h0 + static_cast<size_t>(i)), p0 + static_cast<int>(i), eos_before[i], pids.data() + f);
                  if (I.d_ple_tab != nullptr) {
                    auto* id_dst = reinterpret_cast<int64_t*>(buf + eb + ple_stride * r);
                    for (int h = 0; h < I.ple_rows; ++h) {
                      const int64_t pid = pids[f + h];
                      if (pid < 0 || pid >= I.ple_table_rows)
                        fail("prefill: PLE row id {} out of range [0, {})", pid, I.ple_table_rows);
                      id_dst[h] = pid;
                    }
                  } else {
                    for (int h = 0; h < I.ple_rows; ++h) {
                      const int64_t pid = pids[f + h];
                      if (pid < 0 || pid >= I.ple_table_rows)
                        fail("prefill: PLE row id {} out of range [0, {})", pid, I.ple_table_rows);
                      uint8_t* dst = buf + eb + ple_stride * r + static_cast<size_t>(h) * I.ple_row_bytes;
                      pdst[f + h] = dst;
                      if (!I.ple_reader)
                        std::memcpy(dst, I.ple_tab + static_cast<uint64_t>(pid) * I.ple_row_bytes, static_cast<size_t>(I.ple_row_bytes));
                    }
                  }
                }
              }
            });
          }
          if (!pids.empty()) {  // the single PLE reader: the window thread does not call it until pre_join
            if (I.ple_reader) {
              const auto tp = platform::now_ns();
              I.ple_gather(pids, pdst);
              I.ple_us += static_cast<double>(platform::now_ns() - tp) * 1e-3;
            }
            ++I.ple_windows;
          }
          pre.helper_s += static_cast<double>(platform::now_ns() - t0) * 1e-9;
        } catch (...) {
          pre.err = std::current_exception();
        }
      });
    } catch (...) {
      pre_active.store(false, std::memory_order_release);
      throw;
    }
  }
  void pass_begin() {
    finish_readers();  // no prior HCH/held consumer may outlive buffer reuse
    ++buffer_generation;
    Run& R = *run_;
    const auto& ps = R.passes[R.pi];
    // ---- host: window input of the pass -----------------------------------------------------------------------------
    const double th0 = static_cast<double>(platform::now_ns()) * 1e-9;
    R.rows = 0;
    R.piece_first.clear();
    R.hrv.clear();
    for (const auto& pc : ps) {
      R.piece_first.push_back(R.rows);
      const auto& rq = (*R.reqs)[pc.ri];
      const int p0 = I.reqs[rq.req].pos;
      for (int k = 0; k < pc.n; ++k) {
        const bool last = pc.t0 + k + 1 == static_cast<int>(rq.tokens.size());
        R.hrv.push_back({rq.req, p0 + k, 0, -1, rq.tokens[pc.t0 + k], exec::kRowCommit | ((rq.all_logits || last) ? exec::kRowLogits : 0u)});
        ++R.rows;
      }
    }
    // sub-chunks, groups, gfirst (relative to the sub-chunk)
    R.subs.clear();
    std::vector<int32_t> gfv(R.rows);
    const int cfg_far_near = (cfg.far_near >= 0) ? cfg.far_near : I.cfg.sel.pf_far_near;
    const int cfg_far_topk_sel = (cfg.far_topk >= 0) ? cfg.far_topk : I.cfg.sel.pf_far_topk;
    const bool far_allowed = I.cfg.sel.mode == Mode::Default && !I.cfg.sel.require_batch_invariance && !dbg &&
                             cfg_far_topk_sel != 0 &&
                             I.reg.find("pf_moe_far", kAnyFormat, 2048, I.cfg.card, I.cfg.sel) != nullptr;
    const char* s_far_keep = std::getenv("VX_PF_FAR_KEEP");
    const int env_far_keep = (s_far_keep && *s_far_keep) ? std::atoi(s_far_keep) : -1;
    const char* s_far_head = std::getenv("VX_PF_FAR_HEAD");
    const int env_far_head = (s_far_head && *s_far_head) ? std::atoi(s_far_head) : -1;
    const char* s_far_keep2 = std::getenv("VX_PF_FAR_KEEP2");
    const int env_far_keep2 = (s_far_keep2 && *s_far_keep2) ? std::atoi(s_far_keep2) : -1;
    for (int r0 = 0; r0 < R.rows; r0 += R.SR) {
      Sub sb;
      sb.r0 = r0;
      sb.n = std::min(R.SR, R.rows - r0);
      sb.far = far_allowed;
      sb.very_far = far_allowed;
      for (size_t k = 0; k < ps.size(); ++k) {
        const int a = std::max(R.piece_first[k], r0), b = std::min(R.piece_first[k] + ps[k].n, r0 + sb.n);
        if (a >= b) continue;
        const auto& rq = (*R.reqs)[ps[k].ri];
        const int chunk_toks = static_cast<int>(rq.tokens.size());
        const int rtoks = (rq.total_prompt_tokens > 0) ? rq.total_prompt_tokens : chunk_toks;
        const int t_off = (rq.total_prompt_tokens > 0 && rq.prompt_token_offset >= 0) ? rq.prompt_token_offset : 0;
        const int t_start = t_off + ps[k].t0 + (a - R.piece_first[k]);
        const int t_end = t_off + ps[k].t0 + (b - R.piece_first[k]);
        const int far_keep = far_allowed
                                 ? (cfg_far_near >= 0 ? cfg_far_near
                                                      : (env_far_keep >= 0 ? env_far_keep : (rtoks > 4608 ? 4096 : 0)))
                                 : 0;
        const int far_head = (far_allowed && env_far_head >= 0) ? env_far_head : 0;
        const int far_keep2 = far_allowed ? (env_far_keep2 >= 0 ? env_far_keep2 : (rtoks >= 65536 ? 32768 : 0)) : 0;
        if (far_keep <= 0 || rq.all_logits || rtoks - t_end < far_keep || t_start < far_head) sb.far = false;
        if (far_keep2 <= 0 || !sb.far || rtoks - t_end < far_keep2) sb.very_far = false;
        sb.groups.push_back({a - r0, b - a, rq.req, R.hrv[a].pos});
        for (int r = a; r < b; ++r) gfv[r] = a - r0;
      }
      sb.ng = static_cast<int>(sb.groups.size());
      if (sb.ng > kPfMaxGroups) fail("prefill: {} groups in one sub-chunk", sb.ng);
      R.subs.push_back(std::move(sb));
    }
    // headers: [0] pass, [1 + k] sub rows, [1 + nsub + k] sub cells, then indexer blocks, then logit blocks
    R.nsub = static_cast<int>(R.subs.size());
    R.sp_dirty.assign(static_cast<size_t>(R.nsub), 0);
    std::vector<exec::WindowHeader> hhv;
    hhv.push_back({R.rows, 0, 0, 0});
    for (const auto& sb : R.subs) hhv.push_back({sb.n, sb.ng, 0, 0});
    for (const auto& sb : R.subs) hhv.push_back({sb.n * D.n_used + 8 * D.n_expert, 0, 0, 0});  // cell positions incl. pads
    R.selb.clear();  // indexer row blocks: inside one sub-chunk and one group
    for (const auto& sb : R.subs)
      for (const auto& gr : sb.groups)
        for (int r0 = sb.r0 + gr.first; r0 < sb.r0 + gr.first + gr.n; r0 += cfg.sel_rows) {
          SelBlock b;
          b.r0 = r0;
          b.n = std::min(cfg.sel_rows, sb.r0 + gr.first + gr.n - r0);
          b.nb = (R.hrv[r0 + b.n - 1].pos + 1) / D.ix_ratio;
          b.req = R.hrv[r0].req;
          b.hdr = static_cast<int>(hhv.size());
          hhv.push_back({b.n, 0, 0, 0});
          R.selb.push_back(b);
        }
    R.lrows.clear();  // rows kept for logits
    for (int r = 0; r < R.rows; ++r)
      if (R.hrv[r].flags & exec::kRowLogits) R.lrows.push_back(r);
    const int lrows_step = tpep ? std::min(cfg.logit_rows, tpep->logit_rows) : cfg.logit_rows;
    R.lhdr0 = static_cast<int>(hhv.size());
    for (size_t r0 = 0; r0 < R.lrows.size(); r0 += static_cast<size_t>(lrows_step))
      hhv.push_back({static_cast<int>(std::min<size_t>(static_cast<size_t>(lrows_step), R.lrows.size() - r0)), 0, 0, 0});
    R.any_d2_taps = false;
    for (const auto& pc : ps) {
      const auto& hch = (*R.reqs)[pc.ri].hch;
      if (hch.d2_taps_needed) {
        if (!R.any_d2_taps) {
          R.d2_tap_attn_mix = hch.d2_tap_attn_mix;
          R.d2_tap_layers = hch.d2_tap_layers;
        }
        R.any_d2_taps = true;
        break;
      }
    }
    const int cfg_ld = (cfg.last_dead >= 0) ? cfg.last_dead : I.cfg.sel.pf_lastdead;
    const int env_ld = pf_lastdead_env();
    const bool want_last_dead = (cfg_ld >= 0) ? (cfg_ld != 0) : (env_ld >= 0 ? (env_ld != 0) : true);
    const bool stage_term_ok = tpep ? tpep->allow_last_dead : I.last_stage;
    R.last_dead_opt = want_last_dead && I.cfg.sel.mode == Mode::Default && !I.cfg.sel.require_batch_invariance &&
                      stage_term_ok && !(pp && pp_k + 1 < static_cast<int>(pp->st.size())) && !R.ride && !dbg && !dbg_rl &&
                      !R.any_d2_taps;
    for (auto& sb : R.subs) {
      if (R.last_dead_opt) {
        int r_first = sb.r0 + sb.n, r_last = sb.r0;
        for (size_t k = 0; k < ps.size(); ++k) {
          const int a = std::max(R.piece_first[k], sb.r0), b = std::min(R.piece_first[k] + ps[k].n, sb.r0 + sb.n);
          if (a >= b) continue;
          const auto& pc = ps[k];
          const auto& rq = (*R.reqs)[pc.ri];
          int hch_first_tok = static_cast<int>(rq.tokens.size());
          if (rq.hch.consume || rq.hch.mtp_batch) {
            if (rq.hch.mtp_batch && rq.hch.mtp_batch->pools) {
              const auto& mp = *static_cast<const Pools*>(rq.hch.mtp_batch->pools);
              const int mtp_win_tok = mp.window_blocks > 0 ? (mp.window_blocks * D.ix_ratio) : 0;
              hch_first_tok = (R.hrv[R.piece_first[k]].pos == pc.t0 && mtp_win_tok > 0)
                                  ? std::max(0, (static_cast<int>(rq.tokens.size()) - mtp_win_tok) & ~63)
                                  : 0;
            } else {
              hch_first_tok = 0;
            }
          }
          for (int r = a; r < b; ++r) {
            const int tok_idx = pc.t0 + (r - R.piece_first[k]);
            const bool need_h = (R.hrv[r].flags & exec::kRowLogits) != 0 || (tok_idx >= hch_first_tok);
            if (need_h) {
              r_first = std::min(r_first, r);
              r_last = std::max(r_last, r + 1);
            }
          }
        }
        if (r_first < r_last) {
          sb.ffn_r0 = r_first;
          sb.ffn_n = r_last - r_first;
        } else {
          sb.ffn_r0 = sb.r0;
          sb.ffn_n = 0;
        }
      } else {
        sb.ffn_r0 = sb.r0;
        sb.ffn_n = sb.n;
      }
    }
    R.lffn_hdr0 = static_cast<int>(hhv.size());
    for (const auto& sb : R.subs) hhv.push_back({sb.ffn_n, sb.ng, 0, 0});
    for (const auto& sb : R.subs) hhv.push_back({sb.ffn_n * D.n_used + 8 * D.n_expert, 0, 0, 0});
    // layout, capacity (the previous pass's input copy must be done before the buffer is rewritten)
    auto up = [](size_t v) { return (v + 255) / 256 * 256; };
    off_rows = up(sizeof(exec::WindowHeader) * hhv.size());
    off_gfirst = off_rows + up(sizeof(exec::Row) * R.rows);
    off_groups = off_gfirst + up(4 * static_cast<size_t>(R.rows));
    off_lidx = off_groups + up(sizeof(PfGroup) * kPfMaxGroups * R.nsub);
    off_embd = off_lidx + up(4 * R.lrows.size() + 4);
    off_ple = off_embd + up(embd_stride * R.rows);
    const size_t need = off_ple + up(ple_stride * R.rows) + 64;
    VX_CK(cudaEventSynchronize(ev_in));
    if (need > in_bytes) {
      VX_CK(cudaStreamSynchronize(cs));  // d_in may still be read by the previous pass
      ensure_pass_input(need + need / 4);
    }
    std::memcpy(h_in, hhv.data(), hhv.size() * sizeof(exec::WindowHeader));
    std::memcpy(h_in + off_rows, R.hrv.data(), R.hrv.size() * sizeof(exec::Row));
    std::memcpy(h_in + off_gfirst, gfv.data(), gfv.size() * 4);
    for (int k = 0; k < R.nsub; ++k)
      std::memcpy(h_in + off_groups + sizeof(PfGroup) * kPfMaxGroups * k, R.subs[k].groups.data(), sizeof(PfGroup) * R.subs[k].groups.size());
    std::memcpy(h_in + off_lidx, R.lrows.data(), R.lrows.size() * 4);
    // P (VX_PF_PREP_AHEAD): this pass's embedding and PLE rows filled by the helper, which started from the requests'
    // history as it is now (else the rows are filled here as before)
    const int kb = static_cast<int>(R.pi) & 1;
    bool pre_hit = false;
    if (pre.pi == static_cast<int>(R.pi)) {
      pre_join();
      pre.pi = -1;
      pre_hit = pre.start.size() == ps.size();
      for (size_t k = 0; pre_hit && k < ps.size(); ++k) {
        const auto& q = I.reqs[(*R.reqs)[ps[k].ri].req];
        pre_hit = q.hist.size() == pre.start[k].first && q.last_eos == pre.start[k].second;
      }
      if (!pre_hit) std::fprintf(stderr, "prefill: prep-ahead rows of pass %d dropped (request history moved); filled here\n", static_cast<int>(R.pi));
    }
    // Row workers compute IDs only; the window thread calls the single PLE reader once per pass.
    const size_t ple_count = !pre_hit && I.ple_layer >= 0 ? static_cast<size_t>(R.rows) * I.ple_rows : 0;
    std::vector<int64_t> pids(ple_count);
    std::vector<uint8_t*> pdst(ple_count);
    // raw embedding and PLE row IDs (the request history advances here, as in Engine::step)
    for (size_t k = 0; k < ps.size(); ++k) {
      const auto& rq = (*R.reqs)[ps[k].ri];
      auto& q = I.reqs[rq.req];
      const size_t h0 = q.hist.size();
      const int p0 = q.pos;
      std::vector<int32_t> eos_before(ps[k].n);  // last EOS position strictly before each row
      for (int i = 0; i < ps[k].n; ++i) {
        const int32_t tok = rq.tokens[ps[k].t0 + i];
        q.hist.push_back(tok);
        eos_before[i] = q.last_eos;
        if (tok == I.eos) q.last_eos = q.pos;
        ++q.pos;
      }
      if (pre_hit) continue;
      pool.parallel_for(ps[k].n, [&](int64_t b, int64_t e, int) {
        for (int64_t i = b; i < e; ++i) {
          const int r = R.piece_first[k] + static_cast<int>(i);
          const int32_t tok = rq.tokens[ps[k].t0 + static_cast<int>(i)];
          std::memcpy(h_in + off_embd + embd_stride * r, I.embd_host + static_cast<uint64_t>(tok) * I.embd_row_bytes,
                      static_cast<size_t>(I.embd_row_bytes));
          if (I.ple_layer >= 0) {
            const size_t first = static_cast<size_t>(r) * I.ple_rows;
            ple_row_ids(q.hist, static_cast<int>(h0 + i), p0 + static_cast<int>(i), eos_before[i], pids.data() + first);
            if (I.d_ple_tab != nullptr) {
              auto* id_dst = reinterpret_cast<int64_t*>(h_in + off_ple + ple_stride * r);
              for (int h = 0; h < I.ple_rows; ++h) {
                const int64_t pid = pids[first + h];
                if (pid < 0 || pid >= I.ple_table_rows)
                  fail("prefill: PLE row id {} out of range [0, {})", pid, I.ple_table_rows);
                id_dst[h] = pid;
              }
            } else {
              for (int h = 0; h < I.ple_rows; ++h) {
                uint8_t* dst = h_in + off_ple + ple_stride * r + static_cast<size_t>(h) * I.ple_row_bytes;
                pdst[first + h] = dst;
                if (!I.ple_reader)
                  std::memcpy(dst, I.ple_tab + static_cast<uint64_t>(pids[first + h]) * I.ple_row_bytes, static_cast<size_t>(I.ple_row_bytes));
              }
            }
          }
        }
      });
    }
    if (!pids.empty()) {
      if (I.ple_reader) {
        const auto tp = platform::now_ns();
        I.ple_gather(pids, pdst);
        I.ple_us += static_cast<double>(platform::now_ns() - tp) * 1e-3;
      }
      ++I.ple_windows;
    }
    R.host_s += static_cast<double>(platform::now_ns()) * 1e-9 - th0;
    if (pre_hit) {  // headers .. logit indices from h_in, the rows from the helper's buffer: the same bytes in d_in
      VX_CK(cudaMemcpyAsync(d_in, h_in, off_embd, cudaMemcpyHostToDevice, cs));
      VX_CK(cudaMemcpyAsync(d_in + off_embd, pre.buf[kb], embd_stride * R.rows, cudaMemcpyHostToDevice, cs));
      if (I.ple_layer >= 0)
        VX_CK(cudaMemcpyAsync(d_in + off_ple, pre.buf[kb] + embd_stride * R.rows, ple_stride * R.rows, cudaMemcpyHostToDevice, cs));
      VX_CK(cudaEventRecord(pre.up[kb], cs));
      pre.up_live[kb] = true;
      ++R.pre_passes;
    } else {
      VX_CK(cudaMemcpyAsync(d_in, h_in, need, cudaMemcpyHostToDevice, cs));
    }
    VX_CK(cudaEventRecord(ev_in, cs));
    if (R.ahead && (tier_owner || !prep_defer) && static_cast<size_t>(R.pi) + 1 < R.passes.size()) pre_start(static_cast<int>(R.pi) + 1);
    R.dh = reinterpret_cast<const exec::WindowHeader*>(d_in);
    R.drows_d = reinterpret_cast<const exec::Row*>(d_in + off_rows);
    R.dgf = reinterpret_cast<const int32_t*>(d_in + off_gfirst);
    R.dgr = reinterpret_cast<const PfGroup*>(d_in + off_groups);
    R.dli = reinterpret_cast<const int32_t*>(d_in + off_lidx);
    // ---- GPU: embedding, 48 layers, head ------------------------------------------------------------------------------
    if (R.has_vision) {
      R.h_vis_idx.assign(static_cast<size_t>(R.rows), -1);
      for (size_t k = 0; k < ps.size(); ++k) {
        if (ps[k].ri != R.vis_req_idx) continue;
        for (int i = 0; i < ps[k].n; ++i) {
          R.h_vis_idx[static_cast<size_t>(R.piece_first[k] + i)] = R.vis_tok_idx[static_cast<size_t>(ps[k].t0 + i)];
        }
      }
      VX_CK(cudaMemcpyAsync(R.d_vis_idx, R.h_vis_idx.data(),
                            static_cast<size_t>(R.rows) * sizeof(int32_t), cudaMemcpyHostToDevice, cs));
    }
    if (pp) {
      pp_input();
    } else {
      embed_kernel<<<R.rows, 128, 0, cs>>>(R.dh, static_cast<int>(I.embd_type), d_in + off_embd, static_cast<int64_t>(embd_stride),
                                           D, cur_hyper(), nullptr,
                                           R.has_vision ? R.d_vis_emb : nullptr,
                                           R.has_vision ? R.d_vis_idx : nullptr);
      VX_CK(cudaGetLastError());
    }
    R.ride = R.dR > 0 && R.pi == 0;  // decode rows on this pass
    R.prev_moe_fused_norm = false;
    R.prev_moe_norm_f16 = false;
    if (I.P.gdn_state_f16 != nullptr && I.P.n_gdn > 0 && R.pi == 0) {
      const size_t slot_elems = static_cast<size_t>(I.P.n_gdn) * D.v_heads * D.kd * D.vd;
      const size_t n4 = slot_elems >> 2;
      const unsigned gsync = static_cast<unsigned>(std::clamp<size_t>((n4 + 255) / 256, 1, 1024));
      std::vector<int> synced;
      for (const auto& rq : *R.reqs) {
        const int r_id = rq.req;
        if (I.reqs[r_id].pos <= 0) continue;
        if (std::find(synced.begin(), synced.end(), r_id) != synced.end()) continue;
        synced.push_back(r_id);
        gdn_state_sync_f16_to_f32_kernel<<<gsync, 256, 0, cs>>>(
            I.P.gdn_state_f16 + static_cast<size_t>(r_id) * slot_elems,
            I.P.gdn_state + static_cast<size_t>(r_id) * slot_elems, n4);
      }
    }
    R.saved_st = I.st;
    if (R.ride) {
      ride_saved_st = I.st;
      I.st = cs;  // the decode stages launch on the engine's stream member: point it at the prefill's compute stream
      ride_input(R.dR);
    }
    VX_CK(cudaEventRecord(R.evp[R.pi], cs));
  }
  // S7 pipelined / Hybrid prefill: this pass's residual streams into hyper - group 0 embeds, group k > 0 copies group k - 1's output
  void pp_input() {
    Run& R = *run_;
    const int p = static_cast<int>(R.pi), n = static_cast<int>(pp->st.size());
    if (p >= pp->passes) fail("prefill pipeline: pass {} of {} planned", p, pp->passes);
    float* hy_dst = pass_hyper(p);
    const int wait_lag = pp_double_buf() ? 2 : 1;
    if (!pp->host_link && pp_is_sender && pp_k + 1 < n && p >= wait_lag) {  // P2P: next group has copied previous pass out of this VRAM hyper slot
      pp->wait_rec(pp_k + 1, false, p - wait_lag);
      for (const auto& evs : pp->st[pp_k + 1].in_done_ranks)
        VX_CK(cudaStreamWaitEvent(cs, evs[static_cast<size_t>(p - wait_lag)], 0));
    }
    if (pp_k == 0) {
      embed_kernel<<<R.rows, 128, 0, cs>>>(R.dh, static_cast<int>(I.embd_type), d_in + off_embd, static_cast<int64_t>(embd_stride),
                                           D, hy_dst, nullptr,
                                           R.has_vision ? R.d_vis_emb : nullptr,
                                           R.has_vision ? R.d_vis_idx : nullptr);
      VX_CK(cudaGetLastError());
      return;
    }
    const auto& prev = pp->st[pp_k - 1];
    pp->wait_rec(pp_k - 1, true, p);
    VX_CK(cudaStreamWaitEvent(cs, prev.out_ready[p], 0));
    const size_t xfer_bytes = sizeof(float) * static_cast<size_t>(R.rows) * D.HCH;
    if (pp->host_link) {
      VX_CK(cudaMemcpyAsync(hy_dst, prev.h_stage[p & 1], xfer_bytes, cudaMemcpyHostToDevice, cs));
    } else {
      VX_CK(cudaMemcpyPeerAsync(hy_dst, I.cfg.device, prev.ex->pass_hyper(p), prev.device, xfer_bytes, cs));
    }
    VX_CK(cudaEventRecord(pp->st[pp_k].in_done_ranks[static_cast<size_t>(pp_rank)][static_cast<size_t>(p)], cs));
    pp->mark_in(pp_k, pp_rank, p);
  }
  void pass_layer(int l) {
    Run& R = *run_;
    if (l == 0 && (!tpep || tpep_view.rank == 0)) pf_tpep_prof_set_dev(I.cfg.device);
    const int g = static_cast<int>(R.pi) * R.NL + l, b = g % cfg.bufs;
    const LayerW& w = I.L[l];
    pf_eptr_kernel<<<(D.n_expert + 127) / 128, 128, 0, cs>>>(d_stream_vram + static_cast<size_t>(l) * D.n_expert,
                                                             d_soff + static_cast<size_t>(l) * D.n_expert,
                                                             sbuf.empty() ? 0ull : reinterpret_cast<uint64_t>(sbuf[b]), D.n_expert, eptr);
    VX_CK(cudaGetLastError());
    bool waited = false;
    for (int k = 0; k < R.nsub; ++k) {
      const Sub& sb = R.subs[k];
      const int n = sb.n;
      const exec::WindowHeader* hk = R.dh + 1 + k;
      const exec::WindowHeader* hc = R.dh + 1 + R.nsub + k;
      float* hy = cur_hyper() + static_cast<size_t>(sb.r0) * D.HCH;
      const exec::Row* rk = R.drows_d + sb.r0;
      const int32_t* gk = R.dgf + sb.r0;
      const PfGroup* grk = R.dgr + kPfMaxGroups * k;
      stamp(R.stamp_i);
      if (l == I.ple_layer) {  // PLE: emb -> mixed, key -> normed, value -> ybuf, gvn -> mw (all free here)
        if (tpep && R.sp_dirty[k]) {
          const uint64_t hseq = ++tpep_seq;
          ++tpep_seq;  // pf_tpep_allgather_hyper uses 2 barriers: hseq and hseq+1
          pf_tpep_allgather_hyper(tpep_view, hseq, sb.r0, n, cur_hyper(), cs);
          R.sp_dirty[k] = 0;
        }
        if (I.d_ple_tab != nullptr) {
          ple_embed_vram_kernel<<<n, 128, 0, cs>>>(hk, static_cast<int>(I.ple_type), I.d_ple_tab,
                                                   d_in + off_ple + ple_stride * sb.r0,
                                                   static_cast<int64_t>(ple_stride), I.ple_rows, I.ple_row_bytes, I.ple_dim, mixed);
        } else {
          ple_embed_kernel<<<n, 128, 0, cs>>>(hk, static_cast<int>(I.ple_type), d_in + off_ple + ple_stride * sb.r0,
                                              static_cast<int64_t>(ple_stride), I.ple_rows, I.ple_row_bytes, I.ple_dim, mixed);
        }
        VX_CK(cudaGetLastError());
        const bool ple_native = w_native_dense_ok(I.ple_key) && w_native_dense_ok(I.ple_value);
        const bool ple_cublas = w_cublas_dense_ok(I.ple_key) && w_cublas_dense_ok(I.ple_value);
        const size_t ple_w = std::max(static_cast<size_t>(I.ple_key.nrows) * static_cast<size_t>(I.ple_key.ncols),
                                      static_cast<size_t>(I.ple_value.nrows) * static_cast<size_t>(I.ple_value.ncols));
        prep_dense(mixed, D.H, D.H, n, PA, ple_w, ple_native, ple_cublas);
        gemm(I.ple_key, PA, n, normed, D.HCH);
        float* ple_y = (tpep && tpep_view.host_mode == 0 && ybuf_ar[1])
                           ? ybuf_ar[static_cast<int>((tpep_seq + 1ull) & 1ull)]
                           : ybuf;
        gemm(I.ple_value, PA, n, ple_y, D.H);
        pf_ple_a_kernel<<<dim3(D.HC, n), 256, 0, cs>>>(hk, normed, ple_y, I.ple_norm_key, I.ple_norm_query, I.ple_norm_conv, D, hy, mw, sigb);
        pf_ple_b_kernel<<<dim3(D.HC, n), 256, 0, cs>>>(hk, rk, gk, I.d_slots, I.P, ple_y, mw, sigb, I.ple_conv_w, I.ple_kernel,
                                                       I.ple_ngram, D, hy);
        pf_ple_ring_kernel<<<dim3((D.HCH + 255) / 256, sb.ng), 256, 0, cs>>>(grk, I.d_slots, I.P, mw, (I.ple_kernel - 1) * I.ple_ngram, D);
        VX_CK(cudaGetLastError());
      }
      stamp(R.stamp_i);
      const bool skip_attn_norm = (R.nsub == 1 && l > 0 && l != I.ple_layer && R.prev_moe_fused_norm);
      const bool attn_norm_f16 = skip_attn_norm && R.prev_moe_norm_f16;
      R.prev_moe_fused_norm = false;
      R.prev_moe_norm_f16 = false;
      const bool sp_sub = tpep && I.tp_dense_active && pf_tpep_sp_enabled() && tpep_view.world >= 2 &&
                          rbuf_ar[0] && rbuf_ar[1] && !dbg && !dbg_rl && n >= 16;
      if (sp_sub) {
        int r_lo = 0, n_loc = 0;
        pf_tpep_sp_range(tpep_view.rank, tpep_view.world, n, r_lo, n_loc);
        const uint64_t ag1_seq = ++tpep_seq;
        const int ag1_slot = static_cast<int>(ag1_seq & 1ull);
        hc_mix_sp(w.hc_attn, hk, hy + static_cast<size_t>(r_lo) * D.HCH, n_loc, ybuf_ar[ag1_slot], nullptr);
        pf_tpep_ag_mixed(tpep_view, ag1_slot, ag1_seq, n, mixed, eff_hilo(), cs);
      } else {
        hc_mix(w.hc_attn, hk, hy, n, skip_attn_norm, attn_norm_f16);
      }
      if (R.any_d2_taps && !R.ride && I.last_stage && d2_pf_tap && R.d2_tap_attn_mix) {
        int tap_slot = -1;
        for (int ti = 0; ti < 5; ++ti)
          if (R.d2_tap_layers[static_cast<size_t>(ti)] == I.lb + l) { tap_slot = ti; break; }
        if (tap_slot >= 0)
          ::vx::spec::dflash2::enqueue_tap_mixed_plain(tap_slot, sb.r0, n, mixed, D.H, d2_pf_tap, d2_pf_tap_rows, cs);
      }
      stamp(R.stamp_i);
      float* attn_y = ybuf;
      uint64_t ar_seq = 0;
      int ar_slot = 0;
      const bool host_attn_fp16 = tpep && (tpep_view.host_mode != 0) && sp_sub && pf_tpep_fp16_wire_enabled(eff_hilo());
      const bool qsa_kv_only = (w.kind != model::LayerKind::GDN) && R.last_dead_opt && (l == R.NL - 1) && (sb.ffn_n <= 0);
      if (tpep && !qsa_kv_only) {
        ar_seq = ++tpep_seq;
        ar_slot = static_cast<int>(ar_seq & 1ull);
        attn_y = host_attn_fp16 ? ybuf_ar[ar_slot ^ 1] : ybuf_ar[ar_slot];
      }
      if (w.kind == model::LayerKind::GDN) {
        const bool gdn_in_native = w_native_or_f32_ok(w.qkv) && w_native_or_f32_ok(w.z) &&
                                   w_native_or_f32_ok(w.alpha) && w_native_or_f32_ok(w.beta);
        const bool gdn_in_cublas = w_cublas_or_f32_ok(w.qkv) && w_cublas_or_f32_ok(w.z) &&
                                   w_cublas_or_f32_ok(w.alpha) && w_cublas_or_f32_ok(w.beta);
        const size_t gdn_in_w = std::max(
            static_cast<size_t>(w.qkv.nrows) * static_cast<size_t>(w.qkv.ncols),
            static_cast<size_t>(w.z.nrows) * static_cast<size_t>(w.z.ncols));
        const bool keep_mix_xhi = sp_sub || (!pf_repro_or_exact() && !eff_hilo() && ((D.H & 3) == 0));
        prep_dense(mixed, D.H, D.H, n, PA, gdn_in_w, gdn_in_native, gdn_in_cublas, keep_mix_xhi);
        gemm(w.qkv, PA, n, qkvb, D.conv_dim);
        gemm(w.z, PA, n, zb, D.v_heads * D.vd);
        const bool ab_f32_pair = !pf_repro_or_exact() && !eff_hilo() &&
                                 w.alpha.lora_slot < 0 && w.beta.lora_slot < 0 &&
                                 w.alpha.type == T_F32 && w.beta.type == T_F32 &&
                                 !w.alpha.hc_q8s && !w.beta.hc_q8s &&
                                 w.alpha.nrows == D.v_heads && w.beta.nrows == D.v_heads;
        if (!ab_f32_pair ||
            !pf_tpep_f32_pair_f16x(I.cfg.device, w.alpha.d, w.alpha.row_bytes, w.beta.d, w.beta.row_bytes,
                                   PA.raw_x, PA.raw_ldx, n, D.v_heads, D.H, ab_a, D.v_heads, ab_b, D.v_heads, cs)) {
          gemm(w.alpha, PA, n, ab_a, D.v_heads);
          gemm(w.beta, PA, n, ab_b, D.v_heads);
        }
        if (n >= 16 && pf_tpep_try_gdn_conv_ampere(I.cfg.device, I.cfg.card.cc_major, hk, rk, gk, I.d_slots, I.P, w.gl,
                                                   qkvb, w.conv_w, D, n, conv_out, cs)) {
          // Stage A4 Ampere fast GDN conv launched
        } else if (n >= 16) {
          pf_gdn_conv_tiled_kernel<<<dim3(D.conv_dim / 128, (n + 15) / 16), 128, 0, cs>>>(
              hk, rk, gk, I.d_slots, I.P, w.gl, qkvb, w.conv_w, D, conv_out);
        } else {
          pf_gdn_conv_kernel<<<dim3(D.conv_dim / 128, n), 128, 0, cs>>>(
              hk, rk, gk, I.d_slots, I.P, w.gl, qkvb, w.conv_w, D, conv_out);
        }
        pf_gdn_hist_kernel<<<dim3((D.conv_dim + 255) / 256, sb.ng), 256, 0, cs>>>(grk, I.d_slots, I.P, w.gl, qkvb, D);
        int env_gch_min = 0;
        if (gdn_gch_ok) {
          const char* s = std::getenv("VX_PF_GDN_GCH");
          env_gch_min = (s && *s) ? std::atoi(s) : 128;
        }
        static const bool env_gch6_on = [] {
          const char* s = std::getenv("VX_PF_GCH6");
          return !s || !*s || std::atoi(s) != 0;
        }();
        static const int env_gch_compact = [] {
          const char* s = std::getenv("VX_PF_GCH_COMPACT");
          return (s && *s) ? std::atoi(s) : 1;
        }();
        const bool gch_tpep_shape = D.kd == 128 && D.vd == 128 && D.k_heads == 4 && D.v_heads == 12 && D.conv_dim == 2560;
        const bool gch_fn_tp2_shape = D.kd == 128 && D.vd == 128 && D.k_heads == 8 && D.v_heads == 24 && D.conv_dim == 5120;
        const bool gch_fn_shape = D.kd == 128 && D.vd == 128 && D.k_heads == 16 && D.v_heads == 48 && D.conv_dim == 10240;
        const bool gch_q4_shape = D.kd == 128 && D.vd == 128 && D.k_heads == 16 && D.v_heads == 32 && D.conv_dim == 8192;
        const bool gch_q4_tp2_shape = D.kd == 128 && D.vd == 128 && D.k_heads == 8 && D.v_heads == 16 && D.conv_dim == 4096;
        const bool gch_q4_tp4_shape = D.kd == 128 && D.vd == 128 && D.k_heads == 4 && D.v_heads == 8 && D.conv_dim == 2048;
        const bool gch_shape_ok = gch_fn_shape || gch_fn_tp2_shape || gch_tpep_shape || gch_q4_shape || gch_q4_tp2_shape || gch_q4_tp4_shape;
        const bool gch_mode_ok = gdn_gch_ok && I.cfg.sel.mode == Mode::Default && !I.cfg.sel.require_batch_invariance && !dbg &&
                                 gch_shape_ok && env_gch_min > 0;
        const bool use_gch6 = gch_mode_ok && I.cfg.card.cc_major >= 7 && env_gch6_on &&
                              env_gch_compact < 2 && optin_smem >= static_cast<int>(kPfGch6Smem);
        const bool gch_compact_shape_ok = gch_fn_shape || gch_tpep_shape || gch_q4_shape || gch_q4_tp2_shape || gch_q4_tp4_shape;
        const bool use_gch_compact = !use_gch6 && gch_mode_ok && gch_compact_shape_ok && I.cfg.card.cc_major >= 6 && env_gch_compact > 0 &&
                                     (I.cfg.card.cc_major < 7 || env_gch6_on || env_gch_compact >= 2) &&
                                     optin_smem >= static_cast<int>(kPfGchCompactSmem);
        int gch_min = (use_gch6 || use_gch_compact) ? env_gch_min : 0;
        bool has_gch = false, has_loop = false, dup_gch_req = false;
        int max_grp_n = 0;
        for (size_t gi = 0; gi < sb.groups.size(); ++gi) {
          const auto& gr = sb.groups[gi];
          if (gch_min > 0 && gr.n >= gch_min) {
            has_gch = true;
            max_grp_n = std::max(max_grp_n, gr.n);
            for (size_t gj = 0; gj < gi; ++gj)
              if (sb.groups[gj].req == gr.req) dup_gch_req = true;
          } else {
            has_loop = true;
          }
        }
        if (dup_gch_req) {
          gch_min = 0;
          has_gch = false;
          has_loop = true;
        }
        if (has_gch) {
#if defined(VX_ENABLE_TEST_HOOKS)
          static const unsigned force_ov = [] {
            const char* s_force_ov = std::getenv("VX_TEST_FORCE_GCH_OVERFLOW");
            return (s_force_ov && *s_force_ov && std::atoi(s_force_ov) != 0) ? kPfFlagGdnOverflow : 0u;
          }();
#else
          constexpr unsigned force_ov = 0u;
#endif
          const bool q4_v4_ok = use_gch6 && (gch_fn_shape || gch_fn_tp2_shape || gch_q4_tp4_shape || gch_q4_tp2_shape || gch_q4_shape);
          pf_gdn_save_state_kernel<<<dim3(D.v_heads, sb.ng), 256, 0, cs>>>(grk, I.d_slots, I.P, w.gl, D, gch_min, gdn_state_bak, gch_flag, force_ov);
          if (gch_tpep_shape || q4_v4_ok)
            pf_launch_gdn_gch_tpep(use_gch6, dim3(D.v_heads, sb.ng), cs, grk, I.d_slots, I.P, w.gl, conv_out, ab_a, ab_b,
                                   w.A, w.dt, D, ob, gch_min, gch_flag, max_grp_n);
          else if (gch_q4_shape && use_gch6)
            pf_gdn_gch6_q4_kernel<<<dim3(D.v_heads, sb.ng), 256, kPfGch6Smem, cs>>>(grk, I.d_slots, I.P, w.gl, conv_out, ab_a, ab_b,
                                                                                    w.A, w.dt, D, ob, gch_min, gch_flag);
          else if (gch_q4_shape)
            pf_gdn_gch_compact_q4_kernel<<<dim3(D.v_heads, sb.ng), 256, kPfGchCompactSmem, cs>>>(grk, I.d_slots, I.P, w.gl, conv_out, ab_a, ab_b,
                                                                                                 w.A, w.dt, D, ob, gch_min, gch_flag);
          else if (gch_q4_tp2_shape && use_gch6)
            pf_gdn_gch6_q4_tp2_kernel<<<dim3(D.v_heads, sb.ng), 256, kPfGch6Smem, cs>>>(grk, I.d_slots, I.P, w.gl, conv_out, ab_a, ab_b,
                                                                                        w.A, w.dt, D, ob, gch_min, gch_flag);
          else if (gch_q4_tp2_shape)
            pf_gdn_gch_compact_q4_tp2_kernel<<<dim3(D.v_heads, sb.ng), 256, kPfGchCompactSmem, cs>>>(grk, I.d_slots, I.P, w.gl, conv_out, ab_a, ab_b,
                                                                                                     w.A, w.dt, D, ob, gch_min, gch_flag);
          else if (gch_q4_tp4_shape && use_gch6)
            pf_gdn_gch6_q4_tp4_kernel<<<dim3(D.v_heads, sb.ng), 256, kPfGch6Smem, cs>>>(grk, I.d_slots, I.P, w.gl, conv_out, ab_a, ab_b,
                                                                                        w.A, w.dt, D, ob, gch_min, gch_flag);
          else if (gch_q4_tp4_shape)
            pf_gdn_gch_compact_q4_tp4_kernel<<<dim3(D.v_heads, sb.ng), 256, kPfGchCompactSmem, cs>>>(grk, I.d_slots, I.P, w.gl, conv_out, ab_a, ab_b,
                                                                                                     w.A, w.dt, D, ob, gch_min, gch_flag);
          else if (use_gch6)
            pf_gdn_gch6_kernel<<<dim3(D.v_heads, sb.ng), 256, kPfGch6Smem, cs>>>(grk, I.d_slots, I.P, w.gl, conv_out, ab_a, ab_b,
                                                                                 w.A, w.dt, D, ob, gch_min, gch_flag);
          else
            pf_gdn_gch_compact_kernel<<<dim3(D.v_heads, sb.ng), 256, kPfGchCompactSmem, cs>>>(grk, I.d_slots, I.P, w.gl, conv_out, ab_a, ab_b,
                                                                                              w.A, w.dt, D, ob, gch_min, gch_flag);
          pf_gdn_fallback_loop_kernel<<<dim3(D.v_heads, D.vd / 32, sb.ng), dim3(32, 4), 0, cs>>>(grk, I.d_slots, I.P, w.gl, conv_out, ab_a, ab_b,
                                                                                                  w.A, w.dt, D, ob, gch_min, gdn_state_bak, gch_flag, d_flags,
                                                                                                  d_gch_fallbacks);
        }
        if (has_loop)
          pf_gdn_loop_kernel<<<dim3(D.v_heads, D.vd / 32, sb.ng), dim3(32, 4), 0, cs>>>(grk, I.d_slots, I.P, w.gl, conv_out, ab_a, ab_b,
                                                                                        w.A, w.dt, D, ob, gch_min);
        const bool ob2_fused_xhi = !pf_repro_or_exact() && D.vd == 128;
        const size_t w_out_e = static_cast<size_t>(w.out.nrows) * static_cast<size_t>(w.out.ncols);
        const bool w_out_native = w_native_dense_ok(w.out);
        release_pa_ext_ws();
        const bool w_out_cublas = w_cublas_dense_ok(w.out);
        const bool skip_ob2_f32 =
            ob2_fused_xhi && !eff_hilo() && !dbg && w.out.lora_slot < 0 &&
            !device_shared() &&
            ((tpep && I.cfg.card.cc_major >= 7) || pf_fast_sm70()) &&
            pf_tpep_can_skip_prep_dense_ex(I.cfg.device, false, n, D.v_heads * D.vd, w_out_e,
                                           w_out_native, w_out_cublas, cs);
        if (ob2_fused_xhi) {
          pf_gdn_out_norm_f16_fused(I.cfg.device, hk, ob, zb, w.ssm_norm, D, n, ob2, !eff_hilo(), cs, skip_ob2_f32);
        } else {
          gdn_out_norm_kernel<<<dim3(D.v_heads, n), 128, 0, cs>>>(hk, ob, zb, w.ssm_norm, D, ob2);
          VX_CK(cudaGetLastError());
        }
        prep_dense(ob2, D.v_heads * D.vd, D.v_heads * D.vd, n, PA,
                   w_out_e, w_out_native, w_out_cublas, ob2_fused_xhi && !eff_hilo());
        gemm(w.out, PA, n, attn_y, D.H);
      } else {
        const int qq = D.q_heads * D.hd;
        const int ffp32 = fast_fp32_math();
        const bool qsa_in_native = w_native_dense_ok(w.q) && w_native_dense_ok(w.k) &&
                                   w_native_dense_ok(w.v) && w_native_dense_ok(w.iq) &&
                                   w_native_dense_ok(w.ik);
        const bool qsa_in_cublas = w_cublas_dense_ok(w.q) && w_cublas_dense_ok(w.k) &&
                                   w_cublas_dense_ok(w.v) && w_cublas_dense_ok(w.iq) &&
                                   w_cublas_dense_ok(w.ik);
        const size_t qsa_in_w = static_cast<size_t>(w.q.nrows) * static_cast<size_t>(w.q.ncols);
        const bool keep_mix_xhi = sp_sub || (!pf_repro_or_exact() && !eff_hilo() && ((D.H & 3) == 0));
        prep_dense(mixed, D.H, D.H, n, PA, qsa_in_w, qsa_in_native, qsa_in_cublas, keep_mix_xhi);
        if (qsa_kv_only) {
          gemm(w.k, PA, n, kb, D.kv_heads * D.hd);
          gemm(w.v, PA, n, vb, D.kv_heads * D.hd);
          gemm(w.ik, PA, n, rkb, D.ix_dim);
          launch_pf_qsa_prep<true>(dim3(D.kv_heads + 1, n), cs, hk, rk, gk, I.d_slots, I.P, w.ql, qg, kb, vb, iqb, rkb, w.q_norm, w.k_norm, w.iq_norm, w.ik_norm, I.d_inv_freq, D, q_out, iq_out, ffp32);
          pf_qsa_ring_kernel<<<sb.ng, 128, 0, cs>>>(grk, I.d_slots, I.P, w.ql, rkb, D);
          VX_CK(cudaGetLastError());
          if (k < static_cast<int>(R.sp_dirty.size())) R.sp_dirty[k] = 0;
          stamp(R.stamp_i);
          stamp(R.stamp_i);
          stamp(R.stamp_i);
          stamp(R.stamp_i);
          continue;
        }
        gemm(w.q, PA, n, qg, 2 * qq);
        gemm(w.k, PA, n, kb, D.kv_heads * D.hd);
        gemm(w.v, PA, n, vb, D.kv_heads * D.hd);
        gemm(w.iq, PA, n, iqb, D.ix_heads * D.ix_dim);
        gemm(w.ik, PA, n, rkb, D.ix_dim);
        launch_pf_qsa_prep<false>(dim3(D.q_heads + D.kv_heads + D.ix_heads + 1, n), cs, hk, rk, gk, I.d_slots, I.P, w.ql, qg, kb, vb, iqb, rkb, w.q_norm, w.k_norm, w.iq_norm, w.ik_norm, I.d_inv_freq, D, q_out, iq_out, ffp32);
        pf_qsa_ring_kernel<<<sb.ng, 128, 0, cs>>>(grk, I.d_slots, I.P, w.ql, rkb, D);
        VX_CK(cudaGetLastError());
        const bool far_ok = I.cfg.sel.mode == Mode::Default && !I.cfg.sel.require_batch_invariance &&
                            I.reg.find("pf_moe_far", kAnyFormat, 2048, I.cfg.card, I.cfg.sel) != nullptr;
        int far_ix_blocks = 0;
        if (far_ok) {
          const char* s_ix = std::getenv("VX_PF_FAR_IX_BLOCKS");
          const int env_far_ix = (s_ix && *s_ix) ? std::atoi(s_ix) : -1;
          far_ix_blocks = env_far_ix >= 0 ? env_far_ix : 128;
        }
        Dims D_qsa = D;
        if (sb.far && far_ix_blocks > 0 && far_ix_blocks < D.ix_top_blocks) D_qsa.ix_top_blocks = far_ix_blocks;
        for (size_t bi = 0; bi < R.selb.size(); ++bi) {
          const SelBlock& bk = R.selb[bi];
          if (bk.r0 < sb.r0 || bk.r0 >= sb.r0 + n) continue;  // the indexer blocks of this sub-chunk
          const int lr = bk.r0 - sb.r0;
          const exec::WindowHeader* hs_ = R.dh + bk.hdr;
          const exec::Row* rb = R.drows_d + bk.r0;
          // Ampere v4: Merge contiguous dense causal SelBlocks of the same request into ONE full-SM FA2 launch
          // and skip all redundant launch_qsa_select calls (FA2 dense causal does not read sel / n_sel!).
          if (bk.nb <= D_qsa.ix_top_blocks && D.hd == kPfAttnHd && attn_tc_ok && cfg.attn_tc && !pf_repro_or_exact()) {
            int merged_n = bk.n;
            size_t bi_end = bi;
            while (bi_end + 1 < R.selb.size()) {
              const SelBlock& nxt = R.selb[bi_end + 1];
              if (nxt.r0 < sb.r0 || nxt.r0 >= sb.r0 + n) break;
              if (nxt.nb > D_qsa.ix_top_blocks || nxt.req != bk.req || nxt.r0 != bk.r0 + merged_n) break;
              merged_n += nxt.n;
              ++bi_end;
            }
            if (pf_tpep_try_launch_qsa_attn_ampere(
                    I.cfg.card.cc_major, optin_smem, true, merged_n, cs,
                    hs_, R.drows_d + bk.r0, I.d_slots, I.P, w.ql,
                    q_out + static_cast<size_t>(lr) * qq, qg + static_cast<size_t>(lr) * qq * 2,
                    nullptr, nullptr, I.sel_stride, D, att + static_cast<size_t>(lr) * qq, eff_hilo())) {
              VX_CK(cudaGetLastError());
              bi = bi_end;
              continue;
            }
          }
          const float* iqr = iq_out + static_cast<size_t>(lr) * D.ix_heads * D.ix_dim;
          cudaEvent_t idx_e0 = nullptr, idx_e1 = nullptr;
          if (cfg.timing) {
            VX_CK(cudaEventCreate(&idx_e0));
            VX_CK(cudaEventCreate(&idx_e1));
            R.idx_ev.push_back(idx_e0);
            R.idx_ev.push_back(idx_e1);
            VX_CK(cudaEventRecord(idx_e0, cs));
          }
          if (bk.nb > D_qsa.ix_top_blocks && cfg.idx_tc && I.cfg.card.cc_major >= 7 && D.ix_heads == 4) {  // v2: certified tensor-core selection (pf_idx.cuh)
            int& cv = conv[static_cast<size_t>(bk.req) * I.n_qsa + w.ql];
            if (bk.nb > cv) {
              pf_idx_p16_kernel<<<((bk.nb - cv) * 32 + 255) / 256, 256, 0, cs>>>(I.d_slots, bk.req, I.P, w.ql, cv, bk.nb, D, ist, iflag);
              cv = bk.nb;
            }
            launch_pf_idx_certified(rb, bk.n, bk.nb, w.ql, iqr, D_qsa);
          } else {  // v1: S1's exact scores for the block's rows, S1's selection (or bit-identical 16-part split-select on >= 16K ctx)
            if (bk.nb > D_qsa.ix_top_blocks) {
              launch_qsa_scores(rb, bk.n, bk.nb, w.ql, iqr, D_qsa);
              VX_CK(cudaGetLastError());
            }
            launch_qsa_select(hs_, rb, bk.n, bk.nb, scores, D_qsa, sel, n_sel, I.sel_stride, cs);
          }
          if (cfg.timing) VX_CK(cudaEventRecord(idx_e1, cs));
          if (D.hd == kPfAttnHd && attn_tc_ok && cfg.attn_tc && !pf_repro_or_exact() &&
              pf_tpep_try_launch_qsa_attn_ampere(
                  I.cfg.card.cc_major, optin_smem, false, bk.n, cs,
                  hs_, R.drows_d + bk.r0, I.d_slots, I.P, w.ql,
                  q_out + static_cast<size_t>(lr) * qq, qg + static_cast<size_t>(lr) * qq * 2,
                  sel, n_sel, I.sel_stride, D, att + static_cast<size_t>(lr) * qq, eff_hilo())) {
            // Native Ampere FA2 (dense causal) or coalesced double-buffered sparse QSA launched.
          } else if (D.hd == kPfAttnHd && D.q_heads == D.kv_heads * 4 && attn_tc_ok && cfg.attn_tc &&
              pf_tpep_qsa_attn_tc_g4_supported(I.P.kv_mode, I.cfg.card.cc_major, optin_smem))
            pf_launch_qsa_attn_tc_g4(dim3(bk.n, D.kv_heads), cs,
                                     hs_, R.drows_d + bk.r0, I.d_slots, I.P, w.ql, q_out + static_cast<size_t>(lr) * qq, qg + static_cast<size_t>(lr) * qq * 2, sel,
                                     n_sel, I.sel_stride, D, att + static_cast<size_t>(lr) * qq, eff_hilo());
          else if (attn_tc())
            launch_pf_qsa_attn_tc(dim3(bk.n, D.kv_heads), sizeof(PfAttnSmem), cs,
                                  hs_, R.drows_d + bk.r0, I.d_slots, I.P, w.ql, q_out + static_cast<size_t>(lr) * qq, qg + static_cast<size_t>(lr) * qq * 2, sel,
                                  n_sel, I.sel_stride, D, att + static_cast<size_t>(lr) * qq);
          else if (D.hd == kPfAttnHd && D.q_heads == D.kv_heads * 6 && attn_tc_ok && cfg.attn_tc &&
                   pf_tpep_qsa_attn_tc_g6_supported(I.P.kv_mode, I.cfg.card.cc_major, optin_smem))
            pf_launch_qsa_attn_tc_g6(dim3(bk.n, D.kv_heads), cs,
                                     hs_, R.drows_d + bk.r0, I.d_slots, I.P, w.ql, q_out + static_cast<size_t>(lr) * qq, qg + static_cast<size_t>(lr) * qq * 2, sel,
                                     n_sel, I.sel_stride, D, att + static_cast<size_t>(lr) * qq, eff_hilo());
          else if (((D.q_heads / D.kv_heads) % 6) == 0 && optin_smem >= static_cast<int>(pf_attn_smem(I.sel_stride, 6) + 6400))
            launch_pf_qsa_attn<6>(dim3(D.kv_heads * (D.q_heads / D.kv_heads / 6), bk.n), pf_attn_smem(I.sel_stride, 6), cs,
                                  hs_, R.drows_d + bk.r0, I.d_slots, I.P, w.ql, q_out + static_cast<size_t>(lr) * qq, qg + static_cast<size_t>(lr) * qq * 2, sel,
                                  n_sel, I.sel_stride, D, att + static_cast<size_t>(lr) * qq);
          else if (((D.q_heads / D.kv_heads) % 4) == 0 && optin_smem >= static_cast<int>(pf_attn_smem(I.sel_stride, 4) + 6400))
            launch_pf_qsa_attn<4>(dim3(D.kv_heads * (D.q_heads / D.kv_heads / 4), bk.n), pf_attn_smem(I.sel_stride, 4), cs,
                                  hs_, R.drows_d + bk.r0, I.d_slots, I.P, w.ql, q_out + static_cast<size_t>(lr) * qq, qg + static_cast<size_t>(lr) * qq * 2, sel,
                                  n_sel, I.sel_stride, D, att + static_cast<size_t>(lr) * qq);
          else if (((D.q_heads / D.kv_heads) % 3) == 0)
            launch_pf_qsa_attn<3>(dim3(D.kv_heads * (D.q_heads / D.kv_heads / 3), bk.n), pf_attn_smem(I.sel_stride, 3), cs,
                                  hs_, R.drows_d + bk.r0, I.d_slots, I.P, w.ql, q_out + static_cast<size_t>(lr) * qq, qg + static_cast<size_t>(lr) * qq * 2, sel,
                                  n_sel, I.sel_stride, D, att + static_cast<size_t>(lr) * qq);
          else
            launch_pf_qsa_attn<2>(dim3(D.kv_heads * (D.q_heads / D.kv_heads / 2), bk.n), pf_attn_smem(I.sel_stride, 2), cs,
                                  hs_, R.drows_d + bk.r0, I.d_slots, I.P, w.ql, q_out + static_cast<size_t>(lr) * qq, qg + static_cast<size_t>(lr) * qq * 2, sel,
                                  n_sel, I.sel_stride, D, att + static_cast<size_t>(lr) * qq);
          VX_CK(cudaGetLastError());
        }
        prep_dense(att, qq, qq, n, PA,
                   static_cast<size_t>(w.o.nrows) * static_cast<size_t>(w.o.ncols),
                   w_native_dense_ok(w.o), w_cublas_dense_ok(w.o));
        gemm(w.o, PA, n, attn_y, D.H);
      }
      if (host_attn_fp16) {
        pf_tpep_pack_ybuf(attn_y, ybuf_ar[ar_slot], D.H, n, true, cs);
      }
      const bool term_dead_pre = R.last_dead_opt && (l == R.NL - 1);
      const bool fuse_attn_inj_ffn_norm =
          !sp_sub && !tpep && !pf_repro_or_exact() && !term_dead_pre &&
          ((D.H & 3) == 0) && D.H <= 4096 && w.hc_ffn.norm != nullptr &&
          (pa_hch_cap <= 0 || n <= pa_hch_cap);
      const bool ffn_hc_f16_io = fuse_attn_inj_ffn_norm && can_hc_f16_io(w.hc_ffn, n);
      if (sp_sub) {
        pf_tpep_rs_inject(tpep_view, ar_slot, ar_seq, n, inj, hy, eff_hilo(), cs, pf_repro_or_exact());
        R.sp_dirty[k] = 1;
      } else if (tpep) {
        pf_tpep_allreduce_inject(tpep_view, ar_slot, ar_seq, n, inj, hy, cs);
      } else if (fuse_attn_inj_ffn_norm) {
        release_pa_ext_ws();
        pf_inject_hc_norm_f16_fused(I.cfg.device, hk, ybuf, inj, w.hc_ffn.norm, D, n, hy, normed,
                                    !eff_hilo(), cs, ffn_hc_f16_io);
      } else if (!pf_repro_or_exact() && ((D.H & 3) == 0)) {
        pf_inject_v4_fused(hk, ybuf, inj, D, n, hy, cs);
      } else {
        inject_kernel<<<dim3((D.H + 255) / 256, n), 256, 0, cs>>>(hk, ybuf, inj, D, hy);
        VX_CK(cudaGetLastError());
      }
      stamp(R.stamp_i);
      const bool term_dead = R.last_dead_opt && (l == R.NL - 1);
      if (term_dead && sb.ffn_n <= 0) {
        if (k < static_cast<int>(R.sp_dirty.size())) R.sp_dirty[k] = 0;
        stamp(R.stamp_i);
        stamp(R.stamp_i);
        stamp(R.stamp_i);
        continue;
      }
      if (term_dead && tpep && R.sp_dirty[k]) {
        const uint64_t hseq = ++tpep_seq;
        ++tpep_seq;
        pf_tpep_allgather_hyper(tpep_view, hseq, sb.r0, n, cur_hyper(), cs);
        R.sp_dirty[k] = 0;
      }
      const int n_f = term_dead ? sb.ffn_n : n;
      const exec::WindowHeader* hk_f = term_dead ? (R.dh + R.lffn_hdr0 + k) : hk;
      const exec::WindowHeader* hc_f = term_dead ? (R.dh + R.lffn_hdr0 + R.nsub + k) : hc;
      float* hy_f = term_dead ? (cur_hyper() + static_cast<size_t>(sb.ffn_r0) * D.HCH) : hy;

      const int cfg_far_topk = (cfg.far_topk >= 0) ? cfg.far_topk : I.cfg.sel.pf_far_topk;
      const bool def_mode = I.cfg.sel.mode == Mode::Default && !I.cfg.sel.require_batch_invariance &&
                            cfg_far_topk != 0 &&
                            I.reg.find("pf_moe_far", kAnyFormat, 2048, I.cfg.card, I.cfg.sel) != nullptr;
      int far_topk = 0, far_topk2 = 0, far_renorm = 0, near_l28_topk = 0;
      if (def_mode) {
        const char* s_tk = std::getenv("VX_PF_FAR_TOPK");
        const int env_far_topk = (s_tk && *s_tk) ? std::atoi(s_tk) : -1;
        const char* s_tk2 = std::getenv("VX_PF_FAR_TOPK2");
        const int env_far_topk2 = (s_tk2 && *s_tk2) ? std::atoi(s_tk2) : -1;
        const char* s_rn = std::getenv("VX_PF_FAR_RENORM");
        far_renorm = (s_rn && *s_rn) ? std::atoi(s_rn) : 0;
        const char* s_nl = std::getenv("VX_PF_NEAR_L28_TOPK");
        near_l28_topk = (s_nl && *s_nl) ? std::atoi(s_nl) : 0;
        far_topk = cfg_far_topk >= 0 ? cfg_far_topk : (env_far_topk >= 0 ? env_far_topk : 4);
        far_topk2 = cfg_far_topk >= 0 ? cfg_far_topk : (env_far_topk2 >= 0 ? env_far_topk2 : 4);
      }
      int k_keep = D.n_used;
      if (sb.very_far && far_topk2 > 0 && far_topk2 < D.n_used) k_keep = far_topk2;
      else if (sb.far && far_topk > 0 && far_topk < D.n_used) k_keep = far_topk;
      else if (def_mode && !sb.far && l >= 28 && near_l28_topk > 0 && near_l28_topk < D.n_used) k_keep = near_l28_topk;
      const float pf_route_tau = (cfg.route_tau >= 0.f) ? cfg.route_tau : I.cfg.sel.route_tau;
      const bool use_pf_tau = (pf_route_tau > 0.f && I.cfg.sel.mode == Mode::Default &&
                               !I.cfg.sel.require_batch_invariance && !dbg &&
                               I.reg.find("pf_moe_tau", kAnyFormat, 2048, I.cfg.card, I.cfg.sel) != nullptr);

      const bool sp_ffn = sp_sub && !term_dead;
      bool ffn_pa_prepped_full = true;
      if (sp_ffn) {
        int r_lo = 0, n_loc = 0;
        pf_tpep_sp_range(tpep_view.rank, tpep_view.world, n_f, r_lo, n_loc);
        const uint64_t ag2_seq = ++tpep_seq;
        const int ag2_slot = static_cast<int>(ag2_seq & 1ull);
        const bool fp16_w = pf_tpep_fp16_wire_enabled(eff_hilo());
        float* mix_loc = fp16_w ? (mixed + static_cast<size_t>(r_lo) * D.H) : ybuf_ar[ag2_slot];
        hc_mix_sp(w.hc_ffn, hk_f, hy_f + static_cast<size_t>(r_lo) * D.HCH, n_loc,
                  ybuf_ar[ag2_slot], fp16_w ? mix_loc : nullptr);
        const bool rtr_native = w_native_dense_ok(w.router) && w_native_or_f32_ok(w.shg);
        const bool rtr_cublas = w_cublas_dense_ok(w.router) && w_cublas_or_f32_ok(w.shg);
        prep_dense(mix_loc, D.H, D.H, n_loc, PA,
                   static_cast<size_t>(w.router.nrows) * static_cast<size_t>(w.router.ncols),
                   rtr_native, rtr_cublas);
        gemm(w.router, PA, n_loc, rlog, D.n_expert);
        gemm(w.shg, PA, n_loc, shl, 1);
        const size_t rstride = static_cast<size_t>((n_loc * k_keep + 31) & ~31);
        int32_t* chosen_loc = reinterpret_cast<int32_t*>(rbuf_ar[ag2_slot]);
        float* wts_loc = rbuf_ar[ag2_slot] + rstride;
        float* sg_loc = rbuf_ar[ag2_slot] + 2 * rstride;
        if (k_keep >= D.n_used && !pf_repro_or_exact() && D.n_expert > 0 && D.n_expert <= 512 &&
            (D.n_expert % 4) == 0 && (D.n_used == 8 || D.n_used == 10)) {
          dense::launch_moe_route2(n_loc, hk_f, rlog, shl, D, chosen_loc, wts_loc, sg_loc, fast_fp32_math(), cs);
        } else {
          pf_moe_route_kernel<<<n_loc, 512, 0, cs>>>(hk_f, rlog, shl, D, k_keep, far_renorm, chosen_loc, wts_loc, sg_loc, fast_fp32_math());
        }
        if (use_pf_tau) {
          pf_route_tau_drop_kernel<<<(n_loc + 127) / 128, 128, 0, cs>>>(chosen_loc, wts_loc, n_loc, k_keep, pf_route_tau);
        }
        VX_CK(cudaGetLastError());
        pf_tpep_ag_ffn(tpep_view, ag2_slot, ag2_seq, n_f, k_keep, mixed, chosen, wts, sg, eff_hilo(), cs);
        const bool sh_native = w_native_dense_ok(w.gate_sh) && w_native_dense_ok(w.up_sh);
        const bool sh_cublas = w_cublas_dense_ok(w.gate_sh) && w_cublas_dense_ok(w.up_sh);
        const bool defer_sp_prep = !eff_hilo() && !pf_repro_or_exact() && (sh_native || sh_cublas) &&
                                   quant::fitq::is_fitq(static_cast<int>(w.t_gu)) && quant::fitq::is_fitq(static_cast<int>(w.t_down));
        if (defer_sp_prep) {
          const size_t sh_w = std::max(static_cast<size_t>(w.gate_sh.nrows) * static_cast<size_t>(w.gate_sh.ncols),
                                       static_cast<size_t>(w.up_sh.nrows) * static_cast<size_t>(w.up_sh.ncols));
          ffn_pa_prepped_full = !prep_dense(mixed, D.H, D.H, n_f, PA, sh_w, sh_native, sh_cublas, true);
        } else {
          prep(mixed, D.H, D.H, n_f, PA);
        }
      } else {
        hc_mix(w.hc_ffn, hk_f, hy_f, n_f, fuse_attn_inj_ffn_norm, ffn_hc_f16_io);
        const bool ffn_in_native = w_native_or_f32_ok(w.router) && w_native_or_f32_ok(w.shg) &&
                                   w_native_or_f32_ok(w.gate_sh) && w_native_or_f32_ok(w.up_sh);
        const bool ffn_in_cublas = w_cublas_or_f32_ok(w.router) && w_cublas_or_f32_ok(w.shg) &&
                                   w_cublas_or_f32_ok(w.gate_sh) && w_cublas_or_f32_ok(w.up_sh);
        const bool defer_pa_prep = !eff_hilo() && !pf_repro_or_exact() && (ffn_in_native || ffn_in_cublas) &&
                                   quant::fitq::is_fitq(static_cast<int>(w.t_gu)) && quant::fitq::is_fitq(static_cast<int>(w.t_down));
        if (defer_pa_prep) {
          const size_t ffn_in_w = std::max({
              static_cast<size_t>(w.router.nrows) * static_cast<size_t>(w.router.ncols),
              static_cast<size_t>(w.gate_sh.nrows) * static_cast<size_t>(w.gate_sh.ncols),
              static_cast<size_t>(w.up_sh.nrows) * static_cast<size_t>(w.up_sh.ncols)});
          ffn_pa_prepped_full = !prep_dense(mixed, D.H, D.H, n_f, PA, ffn_in_w, ffn_in_native, ffn_in_cublas, ((D.H & 3) == 0));
        } else {
          prep(mixed, D.H, D.H, n_f, PA);
        }
        gemm(w.router, PA, n_f, rlog, D.n_expert);
        if (dbg_rl && R.pi == 0)  // diagnosis: the router logits of the sub-chunk's rows at this layer
          VX_CK(cudaMemcpyAsync(dbg_rl + (static_cast<size_t>(l) * dbg_rows + sb.r0) * D.n_expert, rlog,
                                sizeof(float) * std::min(n_f, dbg_rows - sb.r0) * D.n_expert, cudaMemcpyDeviceToHost, cs));
        gemm(w.shg, PA, n_f, shl, 1);
        if (k_keep >= D.n_used && !pf_repro_or_exact() && D.n_expert > 0 && D.n_expert <= 512 &&
            (D.n_expert % 4) == 0 && (D.n_used == 8 || D.n_used == 10)) {
          dense::launch_moe_route2(n_f, hk_f, rlog, shl, D, chosen, wts, sg, fast_fp32_math(), cs);
        } else {
          pf_moe_route_kernel<<<n_f, 512, 0, cs>>>(hk_f, rlog, shl, D, k_keep, far_renorm, chosen, wts, sg, fast_fp32_math());
        }
        if (use_pf_tau) {
          pf_route_tau_drop_kernel<<<(n_f + 127) / 128, 128, 0, cs>>>(chosen, wts, n_f, k_keep, pf_route_tau);
          VX_CK(cudaGetLastError());
        }
      }
      const int cells = n_f * k_keep;
      static const int env_pf_t64_moe = [] {
        const char* s = std::getenv("VX_PF_T64_MOE");
        return (s && *s) ? std::atoi(s) : 1;
      }();
      const bool dev_shared = device_shared();
      const bool use_tpep_moe_plan = (tpep != nullptr) ||
                                     (!dev_shared && pf_fast_sm70() && env_pf_t64_moe != 0 && D.n_expert <= 512);
      const bool allow_t64_tiles = !pf_repro_or_exact() && !dev_shared &&
                                   ((tpep != nullptr) || (pf_fast_sm70() && env_pf_t64_moe != 0 && D.n_expert <= 512));
      if (use_tpep_moe_plan) {
        pf_tpep_moe_plan(chosen, cells, tpep ? I.tp_ep_lo : 0, tpep ? I.tp_ep_hi : D.n_expert, eptr, cnt, off, fill, tiles, n_tiles,
                         d_route + static_cast<size_t>(l) * D.n_expert, d_flags, order, cs, allow_t64_tiles);
      } else {
        pf_tpep_clear_moe_ntiles(I.cfg.device);
        pf_moe_hist_kernel<<<(cells + 255) / 256, 256, 0, cs>>>(chosen, cells, cnt);
        pf_moe_plan_kernel<<<1, 512, 0, cs>>>(cnt, eptr, off, fill, tiles, n_tiles, d_route + static_cast<size_t>(l) * D.n_expert,
                                              D.n_expert, d_flags, order);
        pf_moe_scatter_kernel<<<(cells + 255) / 256, 256, 0, cs>>>(chosen, cells, off, fill, order);
        VX_CK(cudaGetLastError());
      }
      // the tokens' prepared rows in expert order (before the wait for the streamed experts): a tile's cells become
      // consecutive rows, so a fragment load touches one or two 128-byte lines instead of 8; the same values
      const size_t npos_need = static_cast<size_t>(cells) + 8 * static_cast<size_t>(tpep ? n_ep_local : D.n_expert);
      if (npos_need > cpos_cap)
        fail("prefill: MoE gather positions {} exceed workspace capacity {}", npos_need, cpos_cap);
      const int npos = static_cast<int>(npos_need);
      const int use_hilo = eff_hilo() ? 1 : 0;
      const int moe_n_local = tpep ? n_ep_local : D.n_expert;
      const int moe_ep_lo = tpep ? I.tp_ep_lo : 0;
      const bool fitq_cublas_moe = !use_hilo && !pf_repro_or_exact() && !dev_shared &&
                                   (w.slab_gu == static_cast<int64_t>(D.ff) * (w.slab_gu / D.ff)) &&
                                   pf_ampere_fitq_cublas_moe_available(I.cfg.device, I.cfg.card.cc_major,
                                                                       w.t_gu, w.t_down, n_f, moe_n_local, D.H, D.ff, k_keep, npos);
      const bool fitq_t64_ok = allow_t64_tiles && use_tpep_moe_plan && !dev_shared &&
                               pf_fitq_t64_available(I.cfg.card.cc_major) && pf_tpep_is_t64_ntiles(n_tiles);
      const bool fitq_gu_prerot = fitq_t64_ok && quant::fitq::is_fitq(static_cast<int>(w.t_gu)) && ((D.H % 128) == 0);
      const bool fitq_dn_prerot = fitq_t64_ok && quant::fitq::is_fitq(static_cast<int>(w.t_down)) && ((D.ff % 128) == 0);
      if (!fitq_cublas_moe) {
        if (fitq_imma_ws_on || !PB.h || !PG.h || !yfx || !gbuf || !ubuf || !hbuf)
          fail("prefill: FITQ IMMA unified workspace fallback unavailable (fitq_imma_ws_on={})", fitq_imma_ws_on ? 1 : 0);
        if (!ffn_pa_prepped_full) {
          prep(mixed, D.H, D.H, n_f, PA);
          ffn_pa_prepped_full = true;
        }
        if (fitq_gu_prerot) {
          pf_fitq_gather_x_kernel<<<(npos + 7) / 8, 256, 0, cs>>>(PA.h, PA.l, PA.s, order, npos, D.H, k_keep, use_hilo,
                                                                  PG.h, PG.l, PG.s, PG.sum, n_tiles);
        } else {
          pf_gather_x_kernel<<<(npos + 7) / 8, 256, 0, cs>>>(PA.h, PA.l, PA.s, PA.sum, order, npos, D.H, k_keep, use_hilo,
                                                             PG.h, PG.l, PG.s, PG.sum, n_tiles);
        }
        VX_CK(cudaGetLastError());
      }
      stamp(R.stamp_i);
      static const int sh_before_wait_env = [] {
        const char* s = std::getenv("VX_PF_SHARED_BEFORE_WAIT");
        return (s && *s) ? (std::atoi(s) != 0 ? 1 : 0) : -1;
      }();
      const bool sh_before_wait = (sh_before_wait_env >= 0) ? (sh_before_wait_env != 0) : (!tpep && !pf_repro_or_exact());
      // Do not overwrite PA.raw_x before routed F32 exact GEMM reads it.
      const bool sh_early = sh_before_wait && !waited && !sbuf.empty() && !(w.t_gu == T_F32 && !pf_f32_tc_active());
      if (sh_early) {
        const int fs = w.gate_sh.nrows;
        gemm(w.gate_sh, PA, n_f, gs, fs);
        gemm(w.up_sh, PA, n_f, us, fs);
        release_pa_ext_ws();
        const bool hs_fused_xhi = !pf_repro_or_exact() && ((fs & 3) == 0);
        const size_t w_dsh_e = static_cast<size_t>(w.down_sh.nrows) * static_cast<size_t>(w.down_sh.ncols);
        const bool w_dsh_native = w_native_dense_ok(w.down_sh);
        const bool w_dsh_cublas = w_cublas_dense_ok(w.down_sh);
        const bool skip_hs_f32 =
            hs_fused_xhi && !eff_hilo() && !dbg && w.down_sh.lora_slot < 0 &&
            !device_shared() &&
            ((tpep && I.cfg.card.cc_major >= 7) || pf_fast_sm70()) &&
            pf_tpep_can_skip_prep_dense_ex(I.cfg.device, false, n_f, fs, w_dsh_e,
                                           w_dsh_native, w_dsh_cublas, cs);
        if (hs_fused_xhi) {
          pf_silu_mul_f16_fused(I.cfg.device, hk_f, gs, us, fs, n_f, hs, !eff_hilo(), cs, skip_hs_f32);
        } else {
          silu_mul_kernel<<<dim3((fs + 255) / 256, std::min(n_f, 65535)), 256, 0, cs>>>(hk_f, gs, us, fs, hs, n_f);
          VX_CK(cudaGetLastError());
        }
        prep_dense(hs, fs, fs, n_f, PA, w_dsh_e, w_dsh_native, w_dsh_cublas, hs_fused_xhi && !eff_hilo());
        ffn_pa_prepped_full = false;
        gemm(w.down_sh, PA, n_f, ds, D.H);
      }
      if (!waited) {  // the layer's streamed experts
        VX_CK(cudaEventRecord(R.evw0[g], cs));
        if (!sbuf.empty()) VX_CK(cudaStreamWaitEvent(cs, ev_ready[b], 0));
        VX_CK(cudaEventRecord(R.evw1[g], cs));
        waited = true;
      }
      bool used_fitq_cublas_moe = false;
      if (fitq_cublas_moe) {
        used_fitq_cublas_moe = pf_ampere_fitq_cublas_moe_run(
            I.cfg.device, w.t_gu, w.t_down, mixed, D.H,
            fill, off, order, n_tiles, eptr, moe_ep_lo, w.slab_gu, w.slab_gu / D.ff, w.down_row,
            n_f, moe_n_local, D.H, D.ff, k_keep, npos, d_flags, cs);
        if (!used_fitq_cublas_moe) {
          if (fitq_imma_ws_on || !PB.h || !PG.h || !yfx || !gbuf || !ubuf || !hbuf)
            fail("prefill: FITQ IMMA unified workspace fallback unavailable (fitq_imma_ws_on={})", fitq_imma_ws_on ? 1 : 0);
          if (!ffn_pa_prepped_full) {
            prep(mixed, D.H, D.H, n_f, PA);
            ffn_pa_prepped_full = true;
          }
          if (fitq_gu_prerot) {
            pf_fitq_gather_x_kernel<<<(npos + 7) / 8, 256, 0, cs>>>(PA.h, PA.l, PA.s, order, npos, D.H, k_keep, use_hilo,
                                                                    PG.h, PG.l, PG.s, PG.sum, n_tiles);
          } else {
            pf_gather_x_kernel<<<(npos + 7) / 8, 256, 0, cs>>>(PA.h, PA.l, PA.s, PA.sum, order, npos, D.H, k_keep, use_hilo,
                                                               PG.h, PG.l, PG.s, PG.sum, n_tiles);
          }
          VX_CK(cudaGetLastError());
        }
      }
      if (!used_fitq_cublas_moe) {
        if (fitq_imma_ws_on || !PB.h || !PG.h || !yfx || !gbuf || !ubuf || !hbuf)
          fail("prefill: FITQ IMMA unified workspace fallback unavailable (fitq_imma_ws_on={})", fitq_imma_ws_on ? 1 : 0);
        const unsigned gy = static_cast<unsigned>(std::min(max_tiles, (cells + kPfTok - 1) / kPfTok + (tpep ? n_ep_local : D.n_expert)));
        PfGemmArgs a{};
        a.row_bytes = w.slab_gu / D.ff;
        a.M = D.ff;
        a.K = D.H;
        a.xh = PG.h, a.xl = PG.l, a.xs = PG.s, a.xsum = PG.sum;
        a.tiles = tiles, a.n_tiles = n_tiles, a.order = order;
        a.pos_x = 1, a.pos_o = 1;  // the gathered row in, one h row per position out
        a.fitq_prerot = fitq_gu_prerot ? 1 : 0;
        a.exact_f32 = pf_f32_tc_active() ? 0 : 1;
        if (w.t_gu == T_F32 && a.exact_f32) {
          a.raw_x = PA.raw_x, a.raw_ldx = PA.raw_ldx;
          a.pos_x = 0, a.x_div = k_keep;
        }
        a.ldy = D.ff;
        a.hilo = use_hilo;
        a.sm61_dp4a = pf_repro_or_exact() ? 0 : -1;
        a.flags = d_flags;
        const dim3 gu_grid((D.ff + kPfRows - 1) / kPfRows, gy);
        if (tpep && !fitq_gu_prerot && pf_tpep_launch_moe_gu_silu(w.t_gu, a, w.slab_gu, hbuf, gu_grid, cs)) {
          PB.raw_x = hbuf;
          PB.raw_ldx = D.ff;
          pf_tpep_prep_x_dyn(hbuf, D.ff, npos, n_tiles, order, PB.h, use_hilo ? PB.l : nullptr, PB.s, PB.sum, cs);
        } else {
          a.w_off = 0;
          a.y = gbuf;
          pf_launch(w.t_gu, a, gu_grid, cs);
          a.w_off = w.slab_gu;
          a.y = ubuf;
          pf_launch(w.t_gu, a, gu_grid, cs);
          if (fitq_dn_prerot) {
            PB.raw_x = nullptr;
            PB.raw_ldx = 0;
            pf_fitq_silu_mul_prep_kernel<<<(npos + 7) / 8, 256, 0, cs>>>(
                gbuf, ubuf, D.ff, npos, n_tiles, order, PB.h, use_hilo ? PB.l : nullptr, PB.s, PB.sum);
            VX_CK(cudaGetLastError());
          } else if (use_tpep_moe_plan) {
            pf_tpep_silu_mul_dyn(gbuf, ubuf, D.ff, hbuf, npos, n_tiles, order, cs);
            PB.raw_x = hbuf;
            PB.raw_ldx = D.ff;
            pf_tpep_prep_x_dyn(hbuf, D.ff, npos, n_tiles, order, PB.h, use_hilo ? PB.l : nullptr, PB.s, PB.sum, cs);
          } else {
            silu_mul_kernel<<<dim3((D.ff + 255) / 256, std::min(npos, 65535)), 256, 0, cs>>>(hc_f, gbuf, ubuf, D.ff, hbuf, npos);
            VX_CK(cudaGetLastError());
            prep(hbuf, D.ff, D.ff, npos, PB);
          }
        }
        PfGemmArgs dn{};
        dn.row_bytes = w.down_row;
        dn.M = D.H;
        dn.K = D.ff;
        dn.raw_x = PB.raw_x, dn.raw_ldx = PB.raw_ldx;
        dn.xh = PB.h, dn.xl = PB.l, dn.xs = PB.s, dn.xsum = PB.sum;
        dn.tiles = tiles, dn.n_tiles = n_tiles, dn.order = order;
        dn.pos_x = 1, dn.o_div = k_keep;  // the position's h in, added into the cell's token row
        dn.fitq_prerot = fitq_dn_prerot ? 1 : 0;
        dn.exact_f32 = pf_f32_tc_active() ? 0 : 1;
        dn.mode = PF_OUT_FX;
        dn.yfx = yfx;
        dn.wts = wts;
        dn.hilo = use_hilo;
        dn.sm61_dp4a = pf_repro_or_exact() ? 0 : -1;
        dn.flags = d_flags;
        dn.w_off = 2 * w.slab_gu;
        pf_launch(w.t_down, dn, dim3((D.H + kPfRows - 1) / kPfRows, gy), cs);
      }
      stamp(R.stamp_i);
      if (!sh_early) {
        const int fs = w.gate_sh.nrows;
        gemm(w.gate_sh, PA, n_f, gs, fs);
        gemm(w.up_sh, PA, n_f, us, fs);
        release_pa_ext_ws();
        const bool hs_fused_xhi = !pf_repro_or_exact() && ((fs & 3) == 0);
        const size_t w_dsh_e = static_cast<size_t>(w.down_sh.nrows) * static_cast<size_t>(w.down_sh.ncols);
        const bool w_dsh_native = w_native_dense_ok(w.down_sh);
        const bool w_dsh_cublas = w_cublas_dense_ok(w.down_sh);
        const bool skip_hs_f32 =
            hs_fused_xhi && !eff_hilo() && !dbg && w.down_sh.lora_slot < 0 &&
            !device_shared() &&
            ((tpep && I.cfg.card.cc_major >= 7) || pf_fast_sm70()) &&
            pf_tpep_can_skip_prep_dense_ex(I.cfg.device, false, n_f, fs, w_dsh_e,
                                           w_dsh_native, w_dsh_cublas, cs);
        if (hs_fused_xhi) {
          pf_silu_mul_f16_fused(I.cfg.device, hk_f, gs, us, fs, n_f, hs, !eff_hilo(), cs, skip_hs_f32);
        } else {
          silu_mul_kernel<<<dim3((fs + 255) / 256, std::min(n_f, 65535)), 256, 0, cs>>>(hk_f, gs, us, fs, hs, n_f);
          VX_CK(cudaGetLastError());
        }
        prep_dense(hs, fs, fs, n_f, PA, w_dsh_e, w_dsh_native, w_dsh_cublas, hs_fused_xhi && !eff_hilo());
        gemm(w.down_sh, PA, n_f, ds, D.H);
      }
      if (sp_ffn) {
        if (used_fitq_cublas_moe) {
          pf_ampere_fitq_cublas_to_yfx(I.cfg.device, n_f, k_keep, wts, D.H, yfx, cs);
        }
        const uint64_t mseq = ++tpep_seq;
        const int mslot = static_cast<int>(mseq & 1ull);
        const int sh_sharded = (l < static_cast<int>(I.tp_sh_sharded.size()) && I.tp_sh_sharded[l]) ? 1 : 0;
        pf_tpep_moe_combine_rs_inject(tpep_view, mslot, mseq, n_f, yfx, sg, ds, sh_sharded, inj, hy_f, eff_hilo(), cs, pf_repro_or_exact());
        R.sp_dirty[k] = 1;
      } else if (tpep) {
        if (used_fitq_cublas_moe) {
          pf_ampere_fitq_cublas_to_yfx(I.cfg.device, n_f, k_keep, wts, D.H, yfx, cs);
        }
        const uint64_t mseq = ++tpep_seq;
        const int mslot = static_cast<int>(mseq & 1ull);
        const int sh_sharded = (l < static_cast<int>(I.tp_sh_sharded.size()) && I.tp_sh_sharded[l]) ? 1 : 0;
        pf_tpep_moe_combine_allreduce_inject(tpep_view, mslot, mseq, n_f, yfx, sg, ds, sh_sharded, inj, hy_f, cs);
      } else if (used_fitq_cublas_moe) {
        const bool fuse_moe_next_norm =
            (R.nsub == 1) && (l + 1 < R.NL) && ((l + 1) != I.ple_layer) &&
            !R.ride && !dbg && !pf_repro_or_exact() && !eff_hilo() && !term_dead &&
            ((D.H & 3) == 0) && D.H <= 4096 && D.HC <= 4 && k_keep <= 16 &&
            I.L[l + 1].hc_attn.norm != nullptr &&
            (pa_hch_cap <= 0 || n_f <= pa_hch_cap);
        if (fuse_moe_next_norm) {
          const bool next_f16 = can_hc_f16_io(I.L[l + 1].hc_attn, n_f);
          pf_ampere_fitq_cublas_combine_hc_norm(
              I.cfg.device, hk_f, n_f, k_keep, wts, sg, ds, inj, I.L[l + 1].hc_attn.norm, D,
              hy_f, normed, true, next_f16, cs);
          R.prev_moe_fused_norm = true;
          R.prev_moe_norm_f16 = next_f16;
        } else {
          pf_ampere_fitq_cublas_combine(I.cfg.device, hk_f, n_f, k_keep, wts, sg, ds, inj, D, hy_f, cs);
        }
      } else {
        pf_combine_kernel<<<dim3((D.H + 255) / 256, n_f), 256, 0, cs>>>(hk_f, yfx, sg, ds, inj, D, hy_f);
        VX_CK(cudaGetLastError());
      }
      stamp(R.stamp_i);
    }
    if (R.any_d2_taps && !R.ride && !R.d2_tap_attn_mix) {
      int tap_slot = -1;
      for (int ti = 0; ti < 5; ++ti)
        if (R.d2_tap_layers[static_cast<size_t>(ti)] == I.lb + l) { tap_slot = ti; break; }
      if (tap_slot >= 0) {
        if (tpep) {
          for (int k = 0; k < R.nsub; ++k) {
            if (k < static_cast<int>(R.sp_dirty.size()) && R.sp_dirty[k]) {
              const auto& sb = R.subs[static_cast<size_t>(k)];
              const uint64_t seq0 = ++tpep_seq;
              ++tpep_seq;  // pf_tpep_allgather_hyper uses 2 barriers: seq0 and seq0+1
              pf_tpep_allgather_hyper(tpep_view, seq0, sb.r0, sb.n, cur_hyper(), cs);
              R.sp_dirty[k] = 0;
            }
          }
        }
        if (I.last_stage && d2_pf_tap && R.rows > 0) {
          ::vx::spec::dflash2::enqueue_tap_hc4_mean_plain(tap_slot, R.rows, cur_hyper(), D.H, D.HC, d2_pf_tap, d2_pf_tap_rows, cs);
        }
      }
    }
    if (!waited) {
      VX_CK(cudaEventRecord(R.evw0[g], cs));
      if (!sbuf.empty()) VX_CK(cudaStreamWaitEvent(cs, ev_ready[b], 0));
      VX_CK(cudaEventRecord(R.evw1[g], cs));
      waited = true;
    }
    if (R.ride) {  // same decode stages; the held table is offered, but today's S3 plan still pulls its own misses
      pf_eptr_kernel<<<(D.n_expert + 127) / 128, 128, 0, cs>>>(d_stream_vram + static_cast<size_t>(l) * D.n_expert,
                                                               d_soff + static_cast<size_t>(l) * D.n_expert,
                                                               sbuf.empty() ? 0ull : reinterpret_cast<uint64_t>(sbuf[b]), D.n_expert,
                                                               d_vtab + static_cast<size_t>(l) * D.n_expert);
      VX_CK(cudaGetLastError());
      ride_layer(l, R.dR, d_vtab);
    }
    VX_CK(cudaEventRecord(ev_free[b], cs));  // the layer's experts are no longer read
    if (dbg && R.pi == 0)  // diagnosis: the residual after this layer
      VX_CK(cudaMemcpyAsync(dbg + static_cast<size_t>(l) * dbg_rows * D.HCH, cur_hyper(), sizeof(float) * std::min(R.rows, dbg_rows) * D.HCH,
                            cudaMemcpyDeviceToHost, cs));
    VX_CK(cudaEventRecord(R.evl[g], cs));
    run_copy(g + cfg.bufs);
  }
  void pass_sync_check() {
    // A pass can keep no logits (a non-final chunk with all_logits=false). Its completion must not depend on a head launch.
    // This drains cs and closes the inner window's accounting, not a LayerDrainToken for late CPU/source/IO readers.
    VX_CK(cudaStreamSynchronize(cs));
    ride_end();
    unsigned fb = 0;
    const unsigned f = read_status_words(&fb);
    if (run_) {
      Run& R = *run_;
      const uint64_t delta = (fb >= R.prev_gch_fb) ? (fb - R.prev_gch_fb) : static_cast<uint64_t>(fb);
      R.prev_gch_fb = fb;
      total_gch_fallbacks_ += delta;
      R.T.gch_fallbacks = fb;
    }
    if (f) fail_device(I.cfg.device, "prefill: pass {} failed with device flags {} (1=fixed-point overflow, 2=missing expert, 16=unhandled gdn overflow); discard this run", run_->pi, f);
    if (tpep && tpep_timeout) {
      unsigned long long to = 0;
      VX_CK(cudaMemcpy(&to, tpep_timeout, sizeof(to), cudaMemcpyDeviceToHost));
      if (to) fail_device(I.cfg.device, "prefill tp_ep: NVLink peer barrier timeout on pass {} (rank {}); discard this run", run_->pi, tpep_view.rank);
    }
  }
  static void check_hch_consumer(const PfHchConsumer& c) {
    if (c.consume && (!c.stream || c.max_rows <= 0)) fail("prefill: HCH consumer needs an explicit stream and a positive row bound");
  }
  void stamp_hch(const PfHchConsumer& c, PfHchView& v) const {
    v.engine_id = owner_engine_id;
    v.owner_generation = owner_generation;
    v.run_epoch = run_epoch;
    v.buffer_generation = buffer_generation;
    v.request_generation = c.request_generation;
    v.window_epoch = c.window_epoch;
    v.spec_req = c.spec_req;
    v.hch = v.stride_elems = D.HCH;
  }
  // sink (VX_PF_HCH_ASYNC): called from the helper job with a view stamped by the owner; its reader events go to
  // the sink (hsnap_readers), not reader_done, so pass_begin does not wait for them
  void emit_hch(const PfHchConsumer& c, PfHchView v, std::vector<cudaEvent_t>* sink = nullptr) {
    if (!c.consume) return;
    if (!sink) stamp_hch(c, v);
    const auto stream = static_cast<cudaStream_t>(c.stream);
    if (pp) {  // VX_PF_PP_DEBUG=1: the device state before the consumer (pipelined path only)
      static const bool pp_debug = [] { const char* s = std::getenv("VX_PF_PP_DEBUG"); return s && std::atoi(s) > 0; }();
      if (pp_debug)
        std::fprintf(stderr, "pp debug: stage %d pass %d before the HCH consumer: %s\n", pp_k, run_ ? static_cast<int>(run_->pi) : -1,
                     cudaGetErrorString(cudaDeviceSynchronize()));
    }
    VX_CK(cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(v.ready_event), 0));
    try {
      int left = v.count;
      while (left > 0) {
        v.count = std::min(left, c.max_rows);
        const auto t0 = platform::now_ns();
        const int consumed = c.consume(v);
        if (run_) {
          run_->hch_host_s += static_cast<double>(platform::now_ns() - t0) * 1e-9;
          ++run_->hch_calls;
          run_->hch_rows += static_cast<uint64_t>(std::max(consumed, 0));
        }
        if (consumed <= 0 || consumed > v.count) fail("prefill: HCH consumer accepted {} of {} rows; cancel this run", consumed, v.count);
        v.device_hch += static_cast<size_t>(consumed) * v.stride_elems;
        v.first_pos += consumed;
        v.token_offset += consumed;
        left -= consumed;
      }
    } catch (...) {
      if (sink) sink_reader(stream, *sink);
      else retain_reader(stream);  // an exception/cancellation is not a completion ACK
      throw;
    }
    if (sink) sink_reader(stream, *sink);
    else retain_reader(stream);
  }
  void sink_reader(cudaStream_t s, std::vector<cudaEvent_t>& sink) {
    if (!s) {
      hjob_close_failed.store(true, std::memory_order_release);
      fail("prefill: external reader needs an explicit stream");
    }
    cudaEvent_t done = nullptr;
    const cudaError_t ce = cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
    if (ce != cudaSuccess) {
      hjob_close_failed.store(true, std::memory_order_release);
      VX_CK(ce);
    }
    const cudaError_t re = cudaEventRecord(done, s);
    if (re != cudaSuccess) {
      hjob_close_failed.store(true, std::memory_order_release);
      (void)cudaEventDestroy(done);
      VX_CK(re);
    }
    sink.push_back(done);
  }
  // the previous pass's consumer job: its host calls are done (its error rethrown here); its reader events stay
  void hjob_join() {
    if (hjob.joinable()) {
      const auto t0 = platform::now_ns();
      hjob.join();
      hjob_wait_s += static_cast<double>(platform::now_ns() - t0) * 1e-9;
    }
    if (hjob_close_failed.load(std::memory_order_acquire)) close_failed = true;
    if (hjob_err) {
      const std::exception_ptr e = hjob_err;
      hjob_err = nullptr;
      std::rethrow_exception(e);
    }
  }
  void pass_hch_async() {
    Run& R = *run_;
    hjob_join();
    if (!hsnap_readers.empty()) {
      if (close_failed) fail("prefill: external reader completion already failed");
      close_failed = true;
      for (auto ev : hsnap_readers) {  // the snapshot's last reads (previous job) before this pass overwrites it
        if (ev) VX_CK(cudaStreamWaitEvent(cs, ev, 0));
      }
      for (auto& ev : hsnap_readers) {
        cudaEvent_t tmp = ev;
        ev = nullptr;
        if (tmp) VX_CK(cudaEventDestroy(tmp));
      }
      hsnap_readers.clear();
      close_failed = false;
    }
    const auto& pieces = R.passes[R.pi];
    size_t rows = 0;
    for (size_t k = 0; k < pieces.size(); ++k) rows = std::max(rows, static_cast<size_t>(R.piece_first[k]) + static_cast<size_t>(pieces[k].n));
    VX_CK(cudaMemcpyAsync(hsnap, cur_hyper(), rows * D.HCH * sizeof(float), cudaMemcpyDeviceToDevice, cs));
    if (!hsnap_ready) VX_CK(cudaEventCreateWithFlags(&hsnap_ready, cudaEventDisableTiming));
    VX_CK(cudaEventRecord(hsnap_ready, cs));
    std::vector<std::pair<const PfHchConsumer*, PfHchView>> jobs;
    for (size_t k = 0; k < pieces.size(); ++k) {
      const auto& pc = pieces[k];
      const auto& rq = (*R.reqs)[pc.ri];
      if (!rq.hch.consume) continue;
      PfHchView v;
      v.base_req = rq.req;
      v.first_pos = R.hrv[R.piece_first[k]].pos;
      v.token_offset = pc.t0; v.count = pc.n; v.total_tokens = static_cast<int>(rq.tokens.size());
      v.device_hch = hsnap + static_cast<size_t>(R.piece_first[k]) * D.HCH;
      v.ready_event = hsnap_ready;
      stamp_hch(rq.hch, v);
      jobs.push_back({&rq.hch, v});
    }
    if (jobs.empty()) return;
    const int dev = I.cfg.device;
    hjob_active.store(true, std::memory_order_release);
    try {
      hjob = std::thread([this, jobs = std::move(jobs), dev] {
        struct ActiveGuard {
          std::atomic<bool>& flag;
          ~ActiveGuard() { flag.store(false, std::memory_order_release); }
        } active_guard{hjob_active};
        try {
          VX_CK(cudaSetDevice(dev));
          for (const auto& [c, v] : jobs) emit_hch(*c, v, &hsnap_readers);
        } catch (...) {
          hjob_err = std::current_exception();
        }
      });
    } catch (...) {
      hjob_active.store(false, std::memory_order_release);
      throw;
    }
  }
  // ---- VX_S4_MTP_BATCH: the MTP layer's prefix-cache work of a view, on cs -------------------------------------------
  // S2's per-step consumer took at most Rm + 1 = 5 rows a call, one MTP graph and a stream sync each. Here the view's rows
  // whose next token is in the prompt run S2's PrefixCacheOnly steps (spec/engine_track.cuh enqueue_mtp + attention's prefix
  // fast path) in sub-chunks of S rows with this executor's GEMMs and buffers (free after the pass's head): next-token
  // embedding norm -> fc_e, joint HCH norm -> fc_h (each stream a row) -> combine, the HC attn mix (no inject: the prefix step
  // has no attention output), k / v / ik, then the KV-only QSA prep and the ring into the MTP pools. Rows in position order,
  // so each sub-chunk's pooled keys read the ring the previous one left. GEMM, not GEMV: the MTP KV is close, not bit-equal
  // (drafts only; the target is untouched). The prompt's last row stays S2's pending step: its HCH goes to pend_row.
  void mtp_batch_view(const PfHchConsumer& c, PfHchView v, const PfRequest& rq, int row0) {
    Run& R = *run_;
    const PfMtpBatch& m = *c.mtp_batch;
    if (!mtp_hdr) fail("prefill: MTP batch view without its buffers (VX_S4_MTP_BATCH, last stage)");
    stamp_hch(c, v);
    const int known = v.token_offset + v.count < v.total_tokens ? v.count : v.count - 1;
    const auto th0 = platform::now_ns();
    m.commit(v, known);  // S2's view checks and host state first: a stale view throws before anything is enqueued
    const W &fc_e = *static_cast<const W*>(m.fc_e), &fc_h = *static_cast<const W*>(m.fc_h), &wk = *static_cast<const W*>(m.k),
            &wv = *static_cast<const W*>(m.v), &wik = *static_cast<const W*>(m.ik);
    const HcW& hc = *static_cast<const HcW*>(m.hc_attn);
    const Pools& mp = *static_cast<const Pools*>(m.pools);
    const auto* ms = static_cast<const exec::RequestSlot*>(m.slots);
    if (hc.down.nrows > I.L[0].hc_attn.down.nrows || (PG.h && static_cast<size_t>(D.HC) * static_cast<size_t>(S) > cpos_cap))
      fail("prefill: MTP batch needs HC down rows <= {} and {} x {} fc_h rows in the gather buffer", I.L[0].hc_attn.down.nrows, D.HC, S);
    const int hilo = eff_hilo() ? (m.hilo >= 0 ? m.hilo : 1) : 0;
    auto mgemm = [&](const W& w, const PrepBuf& pb, int n, float* y, int ldy, int epi = EPI_NONE) {
      PfGemmArgs a = args(w, pb);
      a.hilo = hilo;
      a.n_tok = n;
      a.y = y;
      a.ldy = ldy;
      a.epi = epi;
      const dim3 grid(static_cast<unsigned>((w.nrows + kPfRows - 1) / kPfRows), static_cast<unsigned>((n + kPfTok - 1) / kPfTok));
      if (w.hc_q8s) { pf_launch_hc_q8s(a, w.nrows > w.ncols, grid, cs); return; }
      pf_launch(w.type, a, grid, cs);
    };
    const int mtp_win_tok = mp.window_blocks > 0 ? (mp.window_blocks * D.ix_ratio) : 0;
    const int mtp_first_tok = (v.first_pos == v.token_offset && mtp_win_tok > 0) ? std::max(0, (v.total_tokens - mtp_win_tok) & ~63) : 0;
    const int j_start = std::clamp(mtp_first_tok - v.token_offset, 0, known);
    cudaEvent_t ev[2] = {nullptr, nullptr};
    for (auto& e : ev) {
      VX_CK(cudaEventCreate(&e));
      R.mtp_ev.push_back(e);
    }
    VX_CK(cudaEventRecord(ev[0], cs));
    if (known == v.count && j_start < known) {  // the view's last row: its next token opens the next pass (its raw embedding row, mapped host memory)
      VX_CK(cudaEventSynchronize(mtp_xemb_ev));  // the previous view's kernels have read the row
      const int32_t tok = rq.tokens[static_cast<size_t>(v.token_offset + v.count)];
      std::memcpy(mtp_xemb_h, I.embd_host + static_cast<uint64_t>(tok) * I.embd_row_bytes, static_cast<size_t>(I.embd_row_bytes));
    }
    const bool mtp_vis = R.has_vision && rq.req == R.vis_req_slot && R.d_vis_emb && R.d_mtp_vis_idx;
    Pools mp_run = mp;
    if (mtp_vis) {
      mp_run.mrope_pos = R.d_mrope_pos;
      mp_run.mrope_req = m.slot;
      mp_run.mrope_base = I.P.mrope_base;
      mp_run.mrope_len = I.P.mrope_len;
      mp_run.mrope_prev_delta = I.P.mrope_prev_delta;
    }
    // e = RMSNorm(embedding of the next token) via mtp_embed_norm_kernel or embed + mtp_enorm (same values)
    auto enorm = [&](const uint8_t* raw, int rows, float* out, int tok_start) {
      if (!mtp_vis && D.H <= kEmbedSmem) {
        ::vx::spec::dev::mtp_embed_norm_kernel<<<rows, 256, 0, cs>>>(mtp_hdr, static_cast<int>(I.embd_type), raw, static_cast<int64_t>(embd_stride),
                                                                    m.norm_emb, D, out);
      } else {
        const int32_t* vidx_ptr = nullptr;
        if (mtp_vis) {
          R.h_mtp_vis_idx.resize(static_cast<size_t>(rows));
          for (int q = 0; q < rows; ++q) {
            const int ti = tok_start + q;
            R.h_mtp_vis_idx[static_cast<size_t>(q)] =
                (ti >= 0 && static_cast<size_t>(ti) < R.vis_tok_idx.size()) ? R.vis_tok_idx[static_cast<size_t>(ti)] : -1;
          }
          VX_CK(cudaMemcpyAsync(R.d_mtp_vis_idx, R.h_mtp_vis_idx.data(),
                                static_cast<size_t>(rows) * sizeof(int32_t), cudaMemcpyHostToDevice, cs));
          vidx_ptr = R.d_mtp_vis_idx;
        }
        embed_kernel<<<rows, 128, 0, cs>>>(mtp_hdr, static_cast<int>(I.embd_type), raw, static_cast<int64_t>(embd_stride),
                                           D, normed, nullptr, mtp_vis ? R.d_vis_emb : nullptr, vidx_ptr);
        ::vx::spec::dev::mtp_enorm_kernel<<<rows, 256, 0, cs>>>(mtp_hdr, normed, m.norm_emb, D, out);
      }
      VX_CK(cudaGetLastError());
    };
    float* hy_pass = cur_hyper();
    const int mtp_step = std::max(1, std::min(S, pa_hch_cap));
    for (int j0 = j_start; j0 < known; j0 += mtp_step) {
      const int n = std::min(mtp_step, known - j0);
      const int nd = std::min(n, v.count - 1 - j0);  // rows whose next token is a row of this pass (its raw row is in d_in)
      if (nd > 0) enorm(d_in + off_embd + embd_stride * static_cast<size_t>(row0 + j0 + 1), nd, ybuf, v.token_offset + j0 + 1);
      if (nd < n) enorm(mtp_xemb, 1, ybuf + static_cast<size_t>(nd) * D.H, v.token_offset + v.count);
      prep(ybuf, D.H, D.H, n, PA, hilo);
      mgemm(fc_e, PA, n, mixed, D.H);  // m_e
      ::vx::spec::dev::mtp_hnorm_kernel<<<dim3(m.joint_norm ? 1 : D.HC, n), 256, 0, cs>>>(
          mtp_hdr, hy_pass + static_cast<size_t>(row0 + j0) * D.HCH, m.norm_hid, D, m.joint_norm ? 1 : 0, normed);
      VX_CK(cudaGetLastError());
      if (PG.h) {
        prep(normed, D.H, D.H, D.HC * n, PG, hilo);  // the HC streams as HC rows a row
        mgemm(fc_h, PG, D.HC * n, mw, D.H);
      } else {
        for (int c = 0; c < D.HC; ++c) {
          const size_t off_rows = static_cast<size_t>(c) * static_cast<size_t>(n);
          prep(normed + off_rows * D.H, D.H, D.H, n, PA, hilo);
          mgemm(fc_h, PA, n, mw + off_rows * D.H, D.H);
        }
      }
      ::vx::spec::dev::mtp_combine_kernel<<<dim3((D.H + 255) / 256, n), 256, 0, cs>>>(mtp_hdr, mw, mixed, D, mw);  // m_hyper, in place
      hc_norm_kernel<<<dim3(D.HC, n), 256, 0, cs>>>(mtp_hdr, mw, hc.norm, D, normed);
      VX_CK(cudaGetLastError());
      prep(normed, D.HCH, D.HCH, n, PA, hilo);
      mgemm(hc.down, PA, n, t320, hc.down.nrows, EPI_SILU_DIV4);
      prep(t320, hc.down.nrows, hc.down.nrows, n, PA, hilo);
      mgemm(hc.up, PA, n, mw, D.HCH);
      hc_mix_kernel<<<dim3((D.H + 255) / 256, n), 256, 0, cs>>>(mtp_hdr, mw, normed, D, mixed);
      VX_CK(cudaGetLastError());
      prep(mixed, D.H, D.H, n, PA, hilo);
      mgemm(wk, PA, n, kb, D.kv_heads * D.hd);
      mgemm(wv, PA, n, vb, D.kv_heads * D.hd);
      mgemm(wik, PA, n, rkb, D.ix_dim);
      launch_pf_mtp_kv_prep(dim3(D.kv_heads + 1, n), cs, ms, m.slot, v.first_pos + j0, n, mp_run, 0, kb, vb, rkb, m.k_norm, m.ik_norm,
                            I.d_inv_freq, D, fast_fp32_math());
      pf_mtp_ring_kernel<<<1, 128, 0, cs>>>(ms, m.slot, v.first_pos + j0, n, mp, 0, rkb, D);
      VX_CK(cudaGetLastError());
      ++R.mtp_blocks;
    }
    if (j_start < known) VX_CK(cudaEventRecord(mtp_xemb_ev, cs));  // after the kernels that read the mapped row
    if (known < v.count)  // the prompt's last row: S2's pending true step reads its HCH from d_pend row 0
      VX_CK(cudaMemcpyAsync(m.pend_row, hy_pass + static_cast<size_t>(row0 + v.count - 1) * D.HCH, sizeof(float) * D.HCH,
                            cudaMemcpyDeviceToDevice, cs));
    VX_CK(cudaEventRecord(ev[1], cs));
    ++R.mtp_views;
    R.mtp_rows += static_cast<uint64_t>(v.count);
    R.mtp_known += static_cast<uint64_t>(known - j_start);
    R.hch_host_s += static_cast<double>(platform::now_ns() - th0) * 1e-9;
    ++R.hch_calls;
    R.hch_rows += static_cast<uint64_t>(v.count);
  }
  // a pass whose HCH consumers carry an MTP batch descriptor: their views run here, the others go to their consumers as before
  bool mtp_batch_pass() {
    Run& R = *run_;
    const auto& pieces = R.passes[R.pi];
    if (std::none_of(pieces.begin(), pieces.end(), [&](const Piece& pc) { return (*R.reqs)[pc.ri].hch.mtp_batch != nullptr; })) return false;
    hjob_join();
    const auto ready = R.evl[R.pi * R.NL + R.NL - 1];
    for (size_t k = 0; k < pieces.size(); ++k) {
      const auto& pc = pieces[k];
      const auto& rq = (*R.reqs)[pc.ri];
      PfHchView v;
      v.base_req = rq.req;
      v.first_pos = R.hrv[R.piece_first[k]].pos;
      v.token_offset = pc.t0; v.count = pc.n; v.total_tokens = static_cast<int>(rq.tokens.size());
      v.device_hch = cur_hyper() + static_cast<size_t>(R.piece_first[k]) * D.HCH;
      v.ready_event = ready;
      if (rq.hch.mtp_batch) mtp_batch_view(rq.hch, v, rq, R.piece_first[k]);
      else emit_hch(rq.hch, v);
    }
    return true;
  }
  void collect_ride() {
    Run& R = *run_;
    if (!R.dR || R.ride_collected) return;
    std::vector<int32_t> next;
    std::vector<std::vector<float>> lg;
    ride_collect(next, &lg, R.advance);
    for (size_t i = 0; i < R.dec->size(); ++i) {
      (*R.dec)[i].next = next[i];
      (*R.dec)[i].logits = std::move(lg[i]);
    }
    R.ride_collected = true;
  }
  void pass_hch() {
    Run& R = *run_;
    if (I.last_stage && d2_pf_tap && R.any_d2_taps && !R.ride) {
      const auto& d2_pieces = R.passes[R.pi];
      for (size_t k = 0; k < d2_pieces.size(); ++k) {
        const auto& pc = d2_pieces[k];
        const auto& rq = (*R.reqs)[pc.ri];
        if (rq.hch.d2_tap_commit) {
          rq.hch.d2_tap_commit(d2_pf_tap, R.piece_first[k], pc.n, R.hrv[R.piece_first[k]].pos, pc.t0, cs);
        }
      }
    }
    if (!R.ride && mtp_batch_pass()) return;  // VX_S4_MTP_BATCH: prefill ran the MTP rows itself
    if (hsnap && !R.ride && !tpep) return pass_hch_async();  // VX_PF_HCH_ASYNC: no decode rows ride on this run (tpep stays synchronous before host_barrier)
    const auto ready = R.evl[R.pi * R.NL + R.NL - 1];
    if (R.ride) collect_ride();  // preserve ride results before a consumer uses decode/MTP scratch
    const auto& pieces = R.passes[R.pi];
    for (size_t k = 0; k < pieces.size(); ++k) {
      const auto& pc = pieces[k];
      const auto& rq = (*R.reqs)[pc.ri];
      PfHchView v;
      v.base_req = rq.req;
      v.first_pos = R.hrv[R.piece_first[k]].pos;
      v.token_offset = pc.t0; v.count = pc.n; v.total_tokens = static_cast<int>(rq.tokens.size());
      v.device_hch = cur_hyper() + static_cast<size_t>(R.piece_first[k]) * D.HCH;
      v.ready_event = ready;
      emit_hch(rq.hch, v);
    }
    bool borrowed_ride = false;
    if (R.ride) for (size_t i = 0; i < R.dec->size(); ++i) {
      const auto& d = (*R.dec)[i];
      PfHchView v;
      v.base_req = d.req; v.first_pos = ride_w.rows[i].pos;
      v.count = v.total_tokens = 1;
      v.device_hch = I.hyper + i * D.HCH;
      v.ready_event = ready;
      emit_hch(d.hch, v);
      borrowed_ride = borrowed_ride || static_cast<bool>(d.hch.consume);
    }
    // I.hyper is also used by an interleaved decode window, which may begin as soon as advance() returns.
    if (borrowed_ride) finish_readers();
  }
  void pass_end(bool* hch_done = nullptr) {
    Run& R = *run_;
    if (I.P.gdn_state_f16 != nullptr && I.P.n_gdn > 0 && R.pi + 1 == R.passes.size()) {
      const size_t slot_elems = static_cast<size_t>(I.P.n_gdn) * D.v_heads * D.kd * D.vd;
      const size_t n4 = slot_elems >> 2;
      const unsigned gsync = static_cast<unsigned>(std::clamp<size_t>((n4 + 255) / 256, 1, 1024));
      std::vector<int> synced;
      for (const auto& rq : *R.reqs) {
        const int r_id = rq.req;
        if (std::find(synced.begin(), synced.end(), r_id) != synced.end()) continue;
        synced.push_back(r_id);
        gdn_state_sync_f32_to_f16_kernel<<<gsync, 256, 0, cs>>>(
            I.P.gdn_state + static_cast<size_t>(r_id) * slot_elems,
            I.P.gdn_state_f16 + static_cast<size_t>(r_id) * slot_elems, n4);
      }
    }
    if (tpep) {
      bool any_ag = false;
      for (int k = 0; k < R.nsub; ++k) {
        if (k < static_cast<int>(R.sp_dirty.size()) && R.sp_dirty[k]) {
          const auto& sb = R.subs[static_cast<size_t>(k)];
          const uint64_t seq0 = ++tpep_seq;
          ++tpep_seq;  // pf_tpep_allgather_hyper uses 2 barriers: seq0 and seq0+1
          pf_tpep_allgather_hyper(tpep_view, seq0, sb.r0, sb.n, cur_hyper(), cs);
          R.sp_dirty[static_cast<size_t>(k)] = 0;
          any_ag = true;
        }
      }
      if (any_ag) VX_CK(cudaEventRecord(R.evl[R.pi * R.NL + R.NL - 1], cs));
    }
    if (pp && pp_k + 1 < static_cast<int>(pp->st.size())) {  // S7 pipelined / Hybrid: the next group takes the pass from hyper
      if (pp_is_sender) {
        if (pp->host_link) {
          const int p = static_cast<int>(R.pi);
          if (p >= 2) {  // every rank of next group has finished reading h_stage[p & 1] from pass p - 2
            pp->wait_rec(pp_k + 1, false, p - 2);
            for (const auto& evs : pp->st[pp_k + 1].in_done_ranks)
              VX_CK(cudaStreamWaitEvent(cs, evs[static_cast<size_t>(p - 2)], 0));
          }
          VX_CK(cudaMemcpyAsync(pp->st[pp_k].h_stage[p & 1], pass_hyper(p),
                                sizeof(float) * static_cast<size_t>(R.rows) * D.HCH,
                                cudaMemcpyDeviceToHost, cs));
        }
        VX_CK(cudaEventRecord(pp->st[pp_k].out_ready[R.pi], cs));
        pp->mark(pp_k, true, static_cast<int>(R.pi));
      }
      return;
    }
    static const bool hch_before_sync = [] {
      const char* s = std::getenv("VX_PF_HCH_BEFORE_SYNC");
      return s && *s && std::atoi(s) != 0;
    }();
    const int lrows_step = tpep ? std::min(cfg.logit_rows, tpep->logit_rows) : cfg.logit_rows;
    const bool early_hch = !tpep && hch_done && hch_before_sync && !R.ride &&
                           R.lrows.size() <= static_cast<size_t>(lrows_step);
    const auto& ps = R.passes[R.pi];
    if (R.ride) {
      ride_head(R.dR);
      I.st = R.saved_st;
      ride_saved_st = nullptr;
    }
    if (R.lrows.empty()) {
      if (early_hch) {
        pass_hch();
        *hch_done = true;
      }
      pass_sync_check();
      return;
    }
    // ---- head for the kept rows --------------------------------------------------------------------------------------------
    for (size_t r0 = 0, bi = 0; r0 < R.lrows.size(); r0 += static_cast<size_t>(lrows_step), ++bi) {
      const int n = static_cast<int>(std::min<size_t>(static_cast<size_t>(lrows_step), R.lrows.size() - r0));
      const exec::WindowHeader* hl = R.dh + R.lhdr0 + bi;
      pf_gather_kernel<<<dim3((D.HCH + 255) / 256, n), 256, 0, cs>>>(cur_hyper(), R.dli + r0, D.HCH, lhyper);
      VX_CK(cudaGetLastError());
      hc_mix(I.hc_out, hl, lhyper, n);
      prep(mixed, D.H, D.H, n, PA);
      if (tpep) {
        const uint64_t lseq = ++tpep_lseq;
        const int lslot = static_cast<int>(lseq & 1ull);
        if (!I.last_stage) {
          gemm(I.head, PA, n, logits, I.head.nrows);
          pf_tpep_gather_logits(tpep_view, lslot, lseq, n, logits, cs);
          if (bi == 0) pass_sync_check();
          else VX_CK(cudaStreamSynchronize(cs));
          if (r0 + static_cast<size_t>(lrows_step) < R.lrows.size()) tpep->host_barrier();
          continue;
        }
        gemm(I.head, PA, n, logits + I.tp_head_off, D.vocab);
        pf_tpep_gather_logits(tpep_view, lslot, lseq, n, logits, cs);
      } else {
        gemm(I.head, PA, n, logits, D.vocab);
      }
      argmax_partial_kernel<<<dim3(Engine::Impl::kArgmaxParts, n), 256, 0, cs>>>(hl, logits, D.vocab, am_v, am_i);
      argmax_final_kernel<<<n, 32, 0, cs>>>(hl, am_v, am_i, Engine::Impl::kArgmaxParts, d_next);
      VX_CK(cudaGetLastError());
      VX_CK(cudaMemcpyAsync(h_next, d_next, n * sizeof(int32_t), cudaMemcpyDeviceToHost, cs));
      if (bi == 0) pass_sync_check();
      else VX_CK(cudaStreamSynchronize(cs));
      if (bi == 0 && early_hch) {
        pass_hch();
        *hch_done = true;
      }
      for (int i = 0; i < n; ++i) {
        const int r = R.lrows[r0 + i];
        for (size_t k = 0; k < ps.size(); ++k) {
          if (r < R.piece_first[k] || r >= R.piece_first[k] + ps[k].n) continue;
          auto& rq = (*R.reqs)[ps[k].ri];
          const bool last = r == R.piece_first[k] + ps[k].n - 1 && ps[k].t0 + ps[k].n == static_cast<int>(rq.tokens.size());
          if (last) rq.next = h_next[i];
          if (rq.all_logits || last) {
            rq.logits.emplace_back(D.vocab);
            VX_CK(cudaMemcpy(rq.logits.back().data(), logits + static_cast<size_t>(i) * D.vocab, static_cast<size_t>(D.vocab) * 4,
                             cudaMemcpyDeviceToHost));
          }
        }
      }
      if (tpep && r0 + static_cast<size_t>(lrows_step) < R.lrows.size()) tpep->host_barrier();
    }
    R.t_logits = static_cast<double>(platform::now_ns()) * 1e-9 - R.t_start;  // the head's logits are on the host
  }
  // enqueue up to `layers` more layers; true while layers remain
  bool run_advance(int layers, bool wait) {
    require_open();
    if (!run_) fail("prefill: no run in progress");
    VX_CK(cudaSetDevice(I.cfg.device));
    Run& R = *run_;
    if (R.failed) fail("prefill: failed run must be cancelled/closed");
    struct ScopedCfgSharedDev {
      int dev = -1;
      bool active = false;
      ScopedCfgSharedDev(int d, bool on) : dev(d), active(on) {
        if (active) pf_tpep_shared_device_enter(dev);
      }
      ~ScopedCfgSharedDev() {
        if (active) pf_tpep_shared_device_leave(dev);
      }
    } cfg_shared_guard(I.cfg.device, I.cfg.shared_device);
    struct RunCublasActiveGuard {
      int dev = -1;
      bool on = false;
      RunCublasActiveGuard(int d, bool active) : dev(d), on(active) {
        if (on) {
          pf_tpep_cublas_set_active(dev, true);
          pf_tpep_cublas_invalidate_x(dev);
        }
      }
      ~RunCublasActiveGuard() {
        if (on) {
          pf_tpep_cublas_set_active(dev, false);
          pf_tpep_cublas_invalidate_x(dev);
        }
      }
    } cublas_active_guard(I.cfg.device, R.fast_cublas_on);
    pa_prepped_live = false;
    struct RunExtWsGuard {
      int dev = -1;
      bool bound = false;
      RunExtWsGuard(int d, bool allow, const PfFitqImmaExtWs* fw, const PfGdnAmpereExtWs* gw, const PfQ8ImmaExtWs* qw)
          : dev(d), bound(allow) {
        if (bound) {
          pf_ampere_fitq_imma_bind_ext_ws(dev, fw);
          pf_ampere_gdn_bind_ext_ws(dev, gw);
          pf_ampere_q8_imma_bind_ext_ws(dev, qw);
        }
      }
      ~RunExtWsGuard() {
        if (bound) {
          pf_ampere_fitq_imma_bind_ext_ws(dev, nullptr);
          pf_ampere_gdn_bind_ext_ws(dev, nullptr);
          pf_ampere_q8_imma_bind_ext_ws(dev, nullptr);
        }
      }
    } ext_ws_guard(I.cfg.device, !device_shared(),
                   fitq_imma_ws_on ? &ext_fitq_ws : nullptr,
                   ext_gdn_ws.base ? &ext_gdn_ws : nullptr,
                   ext_q8_ws.base ? &ext_q8_ws : nullptr);
    try {
    R.ahead = prep_ahead && layers >= run_layers_left();  // P: only when this call runs every layer left
    for (int k = 0; k < layers && R.pi < R.passes.size(); ++k) {
      if (!R.in_pass) pass_begin(), R.in_pass = true;
      pass_layer(R.l++);
      if (R.l == 1 && R.ahead && !tier_owner && prep_defer && static_cast<size_t>(R.pi) + 1 < R.passes.size() && pre.pi != static_cast<int>(R.pi) + 1)
        pre_start(static_cast<int>(R.pi) + 1);
      if (R.l == R.NL) {
        if (R.ahead && !tier_owner && prep_defer && static_cast<size_t>(R.pi) + 1 < R.passes.size() && pre.pi != static_cast<int>(R.pi) + 1)
          pre_start(static_cast<int>(R.pi) + 1);
        pre_join();  // the helper's PLE reads end before pass_end / pass_hch may read PLE
        bool hch_done = false;
        pass_end(&hch_done);
        if (!hch_done) pass_hch();
        // Synchronize all TP+EP ranks at the pass boundary before any rank launches pass pi+1's GPU spin-wait kernels,
        // including non-terminal Hybrid groups where downstream PP backpressure can otherwise stall rank 0.
        if (tpep) tpep->host_barrier();
        R.in_pass = false, R.l = 0, ++R.pi;
      }
    }
    pre_join();
    if (wait) VX_CK(cudaStreamSynchronize(cs));
    } catch (...) {
      R.failed = true;
      pre_drop();
      try { hjob_join(); } catch (...) {}
      throw;
    }
    return R.pi < R.passes.size();
  }
  int run_layers_left() const { return run_ ? static_cast<int>((run_->passes.size() - run_->pi) * run_->NL - run_->l) : 0; }
  PfTimes run_finish(bool defer_ws_lend = false) {
    require_open();
    if (!run_) fail("prefill: no run in progress");
    if (run_->failed) fail("prefill: failed run must be cancelled/closed");
    if (run_->pi < run_->passes.size()) fail("prefill: run_finish with {} layers left", run_layers_left());
    VX_CK(cudaSetDevice(I.cfg.device));
    Run& R = *run_;
    if (pp && pp_is_sender && pp_k + 1 < static_cast<int>(pp->st.size())) {
      // Pipelined / Hybrid prefill: every rank of the next group has copied the last pass(es) out of hyper / h_stage.
      // Only then may the placement hold end and workspace lending / host-staging teardown proceed.
      const int last = static_cast<int>(R.passes.size()) - 1;
      if (last >= 0) {
        const int first_wait = (pp->host_link && last >= 1) ? (last - 1) : last;
        for (int pw = first_wait; pw <= last; ++pw) {
          pp->wait_rec(pp_k + 1, false, pw);
          for (const auto& evs : pp->st[pp_k + 1].in_done_ranks)
            VX_CK(cudaEventSynchronize(evs[static_cast<size_t>(pw)]));
        }
      }
    }
    VX_CK(cudaEventRecord(R.ev_gpu1, cs));
    VX_CK(cudaStreamSynchronize(cs));
    VX_CK(cudaStreamSynchronize(ks));
    if (!tpep || tpep_view.rank == 0) pf_tpep_prof_dump("run_finish");
    if (tpep && tpep_timeout) {
      unsigned long long to = 0;
      VX_CK(cudaMemcpy(&to, tpep_timeout, sizeof(to), cudaMemcpyDeviceToHost));
      if (to) fail_device(I.cfg.device, "prefill tp_ep: NVLink peer barrier timeout (rank {}); discard this run", tpep_view.rank);
    }
    const double t_logits = static_cast<double>(platform::now_ns()) * 1e-9 - R.t_start;  // the head's logits are out
    const bool hasync = hjob.joinable() || !hsnap_readers.empty();
    hjob_join();
    if (!hsnap_readers.empty()) {
      if (close_failed) fail("prefill: external reader completion already failed");
      close_failed = true;
      for (auto ev : hsnap_readers) {
        if (ev) VX_CK(cudaEventSynchronize(ev));
      }
      for (auto& ev : hsnap_readers) {
        cudaEvent_t tmp = ev;
        ev = nullptr;
        if (tmp) VX_CK(cudaEventDestroy(tmp));
      }
      hsnap_readers.clear();
      close_failed = false;
    }
    finish_readers();
    collect_ride();
    R.T.total_s = static_cast<double>(platform::now_ns()) * 1e-9 - R.t_start;
    if (times_level > 0 && hasync)
      std::fprintf(stderr, "prefill first token: logits out at %.3f s, consumer done at %.3f s (tail %.3f s; joins waited %.3f s)\n",
                   t_logits, R.T.total_s, R.T.total_s - t_logits, hjob_wait_s);
    else if (times_level > 0 && R.t_logits > 0)  // the per-step consumer / MTP batch runs after the head too
      std::fprintf(stderr, "prefill first token: logits out at %.3f s, run done at %.3f s (tail %.3f s)\n", R.t_logits, R.T.total_s,
                   R.T.total_s - R.t_logits);
    hjob_wait_s = 0;
    if (R.mtp_views) {  // VX_S4_MTP_BATCH
      double mtp_gpu_s = 0;
      for (size_t k = 0; k + 1 < R.mtp_ev.size(); k += 2) {
        float f = 0;
        VX_CK(cudaEventElapsedTime(&f, R.mtp_ev[k], R.mtp_ev[k + 1]));
        mtp_gpu_s += f * 1e-3;
      }
      std::fprintf(stderr, "prefill MTP batch: %llu views, %llu rows (%llu ingested, %llu left pending), %llu sub-chunks, GPU %.3f s, host %.3f s\n",
                   static_cast<unsigned long long>(R.mtp_views), static_cast<unsigned long long>(R.mtp_rows),
                   static_cast<unsigned long long>(R.mtp_known), static_cast<unsigned long long>(R.mtp_rows - R.mtp_known),
                   static_cast<unsigned long long>(R.mtp_blocks), mtp_gpu_s, R.hch_host_s);
    }
    R.T.host_s = R.host_s;
    float ms = 0;
    VX_CK(cudaEventElapsedTime(&ms, R.ev_gpu0, R.ev_gpu1));
    R.T.gpu_s = ms * 1e-3;
    for (int g = 0; g < R.total_layers; ++g) {
      if (!sbuf.empty()) {
        VX_CK(cudaEventElapsedTime(&ms, R.evc0[g], R.evc1[g]));
        R.T.link_s += ms * 1e-3;
      }
      VX_CK(cudaEventElapsedTime(&ms, R.evw0[g], R.evw1[g]));
      R.T.wait_s += ms * 1e-3;
    }
    R.T.layer_s.assign(static_cast<size_t>(R.NL), 0.0);
    for (int g = 0; g < R.total_layers; ++g) {
      VX_CK(cudaEventElapsedTime(&ms, (g % R.NL) ? R.evl[g - 1] : R.evp[g / R.NL], R.evl[g]));
      R.T.layer_s[static_cast<size_t>(g % R.NL)] += ms * 1e-3;
    }
    if (cfg.timing && R.stamp_i > 0) {
      std::vector<unsigned long long> ts(R.stamp_i);
      VX_CK(cudaMemcpy(ts.data(), d_stamps, ts.size() * 8, cudaMemcpyDeviceToHost));
      auto dt = [&](size_t a, size_t b) { return static_cast<double>(ts[b] - ts[a]) * 1e-9; };
      for (size_t k = 0; k + kStampsPerSub <= ts.size(); k += kStampsPerSub) {
        R.T.ph_ple += dt(k, k + 1), R.T.ph_hc += dt(k + 1, k + 2), R.T.ph_attn += dt(k + 2, k + 3), R.T.ph_route += dt(k + 3, k + 4);
        R.T.ph_experts += dt(k + 4, k + 5), R.T.ph_shared += dt(k + 5, k + 6);
      }
    }
    {
      std::vector<unsigned long long> rc(route_host.size());
      VX_CK(cudaMemcpy(rc.data(), d_route, rc.size() * 8, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < rc.size(); ++i) route_host[i] = rc[i];
    }
    for (const auto& v : R.saved) {
      auto& q = I.reqs[v.req];
      q.pos = v.pos, q.last_eos = v.last_eos;
      q.hist.resize(v.hist);
    }
    std::fprintf(stderr, "prefill transfers: run %llu complete, passes %d, H2D %.0f bytes, copy %.6f s\n",
                 static_cast<unsigned long long>(run_epoch), R.T.passes, R.T.link_bytes, R.T.link_s);
    if (times_level > 0) {  // VX_PF_TIMES (pf_executor): the run split from in-stream events / stamps, no tracer
      double gdn = 0, qsa = 0;
      for (size_t l = 0; l < R.T.layer_s.size() && l < I.L.size(); ++l)
        (I.L[l].kind == model::LayerKind::GDN ? gdn : qsa) += R.T.layer_s[l];
      size_t tokens = 0;
      for (const auto& q : *R.reqs) tokens += q.tokens.size();
      std::fprintf(stderr,
                   "prefill times: run %llu, %zu tokens, chunk %d sub %d, passes %d: total %.3f s = host prep %.3f s + GPU span %.3f s; "
                   "layers %.3f s (GDN %.3f, QSA %.3f); link %.3f s (%.2f GB), compute waited for experts %.3f s; "
                   "HCH consumer %llu calls, %llu rows, %.3f s host; prep ahead %d of %d passes, helper %.3f s\n",
                   static_cast<unsigned long long>(run_epoch), tokens, C, S, R.T.passes, R.T.total_s, R.T.host_s, R.T.gpu_s, gdn + qsa, gdn,
                   qsa, R.T.link_s, R.T.link_bytes / 1e9, R.T.wait_s, static_cast<unsigned long long>(R.hch_calls),
                   static_cast<unsigned long long>(R.hch_rows), R.hch_host_s, R.pre_passes, R.T.passes, pre.helper_s);
      if (cfg.timing) {
        double idx_gpu_s = 0;
        for (size_t k = 0; k + 1 < R.idx_ev.size(); k += 2) {
          float f = 0;
          VX_CK(cudaEventElapsedTime(&f, R.idx_ev[k], R.idx_ev[k + 1]));
          idx_gpu_s += f * 1e-3;
        }
        std::fprintf(stderr, "prefill phases (in-stream stamps): PLE %.3f s, HC attn %.3f s, attention %.3f s (QSA idx %.3f s), HC ffn + router + plan %.3f s, "
                     "experts %.3f s, shared + combine %.3f s\n",
                     R.T.ph_ple, R.T.ph_hc, R.T.ph_attn, idx_gpu_s, R.T.ph_route, R.T.ph_experts, R.T.ph_shared);
      }
    }
    if (tier_owner) {
      const auto end = tier_owner->stats();
      std::fprintf(stderr, "prefill tier source: batches %llu, payload %llu bytes, read_into %.6f s, "
                   "tier fill delta %llu bytes, page-cache delta %llu bytes; copy interval includes source waits\n",
                   static_cast<unsigned long long>(R.tier_batches), static_cast<unsigned long long>(R.tier_read_bytes), R.tier_read_s,
                   static_cast<unsigned long long>(end.fill_bytes - R.tier_start.fill_bytes),
                   static_cast<unsigned long long>(end.pc_bytes - R.tier_start.pc_bytes));
    }
    if (R.has_vision && R.advance && R.vis_req_slot >= 0) {
      I.set_slot_rope_delta(R.vis_req_slot, R.vis_mrope_delta);
    }
    PfTimes T = R.T;
    run_.reset();
    if (!device_shared()) {
      pf_tpep_cublas_set_active(I.cfg.device, false);
      pf_tpep_cublas_invalidate_x(I.cfg.device);
      pf_tpep_clear_moe_ntiles(I.cfg.device);
    }
    if (placement_owner) placement_owner->hold(false);  // same engine owner as acquisition
    placement_held = false;
    if (placement_owner && !route_host.empty()) placement_owner->warm_from_prefill(route_host);
    if (!defer_ws_lend) ws_lend_now();  // idle until the next run_begin
    static const bool prewake_cpu = [] {
      const char* s = std::getenv("VX_PF_PREWAKE_CPU");
      return s && *s && std::atoi(s) > 0;
    }();
    if (prewake_cpu && placement_owner && !placement_owner->all_vram_static()) placement_owner->open_cpu_window();
    return T;
  }
  void run_cancel() {
    if (!run_) return;
    (void)cudaSetDevice(I.cfg.device);
    run_->failed = true;
    pre_drop();
    try {
      hjob_join();
    } catch (const std::exception& x) {
      std::fprintf(stderr, "prefill: HCH consumer job failed: %s\n", x.what());
    } catch (...) {
      std::fprintf(stderr, "prefill: HCH consumer job failed\n");
    }
    if (hjob_close_failed.load(std::memory_order_acquire)) close_failed = true;
    if (cs && cudaStreamSynchronize(cs) != cudaSuccess) close_failed = true;
    if (ks && cudaStreamSynchronize(ks) != cudaSuccess) close_failed = true;
    std::vector<cudaEvent_t> failed_hsnap;
    for (auto& ev : hsnap_readers) {
      if (!ev) continue;
      if (cudaEventSynchronize(ev) == cudaSuccess) {
        (void)cudaEventDestroy(ev);
        ev = nullptr;
      } else {
        close_failed = true;
        failed_hsnap.push_back(ev);
      }
    }
    hsnap_readers = std::move(failed_hsnap);
    try { finish_readers(); } catch (...) {}
    if (ride_saved_st) I.st = ride_saved_st;
    ride_saved_st = nullptr;
    if (ride_open) {
      if (!close_failed) {
        if (ride_submitted) { try { ride_end(); } catch (...) { ride_abort(false); } }
        else ride_abort(false);
      } else {
        ride_open = false;
        ride_submitted = false;
        ride_track = nullptr;
      }
    }
    std::fprintf(stderr, "prefill transfers: run %llu cancelled, planned passes %d, drained H2D %.0f bytes\n",
                 static_cast<unsigned long long>(run_epoch), run_->T.passes, run_->T.link_bytes);
    if (close_failed) (void)run_.release();
    else run_.reset();  // deliberately no saved-position/history rollback after partial state writes
    if (!device_shared()) {
      pf_tpep_cublas_set_active(I.cfg.device, false);
      pf_tpep_cublas_invalidate_x(I.cfg.device);
      pf_tpep_clear_moe_ntiles(I.cfg.device);
    }
    if (placement_held && placement_owner) { try { placement_owner->hold(false); } catch (...) {} }
    placement_held = false;
  }
  PfTimes run(std::vector<PfRequest>& reqs, int chunk_run, int sub_run, std::vector<PfDecodeRow>* dec = nullptr, bool advance = true) {
    try {
      run_begin(reqs, chunk_run, sub_run, dec, advance);
      run_advance(std::numeric_limits<int>::max(), false);
      return run_finish();
    } catch (...) {
      run_cancel();
      throw;
    }
  }

  // ---- kernel check: the GEMM of every weight format against a double CPU dot -----------------------------------------
  int kernel_check(int nrows, bool timing) {
    VX_CK(cudaSetDevice(I.cfg.device));
    pf_tpep_cublas_set_active(I.cfg.device, false);
    pf_tpep_cublas_invalidate_x(I.cfg.device);
    pf_tpep_clear_moe_ntiles(I.cfg.device);
    int fails = 0;
    std::mt19937 rng(20261025);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> ud(0, 199);
    struct TM {
      std::string name;
      W w;
      bool expert = false;
    };
    std::vector<TM> mats;
    auto add = [&](const std::string& n, const W& w, bool ex = false) {
      if (!w.d) return;
      for (const auto& m : mats)
        if (m.w.type == w.type && m.w.hc_q8s == w.hc_q8s && m.w.ncols == w.ncols && (w.type != T_F32 || m.w.nrows == w.nrows)) return;
      mats.push_back({n, w, ex});
    };
    for (size_t l = 0; l < I.L.size(); ++l) {
      const LayerW& w = I.L[l];
      const std::string p = std::format("blk.{}.", l);
      add(p + "attn_qkv", w.qkv), add(p + "attn_gate", w.z), add(p + "ssm_out", w.out), add(p + "ssm_alpha", w.alpha);
      add(p + "attn_q", w.q), add(p + "attn_k", w.k), add(p + "attn_v", w.v), add(p + "attn_output", w.o);
      add(p + "indexer.q_proj", w.iq), add(p + "router", w.router), add(p + "gate_inp_shexp", w.shg);
      add(p + "gate_shexp", w.gate_sh), add(p + "down_shexp", w.down_sh);
      add(p + "hc_attn_down", w.hc_attn.down), add(p + "hc_attn_up", w.hc_attn.up);
      // UD's F32 HC injection has a different input width from router/SSM F32.
      if (w.hc_attn.inject.type == T_F32) add(p + "hc_attn_inject", w.hc_attn.inject);
      if (w.hc_ffn.inject.type == T_F32) add(p + "hc_ffn_inject", w.hc_ffn.inject);
    }
    add("output", I.head), add("ple_key", I.ple_key);
    // experts: one blob per distinct gate/up and down format, copied to a device buffer
    std::vector<void*> blobs;
    {
      bool has_f32_h = false;
      for (const auto& m : mats)
        if (!m.expert && m.w.type == T_F32 && m.w.ncols == D.H) has_f32_h = true;
      if (!has_f32_h && D.H > 0) {
        const int synth_m = std::max(64, std::min(nrows, 512));
        std::vector<float> sw(static_cast<size_t>(synth_m) * D.H);
        for (auto& v : sw) v = 0.05f * nd(rng) * (ud(rng) == 0 ? 8.f : 1.f);
        void* dv = nullptr;
        VX_CK(cudaMalloc(&dv, sw.size() * sizeof(float)));
        blobs.push_back(dv);
        VX_CK(cudaMemcpy(dv, sw.data(), sw.size() * sizeof(float), cudaMemcpyHostToDevice));
        mats.push_back({"synth.f32_router", W{static_cast<const uint8_t*>(dv), T_F32, D.H, synth_m, static_cast<int64_t>(D.H) * 4}, false});
      }
    }
    for (size_t l = 0; l < I.L.size(); ++l) {
      const LayerW& w = I.L[l];
      bool need = true;
      for (const auto& m : mats)
        if (m.expert && m.w.type == w.t_gu) need = false;
      bool need_d = true;
      for (const auto& m : mats)
        if (m.expert && m.w.type == w.t_down && m.w.ncols == D.ff) need_d = false;
      if (!need && !need_d) continue;
      void* dv = nullptr;
      VX_CK(cudaMalloc(&dv, static_cast<size_t>(w.blob) + 256));
      blobs.push_back(dv);
      const int e = 7 + static_cast<int>(l) * 13 % 500;
      if (w.lane_from_canon) {
        std::vector<uint8_t> tmp(static_cast<size_t>(w.slab_gu));
        const int bt = lane::base(static_cast<int>(w.t_gu));
        lane::to_lane_matrix(bt, w.gate_host + e * w.slab_gu, tmp.data(), D.ff, w.slab_gu / D.ff);
        VX_CK(cudaMemcpy(dv, tmp.data(), w.slab_gu, cudaMemcpyHostToDevice));
        lane::to_lane_matrix(bt, w.up_host + e * w.slab_gu, tmp.data(), D.ff, w.slab_gu / D.ff);
        VX_CK(cudaMemcpy(static_cast<uint8_t*>(dv) + w.slab_gu, tmp.data(), w.slab_gu, cudaMemcpyHostToDevice));
      } else {
        VX_CK(cudaMemcpy(dv, w.gate_host + e * w.slab_gu, w.slab_gu, cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(static_cast<uint8_t*>(dv) + w.slab_gu, w.up_host + e * w.slab_gu, w.slab_gu, cudaMemcpyHostToDevice));
      }
      VX_CK(cudaMemcpy(static_cast<uint8_t*>(dv) + 2 * w.slab_gu, w.down_host + e * w.slab_down, w.slab_down, cudaMemcpyHostToDevice));
      if (need) {
        W g{static_cast<const uint8_t*>(dv), w.t_gu, D.H, D.ff, w.slab_gu / D.ff};
        mats.push_back({std::format("blk.{}.ffn_gate_exps[{}]", l, e), g, true});
      }
      if (need_d) {
        W dn{static_cast<const uint8_t*>(dv) + 2 * w.slab_gu, w.t_down, D.ff, D.H, w.down_row};
        mats.push_back({std::format("blk.{}.ffn_down_exps[{}]", l, e), dn, true});
      }
    }
    VX_CK(cudaDeviceSynchronize());  // the blob copies above (legacy stream) before the GEMMs on cs
    const int NT = 37;
    float* dx = nullptr;
    float* dy = nullptr;
    const int kmax = 16384;
    VX_CK(cudaMalloc(&dx, sizeof(float) * NT * kmax));
    VX_CK(cudaMalloc(&dy, sizeof(float) * NT * 2 * kmax));
    PrepBuf P1;
    VX_CK(cudaMalloc(&P1.h, 2 * pf_x_rows(NT) * kmax));
    VX_CK(cudaMalloc(&P1.l, 2 * pf_x_rows(NT) * kmax));
    VX_CK(cudaMalloc(&P1.s, 4 * NT));
    VX_CK(cudaMalloc(&P1.sum, 4 * NT * kmax / 32));
    for (const auto& tm : mats) {
      const W& w0 = tm.w;
      // NL3: whole 4-row groups, since a row has no address of its own
      const bool l4 = quant::dequant_l4_supported(w0.type);  // L4 and NL3 whole groups
      const int K = w0.ncols;
      const int M = (w0.type == T_F32 && w0.nrows <= kPfSkMaxM) ? w0.nrows
                  : (l4 ? std::min(nrows, w0.nrows) / 4 * 4 : std::min(nrows, w0.nrows));
      if (K > kmax || (l4 && M == 0)) continue;
      const int r0 = l4 ? (w0.nrows - M) / 8 * 4 : (w0.nrows - M) / 2;
      W w = w0;
      w.d = w0.d + static_cast<int64_t>(r0) * w0.row_bytes;
      w.nrows = M;
      // activations: normal with 1 in 200 outliers x8
      std::vector<float> x(static_cast<size_t>(NT) * K);
      for (auto& v : x) v = nd(rng) * (ud(rng) == 0 ? 8.f : 1.f);
      const bool is_q8s_up = w0.hc_q8s && (w0.nrows > w0.ncols);
      // reference: dequantized rows (src/quant) in double
      std::vector<uint8_t> raw(static_cast<size_t>(M) * w.row_bytes);
      VX_CK(cudaMemcpy(raw.data(), w.d, raw.size(), cudaMemcpyDeviceToHost));
      std::vector<float> wf(static_cast<size_t>(M) * K);
      std::vector<uint8_t> q8_unpack;
      if (w.hc_q8s) q8_unpack.resize(static_cast<size_t>(K / 32) * 34);
      for (int o = 0; o < M; ++o) {
        float* dst = wf.data() + static_cast<size_t>(o) * K;
        if (w.hc_q8s) {
          const uint8_t* srow = raw.data() + static_cast<size_t>(o) * w.row_bytes;
          if (is_q8s_up) {
            const int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
              uint8_t* blk = q8_unpack.data() + static_cast<size_t>(b) * 34;
              std::memcpy(blk, srow + static_cast<size_t>(nb) * 32 + static_cast<size_t>(b) * 2, 2);
              std::memcpy(blk + 2, srow + static_cast<size_t>(b) * 32, 32);
            }
          } else {
            const int nsb = K / 256;
            for (int sb = 0; sb < nsb; ++sb) {
              const uint8_t* sp = srow + static_cast<size_t>(sb) * 272;
              for (int b = 0; b < 8; ++b) {
                uint8_t* blk = q8_unpack.data() + static_cast<size_t>(sb * 8 + b) * 34;
                std::memcpy(blk, sp + 256 + static_cast<size_t>(b) * 2, 2);
                std::memcpy(blk + 2, sp + static_cast<size_t>(b) * 32, 32);
              }
            }
          }
          quant::dequant_row(T_Q8_0, q8_unpack.data(), dst, K);
        } else if (l4) quant::dequant_row_l4(w.type, raw.data(), o, dst, K);
        else quant::dequant_row(w.type, raw.data() + static_cast<size_t>(o) * w.row_bytes, dst, K);
      }
      std::vector<double> ref(static_cast<size_t>(NT) * M), den(ref.size());
      for (int t = 0; t < NT; ++t)
        for (int o = 0; o < M; ++o) {
          double s = 0, a = 0;
          for (int k = 0; k < K; ++k) {
            const double p = static_cast<double>(wf[static_cast<size_t>(o) * K + k]) * x[static_cast<size_t>(t) * K + k];
            s += p, a += std::fabs(p);
          }
          ref[static_cast<size_t>(t) * M + o] = s, den[static_cast<size_t>(t) * M + o] = a;
        }
      auto run_gemm = [&](const std::vector<float>& xin, int nt, bool hilo, int sk, int exact_f32_override, std::vector<float>& out) {
        VX_CK(cudaMemcpyAsync(dx, xin.data(), sizeof(float) * nt * K, cudaMemcpyHostToDevice, cs));  // ordered with the kernels
        prep(dx, K, K, nt, P1, hilo ? 1 : 0);
        PfGemmArgs a = args(w, P1);
        a.hilo = hilo ? 1 : 0;
        if (exact_f32_override >= 0) a.exact_f32 = exact_f32_override;
        a.sk = sk;
        a.n_tok = nt;
        a.y = dy;
        a.ldy = M;
        const dim3 grid(static_cast<unsigned>((M + kPfRows - 1) / kPfRows), static_cast<unsigned>((nt + kPfTok - 1) / kPfTok));
        if (w.hc_q8s) pf_launch_hc_q8s(a, is_q8s_up, grid, cs);
        else pf_launch(w.type, a, grid, cs);
        VX_CK(cudaStreamSynchronize(cs));
        out.resize(static_cast<size_t>(nt) * M);
        VX_CK(cudaMemcpy(out.data(), dy, out.size() * 4, cudaMemcpyDeviceToHost));
      };
      std::vector<float> x1(x.begin(), x.begin() + K), xr(x.size());
      for (int t = 0; t < NT; ++t)
        std::copy(x.begin() + static_cast<size_t>(t) * K, x.begin() + static_cast<size_t>(t + 1) * K, xr.begin() + static_cast<size_t>(NT - 1 - t) * K);
      auto check_arm = [&](int exact_f32_override, int sk, const char* tag) {
        std::vector<float> yh, ys, y1, yr;
        run_gemm(x, NT, true, sk, exact_f32_override, yh);
        run_gemm(x, NT, false, sk, exact_f32_override, ys);
        double eh = 0, es = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
          const double d = std::max(den[i], 1e-30);
          eh = std::max(eh, std::fabs(yh[i] - ref[i]) / d);
          es = std::max(es, std::fabs(ys[i] - ref[i]) / d);
        }
        // invariance: token 0 alone, and the tokens in reverse order (each lands in another tile slot)
        run_gemm(x1, 1, true, sk, exact_f32_override, y1);
        run_gemm(xr, NT, true, sk, exact_f32_override, yr);
        size_t bits = 0;
        for (int o = 0; o < M; ++o) bits += std::memcmp(&y1[o], &yh[o], 4) != 0;
        for (int t = 0; t < NT; ++t)
          for (int o = 0; o < M; ++o) bits += std::memcmp(&yr[static_cast<size_t>(NT - 1 - t) * M + o], &yh[static_cast<size_t>(t) * M + o], 4) != 0;
        const bool ok = eh <= 2e-6 && es <= 5e-3 && bits == 0;
        fails += !ok;
        std::printf("%s pf-gemm%s %-8s %5d cols, %3d rows of %s, %d tokens: max |err| / sum|w x| hi+lo %.2e, hi only %.2e, invariance %zu bit diffs\n",
                    ok ? "ok  " : "FAIL", tag, std::string(ggml_type_name(w.type)).c_str(), K, M, tm.name.c_str(), NT, eh, es, bits);
      };
      if (w.hc_q8s) {
        check_arm(-1, 0, "-q8s");
      } else if (w.type == T_F32) {
        const char* env_tc = std::getenv("VX_PF_F32_TC");
        const bool tc_env_on = env_tc && *env_tc && std::atoi(env_tc) != 0;
        if (tc_env_on) {
          for (int sk = 0; sk < 2; ++sk) check_arm(0, sk, sk ? "-tc22-sk" : "-tc22");
        }
        check_arm(1, 0, "-s1");
      } else {
        const bool has_min = w.type == T_Q4_K || w.type == T_Q5_K;
        for (int sk = 0; sk < (has_min ? 1 : 2); ++sk) check_arm(-1, sk, sk ? "-sk" : "");
      }
      if (timing && !tm.expert && w0.nrows <= 65536) {  // a full-matrix GEMM over 2048 tokens: TFLOPS (useful MACs x 2 / time)
        const int nt = 2048;
        float *bx = nullptr, *by = nullptr;
        PrepBuf P2;
        VX_CK(cudaMalloc(&bx, sizeof(float) * nt * K));
        VX_CK(cudaMalloc(&by, sizeof(float) * static_cast<size_t>(nt) * w0.nrows));
        VX_CK(cudaMalloc(&P2.h, 2ull * pf_x_rows(nt) * K));
        VX_CK(cudaMalloc(&P2.l, 2ull * pf_x_rows(nt) * K));
        VX_CK(cudaMalloc(&P2.s, 4 * nt));
        VX_CK(cudaMalloc(&P2.sum, 4ull * nt * K / 32));
        std::vector<float> xb(static_cast<size_t>(nt) * K);
        for (auto& v : xb) v = nd(rng);
        VX_CK(cudaMemcpyAsync(bx, xb.data(), xb.size() * 4, cudaMemcpyHostToDevice, cs));
        prep(bx, K, K, nt, P2);
        cudaEvent_t e0, e1;
        VX_CK(cudaEventCreate(&e0));
        VX_CK(cudaEventCreate(&e1));
        double tf[2] = {0, 0};
        for (int hl = 0; hl < 2; ++hl) {
          PfGemmArgs a = args(w0, P2);
          a.hilo = hl;
          a.n_tok = nt;
          a.y = by;
          a.ldy = w0.nrows;
          const dim3 grid(static_cast<unsigned>((w0.nrows + kPfRows - 1) / kPfRows), static_cast<unsigned>((nt + kPfTok - 1) / kPfTok));
          auto launch_t = [&]() {
            if (w0.hc_q8s) pf_launch_hc_q8s(a, is_q8s_up, grid, cs);
            else pf_launch(w0.type, a, grid, cs);
          };
          launch_t();
          VX_CK(cudaEventRecord(e0, cs));
          for (int it = 0; it < 3; ++it) launch_t();
          VX_CK(cudaEventRecord(e1, cs));
          VX_CK(cudaEventSynchronize(e1));
          float ms = 0;
          VX_CK(cudaEventElapsedTime(&ms, e0, e1));
          tf[hl] = 2.0 * nt * static_cast<double>(w0.nrows) * K * 3 / (ms * 1e-3) / 1e12;
        }
        std::printf("time pf-gemm %-8s %5d x %6d, 2048 tokens: hi+lo %.1f TFLOPS, hi only %.1f TFLOPS\n", std::string(ggml_type_name(w0.type)).c_str(), K, w0.nrows,
                    tf[1], tf[0]);
        cudaEventDestroy(e0), cudaEventDestroy(e1);
        cudaFree(bx), cudaFree(by), cudaFree(P2.h), cudaFree(P2.l), cudaFree(P2.s), cudaFree(P2.sum);
      }
    }
    // expert mode: 7 tokens x 10 cells all on one down matrix, tiles of 32 cells; fixed-point sum vs double
    for (const auto& tm : mats) {
      if (!tm.expert || tm.w.ncols != D.ff) continue;
      const W& w = tm.w;
      const int ntk = 7, nc = ntk * D.n_used, K = w.ncols, M = w.nrows;
      std::vector<float> x(static_cast<size_t>(nc) * K), wt(nc);
      for (auto& v : x) v = nd(rng) * (ud(rng) == 0 ? 8.f : 1.f);
      for (auto& v : wt) v = 0.05f + 0.1f * std::fabs(nd(rng));
      VX_CK(cudaMemcpyAsync(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice, cs));
      prep(dx, K, K, nc, P1);
      std::vector<PfTile> tl;
      for (int c0 = 0; c0 < nc; c0 += kPfTok) tl.push_back({reinterpret_cast<uint64_t>(w.d), c0, std::min(kPfTok, nc - c0)});
      std::vector<int32_t> ord(nc);
      for (int c = 0; c < nc; ++c) ord[c] = nc - 1 - c;  // reversed: cells land in other tile slots than their order
      const int ntl = static_cast<int>(tl.size());
      VX_CK(cudaMemcpy(tiles, tl.data(), tl.size() * sizeof(PfTile), cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(n_tiles, &ntl, 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(order, ord.data(), ord.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(wts, wt.data(), wt.size() * 4, cudaMemcpyHostToDevice));
      // the model's down mapping: x row = cell, output row = cell / n_used (10 ranks of a token into one row)
      PfGemmArgs a = args(w, P1);
      a.w_off = 0;
      a.tiles = tiles, a.n_tiles = n_tiles, a.order = order;
      a.x_div = 1, a.o_div = D.n_used;  // the model's down mapping: the cell's h in, the token's row out
      a.mode = PF_OUT_FX, a.wts = wts;
      unsigned long long* fx = nullptr;
      VX_CK(cudaMalloc(&fx, sizeof(unsigned long long) * ntk * M));
      VX_CK(cudaMemset(fx, 0, sizeof(unsigned long long) * ntk * M));
      VX_CK(cudaDeviceSynchronize());  // the setup copies / memsets above ran on the legacy stream: no order with cs
      a.yfx = fx;
      pf_launch(w.type, a, dim3(static_cast<unsigned>((M + kPfRows - 1) / kPfRows), static_cast<unsigned>(ntl)), cs);
      VX_CK(cudaStreamSynchronize(cs));
      std::vector<unsigned long long> hf(static_cast<size_t>(ntk) * M);
      VX_CK(cudaMemcpy(hf.data(), fx, hf.size() * 8, cudaMemcpyDeviceToHost));
      cudaFree(fx);
      std::vector<uint8_t> raw(static_cast<size_t>(M) * w.row_bytes);
      VX_CK(cudaMemcpy(raw.data(), w.d, raw.size(), cudaMemcpyDeviceToHost));
      std::vector<float> wf(static_cast<size_t>(M) * K);
      for (int o = 0; o < M; ++o)
        if (quant::dequant_l4_supported(w.type)) quant::dequant_row_l4(w.type, raw.data(), o, wf.data() + static_cast<size_t>(o) * K, K);
        else quant::dequant_row(w.type, raw.data() + static_cast<size_t>(o) * w.row_bytes, wf.data() + static_cast<size_t>(o) * K, K);
      double err = 0;
      for (int t = 0; t < ntk; ++t)
        for (int o = 0; o < M; ++o) {
          double s = 0, den = 0;
          long long acc = 0;
          for (int r = 0; r < D.n_used; ++r) {
            const int c = t * D.n_used + r;
            double dot = 0, ab = 0;
            for (int k = 0; k < K; ++k) {
              const double p = static_cast<double>(wf[static_cast<size_t>(o) * K + k]) * x[static_cast<size_t>(c) * K + k];
              dot += p, ab += std::fabs(p);
            }
            s += wt[c] * dot, den += wt[c] * ab;
          }
          acc = static_cast<long long>(hf[static_cast<size_t>(t) * M + o]);
          const double got = static_cast<double>(acc) * std::ldexp(1.0, -kPfFxShift);
          err = std::max(err, std::fabs(got - s) / std::max(den, 1e-30));
        }
      const bool ok = err <= 2e-6;
      fails += !ok;
      std::printf("%s pf-expert %-8s down %d -> %d, %d cells in %d tiles (reversed order), fixed-point sum: max |err| / sum|w h| %.2e\n",
                  ok ? "ok  " : "FAIL", std::string(ggml_type_name(w.type)).c_str(), K, M, nc, ntl, err);
    }
    cudaFree(dx), cudaFree(dy), cudaFree(P1.h), cudaFree(P1.l), cudaFree(P1.s), cudaFree(P1.sum);
    for (void* b : blobs) cudaFree(b);
    if (optin_smem >= static_cast<int>(kPfGch6Smem)) {
      Dims dg{};
      dg.k_heads = 16, dg.v_heads = 48, dg.kd = 128, dg.vd = 128, dg.conv_dim = 10240;
      const int Tg = 64;
      std::vector<float> h_conv(static_cast<size_t>(Tg) * dg.conv_dim);
      for (int t = 0; t < Tg; ++t) {
        float* row = h_conv.data() + static_cast<size_t>(t) * dg.conv_dim;
        for (int h = 0; h < 2 * dg.k_heads; ++h) {
          double ss = 0;
          for (int i = 0; i < dg.kd; ++i) {
            const float v = 0.5f * nd(rng);
            row[h * dg.kd + i] = v;
            ss += static_cast<double>(v) * v;
          }
          const float scale = (1.0f / std::sqrt(static_cast<float>(ss) + 1e-6f)) *
                              (h < dg.k_heads ? (1.0f / std::sqrt(static_cast<float>(dg.kd))) : 1.0f);
          for (int i = 0; i < dg.kd; ++i) row[h * dg.kd + i] *= scale;
        }
        for (int i = 2 * dg.k_heads * dg.kd; i < dg.conv_dim; ++i) row[i] = 0.25f * nd(rng);
      }
      std::vector<float> h_a(static_cast<size_t>(Tg) * dg.v_heads), h_b(static_cast<size_t>(Tg) * dg.v_heads);
      for (auto& v : h_a) v = 0.3f * nd(rng);
      for (auto& v : h_b) v = -1.5f + 0.3f * nd(rng);
      std::vector<float> h_A(dg.v_heads), h_dt(dg.v_heads);
      for (int h = 0; h < dg.v_heads; ++h) {
        h_A[h] = -0.05f - 0.005f * static_cast<float>(h);
        h_dt[h] = -1.0f;
      }
      const size_t n_state = static_cast<size_t>(dg.v_heads) * dg.kd * dg.vd;
      const size_t n_out = static_cast<size_t>(Tg) * dg.v_heads * dg.vd;
      PfGroup grp{0, Tg, 0, 0};
      RequestSlot rslot{0, 0, 0, 0};
      PfGroup* d_grp = nullptr;
      RequestSlot* d_rslot = nullptr;
      float *d_conv = nullptr, *d_a = nullptr, *d_b = nullptr, *d_A = nullptr, *d_dt = nullptr;
      float *d_s_loop = nullptr, *d_s_gch = nullptr, *d_o_loop = nullptr, *d_o_gch = nullptr;
      VX_CK(cudaMalloc(&d_grp, sizeof(PfGroup)));
      VX_CK(cudaMalloc(&d_rslot, sizeof(RequestSlot)));
      VX_CK(cudaMalloc(&d_conv, h_conv.size() * 4));
      VX_CK(cudaMalloc(&d_a, h_a.size() * 4));
      VX_CK(cudaMalloc(&d_b, h_b.size() * 4));
      VX_CK(cudaMalloc(&d_A, h_A.size() * 4));
      VX_CK(cudaMalloc(&d_dt, h_dt.size() * 4));
      VX_CK(cudaMalloc(&d_s_loop, n_state * 4));
      VX_CK(cudaMalloc(&d_s_gch, n_state * 4));
      VX_CK(cudaMalloc(&d_o_loop, n_out * 4));
      VX_CK(cudaMalloc(&d_o_gch, n_out * 4));
      VX_CK(cudaMemcpy(d_grp, &grp, sizeof(PfGroup), cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_rslot, &rslot, sizeof(RequestSlot), cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_conv, h_conv.data(), h_conv.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_a, h_a.data(), h_a.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_b, h_b.data(), h_b.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_A, h_A.data(), h_A.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemset(d_s_loop, 0, n_state * 4));
      VX_CK(cudaMemset(d_s_gch, 0, n_state * 4));
      VX_CK(cudaDeviceSynchronize());
      Pools p_loop{}, p_gch{};
      p_loop.gdn_state = d_s_loop, p_loop.n_gdn = 1;
      p_gch.gdn_state = d_s_gch, p_gch.n_gdn = 1;
      pf_gdn_loop_kernel<<<dim3(dg.v_heads, dg.vd / 32, 1), dim3(32, 4), 0, cs>>>(
          d_grp, d_rslot, p_loop, 0, d_conv, d_a, d_b, d_A, d_dt, dg, d_o_loop, 0);
      pf_gdn_gch6_kernel<<<dim3(dg.v_heads, 1), 256, kPfGch6Smem, cs>>>(
          d_grp, d_rslot, p_gch, 0, d_conv, d_a, d_b, d_A, d_dt, dg, d_o_gch, 32);
      VX_CK(cudaStreamSynchronize(cs));
      std::vector<float> ho_loop(n_out), ho_gch(n_out), hs_loop(n_state), hs_gch(n_state);
      VX_CK(cudaMemcpy(ho_loop.data(), d_o_loop, n_out * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(ho_gch.data(), d_o_gch, n_out * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hs_loop.data(), d_s_loop, n_state * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hs_gch.data(), d_s_gch, n_state * 4, cudaMemcpyDeviceToHost));
      double num_o = 0, den_o = 0, num_s = 0, den_s = 0;
      for (size_t i = 0; i < n_out; ++i) {
        const double d = static_cast<double>(ho_gch[i]) - ho_loop[i];
        num_o += d * d;
        den_o += static_cast<double>(ho_loop[i]) * ho_loop[i];
      }
      for (size_t i = 0; i < n_state; ++i) {
        const double d = static_cast<double>(hs_gch[i]) - hs_loop[i];
        num_s += d * d;
        den_s += static_cast<double>(hs_loop[i]) * hs_loop[i];
      }
      const double rel_o = std::sqrt(num_o / std::max(den_o, 1e-30));
      const double rel_s = std::sqrt(num_s / std::max(den_s, 1e-30));
      const bool ok_gch = rel_o < 5e-3 && rel_s < 5e-3;
      fails += !ok_gch;
      std::printf("%s pf-gdn-gch6 vs loop (%d tokens, 48 heads): rel L2 err out %.2e, state %.2e\n",
                  ok_gch ? "ok  " : "FAIL", Tg, rel_o, rel_s);
      // Overflow check: force fp16 overflow in V (> 65504), verify gch_flag triggers fallback loop, d_gch_fallbacks > 0,
      // cumulative d_flags stays 0, and output/state match exact FP32 pf_gdn_loop_kernel.
      {
        std::vector<float> hc_ov = h_conv;
        for (int t = 0; t < Tg; ++t) {
          hc_ov[static_cast<size_t>(t) * dg.conv_dim + 2 * dg.k_heads * dg.kd] = 1.0e5f;
        }
        std::vector<float> hs0(n_state);
        for (auto& v : hs0) v = 0.05f * nd(rng);
        VX_CK(cudaMemcpy(d_conv, hc_ov.data(), hc_ov.size() * 4, cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(d_s_loop, hs0.data(), n_state * 4, cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(d_s_gch, hs0.data(), n_state * 4, cudaMemcpyHostToDevice));
        VX_CK(cudaMemset(d_o_loop, 0, n_out * 4));
        VX_CK(cudaMemset(d_o_gch, 0, n_out * 4));
        float* d_bak = nullptr;
        unsigned *d_gf = nullptr, *d_cf = nullptr, *d_fb = nullptr;
        VX_CK(cudaMalloc(&d_bak, n_state * 4));
        VX_CK(cudaMalloc(&d_gf, 4));
        VX_CK(cudaMalloc(&d_cf, 4));
        VX_CK(cudaMalloc(&d_fb, 4));
        VX_CK(cudaMemset(d_cf, 0, 4));
        VX_CK(cudaMemset(d_fb, 0, 4));
        pf_gdn_loop_kernel<<<dim3(dg.v_heads, dg.vd / 32, 1), dim3(32, 4), 0, cs>>>(d_grp, d_rslot, p_loop, 0, d_conv, d_a, d_b, d_A, d_dt, dg, d_o_loop, 0);
        pf_gdn_save_state_kernel<<<dim3(dg.v_heads, 1), 256, 0, cs>>>(d_grp, d_rslot, p_gch, 0, dg, 32, d_bak, d_gf);
        pf_gdn_gch6_kernel<<<dim3(dg.v_heads, 1), 256, kPfGch6Smem, cs>>>(d_grp, d_rslot, p_gch, 0, d_conv, d_a, d_b, d_A, d_dt, dg, d_o_gch, 32, d_gf);
        pf_gdn_fallback_loop_kernel<<<dim3(dg.v_heads, dg.vd / 32, 1), dim3(32, 4), 0, cs>>>(d_grp, d_rslot, p_gch, 0, d_conv, d_a, d_b, d_A, d_dt, dg, d_o_gch, 32, d_bak, d_gf, d_cf, d_fb);
        VX_CK(cudaStreamSynchronize(cs));
        unsigned h_gf = 0, h_cf = 999, h_fb = 0;
        VX_CK(cudaMemcpy(&h_gf, d_gf, 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(&h_cf, d_cf, 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(&h_fb, d_fb, 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(ho_loop.data(), d_o_loop, n_out * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(ho_gch.data(), d_o_gch, n_out * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hs_loop.data(), d_s_loop, n_state * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hs_gch.data(), d_s_gch, n_state * 4, cudaMemcpyDeviceToHost));
        double max_do = 0.0, max_ds = 0.0;
        for (size_t i = 0; i < n_out; ++i) max_do = std::max(max_do, std::abs(static_cast<double>(ho_gch[i]) - ho_loop[i]));
        for (size_t i = 0; i < n_state; ++i) max_ds = std::max(max_ds, std::abs(static_cast<double>(hs_gch[i]) - hs_loop[i]));
        const bool ok_ov = (h_gf != 0u) && (h_fb == 1u) && (h_cf == 0u) && max_do == 0.0 && max_ds == 0.0;
        fails += !ok_ov;
        std::printf("%s pf-gdn-gch6-overflow-fallback (gch_flag=%u, fallbacks=%u, cum_flags=%u, max_diff out=%.2e state=%.2e)\n",
                    ok_ov ? "ok  " : "FAIL", h_gf, h_fb, h_cf, max_do, max_ds);
        cudaFree(d_bak), cudaFree(d_gf), cudaFree(d_cf), cudaFree(d_fb);
      }
      // Native Ampere 2-stage m16n8k16 GDN parity (non-multiple-of-32 Tg=64 + overflow fallback)
      if (I.cfg.card.cc_major >= 8) {
        VX_CK(cudaMemcpy(d_conv, h_conv.data(), h_conv.size() * 4, cudaMemcpyHostToDevice));
        VX_CK(cudaMemset(d_s_loop, 0, n_state * 4));
        VX_CK(cudaMemset(d_s_gch, 0, n_state * 4));
        VX_CK(cudaMemset(d_o_loop, 0, n_out * 4));
        VX_CK(cudaMemset(d_o_gch, 0, n_out * 4));
        unsigned* d_af = nullptr;
        VX_CK(cudaMalloc(&d_af, 4));
        VX_CK(cudaMemset(d_af, 0, 4));
        VX_CK(cudaDeviceSynchronize());
        pf_gdn_loop_kernel<<<dim3(dg.v_heads, dg.vd / 32, 1), dim3(32, 4), 0, cs>>>(
            d_grp, d_rslot, p_loop, 0, d_conv, d_a, d_b, d_A, d_dt, dg, d_o_loop, 0);
        pf_launch_gdn_gch_tpep(true, dim3(dg.v_heads, 1), cs,
                               d_grp, d_rslot, p_gch, 0, d_conv, d_a, d_b, d_A, d_dt, dg, d_o_gch, 32, d_af, Tg);
        VX_CK(cudaStreamSynchronize(cs));
        unsigned h_af = 0;
        VX_CK(cudaMemcpy(&h_af, d_af, 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(ho_loop.data(), d_o_loop, n_out * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(ho_gch.data(), d_o_gch, n_out * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hs_loop.data(), d_s_loop, n_state * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hs_gch.data(), d_s_gch, n_state * 4, cudaMemcpyDeviceToHost));
        double no = 0, do_ = 0, ns_ = 0, ds_ = 0;
        for (size_t i = 0; i < n_out; ++i) {
          const double diff = static_cast<double>(ho_gch[i]) - ho_loop[i];
          no += diff * diff; do_ += static_cast<double>(ho_loop[i]) * ho_loop[i];
        }
        for (size_t i = 0; i < n_state; ++i) {
          const double diff = static_cast<double>(hs_gch[i]) - hs_loop[i];
          ns_ += diff * diff; ds_ += static_cast<double>(hs_loop[i]) * hs_loop[i];
        }
        const double ro = std::sqrt(no / std::max(do_, 1e-30));
        const double rs_ = std::sqrt(ns_ / std::max(ds_, 1e-30));
        const bool ok_amp = (h_af == 0u) && ro < 5e-3 && rs_ < 5e-3;
        fails += !ok_amp;
        std::printf("%s pf-gdn-ampere-2stage vs loop (%d tokens, 48 heads): rel L2 err out %.2e, state %.2e, flag=%u\n",
                    ok_amp ? "ok  " : "FAIL", Tg, ro, rs_, h_af);
        // Overflow fallback check on Ampere 2-stage GDN
        std::vector<float> hc_ov = h_conv;
        for (int t = 0; t < Tg; ++t) hc_ov[static_cast<size_t>(t) * dg.conv_dim + 2 * dg.k_heads * dg.kd] = 1.0e5f;
        std::vector<float> hs0(n_state);
        for (auto& v : hs0) v = 0.05f * nd(rng);
        VX_CK(cudaMemcpy(d_conv, hc_ov.data(), hc_ov.size() * 4, cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(d_s_loop, hs0.data(), n_state * 4, cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(d_s_gch, hs0.data(), n_state * 4, cudaMemcpyHostToDevice));
        VX_CK(cudaMemset(d_o_loop, 0, n_out * 4));
        VX_CK(cudaMemset(d_o_gch, 0, n_out * 4));
        float* d_bak = nullptr;
        unsigned *d_cf = nullptr, *d_fb = nullptr;
        VX_CK(cudaMalloc(&d_bak, n_state * 4));
        VX_CK(cudaMalloc(&d_cf, 4));
        VX_CK(cudaMalloc(&d_fb, 4));
        VX_CK(cudaMemset(d_cf, 0, 4));
        VX_CK(cudaMemset(d_fb, 0, 4));
        VX_CK(cudaDeviceSynchronize());
        pf_gdn_loop_kernel<<<dim3(dg.v_heads, dg.vd / 32, 1), dim3(32, 4), 0, cs>>>(
            d_grp, d_rslot, p_loop, 0, d_conv, d_a, d_b, d_A, d_dt, dg, d_o_loop, 0);
        pf_gdn_save_state_kernel<<<dim3(dg.v_heads, 1), 256, 0, cs>>>(d_grp, d_rslot, p_gch, 0, dg, 32, d_bak, d_af);
        pf_launch_gdn_gch_tpep(true, dim3(dg.v_heads, 1), cs,
                               d_grp, d_rslot, p_gch, 0, d_conv, d_a, d_b, d_A, d_dt, dg, d_o_gch, 32, d_af, Tg);
        pf_gdn_fallback_loop_kernel<<<dim3(dg.v_heads, dg.vd / 32, 1), dim3(32, 4), 0, cs>>>(
            d_grp, d_rslot, p_gch, 0, d_conv, d_a, d_b, d_A, d_dt, dg, d_o_gch, 32, d_bak, d_af, d_cf, d_fb);
        VX_CK(cudaStreamSynchronize(cs));
        unsigned h_cf = 999, h_fb = 0;
        VX_CK(cudaMemcpy(&h_af, d_af, 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(&h_cf, d_cf, 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(&h_fb, d_fb, 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(ho_loop.data(), d_o_loop, n_out * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(ho_gch.data(), d_o_gch, n_out * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hs_loop.data(), d_s_loop, n_state * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hs_gch.data(), d_s_gch, n_state * 4, cudaMemcpyDeviceToHost));
        double mdo = 0.0, mds = 0.0;
        for (size_t i = 0; i < n_out; ++i) mdo = std::max(mdo, std::abs(static_cast<double>(ho_gch[i]) - ho_loop[i]));
        for (size_t i = 0; i < n_state; ++i) mds = std::max(mds, std::abs(static_cast<double>(hs_gch[i]) - hs_loop[i]));
        const bool ok_aov = (h_af != 0u) && (h_fb == 1u) && (h_cf == 0u) && mdo == 0.0 && mds == 0.0;
        fails += !ok_aov;
        std::printf("%s pf-gdn-ampere-overflow-fallback (flag=%u, fallbacks=%u, cum_flags=%u, max_diff out=%.2e state=%.2e)\n",
                    ok_aov ? "ok  " : "FAIL", h_af, h_fb, h_cf, mdo, mds);
        cudaFree(d_bak), cudaFree(d_af), cudaFree(d_cf), cudaFree(d_fb);
      }
      cudaFree(d_grp), cudaFree(d_rslot), cudaFree(d_conv), cudaFree(d_a), cudaFree(d_b), cudaFree(d_A), cudaFree(d_dt);
      cudaFree(d_s_loop), cudaFree(d_s_gch), cudaFree(d_o_loop), cudaFree(d_o_gch);
    }
    // Native Ampere QSA Prefill Attention parity (dense FA2 Br=64 Bc=32 AND sparse coalesced cp.async, hilo=0/1)
    if (I.cfg.card.cc_major >= 8 && D.hd == kPfAttnHd) {
      const int nr_q = 80, ctx_q = 140, n_pages_q = 16;
      Dims dq = D;
      dq.q_heads = 16; dq.kv_heads = 2; dq.hd = 256; dq.page = 16; dq.max_pages = n_pages_q;
      const int qq = dq.q_heads * dq.hd;
      const int sel_s = ctx_q;
      std::vector<int32_t> h_bt(n_pages_q);
      for (int i = 0; i < n_pages_q; ++i) h_bt[i] = i;
      std::vector<uint16_t> h_k(static_cast<size_t>(n_pages_q) * dq.page * dq.kv_heads * dq.hd);
      std::vector<uint16_t> h_v(h_k.size());
      for (auto& x : h_k) x = __half_as_ushort(__float2half(0.4f * nd(rng)));
      for (auto& x : h_v) x = __half_as_ushort(__float2half(0.4f * nd(rng)));
      std::vector<float> h_q(static_cast<size_t>(nr_q) * qq), h_qg(static_cast<size_t>(nr_q) * qq * 2);
      for (auto& x : h_q) x = 0.4f * nd(rng);
      for (auto& x : h_qg) x = 0.5f * nd(rng);
      std::vector<exec::Row> h_rows(nr_q);
      std::vector<int32_t> h_sel(static_cast<size_t>(nr_q) * sel_s, 0), h_nsel(nr_q, 0);
      for (int r = 0; r < nr_q; ++r) {
        const int pos = (ctx_q - nr_q) + r;  // 60..139 (causal, non-multiple of 32 & 64!)
        h_rows[r] = {0, pos, 0, -1, 0, exec::kRowCommit};
        h_nsel[r] = pos + 1;
        for (int t = 0; t <= pos; ++t) h_sel[static_cast<size_t>(r) * sel_s + t] = t;
      }
      exec::WindowHeader hh_q{nr_q, 0, 0, 0};
      exec::RequestSlot rs_q{0, 0, 0, 0};
      int32_t *d_bt_q = nullptr, *d_sel_q = nullptr, *d_nsel_q = nullptr;
      uint16_t *d_kq = nullptr, *d_vq = nullptr;
      float *d_qq = nullptr, *d_qgq = nullptr, *d_att_ref = nullptr, *d_att_amp = nullptr;
      exec::Row* d_rows_q = nullptr;
      exec::WindowHeader* d_hdr_q = nullptr;
      exec::RequestSlot* d_rs_q = nullptr;
      VX_CK(cudaMalloc(&d_bt_q, h_bt.size() * 4));
      VX_CK(cudaMalloc(&d_sel_q, h_sel.size() * 4));
      VX_CK(cudaMalloc(&d_nsel_q, h_nsel.size() * 4));
      VX_CK(cudaMalloc(&d_kq, h_k.size() * 2));
      VX_CK(cudaMalloc(&d_vq, h_v.size() * 2));
      VX_CK(cudaMalloc(&d_qq, h_q.size() * 4));
      VX_CK(cudaMalloc(&d_qgq, h_qg.size() * 4));
      VX_CK(cudaMalloc(&d_att_ref, h_q.size() * 4));
      VX_CK(cudaMalloc(&d_att_amp, h_q.size() * 4));
      VX_CK(cudaMalloc(&d_rows_q, h_rows.size() * sizeof(exec::Row)));
      VX_CK(cudaMalloc(&d_hdr_q, sizeof(hh_q)));
      VX_CK(cudaMalloc(&d_rs_q, sizeof(rs_q)));
      VX_CK(cudaMemcpy(d_bt_q, h_bt.data(), h_bt.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_sel_q, h_sel.data(), h_sel.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_nsel_q, h_nsel.data(), h_nsel.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_kq, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_vq, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_qq, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_qgq, h_qg.data(), h_qg.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_rows_q, h_rows.data(), h_rows.size() * sizeof(exec::Row), cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_hdr_q, &hh_q, sizeof(hh_q), cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_rs_q, &rs_q, sizeof(rs_q), cudaMemcpyHostToDevice));
      VX_CK(cudaDeviceSynchronize());
      Pools pq{};
      pq.n_qsa = 1; pq.n_pages_total = n_pages_q; pq.kv_mode = KvMode::F16;
      pq.block_table = d_bt_q; pq.k = d_kq; pq.v = d_vq;
      launch_pf_qsa_attn<4>(dim3(dq.kv_heads * 2, nr_q), pf_attn_smem(sel_s, 4), cs,
                            d_hdr_q, d_rows_q, d_rs_q, pq, 0, d_qq, d_qgq, d_sel_q, d_nsel_q, sel_s, dq, d_att_ref);
      VX_CK(cudaStreamSynchronize(cs));
      std::vector<float> href(h_q.size()), hamp(h_q.size());
      VX_CK(cudaMemcpy(href.data(), d_att_ref, href.size() * 4, cudaMemcpyDeviceToHost));
      for (int dense_m : {1, 0}) {
        for (int hl : {0, 1}) {
          VX_CK(cudaMemsetAsync(d_att_amp, 0, h_q.size() * 4, cs));
          const bool launched = pf_tpep_try_launch_qsa_attn_ampere(
              I.cfg.card.cc_major, optin_smem, dense_m != 0, nr_q, cs,
              d_hdr_q, d_rows_q, d_rs_q, pq, 0, d_qq, d_qgq, d_sel_q, d_nsel_q, sel_s, dq, d_att_amp, hl != 0);
          VX_CK(cudaStreamSynchronize(cs));
          VX_CK(cudaMemcpy(hamp.data(), d_att_amp, hamp.size() * 4, cudaMemcpyDeviceToHost));
          double se = 0.0, sr = 0.0;
          for (size_t i = 0; i < href.size(); ++i) {
            const double diff = static_cast<double>(hamp[i]) - href[i];
            se += diff * diff; sr += static_cast<double>(href[i]) * href[i];
          }
          const double rel = std::sqrt(se / std::max(sr, 1e-30));
          const double tol = hl ? 2e-5 : 2e-3;
          const bool ok_q = launched && rel < tol;
          fails += !ok_q;
          std::printf("%s pf-qsa-ampere-%s (G=8, hilo=%d, %d rows): rel L2 err %.2e\n",
                      ok_q ? "ok  " : "FAIL", dense_m ? "fa2-dense" : "sparse", hl, nr_q, rel);
        }
      }
      cudaFree(d_bt_q); cudaFree(d_sel_q); cudaFree(d_nsel_q); cudaFree(d_kq); cudaFree(d_vq);
      cudaFree(d_qq); cudaFree(d_qgq); cudaFree(d_att_ref); cudaFree(d_att_amp);
      cudaFree(d_rows_q); cudaFree(d_hdr_q); cudaFree(d_rs_q);
    }
    if (cfg.idx_tc) fails += idx_check(timing);
    return fails;
  }

  // indexer v2 (certified tensor cores) against v1 (S1's exact scores + S1's selection) on synthetic keys of one request:
  // the token lists must be the same ids in the same order for every row (ties included: a run of equal keys)
  int idx_check(bool timing) {
    const int req = I.open_request();
    if (req < 0) return 1;
    const int nbk = std::min(D.max_blocks, I.cfg.max_context / D.ix_ratio);
    if (nbk <= D.ix_top_blocks + 64) {
      std::printf("skip pf-idx: context %d too short for the selection (--max-context >= 4096)\n", I.cfg.max_context);
      I.close_request_slot(req);
      return 0;
    }
    std::mt19937 rng(77);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int ql = 0, per_page = D.page / D.ix_ratio;
    if (I.kv_pool.enabled) {
      I.ensure_kv_pages(req, nbk * D.ix_ratio, 0);
      VX_CK(cudaStreamSynchronize(I.st));
    }
    // pooled keys of blocks [0, nbk) (layer 0 of the request's pages); a run of 300 equal keys makes ties
    std::vector<float> pk(static_cast<size_t>(nbk) * D.ix_dim);
    for (auto& v : pk) v = nd(rng);
    for (int b = 1000; b < std::min(nbk, 1300); ++b)
      std::copy(pk.begin() + 999 * D.ix_dim, pk.begin() + 1000 * D.ix_dim, pk.begin() + static_cast<size_t>(b) * D.ix_dim);
    for (int b = 0; b < nbk; ++b) {
      const int lp = (b * D.ix_ratio) / D.page;
      const int64_t page_id = I.kv_pool.enabled
                                  ? static_cast<int64_t>(I.kv_pool.slot_pages[static_cast<size_t>(req)][static_cast<size_t>(lp)])
                                  : static_cast<int64_t>(req) * D.max_pages + lp;
      float* dst = I.P.pooled + ((static_cast<int64_t>(ql) * I.P.n_pages_total + page_id) * per_page + b % per_page) * D.ix_dim;
      VX_CK(cudaMemcpy(dst, pk.data() + static_cast<size_t>(b) * D.ix_dim, D.ix_dim * 4, cudaMemcpyHostToDevice));
    }
    const int R = std::min(cfg.sel_rows, 256);
    std::vector<exec::Row> hr(R);
    std::vector<float> iqv(static_cast<size_t>(R) * D.ix_heads * D.ix_dim);
    for (int r = 0; r < R; ++r) {
      int pos = nbk * D.ix_ratio - 1 - r * 37;  // most rows near the end, a few short ones
      if (r % 50 == 7) pos = 1500 + r;
      hr[r] = {req, std::max(0, pos), 0, -1, 0, exec::kRowCommit};
    }
    for (int r = 0; r < R; ++r) {
      for (int k = 0; k < D.ix_heads * D.ix_dim; ++k) iqv[static_cast<size_t>(r) * D.ix_heads * D.ix_dim + k] = nd(rng);
      if (r % 9 == 4)  // a query that sees the run of equal keys: its own copy of block 999's key in every head
        for (int h = 0; h < D.ix_heads; ++h)
          for (int k = 0; k < D.ix_dim; ++k) iqv[(static_cast<size_t>(r) * D.ix_heads + h) * D.ix_dim + k] = pk[999 * D.ix_dim + k];
    }
    exec::Row* drw = nullptr;
    float* diq = nullptr;
    exec::WindowHeader* dhd = nullptr;
    VX_CK(cudaMalloc(&drw, sizeof(exec::Row) * R));
    VX_CK(cudaMalloc(&diq, iqv.size() * 4));
    VX_CK(cudaMalloc(&dhd, sizeof(exec::WindowHeader)));
    const exec::WindowHeader hh{R, 0, 0, 0};
    VX_CK(cudaMemcpy(drw, hr.data(), sizeof(exec::Row) * R, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(diq, iqv.data(), iqv.size() * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(dhd, &hh, sizeof hh, cudaMemcpyHostToDevice));
    VX_CK(cudaDeviceSynchronize());  // legacy-stream copies above have no order with cs
    int nbmax = 0;
    for (const auto& r : hr) nbmax = std::max(nbmax, (r.pos + 1) / D.ix_ratio);
    cudaEvent_t e0, e1, e2;
    VX_CK(cudaEventCreate(&e0));
    VX_CK(cudaEventCreate(&e1));
    VX_CK(cudaEventCreate(&e2));
    // v1
    VX_CK(cudaEventRecord(e0, cs));
    launch_qsa_scores(drw, R, nbmax, ql, diq, D);
    launch_qsa_select(dhd, drw, R, nbmax, scores, D, sel, n_sel, I.sel_stride, cs);
    VX_CK(cudaEventRecord(e1, cs));
    VX_CK(cudaStreamSynchronize(cs));
    std::vector<int32_t> s1(static_cast<size_t>(R) * I.sel_stride), n1(R), s2(s1.size()), n2(R), nd2(R);
    VX_CK(cudaMemcpy(s1.data(), sel, s1.size() * 4, cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(n1.data(), n_sel, R * 4, cudaMemcpyDeviceToHost));
    VX_CK(cudaMemsetAsync(sel, 0xff, s1.size() * 4, cs));
    // v2
    VX_CK(cudaMemsetAsync(iflag, 0, 8, cs));
    cudaEvent_t e3;
    VX_CK(cudaEventCreate(&e3));
    VX_CK(cudaEventRecord(e2, cs));
    pf_idx_p16_kernel<<<(nbk * 32 + 255) / 256, 256, 0, cs>>>(I.d_slots, req, I.P, ql, 0, nbk, D, ist, iflag);
    VX_CK(cudaEventRecord(e3, cs));
    launch_pf_idx_certified(drw, R, nbmax, ql, diq, D);
    cudaEvent_t e4;
    VX_CK(cudaEventCreate(&e4));
    VX_CK(cudaEventRecord(e4, cs));
    VX_CK(cudaStreamSynchronize(cs));
    VX_CK(cudaGetLastError());
    VX_CK(cudaMemcpy(s2.data(), sel, s2.size() * 4, cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(n2.data(), n_sel, R * 4, cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(nd2.data(), ineed, R * 4, cudaMemcpyDeviceToHost));
    std::vector<int32_t> cn(R);
    VX_CK(cudaMemcpy(cn.data(), icnt, R * 4, cudaMemcpyDeviceToHost));
    int bad = 0, fb = 0;
    double cand_mean = 0;
    for (int r = 0; r < R; ++r) {
      fb += nd2[r] != 0;
      cand_mean += cn[r];
      const bool same_ids = n1[r] == n2[r] && std::memcmp(&s1[static_cast<size_t>(r) * I.sel_stride], &s2[static_cast<size_t>(r) * I.sel_stride], 4 * static_cast<size_t>(n1[r])) == 0;
      if (!same_ids) {
        if (bad < 3) std::printf("     pf-idx row %d (pos %d): n_sel %d vs %d, fallback %d\n", r, hr[r].pos, n1[r], n2[r], nd2[r]);
        ++bad;
      }
    }
    float t1 = 0, tc = 0, tp = 0;
    VX_CK(cudaEventElapsedTime(&t1, e0, e1));
    VX_CK(cudaEventElapsedTime(&tp, e2, e3));
    VX_CK(cudaEventElapsedTime(&tc, e3, e4));
    std::printf("%s pf-idx certified vs exact selection: %d rows, up to %d blocks: %d rows differ, %d took the exact fallback, candidates %.0f per row"
                " | exact %.1f us/row, certified %.1f us/row (+ fp16 keys %.0f us once)\n",
                bad ? "FAIL" : "ok  ", R, nbmax, bad, fb, cand_mean / R, t1 * 1e3 / R, tc * 1e3 / R, tp * 1e3);
    (void)timing;
    cudaEventDestroy(e0), cudaEventDestroy(e1), cudaEventDestroy(e2), cudaEventDestroy(e3), cudaEventDestroy(e4);
    cudaFree(drw), cudaFree(diq), cudaFree(dhd);
    I.close_request_slot(req);
    return bad ? 1 : 0;
  }

  // ---- diagnosis: the residual streams after every layer, prefill rows against decode rows (Engine::step's stages) ----
  float* dbg = nullptr;  // pinned [layer][row][HCH] when set: run() copies hyper after every layer (one pass only)
  float* dbg_rl = nullptr;  // pinned [layer][row][n_expert]: the router logits of every layer (with dbg)
  int dbg_rows = 0;
  int debug_layers(const std::vector<int32_t>& toks) {
    if (toks.empty()) fail("prefill: debug_layers called with empty tokens");
    VX_CK(cudaSetDevice(I.cfg.device));
    const int n = static_cast<int>(toks.size()), NL = static_cast<int>(I.L.size());
    const size_t per = static_cast<size_t>(D.HCH);
    const size_t ne = static_cast<size_t>(D.n_expert);
    int req_pf = -1, req_dec = -1;
    struct DebugGuard {
      Impl& self;
      int& r_pf;
      int& r_dec;
      ~DebugGuard() {
        (void)cudaSetDevice(self.I.cfg.device);
        if (self.ride_saved_st) { self.I.st = self.ride_saved_st; self.ride_saved_st = nullptr; }
        const bool drained = !self.cs || (cudaStreamSynchronize(self.cs) == cudaSuccess);
        if (!drained) {
          (void)cudaGetLastError();
          self.close_failed = true;
        }
        if (self.ride_open) {
          if (drained) {
            if (self.ride_submitted) { try { self.ride_end(); } catch (...) { self.ride_abort(false); } }
            else self.ride_abort(false);
          } else {
            self.ride_open = false;
            self.ride_submitted = false;
            self.ride_track = nullptr;
          }
        }
        if (r_dec >= 0) { try { self.I.close_request_slot(r_dec); } catch (...) {} r_dec = -1; }
        if (r_pf >= 0) { try { self.I.close_request_slot(r_pf); } catch (...) {} r_pf = -1; }
        if (drained) {
          if (self.dbg) { (void)cudaFreeHost(self.dbg); self.dbg = nullptr; }
          if (self.dbg_rl) { (void)cudaFreeHost(self.dbg_rl); self.dbg_rl = nullptr; }
        } else {
          self.dbg = nullptr;
          self.dbg_rl = nullptr;
        }
        self.dbg_rows = 0;
      }
    } dbg_guard{*this, req_pf, req_dec};
    VX_CK(cudaHostAlloc(reinterpret_cast<void**>(&dbg), sizeof(float) * NL * n * per, cudaHostAllocDefault));
    VX_CK(cudaHostAlloc(reinterpret_cast<void**>(&dbg_rl), sizeof(float) * NL * n * ne, cudaHostAllocDefault));
    dbg_rows = n;
    std::vector<PfRequest> v(1);
    req_pf = I.open_request();
    v[0].req = req_pf;
    v[0].tokens = toks;
    v[0].all_logits = true;
    run(v, n, n, nullptr);
    I.close_request_slot(req_pf);
    req_pf = -1;
    std::vector<float> pf(dbg, dbg + static_cast<size_t>(NL) * n * per);
    std::vector<float> pf_rl(dbg_rl, dbg_rl + static_cast<size_t>(NL) * n * ne);
    // decode: one row per window through the S1 stages, the residual copied after every layer
    req_dec = I.open_request();
    const int rq = req_dec;
    std::vector<float> dc(pf.size());
    std::vector<std::vector<float>> dlog;
    VX_CK(cudaDeviceSynchronize());
    for (int p = 0; p < n; ++p) {
      std::vector<StepRow> rows{{rq, toks[p], true}};
      const int R = ride_stage(rows);
      cudaStream_t saved = I.st;
      ride_saved_st = saved;
      I.st = cs;
      ride_input(R);
      for (int l = 0; l < NL; ++l) {
        ride_layer(l, R, nullptr);
        VX_CK(cudaMemcpyAsync(dbg + (static_cast<size_t>(l) * n + p) * per, I.hyper, per * 4, cudaMemcpyDeviceToHost, cs));
        VX_CK(cudaMemcpyAsync(dbg_rl + (static_cast<size_t>(l) * n + p) * ne, I.rlog, ne * 4, cudaMemcpyDeviceToHost, cs));
      }
      ride_head(R);
      I.st = saved;
      ride_saved_st = nullptr;
      VX_CK(cudaStreamSynchronize(cs));
      ride_end();
      std::vector<int32_t> next;
      std::vector<std::vector<float>> lg;
      ride_collect(next, &lg, true);
      dlog.push_back(std::move(lg[0]));
    }
    std::copy(dbg, dbg + dc.size(), dc.begin());
    std::vector<float> dc_rl(dbg_rl, dbg_rl + pf_rl.size());
    I.close_request_slot(req_dec);
    req_dec = -1;
    cudaFreeHost(dbg);
    cudaFreeHost(dbg_rl);
    dbg = nullptr, dbg_rl = nullptr;
    // routing: (layer, position)s whose top-n_used expert sets differ between the paths, with the decode path's gap
    // between its n_used-th and next logit (a near tie flips on rounding-level differences)
    {
      const int K = D.n_used;
      int flips = 0;
      for (int l = 0; l < NL; ++l)
        for (int q = 0; q < n; ++q) {
          const float* a = &pf_rl[(static_cast<size_t>(l) * n + q) * ne];
          const float* b = &dc_rl[(static_cast<size_t>(l) * n + q) * ne];
          std::vector<int> ia(ne), ib(ne);
          for (size_t e = 0; e < ne; ++e) ia[e] = ib[e] = static_cast<int>(e);
          auto by = [](const float* v) { return [v](int x, int y) { return v[x] > v[y] || (v[x] == v[y] && x < y); }; };
          std::partial_sort(ia.begin(), ia.begin() + K + 1, ia.end(), by(a));
          std::partial_sort(ib.begin(), ib.begin() + K + 1, ib.end(), by(b));
          std::vector<int> sa(ia.begin(), ia.begin() + K), sb(ib.begin(), ib.begin() + K);
          std::sort(sa.begin(), sa.end()), std::sort(sb.begin(), sb.end());
          if (sa == sb) continue;
          if (++flips <= 12) {
            std::string sw;
            for (int e : sa)
              if (!std::binary_search(sb.begin(), sb.end(), e)) sw += std::format(" prefill-only {} ({:.9g} / decode {:.9g})", e, a[e], b[e]);
            for (int e : sb)
              if (!std::binary_search(sa.begin(), sa.end(), e)) sw += std::format(" decode-only {} ({:.9g} / prefill {:.9g})", e, b[e], a[e]);
            std::printf("route flip: layer %d position %d: decode logits #%d %.9g, #%d %.9g (gap %.3g = %.2f ulp);%s\n", l, q, K, b[ib[K - 1]], K + 1,
                        b[ib[K]], b[ib[K - 1]] - b[ib[K]], (b[ib[K - 1]] - b[ib[K]]) / std::max(std::fabs(b[ib[K - 1]]) * 1.1920929e-7f, 1e-30f), sw.c_str());
          }
        }
      std::printf("route flips (top-%d sets differ): %d of %d (layer, position)s\n", K, flips, NL * n);
    }
    int first_bad = -1;
    for (int l = 0; l < NL; ++l) {
      std::string line = std::format("layer {:2d} {}:", l, I.L[l].kind == model::LayerKind::GDN ? "GDN" : "QSA");
      double worst = 0;
      for (int p = 0; p < n; ++p) {
        double mx = 0, num = 0;
        for (size_t i = 0; i < per; ++i) {
          const double a = pf[(static_cast<size_t>(l) * n + p) * per + i], b = dc[(static_cast<size_t>(l) * n + p) * per + i];
          mx = std::max(mx, std::fabs(b));
          num = std::max(num, std::fabs(a - b));
        }
        const double rel = num / std::max(mx, 1e-30);
        worst = std::max(worst, rel);
        line += std::format(" {:.1e}", rel);
      }
      std::printf("%s\n", line.c_str());
      if (worst > 1e-3 && first_bad < 0) first_bad = l;
    }
    std::printf("debug-layers: max |prefill - decode| / max |decode| per position after each layer; first layer above 1e-3: %d\n", first_bad);
    return first_bad;
  }

  // diagnosis of layer 0 for one token: the prefill path's intermediates against the S1 kernels on the same inputs
  // (dumped: HC attn mixed, GDN qkv, GDN out (ybuf), residual after inject, HC ffn mixed, router logits, residual after
  // the layer)

  unsigned read_status_words(unsigned* out_fb = nullptr) const {
    unsigned w[2] = {0u, 0u};
    if (d_flags) {
      int prev = -1;
      const bool restore = (cudaGetDevice(&prev) == cudaSuccess && prev != I.cfg.device);
      if (restore) VX_CK(cudaSetDevice(I.cfg.device));
      struct RestoreDev {
        int dev;
        bool active;
        ~RestoreDev() { if (active) (void)cudaSetDevice(dev); }
      } rg{prev, restore};
      VX_CK(cudaMemcpy(w, d_flags, sizeof(w), cudaMemcpyDeviceToHost));
    }
    if (out_fb) *out_fb = w[1];
    return w[0];
  }

  unsigned flags() const { return read_status_words(); }

  std::string report() const {
    std::string s = std::format("prefill: chunk {} rows, sub-chunk {} rows, {} stream buffer(s) x {:.3f} GB, activations {}, workspace {:.3f} GB",
                                C, S, sbuf.size(), sbuf_bytes / 1e9, cfg.hilo ? "fp16 hi+lo" : "fp16 hi", ws_bytes / 1e9);
    double streamed = 0;
    int full = 0;
    for (size_t l = 0; l < layer_bytes.size(); ++l) {
      streamed += static_cast<double>(layer_bytes[l]);
      if (layer_bytes[l]) ++full;
    }
    s += std::format("\n  stream plan per pass {:.2f} GB ({} layers; before first run: RAM capacity, after: latest held snapshot), link at load {:.2f} GB/s -> {:.2f} s/pass",
                     streamed / 1e9, full, I.link_gbs, I.link_gbs > 0 ? streamed / 1e9 / I.link_gbs : 0.0);
    s += "\n  registry use (precision grades):" + grades;
    return s;
  }

  // Workspace lending (s3:ws_lend): after a finished run, lend the large buffers (not the indexer store, which a later run may extend)
  // to the VRAM market with the run's routing as the fill order. Off: nothing
  void ws_lend_now() {
    if (ws_lent || !placement_owner || !placement_owner->ws_lend_enabled()) return;
    if (ws_regions.empty())
      for (size_t i = 0; i < allocs.size(); ++i)
        if (alloc_bytes[i] >= kWsLendMin && allocs[i] != static_cast<void*>(ist.p16) && allocs[i] != static_cast<void*>(ist.pn))
          ws_regions.push_back({allocs[i], alloc_bytes[i]});
    if (ws_regions.empty()) return;
    std::vector<std::pair<int, int>> hints;
    for (const WarmHint& h : warm()) hints.push_back({h.layer, h.expert});
    placement_owner->ws_lend(ws_regions, hints);
    I.expert_vram_bytes = placement_owner->vram_bytes();
    ws_lent = true;
  }

  std::vector<WarmHint> warm() const {
    std::vector<WarmHint> v;
    const double link_Bpus = (I.link_gbs > 0 ? I.link_gbs : 6.4) * 1e3;
    uint64_t total = 0;
    for (auto c : route_host) total += c;
    const int E = D.n_expert;
    for (size_t i = 0; i < route_host.size(); ++i) {
      if (!route_host[i]) continue;
      const int l = static_cast<int>(i / E), e = static_cast<int>(i % E);
      WarmHint h;
      h.layer = l, h.expert = e, h.rows = route_host[i];
      const double share = static_cast<double>(route_host[i]) / static_cast<double>(std::max<uint64_t>(1, total / I.L.size()));
      h.value_us = std::min(1.0, share * D.n_used) * static_cast<double>(I.L[l].blob) / link_Bpus;
      v.push_back(h);
    }
    std::sort(v.begin(), v.end(), [](const WarmHint& a, const WarmHint& b) { return a.value_us > b.value_us; });
    return v;
  }
};

// One prefill executor per engine (its workspace is the ledger's prefill_workspace): a Prefiller made by a tool is the
// one the engine track (prefill/engine_track.cuh) runs Prefill / Mixed windows on; without one the track makes its own.

// Map mutations are protected across independent engines; all operations on ONE engine
// (including close, bind, callbacks and wrapper destruction) stay on its serialized control owner.
struct PfExecutorSlot {
  Engine::Impl* engine = nullptr;
  Prefiller::Impl* use = nullptr;
  std::unique_ptr<Prefiller::Impl> own;
  std::unique_ptr<Prefiller::Impl>* external = nullptr;
  offload::MoeStage* offload = nullptr;
  tier::ExpertTier* tier = nullptr;
  bool bound = false;
};
inline std::map<uint64_t, PfExecutorSlot>& pf_executor_slots() {
  static std::map<uint64_t, PfExecutorSlot> m;
  return m;
}
inline std::mutex& pf_executor_mutex() { static std::mutex m; return m; }
inline void pf_bind_offload(Engine::Impl& e, offload::MoeStage* owner, tier::ExpertTier* source = nullptr) {
  if (!e.close_ctl.accepts_work()) fail("prefill: bind while closing");
  std::lock_guard lock(pf_executor_mutex());
  auto& slot = pf_executor_slots()[e.engine_id];
  if (slot.use || (slot.engine && slot.engine != &e)) fail("prefill: owner binding changed after use");
  slot.engine = &e; slot.offload = owner; slot.tier = source; slot.bound = true;
}
inline offload::MoeStage* pf_offload_owner(Engine::Impl& e) {
  if (!e.close_ctl.accepts_work()) fail("prefill: engine {} is closing", e.engine_id);
  bool has_s3 = false, has_s4 = false;
  for (const Track* t : e.active) {
    has_s3 |= std::strcmp(t->name, "s3") == 0;
    has_s4 |= std::strcmp(t->name, "s4") == 0;
  }
  if (has_s3) {
    auto has_off_tok = [](const std::string& s) {
      std::stringstream ss(s);
      std::string kv;
      while (std::getline(ss, kv, ';')) {
        const auto b = kv.find_first_not_of(" \t");
        if (b == std::string::npos) continue;
        const auto e_pos = kv.find_last_not_of(" \t");
        std::string tok = kv.substr(b, e_pos - b + 1);
        for (char& ch : tok) {
          if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        }
        if (tok == "off" || tok == "off=1" || tok == "off=true" || tok == "off=on" || tok == "off=yes") return true;
      }
      return false;
    };
    const auto it = e.cfg.track_opts.find("s3");
    if (it != e.cfg.track_opts.end() && has_off_tok(it->second)) has_s3 = false;
    else if (it == e.cfg.track_opts.end()) {
      if (const char* env = std::getenv("VX_S3"); env && has_off_tok(env)) has_s3 = false;
    }
  }
  if (!has_s4) fail("prefill: direct executor requires the S4 close owner to be active");
  std::lock_guard lock(pf_executor_mutex());
  auto& slot = pf_executor_slots()[e.engine_id];
  if (slot.engine && slot.engine != &e) fail("prefill: stale engine identity");
  slot.engine = &e;
  if (has_s3 && (!slot.bound || !slot.offload)) fail("prefill: engine-keyed S3 owner has not been bound");
  return slot.offload;
}
// Workspace fallback (prefill.h PfWorkspaceOom): the next smaller workspace after an out-of-memory - half the effective
// chunk (not below kPfMinChunk rows; the sub-chunk follows), then one stream buffer at the smallest chunk. False when
// there is none. Neither changes the outputs (chunk-size invariance; the buffer count only changes copy overlap).
inline constexpr int kPfMinChunk = 512;
inline bool pf_smaller_workspace(PfConfig& c, int max_context, int min_chunk = kPfMinChunk) {
  static constexpr int kSteps[] = {3072, 2560, 2064, 1792, 1536, 1280, 1024, 768, 512, 384, 256, 128};
  const int eff = std::min(c.chunk, max_context);
  if (eff > 3072) {
    c.chunk = std::max(3072, eff / 2);
    return true;
  }
  if (c.bufs > 1 && eff <= 2064) {
    c.bufs = 1;
    return true;
  }
  for (int st : kSteps) {
    if (st < eff && st >= min_chunk) {
      c.chunk = st;
      return true;
    }
  }
  if (c.bufs > 1) {
    c.bufs = 1;
    return true;
  }
  if (eff > min_chunk) {
    c.chunk = min_chunk;
    return true;
  }
  return false;
}
inline Prefiller::Impl& pf_executor(Engine::Impl& e) {
  auto* owner = pf_offload_owner(e);
  tier::ExpertTier* source = nullptr;
  {
    std::lock_guard lock(pf_executor_mutex());
    auto& s = pf_executor_slots().at(e.engine_id);
    if (s.use) {
      s.use->require_open();
      if (s.use->fitq_imma_ws_on && (e.cfg.shared_device || pf_tpep_device_shared(e.cfg.device))) {
        fail("prefill: cached single-GPU FITQ IMMA executor cannot run on a shared device (set cfg.shared_device=true before Engine creation)");
      }
      return *s.use;
    }
    source = s.tier;
  }
  // The deferred workspace is allocated here, at the first prefill: placement may have left less than the ledger
  // reserved at long contexts. A failed allocation is
  // cleaned up by the constructor; retry smaller instead of ending the engine.
  PfConfig cfg{};
  cfg.far_topk = e.cfg.sel.pf_far_topk;
  cfg.far_near = e.cfg.sel.pf_far_near;
  cfg.last_dead = e.cfg.sel.pf_lastdead;
  cfg.route_tau = e.cfg.sel.route_tau;
  // measurement switches (off by default; the outputs do not depend on them): VX_PF_CHUNK = rows per pass (chunk-size
  // invariance: same bits), VX_PF_TIMES = 1 a 'prefill times' line per run, 2 + in-stream phase stamps (cfg.timing)
  const char* env_chunk = std::getenv("VX_PF_CHUNK");
  const char* env_times = std::getenv("VX_PF_TIMES");
  const char* env_hi = std::getenv("VX_PF_HI");
  const int times_level = env_times ? std::atoi(env_times) : 0;
  const bool explicit_chunk = env_chunk && std::atoi(env_chunk) > 0;
  if (explicit_chunk) cfg.chunk = std::atoi(env_chunk);
  else if (e.cfg.track_opts.count("s7") && e.cfg.sel.mode == Mode::Default && !e.cfg.sel.require_batch_invariance)
    cfg.chunk = 8192;
  const auto& opt = e.cfg.sel.opt_in;
  const auto& dis = e.cfg.sel.disable;
  const bool allow_lossy_pf = e.cfg.sel.mode == Mode::Default && !e.cfg.sel.require_batch_invariance;
  const bool pf_hi_opted =
      allow_lossy_pf &&
      (std::find(opt.begin(), opt.end(), "pf_hi") != opt.end() ||
       std::find(opt.begin(), opt.end(), "pf-hi") != opt.end()) &&
      std::find(dis.begin(), dis.end(), "pf_hi") == dis.end() &&
      std::find(dis.begin(), dis.end(), "pf-hi") == dis.end() &&
      std::find(dis.begin(), dis.end(), "all") == dis.end() &&
      std::find(dis.begin(), dis.end(), "*") == dis.end();
  const bool pf_hi_auto = pf_host::pf_hi_auto_default(e.cfg.card.cc_major, e.cfg.card.cc_minor, e.cfg.sel);
  const char* env_hilo = std::getenv("VX_PF_HILO");
  const bool env_req_hi = (env_hilo && *env_hilo && std::atoi(env_hilo) == 0) ||
                          (env_hi && *env_hi && std::atoi(env_hi) != 0) ||
                          pf_hi_default_on();
  if (env_req_hi && !pf_hi_opted && !pf_hi_auto) {
    fail("prefill: VX_PF_HI=1 / VX_PF_HILO=0 / VX_PF_HI_DEFAULT=1 is lossy and requires Default mode (non-reproducible) and --opt-in pf_hi");
  }
  if (env_hilo && *env_hilo)
    cfg.hilo = std::atoi(env_hilo) != 0;
  else if (env_hi && *env_hi)
    cfg.hilo = std::atoi(env_hi) == 0;
  else if (pf_hi_opted || pf_hi_auto)
    cfg.hilo = false;
  cfg.timing = times_level >= 2;
  double stage_layer_max = -1;
  if (e.n_ram == 0 && !source) {
    stage_layer_max = 0.0;
  } else {
    for (const auto& w : e.L) stage_layer_max = std::max(stage_layer_max, static_cast<double>(w.blob) * e.D.n_expert);
  }
  const char* env_bufs = std::getenv("VX_PF_BUFS");
  const bool explicit_bufs = env_bufs && (std::atoi(env_bufs) == 1 || std::atoi(env_bufs) == 2);
  if (explicit_bufs) {
    cfg.bufs = std::atoi(env_bufs);
  } else if (e.cfg.auto_prefill_bufs == 1 || pf_host::pf_should_auto_1buf(stage_layer_max, e.cfg.card.vram)) {
    cfg.bufs = 1;
  }
  double reserve_budget_b =
      static_cast<double>(e.prefill_reserve_bytes) + static_cast<double>(16ULL << 20);
  bool has_live_budget = (e.prefill_reserve_bytes > 0);
  if (!e.tp_dense_active && e.n_ram == 0 && source == nullptr && e.cfg.track_opts.count("s7")) {
    VX_CK(cudaSetDevice(e.cfg.device));
    size_t free_b = 0, total_b = 0;
    if (Prefiller::Impl::pf_mem_get_info(e, &free_b, &total_b) == cudaSuccess) {
      const double free_budget =
          free_b > (300ULL << 20) ? static_cast<double>(free_b - (256ULL << 20))
                                  : (free_b > (160ULL << 20) ? static_cast<double>(free_b - (128ULL << 20))
                                                             : static_cast<double>(64ULL << 20));
      if (free_budget > reserve_budget_b) reserve_budget_b = free_budget;
      has_live_budget = true;
    }
  }
  if (!e.tp_dense_active && e.cfg.ep_world <= 1 && has_live_budget) {
    VX_CK(cudaSetDevice(e.cfg.device));
    size_t cur_free = 0, cur_total = 0;
    if (Prefiller::Impl::pf_mem_get_info(e, &cur_free, &cur_total) == cudaSuccess &&
        cur_free > (160ULL << 20)) {
      const double live_cap = static_cast<double>(cur_free - (144ULL << 20));
      if (live_cap < reserve_budget_b) reserve_budget_b = live_cap;
    }
  }
  if (!explicit_chunk && allow_lossy_pf) {
    const char* env_auto_chunk = std::getenv("VX_AUTO_PF_CHUNK");
    const bool auto_chunk_on = !(env_auto_chunk && env_auto_chunk[0] == '0');
    if (auto_chunk_on && has_live_budget) {
      const int max_c = std::max(kPfMinChunk, std::min(e.cfg.max_context, e.cfg.track_opts.count("s7") ? 8192 : 32768));
      int stream_layers = 0;
      double non_vram_bytes = 0.0;
      if (e.n_ram > 0 || source != nullptr) {
        const size_t NL = e.L.size(), E = static_cast<size_t>(e.D.n_expert);
        if (e.d_vram_ptr != nullptr && NL > 0 && E > 0) {
          VX_CK(cudaSetDevice(e.cfg.device));
          std::vector<uint64_t> vp(NL * E, 0);
          VX_CK(cudaMemcpy(vp.data(), e.d_vram_ptr, vp.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
          for (size_t l = 0; l < NL; ++l) {
            uint64_t miss_e = 0;
            for (size_t ex = 0; ex < E; ++ex) {
              if (vp[l * E + ex] == 0) ++miss_e;
            }
            if (miss_e > 0) {
              ++stream_layers;
              non_vram_bytes += static_cast<double>(miss_e) * static_cast<double>(e.L[l].blob);
            }
          }
        } else {
          double tot_exp_b = 0.0;
          for (const auto& w : e.L) tot_exp_b += static_cast<double>(w.blob) * e.D.n_expert;
          non_vram_bytes = std::max(0.0, tot_exp_b - static_cast<double>(e.expert_vram_bytes));
          if (non_vram_bytes > 0.0) stream_layers = static_cast<int>(e.L.size());
        }
      }
      const double eff_link_gbs = std::max(1.0, e.link_gbs > 0.0 ? e.link_gbs : 8.0);
      const double link_s_per_pass = non_vram_bytes / (eff_link_gbs * 1e9);
      if (!e.tp_dense_active && e.cfg.ep_world <= 1 && e.cfg.max_context >= 524288 && reserve_budget_b < 2.4e9) {
        cfg.sel_rows = std::min(cfg.sel_rows, 64);
      }
      const bool d2_tap = e.last_stage && ::vx::spec::dflash2::enabled() && !::vx::spec::dflash2::tap_dump_enabled();
      auto ws_fn_idx = [&](int c, int s, bool idx_tc_on) {
        PfConfig tc = cfg;
        tc.chunk = c;
        tc.sub = s;
        tc.idx_tc = idx_tc_on;
        return pf_host::pf_workspace_bytes(e.mb, tc, e.cfg.max_context, e.cfg.max_requests, stage_layer_max,
                                           e.cfg.card.cc_major, e.cfg.card.cc_minor,
                                           e.cfg.shared_device || pf_tpep_device_shared(e.cfg.device),
                                           pf_host::kPfCompiledCudaArchs, d2_tap);
      };
      auto ws_fn = [&](int c, int s) { return ws_fn_idx(c, s, cfg.idx_tc); };
      int wddm_sub_cap = 0;
#if defined(_WIN32)
      if (!e.cfg.sim_vram_applied) {
        if (const char* env_wsub = std::getenv("VX_WDDM_S4_SUB"); env_wsub && std::atoi(env_wsub) > 0) {
          VX_CK(cudaSetDevice(e.cfg.device));
          int tcc = 0;
          size_t fb = 0, tb = 0;
          if (cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, e.cfg.device) == cudaSuccess && !tcc &&
              Prefiller::Impl::pf_mem_get_info(e, &fb, &tb) == cudaSuccess && tb > 0 && tb <= 9'000'000'000ULL) {
            wddm_sub_cap = std::clamp(std::atoi(env_wsub), 256, 4096);
          }
        }
      }
#endif
      const int min_s = std::min(wddm_sub_cap > 0 ? std::min(512, wddm_sub_cap) : 512, max_c);
      bool picked_ok = false;
      PfSize picked{};
      if (ws_fn(min_s, min_s) <= reserve_budget_b) {
        picked = pick_chunk_sub(reserve_budget_b, link_s_per_pass, stream_layers, 85.0, max_c, ws_fn);
        picked_ok = true;
      }
      if (!e.tp_dense_active && e.cfg.ep_world <= 1 && cfg.idx_tc && e.cfg.max_context >= 524288 &&
          reserve_budget_b < 2.4e9 && (!picked_ok || picked.chunk < 2048)) {
        auto ws_fn_noidx = [&](int c, int s) { return ws_fn_idx(c, s, false); };
        if (ws_fn_noidx(min_s, min_s) <= reserve_budget_b) {
          const PfSize picked_noidx =
              pick_chunk_sub(reserve_budget_b, link_s_per_pass, stream_layers, 85.0, max_c, ws_fn_noidx);
          if (picked_noidx.chunk >= 2048 &&
              (!picked_ok || picked_noidx.chunk > picked.chunk || picked_noidx.us_per_row < picked.us_per_row)) {
            cfg.idx_tc = false;
            picked = picked_noidx;
            picked_ok = true;
          }
        }
      }
      if (picked_ok) {
        cfg.chunk = picked.chunk;
        cfg.sub = picked.sub;
        if (wddm_sub_cap > 0 && cfg.sub > wddm_sub_cap) {
          cfg.sub = wddm_sub_cap;
          const int step = std::max(512, cfg.sub);
          for (int try_c = cfg.chunk + step; try_c <= max_c; try_c += step) {
            if (ws_fn(try_c, cfg.sub) <= reserve_budget_b) cfg.chunk = try_c;
            else break;
          }
        }
        if (stream_layers == 0 && e.cfg.track_opts.count("s7")) {
          const int step = std::max(512, cfg.sub);
          for (int try_c = cfg.chunk + step; try_c <= max_c; try_c += step) {
            if (ws_fn(try_c, cfg.sub) <= reserve_budget_b) cfg.chunk = try_c;
            else break;
          }
          // If static s7 stage is still stuck below chunk 4096 at sub=1024 (e.g. tight 16GB terminal stage),
          // check sub=512 which frees ~200 MB of per-subrow scratch so sibling streaming stages avoid 33-pass PCIe thrash.
          if (cfg.chunk < 4096 && cfg.sub > 512) {
            int best_c = cfg.chunk;
            for (int try_c = 1024; try_c <= max_c; try_c += 512) {
              if (ws_fn(try_c, 512) <= reserve_budget_b) best_c = try_c;
              else break;
            }
            if (best_c >= cfg.chunk * 2) {
              cfg.chunk = best_c;
              cfg.sub = 512;
            }
          }
        }
      } else {
        cfg.chunk = min_s;
        cfg.sub = min_s;
      }
    }
  }
  const bool tpep_stage = e.tp_dense_active || e.cfg.ep_world > 1;
  if (tpep_stage) {
    VX_CK(cudaSetDevice(e.cfg.device));
    size_t free_b = 0, total_b = 0;
    (void)Prefiller::Impl::pf_mem_get_info(e, &free_b, &total_b);
    cfg.bufs = 1;
    cfg.logit_rows = 8;
    const char* env_tp_chunk = std::getenv("VX_PF_TPEP_CHUNK");
    const char* env_tp_sub = std::getenv("VX_PF_TPEP_SUB");
    if (env_tp_chunk && std::atoi(env_tp_chunk) > 0) {
      cfg.chunk = std::atoi(env_tp_chunk);
    } else if (!explicit_chunk) {
      // Smooth chunk stepping with ~64 MiB cuBLAS headroom so tight ranks (e.g. rank 3 at 32K ctx) never cliff-drop or starve cuBLAS
      if (!cfg.hilo) {
        if (free_b >= (14ULL << 30)) cfg.chunk = std::min(e.cfg.max_context, 16384);
        else if (free_b >= (7ULL << 30)) cfg.chunk = std::min(e.cfg.max_context, 8192);
        else if (free_b >= (3ULL << 30)) cfg.chunk = std::min(e.cfg.max_context, 4096);
        else if (free_b >= (960ULL << 20)) cfg.chunk = 3072;
        else if (free_b >= (820ULL << 20)) cfg.chunk = 2560;
        else if (free_b >= (680ULL << 20)) cfg.chunk = 2064;
        else if (free_b >= (590ULL << 20)) cfg.chunk = 1792;
        else if (free_b >= (510ULL << 20)) cfg.chunk = 1536;
        else if (free_b >= (430ULL << 20)) cfg.chunk = 1280;
        else if (free_b >= (360ULL << 20)) cfg.chunk = 1024;
        else if (free_b >= (280ULL << 20)) cfg.chunk = 768;
        else if (free_b >= (210ULL << 20)) cfg.chunk = 512;
        else if (free_b >= (140ULL << 20)) cfg.chunk = 256;
        else cfg.chunk = 128;
      } else {
        if (free_b >= (860ULL << 20)) cfg.chunk = 2064;
        else if (free_b >= (750ULL << 20)) cfg.chunk = 1792;
        else if (free_b >= (650ULL << 20)) cfg.chunk = 1536;
        else if (free_b >= (550ULL << 20)) cfg.chunk = 1280;
        else if (free_b >= (440ULL << 20)) cfg.chunk = 1024;
        else if (free_b >= (340ULL << 20)) cfg.chunk = 768;
        else if (free_b >= (250ULL << 20)) cfg.chunk = 512;
        else if (free_b >= (150ULL << 20)) cfg.chunk = 256;
        else cfg.chunk = 128;
      }
    }
    if (env_tp_sub && std::atoi(env_tp_sub) > 0) cfg.sub = std::min(cfg.chunk, std::atoi(env_tp_sub));
    else cfg.sub = std::min(cfg.chunk, 4096);
    // Hybrid suffix TP+EP group (layer_begin > 0): decouple chunk from sub when free VRAM is tight so prefix
    // offloading stages are not dragged down to chunk=1024 (33-pass H2D thrash). Large scratch buffers scale with
    // `sub`, whereas only residual/pass-input buffers scale with `chunk`.
    if (e.cfg.layer_begin > 0 && !explicit_chunk && !(env_tp_chunk && std::atoi(env_tp_chunk) > 0) &&
        !(env_tp_sub && std::atoi(env_tp_sub) > 0) && cfg.chunk < std::min(e.cfg.max_context, 8192) &&
        free_b > (200ULL << 20)) {
      const size_t avail_b = free_b - (144ULL << 20);
      const auto& D = e.D;
      const int tw = std::max(1, e.cfg.ep_world);
      const bool ep_loc = (e.tp_dense_active || e.cfg.ep_world > 1) && e.tp_ep_hi > e.tp_ep_lo && (e.L.empty() || !e.L[0].exp_tp);
      const size_t n_ep = static_cast<size_t>(ep_loc ? (e.tp_ep_hi - e.tp_ep_lo) : D.n_expert);
      const int low = e.L.empty() ? 0 : e.L[0].hc_attn.down.nrows;
      const int fs = e.L.empty() ? D.ff : e.L[0].gate_sh.nrows;
      const size_t qq = static_cast<size_t>(D.q_heads) * static_cast<size_t>(D.hd);
      const size_t kmax_full = std::max({qq, static_cast<size_t>(D.v_heads) * static_cast<size_t>(D.vd), static_cast<size_t>(D.H)});
      const size_t kmax = std::max<size_t>(static_cast<size_t>(D.HCH), kmax_full);
      const size_t embd_st = static_cast<size_t>((e.embd_row_bytes + 31) / 16 * 16);
      const size_t ple_st = (e.d_ple_tab != nullptr)
                                ? static_cast<size_t>((static_cast<size_t>(e.ple_rows) * sizeof(int64_t) + 15) / 16 * 16)
                                : static_cast<size_t>((e.ple_rows * e.ple_row_bytes + 31) / 16 * 16);
      const size_t hilo_mul = cfg.hilo ? 2u : 1u;
      const bool has_hsnap = Prefiller::Impl::hch_async_env() && e.last_stage;
      const bool has_d2_tap = e.last_stage && ::vx::spec::dflash2::enabled() && !::vx::spec::dflash2::tap_dump_enabled();
      const bool has_head_here = e.last_stage || (e.tp_dense_active && e.le == e.n_model_layers && e.head.nrows > 0);
      const size_t logits_cols = !has_head_here ? 1u : ((e.tp_dense_active && !e.last_stage) ? static_cast<size_t>(e.head.nrows) : static_cast<size_t>(D.vocab));
      const size_t fixed_ws =
          static_cast<size_t>(cfg.logit_rows) * (static_cast<size_t>(D.HCH) + logits_cols) * 4u +
          (e.P.n_gdn > 0 ? e.reqs.size() * static_cast<size_t>(D.v_heads) * static_cast<size_t>(D.kd) * static_cast<size_t>(D.vd) * 4u : 0u) +
          (free_b >= (300ULL << 20) && D.max_blocks > D.ix_top_blocks
               ? (e.reqs.size() * static_cast<size_t>(e.n_qsa) * static_cast<size_t>(D.max_blocks) * 260u + (32ULL << 20))
               : (16ULL << 20)) +
          (32ULL << 20);
      auto est_tpep_ws = [&](int try_c, int try_s) -> size_t {
        const size_t c = static_cast<size_t>(try_c);
        const size_t s = static_cast<size_t>(try_s);
        const size_t cells = s * static_cast<size_t>(D.n_used);
        const size_t cpos = cells + 8u * n_ep;
        const size_t chunk_b = c * static_cast<size_t>(D.HCH) * 4u * (has_hsnap ? 2u : 1u) +
                               (has_d2_tap ? c * static_cast<size_t>(::vx::spec::dflash2::kNumTapLayers) * static_cast<size_t>(D.H) * 2u : 0u) +
                               c * (embd_st + ple_st + 64u) + 262144u;
        const size_t gdn_b = 4u * s * (2u * static_cast<size_t>(D.conv_dim) + 3u * static_cast<size_t>(D.v_heads) * static_cast<size_t>(D.vd) + 2u * static_cast<size_t>(D.v_heads));
        const size_t qsa_b = 4u * s * (3u * qq + 2u * static_cast<size_t>(D.kv_heads) * static_cast<size_t>(D.hd) + 2u * static_cast<size_t>(D.ix_heads) * static_cast<size_t>(D.ix_dim) + static_cast<size_t>(D.ix_dim));
        const size_t moe_b = 4u * (2u * cpos * static_cast<size_t>(D.ff) + s * (3u * static_cast<size_t>(fs) + static_cast<size_t>(D.H) + static_cast<size_t>(D.HC)));
        const size_t hc_b = 4u * s * (2u * static_cast<size_t>(D.HCH) + static_cast<size_t>(D.HC));
        const size_t pa_b = (s + 8u) * kmax * 2u * hilo_mul + s * (kmax / 32u + 1u) * 4u;
        const size_t pb_b = (cpos + 8u) * static_cast<size_t>(D.ff) * 2u * hilo_mul + cpos * (static_cast<size_t>(D.ff) / 32u + 1u) * 4u;
        const size_t pg_b = (cpos + 8u) * static_cast<size_t>(D.H) * 2u * hilo_mul + cpos * (static_cast<size_t>(D.H) / 32u + 1u) * 4u;
        const size_t misc_s = 4u * s * (static_cast<size_t>(low) + static_cast<size_t>(D.HC) + 3u * static_cast<size_t>(D.H) + static_cast<size_t>(D.n_expert) + 2u * static_cast<size_t>(D.H / tw) + 4u) +
                              8u * s * static_cast<size_t>(D.H) + 8u * cells + 4u * cpos;
        return fixed_ws + chunk_b + pa_b + pb_b + pg_b + std::max({gdn_b, qsa_b, moe_b, hc_b}) + misc_s;
      };
      const int max_hyb_c = std::min(e.cfg.max_context, 8192);
      static constexpr int kHybChunks[] = {8192, 6144, 4096, 3072, 2064};
      static constexpr int kHybSubs[] = {1024, 512};
      int best_c = cfg.chunk, best_s = cfg.sub;
      for (int cand_c : kHybChunks) {
        const int try_c = std::min(cand_c, max_hyb_c);
        if (try_c <= best_c) break;
        for (int try_s : kHybSubs) {
          if (try_s > try_c) continue;
          if (est_tpep_ws(try_c, try_s) <= avail_b) {
            best_c = try_c;
            best_s = try_s;
            break;
          }
        }
        if (best_c == try_c) break;
      }
      if (best_c > cfg.chunk) {
        cfg.chunk = best_c;
        cfg.sub = best_s;
      }
    }
    const char* env_sel = std::getenv("VX_PF_TPEP_SEL_ROWS");
    const int ideal_sel = (env_sel && std::atoi(env_sel) > 0)
                              ? std::atoi(env_sel)
                              : ((e.cfg.card.cc_major == 7 && e.cfg.card.cc_minor == 0) ? 240 : 256);
    cfg.sel_rows = std::min(free_b >= (340ULL << 20) ? ideal_sel : 128, cfg.sub);
    if (e.D.max_blocks <= e.D.ix_top_blocks || free_b < (300ULL << 20)) cfg.idx_tc = false;
  }
  const int min_c = (tpep_stage || e.prefill_reserve_bytes == 0) ? 128 : kPfMinChunk;
  if (!tpep_stage) {
    VX_CK(cudaSetDevice(e.cfg.device));
    size_t cur_free = 0, cur_total = 0;
    if (Prefiller::Impl::pf_mem_get_info(e, &cur_free, &cur_total) == cudaSuccess &&
        cur_free > (160ULL << 20)) {
      const double live_cap = static_cast<double>(cur_free - (144ULL << 20));
      if (live_cap < reserve_budget_b) reserve_budget_b = live_cap;
    }
    const bool d2_tap = e.last_stage && ::vx::spec::dflash2::enabled() && !::vx::spec::dflash2::tap_dump_enabled();
    while (has_live_budget &&
           pf_host::pf_workspace_bytes(e.mb, cfg, e.cfg.max_context, e.cfg.max_requests, stage_layer_max,
                                       e.cfg.card.cc_major, e.cfg.card.cc_minor,
                                       e.cfg.shared_device || pf_tpep_device_shared(e.cfg.device),
                                       pf_host::kPfCompiledCudaArchs, d2_tap) > reserve_budget_b) {
      if (!pf_smaller_workspace(cfg, e.cfg.max_context, min_c)) break;
      cfg.sub = std::min(cfg.sub, cfg.chunk);
    }
  }
  std::unique_ptr<Prefiller::Impl> created;
  for (;;) {
    try {
      created = std::make_unique<Prefiller::Impl>(e, cfg, owner, source);
      break;
    } catch (const PfWorkspaceOom&) {
      PfConfig next = cfg;
      if (!pf_smaller_workspace(next, e.cfg.max_context, min_c)) {
        std::fprintf(stderr, "prefill workspace fallback: nothing fits (chunk %d, %d stream buffer(s)); this request fails, the engine stays up\n",
                     std::min(cfg.chunk, e.cfg.max_context), cfg.bufs);
        throw;
      }
      if (e.tp_dense_active || e.prefill_reserve_bytes == 0) {
        next.sub = std::min(next.sub, next.chunk);
        next.sel_rows = std::min(next.sel_rows, next.sub);
        if (next.chunk <= 256) next.idx_tc = false;
      }
      std::fprintf(stderr, "prefill workspace fallback: out of memory at chunk %d with %d stream buffer(s); retrying at chunk %d with %d\n",
                   std::min(cfg.chunk, e.cfg.max_context), cfg.bufs, std::min(next.chunk, e.cfg.max_context), next.bufs);
      cfg = next;
    }
  }
  created->times_level = times_level;
  std::lock_guard lock(pf_executor_mutex());
  auto& s = pf_executor_slots().at(e.engine_id);
  s.own = std::move(created); s.use = s.own.get();
  return *s.use;
}
inline void pf_begin_close(Engine::Impl& e) {
  std::lock_guard lock(pf_executor_mutex());
  auto it = pf_executor_slots().find(e.engine_id);
  if (it != pf_executor_slots().end() && it->second.use) it->second.use->begin_close();
}
inline exec::DrainState pf_drain(Engine::Impl& e) {
  std::lock_guard lock(pf_executor_mutex());
  auto it = pf_executor_slots().find(e.engine_id);
  if (it == pf_executor_slots().end()) return exec::DrainState::Complete;  // no S4 allocation was made
  if (it->second.engine != &e) return exec::DrainState::Stale;
  return it->second.use ? it->second.use->drain() : exec::DrainState::Complete;
}
inline void pf_unload(Engine::Impl& e) {
  Prefiller::Impl* use = nullptr;
  {
    std::lock_guard lock(pf_executor_mutex());
    auto it = pf_executor_slots().find(e.engine_id);
    if (it == pf_executor_slots().end()) return;
    if (it->second.engine != &e) fail("prefill: unload stale engine identity");
    use = it->second.use;
  }
  if (use) use->release_resources();  // all-owner drain already completed; do not hold the map mutex across cleanup
  PfExecutorSlot removed;
  {
    std::lock_guard lock(pf_executor_mutex());
    auto it = pf_executor_slots().find(e.engine_id);
    removed = std::move(it->second); pf_executor_slots().erase(it);
  }
  if (removed.external) removed.external->reset();  // wrapper may outlive Engine; it becomes visibly closed
}

Prefiller::Prefiller(Engine& eng, const PfConfig& c) {
  auto& e = eng.impl();
  auto* owner = pf_offload_owner(e);
  tier::ExpertTier* source = nullptr;
  std::unique_ptr<Impl> prior_own;
  {
    std::lock_guard lock(pf_executor_mutex());
    auto& s = pf_executor_slots().at(e.engine_id);
    if (s.use) {
      if (s.external != nullptr || s.own.get() != s.use)
        fail("prefill: this engine already has a prefill executor");
      prior_own = std::move(s.own);
      s.use = nullptr;
    }
    source = s.tier;
  }
  if (prior_own) {
    try {
      prior_own->close_owned();
    } catch (...) {
      prior_own->close_failed = true;
      {
        std::lock_guard lock(pf_executor_mutex());
        auto it = pf_executor_slots().find(e.engine_id);
        if (it != pf_executor_slots().end() && it->second.engine == &e && it->second.use == nullptr) {
          it->second.use = prior_own.get();
        }
      }
      (void)prior_own.release();
      throw;
    }
    prior_own.reset();
    if (owner) e.expert_vram_bytes = owner->vram_bytes();
  }
  impl_ = std::make_unique<Impl>(e, c, owner, source);
  std::lock_guard lock(pf_executor_mutex());
  auto& s = pf_executor_slots().at(e.engine_id);
  s.use = impl_.get(); s.external = &impl_;
}
Prefiller::Impl& Prefiller::checked_impl() const {
  if (!impl_) fail("prefill: executor was closed with its engine");
  impl_->require_open();
  return *impl_;
}
void Prefiller::close() {
  if (!impl_) return;
  const uint64_t id = impl_->owner_engine_id;
  impl_->close_owned();
  {
    std::lock_guard lock(pf_executor_mutex());
    auto it = pf_executor_slots().find(id);
    if (it != pf_executor_slots().end() && it->second.use == impl_.get()) {
      it->second.use = nullptr; it->second.external = nullptr;
    }
  }
  impl_.reset();
}
Prefiller::~Prefiller() {
  auto retain_failed = [&]() noexcept {
    if (!impl_) return;
    const uint64_t id = impl_->owner_engine_id;
    impl_->close_failed = true;
    try {
      std::lock_guard lock(pf_executor_mutex());
      auto it = pf_executor_slots().find(id);
      if (it != pf_executor_slots().end() && it->second.external == &impl_) {
        it->second.external = nullptr;
      }
    } catch (...) {}
    (void)impl_.release();
  };
  try { close(); }
  catch (const std::exception& e) {
    std::fprintf(stderr, "prefill: close failed during destruction (%s); retaining executor\n", e.what());
    retain_failed();
  } catch (...) {
    std::fprintf(stderr, "prefill: close failed during destruction (unknown error); retaining executor\n");
    retain_failed();
  }
}
PfTimes Prefiller::run(std::vector<PfRequest>& reqs, int chunk, int sub) { return checked_impl().run(reqs, chunk, sub); }
PfTimes Prefiller::run_mixed(std::vector<PfRequest>& reqs, std::vector<PfDecodeRow>& dec, int chunk, int sub) {
  return checked_impl().run(reqs, chunk, sub, &dec);
}
void Prefiller::begin(std::vector<PfRequest>& reqs, int chunk, int sub) { checked_impl().run_begin(reqs, chunk, sub, nullptr); }
bool Prefiller::advance(int layers, bool wait) { return checked_impl().run_advance(layers, wait); }
int Prefiller::layers_left() const { return checked_impl().run_layers_left(); }
PfTimes Prefiller::finish() { return checked_impl().run_finish(); }
void Prefiller::cancel() { checked_impl().run_cancel(); }
int Prefiller::kernel_check(int rows_per_matrix, bool timing) { return checked_impl().kernel_check(rows_per_matrix, timing); }
int Prefiller::debug_layers(const std::vector<int32_t>& toks) { return checked_impl().debug_layers(toks); }
std::string Prefiller::report() const { return checked_impl().report(); }
std::vector<WarmHint> Prefiller::warm_hints() const { return checked_impl().warm(); }
const std::vector<uint64_t>& Prefiller::route_counts() const { return checked_impl().route_host; }
unsigned Prefiller::flags() const { return checked_impl().flags(); }
uint64_t Prefiller::gch_fallbacks() const { return checked_impl().total_gch_fallbacks_; }

int pick_layers_per_yield(const MixPolicy& p, double layer_us, double decode_window_us) {
  if (p.layers_per_yield > 0) return p.layers_per_yield;
  if (layer_us <= 0.0 || !std::isfinite(layer_us)) return 1;
  const double raw = std::floor((p.decode_gap_budget_us - decode_window_us) / layer_us);
  if (std::isnan(raw) || raw <= 1.0) return 1;
  if (!std::isfinite(raw) || raw >= static_cast<double>(std::numeric_limits<int>::max()))
    return std::numeric_limits<int>::max();
  return static_cast<int>(raw);
}
int max_rows_for_budget(const MixPolicy& p, double us_per_row_layer, double decode_window_us) {
  if (us_per_row_layer <= 0.0 || !std::isfinite(us_per_row_layer)) return std::numeric_limits<int>::max();
  const double raw = std::floor((p.decode_gap_budget_us - decode_window_us) / us_per_row_layer);
  if (std::isnan(raw) || raw <= 1.0) return 1;
  if (!std::isfinite(raw) || raw >= static_cast<double>(std::numeric_limits<int>::max()))
    return std::numeric_limits<int>::max();
  return static_cast<int>(raw);
}
PfSize pick_chunk_sub(double budget_bytes, double link_s_per_pass, int stream_layers, double t_row_us_4096, int max_rows,
                      const std::function<double(int, int)>& ws_bytes) {
  PfSize best;
  std::string note;
  const std::pair<int, double> subs[] = {{4096, 1.0}, {2048, 1.08}, {1024, 1.22}, {512, 1.38}};
  for (const auto& [s0, f] : subs) {
    const int s = std::min(s0, max_rows);
    if (ws_bytes(s, s) > budget_bytes) continue;
    int lo = 1;
    // Only amortize chunk > sub when expert streaming is actually active; on All-VRAM GPUs (link_s_per_pass == 0,
    // stream_layers == 0), keeping chunk == sub (R.nsub == 1) saves hyper VRAM and keeps fuse_moe_next_norm ON at 16K+!
    if (link_s_per_pass > 0.0 || stream_layers > 0) {
      int hi = std::max(1, (max_rows + s - 1) / s);  // chunk = min(s x k, max_rows), the largest k that fits
      while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (ws_bytes(std::min(s * mid, max_rows), s) <= budget_bytes) lo = mid;
        else hi = mid - 1;
      }
    }
    const int c = std::min(s * lo, max_rows);
    const double first = stream_layers > 0 ? link_s_per_pass / stream_layers : 0.0;  // a pass waits for its first layer
    const double cost = std::max(link_s_per_pass * 1e6 / c, t_row_us_4096 * f) + first * 1e6 / c;
    note += std::format(" {}/{}:{:.0f}", s, c, cost);
    if (!best.chunk || cost < best.us_per_row - 1e-9 || (std::fabs(cost - best.us_per_row) < 1e-9 && c > best.chunk)) best = {c, s, cost, {}};
  }
  best.note = note;
  if (!best.chunk) fail("prefill: no chunk / sub-chunk fits a workspace of {:.2f} GB", budget_bytes / 1e9);
  return best;
}
PfStream pf_stream(Engine& eng) {
  Engine::Impl& I = eng.impl();
  int prev_dev = -1;
  (void)cudaGetDevice(&prev_dev);
  struct DevRestore {
    int dev;
    ~DevRestore() { if (dev >= 0) (void)cudaSetDevice(dev); }
  } restore{prev_dev};
  VX_CK(cudaSetDevice(I.cfg.device));
  const size_t NL = I.L.size(), E = static_cast<size_t>(I.D.n_expert);
  tier::ExpertTier* source = nullptr;
  {
    std::lock_guard lock(pf_executor_mutex());
    const auto it = pf_executor_slots().find(I.engine_id);
    if (it != pf_executor_slots().end() && it->second.engine == &I) source = it->second.tier;
  }
  if (source && (static_cast<size_t>(source->n_layers()) != NL || static_cast<size_t>(source->n_expert()) != E))
    fail("prefill: tier shape differs from this engine's local layers/experts");
  std::vector<uint64_t> vp(NL * E), hp(NL * E);
  VX_CK(cudaMemcpy(vp.data(), I.d_vram_ptr, vp.size() * 8, cudaMemcpyDeviceToHost));
  if (!source) VX_CK(cudaMemcpy(hp.data(), I.d_host_ptr, hp.size() * 8, cudaMemcpyDeviceToHost));
  PfStream r;
  double bytes = 0;
  for (size_t l = 0; l < NL; ++l) {
    if (source && source->blob(static_cast<int>(l)) != static_cast<uint64_t>(I.L[l].blob)) fail("prefill: tier blob differs from layer {}", l);
    const size_t e_lo = ((I.tp_dense_active || I.cfg.ep_world > 1) && !I.L[l].exp_tp && I.tp_ep_hi > I.tp_ep_lo) ? static_cast<size_t>(I.tp_ep_lo) : 0;
    const size_t e_hi = ((I.tp_dense_active || I.cfg.ep_world > 1) && !I.L[l].exp_tp && I.tp_ep_hi > I.tp_ep_lo) ? static_cast<size_t>(I.tp_ep_hi) : E;
    const size_t n_e = e_hi - e_lo;
    const size_t first = l * E + e_lo;
    const auto held = std::span<const uint64_t>(vp.data() + first, n_e);
    const auto plan = source
                          ? pf_host::tier_stream_layer(held, I.L[l].blob, false)
                          : (!I.ram_pool && I.ram_expert_host.size() == vp.size())
                                ? pf_host::chunked_stream_layer(
                                      held, std::span<const uint8_t* const>(I.ram_expert_host.data() + first, n_e),
                                      I.L[l].blob, false)
                                : pf_host::stream_layer(held, std::span<const uint64_t>(hp.data() + first, n_e),
                                                        reinterpret_cast<uint64_t>(I.ram_pool_dev), I.L[l].blob, false);
    const double lb = static_cast<double>(plan.bytes);
    bytes += lb;
    r.layer_max_bytes = std::max(r.layer_max_bytes, lb);
    r.layers += lb > 0;
  }
  r.link_s = bytes / ((I.link_gbs > 0 ? I.link_gbs : 6.4) * 1e9);
  size_t fr = 0, tot = 0;
  VX_CK(Prefiller::Impl::pf_mem_get_info(I, &fr, &tot));
  r.free_bytes = static_cast<double>(fr);
  return r;
}

std::string pf_executor_report(Engine& eng) {
  Engine::Impl& I = eng.impl();
  std::lock_guard lock(pf_executor_mutex());
  const auto it = pf_executor_slots().find(I.engine_id);
  return it != pf_executor_slots().end() && it->second.use ? it->second.use->report() : std::string();
}
PfVramHold pf_test_hold_vram(Engine& eng, double leave_free_gb) {
  PfVramHold h;
  h.device = eng.impl().cfg.device;
  VX_CK(cudaSetDevice(h.device));
  size_t fr = 0, tot = 0;
  VX_CK(cudaMemGetInfo(&fr, &tot));
  const double keep = leave_free_gb * 1e9;
  if (static_cast<double>(fr) <= keep) return h;
  h.bytes = static_cast<uint64_t>(static_cast<double>(fr) - keep) & ~uint64_t{0xFFFFF};  // whole MiB
  if (h.bytes) VX_CK(cudaMalloc(&h.ptr, h.bytes));
  return h;
}
void pf_test_release_vram(PfVramHold& h) {
  if (!h.ptr) return;
  VX_CK(cudaSetDevice(h.device));
  VX_CK(cudaFree(h.ptr));
  h = PfVramHold{};
}

}  // namespace vx::gpu
