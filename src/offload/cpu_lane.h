#pragma once
// 4b CPU worker lane (S3): resident workers pinned to cores that compute expert chunks the GPU publishes in the shared
// region (offload/shared.h) and hand results back through single-writer completion words.
//  - P pool (CpuP): performance cores; serves grade-0 chunks. E pool (CpuE, hybrid CPUs): background work (predicted
//    pre-decode); it takes grade-0 chunks only when enabled by the planner/scheduler (by default on desktops, P cores
//    minus 1-2 host/IRQ cores are selected).
//  - A chunk is 64 neurons of one expert (gate/up rows + down columns) for the item's exact rows (WorkRow list), fp32
//    activations (cpu_kernels.h). Workers check take before each chunk (G3); a claimed chunk is always finished
//    (computed or skipped), so every published slot drains.
//  - Idle workers spin on the progress word, back off with pause, then park (sleep flag / no windows).
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "offload/cpu_kernels.h"
#include "offload/defer_queue.h"
#include "offload/shared.h"
#include "platform/platform.h"
#include "quant/fitq.h"

namespace vx::offload {
class LayerDrainOwner;

// Host-side description of one MoE layer's routed experts (from the GGUF binding).
struct LayerFmt {
  uint32_t t_gu = 0, t_down = 0;
  int64_t slab_gu = 0, slab_down = 0;  // bytes of one expert's gate (= up) slab and down slab
  int64_t gu_row = 0, down_row = 0;    // row bytes (gate/up rows of d_model values, down rows of ff values)
  int64_t blob = 0;                    // 2 * slab_gu + slab_down: [gate | up | down] as the RAM pool stores it
  // chunk geometry of the layer (ChunkGeom, s3:nc): nc chunks, neuron boundaries cb[0..nc]; nc 0 = 64-neuron chunks
  int nc = 0;
  uint16_t cb[kMaxChunks + 1] = {};
};

// Where an expert's weights are in host RAM (nullptr = not in RAM: a VRAM-only static item, never a CPU item).
struct HostExpert {
  const uint8_t* blob = nullptr;       // [gate | up | down]
  const uint8_t* r4_codes = nullptr;   // [gate codes | up codes] (R4), nullptr = raw only
  const uint8_t* r4_hdr = nullptr;     // [gate hdr | up hdr]
  // CPU copy of down, chunk-contiguous (s3:dn_cc=1): chunk c = its column slice of every down row, rows back to back
  // (d_model x slice bytes, slice = the chunk's whole blocks of one row), chunk c at down_cc + c * d_model * slice.
  // The same bytes as the row-major slab, so the kernels' arithmetic is unchanged; a chunk then reads one contiguous
  // run instead of a 36 B slice per 360 B row (avoiding cache lines shared across neighbouring chunks). nullptr = read the slab.
  const uint8_t* down_cc = nullptr;
  // v0.5.0 M6-A HOBBIT: optional compact Q4_0 (4.5 bpw) shadow blob for high-bit experts (>5 bpw) on tail misses.
  const uint8_t* hobbit_q4_blob = nullptr;
};

inline bool e2_q8_b32_on() {
  const char* v = std::getenv("VX_CPU_Q8_B32");
  return v && *v && std::atoi(v) != 0;
}
inline bool e2_q8_gu(uint32_t t, bool allow_nl3 = false, bool allow_b32 = false) {
  if (t == 16u || t == 17u || t == 18u || t == 21u || t == 22u || t == 23u) return true;
  if ((t == 8u || t == 20u) && allow_b32) return true;
  return allow_nl3 && (t == 51u || t == 52u || t == 53u || t == 56u || t == 57u);
}
inline bool e2_q8_dn(uint32_t t) { return t == 20u || t == 8u || t == 42u; }
inline bool fitq_cpu_i8_env_on() {
  const char* s = std::getenv("VX_FITQ_CPU_I8");
  return s && *s && std::atoi(s) != 0;
}
inline bool fitq_q8_layer(uint32_t base_gu, uint32_t t_down, int d_model, bool fitq_env_on = fitq_cpu_i8_env_on()) {
  if (!fitq_env_on) return false;
  const bool gu_ok = quant::fitq::is_fitq(static_cast<int>(base_gu)) && d_model > 0 && (d_model % 128) == 0;
  const bool dn_ok = quant::fitq::is_fitq(static_cast<int>(t_down));
  return gu_ok || dn_ok;
}
struct CpuActQ8Policy {
  bool e2 = false;
  bool fitq = false;
  bool any() const noexcept { return e2 || fitq; }
};
// Unified CPU activation INT8 policy (E2 + FITQ separated): explicit `cpu_act=f32`, `--disable cpu-act-q8`,
// `--disable s3`, Mode::Exact, and reproducible always force FP32 activations (`e2=false, fitq=false`).
// In mixed FITQ + E2 models, FITQ layers never bypass E2's auto-regime / opt-in gate.
inline CpuActQ8Policy resolve_cpu_act_q8(bool has_explicit_cpu_act, bool explicit_is_q8, bool reg_act_q8,
                                         bool any_e2_q8_layer, bool any_fitq_q8_layer,
                                         double fv, bool act_q8_auto_regime, bool act_q8_opt_in) noexcept {
  CpuActQ8Policy out{};
  if (!reg_act_q8) return out;
  if (has_explicit_cpu_act) {
    out.e2 = explicit_is_q8 && any_e2_q8_layer;
    out.fitq = explicit_is_q8 && any_fitq_q8_layer;
    return out;
  }
  out.e2 = (fv < 0.95) && any_e2_q8_layer && (act_q8_auto_regime || act_q8_opt_in);
  out.fitq = any_fitq_q8_layer;
  return out;
}

struct CpuLaneConfig {
  std::vector<platform::LogicalCpu> p_cpus;   // grade-0 workers (one thread each)
  std::vector<platform::LogicalCpu> e_cpus;   // E-core pool (hybrid CPUs); may be empty
  bool e_take_grade0 = false;
  bool e_tail_guard = true;                   // prevent slow E-cores from claiming the final chunks of an area
  double e_slow_us = 0.0;                     // simulation: synthetic E-core chunk slowdown (us)
  cpu::Accum accum = cpu::Accum::F32;         // default: fastest; verified exact grade, F64 / F32D options
  // act_q8 (lossy, default-mode opt-in s3:cpu_act=q8): int8-activation kernels (src/offload/e2cpu)
  // with int8 activations per block (x per 256 / 32 values, h per 32 / 64), expert output rel rms 1.2-3 %.
  // GCC x86-64 builds only (else the fp32 path).
  // An expert with an R4 copy (StageConfig::r4) takes the R4 int8 kernel for gate/up (e2cpu/vx_r4_avx2.hpp, sign-magnitude
  // form: output bit-identical to the grid kernel on the raw rows).
  bool act_q8 = false;      // E2 int8-activation path (e2cpu gate/up + hybrid down)
  bool act_q8_fitq = false; // FITQ AVX2 int8-activation path (chunk_gate_up_q8 / chunk_down_q8)
  bool act_q8_nl3 = false;  // allow NL3 (51..53) on int8 path only when explicitly opted in via s3:cpu_act=q8 or --opt-in cpu-act-q8
  bool act_q8_b32 = false;  // allow Q8_0 / IQ4_NL gate/up on int8 path when VX_CPU_Q8_B32 is set with --opt-in cpu-act-q8
  bool hobbit_q4 = false;   // v0.5.0 M6-A HOBBIT: use compact Q4_0 shadow blobs when populated (--opt-in hobbit)
  // int8 path, down rows of the slab (a chunk's 18-68 B column slice per row): prefetch this many rows ahead (e2cpu
  // pf_row; timing only, bits unchanged; s3:cpu_pf8=D). The fp32 path has its own (cpu_pf=G,D). 0 = none.
  int q8_pf_down = 0;
  int spin_us = 2000;                         // spin this long without work, then sleep in short naps
  bool spin_window = false;                   // keep spinning while the host marks a window open (GlobalWords::window_open)
  // Between windows, workers nap on a futex of GlobalWords::window_open (50 us timeout, timer slack 1 us) and the host
  // wakes them when opening a window so the first published item does not wait for a nap to expire.
  // Linux (WaitOnAddress on Windows); elsewhere the plain nap. Timing only.
  bool wake = false;
  // Exactly-once fault-injection test knobs: random delay before the take check and after compute, before publishing
  // the done word (simulating a late producer), uniform in [0, delay_max_us]; probability per chunk.
  double delay_max_us = 0;
  double delay_prob = 0;
  double sim_ram_gbs = 0;
  uint64_t seed = 1;
};

// Final per-stage eligibility gate called by MoeStage::Impl::load() after static/offload placement is known.
// Applies E2 build/layer eligibility strictly to `act_q8`, and FITQ layer eligibility strictly to `act_q8_fitq`.
inline void finalize_cpu_act_q8(CpuLaneConfig& cpu_cfg, bool e2_q8_built, bool simd_ok,
                                bool any_e2_offload_layer, bool any_fitq_offload_layer) noexcept {
  if (cpu_cfg.act_q8 && (!e2_q8_built || !simd_ok || !any_e2_offload_layer)) {
    cpu_cfg.act_q8 = false;
  }
  if (cpu_cfg.act_q8_fitq && (!simd_ok || !any_fitq_offload_layer)) {
    cpu_cfg.act_q8_fitq = false;
  }
}

// sched_log (diagnostic): host-clock times (platform::now_ns) of one publication's CPU work.
// Slot pub % kDiagPubs; the window thread zeroes it and sets tag = pub before the window, workers write only while
// tag == pub (relaxed min / max; one item word per item). Timing only.
inline constexpr int kDiagPubs = 256;
struct CpuPubDiag {
  uint64_t tag = 0;
  uint64_t claim_min = 0;            // first unit of the publication entered by a worker (right after its claim)
  uint64_t start_min = 0, end_max = 0;  // chunk compute span
  uint64_t busy_ns = 0;
  uint32_t chunks = 0, skipped = 0;
  uint64_t item_done[kMaxItems] = {};   // item k (header slot order): done word published (last finisher, after its sum)
  uint64_t item_last_end[kMaxItems] = {};  // item k: compute end of its last chunk (before the sum)
  uint16_t item_rows[kMaxItems] = {};
};

struct CpuLaneStats {
  uint64_t chunks = 0, skipped = 0, items_summed = 0;
  uint64_t late_writes = 0;       // writes into a slot whose ticket moved on (must stay 0)
  // computed chunks by path (R4 copies are used only when a computed expert has one)
  uint64_t q8_chunks = 0, r4_chunks = 0, cc_chunks = 0;
  uint64_t numa_local_chunks = 0, numa_steal_chunks = 0;
  // Workers' own APERF / MPERF counts (AMD RDPRU, user mode) since start, summed; ratio x nominal P0 clock =
  // effective clock (for nohz_full cores where /proc/cpuinfo reports only the nominal frequency).
  // 0 = not available (no RDPRU). ratio_min / ratio_max: slowest / fastest worker.
  double aperf = 0, mperf = 0, ratio_min = 0, ratio_max = 0;
  double busy_us = 0;             // summed compute time of all workers
  // Deferred CPU queue (low priority, not in busy_us / chunk_us): chunks computed, chunks skipped (cancelled), cells summed
  uint64_t dq_chunks = 0, dq_skipped = 0, dq_items = 0;
  double dq_busy_us = 0;
  // EWMA compute time of one 64-neuron chunk (T = 1 equivalent: time / rows x 64 / chunk neurons) by gate/up ggml type
  double chunk_us[64] = {};
  uint64_t chunk_n[64] = {};
  // EWMA of the wall-clock time of one 64-neuron chunk across all rows (time x 64 / chunk neurons), unit of T_cpu rounds
  double chunk_rt_us[64] = {};
  // EWMA of the last finisher's sum of one item (all rows), part of the CPU fixed cost L0
  double sum_us = 0;
  uint64_t sum_n = 0;
};

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
class CpuLane {
 public:
  CpuLane(const CpuLaneConfig& cfg, View host, std::vector<LayerFmt> layers, int n_expert, std::vector<HostExpert> experts,
          int d_model, int d_ff);
  ~CpuLane();
  CpuLane(const CpuLane&) = delete;
  CpuLane& operator=(const CpuLane&) = delete;

  void start();
  void stop();
  // Bind before start; owner and mapped metadata outlive the workers and endpoint consumers.
  void set_drain_owner(LayerDrainOwner* owner) { drain_ = owner; }
  int workers() const { return static_cast<int>(threads_.size()); }
  CpuLaneStats stats() const;       // summed over workers since the last reset_stats (relaxed per-field reads while running)
  void reset_stats();               // takes a baseline; never writes the workers' counters (one caller: the window thread)
  cpu::Isa isa() const { return isa_; }
  std::string describe() const;
  // S5 tier: the experts' RAM blobs move between windows (and an SSD demand read adds one mid-window, published
  // before the GPU posts its CPU item): read the blob pointer from this live table (acquire) instead of the copy
  void set_live_blobs(const std::atomic<const uint8_t*>* t) { live_ = t; }
  // sched_log: kDiagPubs publication records (owner: the stage), bound before start
  void set_diag(CpuPubDiag* d) { diag_ = d; }
  // Deferred tail-expert CPU queue (offload/defer_queue.h); chunks are claimed only when no primary area has work (set before start)
  void set_defer_queue(const DqView& q) { dq_ = q; }
  // NPS4 / multi-NUMA node-local work queues: host NUMA node per [layer * n_expert + expert] (-1 = unknown), set before start
  void set_expert_numa_nodes(std::vector<int8_t> nodes);
  bool has_fault() const noexcept { return worker_fault_.load(std::memory_order_acquire); }
  void rethrow_if_faulted();

  // One chunk, synchronously on the calling thread (tests and the scalar reference of a chunk). hbuf: T x max_nn() floats.
  // Returns the path it took: kPathQ8 | kPathR4 | kPathCc bits (0 = fp32 activations, raw gate/up, down from the slab).
  static constexpr int kPathQ8 = 1, kPathR4 = 2, kPathCc = 4;
  // Format acceptance query: can the lane compute a gate / up or down tensor of this ggml type? Checked at load before
  // the first window so unsupported types fail cleanly via fail() instead of throwing on a worker thread.
  // NL3 (51-53) gate / up supported (gu_scalar); lane-interleaved L4 grid 48-50 unsupported; down: canonical row types only.
  enum class Role : uint8_t { GateUp, Down };
  static bool accepts(uint32_t type, Role role = Role::GateUp);
  int compute_chunk(int layer, int expert, int chunk, const float* x, int ldx, int T, double* out, int ldo, float* hbuf,
                    bool allow_hobbit_q4 = false) const;
  int max_nn() const { return max_nn_; }
  int n_chunks(int layer) const { return L_[static_cast<size_t>(layer)].nc; }

 private:
  struct Worker {
    int id = 0;
    int numa_node = -1;
    bool e_core = false;
    uint64_t rng = 0;
    std::vector<float> xbuf, hbuf;
    CpuLaneStats st;
    uint32_t dq_seen = 0;   // the queue head at this worker's last scan that found nothing to claim
    bool dq_idle = false;
  };
  struct alignas(64) AreaNumaQueue {
    std::atomic_flag lock = ATOMIC_FLAG_INIT;
    uint32_t pub = 0;
    uint64_t generation = 0;
    uint32_t n_units = 0;
    uint32_t n_chunks = 0;
    uint32_t n_items = 0;
    uint64_t taken_bits[4] = {};
    int8_t item_node[kMaxItems] = {};
  };
  void run(Worker* w);
  bool try_one(Worker* w, uint32_t g_prog);
  bool try_one_numa(Worker* w, uint32_t g_prog);
  bool try_dq(Worker* w);
  void process(Worker* w, int a, uint32_t pub, uint32_t unit, bool retired = false);
  void maybe_delay(Worker* w);
  void record_worker_fault(std::exception_ptr ep) noexcept;

  CpuLaneConfig cfg_;
  View v_;
  LayerDrainOwner* drain_ = nullptr;
  std::vector<LayerFmt> L_;
  int E_ = 0, H_ = 0, FF_ = 0, NC_ = 0, max_nn_ = 0;  // NC_: the most chunks of any layer
  std::vector<HostExpert> ex_;
  std::vector<int8_t> expert_numa_;
  bool numa_queue_on_ = false;
  AreaNumaQueue area_q_[kAreas];
  const std::atomic<const uint8_t*>* live_ = nullptr;  // S5 tier (set_live_blobs)
  CpuPubDiag* diag_ = nullptr;                          // sched_log (set_diag)
  DqView dq_;                                          // deferred tail-expert queue (slot == nullptr: off)
  std::atomic<int> dq_active_{0};                      // workers on the queue now
  cpu::Isa isa_;
  std::vector<std::unique_ptr<Worker>> wk_;
  std::vector<std::thread> threads_;
  std::atomic<bool> stop_{false};
  std::atomic<bool> worker_fault_{false};
  mutable std::mutex fault_mu_;
  std::exception_ptr worker_exc_;
  std::atomic<uint64_t> mc_cursor_ns_{0};
  CpuLaneStats base_;  // reset_stats baseline (counters, busy_us, chunk_n; chunk_us is an EWMA and is not reset)
  double base_ap_[64] = {}, base_mp_[64] = {};  // reset_stats baseline of each worker's APERF / MPERF
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

}  // namespace vx::offload
