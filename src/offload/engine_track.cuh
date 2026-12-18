// =====================================================================================================================
// MODULE MAP & CONTRIBUTOR GUIDE: src/offload/engine_track.cuh (S3 3-Tier MoE Offloading Engine Track)
// =====================================================================================================================
// This header connects the S3 Mixture-of-Experts (MoE) offloading subsystem (`vx::offload::s3`) to the GPU engine
// (`src/gpu/engine.cu`). It parses `VX_S3` / `--opt-in` configuration, probes host hardware (NUMA topology, PCIe root
// complexes, IRQ-heavy cores, available system RAM, and live multi-threaded CPU DRAM bandwidth), selects one of five
// automatic offloading regimes (`auto_policy=2`), and wires per-layer CUDA Graph hooks into the engine track table.
//
// 1. MODULE INTERACTIONS:
//    - `src/offload/engine_track.cuh` (this file):
//        Engine-level track lifecycle (`place`, `prepare_state`, `load`, `after_capture`, `step`, `drain`, `unload`),
//        hardware probing (`irq_cpus`, `card_numa_node`, `ram_probe`, multi-threaded STREAM bandwidth probe), and
//        automatic regime parameter selection (`auto_policy`).
//    - `src/offload/moe_stage_gpu.cuh`:
//        Device-side CUDA kernels (`k_plan`, `k_pull`, `k_join`, `k_assemble`, `k_pred*`) that route tokens, partition
//        expert cells across GPU HBM / PCIe demand pulls / CPU worker lane, and merge expert outputs.
//    - `src/offload/moe_stage_host.cuh` (+ `moe_stage_numa.cuh`, `moe_stage_window.cuh`):
//        Host-side stage implementation (`MoeStage::Impl`): allocates the 2 MB Transparent Huge Page (THP) pinned
//        shared-host arena (`sh_host`) and NUMA-bound expert pools (`ScopedStageNuma`), manages workspace lending, and
//        runs per-window host cogs (`before_launch`, `after_sync`, `open_cpu_window` via `futex`/`WakeByAddressAll`).
//    - `src/tier/s3_bridge.cuh`:
//        3-tier (VRAM + Host RAM + NVMe SSD) S5 tier integration when total expert bytes exceed usable VRAM + host RAM,
//        enforcing conservative gate contracts, window lease tracking, and asynchronous NVMe page promotion.
//
// 2. CORE SUBSYSTEMS (MOVING VRAM MARKET, CPU WORKER LANE, NUMA PINNING):
//    - S3 Moving VRAM Market (`market.h` / `scheduler.h`):
//        All VRAM expert slots are managed by a unified utility market priced by critical-path PCIe link time saved per
//        window (`price = p_use * T_link * eta`, where `p_use` blends static prior and EWMA activation frequency).
//        Between windows, cold VRAM victims are replaced by higher-priced RAM experts via asynchronous background
//        refills (`g2`) and demand landings (`g1`).
//    - CPU Worker Lane (`cpu_lane.h`):
//        Spinning host worker threads execute cache-missed MoE experts directly in host RAM in parallel with GPU HBM
//        execution, reading inputs and writing outputs through the zero-copy 2 MB THP shared-host arena (`sh_host`).
//    - NUMA Pinning & IRQ Avoidance:
//        At startup, S3 probes `/proc/interrupts` (`irq_cpus`) to exclude cores experiencing PCIe AER/DPC/PME or
//        storage interrupt storms, reserves a dedicated control core for the host window thread, and pins CPU workers
//        across physical cores and NUMA memory controllers (`ScopedStageNuma`) to maximize host DRAM bandwidth.
//
// 3. THE 5 AUTOMATIC OFFLOADING REGIMES (`auto_policy=2` in `prepare_state`):
//    Using measured VRAM expert residency fraction (`fv`), effective cached hit rate (`hv = fv^0.42`), GPU HBM
//    bandwidth (`bw_hbm`), live multi-threaded CPU DRAM bandwidth (`bw_cpu`), PCIe link bandwidth (`bw_link`),
//    GPU-to-miss time ratio (`rho_gpu_miss = (hv / bw_hbm) / ((1 - hv) / (bw_cpu + bw_link))`), and link share
//    (`gamma_link = bw_link / (bw_cpu + bw_link)`), S3 classifies execution into 5 regimes:
//
//    (1) `V-ALL-VRAM` (`!will_tier && fv >= 0.98`):
//        All or nearly all MoE experts (>= 98%) fit in GPU VRAM. Background market churn is minimized and all cell-skipping
//        policies are disabled (`tail_rank=-1`, `tail_vram=0`, `tail_depth=-1`, `tail_depth_vram_rank=-1`).
//    (2) `VR-GPU-DOM` (`!will_tier && fv < 0.98 && !miss_reg`, i.e., `fv >= 0.45` or `fv >= 0.38 && rho_gpu_miss >= 0.35`):
//        Hybrid VRAM + Host RAM regime where GPU HBM execution dominates window latency. Enables moderate background
//        G2 refills (`g2_max = 4` when `fv >= 0.80` else `12`), tuned landing credit (`25..35 us`), and miss-only rank-7
//        window tail skipping (`tail_rank=7`, `tail_vram=0`).
//    (3) `VR-MISS-SERVER` (`!will_tier && miss_reg` on multi-socket or high-bandwidth hosts with `bw_cpu > 32.0 GB/s`
//        or `> 2` NUMA nodes):
//        VRAM miss-dominated regime (`fv < 0.38`, or `fv < 0.45 && rho_gpu_miss < 0.35`) on servers/workstations where
//        multi-channel CPU DRAM (`bw_cpu`) and PCIe link (`bw_link`) absorb expert misses in parallel. Keeps all
//        VRAM hits (`tail_vram=0`), applies rank-7/rank-8 miss tail skipping, and scales G2 background refill budget
//        (`g2_max = clamp(round(14 * (1 - gamma_link)), 4, 16)` or `10` when `bw_cpu >= 35 GB/s`).
//    (4) `VR-MISS-DESKTOP` (`!will_tier && miss_reg && bw_cpu <= 32.0 && n_sys_pkgs <= 1 && n_sys_nodes <= 2`):
//        VRAM miss-dominated regime on single-socket desktop/consumer systems with dual-channel DDR bandwidth
//        (`<= 32 GB/s`). Uses faster EWMA frequency tracking (`ewma = 1/32`), a higher prior floor (`0.20`), and
//        miss-only rank-7 window tail skipping (`tail_rank=7`, `tail_vram=0`) to avoid saturating DDR RAM.
//    (5) `VRS-SSD-TIER` (logged as `"VRS-SSD-FAST"`, active when `will_tier == true`):
//        3-tier VRAM + Host RAM + NVMe SSD offloading regime when expert weights exceed usable VRAM + host RAM.
//        Activates exclusive VRAM/RAM cache partitioning (`excl = -1`), gate elision (`gate_elide = true`), miss-only
//        rank-7 window tail skipping (`tail_rank=7`, `tail_vram=0`), window-scoped worker spinning (`spin_window = true`,
//        `spin_us = 25000`), and disables speculative victim landings (`no_demand_land = true`, `g2_max = 0`) when
//        exclusive mode is inactive so PCIe/NVMe bandwidth is dedicated to demand and prefill tier fetches.
// =====================================================================================================================
// S3 offloading core wired as an engine track. Included once by
// src/gpu/tracks.cuh, inside the engine's translation unit (the S3 kernels share its device tables).
// Steps: Input (+ window-begin kernel), HcAttn (+ attention-time prediction), Moe (taken over: prediction, routing, the S3
// plan / demand pull, the engine's expert kernels on the GPU cells, the shared expert, the exactly-once join, fallback,
// assemble, combine), Head (+ grade-2 refills on the side stream), Output (+ side-stream join and the report). Host:
// place (moving market, RAM pool, CPU lane), begin_window / end_window (window cog).
// Options: --track-opt s3:key=value;... (or the VX_S3 environment variable, same syntax) -
//   off=1 | cpus=LIST | ecpus=LIST | e_grade0=1 | acc=f64|f32d|f32 | force=none|gpu|cpu|fallback|mix | take=P | delay_us=N |
//   delay_prob=P | count=1 | inplace=1 | repro=1 | r4=0|1|2 | ram_gb=X | vram_gb=X | pred=off|plain|meangate|learned | learned=FILE |
//   pred0=1 | policy=waterfill|freetoken|strata|all-cpu|all-link | pf=N | g2=N | g2_any=1 | g2_hyst=X | ram_gbs=X | join_slack=X | land_credit=US | seed=N |
//   prune_test=ROW[,GAIN] (the Tree pruning path on Decode windows: ROW alone in the order, that gain; test only) |
//   q2_mask=FILE q2=8 (Q2 cold-expert skip, lossy opt-in: --opt-in q2-skip-r8 in default mode,
//   refused in exact mode) |
//   q2_live=1 (with q2=7: the Q2 live set - the SSD-only experts of the window with computed cells of rank >= 7 only are
//   not read and not computed, in place of the mask; lossy candidate --opt-in q2-live-r7, S5 tier + gate_elide=1, default
//   mode; reproducible mode: the fixed mask) |
//   ws_lend=1 [ws_fill_gb=X] (S4's prefill workspace lent to the VRAM market between prefill runs, filled at once from
//   the prefill's routing, X GB per lend at most (-1 = all); default off, default mode without an S5 tier) |
//   identity_meta=FILE;identity_meta_sha=SHA [q2_sha256=SHA] (verified shard receipt and full-model Q2 payload) |
//   p1=R [p1_delta=X] | p2=THR | topk=FILE (opt-in lossy P1 / P2 / P3: --opt-in p1-cache-route / p2-down-sparse /
//   p3-layer-topk) |
//   tail_skip=R [tail_mode=static|request|window] [tail_where=any|ram|ssd] (tail skip of experts not in VRAM that every row routes at rank >= R; lossy,
//   default-on as tail_skip=8;tail_mode=window;tail_where=any in default mode (off in exact mode, window
//   form off in reproducible mode and with the S5 tier); tail_skip=-1 turns it off; ram/ssd need q2_mask = the SSD set) |
//   tail_depth=D;tail_depth_rank=K | union_cap=N | mass_k=P (dynamic pruning opt-ins: --opt-in tail-depth,union-cap,mass-k; default mode only) |
//   plan_ts=1 (k_plan phase stamps, reported at exit) |
//   diag=1 (timestamps: plan / shared expert / join / fallback + assemble per window; two extra launches per layer) |
//   win_log=FILE (per window: rows cells misses cpu_items link_pulls window_us after_sync_us so far) |
//   sched_log=FILE (scheduler diagnostic: packed binary per-window / per-layer trace records) |
//   pf_victims=1 (A/B: count prefetch slots in the victim request also without a predictor, legacy behaviour) |
//   price=auto|util (auto = window-model prices for one request on one engine, else the utilisation controller) |
//   g2_budget=idle|tail (refills by the link's idle time of the window, or by the window tail as before) |
//   cpu_pf=G,D (CPU chunk prefetch rows ahead, gate/up and down; default 0,32) |
//   g2_async=0|1 (S3 cross-window refill, fixed RAM only: default 1 without an S5 tier, 0 with one; 1 with a tier is refused) |
//   land_rec=N [land_rec_p=P] (market value floor P for experts used in the last N windows) |
//   g2_pick=value|recent (recent = the g2 refill list takes the last two windows' misses first, same rent rule) |
//   split_model=0|1 (T_link intercept and the GPU term learned by window-row bucket R 1..5+) |
//   g2_yield=1 [g2_yield_us=US] (that refill copy waits while the current layer has demand pulls, at most US per 64 KB) |
//   pf_slots=0|1|auto [pf_auto_gbps=G]
//   (prefetch into dedicated slots; auto = on only when the load-time H2D measurement is <= G GB/s, default 4) |
//   pred_noop=1 (diagnostic: the predictor kernels launch and return at once) |
//   g2_dma=1 (that refill copy by the copy engine, not with g2_yield; timing only) | defer_after=1 (after_sync's market /
//   scheduler rest after the next pass 0 is issued) | pre_launch=1|2 (with defer_after: the next before_launch on a helper
//   thread during the drafter passes, or at once after the pass 0 is issued) | host_ts=1 (report before_launch / after_sync parts) |
//   pull_async=0|1 (demand pulls and the pulled cells' expert kernels on a pull stream next to the hit cells; default 1) |
//   shared_async=0|1 (S2 windows: the shared expert's gate/up + silu on a side stream from the MoE start; default 1) |
//   shared_at=0|1|2 (its fork point: 0 the MoE start, 1 after the router GEMV, 2 after the route + plan; default 0) |
//   cpu_act=f32|q8 (CPU lane activations; q8 = int8 per block, SIMD int8 kernels, lossy opt-in in the default mode only; with r4=1 the
//   R4 copies take the R4 int8 kernel) | cpu_pf8=D (int8 path: down rows prefetched D ahead, timing only; default 32) |
//   gu_ni=0|1 (fp32 path, T = 1 gate/up through an out-of-line function; bits unchanged; default 1) | dn_cc=0|1 (CPU-only chunk-contiguous down copies, RAM budget room after the pool, as r4) |
//   nc=0|auto|N (chunk geometry: 0 = 64-neuron chunks, auto = one chunk per CPU-lane worker, N chunks of whole down blocks) |
//   pool_node=off|card|N (prefer node N for the RAM pool, then move its stray pages there; placement + clocks are recorded always) |
//   host_pin=auto|0 (pin the window thread to its mask minus the CPU lane workers' cores and SMT siblings; default auto) |
//   drain=auto|0|1 (layer drain records; auto = off with no S5 tier on a single stage) | spin_window=0|1 (workers spin while a
//   window is open; default 0) | spin_us=N (idle spin before naps, default 2000) | wake=0|1 (between windows nap on a futex the
//   host wakes at window open; default 0) | tcpu_model=0|1 (affine CPU chunk cost model T_cpu = L0 + rounds * c1; default 1) |
//   tcpu_l0=US |
//   tcpu_c1=US | tcpu_table=PATH ("l0_us X" / "c1_us X" lines from the cost table tool; not given = measured online) |
//   land_table=0|1 (landing credit by GPU memory tier: >= 24 GB uses land_big=US, default 150; <= 16 GB uses land_credit;
//   default 1) |
//   irq_ok=1 (keep the interrupt-heavy cores in the CPU lane) | reserve_gb=X (VRAM left for other tracks; default: S4's
//   prefill workspace when the S4 track is active) | builtin_moe=1 (test: S1's built-in Moe over the exported tables) |
//   excl=auto|0|1 [excl_zone=X excl_seed=X excl_wb=N] (exclusive VRAM / RAM placement with an S5 tier, default auto = on
//   when RAM pool + VRAM experts cover >= 0.9 of all experts; 1 = always with a tier, 0 = off) | ssd_pf=N [ssd_pf_d=1|2 ssd_pf_top=K] (S5 SSD prefetch, tier only, off) |
//   ram_margin_gb=X (RAM the start-up probe leaves free when it sizes the expert pool; default max(1.5, 3 % available))
// Default CPU lane: one logical CPU per physical core of the card's NUMA node (P cores on hybrid CPUs), minus the first
// core (host thread) and minus cores experiencing high interrupt rates (irq_cpus, measured at startup) - the planner's CPU assignment
// replaces this when it exists.
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#if defined(__linux__)
#include <sched.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifdef far
#undef far
#endif
#ifdef near
#undef near
#endif
#endif

#include "offload/moe_stage_gpu.cuh"
#include "offload/qwen4_default_pop.h"
#include "offload/s3_registry.h"
#include "platform/ram_probe.h"
#include "probe/probe.h"
#include "tier/s3_bridge.cuh"
#include "plan/hw_profile.h"
#include "plan/loss_provenance.h"
#include "prefill/host_plan.h"
#include "serve/sha256.h"

namespace vx::gpu {
namespace s3track {

// The track's options: `--track-opt s3:key=value;...` (S1's channel, Config::track_opts), else the VX_S3 environment.
std::map<std::string, std::string> parse_opts(const Engine::Impl& eng) {
  std::map<std::string, std::string> m;
  const auto it = eng.cfg.track_opts.find("s3");
  const char* env = std::getenv("VX_S3");
  std::string src;
  if (it != eng.cfg.track_opts.end()) {
    if (!it->second.empty() && it->second[0] == '+')
      src = (env && *env ? std::string(env) + ";" : std::string()) + it->second.substr(1);
    else
      src = it->second;
  } else if (env) {
    src = std::string(env);
  }
  if (src.empty()) return m;
  std::stringstream ss(src);
  std::string kv;
  while (std::getline(ss, kv, ';')) {
    const size_t q = kv.find('=');
    if (q == std::string::npos) m[kv] = "1";
    else m[kv.substr(0, q)] = kv.substr(q + 1);
  }
  return m;
}

// offload::note_pinned: experts other tracks keep resident (S2 MTP), for the load report
std::vector<std::pair<uint64_t, std::string>>& ext_pinned() {
  static std::vector<std::pair<uint64_t, std::string>> v;
  return v;
}

int s3_parse_i(const std::string& sv, const char* what = "option") {
  size_t pos = 0;
  int v = 0;
  try {
    v = std::stoi(sv, &pos);
  } catch (const std::exception&) {
    fail("s3: invalid integer '{}' for {}", sv, what);
  }
  if (pos != sv.size()) fail("s3: invalid integer '{}' for {}", sv, what);
  return v;
}

long long s3_parse_ll(const std::string& sv, const char* what = "option") {
  size_t pos = 0;
  long long v = 0;
  try {
    v = std::stoll(sv, &pos);
  } catch (const std::exception&) {
    fail("s3: invalid integer '{}' for {}", sv, what);
  }
  if (pos != sv.size()) fail("s3: invalid integer '{}' for {}", sv, what);
  return v;
}

double s3_parse_d(const std::string& sv, const char* what = "option") {
  size_t pos = 0;
  double v = 0.0;
  try {
    v = std::stod(sv, &pos);
  } catch (const std::exception&) {
    fail("s3: invalid number '{}' for {}", sv, what);
  }
  if (pos != sv.size() || !std::isfinite(v)) fail("s3: finite number required for {} (got '{}')", what, sv);
  return v;
}

float s3_parse_f(const std::string& sv, const char* what = "option") {
  const double v = s3_parse_d(sv, what);
  if (std::fabs(v) > static_cast<double>(std::numeric_limits<float>::max()))
    fail("s3: float overflow for {} (got '{}')", what, sv);
  return static_cast<float>(v);
}

std::vector<int> cpu_list(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string part;
  while (std::getline(ss, part, ',')) {
    if (part.empty()) continue;
    const size_t d = part.find('-');
    if (d == std::string::npos) {
      const int id = s3_parse_i(part, "cpu list");
      if (id < 0 || id >= 65536) fail("s3: CPU id {} out of range in '{}'", id, s);
      out.push_back(id);
    } else {
      if (part.find('-', d + 1) != std::string::npos) fail("s3: invalid CPU range '{}' in '{}'", part, s);
      const int lo = s3_parse_i(part.substr(0, d), "cpu range");
      const int hi = s3_parse_i(part.substr(d + 1), "cpu range");
      if (lo < 0 || hi < lo || hi >= 65536 || (hi - lo) > 4096)
        fail("s3: invalid CPU range '{}' in '{}'", part, s);
      for (int i = lo; i <= hi; ++i) out.push_back(i);
    }
  }
  return out;
}

// Query the current process CPU affinity mask (taskset / numactl --physcpubind / cgroup cpuset). Because
// pthread_setaffinity_np can otherwise bind worker threads outside the inherited affinity mask and collide with
// sibling processes, CPU lane worker selection intersects against this mask. Empty = unconstrained / Windows.
std::vector<int> process_cpus() {
#if defined(__linux__)
  std::vector<int> v;
  cpu_set_t m;
  CPU_ZERO(&m);
  if (sched_getaffinity(0, sizeof m, &m) == 0)
    for (int i = 0; i < CPU_SETSIZE; ++i)
      if (CPU_ISSET(i, &m)) v.push_back(i);
  return v;
#else
  return platform::allowed_cpu_ids();
#endif
}

std::string cpu_ranges(const std::vector<int>& ids) {
  std::string s;
  for (size_t i = 0; i < ids.size();) {
    size_t j = i;
    while (j + 1 < ids.size() && ids[j + 1] == ids[j] + 1) ++j;
    s += std::format("{}{}", s.empty() ? "" : ",", j > i ? std::format("{}-{}", ids[i], ids[j]) : std::to_string(ids[i]));
    i = j + 1;
  }
  return s.empty() ? std::string("-") : s;
}

int card_numa_node(int device) {
#if defined(__linux__)
  char bus[32] = {};
  if (cudaDeviceGetPCIBusId(bus, sizeof bus, device) != cudaSuccess) return -1;
  std::string id(bus);
  for (auto& ch : id) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (id.size() > 12 && id.compare(0, 4, "0000") == 0 && id[8] == ':') id = id.substr(4);
  std::ifstream f("/sys/bus/pci/devices/" + id + "/numa_node");
  int n = -1;
  if (f >> n) return n;
#else
  (void)device;
#endif
  return -1;
}

// Logical CPUs excluded from spinning worker assignment, measured dynamically at startup from /proc/interrupts:
// any CPU averaging > 10 PCIe error-reporting interrupts/s since boot (AER / DPC / PME storms inflate worker chunk
// tail latency; CPUs servicing sustained AER/PME storms are excluded while normal root-port interrupt counts
// thousand times stay usable) or more than 100 device interrupts per second of any kind (e.g. a busy storage controller).
std::vector<int> irq_cpus() {
  std::vector<int> out;
#if defined(__linux__)
  std::ifstream f("/proc/interrupts");
  std::string head;
  if (!std::getline(f, head)) return out;
  std::vector<int> ids;
  {
    std::istringstream hs(head);
    std::string t;
    while (hs >> t)
      if (t.rfind("CPU", 0) == 0) {
        try { ids.push_back(s3_parse_i(t.substr(3), "irq_cpu")); } catch (...) {}
      }
  }
  std::vector<double> total(ids.size(), 0.0);
  std::vector<double> err(ids.size(), 0.0);
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream ls(line);
    std::string irq;
    ls >> irq;
    if (irq.empty() || !std::isdigit(static_cast<unsigned char>(irq[0]))) continue;  // device lines only (not LOC, RES, ...)
    std::vector<double> c(ids.size(), 0.0);
    for (size_t i = 0; i < ids.size(); ++i)
      if (!(ls >> c[i])) break;
    std::string rest;
    std::getline(ls, rest);
    const bool e = rest.find("aerdrv") != std::string::npos || rest.find("dpc") != std::string::npos || rest.find("PME") != std::string::npos;
    for (size_t i = 0; i < ids.size(); ++i) {
      total[i] += c[i];
      if (e) err[i] += c[i];
    }
  }
  double up = 0;
  std::ifstream("/proc/uptime") >> up;
  for (size_t i = 0; i < ids.size(); ++i)
    if (up > 0 && (err[i] / up > 10.0 || total[i] / up > 100.0)) out.push_back(ids[i]);
#endif
  return out;
}

// Shared host RAM availability probe (platform/ram_probe.h) used by both the S3 expert pool and host staging buffers
using ::vx::platform::RamProbe;
using ::vx::platform::ram_probe;

// Process-wide active stage CPU & NUMA-node registry so multi-stage pipelines running under a shared affinity mask
// never collide on the same worker cores when unclaimed NUMA nodes exist in the process affinity mask.
std::mutex g_stage_cpus_mu;
std::set<int> g_stage_claimed_cpus;
std::map<int, int> g_stage_claimed_nodes;

bool stage_cpu_isolate_on() {
  const char* s = std::getenv("VX_STAGE_CPU_ISOLATE");
  return !s || !*s || std::atoi(s) != 0;
}

struct State {
  std::unique_ptr<tier::ExpertTier> tier;  // S5 backing storage outlives the S3 stage
  tier::GateDev gate;
  std::unique_ptr<offload::MoeStage> stage;
  offload::StageConfig cfg;
  offload::TreePrune prune;  // S2's pruning inputs (set_tree_prune), used by the Tree windows' Moe steps
  // test of the pruning path on Decode windows (VX_S3 prune_test=ROW[,GAIN]): row ROW alone in the order with that gain
  int prune_test_row = -1;
  bool builtin_moe = false;  // test: S1's built-in Moe step over the exported tables while S3 runs its windows
  bool tail_depth_default_r6 = false;  // true iff verified 16 GB MissServer/MissDesktop default-on tail-depth-r6 is active
  int32_t* d_prune = nullptr;  // [n, order, subtree, pruned[64]] + float [lambda, gain[64]]
  std::atomic<double> t0{0.0};
  bool mw_valid = true;
  int device = 0;
  bool plan_deferred = false, plan_sealed = false, materialized = false;
  std::string preparation_note;
  offload::loss::StagePlanRecord prepared_record;
  std::vector<int> claimed_cpus;
  std::vector<int> claimed_nodes;
  void release_claimed_cpus() {
    if (claimed_cpus.empty() && claimed_nodes.empty()) return;
    std::lock_guard<std::mutex> lk(g_stage_cpus_mu);
    for (int id : claimed_cpus) g_stage_claimed_cpus.erase(id);
    for (int nd : claimed_nodes) {
      auto it = g_stage_claimed_nodes.find(nd);
      if (it != g_stage_claimed_nodes.end() && --(it->second) <= 0) g_stage_claimed_nodes.erase(it);
    }
    claimed_cpus.clear();
    claimed_nodes.clear();
  }
  // Normal unload is already drained by the engine owner. Also reclaim a partially built placement before publication.
  ~State() {
    cudaSetDevice(device);
    stage.reset();  // stop its CPU lane and free its caches before releasing the pruning inputs
    if (d_prune) cudaFree(d_prune);
    release_claimed_cpus();
  }
};
// Serialized control-thread PP only: one registered state per engine, one outstanding window per engine.
// These containers/legacy helpers do not implement lane isolation or concurrent MTP/microbatch control.
std::mutex g_states_mu;
std::vector<std::pair<const Engine::Impl*, State*>> g_states;
thread_local State* g_last = nullptr;
State* state_of(const Engine::Impl& e) {
  std::lock_guard<std::mutex> lk(g_states_mu);
  for (const auto& [key, state] : g_states)
    if (key == &e) return state;
  return nullptr;
}

offload::DeviceView view(Engine::Impl& e) {
  offload::DeviceView v;
  v.hdr = e.d_hdr, v.hyper = e.hyper, v.mw = e.mw, v.mixed = e.mixed, v.chosen = e.chosen, v.wts = e.wts, v.cell_ptr = e.cell_ptr;
  v.dbuf = e.dbuf;
  v.chosen_w = e.chosen, v.rlog = e.rlog;  // P1 cache-aware routing views (accessed only when P1 is enabled)
  v.rows = e.d_rows;  // the request of each row (tail_mode request)
  v.s1_stats = reinterpret_cast<unsigned long long*>(e.stats);
  v.inj = e.inj, v.hyper_rw = e.hyper;  // tail-defer: the deferred outputs enter the streams with their source layer's weights
  return v;
}

offload::StageConfig config(Engine::Impl& e, const std::map<std::string, std::string>& o, std::string& note) {
  auto get = [&](const char* k, const std::string& d) {
    const auto it = o.find(k);
    return it == o.end() ? d : it->second;
  };
  offload::StageConfig s;
  const auto ci = platform::cpu_info();
  const std::vector<int> mask = process_cpus();
  auto in_mask = [&](int id) { return mask.empty() || std::find(mask.begin(), mask.end(), id) != mask.end(); };
  std::string outside;  // listed CPUs outside the process mask (left out)
  const bool allow_smt = o.count("smt") && get("smt", "0") != "0";
  std::string smt_skipped;
  auto pick = [&](const std::string& list, std::vector<platform::LogicalCpu>& out) {
    for (int id : cpu_list(list)) {
      bool ok = false;
      for (const auto& c : ci.cpus)
        if (c.id == id) {
          ok = true;
          if (!in_mask(id)) {
            outside += std::format(" {}", id);
          } else if (!allow_smt && std::any_of(out.begin(), out.end(), [&](const platform::LogicalCpu& ec) {
                       return ec.package == c.package && ec.core == c.core;
                     })) {
            smt_skipped += std::format(" {}", id);
          } else {
            out.push_back(c);
          }
        }
      if (!ok) fail("VX_S3 cpus: no logical CPU {}", id);
    }
  };
  const std::vector<int> bad_irq = o.count("irq_ok") ? std::vector<int>{} : irq_cpus();
  std::vector<int> bad_irq_cores;
  for (const auto& c : ci.cpus)
    if (std::find(bad_irq.begin(), bad_irq.end(), c.id) != bad_irq.end() &&
        std::find(bad_irq_cores.begin(), bad_irq_cores.end(), c.core) == bad_irq_cores.end())
      bad_irq_cores.push_back(c.core);
  // default: one CPU per physical core (P cores) of the card's NUMA node inside the process mask, minus 1-2 cores
  // (host + helper threads) after filtering IRQ-storm cores; a mask without any of the node's cores: unclaimed NUMA node first
  std::set<int> claimed_cpus_snap;
  std::set<int> claimed_nodes_snap;
  if (stage_cpu_isolate_on()) {
    std::lock_guard<std::mutex> lk(g_stage_cpus_mu);
    claimed_cpus_snap = g_stage_claimed_cpus;
    for (const auto& [nd, cnt_n] : g_stage_claimed_nodes)
      if (cnt_n > 0) claimed_nodes_snap.insert(nd);
  }
  auto is_claimed_cpu = [&](int id) { return claimed_cpus_snap.count(id) != 0; };
  auto is_claimed_node = [&](int nd) { return nd >= 0 && claimed_nodes_snap.count(nd) != 0; };
  auto pick_default = [&](int node, int pkg = -1, bool skip_claimed = true) {
    std::vector<std::pair<int, int>> seen_clean, seen_all;
    std::vector<platform::LogicalCpu> all_cands;
    for (const auto& c : ci.cpus) {
      if (node >= 0 && c.numa_node != node) continue;
      if (pkg >= 0 && c.package != pkg) continue;
      if (c.kind == platform::CoreKind::Efficiency || !in_mask(c.id)) continue;
      if (skip_claimed && is_claimed_cpu(c.id)) continue;
      const auto pk_core = std::make_pair(c.package, c.core);
      if (std::find(seen_all.begin(), seen_all.end(), pk_core) == seen_all.end()) {
        seen_all.push_back(pk_core);
        all_cands.push_back(c);
      }
      if (std::find(bad_irq_cores.begin(), bad_irq_cores.end(), c.core) != bad_irq_cores.end()) continue;
      if (std::find(seen_clean.begin(), seen_clean.end(), pk_core) != seen_clean.end()) continue;
      seen_clean.push_back(pk_core);
      s.cpu.p_cpus.push_back(c);
    }
    if (s.cpu.p_cpus.empty() && !all_cands.empty()) s.cpu.p_cpus = std::move(all_cands);
    const size_t res_host = s.cpu.p_cpus.size() >= 8 ? 2 : (s.cpu.p_cpus.size() >= 2 ? 1 : 0);
    if (res_host > 0) {
#if defined(_WIN32)
      // Windows routes NDIS/StorPort/NVMe/WDDM DPCs & ISRs predominantly to Package 0 Core 0 (no /proc/interrupts).
      // Reserve Core 0 from the front first so spinning S3 workers never stall k_join behind OS DPC storms.
      const char* s_c0 = std::getenv("VX_WIN_AVOID_CORE0");
      const bool avoid_c0 = !o.count("irq_ok") && !(s_c0 && *s_c0 && std::atoi(s_c0) == 0);
      if (avoid_c0 && s.cpu.p_cpus.front().package == 0 && s.cpu.p_cpus.front().core == 0) {
        s.cpu.p_cpus.erase(s.cpu.p_cpus.begin());
        if (res_host > 1 && s.cpu.p_cpus.size() >= res_host)
          s.cpu.p_cpus.erase(s.cpu.p_cpus.end() - static_cast<std::ptrdiff_t>(res_host - 1), s.cpu.p_cpus.end());
      } else {
        s.cpu.p_cpus.erase(s.cpu.p_cpus.end() - static_cast<std::ptrdiff_t>(res_host), s.cpu.p_cpus.end());
      }
#else
      s.cpu.p_cpus.erase(s.cpu.p_cpus.end() - static_cast<std::ptrdiff_t>(res_host), s.cpu.p_cpus.end());
#endif
    }
  };
  if (o.count("cpus") && get("cpus", "") != "auto") {
    pick(get("cpus", ""), s.cpu.p_cpus);
  } else {
    const int node = card_numa_node(e.cfg.device);
    int card_pkg = -1;
    for (const auto& c : ci.cpus)
      if (node >= 0 && c.numa_node == node) { card_pkg = c.package; break; }
    const int pkg_idx = o.count("pkg_idx") ? std::max(0, s3_parse_i(o.at("pkg_idx"))) : 0;
    const int pkg_cnt = o.count("pkg_cnt") ? std::max(1, s3_parse_i(o.at("pkg_cnt"))) : 1;
    const int node_idx = o.count("node_idx") ? std::max(0, s3_parse_i(o.at("node_idx"))) : pkg_idx;
    const int node_cnt = o.count("node_cnt") ? std::max(1, s3_parse_i(o.at("node_cnt"))) : pkg_cnt;
    std::vector<int> pkg_nodes, other_nodes;
    const char* env_xnuma = std::getenv("VX_S3_CROSS_NUMA");
    const bool allow_cross_numa = (env_xnuma && *env_xnuma && std::atoi(env_xnuma) > 0);
    const bool allow_cross_node = o.count("cross_node")
                                      ? (get("cross_node", "0") != "0")
                                      : allow_cross_numa;
    const bool shared_single_node = (pkg_cnt >= 2 || node_cnt >= 2);
    if (card_pkg >= 0) {
      if (node >= 0 && (!is_claimed_node(node) || shared_single_node)) {
        const bool node_has_masked_core = std::any_of(ci.cpus.begin(), ci.cpus.end(), [&](const platform::LogicalCpu& c) {
          return c.numa_node == node && c.kind != platform::CoreKind::Efficiency && in_mask(c.id) &&
                 (!is_claimed_cpu(c.id) || shared_single_node);
        });
        if (node_has_masked_core) pkg_nodes.push_back(node);
      }
      if (allow_cross_node || pkg_nodes.empty()) {
        for (const auto& c : ci.cpus) {
          if (c.numa_node < 0 || c.kind == platform::CoreKind::Efficiency || !in_mask(c.id)) continue;
          if ((is_claimed_cpu(c.id) && !shared_single_node) || (is_claimed_node(c.numa_node) && !shared_single_node)) continue;
          if (c.package == card_pkg) {
            if (std::find(pkg_nodes.begin(), pkg_nodes.end(), c.numa_node) == pkg_nodes.end()) {
              pkg_nodes.push_back(c.numa_node);
              if (!allow_cross_node) break;
            }
          } else if (pkg_cnt == 1 && allow_cross_numa) {
            if (std::find(other_nodes.begin(), other_nodes.end(), c.numa_node) == other_nodes.end())
              other_nodes.push_back(c.numa_node);
          }
        }
      }
    }
    int share_idx = pkg_nodes.size() >= 2 ? pkg_idx : node_idx;
    int share_cnt = pkg_nodes.size() >= 2 ? pkg_cnt : node_cnt;
    const bool multi_share = share_cnt >= 2;
    if (share_cnt >= 2 && pkg_nodes.size() >= static_cast<size_t>(share_cnt)) {
      std::sort(pkg_nodes.begin(), pkg_nodes.end());
      const size_t n_pn = pkg_nodes.size();
      const size_t sc = static_cast<size_t>(share_cnt);
      const size_t si = std::min<size_t>(static_cast<size_t>(share_idx), sc - 1);
      size_t b_pn = (si * n_pn) / sc;
      size_t e_pn = std::max(b_pn + 1, ((si + 1) * n_pn) / sc);
      if (node >= 0 && node_cnt == 1) {
        for (size_t k = 0; k < sc; ++k) {
          const size_t kb = (k * n_pn) / sc;
          const size_t ke = std::max(kb + 1, ((k + 1) * n_pn) / sc);
          if (std::find(pkg_nodes.begin() + static_cast<std::ptrdiff_t>(kb),
                        pkg_nodes.begin() + static_cast<std::ptrdiff_t>(ke), node) !=
              pkg_nodes.begin() + static_cast<std::ptrdiff_t>(ke)) {
            b_pn = kb;
            e_pn = ke;
            break;
          }
        }
      }
      pkg_nodes = std::vector<int>(pkg_nodes.begin() + static_cast<std::ptrdiff_t>(b_pn),
                                   pkg_nodes.begin() + static_cast<std::ptrdiff_t>(e_pn));
      auto it_loc = std::find(pkg_nodes.begin(), pkg_nodes.end(), node);
      if (node >= 0 && it_loc != pkg_nodes.end() && it_loc != pkg_nodes.begin())
        std::iter_swap(pkg_nodes.begin(), it_loc);
      share_idx = 0;
      share_cnt = 1;
    }
    if (card_pkg >= 0 && (!pkg_nodes.empty() && (pkg_nodes.size() >= 2 || multi_share || !other_nodes.empty()))) {
      std::vector<std::vector<platform::LogicalCpu>> by_node(pkg_nodes.size());
      std::vector<int> seen_core;
      const bool defer_claim_filter = (share_cnt >= 2);
      for (size_t ni = 0; ni < pkg_nodes.size(); ++ni) {
        const int nd = pkg_nodes[ni];
        for (const auto& c : ci.cpus) {
          if (c.package != card_pkg || c.numa_node != nd) continue;
          if (c.kind == platform::CoreKind::Efficiency || !in_mask(c.id)) continue;
          if (!defer_claim_filter && is_claimed_cpu(c.id)) continue;
          if (std::find(bad_irq_cores.begin(), bad_irq_cores.end(), c.core) != bad_irq_cores.end()) continue;
          if (std::find(seen_core.begin(), seen_core.end(), c.core) != seen_core.end()) continue;
          seen_core.push_back(c.core);
          by_node[ni].push_back(c);
        }
      }
      // Reserve host core(s) once on the shared primary NUMA node before slicing across `share_cnt` stages
      const size_t res_host = std::min<size_t>((pkg_nodes.size() >= 2) ? 1 : (by_node[0].size() > 4 ? 2 : 1), by_node[0].size());
      if (res_host > 0) {
#if defined(_WIN32)
        const char* s_c0 = std::getenv("VX_WIN_AVOID_CORE0");
        const bool avoid_c0 = !o.count("irq_ok") && !(s_c0 && *s_c0 && std::atoi(s_c0) == 0);
        if (avoid_c0 && !by_node[0].empty() && by_node[0].front().package == 0 && by_node[0].front().core == 0 && by_node[0].size() >= 2) {
          by_node[0].erase(by_node[0].begin());
          if (res_host > 1 && by_node[0].size() >= res_host)
            by_node[0].erase(by_node[0].end() - static_cast<std::ptrdiff_t>(res_host - 1), by_node[0].end());
        } else {
          by_node[0].erase(by_node[0].end() - static_cast<std::ptrdiff_t>(res_host), by_node[0].end());
        }
#else
        by_node[0].erase(by_node[0].end() - static_cast<std::ptrdiff_t>(res_host), by_node[0].end());
#endif
      }
      std::vector<platform::LogicalCpu> inter;
      size_t max_len = 0;
      for (const auto& v : by_node) max_len = std::max(max_len, v.size());
      for (size_t j = 0; j < max_len; ++j)
        for (size_t ni = 0; ni < by_node.size(); ++ni)
          if (j < by_node[ni].size()) inter.push_back(by_node[ni][j]);
      const size_t cap_w = !multi_share
                               ? std::min<size_t>(64, std::max<size_t>(29, pkg_nodes.size() * 16))
                               : std::min<size_t>(32, std::max<size_t>(15, pkg_nodes.size() * 8));
      for (size_t idx = 0; idx < inter.size() && s.cpu.p_cpus.size() < cap_w; ++idx) {
        if (static_cast<int>(idx % static_cast<size_t>(share_cnt)) == share_idx && !is_claimed_cpu(inter[idx].id))
          s.cpu.p_cpus.push_back(inter[idx]);
      }
      std::sort(s.cpu.p_cpus.begin(), s.cpu.p_cpus.end(), [node](const platform::LogicalCpu& a, const platform::LogicalCpu& b) {
        if (a.package != b.package) return a.package < b.package;
        const bool a_loc = (node >= 0 && a.numa_node == node);
        const bool b_loc = (node >= 0 && b.numa_node == node);
        if (a_loc != b_loc) return a_loc;
        if (a.numa_node != b.numa_node) return a.numa_node < b.numa_node;
        return a.id < b.id;
      });
      if (share_cnt == 1 && s.cpu.p_cpus.size() < cap_w && !other_nodes.empty()) {
        std::vector<std::vector<platform::LogicalCpu>> other_by_node(other_nodes.size());
        std::vector<std::pair<int, int>> seen_pkg_core;
        for (const auto& c : s.cpu.p_cpus) seen_pkg_core.push_back({c.package, c.core});
        for (size_t ni = 0; ni < other_nodes.size(); ++ni) {
          const int nd = other_nodes[ni];
          for (const auto& c : ci.cpus) {
            if (c.package == card_pkg || c.numa_node != nd) continue;
            if (c.kind == platform::CoreKind::Efficiency || !in_mask(c.id) || is_claimed_cpu(c.id)) continue;
            if (std::find(bad_irq_cores.begin(), bad_irq_cores.end(), c.core) != bad_irq_cores.end()) continue;
            if (std::find(seen_pkg_core.begin(), seen_pkg_core.end(), std::make_pair(c.package, c.core)) != seen_pkg_core.end()) continue;
            seen_pkg_core.push_back({c.package, c.core});
            other_by_node[ni].push_back(c);
          }
        }
        size_t max_other = 0;
        for (const auto& v : other_by_node) max_other = std::max(max_other, v.size());
        for (size_t j = 0; j < max_other && s.cpu.p_cpus.size() < cap_w; ++j)
          for (size_t ni = 0; ni < other_by_node.size() && s.cpu.p_cpus.size() < cap_w; ++ni)
            if (j < other_by_node[ni].size()) s.cpu.p_cpus.push_back(other_by_node[ni][j]);
      }
    }
    if (s.cpu.p_cpus.empty()) {
      if (card_pkg < 0 && share_cnt >= 2) {
        pick_default(node, -1, /*skip_claimed=*/false);
        if (s.cpu.p_cpus.size() >= static_cast<size_t>(share_cnt)) {
          std::vector<platform::LogicalCpu> part;
          for (size_t idx = 0; idx < s.cpu.p_cpus.size(); ++idx) {
            if (static_cast<int>(idx % static_cast<size_t>(share_cnt)) == share_idx &&
                !is_claimed_cpu(s.cpu.p_cpus[idx].id)) {
              part.push_back(s.cpu.p_cpus[idx]);
            }
          }
          s.cpu.p_cpus = std::move(part);
        }
      } else if (!is_claimed_node(node)) {
        pick_default(node, -1, true);
      }
    }
    // Multi-stage collision avoidance: if the card's own NUMA node had 0 unclaimed CPUs in the process mask
    // (e.g. when a secondary stage's local NUMA node lies outside a shared two-node numactl affinity mask),
    // pick an unclaimed NUMA node inside the process mask before sharing claimed cores!
    if (s.cpu.p_cpus.empty() && stage_cpu_isolate_on()) {
      std::vector<int> unclaimed_same_pkg, unclaimed_any_pkg;
      for (const auto& c : ci.cpus) {
        if (c.numa_node < 0 || c.kind == platform::CoreKind::Efficiency || !in_mask(c.id)) continue;
        if (is_claimed_cpu(c.id) || is_claimed_node(c.numa_node)) continue;
        if (card_pkg >= 0 && c.package == card_pkg) {
          if (std::find(unclaimed_same_pkg.begin(), unclaimed_same_pkg.end(), c.numa_node) == unclaimed_same_pkg.end())
            unclaimed_same_pkg.push_back(c.numa_node);
        } else {
          if (std::find(unclaimed_any_pkg.begin(), unclaimed_any_pkg.end(), c.numa_node) == unclaimed_any_pkg.end())
            unclaimed_any_pkg.push_back(c.numa_node);
        }
      }
      const int pick_nd = !unclaimed_same_pkg.empty() ? unclaimed_same_pkg.front()
                        : (!unclaimed_any_pkg.empty() ? unclaimed_any_pkg.front() : -1);
      if (pick_nd >= 0) {
        pick_default(pick_nd, -1, true);
        if (!s.cpu.p_cpus.empty())
          note += std::format("S3 CPU lane: card NUMA node {} unavailable/claimed in mask {}; isolated onto unclaimed NUMA node {}. ",
                              node, cpu_ranges(mask), pick_nd);
      }
    }
    auto part_fallback = [&](int idx_p, int cnt_p) {
      if (cnt_p >= 2 && s.cpu.p_cpus.size() >= static_cast<size_t>(cnt_p)) {
        std::vector<platform::LogicalCpu> part;
        const size_t n_c = s.cpu.p_cpus.size();
        const size_t sc = static_cast<size_t>(cnt_p);
        const size_t si = std::min<size_t>(static_cast<size_t>(idx_p), sc - 1);
        const size_t b_c = (si * n_c) / sc;
        const size_t e_c = std::max(b_c + 1, ((si + 1) * n_c) / sc);
        part.assign(s.cpu.p_cpus.begin() + static_cast<std::ptrdiff_t>(b_c),
                    s.cpu.p_cpus.begin() + static_cast<std::ptrdiff_t>(e_c));
        s.cpu.p_cpus = std::move(part);
      }
    };
    if (s.cpu.p_cpus.empty() && card_pkg >= 0) {
      pick_default(-1, card_pkg, true);
      if (s.cpu.p_cpus.empty()) {
        pick_default(-1, card_pkg, false);
        part_fallback(pkg_idx, pkg_cnt);
      }
      if (!s.cpu.p_cpus.empty())
        note += std::format("S3 CPU lane: the card's NUMA node {} has no core in the process mask {}; workers from the same socket (package {}). ",
                            node, cpu_ranges(mask), card_pkg);
    }
    if (s.cpu.p_cpus.empty() && node >= 0) {
      pick_default(-1, -1, true);
      if (s.cpu.p_cpus.empty()) {
        pick_default(-1, -1, false);
        part_fallback(pkg_idx, pkg_cnt);
      }
      note += std::format("S3 CPU lane: the card's NUMA node {} has no core in the process mask {}; workers from the mask. ", node,
                          cpu_ranges(mask));
    }
  }
  const char* env_use_ec = std::getenv("VX_CPU_USE_ECORES");
  const bool use_ecores_opt = env_use_ec && *env_use_ec && std::atoi(env_use_ec) != 0;
  if (o.count("ecpus")) {
    pick(get("ecpus", ""), s.cpu.e_cpus);
  } else if (use_ecores_opt) {
    std::vector<std::pair<int, int>> seen_ec;
    for (const auto& c : ci.cpus) {
      if (c.kind != platform::CoreKind::Efficiency || !in_mask(c.id) || is_claimed_cpu(c.id)) continue;
      if (std::find(seen_ec.begin(), seen_ec.end(), std::make_pair(c.package, c.core)) != seen_ec.end()) continue;
      seen_ec.push_back({c.package, c.core});
      s.cpu.e_cpus.push_back(c);
    }
  }
  if (!outside.empty())
    note += std::format("S3 CPU lane: left out CPU{} (outside the process mask {}). ", outside, cpu_ranges(mask));
  if (!smt_skipped.empty())
    note += std::format("S3 CPU lane: skipped SMT sibling CPU{} so each worker owns a physical core (smt=1 keeps siblings). ",
                        smt_skipped);
  if (o.count("cpus") && get("cpus", "") != "auto" && s.cpu.p_cpus.empty() && s.cpu.e_cpus.empty())
    fail("VX_S3 cpus={}: no CPU inside the process mask {} (taskset / numactl / cpuset); the lane would pin outside it",
         get("cpus", ""), cpu_ranges(mask));
  // spinning workers stay off the physical cores that take interrupt storms (irq_cpus), also from a given list;
  // irq_ok=1 keeps them (a measurement of that very effect)
  if (!o.count("irq_ok")) {
    const std::vector<int> bad = irq_cpus();
    std::vector<int> bad_cores;
    for (const auto& c : ci.cpus)
      if (std::find(bad.begin(), bad.end(), c.id) != bad.end()) bad_cores.push_back(c.core);
    std::string left;
    const auto saved_p = s.cpu.p_cpus;
    for (auto* v : {&s.cpu.p_cpus, &s.cpu.e_cpus})
      v->erase(std::remove_if(v->begin(), v->end(),
                              [&](const platform::LogicalCpu& c) {
                                const bool out = std::find(bad_cores.begin(), bad_cores.end(), c.core) != bad_cores.end();
                                if (out) left += std::format(" {}", c.id);
                                return out;
                              }),
               v->end());
    if (s.cpu.p_cpus.empty() && !saved_p.empty()) {
      s.cpu.p_cpus = saved_p;
      note += "S3 CPU lane: all candidate cores exceed the interrupt threshold (VM/multiqueue); keeping worker cores instead of emptying the lane. ";
    } else if (!left.empty()) {
      note += std::format("S3 CPU lane: left out the interrupt-heavy core(s) of CPU{} (irq_ok=1 keeps them). ", left);
    }
  }
  if (o.count("cpus") && get("cpus", "") != "auto" && get("host_pin", "auto") != "0" && !o.count("keep_all_cpus") &&
      s.cpu.p_cpus.size() >= 5 && !mask.empty()) {
    std::vector<std::pair<int, int>> wcores;
    std::vector<int> wnodes;
    for (const auto& c : s.cpu.p_cpus) {
      wcores.push_back({c.package, c.core});
      if (c.numa_node >= 0 && std::find(wnodes.begin(), wnodes.end(), c.numa_node) == wnodes.end()) wnodes.push_back(c.numa_node);
    }
    for (const auto& c : s.cpu.e_cpus) wcores.push_back({c.package, c.core});
    size_t clean_outside = 0;
    for (const auto& c : ci.cpus) {
      if (!in_mask(c.id)) continue;
      if (std::find(wcores.begin(), wcores.end(), std::make_pair(c.package, c.core)) != wcores.end()) continue;
      if (std::find(bad_irq_cores.begin(), bad_irq_cores.end(), c.core) != bad_irq_cores.end()) continue;
      if (!wnodes.empty() && std::find(wnodes.begin(), wnodes.end(), c.numa_node) == wnodes.end()) continue;
      ++clean_outside;
    }
    if (clean_outside == 0) {
      const size_t res_host = s.cpu.p_cpus.size() >= 8 ? 2 : 1;
      std::string res_ids;
      for (size_t k = s.cpu.p_cpus.size() - res_host; k < s.cpu.p_cpus.size(); ++k)
        res_ids += std::format("{}{}", res_ids.empty() ? "" : ",", s.cpu.p_cpus[k].id);
      s.cpu.p_cpus.erase(s.cpu.p_cpus.end() - static_cast<std::ptrdiff_t>(res_host), s.cpu.p_cpus.end());
      note += std::format("S3 CPU lane: reserved CPU {} for host/helper thread pinning (keep_all_cpus=1 or host_pin=0 keeps all worker cores). ",
                          res_ids);
    }
  }
  const double raw_quota_cores = platform::cpu_quota_cores();
  if (!o.count("cpus") || get("cpus", "") == "auto") {
    if (raw_quota_cores > 0.0) {
      const int proc_stages = o.count("proc_stages") ? std::max(1, s3_parse_i(o.at("proc_stages")))
                            : (o.count("pkg_cnt") ? std::max(1, s3_parse_i(o.at("pkg_cnt"))) : 1);
      const double quota_cores = raw_quota_cores / static_cast<double>(proc_stages);
      const size_t max_w = quota_cores >= 2.0 ? static_cast<size_t>(std::floor(quota_cores - 1.0)) : 0;
      if (s.cpu.p_cpus.size() > max_w) {
        s.cpu.p_cpus.resize(max_w);
        note += std::format("S3 CPU lane: capped to {} worker(s) by cgroup CPU quota ({:.2f} cores / {} stage(s)). ",
                            max_w, raw_quota_cores, proc_stages);
      }
    }
  }
  {
    std::vector<int> fin;
    for (const auto* v : {&s.cpu.p_cpus, &s.cpu.e_cpus})
      for (const auto& c : *v) fin.push_back(c.id);
    std::sort(fin.begin(), fin.end());
    note += std::format("S3 CPU lane: workers on CPU {} (process mask {}). ", cpu_ranges(fin), mask.empty() ? std::string("not known") : cpu_ranges(mask));
  }
  s.cpu.e_take_grade0 = o.count("e_grade0") ? (get("e_grade0", "0") == "1") : use_ecores_opt;
  s.cpu.e_tail_guard = get("e_tail", "1") != "0";
  s.cpu.e_slow_us = s3_parse_d(get("e_slow_us", "0"));
  if (!std::isfinite(s.cpu.e_slow_us) || s.cpu.e_slow_us < 0.0 || s.cpu.e_slow_us > 1e6)
    fail("VX_S3 e_slow_us={}: finite value in [0, 1e6] us required", s.cpu.e_slow_us);
  const std::string acc = get("acc", "f32");
  s.cpu.accum = acc == "f32" ? offload::cpu::Accum::F32 : acc == "f32d" ? offload::cpu::Accum::F32D : offload::cpu::Accum::F64;
  // cpu_act=q8 (lossy default-on in Default mode for 16 GB class / S5 tier / rule v0 when AVX2 is available; gated via Registry entry moe_cpu_act)
  const kern::Entry* act_e = e.pick("moe_cpu_act", kern::kAnyFormat, 1);
  const bool reg_act_q8 = act_e && act_e->impl == "cpu-act-q8" && offload::host_cpu_has_avx2() &&
                          !s.reproducible && e.cfg.sel.mode == kern::Mode::Default &&
                          !e.cfg.sel.has_disable("cpu-act-q8") &&
                          !e.cfg.sel.has_disable("s3", false);
  const bool act_q8_opt_in = e.cfg.sel.has_opt_in("cpu-act-q8") &&
                             !e.cfg.sel.has_disable("cpu-act-q8") &&
                             !e.cfg.sel.has_disable("s3", false);
  s.cpu.act_q8_nl3 = (o.count("cpu_act") && get("cpu_act", "f32") == "q8") || act_q8_opt_in;
  s.cpu.act_q8_b32 = offload::e2_q8_b32_on() && e.cfg.sel.has_opt_in("cpu-act-q8") && reg_act_q8;
  s.cpu.act_q8 = (get("cpu_act", "f32") == "q8" || (!o.count("cpu_act") && act_q8_opt_in)) && reg_act_q8;
  s.cpu.act_q8_fitq = (get("cpu_act", "f32") == "q8" || !o.count("cpu_act")) && reg_act_q8 && offload::fitq_cpu_i8_env_on();
  const bool hobbit_opt_in = e.cfg.sel.has_opt_in("hobbit") && !e.cfg.sel.has_disable("hobbit") &&
                             e.cfg.sel.mode == kern::Mode::Default && !s.reproducible;
  s.cpu.hobbit_q4 = hobbit_opt_in && e.reg.find("s3_hobbit", kern::kAnyFormat, 1, e.cfg.card, e.cfg.sel) != nullptr;
  if (get("cpu_act", "f32") == "q8" && !s.cpu.act_q8 && !s.cpu.act_q8_fitq)
    note += "S3: cpu_act=q8 left out (lossy or no AVX2; disabled by mode/registry). ";
  // Software prefetch distance (rows ahead) for int8 down-projection column slices (timing only, bit-identical; default 32)
  s.cpu.q8_pf_down = s3_parse_i(get("cpu_pf8", "32"));
  if (s.cpu.q8_pf_down < 0 || s.cpu.q8_pf_down > 4096)
    fail("VX_S3 cpu_pf8={}: integer in [0, 4096] required", s.cpu.q8_pf_down);
  s.cpu.spin_us = s3_parse_i(get("spin_us", raw_quota_cores > 0.0 ? "0" : "2000"));  // idle spin before naps (between windows)
  // Keep workers spinning without sleeping while a stage window is open: opt-in on Linux, default on Windows (15.6 ms timer quantum)
#if defined(_WIN32)
  s.cpu.spin_window = get("spin_window", raw_quota_cores > 0.0 ? "0" : "1") == "1";
#else
  s.cpu.spin_window = get("spin_window", "0") == "1";
#endif
  // Between active windows, park idle workers on a futex/address woken by the host at window open (timing only)
  s.cpu.wake = get("wake", raw_quota_cores > 0.0 ? "1" : "0") == "1";
  // Force T = 1 fp32 gate/up kernel out-of-line (code generation only; bit-identical). Default on so register allocation
  // and instruction scheduling in the hot AVX2 loop do not degrade under compiler inlining heuristics.
  offload::cpu::set_gu_noinline(get("gu_ni", "1") == "1");
  {  // cpu_pf=G,D: chunk-kernel prefetch rows ahead (gate/up, down); default 0,32 (timing only). Set every time, so a
     // second engine in the same process (bench --arms) does not keep the first one's value
    int pg = 0, pd = 32;
    if (o.count("cpu_pf") && std::sscanf(o.at("cpu_pf").c_str(), "%d,%d", &pg, &pd) != 2) fail("VX_S3 cpu_pf={}: want G,D", o.at("cpu_pf"));
    if (pg < 0 || pg > 4096 || pd < 0 || pd > 4096) fail("VX_S3 cpu_pf={},{}: values in [0, 4096] required", pg, pd);
    offload::cpu::set_prefetch(pg, pd);
  }
  s.cpu.delay_max_us = s3_parse_d(get("delay_us", "0"));
  if (!std::isfinite(s.cpu.delay_max_us) || s.cpu.delay_max_us < 0.0 || s.cpu.delay_max_us > 1e6)
    fail("VX_S3 delay_us={}: finite value in [0, 1e6] us required", s.cpu.delay_max_us);
  s.cpu.delay_prob = s3_parse_d(get("delay_prob", "0.3"));
  if (!std::isfinite(s.cpu.delay_prob) || s.cpu.delay_prob < 0.0 || s.cpu.delay_prob > 1.0)
    fail("VX_S3 delay_prob={}: finite value in [0, 1] required", s.cpu.delay_prob);
  s.cpu.seed = static_cast<uint64_t>(s3_parse_ll(get("seed", "1")));
  const std::string f = get("force", "none");
  s.force = f == "gpu" ? offload::PathForce::Gpu : f == "cpu" ? offload::PathForce::Cpu : f == "fallback" ? offload::PathForce::Fallback
          : f == "mix" ? offload::PathForce::Mix : offload::PathForce::None;
  s.force_take_prob = s3_parse_d(get("take", "0"));
  if (!std::isfinite(s.force_take_prob) || s.force_take_prob < 0.0 || s.force_take_prob > 1.0)
    fail("VX_S3 take={}: finite value in [0, 1] required", s.force_take_prob);
  s.count_sums = get("count", "0") == "1";
  s.in_place = get("inplace", "0") == "1";
  s.diag = get("diag", "0") == "1";
  s.plan_ts = get("plan_ts", "0") == "1";  // k_plan phase stamps (diagnostic)
  s.miss_ranks = get("miss_ranks", "0") == "1";  // miss cells / experts by rank (diagnostic)
  // Kernel fusion bitmask `a6`: bit 1 = fused route + plan, bit 2 = fused join + fallback + assemble, bit 4 = fused window
  // begin, bit 8 = two-barrier top-k inside fused route + plan, bit 16 = lean route + plan kernel for speculative Tree
  // windows, bit 32 = batched host-mapped PCIe copies (timing only, bit-identical; 0 = unfused).
  s.a6 = s3_parse_i(get("a6", "7"));  // bits 1|2|4 enabled by default; bit 8/16/32 opt-in
  if (o.count("band_order")) {
    if (o.at("band_order") == "1") s.a6 |= 64;
    else if (o.at("band_order") == "0") s.a6 &= ~64;
    else fail("VX_S3 band_order={}: want 0 or 1", o.at("band_order"));
  }
  if (s.a6 < 0 || s.a6 > 127)
    fail("VX_S3 a6={}: a bit mask 0..127 (1 route + plan, 2 join + fallback + assemble, 4 window begin, 8 two-barrier top-k, "
         "16 lean route + plan for Tree windows, 32 batched host-mapped copies, 64 band-ordered CPU/link miss split)", s.a6);
  s.win_log = get("win_log", "");
  s.sched_log = get("sched_log", "");  // scheduler audit records (diagnostic, binary; timing only)
  s.g2_async = get("g2_async", "1") == "1";  // default on; disabled below when an S5 SSD tier is active
  s.g2_yield = get("g2_yield", "0") == "1";   // yield async refill link copies to active demand pulls (timing only)
  s.g2_yield_us = s3_parse_d(get("g2_yield_us", "300"));
  if (!std::isfinite(s.g2_yield_us) || s.g2_yield_us < 0.0 || s.g2_yield_us > 1e6)
    fail("VX_S3 g2_yield_us={}: finite value in [0, 1e6] us required", s.g2_yield_us);
  s.g2_dma = get("g2_dma", "0") == "1";  // gap work: the cross-window refill by the copy engine (timing only)
  s.defer_after = get("defer_after", "0") == "1";  // after_sync's market/scheduler rest under the next pass 0 (timing only)
  s.pre_launch = s3_parse_i(get("pre_launch", "0"));  // gap work: the next before_launch on a helper thread (1) or at once (2); needs defer_after
  s.host_ts = get("host_ts", "0") == "1";          // gap work: report before_launch / after_sync parts at exit
  s.pull_async = get("pull_async", "1") == "1";      // overlap PCIe demand pulls with VRAM-hit expert kernels on a side stream
  s.shared_async = get("shared_async", "1") == "1";  // run shared-expert gate/up + SiLU concurrently on a side stream
  // Fork point for shared_async: 0 = MoE step start, 1 = after router GEMV, 2 = after route + plan
  s.shared_at = s3_parse_i(get("shared_at", "0"));
  if (s.shared_at < 0 || s.shared_at > 2)
    fail("VX_S3 shared_at={}: 0 the MoE step start, 1 after the router GEMV, 2 after the route + plan", s.shared_at);
  // Preserve the explicit override. Otherwise use the caller's one deferred
  // reservation, resolved before either S1 or S3 performs expert placement.
  if (o.count("reserve_gb")) {
    s.vram_reserve_gb = s3_parse_d(get("reserve_gb", "0"));
    if (!std::isfinite(s.vram_reserve_gb) || s.vram_reserve_gb < 0.0 || s.vram_reserve_gb > 1e6)
      fail("VX_S3 reserve_gb={}: finite value in [0, 1e6] GB required", s.vram_reserve_gb);
  } else {
    s.vram_reserve_gb = static_cast<double>(e.prefill_reserve_bytes) / 1e9;
    note += std::format("S4 caller workspace {} bytes reserved before S3 placement. ", e.prefill_reserve_bytes);
  }
  s.dflash2_reserve_bytes = e.cfg.dflash2_reserve_bytes;
  if (s.dflash2_reserve_bytes > 0)
    note += std::format("DFlash2/DMTP co-resident reserve {:.0f} MB. ", static_cast<double>(s.dflash2_reserve_bytes) / 1e6);
  s.vram_reserve_extra_mb = s3_parse_d(get("reserve_extra_mb", "256"));
  if (!std::isfinite(s.vram_reserve_extra_mb) || s.vram_reserve_extra_mb < 0 || s.vram_reserve_extra_mb > 16384)
    fail("VX_S3 reserve_extra_mb={}: 0 .. 16384 (MB kept free beside a deferred reserve)", s.vram_reserve_extra_mb);
  if ((s.vram_reserve_gb > 0 || s.dflash2_reserve_bytes > 0) && s.vram_reserve_extra_mb > 0)
    note += std::format("+ {:.0f} MB kept free for what is allocated after placement (s3:reserve_extra_mb). ", s.vram_reserve_extra_mb);
  const char* env_ag_opt = std::getenv("VX_S3_AUTO_GROW");
  const bool auto_grow_env_on = (!env_ag_opt || !*env_ag_opt || std::atoi(env_ag_opt) != 0);
  if (o.count("grow")) {
    s.grow_margin_mb = s3_parse_d(get("grow", "-1"));
  } else {
    s.grow_margin_mb = (auto_grow_env_on && !s.reproducible && e.cfg.sel.mode == kern::Mode::Default && !e.cfg.sel.verify) ? 64.0 : -1.0;
  }
  if (!std::isfinite(s.grow_margin_mb) || (s.grow_margin_mb != -1 && (s.grow_margin_mb < 0 || s.grow_margin_mb > 4096)))
    fail("VX_S3 grow={}: -1 (off) or 0 .. 4096 (MB kept free beside the deferred reserve once graphs are captured)", s.grow_margin_mb);
  if ((!e.first_stage || !e.last_stage) && s.grow_margin_mb >= 0 && s.grow_margin_mb < 32)
    s.grow_margin_mb = 32;
  if (s.grow_margin_mb >= 0)
    note += std::format("Grow after capture: VRAM beyond the deferred reserve + {:.0f} MB becomes empty dynamic slots (s3:grow). ", s.grow_margin_mb);
  // Q2 cold-expert skip (lossy opt-in): q2=8|7;q2_mask=FILE
  const bool q2_live_req = get("q2_live", "0") == "1";
  s.q2_rank = s3_parse_i(get("q2", q2_live_req ? "7" : "-1"));  // off by default, or rank 7 when q2_live=1
  s.q2_mask = get("q2_mask", "");
  // q2_diag=1 enables baseline calibration diagnostics on the Q2 skip path (same mask, provenance checks, and
  // s3_q2_skip_r7 registry entry as --opt-in q2-skip-r7; default mode only).
  const bool q2_diag = get("q2_diag", "0") == "1";
  if (q2_diag) {
    if (!q2_live_req && s.q2_rank != 7) fail("VX_S3 q2_diag=1: the diagnostic is rank 7 only (q2=7;q2_diag=1), got q2={}", s.q2_rank);
    if (q2_live_req && (s.q2_rank < 1 || s.q2_rank > e.D.n_used))
      fail("VX_S3 q2_diag=1 with q2_live=1: q2 must be 1..{}, got q2={}", e.D.n_used, s.q2_rank);
    if (e.cfg.sel.mode != kern::Mode::Default)
      fail("VX_S3 q2_diag=1: default mode only (exact and reproducible modes refuse the lossy ruler)");
    std::printf("s3: Q2 r7 diagnostic (ruler measurement only)\n");
    note += "Q2 r7 diagnostic (ruler measurement only). ";
  }
  // Rank 7 uses its dedicated lossy opt-in registry entry (s3_q2_skip_r7, --opt-in q2-skip-r7)
  if (s.q2_rank >= 0 && s.q2_rank != 8 && s.q2_rank != 7 && !(q2_diag && q2_live_req && s.q2_rank >= 1 && s.q2_rank <= e.D.n_used))
    fail("VX_S3 q2={}: rank 8 (--opt-in q2-skip-r8) or rank 7 (--opt-in q2-skip-r7)", s.q2_rank);
  // Tail skip (lossy, default-on in default mode as window mode, rank 8 on K>=10 models; off by default on K<=8). Exact
  // mode leaves it out (registry), the reproducible mode leaves the window form out (below); tail_skip=-1 turns it off
  s.tail_rank = s3_parse_i(get("tail_skip", e.D.n_used >= 10 ? "8" : "-1"));
  const int max_tail_rank = std::max(1, e.D.n_used - 1);
  if (s.tail_rank == 0 || s.tail_rank > max_tail_rank)
    fail("VX_S3 tail_skip={}: expected rank 1..{} (-1 = off)", s.tail_rank, max_tail_rank);
  const std::string tw = get("tail_where", "any");
  s.tail_where = tw == "any" ? 0 : tw == "ram" ? 1 : tw == "ssd" ? 2 : -1;
  if (s.tail_where < 0) fail("VX_S3 tail_where={}: any | ram | ssd", tw);
  if (s.tail_rank > 0 && s.tail_where != 0 && s.q2_mask.empty()) fail("VX_S3 tail_where={}: needs the SSD set (q2_mask=FILE)", tw);
  const std::string tm = get("tail_mode", "window");
  s.tail_mode = tm == "static" ? 0 : tm == "request" ? 1 : tm == "window" ? 2 : -1;
  if (s.tail_mode < 0) fail("VX_S3 tail_mode={}: static | request | window", tm);
  // Tail-defer (lossy opt-in): tail_defer=1;defer=D - compute tail-skipped cells and inject them D layers later
  if (get("tail_defer", "0") == "1") s.tail_defer = s3_parse_i(get("defer", "1"));
  if (s.tail_defer && (s.tail_defer < 1 || s.tail_defer > 4)) fail("VX_S3 defer={}: 1..4 layers", s.tail_defer);
  // defer_cpu=1 dispatches deferred tail-only non-VRAM experts to the background CPU queue (zero link bytes; implies defer_fetch=0),
  // capped at defer_cpu_max=N concurrent workers (0 = half the lane); defer_inj=src|dst selects source-layer injection
  // weights (default) vs. target-layer combine.
  s.defer_cpu = get("defer_cpu", "0") == "1";
  s.defer_fetch = get("defer_fetch", s.defer_cpu ? "0" : "1") == "1";
  s.defer_cpu_max = s3_parse_i(get("defer_cpu_max", "0"));
  if (get("defer_inj", "src") != "src" && get("defer_inj", "src") != "dst") fail("VX_S3 defer_inj={}: src | dst", get("defer_inj", "src"));
  s.defer_inj_src = get("defer_inj", "src") == "src";
  // defer_skip=S keeps tail-only experts with minimum rank >= S skipped while deferring ranks < S
  s.defer_skip = s3_parse_i(get("defer_skip", "0"));
  // Late join (lossy, default off): late=1;late_us=U;late_rank=R carries late CPU items into the next layer
  s.late_join = get("late", "0") == "1";
  s.late_us = s3_parse_d(get("late_us", "0"));
  if (!std::isfinite(s.late_us) || s.late_us < 0.0 || s.late_us > 1e6)
    fail("VX_S3 late_us={}: finite value in [0, 1e6] us required", s.late_us);
  s.late_rank = s3_parse_i(get("late_rank", "0"));
  s.defer_slots = s3_parse_i(get("defer_slots", "8"));
  s.defer_yield_us = s3_parse_d(get("defer_yield_us", "2000"));
  if (!std::isfinite(s.defer_yield_us) || s.defer_yield_us < 0.0 || s.defer_yield_us > 1e6)
    fail("VX_S3 defer_yield_us={}: finite value in [0, 1e6] us required", s.defer_yield_us);
  // Additional lossy pruning / sparsity options (opt-in via --opt-in p1-cache-route / p2-down-sparse / p3-layer-topk)
  s.p1_rank = s3_parse_i(get("p1", "-1"));      // p1=R: from rank R (e.g. 7)
  s.p1_delta = s3_parse_f(get("p1_delta", "0.5"));
  if (!std::isfinite(s.p1_delta) || s.p1_delta < 0.f || s.p1_delta > 1e6f)
    fail("VX_S3 p1_delta={}: finite value in [0, 1e6] required", s.p1_delta);
  s.p2_thr = s3_parse_f(get("p2", "0"));        // p2=THR: |h| threshold of a 32-neuron group
  if (!std::isfinite(s.p2_thr) || s.p2_thr < 0.f || s.p2_thr > 1e6f)
    fail("VX_S3 p2={}: finite value in [0, 1e6] required", s.p2_thr);
  if (o.count("topk") || o.count("layer_topk")) {
    const std::string lt_val = o.count("topk") ? get("topk", "") : get("layer_topk", "");
    const int total_L = e.n_model_layers > 0 ? e.n_model_layers : static_cast<int>(e.L.size());
    const int p3_start = (3 * total_L) / 4;
    int start_l = p3_start, cap_k = std::min(8, e.D.n_used);
    if (!o.count("topk") && (lt_val == "1" || lt_val == "auto")) {
      for (size_t l = 0; l < e.L.size(); ++l) {
        const int gl = e.cfg.layer_begin + static_cast<int>(l);
        s.layer_topk.push_back(static_cast<uint8_t>(gl >= start_l ? cap_k : e.D.n_used));
      }
    } else if (!o.count("topk") && std::sscanf(lt_val.c_str(), "%d:%d", &start_l, &cap_k) == 2) {
      cap_k = std::clamp(cap_k, 1, e.D.n_used);
      if (start_l != p3_start || cap_k != std::min(8, e.D.n_used)) {
        std::fprintf(stderr, "[s3] warning: layer_topk=%s differs from measured P3 gate arm (%d:%d); unmeasured configuration\n",
                     lt_val.c_str(), p3_start, std::min(8, e.D.n_used));
      }
      for (size_t l = 0; l < e.L.size(); ++l) {
        const int gl = e.cfg.layer_begin + static_cast<int>(l);
        s.layer_topk.push_back(static_cast<uint8_t>(gl >= start_l ? cap_k : e.D.n_used));
      }
    } else if (!lt_val.empty() && lt_val != "0") {
      std::ifstream f(lt_val);
      if (!f) fail("VX_S3 topk={}: cannot read", lt_val);
      std::vector<int> k(static_cast<size_t>(e.L.size()), -1);
      std::string line;
      while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        int l = -1, kk = -1;
        if (!(is >> l >> kk) || l < 0 || l >= static_cast<int>(k.size()) || kk < 1 || kk > e.D.n_used) fail("VX_S3 topk: bad line '{}'", line);
        k[static_cast<size_t>(l)] = kk;
      }
      for (size_t l = 0; l < k.size(); ++l) {
        if (k[l] < 0) fail("VX_S3 topk: layer {} missing", l);
        s.layer_topk.push_back(static_cast<uint8_t>(k[l]));
      }
    }
  }
  s.reproducible = get("repro", "0") == "1" || e.cfg.sel.mode == kern::Mode::Reproducible || e.cfg.sel.mode == kern::Mode::Exact;
  if (s.reproducible) {
    s.cpu.act_q8 = false;
    s.cpu.act_q8_fitq = false;
    s.cpu.act_q8_b32 = false;
  }
  if (offload::e2_q8_b32_on() &&
      (e.cfg.sel.mode != kern::Mode::Default || s.reproducible || !act_q8_opt_in)) {
    fail("s3: VX_CPU_Q8_B32 requires Default mode (non-reproducible) and --opt-in cpu-act-q8");
  }
  auto env_or = [](const char* name, const char* def) -> const char* {
    const char* v = std::getenv(name);
    return (v && *v) ? v : def;
  };
  s.tail_vram = s3_parse_i(get("tail_vram", env_or("VX_TAIL_VRAM", "0")));
  const std::string td_str = get("tail_depth", env_or("VX_TAIL_DEPTH", "-1"));
  s.tail_depth = s3_parse_i(td_str);
  if (s.tail_depth == 0 && !o.count("tail_depth") && (!std::getenv("VX_TAIL_DEPTH") || !*std::getenv("VX_TAIL_DEPTH") || std::string(std::getenv("VX_TAIL_DEPTH")) == "0"))
    s.tail_depth = -1;
  s.tail_depth_rank = s3_parse_i(get("tail_depth_rank", "5"));
  s.tail_depth_vram_rank = s3_parse_i(get("tail_depth_vram_rank", env_or("VX_TAIL_DEPTH_VRAM_RANK", "-1")));
  if (s.tail_depth_vram_rank > 0 && s.tail_depth < 0) s.tail_depth = 1;
  s.union_cap = s3_parse_i(get("union_cap", "-1"));
  s.mass_k = s3_parse_f(get("mass_k", "0"));
  s.route_tau = o.count("route_tau") ? s3_parse_f(o.at("route_tau")) : e.cfg.sel.route_tau;
  if (s.tail_depth < -1 || (s.tail_depth >= 0 && (s.tail_depth_rank < 1 || s.tail_depth_rank > e.D.n_used)))
    fail("VX_S3 tail_depth/tail_depth_rank: depth >= 0 (-1 off), rank 1..{}", e.D.n_used);
  if (s.union_cap < -1 || s.union_cap > e.D.n_expert)
    fail("VX_S3 union_cap={}: -1 off, 0..{} miss experts", s.union_cap, e.D.n_expert);
  if (!(s.mass_k >= 0.f && s.mass_k <= 1.f)) fail("VX_S3 mass_k={}: 0 off, mass in (0,1]", s.mass_k);
  if (!(s.route_tau >= 0.f && s.route_tau < 1.f)) fail("VX_S3 route_tau={}: 0 off, threshold in [0,1)", s.route_tau);
  // r4=1 builds 4-bit R4 gate/up copies for IQ3_S / IQ3_XXS (accelerates cpu_act=q8 int8 kernels; fp32 decode prefers raw
  // weights); r4=2 also includes IQ2_S. Off by default.
  s.r4 = get("r4", "0") == "1" || get("r4", "0") == "2";
  s.r4_iq2s = get("r4", "0") == "2";
  s.dn_cc = get("dn_cc", "0") == "1";  // chunk-contiguous down copies for the CPU lane (RAM budget room, like r4)
  // chunk geometry: nc=0 the 64-neuron chunks, nc=auto one chunk per CPU-lane worker, nc=micro 2x workers, nc=N N chunks per expert
  const std::string nc_str = o.count("cpu_nc") ? get("cpu_nc", "0") : get("nc", "0");
  const bool nc_explicit = o.count("cpu_nc") || o.count("nc");
  const char* env_nc = std::getenv("VX_CPU_NC");
  const bool has_env_nc = !nc_explicit && env_nc && *env_nc;
  s.cpu_nc = nc_str == "auto" ? -1 : (nc_str == "micro" ? -2 : s3_parse_i(nc_str));
  if (e.cfg.sel.mode == kern::Mode::Exact) s.cpu_nc = 0;
  else if (has_env_nc && !s.reproducible) {
    const std::string enc(env_nc);
    s.cpu_nc = enc == "auto" ? -1 : (enc == "micro" ? -2 : s3_parse_i(enc));
  } else if (!nc_explicit && s.cpu_nc == 0 && !s.reproducible) {
    const char* env_mc = std::getenv("VX_CPU_MICRO_CHUNK");
    const size_t nw = s.cpu.p_cpus.size() + (s.cpu.e_take_grade0 ? s.cpu.e_cpus.size() : 0);
    const bool even_ff_chunks = nw > 0 && (e.D.ff % 64 == 0) && ((static_cast<size_t>(e.D.ff / 64) % nw) == 0);
    const bool micro_on = (env_mc && *env_mc) ? (std::atoi(env_mc) != 0) : !even_ff_chunks;
    if (micro_on && nw >= 4) s.cpu_nc = -2;
    else if (nw == 5) s.cpu_nc = 5;
    else if (nw == 7 || (nw >= 11 && nw <= 16)) s.cpu_nc = -1;
  }
  if (o.count("load_threads")) s.load_threads = std::max(0, s3_parse_i(o.at("load_threads")));
  else if (e.cfg.load_threads_explicit && e.cfg.load_threads > 0) s.load_threads = e.cfg.load_threads;
  s.host_pin = get("host_pin", "auto") != "0";  // keep host window control thread off CPU lane worker cores
  // pool_node=card (the card's NUMA node) | N | off (default: first touch by the workers + the process policy)
  const char* env_xnuma_pool = std::getenv("VX_S3_CROSS_NUMA");
  const bool allow_xnuma_pool =
      o.count("cross_node") ? (get("cross_node", "0") != "0")
                            : (env_xnuma_pool && *env_xnuma_pool && std::atoi(env_xnuma_pool) > 0);
  if (o.count("pool_node") && o.at("pool_node") != "off") {
    s.pool_node = o.at("pool_node") == "card" ? std::max(-2, card_numa_node(e.cfg.device)) : s3_parse_i(o.at("pool_node"));
  } else if (!o.count("pool_node") && !allow_xnuma_pool) {
    const int cnode = card_numa_node(e.cfg.device);
    const bool worker_on_cnode = cnode >= 0 && std::any_of(s.cpu.p_cpus.begin(), s.cpu.p_cpus.end(),
                                                           [&](const platform::LogicalCpu& c) { return c.numa_node == cnode; });
    if (worker_on_cnode) s.pool_node = cnode;
  }
  if (s.pool_node >= 64) fail("VX_S3 pool_node={}: a NUMA node below 64", s.pool_node);
  if (s.cpu_nc < -2 || s.cpu_nc > offload::kMaxChunks) fail("VX_S3 cpu_nc={}: 0, auto (-1), micro (-2) or 1..{}", nc_str, offload::kMaxChunks);
  s.ram_budget_gb = s3_parse_d(get("ram_gb", e.cfg.expert_ram_gb >= 0 ? std::to_string(e.cfg.expert_ram_gb) : std::string("-1")));
  if (!std::isfinite(s.ram_budget_gb) || s.ram_budget_gb > 1e6)
    fail("VX_S3 ram_gb={}: finite value <= 1e6 GB required", s.ram_budget_gb);
  s.vram_budget_gb = s3_parse_d(get("vram_gb", e.cfg.expert_vram_gb >= 0 ? std::to_string(e.cfg.expert_vram_gb) : std::string("-1")));
  if (!std::isfinite(s.vram_budget_gb) || s.vram_budget_gb > 1e6)
    fail("VX_S3 vram_gb={}: finite value <= 1e6 GB required", s.vram_budget_gb);
  {
    int uma_mode = -1;
    if (const char* env_uma = std::getenv("VX_UMA_ZEROCOPY"); env_uma && *env_uma) {
      if (std::string(env_uma) == "auto") uma_mode = -1;
      else uma_mode = std::atoi(env_uma);
    }
    if (o.count("uma_zerocopy")) {
      const std::string uv = o.at("uma_zerocopy");
      uma_mode = (uv == "auto") ? -1 : s3_parse_i(uv);
    }
    bool dev_integrated = e.cfg.card_integrated;
    if (!dev_integrated) {
      int attr_int = 0;
      if (cudaDeviceGetAttribute(&attr_int, cudaDevAttrIntegrated, e.cfg.device) == cudaSuccess && attr_int != 0)
        dev_integrated = true;
    }
    s.uma_zerocopy = (uma_mode > 0) || (uma_mode < 0 && dev_integrated);
    if (s.uma_zerocopy && !o.count("vram_gb") && e.cfg.expert_vram_gb < 0) {
      s.vram_budget_gb = 0.0;
      note += "S3 UMA zero-copy: integrated/unified memory detected (0.00 GB duplicate VRAM expert cache). ";
    }
  }
  if (o.count("static_excl")) {
    const std::string se = o.at("static_excl");
    if (se != "auto" && se != "0" && se != "1") fail("VX_S3 static_excl={}: auto, 0 or 1", se);
    s.static_excl = (se == "auto") ? -1 : s3_parse_i(se);
  }
  {
    size_t phys_fb = 0, phys_tb = 0;
    (void)cudaMemGetInfo(&phys_fb, &phys_tb);
    const uint64_t sim_b = e.cfg.card.vram > 0 ? e.cfg.card.vram : gpu::sim_vram_bytes_for_device(0, phys_tb);
    const uint64_t eff_cap = (sim_b > 0 && phys_tb > 0 && sim_b + (64ull << 20) < phys_tb) ? sim_b : 0;
    s.vram_total_cap_bytes = eff_cap;
    const uint64_t stage_used = e.dev_bytes + e.cfg.loss_mtp_bytes + e.cfg.loss_workspace_bytes;
#if defined(_WIN32)
    (void)phys_fb;
    s.engine_dev_bytes = stage_used;
#else
    const size_t phys_used = phys_tb > phys_fb ? (phys_tb - phys_fb) : 0;
    s.engine_dev_bytes = (e.first_stage && e.last_stage) ? static_cast<uint64_t>(phys_used) : std::min<uint64_t>(phys_used, stage_used);
#endif
  }
  // Dynamic host RAM sizing: instead of assuming all experts fit in host RAM regardless of machine capacity (which caused
  // 16 GB card + 32 GB box was OOM-killed while loading, a 48 GB one only ran because --expert-ram-gb was given. The pool
  // now fits what the OS and this process's cgroup leave, minus a margin for what is allocated after it; an explicit
  // budget above that is reduced (said in the load report). Short of every expert, tier=auto turns the SSD tier on; with
  // tier=0 the static zone grows instead (the load says when even that does not fit VRAM + RAM).
  {
    const RamProbe rp = ram_probe();
    uint64_t total = 0;
    for (const auto& w : e.L) total += static_cast<uint64_t>(w.blob) * static_cast<uint64_t>(e.D.n_expert);
    const std::string tier_opt = get("tier", "auto");
    const uint64_t vram_cap = tier_opt != "1" ? tier::static_vram_cap_for_s3(e, s) : 0;
    const double avail_gb = static_cast<double>(rp.avail) / 1e9;
    const double margin_gb = o.count("ram_margin_gb") ? s3_parse_d(o.at("ram_margin_gb")) : platform::ram_margin_gb(avail_gb);
    if (!std::isfinite(margin_gb) || margin_gb < 0.0 || margin_gb > 1e6)
      fail("VX_S3 ram_margin_gb={}: finite value in [0, 1e6] GB required", margin_gb);
    double usable_gb = avail_gb - margin_gb;
#if defined(_WIN32)
    const double want_win_gb = s.ram_budget_gb >= 0 ? s.ram_budget_gb : static_cast<double>(total) / 1e9;
    if (tier_opt != "0" && want_win_gb > usable_gb) {
      const auto mi = platform::memory_info();
      const double commit_room_gb = mi.commit_avail > 0
                                        ? static_cast<double>(mi.commit_avail) / 1e9 - 4.0
                                        : (mi.commit_limit > (mi.total - rp.avail)
                                               ? static_cast<double>(mi.commit_limit - (mi.total - rp.avail)) / 1e9 - 4.0
                                               : usable_gb);
      usable_gb = std::max(usable_gb, std::min(0.62 * static_cast<double>(mi.total) / 1e9, commit_room_gb));
    }
#endif
    const uint64_t usable_b = usable_gb > 0 ? static_cast<uint64_t>(usable_gb * 1e9) : 0;
    const bool fits_vram_and_ram = tier_opt != "1" && (vram_cap >= total || usable_b >= total - vram_cap);
    const std::string from = rp.cg_limit ? std::format("cgroup {} limit {:.2f} GB, in use {:.2f} GB of which page cache {:.2f} GB; "
                                                       "MemAvailable {:.2f} GB", rp.cg_path, rp.cg_limit / 1e9, rp.cg_used / 1e9,
                                                       rp.cg_file / 1e9, rp.mem_available / 1e9)
                                         : std::format("MemAvailable {:.2f} GB", rp.mem_available / 1e9);
    constexpr double kMinPoolGb = 2.0;  // a tier's transient slots and a few residents per size class
    const double want_gb = s.ram_budget_gb >= 0 ? s.ram_budget_gb : static_cast<double>(total) / 1e9;
    if (tier_opt != "1" && s.ram_budget_gb < 0 && vram_cap >= total) {
      if (want_gb > usable_gb) s.ram_budget_gb = std::max(0.0, usable_gb);
      note += std::format("S3 RAM probe: {:.2f} GB available ({}): every expert ({:.2f} GB) fits the static VRAM zone (0.00 GB expert RAM pool needed). ",
                          avail_gb, from, static_cast<double>(total) / 1e9);
    } else if (tier_opt != "1" && s.ram_budget_gb < 0 && vram_cap < total && vram_cap >= (total * 3) / 4 &&
               usable_b >= total - vram_cap && usable_gb < static_cast<double>(total) / 1e9 + 30.0) {
      const double non_vram_gb = static_cast<double>(total - vram_cap) / 1e9;
      const double need_ram_gb = non_vram_gb + std::min(4.0, 0.10 * static_cast<double>(total) / 1e9);
      const double cap_ram_gb = std::min(usable_gb, std::max(need_ram_gb, usable_gb - 30.0));
      s.ram_budget_gb = std::max(0.0, cap_ram_gb);
      note += std::format("S3 RAM probe: {:.2f} GB available ({}), {:.2f} GB kept free: expert RAM pool {:.2f} GB by default "
                          "(experts {:.2f} GB; the static VRAM zone holds the rest, preserving host RAM for PLE). ",
                          avail_gb, from, margin_gb, s.ram_budget_gb, static_cast<double>(total) / 1e9);
    } else if (want_gb > usable_gb) {
      if (!fits_vram_and_ram && usable_gb < kMinPoolGb)
        fail("s3: not enough RAM for the expert pool: {:.2f} GB available to this process ({}), {:.2f} GB kept free, at least "
             "{:.1f} GB needed (the experts are {:.2f} GB; the rest would come from the SSD). Close other programs, raise the "
             "memory limit, or use a machine with more RAM.", avail_gb, from, margin_gb, kMinPoolGb, static_cast<double>(total) / 1e9);
      note += std::format("S3 RAM probe: {:.2f} GB available ({}), {:.2f} GB kept free: expert RAM pool {:.2f} GB {} (experts {:.2f} GB{}). ",
                          avail_gb, from, margin_gb, std::max(0.0, usable_gb),
                          s.ram_budget_gb >= 0 ? std::format("instead of the requested {:.2f} GB", s.ram_budget_gb) : std::string("by default"),
                          static_cast<double>(total) / 1e9,
                          (tier_opt == "0" || fits_vram_and_ram) ? "; the static VRAM zone holds the rest" : "; the SSD tier holds the rest");
      s.ram_budget_gb = std::max(0.0, usable_gb);
    } else if (s.ram_budget_gb < 0) {
      if ((s.r4 || s.dn_cc) && usable_gb > static_cast<double>(total) / 1e9 + 2.0)
        s.ram_budget_gb = std::min(usable_gb, static_cast<double>(total) / 1e9 + 46.0);
      note += std::format("S3 RAM probe: {:.2f} GB available ({}): every expert ({:.2f} GB) fits the RAM pool. ", avail_gb, from,
                          static_cast<double>(total) / 1e9);
    }
  }
  // exclusive VRAM / RAM placement and SSD prefetch (S5 tier only; see moe_stage.h)
  {
    // Exclusive VRAM/RAM partitioning: when host RAM is tight, D2H write-backs evict RAM residents to SSD and increase
    // SSD read churn; `auto` enables exclusive mode only when combined VRAM + RAM pools cover >= 90% of all experts,
    // while `excl=1` forces it on.
    const std::string x = get("excl", "0");  // default 0; auto / 1 opt-in via VX_S3 excl=...
    if (x != "auto" && x != "0" && x != "1") fail("VX_S3 excl={}: auto, 0 or 1", x);
    const std::string ge = get("gate_elide", "0");  // off by default unless tier auto-policy enables s3:gate_elide=1 (lossless)
    if (ge != "0" && ge != "1") fail("VX_S3 gate_elide={}: 0 or 1", ge);
    s.gate_elide = ge == "1";
    // Workspace lending (ws_lend): enabled by default when multi-GPU S7 optimization and prefill are active;
    // the residency it adds would change the paths of the reproducible / exact modes, so those leave it out (a note, not a failure)
    const std::string wl = get("ws_lend", (e.cfg.prefill_allowed && s7_opt_env()) ? "1" : "0");
    if (wl != "0" && wl != "1") fail("VX_S3 ws_lend={}: 0 or 1", wl);
    s.ws_lend = wl == "1";
    s.ws_fill_gb = s3_parse_d(get("ws_fill_gb", "-1"));
    if (!std::isfinite(s.ws_fill_gb) || (s.ws_fill_gb < 0.0 && s.ws_fill_gb != -1.0) || s.ws_fill_gb > 1e6)
      fail("VX_S3 ws_fill_gb={}: -1 (auto) or finite value in [0, 1e6] GB required", s.ws_fill_gb);
    if (s.ws_lend && (s.reproducible || e.cfg.sel.mode != kern::Mode::Default)) {
      s.ws_lend = false;
      note += "S3: ws_lend left out (default mode only: it changes the residency the reproducible / exact paths depend on). ";
    }
    s.excl = x == "auto" ? -1 : s3_parse_i(x);
    s.excl_zone = s3_parse_d(get("excl_zone", "2.0"));
    s.excl_seed = s3_parse_d(get("excl_seed", "0.05"));
    s.excl_wb = s3_parse_i(get("excl_wb", "192"));
    if (!(s.excl_zone > 0 && s.excl_zone <= 64) || !(s.excl_seed >= 0 && s.excl_seed <= 1) || s.excl_wb < 0 || s.excl_wb > 4096)
      fail("VX_S3 excl_zone={} (0..64], excl_seed={} [0,1], excl_wb={} [0,4096]", s.excl_zone, s.excl_seed, s.excl_wb);
    s.ssd_pf = s3_parse_i(get("ssd_pf", "0"));
    s.ssd_pf_d = s3_parse_i(get("ssd_pf_d", "1"));
    s.ssd_pf_top = s3_parse_i(get("ssd_pf_top", "12"));
    const std::string pp = get("ssd_pf_pred", "plain");
    if (pp != "plain" && pp != "meangate") fail("VX_S3 ssd_pf_pred={}: plain or meangate", pp);
    s.ssd_pf_plain = pp == "plain";
  }
  // Q2 live-set skip (lossy, default off unless enabled by low-residency 3-tier policy): q2=7;q2_live=1 instructs the
  // S5 SSD gate to omit SSD-only experts whose routed cells in the layer all have rank >= 7, and k_plan skips those
  // cells in place of a static mask (computing warm RAM/VRAM experts while skipping uncached low-rank SSD reads).
  // Because the skipped set depends on live residency and multi-row window routing (not batch-invariant), reproducible
  // mode retains the static q2_mask, and non-tier runs disable q2_live once tier activation is resolved.
  {
    const char* env_ql_raw = std::getenv("VX_Q2_LIVE");
    const std::string ql = o.count("q2_live") ? o.at("q2_live")
                         : (env_ql_raw && *env_ql_raw) ? std::string(env_ql_raw)
                         : std::string("0");
    int ql_val = -1;
    try {
      size_t pos = 0;
      ql_val = std::stoi(ql, &pos);
      if (pos != ql.size()) ql_val = -1;
    } catch (...) {
      ql_val = -1;
    }
    if (ql_val < 0 || (ql_val != 0 && ql_val != 1 && (ql_val < 1 || ql_val > e.D.n_used)))
      fail("VX_S3 q2_live={}: expected 0, 1, or rank 7..{}", ql, e.D.n_used);
    if (ql_val > 0) {
      const int want_rank = (ql_val == 1) ? (s.q2_rank > 0 ? s.q2_rank : 7) : ql_val;
      if (want_rank < 1 || want_rank > e.D.n_used || (want_rank < 7 && !q2_diag) || (want_rank >= 7 && q2_diag))
        fail("VX_S3 q2_live={}: rank {} requires 7..{} (not q2_diag; rank 1..6 requires q2_diag=1)", ql, want_rank, e.D.n_used);
      if (!s.gate_elide) {
        if (o.count("gate_elide") && o.at("gate_elide") == "0")
          fail("VX_S3 q2_live={} needs gate_elide=1 (cannot combine with explicit gate_elide=0)", ql);
        s.gate_elide = true;
      }
      if (s.reproducible) {
        note += s.q2_mask.empty() ? "Q2 live set off in the reproducible mode (it reads live residency); no q2_mask: Q2 off. "
                                  : "Q2 live set off in the reproducible mode (it reads live residency): the fixed mask (q2_mask) instead. ";
        if (s.q2_mask.empty()) s.q2_rank = -1;
      } else {
        s.q2_live = want_rank;
        s.q2_rank = -1;  // the fixed mask is not applied (it stays the reproducible mode's fallback)
      }
    }
  }
  // Off by default: lookahead predictor overhead outweighs saved misses unless PCIe link bandwidth is severely constrained
  const std::string pm = get("pred", o.count("learned") ? "learned" : "off");
  s.pred = pm == "off" ? offload::PredMode::Off : pm == "plain" ? offload::PredMode::Plain : pm == "learned" ? offload::PredMode::Learned
         : offload::PredMode::MeanGate;
  s.learned_file = get("learned", "");
  s.pred0 = get("pred0", "0") == "1";
  s.pred_side = get("pred_side", "0") == "1";
  if (s.pred_side && s.pred0) fail("VX_S3 pred_side=1 with pred0=1: the side stream path covers the FFN-time predictor only");
  std::string pfs = get("pf_slots", "0");
  if (pfs == "0") {
    if (const char* ep = std::getenv("VX_PF_SLOTS"))
      if (*ep && std::string(ep) != "0") pfs = ep;
  }
  int pfs_num = -1;
  if (pfs != "0" && pfs != "1" && pfs != "auto") {
    char* endp = nullptr;
    const long v = std::strtol(pfs.c_str(), &endp, 10);
    if (endp && *endp == '\0' && v >= 2 && v <= offload::kMaxPf) pfs_num = static_cast<int>(v);
    else fail("VX_S3 pf_slots={}: 0, 1, auto, or 2..{}", pfs, offload::kMaxPf);
  }
  s.pf_slots = pfs != "0";
  if (s.pf_slots) {
    const char* s_pt = std::getenv("VX_PF_SLOTS_TRANSIENT");
    const char* s_ps = std::getenv("VX_PF_SLOTS");
    const double thr_ap = pfs == "auto" ? s3_parse_d(get("pf_auto_gbps", "4.0")) : 0.0;
    if (!std::isfinite(thr_ap) || thr_ap < 0.0 || thr_ap > 1e6)
      fail("VX_S3 pf_auto_gbps={}: finite value in [0, 1e6] GB/s required", thr_ap);
    if (pfs_num >= 2 ||
        (pfs == "auto" && gpu::link_below_hyst(e.cfg.device, e.link_gbs, thr_ap, e.cfg.cached_h2d_gbs,
                                               e.cfg.card.pcie_gen, e.cfg.card.pcie_width)) ||
        (s_pt && *s_pt && std::atoi(s_pt) > 0) || (s_ps && *s_ps && std::string(s_ps) != "0")) {
      s.pred_side = true;
      if (s.pred == offload::PredMode::Off)
        s.pred = s.learned_file.empty() ? offload::PredMode::MeanGate : offload::PredMode::Learned;
    }
  }
  if (s.pf_slots && pfs != "auto" && (!s.pred_side || s.pred == offload::PredMode::Off))
    fail("VX_S3 pf_slots={} needs pred_side=1 and a predictor (pred=meangate / plain / learned)", pfs);
  // pf_slots=auto enables lookahead prefetching only on narrow PCIe links (<= pf_auto_gbps, e.g. PCIe Gen3 x4) where
  // saved link stalls exceed predictor overhead and host DRAM contention; on wider links (x8/x16) it disables the
  // predictor completely based on the load-time H2D bandwidth measurement (zero kernels, rings, or weight loads).
  if (pfs == "auto") {
    const double thr = s3_parse_d(get("pf_auto_gbps", "4.0"));
    if (!std::isfinite(thr) || thr < 0.0 || thr > 1e6)
      fail("VX_S3 pf_auto_gbps={}: finite value in [0, 1e6] GB/s required", thr);
    if (gpu::link_below_hyst(e.cfg.device, e.link_gbs, thr, e.cfg.cached_h2d_gbs,
                             e.cfg.card.pcie_gen, e.cfg.card.pcie_width)) {
      note += std::format("S3 pf_slots=auto: on (link {:.2f} GB/s <= {:.1f}). ", e.link_gbs, thr);
    } else {
      note += std::format("S3 pf_slots=auto: off (link {:.2f} GB/s > {:.1f}; the predictor is left out). ", e.link_gbs, thr);
      s.pf_slots = false, s.pred = offload::PredMode::Off, s.pred_side = false;
    }
  }
  // pred_noop (diagnostic, pf_slots): the predictor's prep / score / select kernels are launched but return at once - the
  // graph nodes and their dependencies stay, the work goes (splits the fixed cost into nodes vs compute). Timing only.
  s.pred_noop = s.pf_slots && get("pred_noop", "0") == "1";
  const std::string pol = get("policy", "waterfill");
  s.sched.policy = pol == "freetoken" ? offload::SplitPolicy::FreeToken : pol == "all-cpu" ? offload::SplitPolicy::AllCpu
                 : pol == "all-link" ? offload::SplitPolicy::AllLink : pol == "strata" ? offload::SplitPolicy::Strata
                 : offload::SplitPolicy::WaterFill;
  s.sched.g2_any = get("g2_any", "0") == "1";
  // Scheduler pricing & refill budget modes: price=util uses the utilization controller in every window (price=auto
  // uses marginal window-model prices for single-request execution); g2_budget=tail|idle selects tail vs. idle refill budgeting.
  s.sched.price_mode = get("price", "util") == "util" ? 0 : 1;
  s.sched.g2_budget_mode = get("g2_budget", "tail") == "tail" ? 0 : 1;
  s.sched.g2_hyst = s3_parse_d(get("g2_hyst", "1.25"));
  if (!std::isfinite(s.sched.g2_hyst) || s.sched.g2_hyst < 0.0 || s.sched.g2_hyst > 1e6)
    fail("VX_S3 g2_hyst={}: finite value in [0, 1e6] required", s.sched.g2_hyst);
  s.sched.split_model = get("split_model", "0") == "1";  // R-bucketed affine PCIe link + GPU overlap split model
  s.sched.pf_max = pfs_num >= 2 && !o.count("pf") ? pfs_num : s3_parse_i(get("pf", "4"));
  // Reserve victim slots for prefetches only when a predictor is active (unless pf_victims=1 is set explicitly),
  // avoiding unnecessary victim evictions per layer when pred=off.
  s.sched.pf_on = s.sched.pf_max > 0 && (s.pred != offload::PredMode::Off || get("pf_victims", "1") == "1");
  // Require dedicated prefetch ring slots (pf_slots=1 with pred_side=1) whenever lookahead prefetching is enabled,
  // because legacy victim-slot prefetching can pull an in-flight expert a second time through staging (pf_legacy=1 overrides).
  if (s.pred != offload::PredMode::Off && s.sched.pf_max > 0 && !s.pf_slots && get("pf_legacy", "0") != "1")
    fail("VX_S3 pred={} with pf={} needs pf_slots=1 (pred_side=1); the victim-slot prefetch pulls a copying expert twice "
         "- pf_legacy=1 keeps it for comparisons", pm, s.sched.pf_max);
  s.sched.g2_max = s3_parse_i(get("g2", "8"));
  if (s.sched.g2_max < 0 || s.sched.g2_max > (1 << 20))
    fail("VX_S3 g2={}: integer in [0, {}] required", s.sched.g2_max, 1 << 20);
  const double ram_gbs = s3_parse_d(get("ram_gbs", "0"));
  if (!std::isfinite(ram_gbs) || ram_gbs < 0.0 || ram_gbs > 1e6)
    fail("VX_S3 ram_gbs={}: finite value in [0, 1e6] GB/s required", ram_gbs);
  s.sched.ram_Bpus = ram_gbs * 1e3;
  s.sched.join_slack = s3_parse_d(get("join_slack", "2.0"));
  if (!std::isfinite(s.sched.join_slack) || s.sched.join_slack < 0.0 || s.sched.join_slack > 1e3)
    fail("VX_S3 join_slack={}: finite value in [0, 1e3] required", s.sched.join_slack);
  s.sched.join_floor_us = s3_parse_d(get("join_floor_us", "50"));
  if (!std::isfinite(s.sched.join_floor_us) || s.sched.join_floor_us < 0.0 || s.sched.join_floor_us > 1e6)
    fail("VX_S3 join_floor_us={}: finite value in [0, 1e6] us required", s.sched.join_floor_us);
  s.sched.land_credit_us = s3_parse_d(get("land_credit", "100"));
  if (!std::isfinite(s.sched.land_credit_us) || s.sched.land_credit_us < 0.0 || s.sched.land_credit_us > 1e6)
    fail("VX_S3 land_credit={}: finite value in [0, 1e6] us required", s.sched.land_credit_us);
  // Affine CPU chunk latency model T_cpu = L0 + rounds * c1 (replaces fixed per-row chunk estimate; affects CPU/link
  // miss split only, lossless). Coefficients can be supplied via tcpu_l0=US, tcpu_c1=US, or tcpu_table=PATH, and
  // otherwise default to online runtime measurement.
  s.sched.tcpu_model = get("tcpu_model", "1") == "1";
  if (o.count("tcpu_table")) {
    std::ifstream tf(o.at("tcpu_table"));
    if (!tf) fail("VX_S3 tcpu_table={}: cannot be read", o.at("tcpu_table"));
    for (std::string k; tf >> k;) {
      double v = 0;
      if (k[0] == '#') { std::getline(tf, k); continue; }
      if (!(tf >> v)) fail("VX_S3 tcpu_table={}: no value for {}", o.at("tcpu_table"), k);
      if (k == "l0_us") s.sched.tcpu_l0_us = v;
      else if (k == "c1_us") s.sched.tcpu_c1_us = v;
      else fail("VX_S3 tcpu_table={}: unknown key {}", o.at("tcpu_table"), k);
    }
  }
  if (o.count("tcpu_l0")) s.sched.tcpu_l0_us = s3_parse_d(o.at("tcpu_l0"));
  if (o.count("tcpu_c1")) s.sched.tcpu_c1_us = s3_parse_d(o.at("tcpu_c1"));
  if (!std::isfinite(s.sched.tcpu_l0_us) || (s.sched.tcpu_l0_us < 0.0 && s.sched.tcpu_l0_us != -1.0) || s.sched.tcpu_l0_us > 1e6)
    fail("VX_S3 tcpu_l0={}: -1 (auto) or finite value in [0, 1e6] us required", s.sched.tcpu_l0_us);
  if (!std::isfinite(s.sched.tcpu_c1_us) || (s.sched.tcpu_c1_us < 0.0 && s.sched.tcpu_c1_us != -1.0) || s.sched.tcpu_c1_us > 1e6)
    fail("VX_S3 tcpu_c1={}: -1 (auto) or finite value in [0, 1e6] us required", s.sched.tcpu_c1_us);
  // Tiered landing credit by VRAM capacity: GPUs with >= 24 GB use land_big (default 150 us), smaller GPUs use land_credit
  s.sched.land_table = get("land_table", "1") == "1";
  s.sched.land_credit_big_us = s3_parse_d(get("land_big", "150"));
  if (!std::isfinite(s.sched.land_credit_big_us) || s.sched.land_credit_big_us < 0.0 || s.sched.land_credit_big_us > 1e6)
    fail("VX_S3 land_big={}: finite value in [0, 1e6] us required", s.sched.land_credit_big_us);
  s.land_rec = s3_parse_i(get("land_rec", env_or("VX_LAND_REC", "0")));
  s.land_rec_p = s3_parse_d(get("land_rec_p", "0.25"));
  if (!std::isfinite(s.land_rec_p) || s.land_rec_p < 0.0 || s.land_rec_p > 1e6)
    fail("VX_S3 land_rec_p={}: finite value in [0, 1e6] required", s.land_rec_p);
  s.prior_floor = s3_parse_d(get("prior_floor", env_or("VX_PRIOR_FLOOR", "0")));
  if (!std::isfinite(s.prior_floor) || s.prior_floor < 0.0 || s.prior_floor > 1e6)
    fail("VX_S3 prior_floor={}: finite value in [0, 1e6] required", s.prior_floor);
  s.no_demand_land = get("demand_land", env_or("VX_DEMAND_LAND", "1")) == "0";
  s.cpu.sim_ram_gbs = s3_parse_d(get("sim_ram_gbs", "0"));
  if (!std::isfinite(s.cpu.sim_ram_gbs) || (s.cpu.sim_ram_gbs != 0.0 && (s.cpu.sim_ram_gbs < 0.01 || s.cpu.sim_ram_gbs > 1e6)))
    fail("VX_S3 sim_ram_gbs={}: 0 (off) or finite value in [0.01, 1e6] GB/s required", s.cpu.sim_ram_gbs);
  if (s.cpu.sim_ram_gbs > 0 && s.sched.ram_Bpus <= 0) s.sched.ram_Bpus = s.cpu.sim_ram_gbs * 1e3;
  if (const char* ew = std::getenv("VX_EWMA_INV")) {
    const double ev = std::atof(ew);
    if (std::isfinite(ev) && ev >= 1.0 && ev <= 1e9) s.p_use_ewma = 1.0 / ev;
  }
  if (o.count("ewma_inv")) {
    const double ev = s3_parse_d(o.at("ewma_inv"));
    if (!std::isfinite(ev) || ev < 1.0 || ev > 1e9)
      fail("VX_S3 ewma_inv={}: finite value in [1, 1e9] required", ev);
    s.p_use_ewma = 1.0 / ev;
  }
  s.g2_recent = get("g2_pick", "value") == "recent" ? 2 : 0;  // recent misses first in the g2 list (2 windows: defer_after)
  s.shadow_tail = !s.reproducible && get("shadow_tail", "1") != "0";
  s.shadow_margin_us = s3_parse_d(get("shadow_margin_us", "45.0"));
  if (!std::isfinite(s.shadow_margin_us) || s.shadow_margin_us < 0.0 || s.shadow_margin_us > 1e6)
    fail("VX_S3 shadow_margin_us={}: finite value in [0, 1e6] us required", s.shadow_margin_us);
  s.shadow_util_cap = s3_parse_d(get("shadow_util_cap", "0.65"));
  if (!std::isfinite(s.shadow_util_cap) || s.shadow_util_cap < 0.0 || s.shadow_util_cap > 1.0)
    fail("VX_S3 shadow_util_cap={}: finite value in [0, 1] required", s.shadow_util_cap);
  s.pull_ctas = e.cfg.pull_ctas;
  s.n_layers = static_cast<int>(e.L.size()), s.n_model_layers = e.mb.hp.n_layer, s.n_expert = e.D.n_expert, s.n_used = e.D.n_used, s.d_model = e.D.H, s.d_ff = e.D.ff;
  s.hc = e.D.HC, s.max_rows = e.cfg.max_rows;
  return s;
}

std::string stage_model_pop_cache_path(const Engine::Impl& e) {
  const char* auto_pop = std::getenv("VX_POP_AUTOCACHE");
  const char* no_pop = std::getenv("VX_NO_POP_CACHE");
  const bool auto_pop_on = (!auto_pop || !*auto_pop) ? true : (std::atoi(auto_pop) != 0);
  if (!auto_pop_on || (no_pop && *no_pop && std::atoi(no_pop) != 0) || e.L.empty() || e.D.n_expert <= 0) return {};
  uint64_t exp_total = 0;
  uint32_t fmt_mix = 0;
  for (size_t l = 0; l < e.L.size(); ++l) {
    exp_total += static_cast<uint64_t>(e.L[l].blob) * static_cast<uint64_t>(e.D.n_expert);
    fmt_mix = (fmt_mix * 131u) ^ static_cast<uint32_t>(e.L[l].t_gu) ^ (static_cast<uint32_t>(e.L[l].t_down) << 8);
  }
  const std::string seed = std::format("popv1|L{}+{}of{}|E{}u{}|H{}ff{}|B{}|F{:08x}",
                                       e.cfg.layer_begin, e.L.size(), e.n_model_layers,
                                       e.D.n_expert, e.D.n_used, e.D.H, e.D.ff, exp_total, fmt_mix);
  const std::string fp = serve::sha256_hex(seed.data(), seed.size()).substr(0, 16);
  const char* env_cd = std::getenv("VX_PROBE_CACHE_DIR");
  const std::filesystem::path dir = (env_cd && *env_cd) ? std::filesystem::path(env_cd) : platform::cache_dir();
  return (dir / ("pop-" + fp + ".txt")).string();
}

std::vector<double> load_auto_popularity_cache(const Engine::Impl& e, const std::string& cache_path) {
  std::vector<double> cnt;
  if (cache_path.empty() || e.L.empty() || e.D.n_expert <= 0) return cnt;
  std::ifstream f(cache_path);
  if (!f) return cnt;
  const int NL = static_cast<int>(e.L.size()), E = e.D.n_expert;
  int64_t ttl_sec = 30ll * 24ll * 3600ll;
  if (const char* env_ttl = std::getenv("VX_POP_CACHE_TTL_SEC"); env_ttl && *env_ttl) {
    ttl_sec = std::atoll(env_ttl);
  }
  cnt.assign(static_cast<size_t>(NL) * static_cast<size_t>(E), 0.0);
  bool any_positive = false;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    if (line[0] == '#') {
      if (line.rfind("# voltaxceed-ewma-pop ", 0) == 0) {
        std::istringstream hs(line.substr(22));
        std::string ver;
        int64_t saved_ts = 0;
        if ((hs >> ver >> saved_ts) && ver == "v1" && ttl_sec > 0 && saved_ts > 0) {
          const int64_t now_ts = std::chrono::duration_cast<std::chrono::seconds>(
                                     std::chrono::system_clock::now().time_since_epoch())
                                     .count();
          if (now_ts > saved_ts && (now_ts - saved_ts) > ttl_sec) return {};
        }
      }
      continue;
    }
    std::istringstream is(line);
    int l = -1, x = -1;
    double c = 0.0;
    if (!(is >> l >> x >> c) || l < 0 || l >= NL || x < 0 || x >= E || !std::isfinite(c) || c < 0.0) {
      return {};
    }
    cnt[static_cast<size_t>(l) * static_cast<size_t>(E) + static_cast<size_t>(x)] += c;
    if (c > 0.0) any_positive = true;
  }
  if (!any_positive) cnt.clear();
  return cnt;
}

std::vector<double> popularity(const Engine::Impl& e, const std::string& auto_pop_path = {}) {
  std::vector<double> cnt;
  if (e.cfg.popularity.empty()) {
    cnt = load_auto_popularity_cache(e, auto_pop_path);
    if (!cnt.empty()) return cnt;
    const char* no_pop = std::getenv("VX_NO_POP_CACHE");
    const bool pop_disabled = (no_pop && *no_pop && std::atoi(no_pop) != 0);
    if (!pop_disabled && !e.cfg.sel.require_batch_invariance && e.cfg.sel.mode == kern::Mode::Default &&
        !e.cfg.sel.verify && e.n_model_layers == offload::kQwen4DefaultPopLayers &&
        e.D.n_expert == offload::kQwen4DefaultPopExperts && !e.L.empty()) {
      const int NL = static_cast<int>(e.L.size()), E = e.D.n_expert;
      const int lb = std::max(0, e.cfg.layer_begin);
      if (lb + NL <= offload::kQwen4DefaultPopLayers) {
        cnt.resize(static_cast<size_t>(NL) * static_cast<size_t>(E), 0.0);
        for (int l = 0; l < NL; ++l)
          for (int x = 0; x < E; ++x)
            cnt[static_cast<size_t>(l) * static_cast<size_t>(E) + static_cast<size_t>(x)] =
                static_cast<double>(offload::kQwen4DefaultPop[lb + l][x]);
      }
    }
    return cnt;
  }
  const int NL = static_cast<int>(e.L.size()), E = e.D.n_expert;
  cnt.assign(static_cast<size_t>(NL) * E, 0.0);
  std::ifstream f(e.cfg.popularity);
  if (!f) fail("s3: cannot read popularity file {}", e.cfg.popularity);
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream is(line);
    int l, x;
    double c;
    if (!(is >> l >> x >> c) || !std::isfinite(c) || c < 0.0) fail("s3: {}: bad line '{}'", e.cfg.popularity, line);
    if (l < 0 || l >= NL || x < 0 || x >= E) fail("s3: {}: layer/expert out of range in '{}'", e.cfg.popularity, line);
    cnt[static_cast<size_t>(l) * E + x] += c;
  }
  return cnt;
}

double empirical_hit_rate(const Engine::Impl& e, double pop_window, double fv, const std::string& auto_pop_path = {}) {
  if (fv <= 0.0) return 0.0;
  if (fv >= 1.0) return 1.0;
  const bool has_embedded_qwen4_pop =
      (e.n_model_layers == offload::kQwen4DefaultPopLayers && e.D.n_expert == offload::kQwen4DefaultPopExperts &&
       !e.cfg.sel.require_batch_invariance && e.cfg.sel.mode == kern::Mode::Default && !e.cfg.sel.verify);
  if ((!e.cfg.popularity.empty() || !auto_pop_path.empty() || has_embedded_qwen4_pop) && !e.L.empty() && e.D.n_expert > 0 && e.D.n_used > 0) {
    const std::vector<double> pop = popularity(e, auto_pop_path);
    const int NL = static_cast<int>(e.L.size()), E = e.D.n_expert, NU = e.D.n_used;
    if (pop.size() == static_cast<size_t>(NL) * static_cast<size_t>(E)) {
      double windows = pop_window;
      if (windows <= 0.0) {
        for (int l = 0; l < NL; ++l) {
          double s = 0.0;
          for (int x = 0; x < E; ++x) s += pop[static_cast<size_t>(l) * static_cast<size_t>(E) + static_cast<size_t>(x)];
          windows = std::max(windows, s / static_cast<double>(NU));
        }
      }
      if (windows > 0.0) {
        std::vector<double> p_use(pop.size(), 0.0);
        double p_min = 1.0, p_max = 0.0, tot_mass = 0.0;
        uint64_t tot_bytes = 0;
        for (int l = 0; l < NL; ++l) {
          const uint64_t lb = e.L[static_cast<size_t>(l)].blob;
          tot_bytes += lb * static_cast<uint64_t>(E);
          for (int x = 0; x < E; ++x) {
            const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(E) + static_cast<size_t>(x);
            const double pu = std::min(1.0, pop[idx] / windows);
            p_use[idx] = pu;
            p_min = std::min(p_min, pu);
            p_max = std::max(p_max, pu);
            tot_mass += pu;
          }
        }
        if (tot_mass > 1e-9 && tot_bytes > 0 && p_max > p_min + 1e-6) {
          std::vector<size_t> order(p_use.size());
          std::iota(order.begin(), order.end(), 0);
          std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            if (p_use[a] != p_use[b]) return p_use[a] > p_use[b];
            return a < b;
          });
          const double budget_b = fv * static_cast<double>(tot_bytes);
          double acc_b = 0.0, res_mass = 0.0;
          for (size_t idx : order) {
            const size_t l = idx / static_cast<size_t>(E);
            const double b = static_cast<double>(e.L[l].blob);
            if (b <= 0.0) continue;
            if (acc_b + b <= budget_b) {
              acc_b += b;
              res_mass += p_use[idx];
            } else {
              const double frac = std::clamp((budget_b - acc_b) / b, 0.0, 1.0);
              res_mass += frac * p_use[idx];
              break;
            }
          }
          return std::clamp(res_mass / tot_mass, fv, 1.0);
        }
      }
    }
  }
  return plan::s3_window_hit_rate(fv);
}

bool parse_split_policy_token(const std::string& tok, offload::SplitPolicy& out) {
  if (tok == "waterfill") { out = offload::SplitPolicy::WaterFill; return true; }
  if (tok == "freetoken") { out = offload::SplitPolicy::FreeToken; return true; }
  if (tok == "all-cpu") { out = offload::SplitPolicy::AllCpu; return true; }
  if (tok == "all-link") { out = offload::SplitPolicy::AllLink; return true; }
  return false;
}

plan::CpuIsaClass to_plan_isa_class(offload::cpu::Isa isa) {
  switch (isa) {
    case offload::cpu::Isa::Scalar: return plan::CpuIsaClass::Scalar;
    case offload::cpu::Isa::Neon:
      return (offload::cpu::arm64_has_sdot() || offload::cpu::arm64_has_i8mm())
                 ? plan::CpuIsaClass::NeonDot
                 : plan::CpuIsaClass::NeonFp32;
    case offload::cpu::Isa::Avx2: return plan::CpuIsaClass::Avx2;
    case offload::cpu::Isa::Avx512: return plan::CpuIsaClass::Avx512;
  }
  return plan::CpuIsaClass::Avx2;
}

double per_worker_moe_compute_gbs(offload::cpu::Isa isa, bool act_q8) {
  return plan::per_worker_moe_compute_gbs(to_plan_isa_class(isa), act_q8);
}

struct AutoWinModel {
  enum class Regime : uint8_t { AllVram = 0, GpuDom = 1, MissServer = 2, MissDesktop = 3, SsdFast = 4, SsdSlow = 5 };

  double dense_bytes = 0.0;
  double active_exp_bytes = 0.0;
  int n_layers = 48;
  double fv = 0.0;
  double h_est = 0.0;
  double ssd_miss_frac = 0.0;
  double bw_hbm_gbs = 700.0;
  double bw_link_gbs = 12.0;
  double bw_ssd_gbs = 3.2;
  double eta_sock = 1.0;
  double bw_node_cap_gbs = 65.0;
  int n_w_nodes = 1;
  double worker_compute_gbs = 7.5;
  double ram_override_gbs = 0.0;
  std::vector<probe::MemBwMeasure> worker_curve;

  static const char* regime_name(Regime r) {
    switch (r) {
      case Regime::AllVram: return "V-ALL-VRAM";
      case Regime::GpuDom: return "VR-GPU-DOM";
      case Regime::MissServer: return "VR-MISS-SERVER";
      case Regime::MissDesktop: return "VR-MISS-DESKTOP";
      case Regime::SsdFast: return "VRS-SSD-FAST";
      case Regime::SsdSlow: return "VRS-SSD-SLOW";
    }
    return "VR-GPU-DOM";
  }

  double bw_cpu_for_w(int w) const {
    if (w <= 0) return 0.0;
    if (ram_override_gbs > 0.0) {
      if (!worker_curve.empty()) {
        const double bw_w = probe::interpolate_worker_bw_gbs(worker_curve, w, -1);
        const double bw_top = std::max(1e-3, worker_curve.back().read_gbs);
        return std::max(2.0, ram_override_gbs * std::clamp(bw_w / bw_top, 0.15, 1.25));
      }
      return ram_override_gbs;
    }
    const double raw = !worker_curve.empty() ? probe::interpolate_worker_bw_gbs(worker_curve, w, -1) : 0.0;
    return plan::stage_cpu_moe_lane_gbs(raw, w, n_w_nodes, bw_node_cap_gbs, worker_compute_gbs, eta_sock < 0.99);
  }

  double spec_chain_ms = 0.0;

  double eval_ms(Regime reg, int w, int g2, offload::SplitPolicy split = offload::SplitPolicy::WaterFill) const {
    const double eff_hbm = std::max(1.0, bw_hbm_gbs);
    const double nl = static_cast<double>(std::max(1, n_layers));
    const double t_dense_hbm = dense_bytes / (eff_hbm * 1e6) + 0.045 * nl;
    if (reg == Regime::AllVram || fv >= 0.98) {
      const double t_hit = active_exp_bytes / (eff_hbm * 1e6) + 0.015 * nl;
      return t_dense_hbm + t_hit + spec_chain_ms;
    }
    const bool ssd_reg = (reg == Regime::SsdFast || reg == Regime::SsdSlow);
    const double g2_gain = ssd_reg ? 0.0 : std::min(0.055, 0.0035 * static_cast<double>(std::max(0, g2)) * fv * (1.0 - fv) * 4.0);
    const double h_eff = std::clamp(h_est + g2_gain, 0.0, 0.995);
    const double t_hit_hbm = (h_eff * active_exp_bytes) / (eff_hbm * 1e6) + 0.028 * nl;
    const double miss_b = (1.0 - h_eff) * active_exp_bytes;
    const double bw_c = (split == offload::SplitPolicy::AllLink || w <= 0) ? 0.0 : bw_cpu_for_w(w);
    const double bw_l = (split == offload::SplitPolicy::AllCpu) ? 0.0 : bw_link_gbs;
    const double split_eff = (split == offload::SplitPolicy::FreeToken) ? 0.96 : 1.0;
    double t_miss_par = miss_b / (std::max(0.5, split_eff * (bw_c + bw_l)) * 1e6);
    if (ssd_reg) {
      const double bw_s = std::max(0.20, reg == Regime::SsdSlow ? std::min(bw_ssd_gbs, 0.65) : bw_ssd_gbs);
      const double t_ssd = (miss_b * std::max(0.05, ssd_miss_frac)) / (bw_s * 1e6);
      t_miss_par = std::max(t_miss_par, t_ssd);
    }
    double t_sync = 0.0;
    const double wd = static_cast<double>(std::max(0, w));
    switch (reg) {
      case Regime::AllVram: t_sync = 0.0; break;
      case Regime::GpuDom: t_sync = (0.022 + 0.0018 * wd) * nl * (1.0 - h_est); break;
      case Regime::MissServer: t_sync = (0.032 + 0.0022 * wd) * nl; break;
      case Regime::MissDesktop: t_sync = (0.028 + 0.0032 * wd) * nl; break;
      case Regime::SsdFast: t_sync = (0.065 + 0.0025 * wd) * nl; break;
      case Regime::SsdSlow: t_sync = (0.140 + 0.0030 * wd) * nl; break;
    }
    return t_dense_hbm + std::max(t_hit_hbm, t_miss_par) + t_sync + spec_chain_ms;
  }
};

void add_kernels(kern::Registry& reg) { offload::register_kernels(reg, offload::cpu::select_isa()), offload::apply_verdicts(reg, offload::cpu::select_isa()); }

// Until the CLI prints track reports (requested from S1): the S3 summary at process exit, and the CPU lane stopped there.
void report_and_stop(State* st) {
  if (!st || !st->stage || !st->materialized) return;
  (void)cudaSetDevice(st->device);
  offload::MoeStage& sg = *st->stage;
  sg.quiesce_for_unload();  // safely cancel any unjoined pre-launched window and flush deferred counters
  try {
    const auto r = sg.report();
    const double w = static_cast<double>(std::max<uint64_t>(1, r.windows));
    std::printf("s3: %llu windows; per window: misses %.1f (cpu items %.1f, link pulls %.1f), prefetch issued %.1f used %.1f, cpu sums %.1f, "
                "fallback chunks %.2f; exposed: join wait %.1f us, demand pull %.1f us, fallback %.1f us; exactly-once violations %llu; "
                "tree: pruned rows %.2f, misses read in place %.2f; skipped cells (Q2 / tail / P3) %.2f, P1 moved cells %.2f\n",
                static_cast<unsigned long long>(r.windows), r.misses / w, r.cpu_items / w, r.link_pulls / w, r.pf_issued / w, r.pf_hits / w,
                r.cpu_sums / w, r.fallback_chunks / w, r.wait_us / w, r.pull_us / w, r.fb_us / w, static_cast<unsigned long long>(r.sum_violations),
                r.pruned_rows / w, r.in_place / w, r.q2_skipped / w, r.p1_swapped / w);
    if (st->cfg.pf_slots)
      std::printf("s3 pf_slots per window: issued %.2f, used %.2f (joined while copying %.2f), promoted %.2f, unused %.2f, routed "
                  "but not started %.2f; prediction precision %.4f\n",
                  r.pf_issued / w, r.pf_hits / w, r.pf_joined / w, r.pf_promoted / w, r.pf_cancelled / w, r.pf_late / w,
                  r.pf_issued ? static_cast<double>(r.pf_hits + r.pf_late) / static_cast<double>(r.pf_issued) : 0.0);
    if (st->cfg.q2_live >= 0 && st->tier) {  // the harness check: the gate's held-back cells = k_plan's Q2 cells (pruned rows aside)
      const auto ts = st->tier->stats();
      std::printf("s3 Q2 live set (q2_live, rank >= %d): %llu SSD reads not made (%.2f per window); cells held back by the gate %llu, "
                  "skipped by k_plan (Q2) %llu (%.2f per window, %.3f %% of the routed cells), pruned %llu -> %s\n", st->cfg.q2_live,
                  static_cast<unsigned long long>(ts.q2_live), static_cast<double>(ts.q2_live) / w,
                  static_cast<unsigned long long>(ts.q2_live_cells), static_cast<unsigned long long>(r.policy_q2),
                  static_cast<double>(r.policy_q2) / w, r.policy_raw ? 100.0 * static_cast<double>(r.policy_q2) / static_cast<double>(r.policy_raw) : 0.0,
                  static_cast<unsigned long long>(r.policy_pruned),
                  ts.q2_live_cells == r.policy_q2 ? "same set" : r.policy_pruned ? "differ (the gate also counts pruned rows)" : "DIFFER");
    }
    if (st->cfg.tail_depth >= 0 || st->cfg.union_cap >= 0 || st->cfg.mass_k > 0.f)
      std::printf("s3 pruning: depth=%d rank=%d union_cap=%d mass_k=%.4f; skipped depth %.2f union %.2f mass %.2f cells/window (tail-family accounting)\n",
                  st->cfg.tail_depth, st->cfg.tail_depth_rank, st->cfg.union_cap, st->cfg.mass_k,
                  r.dyn_depth_skipped / w, r.dyn_union_skipped / w, r.dyn_mass_skipped / w);
    std::printf("s3 host per window: before_launch %.1f us, after_sync %.1f us, window (begin .. end) %.1f us\n", r.host_before_us / w,
                r.host_after_us / w, r.window_us / w);
    std::printf("s3 link per window (own GPU stamps): pull layers %.2f, pull issue (plan end -> first pull block) %.1f us/layer; "
                "prefetch copy layers %.2f, copy start (previous plan end -> first copy block) %.1f us/layer%s\n",
                r.pull_layers / w, r.pull_layers ? r.pull_issue_us / static_cast<double>(r.pull_layers) : 0.0, r.pf_layers / w,
                r.pf_layers ? r.pf_start_us / static_cast<double>(r.pf_layers) : 0.0,
                st->cfg.pred_noop ? "; pred_noop: the predictor kernels return at once" : "");
    if (st->cfg.defer_after)
      std::printf("s3 host per window, deferred after_sync rest (defer_after=1): %.1f us\n", r.host_after_def_us / w);
    if (st->cfg.host_ts)
      std::printf("s3 host parts per window: before_launch poll %.1f, g2 candidates %.1f, victims %.1f, patches + ctl %.1f us; "
                  "after_sync drains + disarm %.1f, landings + market end + refill %.1f, rest (values, scheduler) %.1f us\n",
                  r.hb_us[0] / w, r.hb_us[1] / w, r.hb_us[2] / w, r.hb_us[3] / w, r.ha_us[0] / w, r.ha_us[1] / w, r.ha_us[2] / w);
    if (st->cfg.pre_launch) {
      const double j = static_cast<double>(std::max<uint64_t>(1, r.pre_jobs));
      std::printf("s3 pre_launch: %llu jobs, %llu joins waited for the helper; per job: helper work %.1f us, refill wait %.1f us, join wait %.1f us\n",
                  static_cast<unsigned long long>(r.pre_jobs), static_cast<unsigned long long>(r.pre_late), r.pre_work_us / j, r.pre_refill_us / j,
                  r.pre_join_us / j);
    }
    if (st->cfg.diag)
      std::printf("s3 diag per window: plan %.1f us, shared expert gate/up + silu %.1f us, join %.1f us, fallback + assemble %.1f us, "
                  "shared down + combine %.1f us\n", r.plan_us / w, r.shared_us / w, r.join_us / w, r.fb_asm_us / w, r.down_us / w);
    if (st->cfg.diag)
      for (int k = 1; k < 4; ++k)
        for (int j = 0; j < 4; ++j)
          if (r.jb_n[k][j])
            std::printf("s3 diag join: cpu items %d%s link pulls %d%s: %.1f layers / window, wait %.1f us / layer (%.1f us / window), "
                        "GPU work before the join %.1f us / layer, fallback in %.1f %% of them\n", k, k == 3 ? "+" : "", j, j == 3 ? "+" : "",
                        r.jb_n[k][j] / w, r.jb_wait_us[k][j] / r.jb_n[k][j], r.jb_wait_us[k][j] / w, r.jb_ov_us[k][j] / r.jb_n[k][j],
                        100.0 * r.jb_late[k][j] / r.jb_n[k][j]);
    if (r.a6_lean_captured || r.a6_generic_captured)
      std::printf("s3 a6 route + plan launches captured: lean %llu (with the Tree prune view %llu), generic %llu\n",
                  static_cast<unsigned long long>(r.a6_lean_captured), static_cast<unsigned long long>(r.a6_lean_prune_captured),
                  static_cast<unsigned long long>(r.a6_generic_captured));
    if (st->cfg.plan_ts && r.rt_n)  // Fuse bit 1: phases [0] = the one batch of reads (+ duplicate check), [1] = pruning + live set
      std::printf("s3 route + plan (a6): the planning row block's route part %.1f us/layer (%llu layers); plan phases below: "
                  "duplicate = reads + duplicate check, source = pruning + live set\n", r.rt_us / static_cast<double>(r.rt_n),
                  static_cast<unsigned long long>(r.rt_n));
    if (st->cfg.plan_ts)
      for (int k = 0; k < 2; ++k)
        if (r.ph_n[k]) {
          const double n = static_cast<double>(r.ph_n[k]);
          std::printf("s3 plan phases (%s CPU items, %.0f layers): duplicate %.1f, source %.1f, cells+split %.1f, area %.1f, misses %.1f, "
                      "cells+x %.1f, drain_prepare %.1f, publish %.1f us/layer\n", k ? "with" : "no", n, r.ph_us[k][0] / n, r.ph_us[k][1] / n,
                      r.ph_us[k][2] / n, r.ph_us[k][3] / n, r.ph_us[k][4] / n, r.ph_us[k][5] / n, r.ph_us[k][6] / n, r.ph_us[k][7] / n);
        }
    if (st->cfg.tail_defer)
      std::printf("s3 tail-defer (delay %d layer(s)): per window deferred cells %.2f (computed in their layer %.2f), tail-only experts "
                  "copied %.2f / read in place %.2f; defer copies %.1f us (yields included); main waited for the defer stream %.1f us "
                  "(diag=1)\n", st->cfg.tail_defer, r.def_cells / w, r.def_inline / w, r.def_copied / w, r.def_inplace / w,
                  r.def_copy_us / w, r.def_wait_us / w);
    if (st->cfg.tail_defer && st->cfg.defer_cpu)
      std::printf("s3 tail-defer CPU queue: per window published %.2f, left skipped (no drained slot) %.2f, carried %.2f, cancelled "
                  "(not done by the target layer) %.2f\n", r.dq_pub / w, r.dq_busy / w, r.dq_done / w, r.dq_cancel / w);
    if (st->cfg.late_join)
      std::printf("s3 late join: per window CPU items left to the next layer %.2f; there, their cells carried %.2f / dropped "
                  "(not done) %.2f\n", r.late_items / w, r.late_done / w, r.late_drop / w);
    if (st->cfg.miss_ranks) {
      std::string cells, exps;
      for (int k = 0; k < st->cfg.n_used && k < 16; ++k)
        cells += std::format(" {:.2f}", r.mr_cells[k] / w), exps += std::format(" {:.2f}", r.mr_exp[k] / w);
      std::printf("s3 miss ranks per window (rank 0..%d): miss cells%s; miss experts by smallest rank%s\n", st->cfg.n_used - 1,
                  cells.c_str(), exps.c_str());
    }
    std::printf("s3 status: %s\n", sg.status().c_str());
    std::fflush(stdout);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "s3: shutdown report skipped: %s\n", e.what());
  } catch (...) {
    std::fprintf(stderr, "s3: shutdown report skipped (unknown error)\n");
  }
  try { sg.sleep(true); } catch (...) {}
  try { sg.stop_lane(); } catch (...) {}
}

void at_exit() {
  try {
    std::vector<State*> snap;
    {
      std::lock_guard<std::mutex> lk(g_states_mu);
      snap.reserve(g_states.size());
      for (const auto& [_, st] : g_states) snap.push_back(st);
    }
    for (size_t i = 0; i < snap.size(); ++i) {
      if (snap.size() > 1) std::printf("s3 engine %zu of %zu (S7 pipeline stage):\n", i + 1, snap.size());
      try { report_and_stop(snap[i]); } catch (...) {}
    }
  } catch (...) {}
}

void begin_close(Engine::Impl& e) {
  State* s = state_of(e);
  if (s && s->tier) s->tier->begin_close();  // published SSD requests still receive their ACKs
}

exec::DrainState drain(Engine::Impl& e) {
  State* s = state_of(e);
  if (!s || !s->stage) return exec::DrainState::Complete;
  // The coordinator has already observed e.st complete. S4 can also publish S3
  // decode work on its own streams; inspect its actual reader completion first.
  for (const Track* t : e.active) {
    if (std::string(t->name) != "s4") continue;
    if (!t->drain) return exec::DrainState::Missing;
    const auto state = t->drain(e);
    if (state != exec::DrainState::Complete) return state;
  }
  const auto side = s->stage->poll_side();
  if (side != exec::DrainState::Complete) return side;
  s->stage->drain_cpu_after_sync(s->cfg.drain_timeout_ms);
  if (!s->tier) return exec::DrainState::Complete;
  // Engine submissions/main stream and S3 side/CPU readers are already drained.
  // S5 keeps servicing outstanding ACKs until its actual transport snapshot is
  // empty. Use that published epoch/head, including a load-only failed start.
  const auto snapshot = s->tier->drain_snapshot();
  if (snapshot.service_stalled) return exec::DrainState::Failed;
  if (!snapshot.closing) return exec::DrainState::Missing;
  if (!snapshot.io_empty()) return exec::DrainState::Pending;
  return s->tier->try_join_drained(snapshot.epoch, snapshot.gate_head)
      ? exec::DrainState::Complete : exec::DrainState::Pending;
}

// Requires the S1 Track::on_unload hook and drain-before-unload contract. No engine-owned allocations are freed here.
void unload(Engine::Impl& e) {
  std::unique_ptr<State> state;
  {
    std::lock_guard<std::mutex> lk(g_states_mu);
    for (size_t i = 0; i < g_states.size(); ++i) {
      if (g_states[i].first != &e) continue;
      state.reset(g_states[i].second);
      if (g_last == state.get()) g_last = nullptr;
      g_states.erase(g_states.begin() + static_cast<std::ptrdiff_t>(i));
      break;
    }
  }
  if (!state) return;
  e.slot_lend_cb = nullptr;
  e.slot_is_lent.clear();
  e.slot_lent_bytes_cur = 0;
  e.kv_pool.reclaim_lent_cb = nullptr;
  e.kv_pool.clear_lent_tail();
  std::printf("s3 (engine unloaded):\n");
  report_and_stop(state.get());
  e.ram_pool = nullptr;
  e.ram_pool_dev = nullptr;
  e.ram_pool_size = 0;
  e.ram_registered = false;
}

std::unique_ptr<State> prepare_state(Engine::Impl& e, bool deferred) {
  const auto o = parse_opts(e);
  if (o.count("off") && o.at("off") != "0" && o.at("off") != "false") return {};
  if (state_of(e)) fail("s3: engine already has a placed state (unload before placing again)");
  auto owned_state = std::make_unique<State>();
  State& s = *owned_state;
  s.device = e.cfg.device;
  s.plan_deferred = deferred;
  std::string cpu_note;
  s.cfg = config(e, o, cpu_note);
  s.cfg.global_layer_begin = e.cfg.layer_begin;
  if (e.cfg.popularity.empty() && !s.cfg.reproducible &&
      e.cfg.sel.mode == kern::Mode::Default && !e.cfg.sel.verify) {
    s.cfg.auto_pop_cache_path = stage_model_pop_cache_path(e);
  }
  if (stage_cpu_isolate_on() && (!s.cfg.cpu.p_cpus.empty() || !s.cfg.cpu.e_cpus.empty())) {
    const auto ci_claim = platform::cpu_info();
    const std::vector<int> mask_claim = process_cpus();
    auto in_mask_c = [&](int id) { return mask_claim.empty() || std::find(mask_claim.begin(), mask_claim.end(), id) != mask_claim.end(); };
    std::vector<std::pair<int, int>> claimed_cores;
    std::vector<int> w_nodes_claim;
    for (const auto* vec : {&s.cfg.cpu.p_cpus, &s.cfg.cpu.e_cpus}) {
      for (const auto& c : *vec) {
        if (std::find(claimed_cores.begin(), claimed_cores.end(), std::make_pair(c.package, c.core)) == claimed_cores.end())
          claimed_cores.push_back({c.package, c.core});
        if (c.numa_node >= 0 && std::find(w_nodes_claim.begin(), w_nodes_claim.end(), c.numa_node) == w_nodes_claim.end())
          w_nodes_claim.push_back(c.numa_node);
      }
    }
    const int node_cnt_c = o.count("node_cnt") ? std::max(1, s3_parse_i(o.at("node_cnt"))) : 1;
    const int pkg_cnt_c = o.count("pkg_cnt") ? std::max(1, s3_parse_i(o.at("pkg_cnt"))) : 1;
    const int share_cnt_c = std::max(node_cnt_c, pkg_cnt_c);
    std::lock_guard<std::mutex> lk(g_stage_cpus_mu);
    for (const auto& c : ci_claim.cpus) {
      if (std::find(claimed_cores.begin(), claimed_cores.end(), std::make_pair(c.package, c.core)) != claimed_cores.end()) {
        if (g_stage_claimed_cpus.insert(c.id).second) s.claimed_cpus.push_back(c.id);
      }
    }
    for (int nd : w_nodes_claim) {
      size_t rem_unclaimed = 0;
      std::vector<std::pair<int, int>> rem_cores;
      for (const auto& c : ci_claim.cpus) {
        if (c.numa_node != nd || c.kind == platform::CoreKind::Efficiency || !in_mask_c(c.id)) continue;
        if (g_stage_claimed_cpus.count(c.id) != 0) continue;
        if (std::find(rem_cores.begin(), rem_cores.end(), std::make_pair(c.package, c.core)) == rem_cores.end()) {
          rem_cores.push_back({c.package, c.core});
          ++rem_unclaimed;
        }
      }
      // Mark node claimed unless multi-stage sharing (`share_cnt_c >= 2`) leaves >= 3 unclaimed cores for peer stages
      if (share_cnt_c == 1 || rem_unclaimed < 3) {
        ++g_stage_claimed_nodes[nd];
        s.claimed_nodes.push_back(nd);
      }
    }
  }
  const int auto_pol = o.count("auto_policy") ? s3_parse_i(o.at("auto_policy"))
                     : (std::getenv("VX_AUTO_POLICY") && *std::getenv("VX_AUTO_POLICY")) ? std::atoi(std::getenv("VX_AUTO_POLICY"))
                     : (e.cfg.sel.mode == kern::Mode::Default && !e.cfg.sel.verify && !s.cfg.reproducible) ? 2 : 0;
  const bool auto_pol_ok = auto_pol > 0 && e.cfg.sel.mode == kern::Mode::Default && !s.cfg.reproducible && !e.cfg.sel.verify;
  if ((!e.first_stage || !e.last_stage) && !s.plan_deferred && !o.count("q2")) s.cfg.q2_rank = -1;
  double bw_cpu_stage = s.cfg.sched.ram_Bpus > 0 ? s.cfg.sched.ram_Bpus * 1e-3 : 50.0;
  bool tier_lbw_spin_stage = false;
  bool td_r6_auto_selected = false;
  std::string ap_hdr;
  if (auto_pol_ok) {
    VX_CK(cudaSetDevice(e.cfg.device));
    uint64_t exp_total = 0;
    for (const auto& w : e.L) exp_total += static_cast<uint64_t>(w.blob) * static_cast<uint64_t>(e.D.n_expert);
    size_t free_vram = 0, total_vram = 0;
    VX_CK(cudaMemGetInfo(&free_vram, &total_vram));
#if defined(_WIN32)
    if (s.cfg.vram_total_cap_bytes == 0 && total_vram > 0) {
      int tcc = 0;
      (void)cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, e.cfg.device);
      if (!tcc) {
        const size_t wddm_proc_cap = ::vx::gpu::wddm_proc_cap_bytes(total_vram, false);
        const size_t cap_left = wddm_proc_cap > s.cfg.engine_dev_bytes ? static_cast<size_t>(wddm_proc_cap - s.cfg.engine_dev_bytes) : 0;
        free_vram = std::min(free_vram, cap_left);
      }
    }
#endif
    if (s.cfg.vram_total_cap_bytes > 0 && s.cfg.vram_total_cap_bytes < total_vram) {
      total_vram = s.cfg.vram_total_cap_bytes;
      free_vram = std::min(free_vram, s.cfg.vram_total_cap_bytes > s.cfg.engine_dev_bytes
                                          ? static_cast<size_t>(s.cfg.vram_total_cap_bytes - s.cfg.engine_dev_bytes)
                                          : 0);
    }
    const bool will_tier = tier::wanted_for_s3(e, o, s.cfg);
    const std::string drain_opt_ap = o.count("drain") ? o.at("drain") : std::string("auto");
    const bool drain_pp_ap = e.cfg.layer_begin != 0 || e.cfg.layer_end >= 0;
    const bool will_drain = drain_opt_ap == "1" || (drain_opt_ap == "auto" && (will_tier || (!s7_opt_env() && drain_pp_ap)));
    const bool single_stage = e.first_stage && e.last_stage;
    if (!o.count("price")) s.cfg.sched.price_mode = 1;
    if (!o.count("g2_budget")) s.cfg.sched.g2_budget_mode = 1;
    if (!o.count("g2_yield")) s.cfg.g2_yield = true;
    if (!o.count("gate_elide")) s.cfg.gate_elide = true;
    if (!o.count("shared_at")) s.cfg.shared_at = 2;
    if (!o.count("wake")) s.cfg.cpu.wake = true;
    if (!o.count("split_model")) s.cfg.sched.split_model = true;
    if (!o.count("g2_pick")) s.cfg.g2_recent = 2;
    if (!o.count("g2_any")) s.cfg.sched.g2_any = true;
    if (!o.count("a6")) s.cfg.a6 = 63;
    if (!o.count("band_order")) s.cfg.a6 |= 64;
    if (!will_tier) {
      const char* env_ag_ap = std::getenv("VX_S3_AUTO_GROW");
      const bool auto_grow_ap_on = (!env_ag_ap || !*env_ag_ap || std::atoi(env_ag_ap) != 0);
      const char* env_grow_multi = std::getenv("VX_AUTO_GROW_MULTI");
      const bool auto_grow_multi = !env_grow_multi || !*env_grow_multi || std::atoi(env_grow_multi) != 0;
      if (s.cfg.uma_zerocopy || !auto_grow_ap_on) {
        if (!o.count("grow")) s.cfg.grow_margin_mb = -1.0;
      } else {
        if (!o.count("grow")) s.cfg.grow_margin_mb = !single_stage ? (auto_grow_multi ? 192.0 : 128.0) : ((total_vram <= (18ULL << 30)) ? 64.0 : 32.0);
      }
      if (!o.count("pf_victims")) s.cfg.sched.pf_on = s.cfg.sched.pf_max > 0 && s.cfg.pred != offload::PredMode::Off;
      if (!o.count("defer_after") && single_stage && !s.cfg.uma_zerocopy) s.cfg.defer_after = true;
      if (!o.count("pre_launch") && single_stage && s.cfg.defer_after && !will_drain && s.cfg.p1_rank < 0) s.cfg.pre_launch = 3;
    }
    const bool pf_promo_on = [] {
      const char* s_pt = std::getenv("VX_PF_SLOTS_TRANSIENT");
      return (s_pt && *s_pt) ? (std::atoi(s_pt) == 0) : false;
    }();
    if (s.cfg.uma_zerocopy && !o.count("ws_lend")) {
      s.cfg.ws_lend = false;
    } else if (s.cfg.ws_lend && !o.count("ws_lend") &&
        (will_tier || (s.cfg.pf_slots && pf_promo_on) || (s.cfg.pre_launch && (s.cfg.p1_rank >= 0 || will_drain)))) {
      s.cfg.ws_lend = false;
    } else if (!will_tier && !o.count("ws_lend") && !(s.cfg.pf_slots && pf_promo_on) &&
               !(s.cfg.pre_launch && (s.cfg.p1_rank >= 0 || will_drain))) {
      s.cfg.ws_lend = true;
    }
    const double defer_b = (s.plan_deferred && !e.cfg.spec_stage) ? static_cast<double>(e.cfg.loss_mtp_bytes + e.cfg.loss_workspace_bytes) : 0.0;
    const double d2_res_b = static_cast<double>(s.cfg.dflash2_reserve_bytes);
    const double res_b = s.cfg.vram_reserve_gb * 1e9 + d2_res_b +
                         ((s.cfg.vram_reserve_gb > 0 || s.cfg.dflash2_reserve_bytes > 0) ? s.cfg.vram_reserve_extra_mb * 1e6 : defer_b) + 256e6;
    const double lend_b = (s.cfg.ws_lend && s.cfg.vram_reserve_gb > 0) ? 0.90 * s.cfg.vram_reserve_gb * 1e9 : 0.0;
    const double vram_exp_b = s.cfg.vram_budget_gb >= 0
        ? std::min(s.cfg.vram_budget_gb * 1e9, std::max(0.0, static_cast<double>(free_vram) - res_b + lend_b))
        : std::max(0.0, static_cast<double>(free_vram) - res_b + lend_b);
    const double fv = (s.cfg.uma_zerocopy && !will_tier)
        ? 1.0
        : (exp_total > 0 ? std::clamp(vram_exp_b / static_cast<double>(exp_total), 0.0, 1.0) : 0.0);
    const char* env_npf = std::getenv("VX_AUTO_NARROW_PF");
    const bool auto_npf = env_npf && *env_npf && std::atoi(env_npf) != 0;
    if (auto_npf && !will_tier && !s.cfg.reproducible && !o.count("pf_slots") &&
        (!std::getenv("VX_PF_SLOTS") || !*std::getenv("VX_PF_SLOTS")) &&
        gpu::link_below_hyst(e.cfg.device, e.link_gbs, 4.0, e.cfg.cached_h2d_gbs,
                             e.cfg.card.pcie_gen, e.cfg.card.pcie_width) &&
        fv < 0.90) {
      s.cfg.pf_slots = true;
      s.cfg.pred_side = true;
      if (!o.count("pf")) s.cfg.sched.pf_max = 8;
      if (s.cfg.pred == offload::PredMode::Off)
        s.cfg.pred = s.cfg.learned_file.empty() ? offload::PredMode::MeanGate : offload::PredMode::Learned;
      s.cfg.sched.pf_on = s.cfg.sched.pf_max > 0;
      if (!o.count("ws_lend") && pf_promo_on) s.cfg.ws_lend = false;
    }
    const kern::Entry* act_e = e.pick("moe_cpu_act", kern::kAnyFormat, 1);
    const bool reg_act_q8 = act_e && act_e->impl == "cpu-act-q8" && offload::host_cpu_has_avx2() &&
                            !s.cfg.reproducible && e.cfg.sel.mode == kern::Mode::Default &&
                            !e.cfg.sel.has_disable("cpu-act-q8") &&
                            !e.cfg.sel.has_disable("s3", false);
    const bool act_q8_opt_in = e.cfg.sel.has_opt_in("cpu-act-q8") &&
                               !e.cfg.sel.has_disable("cpu-act-q8") &&
                               !e.cfg.sel.has_disable("s3", false);
    s.cfg.cpu.act_q8_b32 = offload::e2_q8_b32_on() && e.cfg.sel.has_opt_in("cpu-act-q8") && reg_act_q8;
    bool any_e2_q8_layer = false;
    bool any_fitq_q8_layer = false;
    for (const auto& w : e.L) {
      const uint32_t bt = static_cast<uint32_t>(kern::lane::base(static_cast<int>(w.t_gu)));
      if (offload::e2_q8_gu(bt, s.cfg.cpu.act_q8_nl3, s.cfg.cpu.act_q8_b32) && offload::e2_q8_dn(w.t_down)) {
        any_e2_q8_layer = true;
      }
      if (offload::fitq_q8_layer(bt, w.t_down, e.D.H)) {
        any_fitq_q8_layer = true;
      }
    }
    const char* env_q8_act = std::getenv("VX_Q8_AUTO_ACT_Q8");
    const bool q8_auto_act = env_q8_act && *env_q8_act && std::atoi(env_q8_act) > 0;
    if (q8_auto_act && (e.cfg.sel.mode != kern::Mode::Default || s.cfg.reproducible || !act_q8_opt_in)) {
      fail("s3: VX_Q8_AUTO_ACT_Q8=1 requires Default mode (non-reproducible) and --opt-in cpu-act-q8");
    }
    const bool act_q8_auto_regime =
        will_tier || q8_auto_act || (total_vram > 0 && total_vram <= (20ULL << 30)) ||
        gpu::link_below_hyst(e.cfg.device, e.link_gbs, 4.5, e.cfg.cached_h2d_gbs,
                             e.cfg.card.pcie_gen, e.cfg.card.pcie_width);
    const bool has_cpu_act = o.count("cpu_act") != 0;
    const bool explicit_q8 = has_cpu_act && (o.at("cpu_act") == "q8");
    const auto act_pol = offload::resolve_cpu_act_q8(
        has_cpu_act, explicit_q8, reg_act_q8, any_e2_q8_layer, any_fitq_q8_layer,
        fv, act_q8_auto_regime, act_q8_opt_in);
    s.cfg.cpu.act_q8 = act_pol.e2;
    s.cfg.cpu.act_q8_fitq = act_pol.fitq;
    if (!will_tier && fv < 0.98) {
      const RamProbe rp_ap = ram_probe();
      const double avail_ap_gb = static_cast<double>(rp_ap.avail) / 1e9;
      const double margin_ap_gb = o.count("ram_margin_gb") ? s3_parse_d(o.at("ram_margin_gb")) : platform::ram_margin_gb(avail_ap_gb);
      if (!std::isfinite(margin_ap_gb) || margin_ap_gb < 0.0 || margin_ap_gb > 1e6)
        fail("VX_S3 ram_margin_gb={}: finite value in [0, 1e6] GB required", margin_ap_gb);
      const double usable_ap_gb = avail_ap_gb - margin_ap_gb;
      const double exp_tot_gb = static_cast<double>(exp_total) / 1e9;
      const double stage_layer_frac = e.n_model_layers > 0
          ? std::clamp(static_cast<double>(e.L.size()) / static_cast<double>(e.n_model_layers), 0.05, 1.0)
          : 1.0;
      const double model_exp_tot_gb = single_stage ? exp_tot_gb : (exp_tot_gb / stage_layer_frac);
      double down_tot_gb = 0.0;
      for (const auto& w : e.L) down_tot_gb += static_cast<double>(w.slab_down) * static_cast<double>(e.D.n_expert) / 1e9;
      const double dn_cc_extra_gb = std::max(8.0 * stage_layer_frac, down_tot_gb + 1.0 * stage_layer_frac);
      const double req_usable_gb = single_stage ? (exp_tot_gb + 0.5) : (model_exp_tot_gb + 10.0);
      if (usable_ap_gb > req_usable_gb && (s.cfg.ram_budget_gb < 0 || s.cfg.ram_budget_gb >= exp_tot_gb + 0.5 * stage_layer_frac)) {
        if (!o.count("dn_cc")) s.cfg.dn_cc = true;
        if (s.cfg.ram_budget_gb < 0) s.cfg.ram_budget_gb = std::min(usable_ap_gb, exp_tot_gb + dn_cc_extra_gb);
      }
    }
    const bool p3_opted_in = e.cfg.sel.has_opt_in("p3-layer-topk");
    if (p3_opted_in && !will_tier && fv < 0.95 && !o.count("topk") && !o.count("layer_topk") && s.cfg.layer_topk.empty() && e.D.n_used > 8 &&
        !e.cfg.sel.has_disable("p3-layer-topk") &&
        !e.cfg.sel.has_disable("s3", false)) {
      const int total_L = e.n_model_layers > 0 ? e.n_model_layers : static_cast<int>(e.L.size());
      const int p3_start = (3 * total_L) / 4;
      bool any_k8 = false;
      std::vector<uint8_t> ltk(e.L.size(), static_cast<uint8_t>(e.D.n_used));
      for (size_t l = 0; l < e.L.size(); ++l) {
        const int gl = s.cfg.global_layer_begin + static_cast<int>(l);
        if (gl >= p3_start) {
          ltk[l] = static_cast<uint8_t>(std::min(8, e.D.n_used));
          if (ltk[l] < static_cast<uint8_t>(e.D.n_used)) any_k8 = true;
        }
      }
      if (any_k8) s.cfg.layer_topk = std::move(ltk);
    }
    const double h_est = empirical_hit_rate(e, s.cfg.popularity_window, fv, s.cfg.auto_pop_cache_path);
    const double hv = h_est;
    cudaDeviceProp prop{};
    VX_CK(cudaGetDeviceProperties(&prop, e.cfg.device));
    int mem_clk_khz = 0;
    if (cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, e.cfg.device) != cudaSuccess) {
      (void)cudaGetLastError();
      mem_clk_khz = 0;
    }
    const double est_unprobed_hbm = plan::estimate_unprobed_hbm_gbs(
        prop.major, prop.minor, total_vram, mem_clk_khz > 0 ? mem_clk_khz / 1000 : 0,
        prop.integrated != 0);
    const double bw_hbm_peak = (mem_clk_khz > 0 && prop.memoryBusWidth > 0)
        ? (2.0 * static_cast<double>(mem_clk_khz) * (static_cast<double>(prop.memoryBusWidth) / 8.0) / 1e6)
        : (est_unprobed_hbm / 0.88);
    const double eff_e_hbm = e.hbm_gbs > 40.0 ? e.hbm_gbs : e.cfg.cached_hbm_gbs;
    const double bw_hbm = eff_e_hbm > 40.0 ? eff_e_hbm : std::max(60.0, 0.52 * bw_hbm_peak);
    const auto ci_ap = platform::cpu_info();
    const auto mem_ap = platform::memory_info();
    const int n_sys_pkgs = std::max(1, ci_ap.packages);
    const int n_sys_nodes = std::max(1, static_cast<int>(mem_ap.nodes.size()));
    const int nodes_per_pkg = std::max(1, n_sys_nodes / n_sys_pkgs);
    const int card_node = card_numa_node(e.cfg.device);
    int card_pkg = -1;
    for (const auto& c : ci_ap.cpus)
      if (card_node >= 0 && c.numa_node == card_node) { card_pkg = c.package; break; }
    std::vector<int> w_nodes, w_pkgs;
    int cross_pkg_w = 0;
    std::vector<platform::LogicalCpu> phys_w;
    std::vector<int> phys_key;
    for (const auto& c : s.cfg.cpu.p_cpus) {
      if (c.numa_node >= 0 && std::find(w_nodes.begin(), w_nodes.end(), c.numa_node) == w_nodes.end()) w_nodes.push_back(c.numa_node);
      if (c.package >= 0 && std::find(w_pkgs.begin(), w_pkgs.end(), c.package) == w_pkgs.end()) w_pkgs.push_back(c.package);
      if (card_pkg >= 0 && c.package >= 0 && c.package != card_pkg) ++cross_pkg_w;
      bool seen_core = false;
      for (const auto& p : phys_w)
        if (p.package == c.package && p.core == c.core) { seen_core = true; break; }
      if (!seen_core) {
        phys_w.push_back(c);
        phys_key.push_back(c.id);
      }
    }
    std::sort(phys_key.begin(), phys_key.end());
    struct CachedCurve {
      std::vector<probe::MemBwMeasure> smoothed;
      std::vector<probe::MemBwMeasure> raw;
    };
    static std::mutex s_worker_curve_mu;
    static std::map<std::vector<int>, CachedCurve> s_worker_curve_cache;
    std::vector<probe::MemBwMeasure> worker_curve, raw_worker_curve;
    double bw_stream_meas = 0.0;
    const char* env_fsw = std::getenv("VX_S3_FORCE_SWEEP");
    const bool force_sweep = env_fsw && *env_fsw && std::atoi(env_fsw) != 0;
    if (!phys_w.empty() && fv < 0.98) {
      bool hit_cache = false;
      if (!force_sweep) {
        std::lock_guard<std::mutex> lk(s_worker_curve_mu);
        auto it_bw = s_worker_curve_cache.find(phys_key);
        if (it_bw != s_worker_curve_cache.end()) {
          worker_curve = it_bw->second.smoothed;
          raw_worker_curve = it_bw->second.raw;
          hit_cache = true;
        }
      }
      if (!hit_cache) {
        std::vector<platform::LogicalCpu> phys_sweep;
        phys_sweep.reserve(phys_w.size());
        if (w_nodes.size() >= 2) {
          std::vector<std::vector<platform::LogicalCpu>> by_n(w_nodes.size());
          for (const auto& c : phys_w) {
            auto it_n = std::find(w_nodes.begin(), w_nodes.end(), c.numa_node);
            by_n[it_n != w_nodes.end() ? static_cast<size_t>(it_n - w_nodes.begin()) : 0u].push_back(c);
          }
          size_t mx_n = 0;
          for (const auto& v : by_n) mx_n = std::max(mx_n, v.size());
          for (size_t j = 0; j < mx_n; ++j)
            for (size_t ni = 0; ni < by_n.size(); ++ni)
              if (j < by_n[ni].size()) phys_sweep.push_back(by_n[ni][j]);
        } else {
          phys_sweep = phys_w;
        }
        const size_t nw_p = phys_sweep.size();
        const int nw_pi = static_cast<int>(nw_p);
        const int nw_per_node = std::max(1, nw_pi / std::max(1, static_cast<int>(w_nodes.size())));
        std::vector<int> sweep_ws;
        for (int cand : {1, 2, 4, nw_per_node, nw_pi}) {
          const int wc = std::clamp(cand, 1, nw_pi);
          if (std::find(sweep_ws.begin(), sweep_ws.end(), wc) == sweep_ws.end()) sweep_ws.push_back(wc);
        }
        std::sort(sweep_ws.begin(), sweep_ws.end());
        while (sweep_ws.size() > 5) sweep_ws.erase(sweep_ws.begin() + 2);
        constexpr size_t kSweepReps = 5;
        const size_t n_steps = sweep_ws.size();
        // >= 128 MiB total per sweep point and >= 64 MiB per-worker buffer (exceeding 32 MB L3 cache)
        auto half_bytes_for = [nw_p](size_t k) -> size_t {
          if (k == 0) return 128ull << 20;
          if (k == 1) return 64ull << 20;
          return std::max<size_t>(32ull << 20, (128ull << 20) / std::max<size_t>(1, nw_p));
        };
        std::array<std::atomic<size_t>, 25> step_rdy{}, step_done{};
        std::array<std::atomic<int>, 25> step_go{};
        std::array<std::atomic<uint64_t>, 25> step_bytes{};
        std::atomic<uint64_t> sink{0};
        std::vector<std::thread> ths;
        ths.reserve(nw_p);
        struct SweepJoinGuard {
          std::array<std::atomic<int>, 25>& go;
          std::vector<std::thread>& v;
          bool active = true;
          ~SweepJoinGuard() {
            if (active) {
              for (auto& g : go) g.store(-1, std::memory_order_release);
            }
            for (auto& t : v)
              if (t.joinable()) t.join();
          }
        } sweep_guard{step_go, ths};
        for (size_t k = 0; k < nw_p; ++k) {
          ths.emplace_back([&, k] {
            platform::pin_current_thread(phys_sweep[k]);
            const size_t half_b = half_bytes_for(k);
            const size_t half_words = half_b / sizeof(uint64_t);
            const size_t alloc_words = half_words * 2;
#if defined(__linux__)
            if (phys_sweep[k].numa_node >= 0 && phys_sweep[k].numa_node < 64) {
              unsigned long bmask[2] = {};
              bmask[phys_sweep[k].numa_node / 64] |= 1ul << (phys_sweep[k].numa_node % 64);
              syscall(SYS_set_mempolicy, 2 /* MPOL_BIND */, bmask, 65ul);
            }
            uint64_t* raw_p = static_cast<uint64_t*>(mmap(nullptr, alloc_words * sizeof(uint64_t), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
            uint64_t* buf = (raw_p == MAP_FAILED) ? nullptr : raw_p;
#elif defined(_WIN32)
            uint64_t* buf = static_cast<uint64_t*>(VirtualAlloc(nullptr, alloc_words * sizeof(uint64_t), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
#else
            std::unique_ptr<uint64_t[]> buf_own(new (std::nothrow) uint64_t[alloc_words]);
            uint64_t* buf = buf_own.get();
#endif
            if (buf) {
              for (size_t w = 0; w < alloc_words; ++w) buf[w] = w ^ k;
            }
#if defined(__linux__)
            if (phys_sweep[k].numa_node >= 0 && phys_sweep[k].numa_node < 64)
              syscall(SYS_set_mempolicy, 0 /* MPOL_DEFAULT */, nullptr, 0ul);
#endif
            uint64_t acc = 0;
            for (size_t si = 0; si < n_steps; ++si) {
              const int w_cur = sweep_ws[si];
              const size_t sb = std::min(half_b, std::max<size_t>((128ull << 20) / static_cast<size_t>(w_cur), 16ull << 20));
              const size_t r_words = sb / sizeof(uint64_t);
              for (size_t rp = 0; rp < kSweepReps; ++rp) {
                const size_t slot = si * kSweepReps + rp;
                step_rdy[slot].fetch_add(1, std::memory_order_acq_rel);
                while (!step_go[slot].load(std::memory_order_acquire)) {}
                if (buf && static_cast<int>(k) < w_cur) {
                  const uint64_t* src = buf + (((si + rp) & 1u) ? half_words : 0u);
                  uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                  for (size_t w = 0; w + 4 <= r_words; w += 4) {
                    a0 += src[w];
                    a1 += src[w + 1];
                    a2 += src[w + 2];
                    a3 += src[w + 3];
                  }
                  acc += a0 ^ a1 ^ a2 ^ a3;
                  step_bytes[slot].fetch_add(static_cast<uint64_t>(r_words * sizeof(uint64_t)),
                                             std::memory_order_relaxed);
                }
                step_done[slot].fetch_add(1, std::memory_order_acq_rel);
              }
            }
            sink.fetch_add(acc, std::memory_order_relaxed);
            if (buf) {
#if defined(__linux__)
              munmap(buf, alloc_words * sizeof(uint64_t));
#elif defined(_WIN32)
              VirtualFree(buf, 0, MEM_RELEASE);
#endif
            }
          });
        }
        const int curve_node = (w_nodes.size() == 1) ? w_nodes[0] : -1;
        for (size_t si = 0; si < n_steps; ++si) {
          std::vector<double> rep_gbs;
          rep_gbs.reserve(kSweepReps);
          for (size_t rp = 0; rp < kSweepReps; ++rp) {
            const size_t slot = si * kSweepReps + rp;
            while (step_rdy[slot].load(std::memory_order_acquire) < nw_p) {}
            const uint64_t t0_bw = platform::now_ns();
            step_go[slot].store(1, std::memory_order_release);
            while (step_done[slot].load(std::memory_order_acquire) < nw_p) {}
            const uint64_t t1_bw = platform::now_ns();
            const double secs = static_cast<double>(t1_bw - t0_bw) * 1e-9;
            const uint64_t nb = step_bytes[slot].load(std::memory_order_relaxed);
            if (secs > 0.0 && nb > 0) rep_gbs.push_back(static_cast<double>(nb) / secs / 1e9);
          }
          if (!rep_gbs.empty()) {
            std::sort(rep_gbs.begin(), rep_gbs.end());
            const double gbs = rep_gbs[rep_gbs.size() / 2];
            raw_worker_curve.push_back(probe::MemBwMeasure{curve_node, sweep_ws[si], gbs});
            const double sm_gbs = worker_curve.empty() ? gbs : std::max(gbs, worker_curve.back().read_gbs * 0.98);
            worker_curve.push_back(probe::MemBwMeasure{curve_node, sweep_ws[si], sm_gbs});
          }
        }
        sweep_guard.active = false;
        for (auto& t : ths) t.join();
        {
          std::lock_guard<std::mutex> lk(s_worker_curve_mu);
          s_worker_curve_cache[phys_key] = CachedCurve{worker_curve, raw_worker_curve};
        }
      }
      if (!worker_curve.empty()) bw_stream_meas = worker_curve.back().read_gbs;
    }
    const int n_w_nodes = std::max(1, static_cast<int>(w_nodes.size()));
    const int n_w_pkgs = std::max(1, static_cast<int>(w_pkgs.size()));
    const bool cross_sock_w = n_w_pkgs > 1;
    const double bw_node_cap = plan::cpu_numa_node_bw_cap_gbs(nodes_per_pkg);
    const double eta_sock = cross_sock_w ? 0.78 : 1.0;
    int n_workers = static_cast<int>(s.cfg.cpu.p_cpus.size() + s.cfg.cpu.e_cpus.size());
    const double worker_comp_gbs = per_worker_moe_compute_gbs(offload::cpu::select_isa(), s.cfg.cpu.act_q8 || s.cfg.cpu.act_q8_fitq);
    const double node_bw_scale = std::clamp(static_cast<double>(n_w_nodes) / static_cast<double>(std::max(1, n_sys_nodes)),
                                            1.0 / static_cast<double>(std::max(1, n_sys_nodes)), 1.0);
    const double cached_stage_raw_gbs = (!force_sweep && e.cfg.cached_cpu_bw_gbs > 5.0)
                                            ? (e.cfg.cached_cpu_bw_gbs * node_bw_scale)
                                            : 0.0;
    const double cached_bw_floor = cached_stage_raw_gbs > 5.0
                                       ? plan::stage_cpu_moe_lane_gbs(cached_stage_raw_gbs, n_workers, n_w_nodes,
                                                                      bw_node_cap, worker_comp_gbs, cross_sock_w)
                                       : 0.0;
    double bw_cpu_auto = plan::stage_cpu_moe_lane_gbs(
        bw_stream_meas > 5.0 ? bw_stream_meas : 0.0, n_workers, n_w_nodes, bw_node_cap, worker_comp_gbs, cross_sock_w);
    if (cached_bw_floor > 0.0) bw_cpu_auto = std::max(bw_cpu_auto, 0.85 * cached_bw_floor);
    double bw_cpu = s.cfg.sched.ram_Bpus > 0 ? s.cfg.sched.ram_Bpus * 1e-3 : std::min(512.0, bw_cpu_auto);
    bw_cpu_stage = bw_cpu;
    const double bw_link = std::max(1.0, e.link_gbs > 0.1 ? e.link_gbs : e.cfg.cached_h2d_gbs);
    const char* env_ssd_gbs = std::getenv("VX_SSD_GBS");
    const bool bw_ssd_explicit = o.count("ssd_gbs") || (env_ssd_gbs && *env_ssd_gbs);
    double bw_ssd = 3.2;
    if (o.count("ssd_gbs")) {
      const std::string& sv = o.at("ssd_gbs");
      size_t pos = 0;
      double v = 0.0;
      try {
        v = std::stod(sv, &pos);
      } catch (const std::exception&) {
        fail("VX_S3 ssd_gbs={}: finite value in [0.05, 1e4] GB/s required", sv);
      }
      if (pos != sv.size() || !std::isfinite(v) || v < 0.05 || v > 1e4)
        fail("VX_S3 ssd_gbs={}: finite value in [0.05, 1e4] GB/s required", sv);
      bw_ssd = std::max(0.1, v);
    } else if (env_ssd_gbs && *env_ssd_gbs) {
      char* end = nullptr;
      const double v = std::strtod(env_ssd_gbs, &end);
      if (end != env_ssd_gbs && *end == '\0' && std::isfinite(v) && v >= 0.05 && v <= 1e4)
        bw_ssd = std::max(0.1, v);
    }
    const char* env_aw_spec = std::getenv("VX_AUTOWIN_SPEC_UNION");
    const bool autowin_spec_on = !env_aw_spec || !*env_aw_spec || std::atoi(env_aw_spec) != 0;
    const bool spec_verify_win = autowin_spec_on && (e.cfg.loss_mtp_bytes > 0 || e.cfg.max_rows >= 4);
    const double base_active_frac = static_cast<double>(e.D.n_used) / std::max(1, e.D.n_expert);
    const double active_frac = spec_verify_win ? std::max(base_active_frac, 0.055) : base_active_frac;
    const double active_exp_bytes = static_cast<double>(exp_total) * active_frac;
    double ssd_miss_frac_est = 0.0;
    if (will_tier && exp_total > 0) {
      const RamProbe rp_t = ram_probe();
      const double avail_t_gb = static_cast<double>(rp_t.avail) / 1e9;
      const double ram_cap_est_b = (s.cfg.ram_budget_gb >= 0.0
          ? s.cfg.ram_budget_gb
          : std::max(0.0, avail_t_gb - platform::ram_margin_gb(avail_t_gb))) * 1e9;
      const double fast_cov = std::clamp((vram_exp_b + ram_cap_est_b) / static_cast<double>(exp_total), 0.0, 1.0);
      ssd_miss_frac_est = (1.0 - fv) > 1e-4 ? std::clamp((1.0 - fast_cov) / (1.0 - fv), 0.05, 1.0) : 0.0;
    }
    AutoWinModel win_model;
    win_model.dense_bytes = static_cast<double>(e.dense_bytes);
    win_model.active_exp_bytes = active_exp_bytes;
    win_model.n_layers = static_cast<int>(e.L.size());
    win_model.fv = fv;
    win_model.h_est = h_est;
    win_model.ssd_miss_frac = ssd_miss_frac_est;
    win_model.bw_hbm_gbs = bw_hbm;
    win_model.bw_link_gbs = bw_link;
    win_model.bw_ssd_gbs = bw_ssd;
    win_model.eta_sock = eta_sock;
    win_model.bw_node_cap_gbs = bw_node_cap;
    win_model.n_w_nodes = n_w_nodes;
    win_model.worker_compute_gbs = worker_comp_gbs;
    win_model.ram_override_gbs = s.cfg.sched.ram_Bpus > 0 ? s.cfg.sched.ram_Bpus * 1e-3 : 0.0;
    win_model.worker_curve = worker_curve;
    win_model.spec_chain_ms = spec_verify_win ? 8.0 : 0.0;

    // Guarded single-node worker pruning BEFORE final bw_cpu & VR-GPU-DOM / VR-MISS-* regime parameter selection
    // so bw_cpu and lt/credit/g2 are NEVER inconsistent, and transient OS jitter at 6w NEVER slices 6w -> 4w/2w!
    const char* env_wprune = std::getenv("VX_S3_WORKER_PRUNE");
    const bool wprune_on = !env_wprune || !*env_wprune || std::atoi(env_wprune) != 0;
    if (wprune_on && !will_tier && fv < 0.98 && !o.count("cpus") && s.cfg.cpu.e_cpus.empty() &&
        n_w_nodes == 1 && s.cfg.cpu.p_cpus.size() > 4 && !worker_curve.empty() && !raw_worker_curve.empty()) {
      const int min_keep_w = std::max(4, ( static_cast<int>(phys_w.size()) * 3 ) / 4);
      double raw_peak_gbs = 0.0;
      for (const auto& rp_pt : raw_worker_curve) raw_peak_gbs = std::max(raw_peak_gbs, rp_pt.read_gbs);
      const double raw_last_gbs = raw_worker_curve.back().read_gbs;
      // Only prune when 5-rep median confirms sustained memory-controller saturation drop AND >= 5% faster window model
      if (raw_peak_gbs > 0.0 && raw_last_gbs < 0.90 * raw_peak_gbs) {
        const double prelim_rho = (1.0 - hv) > 1e-4 ? (hv / bw_hbm) / ((1.0 - hv) / (bw_cpu + bw_link)) : 999.0;
        const AutoWinModel::Regime prelim_reg =
            (fv < 0.38 || (fv < 0.45 && prelim_rho < 0.35))
                ? ((bw_cpu <= 32.0 && ci_ap.packages <= 1 && n_sys_nodes <= 2) ? AutoWinModel::Regime::MissDesktop
                                                                                : AutoWinModel::Regime::MissServer)
                : AutoWinModel::Regime::GpuDom;
        const int prelim_g2 = (prelim_reg == AutoWinModel::Regime::GpuDom) ? (fv >= 0.80 ? 4 : 12) : 10;
        const double t_full = win_model.eval_ms(prelim_reg, n_workers, prelim_g2, s.cfg.sched.policy);
        int w_best = n_workers;
        double t_best = t_full;
        for (const auto& pt : worker_curve) {
          if (pt.threads < min_keep_w || pt.threads >= n_workers) continue;
          const double tw = win_model.eval_ms(prelim_reg, pt.threads, prelim_g2, s.cfg.sched.policy);
          if (tw < t_best) {
            t_best = tw;
            w_best = pt.threads;
          }
        }
        if (w_best >= min_keep_w && w_best < n_workers && t_best < 0.95 * t_full) {
          s.cfg.cpu.p_cpus.resize(static_cast<size_t>(w_best));
          n_workers = w_best;
          bw_cpu = win_model.bw_cpu_for_w(n_workers);
          if (cached_bw_floor > 0.0) bw_cpu = std::max(bw_cpu, 0.85 * cached_bw_floor);
          bw_cpu_stage = bw_cpu;
        }
      }
    }

    const double rho_gpu_miss = (1.0 - hv) > 1e-4 ? (hv / bw_hbm) / ((1.0 - hv) / (bw_cpu + bw_link)) : 999.0;
    const double gamma_link = bw_link / (bw_cpu + bw_link);
    const double t_gpu_dom = win_model.eval_ms(AutoWinModel::Regime::GpuDom, n_workers, fv >= 0.80 ? 4 : 12);
    const double t_miss_srv = win_model.eval_ms(AutoWinModel::Regime::MissServer, n_workers, 10);
    const double t_miss_dsk = win_model.eval_ms(AutoWinModel::Regime::MissDesktop, n_workers, 8);
    const double t_miss_best = (bw_cpu <= 32.0 && ci_ap.packages <= 1 && n_sys_nodes <= 2) ? t_miss_dsk : t_miss_srv;
    const bool miss_reg = fv < 0.38 || (fv < 0.45 && rho_gpu_miss < 0.35 && t_miss_best < t_gpu_dom);
    const bool td_opted_in = e.cfg.sel.has_opt_in("tail-depth") && !e.cfg.sel.has_disable("tail-depth");
    const bool td_r6_allowed = !will_tier &&
                               total_vram >= (13ULL << 30) && total_vram <= (20ULL << 30) &&
                               fv >= 0.15 && fv < 0.38 &&
                               e.pick("s3_tail_depth_r6", kern::kAnyFormat, 1) != nullptr;
    const bool tv_explicit = o.count("tail_vram") || (std::getenv("VX_TAIL_VRAM") && *std::getenv("VX_TAIL_VRAM"));
    const bool tv_opted_in = e.cfg.sel.has_opt_in("tail-vram") && !e.cfg.sel.has_disable("tail-vram");
    const char* env_tier_lbw = std::getenv("VX_TIER_LOW_BW_SPIN");
    const bool env_lbw_off = env_tier_lbw && *env_tier_lbw && std::atoi(env_tier_lbw) == 0;
    const bool env_lbw_on = env_tier_lbw && *env_tier_lbw && std::atoi(env_tier_lbw) != 0;
    const bool tier_lbw_spin = will_tier && !env_lbw_off &&
        (env_lbw_on || (ci_ap.packages <= 1 && n_sys_nodes <= 2 &&
                        bw_cpu > 0.0 && bw_cpu <= 55.0));
    tier_lbw_spin_stage = tier_lbw_spin;
    AutoWinModel::Regime sel_reg = AutoWinModel::Regime::GpuDom;
    // Regime 5: VRS-SSD-TIER ("VRS-SSD-FAST" / "VRS-SSD-SLOW") - 3-tier VRAM + Host RAM + SSD offloading when model experts exceed usable VRAM + RAM
    if (will_tier) {
      sel_reg = (bw_ssd_explicit && bw_ssd < 1.0) ? AutoWinModel::Regime::SsdSlow : AutoWinModel::Regime::SsdFast;
      const bool has_cpu_quota = platform::cpu_quota_cores() > 0.0;
      if (!o.count("excl")) s.cfg.excl = -1;
      if (!o.count("split_model")) s.cfg.sched.split_model = false;
      if (!o.count("price")) s.cfg.sched.price_mode = 0;
      if (!o.count("g2_budget")) s.cfg.sched.g2_budget_mode = 0;
      if (!o.count("wake") && tier_lbw_spin && !has_cpu_quota) s.cfg.cpu.wake = false;
      if (!o.count("gate_elide")) s.cfg.gate_elide = true;
      if (!o.count("tail_skip")) s.cfg.tail_rank = o.count("identity_meta") ? 7 : -1;
      if (!o.count("tail_mode")) s.cfg.tail_mode = o.count("identity_meta") ? 0 : 2;
      if (!o.count("tail_where")) s.cfg.tail_where = 0;
      if (!tv_explicit) s.cfg.tail_vram = (tv_opted_in && fv < 0.95) ? 1 : 0;
      if (!o.count("tail_depth") && td_opted_in) s.cfg.tail_depth = 1;
      if (!o.count("tail_depth_rank")) s.cfg.tail_depth_rank = 5;
      if (!o.count("prior_floor")) s.cfg.prior_floor = auto_pol >= 2 ? 0.20 : 0.15;
      if (!o.count("demand_land") && s.cfg.excl == 0) s.cfg.no_demand_land = true;
      if (!o.count("g2") && s.cfg.excl == 0) s.cfg.sched.g2_max = 0;
      if (!o.count("spin_us")) s.cfg.cpu.spin_us = has_cpu_quota ? 0 : (tier_lbw_spin ? 2000 : 25000);
      if (!o.count("spin_window")) s.cfg.cpu.spin_window = !has_cpu_quota;
      if (!o.count("join_slack")) s.cfg.sched.join_slack = tier_lbw_spin ? 3.5 : 8.0;
      if (!o.count("join_floor_us")) s.cfg.sched.join_floor_us = tier_lbw_spin ? 50.0 : 1500.0;
    // Regime 4: VR-MISS-DESKTOP - VRAM miss-dominated regime on single-socket desktop hosts with dual-channel DDR bandwidth (<= 32 GB/s)
    } else if (miss_reg && bw_cpu <= 32.0 && ci_ap.packages <= 1 && n_sys_nodes <= 2) {
      sel_reg = AutoWinModel::Regime::MissDesktop;
      if (!tv_explicit) s.cfg.tail_vram = (tv_opted_in && fv < 0.95) ? 1 : 0;
      if (!o.count("tail_depth_vram_rank")) s.cfg.tail_depth_vram_rank = -1;
      if (!o.count("tail_depth") && (td_opted_in || td_r6_allowed)) {
        s.cfg.tail_depth = 1;
        if (!td_opted_in) td_r6_auto_selected = true;
      }
      if (!o.count("tail_depth_rank")) s.cfg.tail_depth_rank = td_opted_in ? 5 : 6;
      if (!o.count("tail_skip")) s.cfg.tail_rank = 7;
      if (!o.count("tail_mode")) s.cfg.tail_mode = 2;
      if (!o.count("tail_where")) s.cfg.tail_where = 0;
      if (!o.count("prior_floor")) s.cfg.prior_floor = auto_pol >= 2 ? 0.20 : 0.15;
      if (!o.count("ewma_inv")) s.cfg.p_use_ewma = 1.0 / 32.0;
    // Regime 3: VR-MISS-SERVER - VRAM miss-dominated regime on multi-socket or high-memory-bandwidth server/workstation hosts (> 32 GB/s or > 2 NUMA nodes)
    } else if (miss_reg) {
      sel_reg = AutoWinModel::Regime::MissServer;
      if (!tv_explicit) s.cfg.tail_vram = (tv_opted_in && fv < 0.95) ? 1 : 0;
      if (!o.count("tail_depth_vram_rank")) s.cfg.tail_depth_vram_rank = -1;
      if (!o.count("tail_depth") && (td_opted_in || td_r6_allowed)) {
        s.cfg.tail_depth = 1;
        if (!td_opted_in) td_r6_auto_selected = true;
      }
      if (!o.count("tail_depth_rank")) s.cfg.tail_depth_rank = td_opted_in ? 5 : 6;
      if (!o.count("tail_skip")) s.cfg.tail_rank = single_stage ? 7 : 8;
      if (!o.count("tail_mode")) s.cfg.tail_mode = 2;
      if (!o.count("tail_where")) s.cfg.tail_where = 0;
      if (bw_cpu >= 35.0) {
        if (!o.count("g2")) s.cfg.sched.g2_max = 10;
        if (!o.count("g2_hyst")) s.cfg.sched.g2_hyst = 1.10;
      } else if (bw_cpu >= 20.0) {
        if (!o.count("g2")) s.cfg.sched.g2_max = std::clamp(static_cast<int>(std::lround(14.0 * (1.0 - gamma_link))), 4, 16);
        if (!o.count("g2_hyst")) s.cfg.sched.g2_hyst = 1.05;
      }
    // Regimes 1 & 2: V-ALL-VRAM (fv >= 0.98, all experts resident in VRAM) and VR-GPU-DOM (fv < 0.98, GPU HBM execution dominates window time)
    } else {
      sel_reg = fv >= 0.98 ? AutoWinModel::Regime::AllVram : AutoWinModel::Regime::GpuDom;
      if (fv >= 0.98) {
        if (!o.count("tail_skip")) s.cfg.tail_rank = -1;
        if (!tv_explicit) s.cfg.tail_vram = 0;
        if (!o.count("tail_depth")) s.cfg.tail_depth = -1;
        if (!o.count("tail_depth_vram_rank")) s.cfg.tail_depth_vram_rank = -1;
      } else {
        if (!tv_explicit) s.cfg.tail_vram = (tv_opted_in && fv < 0.95) ? 1 : 0;
        if (!o.count("tail_depth") && td_opted_in && fv < 0.95) s.cfg.tail_depth = 1;
        if (!o.count("tail_depth_vram_rank")) s.cfg.tail_depth_vram_rank = (fv >= 0.95 || !td_opted_in || !tv_opted_in) ? -1 : (auto_pol >= 2 ? 5 : 6);
        if (!o.count("tail_depth_rank")) s.cfg.tail_depth_rank = 6;
        if (!o.count("tail_skip")) s.cfg.tail_rank = 7;
        if (!o.count("tail_mode")) s.cfg.tail_mode = 2;
        if (!o.count("tail_where")) s.cfg.tail_where = 0;
        if (bw_cpu >= 20.0) {
          if (!o.count("land_table")) s.cfg.sched.land_table = false;
          if (!o.count("land_credit")) s.cfg.sched.land_credit_us = fv >= 0.80 ? 25.0 : 35.0;
          if (!o.count("g2")) {
            s.cfg.sched.g2_max = fv >= 0.80 ? 4 : 12;
          }
          if (!o.count("g2_hyst")) s.cfg.sched.g2_hyst = fv >= 0.80 ? 1.15 : 1.05;
        }
      }
    }
    const char* reg_name = AutoWinModel::regime_name(sel_reg);
    {
      const std::string fp_seed = std::format("v2|{}|{}|{}|{:.0f}|{:.0f}|{}|{}|{}|{}|{:.2f}|{}",
                                              prop.name, total_vram >> 20, n_workers,
                                              bw_link, bw_cpu, e.L.size(), e.D.n_expert, e.D.n_used,
                                              exp_total >> 20, fv, will_tier ? 1 : 0);
      const std::string trial_fp = serve::sha256_hex(fp_seed.data(), fp_seed.size()).substr(0, 16);
      const std::filesystem::path trial_path = probe::default_cache_path(trial_fp).parent_path() / ("trial_" + trial_fp + ".txt");
      s.cfg.sched.trial_cache_path = trial_path.string();
      const char* env_st = std::getenv("VX_STARTUP_TRIAL");
      const std::string trial_mode = o.count("startup_trial") ? o.at("startup_trial")
                                   : (env_st && *env_st) ? std::string(env_st)
                                   : std::string("auto");
      offload::TrialCandidate cand_a{s.cfg.sched.g2_max, s.cfg.sched.policy, s.cfg.sched.land_credit_us};
      offload::TrialCandidate cand_b = cand_a;
      if (will_tier && s.cfg.excl == 0) {
        cand_b.g2_max = 0;
        cand_b.split = (cand_a.split == offload::SplitPolicy::WaterFill)
                           ? offload::SplitPolicy::FreeToken
                           : offload::SplitPolicy::WaterFill;
      } else {
        const int g2_lo = std::clamp(std::max(2, cand_a.g2_max / 2), 2, 16);
        const int g2_hi = std::clamp(cand_a.g2_max + 4, 4, 16);
        const std::pair<int, offload::SplitPolicy> alts[4] = {
            {g2_lo, offload::SplitPolicy::WaterFill},
            {g2_hi, offload::SplitPolicy::WaterFill},
            {cand_a.g2_max, offload::SplitPolicy::FreeToken},
            {g2_lo, offload::SplitPolicy::FreeToken},
        };
        double best_alt_ms = 1e30;
        bool found_alt = false;
        for (const auto& [ag2, asplit] : alts) {
          if (ag2 == cand_a.g2_max && asplit == cand_a.split) continue;
          const double ms = win_model.eval_ms(sel_reg, n_workers, ag2, asplit);
          if (!found_alt || ms < best_alt_ms) {
            best_alt_ms = ms;
            cand_b.g2_max = ag2;
            cand_b.split = asplit;
            found_alt = true;
          }
        }
        if (!found_alt) {
          cand_b.g2_max = (cand_a.g2_max == 8) ? 4 : 8;
          cand_b.split = offload::SplitPolicy::FreeToken;
        }
      }
      s.cfg.sched.trial_candidates[0] = cand_a;
      s.cfg.sched.trial_candidates[1] = cand_b;
      if ((trial_mode == "1" || trial_mode == "on") && fv < 0.98 && n_workers > 0) {
        s.cfg.sched.startup_trial = true;
      } else if (trial_mode == "auto" && fv < 0.98 && !o.count("g2") && !o.count("split")) {
        std::ifstream tin(trial_path);
        std::string ver_tok, cached_bid, cached_sp;
        int64_t cached_ts = 0;
        int cached_g2 = -1;
        offload::SplitPolicy sp_parsed = s.cfg.sched.policy;
        int64_t ttl_sec = 7ll * 24ll * 3600ll;
        if (const char* env_ttl = std::getenv("VX_CACHE_TTL_SEC"); env_ttl && *env_ttl) {
          ttl_sec = std::atoll(env_ttl);
        }
        const int64_t now_ts = std::chrono::duration_cast<std::chrono::seconds>(
                                   std::chrono::system_clock::now().time_since_epoch())
                                   .count();
        if (tin && (tin >> ver_tok >> cached_bid >> cached_ts >> cached_g2 >> cached_sp) &&
            ver_tok == "v2" && cached_bid == platform::build_id() &&
            (ttl_sec <= 0 || cached_ts <= 0 || now_ts <= cached_ts || (now_ts - cached_ts) <= ttl_sec) &&
            parse_split_policy_token(cached_sp, sp_parsed)) {
          const int max_g2_cap = (will_tier && s.cfg.excl == 0) ? 0 : 16;
          s.cfg.sched.g2_max = std::clamp(cached_g2, 0, max_g2_cap);
          s.cfg.sched.policy = sp_parsed;
        }
      }
    }
    ap_hdr = std::format(
        "S3 auto_policy={} -> {} (fv={:.2f}, hv={:.2f}, bw_hbm={:.0f}, bw_cpu={:.1f} [meas={:.1f},{}w,{}n/{}n,{}p/{}p,xpkg={}], bw_link={:.1f}, rho_gpu_miss={:.2f}, gamma_link={:.3f}, tier={}): ",
        auto_pol, reg_name, fv, hv, bw_hbm, bw_cpu, bw_stream_meas, n_workers, n_w_nodes, n_sys_nodes, n_w_pkgs, n_sys_pkgs, cross_pkg_w,
        bw_link, rho_gpu_miss, gamma_link, will_tier ? 1 : 0);
    bool reg_alert = false;
    const std::vector<int> allowed_ap = platform::allowed_cpu_ids();
    std::vector<int> allowed_ap_nodes;
    for (const auto& c : ci_ap.cpus) {
      if (!allowed_ap.empty() && std::find(allowed_ap.begin(), allowed_ap.end(), c.id) == allowed_ap.end()) continue;
      if (c.numa_node >= 0 && std::find(allowed_ap_nodes.begin(), allowed_ap_nodes.end(), c.numa_node) == allowed_ap_nodes.end())
        allowed_ap_nodes.push_back(c.numa_node);
    }
    const char* env_xnuma_ap = std::getenv("VX_S3_CROSS_NUMA");
    const bool allow_cross_node_ap = o.count("cross_node")
                                         ? (o.at("cross_node") != "0")
                                         : (env_xnuma_ap && *env_xnuma_ap && std::atoi(env_xnuma_ap) > 0);
    const bool affinity_single_node = !allow_cross_node_ap || (!allowed_ap.empty() && allowed_ap_nodes.size() <= 1);
    if (!will_tier && !s.cfg.uma_zerocopy && !affinity_single_node && fv < 0.95 && nodes_per_pkg >= 2 &&
        (n_w_nodes < std::min(2, nodes_per_pkg) || (nodes_per_pkg >= 4 && bw_cpu < 35.0))) {
      reg_alert = true;
      std::printf("[PERF-REGRESSION-ALERT] dev=%d S3 CPU lane under-provisioned: %d/%d NUMA nodes per package (%d workers, bw_cpu=%.1f GB/s)\n",
                  e.cfg.device, n_w_nodes, nodes_per_pkg, n_workers, bw_cpu);
    }
    if (!o.count("r4") && s.cfg.r4 && fv < 0.95) {
      reg_alert = true;
      std::printf("[PERF-REGRESSION-ALERT] dev=%d S3 R4 copy bloat active in auto_policy\n", e.cfg.device);
    }
    const double base_min_fv = (total_vram >= (15ULL << 30)) ? 0.18 : (total_vram >= (11ULL << 30) ? 0.12 : 0.05);
    const double eff_vram_after_res = static_cast<double>(free_vram) - std::max(0.0, s.cfg.vram_reserve_gb) * 1e9 -
                                      static_cast<double>(s.cfg.dflash2_reserve_bytes);
    const double min_expected_fv = exp_total > 0
        ? std::min(base_min_fv, 0.55 * std::max(0.0, eff_vram_after_res) / static_cast<double>(exp_total))
        : base_min_fv;
    const bool s4_starved_s3 = (s.cfg.vram_reserve_gb > 0 || s.cfg.dflash2_reserve_bytes > 0) && eff_vram_after_res < 512e6;
    if (!s.cfg.uma_zerocopy && !s4_starved_s3 && total_vram <= (18ULL << 30) && fv < min_expected_fv && s.cfg.vram_budget_gb < 0 && exp_total > 0) {
      reg_alert = true;
      std::printf("[PERF-REGRESSION-ALERT] dev=%d S3 VRAM residency critically low (fv=%.2f < %.2f on %.1f GB card)\n",
                  e.cfg.device, fv, min_expected_fv, static_cast<double>(total_vram) / 1e9);
    }
    double est_active_exp_bytes = active_exp_bytes;
    double est_miss_elide = 1.0;
    if (will_tier && spec_verify_win && e.cfg.max_requests <= 1) {
      // Narrow S5 speculative chain/small-tree (VRS-SSD-FAST): correlated parent-child rows activate ~1.35x single-row
      // unique experts per layer, and static/live tail-rank elision skips cold rank>=7-only misses before SSD read.
      const double s5_union_frac = 1.0 - std::pow(std::clamp(1.0 - base_active_frac, 0.0, 1.0), 1.35);
      est_active_exp_bytes = static_cast<double>(exp_total) * std::max(base_active_frac, s5_union_frac);
      if (s.cfg.tail_rank > 0 || s.cfg.q2_live > 0) est_miss_elide = 0.44;
    }
    const double active_vram_bytes = static_cast<double>(e.dense_bytes) + hv * est_active_exp_bytes;
    const double miss_bytes = (1.0 - hv) * est_active_exp_bytes * est_miss_elide;
    const double eff_hbm_gbs = std::max(1.0, bw_hbm);
    const double eff_link_gbs = std::max(1.0, bw_link);
    const double vram_floor_ms = active_vram_bytes / (eff_hbm_gbs * 1e6);
    const double ram_miss_floor_ms = miss_bytes / (std::max(1.0, bw_cpu + eff_link_gbs) * 1e6);
    const double ssd_floor_ms = will_tier ? (miss_bytes * ssd_miss_frac_est) / (std::max(0.1, bw_ssd) * 1e6) : 0.0;
    const double floor_ms = std::max({vram_floor_ms, ram_miss_floor_ms, ssd_floor_ms});
    s.cfg.roofline_floor_ms = will_tier ? std::max(vram_floor_ms, ram_miss_floor_ms) : floor_ms;
    s.cfg.roofline_vram_ms = vram_floor_ms;
    s.cfg.roofline_dense_ms = static_cast<double>(e.dense_bytes) / (eff_hbm_gbs * 1e6);
    s.cfg.roofline_vram_exp_ms = (hv * est_active_exp_bytes) / (eff_hbm_gbs * 1e6);
    s.cfg.roofline_bw_hbm_gbs = eff_hbm_gbs;
    s.cfg.roofline_bw_cpu_gbs = bw_cpu;
    AutoWinModel est_win_model = win_model;
    if (will_tier && spec_verify_win && e.cfg.max_requests <= 1) {
      est_win_model.active_exp_bytes = hv * est_active_exp_bytes + miss_bytes;
    }
    const double pred_win_ms = std::max(floor_ms, est_win_model.eval_ms(sel_reg, n_workers, s.cfg.sched.g2_max, s.cfg.sched.policy));
    const double est_win_ms = pred_win_ms;
    s.cfg.sched.pred_win_ms = pred_win_ms;
    const char* env_replan = std::getenv("VX_ONLINE_REPLAN");
    const bool replan_on = o.count("online_replan") ? (o.at("online_replan") != "0")
                                                    : (!env_replan || !*env_replan || std::atoi(env_replan) != 0);
    s.cfg.sched.online_replan = replan_on && fv < 0.98;
    const char* env_log_rp = std::getenv("VX_LOG_REPLAN");
    s.cfg.sched.log_replan = (env_log_rp && *env_log_rp) ? std::atoi(env_log_rp) : 1;
    const double est_roofline_pct = pred_win_ms > 0.0 ? std::clamp(100.0 * floor_ms / std::max(floor_ms, pred_win_ms), 0.0, 100.0) : 100.0;
    if (will_tier) {
      std::printf("[ROOFLINE-EST] dev=%d reg=%s fv=%.2f hv=%.2f h_est=%.3f ssd_frac=%.2f bw_hbm=%.0fGB/s bw_link=%.1fGB/s bw_cpu=%.1fGB/s(meas=%.1f,w=%d,nodes=%d/%d) bw_ssd=%.2fGB/s floor_ms=%.2f pred_win_ms=%.2f est_win_ms=%.2f est_roofline_pct=%.1f%% [calculated] status=%s\n",
                  e.cfg.device, reg_name, fv, hv, h_est, ssd_miss_frac_est, bw_hbm, bw_link, bw_cpu, bw_stream_meas, n_workers, n_w_nodes, nodes_per_pkg,
                  bw_ssd, floor_ms, pred_win_ms, est_win_ms, est_roofline_pct, reg_alert ? "REGRESSION-ALERT" : "OK");
    } else {
      std::printf("[ROOFLINE-EST] dev=%d reg=%s fv=%.2f hv=%.2f h_est=%.3f bw_hbm=%.0fGB/s bw_link=%.1fGB/s bw_cpu=%.1fGB/s(meas=%.1f,w=%d,nodes=%d/%d) floor_ms=%.2f pred_win_ms=%.2f est_win_ms=%.2f est_roofline_pct=%.1f%% [calculated] status=%s\n",
                  e.cfg.device, reg_name, fv, hv, h_est, bw_hbm, bw_link, bw_cpu, bw_stream_meas, n_workers, n_w_nodes, nodes_per_pkg,
                  floor_ms, pred_win_ms, est_win_ms, est_roofline_pct, reg_alert ? "REGRESSION-ALERT" : "OK");
    }
  }
  // Per-layer drain records: required by S5 tier source leases and multi-stage PP; a single-stage
  // engine without a tier keeps exactly-once with the claim / take / fin words alone (k_plan reuses an area only after
  // its fin count; the claim word is closed before a rewrite), and the records cost k_plan / k_join mapped round trips
  // and system fences on every layer (CPU0 included). drain=auto (default): decided below, once the tier is resolved -
  // off when no tier was made (tier=0, or tier=auto with the whole model fitting the RAM budget) on a single stage.
  const std::string drain_opt = o.count("drain") ? o.at("drain") : std::string("auto");
  if (drain_opt != "auto" && drain_opt != "0" && drain_opt != "1") fail("VX_S3 drain={}: auto, 0 or 1", drain_opt);
  const bool drain_pp = e.cfg.layer_begin != 0 || e.cfg.layer_end >= 0;
  s.cfg.layer_drain = drain_opt != "0";  // tier construction does not read it; the final value is set after the tier
  s.cfg.drain_identity.engine = e.engine_id;
  s.cfg.drain_identity.lane = 0;
  s.cfg.drain_identity.global_layer = e.cfg.layer_begin;
  // a lossy default-on feature the mode does not allow (exact / reproducible) is left out, not a start-up failure;
  // an explicitly requested OptIn/Pending feature without --mode default and --opt-in fails clearly.
  const bool q2_explicit = o.count("q2") && (!o.count("q2_live") || o.at("q2_live") == "0");
  if (s.cfg.q2_rank >= 0 && !e.pick(s.cfg.q2_rank == 7 ? "s3_q2_skip_r7" : "s3_q2_skip", kern::kAnyFormat, 1)) {
    const int req_q2 = s.cfg.q2_rank;
    if (q2_explicit)
      fail("s3: Q2 cold-expert skip (q2={}) requires Default mode and explicit --opt-in {}",
           req_q2, req_q2 == 7 ? "q2-skip-r7" : "q2-skip-r8");
    s.cfg.q2_rank = -1;
    cpu_note += "S3: Q2 cold-expert skip left out (lossy opt-in: --opt-in q2-skip-r8 / q2-skip-r7 in the default mode). ";
  }
  const auto q2_live_op = [](int r) -> const char* {
    return r == 7 ? "s3_q2_live_r7" : (r == 8 ? "s3_q2_live_r8" : "s3_q2_live_diag");
  };
  const auto q2_live_feat = [](int r) -> const char* {
    return r == 7 ? "q2-live-r7" : (r == 8 ? "q2-live-r8" : "q2-live-diag");
  };
  // Default window tail-skip interaction with the S5 tier: the conservative tier gate accepts only tail off or static/any/rank 7
  // (conservative_gate_contract.h), so the default is left out where a tier will be made; asked for by name it still fails
  const char* s_wt = std::getenv("VX_S5_WINDOW_TAIL");
  const int s5_window_tail = (s_wt && *s_wt) ? std::atoi(s_wt) : 0;
  if (s5_window_tail >= 1) {
    if (e.cfg.sel.mode != kern::Mode::Default || s.cfg.reproducible) {
      fail("s3: VX_S5_WINDOW_TAIL={} requires Default mode (non-reproducible)", s5_window_tail);
    }
    if (!e.pick("s3_tail_skip", kern::kAnyFormat, 1)) {
      fail("s3: VX_S5_WINDOW_TAIL={} requires s3_tail_skip (tail-skip-r7) not disabled", s5_window_tail);
    }
    if (s5_window_tail >= 2 && s5_window_tail <= 6) {
      if (!e.pick("s3_tail_skip_aggr", kern::kAnyFormat, 1)) {
        fail("s3: VX_S5_WINDOW_TAIL={} (rank < 7) requires Default mode (non-reproducible) and --opt-in tail-skip-aggr", s5_window_tail);
      }
    } else {
      if (!e.pick("s3_tier_window_tail", kern::kAnyFormat, 1)) {
        fail("s3: VX_S5_WINDOW_TAIL={} requires Default mode (non-reproducible) and --opt-in tier-window-tail", s5_window_tail);
      }
    }
  }
  if (s5_window_tail >= 1 && tier::wanted_for_s3(e, o, s.cfg)) {
    s.cfg.tail_rank = (s5_window_tail == 1) ? 7 : s5_window_tail;
    s.cfg.tail_mode = 2;
    s.cfg.tail_where = 0;
    if (s.cfg.gate_elide && !o.count("q2_live") && s.cfg.q2_rank < 0 && s.cfg.q2_live < 0 &&
        e.pick(q2_live_op(s.cfg.tail_rank), kern::kAnyFormat, 1)) {
      s.cfg.q2_live = s.cfg.tail_rank;
    }
    cpu_note += std::format("S3: tier window tail enabled (tail_skip={};tail_mode=window;tail_where=any). ", s.cfg.tail_rank);
  } else if (s.cfg.tail_rank >= 0 && s.cfg.tail_mode != 0 &&
             !o.count("tail_skip") && !o.count("tail_mode") && tier::wanted_for_s3(e, o, s.cfg)) {
    s.cfg.tail_rank = -1;
    cpu_note += "S3: default tail skip (window r8) left out with the SSD tier (the tier takes static any r7 only: tail_skip=7;tail_mode=static). ";
  }
  if (tier::wanted_for_s3(e, o, s.cfg) && e.cfg.sel.mode == kern::Mode::Default && !s.cfg.reproducible) {
    uint64_t exp_tot_t = 0;
    for (const auto& w : e.L) exp_tot_t += static_cast<uint64_t>(w.blob) * static_cast<uint64_t>(e.D.n_expert);
    const uint64_t vram_cap_t = tier::static_vram_cap_for_s3(e, s.cfg);
    const double fv_tier = exp_tot_t > 0
                               ? static_cast<double>(vram_cap_t) / static_cast<double>(exp_tot_t)
                               : 0.0;
    double ram_cap_t_b = std::max(0.0, s.cfg.ram_budget_gb) * 1e9;
#if defined(_WIN32)
    {
      const char* s_wb = std::getenv("VX_WIN_BUFFERED_IO");
      const char* s_al2 = std::getenv("VX_WIN_AUTO_L2");
      const bool wb_on = !(s_wb && *s_wb && std::atoi(s_wb) == 0);
      const bool al2_on = !(s_al2 && *s_al2 && std::atoi(s_al2) == 0);
      if (wb_on && al2_on && !o.count("tier_l2_gb")) {
        const uint64_t phys_av = platform::memory_info().available;
        if (phys_av > 2'200'000'000ULL)
          ram_cap_t_b = std::max(ram_cap_t_b, static_cast<double>(phys_av - 2'200'000'000ULL));
      }
    }
#endif
    const double unique_t_b = static_cast<double>(vram_cap_t) + ram_cap_t_b;
    const double ssd_only_t = exp_tot_t > 0 ? std::max(0.0, 1.0 - unique_t_b / static_cast<double>(exp_tot_t)) : 0.0;
    if (!o.count("gate_elide")) s.cfg.gate_elide = true;
    // Cold-expert live-set pruning policy: q2_live=7 (skipping uncached SSD-only experts ranked >= 7 at router time)
    // is auto-enabled only in moderate-SSD 3-tier regimes (fv < 0.45 and ssd_only <= 0.60). Higher-VRAM stages
    // (fv >= 0.45) and high-SSD-only regimes (ssd_only > 0.60, where skipping a large fraction of routed cells reduces
    // speculative MTP acceptance) leave q2_live off by default unless explicitly requested via s3:q2_live=1/7/8.
    const char* env_ql = std::getenv("VX_Q2_LIVE");
    const bool env_ql_off = env_ql && *env_ql && std::atoi(env_ql) == 0;
    if (!o.count("q2_live") && !o.count("q2") && !env_ql_off && s.cfg.q2_rank < 0 && s.cfg.q2_live < 0 && s.cfg.gate_elide &&
        fv_tier < 0.45 && ssd_only_t <= 0.60) {
      s.cfg.q2_live = 7;
    } else if (!o.count("q2_live") && !o.count("q2") && !env_ql_off && s.cfg.q2_rank < 0 && s.cfg.q2_live < 0 && s.cfg.gate_elide &&
               fv_tier < 0.45 && ssd_only_t > 0.60) {
      cpu_note += std::format("S3: Q2 live set left off by default in high SSD-only regime ({:.0f} % > 60 %; pass s3:q2_live=1 to enable). ",
                              ssd_only_t * 100.0);
    }
  }
  const char* env_ql_outer = std::getenv("VX_Q2_LIVE");
  const bool ql_explicit =
      (o.count("q2_live") && o.at("q2_live") != "0") ||
      (env_ql_outer && *env_ql_outer && std::atoi(env_ql_outer) > 0);
  if (ql_explicit && e.cfg.sel.mode == kern::Mode::Exact)
    fail("s3: q2_live is lossy and cannot be enabled in Exact mode");
  if (s.cfg.q2_live >= 0 && (e.cfg.sel.mode == kern::Mode::Exact || s.cfg.reproducible ||
      !e.pick(q2_live_op(s.cfg.q2_live), kern::kAnyFormat, 1))) {
    const int req_rank = s.cfg.q2_live;
    if (ql_explicit)
      fail("s3: q2_live (rank >= {}) requires Default mode (non-reproducible) and --opt-in {}",
           req_rank, q2_live_feat(req_rank));
    s.cfg.q2_live = -1;
    cpu_note += std::format("S3: Q2 live set (rank >= {}) left out (lossy candidate under judgment: --opt-in {} in the default mode). ",
                            req_rank, q2_live_feat(req_rank));
  }
  {
    const char* env_ql_spec_prep = std::getenv("VX_Q2_LIVE_SPEC");
    const int ql_spec_prep = o.count("q2_live_spec") ? s3_parse_i(o.at("q2_live_spec"))
                           : (env_ql_spec_prep && *env_ql_spec_prep) ? std::atoi(env_ql_spec_prep)
                           : -1;
    if (ql_spec_prep >= 0 &&
        (e.cfg.sel.mode != kern::Mode::Default || s.cfg.reproducible ||
         !e.pick("s3_q2_live_spec", kern::kAnyFormat, 1))) {
      fail("s3: q2_live_spec={} requires Default mode (non-reproducible) and --opt-in q2-live-spec", ql_spec_prep);
    }
  }
  if (s.cfg.tail_rank > 0 && s.cfg.tail_rank < 7) {
    if (e.cfg.sel.mode != kern::Mode::Default || s.cfg.reproducible ||
        !e.pick("s3_tail_skip_aggr", kern::kAnyFormat, 1)) {
      fail("s3: aggressive tail_skip={} (rank < 7) requires Default mode (non-reproducible) and --opt-in tail-skip-aggr",
           s.cfg.tail_rank);
    }
  }
  if (s.cfg.tail_defer > 0) {
    if (e.cfg.sel.mode != kern::Mode::Default || s.cfg.reproducible ||
        !e.pick("s3_tail_defer", kern::kAnyFormat, 1)) {
      fail("s3: tail_defer={} requires Default mode (non-reproducible) and --opt-in tail-defer", s.cfg.tail_defer);
    }
  }
  if (s.cfg.late_join) {
    if (e.cfg.sel.mode != kern::Mode::Default || s.cfg.reproducible ||
        !e.pick("s3_late_join", kern::kAnyFormat, 1)) {
      fail("s3: late=1 requires Default mode (non-reproducible) and --opt-in late-join");
    }
  }
  if (s.cfg.tail_rank >= 0 && !e.pick("s3_tail_skip", kern::kAnyFormat, 1)) {
    if (o.count("tail_skip") && s3_parse_i(o.at("tail_skip")) > 0) {
      fail("s3: tail_skip={} is lossy and cannot be enabled in {} mode",
           s.cfg.tail_rank, e.cfg.sel.mode == kern::Mode::Exact ? "Exact" : "disabled");
    }
    s.cfg.tail_rank = -1;
    cpu_note += "S3: tail skip left out (lossy; this mode takes exact-grade entries only, or --disable s3_tail_skip/s3). ";
  }
  if (s.cfg.tail_rank >= 0 && s.cfg.tail_mode == 2 && s.cfg.reproducible) {  // window mode depends on co-scheduled rows (not batch-invariant)
    if (o.count("tail_skip") && s3_parse_i(o.at("tail_skip")) > 0 && o.count("tail_mode") && o.at("tail_mode") == "window") {
      fail("s3: tail_mode=window is not batch-invariant and cannot be enabled in reproducible mode");
    }
    s.cfg.tail_rank = -1;
    cpu_note += "S3: tail skip tail_mode=window left out in reproducible mode (it depends on the other rows of the window). ";
  }
  if (s.cfg.tail_defer && s.cfg.tail_rank < 0) {  // tail-defer defers the tail skip's own cells: nothing to defer without it
    s.cfg.tail_defer = 0;
    cpu_note += "S3: tail-defer left out (it takes the tail skip's cells; the tail skip is off in this run). ";
  }
  if (s.cfg.defer_cpu && (!s.cfg.tail_defer || s.cfg.reproducible)) {  // the CPU queue needs the lane (none in reproducible mode)
    if (s.cfg.tail_defer) cpu_note += "S3: tail-defer CPU queue left out in reproducible mode (no CPU lane): tail-only cells stay skipped. ";
    s.cfg.defer_cpu = false;
  }
  if (s.cfg.p1_rank >= 0 && !e.pick("s3_cache_route", kern::kAnyFormat, 1)) {
    if (o.count("p1"))
      fail("s3: P1 cache-aware routing (p1={}) requires Default mode (non-reproducible) and --opt-in p1-cache-route", s.cfg.p1_rank);
    s.cfg.p1_rank = -1;
    cpu_note += "S3: P1 cache-aware routing left out (lossy candidate: --opt-in p1-cache-route in the default mode). ";
  }
  if (s.cfg.p2_thr > 0.f && !e.pick("s3_down_sparse", kern::kAnyFormat, 1)) {
    if (o.count("p2"))
      fail("s3: P2 down sparsity (p2={}) requires Default mode (non-reproducible) and --opt-in p2-down-sparse", s.cfg.p2_thr);
    s.cfg.p2_thr = 0.f;
    cpu_note += "S3: P2 down sparsity left out (lossy candidate: --opt-in p2-down-sparse in the default mode). ";
  }
  // Separately named OptIn/Pending policies: exact/repro cannot opt into them, including verify runs.
  const bool dyn_loss_mode = e.cfg.sel.mode == kern::Mode::Default && !s.cfg.reproducible;
  if (dyn_loss_mode && s.cfg.layer_topk.empty() && !o.count("topk") && !o.count("layer_topk") && e.D.n_used > 8 &&
      e.cfg.sel.has_opt_in("p3-layer-topk") && !e.cfg.sel.has_disable("p3-layer-topk") &&
      !tier::wanted_for_s3(e, o, s.cfg)) {
    uint64_t exp_tot_p3 = 0;
    for (const auto& w : e.L) exp_tot_p3 += static_cast<uint64_t>(w.blob) * static_cast<uint64_t>(e.D.n_expert);
    size_t fb_p3 = 0, tb_p3 = 0;
    (void)cudaMemGetInfo(&fb_p3, &tb_p3);
    const double fv_p3 = exp_tot_p3 > 0 ? static_cast<double>(fb_p3) / static_cast<double>(exp_tot_p3) : 1.0;
    if (fv_p3 < 0.95) {
      const int total_L = e.n_model_layers > 0 ? e.n_model_layers : static_cast<int>(e.L.size());
      const int p3_start = (3 * total_L) / 4;
      bool any_k8 = false;
      std::vector<uint8_t> ltk(e.L.size(), static_cast<uint8_t>(e.D.n_used));
      for (size_t l = 0; l < e.L.size(); ++l) {
        const int gl = s.cfg.global_layer_begin + static_cast<int>(l);
        if (gl >= p3_start) {
          ltk[l] = static_cast<uint8_t>(std::min(8, e.D.n_used));
          if (ltk[l] < static_cast<uint8_t>(e.D.n_used)) any_k8 = true;
        }
      }
      if (any_k8) s.cfg.layer_topk = std::move(ltk);
    }
  }
  const bool p3_explicit = o.count("topk") || (o.count("layer_topk") && o.at("layer_topk") != "0");
  bool p3_any_reduced = false;
  for (uint8_t k : s.cfg.layer_topk)
    if (k < static_cast<uint8_t>(e.D.n_used)) p3_any_reduced = true;
  if (!s.cfg.layer_topk.empty() && p3_any_reduced && (!dyn_loss_mode || !e.pick("s3_layer_topk", kern::kAnyFormat, 1))) {
    if (p3_explicit)
      fail("s3: P3 per-layer top-k requires Default mode (non-reproducible) and --opt-in p3-layer-topk");
    s.cfg.layer_topk.clear();
    cpu_note += "S3: P3 per-layer top-k left out (lossy candidate: --opt-in p3-layer-topk in the default mode). ";
  }
  if (!dyn_loss_mode) s.cfg.a6 &= ~64;
  const bool tv_explicit_any = o.count("tail_vram") || (std::getenv("VX_TAIL_VRAM") && *std::getenv("VX_TAIL_VRAM"));
  const bool tv_opt_flag = e.cfg.sel.has_opt_in("tail-vram") && !e.cfg.sel.has_disable("tail-vram");
  if (!auto_pol_ok && dyn_loss_mode && !tv_explicit_any && tv_opt_flag) {
    s.cfg.tail_vram = 1;
    if (s.cfg.tail_rank < 0 && !o.count("tail_skip") && e.pick("s3_tail_skip", kern::kAnyFormat, 1)) {
      s.cfg.tail_rank = 7;
      if (!o.count("tail_mode")) s.cfg.tail_mode = 2;
      if (!o.count("tail_where")) s.cfg.tail_where = 0;
    }
  }
  const bool tv_explicit_outer =
      (o.count("tail_vram") && s3_parse_i(o.at("tail_vram")) > 0) ||
      (std::getenv("VX_TAIL_VRAM") && *std::getenv("VX_TAIL_VRAM") && std::atoi(std::getenv("VX_TAIL_VRAM")) > 0);
  if (s.cfg.tail_vram > 0 && (!dyn_loss_mode || !e.pick("s3_tail_vram", kern::kAnyFormat, 1))) {
    if (tv_explicit_outer)
      fail("s3: tail_vram={} requires Default mode (non-reproducible) and --opt-in tail-vram", s.cfg.tail_vram);
    s.cfg.tail_vram = 0;
    cpu_note += "S3: tail_vram skip left out (default-mode opt-in tail-vram only). ";
  }
  if (e.cfg.sel.mode == kern::Mode::Exact) {
    s.cfg.tail_vram = 0;
    s.cfg.tail_depth_vram_rank = -1;
  }
  const bool td_explicit_any =
      o.count("tail_depth") || o.count("tail_depth_vram_rank") ||
      (std::getenv("VX_TAIL_DEPTH") && *std::getenv("VX_TAIL_DEPTH")) ||
      (std::getenv("VX_TAIL_DEPTH_VRAM_RANK") && *std::getenv("VX_TAIL_DEPTH_VRAM_RANK"));
  const bool td_opt_flag = e.cfg.sel.has_opt_in("tail-depth") && !e.cfg.sel.has_disable("tail-depth");
  if (!auto_pol_ok && dyn_loss_mode && !td_explicit_any && td_opt_flag) {
    s.cfg.tail_depth = 1;
    if (!o.count("tail_depth_rank")) s.cfg.tail_depth_rank = 5;
  }
  const bool td_explicit =
      (o.count("tail_depth") && s3_parse_i(o.at("tail_depth")) >= 0) ||
      (o.count("tail_depth_vram_rank") && s3_parse_i(o.at("tail_depth_vram_rank")) > 0) ||
      (std::getenv("VX_TAIL_DEPTH") && *std::getenv("VX_TAIL_DEPTH") && std::atoi(std::getenv("VX_TAIL_DEPTH")) > 0) ||
      (std::getenv("VX_TAIL_DEPTH_VRAM_RANK") && *std::getenv("VX_TAIL_DEPTH_VRAM_RANK") && std::atoi(std::getenv("VX_TAIL_DEPTH_VRAM_RANK")) > 0);
  const bool td_uses_r6 =
      td_r6_auto_selected && s.cfg.tail_depth == 1 && s.cfg.tail_depth_rank >= 6 && s.cfg.tail_depth_vram_rank < 0;
  const char* td_op = td_uses_r6 ? "s3_tail_depth_r6" : "s3_tail_depth";
  if (s.cfg.tail_depth >= 0 && (!dyn_loss_mode || !e.pick(td_op, kern::kAnyFormat, 1))) {
    if (td_explicit)
      fail("s3: tail_depth={} requires Default mode (non-reproducible) and --opt-in tail-depth", s.cfg.tail_depth);
    s.cfg.tail_depth = -1;
    s.cfg.tail_depth_vram_rank = -1;
    cpu_note += "S3: K3 depth skip left out (default-mode opt-in tail-depth only). ";
  }
  if (s.cfg.union_cap >= 0 && (!dyn_loss_mode || !e.pick("s3_union_cap", kern::kAnyFormat, 1))) {
    if (o.count("union_cap"))
      fail("s3: union_cap={} requires Default mode (non-reproducible) and --opt-in union-cap", s.cfg.union_cap);
    s.cfg.union_cap = -1;
    cpu_note += "S3: K2 union cap left out (default-mode opt-in union-cap only). ";
  }
  if (s.cfg.mass_k > 0.f && (!dyn_loss_mode || !e.pick("s3_mass_k", kern::kAnyFormat, 1))) {
    if (o.count("mass_k"))
      fail("s3: mass_k={} requires Default mode (non-reproducible) and --opt-in mass-k", s.cfg.mass_k);
    s.cfg.mass_k = 0.f;
    cpu_note += "S3: K1 dynamic k left out (default-mode opt-in mass-k only). ";
  }
  if (s.cfg.route_tau > 0.f && (!dyn_loss_mode || !e.pick("s3_route_tau", kern::kAnyFormat, 1))) {
    if (o.count("route_tau") || e.cfg.sel.route_tau > 0.f)
      fail("s3: route_tau={} requires Default/fast mode (non-reproducible) without disabling route-tau", s.cfg.route_tau);
    s.cfg.route_tau = 0.f;
    cpu_note += "S3: dynamic route_tau left out (default-mode opt-in route-tau only). ";
  }
  const bool fixed_identity = s.cfg.q2_rank >= 0 ||
      (s.cfg.tail_rank >= 0 && (s.cfg.tail_mode == 0 || s.cfg.tail_where != 0));
  const bool supplied_provenance = o.count("identity_meta") || o.count("identity_meta_sha");
  if (fixed_identity || supplied_provenance) {
    if (fixed_identity && !deferred && (!e.first_stage || !e.last_stage))
      fail("s3: fixed-loss PP requires a common full-model parent; use the prepared load boundary");
    if (!o.count("identity_meta") || !o.count("identity_meta_sha"))
      fail("s3: fixed-loss policies require identity_meta and identity_meta_sha from verified model provenance");
    s.cfg.loss_sha256 = &serve::sha256_hex;
    const auto provenance = plan::load_loss_provenance(o.at("identity_meta"), o.at("identity_meta_sha"), s.cfg.loss_sha256);
    s.cfg.loss_identity = plan::loss_model_identity(e.mf, e.mb, provenance, s.cfg.loss_sha256);
    s.cfg.loss_identity.kv_bytes = e.kv_bytes;
    s.cfg.loss_identity.mtp_bytes = e.cfg.loss_mtp_bytes;
    if (e.dense_bytes > e.dev_bytes || e.kv_bytes > e.dev_bytes - e.dense_bytes)
      fail("s3: fixed-loss S1 allocation tally is inconsistent");
    uint64_t workspace = e.dev_bytes - e.dense_bytes - e.kv_bytes;
    if (!std::isfinite(s.cfg.vram_reserve_gb) || s.cfg.vram_reserve_gb < 0 || s.cfg.vram_reserve_gb > 1e6)
      fail("s3: invalid fixed-loss deferred workspace reservation");
    const uint64_t reserved = static_cast<uint64_t>(s.cfg.vram_reserve_gb * 1e9);
    for (uint64_t part : {e.cfg.loss_workspace_bytes, reserved}) {
      if (part > std::numeric_limits<uint64_t>::max() - workspace)
        fail("s3: fixed-loss workspace tally overflow");
      workspace += part;
    }
    s.cfg.loss_identity.workspace_bytes = workspace;
    if (s.cfg.q2_rank >= 0 || (s.cfg.tail_rank >= 0 && s.cfg.tail_where != 0)) {
      if (!o.count("q2_sha256") || !offload::loss::is_sha256(o.at("q2_sha256")))
        fail("s3: fixed Q2LossTargets require the full-model canonical q2_sha256");
      s.cfg.q2_payload_sha256 = o.at("q2_sha256");
    }
    cpu_note += std::format("fixed-loss provenance {}; other-owner workspace {} bytes (deferred reserve {}); MTP {} bytes; KV {} bytes. ",
        o.at("identity_meta_sha"), workspace, reserved, e.cfg.loss_mtp_bytes, e.kv_bytes);
  }
  // Configure S5 only after registry policy selection. Q2 uses its fixed mask;
  // tier residency never turns Q2 on or replaces that mask - except the Q2 live set candidate (q2_live, its own entry).
  // Defer pool allocation until MoeStage::load() has queried cudaMemGetInfo and allocated GPU VRAM expert arenas.
  s.tier = tier::prepare_for_s3(e, o, s.cfg, cpu_note);
  s.cfg.tier = s.tier.get();
  s.cfg.tier_active = s.tier != nullptr;
  if (s.tier && td_uses_r6 && !td_opt_flag && !td_explicit) {
    s.cfg.tail_depth = -1;
    s.cfg.tail_depth_vram_rank = -1;
    cpu_note += "S3: tail-depth-r6 auto-default off with S5 tier (use --opt-in tail-depth). ";
  }
  s.tail_depth_default_r6 = td_uses_r6 && s.cfg.tail_depth >= 0 && !s.tier;
  if (s.cfg.uma_zerocopy && s.tier && !o.count("inplace")) {
    s.cfg.in_place = true;
    cpu_note += "S3 UMA zero-copy with S5 tier: L1 mapped slots read in-place (zero staging copy). ";
  } else if (s.cfg.in_place && s.tier && !s.cfg.uma_zerocopy) {
    fail("VX_S3 inplace=1 is not supported with an S5 SSD tier outside UMA zero-copy");
  }
  if (s.cfg.q2_live >= 0 && !s.tier) {
    s.cfg.q2_live = -1;
    cpu_note += "S3: Q2 live set off (no S5 tier: nothing is SSD-only). ";
  }
  if (s.cfg.ws_lend && s.tier) {
    s.cfg.ws_lend = false;
    cpu_note += "S3: ws_lend off with the S5 tier (a lent slot may hold the only fast copy of an expert). ";
  }
  if (!ap_hdr.empty()) {
    const std::string ap_msg = ap_hdr + std::format(
        "q2_live={}, tail_skip={}(vram={}), depth={}(miss_r={},vram_r={}), lt={}, g2={}, prior={:.2f}. ",
        s.cfg.q2_live, s.cfg.tail_rank, s.cfg.tail_vram, s.cfg.tail_depth, s.cfg.tail_depth_rank,
        s.cfg.tail_depth_vram_rank, s.cfg.sched.land_table ? 1 : 0, s.cfg.sched.g2_max, s.cfg.prior_floor);
    std::printf("%s\n", ap_msg.c_str());
    cpu_note += ap_msg;
  }
  if (drain_opt == "0" && s.tier) fail("VX_S3 drain=0 with an S5 tier (its sources need the layer drain)");
  if (drain_opt == "auto") s.cfg.layer_drain = s.tier != nullptr || (!s7_opt_env() && drain_pp);
  const bool pf_promo_late = [] {
    const char* s_pt = std::getenv("VX_PF_SLOTS_TRANSIENT");
    return (s_pt && *s_pt) ? (std::atoi(s_pt) == 0) : false;
  }();
  if (s.cfg.ws_lend && !o.count("ws_lend") &&
      ((s.cfg.pf_slots && pf_promo_late) || (s.cfg.pre_launch && (s.cfg.p1_rank >= 0 || s.cfg.layer_drain)))) {
    s.cfg.ws_lend = false;
  }
  if (!s.cfg.layer_drain) cpu_note += "S3 layer drain records off (single stage, no tier; drain=1 keeps them). ";
  s.cfg.tier_error_device = s.tier ? tier::gate_error_device(*s.tier) : nullptr;
  if (s.tier) {
    s.cfg.r4 = false, s.cfg.dn_cc = false;  // CPU-only copies of fixed RAM blobs; the tier moves them
    const char* env_tier_lbw2 = std::getenv("VX_TIER_LOW_BW_SPIN");
    const bool env_lbw_off2 = env_tier_lbw2 && *env_tier_lbw2 && std::atoi(env_tier_lbw2) == 0;
    const bool env_lbw_on2 = env_tier_lbw2 && *env_tier_lbw2 && std::atoi(env_tier_lbw2) != 0;
    bool tier_lbw_spin2 = tier_lbw_spin_stage;
    if (!auto_pol_ok) {
      const auto ci2 = platform::cpu_info();
      const int n_sys2 = std::max(1, static_cast<int>(platform::memory_info().nodes.size()));
      tier_lbw_spin2 = !env_lbw_off2 &&
          (env_lbw_on2 || (ci2.packages <= 1 && n_sys2 <= 2 &&
                           bw_cpu_stage > 0.0 && bw_cpu_stage <= 55.0));
    }
    if (platform::cpu_quota_cores() <= 0.0) {
      if (tier_lbw_spin2) {
        if (!o.count("spin_us")) s.cfg.cpu.spin_us = 2000;
        if (!o.count("join_slack")) s.cfg.sched.join_slack = 3.5;
        if (!o.count("join_floor_us")) s.cfg.sched.join_floor_us = 50.0;
        if (!o.count("wake")) s.cfg.cpu.wake = false;
      } else {
        if (!o.count("spin_us")) s.cfg.cpu.spin_us = 25000;
        if (!o.count("join_slack")) s.cfg.sched.join_slack = 8.0;
        if (!o.count("join_floor_us")) s.cfg.sched.join_floor_us = 1500.0;
      }
    }
  }
  if (s.tier && !o.count("g2_async")) s.cfg.g2_async = false;  // tier source leases end with the window (S3 refuses g2_async there)
  offload::cpu::set_down_sparsity(s.cfg.p2_thr);
  if (o.count("prune_test")) {
    const std::string v = o.at("prune_test");
    const size_t q = v.find(',');
    float gain = 0.f;
    try {
      s.prune_test_row = s3_parse_i(v.substr(0, q));
      gain = q == std::string::npos ? 0.f : s3_parse_f(v.substr(q + 1));
    } catch (const std::exception&) {
      fail("s3: invalid prune_test '{}'", v);
    }
    if (s.prune_test_row < 0 || s.prune_test_row >= 64)
      fail("s3: prune_test row {} out of range [0, 64)", s.prune_test_row);
    int32_t h[3 + 64 + 64] = {};
    float hf[1 + 64] = {};
    h[0] = 1;                       // n
    h[1] = s.prune_test_row;        // order[0]
    for (int r = 0; r < 64; ++r) h[2 + 64 + r] = 0, h[2 + r] = 0;
    h[2 + s.prune_test_row] = 1;    // subtree of the row: itself
    hf[0] = 1.f;                    // lambda (bytes per unit gain)
    hf[1 + s.prune_test_row] = gain;
    VX_CK_ALLOC(cudaMalloc(reinterpret_cast<void**>(&s.d_prune), sizeof h + sizeof hf));
    VX_CK(cudaMemcpy(s.d_prune, h, sizeof h, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(reinterpret_cast<uint8_t*>(s.d_prune) + sizeof h, hf, sizeof hf, cudaMemcpyHostToDevice));
    float* fbase = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(s.d_prune) + sizeof h);
    s.prune = offload::TreePrune{s.d_prune, fbase, s.d_prune + 1, fbase + 1, s.d_prune + 2, s.d_prune + 2 + 64};
  }
  std::vector<offload::LayerBind> lb(e.L.size());
  std::vector<uint32_t> gu_fmts(e.L.size()), dn_fmts(e.L.size());
  for (size_t l = 0; l < e.L.size(); ++l) {
    const auto& w = e.L[l];
    offload::LayerBind& b = lb[l];
    b.t_gu = w.t_gu, b.t_down = w.t_down, b.lane_from_canon = w.lane_from_canon;
    b.slab_gu = w.slab_gu, b.slab_down = w.slab_down, b.blob = w.blob;
    b.gu_row = w.slab_gu / e.D.ff, b.down_row = w.down_row;
    b.gate_host = w.gate_host, b.up_host = w.up_host, b.down_host = w.down_host;
    b.router_dev = w.router.d, b.router_type = w.router.type, b.router_row = w.router.row_bytes;
    b.hc_ffn_norm_dev = w.hc_ffn.norm;
    gu_fmts[l] = static_cast<uint32_t>(kern::lane::base(static_cast<int>(w.t_gu)));
    dn_fmts[l] = w.t_down;
  }
  if (e.cfg.sel.mode == kern::Mode::Exact) {
    if (!e.cfg.sel.verify && !offload::cpu::is_x86_simd(offload::cpu::select_isa()) &&
        !s.cfg.reproducible && !s.cfg.cpu.p_cpus.empty() && s.cfg.sched.policy != offload::SplitPolicy::AllLink &&
        !o.count("split") && !o.count("force")) {
      s.cfg.sched.policy = offload::SplitPolicy::AllLink;
      s.cfg.cpu.p_cpus.clear();
      s.cfg.cpu.e_cpus.clear();
      cpu_note += "S3: CPU lane disabled in Exact mode on non-x86-SIMD host (CPU kernels are unverified; pass --verify to run them). ";
    }
    const bool use_cpu_lane = !s.cfg.reproducible && !s.cfg.cpu.p_cpus.empty() && s.cfg.sched.policy != offload::SplitPolicy::AllLink;
    const std::string bad_s3 = offload::check_selection(e.reg, e.cfg.card, e.cfg.sel, e.cfg.max_rows, gu_fmts, dn_fmts, use_cpu_lane, s.cfg.r4);
    if (!bad_s3.empty())
      fail("s3: Exact mode requires verified S3 entries, missing/unverified: {}", bad_s3);
  }
  if (s.cfg.reproducible || e.cfg.sel.mode != kern::Mode::Default || e.cfg.sel.verify) {
    s.cfg.sched.online_replan = false;
    s.cfg.sched.startup_trial = false;
  } else if (!auto_pol_ok && !s.cfg.cpu.p_cpus.empty()) {
    const char* env_st_man = std::getenv("VX_STARTUP_TRIAL");
    const std::string st_man = o.count("startup_trial") ? o.at("startup_trial")
                             : (env_st_man && *env_st_man) ? std::string(env_st_man)
                             : std::string("auto");
    if (st_man == "1" || st_man == "on") {
      uint64_t exp_tot_m = 0;
      for (const auto& w : e.L) exp_tot_m += static_cast<uint64_t>(w.blob) * static_cast<uint64_t>(e.D.n_expert);
      size_t fb_m = 0, tb_m = 0;
      (void)cudaMemGetInfo(&fb_m, &tb_m);
      const double fv_m = exp_tot_m > 0 ? static_cast<double>(fb_m) / static_cast<double>(exp_tot_m) : 1.0;
      if (fv_m < 0.98) {
        const std::string fp_seed_m = std::format("v2|dev{}|{}|{}", e.cfg.device, e.L.size(), exp_tot_m);
        const std::string fp_m = serve::sha256_hex(fp_seed_m.data(), fp_seed_m.size()).substr(0, 16);
        s.cfg.sched.trial_cache_path = (probe::default_cache_path(fp_m).parent_path() / ("trial_" + fp_m + ".txt")).string();
        s.cfg.sched.trial_candidates[0] = {s.cfg.sched.g2_max, s.cfg.sched.policy, s.cfg.sched.land_credit_us};
        const int alt_g2 = (s.tier && s.cfg.excl == 0) ? 0 : std::clamp(std::max(2, s.cfg.sched.g2_max / 2), 2, 16);
        const offload::SplitPolicy alt_sp = (alt_g2 == s.cfg.sched.g2_max && s.cfg.sched.policy == offload::SplitPolicy::WaterFill)
                                                ? offload::SplitPolicy::FreeToken
                                                : s.cfg.sched.policy;
        s.cfg.sched.trial_candidates[1] = {alt_g2, alt_sp, s.cfg.sched.land_credit_us};
        s.cfg.sched.startup_trial = true;
      }
    }
  }
  s.stage = std::make_unique<offload::MoeStage>(s.cfg, std::move(lb), e.cfg.device);
  s.builtin_moe = o.count("builtin_moe") != 0;
  s.preparation_note = std::move(cpu_note);
  return owned_state;
}

bool plan_placement(Engine::Impl& e, offload::loss::StagePlanRecord& record) {
  auto owned_state = prepare_state(e, true);
  if (!owned_state) return false;
  State& s = *owned_state;
  size_t free_b = 0, total_b = 0;
  VX_CK(cudaMemGetInfo(&free_b, &total_b));
  s.stage->prepare(popularity(e, s.cfg.auto_pop_cache_path), e.link_gbs, free_b);
  const auto p = s.stage->prepared_placement();
  auto add = [&](uint64_t part) {
    if (part > std::numeric_limits<uint64_t>::max() - record.workspace_bytes)
      fail("s3: prepared workspace tally overflow");
    record.workspace_bytes += part;
  };
  // S1 already includes state/buffers/S7/S2 and its deferred S4 reservation.
  // Replace only an explicit S3 reserve override, then add our actual allocation once.
  if (record.prefill_reserve_bytes != p.deferred_reserve_bytes) {
    if (record.prefill_reserve_bytes > record.workspace_bytes) fail("s3: invalid prepared S4 workspace tally");
    record.workspace_bytes -= record.prefill_reserve_bytes;
    record.prefill_reserve_bytes = p.deferred_reserve_bytes;
    add(p.deferred_reserve_bytes);
  }
  add(p.workspace_bytes);
  if (s.tier) add(s.tier->device_bytes());
  record.placement_budget_bytes = p.placement_budget_bytes;
  record.ram_budget_bytes = p.ram_budget_bytes;
  record.planned_global_ids = p.planned_global_ids;
  s.prepared_record = record;
  e.loss_identity_seed = s.cfg.loss_identity;  // preserve the verified, unfinalized preparation seed
  e.loss_parent_required = s.cfg.q2_rank >= 0 ||
      (s.cfg.tail_rank >= 0 && (s.cfg.tail_mode == 0 || s.cfg.tail_where != 0));
  // The existing engine-keyed owner also reclaims a prepared stage if later
  // parent creation/finalization fails. Engine Ready admission still gates execution.
  {
    std::lock_guard<std::mutex> lk(g_states_mu);
    g_states.emplace_back(&e, owned_state.get());
  }
  owned_state.release();
  return true;
}

void seal_placement(Engine::Impl& e, const offload::loss::ProtectedMask& parent) {
  State* s = state_of(e);
  if (!s || !s->plan_deferred || s->materialized) fail("s3: common parent seal has no prepared stage");
  s->stage->seal(parent, s->prepared_record);
  s->plan_sealed = true;
}

// Post-capture dynamic VRAM pool expansion (s3:grow): once all CUDA Graphs are captured (Engine::Impl::after_capture), expand the VRAM expert pool into remaining free HBM
void after_capture(Engine::Impl& e) {
  State* s = state_of(e);
  if (!s || !s->stage || !s->materialized) return;
  const std::string n = s->stage->grow_after_capture();
  e.expert_vram_bytes = s->stage->vram_bytes();
  if (s->stage->ws_lend_enabled() && !s->stage->all_vram_static() && e.cfg.max_requests > 1 &&
      !e.tp_dense_active && e.cfg.ep_world <= 1) {
    offload::MoeStage* stage_ptr = s->stage.get();
    e.slot_lend_cb = [&e, stage_ptr](const std::vector<std::pair<void*, size_t>>& regs, bool allow_open) {
      stage_ptr->ws_set_slot_regions(regs, allow_open);
      e.expert_vram_bytes = stage_ptr->vram_bytes();
    };
    e.kv_pool.reclaim_lent_cb = [&e](int32_t phys) {
      e.reclaim_slot_lend_for(-1, phys);
    };
    e.sync_idle_slot_lend(-1, /*allow_kv_tail=*/true, /*allow_open_now=*/!e.cfg.prefill_allowed, /*force_update=*/true);
  }
  if (n.empty()) return;
  if (!e.place_note.empty() && e.place_note.back() != '\n') e.place_note += "\n  ";
  e.place_note += n;
  std::fflush(stdout);
  std::fputs(n.c_str(), stderr);
}

// Retain captured CUDA Graphs containing dynamic S3 kernel nodes when runtime static fast-path switching is enabled
bool keep_graph(Engine::Impl& e, cudaGraph_t g, cudaGraphExec_t ge) {
  State* s = state_of(e);
  return s && s->stage && s->stage->register_graph_nodes(g, ge);
}
[[maybe_unused]] static const bool kKeepGraphHook = (g_graph_keep_hook = &keep_graph, true);

bool finish_placement(Engine::Impl& e, State& s) {
  if (s.tier) {
    tier::bind_for_s3(*s.tier, *s.stage);
    s.gate = tier::gate_for(e, *s.tier, s.stage->placement().vram_ptr);
    tier::admit_for_s3(e, s.cfg, *s.stage, *s.tier, s.gate);
    // EffectiveCells (s3:gate_elide, default on): the gate reads only experts with a cell S3's fixed static policy computes
    // (a tier admits P3, Q2 rank 8 and static tail rank 7 only, all decided by loss::decide_static from these views)
    if (s.cfg.gate_elide) {
      const auto fb = s.stage->fixed_loss_binding();
      const char* s_wt_fin = std::getenv("VX_S5_WINDOW_TAIL");
      const int wt_fin = (s_wt_fin && *s_wt_fin) ? std::atoi(s_wt_fin) : 0;
      const bool wt_fin_gate =
          e.cfg.sel.mode == kern::Mode::Default && !s.cfg.reproducible &&
          e.pick("s3_tail_skip", kern::kAnyFormat, 1) != nullptr &&
          ((wt_fin >= 2 && wt_fin <= 6) ? (e.pick("s3_tail_skip_aggr", kern::kAnyFormat, 1) != nullptr)
                                        : (wt_fin >= 1 && e.pick("s3_tier_window_tail", kern::kAnyFormat, 1) != nullptr));
      const bool allow_wt =
          fb.tail_mode == 2 && fb.tail_where == 0 && wt_fin >= 1 && wt_fin_gate &&
          (wt_fin == 1 ? fb.tail_rank >= 7 : fb.tail_rank >= wt_fin);
      if (!fb.ready || (fb.tail_rank >= 0 && fb.tail_mode != 0 && !allow_wt))
        fail("s3: gate_elide needs the sealed static fixed-loss binding");
      s.gate.elide = 1;
      s.gate.topk = s.stage->layer_topk_device();
      s.gate.q2_rank = fb.q2_rank;
      s.gate.tail_rank = fb.tail_mode == 0 ? fb.tail_rank : -1;
      s.gate.tail_depth = s.cfg.tail_depth;
      s.gate.tail_depth_rank = s.cfg.tail_depth_rank;
      s.gate.global_layer_begin = fb.global_layer_begin;
      s.gate.q2 = fb.q2_targets;
      s.gate.protected_set = fb.protected_at_plan;
    }
    if (s.cfg.q2_live >= 0) {  // Q2 live set: the gate writes the layer's unread SSD-only experts, k_plan skips their cells
      const auto ql = s.stage->q2_live_set();
      if (!s.gate.elide || !ql.words || !ql.epoch || ql.rank != s.cfg.q2_live)
        fail("s3: q2_live without its device set or the gate's cell policy");
      s.gate.q2_live = ql.rank;
      const auto o_ql = parse_opts(e);
      const char* env_ql_spec = std::getenv("VX_Q2_LIVE_SPEC");
      int ql_spec = o_ql.count("q2_live_spec") ? s3_parse_i(o_ql.at("q2_live_spec"))
                  : (env_ql_spec && *env_ql_spec) ? std::atoi(env_ql_spec)
                  : -1;
      if (ql_spec >= 0) {
        if (e.cfg.sel.mode != kern::Mode::Default || s.cfg.reproducible ||
            !e.pick("s3_q2_live_spec", kern::kAnyFormat, 1))
          fail("VX_S3 q2_live_spec={} requires Default mode (non-reproducible) and --opt-in q2-live-spec", ql_spec);
        if (ql_spec > e.D.n_used)
          fail("VX_S3 q2_live_spec={}: expected -1 (off), 0 (defer all speculative ranks), or 1..{}", ql_spec, e.D.n_used);
        if (ql_spec > 0 && ql_spec < 7 && (!o_ql.count("q2_diag") || o_ql.at("q2_diag") != "1"))
          fail("VX_S3 q2_live_spec={}: rank < 7 requires q2_diag=1", ql_spec);
        if (ql_spec > 0 && ql_spec < s.gate.q2_live && (!o_ql.count("q2_diag") || o_ql.at("q2_diag") != "1"))
          fail("VX_S3 q2_live_spec={} cannot be more aggressive than q2_live={} without q2_diag=1", ql_spec, s.gate.q2_live);
      }
      s.gate.q2_live_spec = ql_spec;
      s.gate.q2_live_words = ql.words;
      s.gate.q2_live_epoch = ql.epoch;
    }
    s.stage->set_gate_dev(s.gate);
    s.tier->start();
    if (s.tier->cold()) s.tier->warm_prior(nullptr);
  }
  e.s3_tier_ssd = (s.tier != nullptr);
  e.expert_vram_bytes = s.stage->vram_bytes();
  e.expert_ram_bytes = s.stage->ram_bytes();
  if (s.cfg.uma_zerocopy && !s.tier) {
    e.n_resident = static_cast<int>(e.L.size()) * e.D.n_expert;
    e.n_ram = 0;
  } else {
    e.n_resident = static_cast<int>(s.stage->prepared_placement().planned_global_ids.size());
    e.n_ram = std::max(0, static_cast<int>(e.L.size()) * e.D.n_expert - e.n_resident);
  }
  // the engine's placement tables are the stage's (S1's built-in Moe of the windows S3 does not serve, S2's own windows,
  // S4's prefill read them). The pool stays the stage's: ram_pool_size 0 and ram_registered false keep the engine's
  // destructor from unmapping or unregistering it.
  {
    const auto pl = s.stage->placement();
    e.d_vram_ptr = pl.vram_ptr;
    e.d_host_ptr = pl.host_ptr;
    e.ram_pool = pl.pool;
    e.ram_pool_dev = pl.pool_dev;
    e.ram_expert_host = pl.host_blobs;
    e.ram_pool_size = 0;
    e.ram_registered = false;
  }
  for (const auto& [b, w] : ext_pinned())
    s.preparation_note += std::format("S3: {:.2f} GB of experts kept resident outside the market ({}). ", b / 1e9, w);
  const std::string stage_rep = s.stage->load_report();
  e.place_note += s.preparation_note + "S3 moving market: " + stage_rep;
  if (e.cfg.sel.mode != kern::Mode::Exact) {
    const bool offloading = e.n_ram > 0 || s.tier != nullptr;
    if (offloading && s.cfg.tail_rank > 0)
      e.record_lossy(s.cfg.tail_rank < 7
                         ? ("tail-skip-r" + std::to_string(s.cfg.tail_rank) + " (opt-in)")
                         : ("tail-skip-r" + std::to_string(s.cfg.tail_rank)));
    if (offloading && s.cfg.tail_defer > 0)
      e.record_lossy("tail-defer (opt-in)");
    if (offloading && s.cfg.late_join)
      e.record_lossy("late-join (opt-in)");
    if (s.cfg.tail_rank > 0 && s.cfg.tail_vram != 0)
      e.record_lossy("tail-vram-r" + std::to_string(s.cfg.tail_rank) + " (opt-in)");
    if (s.cfg.tail_depth >= 0 && (offloading || s.cfg.tail_depth_vram_rank > 0))
      e.record_lossy(s.tail_depth_default_r6 ? "tail-depth-r6" : "tail-depth (opt-in)");
    bool any_p3 = false;
    for (uint8_t k : s.cfg.layer_topk)
      if (k < static_cast<uint8_t>(e.D.n_used)) any_p3 = true;
    if (any_p3)
      e.record_lossy("p3-top8 (opt-in)");
    if (offloading && stage_rep.find("cpu_act=int8 (lossy)") != std::string::npos)
      e.record_lossy("cpu-act-q8");
    if (offloading && s.cfg.cpu.hobbit_q4)
      e.record_lossy("hobbit (opt-in)");
    if (offloading && s.cfg.q2_rank > 0)
      e.record_lossy("q2-r" + std::to_string(s.cfg.q2_rank));
    if (s.tier != nullptr && s.cfg.q2_live > 0)
      e.record_lossy("q2-live-r" + std::to_string(s.cfg.q2_live));
    if (s.tier != nullptr && s.gate.q2_live_spec >= 0)
      e.record_lossy("q2-live-spec (opt-in)");
    if (s.cfg.p1_rank >= 0)
      e.record_lossy("p1-cache-route (opt-in)");
    if (s.cfg.p2_thr > 0.f)
      e.record_lossy("p2-down-sparse (opt-in)");
    if (s.cfg.union_cap >= 0)
      e.record_lossy("union-cap (opt-in)");
    if (s.cfg.mass_k > 0.f)
      e.record_lossy("mass-k (opt-in)");
    if (s.cfg.route_tau > 0.f)
      e.record_lossy("route-tau (opt-in)");
  }
  static bool at_exit_set = false;
  if (!at_exit_set) {
    if (std::atexit(&at_exit) != 0) fail("s3: could not register exit report");
    at_exit_set = true;
  }
  s.materialized = true;
  return true;
}

bool place(Engine::Impl& e) {
  if (State* s = state_of(e)) {
    if (!s->plan_deferred || s->materialized) fail("s3: engine already has a placed state");
    if (!s->plan_sealed) {
      if (e.loss_parent_required) fail("s3: prepared fixed policy requires common parent before load");
      s->stage->seal_local();
      s->plan_sealed = true;
    }
    if (s->tier) s->tier->materialize_pool();
    s->stage->load();
    return finish_placement(e, *s);
  }
  auto owned_state = prepare_state(e, false);
  if (!owned_state) return false;
  State& s = *owned_state;
  size_t free_b = 0, total_b = 0;
  VX_CK(cudaMemGetInfo(&free_b, &total_b));
  s.stage->place(popularity(e, s.cfg.auto_pop_cache_path), e.link_gbs, free_b);
  finish_placement(e, s);
  {
    std::lock_guard<std::mutex> lk(g_states_mu);
    g_states.emplace_back(&e, owned_state.get());
  }
  owned_state.release();
  return true;
}

// Window kinds S3 serves: Decode and Tree. Prefill windows stream their experts themselves (S4). In a Mixed window S3's
// begin / end_window do not run, but S4's decode ride calls run_step with a Decode StepCtx, so S3's steps (window-begin
// kernel, plan) do run there: S3's plan does not read S4's held_experts (its misses are pulled again), and the window-
// begin kernel consumes no patches, victims, or g2 jobs unless before_launch armed the control block.
bool serves(WindowKind k) { return k == WindowKind::Decode || k == WindowKind::Tree; }

bool step(Step st, StepCtx& c) {
  State* gs = state_of(c.e);
  if (!gs || !serves(c.kind)) return false;
  if (!gs->materialized) fail("s3: prepared stage cannot submit work before finalize_load");
  offload::MoeStage& sg = *gs->stage;
  Engine::Impl& e = c.e;
  switch (st) {
    case Step::Input:
      sg.window_begin(c.st);
      return false;  // the engine's input copy and embedding still run
    case Step::HcAttn:
      sg.attn_begin(c.layer, c.R, c.st, view(e));
      return false;
    case Step::Head:
      sg.window_tail(c.st, e.d_hdr);
      return false;
    case Step::Output:
      sg.window_end(c.st);
      return false;
    case Step::HcFfn:
      if (gs->builtin_moe) return false;
      if (c.kind == WindowKind::Tree && e.cfg.spec_stage) return false;
#if defined(CX_ARCH_PACK_AMPERE)
      {
        const uint64_t* svp = (!gs->cfg.diag && gs->prune_test_row < 0 && c.kind == WindowKind::Decode &&
                               !sg.pull_async() && c.st == e.st)
                                  ? sg.static_vram_ptr_fast()
                                  : nullptr;
        if (svp && e.r5_moe_mega_eligible(c.layer, c.R, svp)) {
          e.r5_hc_ffn_deferred = true;
          return true;
        }
      }
#endif
      e.hc_mix(e.L[static_cast<size_t>(c.layer)].hc_ffn, c.R, e.tp_sync_ffn_hc(c.layer));
      return true;
    case Step::Moe:
      if (gs->builtin_moe) return false;  // test: S1's built-in Moe reads the exported tables
      // S2 owns Tree activation/router buffers and invokes S3's plan/pull/join
      // once. S3 still owns its Input/Head/Output window boundaries above.
      if (c.kind == WindowKind::Tree && e.cfg.spec_stage) return false;
      break;
    default:
      return false;
  }
  // ---- the Moe step: S1's step_moe with the S3 plan / pull / join in place of its plan / pull ----
  const int l = c.layer, R = c.R;
  const auto& w = e.L[static_cast<size_t>(l)];
  const int s0 = e.stamp_base(l);
  for (const char* op : {"s3_plan", "s3_pull", "s3_join", "s3_assemble", "s3_pred"}) e.need(op, kern::kAnyFormat, R);
  if (gs->cfg.q2_rank >= 0) e.need(gs->cfg.q2_rank == 7 ? "s3_q2_skip_r7" : "s3_q2_skip", kern::kAnyFormat, R);  // lossy opt-in: refused in exact mode
  if (gs->cfg.tail_rank >= 0) e.need("s3_tail_skip", kern::kAnyFormat, R);  // lossy (DefaultOn)
  if (gs->cfg.tail_rank >= 0 && gs->cfg.tail_vram > 0) e.need("s3_tail_vram", kern::kAnyFormat, R);  // lossy opt-in (OptIn)
  if (gs->cfg.q2_live >= 0) {
    const char* q2l_op = gs->cfg.q2_live == 7 ? "s3_q2_live_r7" : (gs->cfg.q2_live == 8 ? "s3_q2_live_r8" : "s3_q2_live_diag");
    e.need(q2l_op, kern::kAnyFormat, R);
  }
  if (gs->cfg.tail_depth >= 0) e.need(gs->tail_depth_default_r6 ? "s3_tail_depth_r6" : "s3_tail_depth", kern::kAnyFormat, R);
  if (gs->cfg.union_cap >= 0) e.need("s3_union_cap", kern::kAnyFormat, R);
  if (gs->cfg.mass_k > 0.f) e.need("s3_mass_k", kern::kAnyFormat, R);
  if (gs->cfg.route_tau > 0.f) e.need("s3_route_tau", kern::kAnyFormat, R);
  if (gs->cfg.p1_rank >= 0) e.need("s3_cache_route", kern::kAnyFormat, R);  // opt-in lossy pruning / routing levers
  if (!gs->cfg.layer_topk.empty()) e.need("s3_layer_topk", kern::kAnyFormat, R);
  offload::DeviceView v = view(e);
  if (c.kind == WindowKind::Tree || gs->prune_test_row >= 0) v.prune = gs->prune;
  // the online mean gates read mw, which the fused dense-track / Q8S HC mix does not write
  if (e.hc_q8s_will_run(w.hc_ffn) || e.hc_fused(w.hc_ffn, R)) v.mw = nullptr;
  sg.ffn_mixed(l, R, c.st, v);
  if (sg.pull_async()) v.cell_ptr_pull = e.cell_ptr_pull;
#if defined(CX_ARCH_PACK_AMPERE)
  {
    const uint64_t* svp_r5 = (!gs->cfg.diag && !v.prune.n && !v.cell_ptr_pull && c.kind == WindowKind::Decode &&
                              c.st == e.st)
                                 ? sg.static_vram_ptr_fast()
                                 : nullptr;
    if (e.r5_hc_ffn_deferred && e.try_launch_r5_moe_mega(l, R, c.timed, svp_r5, c.st)) {
      sg.layer_end(l, c.st);
      e.stamp(c.timed, s0 + 5);
      return true;
    }
  }
#endif
  const int fs = w.gate_sh.nrows;
  const bool par_shared = e.can_par_shared(R) && !gs->cfg.diag && (c.st == e.st);
  if (par_shared) {
    VX_CK(cudaEventRecord(e.tp_ev0, c.st));
    VX_CK(cudaStreamWaitEvent(e.tp_sh_st, e.tp_ev0, 0));
    e.on_tp_side([&] {
      e.launch_moe_shared_work(w, fs, R, true);
      VX_CK(cudaEventRecord(e.tp_ev1, e.tp_sh_st));
    });
  }
  // Single-GPU all-VRAM 1-launch fused route + plan + Groups prep + xq (+ optional F32/F16/BF16 shg dot product!)
  const uint64_t* svp = (!v.prune.n && !v.cell_ptr_pull) ? sg.static_vram_ptr_fast() : nullptr;
  const int rp_gum = (svp != nullptr) ? e.fused_route_prep_gum(w, l, R, svp) : 0;
  const bool s3_rp_ok = (rp_gum == 0) && sg.can_route_plan();
  const bool def_noninv = (e.cfg.sel.mode == kern::Mode::Default && !e.cfg.sel.require_batch_invariance);
  const bool shg_inlinable = w.shg.lora_slot < 0 && w.shg.ncols == e.D.H && w.shg.nrows == 1 &&
                             kern::hc3::can_inline_shg(w.shg.d, static_cast<int>(w.shg.type), e.D.H);
  const bool fuse_shg = (rp_gum > 0) && shg_inlinable;
  const bool s3_inline_shg = s3_rp_ok && def_noninv && shg_inlinable;
  const bool s3_inline_fqx = s3_rp_ok && def_noninv && e.hc3_sc[0].xq != nullptr &&
                             vx::quant::fitq::is_fitq(static_cast<int>(w.t_gu)) &&
                             (e.D.H % 128) == 0 && e.pick("hc3_expert", kern::kAnyFormat, R) != nullptr;
  if (fuse_shg || s3_inline_shg) {
    e.gemv({{&w.router, e.rlog, e.D.n_expert, EPI_NONE}}, e.mixed, e.D.H, R);
  } else {
    e.gemv({{&w.router, e.rlog, e.D.n_expert, EPI_NONE}, {&w.shg, e.shl, 1, EPI_NONE}}, e.mixed, e.D.H, R);
  }
  const bool fused_rp = (rp_gum > 0) && e.try_fused_route_prep(
      w, l, R, svp, c.st, fuse_shg ? w.shg.d : nullptr, fuse_shg ? static_cast<int>(w.shg.type) : T_F32);
  // Fuse bit 1: the route and the plan in one launch (no tier: the stage refuses it when the SSD gate must run between)
  bool s3_rp_ran = false;
  if (!fused_rp) {
    offload::MoeStage::RouteArgs ra{e.rlog, e.shl, e.chosen, e.wts, e.sg, &e.D};
    if (s3_inline_shg) {
      ra.sh_logit_mut = e.shl;
      ra.shg_w = w.shg.d;
      ra.shg_type = static_cast<int>(w.shg.type);
    }
    if (s3_inline_fqx) ra.fitq_xq = e.hc3_sc[0].xq;
    s3_rp_ran = sg.route_plan(l, R, c.st, v, ra);
    if (!s3_rp_ran) {
      moe_route_kernel<<<R, 512, 0, c.st>>>(e.d_hdr, e.rlog, e.shl, e.D, e.chosen, e.wts, e.sg);
      e.ck();
      if (gs->tier) {
        if (sg.async_gate_active() && v.cell_ptr_pull)
          tier::ssd_gate_post(gs->gate, e.d_hdr, l, e.chosen, sg.ssd_pend_device(), c.st);
        else
          tier::ssd_gate(gs->gate, e.d_hdr, l, e.chosen, c.st);
      }
      sg.plan(l, R, c.st, v);
    }
  }
  const bool xq_ready = s3_rp_ran && s3_inline_fqx;
  e.stamp(c.timed, s0 + 2);
  if (v.cell_ptr_pull) e.launch_experts(w, R, sg.pull_begin(l, c.st), v.cell_ptr_pull, false, xq_ready);  // pulls + pulled cells, joined by sg.join
  else sg.pull(l, c.st);
  e.stamp(c.timed, s0 + 3);
  e.launch_experts(w, R, c.st, nullptr, fused_rp, xq_ready);  // the registry's expert kernels (S1 or dense2) over the GPU cells (cell_ptr 0 = skipped)
  e.stamp(c.timed, s0 + 4);
  if (par_shared) {
    sg.join(l, R, c.st, v);  // exactly-once join, fallback, assemble: dbuf complete before the combine reads it
    VX_CK(cudaStreamWaitEvent(c.st, e.tp_ev1, 0));
    e.launch_moe_combine_or_ss4(l, R, c.st);
  } else {
    sg.shared_begin(l, c.st);  // diag=1 only
    e.launch_moe_shared_work(w, fs, R, false);
    sg.join(l, R, c.st, v);  // exactly-once join, fallback, assemble: dbuf complete before the combine reads it
    const bool use_ss4 = e.ss4_combine_target(l, R) != nullptr;
    if (use_ss4 || !e.step_moe_shared_combine(w, fs, R, c.st)) {
      if (!use_ss4 && e.fusable(Engine::Impl::Fuse::Combine, w.down_sh, R)) {
        e.gemv({{&w.down_sh, e.ds, e.D.H, EPI_NONE}}, e.hs, fs, R, Engine::Impl::Fuse::Combine);
      } else {
        e.gemv({{&w.down_sh, e.ds, e.D.H, EPI_NONE}}, e.hs, fs, R);
        e.launch_moe_combine_or_ss4(l, R, c.st);
      }
    }
  }
  sg.layer_end(l, c.st);  // mandatory source reader completion, independent of diag
  e.stamp(c.timed, s0 + 5);
  return true;
}

std::vector<std::pair<const Engine::Impl*, State*>> pipeline_snapshot(const Engine::Impl& eng) {
  std::lock_guard<std::mutex> lk(g_states_mu);
  size_t self_idx = g_states.size();
  for (size_t i = 0; i < g_states.size(); ++i)
    if (g_states[i].first == &eng) { self_idx = i; break; }
  if (self_idx == g_states.size()) return {};
  size_t b = self_idx;
  while (b > 0 && !g_states[b].first->first_stage) --b;
  size_t ed = self_idx + 1;
  while (ed < g_states.size() && !g_states[ed - 1].first->last_stage) ++ed;
  return {g_states.begin() + static_cast<std::ptrdiff_t>(b), g_states.begin() + static_cast<std::ptrdiff_t>(ed)};
}

void begin_window(Engine::Impl& e, const WindowIn& w) {
  State* gs = state_of(e);
  if (!gs || !serves(w.kind)) return;
  g_last = gs;
  if (gs->prune_test_row >= 0)  // a dropped row stays dropped for its window only (S2 clears its own array likewise)
    VX_CK(cudaMemsetAsync(gs->d_prune + 2 + 64, 0, 64 * sizeof(int32_t), e.st));
  auto shares_cpu_cores = [](const State* a, const State* b) {
    if (!a || !b) return false;
    for (const auto& ca : a->cfg.cpu.p_cpus)
      for (const auto& cb : b->cfg.cpu.p_cpus)
        if (ca.package == cb.package && ca.core == cb.core) return true;
    return false;
  };
  const int l1_pw_env = [] {
    const char* s = std::getenv("VX_L1_PW");
    if (!s || !*s || std::strcmp(s, "auto") == 0) return -1;
    return std::atoi(s);
  }();
  const auto pipe = pipeline_snapshot(e);
  const size_t p_stages = pipe.empty() ? 1 : pipe.size();
  const bool l1_pw_on = (l1_pw_env >= 0 ? (l1_pw_env == 1 || l1_pw_env == 2) : (p_stages > 1)) && (p_stages > 1);
  bool defer_cpu = false;
  uint32_t* next_wo = nullptr;
  const bool multi_s7 = s7_opt_env() && p_stages > 1;
  const bool handoff_s7 = multi_s7 && !e.s7_wavefront && !(l1_pw_on && w.kind == WindowKind::Tree);
  if (handoff_s7) {
    bool found_self = false;
    for (const auto& [pe_impl, st] : pipe) {
      const bool has_cpu = st && st->stage && !st->stage->all_vram_static() && shares_cpu_cores(gs, st);
      if (pe_impl == &e) {
        found_self = true;
      } else if (!found_self) {
        if (has_cpu) defer_cpu = true;
      } else if (has_cpu && !next_wo) {
        next_wo = st->stage->window_open_dev();
      }
    }
  }
  gs->stage->set_defer_cpu_open(defer_cpu, next_wo, multi_s7);
  gs->stage->before_launch(e.epoch, static_cast<int>(w.rows.size()));
  if (gs->tier) {
    std::map<int, double> rows;
    for (const auto& r : w.rows) rows[r.req] += 1.0;
    gs->stage->set_conv_rows({rows.begin(), rows.end()});
  }
  {  // price mode: requests in this window's rows, S3 engines (S7 pipeline stages) in this pipeline
    std::vector<int> reqs;
    for (const auto& r : w.rows)
      if (std::find(reqs.begin(), reqs.end(), r.req) == reqs.end()) reqs.push_back(r.req);
    gs->stage->set_window_mode(static_cast<int>(reqs.size()), s7_opt_env() ? 1 : static_cast<int>(p_stages));
  }
  gs->t0.store(static_cast<double>(platform::now_ns()) * 1e-3, std::memory_order_relaxed);
}

void end_window(Engine::Impl& e, const WindowIn& w, StepOut&) {
  State* gs = state_of(e);
  if (!gs || !serves(w.kind)) return;
  const double now_us = static_cast<double>(platform::now_ns()) * 1e-3;
  const double win_us = now_us - gs->t0.load(std::memory_order_relaxed);
  const auto pipe = pipeline_snapshot(e);
  const size_t p_stages = pipe.empty() ? 1 : pipe.size();
  if (s7_opt_env() && p_stages > 1) {
    auto shares_cpu_cores = [](const State* a, const State* b) {
      if (!a || !b) return false;
      for (const auto& ca : a->cfg.cpu.p_cpus)
        for (const auto& cb : b->cfg.cpu.p_cpus)
          if (ca.package == cb.package && ca.core == cb.core) return true;
      return false;
    };
    const int l1_pw_env = [] {
      const char* s = std::getenv("VX_L1_PW");
      if (!s || !*s || std::strcmp(s, "auto") == 0) return -1;
      return std::atoi(s);
    }();
    const bool l1_pw_on = (l1_pw_env >= 0 ? (l1_pw_env == 1 || l1_pw_env == 2) : (p_stages > 1)) && (p_stages > 1);
    const bool handoff_s7 = !e.s7_wavefront && !(l1_pw_on && w.kind == WindowKind::Tree);
    gs->stage->close_cpu_window();
    bool found_self = false;
    for (size_t i = 0; i < pipe.size(); ++i) {
      if (pipe[i].first == &e) {
        found_self = true;
        if (i + 1 < pipe.size() && pipe[i + 1].second)
          pipe[i + 1].second->t0.store(now_us, std::memory_order_relaxed);
      } else if (found_self && handoff_s7) {
        State* ngs = pipe[i].second;
        if (ngs && ngs->stage && !ngs->stage->all_vram_static() && shares_cpu_cores(gs, ngs)) {
          ngs->stage->open_cpu_window();
          break;
        }
      }
    }
    if (!gs->tier) {
      gs->stage->async_after_begin(e.epoch, win_us);
      return;
    }
  }
  gs->stage->after_sync(e.epoch, win_us);
}

void abort_window(Engine::Impl& e, bool victims_untouched) {
  if (State* gs = state_of(e); gs && gs->stage) gs->stage->abort_window(e.st, victims_untouched);
}

}  // namespace s3track

// Report access for the CLI (declared in offload/moe_stage.h): the S3 stage of this process, nullptr if off.
}  // namespace vx::gpu

namespace vx::offload {
// Legacy helpers for serialized PP. The last-begun stage and broadcast controls are not a lane/window API.
MoeStage* stage_for_engine(uint64_t engine_id) {
  if (engine_id == 0) return nullptr;
  std::lock_guard<std::mutex> lk(vx::gpu::s3track::g_states_mu);
  for (const auto& entry : vx::gpu::s3track::g_states)
    if (entry.first->engine_id == engine_id && entry.second->materialized) return entry.second->stage.get();
  return nullptr;
}
void set_tier_window_for_engine(uint64_t engine_id, const std::vector<std::pair<int, double>>& rows) {
  using namespace vx::gpu::s3track;
  State* found = nullptr;
  size_t n_states = 0;
  {
    std::lock_guard<std::mutex> lk(g_states_mu);
    n_states = g_states.size();
    for (const auto& entry : g_states) {
      if (entry.first->engine_id == engine_id) { found = entry.second; break; }
    }
  }
  if (!found) fail("s3: direct tier window has no stage for engine {}", engine_id);
  State& s = *found;
  if (!s.stage || !s.materialized || !s.tier || rows.empty())
    fail("s3: direct tier window needs its materialized owner and actual request rows");
  s.stage->set_conv_rows(rows);  // owned copy, never the S2 host-input pointer
  s.stage->set_window_mode(static_cast<int>(rows.size()), static_cast<int>(n_states));
}
void end_tier_conversation_for_engine(uint64_t engine_id, int conv) {
  using namespace vx::gpu::s3track;
  State* found = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_states_mu);
    for (const auto& entry : g_states) {
      if (entry.first->engine_id == engine_id) { found = entry.second; break; }
    }
  }
  if (!found) fail("s3: direct tier close has no stage for engine {}", engine_id);
  State& s = *found;
  if (!s.stage || !s.materialized || !s.tier)
    fail("s3: direct tier close needs its materialized owner");
  s.tier->end_conversation(conv);  // after the standalone main window and its after_sync have ended
}
void demand_gate_for_engine(uint64_t engine_id, int local_layer, cudaStream_t st, const DeviceView& view) {
  using namespace vx::gpu::s3track;
  State* found = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_states_mu);
    for (const auto& entry : g_states) {
      if (entry.first->engine_id == engine_id) { found = entry.second; break; }
    }
  }
  if (!found) fail("s3: direct demand gate has no stage for engine {}", engine_id);
  State& s = *found;
  if (!s.stage || !s.materialized ||
      local_layer < 0 || local_layer >= s.cfg.n_layers || !view.hdr || !view.rows || !view.chosen)
    fail("s3: direct demand gate requires actual layer/window/row/routing bindings");
  if (!s.tier) return;
  if (!s.stage->fixed_loss_binding().ready)
    fail("s3: direct SSD demand gate requires actual fixed-loss bindings");
  auto gate = s.gate;  // immutable owner and table bindings; never retain the caller row pointer
  gate.rows = static_cast<const exec::Row*>(view.rows);
  gate.rows_cap = std::min(gate.rows_cap, s.cfg.max_rows);
  if (s.stage->async_gate_active() && view.cell_ptr_pull)
    tier::ssd_gate_post(gate, static_cast<const exec::WindowHeader*>(view.hdr), local_layer, view.chosen,
                        s.stage->ssd_pend_device(), st);
  else
    tier::ssd_gate(gate, static_cast<const exec::WindowHeader*>(view.hdr), local_layer, view.chosen, st);
  VX_CK(cudaGetLastError());
}

MoeStage* current_stage() {
  using namespace vx::gpu::s3track;
  std::lock_guard<std::mutex> lk(g_states_mu);
  if (g_last) {
    bool alive = false;
    for (const auto& entry : g_states) {
      if (entry.second == g_last) {
        alive = entry.second->materialized;
        break;
      }
    }
    if (alive) return g_last->stage.get();
    g_last = nullptr;
  }
  for (const auto& entry : g_states)
    if (entry.second->materialized) return entry.second->stage.get();
  return nullptr;
}
void set_tree_prune(const TreePrune& p) {
  std::lock_guard<std::mutex> lk(vx::gpu::s3track::g_states_mu);
  for (const auto& entry : vx::gpu::s3track::g_states) entry.second->prune = p;
}
void hold_placement(bool on) {
  std::vector<vx::gpu::s3track::State*> snap;
  {
    std::lock_guard<std::mutex> lk(vx::gpu::s3track::g_states_mu);
    for (const auto& entry : vx::gpu::s3track::g_states)
      if (entry.second->materialized) snap.push_back(entry.second);
  }
  for (auto* s : snap) s->stage->hold(on);
}
void note_pinned(uint64_t bytes, const std::string& what) { vx::gpu::s3track::ext_pinned().push_back({bytes, what}); }
void reset_process_state() {
  {
    std::lock_guard<std::mutex> lk(vx::gpu::s3track::g_states_mu);
    if (!vx::gpu::s3track::g_states.empty()) fail("s3: reset_process_state with a loaded engine");
  }
  vx::gpu::s3track::ext_pinned().clear();
  offload::cpu::set_down_sparsity(0.f);
  offload::cpu::set_prefetch(0, 32);
  offload::cpu::set_gu_noinline(true);
  restore_host_thread_affinity();
}
SsdRegime ssd_regime() {
  SsdRegime r;
  std::vector<vx::gpu::s3track::State*> snap;
  {
    std::lock_guard<std::mutex> lk(vx::gpu::s3track::g_states_mu);
    for (const auto& entry : vx::gpu::s3track::g_states)
      if (entry.second->materialized && entry.second->stage) snap.push_back(entry.second);
  }
  for (auto* s : snap) {
    const SsdRegime x = s->stage->regime();
    if (!r.stage || x.ssd_only > r.ssd_only) r = x;
  }
  return r;
}
}  // namespace vx::offload

namespace vx::gpu {
const Track kS3Track{"s3", &s3track::add_kernels, &s3track::place, nullptr, &s3track::step, &s3track::begin_window, &s3track::end_window, nullptr,
                     nullptr, nullptr, &s3track::unload, &s3track::begin_close, &s3track::drain, exec::kReleaseOffload,
                     nullptr, &s3track::plan_placement, &s3track::seal_placement, &s3track::after_capture, &s3track::abort_window};
VX_TRACK(kS3Track);
}  // namespace vx::gpu
