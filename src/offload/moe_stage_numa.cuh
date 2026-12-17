// =====================================================================================================================
// MODULE MAP & CONTRIBUTOR GUIDE: src/offload/moe_stage_numa.cuh
// =====================================================================================================================
// Included in-place by `src/offload/moe_stage_host.cuh` inside `namespace vx::offload`.
// Responsibilities:
//   - Host NUMA & 2 MB Transparent Huge Page (THP) pool primitives (`st_page_nodes`, `st_prefer_node`,
//     `st_thread_bind_node`, `st_move_to_node`, `st_pool_alloc`, `st_pool_free`).
//   - `MoeStage::Impl` member declarations, including the 2 MB THP pinned shared-host communication arena (`sh_host`),
//     unified VRAM market (`mk`), link scheduler (`sc`), CPU worker lane (`lane`), and S5 SSD tier bridge (`tier`).
//   - Constructor/destructor, Linux worker-core affinity registry (`stage_worker_registry`, `pin_host_thread`),
//     post-capture VRAM growth (`grow_after_capture`), CPU expert tile geometry (`build_geometry`, `geom_rounds`),
//     and scoped NUMA memory-policy binding (`ScopedStageNuma`).
// =====================================================================================================================
namespace {
double st_now_s() { return static_cast<double>(platform::now_ns()) * 1e-9; }

// ---- NUMA page residency diagnostics for the pinned expert pool, worker core frequency sampling, and optional
// single-node binding via s3:pool_node.
constexpr size_t kPlaceStep = 2u << 20;  // one page per 2 MB (the THP size)
constexpr int kPlaceNodes = 64;
// Bytes of [p, p + bytes) by NUMA node (index kPlaceNodes = not present / not known): move_pages with nodes = NULL is
// a query (nothing moves). The first page of every 2 MB stands for the 2 MB.
std::vector<uint64_t> st_page_nodes(const void* p, size_t bytes) {
  std::vector<uint64_t> by(kPlaceNodes + 1, 0);
#if defined(__linux__)
  const size_t n = (bytes + kPlaceStep - 1) / kPlaceStep;
  std::vector<void*> pages;
  std::vector<int> st;
  for (size_t i0 = 0; i0 < n; i0 += 4096) {
    const size_t m = std::min<size_t>(4096, n - i0);
    pages.resize(m);
    st.assign(m, -1);
    for (size_t i = 0; i < m; ++i) pages[i] = static_cast<char*>(const_cast<void*>(p)) + (i0 + i) * kPlaceStep;
    const bool ok = syscall(SYS_move_pages, 0, m, pages.data(), nullptr, st.data(), 0) == 0;
    for (size_t i = 0; i < m; ++i) {
      const size_t b = std::min(kPlaceStep, bytes - (i0 + i) * kPlaceStep);
      by[ok && st[i] >= 0 && st[i] < kPlaceNodes ? static_cast<size_t>(st[i]) : kPlaceNodes] += b;
    }
  }
#else
  (void)p;
  by[kPlaceNodes] = bytes;
#endif
  return by;
}
std::string st_nodes_str(const std::vector<uint64_t>& by) {
  std::string s;
  for (int i = 0; i <= kPlaceNodes; ++i)
    if (by[static_cast<size_t>(i)]) s += std::format("{}{} {:.2f}", s.empty() ? "" : ", ", i == kPlaceNodes ? std::string("unknown") : "node " + std::to_string(i), by[static_cast<size_t>(i)] / 1e9);
  return s + " GB";
}
#if defined(__linux__)
// mbind(MPOL_PREFERRED = 1) of a region, before its first touch (no move flags)
bool st_prefer_node(void* p, size_t bytes, int node) {
  if (node < 0 || node >= kPlaceNodes) return false;
  unsigned long mask[kPlaceNodes / 64 + 1] = {};
  mask[node / 64] |= 1ul << (node % 64);
  return syscall(SYS_mbind, p, bytes, 1, mask, static_cast<unsigned long>(kPlaceNodes + 1), 0u) == 0;
}
bool st_thread_bind_node(int node) {
  if (node < 0 || node >= kPlaceNodes) return false;
  unsigned long mask[kPlaceNodes / 64 + 1] = {};
  mask[node / 64] |= 1ul << (node % 64);
  return syscall(SYS_set_mempolicy, 2 /* MPOL_BIND */, mask, static_cast<unsigned long>(kPlaceNodes + 1)) == 0;
}
bool st_thread_prefer_node(int node) {
  if (node < 0 || node >= kPlaceNodes) return false;
  unsigned long mask[kPlaceNodes / 64 + 1] = {};
  mask[node / 64] |= 1ul << (node % 64);
  return syscall(SYS_set_mempolicy, 1 /* MPOL_PREFERRED */, mask, static_cast<unsigned long>(kPlaceNodes + 1)) == 0;
}
void st_thread_default_policy() {
  syscall(SYS_set_mempolicy, 0 /* MPOL_DEFAULT */, nullptr, 0ul);
}
// Moves every 4 KB page of the 2 MB steps that are not on `node` to it (move_pages with a target node: the new page is
// allocated on that node only, reclaiming its page cache if needed; a page that does not fit keeps its place).
// Returns {bytes moved, bytes that stayed}.
std::pair<uint64_t, uint64_t> st_move_to_node(void* p, size_t bytes, int node) {
  const size_t n = (bytes + kPlaceStep - 1) / kPlaceStep;
  std::vector<void*> q(n);
  std::vector<int> st(n, -1);
  for (size_t i = 0; i < n; ++i) q[i] = static_cast<char*>(p) + i * kPlaceStep;
  if (syscall(SYS_move_pages, 0, n, q.data(), nullptr, st.data(), 0) != 0) return {0, 0};
  std::vector<void*> pages;
  for (size_t i = 0; i < n; ++i)
    if (st[i] != node)
      for (size_t o = 0; o < kPlaceStep && i * kPlaceStep + o < bytes; o += 4096) pages.push_back(static_cast<char*>(p) + i * kPlaceStep + o);
  uint64_t moved = 0, stayed = 0;
  std::vector<int> to, res;
  for (size_t i0 = 0; i0 < pages.size(); i0 += 65536) {
    const size_t m = std::min<size_t>(65536, pages.size() - i0);
    to.assign(m, node);
    res.assign(m, -1);
    syscall(SYS_move_pages, 0, m, pages.data() + i0, to.data(), res.data(), 2 /* MPOL_MF_MOVE: our pages only */);
    for (size_t i = 0; i < m; ++i) (res[i] == node ? moved : stayed) += 4096;
  }
  return {moved, stayed};
}
// AnonHugePages of the mapping that starts at p (/proc/self/smaps), bytes; -1 = not found
int64_t st_thp_bytes(const void* p) {
  std::ifstream f("/proc/self/smaps");
  std::string line;
  bool in = false;
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  while (std::getline(f, line)) {
    const size_t dash = line.find('-');
    if (dash != std::string::npos && dash > 0 && dash < 17 && std::isxdigit(static_cast<unsigned char>(line[0])) && line.find(' ') > dash) {
      in = std::stoull(line.substr(0, dash), nullptr, 16) == a;
      continue;
    }
    if (in && line.rfind("AnonHugePages:", 0) == 0) return std::stoll(line.substr(14)) * 1024;
  }
  return -1;
}
// MemFree and FilePages of a node (/sys/devices/system/node/nodeN/meminfo), GB
std::pair<double, double> st_node_mem(int node) {
  std::ifstream f("/sys/devices/system/node/node" + std::to_string(node) + "/meminfo");
  std::string line;
  double fr = -1, fp = -1;
  while (std::getline(f, line)) {
    const auto num = [&](const char* k) {
      const size_t at = line.find(k);
      return at == std::string::npos ? -1.0 : std::stod(line.substr(at + std::strlen(k))) * 1024 / 1e9;
    };
    if (line.find("MemFree:") != std::string::npos) fr = num("MemFree:");
    if (line.find("FilePages:") != std::string::npos) fp = num("FilePages:");
  }
  return {fr, fp};
}
// Safe allocatable bytes on a NUMA node from /sys/devices/system/node/nodeN/meminfo (MemFree + reclaimable page cache minus headroom)
uint64_t st_node_avail_bytes(int node) {
  std::ifstream f("/sys/devices/system/node/node" + std::to_string(node) + "/meminfo");
  if (!f) return 0;
  std::string line;
  double mem_total_b = 0.0, mem_free_b = -1.0, file_pages_b = 0.0, sreclaim_b = 0.0;
  while (std::getline(f, line)) {
    const auto parse_kb = [&](const char* k) -> double {
      const size_t at = line.find(k);
      return at == std::string::npos ? -1.0 : std::stod(line.substr(at + std::strlen(k))) * 1024.0;
    };
    if (line.find("MemTotal:") != std::string::npos) mem_total_b = std::max(0.0, parse_kb("MemTotal:"));
    else if (line.find("MemFree:") != std::string::npos) mem_free_b = parse_kb("MemFree:");
    else if (line.find("FilePages:") != std::string::npos) file_pages_b = std::max(0.0, parse_kb("FilePages:"));
    else if (line.find("SReclaimable:") != std::string::npos) sreclaim_b = std::max(0.0, parse_kb("SReclaimable:"));
  }
  if (mem_free_b < 0.0) return 0;
  const double reclaim_b = sreclaim_b + 0.50 * file_pages_b;
  const double reserve_b = std::min(1.5e9, 0.08 * mem_total_b);
  const double avail_b = mem_free_b + reclaim_b - reserve_b;
  return avail_b > 0.0 ? static_cast<uint64_t>(avail_b) : 0;
}
#endif
inline uint64_t linux_anon_hugepages_kb() {
#if defined(__linux__)
  std::ifstream f("/proc/self/smaps_rollup");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("AnonHugePages:", 0) == 0) {
      return static_cast<uint64_t>(std::stoull(line.substr(14)));
    }
  }
#endif
  return 0;
}
template <class T>
bool cpu_info_has_avx2(const T& ci) {
  if constexpr (requires { ci.avx2; }) return static_cast<bool>(ci.avx2) && cpu::is_x86_simd(cpu::select_isa());
  else {
    (void)ci;
    return cpu::is_x86_simd(cpu::select_isa());
  }
}
inline bool host_cpu_has_avx2() { return cpu_info_has_avx2(platform::cpu_info()); }
// the P0 (nominal) clock, MHz: what MPERF counts at (cpufreq cpuinfo_max_freq without boost); < 0 = not known
double st_p0_mhz() {
#if defined(__linux__)
  std::ifstream f("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq");
  double khz = -1;
  if (f >> khz && khz > 0) return khz / 1e3;
#endif
  return -1;
}
void* st_pool_alloc(size_t bytes) {
#if defined(__linux__)
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) fail("s3: mmap of {} bytes failed", bytes);
  madvise(p, bytes, MADV_HUGEPAGE);  // Back pinned pool with 2 MB Transparent Huge Pages before cudaHostRegister
  return p;
#else
  void* p = _aligned_malloc(bytes, 2 * 1024 * 1024);
  if (!p) fail("s3: allocation of {} bytes failed", bytes);
  return p;
#endif
}
void st_pool_free(void* p, size_t bytes) {
  if (!p || bytes == 0) return;
#if defined(__linux__)
  munmap(p, bytes);
#else
  (void)bytes;
  _aligned_free(p);
#endif
}
}  // namespace

struct MoeStage::Impl {
  StageConfig cfg;
  std::vector<LayerBind> L;
  int device = 0;
  int sm_count = 0;
  vx::gpu::ArchTraits arch_traits = vx::gpu::arch_traits_for(700);
  uint64_t thp_before_kb = 0, thp_after_kb = 0;
  bool thp_ok = false;
  int NL = 0, E = 0, H = 0, HC = 0, FF = 0, NC = 0, MR = 0, IR = 0, NU = 0;
  gpu::Dev D{};
  std::vector<void*> dallocs;
  uint64_t dev_bytes = 0, arena_bytes = 0;
  std::vector<void*> arenas;
  Layout lay;
  uint8_t *sh_host = nullptr, *sh_dev = nullptr;
  size_t sh_alloc_size = 0;
  bool sh_reg = false;
  gpu::HostCtl *ctl = nullptr, *ctl_dev = nullptr;
  gpu::HostRep *rep = nullptr, *rep_dev = nullptr;
  void* pool = nullptr;
  size_t pool_size = 0;
  bool pool_reg = false;
  bool pool_host_alloc = false;
  std::vector<void*> pool_fallback_chunks;
  bool static_excl_active = false;
  int static_excl_mode_used = -1;
  uint64_t static_excl_usable_ram_b = 0;
  bool uniform_prior = false;
  bool zero_wb_on = true;
  bool tier_fill_only = false;
  std::vector<int8_t> expert_numa_node;
  std::vector<std::pair<uint64_t, size_t>> pool_reg_spans;
  uint8_t* pool_dev = nullptr;
  uint8_t* r4buf = nullptr;
  size_t r4_size = 0;
  uint8_t* ccbuf = nullptr;  // chunk-contiguous down copies (s3:dn_cc)
  size_t cc_size = 0;
  std::string q2_note;  // fixed numerical policy, never a live-tier membership view
  std::shared_ptr<const loss::ProtectedMask> protected_mask;
  std::shared_ptr<const loss::Q2Mask> q2_mask;
  uint32_t* q2_words = nullptr;
  uint32_t* protected_words = nullptr;
  uint32_t* q2_live_words = nullptr;  // Q2 live set (StageConfig::q2_live): the S5 gate's rows and their window epochs
  uint32_t* q2_live_epoch = nullptr;
  bool plan_prepared = false, plan_sealed = false, load_started = false;
  PreparedPlacement prepared;
  std::vector<size_t> prepared_order;
  std::vector<int> prepared_class_count;
  uint64_t prepared_used = 0, prepared_total_experts = 0;
  double preparation_started_s = 0, preparation_elapsed_s = 0;
  bool placement_ready = false;  // set only after all placement/seal/upload steps return successfully
  bool dflash2_allocated = false;  // set once co-resident DFlash2/DMTP is already reflected in cudaMemGetInfo()
  bool all_vram_static = false;  // VX_S7_OPT: all experts of this stage fit statically in VRAM
  // Runtime static fast-path state: avs_switch = stage can switch at runtime (avs_try_on); avs_now = currently active
  bool avs_switch = false, avs_now = false;
  int* avs_rt_dev = nullptr;  // the device flag the graphs' S3 kernels read (Dev::avs_rt)
  uint64_t avs_on_count = 0;
  std::vector<std::pair<cudaGraphExec_t, cudaGraphNode_t>> avs_nodes;  // dynamic S3 kernel nodes switched off while avs_now
  bool register_graph_nodes(cudaGraph_t g, cudaGraphExec_t ge) {
    if (!avs_switch || !avs_rt_dev) return false;
    const void* fns[] = {reinterpret_cast<const void*>(&gpu::k_window_begin), reinterpret_cast<const void*>(&gpu::k_window_begin2),
                         reinterpret_cast<const void*>(&gpu::k_pull), reinterpret_cast<const void*>(&gpu::k_pull_ssd),
                         reinterpret_cast<const void*>(&gpu::k_pull_ssd_pipe),
                         reinterpret_cast<const void*>(&gpu::k_join),
                         reinterpret_cast<const void*>(&gpu::k_fallback), reinterpret_cast<const void*>(&gpu::k_assemble),
                         reinterpret_cast<const void*>(&gpu::k_post), reinterpret_cast<const void*>(&gpu::k_g2_pull<true>),
                         reinterpret_cast<const void*>(&gpu::k_g2_pull<false>), reinterpret_cast<const void*>(&gpu::k_carry_inj),
                         reinterpret_cast<const void*>(&gpu::k_window_end)};
    size_t n = 0;
    VX_CK(cudaGraphGetNodes(g, nullptr, &n));
    std::vector<cudaGraphNode_t> nodes(n);
    if (n) VX_CK(cudaGraphGetNodes(g, nodes.data(), &n));
    size_t found = 0;
    for (cudaGraphNode_t nd : nodes) {
      cudaGraphNodeType ty;
      VX_CK(cudaGraphNodeGetType(nd, &ty));
      if (ty != cudaGraphNodeTypeKernel) continue;
      cudaKernelNodeParams kp{};
      VX_CK(cudaGraphKernelNodeGetParams(nd, &kp));
      if (std::find(std::begin(fns), std::end(fns), kp.func) == std::end(fns) || !kp.kernelParams || !kp.kernelParams[0]) continue;
      if (static_cast<const gpu::Dev*>(kp.kernelParams[0])->avs_rt != avs_rt_dev) continue;  // another stage's kernel
      avs_nodes.push_back({ge, nd});
      ++found;
      if (avs_now) VX_CK(cudaGraphNodeSetEnabled(ge, nd, 0));
    }
    return found > 0;
  }
  void avs_nodes_enable(bool on) {
    for (const auto& [ge, nd] : avs_nodes) VX_CK(cudaGraphNodeSetEnabled(ge, nd, on ? 1 : 0));
  }
  bool defer_cpu_open = false;   // VX_S7_OPT: non-first PP stages open CPU window when previous stage finishes
  bool s7_cpu_handoff = false;   // VX_S7_OPT: GPU join_body on l == NL - 1 closes own window_open and opens next_window_open_dev
  uint32_t* next_window_open_dev = nullptr;
  static bool vx_s7_opt_on() {
    const char* s = std::getenv("VX_S7_OPT");
    return !s || !*s || std::atoi(s) != 0;
  }
  bool all_vram_static_fast() const {  // per window (host work, S7 CPU-window handoff, stats): static at load or now
    return (all_vram_static || avs_now) && (cfg.a6 & 1) && !(cfg.mass_k > 0.f) && !(cfg.route_tau > 0.f) && !drain_owner && !slog &&
           !cfg.count_sums && !cfg.miss_ranks && cfg.p1_rank < 0 && cfg.q2_rank < 0 && !cfg.tail_defer &&
           !(cfg.tail_rank >= 0 && cfg.tail_mode == 0 &&
             prepared_order.size() < static_cast<size_t>(NL) * static_cast<size_t>(E)) &&
           !source_window;
  }
  bool static_at_load() const {  // Graph-capture static state (runtime-switched stages capture dynamic graphs)
    return all_vram_static && (cfg.a6 & 1) && !(cfg.mass_k > 0.f) && !(cfg.route_tau > 0.f) && !drain_owner && !slog &&
           !cfg.count_sums && !cfg.miss_ranks && cfg.p1_rank < 0 && cfg.q2_rank < 0 && !cfg.tail_defer &&
           !(cfg.tail_rank >= 0 && cfg.tail_mode == 0 &&
             prepared_order.size() < static_cast<size_t>(NL) * static_cast<size_t>(E)) &&
           !source_window;
  }
  int held = 0;         // hold(true) count: no victims while > 0
  // s3:ws_lend: S4's prefill workspace + idle request-slot buffers as lent market slots between prefill/slot activations
  bool ws_carved = false, ws_open = false, ws_pf_active = false;
  int ws_slots = 0;
  uint64_t ws_bytes_lent = 0, ws_lends = 0, ws_reclaims = 0, ws_dropped = 0, ws_fill_items = 0, ws_fill_bytes = 0;
  uint64_t ws_slot_bytes_now = 0, ws_slot_bytes_peak = 0, ws_slot_lends = 0, ws_slot_reclaims = 0;
  std::vector<std::pair<void*, size_t>> ws_pf_regions, ws_slot_regions, ws_carved_regions;
  double ws_fill_s = 0, ws_reclaim_s = 0;
  uint64_t pre_cancels = 0, pre_redos = 0;  // Pre-launched windows cancelled at workspace reclaim/lend and re-prepared
  uint64_t test_ws_cycles = 0, test_ws_calls = 0;  // workspace-cycle test hook counts / pre_begin calls seen
  std::vector<int> ws_last_dropped;  // the items the last reclaim took out of the lent slots, in (class, slot) order
  std::vector<uint64_t> host_ptr;  // device-mapped addresses, 0 = not in RAM
  std::vector<HostExpert> hex;
  std::vector<std::vector<uint8_t>> hobbit_shadows;  // v0.5.0 M6-A HOBBIT Q4_0 shadow pool (owned)
  std::unique_ptr<MovingMarket> mk;
  P1WindowLease p1_lease;
  uint64_t* p1_ready_host = nullptr;
  std::unique_ptr<Scheduler> sc;
  std::unique_ptr<CpuLane> lane;
  LayerDrainRecord* drain_records = nullptr;
  LayerSourceWindow* source_window = nullptr;
  std::unique_ptr<LayerDrainOwner> drain_owner;
  std::vector<int> cls_of_layer;
  std::vector<uint64_t> cls_bytes;
  std::vector<double> p_use;
  std::vector<double> p_prior;
  std::vector<double> p_short;
  std::vector<uint32_t> last_use;  // land_rec: epoch + 1 of the last window that used the expert (0 = never)
  double link_Bpus = 6400;
  std::vector<int> want_given;
  cudaStream_t side = nullptr;
  cudaEvent_t ev_main = nullptr, ev_side = nullptr;
  bool forked = false;
  int pf_side_layer = -1;  // pred_side: the layer whose side-stream select waits for its copy (enqueued by join)
  cudaEvent_t ev_pulldone = nullptr;   // pf_slots: this layer's demand pull kernel done (the next layer's copies start)
  // pf_slots: score + select on their own stream, so a copy (side) never delays the next layer's selection (FIFO)
  cudaStream_t pred_st = nullptr;
  cudaEvent_t ev_pmain = nullptr, ev_pend = nullptr;
  bool pred_forked = false;
  const exec::WindowHeader* pf_hdr = nullptr;
  int pf_ring_slots = 0;               // pf_slots: ring slots reserved at load (all classes)
  uint64_t pf_ring_bytes = 0;
  std::vector<uint8_t> pf_ring_valid;  // [kMaxCls][2][kMaxPf]: ring entries that hold a slot
  int pf_transient = 1;                // VX_PF_SLOTS_TRANSIENT: 1 = transient ring outside mk + no promo, 2 = reserve_pf + no promo
  bool pf_route_plan = true;           // VX_PF_ROUTE_PLAN: allow fused k_route_plan with pf_slots
  cudaEvent_t ev_sel[2] = {nullptr, nullptr};  // pred_side: select of a target-parity half done (before its prep reuses it)
  bool sel_rec[2] = {false, false};
  cudaStream_t pull_st = nullptr;     // pull_async: demand pulls + the pulled cells' expert kernels (captured, joined per layer)
  cudaEvent_t ev_plan = nullptr, ev_pulled = nullptr;
  bool pull_forked = false;
  tier::GateDev gate_dev{};
  bool gate_dev_bound = false;
  bool async_gate_on = false;
  bool pipe_pull_on = false;
  cudaStream_t def_st = nullptr;      // tail-defer: copies + expert kernels of the deferred cells (captured, joined at the target layer)
  cudaEvent_t ev_defplan = nullptr;
  std::vector<cudaEvent_t> ev_def;    // [def_nb] the defer stream's work of the ring slot's source layer
  float* def_hbuf = nullptr;          // [MR * n_used][ff] gate/up results of the defer stream
  vx::kern::lane::CanonBuf def_canon; // per-stage defer-stream scratch for L4 gate/up fallback (freed via allocs)
  // defer_cpu: the CPU queue in pinned RAM (offload/defer_queue.h; device views in D), partials in plain RAM
  DqSlot* dq_host = nullptr;
  float *dq_xh = nullptr, *dq_resh = nullptr;
  uint32_t* dq_headh = nullptr;
  std::vector<double> dq_part;
  vx::kern::Dims def_dims;
  cudaStream_t refill = nullptr;      // outside the captured main/side graph
  cudaEvent_t ev_refill = nullptr;
  gpu::PullJob *refill_host = nullptr, *refill_dev = nullptr;  // private mapped batch, never ctl/rep storage
  std::vector<RefillTicket> refill_tickets;
  bool refill_in_flight = false;
  uint64_t refill_issued = 0, refill_published = 0, refill_pending_windows = 0;
  // Async progressive multi-wave ws_lend background DMA (Wave 0 fast sync + Wave 1..k async)
  cudaStream_t ws_bg_stream = nullptr;
  cudaEvent_t ws_bg_ev = nullptr;
  std::vector<RefillTicket> ws_bg_tickets;
  std::vector<std::pair<int, int>> ws_bg_want;
  size_t ws_bg_cursor = 0;
  uint64_t ws_bg_rem_cap = 0;
  uint64_t ws_bg_wave_bytes = 128ull << 20;
  uint64_t ws_bg_waves = 0, ws_bg_items = 0, ws_bg_bytes = 0;
  bool ws_bg_in_flight = false;
  StageReport acc;
  bool prefill_window = false;
  uint64_t tier_last_demand_bytes = 0, tier_last_demand_errors = 0, tier_last_gate_layers = 0, tier_last_meter_bytes = 0, tier_last_bg_bytes = 0;
  double tier_last_meter_busy_s = 0.0, tier_last_memcpy_us = 0.0;
  uint64_t last_pop_save_win = 0;
  struct DecodeRoofAcc {
    uint64_t windows = 0;
    double window_us = 0.0;
    double ewma_us = 0.0;
    double causal_sum_ms = 0.0;
    double ewma_causal_ms = 0.0;
    double ewma_misses = 0.0;
    double ewma_ssd_bytes = 0.0;
    double ewma_ssd_layers = 0.0;
    uint64_t misses = 0;
    uint64_t cpu_items = 0;
    uint64_t link_pulls = 0;
    double cpu_bytes = 0.0;
    double cpu_busy_us = 0.0;
    uint64_t ssd_demand_bytes = 0;
    uint64_t ssd_gate_layers = 0;
    uint64_t ssd_meter_bytes = 0;
    double ssd_phys_bytes = 0.0;
    double ssd_meter_busy_s = 0.0;
    double memcpy_bytes = 0.0;
    double memcpy_us = 0.0;
  } dec_acc;
  std::FILE* wlog = nullptr;  // cfg.win_log
  // cfg.sched_log (scheduler audit, diagnostic): binary records, CPU publication records, refill copy spans (mapped ring)
  std::FILE* slog = nullptr;
  std::unique_ptr<CpuPubDiag[]> cpu_diag;
  unsigned long long *refill_ts = nullptr, *refill_ts_dev = nullptr;  // [64][2] batch start / end (GPU clock)
  struct RefillMeta { uint32_t epoch, n; uint64_t bytes; };
  RefillMeta refill_meta[64] = {};
  uint64_t refill_batches = 0, refill_logged = 0;
  bool slog_pinned_done = false;
  double cpu_busy_last = 0;
  double window_ewma_us = 0.0;
  bool trial_active = false;
  int trial_win_idx = 0;
  double trial_sum_a_us = 0.0, trial_sum_b_us = 0.0;
  bool learned = false;
  std::string note;
  uint64_t ram_expert_bytes = 0, static_bytes = 0, vram_expert_bytes = 0;
  int n_static = 0, n_dynamic = 0, n_r4 = 0, n_cc = 0;
  ChunkGeom geom{};                       // chunk geometry (cfg.cpu_nc), host copy
  bool host_pin_done = false;             // the window thread's affinity was set (pin_host_thread)
  std::string host_pin_note;
  std::string place_note;                 // pool placement / node memory / clocks at load

  bool geom_plain = true;                 // the 64-neuron geometry (the scheduler keeps its ceil(k x 10 / W) rounds)
  std::vector<std::pair<int, double>> conv_rows;  // S5: rows per conversation of the window (set_conv_rows)
  bool win_single = true;  // the next window carries one request and this is the only S3 engine (set_window_mode)
  uint64_t tier_victims_last = 0;                // S5: VRAM victims at the last window (the tier's P(leaves VRAM))
  uint64_t a6_lean_captured = 0, a6_generic_captured = 0;  // Fuse bit 1: k_route_plan launches captured, by instance
  uint64_t a6_lean_prune_captured = 0;                       // a6 bit 16: of the lean ones, with the Tree prune view
  // s3:excl (exclusive VRAM / RAM placement with a tier, cfg.excl)
  bool excl = false;
  bool last_fixed = false;                       // the last before_launch fixed the placement (no victims, no write-backs)
  std::vector<double> popped_avg;                // per class: EWMA of the victims a window popped (landings)
  std::vector<uint8_t> zone_keep;                // per item in VRAM: 1 = inside the victim zone's keep band
  std::vector<uint8_t> victim_ok;                // per item: may be a victim (RAM copy, or worth less than the RAM rent)
  std::vector<uint8_t> wb_worth, wb_pend;        // per item: worth a RAM slot (no copy, in VRAM); write-back in flight
  struct WbBatch {
    cudaEvent_t ev = nullptr;
    std::vector<size_t> items;
  };
  std::deque<WbBatch> wb_q;                      // write-back batches in flight, oldest first (one issued per window)
  std::vector<cudaEvent_t> wb_ev_free;
  std::vector<double> want_avg;                  // per class: EWMA of the victims the market asked for (the zone's size)
  std::vector<int> want_req;                     // per class: this window's request, before the eligibility filter
  cudaStream_t wb_st = nullptr;
  uint64_t wb_done = 0, wb_batches = 0, wb_refused = 0, excl_not_ok = 0, excl_zone_n = 0, excl_windows = 0;
  // Host-only S4b core snapshot. Allocated only for requested noexcl policy; no new GPU copy.
  std::vector<double> ram_core_popped_avg, ram_core_want_avg;
  std::vector<int> ram_core_want_req;
  std::vector<uint8_t> ram_core_flags;  // 1 Ready in VRAM, 2 inside core, 4 pinned
  uint64_t ram_core_windows = 0;
  uint32_t ram_core_epoch = 0;
  // s3:ssd_pf (SSD prefetch through the tier's prefetch ring)
  bool ssd_pf_on = false;
  gpu::SsdPfArgs pf_args{};
  std::string excl_note;                         // load report (s3:excl)
  uint64_t excl_seed_bytes = 0;                  // VRAM-seed experts that kept a RAM copy at load (in both tiers)

  template <class T>
  T* dalloc(size_t n) {
    void* p = nullptr;
    const size_t bytes = (n * sizeof(T) + 16 + 255) / 256 * 256;
    VX_CK_ALLOC(cudaMalloc(&p, bytes));
    VX_CK(cudaMemset(p, 0, bytes));
    dallocs.push_back(p);
    dev_bytes += bytes;
    return static_cast<T*>(p);
  }
  template <class T>
  T* upload(const std::vector<T>& v) {
    T* p = dalloc<T>(v.size());
    if (!v.empty()) VX_CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
  }

  Impl(const StageConfig& c, std::vector<LayerBind> layers, int dev) : cfg(c), L(std::move(layers)), device(dev) {
    NL = cfg.n_layers, E = cfg.n_expert, H = cfg.d_model, HC = cfg.hc, FF = cfg.d_ff, MR = cfg.max_rows, NU = cfg.n_used;
    NC = FF / cpu::kChunk;
    if (E <= 0 || E > 512 || (E % 32) != 0) fail("s3: expert count {} must be a positive multiple of 32 <= 512", E);
    if (FF % cpu::kChunk || NC > kMaxChunks) fail("s3: expert_ff {} is not a multiple of {} (<= {} chunks)", FF, cpu::kChunk, kMaxChunks);
    if (NL > 64 || MR > gpu::kMaxRows) fail("s3: at most 64 layers and {} window rows (got {}, {})", gpu::kMaxRows, NL, MR);
    IR = std::min(MR, kItemRows);
    if (static_cast<int>(L.size()) != NL) fail("s3: {} layer bindings for {} layers", L.size(), NL);
    check_formats();
    build_geometry();
    if (cfg.tail_depth < -1 || (cfg.tail_depth >= 0 && (cfg.tail_depth_rank < 1 || cfg.tail_depth_rank > NU)) ||
        cfg.union_cap < -1 || cfg.union_cap > E || !(cfg.mass_k >= 0.f && cfg.mass_k <= 1.f) ||
        !(cfg.route_tau >= 0.f && cfg.route_tau < 1.f))
      fail("s3: invalid dynamic pruning policy parameters");
    const bool dyn_loss_active = cfg.tail_depth >= 0 || cfg.union_cap >= 0 || cfg.mass_k > 0.f || cfg.route_tau > 0.f;
    if (dyn_loss_active && (cfg.reproducible || (cfg.tier_active && (!cfg.gate_elide || cfg.union_cap >= 0 || cfg.mass_k > 0.f || cfg.route_tau > 0.f))))
      fail("s3: dynamic pruning candidates require default mode without tier; fixed-mask/source guards are not lifted");
    if (cfg.reproducible) cfg.force = PathForce::Gpu;
    if (cfg.force == PathForce::Gpu) cfg.sched.policy = SplitPolicy::AllLink;
    // Policy and construction prerequisites precede CUDA allocation. S1 performs
    // final tier admission after placement binds this actual CPU/source owner.
    loss::require_supported(cfg.tier_active, cfg.tail_rank, cfg.tail_mode, cfg.tail_where, cfg.p1_rank, cfg.gate_elide);
    if (cfg.tier_active != (cfg.tier != nullptr) ||
        (cfg.tier_active && (!cfg.layer_drain || !cfg.tier_error_device || NL <= 0 ||
                            cfg.drain_identity.global_layer != cfg.global_layer_begin)))
      fail("s3: tier needs actual tier, CPU/source drain and mapped gate error with matching global layer range");
    if (cfg.g2_async && cfg.tier_active)
      fail("s3: g2_async requires stage-owned fixed RAM; tier source leases end with the current window");
    if (cfg.pf_slots && cfg.tier_active) fail("s3: pf_slots needs stage-owned fixed RAM (no tier)");
    if (cfg.pf_slots && (cfg.reproducible || cfg.pred == PredMode::Off || !cfg.pred_side)) cfg.pf_slots = false;  // no prefetch
    cfg.sched.pf_no_rent = cfg.pf_slots;
    if (cfg.reproducible && cfg.tail_rank >= 0 && cfg.tail_mode == 2)
      fail("s3: window tail is not supported in reproducible mode");
    if (cfg.tail_defer && (cfg.tail_defer < 1 || cfg.tail_defer > 4 || cfg.tail_rank < 0 || cfg.tier_active || dyn_loss_active ||
                           cfg.defer_slots < 0 || cfg.defer_slots > 64))
      fail("s3: tail_defer needs the tail skip (its cell set), no tier, no dynamic loss policy; delay 1..4 layers, 0..64 slots");
    if (cfg.defer_cpu && (!cfg.tail_defer || !cfg.defer_inj_src || cfg.defer_fetch || cfg.reproducible))
      fail("s3: defer_cpu needs tail_defer, defer_inj=src, defer_fetch=0 and the CPU lane (not in reproducible mode)");
    if (cfg.late_join && (cfg.layer_drain || cfg.tier_active || (cfg.tail_defer && !cfg.defer_inj_src) || cfg.late_rank < 0 ||
                          cfg.late_rank > cfg.n_used || !std::isfinite(cfg.late_us) || cfg.late_us < 0 || cfg.late_us > 1e6))
      fail("s3: late join needs no layer drain, no tier, defer_inj=src with tail_defer, 0 <= late_rank <= n_used, finite late_us in [0, 1e6]");
    if (cfg.defer_skip && (!cfg.tail_defer || cfg.defer_skip <= cfg.tail_rank || cfg.defer_skip > cfg.n_used))
      fail("s3: defer_skip={} needs tail_defer and tail_skip < defer_skip <= n_used", cfg.defer_skip);
    // pre_launch is compatible with ws_lend: workspace reclaim and lend quiesce the helper thread and cancel its
    // pre-launched window (pre_quiesce / pre_cancel_window / pre_redo_window). A pre-launched window that holds a P1 lease
    // or opened layer-drain sources is not cancelled there, so those two stay refused with pre_launch.
    // M6.1: pf_slots with pf_transient > 0 (default = 1) keeps its prefetch ring completely outside MovingMarket
    // (D.pf_no_promo = 1, zero slot exchange), so it safely coexists with ws_lend & M3 slot_lend!
    // Only promo slot-exchange mode (pf_transient == 0) remains disallowed alongside ws_lend.
    const bool pf_promo_clash = cfg.pf_slots && (pf_transient == 0);
    if (cfg.ws_lend && (cfg.tier || cfg.reproducible || pf_promo_clash || (cfg.pre_launch && (cfg.p1_rank >= 0 || cfg.layer_drain))))
      fail("s3: ws_lend needs the default mode without an S5 tier (a lent slot holds only a copy of a RAM expert), "
           "without promo-mode pf_slots (VX_PF_SLOTS_TRANSIENT=0 prefetch ring exchange may retain a lent address after reclaim), "
           "and with pre_launch no P1 rank and no layer drain (a pre-launched window with their leases cannot be cancelled)");
    if (cfg.q2_live >= 0 && (!cfg.tier || !cfg.gate_elide || cfg.q2_rank >= 0 || cfg.reproducible || cfg.q2_live < 1 ||
                             cfg.q2_live > cfg.n_used || cfg.n_expert > 512))
      fail("s3: q2_live={} needs an S5 tier with gate_elide, the fixed Q2 off, the default mode, a rank 1..n_used and <= 512 experts",
           cfg.q2_live);
    const bool fixed_identity = cfg.q2_rank >= 0 ||
        (cfg.tail_rank >= 0 && (cfg.tail_mode == 0 || cfg.tail_where != 0));
    if (fixed_identity) {
      // S1 supplies verified model/format provenance here. The plan SHA is
      // finalized only after actual workspace allocations and placement below.
      if (!cfg.loss_sha256 || cfg.loss_identity.experts != E || cfg.global_layer_begin < 0 ||
          NL <= 0 || cfg.global_layer_begin > cfg.loss_identity.model_layers - NL)
        fail("s3: fixed-loss identity/hash provider/global layer range unavailable or mismatched");
      // Construct every local plan before the full parent exists.
      // The matching global parent remains mandatory at seal, before large loads.
      if ((cfg.q2_rank >= 0 || cfg.tail_where != 0) && !loss::is_sha256(cfg.q2_payload_sha256))
        fail("s3: Q2 fixed mask requires its expected full-model payload SHA-256");
    }
    if (cfg.layer_drain) {
      static std::atomic<uint64_t> next_owner_generation{1};
      cfg.drain_identity.owner_generation = next_owner_generation.fetch_add(1, std::memory_order_relaxed);
      if (!cfg.drain_identity.owner_generation) fail("s3: layer-drain owner generation exhausted");
    }
    if (cfg.layer_drain && (!cfg.drain_identity.engine || !cfg.drain_identity.owner_generation ||
        cfg.drain_identity.lane != 0 || cfg.drain_identity.global_layer < 0))
      fail("s3: layer drain needs S1 engine identity, S3 owner generation, lane0 and global layer begin");
    VX_CK(cudaSetDevice(device));
    {
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
        sm_count = prop.multiProcessorCount;
        arch_traits = vx::gpu::arch_traits_for(prop.major * 100 + prop.minor * 10);
        const char* env_auto_pull = std::getenv("VX_AUTO_PULL_CTAS");
        const bool auto_pull_on = !(env_auto_pull && env_auto_pull[0] == '0');
        if (cfg.pull_ctas <= 0) {
          cfg.pull_ctas = auto_pull_on
                              ? (cfg.tier ? std::max(vx::gpu::recommended_pull_ctas(sm_count), 8)
                                          : vx::gpu::recommended_pull_ctas(sm_count))
                              : 8;
        }
      }
    }
    if (cfg.ssd_pf > 0 && (cfg.pred != PredMode::Off || cfg.pred0))
      fail("s3: ssd_pf (SSD prefetch) runs its own FFN-time predictor; with pred / pred0 it is not supported");
    if (cfg.ssd_pf < 0 || cfg.ssd_pf > gpu::kMaxSsdPf || cfg.ssd_pf_d < 1 || cfg.ssd_pf_d > 2 || cfg.ssd_pf_top < 1 || cfg.ssd_pf_top > 64)
      fail("s3: ssd_pf={} (0..{}), ssd_pf_d={} (1 or 2), ssd_pf_top={} (1..64)", cfg.ssd_pf, gpu::kMaxSsdPf, cfg.ssd_pf_d, cfg.ssd_pf_top);
    struct CtorCleanup {
      Impl* self;
      ~CtorCleanup() {
        if (self) self->release_all_resources();
      }
    } ctor_guard{this};
    VX_CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    VX_CK(cudaEventCreateWithFlags(&ev_main, cudaEventDisableTiming));
    VX_CK(cudaEventCreateWithFlags(&ev_side, cudaEventDisableTiming));
    if (cfg.pull_async) {
      const bool pull_high_prio = ::vx_fd::main_prio_level() >= 2 ||
                                  (cfg.tier != nullptr && ::vx_fd::main_prio_level() >= 1);
      VX_CK(::vx_fd::create_prio_stream(&pull_st, pull_high_prio));
      VX_CK(cudaEventCreateWithFlags(&ev_plan, cudaEventDisableTiming));
    }
    if (cfg.pull_async || cfg.pred_side) VX_CK(cudaEventCreateWithFlags(&ev_pulled, cudaEventDisableTiming));
    if (const char* s_pt = std::getenv("VX_PF_SLOTS_TRANSIENT"))
      if (*s_pt) pf_transient = std::max(0, std::atoi(s_pt));
    if (const char* s_pr = std::getenv("VX_PF_ROUTE_PLAN"))
      if (*s_pr) pf_route_plan = std::atoi(s_pr) > 0;
    if ((cfg.pred_side && (!cfg.pf_slots || pf_transient != 1)) || (cfg.ssd_pf > 0 && cfg.tier && cfg.tier->pf_dev()))
      for (auto& e : ev_sel) VX_CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    if (cfg.pf_slots && pf_transient != 1) {
      VX_CK(cudaEventCreateWithFlags(&ev_pulldone, cudaEventDisableTiming));
      VX_CK(cudaStreamCreateWithFlags(&pred_st, cudaStreamNonBlocking));
      VX_CK(cudaEventCreateWithFlags(&ev_pmain, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&ev_pend, cudaEventDisableTiming));
    }
    cfg.sched.pull_async = cfg.pull_async;  // the split's cost: pulls next to the GPU work, not before it
    if (cfg.tail_defer) {
      VX_CK(cudaStreamCreateWithFlags(&def_st, cudaStreamNonBlocking));
      VX_CK(cudaEventCreateWithFlags(&ev_defplan, cudaEventDisableTiming));
      ev_def.assign(static_cast<size_t>(cfg.tail_defer + 1), nullptr);
      for (auto& ev : ev_def) VX_CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    }
    if (cfg.g2_async) {
      VX_CK(::vx_fd::create_prio_stream(&refill, ::vx_fd::main_prio_level() >= 2));
      VX_CK(cudaEventCreateWithFlags(&ev_refill, cudaEventDisableTiming));
      VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&refill_host), sizeof(gpu::PullJob) * gpu::kMaxG2,
                                cudaHostAllocMapped | cudaHostAllocPortable));
      VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&refill_dev), refill_host, 0));
      refill_tickets.reserve(gpu::kMaxG2);
    }
    if (!cfg.sched_log.empty()) {
      if (!(slog = std::fopen(cfg.sched_log.c_str(), "wb"))) fail("s3: cannot write sched_log {}", cfg.sched_log);
      std::setvbuf(slog, nullptr, _IOFBF, 1 << 20);
      cpu_diag = std::make_unique<CpuPubDiag[]>(kDiagPubs);
      if (cfg.g2_async) {
        VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&refill_ts), sizeof(unsigned long long) * 128, cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(refill_ts, 0, sizeof(unsigned long long) * 128);
        VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&refill_ts_dev), refill_ts, 0));
      }
    }
#if defined(__linux__)
    stage_worker_registry(this, true);
#endif
    ctor_guard.self = nullptr;
  }

  ~Impl() {
    pre_stop();
    if (lane) lane->stop();
    if (!cfg.auto_pop_cache_path.empty() && dec_acc.windows >= 16) save_ewma_popularity_atomic();
#if defined(__linux__)
    stage_worker_registry(this, false);
    {
      cpu_set_t cur;
      CPU_ZERO(&cur);
      bool init_ok = false;
      pin_init_state(cur, init_ok, true);
    }
#endif
    if (!wb_q.empty()) {
      int prev_dev = -1;
      const bool got_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
      if (!got_prev) (void)cudaGetLastError();
      const bool switched = (!got_prev || prev_dev != device);
      if (switched && cudaSetDevice(device) != cudaSuccess) (void)cudaGetLastError();
      if (wb_st) (void)cudaStreamSynchronize(wb_st);
      if (cfg.tier) {
        for (const auto& b : wb_q) {
          for (size_t item : b.items) {
            try { cfg.tier->writeback_end(item, false); } catch (...) {}
            if (item < wb_pend.size()) wb_pend[item] = 0;
          }
        }
      }
      if (got_prev && switched) (void)cudaSetDevice(prev_dev);
    }
    release_all_resources();
  }

  void release_all_resources() noexcept {
    if (slog) { std::fclose(slog); slog = nullptr; }
    if (wlog) { std::fclose(wlog); wlog = nullptr; }
    int prev_dev = -1;
    const bool got_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (!got_prev) (void)cudaGetLastError();
    const bool switched = (!got_prev || prev_dev != device);
    if (switched && cudaSetDevice(device) != cudaSuccess) (void)cudaGetLastError();
    // Synchronize all owned streams before freeing any pinned host or device memory.
    if (wb_st) (void)cudaStreamSynchronize(wb_st);
    if (refill) (void)cudaStreamSynchronize(refill);
    if (ws_bg_stream) (void)cudaStreamSynchronize(ws_bg_stream);
    if (side) (void)cudaStreamSynchronize(side);
    if (pull_st) (void)cudaStreamSynchronize(pull_st);
    if (pred_st) (void)cudaStreamSynchronize(pred_st);
    if (def_st) (void)cudaStreamSynchronize(def_st);
    if (refill_ts) { (void)cudaFreeHost(refill_ts); refill_ts = nullptr; }
    // S1 must have drained GPU/IO and unbound borrowed Source consumers before stage destruction.
    if (drain_records) { (void)cudaFreeHost(drain_records); drain_records = nullptr; }
    if (source_window) { (void)cudaFreeHost(source_window); source_window = nullptr; }
    for (void* p : dallocs) (void)cudaFree(p);
    dallocs.clear();
    for (void* p : arenas) (void)cudaFree(p);
    arenas.clear();
    for (void* p : pool_fallback_chunks) if (p) (void)cudaFreeHost(p);
    pool_fallback_chunks.clear();
    if (pool_host_alloc) {
      if (pool) (void)cudaFreeHost(pool);
      pool = nullptr;
    } else {
      if (pool_reg) { (void)cudaHostUnregister(pool); pool_reg = false; }
      for (const auto& [off, _] : pool_reg_spans) (void)cudaHostUnregister(static_cast<uint8_t*>(pool) + off);
      pool_reg_spans.clear();
      st_pool_free(pool, pool_size);
      pool = nullptr;
    }
    st_pool_free(r4buf, r4_size);
    r4buf = nullptr;
    st_pool_free(ccbuf, cc_size);
    ccbuf = nullptr;
    if (sh_reg) {
      (void)cudaHostUnregister(sh_host);
      sh_reg = false;
      st_pool_free(sh_host, sh_alloc_size);
      sh_host = nullptr;
    } else if (sh_host) {
      (void)cudaFreeHost(sh_host);
      sh_host = nullptr;
    }
    if (ctl) { (void)cudaFreeHost(ctl); ctl = nullptr; }
    if (rep) { (void)cudaFreeHost(rep); rep = nullptr; }
    if (p1_ready_host) { (void)cudaFreeHost(p1_ready_host); p1_ready_host = nullptr; }
    if (ev_main) { (void)cudaEventDestroy(ev_main); ev_main = nullptr; }
    if (ev_side) { (void)cudaEventDestroy(ev_side); ev_side = nullptr; }
    if (side) { (void)cudaStreamDestroy(side); side = nullptr; }
    if (ev_plan) { (void)cudaEventDestroy(ev_plan); ev_plan = nullptr; }
    if (ev_pulled) { (void)cudaEventDestroy(ev_pulled); ev_pulled = nullptr; }
    for (auto& e : ev_sel) if (e) { (void)cudaEventDestroy(e); e = nullptr; }
    if (ev_pulldone) { (void)cudaEventDestroy(ev_pulldone); ev_pulldone = nullptr; }
    if (ev_pmain) { (void)cudaEventDestroy(ev_pmain); ev_pmain = nullptr; }
    if (ev_pend) { (void)cudaEventDestroy(ev_pend); ev_pend = nullptr; }
    if (pred_st) { (void)cudaStreamDestroy(pred_st); pred_st = nullptr; }
    if (pull_st) { (void)cudaStreamDestroy(pull_st); pull_st = nullptr; }
    if (ev_defplan) { (void)cudaEventDestroy(ev_defplan); ev_defplan = nullptr; }
    for (cudaEvent_t& ev : ev_def)
      if (ev) { (void)cudaEventDestroy(ev); ev = nullptr; }
    ev_def.clear();
    if (def_st) { (void)cudaStreamDestroy(def_st); def_st = nullptr; }
    if (refill_host) { (void)cudaFreeHost(refill_host); refill_host = nullptr; }
    if (dq_host) { (void)cudaFreeHost(dq_host); dq_host = nullptr; }
    if (dq_xh) { (void)cudaFreeHost(dq_xh); dq_xh = nullptr; }
    if (dq_resh) { (void)cudaFreeHost(dq_resh); dq_resh = nullptr; }
    if (dq_headh) { (void)cudaFreeHost(dq_headh); dq_headh = nullptr; }
    if (ev_refill) { (void)cudaEventDestroy(ev_refill); ev_refill = nullptr; }
    if (refill) { (void)cudaStreamDestroy(refill); refill = nullptr; }
    if (ws_bg_stream) { (void)cudaStreamSynchronize(ws_bg_stream); (void)cudaStreamDestroy(ws_bg_stream); ws_bg_stream = nullptr; }
    if (ws_bg_ev) { (void)cudaEventDestroy(ws_bg_ev); ws_bg_ev = nullptr; }
    if (wb_st) { (void)cudaStreamSynchronize(wb_st); (void)cudaStreamDestroy(wb_st); wb_st = nullptr; }  // copies into the tier's arena (it outlives us)
    for (auto& b : wb_q) if (b.ev) { (void)cudaEventDestroy(b.ev); b.ev = nullptr; }
    wb_q.clear();
    for (auto& e : wb_ev_free) if (e) { (void)cudaEventDestroy(e); e = nullptr; }
    wb_ev_free.clear();
    if (got_prev && switched) (void)cudaSetDevice(prev_dev);
  }

  // ---- learned predictor file: "VXLA0001", int32 n_layers, E, H, HC, then per target layer m: uint8 present, then
  // gbar[HC*H] f32, bias[E] f32, W'[E*H] bf16 (mean-subtracted ridge predictor weights folded into the router)
  bool load_learned(std::vector<const uint8_t*>& wtab, std::vector<const float*>& btab, std::vector<const float*>& gtab) {
    std::ifstream f(cfg.learned_file, std::ios::binary);
    if (!f) return false;
    char magic[8];
    int32_t hdr[4];
    f.read(magic, 8);
    f.read(reinterpret_cast<char*>(hdr), sizeof hdr);
    if (!f || std::memcmp(magic, "VXLA0001", 8) || hdr[0] != NL || hdr[1] != E || hdr[2] != H || hdr[3] != HC)
      fail("s3: {} is not a VXLA0001 file for this model", cfg.learned_file);
    wtab.assign(NL, nullptr), btab.assign(NL, nullptr), gtab.assign(NL, nullptr);
    std::vector<float> g(static_cast<size_t>(HC) * H), b(E);
    std::vector<uint16_t> w(static_cast<size_t>(E) * H);
    for (int m = 0; m < NL; ++m) {
      uint8_t present = 0;
      f.read(reinterpret_cast<char*>(&present), 1);
      if (!present) continue;
      f.read(reinterpret_cast<char*>(g.data()), static_cast<std::streamsize>(g.size() * 4));
      f.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(b.size() * 4));
      f.read(reinterpret_cast<char*>(w.data()), static_cast<std::streamsize>(w.size() * 2));
      if (!f) fail("s3: {} is truncated at layer {}", cfg.learned_file, m);
      gtab[m] = upload(g);
      btab[m] = upload(b);
      wtab[m] = reinterpret_cast<const uint8_t*>(upload(w));
    }
    return true;
  }

  // Host window-thread pinning: the window control thread polls/waits on GPU completion near 100% CPU utilization.
  // Left unpinned, the OS scheduler frequently places it on an SMT sibling of a CPU lane worker, slowing that
  // worker's chunks and delaying every layer's join barrier. Pin the window thread once on its first before_launch
  // to the allowed affinity mask excluding all worker physical cores and their SMT siblings (no-op if none remain).
#if defined(__linux__)
  static void stage_worker_registry(const Impl* self, bool add, std::vector<std::pair<int, int>>* out_all = nullptr) {
    static std::mutex s_mu;
    static std::map<const Impl*, std::vector<std::pair<int, int>>> s_map;
    std::lock_guard<std::mutex> lk(s_mu);
    if (self) {
      if (add) {
        std::vector<std::pair<int, int>> wc;
        for (const auto& c : self->cfg.cpu.p_cpus) wc.push_back({c.package, c.core});
        if (self->cfg.cpu.e_take_grade0)
          for (const auto& c : self->cfg.cpu.e_cpus) wc.push_back({c.package, c.core});
        s_map[self] = std::move(wc);
      } else {
        s_map.erase(self);
      }
    }
    if (out_all) {
      out_all->clear();
      for (const auto& [_, vec] : s_map)
        for (const auto& p : vec)
          if (std::find(out_all->begin(), out_all->end(), p) == out_all->end())
            out_all->push_back(p);
    }
  }
  static void pin_main_state(int*& tl_cpu_ptr, std::vector<std::pair<int, int>>*& cores_ptr, std::mutex*& mu_ptr, std::atomic<size_t>*& rr_ptr, bool reset = false) {
    static std::mutex s_main_mu;
    static std::vector<std::pair<int, int>> s_main_cores;
    static std::atomic<size_t> s_main_rr{0};
    thread_local int tl_main_cpu = -1;
    if (reset) {
      std::lock_guard<std::mutex> lk(s_main_mu);
      s_main_cores.clear();
      s_main_rr.store(0, std::memory_order_relaxed);
      tl_main_cpu = -1;
    }
    tl_cpu_ptr = &tl_main_cpu;
    cores_ptr = &s_main_cores;
    mu_ptr = &s_main_mu;
    rr_ptr = &s_main_rr;
  }
  static void pin_init_state(cpu_set_t& out_cur, bool& out_ok, bool reset = false) {
    static cpu_set_t init_cur;
    static bool init_ok = false;
    static std::mutex init_mu;
    std::lock_guard<std::mutex> lk(init_mu);
    if (!init_ok) {
      if (pthread_getaffinity_np(pthread_self(), sizeof init_cur, &init_cur) == 0) init_ok = true;
    } else if (reset) {
      (void)pthread_setaffinity_np(pthread_self(), sizeof init_cur, &init_cur);
    }
    if (reset) {
      int* tl_cpu = nullptr;
      std::vector<std::pair<int, int>>* cores = nullptr;
      std::mutex* mu = nullptr;
      std::atomic<size_t>* rr = nullptr;
      pin_main_state(tl_cpu, cores, mu, rr, true);
    }
    out_cur = init_cur;
    out_ok = init_ok;
  }
#endif
  void pin_host_thread(bool helper = false) {
#if defined(__linux__)
    cpu_set_t cur;
    CPU_ZERO(&cur);
    bool init_ok = false;
    pin_init_state(cur, init_ok, false);
    if (!init_ok) return;
    static const auto ci = platform::cpu_info();
    std::vector<std::pair<int, int>> all_wcores;
    stage_worker_registry(nullptr, false, &all_wcores);
    std::vector<int> wpkgs, wnodes;
    for (const auto& c : cfg.cpu.p_cpus) {
      if (std::find(all_wcores.begin(), all_wcores.end(), std::make_pair(c.package, c.core)) == all_wcores.end())
        all_wcores.push_back({c.package, c.core});
      if (c.package >= 0 && std::find(wpkgs.begin(), wpkgs.end(), c.package) == wpkgs.end()) wpkgs.push_back(c.package);
      if (c.numa_node >= 0 && std::find(wnodes.begin(), wnodes.end(), c.numa_node) == wnodes.end()) wnodes.push_back(c.numa_node);
    }
    if (cfg.cpu.e_take_grade0)
      for (const auto& c : cfg.cpu.e_cpus)
        if (std::find(all_wcores.begin(), all_wcores.end(), std::make_pair(c.package, c.core)) == all_wcores.end())
          all_wcores.push_back({c.package, c.core});
    static const std::vector<std::pair<int, int>> bad_cores = [&]() {
      std::vector<std::pair<int, int>> out;
      std::ifstream f("/proc/interrupts");
      std::string head;
      if (!std::getline(f, head)) return out;
      std::vector<int> ids;
      {
        std::istringstream hs(head);
        std::string t;
        while (hs >> t)
          if (t.rfind("CPU", 0) == 0) ids.push_back(std::stoi(t.substr(3)));
      }
      std::vector<double> total(ids.size(), 0.0), err(ids.size(), 0.0);
      std::string line;
      while (std::getline(f, line)) {
        std::istringstream ls(line);
        std::string irq;
        ls >> irq;
        if (irq.empty() || !std::isdigit(static_cast<unsigned char>(irq[0]))) continue;
        std::vector<double> cnt(ids.size(), 0.0);
        for (size_t i = 0; i < ids.size(); ++i)
          if (!(ls >> cnt[i])) break;
        std::string rest;
        std::getline(ls, rest);
        const bool e = rest.find("aerdrv") != std::string::npos || rest.find("dpc") != std::string::npos || rest.find("PME") != std::string::npos;
        for (size_t i = 0; i < ids.size(); ++i) {
          total[i] += cnt[i];
          if (e) err[i] += cnt[i];
        }
      }
      double up = 0;
      std::ifstream("/proc/uptime") >> up;
      for (size_t i = 0; i < ids.size(); ++i)
        if (up > 0 && (err[i] / up > 10.0 || total[i] / up > 100.0))
          for (const auto& lc : ci.cpus)
            if (lc.id == ids[i] && std::find(out.begin(), out.end(), std::make_pair(lc.package, lc.core)) == out.end())
              out.push_back({lc.package, lc.core});
      return out;
    }();
    std::vector<int> avail_all, avail_all_clean, avail_pkg, avail_pkg_clean, avail_node_clean;
    for (const auto& c : ci.cpus) {
      if (c.id < 0 || c.id >= CPU_SETSIZE || !CPU_ISSET(c.id, &cur)) continue;
      if (std::find(all_wcores.begin(), all_wcores.end(), std::make_pair(c.package, c.core)) != all_wcores.end()) continue;
      avail_all.push_back(c.id);
      const bool in_pkg = wpkgs.empty() || std::find(wpkgs.begin(), wpkgs.end(), c.package) != wpkgs.end();
      const bool in_node = wnodes.empty() || std::find(wnodes.begin(), wnodes.end(), c.numa_node) != wnodes.end();
      const bool clean = std::find(bad_cores.begin(), bad_cores.end(), std::make_pair(c.package, c.core)) == bad_cores.end();
      if (clean) avail_all_clean.push_back(c.id);
      if (in_pkg) {
        avail_pkg.push_back(c.id);
        if (clean) {
          avail_pkg_clean.push_back(c.id);
          if (in_node) avail_node_clean.push_back(c.id);
        }
      }
    }
    const std::vector<int>& avail = !avail_node_clean.empty() ? avail_node_clean
                                  : !avail_pkg_clean.empty()  ? avail_pkg_clean
                                  : !avail_all_clean.empty()  ? avail_all_clean
                                  : !avail_pkg.empty()        ? avail_pkg
                                                              : avail_all;
    if (avail.empty()) {
      if (!helper) host_pin_note = "host thread not pinned: every CPU of its mask shares a core with a CPU lane worker";
      return;
    }
    cpu_set_t want;
    CPU_ZERO(&want);
    std::string ids;
    if (vx_s7_opt_on() && !avail.empty()) {
      int* tl_main_cpu_ptr = nullptr;
      std::vector<std::pair<int, int>>* s_main_cores_ptr = nullptr;
      std::mutex* s_main_mu_ptr = nullptr;
      std::atomic<size_t>* s_main_rr_ptr = nullptr;
      pin_main_state(tl_main_cpu_ptr, s_main_cores_ptr, s_main_mu_ptr, s_main_rr_ptr, false);
      int& tl_main_cpu = *tl_main_cpu_ptr;
      std::vector<std::pair<int, int>>& s_main_cores = *s_main_cores_ptr;
      std::mutex& s_main_mu = *s_main_mu_ptr;
      std::atomic<size_t>& s_main_rr = *s_main_rr_ptr;
      if (!helper) {
        if (tl_main_cpu >= 0) {
          bool still_valid = tl_main_cpu < CPU_SETSIZE && CPU_ISSET(tl_main_cpu, &cur);
          for (const auto& c : ci.cpus)
            if (c.id == tl_main_cpu &&
                std::find(all_wcores.begin(), all_wcores.end(), std::make_pair(c.package, c.core)) != all_wcores.end()) {
              still_valid = false;
              break;
            }
          if (!still_valid) tl_main_cpu = -1;
        }
        if (tl_main_cpu < 0) {
          std::lock_guard<std::mutex> lk(s_main_mu);
          for (int k = static_cast<int>(avail.size()) - 1; k >= 0; --k) {
            const int cand = avail[static_cast<size_t>(k)];
            std::pair<int, int> cand_core{-2, -2};
            for (const auto& c : ci.cpus)
              if (c.id == cand) { cand_core = {c.package, c.core}; break; }
            if (std::find(s_main_cores.begin(), s_main_cores.end(), cand_core) == s_main_cores.end()) {
              tl_main_cpu = cand;
              s_main_cores.push_back(cand_core);
              break;
            }
          }
          if (tl_main_cpu < 0) tl_main_cpu = avail[avail.size() - 1 - (s_main_rr.fetch_add(1) % avail.size())];
        }
        CPU_SET(tl_main_cpu, &want);
        ids = std::to_string(tl_main_cpu);
      } else {
        std::vector<int> h_cands;
        std::vector<std::pair<int, int>> h_cores;
        {
          std::lock_guard<std::mutex> lk(s_main_mu);
          h_cores = s_main_cores;
        }
        for (int id : avail) {
          std::pair<int, int> c_core{-2, -2};
          for (const auto& c : ci.cpus)
            if (c.id == id) { c_core = {c.package, c.core}; break; }
          if (std::find(h_cores.begin(), h_cores.end(), c_core) == h_cores.end()) {
            h_cands.push_back(id);
            h_cores.push_back(c_core);
          }
        }
        static std::atomic<size_t> s_helper_rr{0};
        const int helper_cpu = !h_cands.empty() ? h_cands[s_helper_rr.fetch_add(1) % h_cands.size()] : avail.front();
        CPU_SET(helper_cpu, &want);
        ids = std::to_string(helper_cpu);
      }
    } else {
      for (int id : avail) {
        CPU_SET(id, &want);
        ids += std::format("{}{}", ids.empty() ? "" : ",", id);
      }
    }
    const bool ok = pthread_setaffinity_np(pthread_self(), sizeof want, &want) == 0;
    if (!helper)
      host_pin_note = ok ? "host thread pinned to CPU " + ids + " (outside the CPU lane workers' cores)"
                         : "host thread pinning failed";
#endif
  }

  // Pool pages by node (and the move to cfg.pool_node), its THP share and the memory of the nodes it uses,
  // into the placement note (the lane cores' clocks: CpuLaneStats aperf / mperf, in status()). Before cudaHostRegister:
  // pinned pages cannot move.
  void record_pool_placement() {
    const double t0 = st_now_s();
    auto by = st_page_nodes(pool, pool_size);
    place_note += "RAM pool by node " + st_nodes_str(by);
    thp_after_kb = linux_anon_hugepages_kb();
    thp_ok = thp_after_kb > thp_before_kb;
#if defined(__linux__)
    if (cfg.pool_node >= 0 && cfg.pool_node < kPlaceNodes && by[static_cast<size_t>(cfg.pool_node)] < pool_size) {
      const auto [moved, stayed] = st_move_to_node(pool, pool_size, cfg.pool_node);
      by = st_page_nodes(pool, pool_size);
      place_note += std::format(" -> pool_node {}: moved {:.2f} GB, could not move {:.2f} GB, now {}", cfg.pool_node, moved / 1e9, stayed / 1e9,
                                st_nodes_str(by));
    }
    const int64_t thp = st_thp_bytes(pool);
    if (thp >= 0 && pool_size > 0) {
      const double thp_pct = 100.0 * static_cast<double>(thp) / static_cast<double>(pool_size);
      thp_ok = static_cast<uint64_t>(thp) * 2 >= pool_size;
      const char* thp_tag = thp == 0 ? "none" : (thp_ok ? "ok" : "partial");
      place_note += std::format(", THP {:.1f} % ({})", thp_pct, thp_tag);
    } else if (thp == 0) {
      thp_ok = false;
      place_note += ", THP 0.0 % (none)";
    }
    std::string mem;
    for (int i = 0; i < kPlaceNodes; ++i)
      if (by[static_cast<size_t>(i)] || i == cfg.pool_node) {
        const auto [fr, fp] = st_node_mem(i);
        if (fr >= 0) mem += std::format("{}node {} free {:.1f} file {:.1f} GB", mem.empty() ? "" : ", ", i, fr, fp);
      }
    if (!mem.empty()) place_note += " (after the fill: " + mem + ")";
#endif
    place_note += std::format(" [{:.2f} s]", st_now_s() - t0);
  }


  // Chunk geometry: per layer, cfg.cpu_nc chunks of whole down blocks (32 neurons: IQ4_NL / Q8_0; 64: Q2_0 and any
  // format without a whole 32-column piece), the larger ones first; 0 = the old 64-neuron chunks. NC = the most chunks
  // of any layer (the shared region's partial stride).
  // Post-capture VRAM pool expansion (s3:grow=M): once all CUDA Graphs are captured, any HBM free beyond the deferred
  // reserve plus M MB is converted into additional dynamic expert slots per size class, ordered by placement utility
  // beyond the initial static set, and warmed immediately from the host RAM pool (leaving no newly added slot empty for
  // the first windows to fill, so the start-up VRAM set is the same on every run of a build). The sealed plan - planned
  // ids, Q2 / protected masks, the static-r7 start-up set - stays as it was. Reproducible mode keeps its VRAM set; with
  // the S5 tier it stays off (the experts past the RAM tier would be read from the SSD at load end).
  std::string grow_after_capture() {
    if (cfg.uma_zerocopy || cfg.grow_margin_mb < 0) return "";
    if (cfg.vram_budget_gb >= 0.0) return "s3 grow after capture: off (explicit expert VRAM budget)\n";
    if (!placement_ready || !mk) fail("s3: grow after capture needs a loaded stage");
    if (cfg.reproducible) return "s3 grow after capture: off in reproducible mode (fixed VRAM set)\n";
    if (cfg.tier || (!pool && pool_fallback_chunks.empty())) return "s3 grow after capture: off with the S5 tier (the experts would come from the SSD at load end)\n";
    size_t f0 = 0, total_b = 0;
    VX_CK(cudaMemGetInfo(&f0, &total_b));
    const size_t raw_f0 = f0;
#if defined(_WIN32)
    double wddm_clamped_off = 0.0;
    bool wddm_active = false;
    if (cfg.vram_total_cap_bytes == 0 && total_b > 0) {
      // Mirror prepare(): keep post-capture growth inside Windows WDDM's non-paging process ceiling so growing
      // dynamic expert slots never steals the WDDM headroom or triggers host-RAM paging during prefill/decode.
      int tcc = 0;
      (void)cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, device);
      if (!tcc) {
        wddm_active = true;
        const uint64_t stage_used = cfg.engine_dev_bytes + dev_bytes + arena_bytes;
        const size_t wddm_proc_cap = ::vx::gpu::wddm_proc_cap_bytes(total_b, false);
        const size_t cap_left = wddm_proc_cap > stage_used ? static_cast<size_t>(wddm_proc_cap - stage_used) : 0;
        f0 = std::min(f0, cap_left);
        char pci_bus[32] = {};
        if (cudaDeviceGetPCIBusId(pci_bus, sizeof(pci_bus), device) == cudaSuccess) {
          const uint64_t nvml_free = ::vx::plan::nvml_phys_free_bytes_for_pci(pci_bus);
          if (nvml_free > 0) f0 = std::min<size_t>(f0, static_cast<size_t>(nvml_free));
        }
        if (raw_f0 > f0) wddm_clamped_off = static_cast<double>(raw_f0 - f0);
      }
    }
#endif
    if (cfg.vram_total_cap_bytes > 0 && cfg.vram_total_cap_bytes < total_b) {
      const uint64_t stage_used = cfg.engine_dev_bytes + dev_bytes + arena_bytes;
      const uint64_t dev_used = total_b > f0 ? static_cast<uint64_t>(total_b - f0) : 0;
      const uint64_t eff_used = std::max(stage_used, dev_used);
      const size_t cap_free = cfg.vram_total_cap_bytes > eff_used ? static_cast<size_t>(cfg.vram_total_cap_bytes - eff_used) : 0;
      total_b = cfg.vram_total_cap_bytes;
      f0 = std::min(f0, cap_free);
    }
    const double grow_b = (std::isfinite(cfg.grow_margin_mb) && cfg.grow_margin_mb > 0.0)
                              ? std::min(cfg.grow_margin_mb * 1e6, static_cast<double>(total_b))
                              : 0.0;
    double eff_margin_b = grow_b;
#if defined(_WIN32)
    if (wddm_active) {
      const bool low_vram = total_b > 0 && total_b <= 13'500'000'000ULL;
      double wddm_post_mb = 256.0;
      if (const char* s_pm = std::getenv("VX_WDDM_POST_MARGIN_MB"); s_pm && *s_pm) {
        const double pm = std::atof(s_pm);
        if (std::isfinite(pm) && pm > 0.0 && pm <= 1e6) wddm_post_mb = pm;
      }
      double wddm_floor_mb = 1050.0;
      if (const char* s_fl = std::getenv("VX_WDDM_GROW_FLOOR_MB"); s_fl && *s_fl) {
        const double fl = std::atof(s_fl);
        if (std::isfinite(fl) && fl >= 0.0 && fl <= 1e6) wddm_floor_mb = fl;
      }
      const double wddm_keep_b =
          low_vram ? std::max(wddm_post_mb * 1e6, wddm_floor_mb * 1e6 - wddm_clamped_off) : (wddm_post_mb * 1e6);
      eff_margin_b = std::max(eff_margin_b, wddm_keep_b);
    }
#endif
    const uint64_t total_reserve_b =
        prepared.deferred_reserve_bytes + (dflash2_allocated ? 0ULL : prepared.dflash2_reserve_bytes);
    const uint64_t keep = total_reserve_b + static_cast<uint64_t>(eff_margin_b);
    const uint64_t pad = static_cast<uint64_t>(cls_bytes.size()) * (2u << 20);  // allocation granularity per new arena
    uint64_t room = f0 > keep + pad ? f0 - keep - pad : 0;
    std::vector<char> planned(p_use.size(), 0);
    for (size_t i : prepared_order) planned[i] = 1;
    std::vector<size_t> order;
    for (size_t i = 0; i < p_use.size(); ++i)
      if (!planned[i]) order.push_back(i);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {  // prepare()'s order
      if (p_use[a] != p_use[b]) return p_use[a] > p_use[b];
      if (uniform_prior && !cfg.reproducible) {
        const size_t ea = a % static_cast<size_t>(E), eb = b % static_cast<size_t>(E);
        if (ea != eb) return ea < eb;
      }
      return a < b;
    });
    std::vector<int> more(cls_bytes.size(), 0);
    std::vector<std::pair<int, int>> pick;  // the experts the new slots take, in value order
    for (size_t i : order) {
      const size_t c = static_cast<size_t>(cls_of_layer[i / E]);
      if (cls_bytes[c] > room || !host_ptr[i]) continue;  // no RAM copy (static zone): never a dynamic slot
      room -= cls_bytes[c];
      ++more[c];
      pick.push_back({static_cast<int>(i / E), static_cast<int>(i % E)});
    }
    int added = 0, classes = 0;
    uint64_t bytes = 0;
    std::vector<int> granted(more.size(), 0);
    for (size_t c = 0; c < more.size(); ++c) {
      int want = more[c];
      if (!want) continue;
      void* p = nullptr;
      int got = 0;
      while (want > 0) {
        const uint64_t b = cls_bytes[c] * static_cast<uint64_t>(want);
        const cudaError_t err = cudaMalloc(&p, b + 256);
        if (err == cudaSuccess) {
          got = want;
          break;
        }
        (void)cudaGetLastError();  // clear sticky error before shrinking retry
        p = nullptr;
        if (err != cudaErrorMemoryAllocation) VX_CK(err);
        want /= 2;
      }
      if (!got) continue;
      const uint64_t b = cls_bytes[c] * static_cast<uint64_t>(got);
      arenas.push_back(p);
      arena_bytes += b;
      mk->extend(static_cast<int>(c), reinterpret_cast<uint64_t>(p), got);
      granted[c] = got;
      added += got, bytes += b, ++classes;
    }
    std::vector<std::pair<int, int>> granted_pick;
    granted_pick.reserve(static_cast<size_t>(added));
    for (const auto& le : pick) {
      const size_t c = static_cast<size_t>(cls_of_layer[static_cast<size_t>(le.first)]);
      if (granted[c] > 0) {
        --granted[c];
        granted_pick.push_back(le);
      }
    }
    // the warm-up: the picked experts into their new slots from the pinned RAM pool, then the device table
    const std::vector<Landing> landed = added ? mk->seed_extension(granted_pick) : std::vector<Landing>{};
    if (!landed.empty()) {
      struct StreamGuard {
        cudaStream_t s = nullptr;
        ~StreamGuard() {
          if (s) {
            (void)cudaStreamSynchronize(s);
            (void)cudaStreamDestroy(s);
          }
        }
      } sg;
      VX_CK(cudaStreamCreateWithFlags(&sg.s, cudaStreamNonBlocking));
      for (const Landing& d : landed) {
        const size_t i = static_cast<size_t>(d.layer) * E + d.expert;
        const uint8_t* src = hex[i].blob;
        VX_CK(cudaMemcpyAsync(reinterpret_cast<void*>(mk->ptr(d.layer, d.expert)), src, static_cast<size_t>(L[d.layer].blob),
                              cudaMemcpyHostToDevice, sg.s));
      }
      VX_CK(cudaStreamSynchronize(sg.s));
      VX_CK(cudaStreamDestroy(sg.s));
      sg.s = nullptr;
      upload_full_table();
      mk->take_pending_patches();  // already in it
      vram_expert_bytes += bytes;
    }
    if (static_cast<int>(landed.size()) != added)
      fail("s3: grow after capture filled {} of {} new slots (every picked expert has a RAM copy and a slot)", landed.size(), added);
    if (avs_switch) avs_try_on();
    size_t f1 = 0;
    VX_CK(cudaMemGetInfo(&f1, &total_b));
    return std::format("s3 grow after capture: +{} slots ({:.3f} GB) in {} classes, filled from the RAM pool in value order; "
                       "free VRAM {:.3f} -> {:.3f} GB (keep: deferred reserve {:.3f} GB + {:.0f} MB)\n",
                       added, bytes / 1e9, classes, raw_f0 / 1e9, f1 / 1e9, total_reserve_b / 1e9, eff_margin_b / 1e6);
  }

  // Load-time format check (offload/expert_accept.h): every run-time path of this stage must read every layer's expert formats, else the
  // load stops here, before any allocation or copy. The GPU fallback serves every run (misses, reproducible mode); the
  // CPU lane only where load() builds it (default mode with lane cores).
  void check_formats() const {
    const bool cpu = !cfg.reproducible && !cfg.cpu.p_cpus.empty();
    std::string bad;
    auto no = [&](int l, const char* role, uint32_t t, const char* path) {
      bad += std::format("{}layer {} {} {} ({})", bad.empty() ? "" : ", ", l, role, ggml_type_name(t), path);
    };
    for (int l = 0; l < NL; ++l) {
      if (!accept::gpu_fallback_gate_up(L[l].t_gu)) no(l, "gate/up", L[l].t_gu, "GPU fallback");
      if (!accept::gpu_fallback_down(L[l].t_down)) no(l, "down", L[l].t_down, "GPU fallback");
      if (cpu && !accept::cpu_gate_up(L[l].t_gu)) no(l, "gate/up", L[l].t_gu, "CPU lane");
      if (cpu && !accept::cpu_down(L[l].t_down)) no(l, "down", L[l].t_down, "CPU lane");
    }
    if (!bad.empty()) fail("s3: a run-time path cannot read these expert formats, refused at load: {}", bad);
  }

  void build_geometry() {
    const int W = static_cast<int>(cfg.cpu.p_cpus.size()) + (cfg.cpu.e_take_grade0 ? static_cast<int>(cfg.cpu.e_cpus.size()) : 0);
    const int want = cfg.cpu_nc == -2 ? std::max(FF / cpu::kChunk, 2 * W) : (cfg.cpu_nc < 0 ? std::max(1, W) : cfg.cpu_nc);
    std::memset(&geom, 0, sizeof geom);
    NC = 0;
    geom_plain = want == 0;
    for (int l = 0; l < NL; ++l) {
      int bs = cpu::kChunk;
      const long off32 = cpu::down_col_offset(L[l].t_down, 32);
      if (want > 0 && off32 > 0 && off32 % 2 == 0) bs = 32;
      if (const auto info = ggml_type_info(L[l].t_down);
          info && static_cast<int>(info->block_elems) > bs && FF % static_cast<int>(info->block_elems) == 0) {
        bs = static_cast<int>(info->block_elems);
        while (cpu::down_col_offset(L[l].t_down, bs) % 2 != 0 && FF % (2 * bs) == 0) bs *= 2;
      }
      const int nb = FF / bs;
      // k_post / k_fallback use dynamic shared memory = IR * 2 * max_nn * 4 bytes plus static __shared__ in k_post.
      // Clamp chunk neuron width so dynamic shared memory stays within the universal 48 KB per-block limit.
      constexpr size_t kMaxDynSmemBytes = 48128;
      const int max_nn_raw = static_cast<int>(kMaxDynSmemBytes / static_cast<size_t>(std::max(1, IR) * 8));
      const int max_nn_smem = std::max(bs, (max_nn_raw / bs) * bs);
      const int min_n_smem = std::clamp((FF + max_nn_smem - 1) / max_nn_smem, 1, std::min(nb, kMaxChunks));
      int n = (want > 0 && (cfg.cpu_nc > 0 || bs == 32 || (nb % want == 0)))
                  ? std::clamp(want, 1, std::min(nb, kMaxChunks))
                  : std::min(nb, FF / cpu::kChunk);
      n = std::max(n, min_n_smem);
      geom.n[l] = static_cast<uint8_t>(n);
      int at = 0;
      for (int c = 0; c < n; ++c) {
        geom.b[l][c] = static_cast<uint16_t>(at);
        at += bs * (nb / n + (c < nb % n ? 1 : 0));
      }
      geom.b[l][n] = static_cast<uint16_t>(at);
      if (at != FF) fail("s3: chunk geometry of layer {} covers {} of {} neurons", l, at, FF);
      for (int c = 0; c < n; ++c) {
        const int nn = geom.b[l][c + 1] - geom.b[l][c];
        const long off = cpu::down_col_offset(L[l].t_down, geom.b[l][c]), pb = cpu::down_col_offset(L[l].t_down, nn);
        if (off < 0 || pb <= 0 || off % 2 || pb % 2 || nn % 32)
          fail("s3: layer {} down format {} has no even piece for chunk {} ({} neurons)", l, ggml_type_name(L[l].t_down), c, nn);
        geom.max_nn = std::max(geom.max_nn, nn);
      }
      NC = std::max(NC, n);
      geom_plain &= n == FF / cpu::kChunk && geom.b[l][1] == cpu::kChunk;
    }
    if (NC > kMaxChunks) fail("s3: {} chunks per expert (at most {})", NC, kMaxChunks);
    const size_t need_smem = static_cast<size_t>(IR) * 2 * static_cast<size_t>(geom.max_nn) * 4;
    if (need_smem > 48128)
      fail("s3: fallback dynamic shared memory {} bytes (IR={}, max_nn={}) exceeds 48 KB per-block limit",
           need_smem, IR, geom.max_nn);
  }
  // The lane's makespan of k items of layer l in 64-neuron chunk times: the item's chunks claimed in order by W equal
  // workers (list schedule, scheduler cost model).
  std::array<float, kMaxItems + 1> geom_rounds(int l, int W) const {
    std::array<float, kMaxItems + 1> r{};
    for (int k = 1; k <= kMaxItems; ++k) {
      std::vector<double> busy(static_cast<size_t>(std::max(1, W)), 0.0);
      for (int it = 0; it < k; ++it)
        for (int c = 0; c < geom.n[l]; ++c) {
          auto m = std::min_element(busy.begin(), busy.end());
          *m += static_cast<double>(geom.b[l][c + 1] - geom.b[l][c]) / cpu::kChunk;
        }
      r[static_cast<size_t>(k)] = static_cast<float>(*std::max_element(busy.begin(), busy.end()));
    }
    return r;
  }

  int stage_numa_node() const {
    if (cfg.pool_node >= 0) return cfg.pool_node;
    int wn = -1;
    for (const auto& c : cfg.cpu.p_cpus) {
      if (c.numa_node < 0) continue;
      if (wn < 0) wn = c.numa_node;
      else if (wn != c.numa_node) return -1;
    }
    return wn;
  }

  std::vector<platform::LogicalCpu> stage_load_cpus() const {
    const auto ci = platform::cpu_info();
    const std::vector<int> allowed = platform::allowed_cpu_ids();
    auto is_allowed = [&](int id) {
      return allowed.empty() || std::find(allowed.begin(), allowed.end(), id) != allowed.end();
    };
    const char* env_ec = std::getenv("VX_CPU_USE_ECORES");
    const bool use_ecores = (env_ec && *env_ec && std::atoi(env_ec) != 0) || !cfg.cpu.e_cpus.empty();
    std::vector<int> pref_nodes;
    const int sn = stage_numa_node();
    if (sn >= 0) pref_nodes.push_back(sn);
    for (const auto& c : cfg.cpu.p_cpus)
      if (c.numa_node >= 0 && std::find(pref_nodes.begin(), pref_nodes.end(), c.numa_node) == pref_nodes.end())
        pref_nodes.push_back(c.numa_node);
    std::vector<platform::LogicalCpu> local_c, other_c;
    std::vector<std::pair<int, int>> seen_core;
    for (const auto& c : ci.cpus) {
      if (!is_allowed(c.id)) continue;
      if (!use_ecores && c.kind == platform::CoreKind::Efficiency) continue;
      if (std::find(seen_core.begin(), seen_core.end(), std::make_pair(c.package, c.core)) != seen_core.end()) continue;
      seen_core.push_back({c.package, c.core});
      if (!pref_nodes.empty() && std::find(pref_nodes.begin(), pref_nodes.end(), c.numa_node) != pref_nodes.end())
        local_c.push_back(c);
      else
        other_c.push_back(c);
    }
    local_c.insert(local_c.end(), other_c.begin(), other_c.end());
    if (local_c.empty()) local_c = cfg.cpu.p_cpus;
    bool explicit_cap = cfg.load_threads > 0;
    int cap = explicit_cap ? cfg.load_threads : 32;
    if (const char* env_lt = std::getenv("VX_LOAD_THREADS"); env_lt && *env_lt) {
      const int v = std::atoi(env_lt);
      if (v > 0) {
        cap = v;
        explicit_cap = true;
      }
    }
    const size_t lim = explicit_cap
                           ? static_cast<size_t>(std::max(1, cap))
                           : std::max<size_t>(cfg.cpu.p_cpus.size(), static_cast<size_t>(std::max(1, cap)));
    if (local_c.size() > lim) local_c.resize(lim);
    return local_c;
  }
#if defined(__linux__)
  struct ScopedStageNuma {
    cpu_set_t prev_mask{};
    bool had_mask = false;
    bool pinned_cpu = false;
    bool bound_node = false;
    ScopedStageNuma(int node, const std::vector<platform::LogicalCpu>& cpus) {
      const int eff_node = node >= 0 ? node : (!cpus.empty() ? cpus.front().numa_node : -1);
      if (eff_node < 0 && cpus.empty()) return;
      if (!cpus.empty()) {
        CPU_ZERO(&prev_mask);
        if (pthread_getaffinity_np(pthread_self(), sizeof(prev_mask), &prev_mask) == 0) {
          had_mask = true;
          pinned_cpu = platform::pin_current_thread(cpus.front());
        }
      }
      if (eff_node >= 0) bound_node = st_thread_bind_node(eff_node);
    }
    ~ScopedStageNuma() {
      if (bound_node) st_thread_default_policy();
      if (had_mask && pinned_cpu) (void)pthread_setaffinity_np(pthread_self(), sizeof(prev_mask), &prev_mask);
    }
  };
#endif
