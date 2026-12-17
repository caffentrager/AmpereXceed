#pragma once
// Patch 12c: Async Side-GPU Multi-Branch Speculative MTP & 0-ms Tree Drafter
// Included inside `namespace vx::spec` immediately after `struct SpecEngine::Impl` closes.
// Uses idle local PCIe GPUs (e.g. via VX_SIDE_DRAFT_DEVS=0,1) to run full-resident K=4 MTP
// pre-drafting in 100% parallel with the 4x NVLink TP+EP-4 verify window.
//
// Patch 12c fixes over 12b:
//   1. Eliminated async d2h_st vs verify(next) E->hyper overwrite race via wait_d2h() after commit_pipeline().
//   2. Fixed Dist::tok ascending-order invariant (separate topk_desc() for branch selection).
//   3. Full SuffixMatch parity with TP+EP-4 (full hist up to 4096 tokens, Synergy 1A/1B/1B+/1C mid-chain + 2/3 pad/burst).
//   4. Secondary tree-leaf coverage (top-2 non-trunk leaves, g1+g2) + rich env tuning & hit-vs-miss telemetry + VX_SIDE_DEBUG.

// Included directly inside `namespace vx::spec` (no nested namespace wrapper).
// Standard library and POSIX headers are included at file scope by src/gpu/engine.cu.

inline std::vector<int> parse_side_draft_devs_env() {
  std::vector<int> devs;
  const char* e = std::getenv("VX_SIDE_DRAFT_DEVS");
  if (!e || !*e) return devs;
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) return devs;
  std::stringstream ss(e);
  std::string item;
  while (std::getline(ss, item, ',')) {
    const size_t b = item.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) continue;
    const size_t en = item.find_last_not_of(" \t\r\n");
    const std::string tok = item.substr(b, en - b + 1);
    char* endp = nullptr;
    const long v = std::strtol(tok.c_str(), &endp, 10);
    if (endp == tok.c_str() || *endp != '\0' || v < 0 || v >= ndev) continue;
    const int d = static_cast<int>(v);
    if (std::find(devs.begin(), devs.end(), d) == devs.end()) devs.push_back(d);
  }
  return devs;
}

inline std::vector<std::vector<int>> parse_side_cpus_env() {
  std::vector<std::vector<int>> out;
  const char* e = std::getenv("VX_SIDE_CPUS");
  if (!e || !*e) return out;
  std::stringstream ss(e);
  std::string grp;
  while (std::getline(ss, grp, '/')) {
    std::vector<int> cpus;
    std::stringstream gs(grp);
    std::string tok;
    while (std::getline(gs, tok, ',')) {
      const auto dash = tok.find('-');
      if (dash != std::string::npos) {
        const int a = std::atoi(tok.substr(0, dash).c_str());
        const int b = std::atoi(tok.substr(dash + 1).c_str());
        for (int c = a; c <= b; ++c) cpus.push_back(c);
      } else if (!tok.empty()) {
        cpus.push_back(std::atoi(tok.c_str()));
      }
    }
    out.push_back(std::move(cpus));
  }
  return out;
}

inline int side_env_int(const char* name, int def) {
  const char* e = std::getenv(name);
  return (e && *e) ? std::atoi(e) : def;
}

inline double side_env_dbl(const char* name, double def) {
  const char* e = std::getenv(name);
  return (e && *e) ? std::atof(e) : def;
}

inline int side_tree_mode_env() { return side_env_int("VX_SIDE_TREE", 0); }
inline int side_branches_env() { return std::clamp(side_env_int("VX_SIDE_BRANCHES", 4), 1, 8); }
inline double side_wait_ms_env() { return std::clamp(side_env_dbl("VX_SIDE_WAIT_MS", 1.0), 0.0, 20.0); }
inline int side_max_streak_env() { return std::max(0, side_env_int("VX_SIDE_MAX_STREAK", 0)); }
inline int side_debug_env() { return side_env_int("VX_SIDE_DEBUG", 0); }
inline double side_min_g1_p_env() { return std::clamp(side_env_dbl("VX_SIDE_MIN_G1_P", 0.0), 0.0, 1.0); }
inline int side_max_l_env() { return std::max(0, side_env_int("VX_SIDE_MAX_L", 0)); }
inline int side_sfx_only_env() { return side_env_int("VX_SIDE_SFX_ONLY", 0); }

inline void pin_thread_cpus(const std::vector<int>& cpus) {
#ifdef __linux__
  if (cpus.empty()) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  for (int c : cpus)
    if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
  (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
  (void)cpus;
#endif
}

struct SideBranchKey {
  std::vector<int32_t> path;  // accepted DraftTree node indices (excluding root 0)
  int32_t bonus = -1;
  bool operator==(const SideBranchKey& o) const { return bonus == o.bonus && path == o.path; }
};

enum SideBranchTag : int {
  SIDE_TAG_FULL_G1 = 0,
  SIDE_TAG_FULL_G2 = 1,
  SIDE_TAG_FULL_G3 = 2,
  SIDE_TAG_PARTIAL = 3,
  SIDE_TAG_SEC_TREE = 4,
};

struct SideBranchResult {
  SideBranchKey key;
  DraftTree tree;
  int tag = SIDE_TAG_FULL_G1;
  double ms = 0.0;
};

struct SideCommitEntry {
  int pos = -1;
  int32_t tok = -1;
  int32_t next_tok = -1;
};

struct SideCommitRing {
  static constexpr int kCap = 256;
  float* slab = nullptr;  // pinned [kCap * HCH]
  int HCH = 0;
  std::vector<SideCommitEntry> meta;
  int start_pos = 0;  // oldest pos still valid in ring
  int end_pos = 0;    // one past newest committed pos (ring holds [start_pos, end_pos))
  cudaEvent_t ready_ev = nullptr;
  bool has_ev = false;

  void init(int hch) {
    HCH = hch;
    meta.assign(kCap, {});
    VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&slab), sizeof(float) * kCap * static_cast<size_t>(HCH),
                              cudaHostAllocPortable));
    reset();
  }
  void destroy() {
    if (slab) {
      (void)cudaFreeHost(slab);
      slab = nullptr;
    }
  }
  void reset() {
    start_pos = 0;
    end_pos = 0;
    has_ev = false;
    for (auto& e : meta) e = {};
  }
  float* ptr_for(int pos) const { return slab + static_cast<size_t>(pos % kCap) * static_cast<size_t>(HCH); }
  SideCommitEntry& entry_for(int pos) { return meta[static_cast<size_t>(pos % kCap)]; }
  const SideCommitEntry& entry_for(int pos) const { return meta[static_cast<size_t>(pos % kCap)]; }
};

struct SideJob {
  uint64_t job_id = 0;
  int req = 0;
  int root_pos = 0;
  int ring_end_pos = 0;
  cudaEvent_t hch_ready_ev = nullptr;
  bool has_hch_ev = false;
  bool prefill_sync_only = false;
  DraftTree y_tree;
  TreePolicy eff_pol;
  std::vector<int32_t> hist;
  int32_t eos_tok = -1;
  bool sfx_on = false;
  int sfx_cap_base = 7;
  int sfx_cap_burst = 15;
  int target_max_rows = 8;
  std::vector<int> target_buckets;
};

struct SideDrafterPool {
  struct Worker {
    int wid = 0;
    int cuda_dev = 0;
    std::vector<int> cpus;
    std::unique_ptr<SpecEngine::Impl> eng;
    std::vector<int> ingested_end;  // per-req next pos not yet ingested into eng
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    bool has_job = false;
    bool busy = false;
    bool stop = false;
    std::atomic<bool> dead{false};
    SideJob job;
    // Active branch announcement for smart short-wait on exact match
    std::mutex act_mu;
    bool has_active_key = false;
    SideBranchKey active_key;
    uint64_t active_job_id = 0;
    uint64_t done_job_id = 0;
  };

  int owner_dev = 0;
  int HCH = 0;
  int max_req_slots = 1;
  int tree_mode = 0;
  int max_branches = 4;
  double wait_ms_cap = 1.0;
  int max_streak = 0;
  int debug_lvl = 0;
  double min_g1_p = 0.0;
  int max_l = 0;
  int sfx_only = 0;
  double prose_qconf = 0.16;
  double prose_qminp = 0.24;
  double prose_expq = 0.22;
  double code_qconf = 0.26;
  double code_qminp = 0.28;
  double code_expq = 0.14;

  cudaStream_t d2h_st = nullptr;
  cudaEvent_t d2h_ev = nullptr;
  bool d2h_pending = false;
  bool d2h_drain_failed = false;
  std::vector<SideCommitRing> rings;
  std::vector<std::unique_ptr<Worker>> workers;

  mutable std::mutex res_mu;
  std::condition_variable res_cv;
  uint64_t cur_job_id = 0;
  std::vector<SideBranchResult> cur_results;
  std::atomic<bool> cancel_flag{false};

  // Telemetry
  uint64_t stat_windows = 0;
  uint64_t stat_hits = 0;
  uint64_t stat_hit_tag[5] = {};
  uint64_t stat_miss = 0;
  uint64_t stat_streak_refresh = 0;
  uint64_t stat_waited = 0;
  double stat_wait_us = 0.0;
  double stat_worker_ms_sum = 0.0;
  uint64_t stat_worker_jobs = 0;
  uint64_t stat_side_win = 0;
  uint64_t stat_side_tok = 0;
  uint64_t stat_side_rows = 0;
  uint64_t stat_main_win = 0;
  uint64_t stat_main_tok = 0;
  uint64_t stat_main_rows = 0;
  uint64_t debug_win_idx = 0;

  SideDrafterPool(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const gpu::Config& base_cfg,
                  const SpecConfig& base_sc, int owner_device, int hch, int req_slots, const std::vector<int>& devs)
      : owner_dev(owner_device),
        HCH(hch),
        max_req_slots(std::max(1, req_slots)),
        tree_mode(side_tree_mode_env()),
        max_branches(side_branches_env()),
        wait_ms_cap(side_wait_ms_env()),
        max_streak(side_max_streak_env()),
        debug_lvl(side_debug_env()),
        min_g1_p(side_min_g1_p_env()),
        max_l(side_max_l_env()),
        sfx_only(side_sfx_only_env()),
        prose_qconf(side_env_dbl("VX_SIDE_PROSE_QCONF", 0.16)),
        prose_qminp(side_env_dbl("VX_SIDE_PROSE_QMINP", 0.24)),
        prose_expq(side_env_dbl("VX_SIDE_PROSE_EXPQ", 0.22)),
        code_qconf(side_env_dbl("VX_SIDE_CODE_QCONF", 0.26)),
        code_qminp(side_env_dbl("VX_SIDE_CODE_QMINP", 0.28)),
        code_expq(side_env_dbl("VX_SIDE_CODE_EXPQ", 0.14)) {
    int prev_dev = 0;
    VX_CK(cudaGetDevice(&prev_dev));
    struct DevRestore {
      int dev;
      ~DevRestore() { if (dev >= 0) (void)cudaSetDevice(dev); }
    } dev_restore{prev_dev};
    try {
      VX_CK(cudaSetDevice(owner_dev));
      VX_CK(cudaStreamCreateWithFlags(&d2h_st, cudaStreamNonBlocking));
      VX_CK(cudaEventCreateWithFlags(&d2h_ev, cudaEventDisableTiming));
      rings.resize(static_cast<size_t>(max_req_slots));
      for (auto& r : rings) r.init(HCH);

      const auto cpu_groups = parse_side_cpus_env();
      workers.reserve(devs.size());
      std::vector<std::thread> init_threads;
      workers.resize(devs.size());
      std::exception_ptr init_err;
      std::mutex err_mu;

      for (size_t i = 0; i < devs.size(); ++i) {
        workers[i] = std::make_unique<Worker>();
        workers[i]->wid = static_cast<int>(i);
        workers[i]->cuda_dev = devs[i];
        if (i < cpu_groups.size()) workers[i]->cpus = cpu_groups[i];
        workers[i]->ingested_end.assign(static_cast<size_t>(max_req_slots), 0);

        init_threads.emplace_back([&, i]() {
          try {
            pin_thread_cpus(workers[i]->cpus);
            gpu::Config ccfg = base_cfg;
            ccfg.device = devs[i];
            ccfg.mtp_only_carrier = true;
            ccfg.ep_world = 1;
            ccfg.ep_rank = 0;
            ccfg.layer_begin = 0;
            ccfg.layer_end = -1;
            ccfg.prefill_allowed = false;
            ccfg.max_requests = max_req_slots;
            ccfg.max_rows = std::max(base_sc.max_rows, base_sc.mtp_max_rows);
            ccfg.spec_stage.reset();
            ccfg.tracks_off = {"s3", "s4", "s5", "s7"};

            SpecConfig ssc = base_sc;
            ssc.max_req = max_req_slots;
            ssc.mtp_resident = 0;
            ssc.draft_topk = std::max(4, base_sc.draft_topk);
            ssc.topk_mapped = true;
            ssc.device_sampler = false;
            ssc.staging_slots = 1;
            ssc.l1_pw = 0;
            ssc.l1_pw_auto = false;
            ssc.stage_ts = false;
            ssc.gap_ts = false;
            ssc.mtp_route_log.clear();

            workers[i]->eng = std::make_unique<SpecEngine::Impl>(SpecEngine::Impl::SideMtpOnly{}, mf, mb, ccfg, ssc);
          } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (!init_err) init_err = std::current_exception();
          }
        });
      }
      for (auto& t : init_threads) t.join();
      if (init_err) std::rethrow_exception(init_err);

      for (size_t i = 0; i < workers.size(); ++i) {
        Worker* w = workers[i].get();
        w->th = std::thread([this, w]() { worker_loop(*w); });
      }
    } catch (...) {
      stop_and_join();
      throw;
    }
    std::string dlist;
    for (size_t i = 0; i < devs.size(); ++i) dlist += (i ? "," : "") + std::to_string(devs[i]);
    const double gb = workers.empty() || !workers[0]->eng ? 0.0 : workers[0]->eng->bytes / 1e9;
    std::printf(
        "s2 side drafter (Patch 12c): %zu worker(s) on dev [%s] (%.3f GB/card, K=%d, tree=%d, branches=%d/worker, "
        "wait<=%.1fms, max_streak=%d)\n",
        workers.size(), dlist.c_str(), gb, workers.empty() ? 4 : workers[0]->eng->sc.draft_topk, tree_mode,
        max_branches, wait_ms_cap, max_streak);
  }

  ~SideDrafterPool() { stop_and_join(); }

  void stop_and_join() {
    cancel_flag.store(true, std::memory_order_release);
    for (auto& wp : workers) {
      if (!wp) continue;
      {
        std::lock_guard<std::mutex> lk(wp->mu);
        wp->stop = true;
      }
      wp->cv.notify_all();
    }
    for (auto& wp : workers) {
      if (wp && wp->th.joinable()) wp->th.join();
    }
    int prev_dev = 0;
    const bool ok_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    for (auto& wp : workers) {
      if (wp && wp->eng) {
        (void)cudaSetDevice(wp->cuda_dev);
        wp->eng.reset();
      }
    }
    workers.clear();
    bool dma_drained = true;
    if (d2h_ev || d2h_st) {
      const bool dev_ok = (cudaSetDevice(owner_dev) == cudaSuccess);
      const bool st_ok = dev_ok && (!d2h_st || cudaStreamSynchronize(d2h_st) == cudaSuccess);
      if (st_ok) {
        if (d2h_ev) {
          (void)cudaEventDestroy(d2h_ev);
          d2h_ev = nullptr;
        }
        if (d2h_st) {
          (void)cudaStreamDestroy(d2h_st);
          d2h_st = nullptr;
        }
      } else {
        dma_drained = false;
        d2h_drain_failed = true;
        (void)cudaGetLastError();
        std::fprintf(stderr, "spec: SideDrafterPool owner_dev/d2h_st drain failed; retaining DMA buffers\n");
        d2h_ev = nullptr;
        d2h_st = nullptr;
      }
    }
    if (dma_drained) {
      for (auto& r : rings) r.destroy();
    } else {
      for (auto& r : rings) {
        r.slab = nullptr;
        r.HCH = 0;
        r.ready_ev = nullptr;
        r.reset();
      }
    }
    rings.clear();
    if (ok_prev) (void)cudaSetDevice(prev_dev);
  }

  void wait_all_idle() {
    cancel_flag.store(true, std::memory_order_release);
    for (auto& wp : workers) {
      std::unique_lock<std::mutex> lk(wp->mu);
      wp->cv.wait(lk, [&] { return wp->dead || (!wp->has_job && !wp->busy); });
    }
  }

  // Ensures any in-flight async D2H of the main GPU's E->hyper into the pinned host ring has completed
  // BEFORE the main GPU can launch another main window (which overwrites E->hyper in embed_kernel!)
  // and BEFORE side workers read the host ring.
  void wait_d2h() {
    if (!d2h_pending || !d2h_ev) return;
    int prev_dev = 0;
    VX_CK(cudaGetDevice(&prev_dev));
    struct DevRestore {
      int prev;
      int cur;
      ~DevRestore() { if (prev >= 0 && prev != cur) (void)cudaSetDevice(prev); }
    } dev_restore{prev_dev, owner_dev};
    if (prev_dev != owner_dev) VX_CK(cudaSetDevice(owner_dev));
    VX_CK(cudaEventSynchronize(d2h_ev));
    d2h_pending = false;
    if (prev_dev != owner_dev) {
      VX_CK(cudaSetDevice(prev_dev));
      dev_restore.prev = -1;
    }
  }

  exec::DrainState query_d2h_drain() noexcept {
    if (d2h_drain_failed) return exec::DrainState::Failed;
    if (!d2h_st) return exec::DrainState::Complete;
    int prev_dev = -1;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    struct DevRestore {
      int prev;
      int cur;
      bool active;
      ~DevRestore() { if (active && prev != cur) (void)cudaSetDevice(prev); }
    } restore{prev_dev, owner_dev, have_prev};
    if (!have_prev || (prev_dev != owner_dev && cudaSetDevice(owner_dev) != cudaSuccess))
      return exec::DrainState::Failed;
    const cudaError_t r = cudaStreamQuery(d2h_st);
    if (r == cudaErrorNotReady) return exec::DrainState::Pending;
    if (r != cudaSuccess) return exec::DrainState::Failed;
    d2h_pending = false;
    return exec::DrainState::Complete;
  }

  void reset_req(int req) {
    if (req < 0 || req >= max_req_slots) return;
    wait_d2h();
    wait_all_idle();
    rings[static_cast<size_t>(req)].reset();
    int prev_dev = 0;
    VX_CK(cudaGetDevice(&prev_dev));
    struct DevRestore {
      int prev;
      ~DevRestore() { if (prev >= 0) (void)cudaSetDevice(prev); }
    } dev_restore{prev_dev};
    for (auto& wp : workers) {
      if (wp->dead.load(std::memory_order_acquire)) continue;
      wp->ingested_end[static_cast<size_t>(req)] = 0;
      auto& q = wp->eng->reqs[static_cast<size_t>(req)];
      q = {};
      q.used = true;
      q.base_req = req;
      VX_CK(cudaSetDevice(wp->cuda_dev));
      VX_CK(cudaMemsetAsync(wp->eng->mp.raw_keys + static_cast<size_t>(req) * 4 * wp->eng->D.ix_dim, 0,
                            sizeof(float) * 4 * wp->eng->D.ix_dim, wp->eng->st));
      wp->eng->lsa_state.invalidate(wp->eng->st);
    }
    VX_CK(cudaSetDevice(prev_dev));
    dev_restore.prev = -1;
  }

  void reset_stats() {
    std::lock_guard<std::mutex> lk(res_mu);
    stat_windows = 0;
    stat_hits = 0;
    for (auto& x : stat_hit_tag) x = 0;
    stat_miss = 0;
    stat_streak_refresh = 0;
    stat_waited = 0;
    stat_wait_us = 0.0;
    stat_worker_ms_sum = 0.0;
    stat_worker_jobs = 0;
    stat_side_win = 0;
    stat_side_tok = 0;
    stat_side_rows = 0;
    stat_main_win = 0;
    stat_main_tok = 0;
    stat_main_rows = 0;
    debug_win_idx = 0;
  }

  void note_window_result(bool from_side, int acc_toks, int n_rows, int streak, bool next_hit) {
    if (from_side) {
      ++stat_side_win;
      stat_side_tok += static_cast<uint64_t>(acc_toks);
      stat_side_rows += static_cast<uint64_t>(n_rows);
    } else {
      ++stat_main_win;
      stat_main_tok += static_cast<uint64_t>(acc_toks);
      stat_main_rows += static_cast<uint64_t>(n_rows);
    }
    if (debug_lvl > 0 && debug_win_idx < 15) {
      std::printf("  [SIDE_DBG w%llu] src=%s rows=%d acc=%d streak=%d next_hit=%d\n",
                  static_cast<unsigned long long>(debug_win_idx), from_side ? "SIDE" : "MAIN", n_rows, acc_toks,
                  streak, next_hit ? 1 : 0);
    }
    ++debug_win_idx;
  }

  std::string stats_report() const {
    std::lock_guard<std::mutex> lk(res_mu);
    if (stat_windows == 0) return {};
    const double hr = 100.0 * static_cast<double>(stat_hits) / static_cast<double>(stat_windows);
    const double avg_wait = stat_windows ? (stat_wait_us / static_cast<double>(stat_windows)) : 0.0;
    const double avg_wms = stat_worker_jobs ? (stat_worker_ms_sum / static_cast<double>(stat_worker_jobs)) : 0.0;
    const double side_tw = stat_side_win ? (static_cast<double>(stat_side_tok) / static_cast<double>(stat_side_win)) : 0.0;
    const double side_rw = stat_side_win ? (static_cast<double>(stat_side_rows) / static_cast<double>(stat_side_win)) : 0.0;
    const double main_tw = stat_main_win ? (static_cast<double>(stat_main_tok) / static_cast<double>(stat_main_win)) : 0.0;
    const double main_rw = stat_main_win ? (static_cast<double>(stat_main_rows) / static_cast<double>(stat_main_win)) : 0.0;
    return std::format(
        "side drafter: hits {}/{} ({:.1f} %) [g1={} g2={} g3={} part={} sec={}] miss {} (ref={}) | "
        "side={:.3f}/{:.2f} ({}w) main={:.3f}/{:.2f} ({}w) | avg wait {:.1f} us ({} waits) | avg worker {:.2f} ms",
        stat_hits, stat_windows, hr, stat_hit_tag[0], stat_hit_tag[1], stat_hit_tag[2], stat_hit_tag[3],
        stat_hit_tag[4], stat_miss, stat_streak_refresh, side_tw, side_rw, stat_side_win, main_tw, main_rw, stat_main_win,
        avg_wait, stat_waited, avg_wms);
  }

  // Called on owner_dev (main GPU) right after verify finished (E->hyper is ready on owner_dev).
  // Copies accepted rows asynchronously on d2h_st in parallel with commit_pipeline(); caller MUST invoke wait_d2h()
  // right after commit_pipeline() finishes so E->hyper is never overwritten before D2H completes!
  void record_commit_from_gpu(int req, const float* d_hyper_main, const std::vector<int>& rows,
                              const std::vector<int>& positions, const std::vector<int32_t>& tokens,
                              bool is_prefill_chunk = false) {
    if (req < 0 || req >= max_req_slots || rows.empty() || positions.size() != rows.size() || tokens.size() != rows.size()) return;
    if (positions.front() < 0) return;
    SideCommitRing& ring = rings[static_cast<size_t>(req)];
    const int n = static_cast<int>(rows.size());
    // Ensure no worker thread is still reading/syncing from ring before mutating entries or ring pointers.
    wait_all_idle();
    // Wait for any previous D2H before writing/wrapping ring
    wait_d2h();
    // During long prefill (>128 tokens), sync workers before ring wraps around.
    if (ring.end_pos - ring.start_pos + n >= SideCommitRing::kCap - 16) {
      sync_prefill_workers(req);
    }
    // Resolve previous unknown tail if contiguous
    if (ring.end_pos > ring.start_pos && positions[0] == ring.end_pos) {
      auto& prev = ring.entry_for(ring.end_pos - 1);
      if (prev.next_tok < 0) prev.next_tok = tokens[0];
    }
    int prev_dev = 0;
    VX_CK(cudaGetDevice(&prev_dev));
    struct DevRestore {
      int prev;
      int cur;
      ~DevRestore() { if (prev >= 0 && prev != cur) (void)cudaSetDevice(prev); }
    } dev_restore{prev_dev, owner_dev};
    if (prev_dev != owner_dev) VX_CK(cudaSetDevice(owner_dev));

    // Coalesce contiguous runs in BOTH source rows and destination ring slots!
    int j = 0;
    while (j < n) {
      int run = 1;
      const int p0 = positions[static_cast<size_t>(j)];
      if (p0 < 0) { ++j; continue; }
      const int r0 = rows[static_cast<size_t>(j)];
      const int slot0 = p0 % SideCommitRing::kCap;
      while (j + run < n && rows[static_cast<size_t>(j + run)] == r0 + run &&
             positions[static_cast<size_t>(j + run)] == p0 + run && slot0 + run < SideCommitRing::kCap) {
        ++run;
      }
      VX_CK(cudaMemcpyAsync(ring.ptr_for(p0), d_hyper_main + static_cast<size_t>(r0) * static_cast<size_t>(HCH),
                            sizeof(float) * static_cast<size_t>(HCH) * static_cast<size_t>(run),
                            cudaMemcpyDeviceToHost, d2h_st));
      j += run;
    }
    VX_CK(cudaEventRecord(d2h_ev, d2h_st));
    d2h_pending = true;

    for (int i = 0; i < n; ++i) {
      const int p = positions[static_cast<size_t>(i)];
      auto& e = ring.entry_for(p);
      e.pos = p;
      e.tok = tokens[static_cast<size_t>(i)];
      e.next_tok = (i + 1 < n) ? tokens[static_cast<size_t>(i + 1)] : -1;
    }
    ring.end_pos = positions.back() + 1;
    if (ring.end_pos - ring.start_pos > SideCommitRing::kCap) ring.start_pos = ring.end_pos - SideCommitRing::kCap;
    ring.ready_ev = d2h_ev;
    ring.has_ev = true;

    if (prev_dev != owner_dev) {
      VX_CK(cudaSetDevice(prev_dev));
      dev_restore.prev = -1;
    }
    if (is_prefill_chunk && ring.end_pos - ring.start_pos >= 96) {
      wait_d2h();
      sync_prefill_workers(req);
    }
  }

  // Synchronously catch up all side workers during long prefill so the 256-slot ring never overflows.
  void sync_prefill_workers(int req) {
    if (req < 0 || req >= max_req_slots) return;
    wait_d2h();
    wait_all_idle();
    SideCommitRing& ring = rings[static_cast<size_t>(req)];
    if (ring.end_pos <= ring.start_pos) return;
    SideJob j{};
    j.job_id = ++cur_job_id;
    j.req = req;
    j.root_pos = ring.end_pos;
    j.ring_end_pos = ring.end_pos;
    j.hch_ready_ev = nullptr;
    j.has_hch_ev = false;
    j.prefill_sync_only = true;
    cancel_flag.store(false, std::memory_order_release);
    for (auto& wp : workers) {
      bool queued = false;
      {
        std::lock_guard<std::mutex> lk(wp->mu);
        if (!wp->dead) {
          wp->job = j;
          wp->has_job = true;
          queued = true;
        }
      }
      if (queued) wp->cv.notify_one();
    }
    for (auto& wp : workers) {
      std::unique_lock<std::mutex> lk(wp->mu);
      wp->cv.wait(lk, [&] { return wp->dead || (!wp->has_job && !wp->busy); });
    }
    ring.start_pos = std::max(ring.start_pos, ring.end_pos - 1);
  }

  // Non-blocking kick right before TP+EP-4 verify(Y) runs!
  void start_speculative(int req, const DraftTree& y_tree, const TreePolicy& eff_pol, const std::vector<int32_t>& hist,
                         int32_t eos_tok, bool sfx_on, int sfx_cap_base, int sfx_cap_burst, int target_max_rows,
                         const std::vector<int>& target_buckets) {
    if (workers.empty() || req < 0 || req >= max_req_slots || y_tree.nodes.empty()) return;
    wait_d2h();
    wait_all_idle();
    SideCommitRing& ring = rings[static_cast<size_t>(req)];
    if (ring.end_pos != y_tree.root_pos || ring.end_pos <= 0) return;

    SideJob j{};
    j.job_id = ++cur_job_id;
    j.req = req;
    j.root_pos = y_tree.root_pos;
    j.ring_end_pos = ring.end_pos;
    j.hch_ready_ev = nullptr;
    j.has_hch_ev = false;  // wait_d2h() already ensured ring is 100% resident in pinned RAM!
    j.prefill_sync_only = false;
    j.y_tree = y_tree;
    j.eff_pol = eff_pol;
    const size_t htail = std::min<size_t>(hist.size(), 4096);
    j.hist.assign(hist.end() - static_cast<std::ptrdiff_t>(htail), hist.end());
    j.eos_tok = eos_tok;
    j.sfx_on = sfx_on;
    j.sfx_cap_base = sfx_cap_base;
    j.sfx_cap_burst = sfx_cap_burst;
    j.target_max_rows = target_max_rows;
    j.target_buckets = target_buckets;

    {
      std::lock_guard<std::mutex> lk(res_mu);
      cur_results.clear();
    }
    cancel_flag.store(false, std::memory_order_release);

    for (auto& wp : workers) {
      bool queued = false;
      {
        std::lock_guard<std::mutex> lk(wp->mu);
        if (!wp->dead) {
          wp->job = j;
          wp->has_job = true;
          queued = true;
        }
      }
      if (queued) wp->cv.notify_one();
    }
  }

  // Called immediately after verify(Y) returns (accepted_path, bonus_tok).
  // Instant (<2 us) lookup; waits up to wait_ms_cap ONLY if a worker is actively finishing the EXACT match!
  bool try_take(int /*req*/, const std::vector<int32_t>& accepted_path, int32_t bonus_tok, DraftTree& out_tree,
                int cur_streak = 0) {
    if (workers.empty() || cur_job_id == 0) return false;
    if (max_streak > 0 && cur_streak >= max_streak) {
      ++stat_windows;
      ++stat_miss;
      ++stat_streak_refresh;
      cancel_flag.store(true, std::memory_order_release);
      return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    ++stat_windows;
    const SideBranchKey want{accepted_path, bonus_tok};

    auto find_locked = [&]() -> int {
      for (size_t i = 0; i < cur_results.size(); ++i) {
        if (cur_results[i].key == want) return static_cast<int>(i);
      }
      return -1;
    };

    auto any_worker_building_exact = [&]() -> bool {
      for (auto& wp : workers) {
        if (wp->dead.load(std::memory_order_acquire)) continue;
        std::lock_guard<std::mutex> alk(wp->act_mu);
        if (wp->active_job_id == cur_job_id && wp->done_job_id < cur_job_id) {
          if (wp->has_active_key && wp->active_key == want) return true;
        }
      }
      return false;
    };

    auto any_worker_still_advancing = [&]() -> bool {
      for (auto& wp : workers) {
        if (wp->dead.load(std::memory_order_acquire)) continue;
        std::lock_guard<std::mutex> alk(wp->act_mu);
        if (wp->done_job_id < cur_job_id && !wp->has_active_key) return true;
      }
      return false;
    };

    std::unique_lock<std::mutex> lk(res_mu);
    int idx = find_locked();
    if (idx < 0 && wait_ms_cap > 0.0 && (any_worker_building_exact() || any_worker_still_advancing())) {
      ++stat_waited;
      const auto deadline = t0 + std::chrono::microseconds(static_cast<int64_t>(wait_ms_cap * 1000.0));
      while (idx < 0) {
        const bool wait_worth = any_worker_building_exact() || any_worker_still_advancing();
        if (!wait_worth) break;
        if (res_cv.wait_until(lk, deadline) == std::cv_status::timeout) {
          idx = find_locked();
          break;
        }
        idx = find_locked();
      }
    }
    const double wait_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    stat_wait_us += wait_us;

    if (idx >= 0) {
      out_tree = std::move(cur_results[static_cast<size_t>(idx)].tree);
      const int tag = cur_results[static_cast<size_t>(idx)].tag;
      ++stat_hits;
      if (tag >= 0 && tag < 5) ++stat_hit_tag[tag];
      lk.unlock();
      cancel_flag.store(true, std::memory_order_release);
      return true;
    }
    ++stat_miss;
    lk.unlock();
    cancel_flag.store(true, std::memory_order_release);
    return false;
  }

 private:
  // Build upgraded side TreePolicy (0-ms branching when tree_mode > 0).
  //   tree_mode == 0: exact parity with TP+EP-4 chain policy (0 extra branching).
  //   tree_mode == 1: 0-ms tree4 on prose ONLY (inside R=4); chain+suffix untouched on code/struct!
  //   tree_mode == 2: 0-ms tree4 on prose + 0-ms tree inside R=8 on code/struct.
  //   tree_mode == 3: 0-ms tree4 on prose + 0-ms tree15 inside R=16 on code/struct.
  TreePolicy make_branch_policy(const SideJob& j) const {
    TreePolicy p = j.eff_pol;
    const int row_lim = std::max(1, j.target_max_rows - 1);
    if (tree_mode <= 0) {
      p.max_nodes = std::min<int32_t>(p.max_nodes, row_lim);
      if (p.burst_max_nodes > row_lim) p.burst_max_nodes = row_lim;
      return p;
    }
    if (p.prose_now) {
      // 0-ms tree4 inside R=4 bucket (4 rows = 0 extra target verify time on TP+EP-4!)
      p.branch = 2;
      p.max_depth = 3;
      p.max_nodes = std::min<int32_t>(3, row_lim);
      p.q_conf = static_cast<float>(prose_qconf);
      p.q_min_p = static_cast<float>(prose_qminp);
      p.expand_min_path_q = prose_expq;
      p.depth_rule = nullptr;
      p.burst_max_nodes = 0;
    } else if (tree_mode >= 2) {
      p.branch = 2;
      const int cap =
          (tree_mode >= 3) ? std::min(row_lim, 15) : std::min<int32_t>(row_lim, std::max<int32_t>(p.max_nodes, 7));
      p.max_nodes = cap;
      p.max_depth = cap;
      p.q_conf = static_cast<float>(code_qconf);
      p.q_min_p = static_cast<float>(code_qminp);
      p.expand_min_path_q = code_expq;
      p.depth_rule = nullptr;
      p.burst_max_nodes = 0;
    }
    p.max_nodes = std::min<int32_t>(p.max_nodes, row_lim);
    if (p.burst_max_nodes > row_lim) p.burst_max_nodes = row_lim;
    return p;
  }

  bool sync_worker_true_kv(Worker& w, const SideJob& j) {
    auto& E = *w.eng;
    const int req = j.req;
    SideCommitRing& ring = rings[static_cast<size_t>(req)];
    int& ing = w.ingested_end[static_cast<size_t>(req)];
    if (j.has_hch_ev && j.hch_ready_ev) {
      VX_CK(cudaEventSynchronize(j.hch_ready_ev));
    }
    if (ing < ring.start_pos) {
      return false;
    }
    auto& q = E.reqs[static_cast<size_t>(req)];
    if (!q.used) {
      q = {};
      q.used = true;
      q.base_req = req;
    }
    // Resolve previous unknown tail if ring now has its next_tok
    if (!q.pend.empty() && q.pend.back().token < 0) {
      const int tp = q.pend.back().pos;
      if (tp >= ring.start_pos && tp < j.ring_end_pos) {
        const int32_t nt = ring.entry_for(tp).next_tok;
        if (nt >= 0) q.pend.back().token = nt;
      }
    }
    const int stride = E.pend_stride();
    while (ing < j.ring_end_pos) {
      if (static_cast<int>(q.pend.size()) >= stride - 2) {
        E.run_true_steps({req}, /*keep_last_unknown=*/true, {}, {}, SpecEngine::Impl::MtpStepKind::PrefixCacheOnly);
      }
      const int room = stride - static_cast<int>(q.pend.size());
      const int take = std::min(room, j.ring_end_pos - ing);
      int off = 0;
      while (off < take) {
        const int p0 = ing + off;
        const int slot0 = p0 % SideCommitRing::kCap;
        const int run = std::min(take - off, SideCommitRing::kCap - slot0);
        const int prow0 = static_cast<int>(q.pend.size());
        VX_CK(cudaMemcpyAsync(
            E.d_pend + (static_cast<size_t>(req) * static_cast<size_t>(stride) + static_cast<size_t>(prow0)) *
                           static_cast<size_t>(E.D.HCH),
            ring.ptr_for(p0), sizeof(float) * static_cast<size_t>(E.D.HCH) * static_cast<size_t>(run),
            cudaMemcpyHostToDevice, E.st));
        for (int k = 0; k < run; ++k) {
          const auto& ent = ring.entry_for(p0 + k);
          q.pend.push_back({ent.pos, ent.next_tok, prow0 + k});
        }
        off += run;
      }
      ing += take;
      E.run_true_steps({req}, /*keep_last_unknown=*/true, {}, {}, SpecEngine::Impl::MtpStepKind::PrefixCacheOnly);
    }
    return q.n_mtp == j.ring_end_pos - 1 && !q.pend.empty() && q.pend.back().pos == j.ring_end_pos - 1;
  }

  // Run one speculative MTP step on worker's single-GPU engine.
  // Returns top-K candidates in out_tok/out_p when full_head == true.
  void run_one_step(Worker& w, int req, int base, int pos, int32_t tok, const std::vector<int>& anc_slots,
                    int out_slot, const float* src_ptr, bool full_head, std::vector<int32_t>& out_tok,
                    std::vector<float>& out_p) {
    auto& E = *w.eng;
    SpecEngine::Impl::WRow r;
    r.req = req;
    r.pos = pos;
    r.parent = -1;
    r.token = tok;
    r.cert = false;
    r.base = base;
    r.slot = out_slot;
    r.oslot = out_slot;
    r.src = src_ptr;
    r.anc.reserve(anc_slots.size() + 1);
    for (int sl : anc_slots) r.anc.push_back(-1 - sl);
    r.anc.push_back(0);
    const auto kind = full_head ? SpecEngine::Impl::MtpStepKind::Full : SpecEngine::Impl::MtpStepKind::NoHead;
    E.fill({r}, {{0, 1, 0, req}}, 1, 4, false, {}, {}, {}, 0.f, false, kind);
    E.launch(kind == SpecEngine::Impl::MtpStepKind::NoHead ? E.g_mtp_nohead : E.g_mtp, 1, nullptr);
    if (full_head) {
      const int K = std::max(1, E.sc.draft_topk);
      out_tok.assign(E.h_topk_tok, E.h_topk_tok + K);
      out_p.assign(E.h_topk_p, E.h_topk_p + K);
    }
  }

  // Dist MUST hold tokens in ascending token-id order (sampler.h:72)!
  Dist dist_from_topk(const int32_t* tk, const float* p, int K) const {
    std::vector<std::pair<int32_t, double>> v;
    v.reserve(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) {
      if (tk[k] >= 0 && p[k] > 0.f) v.push_back({tk[k], static_cast<double>(p[k])});
    }
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    Dist d;
    d.tok.reserve(v.size());
    d.p.reserve(v.size());
    for (const auto& [t, pr] : v) {
      if (!d.tok.empty() && d.tok.back() == t) {
        d.p.back() = std::max(d.p.back(), pr);
      } else {
        d.tok.push_back(t);
        d.p.push_back(pr);
      }
    }
    return d;
  }

  // Top-K candidates sorted by probability DESCENDING (ties: lower token id), for branch ranking.
  std::vector<std::pair<int32_t, double>> topk_desc(const int32_t* tk, const float* p, int K) const {
    std::vector<std::pair<int32_t, double>> v;
    v.reserve(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) {
      if (tk[k] >= 0 && p[k] > 0.f) v.push_back({tk[k], static_cast<double>(p[k])});
    }
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
      return a.second > b.second || (a.second == b.second && a.first < b.first);
    });
    return v;
  }

  // Draft one complete DraftTree starting from (z_root_pos, bonus_tok) given already-computed prefix_slots!
  bool draft_branch(Worker& w, const SideJob& j, const std::vector<int>& prefix_slots,
                    const std::vector<int32_t>& accepted_tokens, int32_t bonus_tok, int slot_cursor,
                    const TreePolicy& bpol, DraftTree& out_tree, bool* out_sfx_used = nullptr) {
    if (cancel_flag.load(std::memory_order_acquire)) return false;
    auto& E = *w.eng;
    const int req = j.req;
    const int base = j.root_pos - 1;
    const int k = static_cast<int>(prefix_slots.size());
    const int z_root_pos = j.root_pos + k;
    if (z_root_pos >= E.E->cfg.max_context - 1) return false;
    if (slot_cursor + 2 >= E.mslots_per_req) return false;

    const int z_root_slot = slot_cursor++;
    std::vector<int32_t> rtok;
    std::vector<float> rp;
    const float* root_src = E.m_multi + static_cast<size_t>(prefix_slots.back()) * static_cast<size_t>(E.D.HCH);
    run_one_step(w, req, base, z_root_pos - 1, bonus_tok, prefix_slots, z_root_slot, root_src, /*full_head=*/true,
                 rtok, rp);
    if (cancel_flag.load(std::memory_order_acquire)) return false;

    PhiloxDecider dummy_dec(0);
    TreeBuilder tb(bonus_tok, z_root_pos, bpol, dummy_dec);
    const int K = std::max(1, E.sc.draft_topk);
    if (!tb.done()) {
      tb.feed({dist_from_topk(rtok.data(), rp.data(), K)});
    }

    // Full SuffixMatch parity with TP+EP-4 (Synergy 1A / 1B / 1B+ / 1C mid-chain / 2 / 3)!
    std::vector<int32_t> ext_hist;
    const bool use_sfx = j.sfx_on && bpol.chain() && bpol.max_nodes > 0;
    const int sfx_take_m = env_suffix_take_m();
    const int sfx_agree_m = env_suffix_agree_m();
    const int sfx_pad_m = env_suffix_pad_m();
    const int sfx_min_burst = env_suffix_min_burst();
    const int ctx_room = std::max(0, E.E->cfg.max_context - 1 - z_root_pos);
    const int cap_b = std::min({j.sfx_cap_base, j.target_max_rows - 1, ctx_room});
    const int cap_hi = std::min({j.sfx_cap_burst, j.target_max_rows - 1, ctx_room});
    if (use_sfx) {
      ext_hist.reserve(j.hist.size() + accepted_tokens.size());
      ext_hist.insert(ext_hist.end(), j.hist.begin(), j.hist.end());
      ext_hist.insert(ext_hist.end(), accepted_tokens.begin(), accepted_tokens.end());
    }

    bool sfx_done = false;
    DraftTree sfx_tree;
    SuffixMatch sfx_prev{};
    if (use_sfx && cap_hi > 1) {
      const DraftTree& bt = tb.tree();
      const bool have_t1 = bt.nodes.size() >= 2;
      const int32_t t1 = have_t1 ? bt.nodes[1].token : -1;
      const SuffixMatch m0 = find_longest_suffix(ext_hist, &bonus_tok, 1, cap_hi, E.D.vocab, j.eos_tok, sfx_agree_m);
      bool took_early = false;
      if (have_t1 && m0.m >= sfx_agree_m && m0.len >= 3 && m0.toks[0] == t1) {
        const int want_total = (m0.m >= sfx_take_m && m0.len >= sfx_min_burst && cap_hi > cap_b) ? cap_hi : cap_b;
        const int add_n = std::min(m0.len - 1, std::max(0, want_total - 1));
        if (add_n >= 2) {
          sfx_tree = bt;
          append_chain_suffix(sfx_tree, m0.toks.data() + 1, add_n);
          sfx_done = true;
          took_early = true;
        }
      } else if (!have_t1 && m0.m >= sfx_take_m && m0.len >= 3) {
        const int want_total = (m0.len >= sfx_min_burst && cap_hi > cap_b) ? cap_hi : cap_b;
        const int add_n = std::min(m0.len, want_total);
        if (add_n >= 3) {
          sfx_tree = bt;
          append_chain_suffix(sfx_tree, m0.toks.data(), add_n);
          sfx_done = true;
          took_early = true;
        }
      }
      if (!took_early && have_t1 && !tb.done()) {
        const int32_t c2[2] = {bonus_tok, t1};
        const SuffixMatch m1 = find_longest_suffix(ext_hist, c2, 2, cap_hi - 1, E.D.vocab, j.eos_tok, sfx_agree_m);
        sfx_prev = m1;
        if (m1.m >= sfx_take_m + 1 && m1.len >= 3) {
          const int want_total = (m1.len + 1 >= sfx_min_burst && cap_hi > cap_b) ? cap_hi : cap_b;
          const int add_n = std::min(m1.len, std::max(0, want_total - 1));
          if (add_n >= 2) {
            sfx_tree = bt;
            append_chain_suffix(sfx_tree, m1.toks.data(), add_n);
            sfx_done = true;
          }
        }
      }
    }

    std::vector<int> z_slot(static_cast<size_t>(j.target_max_rows + 8), -1);
    z_slot[0] = z_root_slot;

    while (!sfx_done && !tb.done()) {
      if (cancel_flag.load(std::memory_order_acquire)) return false;
      const DraftTree& t = tb.tree();
      const auto& want = tb.want();
      if (want.empty()) break;
      if (static_cast<int>(want.size()) > E.Rmtp) break;
      std::vector<SpecEngine::Impl::WRow> rows;
      rows.reserve(want.size());
      for (int32_t v : want) {
        const DraftNode& nv = t.nodes[static_cast<size_t>(v)];
        if (z_root_pos + nv.depth - 1 >= E.E->cfg.max_context) {
          rows.clear();
          break;
        }
        if (slot_cursor >= E.mslots_per_req) {
          rows.clear();
          break;
        }
        if (static_cast<size_t>(v) >= z_slot.size()) z_slot.resize(static_cast<size_t>(v) + 16, -1);
        const int vsl = slot_cursor++;
        z_slot[static_cast<size_t>(v)] = vsl;

        SpecEngine::Impl::WRow r;
        r.req = req;
        r.pos = z_root_pos + nv.depth - 1;
        r.parent = -1;
        r.token = nv.token;
        r.cert = false;
        r.base = base;
        r.slot = vsl;
        r.oslot = vsl;
        r.src = E.m_multi + static_cast<size_t>(z_slot[static_cast<size_t>(nv.parent)]) * static_cast<size_t>(E.D.HCH);

        std::vector<int32_t> zpath;
        for (int p = nv.parent; p > 0; p = t.nodes[static_cast<size_t>(p)].parent) zpath.push_back(p);
        r.anc.reserve(prefix_slots.size() + 1 + zpath.size() + 1);
        for (int sl : prefix_slots) r.anc.push_back(-1 - sl);
        r.anc.push_back(-1 - z_root_slot);
        for (size_t idx = zpath.size(); idx-- > 0;) r.anc.push_back(-1 - z_slot[static_cast<size_t>(zpath[idx])]);
        r.anc.push_back(static_cast<int32_t>(rows.size()));
        rows.push_back(std::move(r));
      }
      if (rows.empty()) break;
      const int R = E.bucket_for(E.mbuckets, static_cast<int>(rows.size()));
      E.fill(rows, {{0, static_cast<int>(rows.size()), 0, req}}, R, 4 * static_cast<int>(rows.size()), false, {}, {},
             {}, 0.f, false, SpecEngine::Impl::MtpStepKind::Full);
      E.launch(E.g_mtp, R, nullptr);
      if (cancel_flag.load(std::memory_order_acquire)) return false;

      std::vector<Dist> qs;
      qs.reserve(rows.size());
      for (size_t ri = 0; ri < rows.size(); ++ri) {
        qs.push_back(dist_from_topk(E.h_topk_tok + ri * static_cast<size_t>(K),
                                    E.h_topk_p + ri * static_cast<size_t>(K), K));
      }
      tb.feed(qs);

      // Synergy 1C: Mid-chain 0-ms Suffix Takeover inside MTP loop (exact parity with TP+EP-4!)
      if (use_sfx && !sfx_done && !tb.done()) {
        const DraftTree& bt = tb.tree();
        const int cur_d = bt.draft_nodes();
        if (cur_d >= 2 && cur_d < cap_hi) {
          const int32_t last_tok = bt.nodes.back().token;
          bool took_mid = false;
          if (sfx_prev.m >= sfx_agree_m && sfx_prev.len >= 2 && sfx_prev.toks[0] == last_tok) {
            const int avail_rem = sfx_prev.len - 1;
            const int want_total =
                (sfx_prev.m >= sfx_take_m && cur_d + avail_rem >= sfx_min_burst && cap_hi > cap_b) ? cap_hi : cap_b;
            const int add_n = std::min(avail_rem, std::max(0, want_total - cur_d));
            if (add_n >= 2) {
              sfx_tree = bt;
              append_chain_suffix(sfx_tree, sfx_prev.toks.data() + 1, add_n);
              sfx_done = true;
              took_mid = true;
            }
          }
          if (!took_mid) {
            std::array<int32_t, 48> cbuf{};
            const int clen = extract_chain_tokens(bt, cbuf);
            const SuffixMatch mc =
                find_longest_suffix(ext_hist, cbuf.data(), clen, cap_hi - cur_d, E.D.vocab, j.eos_tok, sfx_agree_m);
            sfx_prev = mc;
            if (mc.m >= sfx_take_m && mc.len >= 2) {
              const int want_total = (cur_d + mc.len >= sfx_min_burst && cap_hi > cap_b) ? cap_hi : cap_b;
              const int add_n = std::min(mc.len, std::max(0, want_total - cur_d));
              if (add_n >= 2) {
                sfx_tree = bt;
                append_chain_suffix(sfx_tree, mc.toks.data(), add_n);
                sfx_done = true;
              }
            }
          }
        }
      }
    }

    if (out_sfx_used) *out_sfx_used = sfx_done;
    out_tree = sfx_done ? std::move(sfx_tree) : tb.take();

    // Synergy 2 (Free bucket padding) & Synergy 3 (R=8 -> R=16 burst)
    if (use_sfx && !sfx_done && !out_tree.nodes.empty()) {
      const int cur_d = out_tree.draft_nodes();
      const int cur_rows = cur_d + 1;
      int bkt = cur_rows;
      for (int b : j.target_buckets) {
        if (b >= cur_rows) {
          bkt = b;
          break;
        }
      }
      const int free_cap = std::min(bkt - 1, cap_b);
      const int max_want = std::max(free_cap, cap_hi > cap_b ? cap_hi : 0);
      if (cur_d < max_want && (j.eos_tok < 0 || out_tree.nodes.back().token != j.eos_tok)) {
        std::array<int32_t, 48> cbuf{};
        const int clen = extract_chain_tokens(out_tree, cbuf, false);
        const SuffixMatch mp =
            find_longest_suffix(ext_hist, cbuf.data(), clen, max_want - cur_d, E.D.vocab, j.eos_tok, sfx_pad_m);
        int add_n = 0;
        if (mp.m >= sfx_take_m && cap_hi > cap_b && cur_d + mp.len >= sfx_min_burst) {
          add_n = std::min(mp.len, cap_hi - cur_d);
        } else if (cur_d < free_cap && mp.m >= sfx_pad_m && mp.len > 0) {
          add_n = std::min(mp.len, free_cap - cur_d);
        }
        if (add_n > 0) append_chain_suffix(out_tree, mp.toks.data(), add_n);
      }
    }

    if (static_cast<int>(out_tree.nodes.size()) > j.target_max_rows) return false;
    return !out_tree.nodes.empty() && out_tree.root_pos == z_root_pos && out_tree.nodes[0].token == bonus_tok;
  }

  void set_active(Worker& w, uint64_t jid, bool valid, const SideBranchKey& key = {}) {
    {
      std::lock_guard<std::mutex> rlk(res_mu);
      std::lock_guard<std::mutex> lk(w.act_mu);
      w.active_job_id = jid;
      w.has_active_key = valid;
      if (valid) w.active_key = key;
    }
    res_cv.notify_all();
  }

  void publish_result(uint64_t jid, SideBranchResult&& res) {
    {
      std::lock_guard<std::mutex> lk(res_mu);
      if (jid != cur_job_id) return;
      for (const auto& ex : cur_results)
        if (ex.key == res.key) return;
      cur_results.push_back(std::move(res));
    }
    res_cv.notify_all();
  }

  void worker_loop(Worker& w) {
    pin_thread_cpus(w.cpus);
    auto mark_dead = [&]() noexcept {
      {
        std::lock_guard<std::mutex> lk(w.mu);
        w.dead = true;
        w.has_job = false;
        w.busy = false;
      }
      w.cv.notify_all();
    };
    try {
      VX_CK(cudaSetDevice(w.cuda_dev));
    } catch (const std::exception& e) {
      std::fprintf(stderr, "s2 side worker %d (dev %d) cudaSetDevice error: %s\n", w.wid, w.cuda_dev, e.what());
      mark_dead();
      return;
    } catch (...) {
      mark_dead();
      return;
    }
    for (;;) {
      SideJob j;
      {
        std::unique_lock<std::mutex> lk(w.mu);
        w.cv.wait(lk, [&] { return w.stop || w.has_job; });
        if (w.stop) return;
        j = std::move(w.job);
        w.has_job = false;
        w.busy = true;
      }
      const auto t_start = std::chrono::steady_clock::now();
      set_active(w, j.job_id, false);
      try {
        if (sync_worker_true_kv(w, j) && !j.prefill_sync_only && !cancel_flag.load(std::memory_order_acquire)) {
          run_speculative_job(w, j);
        }
      } catch (const std::exception& e) {
        std::fprintf(stderr, "s2 side worker %d (dev %d) error: %s\n", w.wid, w.cuda_dev, e.what());
      } catch (...) {
        std::fprintf(stderr, "s2 side worker %d (dev %d) unknown error\n", w.wid, w.cuda_dev);
      }
      const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
      {
        std::lock_guard<std::mutex> rlk(res_mu);
        std::lock_guard<std::mutex> lk(w.act_mu);
        w.has_active_key = false;
        w.done_job_id = j.job_id;
        if (!j.prefill_sync_only) {
          stat_worker_ms_sum += wms;
          ++stat_worker_jobs;
        }
      }
      res_cv.notify_all();
      {
        std::lock_guard<std::mutex> lk(w.mu);
        w.busy = false;
      }
      w.cv.notify_all();
    }
  }

  void run_speculative_job(Worker& w, const SideJob& j) {
    auto& E = *w.eng;
    const int req = j.req;
    const int base = j.root_pos - 1;
    const int stride = E.pend_stride();
    const float* d_pend_root =
        E.d_pend + static_cast<size_t>(req) * static_cast<size_t>(stride) * static_cast<size_t>(E.D.HCH);
    const DraftTree& yt = j.y_tree;
    const TreePolicy bpol = make_branch_policy(j);

    // 1. Extract primary trunk [0, v1, ..., v_{L-1}] following highest-path_q child at each node.
    std::vector<int32_t> trunk;
    trunk.push_back(0);
    while (!yt.nodes[static_cast<size_t>(trunk.back())].children.empty()) {
      const auto& ch = yt.nodes[static_cast<size_t>(trunk.back())].children;
      int32_t best = ch[0];
      for (int32_t c : ch) {
        if (yt.nodes[static_cast<size_t>(c)].path_q > yt.nodes[static_cast<size_t>(best)].path_q) best = c;
      }
      trunk.push_back(best);
    }
    const int L = static_cast<int>(trunk.size());
    const int K = std::max(1, E.sc.draft_topk);

    // Worker 0: Full-Acceptance Multi-Branch Specialist (full+g1, full+g2, full+g3, full+g4)
    if (w.wid == 0 || workers.size() == 1) {
      std::vector<int> prefix_slots;
      prefix_slots.reserve(static_cast<size_t>(L));
      std::vector<int32_t> leaf_tok;
      std::vector<float> leaf_p;
      std::vector<int32_t> acc_toks;
      acc_toks.reserve(static_cast<size_t>(L));

      for (int idx = 0; idx < L; ++idx) {
        if (cancel_flag.load(std::memory_order_acquire)) return;
        const int32_t nd_id = trunk[static_cast<size_t>(idx)];
        const int32_t tok = yt.nodes[static_cast<size_t>(nd_id)].token;
        acc_toks.push_back(tok);
        const bool dbg0 = (debug_lvl > 0 && idx == 0 && j.job_id <= 12);
        const bool is_leaf = (idx == L - 1);
        const float* src =
            (idx == 0) ? d_pend_root : (E.m_multi + static_cast<size_t>(prefix_slots.back()) * static_cast<size_t>(E.D.HCH));
        std::vector<int32_t> st_tok;
        std::vector<float> st_p;
        run_one_step(w, req, base, base + idx, tok, prefix_slots, idx, src, /*full_head=*/(is_leaf || dbg0), st_tok,
                     st_p);
        if (dbg0 && !st_tok.empty()) {
          const auto td = topk_desc(st_tok.data(), st_p.data(), K);
          const int32_t y1 = (L >= 2) ? yt.nodes[static_cast<size_t>(trunk[1])].token : -1;
          std::printf("  [SIDE_PARITY job=%llu pos=%d root=%d] side_top1=(%d, %.4f) y_v1=%d\n",
                      static_cast<unsigned long long>(j.job_id), j.root_pos, tok, td.empty() ? -1 : td[0].first,
                      td.empty() ? 0.0 : td[0].second, y1);
        }
        if (is_leaf) {
          leaf_tok = std::move(st_tok);
          leaf_p = std::move(st_p);
        }
        prefix_slots.push_back(idx);
      }
      if (cancel_flag.load(std::memory_order_acquire)) return;

      const auto leaf_d = topk_desc(leaf_tok.data(), leaf_p.data(), K);
      std::vector<int32_t> full_path(trunk.begin() + 1, trunk.end());
      const int nb = std::min<int>(max_branches, static_cast<int>(leaf_d.size()));
      for (int bi = 0; bi < nb; ++bi) {
        if (cancel_flag.load(std::memory_order_acquire)) return;
        const double gp = leaf_d[static_cast<size_t>(bi)].second;
        if (bi >= 2 && gp < 0.03) break;
        const int32_t g = leaf_d[static_cast<size_t>(bi)].first;
        const SideBranchKey key{full_path, g};
        set_active(w, j.job_id, true, key);
        const auto tb0 = std::chrono::steady_clock::now();
        DraftTree dt;
        bool sfx_used = false;
        if (draft_branch(w, j, prefix_slots, acc_toks, g, L, bpol, dt, &sfx_used)) {
          if (!sfx_used) {
            if (sfx_only != 0) continue;
            if (min_g1_p > 0.0 && gp < min_g1_p) continue;
            if (max_l > 0 && L > max_l) continue;
          }
          const double bms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
          const int tag = (bi == 0) ? SIDE_TAG_FULL_G1 : (bi == 1 ? SIDE_TAG_FULL_G2 : SIDE_TAG_FULL_G3);
          publish_result(j.job_id, SideBranchResult{key, std::move(dt), tag, bms});
        }
      }
      set_active(w, j.job_id, false);
      if (workers.size() == 1) return;
      return;
    }

    // Worker 1+ (e.g. A1): Partial-Acceptance / Rejection & Secondary Tree-Branch Specialist!
    if (L == 1 && yt.nodes[0].children.empty()) {
      std::vector<int32_t> leaf_tok;
      std::vector<float> leaf_p;
      run_one_step(w, req, base, base, yt.nodes[0].token, {}, 0, d_pend_root, /*full_head=*/true, leaf_tok, leaf_p);
      if (cancel_flag.load(std::memory_order_acquire)) return;
      const auto ld = topk_desc(leaf_tok.data(), leaf_p.data(), K);
      std::vector<int32_t> empty_path;
      std::vector<int32_t> acc_toks{yt.nodes[0].token};
      std::vector<int> pref{0};
      for (size_t bi = 1; bi < ld.size() && static_cast<int>(bi) <= max_branches; ++bi) {
        if (cancel_flag.load(std::memory_order_acquire)) return;
        if (bi >= 2 && ld[bi].second < 0.03) break;
        const int32_t g = ld[bi].first;
        const SideBranchKey key{empty_path, g};
        set_active(w, j.job_id, true, key);
        const auto tb0 = std::chrono::steady_clock::now();
        DraftTree dt;
        if (draft_branch(w, j, pref, acc_toks, g, 1, bpol, dt)) {
          const double bms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
          const int tag = (bi == 1) ? SIDE_TAG_FULL_G2 : SIDE_TAG_FULL_G3;
          publish_result(j.job_id, SideBranchResult{key, std::move(dt), tag, bms});
        }
      }
      set_active(w, j.job_id, false);
      return;
    }

    std::vector<int> trunk_slots;
    trunk_slots.reserve(static_cast<size_t>(L));
    std::vector<int32_t> trunk_toks;
    trunk_toks.reserve(static_cast<size_t>(L));

    struct CandBranch {
      double score = 0.0;
      std::vector<int> pref_slots;
      std::vector<int32_t> path;
      std::vector<int32_t> acc_toks;
      int32_t bonus = -1;
      int tag = SIDE_TAG_PARTIAL;
    };
    std::vector<CandBranch> cands;

    // Identify which positions k in [0 .. L-2] to evaluate with Full head (highest rejection probability!)
    std::vector<uint8_t> eval_full(static_cast<size_t>(std::max(0, L - 1)), 0);
    if (L >= 2) {
      std::vector<std::pair<double, int>> links;
      for (int k = 0; k < L - 1; ++k) {
        const double pq_cur = yt.nodes[static_cast<size_t>(trunk[static_cast<size_t>(k)])].path_q;
        const double pq_nxt = yt.nodes[static_cast<size_t>(trunk[static_cast<size_t>(k + 1)])].path_q;
        const double step_p = (pq_cur > 1e-6) ? std::clamp(pq_nxt / pq_cur, 0.0, 1.0) : 0.5;
        const double rej_prob = pq_cur * (1.0 - step_p);
        links.push_back({rej_prob, k});
      }
      std::sort(links.begin(), links.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
      const int max_eval = std::min<int>(static_cast<int>(links.size()), 5);
      for (int i = 0; i < max_eval; ++i) eval_full[static_cast<size_t>(links[static_cast<size_t>(i)].second)] = 1;
    }

    int slot_next = 0;
    for (int k = 0; k < L - 1; ++k) {
      if (cancel_flag.load(std::memory_order_acquire)) return;
      const int32_t nd_id = trunk[static_cast<size_t>(k)];
      const int32_t tok = yt.nodes[static_cast<size_t>(nd_id)].token;
      trunk_toks.push_back(tok);
      const float* src =
          (k == 0) ? d_pend_root : (E.m_multi + static_cast<size_t>(trunk_slots.back()) * static_cast<size_t>(E.D.HCH));
      std::vector<int32_t> tk;
      std::vector<float> tp;
      const bool do_full = eval_full[static_cast<size_t>(k)] != 0;
      const int sl = slot_next++;
      run_one_step(w, req, base, base + k, tok, trunk_slots, sl, src, do_full, tk, tp);
      trunk_slots.push_back(sl);

      if (do_full) {
        const auto d = topk_desc(tk.data(), tp.data(), K);
        const auto& ch = yt.nodes[static_cast<size_t>(nd_id)].children;
        const double reach_p = yt.nodes[static_cast<size_t>(nd_id)].path_q;
        for (size_t ci = 0; ci < d.size(); ++ci) {
          const int32_t cand_t = d[ci].first;
          bool already_child = false;
          for (int32_t c_id : ch) {
            if (yt.nodes[static_cast<size_t>(c_id)].token == cand_t) {
              already_child = true;
              break;
            }
          }
          if (already_child) continue;
          const double sc = reach_p * d[ci].second;
          if (sc < 0.02) continue;
          CandBranch cb;
          cb.score = sc;
          cb.pref_slots = trunk_slots;
          cb.path.assign(trunk.begin() + 1, trunk.begin() + k + 1);
          cb.acc_toks = trunk_toks;
          cb.bonus = cand_t;
          cb.tag = SIDE_TAG_PARTIAL;
          cands.push_back(std::move(cb));
        }
      }
    }

    // Secondary tree leaves (when VX_SIDE_TREE > 0 produces branching trees!): cover top-2 non-trunk leaves (g1+g2)!
    std::vector<std::pair<double, int32_t>> sec_leaves;
    for (int32_t v = 1; v < static_cast<int32_t>(yt.nodes.size()); ++v) {
      if (!yt.nodes[static_cast<size_t>(v)].children.empty()) continue;
      if (v == trunk.back()) continue;
      if (yt.nodes[static_cast<size_t>(v)].path_q >= 0.06) {
        sec_leaves.push_back({yt.nodes[static_cast<size_t>(v)].path_q, v});
      }
    }
    std::sort(sec_leaves.begin(), sec_leaves.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    const int n_sec = std::min<int>(2, static_cast<int>(sec_leaves.size()));
    for (int si = 0; si < n_sec; ++si) {
      if (cancel_flag.load(std::memory_order_acquire)) break;
      const double sec_pq = sec_leaves[static_cast<size_t>(si)].first;
      const int32_t sec_leaf = sec_leaves[static_cast<size_t>(si)].second;
      std::vector<int32_t> sec_chain;
      for (int32_t cur = sec_leaf; cur >= 0; cur = yt.nodes[static_cast<size_t>(cur)].parent)
        sec_chain.push_back(cur);
      std::reverse(sec_chain.begin(), sec_chain.end());
      int div = 0;
      while (div < static_cast<int>(sec_chain.size()) && div < static_cast<int>(trunk_slots.size()) &&
             sec_chain[static_cast<size_t>(div)] == trunk[static_cast<size_t>(div)]) {
        ++div;
      }
      if (div >= 1) {
        std::vector<int> sec_slots(trunk_slots.begin(), trunk_slots.begin() + div);
        std::vector<int32_t> sec_toks(trunk_toks.begin(), trunk_toks.begin() + div);
        std::vector<int32_t> ltok;
        std::vector<float> lp;
        bool sec_ok = true;
        for (int idx = div; idx < static_cast<int>(sec_chain.size()); ++idx) {
          if (cancel_flag.load(std::memory_order_acquire) || slot_next >= E.mslots_per_req - 4) {
            sec_ok = false;
            break;
          }
          const int32_t nd = sec_chain[static_cast<size_t>(idx)];
          const int32_t tok = yt.nodes[static_cast<size_t>(nd)].token;
          sec_toks.push_back(tok);
          const bool is_leaf = (idx + 1 == static_cast<int>(sec_chain.size()));
          const float* src = E.m_multi + static_cast<size_t>(sec_slots.back()) * static_cast<size_t>(E.D.HCH);
          const int sl = slot_next++;
          run_one_step(w, req, base, base + idx, tok, sec_slots, sl, src, is_leaf, ltok, lp);
          sec_slots.push_back(sl);
        }
        if (sec_ok) {
          const auto ld = topk_desc(ltok.data(), lp.data(), K);
          const int n_g = std::min<int>(2, static_cast<int>(ld.size()));
          for (int gi = 0; gi < n_g; ++gi) {
            if (gi >= 1 && ld[static_cast<size_t>(gi)].second < 0.15) break;
            CandBranch cb;
            cb.score = sec_pq * ld[static_cast<size_t>(gi)].second * 1.15;
            cb.pref_slots = sec_slots;
            cb.path.assign(sec_chain.begin() + 1, sec_chain.end());
            cb.acc_toks = sec_toks;
            cb.bonus = ld[static_cast<size_t>(gi)].first;
            cb.tag = SIDE_TAG_SEC_TREE;
            cands.push_back(std::move(cb));
          }
        }
      }
    }

    // Sort candidate branches by Bayes-optimal hit probability descending, draft Top-max_branches!
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.score > b.score; });
    const int nb = std::min<int>(max_branches, static_cast<int>(cands.size()));
    for (int bi = 0; bi < nb; ++bi) {
      if (cancel_flag.load(std::memory_order_acquire)) return;
      const auto& cb = cands[static_cast<size_t>(bi)];
      const SideBranchKey key{cb.path, cb.bonus};
      set_active(w, j.job_id, true, key);
      const auto tb0 = std::chrono::steady_clock::now();
      DraftTree dt;
      if (draft_branch(w, j, cb.pref_slots, cb.acc_toks, cb.bonus, slot_next, bpol, dt)) {
        const double bms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
        publish_result(j.job_id, SideBranchResult{key, std::move(dt), cb.tag, bms});
      }
    }
    set_active(w, j.job_id, false);
  }

 public:
  void set_slot_lang_guard_code(int req, int32_t code) {
    for (auto& w : workers) {
      if (!w || !w->eng) continue;
      std::lock_guard<std::mutex> lk(w->mu);
      w->eng->set_slot_lang_guard_code_local(req, code);
    }
  }
  void set_slot_lang_guard(int req, bool on) { set_slot_lang_guard_code(req, on ? 1 : 0); }
};
