// =====================================================================================================================
// MODULE MAP & CONTRIBUTOR GUIDE: src/offload/moe_stage_window.cuh
// =====================================================================================================================
// Included in-place by `src/offload/moe_stage_host.cuh` inside `struct MoeStage::Impl` and extending to the end of
// `namespace vx::offload`.
// Responsibilities:
//   - Per-window CPU worker wake/close signaling (`open_cpu_window`, `open_or_arm_cpu_window`, `close_cpu_window`)
//     using atomic release stores and OS-native `futex(FUTEX_WAKE_PRIVATE)` / Windows `WakeByAddressAll`.
//   - Pre-window and post-window host cogs (`before_launch`, `before_launch_body`, `after_sync`, `after_sync_body`,
//     `flush_deferred`) that advance the Moving VRAM Market, issue G2 background refills, and overlap market updates
//     with GPU execution via the async pre-launch helper thread (`PreJob`, `pre_loop`, `pre_begin`, `pre_join`).
//   - Lossy Q2/P1 freeze & audit hooks (`finalize_loss_plan`, `freeze_q2`, `slog_*`), graceful drain (`drain_cpu_after_sync`),
//     status formatting (`status()`), and out-of-line `MoeStage` public wrapper methods.
// =====================================================================================================================
  // ---- host, around one window -----------------------------------------------------------------------------------
  void open_cpu_window() {
    if (!lane || !sh_host) return;
    auto* g = reinterpret_cast<GlobalWords*>(sh_host);
    std::atomic_ref<uint32_t>(g->window_open).store(1u, std::memory_order_release);
#if defined(__linux__)
    if (cfg.cpu.wake)
      syscall(SYS_futex, &g->window_open, FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
#elif defined(_WIN32)
    if (cfg.cpu.wake)
      WakeByAddressAll(&g->window_open);
#endif
  }
  void open_or_arm_cpu_window() {
    if (!lane || !sh_host) return;
    auto* g = reinterpret_cast<GlobalWords*>(sh_host);
    const uint64_t nw = reinterpret_cast<uint64_t>(next_window_open_dev);
    g->pad1[0] = static_cast<uint32_t>(nw);
    g->pad1[1] = static_cast<uint32_t>(nw >> 32);
    std::atomic_ref<uint32_t>(g->pad1[2]).store(s7_cpu_handoff ? 1u : 0u, std::memory_order_release);
    if (s7_cpu_handoff && defer_cpu_open) {
      std::atomic_ref<uint32_t>(g->window_open).store(2u, std::memory_order_release);
#if defined(__linux__)
      if (cfg.cpu.wake)
        syscall(SYS_futex, &g->window_open, FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
#elif defined(_WIN32)
      if (cfg.cpu.wake)
        WakeByAddressAll(&g->window_open);
#endif
      return;
    }
    std::atomic_ref<uint32_t>(g->window_open).store(1u, std::memory_order_release);
#if defined(__linux__)
    if (cfg.cpu.wake)
      syscall(SYS_futex, &g->window_open, FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
#elif defined(_WIN32)
    if (cfg.cpu.wake)
      WakeByAddressAll(&g->window_open);
#endif
  }
  void close_cpu_window() {
    if (!lane || !sh_host) return;
    std::atomic_ref<uint32_t>(reinterpret_cast<GlobalWords*>(sh_host)->window_open).store(0u, std::memory_order_release);
  }
  void before_launch(uint32_t epoch) {
    wait_async_after();
    if (pre.live) {
      if (vx_s7_opt_on()) {
        pre_join(epoch);
        return;
      }
      fail("s3: before_launch while the pre-launched window {} waits for its join", pre.epoch);
    }
    before_launch_body(epoch, true);
  }
  void before_launch_body(uint32_t epoch, bool on_owner = false) {
    if (all_vram_static_fast()) return;
    flush_deferred_body();
    if (sc) sc->set_mode(win_single);  // price mode of this window (its tables were built at the last window end)
    if (p1_lease.active()) fail("s3: P1 previous window {} has not drained", p1_lease.epoch());
    if (on_owner || !vx_s7_opt_on()) {
      if (vx_s7_opt_on()) open_or_arm_cpu_window();
      else if (!defer_cpu_open) open_cpu_window();
      if (lane && cfg.host_pin && !host_pin_done) {
        host_pin_done = true;
        pin_host_thread(false);
      }
    }
    if (source_window) drain_owner->open_sources(epoch);
    if (cfg.tier) {  // S5 first: its RAM changes become visible, host_ptr (g2 sources) follows the tier's table
      if (excl) poll_writeback(false);  // s3:excl: finished write-backs are Ready now; prepare_window publishes them
      if (!ram_core_flags.empty()) {
        // The previous window's core is the measured policy input. A changed Ready set invalidates it;
        // a zero epoch falls back to the original MF scores.
        bool same = ram_core_epoch != 0;
        std::vector<uint8_t> current(ram_core_flags);
        for (int l = 0; l < NL; ++l)
          for (int e = 0; e < E; ++e) {
            const size_t i = static_cast<size_t>(l) * E + e;
            const bool ready = mk->resident(l, e);
            same = same && (ready == ((ram_core_flags[i] & 1u) != 0));
            current[i] = ready ? static_cast<uint8_t>(1u | (ram_core_flags[i] & 2u) | (mk->pinned(l, e) ? 4u : 0u)) : 0;
          }
        cfg.tier->prepare_window(epoch, &current, same ? ram_core_epoch : 0);
      } else cfg.tier->prepare_window(epoch);
      for (size_t i = 0; i < host_ptr.size(); ++i) host_ptr[i] = cfg.tier->dev_ptr(i);
    }
    const double h0 = st_now_s();
    poll_refill();
    poll_ws_bg(epoch);
    const double h1 = st_now_s();
    const int ncls = static_cast<int>(cls_bytes.size());
    std::vector<int> free_c(ncls, 0);
    bool any_free = false;
    for (int c = 0; c < ncls; ++c) {
      free_c[static_cast<size_t>(c)] = mk->free_slots(c, epoch - 1);
      if (free_c[static_cast<size_t>(c)] > 0) any_free = true;
    }
    if (tier_fill_only && !cfg.no_demand_land && !any_free) {
      if (sc) sc->clear_land_credit();
      cfg.no_demand_land = true;
      D.no_demand_land = 1;
    }
    const bool allow_land = !cfg.no_demand_land && (!tier_fill_only || any_free);
    std::vector<int> want(ncls, 0);
    if (allow_land)
      for (int l = 0; l < NL; ++l) want[static_cast<size_t>(cls_of_layer[l])] += sc->expected_landings(l);
    // grade 2: the most valuable experts outside VRAM (in RAM) that beat their class's rent by a margin (hysteresis)
    std::vector<std::pair<double, size_t>> g2c;
    const int g2b = (cfg.uma_zerocopy || (tier_fill_only && !any_free)) ? 0 : std::clamp(sc->g2_budget(), 0, gpu::kMaxG2);
    // fixed placement: the per-path checks, reproducible mode, and a prefill pass that holds the placement (hold())
    const bool fixed = held > 0 || cfg.reproducible || cfg.force == PathForce::Fallback || cfg.force == PathForce::Cpu;
    if ((g2b > 0 || (sc->single() && (!tier_fill_only || any_free))) && !fixed && !refill_in_flight && !ws_bg_in_flight) {  // single mode: also the margin when the budget is 0
      std::vector<double> rent(ncls, 1e300);
      for (int c = 0; c < ncls; ++c)
        if (free_c[static_cast<size_t>(c)] > 0) rent[static_cast<size_t>(c)] = 0.0;
      for (int l = 0; l < NL; ++l) {
        const size_t c = static_cast<size_t>(cls_of_layer[l]);
        if (free_c[c] > 0) continue;
        const double inv_b = 1.0 / static_cast<double>(L[l].blob);
        double min_v = 1e300;
        for (int e = 0; e < E; ++e)
          if (mk->resident(l, e) && !mk->pinned(l, e))
            min_v = std::min(min_v, mk->value(l, e));
        if (min_v < 1e299) rent[c] = std::min(rent[c], min_v * inv_b);
      }
      for (int l = 0; l < NL; ++l) {
        const size_t c = static_cast<size_t>(cls_of_layer[l]);
        if (tier_fill_only && free_c[c] <= 0) continue;
        if (rent[c] >= 1e299) continue;
        const double b = static_cast<double>(L[l].blob);
        const double inv_b = 1.0 / b;
        const double val_thr = std::max(0.0, cfg.sched.g2_hyst * rent[c] * b);
        const size_t base_i = static_cast<size_t>(l) * E;
        for (int e = 0; e < E; ++e) {
          const double v = mk->value(l, e);
          if (v <= val_thr) continue;
          const size_t i = base_i + e;
          if (mk->ptr(l, e) || !host_ptr[i]) continue;
          g2c.push_back({v * inv_b, i});
        }
      }
      const size_t k = std::min(g2c.size(), static_cast<size_t>(g2b));
      const size_t k1 = std::min(g2c.size(), k + 1);  // one past the budget, the refill the link price is about
      // used in the last g2_recent windows ranks first (last_use = epoch + 1 of that window; this window is epoch)
      const auto recent = [&](size_t i) { return cfg.g2_recent > 0 && last_use[i] && static_cast<int64_t>(epoch) - last_use[i] < cfg.g2_recent; };
      std::partial_sort(g2c.begin(), g2c.begin() + static_cast<std::ptrdiff_t>(k1), g2c.end(), [&](const auto& a, const auto& b) {
        const bool ra = recent(a.second), rb = recent(b.second);
        return ra != rb ? ra : a.first > b.first;
      });
      sc->set_refill_margin(g2c.size() > k ? g2c[k].first - cfg.sched.g2_hyst * rent[static_cast<size_t>(cls_of_layer[g2c[k].second / E])] : 0.0);
      g2c.resize(k);
      if (tier_fill_only) {
        std::vector<int> rem = free_c;
        size_t out_n = 0;
        for (const auto& g : g2c) {
          const size_t c = static_cast<size_t>(cls_of_layer[g.second / E]);
          if (rem[c] > 0) {
            --rem[c];
            g2c[out_n++] = g;
          }
        }
        g2c.resize(out_n);
      }
      for (const auto& g : g2c) want[static_cast<size_t>(cls_of_layer[g.second / E])] += 1;
    }
    for (int c = 0; c < ncls; ++c)
      want[c] = std::min(gpu::kMaxVic, allow_land ? (want[c] + cfg.victims_extra) : want[c]);
    if (tier_fill_only)
      for (int c = 0; c < ncls; ++c) want[c] = std::min(want[c], free_c[static_cast<size_t>(c)]);
    if (fixed) std::fill(want.begin(), want.end(), 0);  // fixed placement for the per-path checks and reproducible mode
    last_fixed = fixed;
    if (excl) want_req = want;  // the zone follows what the market asks for, not what the filter below let through
    if (!ram_core_flags.empty()) ram_core_want_req = want;
    // s3:excl: a victim leaves the device table now and may be used in this window as a miss, so it needs its RAM copy
    // (or is worth less than the RAM rent: then it drops to the SSD); one with a write-back in flight never is one
    static const bool vg_env = [] {
      const char* s_vg = std::getenv("VX_S4B_VICTIM_GUARD");
      return s_vg && std::atoi(s_vg) > 0;
    }();
    const bool use_vg = vg_env && !excl && !fixed && !ram_core_flags.empty();
    if (excl && !fixed)
      for (size_t i = 0; i < victim_ok.size(); ++i)
        victim_ok[i] = !wb_pend[i] && (cfg.tier->in_ram(i) || !wb_worth[i]) ? 1 : 0;
    else if (use_vg)
      for (size_t i = 0; i < victim_ok.size(); ++i)
        victim_ok[i] = (cfg.tier->in_ram(i) || (ram_core_flags[i] & 3u) != 3u) ? 1 : 0;
    std::vector<TablePatch> raw;
    const double h2 = st_now_s();
    const auto vic = mk->begin_window(epoch, epoch - 1, want, &raw, (excl || use_vg) && !fixed ? &victim_ok : nullptr);
    const double h3 = st_now_s();
    if (slog) slog_begin(epoch);
    if (cfg.p1_rank >= 0) {
      p1_lease.acquire_ready(*mk, epoch, NL, E);
      const auto& ready = p1_lease.pointers();
      std::memcpy(p1_ready_host, ready.data(), ready.size() * sizeof(uint64_t));
    }
    // S5: the window's SSD-only set after the victims left the VRAM set (a victim without a RAM copy is SSD-only now)
    if (cfg.tier) cfg.tier->start_window([&](size_t i) { return mk->resident(static_cast<int>(i / E), static_cast<int>(i % E)); });
    // one patch per table entry, the last one wins: an item promoted at the last window end and chosen as a victim now
    // has both an add and a remove; the window-begin kernel applies patches in parallel, without an order
    std::vector<TablePatch> patches;
    if (!raw.empty()) {
      patches.reserve(raw.size());
      const size_t n_items = static_cast<size_t>(NL) * E;
      thread_local std::vector<uint32_t> seen_mark;
      thread_local std::vector<size_t> last_idx;
      thread_local uint32_t seen_gen = 0;
      if (seen_mark.size() < n_items) {
        seen_mark.assign(n_items, 0);
        last_idx.assign(n_items, 0);
      }
      if (++seen_gen == 0) {
        std::fill(seen_mark.begin(), seen_mark.end(), 0);
        seen_gen = 1;
      }
      for (size_t i = 0; i < raw.size(); ++i) {
        const uint32_t idx = raw[i].index;
        if (idx < n_items) {
          seen_mark[idx] = seen_gen;
          last_idx[idx] = i;
        }
      }
      for (size_t i = 0; i < raw.size(); ++i) {
        const uint32_t idx = raw[i].index;
        if (idx >= n_items || (seen_mark[idx] == seen_gen && last_idx[idx] == i)) patches.push_back(raw[i]);
      }
    }
    ctl->epoch = epoch;
    ctl->n_cls = ncls;
    int32_t eff_tail_rank = -2;
    int32_t shadow_upg = 0;
    // Lag-0 Shadow Quality Compensation & 8 Safety Guardrails:
    //   1) Surplus-RAM Invariant / Zero SSD Intrusion: !cfg.tier (SSD_only == 0)
    //   2) AVS Fast-Path Guard: !all_vram_static_fast()
    //   3) Strict Priority (Miss > G2 > Prefetch > Shadow): !refill_in_flight && g2c.empty()
    //   4) 45 us Overlap Margin Gate: (ov_us - chunk_us) >= cfg.shadow_margin_us
    //   5) 0-wait Drop at sg.join: last_win_wait_us < 5.0
    //   6) Reproducible/Exact Mode Guard: !cfg.reproducible && !fixed
    //   7) NUMA / Sub-Socket Bandwidth Cap: util_cpu < cfg.shadow_util_cap && util_link < cfg.shadow_util_cap
    if (cfg.shadow_tail && !cfg.tier && !all_vram_static_fast() &&
        !refill_in_flight && !ws_bg_in_flight && g2c.empty() && !cfg.reproducible && !fixed && sc && NL > 0) {
      const Scheduler::DiagGlobal g = sc->diag_global();
      const Scheduler::DiagLayer d0 = sc->diag_layer(0);
      const double margin_us = d0.ov_us - d0.chunk_us;
      if (margin_us < cfg.shadow_margin_us || last_win_wait_us >= 5.0) {
        ++acc.shadow_gated_45us;
      } else if (g.util_cpu >= cfg.shadow_util_cap || g.util_link >= cfg.shadow_util_cap) {
        ++acc.shadow_gated_util;
      } else if (cfg.tail_mode == 2 && cfg.tail_rank >= 0) {
        eff_tail_rank = margin_us >= 2.0 * cfg.shadow_margin_us ? -1 : std::min(NU, cfg.tail_rank + 1);
        ++acc.shadow_tail_windows;
      }
    }
    const int32_t eff_force = static_cast<int32_t>(cfg.force);
    ctl->flags = gpu::RunFlags{eff_force, static_cast<float>(cfg.force_take_prob), cfg.count_sums ? 1 : 0,
                               static_cast<uint32_t>(cfg.cpu.seed * 2654435761u), cfg.in_place ? 1 : 0,
                               eff_tail_rank, shadow_upg};
    ctl->params = sc->params();
    std::fill(want_given.begin(), want_given.end(), 0);
    for (const Victim& v : vic) {
      const int c = v.cls;
      if (want_given[static_cast<size_t>(c)] >= gpu::kMaxVic) continue;
      const int i = want_given[static_cast<size_t>(c)]++;
      ctl->vic_ptr[c][i] = v.ptr;
      ctl->vic_slot[c][i] = v.slot;
    }
    for (int c = 0; c < ncls; ++c) ctl->n_vic[c] = want_given[static_cast<size_t>(c)];
    if (static_cast<int>(patches.size()) <= gpu::kMaxPatch) {
      std::memcpy(static_cast<void*>(ctl->patch), patches.data(), patches.size() * sizeof(TablePatch));
      ctl->n_patch = static_cast<int32_t>(patches.size());
    } else {  // too many changes for the patch list: upload the whole table (no main window runs between windows;
      upload_full_table();  // pre_launch: a legacy-stream copy beside the drafter passes, which never read the table)
      ctl->n_patch = 0;
    }
    ctl->n_g2 = static_cast<int32_t>(g2c.size());
    for (size_t i = 0; i < g2c.size(); ++i) {
      const size_t it = g2c[i].second;
      const int l = static_cast<int>(it / E);
      ctl->g2[i] = gpu::PullJob{host_ptr[it], 0, static_cast<uint32_t>(L[l].blob), -1, l, static_cast<int32_t>(it % E)};
      ctl->g2_cls[i] = cls_of_layer[l];
    }
    ctl->armed = 1;  // Only a window opened by before_launch consumes this control block's patches, victims, and g2 jobs
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const double h4 = st_now_s();
    acc.host_before_us += (h4 - h0) * 1e6;
    acc.hb_us[0] += (h1 - h0) * 1e6, acc.hb_us[1] += (h2 - h1) * 1e6, acc.hb_us[2] += (h3 - h2) * 1e6, acc.hb_us[3] += (h4 - h3) * 1e6;
  }

  // defer_after: the window whose after_sync rest still waits for flush_deferred() (at most one)
  struct PendAfter {
    bool live = false;
    uint32_t epoch = 0;
    double window_us = 0;
  } pend_after;
  double last_win_wait_us = 0.0;
  bool defer_after() const { return cfg.defer_after && !cfg.tier; }

  void abort_window(cudaStream_t main_st, bool victims_untouched) noexcept {
    if (all_vram_static_fast()) return;
    try { wait_async_after(); } catch (...) {}
    if (pre.live) {
      try { pre_wait(); } catch (...) { pre.live = false; }
      pre_cancelled = false;
      std::lock_guard<std::mutex> lk(pre.mu);
      pre.err = nullptr;
    }
    if (lane && sh_host)
      std::atomic_ref<uint32_t>(reinterpret_cast<GlobalWords*>(sh_host)->window_open).store(0, std::memory_order_release);
    const bool had_patches = ctl && ctl->n_patch > 0;
    if (ctl) {
      ctl->armed = 0;
      ctl->n_patch = 0;
      ctl->n_g2 = 0;
      std::fill(std::begin(ctl->n_vic), std::end(ctl->n_vic), 0);
      std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    const bool need_dev = !victims_untouched || (had_patches && D.vram_ptr != nullptr);
    int prev_dev = -1;
    const bool have_prev = need_dev && (cudaGetDevice(&prev_dev) == cudaSuccess);
    struct RestoreDev {
      int prev;
      int cur;
      bool active;
      ~RestoreDev() {
        if (active && prev != cur) (void)cudaSetDevice(prev);
      }
    } restore_dev{prev_dev, device, have_prev};
    if (need_dev && have_prev && prev_dev != device) (void)cudaSetDevice(device);
    if (!victims_untouched) {
      bool sync_ok = true;
      for (cudaStream_t s : {main_st, side, pull_st, pred_st, def_st, ws_bg_stream}) {
        if (s && cudaStreamSynchronize(s) != cudaSuccess) sync_ok = false;
      }
      if (!sync_ok) return;
    }
    try { release_p1_after_sync(); } catch (...) {}
    if (mk) {
      try {
        mk->abort_window(victims_untouched);
        if ((!victims_untouched || had_patches) && D.vram_ptr) {
          (void)mk->take_pending_patches();
          upload_full_table();
        }
      } catch (...) {}
    }
    if (!victims_untouched && cfg.pf_slots && !D.pf_no_promo && D.pfr_slot && mk) {
      try {
        std::vector<int32_t> pfr(static_cast<size_t>(gpu::kMaxCls) * 2 * kMaxPf, 0);
        if (cudaMemcpy(pfr.data(), D.pfr_slot, pfr.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess) {
          for (int c = 0; c < static_cast<int>(cls_bytes.size()) && c < gpu::kMaxCls; ++c) {
            std::vector<int> s;
            for (int q = 0; q < 2 * kMaxPf; ++q) {
              const size_t ri = static_cast<size_t>(c) * 2 * kMaxPf + static_cast<size_t>(q);
              if (pf_ring_valid[ri]) s.push_back(pfr[ri]);
            }
            mk->set_pf_slots(c, s);
          }
        }
      } catch (...) {}
    }
    if (drain_owner) drain_owner->abort_unlaunched_sources();
    if (cfg.tier) {
      cfg.tier->abort_window();
      tier_last_demand_errors = cfg.tier->stats().demand_errors;
      if (cfg.tier->gate_host()) cfg.tier->gate_host()->w.err = 0;
    }
  }

  // right after the window: what the next GPU work and the fatal checks need (drains, P1, disarm, market end, refill)
  void after_sync(uint32_t epoch, double window_us) {
    wait_async_after();
    if (pre.live) fail("s3: after_sync while the pre-launched window {} waits for its join", pre.epoch);
    after_sync_body(epoch, window_us);
  }
  void after_sync_body(uint32_t epoch, double window_us) {  // also the pre_launch 3 helper's first step
    if (all_vram_static_fast()) {
      ++acc.windows;
      acc.window_us += window_us;
      return;
    }
    flush_deferred_body();
    const double h0 = st_now_s();
    if (lane) std::atomic_ref<uint32_t>(reinterpret_cast<GlobalWords*>(sh_host)->window_open).store(0, std::memory_order_release);
    if (drain_owner) {
      for (int l = 0; l < NL; ++l) {
        exec::LayerDrainToken token;
        if (!drain_owner->capture(epoch, cfg.drain_identity.global_layer + l, token))
          fail("s3: missing layer-drain publication for epoch {} local layer {} (CPU0 must be explicit)", epoch, l);
      }
      drain_cpu_after_sync(cfg.drain_timeout_ms);
    }
    release_p1_after_sync();
    std::atomic_thread_fence(std::memory_order_seq_cst);
    ctl->armed = 0;  // Disarm so any subsequent window launched without before_launch executes safely (demand misses only)
    const double h1 = st_now_s();
    const bool gate_err = cfg.tier && cfg.tier->gate_host() && cfg.tier->gate_host()->w.err != 0;
    const uint64_t cur_demand_err = cfg.tier ? cfg.tier->stats().demand_errors : 0;
    const uint64_t prev_demand_err = tier_last_demand_errors;
    const bool win_demand_err = cfg.tier && (cur_demand_err > prev_demand_err);
    uint64_t invalid = 0;
    for (int l = 0; l < NL; ++l) invalid += rep->st[l].policy_invalid;
    const bool cpu_fault = lane && lane->has_fault();
    bool any_land_failed = false;
    for (int l = 0; l < NL; ++l) {
      const int ln = std::clamp(rep->land_n[l], 0, gpu::kMaxLand);
      for (int i = 0; i < ln; ++i) {
        if (rep->land[l][i].flag == gpu::kLandFailed) any_land_failed = true;
      }
    }
    const bool win_failed = gate_err || win_demand_err || any_land_failed || invalid > 0 || cpu_fault;
    std::vector<Landing> landed;
    for (int l = 0; l < NL; ++l) {
      const int ln = std::clamp(rep->land_n[l], 0, gpu::kMaxLand);
      for (int i = 0; i < ln; ++i) {
        const gpu::LandEntry& e = rep->land[l][i];
        const bool ok_land = !win_failed && e.flag == epoch && e.flag != gpu::kLandFailed;
        landed.push_back({l, e.expert, e.cls, e.slot, ok_land, e.flag == gpu::kLandSkipped});
      }
    }
    if (cfg.pf_slots && !D.pf_no_promo)  // used prefetches whose ring slot was exchanged with a victim: the slot joins the cache (before g2)
      for (int l = 0; l < NL; ++l)
        for (int i = 0; i < rep->pfl_n[l] && i < kMaxPf; ++i) {
          const gpu::LandEntry& e = rep->pfl[l][i];
          if (e.kind != gpu::kPfPromoted) continue;
          if (!win_failed && e.flag != epoch)
            fail("s3: promoted prefetch of layer {} expert {} has flag {:#x}, not epoch {}", l, e.expert, e.flag, epoch);
          landed.push_back({l, e.expert, e.cls, e.slot, !win_failed && e.flag == epoch, false});
        }
    for (int i = 0; i < rep->g2_n && i < gpu::kMaxG2; ++i) {
      const gpu::LandEntry& e = rep->g2land[i];
      if (!win_failed && e.kind != (cfg.g2_async ? 4 : 3)) fail("s3: g2 report kind disagrees with its copy owner");
      landed.push_back({e.layer, e.expert, e.cls, e.slot, !win_failed && e.flag == epoch, false, !win_failed && cfg.g2_async});
    }
    std::vector<int> popped(cls_bytes.size(), 0);
    for (size_t c = 0; c < cls_bytes.size(); ++c) popped[c] = std::max(0, want_given[c] - rep->vic_top[c]);
    // While the previous batch is live, before_launch issued no new g2 jobs. Its ticket vector stays immutable.
    // On window error (win_failed), every landing has d.ok == false so MovingMarket evicts overwritten victim slots to
    // Absent without promoting any zero-filled slot, restores untouched victims to Ready, and closes window_open_ cleanly.
    std::vector<RefillTicket> next_refills;
    mk->end_window(epoch, landed, popped, (!win_failed && cfg.g2_async) ? &next_refills : nullptr);
    if (cfg.pf_slots && !D.pf_no_promo)  // the ring the GPU left: exchanged victims are pf slots now, promoted slots are cache slots
      for (int c = 0; c < static_cast<int>(cls_bytes.size()) && c < gpu::kMaxCls; ++c) {
        std::vector<int> s;
        for (int q = 0; q < 2 * kMaxPf; ++q) {
          const size_t ri = static_cast<size_t>(c) * 2 * kMaxPf + static_cast<size_t>(q);
          if (pf_ring_valid[ri]) s.push_back(rep->pfr_slot[ri]);
        }
        mk->set_pf_slots(c, s);
      }
    if (!next_refills.empty()) {
      if (refill_in_flight) fail("s3: g2 reserved a second batch before the previous event");
      refill_tickets = std::move(next_refills);
      launch_refill();
    }
    if (cfg.tier) {  // tier accounting: uses, values, transients, background bids; a gate without a slot fails this window cleanly
      struct TierSyncGuard {
        Impl* self;
        ~TierSyncGuard() {
          self->tier_last_demand_errors = self->cfg.tier->stats().demand_errors;
          if (self->cfg.tier->gate_host()) self->cfg.tier->gate_host()->w.err = 0;
        }
      } tier_sync{this};
      const auto in_vram = [&](size_t i) { return mk->resident(static_cast<int>(i / E), static_cast<int>(i % E)); };
      if (!ram_core_flags.empty()) ram_core_after(epoch, popped);
      if (excl) {
        poll_writeback(false);  // copies that landed during the window: not candidates again, published next boundary
        std::vector<size_t> wb_cand;
        excl_zone(popped, wb_cand);
        cfg.tier->after_window(epoch, &rep->used_bits[0][0], conv_rows, in_vram,
                               [&](size_t i) { return zone_keep[i] ? 1.0 : 0.0; });
        if (!win_failed) excl_writeback(wb_cand);
      } else {
        const MarketStats ms = mk->stats();
        const double slots = std::max(1.0, static_cast<double>(mk->capacity()) / static_cast<double>(std::max<int64_t>(1, L[0].blob)));
        const double leave = std::clamp(static_cast<double>(ms.victims_used - tier_victims_last) / slots * 23.0, 0.0, 1.0);
        tier_victims_last = ms.victims_used;
        cfg.tier->after_window(epoch, &rep->used_bits[0][0], conv_rows, in_vram, leave);
      }
    }
    if (cpu_fault) lane->rethrow_if_faulted();
    if (gate_err || win_demand_err || any_land_failed) {
      vx::fail_resource(-1,
          "s5: SSD gate / transient RAM demand read failed in window {} (gate_err={}, demand_err={}, land_failed={}); output rejected without corrupting VRAM market",
          epoch, gate_err ? 1 : 0, win_demand_err ? (cur_demand_err - prev_demand_err) : 0, any_land_failed ? 1 : 0);
    }
    if (invalid) fail("s3: {} invalid active cells or fixed-mask view errors; output rejected", invalid);
    const double h2 = st_now_s();
    acc.host_after_us += (h2 - h0) * 1e6;
    acc.ha_us[0] += (h1 - h0) * 1e6, acc.ha_us[1] += (h2 - h1) * 1e6;
    pend_after = {true, epoch, window_us};
    if (!defer_after()) flush_deferred_body();
  }

  void save_ewma_popularity_atomic() const {
    if (cfg.auto_pop_cache_path.empty() || cfg.reproducible || p_use.size() != static_cast<size_t>(NL) * static_cast<size_t>(E))
      return;
    std::error_code ec;
    const std::filesystem::path cp(cfg.auto_pop_cache_path);
    if (cp.has_parent_path()) std::filesystem::create_directories(cp.parent_path(), ec);
    const auto now_sec = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count());
#if defined(_WIN32)
    const unsigned long pid = static_cast<unsigned long>(GetCurrentProcessId());
#else
    const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
    const std::filesystem::path tmp =
        cp.parent_path() / (cp.filename().string() + ".tmp." + std::to_string(pid) + "." + std::to_string(platform::now_ns()));
    {
      std::ofstream out(tmp, std::ios::out | std::ios::trunc);
      if (!out) return;
      out << "# voltaxceed-ewma-pop v1 " << now_sec << " NL=" << NL << " E=" << E << " windows=" << dec_acc.windows << "\n";
      for (int l = 0; l < NL; ++l) {
        for (int e = 0; e < E; ++e) {
          const double w = std::clamp(p_use[static_cast<size_t>(l) * static_cast<size_t>(E) + static_cast<size_t>(e)], 0.0, 1.0) * 1000.0;
          out << l << " " << e << " " << std::format("{:.6f}", w) << "\n";
        }
      }
      out.flush();
      if (!out.good()) {
        out.close();
        std::filesystem::remove(tmp, ec);
        return;
      }
    }
    std::filesystem::rename(tmp, cp, ec);
    if (ec) {
      ec.clear();
      std::filesystem::remove(cp, ec);
      ec.clear();
      std::filesystem::rename(tmp, cp, ec);
      if (ec) std::filesystem::remove(tmp, ec);
    }
  }

  void quiesce_for_unload() noexcept {
    try { (void)pre_quiesce_capture(); } catch (...) {}
    if (pre.live) {
      try { pre_cancel_window(); } catch (...) {}
      pre.live = false;
      pre_cancelled = false;
      close_cpu_window();
      try { release_p1_after_sync(); } catch (...) {}
      if (drain_owner) {
        try { drain_owner->abort_unlaunched_sources(); } catch (...) {}
      }
    }
    try { flush_deferred_body(); } catch (...) {}
  }
  void flush_deferred() {
    if (std::uncaught_exceptions() > 0) {
      quiesce_for_unload();
      return;
    }
    wait_async_after();
    if (pre.live) fail("s3: flush_deferred while the pre-launched window {} waits for its join", pre.epoch);
    flush_deferred_body();
  }
  void flush_deferred_body() {
    if (!pend_after.live) return;
    pend_after.live = false;
    after_sync_rest(pend_after.epoch, pend_after.window_us);
  }

  // ---- pre_launch: prepare the next window's before_launch asynchronously on a helper thread -----------------------
  // One job at a time. The owner thread (the caller of every other stage call) makes no stage call between pre_begin and
  // pre_join, so the helper is the stage's only host user in between; the job's writes are published by `done` (release)
  // and read after pre_join's acquire. The device view: the helper writes only host state and ctl (mapped), which the next
  // main graph reads once launched after the join; the drafter graphs in between read neither.
  struct PreJob {
    std::thread thr;
    std::mutex mu;
    std::condition_variable cv;
    bool q_after = false;
    bool q_before = false;
    bool stop = false;
    bool live = false;        // owner's view: between pre_begin and pre_join
    bool async_after = false; // owner's view: async after_sync_body + flush_deferred_body in flight
    uint32_t epoch = 0;
    uint32_t after_epoch = 0;
    double after_us = 0;
    std::atomic<bool> need{false}, done{false}, after_done{true}, ready{false};
    std::exception_ptr err;
  } pre;
  static bool prewarm_on() {
    static const bool on = [] {
      const char* s = std::getenv("VX_PREWARM");
      return s && *s && std::atoi(s) > 0;
    }();
    return on;
  }
  bool pre_launch_on() const { return !all_vram_static_fast() && cfg.pre_launch > 0 && defer_after(); }

  void pre_loop() {
    if (lane && cfg.host_pin) pin_host_thread(true);
    (void)cudaSetDevice(device);
    pre.ready.store(true, std::memory_order_release);
    for (;;) {
      uint32_t ep = 0, aep = 0;
      bool do_after = false, do_before = false;
      double aus = 0;
      {
        std::unique_lock<std::mutex> lk(pre.mu);
        pre.cv.wait(lk, [&] { return pre.q_after || pre.q_before || pre.stop; });
        if (pre.stop) return;
        if (pre.q_after) {
          pre.q_after = false;
          do_after = true;
          aep = pre.after_epoch;
          aus = pre.after_us;
        } else if (pre.q_before) {
          pre.q_before = false;
          do_before = true;
          ep = pre.epoch;
        }
      }
      try {
        VX_CK(cudaSetDevice(device));
        const double t0 = st_now_s();
        if (do_after) {
          after_sync_body(aep, aus);
          flush_deferred_body();
          acc.pre_work_us += (st_now_s() - t0) * 1e6;
        }
        if (do_before) {
          flush_deferred_body();
          const double t1 = st_now_s();
          // the refill in flight: wait for its event, as the serial boundary poll ~3 ms later would see it complete,
          // unless the join comes first (then the poll sees it in flight, as a late refill does in the serial order);
          // pre_launch 3 does not wait (as 2: the refill its own after_sync just issued is polled when it is)
          if (cfg.pre_launch == 1 && refill_in_flight && held == 0) {
            std::unique_lock<std::mutex> lk(pre.mu);
            while (!pre.need.load(std::memory_order_acquire) && cudaEventQuery(ev_refill) == cudaErrorNotReady)
              pre.cv.wait_for(lk, std::chrono::microseconds(20));
          }
          const double t2 = st_now_s();
          before_launch_body(ep, false);
          acc.pre_work_us += (st_now_s() - t2 + t1 - t0) * 1e6;
          acc.pre_refill_us += (t2 - t1) * 1e6;
        }
      } catch (...) {
        bool cancel_queued_before = false;
        {
          std::lock_guard<std::mutex> lk(pre.mu);
          if (!pre.err) pre.err = std::current_exception();
          if (do_after && pre.q_before) {
            pre.q_before = false;
            cancel_queued_before = true;
          }
        }
        if (cancel_queued_before) pre.done.store(true, std::memory_order_release);
      }
      if (do_after) pre.after_done.store(true, std::memory_order_release);
      if (do_before) pre.done.store(true, std::memory_order_release);
    }
  }
  void async_after_begin(uint32_t done_epoch, double window_us) {
    wait_async_after();
    if (pre.live) fail("s3: async_after_begin while window {} waits for its join", pre.epoch);
    if (all_vram_static_fast()) {
      ++acc.windows;
      acc.window_us += window_us;
      return;
    }
    if (!pre.thr.joinable()) pre.thr = std::thread([this] { pre_loop(); });
    pre.after_done.store(false, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lk(pre.mu);
      pre.err = nullptr;
      pre.after_epoch = done_epoch;
      pre.after_us = window_us;
      pre.q_after = true;
    }
    pre.cv.notify_all();
    pre.async_after = true;
  }
  std::exception_ptr wait_async_after_nothrow() const noexcept {
    auto* self = const_cast<Impl*>(this);
    if (!self->pre.async_after) return nullptr;
    while (!self->pre.after_done.load(std::memory_order_acquire)) std::this_thread::yield();
    self->pre.async_after = false;
    std::exception_ptr err;
    {
      std::lock_guard<std::mutex> lk(self->pre.mu);
      err = self->pre.err;
      self->pre.err = nullptr;
    }
    return err;
  }
  void wait_async_after() const {
    if (std::exception_ptr err = wait_async_after_nothrow()) std::rethrow_exception(err);
  }
  void pre_begin(uint32_t epoch) { pre_begin_impl(epoch, false, 0, 0); }
  bool pre_after_on() const { return cfg.pre_launch == 3 && pre_launch_on(); }
  void pre_begin_after(uint32_t epoch, uint32_t done_epoch, double window_us) {
    if (!pre_after_on()) fail("s3: pre_begin_after without pre_launch 3");
    pre_begin_impl(epoch, true, done_epoch, window_us);
  }
  void pre_begin_impl(uint32_t epoch, bool has_after, uint32_t done_epoch, double window_us) {
    if (!pre_launch_on()) fail("s3: pre_begin without pre_launch (needs defer_after, no S5 tier)");
    if (pre.live) fail("s3: pre_begin while window {} waits for its join", pre.epoch);
    if (cfg.pre_launch == 2) {  // the same job here, at once (the refill poll sees whatever has landed by now)
      wait_async_after();
      const double t0 = st_now_s();
      pre.epoch = epoch;
      pre.err = nullptr;
      flush_deferred_body();
      before_launch_body(epoch, false);
      acc.pre_work_us += (st_now_s() - t0) * 1e6;
      pre.done.store(true, std::memory_order_relaxed);
      pre.live = true;
      return;
    }
    wait_async_after();
    if (!pre.thr.joinable()) pre.thr = std::thread([this] { pre_loop(); });
    pre.need.store(false, std::memory_order_relaxed);
    pre.done.store(false, std::memory_order_relaxed);
    if (has_after) pre.after_done.store(false, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lk(pre.mu);
      pre.err = nullptr;
      if (has_after) {
        pre.after_epoch = done_epoch;
        pre.after_us = window_us;
        pre.q_after = true;
        pre.async_after = true;
      }
      pre.epoch = epoch;
      pre.q_before = true;
    }
    pre.cv.notify_all();
    pre.live = true;
  }
  std::exception_ptr pre_wait_nothrow() noexcept {  // owner: end the helper's refill wait and wait for both after & before
    {
      std::lock_guard<std::mutex> lk(pre.mu);
      pre.need.store(true, std::memory_order_release);
    }
    pre.cv.notify_all();
    std::exception_ptr first_err = wait_async_after_nothrow();
    while (!pre.done.load(std::memory_order_acquire)) std::this_thread::yield();
    pre.live = false;
    std::exception_ptr second_err;
    {
      std::lock_guard<std::mutex> lk(pre.mu);
      second_err = pre.err;
      pre.err = nullptr;
    }
    return first_err ? first_err : second_err;
  }
  void pre_wait() {
    if (std::exception_ptr err = pre_wait_nothrow()) std::rethrow_exception(err);
  }
  void pre_join(uint32_t epoch) {
    if (!pre.live) fail("s3: pre_join without pre_begin");
    const double t0 = st_now_s();
    const bool late = !pre.after_done.load(std::memory_order_acquire) || !pre.done.load(std::memory_order_acquire);
    std::exception_ptr err = pre_wait_nothrow();
    acc.pre_join_us += (st_now_s() - t0) * 1e6;
    ++acc.pre_jobs;
    acc.pre_late += late ? 1 : 0;
    if (err) std::rethrow_exception(err);
    if (pre.epoch != epoch) fail("s3: the pre-launched window {} joined as window {}", pre.epoch, epoch);
    if (vx_s7_opt_on()) {
      open_or_arm_cpu_window();
      if (lane && cfg.host_pin && !host_pin_done) {
        host_pin_done = true;
        pin_host_thread(false);
      }
    }
  }
  void pre_stop() noexcept {
    if (!pre.thr.joinable()) return;
    if (pre.live) {
      if (std::exception_ptr err = pre_wait_nothrow()) {
        try { std::rethrow_exception(err); }
        catch (const std::exception& e) { std::fprintf(stderr, "s3: pre_stop absorbed async error: %s\n", e.what()); }
        catch (...) { std::fprintf(stderr, "s3: pre_stop absorbed unknown async error\n"); }
      }
    } else if (std::exception_ptr err = wait_async_after_nothrow()) {
      try { std::rethrow_exception(err); }
      catch (const std::exception& e) { std::fprintf(stderr, "s3: pre_stop absorbed async_after error: %s\n", e.what()); }
      catch (...) { std::fprintf(stderr, "s3: pre_stop absorbed unknown async_after error\n"); }
    }
    {
      std::lock_guard<std::mutex> lk(pre.mu);
      pre.stop = true;
    }
    pre.cv.notify_all();
    pre.thr.join();
  }

  // the rest: market values, scheduler tables and counters from the window's report (rep stays until the next window)
  void after_sync_rest(uint32_t epoch, double window_us) {
    const double h0 = st_now_s();
    std::vector<LayerObs> obs(NL);
    auto d = [](unsigned long long a, unsigned long long b) {
      return b > a ? static_cast<uint32_t>(std::min<unsigned long long>(b - a, 0xffffffffull)) : 0u;
    };
    for (int l = 0; l < NL; ++l) {
      const gpu::LayerStatDev& s = rep->st[l];
      LayerObs& o = obs[l];
      o.cells = s.cells, o.misses = s.misses, o.cpu_items = s.cpu_items, o.link_pulls = s.link_pulls;
      o.pf_hits = s.pf_hits, o.pf_issued = s.pf_issued, o.fallback_chunks = s.fallback, o.cpu_sums = s.cpu_sums;
      o.pf_bytes_kb = s.pf_bytes_kb;
      o.overlap_ns = d(s.t_plan1, s.t_join0);
      o.wait_ns = d(s.t_join0, s.t_join1);
      o.pull_ns = d(s.t_pull0, s.t_pull1);
      o.fb_ns = d(s.t_fb0, s.t_fb1);
      o.layer_ns = l + 1 < NL ? d(s.t_plan0, rep->st[l + 1].t_plan0) : d(s.t_plan0, s.t_join1);
    }
    // Update P(used in a window) and market utility (saved PCIe link time weighted by the layer's critical-path exposure ratio)
    const double a = cfg.p_use_ewma, one_minus_a = 1.0 - a;
    const bool has_prior = cfg.prior_floor > 0.0 && p_prior.size() >= static_cast<size_t>(NL) * E;
    const double pf = cfg.prior_floor;
    const uint32_t ep1 = epoch + 1;
    const uint32_t rec_w = cfg.land_rec > 0 ? static_cast<uint32_t>(cfg.land_rec) : 0u;
    const double rec_p = cfg.land_rec_p;
    for (int l = 0; l < NL; ++l) {
      const double lu = sc->link_us(l) * sc->exposure(l);
      const double ssd_lu = cfg.tier ? cfg.tier->ssd_us(l) * cfg.tier->exposure() : 0.0;
      uint32_t uwords[16];
      const int nw = (E + 31) / 32;
      for (int w = 0; w < nw; ++w) uwords[w] = rep->used_bits[l][w];
      const bool has_short = p_short.size() >= static_cast<size_t>(NL) * E;
      for (int e = 0; e < E; ++e) {
        const size_t i = static_cast<size_t>(l) * E + e;
        const bool u = (uwords[e >> 5] >> (e & 31)) & 1u;
        double pu = one_minus_a * p_use[i] + (u ? a : 0.0);
        p_use[i] = pu;
        if (has_short) {
          const double ps = 0.75 * p_short[i] + (u ? 0.25 : 0.0);
          p_short[i] = ps;
          pu = std::max(pu, 0.70 * pu + 0.30 * ps);
        }
        const double back = (cfg.tier && !cfg.tier->in_ram(i)) ? ssd_lu : 0.0;
        if (has_prior) pu = std::max(pu, pf * p_prior[i]);
        if (u) {
          last_use[i] = ep1;
          mk->note_access(l, e, epoch);
        }
        if (rec_w && last_use[i] && ep1 - last_use[i] < rec_w) pu = std::max(pu, rec_p);
        mk->set_value(l, e, pu * (lu + back));
      }
    }
    double busy = 0;
    double chunk_us[64] = {};
    if (lane) {
      const CpuLaneStats ls = lane->stats();
      busy = ls.busy_us - cpu_busy_last;
      cpu_busy_last = ls.busy_us;
      // H1: the real chunk time (all rows) and the measured item sum when T_cpu uses the corrected model
      for (int t = 0; t < 64; ++t) chunk_us[t] = cfg.sched.tcpu_model ? ls.chunk_rt_us[t] : ls.chunk_us[t];
      if (cfg.sched.tcpu_model) sc->set_cpu_sum_us(ls.sum_us);
    }
    std::vector<uint32_t> types(NL);
    for (int l = 0; l < NL; ++l) types[l] = L[l].t_gu;
    if (slog) slog_window(epoch, window_us, obs);  // before window(): the state this window's tables were built from
    sc->set_rent(mk->stats().rent_per_byte);
    sc->window(obs, window_us, busy, lane ? chunk_us : nullptr, types);
    if (trial_active && !static_at_load() && window_us > 0.0) {
      const int w_idx = trial_win_idx++;
      const TrialCandidate cand_a = sc->config().trial_candidates[0];
      const TrialCandidate cand_b = sc->config().trial_candidates[1];
      if (w_idx >= 2 && w_idx <= 5) {
        trial_sum_a_us += window_us;
      }
      if (w_idx == 5) {
        sc->apply_trial_candidate(cand_b);
      } else if (w_idx >= 8 && w_idx <= 11) {
        trial_sum_b_us += window_us;
      }
      if (w_idx == 11) {
        const double t_a_ms = (trial_sum_a_us / 4.0) * 1e-3;
        const double t_b_ms = (trial_sum_b_us / 4.0) * 1e-3;
        const bool pick_b = (t_a_ms > 0.0 && t_b_ms > 0.0 && t_b_ms < 0.97 * t_a_ms);
        const TrialCandidate winner = pick_b ? cand_b : cand_a;
        sc->apply_trial_candidate(winner);
        trial_active = false;
        const std::string cache_file = sc->config().trial_cache_path;
        if (!cache_file.empty()) {
          std::error_code ec;
          const std::filesystem::path cp(cache_file);
          if (cp.has_parent_path()) std::filesystem::create_directories(cp.parent_path(), ec);
          const auto now_sec = static_cast<uint64_t>(
              std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count());
#if defined(_WIN32)
          const unsigned long pid = static_cast<unsigned long>(GetCurrentProcessId());
#else
          const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
          const std::filesystem::path tmp =
              cp.parent_path() / (cp.filename().string() + ".tmp." + std::to_string(pid) + "." + std::to_string(platform::now_ns()));
          bool wrote_ok = false;
          {
            std::ofstream out(tmp, std::ios::out | std::ios::trunc);
            if (out) {
              out << "v2 " << platform::build_id() << " " << now_sec << " "
                  << winner.g2_max << " " << split_policy_name(winner.split) << "\n";
              out.flush();
              wrote_ok = out.good();
            }
          }
          if (wrote_ok) {
            std::filesystem::rename(tmp, cp, ec);
            if (ec) {
              ec.clear();
              std::filesystem::remove(cp, ec);
              ec.clear();
              std::filesystem::rename(tmp, cp, ec);
            }
          }
          if (!wrote_ok || ec) std::filesystem::remove(tmp, ec);
        }
        std::printf("[startup-trial] candA=%.2fms (g2=%d,split=%s) candB=%.2fms (g2=%d,split=%s) -> selected %s (g2=%d,split=%s)\n",
                    t_a_ms, cand_a.g2_max, split_policy_name(cand_a.split),
                    t_b_ms, cand_b.g2_max, split_policy_name(cand_b.split),
                    pick_b ? "candB" : "candA", winner.g2_max, split_policy_name(winner.split));
      }
    }
    ++acc.windows;
    for (int l = 0; l < NL; ++l)
      acc.pruned_rows += rep->st[l].pruned, acc.in_place += rep->st[l].in_place, acc.q2_skipped += rep->st[l].q2_skip,
      acc.p1_swapped += rep->st[l].p1_swap, acc.pf_joined += rep->st[l].pf_join, acc.pf_promoted += rep->st[l].pf_promo,
      acc.pf_cancelled += rep->st[l].pf_cancel, acc.pf_late += rep->st[l].pf_late;
    for (int l = 0; l < NL; ++l) {  // link timing (own stamps): pull issue behind the plan, prefetch copy start
      const gpu::LayerStatDev& s = rep->st[l];
      if (s.t_pull0 && s.t_plan1) acc.pull_issue_us += d(s.t_plan1, s.t_pull0) * 1e-3, ++acc.pull_layers;
      if (s.t_pfc0 && l > 0 && rep->st[l - 1].t_plan1)
        acc.pf_start_us += d(rep->st[l - 1].t_plan1, s.t_pfc0) * 1e-3, ++acc.pf_layers;
    }
    if (D.mrh)
      for (int l = 0; l < NL; ++l)
        for (int q = 0; q < 16; ++q) acc.mr_cells[q] += rep->mrh[l][q], acc.mr_exp[q] += rep->mrh[l][16 + q];
    if (D.tdef)
      for (int l = 0; l < NL; ++l) {
        acc.def_cells += rep->dstat[l][0], acc.def_inline += rep->dstat[l][1];
        acc.def_copied += rep->dstat[l][2], acc.def_inplace += rep->dstat[l][3];
        acc.dq_pub += rep->dstat[l][4], acc.dq_busy += rep->dstat[l][5];
        acc.dq_done += rep->dstat[l][6], acc.dq_cancel += rep->dstat[l][7];
        const unsigned long long* t = rep->dtime[l];
        if (t[0] && t[1] > t[0]) acc.def_copy_us += (t[1] - t[0]) * 1e-3;
        if (t[2] && t[3] > t[2]) acc.def_wait_us += (t[3] - t[2]) * 1e-3;
      }
    if (D.late)
      for (int l = 0; l < NL; ++l)
        acc.late_items += rep->lstat[l][0], acc.late_done += rep->lstat[l][1], acc.late_drop += rep->lstat[l][2];
    if (cfg.plan_ts)
      for (int l = 0; l < NL; ++l) {
        const gpu::LayerStatDev& s = rep->st[l];
        const int k = s.cpu_items > 0 ? 1 : 0;
        for (int q = 0; q < 8; ++q) acc.ph_us[k][q] += s.ph_ns[q] * 1e-3;
        acc.ph_n[k] += 1;
        if (s.t_rt0 && s.t_plan0 > s.t_rt0) acc.rt_us += (s.t_plan0 - s.t_rt0) * 1e-3, acc.rt_n += 1;
      }
    if (cfg.diag) {
      auto us = [](unsigned long long a, unsigned long long b) { return b > a && a ? (b - a) * 1e-3 : 0.0; };
      for (int l = 0; l < NL; ++l) {
        const gpu::LayerStatDev& s = rep->st[l];
        acc.plan_us += us(s.t_plan0, s.t_plan1), acc.shared_us += us(s.t_sh0, s.t_join0), acc.join_us += us(s.t_join0, s.t_join1);
        acc.fb_asm_us += us(s.t_join1, s.t_asm1), acc.down_us += us(s.t_asm1, s.t_end);
        const LayerObs& o = obs[l];
        const int bk = std::min<int>(o.cpu_items, 3), bj = std::min<int>(o.link_pulls, 3);
        acc.jb_n[bk][bj] += 1, acc.jb_wait_us[bk][bj] += o.wait_ns * 1e-3, acc.jb_ov_us[bk][bj] += o.overlap_ns * 1e-3;
        acc.jb_late[bk][bj] += o.fallback_chunks > 0 ? 1 : 0;
      }
    }
    double win_wait_us = 0.0;
    for (const LayerObs& o : obs) {
      acc.cells += o.cells, acc.misses += o.misses, acc.cpu_items += o.cpu_items, acc.link_pulls += o.link_pulls;
      acc.pf_issued += o.pf_issued, acc.pf_hits += o.pf_hits, acc.fallback_chunks += o.fallback_chunks, acc.cpu_sums += o.cpu_sums;
      acc.wait_us += o.wait_ns * 1e-3, acc.pull_us += o.pull_ns * 1e-3, acc.fb_us += o.fb_ns * 1e-3;
      win_wait_us += o.wait_ns * 1e-3;
    }
    last_win_wait_us = NL > 0 ? win_wait_us / static_cast<double>(NL) : 0.0;
    acc.sum_violations = rep->cnt_bad;
    if (!cfg.win_log.empty()) {  // the windows in order (the bench line's counters mix prompt and generated windows)
      if (!wlog && !(wlog = std::fopen(cfg.win_log.c_str(), "w"))) fail("s3: cannot write win_log {}", cfg.win_log);
      unsigned long long c = 0, m = 0, k = 0, j = 0;
      for (const LayerObs& o : obs) c += o.cells, m += o.misses, k += o.cpu_items, j += o.link_pulls;
      std::fprintf(wlog, "%llu %llu %llu %llu %llu %.0f %.0f\n", c / std::max<unsigned long long>(1, static_cast<unsigned long long>(NU) * NL), c, m, k,
                   j, window_us, (st_now_s() - h0) * 1e6);
      std::fflush(wlog);
    }
    acc.obs = std::move(obs);
    const double rest_us = (st_now_s() - h0) * 1e6;
    (defer_after() ? acc.host_after_def_us : acc.host_after_us) += rest_us;
    acc.ha_us[2] += rest_us;
    acc.window_us += window_us;
    window_ewma_us = window_ewma_us > 0.0 ? (0.875 * window_ewma_us + 0.125 * window_us) : window_us;
    uint64_t win_ssd_bytes = 0, win_ssd_layers = 0, win_meter_bytes = 0, win_bg_bytes = 0;
    double win_meter_busy_s = 0.0, win_memcpy_us = 0.0;
    bool tier_bounce_copy = false;
    if (cfg.tier) {
      const tier::TierStats ts_now = cfg.tier->stats();
      win_ssd_bytes = ts_now.demand_bytes >= tier_last_demand_bytes ? (ts_now.demand_bytes - tier_last_demand_bytes) : 0;
      win_ssd_layers = ts_now.gate_layers >= tier_last_gate_layers ? (ts_now.gate_layers - tier_last_gate_layers) : 0;
      win_meter_bytes = ts_now.meter_bytes >= tier_last_meter_bytes ? (ts_now.meter_bytes - tier_last_meter_bytes) : 0;
      win_bg_bytes = ts_now.bg_bytes >= tier_last_bg_bytes ? (ts_now.bg_bytes - tier_last_bg_bytes) : 0;
      win_meter_busy_s = ts_now.meter_busy_s >= tier_last_meter_busy_s ? (ts_now.meter_busy_s - tier_last_meter_busy_s) : 0.0;
      win_memcpy_us = ts_now.memcpy_us >= tier_last_memcpy_us ? (ts_now.memcpy_us - tier_last_memcpy_us) : 0.0;
      tier_bounce_copy = (ts_now.direct_slot_reads == 0 && win_memcpy_us > 100.0);
      tier_last_demand_bytes = ts_now.demand_bytes;
      tier_last_gate_layers = ts_now.gate_layers;
      tier_last_meter_bytes = ts_now.meter_bytes;
      tier_last_bg_bytes = ts_now.bg_bytes;
      tier_last_meter_busy_s = ts_now.meter_busy_s;
      tier_last_memcpy_us = ts_now.memcpy_us;
    }
    if (!prefill_window) {
      ++dec_acc.windows;
      dec_acc.window_us += window_us;
      dec_acc.ewma_us = dec_acc.ewma_us > 0.0 ? (0.875 * dec_acc.ewma_us + 0.125 * window_us) : window_us;
      uint64_t win_misses = 0;
      double win_cpu_bytes = 0.0;
      for (size_t li = 0; li < acc.obs.size(); ++li) {
        const LayerObs& o = acc.obs[li];
        win_misses += o.misses;
        dec_acc.misses += o.misses;
        dec_acc.cpu_items += o.cpu_items;
        dec_acc.link_pulls += o.link_pulls;
        if (li < L.size()) win_cpu_bytes += static_cast<double>(o.cpu_items) * static_cast<double>(L[li].blob);
      }
      if (busy > 0.0 && win_cpu_bytes > 0.0) {
        dec_acc.cpu_bytes += win_cpu_bytes;
        dec_acc.cpu_busy_us += busy;
      }
      const double win_phys_ssd_b =
          (win_ssd_bytes > 0 && win_meter_bytes > win_bg_bytes)
              ? static_cast<double>(std::max(win_ssd_bytes, win_meter_bytes - win_bg_bytes))
              : static_cast<double>(win_ssd_bytes);
      const bool first_dec = (dec_acc.windows == 1);
      dec_acc.ewma_misses = first_dec ? static_cast<double>(win_misses)
                                      : (0.875 * dec_acc.ewma_misses + 0.125 * static_cast<double>(win_misses));
      dec_acc.ewma_ssd_bytes = first_dec ? win_phys_ssd_b
                                         : (0.875 * dec_acc.ewma_ssd_bytes + 0.125 * win_phys_ssd_b);
      dec_acc.ewma_ssd_layers = first_dec ? static_cast<double>(win_ssd_layers)
                                          : (0.875 * dec_acc.ewma_ssd_layers + 0.125 * static_cast<double>(win_ssd_layers));
      dec_acc.ssd_demand_bytes += win_ssd_bytes;
      dec_acc.ssd_phys_bytes += win_phys_ssd_b;
      dec_acc.ssd_gate_layers += win_ssd_layers;
      dec_acc.ssd_meter_bytes += win_meter_bytes;
      dec_acc.ssd_meter_busy_s += win_meter_busy_s;
      if (win_ssd_bytes > 0 && win_memcpy_us > 10.0) {
        dec_acc.memcpy_bytes += static_cast<double>(win_ssd_bytes);
        dec_acc.memcpy_us += win_memcpy_us;
      }
      if (cfg.tier && NL > 0) {
        const double bw_hbm = std::max(1.0, cfg.roofline_bw_hbm_gbs);
        const double bw_cpu_st = std::max(1.0, cfg.roofline_bw_cpu_gbs);
        const double bw_dram = std::max(bw_cpu_st, bw_cpu_st / 0.72);
        const double raw_link_gbs = std::max(0.5, link_Bpus * 1e-3);
        const double raw_tier_gbs = std::max(0.1, cfg.tier->ssd_gbs());
        const double cum_ssd_gbs = (dec_acc.ssd_meter_busy_s >= 0.05 && dec_acc.ssd_meter_bytes > 0)
                                       ? std::max(0.1, static_cast<double>(dec_acc.ssd_meter_bytes) / (dec_acc.ssd_meter_busy_s * 1e9))
                                       : raw_tier_gbs;
        const double win_ssd_gbs = (win_meter_busy_s >= 1e-4 && win_meter_bytes > 0)
                                       ? std::max(0.1, static_cast<double>(win_meter_bytes) / (win_meter_busy_s * 1e9))
                                       : cum_ssd_gbs;
        const double cum_xform_gbs = (dec_acc.memcpy_us >= 500.0 && dec_acc.memcpy_bytes > 0.0)
                                         ? std::clamp(dec_acc.memcpy_bytes / (dec_acc.memcpy_us * 1e3), 0.5, bw_dram)
                                         : bw_dram;
        const double win_xform_gbs = (win_memcpy_us >= 50.0 && win_ssd_bytes > 0)
                                         ? std::clamp(static_cast<double>(win_ssd_bytes) / (win_memcpy_us * 1e3), 0.5, bw_dram)
                                         : cum_xform_gbs;
        const bool has_xform = (win_memcpy_us >= 50.0 && win_ssd_bytes > 0) ||
                               (tier_bounce_copy && dec_acc.memcpy_us >= 500.0);
        const int W_cpu = lane ? std::max(1, static_cast<int>(cfg.cpu.p_cpus.size()) +
                                                 (cfg.cpu.e_take_grade0 ? static_cast<int>(cfg.cpu.e_cpus.size()) : 0))
                               : 0;
        const double cum_cpu_gbs = (W_cpu > 0 && dec_acc.cpu_busy_us >= 1000.0 && dec_acc.cpu_bytes > 0.0)
                                       ? std::clamp(static_cast<double>(W_cpu) * dec_acc.cpu_bytes / (dec_acc.cpu_busy_us * 1e3), 1.0, bw_dram)
                                       : bw_cpu_st;
        const double win_cpu_gbs = (W_cpu > 0 && busy >= 200.0 && win_cpu_bytes > 0.0)
                                       ? std::clamp(static_cast<double>(W_cpu) * win_cpu_bytes / (busy * 1e3), 1.0, bw_dram)
                                       : cum_cpu_gbs;
        const double R_w = (NU > 0 && rep->st[0].policy_raw > 0)
                               ? std::max(1.0, static_cast<double>(rep->st[0].policy_raw) / static_cast<double>(NU))
                               : 1.0;
        const double t_dense_all_ms = cfg.roofline_dense_ms > 0.0 ? cfg.roofline_dense_ms : cfg.roofline_vram_ms;
        double shexp_sum_b = 0.0;
        double win_cpu_sums = 0.0;
        for (int l = 0; l < NL; ++l) {
          shexp_sum_b += static_cast<double>(L[l].blob);
          win_cpu_sums += static_cast<double>(acc.obs[l].cpu_sums);
        }
        const double t_shexp_all_ms = shexp_sum_b / (bw_hbm * 1e6);
        const double t_dense_seq_ms = std::max(0.0, t_dense_all_ms - std::min(t_shexp_all_ms, 0.25 * t_dense_all_ms));
        const double gdn_rw_b = (HC > 1)
                                    ? (((R_w > 1.05 ? (1.0 + R_w) : 2.0) * static_cast<double>((3 * NL) / 4) * 3145728.0))
                                    : 0.0;
        const double act_rw_b = (HC > 1)
                                    ? (R_w * static_cast<double>(NL) *
                                       (8.0 * static_cast<double>(HC) + 2.0 * static_cast<double>(NU)) *
                                       static_cast<double>(H) * 4.0)
                                    : 0.0;
        const double join_pcie_b = win_cpu_sums * std::max(1.0, 0.5 * R_w) * static_cast<double>(H) * 4.0 +
                                   static_cast<double>(NL) * 4096.0;
        const double t_seq_hbm_ms = t_dense_seq_ms + (gdn_rw_b + act_rw_b) / (bw_hbm * 1e6) +
                                    join_pcie_b / (raw_link_gbs * 1e6);

        double pb_arr[64] = {};
        double sb_arr[64] = {};
        double sp_arr[64] = {};
        int pull_layers[64] = {};
        int n_pl = 0;
        for (int l = 0; l < NL; ++l) {
          pb_arr[l] = static_cast<double>(acc.obs[l].link_pulls) * static_cast<double>(L[l].blob);
          if (pb_arr[l] > 0.0) pull_layers[n_pl++] = l;
        }
        if (win_ssd_bytes > 0 && n_pl > 0) {
          const int k_ssd = std::clamp(static_cast<int>(win_ssd_layers > 0 ? win_ssd_layers : 1), 1, n_pl);
          int sel_layers[64] = {};
          double sub_pb = 0.0;
          for (int i = 0; i < k_ssd; ++i) {
            const int l = pull_layers[(i * n_pl) / k_ssd];
            sel_layers[i] = l;
            sub_pb += pb_arr[l];
          }
          double rem_sb = static_cast<double>(win_ssd_bytes);
          if (sub_pb > 0.0) {
            for (int i = 0; i < k_ssd; ++i) {
              const int l = sel_layers[i];
              const double share = std::min(pb_arr[l], static_cast<double>(win_ssd_bytes) * (pb_arr[l] / sub_pb));
              sb_arr[l] = share;
              rem_sb -= share;
            }
          }
          if (rem_sb > 1.0) {
            for (int i = 0; i < n_pl && rem_sb > 1.0; ++i) {
              const int l = pull_layers[i];
              const double cap = std::max(0.0, pb_arr[l] - sb_arr[l]);
              const double add = std::min(cap, rem_sb);
              sb_arr[l] += add;
              rem_sb -= add;
            }
          }
          const double allocated_sb = static_cast<double>(win_ssd_bytes) - rem_sb;
          const double phys_scale = allocated_sb > 0.0 ? (win_phys_ssd_b / allocated_sb) : 1.0;
          for (int l = 0; l < NL; ++l) sp_arr[l] = sb_arr[l] * phys_scale;
        }

        double sum_layer_ms = 0.0;
        const int nw_bits = (E + 31) / 32;
        const double dram_mult = (has_xform || cfg.tier->os_standby_l2_bytes() > 0) ? 3.0 : 2.0;
        for (int l = 0; l < NL; ++l) {
          const double b_l = static_cast<double>(L[l].blob);
          int u_l = 0;
          for (int w = 0; w < nw_bits; ++w) {
            uint32_t v = rep->used_bits[l][w];
            while (v) {
              v &= (v - 1u);
              ++u_l;
            }
          }
          const int m_l = static_cast<int>(acc.obs[l].misses);
          const int h_l = std::max(0, u_l - m_l);
          const double t_vhit_l = ((static_cast<double>(h_l) + 1.0) * b_l) / (bw_hbm * 1e6);

          const double link_l = (sc && sc->link_us(l) > 1.0)
                                    ? std::clamp(b_l / (sc->link_us(l) * 1e3), 0.5, raw_link_gbs * 1.25)
                                    : raw_link_gbs;
          const int chunks_l = static_cast<int>(acc.obs[l].cpu_items) * std::max(1, NC);
          const int waves_l = (W_cpu > 0 && chunks_l > 0) ? ((chunks_l + W_cpu - 1) / W_cpu) : 0;
          const double cb_eff_l = (W_cpu > 0 && NC > 0)
                                      ? (static_cast<double>(waves_l * W_cpu) / static_cast<double>(NC)) * b_l
                                      : 0.0;
          const double t_cpu_l = (W_cpu > 0 && cb_eff_l > 0.0) ? (cb_eff_l / (win_cpu_gbs * 1e6)) : 0.0;

          const double pb_tot_l = pb_arr[l];
          const double sb_l = std::min(pb_tot_l, sb_arr[l]);
          const double sp_l = sp_arr[l];
          const double pb_l1_l = std::max(0.0, pb_tot_l - sb_l);
          const double t_ssd_host_l =
              sp_l > 0.0 ? (sp_l / (win_ssd_gbs * 1e6) + (has_xform ? (sb_l / (win_xform_gbs * 1e6)) : 0.0)) : 0.0;
          const double t_pull_l = pb_l1_l / (link_l * 1e6) + t_ssd_host_l + sb_l / (link_l * 1e6) +
                                  (2.0 * pb_tot_l) / (bw_hbm * 1e6);

          const double cb_raw_l = static_cast<double>(acc.obs[l].cpu_items) * b_l;
          const double t_dram_l = (cb_raw_l + pb_l1_l + dram_mult * sb_l) / (bw_dram * 1e6);
          sum_layer_ms += std::max({t_vhit_l, t_cpu_l, t_pull_l, t_dram_l});
        }
        const double win_causal_ms = t_seq_hbm_ms + sum_layer_ms;
        dec_acc.causal_sum_ms += win_causal_ms;
        dec_acc.ewma_causal_ms = first_dec ? win_causal_ms : (0.875 * dec_acc.ewma_causal_ms + 0.125 * win_causal_ms);
      }
      (void)last_pop_save_win;  // EWMA popularity cache is persisted outside decode windows on stage unload
    }
    for (int l = 0; l < NL; ++l) {
      const auto& ps = rep->st[l];
      acc.policy_raw += ps.policy_raw;
      acc.policy_invalid += ps.policy_invalid;
      acc.policy_pruned += ps.policy_pruned;
      acc.policy_p3 += ps.policy_p3; acc.policy_q2 += ps.policy_q2;
      acc.policy_tail += ps.policy_tail; acc.policy_effective += ps.policy_effective;
      acc.dyn_depth_skipped += ps.dyn_depth_skip;
      acc.dyn_union_skipped += ps.dyn_union_skip;
      acc.dyn_mass_skipped += ps.dyn_mass_skip;
    }
  }

  void finalize_loss_plan(const std::vector<size_t>& planned_order, uint64_t budget) {
    const bool fixed_identity = cfg.q2_rank >= 0 ||
        (cfg.tail_rank >= 0 && (cfg.tail_mode == 0 || cfg.tail_where != 0));
    if (!fixed_identity) return;
    const bool whole = cfg.global_layer_begin == 0 && NL == cfg.loss_identity.model_layers;
    if (whole) {
      std::vector<size_t> global_ids;
      global_ids.reserve(planned_order.size());
      for (size_t local : planned_order)
        global_ids.push_back(static_cast<size_t>(cfg.global_layer_begin) * E + local);
      cfg.loss_identity = vx::plan::finalize_loss_identity(cfg.loss_identity, budget, dev_bytes, global_ids, cfg.loss_sha256);
    }
    // PP consumes S1/S7's already finalized full-model identity and, for static
    // tail, the existing full-model protected parent. Never hash a local PP set
    // as though it were the full placement or add local workspace to its parent.
    cfg.loss_identity.validate();
    if (cfg.loss_identity.experts != E || cfg.global_layer_begin < 0 || NL <= 0 ||
        cfg.global_layer_begin > cfg.loss_identity.model_layers - NL)
      fail("s3: finalized loss identity has a mismatched global layer range");
  }

  void freeze_q2() {
    if (cfg.q2_rank >= 0 || (cfg.tail_rank >= 0 && cfg.tail_where != 0)) {
      std::vector<size_t> ids;
      std::ifstream f(cfg.q2_mask);
      if (!f) fail("s3: cannot read fixed Q2LossTargets '{}'", cfg.q2_mask);
      std::string line;
      while (std::getline(f, line)) {
        std::istringstream is(line);
        is >> std::ws;
        if (is.eof() || is.peek() == '#') continue;
        int gl = -1, ex = -1;
        if (!(is >> gl >> ex) || gl < 0 || gl >= cfg.loss_identity.model_layers || ex < 0 || ex >= E)
          fail("s3: {}: invalid GLOBAL layer/expert '{}'", cfg.q2_mask, line);
        is >> std::ws;
        if (!is.eof() && is.peek() != '#') fail("s3: {}: trailing mask data '{}'", cfg.q2_mask, line);
        ids.push_back(static_cast<size_t>(gl) * E + ex);
      }
      if (f.bad()) fail("s3: read error in fixed Q2 mask '{}'", cfg.q2_mask);
      const auto full = loss::Q2Mask::from_indices(cfg.loss_identity, ids, cfg.loss_sha256);
      if (full.sha256() != cfg.q2_payload_sha256) fail("s3: Q2LossTargets payload SHA-256 mismatch");
      q2_mask = std::make_shared<loss::Q2Mask>(full.slice(cfg.global_layer_begin, NL, cfg.loss_sha256));
      VX_CK(cudaMemcpy(q2_words, q2_mask->words().data(), q2_mask->words().size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
      D.q2_targets = q2_mask->device_view(q2_words);
      D.q2_rank = cfg.q2_rank;
      q2_note += std::format(", Q2LossTargets parent {} slice {} rank {}", full.sha256(), q2_mask->sha256(), cfg.q2_rank);
    }
  }

  void freeze_protected(const std::vector<size_t>& planned_order, uint64_t budget) {
    if (cfg.tail_rank < 0 || cfg.tail_mode != 0) return;
    const auto& id = cfg.loss_identity;
    const bool whole = cfg.global_layer_begin == 0 && NL == id.model_layers;
    if (whole && budget != id.placement_budget_bytes)
      fail("s3: actual placement budget {} differs from plan identity {}", budget, id.placement_budget_bytes);
    std::vector<size_t> global_ids;
    global_ids.reserve(planned_order.size());
    for (size_t local : planned_order)
      global_ids.push_back(static_cast<size_t>(cfg.global_layer_begin) * E + local);
    const auto calculated = loss::ProtectedMask::from_indices(id, global_ids, cfg.loss_sha256);
    if (cfg.protected_parent) {
      const auto& parent = *cfg.protected_parent;
      if (!(parent.identity() == id) || parent.first_layer() != 0 || parent.layers() != id.model_layers)
        fail("s3: ProtectedVramAtPlan parent identity/global range mismatch");
      const auto slice = parent.slice(cfg.global_layer_begin, NL, cfg.loss_sha256);
      if (slice.sha256() != calculated.slice(cfg.global_layer_begin, NL, cfg.loss_sha256).sha256())
        fail("s3: PP/local planned placement differs from ProtectedVramAtPlan parent");
      protected_mask = std::make_shared<loss::ProtectedMask>(slice);
    } else {
      if (!whole) fail("s3: cannot synthesize a PP parent from a local placement");
      protected_mask = std::make_shared<loss::ProtectedMask>(calculated);
    }
    VX_CK(cudaMemcpy(protected_words, protected_mask->words().data(), protected_mask->words().size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    D.protected_at_plan = protected_mask->device_view(protected_words);
    q2_note += std::format(", ProtectedVramAtPlan parent {} slice {} global layers [{},{})",
        protected_mask->parent_sha256(), protected_mask->sha256(), cfg.global_layer_begin, cfg.global_layer_begin + NL);
  }

  // ---- sched_log (scheduler diagnostic): little-endian binary trace records.
  // Record types: 1 window, 2 layer, 3 CPU publication, 4 refill
  // batch, 5 used experts, 6 resident set at the window start, 7 pinned set + size classes (once). GPU stamps are the
  // card's globaltimer, CPU stamps the host's steady clock (offset fitted offline from claim - plan end).
#pragma pack(push, 1)
  struct SlogWin { uint32_t type, epoch, rows, nl; double window_us, link_Bpus, price_link, price_cpu, util_link, util_cpu, rent;
                   int32_t g2, refill_in_flight, workers, n_chunks; double land_credit; uint64_t host_ns; };
  struct SlogLay { uint32_t type, epoch; uint16_t l, m, k, kt, j, cells, pf_hits, pf_issued, in_place, fb, sums, q2skip;
                   double chunk_us, ov_us, layer_us, miss_avg, rho, blob;
                   uint64_t t_plan0, t_plan1, t_main1, t_pk1, t_pull0, t_pull1, t_join0, t_join1, t_fb0, t_fb1; };
  struct SlogCpu { uint32_t type, epoch; uint16_t l, n; uint32_t chunks, skipped; uint64_t claim_min, start_min, end_max, busy_ns;
                   uint64_t done[kMaxItems], last_end[kMaxItems]; uint16_t rows[kMaxItems]; };
  struct SlogRef { uint32_t type, epoch, n, pad; uint64_t bytes, t0, t1; };
  struct SlogBits { uint32_t type, epoch, nl, words; };  // then nl x words uint32
#pragma pack(pop)
  template <class F>
  void slog_bits(uint32_t type, uint32_t epoch, F f) {
    std::vector<uint32_t> w(static_cast<size_t>(NL) * 16, 0u);
    for (int l = 0; l < NL; ++l)
      for (int e = 0; e < E; ++e)
        if (f(l, e)) w[static_cast<size_t>(l) * 16 + e / 32] |= 1u << (e % 32);
    const SlogBits h{type, epoch, static_cast<uint32_t>(NL), 16u};
    std::fwrite(&h, sizeof h, 1, slog);
    std::fwrite(w.data(), sizeof(uint32_t), w.size(), slog);
  }
  void slog_begin(uint32_t epoch) {
    for (int l = 0; l < NL; ++l) {  // open this window's CPU publication records (no worker reads them before the window)
      CpuPubDiag& r = cpu_diag[pub_of(epoch, l) % kDiagPubs];
      r = CpuPubDiag{};
      std::atomic_ref<uint64_t>(r.tag).store(pub_of(epoch, l), std::memory_order_release);
    }
    if (!slog_pinned_done) {
      slog_pinned_done = true;
      slog_bits(7, epoch, [&](int l, int e) { return mk->pinned(l, e); });
      const uint32_t nc = static_cast<uint32_t>(mk->n_classes());
      std::fwrite(&nc, 4, 1, slog);
      for (uint32_t c = 0; c < nc; ++c) {
        const uint64_t cb[2] = {mk->cls(static_cast<int>(c)).bytes, static_cast<uint64_t>(mk->cls(static_cast<int>(c)).n_slots)};
        std::fwrite(cb, 8, 2, slog);
      }
      for (int l = 0; l < NL; ++l) {
        const int32_t c = cls_of_layer[static_cast<size_t>(l)];
        std::fwrite(&c, 4, 1, slog);
      }
    }
    slog_bits(6, epoch, [&](int l, int e) { return mk->resident(l, e); });
  }
  void slog_window(uint32_t epoch, double window_us, const std::vector<LayerObs>& obs) {
    const Scheduler::DiagGlobal g = sc->diag_global();
    const SchedConfig& sf = sc->config();
    const SlogWin w{1u, epoch, static_cast<uint32_t>(obs.empty() ? 0 : obs[0].cells / std::max(1, NU)), static_cast<uint32_t>(NL), window_us,
                    g.link_Bpus, g.price_link, g.price_cpu, g.util_link, g.util_cpu, g.rent_us_per_B, g.g2, refill_in_flight ? 1 : 0,
                    sf.cpu_workers, sf.n_chunks, sf.land_credit_us, platform::now_ns()};
    std::fwrite(&w, sizeof w, 1, slog);
    const SchedParams& p = sc->params();  // the tables this window ran with (window() has not rebuilt them yet)
    for (int l = 0; l < NL; ++l) {
      const LayerObs& o = obs[static_cast<size_t>(l)];
      const gpu::LayerStatDev& s = rep->st[l];
      const Scheduler::DiagLayer d = sc->diag_layer(l);
      auto u16 = [](uint32_t v) { return static_cast<uint16_t>(std::min<uint32_t>(v, 0xffffu)); };
      const SlogLay r{2u, epoch, static_cast<uint16_t>(l), u16(o.misses), u16(o.cpu_items), p.split[l < 64 ? l : 63][std::min<uint32_t>(o.misses, kSplitM - 1)],
                      u16(o.link_pulls), u16(o.cells), u16(o.pf_hits), u16(o.pf_issued), u16(s.in_place), u16(o.fallback_chunks), u16(o.cpu_sums),
                      u16(s.q2_skip), d.chunk_us, d.ov_us, d.layer_us, d.miss_avg, d.rho, sf.blob[static_cast<size_t>(l)],
                      s.t_plan0, s.t_plan1, s.t_main1, s.t_pk1, s.t_pull0, s.t_pull1, s.t_join0, s.t_join1, s.t_fb0, s.t_fb1};
      std::fwrite(&r, sizeof r, 1, slog);
      if (!o.cpu_items) continue;
      const CpuPubDiag& c = cpu_diag[pub_of(epoch, l) % kDiagPubs];
      if (std::atomic_ref<uint64_t>(const_cast<uint64_t&>(c.tag)).load(std::memory_order_acquire) != pub_of(epoch, l)) continue;
      SlogCpu q{3u, epoch, static_cast<uint16_t>(l), u16(o.cpu_items), c.chunks, c.skipped, c.claim_min, c.start_min, c.end_max, c.busy_ns, {}, {}, {}};
      for (int i = 0; i < kMaxItems; ++i) q.done[i] = c.item_done[i], q.last_end[i] = c.item_last_end[i], q.rows[i] = c.item_rows[i];
      std::fwrite(&q, sizeof q, 1, slog);
    }
    while (refill_ts && refill_logged < refill_batches) {  // finished refill batches, in order
      const uint64_t b = refill_logged % 64;
      const unsigned long long t1 = *reinterpret_cast<volatile unsigned long long*>(&refill_ts[2 * b + 1]);
      if (!t1) break;
      const unsigned long long t0 = *reinterpret_cast<volatile unsigned long long*>(&refill_ts[2 * b]);
      const SlogRef f{4u, refill_meta[b].epoch, refill_meta[b].n, 0u, refill_meta[b].bytes, t0, t1};
      std::fwrite(&f, sizeof f, 1, slog);
      refill_ts[2 * b] = refill_ts[2 * b + 1] = 0;
      ++refill_logged;
    }
    slog_bits(5, epoch, [&](int l, int e) { return ((rep->used_bits[l][e / 32] >> (e % 32)) & 1u) != 0; });
  }

  // The existing caller contract has already completed main/S4/side work. Cancellation and normal window end
  // both reach this boundary; take/stop_lane/destruction alone never release the replacement set.
  void release_p1_after_sync() {
    if (!p1_lease.active()) return;
    p1_lease.finish(p1_lease.epoch(), true);
    ctl->armed = 0;
  }
  void drain_cpu_after_sync(uint32_t timeout_ms) {
    if (!drain_owner) { release_p1_after_sync(); return; }
    // Called after the engine synchronized all GPU streams. Services stay alive while workers retire/finish.
    std::vector<exec::LayerDrainToken> tokens;
    for (int l = 0; l < NL; ++l) {
      const auto& r = drain_records[l];
      if (std::atomic_ref<uint32_t>(const_cast<uint32_t&>(r.ready)).load(std::memory_order_acquire) != 1) continue;
      const auto t = r.token;
      if (!drain_owner->close_after_sync(t)) {
        const auto poll = drain_owner->poll(t);
        const auto ld32 = [](const uint32_t& value) { return std::atomic_ref<uint32_t>(const_cast<uint32_t&>(value)).load(std::memory_order_acquire); };
        const auto ld64 = [](const uint64_t& value) { return std::atomic_ref<uint64_t>(const_cast<uint64_t&>(value)).load(std::memory_order_acquire); };
        if (t.area < static_cast<uint32_t>(kAreas)) {
          const View hv{sh_host, lay};
          const auto* h = hv.hdr(static_cast<int>(t.area));
          const uint64_t cl = std::atomic_ref<uint64_t>(*hv.claim(static_cast<int>(t.area))).load(std::memory_order_acquire);
          const uint64_t fn = std::atomic_ref<uint64_t>(*hv.fin(static_cast<int>(t.area))).load(std::memory_order_acquire);
          fail("s3: stale CPU publication during stopped-GPU close: record[l={},engine={},owner={},epoch={},gl={},pub={},area={},gen={},units={}] "
               "receipt[ready={},close={},cached_gen={},claimed={},retired={},finished={},fault={},publisher_fault={},poll={}] "
               "area[pub={},epoch={},layer={},gen={},units={},close={},claim_pub={},claim_low={},fin_pub={},fin_low={}]",
               l, t.id.engine, t.id.owner_generation, t.id.epoch, t.id.global_layer, t.id.publication, t.area, t.id.area_generation, t.expected_units,
               ld32(r.ready), ld32(r.close_request), ld64(r.completed_generation), ld32(r.claimed), ld32(r.retired), ld32(r.finished), ld32(r.fault), ld32(r.publisher_fault), static_cast<uint32_t>(poll.state),
               ld32(h->prog), h->epoch, h->layer, h->area_generation, h->n_units, ld32(h->close_request),
               static_cast<uint32_t>(cl >> 32), static_cast<uint32_t>(cl), static_cast<uint32_t>(fn >> 32), static_cast<uint32_t>(fn));
        }
        fail("s3: stale CPU publication during stopped-GPU close (invalid area {} >= {}): record[l={},engine={},owner={},epoch={},gl={},pub={},gen={},units={}] "
             "receipt[ready={},close={},cached_gen={},claimed={},retired={},finished={},fault={},publisher_fault={},poll={}]",
             t.area, kAreas, l, t.id.engine, t.id.owner_generation, t.id.epoch, t.id.global_layer, t.id.publication, t.id.area_generation, t.expected_units,
             ld32(r.ready), ld32(r.close_request), ld64(r.completed_generation), ld32(r.claimed), ld32(r.retired), ld32(r.finished), ld32(r.fault), ld32(r.publisher_fault), static_cast<uint32_t>(poll.state));
      }
      tokens.push_back(t);
    }
    const double deadline = st_now_s() + static_cast<double>(timeout_ms) * 1e-3;
    for (;;) {
      bool all = true;
      for (const auto& t : tokens) {
        const auto p = drain_owner->poll(t);
        if (p.state == exec::DrainState::Stale || p.state == exec::DrainState::Failed || p.state == exec::DrainState::Missing)
          fail("s3: CPU drain failed epoch {} layer {} publication {}", t.id.epoch, t.id.global_layer, t.id.publication);
        all &= exec::cpu_drained(t, p);
      }
      if (all) break;
      if (st_now_s() >= deadline) fail("s3: CPU drain timeout; source/work area not reusable, workers still alive");
      std::this_thread::yield();
    }
    for (const auto& t : tokens)
      if (!drain_owner->cache_after_sync(t)) fail("s3: CPU drain cache identity changed");
    if (!drain_owner->close_sources_after_sync())
      fail("s3: source drain missing actual per-layer or window GPU receipt; source owner remains live");
    release_p1_after_sync();
  }

  std::string status() const {
    std::string s = sc->describe() + "\n  " + mk->describe();
    if (cfg.tier) s += "\n  " + cfg.tier->status();
    if (cfg.g2_async)
      s += std::format("\n  g2 async: issued {} published {} awaiting boundary {} delayed boundaries {}", refill_issued,
                       refill_published, refill_tickets.size(), refill_pending_windows);
    const MarketStats ms = mk->stats();
    s += std::format("\n  market: landings {} promoted {} victims used {} returned {} rent {:.3g} us/B", ms.landings, ms.promotions, ms.victims_used,
                     ms.victims_returned, ms.rent_per_byte);
    if (cfg.ws_lend) {
      s += std::format("\n  ws_lend: {} lent slots ({:.2f} GB, {}), lends {} reclaims {} (dropped {} copies, {:.1f} ms each), "
                       "fill {} experts {:.2f} GB in {:.2f} s sync", ws_slots, ws_bytes_lent / 1e9, ws_open ? "open" : "closed",
                       ws_lends, ws_reclaims, ws_dropped, ws_reclaims ? 1e3 * ws_reclaim_s / static_cast<double>(ws_reclaims) : 0.0,
                       ws_fill_items, ws_fill_bytes / 1e9, ws_lends ? ws_fill_s / static_cast<double>(ws_lends) : 0.0);
      if (ws_bg_waves > 0)
        s += std::format(" (async {} waves: {} experts {:.2f} GB)", ws_bg_waves, ws_bg_items, ws_bg_bytes / 1e9);
      if (ws_slot_bytes_peak > 0 || ws_slot_lends > 0 || ws_slot_reclaims > 0)
        s += std::format("\n  slot_lend: peak {:.2f} GB (now {:.2f} GB), lends {} reclaims {}",
                         ws_slot_bytes_peak / 1e9, ws_slot_bytes_now / 1e9, ws_slot_lends, ws_slot_reclaims);
    }
    if (cfg.ws_lend && cfg.pre_launch) {
      s += std::format("\n  ws_lend x pre_launch: pre-launched windows cancelled at a reclaim / lend {}, prepared again {}",
                       pre_cancels, pre_redos);
#if defined(VX_ENABLE_TEST_HOOKS)
      s += std::format(", test cycles (VX_TEST_WS_CYCLE) {}", test_ws_cycles);
#endif
    }
    if (avs_switch)
      s += std::format("\n  static fast path at run time: switched on {} times, {} now, {} graph nodes switched", avs_on_count,
                       avs_now ? "on" : "off", avs_nodes.size());
    if (cfg.tier) {  // where the experts are now (S5): VRAM only, RAM only, both, SSD only
      uint64_t nv = 0, nr = 0, nb = 0, ns = 0, bv = 0, br = 0, bb = 0, bs = 0;
      for (int l = 0; l < NL; ++l)
        for (int e = 0; e < E; ++e) {
          const bool v = mk->resident(l, e), r = cfg.tier->in_ram(static_cast<size_t>(l) * E + e);
          const uint64_t b = static_cast<uint64_t>(L[l].blob);
          if (v && r) ++nb, bb += b;
          else if (v) ++nv, bv += b;
          else if (r) ++nr, br += b;
          else ++ns, bs += b;
        }
      s += std::format("\n  experts at the end: VRAM only {} ({:.2f} GB), RAM only {} ({:.2f} GB), both {} ({:.2f} GB), SSD only {} ({:.2f} GB)",
                       nv, bv / 1e9, nr, br / 1e9, nb, bb / 1e9, ns, bs / 1e9);
      if (excl)
        s += std::format("\n  exclusive VRAM/RAM (s3:excl{}): zone {:.1f} experts/window (x{:.1f} the victims popped), write-backs {} in {} batches "
                         "({} refused, {} open)",
                         zero_wb_on ? ", zero-writeback clean-drop" : "",
                         excl_windows ? static_cast<double>(excl_zone_n) / static_cast<double>(excl_windows) : 0.0,
                         cfg.excl_zone, wb_done, wb_batches, wb_refused, wb_open());
    }
    if (cfg.uma_zerocopy)
      s += std::format("\n  UMA zero-copy (VX_UMA_ZEROCOPY): active ({})", cfg.tier ? "S5 tier mapped in-place" : "all experts mapped zero-copy in vram_ptr");
    if (lane) {
      const CpuLaneStats ls = lane->stats();
      bool any_e2_q8_fmt = false;
      bool any_fitq_q8_fmt = false;
      for (const auto& lb : L) {
        const uint32_t bt = static_cast<uint32_t>(kern::lane::base(static_cast<int>(lb.t_gu)));
        if (e2_q8_gu(bt, cfg.cpu.act_q8_nl3, cfg.cpu.act_q8_b32) && e2_q8_dn(lb.t_down)) {
          any_e2_q8_fmt = true;
        }
        if (fitq_q8_layer(bt, lb.t_down, H)) {
          any_fitq_q8_fmt = true;
        }
      }
      const bool act_i8_on = cpu::is_x86_simd(lane->isa()) &&
                             ((cfg.cpu.act_q8 && any_e2_q8_fmt) || (cfg.cpu.act_q8_fitq && any_fitq_q8_fmt));
      const char* act_str = act_i8_on ? "int8" : "fp32";
      s += std::format("\n  {} (act={}): chunks {} skipped {} items summed {} late writes {} busy {:.1f} ms",
                       lane->describe(), act_str, ls.chunks, ls.skipped, ls.items_summed, ls.late_writes, ls.busy_us * 1e-3);
      s += std::format("\n  cpu lane paths: int8 {} R4 {} down copy {} of {} computed", ls.q8_chunks, ls.r4_chunks, ls.cc_chunks, ls.chunks);
      if (ls.numa_local_chunks > 0 || ls.numa_steal_chunks > 0)
        s += std::format("; NUMA local {} steal {}", ls.numa_local_chunks, ls.numa_steal_chunks);
      {  // real chunk time (all rows) of the most used gate/up type, and the item sum (EWMA, us)
        int tb = 0;
        for (int t = 1; t < 64; ++t)
          if (ls.chunk_n[t] > ls.chunk_n[tb]) tb = t;
        s += std::format("; chunk {:.1f} us per row / {:.1f} us real, item sum {:.1f} us{}", ls.chunk_us[tb], ls.chunk_rt_us[tb], ls.sum_us,
                         cfg.cpu.wake ? ", wake at window open" : "");
      }
      if (D.dq)
        s += std::format("\n  cpu lane tail-defer queue: chunks {} skipped (cancelled) {} cells summed {} busy {:.1f} ms",
                         ls.dq_chunks, ls.dq_skipped, ls.dq_items, ls.dq_busy_us * 1e-3);
      if (!host_pin_note.empty()) s += "; " + host_pin_note;
      if (ls.mperf > 0) {  // effective clock of the lane cores over the run (RDPRU APERF / MPERF x P0)
        const double p0 = st_p0_mhz(), r = ls.aperf / ls.mperf;
        s += p0 > 0 ? std::format("; lane cores {:.0f} MHz effective (APERF/MPERF {:.3f} x P0 {:.0f}; workers {:.3f}-{:.3f})", r * p0, r, p0, ls.ratio_min, ls.ratio_max)
                    : std::format("; lane cores APERF/MPERF {:.3f} (workers {:.3f}-{:.3f})", r, ls.ratio_min, ls.ratio_max);
      }
      if (pool) s += "; RAM pool at the end by node " + st_nodes_str(st_page_nodes(pool, pool_size));
    }
    if (acc.shadow_tail_windows || acc.shadow_upgrade_windows || acc.shadow_gated_45us || acc.shadow_gated_util)
      s += std::format("\n  shadow compensation (Lag-0, 8-guardrail): tail_recov_win {} upgrade_win {} gated_45us {} gated_util {} "
                       "(margin {:.0f} us, util_cap {:.2f}, tier={})",
                       acc.shadow_tail_windows, acc.shadow_upgrade_windows, acc.shadow_gated_45us, acc.shadow_gated_util,
                       cfg.shadow_margin_us, cfg.shadow_util_cap, cfg.tier ? 1 : 0);
    if (acc.windows > 0 && acc.window_us > 0.0 && (cfg.roofline_floor_ms > 0.0 || cfg.tier)) {
      const bool has_dec = dec_acc.windows > 0 && dec_acc.window_us > 0.0;
      const uint64_t n_win = has_dec ? dec_acc.windows : acc.windows;
      const double mean_win_ms = ((has_dec ? dec_acc.window_us : acc.window_us) / static_cast<double>(n_win)) * 1e-3;
      const double raw_ewma_us = has_dec ? dec_acc.ewma_us : window_ewma_us;
      const double ewma_win_ms = (raw_ewma_us > 0.0 ? raw_ewma_us * 1e-3 : mean_win_ms);
      double eff_floor_ms = cfg.roofline_floor_ms;
      double causal_3tier_ms = 0.0;
      double ewma_causal_3tier_ms = 0.0;
      double meas_ssd_gbs = 0.0;
      if (cfg.tier) {
        const tier::TierStats ts = cfg.tier->stats();
        const double raw_tier_gbs = std::max(0.1, cfg.tier->ssd_gbs());
        meas_ssd_gbs = (has_dec && dec_acc.ssd_meter_busy_s >= 0.25 && dec_acc.ssd_meter_bytes > 0)
                           ? std::max(0.1, static_cast<double>(dec_acc.ssd_meter_bytes) / (dec_acc.ssd_meter_busy_s * 1e9))
                           : raw_tier_gbs;
        const double ssd_b_win =
            has_dec ? ((dec_acc.ssd_phys_bytes > 0.0 ? dec_acc.ssd_phys_bytes
                                                     : static_cast<double>(dec_acc.ssd_demand_bytes)) /
                       static_cast<double>(n_win))
                    : (ts.windows > 0 ? static_cast<double>(ts.demand_bytes) / static_cast<double>(ts.windows) : 0.0);
        const double gate_l_win = has_dec
                                      ? (static_cast<double>(dec_acc.ssd_gate_layers) / static_cast<double>(n_win))
                                      : (ts.windows > 0 ? static_cast<double>(ts.gate_layers) / static_cast<double>(ts.windows) : 0.0);
        const double avg_blob_b = (NL > 0 && E > 0 && prepared_total_experts > 0)
                                      ? (static_cast<double>(prepared_total_experts) /
                                         static_cast<double>(static_cast<uint64_t>(NL) * static_cast<uint64_t>(E)))
                                      : 0.0;
        const double misses_win = static_cast<double>(has_dec ? dec_acc.misses : acc.misses) / static_cast<double>(n_win);
        const double bw_hbm = std::max(1.0, cfg.roofline_bw_hbm_gbs);
        const double bw_cpu = std::max(1.0, cfg.roofline_bw_cpu_gbs);
        const double link_gbs = std::max(0.5, link_Bpus * 1e-3);
        const double ssd_floor_ms = ssd_b_win / (meas_ssd_gbs * 1e6);
        const double meas_ram_floor_ms = (misses_win * avg_blob_b) / ((bw_cpu + link_gbs) * 1e6);
        eff_floor_ms = std::max({cfg.roofline_vram_ms, meas_ram_floor_ms, ssd_floor_ms});
        const double t_dense_ms = cfg.roofline_dense_ms > 0.0 ? cfg.roofline_dense_ms : cfg.roofline_vram_ms;
        const double t_vram_exp_ms = cfg.roofline_vram_exp_ms;
        auto eval_causal_3tier = [&](double m_w, double sb_w, double gl_w) -> double {
          const double f_s = NL > 0 ? std::clamp(gl_w / static_cast<double>(NL), 0.0, 1.0) : 0.0;
          const double mb_w = m_w * avg_blob_b;
          const double rb_w = std::max(0.0, mb_w - sb_w);
          const double sf_ms = sb_w / (meas_ssd_gbs * 1e6);
          const double shop_ms = sf_ms + sb_w / (link_gbs * 1e6) + sb_w / (bw_hbm * 1e6);
          const double t_ssd_l = f_s > 0.0
              ? std::max({f_s * t_vram_exp_ms,
                          (f_s * rb_w + sb_w) / ((bw_cpu + link_gbs) * 1e6),
                          shop_ms})
              : 0.0;
          const double t_ram_l = std::max((1.0 - f_s) * t_vram_exp_ms,
                                          ((1.0 - f_s) * rb_w) / ((bw_cpu + link_gbs) * 1e6));
          return t_dense_ms + t_ssd_l + t_ram_l;
        };
        if (has_dec && dec_acc.causal_sum_ms > 0.0) {
          causal_3tier_ms = dec_acc.causal_sum_ms / static_cast<double>(n_win);
          ewma_causal_3tier_ms = dec_acc.ewma_causal_ms > 0.0 ? dec_acc.ewma_causal_ms : causal_3tier_ms;
        } else {
          causal_3tier_ms = eval_causal_3tier(misses_win, ssd_b_win, gate_l_win);
          ewma_causal_3tier_ms = has_dec
                                     ? eval_causal_3tier(dec_acc.ewma_misses, dec_acc.ewma_ssd_bytes, dec_acc.ewma_ssd_layers)
                                     : causal_3tier_ms;
        }
      }
      const double roofline_pct = eff_floor_ms > 0.0
          ? std::clamp(100.0 * eff_floor_ms / std::max(eff_floor_ms, mean_win_ms), 0.0, 100.0)
          : 0.0;
      const double pred_ms = sc ? sc->pred_win_ms() : 0.0;
      const uint64_t replans = sc ? sc->replan_count() : 0;
      if (cfg.tier && causal_3tier_ms > 0.0) {
        const double causal_pct = std::clamp(100.0 * causal_3tier_ms / std::max(causal_3tier_ms, mean_win_ms), 0.0, 100.0);
        const double ewma_ref_ms = ewma_causal_3tier_ms > 0.0 ? ewma_causal_3tier_ms : causal_3tier_ms;
        const double ewma_causal_pct = std::clamp(100.0 * ewma_ref_ms / std::max(ewma_ref_ms, ewma_win_ms), 0.0, 100.0);
        s += std::format("\n  roofline: floor {:.2f} ms (3-tier causal {:.2f} ms, ssd {:.2f} GB/s), pred {:.2f} ms, measured window {:.2f} ms (ewma {:.2f} ms), roofline_pct {:.1f} % (causal_pct {:.1f} %, ewma_causal_pct {:.1f} %), replan_count {}",
                         eff_floor_ms, causal_3tier_ms, meas_ssd_gbs, pred_ms, mean_win_ms, ewma_win_ms, roofline_pct, causal_pct, ewma_causal_pct, replans);
      } else {
        s += pred_ms > 0.0
                 ? std::format("\n  roofline: floor {:.2f} ms, pred {:.2f} ms, measured window {:.2f} ms (ewma {:.2f} ms), roofline_pct {:.1f} %, replan_count {}",
                               eff_floor_ms, pred_ms, mean_win_ms, ewma_win_ms, roofline_pct, replans)
                 : std::format("\n  roofline: floor {:.2f} ms, measured window {:.2f} ms (ewma {:.2f} ms), roofline_pct {:.1f} %",
                               eff_floor_ms, mean_win_ms, ewma_win_ms, roofline_pct);
      }
    }
    return s;
  }
};

void restore_host_thread_affinity() {
#if defined(__linux__)
  cpu_set_t cur;
  CPU_ZERO(&cur);
  bool ok = false;
  MoeStage::Impl::pin_init_state(cur, ok, true);
#endif
}

MoeStage::MoeStage(const StageConfig& cfg, std::vector<LayerBind> layers, int device)
    : impl_(std::make_shared<Impl>(cfg, std::move(layers), device)) {}
MoeStage::~MoeStage() = default;
void MoeStage::place(const std::vector<double>& popularity, double link_gbs, uint64_t) {
  impl_->placement_ready = false;
  impl_->prepare(popularity, link_gbs);
  impl_->seal_local_plan();
  impl_->load();
  impl_->placement_ready = true;
}
void MoeStage::prepare(const std::vector<double>& popularity, double link_gbs, uint64_t) {
  VX_CK(cudaSetDevice(impl_->device));
  impl_->prepare(popularity, link_gbs);
}
MoeStage::PreparedPlacement MoeStage::prepared_placement() const {
  if (!impl_->plan_prepared) fail("s3: actual placement is not prepared");
  return impl_->prepared;
}
void MoeStage::seal_local() {
  const auto& c = impl_->cfg;
  if (c.q2_rank >= 0 || (c.tail_rank >= 0 && (c.tail_mode == 0 || c.tail_where != 0)))
    fail("s3: prepared fixed policy requires its common parent");
  VX_CK(cudaSetDevice(impl_->device));
  impl_->seal_local_plan();
}
void MoeStage::seal(const loss::ProtectedMask& parent, const loss::StagePlanRecord& record) {
  VX_CK(cudaSetDevice(impl_->device));
  impl_->seal(parent, record);
}
void MoeStage::load() {
  VX_CK(cudaSetDevice(impl_->device));
  impl_->load();
  impl_->placement_ready = true;
}
MoeStage::Q2LiveSet MoeStage::q2_live_set() const {
  return {impl_->q2_live_words, impl_->q2_live_epoch, impl_->D.q2_live};
}

MoeStage::FixedLossBinding MoeStage::fixed_loss_binding() const {
  FixedLossBinding b;
  const auto& s = *impl_;
  if (!s.placement_ready) return b;
  b.q2_mask = s.q2_mask.get();
  b.protected_mask = s.protected_mask.get();
  b.q2_targets = s.D.q2_targets;
  b.protected_at_plan = s.D.protected_at_plan;
  b.global_layer_begin = s.D.global_layer_begin;
  b.layers = s.D.NL;
  b.experts = s.D.E;
  b.q2_rank = s.D.q2_rank;
  b.tail_rank = s.D.tail_rank;
  b.tail_mode = s.D.tail_mode;
  b.tail_where = s.D.tail_where;
  if (b.global_layer_begin != s.cfg.global_layer_begin || b.layers != s.NL || b.experts != s.E ||
      b.global_layer_begin < 0 || b.layers <= 0 || b.experts <= 0 ||
      b.q2_rank != s.cfg.q2_rank || b.tail_rank != s.cfg.tail_rank ||
      b.tail_mode != s.cfg.tail_mode || b.tail_where != s.cfg.tail_where)
    return b;
  // This certifies fixed masks only. Dynamic pruning policies cannot present a fixed-loss certificate (except tail_depth with gate_elide).
  if ((!s.cfg.gate_elide && s.cfg.tail_depth >= 0) || s.cfg.union_cap >= 0 || s.cfg.mass_k > 0.f || s.cfg.route_tau > 0.f) return b;
  // It does not lift request/window-tail or cache-route tier policy guards unless VX_S5_WINDOW_TAIL enables window tail.
  const char* s_wt = std::getenv("VX_S5_WINDOW_TAIL");
  const int wt_val = (s_wt && *s_wt) ? std::atoi(s_wt) : 0;
  const bool allow_wt =
      wt_val >= 1 && (wt_val == 1 ? b.tail_rank >= 7 : b.tail_rank >= wt_val) && b.tail_mode == 2 && b.tail_where == 0;
  if (b.tail_rank >= 0 && ((b.tail_mode != 0 && !allow_wt) || b.tail_where != 0)) return b;
  const bool need_q2 = b.q2_rank >= 0, need_protected = b.tail_rank >= 0 && b.tail_mode == 0;
  if ((!need_q2 && (b.q2_mask || s.q2_words || b.q2_targets.words)) ||
      (!need_protected && (b.protected_mask || s.protected_words || b.protected_at_plan.words)))
    return b;
  if (!need_q2 && !need_protected) { b.ready = true; return b; }
  b.identity = &s.cfg.loss_identity;  // never the caller's pre-placement seed
  if (!s.cfg.loss_sha256) return b;
  try { b.identity->validate(); } catch (const std::invalid_argument&) { return b; }
  if (b.identity->experts != b.experts || b.layers > b.identity->model_layers ||
      b.global_layer_begin > b.identity->model_layers - b.layers)
    return b;
  const auto sealed_slice = [&](const auto* mask, auto view, const uint32_t* owned) {
    if (!mask || !owned || view.words != owned ||
        std::find(s.dallocs.begin(), s.dallocs.end(), static_cast<const void*>(owned)) == s.dallocs.end())
      return false;
    const auto host = mask->view();
    return mask->identity() == *b.identity && host.words &&
        host.first_layer == b.global_layer_begin && host.layers == b.layers && host.experts == b.experts &&
        view.first_layer == host.first_layer && view.layers == host.layers && view.experts == host.experts &&
        mask->words().size() == static_cast<size_t>(b.layers) * ((static_cast<size_t>(b.experts) + 31) / 32) &&
        loss::is_sha256(mask->sha256()) && loss::is_sha256(mask->parent_sha256());
  };
  if (need_q2 && (!sealed_slice(b.q2_mask, b.q2_targets, s.q2_words) ||
                 b.q2_mask->parent_sha256() != s.cfg.q2_payload_sha256))
    return b;
  if (need_protected) {
    if (!sealed_slice(b.protected_mask, b.protected_at_plan, s.protected_words)) return b;
    const bool whole = b.global_layer_begin == 0 && b.layers == b.identity->model_layers;
    if (!whole || s.cfg.protected_parent) {
      const auto& parent = s.cfg.protected_parent;
      if (!parent || !(parent->identity() == *b.identity) || parent->first_layer() != 0 ||
          parent->layers() != b.identity->model_layers || parent->sha256() != b.protected_mask->parent_sha256())
        return b;
    } else if (b.protected_mask->parent_sha256() != b.protected_mask->sha256()) {
      return b;
    }
  }
  if (need_q2 && need_protected && s.q2_words == s.protected_words) return b;
  b.ready = true;
  return b;
}
void MoeStage::window_begin(cudaStream_t st) { impl_->window_begin(st); }
void MoeStage::attn_begin(int l, int R, cudaStream_t st, const DeviceView& v) { impl_->attn_begin(l, R, st, v); }
void MoeStage::ffn_mixed(int l, int R, cudaStream_t st, const DeviceView& v) { impl_->ffn_mixed(l, R, st, v); }
void MoeStage::plan(int l, int R, cudaStream_t st, const DeviceView& v) { impl_->plan(l, R, st, v); }
bool MoeStage::can_route_plan() const { return impl_->can_route_plan(); }
bool MoeStage::route_plan(int l, int R, cudaStream_t st, const DeviceView& v, const RouteArgs& ra) {
  return impl_->route_plan(l, R, st, v, ra);
}
void MoeStage::pull(int l, cudaStream_t st) { impl_->pull(l, st); }
cudaStream_t MoeStage::pull_begin(int l, cudaStream_t st) { return impl_->pull_begin(l, st); }
bool MoeStage::pull_async() const { return impl_->cfg.pull_async; }
bool MoeStage::all_vram_static() const { return impl_->all_vram_static_fast(); }
const uint64_t* MoeStage::static_vram_ptr_fast() const {
  const auto& im = *impl_;
  if (!im.static_at_load() || im.cfg.tier || im.cfg.tail_rank >= 0 || im.cfg.tail_depth >= 0 ||
      im.cfg.union_cap >= 0 || !im.cfg.layer_topk.empty() || im.cfg.pull_async ||
      im.D.topk || im.D.drain_records || im.D.tier_error_device)
    return nullptr;
  return im.D.vram_ptr;
}
bool MoeStage::register_graph_nodes(cudaGraph_t g, cudaGraphExec_t ge) { return impl_->register_graph_nodes(g, ge); }
uint32_t* MoeStage::window_open_dev() const {
  return (impl_->lane && impl_->sh_dev) ? &reinterpret_cast<GlobalWords*>(impl_->sh_dev)->window_open : nullptr;
}
void MoeStage::set_defer_cpu_open(bool on, uint32_t* next_wo, bool handoff) {
  impl_->defer_cpu_open = on;
  impl_->next_window_open_dev = next_wo;
  impl_->s7_cpu_handoff = handoff;
}
void MoeStage::open_cpu_window() { impl_->open_cpu_window(); }
void MoeStage::close_cpu_window() { impl_->close_cpu_window(); }
void MoeStage::async_after_begin(uint32_t done_epoch, double window_us) { impl_->async_after_begin(done_epoch, window_us); }
void MoeStage::wait_async_after() const { impl_->wait_async_after(); }
bool MoeStage::shared_async() const { return impl_->cfg.shared_async; }
int MoeStage::shared_at() const { return impl_->cfg.shared_at; }
void MoeStage::join(int l, int R, cudaStream_t st, const DeviceView& v) { impl_->join(l, R, st, v); }
void MoeStage::shared_begin(int l, cudaStream_t st) { impl_->shared_begin(l, st); }
void MoeStage::layer_end(int l, cudaStream_t st) { impl_->layer_end(l, st); }
MoeStage::Placement MoeStage::placement() const {
  Placement p;
  p.vram_ptr = impl_->D.vram_ptr;
  p.host_ptr = const_cast<uint64_t*>(impl_->D.host_ptr);
  p.pool = impl_->pool;
  p.pool_dev = impl_->pool_dev;
  p.pool_bytes = impl_->pool_size;
  if (!impl_->pool && !impl_->pool_fallback_chunks.empty()) {
    p.host_blobs.resize(impl_->hex.size(), nullptr);
    for (size_t i = 0; i < impl_->hex.size(); ++i) p.host_blobs[i] = impl_->hex[i].blob;
  }
  return p;
}
void MoeStage::hold(bool on) {
  impl_->pre_quiesce();
  const int prev = impl_->held;
  impl_->held = std::max(0, impl_->held + (on ? 1 : -1));
  if (prev == 0 && impl_->held > 0 && impl_->pre.live && !impl_->pre_cancelled) {
    impl_->pre_cancel_window();
    if (impl_->pre_cancelled) {
      if (impl_->mk) impl_->mk->take_pending_patches();
      impl_->upload_full_table();
      impl_->release_p1_after_sync();
      if (impl_->drain_owner) impl_->drain_owner->abort_unlaunched_sources();
      impl_->pre_redo_window();
    }
  }
}
bool MoeStage::ws_lend_enabled() const { return impl_->cfg.ws_lend; }
void MoeStage::ws_lend(const std::vector<std::pair<void*, size_t>>& regions, const std::vector<std::pair<int, int>>& hints) {
  impl_->wait_async_after();
  impl_->ws_lend(regions, hints);
}
void MoeStage::warm_from_prefill(const std::vector<uint64_t>& route_counts) {
  impl_->wait_async_after();
  impl_->warm_from_prefill(route_counts);
}
void MoeStage::ws_set_slot_regions(const std::vector<std::pair<void*, size_t>>& regions, bool allow_open_now) {
  impl_->wait_async_after();
  impl_->ws_set_slot_regions(regions, allow_open_now);
}
uint64_t MoeStage::ws_slot_lent_bytes() const { return impl_->ws_slot_bytes_now; }
void MoeStage::ws_reclaim() {
  impl_->ws_reclaim();
}
void MoeStage::ws_uncarve() {
  impl_->ws_uncarve();
}
void MoeStage::window_tail(cudaStream_t st, const void* hdr) { impl_->window_tail(st, hdr); }
void MoeStage::window_end(cudaStream_t st) { impl_->window_end(st); }
void MoeStage::before_launch(uint32_t epoch, int rows) {
  impl_->wait_async_after();
  if (impl_->pre.live && Impl::vx_s7_opt_on()) {
    impl_->pre_join(epoch);
    if (impl_->sc && rows > 0) {
      impl_->sc->set_rows(rows);
      if (impl_->ctl) impl_->ctl->params = impl_->sc->params();
    }
    return;
  }
  if (impl_->all_vram_static_fast()) {
    impl_->acc.cells += static_cast<uint64_t>(std::max(0, rows)) * static_cast<uint64_t>(impl_->NL * impl_->NU);
    return;
  }
  if (impl_->sc && rows > 0) impl_->sc->set_rows(rows);  // split_model: the window's row bucket (no-op when off)
  impl_->before_launch(epoch);
}
void MoeStage::after_sync(uint32_t epoch, double window_us) { impl_->after_sync(epoch, window_us); }
void MoeStage::flush_deferred() { impl_->flush_deferred(); }
void MoeStage::quiesce_for_unload() noexcept { impl_->quiesce_for_unload(); }
bool MoeStage::pre_launch() const { return impl_->pre_launch_on(); }
void MoeStage::pre_begin(uint32_t epoch) {
  impl_->pre_begin(epoch);
  impl_->test_ws_cycle();  // optional workspace-cycle test hook
}
bool MoeStage::pre_after() const { return impl_->pre_after_on(); }
void MoeStage::pre_begin_after(uint32_t epoch, uint32_t done_epoch, double window_us) {
  impl_->pre_begin_after(epoch, done_epoch, window_us);
  impl_->test_ws_cycle();  // optional workspace-cycle test hook
}
void MoeStage::pre_join(uint32_t epoch) { impl_->pre_join(epoch); }
void MoeStage::sleep(bool on) {
  std::atomic_ref<uint32_t>(View{impl_->sh_host, impl_->lay}.g()->sleep).store(on ? 1u : 0u, std::memory_order_release);
}
exec::LayerDrainSource MoeStage::layer_drain_source() const {
  return impl_->drain_owner ? impl_->drain_owner->source() : exec::LayerDrainSource{};
}
exec::LayerSourceEndpoint MoeStage::layer_source_endpoint() const {
  return impl_->drain_owner ? impl_->drain_owner->source_endpoint() : exec::LayerSourceEndpoint{};
}
std::shared_ptr<void> MoeStage::layer_drain_lifetime() const {
  if (!impl_->drain_owner) return {};
  return {impl_, impl_->drain_owner.get()};
}
exec::LayerDrainIdentity MoeStage::layer_drain_identity() const {
  return impl_->drain_owner ? impl_->drain_owner->identity() : exec::LayerDrainIdentity{};
}
exec::DrainState MoeStage::poll_side() const {
  impl_->pre_quiesce();
  const cudaError_t result = cudaStreamQuery(impl_->side);
  if (result == cudaErrorNotReady) return exec::DrainState::Pending;
  VX_CK(result);
  for (cudaStream_t st : {impl_->refill, impl_->ws_bg_stream, impl_->pull_st, impl_->pred_st, impl_->def_st}) {
    if (!st) continue;
    const cudaError_t q = cudaStreamQuery(st);
    if (q == cudaErrorNotReady) return exec::DrainState::Pending;
    VX_CK(q);
  }
  if (!impl_->wb_q.empty()) {  // s3:excl write-backs end here too (the tier's drain snapshot counts them)
    impl_->poll_writeback(false);
    if (!impl_->wb_q.empty()) return exec::DrainState::Pending;
  }
  return exec::DrainState::Complete;
}
void MoeStage::drain_cpu_after_sync(uint32_t timeout_ms) { impl_->drain_cpu_after_sync(timeout_ms); }
void MoeStage::stop_lane() {
  impl_->pre_stop();
  if (impl_->lane) impl_->lane->stop();
}
std::string MoeStage::load_report() const {
  std::string s = impl_->note + "\n  " + impl_->mk->describe();
  if (impl_->cfg.tier) s += "\n  " + impl_->cfg.tier->describe();
  if (impl_->lane) s += "\n  " + impl_->lane->describe();
  static const char* kPred[] = {"off", "plain", "mean-gate", "learned"};
  // S3 execution path mode (adaptive timing-driven CPU/GPU split vs. reproducible fixed split), distinct from kernel precision mode
  s += std::format("\n  predictor {}{}{}, policy {}, S3 paths {}", kPred[static_cast<int>(impl_->cfg.pred)], impl_->learned ? " (file)" : "",
                   impl_->cfg.pred0 ? " + attention-time" : "", split_policy_name(impl_->cfg.sched.policy),
                   impl_->cfg.reproducible ? "reproducible (fixed split)" : "timing-dependent (dynamic split)");
  s += std::format("\n  stage device memory {:.3f} GB + expert arenas {:.2f} GB, shared region {:.1f} MB", impl_->dev_bytes / 1e9,
                   impl_->arena_bytes / 1e9, impl_->lay.total / 1e6);
  if (impl_->cfg.g2_async) s += "\n  g2_async=1: fixed RAM, one batch, Ready publication at the next window boundary";
  s += std::format("\n  pull_async={} (demand pulls + pulled cells on the pull stream, joined before the join), shared_async={} shared_at={}",
                   impl_->cfg.pull_async ? 1 : 0, impl_->cfg.shared_async ? 1 : 0, impl_->cfg.shared_at);
  const int a6r = impl_->cfg.a6 & ((impl_->cfg.tier || impl_->cfg.p1_rank >= 0) ? 102 : 127);
  s += std::format("\n  a6={} (route + plan in one launch {}, join + fallback + assemble in one launch {}, window begin one round trip {}, "
                   "two-barrier top-k {}, lean route + plan for Tree windows {}, batched host-mapped copies {}, band-ordered miss split {})", impl_->cfg.a6,
                   (a6r & 1) ? "on" : "off", (a6r & 2) ? "on" : "off", (a6r & 4) ? "on" : "off", (a6r & 9) == 9 ? "on" : "off",
                   (a6r & 17) == 17 ? "on" : "off", (a6r & 32) && (a6r & 3) ? "on" : "off", (a6r & 64) ? "on" : "off");
  s += "\n  fixed-loss schema=1 policy_order=1 rank_base=0" + impl_->q2_note;
  if (impl_->protected_mask || impl_->q2_mask) {
    const auto& id = impl_->cfg.loss_identity;
    s += std::format("\n  plan {} format {} model(NL={},E={}) placement_budget_bytes={} MTP={} workspace={} KV={}",
        id.plan_sha256, id.format_table_sha256, id.model_layers, id.experts, id.placement_budget_bytes,
        id.mtp_bytes, id.workspace_bytes, id.kv_bytes);
    for (size_t i = 0; i < id.model_shard_sha256.size(); ++i)
      s += std::format("\n  model_shard[{}] {}", i, id.model_shard_sha256[i]);
  }
  const auto source = layer_source_endpoint();
  const char* source_state = !impl_->cfg.tier_active ? "off" :
      source.context && source.publish && source.readers_done && source.quiescent ? "configured" : "unavailable";
  s += std::format("\n  tier source endpoint={}; padding count=unavailable", source_state);
  return s;
}
std::string MoeStage::status() const {
  impl_->pre_quiesce();
  return impl_->status();
}
StageReport MoeStage::report() const {
  impl_->pre_quiesce();
  StageReport r = impl_->acc;
  r.a6_lean_captured = impl_->a6_lean_captured;
  r.a6_generic_captured = impl_->a6_generic_captured;
  r.a6_lean_prune_captured = impl_->a6_lean_prune_captured;
  return r;
}
void MoeStage::reset_report() {
  impl_->flush_deferred();
  impl_->acc = {};
  impl_->dec_acc = {};
  impl_->window_ewma_us = 0.0;
  impl_->rep->cnt_bad = 0;
  if (impl_->lane) impl_->lane->reset_stats(), impl_->cpu_busy_last = 0;
  if (impl_->cfg.tier) {
    const tier::TierStats ts_now = impl_->cfg.tier->stats();
    impl_->tier_last_demand_bytes = ts_now.demand_bytes;
    impl_->tier_last_demand_errors = ts_now.demand_errors;
    impl_->tier_last_gate_layers = ts_now.gate_layers;
    impl_->tier_last_meter_bytes = ts_now.meter_bytes;
    impl_->tier_last_bg_bytes = ts_now.bg_bytes;
    impl_->tier_last_meter_busy_s = ts_now.meter_busy_s;
    impl_->tier_last_memcpy_us = ts_now.memcpy_us;
  }
}
void MoeStage::abort_window(cudaStream_t main_st, bool victims_untouched) noexcept {
  impl_->abort_window(main_st, victims_untouched);
}
void MoeStage::set_prefill_window(bool on) { impl_->prefill_window = on; }
uint64_t MoeStage::vram_bytes() const {
  return impl_->arena_bytes + impl_->dev_bytes + (impl_->mk && impl_->mk->lent_open() ? impl_->mk->lent_bytes() : 0);
}
std::string MoeStage::grow_after_capture() {
  VX_CK(cudaSetDevice(impl_->device));  // a pipeline stage's S2 attach may leave another card current
  return impl_->grow_after_capture();
}
void MoeStage::note_dflash2_allocated() { impl_->dflash2_allocated = true; }
const uint8_t* MoeStage::layer_topk_device() const { return impl_->D.topk; }
SsdRegime MoeStage::regime() const {
  const auto& s = *impl_;
  SsdRegime r;
  r.stage = s.placement_ready;
  r.tier = s.cfg.tier != nullptr;
  r.excl = s.excl;
  r.live_skip = s.cfg.gate_elide && s.cfg.q2_live >= 0;
  r.expert_gb = static_cast<double>(s.prepared_total_experts) / 1e9;
  r.vram_gb = static_cast<double>(s.vram_expert_bytes) / 1e9;
  r.l2_gb = r.tier ? static_cast<double>(s.cfg.tier->l2_bytes() + s.cfg.tier->os_standby_l2_bytes()) / 1e9 : 0.0;
  // Note: s.ram_expert_bytes (from ExpertTier::ram_bytes()) already includes explicit unpinned l2_bytes();
  // add only os_standby_l2_bytes() here so explicit L2 is never double-counted.
  const uint64_t os_l2_bytes = r.tier ? s.cfg.tier->os_standby_l2_bytes() : 0ull;
  r.ram_gb = static_cast<double>(s.ram_expert_bytes + os_l2_bytes) / 1e9;
  // Without exclusive VRAM/RAM partitioning, VRAM residents duplicate RAM residents so unique capacity equals RAM alone
  const double unique = !r.tier ? r.expert_gb : r.excl ? r.vram_gb + r.ram_gb - static_cast<double>(s.excl_seed_bytes) / 1e9 : r.ram_gb;
  r.unique_gb = std::min(r.expert_gb, unique);
  r.ssd_only = r.expert_gb > 0 ? std::max(0.0, 1.0 - r.unique_gb / r.expert_gb) : 0.0;
  r.ssd_gbs = r.tier ? s.cfg.tier->ssd_gbs() : 0.0;
  return r;
}
uint64_t MoeStage::ram_bytes() const { return impl_->ram_expert_bytes + impl_->r4_size + impl_->cc_size + impl_->lay.total; }
double MoeStage::pred_win_ms() const { return impl_->sc ? impl_->sc->pred_win_ms() : impl_->cfg.sched.pred_win_ms; }
uint64_t MoeStage::tier_gate_err_count() const {
  if (!impl_->cfg.tier) return 0;
  const uint64_t ge = impl_->cfg.tier->gate_host() ? static_cast<uint64_t>(impl_->cfg.tier->gate_host()->w.err) : 0;
  const uint64_t de = impl_->cfg.tier->stats().demand_errors;
  const uint64_t win_de = de > impl_->tier_last_demand_errors ? (de - impl_->tier_last_demand_errors) : 0;
  return ge + win_de;
}
void MoeStage::set_conv_rows(std::vector<std::pair<int, double>> r) { impl_->conv_rows = std::move(r); }
void MoeStage::set_window_mode(int requests, int engines) { impl_->win_single = requests <= 1 && engines <= 1; }
void MoeStage::set_force(PathForce f, double take_prob) {
  impl_->cfg.force = f;
  impl_->cfg.force_take_prob = take_prob;
}
void MoeStage::set_gate_dev(const tier::GateDev& g) {
  impl_->gate_dev = g;
  impl_->gate_dev_bound = true;
}
bool MoeStage::async_gate_active() const {
  return impl_->async_gate_on && impl_->gate_dev_bound && impl_->D.ssd_pend != nullptr;
}
tier::GatePendingLayer* MoeStage::ssd_pend_device() const {
  return impl_->D.ssd_pend;
}

