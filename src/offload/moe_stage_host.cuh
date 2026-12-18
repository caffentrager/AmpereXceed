// =====================================================================================================================
// MODULE MAP & CONTRIBUTOR GUIDE: src/offload/moe_stage_host.cuh (S3 MoE Offloading Stage - Host Orchestration)
// =====================================================================================================================
// This header implements the host-side methods of `vx::offload::MoeStage::Impl` and `vx::offload::MoeStage`, included
// by `src/offload/moe_stage_gpu.cuh` inside the engine translation unit (`src/gpu/engine.cu`).
// To keep the host orchestration modular while preserving an identical C++/CUDA token sequence for `nvcc`, this file
// is partitioned into two in-place sub-headers around the core device/tier setup and CUDA Graph capture hooks:
//
//   1. `src/offload/moe_stage_numa.cuh`      : Host 2 MB THP pool allocation (`st_pool_alloc`), Linux NUMA page/thread
//                                              binding (`st_prefer_node`, `ScopedStageNuma`), `MoeStage::Impl` data
//                                              members (including the 2 MB THP shared-host arena `sh_host`), worker
//                                              affinity registry, and geometry builders (`build_geometry`).
//   2. `src/offload/moe_stage_host.cuh` (here): Device buffer & 2 MB THP `sh_host` allocation (`alloc_device`), initial
//                                              expert placement (`prepare`, `seal`, `load`, `place_tier`), workspace
//                                              lending (`ws_carve`, `ws_lend`, `ws_reclaim`), CUDA Graph capture hooks
//                                              (`window_begin`, `attn_begin`, `predict*`, `plan`, `pull`, `join`,
//                                              `window_tail`, `window_end`), G2 async refills (`poll_refill`,
//                                              `launch_refill`), and exclusive-cache write-backs (`excl_writeback`).
//   3. `src/offload/moe_stage_window.cuh`    : Per-window runtime lifecycle (`open_cpu_window` with `futex` /
//                                              `WakeByAddressAll`, `close_cpu_window`, `before_launch`, `after_sync`,
//                                              `flush_deferred`, `pre_loop` async pre-launch helper), lossy Q2/P1
//                                              plan finalization, binary audit logging (`slog_*`), and outer `MoeStage`
//                                              forwarding methods.
// =====================================================================================================================
// MoeStage::Impl (host side): load-time placement, the pinned RAM pool, R4 copies, the CPU lane, the capture-time hooks
// and the window cog around each step. Included by offload/moe_stage_gpu.cuh (same translation unit as the kernels).
#include "tier/expert_tier.h"  // S5 expert tier (host side)
#include "plan/loss_identity.h"  // S1 pure-host canonical identity producer
#include "plan/vram_budget.h"
#include "offload/expert_accept.h"  // load-time format check of the run-time paths
#include "platform/ram_probe.h"
#include <cctype>
#include <cerrno>
#include <condition_variable>
#include <mutex>
#if defined(__linux__)
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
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

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <mutex>

namespace vx::offload {
#include "offload/moe_stage_numa.cuh"

  void alloc_device() {
    const int snode = stage_numa_node();
    const int sh_node = snode >= 0 ? snode : (!cfg.cpu.p_cpus.empty() ? cfg.cpu.p_cpus.front().numa_node : -1);
#if defined(__linux__)
    ScopedStageNuma stage_numa_guard(sh_node, cfg.cpu.p_cpus);
#else
    (void)sh_node;
#endif
    lay.init(H, NC, MR);
#if defined(__linux__)
    sh_alloc_size = (lay.total + (2u << 20) - 1) / (2u << 20) * (2u << 20);
    sh_host = static_cast<uint8_t*>(st_pool_alloc(sh_alloc_size));
    if (sh_node >= 0) (void)st_prefer_node(sh_host, sh_alloc_size, sh_node);
    std::memset(sh_host, 0, sh_alloc_size);
    if (sh_node >= 0) (void)st_move_to_node(sh_host, sh_alloc_size, sh_node);
    if (cudaHostRegister(sh_host, sh_alloc_size, cudaHostRegisterMapped | cudaHostRegisterPortable) == cudaSuccess) {
      sh_reg = true;
    } else {
      (void)cudaGetLastError();
      st_pool_free(sh_host, sh_alloc_size);
      sh_host = nullptr;
      sh_alloc_size = 0;
      VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&sh_host), lay.total, cudaHostAllocMapped | cudaHostAllocPortable));
      std::memset(sh_host, 0, lay.total);
    }
#else
    VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&sh_host), lay.total, cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(sh_host, 0, lay.total);
#endif
    VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&sh_dev), sh_host, 0));
    VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&ctl), sizeof(gpu::HostCtl), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(static_cast<void*>(ctl), 0, sizeof(gpu::HostCtl));
    ctl->flags.eff_tail_rank = -2;
    VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&ctl_dev), ctl, 0));
    VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&rep), sizeof(gpu::HostRep), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(static_cast<void*>(rep), 0, sizeof(gpu::HostRep));
    VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&rep_dev), rep, 0));
    D.NL = NL, D.E = E, D.n_used = NU, D.H = H, D.HC = HC, D.ff = FF, D.NC = NC, D.MR = MR, D.IR = IR;
    D.n_stage = cfg.uma_zerocopy ? 1 : (MR * NU);  // every miss of any window up to MR rows; UMA zero-copy reads mapped pool directly
    D.gbar_alpha = 1.f / 16.f;
    D.pred_mode = static_cast<int>(cfg.pred);
    D.flags = dalloc<gpu::RunFlags>(1);
    VX_CK(cudaMemcpy(D.flags, &ctl->flags, sizeof(gpu::RunFlags), cudaMemcpyHostToDevice));
    D.q2_rank = -1;
    D.q2_live = cfg.q2_live;
    D.plan_ts = cfg.plan_ts ? 1 : 0;
    D.a6 = cfg.a6;
    D.all_vram_static = 0;
    D.avs_rt = nullptr;
    D.mrh = cfg.miss_ranks ? dalloc<uint32_t>(static_cast<size_t>(NL) * 32) : nullptr;
    D.q2_targets = {};
    D.tail_rank = cfg.tail_rank;
    D.tail_where = cfg.tail_where;
    D.tail_mode = cfg.tail_mode;
    D.tail_vram = cfg.tail_vram;
    D.tail_depth = cfg.tail_depth; D.tail_depth_rank = cfg.tail_depth_rank;
    D.tail_depth_vram_rank = cfg.tail_depth_vram_rank;
    D.no_demand_land = cfg.no_demand_land ? 1 : 0;
    D.union_cap = cfg.union_cap; D.mass_k = cfg.mass_k; D.route_tau = cfg.route_tau;
    D.protected_at_plan = {};  // frozen BEFORE cold seed clearing
    D.global_layer_begin = cfg.global_layer_begin;
    D.topk = nullptr;
    if (!cfg.layer_topk.empty()) {  // Per-layer top-k cap (P3)
      if (static_cast<int>(cfg.layer_topk.size()) != NL) fail("s3: P3 top-k table has {} layers, the model {}", cfg.layer_topk.size(), NL);
      uint8_t* d = dalloc<uint8_t>(cfg.layer_topk.size());
      VX_CK(cudaMemcpy(d, cfg.layer_topk.data(), cfg.layer_topk.size(), cudaMemcpyHostToDevice));
      D.topk = d;
      int lo = 99;
      for (uint8_t k : cfg.layer_topk) lo = std::min<int>(lo, k);
      q2_note += std::format(", P3 per-layer top-k (lowest k {})", lo);
    }
    D.p1_rank = cfg.p1_rank;
    D.p1_delta = cfg.p1_delta;
    if (cfg.p1_rank >= 0) {
      const size_t cells = static_cast<size_t>(NL) * E;
      D.p1_ready = dalloc<uint64_t>(cells);
      D.p1_window = dalloc<uint32_t>(2);
      VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&p1_ready_host), cells * sizeof(uint64_t),
                                cudaHostAllocMapped | cudaHostAllocPortable));
      std::memset(p1_ready_host, 0, cells * sizeof(uint64_t));
      uint64_t* mapped = nullptr;
      VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped), p1_ready_host, 0));
      ctl->p1_ready = mapped;
      q2_note += std::format(", P1 source=leased_resident_v1 rank={} delta={:.2f} (same-window landings excluded)", cfg.p1_rank, cfg.p1_delta);
    }
    if (cfg.p2_thr > 0.f) q2_note += std::format(", P2 CPU down sparsity |h| < {:.3g}", cfg.p2_thr);
    if (cfg.q2_live >= 0)
      q2_note += std::format(", Q2 live set rank >= {} (the S5 gate's unread SSD-only experts of each window; no fixed mask)", cfg.q2_live);
    static const char* kWhere[] = {"not in VRAM", "in RAM (not the SSD set)", "in the SSD set"};
    static const char* kMode[] = {"outside the start-up VRAM placement, per cell", "not in VRAM now, every row of the request",
                                  "not in VRAM now, every row of the window (Strata)"};
    static const char* kModeVram[] = {"resident + non-resident, per cell", "resident + non-resident, every row of the request",
                                      "resident + non-resident, every row of the window"};
    if (!all_vram_static && cfg.tail_rank >= 0) {
      const bool tv_on = cfg.tail_vram != 0;
      const char* mode_str = tv_on ? kModeVram[cfg.tail_mode] : kMode[cfg.tail_mode];
      const char* where_str = tv_on ? "resident + non-resident (tail_vram=1)" : kWhere[cfg.tail_where];
      q2_note += std::format(", tail skip rank >= {} ({}; {})", cfg.tail_rank, mode_str, where_str);
    }
    if (!all_vram_static && cfg.tail_depth >= 0) {
      if (cfg.tail_depth_vram_rank >= 0)
        q2_note += std::format(", K3 depth skip depth >= {} (miss rank >= {}, vram rank >= {})",
                               cfg.tail_depth, cfg.tail_depth_rank, cfg.tail_depth_vram_rank);
      else
        q2_note += std::format(", K3 depth skip depth >= {} (miss rank >= {}, resident kept)",
                               cfg.tail_depth, cfg.tail_depth_rank);
    }
    std::vector<uint32_t> blob(NL), tgu(NL), tdn(NL);
    std::vector<int64_t> sgu(NL), gur(NL), dnr(NL);
    int64_t max_blob = 0, max_stage = 0;
    for (int l = 0; l < NL; ++l) {
      blob[l] = static_cast<uint32_t>(L[l].blob), tgu[l] = L[l].t_gu, tdn[l] = L[l].t_down;
      sgu[l] = L[l].slab_gu, gur[l] = L[l].gu_row, dnr[l] = L[l].down_row;
      max_blob = std::max(max_blob, L[l].blob);
      int lmax = 0;  // the layer's largest chunk (build_geometry checked every piece)
      for (int c = 0; c < geom.n[l]; ++c) lmax = std::max(lmax, geom.b[l][c + 1] - geom.b[l][c]);
      const long pbytes = cpu::down_col_offset(L[l].t_down, lmax);
      max_stage = std::max<int64_t>(max_stage, (vx::kern::lane::is_lane(static_cast<int>(L[l].t_gu)) ? 3 : 2) *  // L4 lane layout requires extra temp staging
                                                     static_cast<int64_t>(lmax) * L[l].gu_row + static_cast<int64_t>(H) * pbytes + 64);
      if (vx::kern::lane::is_lane(static_cast<int>(L[l].t_gu)) && (L[l].gu_row % 2))
        fail("s3: layer {} L4 lane expert row is not 2-byte aligned", l);
    }
    D.geom = upload(std::vector<ChunkGeom>{geom});
    D.blob = upload(blob);
    D.t_gu = upload(tgu);
    D.t_down = upload(tdn);
    D.slab_gu = upload(sgu);
    D.gu_row = upload(gur);
    D.down_row = upload(dnr);
    D.vic_ptr = dalloc<uint64_t>(static_cast<size_t>(gpu::kMaxCls) * gpu::kMaxVic);
    D.vic_slot = dalloc<int32_t>(static_cast<size_t>(gpu::kMaxCls) * gpu::kMaxVic);
    D.vic_top = dalloc<int32_t>(gpu::kMaxCls);
    D.land = dalloc<gpu::LandEntry>(static_cast<size_t>(NL) * gpu::kMaxLand);
    D.land_n = dalloc<int32_t>(NL);
    D.params = dalloc<SchedParams>(1);
    D.ticket = dalloc<uint32_t>(static_cast<size_t>(kAreas) * kMaxItems);
    D.pub_items = dalloc<int32_t>(static_cast<size_t>(kAreas) * kMaxItems);
    D.pub_n = dalloc<int32_t>(kAreas);
    D.items = dalloc<gpu::ItemDev>(static_cast<size_t>(kAreas) * kMaxItems);
    D.choice_item = dalloc<uint8_t>(static_cast<size_t>(kAreas) * kMaxItems);
    D.choice_chunk = dalloc<uint8_t>(static_cast<size_t>(kAreas) * kMaxItems * kMaxChunks);
    D.fb_list = dalloc<int32_t>(static_cast<size_t>(kMaxItems) * kMaxChunks);
    D.fb_n = dalloc<int32_t>(1);
    D.gpu_partial = dalloc<double>(static_cast<size_t>(kMaxItems) * IR * NC * H);
    D.fb_stage_bytes = (max_stage + 255) / 256 * 256;
    D.fb_stage = dalloc<uint8_t>(static_cast<size_t>(cfg.fb_ctas) * D.fb_stage_bytes);
    D.cell_item = dalloc<int16_t>(static_cast<size_t>(MR) * NU);
    D.cell_krow = dalloc<int16_t>(static_cast<size_t>(MR) * NU);
    D.pulls = dalloc<gpu::PullJob>(static_cast<size_t>(MR) * NU);
    D.n_pulls = dalloc<int32_t>(1);
    D.a6w = dalloc<unsigned long long>(4);  // Fused-launch tickets / tags (zeroed)
    D.slot_bytes = static_cast<uint64_t>((max_blob + 255) / 256 * 256);
    if (vx_s7_opt_on() && !cfg.tier && cfg.vram_budget_gb < 0 && cfg.tail_defer == 0) {
      size_t fb_now = 0, tb_now = 0;
      if (cudaMemGetInfo(&fb_now, &tb_now) == cudaSuccess) {
        if (cfg.vram_total_cap_bytes > 0 && cfg.vram_total_cap_bytes < tb_now) {
          const uint64_t stage_used = cfg.engine_dev_bytes + dev_bytes;
          const size_t cap_free = cfg.vram_total_cap_bytes > stage_used ? static_cast<size_t>(cfg.vram_total_cap_bytes - stage_used) : 0;
          fb_now = std::min(fb_now, cap_free);
        }
        uint64_t total_exp_b = 0;
        for (int l = 0; l < NL; ++l) total_exp_b += static_cast<uint64_t>(L[l].blob) * static_cast<uint64_t>(E);
        const double rev_gb =
            (std::isfinite(cfg.vram_reserve_gb) && cfg.vram_reserve_gb > 0.0) ? std::min(cfg.vram_reserve_gb, 1e6) : 0.0;
        const uint64_t s4_res = static_cast<uint64_t>(rev_gb * 1e9);
        const uint64_t d2_res =
            std::min<uint64_t>(cfg.dflash2_reserve_bytes, tb_now > 0 ? static_cast<uint64_t>(tb_now) : (uint64_t{1} << 52));
        const uint64_t reserve = s4_res + d2_res;
        const uint64_t need_margin = reserve ? (reserve + 140000000ull) : 620000000ull;
        if (total_exp_b + need_margin <= fb_now) {
          D.n_stage = 1;
        } else if (total_exp_b > 0) {
          // Offloading without SSD tier: when VRAM expert coverage < 50%, cap permanent staging slots
          // (default 48; moe_stage_gpu.cuh cleanly falls back to zero-copy pinned RAM for excess misses,
          // reclaiming 130-337 MB permanent VRAM into the S3 expert cache).
          const uint64_t avail_for_exp = (fb_now > need_margin) ? (fb_now - need_margin) : 0ULL;
          if (avail_for_exp * 2ULL < total_exp_b) {
            const char* env_ms = std::getenv("VX_S3_MAX_STAGE_SLOTS");
            int max_st = 48;
            if (env_ms && *env_ms) {
              std::string ms_low(env_ms);
              for (char& ch : ms_low)
                if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
              if (ms_low != "auto") max_st = std::atoi(env_ms);
            }
            if (max_st > 0) D.n_stage = std::min(D.n_stage, std::max(1, max_st));
          }
        }
      }
    }
    D.staging = reinterpret_cast<uint64_t>(dalloc<uint8_t>(static_cast<size_t>(D.n_stage) * D.slot_bytes));
    {
      const char* env_ag = std::getenv("VX_S5_ASYNC_GATE");
      const bool want_ag = !env_ag || !*env_ag || std::atoi(env_ag) != 0;
      async_gate_on = want_ag && cfg.tier != nullptr && cfg.pull_async && !cfg.uma_zerocopy &&
                      !cfg.reproducible && cfg.tail_defer == 0 && cfg.p1_rank < 0 && D.n_stage >= MR * NU;
      D.ssd_pend = async_gate_on ? dalloc<tier::GatePendingLayer>(1) : nullptr;
      const char* env_cb = std::getenv("VX_S5_CPU_BONUS");
      D.s5_cpu_bonus = async_gate_on ? ((env_cb && *env_cb) ? std::max(0, std::atoi(env_cb)) : 0) : 0;
      const char* env_pp = std::getenv("VX_S5_PIPE_PULL");
      pipe_pull_on = async_gate_on && (env_pp && *env_pp && std::atoi(env_pp) != 0);
    }
    if (cfg.tail_defer) {  // ring of tail_defer + 1 layers of deferred state, the defer slots (before the placement)
      const size_t cells = static_cast<size_t>(MR) * NU;
      D.tdef = cfg.tail_defer;
      D.tdef_fetch = cfg.defer_fetch ? 1 : 0;
      D.tdef_skip = cfg.defer_skip;
      D.def_nb = cfg.tail_defer + 1;
      D.n_dslot = cfg.defer_fetch ? cfg.defer_slots : 0;
      D.cell_def = dalloc<uint8_t>(cells);
      D.xdef = dalloc<float>(static_cast<size_t>(D.def_nb) * MR * H);
      D.dw = dalloc<float>(static_cast<size_t>(D.def_nb) * cells);
      D.dc = dalloc<float>(static_cast<size_t>(D.def_nb) * cells * H);
      D.dcell = dalloc<uint64_t>(static_cast<size_t>(D.def_nb) * cells);
      D.djob = dalloc<gpu::PullJob>(static_cast<size_t>(D.def_nb) * std::max(1, D.n_dslot));
      D.dn = dalloc<int32_t>(D.def_nb);
      D.dslot = reinterpret_cast<uint64_t>(dalloc<uint8_t>(static_cast<size_t>(std::max(1, D.n_dslot)) * D.slot_bytes));
      {
        int64_t max_lane_slab = 0;
        for (const auto& w : L)
          if (kern::lane::is_lane(static_cast<int>(w.t_gu))) max_lane_slab = std::max(max_lane_slab, w.slab_gu);
        if (max_lane_slab > 0 && cells > 0) {
          def_canon.buf = dalloc<uint8_t>(static_cast<size_t>(cells) * 2 * static_cast<size_t>(max_lane_slab));
          def_canon.cells = dalloc<uint64_t>(static_cast<size_t>(cells));
          def_canon.max_cells = static_cast<int>(cells);
          def_canon.max_slab = max_lane_slab;
        }
      }
      D.dstat = dalloc<uint32_t>(static_cast<size_t>(NL) * 8);
      D.tdef_inj = cfg.defer_inj_src ? 1 : 0;  // into the streams with the source layer's weights (inj_save below)
      if (cfg.defer_cpu) {  // the CPU queue - a slot ring far longer than the cells a delay keeps in flight
        D.dq_ns = std::max(64, (cfg.tail_defer + 2) * MR * std::max(1, NU - cfg.tail_rank));
        const size_t ns = static_cast<size_t>(D.dq_ns);
        auto host_map = [&](auto*& h, size_t bytes, auto*& d) {
          VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&h), bytes, cudaHostAllocMapped | cudaHostAllocPortable));
          std::memset(static_cast<void*>(h), 0, bytes);
          VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d), static_cast<void*>(h), 0));
        };
        host_map(dq_host, ns * sizeof(DqSlot), D.dq);
        host_map(dq_xh, ns * H * sizeof(float), D.dq_x);
        float* rd = nullptr;
        host_map(dq_resh, ns * H * sizeof(float), rd);
        D.dq_res = rd;
        host_map(dq_headh, 64, D.dq_head);
        dq_part.assign(ns * static_cast<size_t>(NC) * H, 0.0);
        D.dq_cur = dalloc<uint32_t>(1);
        D.dq_cell = dalloc<int32_t>(static_cast<size_t>(D.def_nb) * cells);
        VX_CK(cudaMemset(D.dq_cell, 0xff, static_cast<size_t>(D.def_nb) * cells * sizeof(int32_t)));
        D.dq_ctag = dalloc<uint32_t>(static_cast<size_t>(D.def_nb) * cells);
      }
      D.dtime = dalloc<unsigned long long>(static_cast<size_t>(NL) * 4);
      def_hbuf = dalloc<float>(cells * FF);
      def_dims.H = H, def_dims.HC = HC, def_dims.HCH = HC * H, def_dims.n_expert = E, def_dims.n_used = NU, def_dims.ff = FF;
      q2_note += std::format(", tail-defer: the tail cells added {} layer(s) later ({}; {} defer slots; into the streams with the {} "
                             "layer's injection weights)", cfg.tail_defer,
                             cfg.defer_cpu ? std::format("tail-only experts on the CPU queue, {} slots, no link bytes", D.dq_ns)
                             : cfg.defer_fetch ? std::string("tail-only experts copied on the defer stream")
                                               : std::string("tail-only experts still skipped"),
                             D.n_dslot, cfg.defer_inj_src ? "source" : "target") +
                 (cfg.defer_skip ? std::format("; tail-only experts of smallest rank >= {} keep the skip", cfg.defer_skip)
                                 : std::string());
    }
    if ((cfg.tail_defer && cfg.defer_inj_src) || cfg.late_join) {  // each source layer's FFN injection weights
      if (HC > 4) fail("s3: tail_defer / late join support up to 4 HC streams ({} here)", HC);
      D.inb = std::max(cfg.tail_defer ? cfg.tail_defer + 1 : 0, cfg.late_join ? 2 : 0);
      D.inj_save = dalloc<float>(static_cast<size_t>(D.inb) * MR * HC);
    }
    if (cfg.late_join) {
      D.late = 1;
      D.late_ns = static_cast<unsigned long long>(cfg.late_us * 1e3);
      D.late_rank = cfg.late_rank;
      D.lstat = dalloc<uint32_t>(static_cast<size_t>(NL) * 4);
      q2_note += std::format(", late join: CPU items not done {:.0f} us after the join start{} go to the next layer's carry",
                             cfg.late_us, cfg.late_rank ? std::format(" (rows of rank >= {})", cfg.late_rank) : std::string());
    }
    D.pf = dalloc<gpu::PullJob>(static_cast<size_t>(NL) * gpu::kMaxPfJobs);
    D.pf_n = dalloc<int32_t>(NL);
    D.pf_done = dalloc<int32_t>(NL);
    if (cfg.pf_slots && pf_transient != 1) {  // the ring's slots are set at load (reserved before the seed)
      D.pfl = dalloc<gpu::LandEntry>(static_cast<size_t>(NL) * kMaxPf);
      D.pfl_n = dalloc<int32_t>(NL);
      D.pfl_open = dalloc<int32_t>(NL);
      D.pfr_ptr = dalloc<uint64_t>(static_cast<size_t>(gpu::kMaxCls) * 2 * kMaxPf);
      D.pfr_slot = dalloc<int32_t>(static_cast<size_t>(gpu::kMaxCls) * 2 * kMaxPf);
      D.pf_busy = dalloc<int32_t>(1);
      D.pf_slots = 1;
      D.pf_no_promo = pf_transient > 0 ? 1 : 0;
      D.pred_noop = cfg.pred_noop ? 1 : 0;
    }
    D.g2 = dalloc<gpu::PullJob>(gpu::kMaxG2);
    D.g2_cls = dalloc<int32_t>(gpu::kMaxG2);
    D.g2_n = dalloc<int32_t>(1);
    D.g2land = dalloc<gpu::LandEntry>(gpu::kMaxG2);
    D.gbar = dalloc<float>(static_cast<size_t>(NL) * HC * H);
    D.gbar_n = dalloc<int32_t>(NL);
    D.xpred = dalloc<float>(2 * static_cast<size_t>(gpu::kPredRows) * H);  // two halves by target layer parity
    D.score = dalloc<float>(2 * static_cast<size_t>(gpu::kPredRows) * E);
    D.st = dalloc<gpu::LayerStatDev>(NL);
    D.used_bits = dalloc<uint32_t>(static_cast<size_t>(NL) * 16);
    D.asm_cnt = dalloc<uint32_t>(static_cast<size_t>(NL) * MR * NU);
    D.exp_cnt = dalloc<uint32_t>(static_cast<size_t>(NL) * MR * NU);
    D.chunk_cnt = dalloc<uint32_t>(static_cast<size_t>(NL) * MR * NU * NC);
    // predictor tables: the router of every layer (or the learned W'), the hc_ffn norms
    std::vector<const uint8_t*> lw;
    std::vector<const float*> lb, lg;
    if (cfg.pred == PredMode::Learned && !cfg.learned_file.empty()) learned = load_learned(lw, lb, lg);
    std::vector<uint32_t> rt(NL);
    std::vector<int64_t> rr(NL);
    std::vector<const uint8_t*> router_tab(NL, nullptr);
    std::vector<const float*> norm_tab(NL, nullptr), lbias_tab(NL, nullptr), lgbar_tab(NL, nullptr);
    for (int l = 0; l < NL; ++l) {
      const bool lw_ok = learned && lw[l];
      router_tab[l] = lw_ok ? lw[l] : L[l].router_dev;
      rt[l] = lw_ok ? 30u : L[l].router_type;  // 30 = BF16
      rr[l] = lw_ok ? static_cast<int64_t>(H) * 2 : L[l].router_row;
      norm_tab[l] = L[l].hc_ffn_norm_dev;
      lbias_tab[l] = lw_ok ? lb[l] : nullptr;
      lgbar_tab[l] = lw_ok ? lg[l] : nullptr;
    }
    D.router = upload(router_tab);
    D.router_type = upload(rt);
    D.router_row = upload(rr);
    D.hc_norm = upload(norm_tab);
    D.lbias = upload(lbias_tab);
    D.lgbar = upload(lgbar_tab);
    D.learned = learned ? 1 : 0;
    // Allocate fixed-size placement tables and policy buffers before the
    // cudaMemGetInfo budget boundary; dev_bytes then includes the actual full
    // S3 workspace. Later placement only copies into these existing buffers.
    D.vram_ptr = dalloc<uint64_t>(static_cast<size_t>(NL) * E);
    D.host_ptr = cfg.tier ? reinterpret_cast<const uint64_t*>(cfg.tier->dev_table())
                          : dalloc<uint64_t>(static_cast<size_t>(NL) * E);
    D.cls_of_layer = upload(cls_of_layer);
    const size_t mask_words = static_cast<size_t>(NL) * ((static_cast<size_t>(E) + 31) / 32);
    if (cfg.q2_rank >= 0 || (cfg.tail_rank >= 0 && cfg.tail_where != 0)) q2_words = dalloc<uint32_t>(mask_words);
    if (cfg.tail_rank >= 0 && cfg.tail_mode == 0) protected_words = dalloc<uint32_t>(mask_words);
    if (cfg.q2_live >= 0) {  // epochs start at ~0: no window has stamped a row yet
      q2_live_words = dalloc<uint32_t>(mask_words);
      q2_live_epoch = dalloc<uint32_t>(static_cast<size_t>(NL));
      VX_CK(cudaMemset(q2_live_epoch, 0xff, sizeof(uint32_t) * static_cast<size_t>(NL)));
      D.q2_live_words = q2_live_words;
      D.q2_live_epoch = q2_live_epoch;
    }
    D.hv = View{sh_dev, lay};
    if (cfg.layer_drain) {
      VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&drain_records), sizeof(LayerDrainRecord) * NL,
                                cudaHostAllocMapped | cudaHostAllocPortable));
      std::memset(static_cast<void*>(drain_records), 0, sizeof(LayerDrainRecord) * NL);
      VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&D.drain_records), drain_records, 0));
      D.drain_sequence = dalloc<uint64_t>(1);
      D.drain_identity = cfg.drain_identity;
      drain_owner = std::make_unique<LayerDrainOwner>(View{sh_host, lay}, drain_records, NL, cfg.drain_identity);
      if (cfg.tier_active) {
        VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&source_window), sizeof(LayerSourceWindow),
                                  cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(static_cast<void*>(source_window), 0, sizeof(LayerSourceWindow));
        VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&D.source_window), source_window, 0));
        D.tier_error_device = cfg.tier_error_device;
        std::vector<uint64_t> source_bytes(static_cast<size_t>(NL));
        for (int l = 0; l < NL; ++l) {
          if (L[l].blob <= 0) fail("s3: tier source blob size must be positive");
          source_bytes[static_cast<size_t>(l)] = static_cast<uint64_t>(L[l].blob);
        }
        drain_owner->configure_sources(source_window, E, source_bytes);
      }
    }
  }

  void prepare(const std::vector<double>& pop, double link_gbs) {
    if (plan_prepared || placement_ready) fail("s3: placement has already been prepared");
    preparation_started_s = st_now_s();
    link_Bpus = (link_gbs > 0 ? link_gbs : 6.4) * 1e3;
    // size classes = distinct 16B-aligned slot sizes
    cls_of_layer.assign(NL, 0);
    for (int l = 0; l < NL; ++l) {
      const uint64_t b = (static_cast<uint64_t>(L[l].blob) + 15ULL) & ~15ULL;
      auto it = std::find(cls_bytes.begin(), cls_bytes.end(), b);
      if (it == cls_bytes.end()) {
        cls_bytes.push_back(b);
        cls_of_layer[l] = static_cast<int>(cls_bytes.size()) - 1;
      } else {
        cls_of_layer[l] = static_cast<int>(it - cls_bytes.begin());
      }
    }
    if (static_cast<int>(cls_bytes.size()) > gpu::kMaxCls) fail("s3: {} expert size classes (max {})", cls_bytes.size(), gpu::kMaxCls);
    alloc_device();
    // Market utility values: P(used in a window) * link time saved (initial exposure ratio = 1.0 before measurement)
    p_use.assign(static_cast<size_t>(NL) * E, 0.0);
    last_use.assign(static_cast<size_t>(NL) * E, 0u);
    double windows = cfg.popularity_window;
    if (windows <= 0 && !pop.empty())
      for (int l = 0; l < NL; ++l) {
        double s = 0;
        for (int e = 0; e < E; ++e) s += pop[static_cast<size_t>(l) * E + e];
        windows = std::max(windows, s / NU);
      }
    uniform_prior = pop.empty() || windows <= 0;
    for (size_t i = 0; i < p_use.size(); ++i)
      p_use[i] = uniform_prior ? static_cast<double>(NU) / E : std::min(1.0, pop[i] / windows);
    p_prior = p_use;
    p_short.assign(p_use.size(), 0.0);
    std::vector<size_t> order(p_use.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {  // value per byte = p / link bandwidth
      if (p_use[a] != p_use[b]) return p_use[a] > p_use[b];
      if (uniform_prior && !cfg.reproducible) {
        const size_t ea = a % static_cast<size_t>(E), eb = b % static_cast<size_t>(E);
        if (ea != eb) return ea < eb;
      }
      return a < b;  // layer, then id
    });
    size_t free_b = 0, total_b = 0;
    VX_CK(cudaMemGetInfo(&free_b, &total_b));
#if defined(_WIN32)
    double wddm_clamped_off = 0.0;
    bool wddm_active = false;
    if (cfg.vram_total_cap_bytes == 0 && total_b > 0) {
      // On Windows WDDM, cudaMemGetInfo(free_b) includes evictable background desktop apps (returning free_b = 0 when
      // browsers/IDE hold WDDM cache, even though cudaMalloc succeeds by evicting them) or reports up to 86% of total_b
      // when idle (which causes WDDM to page out MTP weights during decode). Bound our process's available VRAM from its
      // own ledger (stage_used) against the non-paging WDDM process ceiling (unless the device is in TCC mode).
      int tcc = 0;
      (void)cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, device);
      if (!tcc) {
        wddm_active = true;
        const size_t raw_free_b = free_b;
        const uint64_t stage_used = cfg.engine_dev_bytes + dev_bytes;
        const size_t wddm_proc_cap = ::vx::gpu::wddm_proc_cap_bytes(total_b, false);
        const size_t cap_left = wddm_proc_cap > stage_used ? static_cast<size_t>(wddm_proc_cap - stage_used) : 0;
        free_b = std::min(free_b, cap_left);
        char pci_bus[32] = {};
        if (cudaDeviceGetPCIBusId(pci_bus, sizeof(pci_bus), device) == cudaSuccess) {
          const uint64_t nvml_free = ::vx::plan::nvml_phys_free_bytes_for_pci(pci_bus);
          if (nvml_free > 0) free_b = std::min<size_t>(free_b, static_cast<size_t>(nvml_free));
        }
        if (raw_free_b > free_b) wddm_clamped_off = static_cast<double>(raw_free_b - free_b);
      }
    }
#endif
    if (cfg.vram_total_cap_bytes > 0 && cfg.vram_total_cap_bytes < total_b) {
      const uint64_t stage_used = cfg.engine_dev_bytes + dev_bytes;
      const size_t cap_free = cfg.vram_total_cap_bytes > stage_used ? static_cast<size_t>(cfg.vram_total_cap_bytes - stage_used) : 0;
      total_b = cfg.vram_total_cap_bytes;
      free_b = std::min(free_b, cap_free);
    }
    auto clamp_u64 = [](double v, uint64_t hi = (1ull << 52)) -> uint64_t {
      if (!std::isfinite(v) || v <= 0.0) return 0;
      const double capped = std::min(v, static_cast<double>(hi));
      return static_cast<uint64_t>(capped);
    };
    const bool low_vram = total_b > 0 && total_b <= 13'500'000'000ULL;
    // what other tracks allocate after placement: S4 prefill workspace + co-resident DFlash2/DMTP draft engine
    const uint64_t s4_reserve = clamp_u64(cfg.vram_reserve_gb * 1e9, total_b > 0 ? static_cast<uint64_t>(total_b) : (uint64_t{1} << 52));
    const uint64_t d2_reserve =
        std::min<uint64_t>(cfg.dflash2_reserve_bytes, total_b > 0 ? static_cast<uint64_t>(total_b) : (uint64_t{1} << 52));
    const uint64_t reserve = s4_reserve + d2_reserve;
#if defined(_WIN32)
    // wddm_proc_cap_bytes already reserves ~13.5% (~1.16 GB on 8 GiB) for Windows DWM/WDDM non-paging headroom.
    // Deduct what wddm_proc_cap already shaved off raw_free_b so we do not subtract the 1.05 GB WDDM margin twice,
    // while still keeping >= 256 MB for post-placement CUDA graphs (R=1,2,4) + S2 buffers and >= 1.05 GB physical free.
    double wddm_post_mb = 256.0;
    if (const char* s_pm = std::getenv("VX_WDDM_POST_MARGIN_MB"); s_pm && *s_pm) {
      const double pm = std::atof(s_pm);
      if (std::isfinite(pm) && pm > 0.0 && pm <= 1e6) wddm_post_mb = pm;
    }
    const double low_vram_unspec_margin = std::max(wddm_post_mb * 1e6, 1050e6 - wddm_clamped_off);
#else
    const double low_vram_unspec_margin = 550e6;
#endif
    const double margin_b = low_vram ? (reserve ? 180e6 : low_vram_unspec_margin) : 300e6;
    const double unspec_margin_b = low_vram ? (reserve ? 250e6 : low_vram_unspec_margin) : 600e6;
    uint64_t budget = cfg.vram_budget_gb >= 0 ? clamp_u64(cfg.vram_budget_gb * 1e9, total_b > 0 ? total_b : (1ull << 52))
                                              : (free_b > unspec_margin_b + 100e6 ? static_cast<uint64_t>(free_b - unspec_margin_b) : 0);
    if (budget + margin_b > free_b) budget = free_b > margin_b ? static_cast<uint64_t>(free_b - margin_b) : 0;
    // Keep reserve_extra_mb free alongside any deferred prefill reserve so post-placement allocations (CUDA Graph
    // variants and auxiliary buffers) do not crowd out the prefill workspace at long context.
    // When s3:grow is enabled, placement reserves a wider margin and grow_after_capture() reclaims unused HBM after capture.
    const double base_extra_mb = (low_vram && cfg.vram_reserve_extra_mb <= 256.0)
                                     ? std::min(cfg.vram_reserve_extra_mb, 120.0)
                                     : cfg.vram_reserve_extra_mb;
    const double grow_place_extra = low_vram ? std::min(kGrowPlaceExtraMb, 384.0) : kGrowPlaceExtraMb;
    double extra_mb = (cfg.grow_margin_mb >= 0 && !cfg.tier) ? std::max(base_extra_mb, grow_place_extra) : base_extra_mb;
#if defined(_WIN32)
    if (wddm_active && low_vram && reserve > 0) {
      double wddm_floor_mb = 1050.0;
      if (const char* env_wfl = std::getenv("VX_WDDM_GROW_FLOOR_MB"); env_wfl && *env_wfl) {
        const double fl = std::atof(env_wfl);
        if (std::isfinite(fl) && fl >= 0.0 && fl <= 1e6) wddm_floor_mb = fl;
      }
      const double wddm_keep_mb = std::max(wddm_post_mb, wddm_floor_mb - wddm_clamped_off / 1e6);
      if (cfg.grow_margin_mb >= 0) {
        // Mirror grow_after_capture()'s WDDM non-paging floor pre-capture so desktop-occupied VRAM never
        // lets prepare() overshoot into 0-free-VRAM WDDM paging before ws_lend allocates the deferred S4 workspace.
        // grow_after_capture() reclaims any spare MB down to wddm_keep_mb right after graph capture.
        extra_mb += std::max(0.0, wddm_keep_mb - wddm_post_mb);
      } else {
        extra_mb = std::max(extra_mb, std::max(0.0, wddm_keep_mb - margin_b / 1e6));
      }
    }
#endif
    const uint64_t extra = reserve ? clamp_u64(extra_mb * 1e6, total_b > 0 ? total_b : (1ull << 52)) : 0;
    std::vector<int> cnt(cls_bytes.size(), 0);
    uint64_t used = 0, total_experts = 0;
    for (int l = 0; l < NL; ++l) total_experts += static_cast<uint64_t>(L[l].blob) * static_cast<uint64_t>(E);
    int se_mode = cfg.static_excl;
    if (const char* env_se = std::getenv("VX_S3_STATIC_EXCL"); env_se && *env_se) {
      if (std::string(env_se) == "auto") se_mode = -1;
      else se_mode = std::atoi(env_se) != 0 ? 1 : 0;
    }
    static_excl_active = false;
    static_excl_mode_used = se_mode;
    static_excl_usable_ram_b = 0;
    if (!cfg.tier && !cfg.uma_zerocopy && !cfg.in_place && cfg.force != PathForce::Cpu && cfg.force != PathForce::Mix) {
      if (se_mode > 0) {
        static_excl_active = true;
      } else if (se_mode < 0) {
        const platform::RamProbe rp_se = platform::ram_probe();
        const double avail_se_gb = static_cast<double>(rp_se.avail) / 1e9;
        const double usable_se_gb = avail_se_gb - platform::ram_margin_gb(avail_se_gb);
        const uint64_t usable_se_b = usable_se_gb > 0.0 ? static_cast<uint64_t>(usable_se_gb * 1e9) : 0;
        static_excl_usable_ram_b = usable_se_b;
        // Tight-RAM hosts omit static VRAM-seeded experts from Host RAM pool; high-RAM hosts stay 0 unless VX_S3_STATIC_EXCL=1
        if (usable_se_b < total_experts + 8'000'000'000ULL) static_excl_active = true;
      }
    }
    if (cfg.uma_zerocopy) {
      budget = 0;
    } else if (reserve && budget + reserve + extra + margin_b > free_b) {
      const uint64_t avs_tail_b = cfg.ws_lend ? 240000000ull : 140000000ull;
      if (!cfg.tier && cfg.vram_budget_gb < 0 && total_experts + reserve + avs_tail_b <= free_b)
        budget = std::min<uint64_t>(budget, static_cast<uint64_t>(free_b - reserve - avs_tail_b));
      else
        budget = free_b > reserve + extra + margin_b ? static_cast<uint64_t>(free_b - reserve + 0 - extra - margin_b) : 0;
    }
    std::vector<size_t> placed_order;
    for (size_t i : order) {
      const uint64_t b = static_cast<uint64_t>(L[i / E].blob);
      if (used + b > budget) continue;
      used += b;
      ++cnt[static_cast<size_t>(cls_of_layer[i / E])];
      placed_order.push_back(i);
    }
    // This snapshot is the ENTIRE planned set, including dynamic-zone experts.
    // S5 may clear placed_order for cold seeding only AFTER this boundary.
    prepared = {};
    prepared.device = device; prepared.global_layer_begin = cfg.global_layer_begin;
    prepared.layers = NL; prepared.experts = E;
    prepared.placement_budget_bytes = budget; prepared.workspace_bytes = dev_bytes;
    prepared.deferred_reserve_bytes = s4_reserve;
    prepared.dflash2_reserve_bytes = d2_reserve;
    prepared.ram_budget_bytes = cfg.tier ? cfg.tier->planned_ram_bytes() :
        ((cfg.uma_zerocopy || cfg.ram_budget_gb < 0) ? total_experts : clamp_u64(cfg.ram_budget_gb * 1e9));
    prepared.planned_global_ids.reserve(placed_order.size());
    for (size_t local : placed_order)
      prepared.planned_global_ids.push_back(static_cast<size_t>(cfg.global_layer_begin) * E + local);
    prepared_order = std::move(placed_order);
    prepared_class_count = std::move(cnt);
    prepared_used = used; prepared_total_experts = total_experts;
    preparation_elapsed_s = std::max(0.0, st_now_s() - preparation_started_s);
    plan_prepared = true;
  }

  void seal_local_plan() {
    if (!plan_prepared || plan_sealed || placement_ready) fail("s3: placement seal requires one prepared plan");
    finalize_loss_plan(prepared_order, prepared.placement_budget_bytes);
    freeze_q2();
    freeze_protected(prepared_order, prepared.placement_budget_bytes);
    plan_sealed = true;
  }

  void seal(const loss::ProtectedMask& parent, const loss::StagePlanRecord& record) {
    if (!plan_prepared || plan_sealed || placement_ready) fail("s3: parent seal requires one prepared plan");
    const auto& id = parent.identity();
    id.validate();
    if (parent.first_layer() != 0 || parent.layers() != id.model_layers || id.experts != E ||
        cfg.global_layer_begin < 0 || cfg.global_layer_begin > id.model_layers - NL)
      fail("s3: full parent does not cover the actual prepared stage");
    const bool fixed_identity = cfg.q2_rank >= 0 ||
        (cfg.tail_rank >= 0 && (cfg.tail_mode == 0 || cfg.tail_where != 0));
    if (fixed_identity && (id.model_shard_sha256 != cfg.loss_identity.model_shard_sha256 ||
        id.format_table_sha256 != cfg.loss_identity.format_table_sha256 ||
        id.model_layers != cfg.loss_identity.model_layers || id.experts != cfg.loss_identity.experts))
      fail("s3: full parent model/format differs from the verified preparation seed");
    if (record.device != prepared.device || record.layer_begin != prepared.global_layer_begin ||
        record.layer_end != prepared.global_layer_begin + prepared.layers ||
        record.placement_budget_bytes != prepared.placement_budget_bytes ||
        record.ram_budget_bytes != prepared.ram_budget_bytes ||
        record.prefill_reserve_bytes != prepared.deferred_reserve_bytes ||
        record.planned_global_ids != prepared.planned_global_ids ||
        record.workspace_bytes < prepared.workspace_bytes ||
        record.workspace_bytes - prepared.workspace_bytes < prepared.deferred_reserve_bytes)
      fail("s3: sealed stage record differs from actual budget/workspace/planned order");
    vx::plan::require_stage_plan(id, record);
    cfg.loss_identity = id;
    cfg.protected_parent = std::make_shared<loss::ProtectedMask>(parent);
    freeze_q2();
    freeze_protected(prepared_order, prepared.placement_budget_bytes);
    plan_sealed = true;
  }

  void load() {
    if (!plan_prepared || !plan_sealed || placement_ready) fail("s3: expert load requires a sealed prepared plan");
    if (load_started) fail("s3: failed or completed physical load cannot be replayed");
    load_started = true;
    if (cfg.tier && cfg.tier->planned_ram_bytes() != prepared.ram_budget_bytes)
      fail("s3: materialized tier RAM differs from sealed prepared layout");
    const double t0 = st_now_s() - preparation_elapsed_s;
    const uint64_t used = prepared_used, total_experts = prepared_total_experts;
    const uint64_t reserve = prepared.deferred_reserve_bytes;
    const auto& cnt = prepared_class_count;
    std::vector<size_t> placed_order = prepared_order;
    vram_expert_bytes = used;
    if (cfg.tier && cfg.tier->cold()) placed_order.clear();  // only the physical seed changes; planned mask is already frozen
    // s3:excl: only with a tier (RAM short of the model); S3 alone keeps every expert outside the static zone in RAM.
    // Zero-Writeback Clean Drop (VX_S3_ZERO_WRITEBACK, default 1): GGUF / S5 backing is immutable read-only, so evicted
    // VRAM victims drop cleanly without D2H writeback churn, allowing excl=-1 (auto) to safely activate on tight-RAM
    // hosts (16G+32G, 24G+32G, and Windows planned_l1 + l2) as well as high-cover hosts.
    {
      const char* env_zwb = std::getenv("VX_S3_ZERO_WRITEBACK");
      const char* env_fwb = std::getenv("VX_S3_FORCE_WB");
      zero_wb_on = !(env_zwb && *env_zwb && std::atoi(env_zwb) == 0) &&
                   !(env_fwb && *env_fwb && std::atoi(env_fwb) != 0);
    }
    const uint64_t tier_fast_ram_b = cfg.tier ? (cfg.tier->planned_l1_bytes() + cfg.tier->l2_bytes()) : 0;
    const uint64_t tier_standby_b = cfg.tier ? cfg.tier->os_standby_l2_bytes() : 0;
    const double cover = cfg.tier && total_experts
        ? static_cast<double>(tier_fast_ram_b + used) / static_cast<double>(total_experts) : 0.0;
    const double cover_with_standby = cfg.tier && total_experts
        ? static_cast<double>(tier_fast_ram_b + tier_standby_b + used) / static_cast<double>(total_experts) : cover;
    const char* env_ea = std::getenv("VX_S3_EXCL_AUTO");
    const bool excl_auto_tight = env_ea && *env_ea && std::atoi(env_ea) >= 2;
    const char* env_eu = std::getenv("VX_S3_EXCL_UNPOP");
    const bool excl_unpop_on = !(env_eu && *env_eu && std::atoi(env_eu) == 0);
    const bool tier_has_res_ram = !cfg.tier || cfg.tier->has_resident_ram();
    const bool excl_unpop_active =
        uniform_prior && excl_unpop_on && zero_wb_on && tier_fast_ram_b > 0 && tier_has_res_ram && used > 0;
    excl = cfg.tier && (cfg.excl > 0 ||
                        (cfg.excl < 0 && (cover >= StageConfig::kExclAutoCover ||
                                          excl_unpop_active ||
                                          (excl_auto_tight && zero_wb_on && tier_fast_ram_b > 0 && tier_has_res_ram && used > 0))));
    tier_fill_only = cfg.tier && cfg.excl < 0 && !excl;
    if (tier_fill_only && !cfg.tier->cold()) {
      cfg.no_demand_land = true;
      D.no_demand_land = 1;
      cfg.sched.g2_max = 0;
    }
    if (cfg.tier)
      excl_note = std::format("; exclusive VRAM/RAM (s3:excl={}{}): {} - RAM pool + VRAM experts cover {:.2f}{} of all experts "
                              "(auto on from {:.2f}{}{})",
                              cfg.excl < 0 ? "auto" : cfg.excl ? "1" : "0",
                              (excl && zero_wb_on) ? ", zero-wb" : (tier_fill_only ? ", fill-empty" : ""),
                              excl ? "on" : "off", cover,
                              tier_standby_b > 0 ? std::format(" ({:.2f} incl. OS Standby L2)", cover_with_standby) : std::string(),
                              StageConfig::kExclAutoCover,
                              excl_unpop_active ? " or uniform-prior zero-wb" : "",
                              (excl_auto_tight && zero_wb_on) ? " or any L1+L2+VRAM tier" : "");
    if (excl) {
      zone_keep.assign(static_cast<size_t>(NL) * E, 0);
      victim_ok.assign(static_cast<size_t>(NL) * E, 1);
      wb_worth.assign(static_cast<size_t>(NL) * E, zero_wb_on ? 0 : 1);
      wb_pend.assign(static_cast<size_t>(NL) * E, 0);
      popped_avg.assign(cls_bytes.size(), 0.0);
      want_avg.assign(cls_bytes.size(), 0.0);
      want_req.assign(cls_bytes.size(), 0);
    }
    const char* s_vg_init = std::getenv("VX_S4B_VICTIM_GUARD");
    if (cfg.tier && s_vg_init && std::atoi(s_vg_init) > 0 && !excl) {
      ram_core_flags.assign(static_cast<size_t>(NL) * E, 0);
      victim_ok.assign(static_cast<size_t>(NL) * E, 1);
      ram_core_popped_avg.assign(cls_bytes.size(), 0.0);
      ram_core_want_avg.assign(cls_bytes.size(), 0.0);
      ram_core_want_req.assign(cls_bytes.size(), 0);
    }
    ssd_pf_on = cfg.ssd_pf > 0 && cfg.tier && cfg.tier->pf_dev() && !cfg.reproducible;
    if (ssd_pf_on) {
      pf_args = {reinterpret_cast<tier::PfRegion*>(cfg.tier->pf_dev()), reinterpret_cast<uint32_t*>(cfg.tier->dev_pf_seq()),
                 cfg.ssd_pf, cfg.ssd_pf_top};
      if (cfg.ssd_pf_plain) D.pred_mode = static_cast<int>(PredMode::Plain);  // pred is off here (checked at construction)
    }
    // zones: RAM holds every expert except the static zone; the static zone is the most valuable part of the VRAM set,
    // just big enough that the rest fits the RAM budget (S3; S5's SSD tier makes the static zone evictable)
    if (!cfg.tier && (cfg.force == PathForce::None || cfg.force == PathForce::Gpu) && !cfg.in_place &&
        placed_order.size() == p_use.size()) {
      all_vram_static = true;
      cfg.pull_async = false;
      cfg.sched.pull_async = false;
      cfg.pf_slots = false;
      cfg.pred = PredMode::Off;
      D.pf_slots = 0;
      if (!ssd_pf_on) D.pred_mode = 0;
    } else if (vx_s7_opt_on() && !cfg.tier &&
               (cfg.force == PathForce::None || cfg.force == PathForce::Gpu) && !cfg.in_place) {
      const int total_model_layers = cfg.n_model_layers > 0 ? cfg.n_model_layers : NL;
      const bool fitq_cpu_is_scalar = !cpu::is_x86_simd(cpu::select_isa());
      bool any_scalar_fitq_layer = false;
      if (fitq_cpu_is_scalar) {
        for (const auto& lw : L) {
          if (quant::fitq::is_fitq(static_cast<int>(lw.t_gu)) || quant::fitq::is_fitq(static_cast<int>(lw.t_down))) {
            any_scalar_fitq_layer = true;
            break;
          }
        }
      }
      if (!cfg.reproducible && NL < total_model_layers &&
          cfg.sched.policy == SplitPolicy::WaterFill && cfg.pull_async &&
          cfg.sched.g2_max == 8 && cfg.sched.g2_hyst == 1.25 && cfg.sched.land_credit_us == 100.0) {
        if (!any_scalar_fitq_layer && placed_order.size() * 100 >= p_use.size() * 65) {
          cfg.sched.policy = SplitPolicy::AllCpu;
          cfg.pull_async = false;
          cfg.sched.pull_async = false;
          cfg.sched.g2_max = 10;
          cfg.sched.land_table = false;
          cfg.sched.land_credit_us = 0.0;
        } else {
          cfg.sched.g2_max = 10;
          cfg.sched.g2_hyst = 1.10;
          cfg.sched.land_table = false;
          cfg.sched.land_credit_us = 35.0;
        }
      }
    }
    const bool uma_full_pool = cfg.uma_zerocopy && !cfg.tier;
    const uint64_t ram_cap = (uma_full_pool || cfg.ram_budget_gb < 0)
                                 ? total_experts
                                 : ((std::isfinite(cfg.ram_budget_gb) && cfg.ram_budget_gb > 0.0)
                                        ? static_cast<uint64_t>(std::min(cfg.ram_budget_gb * 1e9, static_cast<double>(1ull << 52)))
                                        : 0ull);
    uint64_t need_static = uma_full_pool ? 0
                         : (all_vram_static ? total_experts
                         : (cfg.tier ? 0 : (total_experts > ram_cap ? total_experts - ram_cap : 0)));
    if (static_excl_active && !uma_full_pool && !all_vram_static && !cfg.tier) {
      const uint64_t eff_ram_limit = (static_excl_mode_used < 0 && static_excl_usable_ram_b > 0)
                                         ? std::min(ram_cap, static_excl_usable_ram_b)
                                         : ram_cap;
      const uint64_t min_static_fit = total_experts > eff_ram_limit
                                          ? std::min(used, total_experts - eff_ram_limit)
                                          : 0;
      const uint64_t max_dyn_by_ram = used > min_static_fit ? (used - min_static_fit) : 0;
      uint64_t dyn_reserve = 0;
      if (!cfg.reproducible && max_dyn_by_ram > 0) {
        if (uniform_prior) {
          dyn_reserve = std::min<uint64_t>(used / 2, max_dyn_by_ram);
        } else if (static_excl_mode_used < 0) {
          const uint64_t target_dyn = std::min<uint64_t>(used / 4, max_dyn_by_ram);
          const uint64_t est_ram_pool = total_experts > (used - target_dyn) ? (total_experts - (used - target_dyn)) : 0;
          if (eff_ram_limit >= est_ram_pool + 2'000'000'000ULL) dyn_reserve = target_dyn;
          else if (eff_ram_limit > est_ram_pool) dyn_reserve = std::min<uint64_t>(used / 8, max_dyn_by_ram);
        }
      }
      need_static = std::max(need_static, used > dyn_reserve ? (used - dyn_reserve) : 0);
    }
    std::vector<uint8_t> is_static(p_use.size(), 0);
    for (size_t i : placed_order) {
      if (static_bytes >= need_static) break;
      is_static[i] = 1;
      static_bytes += static_cast<uint64_t>(L[i / E].blob);
      ++n_static;
    }
    if (static_bytes < need_static)
      fail("s3: {:.2f} GB of experts do not fit VRAM {:.2f} GB + RAM {:.2f} GB (the SSD tier is S5)", total_experts / 1e9, used / 1e9, ram_cap / 1e9);
    n_dynamic = static_cast<int>(placed_order.size()) - n_static;
    const bool has_future_dynamic = cfg.ws_lend || cfg.grow_margin_mb >= 0;
    if (static_excl_active && static_bytes > 0 && !all_vram_static && !cfg.tier && !uma_full_pool) {
      if (n_dynamic == 0 && !has_future_dynamic) {
        cfg.no_demand_land = true;
        D.no_demand_land = 1;
        place_note += std::format("static_excl: omitted {:.2f} GB static VRAM seed from host RAM pool; ", static_bytes / 1e9);
      } else if (n_dynamic == 0) {
        place_note += std::format("static_excl: omitted {:.2f} GB static VRAM seed from host RAM pool (dynamic slots deferred to ws_lend/grow); ",
                                  static_bytes / 1e9);
      } else {
        place_note += std::format("static_excl: omitted {:.2f} GB static VRAM seed from host RAM pool ({} dynamic slots kept); ",
                                  static_bytes / 1e9, n_dynamic);
      }
    }
    // class arenas and the market
    std::vector<SlotClass> cls(cls_bytes.size());
    for (size_t c = 0; c < cls.size(); ++c) {
      cls[c].bytes = cls_bytes[c];
      cls[c].n_slots = cnt[c];
      if (cnt[c]) {
        void* p = nullptr;
        VX_CK_ALLOC(cudaMalloc(&p, cls_bytes[c] * static_cast<uint64_t>(cnt[c]) + 256));
        arenas.push_back(p);
        arena_bytes += cls_bytes[c] * static_cast<uint64_t>(cnt[c]);
        cls[c].base = reinterpret_cast<uint64_t>(p);
      }
    }
    std::vector<uint64_t> blobs(NL);
    for (int l = 0; l < NL; ++l) blobs[l] = static_cast<uint64_t>(L[l].blob);
    mk = std::make_unique<MovingMarket>("vram-experts", NL, E, cls_of_layer, blobs);
    mk->set_classes(cls);
    if (cfg.pf_slots) {  // two ring halves (layer parity) of pf_max slots per class, the class's last slots, never seeded
      if (pf_transient == 1) {
        if (cfg.pred_side && !ev_sel[0])
          for (auto& e : ev_sel) VX_CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        if (!pred_st) {
          VX_CK(cudaEventCreateWithFlags(&ev_pulldone, cudaEventDisableTiming));
          VX_CK(cudaStreamCreateWithFlags(&pred_st, cudaStreamNonBlocking));
          VX_CK(cudaEventCreateWithFlags(&ev_pmain, cudaEventDisableTiming));
          VX_CK(cudaEventCreateWithFlags(&ev_pend, cudaEventDisableTiming));
        }
        if (!D.pfl) {
          D.pfl = dalloc<gpu::LandEntry>(static_cast<size_t>(NL) * kMaxPf);
          D.pfl_n = dalloc<int32_t>(NL);
          D.pfl_open = dalloc<int32_t>(NL);
          D.pfr_ptr = dalloc<uint64_t>(static_cast<size_t>(gpu::kMaxCls) * 2 * kMaxPf);
          D.pfr_slot = dalloc<int32_t>(static_cast<size_t>(gpu::kMaxCls) * 2 * kMaxPf);
          D.pf_busy = dalloc<int32_t>(1);
          D.pf_slots = 1;
          D.pf_no_promo = 1;
          D.pred_noop = cfg.pred_noop ? 1 : 0;
        }
      }
      const int npf = std::clamp(cfg.sched.pf_max, 0, kMaxPf);
      std::vector<uint64_t> rp(static_cast<size_t>(gpu::kMaxCls) * 2 * kMaxPf, 0);
      std::vector<int32_t> rs(rp.size(), 0);
      pf_ring_valid.assign(rp.size(), 0);
      for (size_t c = 0; c < cls.size() && c < static_cast<size_t>(gpu::kMaxCls); ++c) {
        if (pf_transient == 1 && npf > 0 && cls[c].bytes > 0) {
          const int n = 2 * npf;
          void* tp = nullptr;
          VX_CK_ALLOC(cudaMalloc(&tp, cls[c].bytes * static_cast<size_t>(n)));
          dallocs.push_back(tp);
          arena_bytes += cls[c].bytes * static_cast<uint64_t>(n);
          for (int k = 0; k < n; ++k) {
            const size_t ri = (c * 2 + static_cast<size_t>(k / npf)) * kMaxPf + static_cast<size_t>(k % npf);
            rp[ri] = reinterpret_cast<uint64_t>(tp) + cls[c].bytes * static_cast<uint64_t>(k);
            rs[ri] = -1;
            pf_ring_valid[ri] = 1;
          }
          pf_ring_slots += n;
          pf_ring_bytes += cls[c].bytes * static_cast<uint64_t>(n);
          continue;
        }
        int n_static_c = 0;
        for (size_t i : placed_order)
          if (is_static[i] && cls_of_layer[i / E] == static_cast<int>(c)) ++n_static_c;
        const int n = cnt[c] - 2 * npf >= n_static_c ? 2 * npf : 0;
        const std::vector<int> sl = mk->reserve_pf(static_cast<int>(c), n);
        for (int k = 0; k < static_cast<int>(sl.size()); ++k) {
          const size_t ri = (c * 2 + static_cast<size_t>(k / npf)) * kMaxPf + static_cast<size_t>(k % npf);
          rp[ri] = cls[c].base + cls[c].bytes * static_cast<uint64_t>(sl[static_cast<size_t>(k)]);
          rs[ri] = sl[static_cast<size_t>(k)];
          pf_ring_valid[ri] = 1;
        }
        pf_ring_slots += static_cast<int>(sl.size());
        pf_ring_bytes += cls[c].bytes * sl.size();
      }
      VX_CK(cudaMemcpy(D.pfr_ptr, rp.data(), rp.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(D.pfr_slot, rs.data(), rs.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    std::vector<MovingMarket::Seed> seeds;
    seeds.reserve(placed_order.size());
    for (size_t i : placed_order)
      seeds.push_back({static_cast<int>(i / E), static_cast<int>(i % E), p_use[i] * static_cast<double>(L[i / E].blob) / link_Bpus, is_static[i] != 0});
    // v0.5.0 M5: Configure VRAM L1 dynamic eviction policy (S3-FIFO default in non-repro mode; VX_S3_EVICT=s3fifo|lrfu|val).
    if (!cfg.reproducible) {
      EvictPolicy ep = EvictPolicy::S3Fifo;
      if (const char* s = std::getenv("VX_S3_EVICT"); s && *s) {
        if (std::strcmp(s, "val") == 0 || std::strcmp(s, "0") == 0) ep = EvictPolicy::Value;
        else if (std::strcmp(s, "lrfu") == 0 || std::strcmp(s, "2") == 0) ep = EvictPolicy::Lrfu;
        else ep = EvictPolicy::S3Fifo;
      } else if (const char* sf = std::getenv("VX_S3_FIFO"); sf && *sf && std::atoi(sf) == 0) {
        ep = EvictPolicy::Value;
      }
      double lam = 0.02;
      if (const char* sl = std::getenv("VX_S3_LRFU_LAMBDA"); sl && *sl) {
        const double v = std::atof(sl);
        if (std::isfinite(v) && v > 0.0 && v <= 1.0) lam = v;
      }
      mk->set_evict_policy(ep, lam);
    }
    const auto landed = mk->seed(seeds);
    const char* env_fl = std::getenv("VX_FAST_LOAD");
    const bool fast_load = !env_fl || !*env_fl || std::atoi(env_fl) != 0;
    if (cfg.tier) {
      cfg.tier->materialize_pool();
      if (!cfg.tier->reg_note().empty()) {
        prepared.ram_budget_bytes = cfg.tier->ram_bytes();
      } else if (cfg.tier->ram_bytes() != prepared.ram_budget_bytes) {
        fail("s3: materialized tier RAM differs from sealed prepared layout");
      }
      copy_to_vram(landed);
    } else if (!fast_load) {
      copy_to_vram(landed);
    }
    // pinned RAM pool: every expert outside the static zone, [gate | up | down], first touch across allowed load cores
    host_ptr.assign(static_cast<size_t>(NL) * E, 0);
    hex.assign(static_cast<size_t>(NL) * E, {});
    expert_numa_node.assign(static_cast<size_t>(NL) * E, -1);
    std::vector<std::pair<size_t, uint64_t>> jobs;  // item, offset
    uint64_t off = 0, span_mark = 0;
    for (size_t i = 0; i < p_use.size(); ++i)
      if (!is_static[i]) {
        if (off - span_mark >= (256ULL << 20)) {
          off = (off + 4095ULL) & ~4095ULL;
          span_mark = off;
        }
        jobs.push_back({i, off});
        off += (static_cast<uint64_t>(L[i / E].blob) + 15ULL) & ~15ULL;
      }
    ram_expert_bytes = off;
    if (cfg.tier) {  // S5: the RAM tier holds the next most valuable experts outside VRAM, read from the SSD
      place_tier(placed_order);
      off = 0;
    }
    if (off) {
      pool_size = (off + 4096 + (2u << 20) - 1) / (2u << 20) * (2u << 20);
      thp_before_kb = linux_anon_hugepages_kb();
#if defined(VX_ENABLE_TEST_HOOKS)
      const int test_fail_reg = std::getenv("VX_TEST_FAIL_HOST_REG") ? std::atoi(std::getenv("VX_TEST_FAIL_HOST_REG")) : 0;
#else
      constexpr int test_fail_reg = 0;
#endif
      const char* env_uma_ha = std::getenv("VX_UMA_HOST_ALLOC");
      const bool want_uma_ha = uma_full_pool && env_uma_ha && *env_uma_ha && std::atoi(env_uma_ha) != 0;
      bool direct_pin_chunks = false;
#if defined(_WIN32)
      const char* env_wdp = std::getenv("VX_WIN_DIRECT_PIN");
      const bool want_win_direct = !uma_full_pool && test_fail_reg == 0 && !jobs.empty() &&
                                   (!env_wdp || !*env_wdp || std::atoi(env_wdp) != 0);
      if (want_win_direct) {
        // On Windows WDDM, large anonymous cudaHostRegister() fails and falls back to 256 MB cudaHostAlloc chunks,
        // which previously doubled peak host RAM and triggered pagefile thrashing during a single-threaded memcpy.
        // Allocate the <= 256 MB pinned chunks directly first so worker threads populate them in one pass (1x RAM).
        size_t c0 = 0;
        cudaError_t dp_err = cudaSuccess;
        while (c0 < jobs.size()) {
          size_t c1 = c0;
          uint64_t ch_bytes = 0;
          while (c1 < jobs.size()) {
            const uint64_t eb = (static_cast<uint64_t>(L[jobs[c1].first / E].blob) + 15ULL) & ~15ULL;
            if (c1 > c0 && ch_bytes + eb > (256ULL << 20)) break;
            ch_bytes += eb;
            ++c1;
          }
          void* ch_host = nullptr;
          dp_err = cudaHostAlloc(&ch_host, static_cast<size_t>(ch_bytes), cudaHostAllocMapped | cudaHostAllocPortable);
          if (dp_err != cudaSuccess) {
            (void)cudaGetLastError();
            break;
          }
          pool_fallback_chunks.push_back(ch_host);
          uint8_t* ch_dev = nullptr;
          dp_err = cudaHostGetDevicePointer(reinterpret_cast<void**>(&ch_dev), ch_host, 0);
          if (dp_err != cudaSuccess) {
            (void)cudaGetLastError();
            break;
          }
          if (!pool_dev) pool_dev = ch_dev;
          uint64_t local_off = 0;
          for (size_t q = c0; q < c1; ++q) {
            const size_t it = jobs[q].first;
            const uint64_t eb = (static_cast<uint64_t>(L[it / E].blob) + 15ULL) & ~15ULL;
            host_ptr[it] = reinterpret_cast<uint64_t>(ch_dev + local_off);
            hex[it].blob = static_cast<const uint8_t*>(ch_host) + local_off;
            local_off += eb;
          }
          c0 = c1;
        }
        if (dp_err == cudaSuccess) {
          direct_pin_chunks = true;
          pool = nullptr;
          pool_size = 0;
          place_note += std::format("direct-pinned {} cudaHostAllocMapped chunks (~256 MB); ", pool_fallback_chunks.size());
        } else {
          for (void* p : pool_fallback_chunks) if (p) (void)cudaFreeHost(p);
          pool_fallback_chunks.clear();
          std::fill(host_ptr.begin(), host_ptr.end(), 0);
          for (auto& hx : hex) hx.blob = nullptr;
          pool_dev = nullptr;
          vx::fail_resource(-1,
              "s3: direct host pinning of {:.2f} GB RAM expert pool failed (cudaHostAlloc 256 MB chunks: {}): "
              "increase Windows virtual memory commit / close background GPU apps (WDDM pins at most ~50% of physical RAM for CUDA host memory), "
              "enable the S5 SSD tier, or lower --ram-budget / s3:ram_gb",
              static_cast<double>(pool_size) / 1e9, cudaGetErrorString(dp_err));
        }
      }
#endif
      if (!direct_pin_chunks) {
        if (want_uma_ha) {
          if (cudaHostAlloc(&pool, pool_size, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
            pool_host_alloc = true;
          } else {
            (void)cudaGetLastError();
            pool = st_pool_alloc(pool_size);
          }
        } else {
          pool = st_pool_alloc(pool_size);
        }
      }
      std::vector<int> w_nodes;
      std::vector<int> job_pref_nodes;
      int pref_node = -1;
#if defined(__linux__)
      pref_node = stage_numa_node();
      if (!pool_host_alloc) {
        if (pref_node >= 0) {
          if (!st_prefer_node(pool, pool_size, pref_node) && cfg.pool_node >= 0)
            place_note += std::format("pool_node {}: mbind preferred failed (errno {}); ", pref_node, errno);
        } else {
          for (const auto& c : cfg.cpu.p_cpus)
            if (c.numa_node >= 0 && std::find(w_nodes.begin(), w_nodes.end(), c.numa_node) == w_nodes.end())
              w_nodes.push_back(c.numa_node);
          if (w_nodes.size() > 1 && !jobs.empty()) {
            const size_t nw = w_nodes.size();
            std::vector<uint64_t> avail(nw, 0), quota(nw, 0);
            uint64_t sum_avail = 0;
            for (size_t ni = 0; ni < nw; ++ni) {
              avail[ni] = st_node_avail_bytes(w_nodes[ni]);
              sum_avail += avail[ni];
            }
            const uint64_t equal_q = (pool_size + nw - 1) / nw;
            uint64_t assigned = 0;
            for (size_t ni = 0; ni < nw; ++ni) {
              quota[ni] = avail[ni] > 0 ? std::min(equal_q, avail[ni]) : equal_q;
              assigned += quota[ni];
            }
            if (assigned < pool_size && sum_avail > assigned) {
              uint64_t rem = pool_size - assigned;
              for (size_t ni = 0; ni < nw && rem > 0; ++ni) {
                if (avail[ni] > quota[ni]) {
                  const uint64_t add = std::min(rem, avail[ni] - quota[ni]);
                  quota[ni] += add;
                  rem -= add;
                }
              }
            }
            job_pref_nodes.resize(jobs.size(), w_nodes[0]);
            std::vector<uint64_t> used_n(nw, 0);
            for (size_t q = 0; q < jobs.size(); ++q) {
              const uint64_t jb = static_cast<uint64_t>(L[jobs[q].first / E].blob);
              size_t pick = (q / 8) % nw;
              for (size_t step = 0; step < nw; ++step) {
                const size_t cand = (pick + step) % nw;
                if (used_n[cand] + jb <= quota[cand]) {
                  pick = cand;
                  break;
                }
              }
              used_n[pick] += jb;
              job_pref_nodes[q] = w_nodes[pick];
            }
          }
        }
      }
#else
      for (const auto& c : cfg.cpu.p_cpus)
        if (c.numa_node >= 0 && std::find(w_nodes.begin(), w_nodes.end(), c.numa_node) == w_nodes.end())
          w_nodes.push_back(c.numa_node);
#endif
      const std::vector<platform::LogicalCpu> load_cpus = fast_load ? stage_load_cpus() : cfg.cpu.p_cpus;
      const auto& cpus = !load_cpus.empty() ? load_cpus : cfg.cpu.p_cpus;
      int nt = std::max<int>(1, std::min<int>(32, cpus.empty() ? 8 : static_cast<int>(cpus.size())));
      if (!fast_load) {
        int cap = cfg.load_threads > 0 ? cfg.load_threads : 0;
        if (const char* env_lt = std::getenv("VX_LOAD_THREADS"); env_lt && std::atoi(env_lt) > 0)
          cap = std::atoi(env_lt);
        if (cap > 0) nt = std::min(nt, cap);
      }
      const char* env_hseq = std::getenv("VX_HDD_SEQ_LOAD");
      const bool seq_tensor_pass = (nt == 1) && (!env_hseq || !*env_hseq || std::atoi(env_hseq) != 0);
      if (seq_tensor_pass) {
        // Single-threaded HDD load: copy each layer's gate/up/down slabs in ascending mapped-address order
        // (3 sequential ~180 MB passes per layer instead of 3x256 interleaved seeks across separate GGUF tensors).
        // Run on a dedicated loader thread so pinning/NUMA policy does not leak onto the caller thread.
        std::thread loader([&] {
          int thr_node = -1;
          if (!cpus.empty()) {
            platform::pin_current_thread(cpus.front());
            thr_node = cpus.front().numa_node;
          }
#if defined(__linux__)
          int cur_bind = -1;
          const bool multi_numa_touch = !pool_host_alloc && cfg.pool_node < 0 && w_nodes.size() > 1;
#endif
          size_t q0 = 0;
          while (q0 < jobs.size()) {
            const size_t layer_idx = jobs[q0].first / E;
            size_t q1 = q0 + 1;
            while (q1 < jobs.size() && (jobs[q1].first / E) == layer_idx) ++q1;
            const LayerBind& w = L[layer_idx];
            std::pair<uintptr_t, int> passes[3] = {
                {reinterpret_cast<uintptr_t>(w.gate_host), 0},
                {reinterpret_cast<uintptr_t>(w.up_host), 1},
                {reinterpret_cast<uintptr_t>(w.down_host), 2},
            };
            std::sort(passes, passes + 3,
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            for (int p = 0; p < 3; ++p) {
              const int kind = passes[p].second;
              for (size_t q = q0; q < q1; ++q) {
                const size_t it = jobs[q].first;
                int item_node = pref_node >= 0 ? pref_node : thr_node;
#if defined(__linux__)
                if (multi_numa_touch) {
                  const int want_node = q < job_pref_nodes.size() ? job_pref_nodes[q] : w_nodes[(q / 8) % w_nodes.size()];
                  if (want_node != cur_bind) {
                    st_thread_prefer_node(want_node);
                    cur_bind = want_node;
                  }
                  item_node = want_node;
                }
#endif
                if (p == 0) expert_numa_node[it] = static_cast<int8_t>(std::clamp(item_node, -1, 127));
                const int e = static_cast<int>(it % E);
                uint8_t* d = direct_pin_chunks ? const_cast<uint8_t*>(hex[it].blob)
                                               : (static_cast<uint8_t*>(pool) + jobs[q].second);
                if (kind == 0) {
                  if (w.lane_from_canon) {
                    const int bt = kern::lane::base(static_cast<int>(w.t_gu));
                    kern::lane::to_lane_matrix(bt, w.gate_host + static_cast<int64_t>(e) * w.slab_gu, d, FF, w.gu_row);
                  } else {
                    std::memcpy(d, w.gate_host + static_cast<int64_t>(e) * w.slab_gu, w.slab_gu);
                  }
                } else if (kind == 1) {
                  if (w.lane_from_canon) {
                    const int bt = kern::lane::base(static_cast<int>(w.t_gu));
                    kern::lane::to_lane_matrix(bt, w.up_host + static_cast<int64_t>(e) * w.slab_gu, d + w.slab_gu, FF, w.gu_row);
                  } else {
                    std::memcpy(d + w.slab_gu, w.up_host + static_cast<int64_t>(e) * w.slab_gu, w.slab_gu);
                  }
                } else {
                  std::memcpy(d + 2 * w.slab_gu, w.down_host + static_cast<int64_t>(e) * w.slab_down, w.slab_down);
                }
              }
            }
            q0 = q1;
          }
#if defined(__linux__)
          if (cur_bind >= 0) st_thread_default_policy();
#endif
        });
        loader.join();
        place_note += "hdd-seq-load; ";
      } else {
        std::atomic<size_t> next{0};
        std::vector<std::thread> th;
        struct JoinGuard {
          std::vector<std::thread>& v;
          ~JoinGuard() {
            for (auto& t : v)
              if (t.joinable()) t.join();
          }
        } jg{th};
        for (int t = 0; t < nt; ++t)
          th.emplace_back([&, t] {
            int thr_node = -1;
            if (!cpus.empty()) {
              const auto& lc = cpus[static_cast<size_t>(t) % cpus.size()];
              platform::pin_current_thread(lc);
              thr_node = lc.numa_node;
            }
#if defined(__linux__)
            int cur_bind = -1;
#endif
            for (;;) {
              const size_t q = next.fetch_add(1);
              if (q >= jobs.size()) break;
              int item_node = pref_node >= 0 ? pref_node : thr_node;
#if defined(__linux__)
              if (!pool_host_alloc && cfg.pool_node < 0 && w_nodes.size() > 1) {
                const int want_node = q < job_pref_nodes.size() ? job_pref_nodes[q] : w_nodes[(q / 8) % w_nodes.size()];
                if (want_node != cur_bind) {
                  st_thread_prefer_node(want_node);
                  cur_bind = want_node;
                }
                item_node = want_node;
              }
#endif
              const size_t it = jobs[q].first;
              expert_numa_node[it] = static_cast<int8_t>(std::clamp(item_node, -1, 127));
              const LayerBind& w = L[it / E];
              const int e = static_cast<int>(it % E);
              uint8_t* d = direct_pin_chunks ? const_cast<uint8_t*>(hex[it].blob)
                                             : (static_cast<uint8_t*>(pool) + jobs[q].second);
              if (w.lane_from_canon) {
                const int bt = kern::lane::base(static_cast<int>(w.t_gu));
                kern::lane::to_lane_matrix(bt, w.gate_host + static_cast<int64_t>(e) * w.slab_gu, d, FF, w.gu_row);
                kern::lane::to_lane_matrix(bt, w.up_host + static_cast<int64_t>(e) * w.slab_gu, d + w.slab_gu, FF, w.gu_row);
              } else {
                std::memcpy(d, w.gate_host + static_cast<int64_t>(e) * w.slab_gu, w.slab_gu);
                std::memcpy(d + w.slab_gu, w.up_host + static_cast<int64_t>(e) * w.slab_gu, w.slab_gu);
              }
              std::memcpy(d + 2 * w.slab_gu, w.down_host + static_cast<int64_t>(e) * w.slab_down, w.slab_down);
            }
#if defined(__linux__)
            if (cur_bind >= 0) st_thread_default_policy();
#endif
          });
        for (auto& t : th) t.join();
      }
      if (!pool_host_alloc && !direct_pin_chunks) record_pool_placement();
      if (direct_pin_chunks) {
        // Already pinned & mapped directly into pool_fallback_chunks.
      } else if (pool_host_alloc) {
        VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&pool_dev), pool, 0));
        for (const auto& [it, o] : jobs) {
          host_ptr[it] = reinterpret_cast<uint64_t>(pool_dev + o);
          hex[it].blob = static_cast<const uint8_t*>(pool) + o;
        }
        place_note += "UMA zero-copy pool allocated via cudaHostAllocMapped; ";
      } else {
        cudaError_t reg_err = test_fail_reg > 0
                                  ? cudaErrorMemoryAllocation
                                  : cudaHostRegister(pool, pool_size, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (reg_err == cudaSuccess) {
          reg_err = cudaHostGetDevicePointer(reinterpret_cast<void**>(&pool_dev), pool, 0);
          if (reg_err == cudaSuccess) {
            pool_reg = true;
            for (const auto& [it, o] : jobs) {
              host_ptr[it] = reinterpret_cast<uint64_t>(pool_dev + o);
              hex[it].blob = static_cast<const uint8_t*>(pool) + o;
            }
          } else {
            (void)cudaGetLastError();
            (void)cudaHostUnregister(pool);
          }
        }
        if (reg_err != cudaSuccess) {
          (void)cudaGetLastError();
          // Contiguous multi-tens-of-GB cudaHostRegister can fail on drivers/IOMMUs that allow ~256 MB page-aligned spans.
          // Split at 4096-byte page-aligned expert boundaries so no expert straddles two registered spans.
          size_t q0 = 0;
          uint64_t span_off = 0;
          cudaError_t span_err = cudaSuccess;
          while (q0 < jobs.size()) {
            size_t q1 = q0 + 1;
            while (q1 < jobs.size() && ((jobs[q1].second & 4095ULL) != 0 || (jobs[q1].second - span_off) < (256ULL << 20))) ++q1;
            const uint64_t next_off = q1 < jobs.size() ? jobs[q1].second : pool_size;
            const size_t span_len = static_cast<size_t>(next_off - span_off);
            span_err = test_fail_reg >= 2
                           ? cudaErrorMemoryAllocation
                           : cudaHostRegister(static_cast<uint8_t*>(pool) + span_off, span_len,
                                              cudaHostRegisterMapped | cudaHostRegisterPortable);
            if (span_err != cudaSuccess) {
              (void)cudaGetLastError();
              break;
            }
            pool_reg_spans.push_back({span_off, span_len});
            uint8_t* span_dev = nullptr;
            span_err = cudaHostGetDevicePointer(reinterpret_cast<void**>(&span_dev), static_cast<uint8_t*>(pool) + span_off, 0);
            if (span_err != cudaSuccess) {
              (void)cudaGetLastError();
              break;
            }
            if (!pool_dev) pool_dev = span_dev;
            for (size_t q = q0; q < q1; ++q) {
              const auto [it, o] = jobs[q];
              host_ptr[it] = reinterpret_cast<uint64_t>(span_dev + (o - span_off));
              hex[it].blob = static_cast<const uint8_t*>(pool) + o;
            }
            span_off = next_off;
            q0 = q1;
          }
          if (span_err != cudaSuccess) {
            for (const auto& [off_s, _] : pool_reg_spans) cudaHostUnregister(static_cast<uint8_t*>(pool) + off_s);
            pool_reg_spans.clear();
            pool_dev = nullptr;
            bool recovered_ha = false;
            void* ha_pool = nullptr;
            if (uma_full_pool && test_fail_reg == 0 &&
                cudaHostAlloc(&ha_pool, pool_size, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
              std::memcpy(ha_pool, pool, static_cast<size_t>(off));
              st_pool_free(pool, pool_size);
              pool = ha_pool;
              pool_host_alloc = true;
              VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&pool_dev), pool, 0));
              for (const auto& [it, o] : jobs) {
                host_ptr[it] = reinterpret_cast<uint64_t>(pool_dev + o);
                hex[it].blob = static_cast<const uint8_t*>(pool) + o;
              }
              place_note += "UMA zero-copy fallback to cudaHostAllocMapped; ";
              recovered_ha = true;
            } else if ((test_fail_reg == 0 || test_fail_reg == 2) && !jobs.empty()) {
              (void)cudaGetLastError();
              // WSL2 (/dev/dxg) and some WDDM/IOMMU setups reject cudaHostRegister on anonymous mappings while still
              // permitting <= 256 MB cudaHostAllocMapped chunks up to the driver's non-paged/pinned ceiling.
              size_t c0 = 0;
#if defined(__linux__)
              uint64_t released_src_off = 0;
#endif
              bool chunk_ok = true;
              while (c0 < jobs.size()) {
                size_t c1 = c0;
                uint64_t ch_bytes = 0;
                while (c1 < jobs.size()) {
                  const uint64_t eb = (static_cast<uint64_t>(L[jobs[c1].first / E].blob) + 15ULL) & ~15ULL;
                  if (c1 > c0 && ch_bytes + eb > (256ULL << 20)) break;
                  ch_bytes += eb;
                  ++c1;
                }
                void* ch_host = nullptr;
                const cudaError_t ce = cudaHostAlloc(&ch_host, static_cast<size_t>(ch_bytes),
                                                     cudaHostAllocMapped | cudaHostAllocPortable);
                if (ce != cudaSuccess) {
                  (void)cudaGetLastError();
                  span_err = ce;
                  chunk_ok = false;
                  break;
                }
                pool_fallback_chunks.push_back(ch_host);
                uint8_t* ch_dev = nullptr;
                const cudaError_t de = cudaHostGetDevicePointer(reinterpret_cast<void**>(&ch_dev), ch_host, 0);
                if (de != cudaSuccess) {
                  (void)cudaGetLastError();
                  span_err = de;
                  chunk_ok = false;
                  break;
                }
                if (!pool_dev) pool_dev = ch_dev;
                uint64_t local_off = 0;
                for (size_t q = c0; q < c1; ++q) {
                  const auto [it, src_off] = jobs[q];
                  const size_t raw_b = static_cast<size_t>(L[it / E].blob);
                  const uint64_t eb = (static_cast<uint64_t>(raw_b) + 15ULL) & ~15ULL;
                  uint8_t* dst = static_cast<uint8_t*>(ch_host) + local_off;
                  std::memcpy(dst, static_cast<const uint8_t*>(pool) + src_off, raw_b);
                  host_ptr[it] = reinterpret_cast<uint64_t>(ch_dev + local_off);
                  hex[it].blob = dst;
                  local_off += eb;
                }
#if defined(__linux__)
                const uint64_t rel_end =
                    c1 < jobs.size() ? (jobs[c1].second & ~uint64_t{4095}) : static_cast<uint64_t>(pool_size);
                if (rel_end > released_src_off) {
                  (void)madvise(static_cast<uint8_t*>(pool) + released_src_off,
                                static_cast<size_t>(rel_end - released_src_off), MADV_DONTNEED);
                  released_src_off = rel_end;
                }
#endif
                c0 = c1;
              }
              if (chunk_ok) {
                st_pool_free(pool, pool_size);
                pool = nullptr;
                pool_size = 0;
                place_note += std::format("fallback to {} cudaHostAllocMapped chunks (~256 MB); ", pool_fallback_chunks.size());
                recovered_ha = true;
              } else {
                for (void* p : pool_fallback_chunks) if (p) cudaFreeHost(p);
                pool_fallback_chunks.clear();
                std::fill(host_ptr.begin(), host_ptr.end(), 0);
                for (auto& hx : hex) hx.blob = nullptr;
                pool_dev = nullptr;
              }
            }
            if (!recovered_ha) {
#if defined(_WIN32)
              const char* os_hint =
                  "increase Windows virtual memory commit / close background GPU apps (WDDM pins at most ~50% of physical RAM for CUDA host memory), "
                  "enable the S5 SSD tier, or lower --ram-budget / s3:ram_gb";
#elif defined(__linux__)
              bool is_wsl = std::filesystem::exists("/proc/sys/fs/binfmt_misc/WSLInterop");
              if (!is_wsl) {
                std::ifstream fv("/proc/version");
                std::string ver;
                std::getline(fv, ver);
                if (ver.find("microsoft") != std::string::npos || ver.find("WSL") != std::string::npos) is_wsl = true;
              }
              const char* os_hint = is_wsl
                  ? "WSL2 /dev/dxg caps pinned host memory below total VM RAM; increase [wsl2] memory=... in %USERPROFILE%\\.wslconfig, "
                    "enable the S5 SSD tier, or lower --ram-budget / s3:ram_gb"
                  : "raise locked-memory limit (ulimit -l unlimited / systemd LimitMEMLOCK=infinity), "
                    "enable the S5 SSD tier, or lower --ram-budget / s3:ram_gb";
#else
              const char* os_hint = "check OS locked/pinned memory limits or lower --ram-budget / s3:ram_gb";
#endif
              vx::fail_resource(-1,
                  "s3: host pinning of {:.2f} GB RAM expert pool failed (cudaHostRegister + 256 MB spans + cudaHostAlloc fallback: {}): {}",
                  static_cast<double>(pool_size) / 1e9, cudaGetErrorString(span_err), os_hint);
            }
          } else {
            place_note += std::format("registered in {} spans (~256 MB); ", pool_reg_spans.size());
          }
        }
      }
    }
    if (uma_full_pool) {
      all_vram_static = true;
      n_static = NL * E;
      n_dynamic = 0;
      vram_expert_bytes = 0;
      cfg.pull_async = false;
      cfg.sched.pull_async = false;
      cfg.pf_slots = false;
      cfg.pred = PredMode::Off;
      D.pf_slots = 0;
      if (!ssd_pf_on) D.pred_mode = 0;
      place_note += "UMA zero-copy active (0.00 GB duplicate VRAM cache, mapped host pool in D.vram_ptr); ";
    } else if (!cfg.tier && fast_load && !landed.empty()) {
      copy_to_vram(landed);
    }
    D.all_vram_static = static_at_load() ? 1 : 0;
    if (!all_vram_static) build_cpu_copies(is_static);
    avs_switch = vx_s7_opt_on() && !all_vram_static && (cfg.ws_lend || cfg.grow_margin_mb >= 0) && !cfg.tier && !cfg.reproducible &&
                 (cfg.force == PathForce::None || cfg.force == PathForce::Gpu) && !cfg.in_place && !cfg.pull_async &&
                 !cfg.pf_slots && cfg.pred == PredMode::Off && !ssd_pf_on && (cfg.a6 & 1) && !(cfg.mass_k > 0.f) && !(cfg.route_tau > 0.f) && !drain_owner &&
                 !(cfg.tail_rank >= 0 && cfg.tail_mode == 0) && !cfg.late_join &&
                 !slog && !cfg.count_sums && !cfg.miss_ranks && cfg.p1_rank < 0 && cfg.q2_rank < 0 && !cfg.tail_defer && !source_window;
    if (const char* s = std::getenv("VX_S3_AVS_SWITCH"); s && std::atoi(s) == 0) avs_switch = false;
    if (avs_switch) {
      avs_rt_dev = dalloc<int>(1);
      D.avs_rt = avs_rt_dev;
    }
    // device tables
    upload_full_table();
    mk->take_pending_patches();
    if (!cfg.tier) VX_CK(cudaMemcpy(const_cast<uint64_t*>(D.host_ptr), host_ptr.data(),
                                  host_ptr.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    D.n_cls = static_cast<int>(cls_bytes.size());
    want_given.assign(cls_bytes.size(), 0);
    // scheduler
    if (tier_fill_only && !cfg.no_demand_land) {
      bool any_free_init = false;
      for (int c = 0; c < mk->n_classes(); ++c) {
        if (mk->free_slots(c, 0) > 0) {
          any_free_init = true;
          break;
        }
      }
      if (!any_free_init) {
        cfg.no_demand_land = true;
        D.no_demand_land = 1;
        cfg.sched.g2_max = 0;
      }
    }
    SchedConfig scf = cfg.sched;
    if (scf.land_table) {  // Select landing credit by measured GPU VRAM capacity tier
      size_t fb = 0, tb = 0;
      VX_CK(cudaMemGetInfo(&fb, &tb));
      if (cfg.vram_total_cap_bytes > 0 && tb > cfg.vram_total_cap_bytes)
        tb = static_cast<size_t>(cfg.vram_total_cap_bytes);
      if (tb >= static_cast<size_t>(26e9)) scf.land_credit_us = scf.land_credit_big_us;
    }
    if (cfg.no_demand_land) scf.land_credit_us = 0.0;
    if (static_excl_active && n_dynamic == 0 && !has_future_dynamic && !all_vram_static && !cfg.tier) {
      scf.g2_max = 0;
      scf.land_credit_us = 0.0;
      scf.startup_trial = false;
    }
    scf.n_layers = NL;
    scf.n_chunks = FF / cpu::kChunk;  // 64-neuron chunks: the unit of the lane's chunk_us (per 64 neurons) and chunk_bytes
    scf.cpu_workers = static_cast<int>(cfg.cpu.p_cpus.size()) + (cfg.cpu.e_take_grade0 ? static_cast<int>(cfg.cpu.e_cpus.size()) : 0);
    if (!geom_plain)
      for (int l = 0; l < NL; ++l) scf.cpu_rounds.push_back(geom_rounds(l, scf.cpu_workers));
    scf.link_Bpus = link_Bpus;
    scf.blob.assign(NL, 0);
    double cb = 0;
    for (int l = 0; l < NL; ++l) scf.blob[l] = static_cast<double>(L[l].blob), cb += static_cast<double>(L[l].blob) / scf.n_chunks;
    scf.chunk_bytes = cb / NL;
    // Apply fixed per-chunk cost c1 only on layers with fast SIMD gate/up CPU kernels (NL3 layers use scalar
    // gate/up kernels and retain online-measured chunk latency).
    scf.tcpu_c1_layer.assign(NL, 0);
    for (int l = 0; l < NL; ++l) scf.tcpu_c1_layer[l] = (cpu::fast_gu(L[l].t_gu) || kern::lane::is_nl3(static_cast<int>(L[l].t_gu)) || kern::lane::is_nl4(static_cast<int>(L[l].t_gu))) ? 1 : 0;
    scf.chunk_us0_layer.assign(NL, 0.0);
    const bool fitq_simd_isa = cpu::is_x86_simd(cpu::select_isa()) && cfg.cpu.accum != cpu::Accum::F64 &&
                               (H > 0) && ((H % 128) == 0);
    for (int l = 0; l < NL; ++l) {
      const bool gu_fitq = quant::fitq::is_fitq(static_cast<int>(L[l].t_gu));
      const bool dn_fitq = quant::fitq::is_fitq(static_cast<int>(L[l].t_down));
      if (!gu_fitq && !dn_fitq) continue;
      bool dn_chunks_ok = true;
      if (dn_fitq) {
        if (geom.n[l] <= 0) dn_chunks_ok = false;
        for (int c = 0; c < geom.n[l]; ++c) {
          const int nn_c = geom.b[l][c + 1] - geom.b[l][c];
          if (nn_c <= 0 || (nn_c % 128) != 0) {
            dn_chunks_ok = false;
            break;
          }
        }
      }
      const bool fast_fitq_layer = fitq_simd_isa &&
                                   (!gu_fitq || cpu::fast_gu(L[l].t_gu)) &&
                                   (!dn_fitq || (cpu::fast_down(L[l].t_down) && dn_chunks_ok));
      // Full 8-wide AVX2 rotated-activation FITQ (~180 us/64n-chunk) participates in hybrid WaterFill from window 0;
      // non-SIMD / scalar / Accum::F64 falls back to the 2400 us Issue #25 prior to prevent scalar CPU stalls.
      scf.chunk_us0_layer[l] = fast_fitq_layer ? 180.0 : 2400.0;
      if (!fast_fitq_layer) scf.tcpu_c1_layer[l] = 0;
    }
    scf.n_used = NU;
    scf.cpu_off = cfg.reproducible || scf.cpu_workers == 0 || all_vram_static;
    scf.replan_g2_cap = (cfg.tier && !excl) ? 0 : std::max(16, scf.g2_max);
    if (scf.startup_trial && !scf.cpu_off && !all_vram_static) {
      scf.trial_candidates[0].g2_max = scf.g2_max;
      scf.trial_candidates[0].split = scf.policy;
      scf.trial_candidates[0].land_credit_us = scf.land_credit_us;
      if (cfg.tier && !excl) scf.trial_candidates[1].g2_max = 0;
      if (cfg.no_demand_land) scf.trial_candidates[1].land_credit_us = 0.0;
      else if (scf.trial_candidates[1].land_credit_us <= 0.0) scf.trial_candidates[1].land_credit_us = scf.land_credit_us;
      trial_active = true;
      trial_win_idx = 0;
      trial_sum_a_us = 0.0;
      trial_sum_b_us = 0.0;
    }
    sc = std::make_unique<Scheduler>(scf);
    for (int l = 0; l < NL; ++l)
      for (int e = 0; e < E; ++e) mk->set_value(l, e, p_use[static_cast<size_t>(l) * E + e] * sc->link_us(l) * sc->exposure(l));
    // CPU lane
    if (!cfg.reproducible && !all_vram_static && !cfg.cpu.p_cpus.empty()) {
      bool any_e2_q8_fmt = false;
      bool any_fitq_q8_fmt = false;
      for (int l = 0; l < NL; ++l) {
        bool layer_has_offload = cfg.tier != nullptr;
        if (!layer_has_offload) {
          for (int e = 0; e < E; ++e) {
            if (!is_static[static_cast<size_t>(l) * E + e]) {
              layer_has_offload = true;
              break;
            }
          }
        }
        if (!layer_has_offload) continue;
        const uint32_t bt = static_cast<uint32_t>(kern::lane::base(static_cast<int>(L[l].t_gu)));
        if (e2_q8_gu(bt, cfg.cpu.act_q8_nl3, cfg.cpu.act_q8_b32) && e2_q8_dn(L[l].t_down)) {
          any_e2_q8_fmt = true;
        }
        if (fitq_q8_layer(bt, L[l].t_down, H)) {
          any_fitq_q8_fmt = true;
        }
      }
#if defined(__x86_64__) || defined(_M_X64)
      const bool e2_q8_built = true;
#else
      const bool e2_q8_built = false;
#endif
      const bool simd_ok = host_cpu_has_avx2() && cpu::is_x86_simd(cpu::select_isa());
      finalize_cpu_act_q8(cfg.cpu, e2_q8_built, simd_ok, any_e2_q8_fmt, any_fitq_q8_fmt);
      if (cfg.cpu.act_q8 || cfg.cpu.act_q8_fitq) {
        q2_note += ", cpu_act=int8 (lossy)";
      }
      std::vector<LayerFmt> lf(NL);
      for (int l = 0; l < NL; ++l) {
        lf[l] = {L[l].t_gu, L[l].t_down, L[l].slab_gu, L[l].slab_down, L[l].gu_row, L[l].down_row, L[l].blob};
        lf[l].nc = geom.n[l];
        for (int c = 0; c <= geom.n[l]; ++c) lf[l].cb[c] = geom.b[l][c];
      }
      // v0.5.0 M6-A HOBBIT: when opted in (--opt-in hobbit), build compact Q4_0 (4.5 bpw) shadow blobs for
      // non-resident high-bit experts (>5 bpw, >= 15% savings) to halve CPU DRAM bandwidth on tail misses.
      if (cfg.cpu.hobbit_q4 && !cfg.reproducible && !cfg.tier) {
        size_t hobbit_cnt = 0;
        uint64_t hobbit_src_b = 0, hobbit_dst_b = 0;
        hobbit_shadows.resize(hex.size());
        for (size_t i = 0; i < hex.size(); ++i) {
          if (!hex[i].blob) continue;
          const int l = static_cast<int>(i / static_cast<size_t>(E));
          if (hobbit::build_q4_shadow_blob(L[l].t_gu, L[l].t_down, hex[i].blob, H, FF, hobbit_shadows[i])) {
            hex[i].hobbit_q4_blob = hobbit_shadows[i].data();
            ++hobbit_cnt;
            hobbit_src_b += static_cast<uint64_t>(L[l].blob);
            hobbit_dst_b += static_cast<uint64_t>(hobbit_shadows[i].size());
          }
        }
        if (hobbit_cnt > 0) {
          place_note += std::format("hobbit Q4_0 shadow {} experts ({:.2f} -> {:.2f} GB, -{:.0f}% DRAM BW); ",
                                    hobbit_cnt, hobbit_src_b / 1e9, hobbit_dst_b / 1e9,
                                    100.0 * (1.0 - static_cast<double>(hobbit_dst_b) / std::max<double>(1.0, static_cast<double>(hobbit_src_b))));
        }
      }
      {
#if defined(__linux__)
        ScopedStageNuma lane_numa_guard(stage_numa_node(), cfg.cpu.p_cpus);
#endif
        lane = std::make_unique<CpuLane>(cfg.cpu, View{sh_host, lay}, lf, E, hex, H, FF);
      }
      lane->set_drain_owner(drain_owner.get());
      if (cfg.tier) lane->set_live_blobs(cfg.tier->host_blobs());
      else if (!expert_numa_node.empty()) lane->set_expert_numa_nodes(expert_numa_node);
      if (cpu_diag) lane->set_diag(cpu_diag.get());
      if (D.dq) {  // the queue, low priority behind the areas
        DqView q;
        q.slot = dq_host, q.x = dq_xh, q.part = dq_part.data(), q.res = dq_resh, q.head = dq_headh;
        q.n = D.dq_ns, q.NC = NC;
        q.max_workers = cfg.defer_cpu_max > 0 ? cfg.defer_cpu_max : std::max(1, static_cast<int>(cfg.cpu.p_cpus.size()) / 2);
        lane->set_defer_queue(q);
      }
      lane->start();
    } else {
      cfg.cpu.act_q8 = false;
      cfg.cpu.act_q8_fitq = false;
    }
    if (D.dq && !lane) fail("s3: defer_cpu needs the CPU lane (s3:cpus=...)");
    if (prewarm_on()) {
      if (excl && !zero_wb_on && cfg.excl_wb > 0 && !wb_st) {
        VX_CK(cudaStreamCreateWithFlags(&wb_st, cudaStreamNonBlocking));
        while (wb_ev_free.size() < kWbBatches) {
          cudaEvent_t ev = nullptr;
          VX_CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
          wb_ev_free.push_back(ev);
        }
      }
      if (pre_launch_on() && cfg.pre_launch != 2 && !pre.thr.joinable()) {
        pre.ready.store(false, std::memory_order_relaxed);
        pre.thr = std::thread([this] { pre_loop(); });
        while (!pre.ready.load(std::memory_order_acquire)) std::this_thread::yield();
      }
    }
    note = std::format("s3 placement {:.1f} s: VRAM experts {:.2f} GB ({} static + {} dynamic), RAM pool {:.2f} GB, R4 {} experts ({:.2f} GB), chunk-contiguous down {} experts ({:.2f} GB), {} size classes",
                       st_now_s() - t0, used / 1e9, n_static, n_dynamic, ram_expert_bytes / 1e9, n_r4, r4_size / 1e9, n_cc, cc_size / 1e9, cls_bytes.size()) +
           (reserve ? std::format(", {:.2f} GB of VRAM left for other tracks", reserve / 1e9) : std::string()) + q2_note +
           (place_note.empty() ? std::string() : "; " + place_note) + excl_note +
           (ssd_pf_on ? std::format("; SSD prefetch (s3:ssd_pf): {} per layer, layer l+{}, row top {}, {} predictor", cfg.ssd_pf,
                                    cfg.ssd_pf_d, cfg.ssd_pf_top, cfg.ssd_pf_plain ? "plain" : "mean-gate")
                      : std::string()) +
           (cfg.pf_slots ? std::format(", pf ring {} slots ({:.1f} MB, out of the cache)", pf_ring_slots, pf_ring_bytes / 1e6) : std::string());
    if (cfg.tier) {
      const tier::TierStats ts_init = cfg.tier->stats();
      tier_last_demand_bytes = ts_init.demand_bytes;
      tier_last_demand_errors = ts_init.demand_errors;
      tier_last_gate_layers = ts_init.gate_layers;
      tier_last_meter_bytes = ts_init.meter_bytes;
      tier_last_bg_bytes = ts_init.bg_bytes;
      tier_last_meter_busy_s = ts_init.meter_busy_s;
      tier_last_memcpy_us = ts_init.memcpy_us;
    }
  }

  // S5's original placement hook: RAM residency excludes the actual VRAM seed.
  void place_tier(const std::vector<size_t>& vram_set) {
    tier::ExpertTier& t = *cfg.tier;
    std::vector<uint8_t> in_v(p_use.size(), 0);
    for (size_t i : vram_set) in_v[i] = 1;
    t.set_prior(p_use);
    std::vector<size_t> ord(p_use.size());
    for (size_t i = 0; i < ord.size(); ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return p_use[a] > p_use[b]; });
    std::vector<size_t> ram;
    if (excl && !zero_wb_on && cfg.excl_seed > 0) {  // s3:excl: the cheapest share of the VRAM seed per class keeps a RAM copy (the first victims)
      std::vector<std::vector<std::pair<double, size_t>>> by_cls(cls_bytes.size());
      for (size_t i : vram_set)
        by_cls[static_cast<size_t>(cls_of_layer[i / E])].push_back({p_use[i] / static_cast<double>(L[i / E].blob), i});
      size_t n_seed = 0;
      for (auto& v : by_cls) {
        std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        const double seed_d = (std::isfinite(cfg.excl_seed) && cfg.excl_seed > 0.0)
                                  ? std::clamp(std::ceil(cfg.excl_seed * static_cast<double>(v.size())), 0.0, static_cast<double>(v.size()))
                                  : 0.0;
        const size_t k = std::min(v.size(), static_cast<size_t>(seed_d));
        for (size_t j = 0; j < k; ++j) ram.push_back(v[j].second), excl_seed_bytes += static_cast<uint64_t>(L[v[j].second / E].blob);
        n_seed += k;
      }
      excl_note += std::format(", {} of the {} VRAM-seed experts keep a RAM copy at load", n_seed, vram_set.size());
    }
    for (size_t i : ord)
      if (!in_v[i]) ram.push_back(i);
    if (!t.cold()) t.fill(ram);
    const auto* hb = t.host_blobs();
    for (size_t i = 0; i < host_ptr.size(); ++i) host_ptr[i] = t.dev_ptr(i), hex[i].blob = hb[i].load();
    ram_expert_bytes = t.ram_bytes();
  }

  // Workspace lending: the regions are S4's own allocations, fixed for the engine's life: carve them once, largest blob class first,
  // weighted by each class's RAM-backed expert bytes (works even when static VRAM placement left arena_bytes == 0 or
  // mixed-quant GGUFs such as UD-Q4_K_XL left some size classes with n_slots == 0), 256-byte aligned slots.
  void ws_carve(const std::vector<std::pair<void*, size_t>>& regions) {
    ws_carved = true;
    uint64_t total = 0;
    for (const auto& r : regions) total += r.second;
    const int nc = mk->n_classes();
    std::vector<int> order(static_cast<size_t>(nc));
    for (int c = 0; c < nc; ++c) order[static_cast<size_t>(c)] = c;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return mk->cls(a).bytes > mk->cls(b).bytes; });
    std::vector<char> have(static_cast<size_t>(NL) * E, 0);
    for (const TablePatch& t : mk->full_table())
      if (t.value && t.index < have.size()) have[t.index] = 1;
    std::vector<uint64_t> cls_ram_b(static_cast<size_t>(nc), 0);
    std::vector<uint64_t> cls_ram_cnt(static_cast<size_t>(nc), 0);
    uint64_t sum_ram_b = 0;
    for (int l = 0; l < NL; ++l) {
      const size_t c = static_cast<size_t>(cls_of_layer[static_cast<size_t>(l)]);
      const uint64_t b = static_cast<uint64_t>(L[l].blob);
      for (int e = 0; e < E; ++e) {
        const size_t i = static_cast<size_t>(l) * E + e;
        if (!have[i] && host_ptr[i]) {
          cls_ram_b[c] += b;
          ++cls_ram_cnt[c];
          sum_ram_b += b;
        }
      }
    }
    if (sum_ram_b == 0 || regions.empty()) return;
    // When runtime static fast-path switching (avs_switch) is possible, carve enough slots for each size class's
    // non-resident experts first and distribute remaining lent space proportionally so no size class falls short
    // while other classes hold unused lent slots. Applies only when all missing experts fit with alignment slack.
    std::vector<uint64_t> need_b(static_cast<size_t>(nc), 0);
    bool need_first = false;
    uint64_t rest = 0;
    if (avs_switch) {
      uint64_t sum = 0, slack = 0;
      for (size_t i = 0; i < have.size(); ++i)
        if (!have[i] && host_ptr[i]) need_b[static_cast<size_t>(cls_of_layer[i / E])] += (mk->cls(cls_of_layer[i / E]).bytes + 255) / 256 * 256;
      for (int c = 0; c < nc; ++c) sum += need_b[static_cast<size_t>(c)], slack += (mk->cls(c).bytes + 256) * (regions.size() + 1);
      need_first = sum + slack <= total;
      rest = need_first ? total - sum - slack : 0;
    }
    std::vector<uint64_t> reg_off(regions.size(), 0);
    auto alloc_slot = [&](uint64_t bytes, uint64_t& addr_out) -> bool {
      for (size_t r = 0; r < regions.size(); ++r) {
        const uint64_t a = (reg_off[r] + 255ULL) & ~255ULL;
        if (a + bytes <= regions[r].second) {
          addr_out = reinterpret_cast<uint64_t>(regions[r].first) + a;
          reg_off[r] = a + bytes;
          return true;
        }
      }
      return false;
    };
    std::vector<std::vector<uint64_t>> cls_addrs(static_cast<size_t>(nc));
    std::vector<uint64_t> cls_got(static_cast<size_t>(nc), 0);
    // Pass 1: proportional share across every RAM-backed size class (including classes with n_slots == 0).
    for (int c : order) {
      const SlotClass& k = mk->cls(c);
      const uint64_t rb = cls_ram_b[static_cast<size_t>(c)];
      if (!k.bytes || !rb) continue;
      const double share = static_cast<double>(rb) / static_cast<double>(sum_ram_b);
      const uint64_t want = need_first ? need_b[static_cast<size_t>(c)] + (k.bytes + 256) * (regions.size() + 1) +
                                             static_cast<uint64_t>(share * static_cast<double>(rest))
                                       : static_cast<uint64_t>(share * static_cast<double>(total));
      uint64_t got = 0, addr = 0;
      while (got + k.bytes <= want && cls_addrs[static_cast<size_t>(c)].size() < cls_ram_cnt[static_cast<size_t>(c)] &&
             alloc_slot(k.bytes, addr)) {
        cls_addrs[static_cast<size_t>(c)].push_back(addr);
        got += k.bytes;
      }
      cls_got[static_cast<size_t>(c)] = got;
    }
    // Pass 2: greedily pack remaining region tail slack across classes without abandoning region tails.
    bool progress = true;
    while (progress) {
      progress = false;
      for (int c : order) {
        const SlotClass& k = mk->cls(c);
        if (!k.bytes || cls_addrs[static_cast<size_t>(c)].size() >= cls_ram_cnt[static_cast<size_t>(c)]) continue;
        uint64_t addr = 0;
        if (alloc_slot(k.bytes, addr)) {
          cls_addrs[static_cast<size_t>(c)].push_back(addr);
          cls_got[static_cast<size_t>(c)] += k.bytes;
          progress = true;
        }
      }
    }
    for (int c : order) {
      if (cls_addrs[static_cast<size_t>(c)].empty()) continue;
      ws_slots += static_cast<int>(cls_addrs[static_cast<size_t>(c)].size());
      ws_bytes_lent += cls_got[static_cast<size_t>(c)];
      mk->add_lent(c, std::move(cls_addrs[static_cast<size_t>(c)]));
    }
  }

  // Workspace lending with pre_launch / defer_after: a prefill cycle (run_begin -> ws_reclaim ... run_end -> ws_lend) can
  // arrive while the helper thread holds a pre-launched window whose before_launch ran against the prior market state
  // (victims, table patches, and g2 jobs queued in ctl with the market window open). pre_quiesce waits for the helper to
  // finish and preserves pre.live; pre_cancel_window closes the unused market window (returning victims to Ready and
  // restoring table entries on upload) and disarms ctl so any window opened without before_launch executes safely as
  // demand-miss-only; once lending finishes, pre_redo_window re-prepares the window against the updated market on the
  // caller thread. The pre_launch single-caller invariant is relaxed solely across this quiesced transition, and
  // only with the helper idle (done) and no job queued; the helper's writes are read after done's acquire.
  bool pre_cancelled = false;
  uint32_t pre_cancelled_epoch = 0;
  std::exception_ptr pre_quiesce_capture() {
    std::exception_ptr after_err = wait_async_after_nothrow();
    if (!pre.live) return after_err;
    {
      std::lock_guard<std::mutex> lk(pre.mu);
      pre.need.store(true, std::memory_order_release);  // ends a pre_launch 1 refill wait at once
    }
    pre.cv.notify_all();
    while (!pre.done.load(std::memory_order_acquire)) std::this_thread::yield();
    std::lock_guard<std::mutex> lk(pre.mu);
    std::exception_ptr err = pre.err;
    pre.err = nullptr;
    return after_err ? after_err : err;
  }
  void pre_quiesce() {
    if (std::exception_ptr err = pre_quiesce_capture()) std::rethrow_exception(err);
  }
  void pre_cancel_window() {
    if (!pre.live || pre_cancelled || all_vram_static_fast() || !mk || !ctl) return;  // static fast: its before_launch opened nothing
    mk->end_window(pre.epoch, {}, {});  // nothing landed or popped: the victims return to Ready
    ctl->armed = 0;
    ctl->n_patch = 0;
    ctl->n_g2 = 0;
    std::fill(std::begin(ctl->n_vic), std::end(ctl->n_vic), 0);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    pre_cancelled = true;
    pre_cancelled_epoch = pre.epoch;
    ++pre_cancels;
  }
  void test_ws_cycle() {
#if defined(VX_ENABLE_TEST_HOOKS)
    static const int n = [] { const char* e = std::getenv("VX_TEST_WS_CYCLE"); return e ? std::atoi(e) : 0; }();
    if (n <= 0 || !cfg.ws_lend || !ws_open || held > 0) return;
    if (++test_ws_calls % static_cast<uint64_t>(n)) return;
    ws_reclaim();
    std::vector<std::pair<int, int>> hints;
    hints.reserve(ws_last_dropped.size());
    for (int i : ws_last_dropped) hints.push_back({i / E, i % E});
    ws_lend({}, hints);
    ++test_ws_cycles;
#endif
  }
  void pre_redo_window() {
    if (!pre_cancelled) return;
    pre_cancelled = false;
    // joined in between (a reclaim without a lend after it): that window ran disarmed, nothing to prepare
    if (!pre.live || pre.epoch != pre_cancelled_epoch) return;
    before_launch_body(pre.epoch, false);  // as the helper's job: the owner's pre_join opens the CPU window
    ++pre_redos;
  }

  std::vector<std::pair<void*, size_t>> ws_combined_regions() const {
    std::vector<std::pair<void*, size_t>> out;
    if (ws_pf_active) out.insert(out.end(), ws_pf_regions.begin(), ws_pf_regions.end());
    out.insert(out.end(), ws_slot_regions.begin(), ws_slot_regions.end());
    return out;
  }

  void ws_open_combined(const std::vector<std::pair<int, int>>& hints) {
    if (cfg.uma_zerocopy || !cfg.ws_lend || ws_open) return;
    if (held > 0) fail("s3: ws_lend under a placement hold");
    const auto combined = ws_combined_regions();
    if (combined.empty()) return;
    pre_quiesce();  // add_lent, open_lent, and place_lent require the market to be between windows
    pre_cancel_window();
    if (!pre.live) flush_deferred();  // a live job flushed the deferred rest before its before_launch
    if (ws_carved && combined != ws_carved_regions) {
      mk->clear_lent();
      ws_carved = false;
      ws_slots = 0;
      ws_bytes_lent = 0;
      ws_carved_regions.clear();
    }
    if (!ws_carved) {
      ws_carve(combined);
      ws_carved_regions = combined;
    }
    if (!ws_slots) {
      pre_redo_window();
      return;
    }
    const double t0 = st_now_s();
    VX_CK(cudaDeviceSynchronize());  // S4's last kernels and copies on these buffers are done
    mk->open_lent();
    struct LentRollbackGuard {
      Impl* self;
      bool committed = false;
      ~LentRollbackGuard() {
        if (committed) return;
        try {
          if (self->ws_bg_stream) (void)cudaStreamSynchronize(self->ws_bg_stream);
          (void)self->mk->close_lent(nullptr);
          self->mk->take_pending_patches();
          self->upload_full_table();
        } catch (...) {
        }
      }
    } lent_guard{this, false};
    const uint64_t cap = cfg.ws_fill_gb < 0
                             ? ~0ull
                             : ((std::isfinite(cfg.ws_fill_gb) && cfg.ws_fill_gb > 0.0)
                                    ? static_cast<uint64_t>(std::min(cfg.ws_fill_gb * 1e9, static_cast<double>(1ull << 52)))
                                    : 0ull);
    std::vector<std::pair<int, int>> want;
    want.reserve(hints.size());
    for (const auto& [l, e] : hints) {
      if (l < 0 || l >= NL || e < 0 || e >= E) continue;
      const size_t i = static_cast<size_t>(l) * E + e;
      if (host_ptr[i] && i < hex.size() && hex[i].blob) want.push_back({l, e});
    }
    if (p_use.size() == static_cast<size_t>(NL) * E) {
      std::vector<size_t> order;
      for (size_t i = 0; i < p_use.size(); ++i)
        if (host_ptr[i] && i < hex.size() && hex[i].blob) order.push_back(i);
      std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (p_use[a] != p_use[b]) return p_use[a] > p_use[b];
        if (uniform_prior && !cfg.reproducible) {
          const size_t ea = a % static_cast<size_t>(E), eb = b % static_cast<size_t>(E);
          if (ea != eb) return ea < eb;
        }
        return a < b;
      });
      for (size_t i : order) want.push_back({static_cast<int>(i / E), static_cast<int>(i % E)});
    }
    const char* env_async = std::getenv("VX_WS_LEND_ASYNC");
    const bool async_lend_on = (env_async && *env_async) ? (std::atoi(env_async) != 0) : (!cfg.reproducible);
    const char* env_wmb = std::getenv("VX_WS_LEND_WAVE_MB");
    const int raw_wmb = (env_wmb && *env_wmb) ? std::atoi(env_wmb) : 128;
    ws_bg_wave_bytes = static_cast<uint64_t>(std::clamp(raw_wmb, 64, 4096)) << 20;
    const uint64_t eff_cap = std::min(cap, mk->lent_bytes());
    const bool post_prefill_lend = (ws_lends > 0) || !hints.empty();
    const bool use_async_waves =
        async_lend_on && post_prefill_lend && !avs_switch && !cfg.tier && !cfg.reproducible &&
        cfg.force != PathForce::Fallback && cfg.force != PathForce::Cpu &&
        eff_cap > ws_bg_wave_bytes && !want.empty();
    const uint64_t wave0_cap = use_async_waves ? std::min(cap, ws_bg_wave_bytes) : cap;
    const std::vector<Landing> placed = wave0_cap ? mk->place_lent(want, wave0_cap) : std::vector<Landing>{};
    uint64_t wave0_bytes = 0;
    if (!placed.empty()) {
      if (!ws_bg_stream) VX_CK(cudaStreamCreateWithFlags(&ws_bg_stream, cudaStreamNonBlocking));
      if (!ws_bg_ev) VX_CK(cudaEventCreateWithFlags(&ws_bg_ev, cudaEventDisableTiming));
      for (const Landing& d : placed) {
        const size_t i = static_cast<size_t>(d.layer) * E + d.expert;
        const uint8_t* src = hex[i].blob;
        const size_t b = static_cast<size_t>(L[d.layer].blob);
        VX_CK(cudaMemcpyAsync(reinterpret_cast<void*>(mk->ptr(d.layer, d.expert)), src, b, cudaMemcpyHostToDevice, ws_bg_stream));
        ws_fill_bytes += b;
        wave0_bytes += b;
      }
      VX_CK(cudaStreamSynchronize(ws_bg_stream));
    }
    upload_full_table();         // the filled Wave-0 lent slots enter the device table before the next window
    mk->take_pending_patches();  // already in it
    lent_guard.committed = true;
    ws_open = true;
    ++ws_lends;
    ws_fill_items += placed.size();
    ws_fill_s += st_now_s() - t0;
    ws_bg_want.clear();
    ws_bg_cursor = 0;
    ws_bg_rem_cap = 0;
    if (use_async_waves) {
      ws_bg_want = std::move(want);
      ws_bg_rem_cap = (cap == ~0ull) ? ~0ull : (cap > wave0_bytes ? (cap - wave0_bytes) : 0ull);
      if (!trial_active) ws_bg_launch_wave(mk->last_epoch());  // non-blocking Wave 1 DMA (deferred during startup-trial)
    }
    if (avs_switch) avs_try_on();
    pre_redo_window();  // Re-prepare the cancelled pre-launched window with the lent slots open and populated
  }

  // Workspace lending: after a prefill run (S4's buffers idle until its next run_begin): open the lent slots and fill them at once with
  // the prefill's most routed experts that have a RAM copy, so the first decode windows start warm
  void ws_lend(const std::vector<std::pair<void*, size_t>>& regions, const std::vector<std::pair<int, int>>& hints) {
    if (cfg.uma_zerocopy || !cfg.ws_lend) return;
    if (!regions.empty()) ws_pf_regions = regions;
    if (ws_open && ws_pf_active) return;
    if (ws_open && !ws_pf_active) ws_reclaim();
    ws_pf_active = true;
    ws_open_combined(hints);
  }

  // v0.5.0 M5: S4 Prefill -> S3 dynamic VRAM expert cache reuse.
  // Feeds the prompt's observed per-layer routing distribution into S3's p_use/p_short and MovingMarket
  // S3-FIFO/LRFU warmth immediately after prefill so token 0 of decode starts warm on the prompt's domain.
  void warm_from_prefill(const std::vector<uint64_t>& route_counts) {
    if (cfg.reproducible || !mk || !sc || route_counts.size() != static_cast<size_t>(NL) * static_cast<size_t>(E)) return;
    static const bool pf_reuse_on = [] {
      const char* s = std::getenv("VX_S3_PF_REUSE");
      return !s || !*s || std::atoi(s) != 0;
    }();
    if (!pf_reuse_on) return;
    const uint32_t ep = mk->last_epoch() + 1u;
    const bool has_short = p_short.size() >= static_cast<size_t>(NL) * static_cast<size_t>(E);
    const double blend = 0.40;
    for (int l = 0; l < NL; ++l) {
      uint64_t layer_tot = 0;
      const size_t row_off = static_cast<size_t>(l) * static_cast<size_t>(E);
      for (int e = 0; e < E; ++e) layer_tot += route_counts[row_off + static_cast<size_t>(e)];
      if (layer_tot == 0) continue;
      const double inv_tok = static_cast<double>(NU) / static_cast<double>(layer_tot);
      const double lu = sc->link_us(l) * sc->exposure(l);
      for (int e = 0; e < E; ++e) {
        const size_t i = row_off + static_cast<size_t>(e);
        const uint64_t cnt = route_counts[i];
        if (cnt == 0) continue;
        const double pf_p = std::min(1.0, static_cast<double>(cnt) * inv_tok);
        const double next_pu = std::max(p_use[i], (1.0 - blend) * p_use[i] + blend * pf_p);
        p_use[i] = next_pu;
        if (has_short) p_short[i] = std::max(p_short[i], pf_p);
        if (pf_p >= 0.15) mk->note_access(l, e, ep);
        const double eff_p = has_short ? std::max(next_pu, 0.70 * next_pu + 0.30 * p_short[i]) : next_pu;
        mk->set_value(l, e, eff_p * lu);
      }
    }
  }

  // Dynamic idle-slot VRAM lending (M3): lend idle request-slot GDN/Conv/KV-tail buffers into S3 dynamic
  // expert slots and safely reclaim/re-carve whenever concurrency grows or shrinks.
  void ws_set_slot_regions(const std::vector<std::pair<void*, size_t>>& extra_regions, bool allow_open_now) {
    if (cfg.uma_zerocopy || !cfg.ws_lend || !mk) return;
    if (extra_regions == ws_slot_regions) {
      if (allow_open_now && !ws_open && held == 0 && !extra_regions.empty()) ws_open_combined({});
      return;
    }
    uint64_t new_b = 0;
    for (const auto& r : extra_regions) new_b += static_cast<uint64_t>(r.second);
    const uint64_t prev_b = ws_slot_bytes_now;
    if (held > 0) {
      if (ws_open && !ws_slot_regions.empty()) fail("s3: slot_lend: slot region update under a placement hold");
      // S4 prefill reclaimed ws_open=false and holds the market while yielded/interleaved: record the updated
      // slot regions immediately so ws_open_combined() re-carves safely after hold(false) instead of overwriting
      // newly reclaimed live request GDN/Conv/KV buffers with stale regions.
      ws_slot_regions = extra_regions;
      ws_slot_bytes_now = new_b;
      if (new_b > ws_slot_bytes_peak) ws_slot_bytes_peak = new_b;
      if (new_b > prev_b) ++ws_slot_lends;
      else if (new_b < prev_b) ++ws_slot_reclaims;
      return;
    }
    const bool was_open = ws_open;
    const bool was_pf_active = ws_pf_active;
    if (ws_open || ws_carved) ws_uncarve();
    ws_slot_regions = extra_regions;
    ws_slot_bytes_now = new_b;
    if (new_b > ws_slot_bytes_peak) ws_slot_bytes_peak = new_b;
    if (new_b > prev_b) ++ws_slot_lends;
    else if (new_b < prev_b) ++ws_slot_reclaims;
    ws_pf_active = was_pf_active;
    if ((was_open || allow_open_now) && !ws_combined_regions().empty()) {
      ws_open_combined({});
    }
  }

  void ws_bg_launch_wave(uint32_t completed_epoch) noexcept {
    if (!ws_open || ws_bg_in_flight || ws_bg_want.empty() || !ws_bg_rem_cap || trial_active) return;
    const uint64_t budget = std::min(ws_bg_rem_cap, ws_bg_wave_bytes);
    std::vector<RefillTicket> tickets;
    try {
      tickets = mk->place_lent_async(ws_bg_want, budget, completed_epoch, &ws_bg_cursor, completed_epoch);
    } catch (...) {
      ws_bg_want.clear();
      ws_bg_cursor = 0;
      ws_bg_rem_cap = 0;
      return;
    }
    if (tickets.empty()) {
      ws_bg_want.clear();
      ws_bg_cursor = 0;
      ws_bg_rem_cap = 0;
      return;
    }
    auto rollback = [&]() noexcept {
      if (ws_bg_stream) (void)cudaStreamSynchronize(ws_bg_stream);
      if (mk) {
        for (const RefillTicket& t : tickets) {
          try { (void)mk->finish_refill(t, false, false); } catch (...) {}
        }
      }
      tickets.clear();
      ws_bg_want.clear();
      ws_bg_cursor = 0;
      ws_bg_rem_cap = 0;
      ws_bg_in_flight = false;
    };
    if (!ws_bg_stream && cudaStreamCreateWithFlags(&ws_bg_stream, cudaStreamNonBlocking) != cudaSuccess) {
      (void)cudaGetLastError();
      rollback();
      return;
    }
    if (!ws_bg_ev && cudaEventCreateWithFlags(&ws_bg_ev, cudaEventDisableTiming) != cudaSuccess) {
      (void)cudaGetLastError();
      rollback();
      return;
    }
    uint64_t used_b = 0;
    for (const RefillTicket& t : tickets) {
      const size_t i = static_cast<size_t>(t.layer) * E + t.expert;
      const uint8_t* src = (i < hex.size()) ? hex[i].blob : nullptr;
      const uint64_t dst = mk->ptr(t.layer, t.expert);
      const size_t b = static_cast<size_t>(L[t.layer].blob);
      if (!src || !dst ||
          cudaMemcpyAsync(reinterpret_cast<void*>(dst), src, b, cudaMemcpyHostToDevice, ws_bg_stream) != cudaSuccess) {
        (void)cudaGetLastError();
        rollback();
        return;
      }
      used_b += b;
    }
    if (cudaEventRecord(ws_bg_ev, ws_bg_stream) != cudaSuccess) {
      (void)cudaGetLastError();
      rollback();
      return;
    }
    ws_bg_tickets = std::move(tickets);
    ws_bg_in_flight = true;
    ++ws_bg_waves;
    ws_bg_items += ws_bg_tickets.size();
    ws_bg_bytes += used_b;
    ws_fill_bytes += used_b;
    ws_fill_items += ws_bg_tickets.size();
    if (ws_bg_rem_cap != ~0ull) ws_bg_rem_cap = (ws_bg_rem_cap > used_b) ? (ws_bg_rem_cap - used_b) : 0ull;
  }

  void poll_ws_bg(uint32_t epoch) {
    if (held > 0) return;
    if (ws_bg_in_flight) {
      const cudaError_t r = cudaEventQuery(ws_bg_ev);
      if (r == cudaErrorNotReady) return;
      VX_CK(r);
      for (const RefillTicket& t : ws_bg_tickets)
        if (!mk->finish_refill(t, true, false)) fail("s3: stale ws_bg refill completion epoch {} slot {}", t.epoch, t.slot);
      ws_bg_tickets.clear();
      ws_bg_in_flight = false;
    }
    if (ws_open && !trial_active && !ws_bg_want.empty() && ws_bg_rem_cap > 0) {
      ws_bg_launch_wave(epoch - 1);
    }
  }

  // Runtime static fast-path switch with workspace lending: a stage whose experts all fit in VRAM once the deferred
  // prefill workspace is lent loads in dynamic mode, then switches to the static fast path whenever lent slots hold
  // every remaining expert. Captured CUDA Graphs retain the dynamic kernel nodes, which early-exit while avs_rt_on
  // is set while the route kernel emits static cells directly. Active when every table entry is resident with no pending
  // pre-launched window or P1 lease in flight. Off: the reclaim (before S4 takes its workspace back).
  void avs_try_on() {
    if (avs_now || !avs_switch || refill_in_flight || ws_bg_in_flight || !ws_bg_want.empty() || pend_after.live || pre.live || p1_lease.active()) return;
    std::vector<char> have(static_cast<size_t>(NL) * E, 0);
    for (const TablePatch& t : mk->full_table())
      if (t.value && t.index < have.size()) have[t.index] = 1;
    if (std::find(have.begin(), have.end(), 0) != have.end()) return;
    VX_CK(cudaDeviceSynchronize());
    if (D.flags) {
      const int unset_tr = -2;
      VX_CK(cudaMemcpy(&D.flags->eff_tail_rank, &unset_tr, sizeof(int), cudaMemcpyHostToDevice));
      if (ctl) ctl->flags.eff_tail_rank = -2;
    }
    const int one = 1;
    VX_CK(cudaMemcpy(avs_rt_dev, &one, sizeof(int), cudaMemcpyHostToDevice));
    avs_nodes_enable(false);  // the dynamic S3 kernel nodes stay out of the graphs until the reclaim
    avs_now = true;
    ++avs_on_count;
  }
  void avs_off() {
    if (!avs_now) return;
    VX_CK(cudaDeviceSynchronize());
    avs_nodes_enable(true);
    const int zero = 0;
    VX_CK(cudaMemcpy(avs_rt_dev, &zero, sizeof(int), cudaMemcpyHostToDevice));
    avs_now = false;
  }

  // Workspace reclaim: before a prefill run touches its workspace: no decode kernel, demand pull or g2 copy may still use a lent slot
  void ws_reclaim() {
    ws_pf_active = false;
    if (!ws_open) {
      wait_async_after();
      return;
    }
    if (held > 0) fail("s3: ws_lend: reclaim under a placement hold");
    std::exception_ptr deferred_err = pre_quiesce_capture();  // always finish close_lent + table wipe before rethrowing
    pre_cancel_window();
    if (!pre.live) {
      try { flush_deferred(); } catch (...) { if (!deferred_err) deferred_err = std::current_exception(); }
    }
    const double t0 = st_now_s();
    VX_CK(cudaDeviceSynchronize());
    avs_off();  // the next windows run the dynamic kernels: the lent copies leave the table below
    if (refill_in_flight) {  // the cross-window refill batch is complete after the sync: publish it now (it may own lent slots)
      for (const RefillTicket& t : refill_tickets)
        if (!mk->finish_refill(t, true)) fail("s3: ws_lend: stale g2 refill completion epoch {} slot {}", t.epoch, t.slot);
      refill_published += refill_tickets.size();
      refill_tickets.clear();
      refill_in_flight = false;
    }
    if (ws_bg_in_flight) {
      for (const RefillTicket& t : ws_bg_tickets)
        if (!mk->finish_refill(t, true, false)) fail("s3: ws_lend: stale ws_bg completion epoch {} slot {}", t.epoch, t.slot);
      ws_bg_tickets.clear();
      ws_bg_in_flight = false;
    }
    ws_bg_want.clear();
    ws_bg_cursor = 0;
    ws_bg_rem_cap = 0;
    std::vector<int> dropped;
    if (!mk->close_lent(&dropped)) fail("s3: ws_lend: a lent slot is still in use at the prefill start (victim, refill or lease)");
    ws_last_dropped = dropped;
    upload_full_table();         // every lent-slot entry is 0 before S4 writes its buffers
    mk->take_pending_patches();
    ws_open = false;
    ++ws_reclaims;
    ws_dropped += dropped.size();
    ws_reclaim_s += st_now_s() - t0;
    if (deferred_err) std::rethrow_exception(deferred_err);
  }

  void ws_uncarve() {
    std::exception_ptr deferred_err;
    if (ws_open) {
      try {
        ws_reclaim();
      } catch (...) {
        deferred_err = std::current_exception();
      }
    }
    if (!ws_carved) {
      if (deferred_err) std::rethrow_exception(deferred_err);
      return;
    }
    if (held > 0) fail("s3: ws_lend: uncarve under a placement hold");
    if (std::exception_ptr err2 = pre_quiesce_capture(); err2 && !deferred_err) deferred_err = err2;
    pre_cancel_window();
    if (!pre.live) {
      try { flush_deferred(); } catch (...) { if (!deferred_err) deferred_err = std::current_exception(); }
    }
    if (ws_open) {
      (void)cudaDeviceSynchronize();
      try { avs_off(); } catch (...) {}
      if (refill_in_flight) {
        for (const RefillTicket& t : refill_tickets) (void)mk->finish_refill(t, false);
        refill_tickets.clear();
        refill_in_flight = false;
      }
      if (ws_bg_in_flight) {
        for (const RefillTicket& t : ws_bg_tickets) (void)mk->finish_refill(t, false, false);
        ws_bg_tickets.clear();
        ws_bg_in_flight = false;
      }
      ws_bg_want.clear();
      ws_bg_cursor = 0;
      ws_bg_rem_cap = 0;
      (void)mk->close_lent(nullptr);
      try { upload_full_table(); } catch (...) {}
      mk->take_pending_patches();
      ws_open = false;
    }
    mk->clear_lent();
    ws_carved = false;
    ws_slots = 0;
    ws_bytes_lent = 0;
    ws_carved_regions.clear();
    if (deferred_err) std::rethrow_exception(deferred_err);
  }

  void upload_full_table() {
    std::vector<uint64_t> vp(static_cast<size_t>(NL) * E, 0);
    if (cfg.uma_zerocopy && !cfg.tier && host_ptr.size() == vp.size()) {
      vp = host_ptr;
    } else {
      for (const TablePatch& p : mk->full_table()) vp[p.index] = p.value;
    }
    VX_CK(cudaMemcpy(D.vram_ptr, vp.data(), vp.size() * 8, cudaMemcpyHostToDevice));
  }

  // the seeded VRAM set: direct DMA from registered host pool when already packed, else parallelized double-buffered bounce
  void copy_to_vram(const std::vector<Landing>& landed) {
    if (landed.empty()) return;
    const char* env_fl = std::getenv("VX_FAST_LOAD");
    const bool fast_load = !env_fl || !*env_fl || std::atoi(env_fl) != 0;
    const bool pool_pinned_ok = !cfg.tier && fast_load && (pool_reg || pool_host_alloc || !pool_reg_spans.empty() || !pool_fallback_chunks.empty());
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
    cudaStream_t const s = sg.s;
    struct PackJob {
      int layer;
      int expert;
      size_t offset;
      size_t bytes;
      uint64_t dst;
    };
    std::vector<Landing> bounce_landed;
    bounce_landed.reserve(landed.size());
    for (const Landing& d : landed) {
      const LayerBind& w = L[d.layer];
      const size_t b = static_cast<size_t>(w.blob);
      const size_t it = static_cast<size_t>(d.layer) * static_cast<size_t>(E) + static_cast<size_t>(d.expert);
      const bool can_dma_pool = pool_pinned_ok && it < hex.size() && hex[it].blob != nullptr;
      if (can_dma_pool) {
        VX_CK(cudaMemcpyAsync(reinterpret_cast<void*>(mk->ptr(d.layer, d.expert)), hex[it].blob, b, cudaMemcpyHostToDevice, s));
      } else {
        bounce_landed.push_back(d);
      }
    }
    if (!bounce_landed.empty()) {
      const size_t bounce = 64ull << 20;
      struct BounceGuard {
        cudaStream_t st = nullptr;
        uint8_t* hb[2] = {nullptr, nullptr};
        cudaEvent_t ev[2] = {nullptr, nullptr};
        ~BounceGuard() {
          if (st) (void)cudaStreamSynchronize(st);
          for (int i = 0; i < 2; ++i) {
            if (ev[i]) (void)cudaEventDestroy(ev[i]);
            if (hb[i]) (void)cudaFreeHost(hb[i]);
          }
        }
      } bg{s};
      for (int i = 0; i < 2; ++i) {
        VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&bg.hb[i]), bounce, cudaHostAllocDefault));
        VX_CK(cudaEventCreateWithFlags(&bg.ev[i], cudaEventDisableTiming));
        VX_CK(cudaEventRecord(bg.ev[i], s));
      }
      uint8_t* const hb[2] = {bg.hb[0], bg.hb[1]};
      cudaEvent_t const ev[2] = {bg.ev[0], bg.ev[1]};
      const std::vector<platform::LogicalCpu> load_cpus = (!cfg.tier && fast_load) ? stage_load_cpus() : std::vector<platform::LogicalCpu>{};
      const int nt_pack = (!cfg.tier && fast_load)
                              ? std::max<int>(1, std::min<int>(32, load_cpus.empty() ? 8 : static_cast<int>(load_cpus.size())))
                              : 1;
      std::mutex pack_mu;
      std::condition_variable pack_cv_go, pack_cv_done;
      std::vector<PackJob> batch_jobs;
      uint8_t* batch_buf = nullptr;
      std::atomic<size_t> batch_next{0};
      size_t batch_left = 0;
      uint64_t batch_gen = 0;
      bool pack_stop = false;
      std::vector<std::thread> pack_workers;
      struct PackPoolGuard {
        std::mutex& mu;
        std::condition_variable& cv;
        bool& stop;
        std::vector<std::thread>& workers;
        ~PackPoolGuard() {
          if (!workers.empty()) {
            {
              std::lock_guard<std::mutex> lk(mu);
              stop = true;
            }
            cv.notify_all();
            for (auto& tw : workers)
              if (tw.joinable()) tw.join();
          }
        }
      } pack_guard{pack_mu, pack_cv_go, pack_stop, pack_workers};
      if (nt_pack > 1) {
        pack_workers.reserve(static_cast<size_t>(nt_pack - 1));
        for (int t = 1; t < nt_pack; ++t) {
          pack_workers.emplace_back([&, t] {
            if (!load_cpus.empty()) platform::pin_current_thread(load_cpus[static_cast<size_t>(t) % load_cpus.size()]);
            uint64_t seen_gen = 0;
            for (;;) {
              {
                std::unique_lock<std::mutex> lk(pack_mu);
                pack_cv_go.wait(lk, [&] { return pack_stop || batch_gen != seen_gen; });
                if (pack_stop) return;
                seen_gen = batch_gen;
              }
              for (;;) {
                const size_t qi = batch_next.fetch_add(1, std::memory_order_relaxed);
                if (qi >= batch_jobs.size()) break;
                const PackJob& pj = batch_jobs[qi];
                const LayerBind& w = L[pj.layer];
                uint8_t* dst_h = batch_buf + pj.offset;
                if (w.lane_from_canon) {
                  const int bt = kern::lane::base(static_cast<int>(w.t_gu));
                  kern::lane::to_lane_matrix(bt, w.gate_host + static_cast<int64_t>(pj.expert) * w.slab_gu, dst_h, FF, w.gu_row);
                  kern::lane::to_lane_matrix(bt, w.up_host + static_cast<int64_t>(pj.expert) * w.slab_gu, dst_h + w.slab_gu, FF, w.gu_row);
                } else {
                  std::memcpy(dst_h, w.gate_host + static_cast<int64_t>(pj.expert) * w.slab_gu, w.slab_gu);
                  std::memcpy(dst_h + w.slab_gu, w.up_host + static_cast<int64_t>(pj.expert) * w.slab_gu, w.slab_gu);
                }
                std::memcpy(dst_h + 2 * w.slab_gu, w.down_host + static_cast<int64_t>(pj.expert) * w.slab_down, w.slab_down);
              }
              {
                std::lock_guard<std::mutex> lk(pack_mu);
                if (--batch_left == 0) pack_cv_done.notify_one();
              }
            }
          });
        }
      }
      int cur = 0;
      size_t fill = 0;
      std::vector<PackJob> cur_jobs;
      std::vector<std::pair<size_t, uint8_t*>> tier_jobs;  // S5: blobs read by the tier into the bounce
      auto flush = [&]() {
        if (!fill) return;
        if (cfg.tier) {
          if (!tier_jobs.empty()) cfg.tier->read_into(tier_jobs, {}), tier_jobs.clear();
        } else if (!cur_jobs.empty()) {
          if (!pack_workers.empty() && cur_jobs.size() >= 2) {
            {
              std::lock_guard<std::mutex> lk(pack_mu);
              batch_jobs.swap(cur_jobs);
              batch_buf = hb[cur];
              batch_next.store(0, std::memory_order_relaxed);
              batch_left = pack_workers.size() + 1;
              ++batch_gen;
            }
            pack_cv_go.notify_all();
            for (;;) {
              const size_t qi = batch_next.fetch_add(1, std::memory_order_relaxed);
              if (qi >= batch_jobs.size()) break;
              const PackJob& pj = batch_jobs[qi];
              const LayerBind& w = L[pj.layer];
              uint8_t* dst_h = batch_buf + pj.offset;
              if (w.lane_from_canon) {
                const int bt = kern::lane::base(static_cast<int>(w.t_gu));
                kern::lane::to_lane_matrix(bt, w.gate_host + static_cast<int64_t>(pj.expert) * w.slab_gu, dst_h, FF, w.gu_row);
                kern::lane::to_lane_matrix(bt, w.up_host + static_cast<int64_t>(pj.expert) * w.slab_gu, dst_h + w.slab_gu, FF, w.gu_row);
              } else {
                std::memcpy(dst_h, w.gate_host + static_cast<int64_t>(pj.expert) * w.slab_gu, w.slab_gu);
                std::memcpy(dst_h + w.slab_gu, w.up_host + static_cast<int64_t>(pj.expert) * w.slab_gu, w.slab_gu);
              }
              std::memcpy(dst_h + 2 * w.slab_gu, w.down_host + static_cast<int64_t>(pj.expert) * w.slab_down, w.slab_down);
            }
            {
              std::unique_lock<std::mutex> lk(pack_mu);
              if (--batch_left > 0) pack_cv_done.wait(lk, [&] { return batch_left == 0; });
              cur_jobs.swap(batch_jobs);
            }
          } else {
            for (const PackJob& pj : cur_jobs) {
              const LayerBind& w = L[pj.layer];
              uint8_t* dst_h = hb[cur] + pj.offset;
              if (w.lane_from_canon) {
                const int bt = kern::lane::base(static_cast<int>(w.t_gu));
                kern::lane::to_lane_matrix(bt, w.gate_host + static_cast<int64_t>(pj.expert) * w.slab_gu, dst_h, FF, w.gu_row);
                kern::lane::to_lane_matrix(bt, w.up_host + static_cast<int64_t>(pj.expert) * w.slab_gu, dst_h + w.slab_gu, FF, w.gu_row);
              } else {
                std::memcpy(dst_h, w.gate_host + static_cast<int64_t>(pj.expert) * w.slab_gu, w.slab_gu);
                std::memcpy(dst_h + w.slab_gu, w.up_host + static_cast<int64_t>(pj.expert) * w.slab_gu, w.slab_gu);
              }
              std::memcpy(dst_h + 2 * w.slab_gu, w.down_host + static_cast<int64_t>(pj.expert) * w.slab_down, w.slab_down);
            }
          }
        }
        for (const PackJob& pj : cur_jobs)
          VX_CK(cudaMemcpyAsync(reinterpret_cast<void*>(pj.dst), hb[cur] + pj.offset, pj.bytes, cudaMemcpyHostToDevice, s));
        VX_CK(cudaEventRecord(ev[cur], s));
        cur ^= 1;
        VX_CK(cudaEventSynchronize(ev[cur]));
        cur_jobs.clear();
        fill = 0;
      };
      for (const Landing& d : bounce_landed) {
        const LayerBind& w = L[d.layer];
        const size_t b = static_cast<size_t>(w.blob);
        if (fill + b > bounce) flush();
        if (cfg.tier) {
          tier_jobs.push_back({static_cast<size_t>(d.layer) * E + static_cast<size_t>(d.expert), hb[cur] + fill});
        }
        cur_jobs.push_back(PackJob{d.layer, d.expert, fill, b, mk->ptr(d.layer, d.expert)});
        fill += b;
      }
      flush();
      VX_CK(cudaStreamSynchronize(s));
    } else {
      VX_CK(cudaStreamSynchronize(s));
    }
    VX_CK(cudaStreamDestroy(sg.s));
    sg.s = nullptr;
  }

  // CPU-only copies of RAM experts, while the RAM budget has room after the pool: R4 codes of grid gate/up (s3:r4=1:
  // lossless, checked) and the chunk-contiguous down (s3:dn_cc=1, a byte rearrangement, checked). One order for both.
  void build_cpu_copies(const std::vector<uint8_t>& is_static = {}) {
    // only against a known RAM budget (the planner's share of this machine): an unknown budget never fills RAM with copies
    if ((cfg.r4 || cfg.dn_cc) && cfg.ram_budget_gb < 0)  // Emit an explicit note instead of silently skipping auxiliary copies
      place_note += "R4 / down copies requested but the RAM budget is not known (ram_gb / --expert-ram-gb): none made; ";
    if ((!cfg.r4 && !cfg.dn_cc) || cfg.ram_budget_gb < 0) return;
    const uint64_t total_cap = (std::isfinite(cfg.ram_budget_gb) && cfg.ram_budget_gb > 0.0)
                                   ? static_cast<uint64_t>(std::min(cfg.ram_budget_gb * 1e9, static_cast<double>(1ull << 52)))
                                   : 0ull;
    uint64_t room = total_cap > ram_expert_bytes ? total_cap - ram_expert_bytes : 0;
    // Allocate auxiliary CPU copies in descending order of P(used in a window) among RAM-resident experts outside
    // initial VRAM placement until the host RAM budget is reached. Populate chunk-contiguous down copies in pass 1
    // and R4 gate/up re-encodings in pass 2 (down layout yields much higher latency reduction per MB than R4).
    // IQ2_S uses R4 only when r4=2 because 4-bit re-encoding expands its footprint.
    const size_t per_codes = static_cast<size_t>(FF) * H;  // gate + up codes: 2 x FF x H / 2
    auto want_r4 = [&](int l) { return cfg.r4 && cpu::r4_supported(L[l].t_gu) && (kern::lane::base(static_cast<int>(L[l].t_gu)) != 22 || cfg.r4_iq2s); };
    auto want_cc = [&](int l) { return cfg.dn_cc && cpu::down_col_offset(L[l].t_down, cpu::kChunk) > 0 && FF % cpu::kChunk == 0; };
    struct Job {
      int l, e;
      size_t off, bytes;
      bool cc;  // false = R4 codes + headers, true = chunk-contiguous down
    };
    std::vector<std::pair<double, std::pair<int, int>>> cand_ram, cand_vram, cand;
    for (int l = 0; l < NL; ++l) {
      if (!want_r4(l) && !want_cc(l)) continue;
      for (int e = 0; e < E; ++e) {
        const size_t i = static_cast<size_t>(l) * E + e;
        if (i < is_static.size() && is_static[i]) continue;  // static VRAM experts never run on the CPU lane
        if (hex[i].blob && !mk->pinned(l, e)) {
          if (!mk->resident(l, e)) cand_ram.push_back({p_use[i], {l, e}});
          else cand_vram.push_back({p_use[i], {l, e}});
        }
      }
    }
    std::stable_sort(cand_ram.begin(), cand_ram.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::stable_sort(cand_vram.begin(), cand_vram.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<Job> jobs;
    size_t total_r4 = 0, total_cc = 0;
    auto alloc_tier = [&](const auto& list, bool do_cc) {
      for (const auto& [v, le] : list) {
        const int l = le.first;
        if (do_cc) {
          const size_t per = static_cast<size_t>(L[l].slab_down);
          if (!want_cc(l) || per > room) continue;
          room -= per;
          jobs.push_back({l, le.second, total_cc, per, true});
          total_cc += per;
        } else {
          const size_t per = per_codes + static_cast<size_t>(2) * FF * (H / 256) * cpu::r4_header_bytes(L[l].t_gu);
          if (!want_r4(l) || per > room) continue;
          room -= per;
          jobs.push_back({l, le.second, total_r4, per, false});
          total_r4 += per;
        }
      }
    };
    alloc_tier(cand_ram, true);
    alloc_tier(cand_ram, false);
    alloc_tier(cand_vram, true);
    alloc_tier(cand_vram, false);
    if (jobs.empty()) return;
    std::vector<int> w_nodes;
    for (const auto& c : cfg.cpu.p_cpus)
      if (c.numa_node >= 0 && std::find(w_nodes.begin(), w_nodes.end(), c.numa_node) == w_nodes.end())
        w_nodes.push_back(c.numa_node);
    const int pref_node = stage_numa_node();
    if (total_r4) {
      r4_size = (total_r4 + (2u << 20)) / (2u << 20) * (2u << 20);
      r4buf = static_cast<uint8_t*>(st_pool_alloc(r4_size));
#if defined(__linux__)
      if (pref_node >= 0) st_prefer_node(r4buf, r4_size, pref_node);
#endif
    }
    if (total_cc) {
      cc_size = (total_cc + (2u << 20)) / (2u << 20) * (2u << 20);
      ccbuf = static_cast<uint8_t*>(st_pool_alloc(cc_size));
#if defined(__linux__)
      if (pref_node >= 0) st_prefer_node(ccbuf, cc_size, pref_node);
#endif
    }
    std::atomic<size_t> next{0};
    std::atomic<long> bad{0};
    const char* env_fl_cc = std::getenv("VX_FAST_LOAD");
    const bool fast_load_cc = !env_fl_cc || !*env_fl_cc || std::atoi(env_fl_cc) != 0;
    const std::vector<platform::LogicalCpu> load_cpus_cc = fast_load_cc ? stage_load_cpus() : cfg.cpu.p_cpus;
    const auto& cpus = !load_cpus_cc.empty() ? load_cpus_cc : cfg.cpu.p_cpus;
    const int nt = std::max<int>(1, std::min<int>(32, cpus.empty() ? 8 : static_cast<int>(cpus.size())));
    std::vector<std::thread> th;
    struct JoinGuard {
      std::vector<std::thread>& v;
      ~JoinGuard() {
        for (auto& t : v)
          if (t.joinable()) t.join();
      }
    } jg{th};
    for (int t = 0; t < nt; ++t)
      th.emplace_back([&, t] {
        if (!cpus.empty()) platform::pin_current_thread(cpus[static_cast<size_t>(t) % cpus.size()]);
#if defined(__linux__)
        int cur_bind = -1;
#endif
        for (;;) {
          const size_t q = next.fetch_add(1);
          if (q >= jobs.size()) break;
#if defined(__linux__)
          if (cfg.pool_node < 0 && w_nodes.size() > 1) {
            const int want_node = w_nodes[(q / 8) % w_nodes.size()];
            if (want_node != cur_bind) {
              st_thread_bind_node(want_node);
              cur_bind = want_node;
            }
          }
#endif
          const Job& j = jobs[q];
          const LayerBind& w = L[j.l];
          HostExpert& he = hex[static_cast<size_t>(j.l) * E + j.e];
          if (j.cc) {  // chunk c: its column slice of every down row, rows back to back (geometry: at H x its column offset)
            uint8_t* d = ccbuf + j.off;
            const uint8_t* s = he.blob + 2 * w.slab_gu;
            for (int c = 0; c < geom.n[j.l]; ++c) {
              const size_t o = static_cast<size_t>(cpu::down_col_offset(w.t_down, geom.b[j.l][c]));
              const size_t sl = static_cast<size_t>(cpu::down_col_offset(w.t_down, geom.b[j.l][c + 1])) - o;
              for (int r = 0; r < H; ++r) std::memcpy(d + static_cast<size_t>(H) * o + static_cast<size_t>(r) * sl, s + static_cast<size_t>(r) * w.down_row + o, sl);
            }
            he.down_cc = d;
            continue;
          }
          uint8_t* codes = r4buf + j.off;
          uint8_t* hdr = codes + per_codes;
          const size_t cbytes = static_cast<size_t>(FF) * H / 2;
          const size_t hbytes = static_cast<size_t>(FF) * (H / 256) * cpu::r4_header_bytes(w.t_gu);
          long b = cpu::r4_recode(w.t_gu, he.blob, static_cast<size_t>(w.gu_row), FF, H, codes, hdr);
          b += cpu::r4_recode(w.t_gu, he.blob + w.slab_gu, static_cast<size_t>(w.gu_row), FF, H, codes + cbytes, hdr + hbytes);
          if (b) bad += b;
          he.r4_codes = codes;
          he.r4_hdr = hdr;
        }
#if defined(__linux__)
        if (cur_bind >= 0) st_thread_default_policy();
#endif
      });
    for (auto& t : th) t.join();
    if (bad.load()) fail("s3: R4 re-encoding found {} values without a code (unexpected codebook values)", bad.load());
    // bit checks, the first copied expert of every layer: R4 decode against the reference dequant (every gate row), the
    // down copy against the slab (every chunk slice of every row)
    std::vector<float> ya(H), yb(H);
    std::vector<char> seen(static_cast<size_t>(NL) * 2, 0);
    for (const Job& j : jobs) {
      const int l = j.l;
      if (seen[static_cast<size_t>(l) * 2 + j.cc]) continue;
      seen[static_cast<size_t>(l) * 2 + j.cc] = 1;
      const HostExpert& he = hex[static_cast<size_t>(l) * E + j.e];
      if (j.cc) {
        for (int c = 0; c < geom.n[l]; ++c) {
          const size_t o = static_cast<size_t>(cpu::down_col_offset(L[l].t_down, geom.b[l][c]));
          const size_t sl = static_cast<size_t>(cpu::down_col_offset(L[l].t_down, geom.b[l][c + 1])) - o;
          for (int r = 0; r < H; ++r)
            if (std::memcmp(he.down_cc + static_cast<size_t>(H) * o + static_cast<size_t>(r) * sl, he.blob + 2 * L[l].slab_gu + static_cast<size_t>(r) * L[l].down_row + o, sl))
              fail("s3: chunk-contiguous down differs from the slab at layer {} expert {} chunk {} row {}", l, j.e, c, r);
        }
        continue;
      }
      const size_t hb1 = static_cast<size_t>(H / 256) * cpu::r4_header_bytes(L[l].t_gu);
      for (int r = 0; r < FF; ++r) {
        if (quant::dequant_l4_supported(L[l].t_gu)) quant::dequant_row_l4(L[l].t_gu, he.blob, r, ya.data(), H);
        else quant::dequant_row(L[l].t_gu, he.blob + static_cast<size_t>(r) * L[l].gu_row, ya.data(), H);
        cpu::r4_decode_row(L[l].t_gu, he.r4_codes + static_cast<size_t>(r) * H / 2, he.r4_hdr + r * hb1, H, yb.data());
        if (std::memcmp(ya.data(), yb.data(), sizeof(float) * H)) fail("s3: R4 decode differs from dequant at layer {} expert {} row {}", l, j.e, r);
      }
    }
    for (const Job& j : jobs) (j.cc ? n_cc : n_r4) += 1;
  }

  // ---- capture-time hooks ------------------------------------------------------------------------------------------
  void fork(cudaStream_t st) {
    VX_CK(cudaEventRecord(ev_main, st));
    VX_CK(cudaStreamWaitEvent(side, ev_main, 0));
    forked = true;
  }
  void predict(int lg, int m, int which, int R, cudaStream_t st, const DeviceView& v) {
    const auto* hdr = static_cast<const exec::WindowHeader*>(v.hdr);
    const int mm = m < NL ? m : -1;
    gpu::k_pred_prep<<<R + 8, 256, 0, st>>>(D, hdr, v.hyper, v.mw, v.mixed, lg, mm);
    VX_CK(cudaGetLastError());
    if (mm >= 0) {
      gpu::k_pred_score<<<(E + 7) / 8, 256, 0, st>>>(D, hdr, mm);
      VX_CK(cudaGetLastError());
    }
    gpu::k_pred_select<<<1, 512, 0, st>>>(D, hdr, mm, which, lg, 0);
    VX_CK(cudaGetLastError());
    if (mm >= 0) {
      fork(st);
      gpu::k_pf_pull<<<1, 256, 0, side>>>(D, hdr, mm);
      VX_CK(cudaGetLastError());
    }
  }
  // pred_side: the main stream keeps only the prep (it copies this layer's mixed / hyper rows, which the main stream
  // overwrites later); score + select of layer m run on the side stream after it. The copy is enqueued by join() of the
  // current layer, once its demand pulls are done, so it uses the link during the next layer's dense time.
  void predict_side(int lg, int m, int R, cudaStream_t st, const DeviceView& v) {
    if (!source_window && cfg.pred_noop) return;
    const auto* hdr = static_cast<const exec::WindowHeader*>(v.hdr);
    const int mm = m < NL ? m : -1;
    if (mm >= 0 && sel_rec[mm & 1]) VX_CK(cudaStreamWaitEvent(st, ev_sel[mm & 1], 0));  // the half's last score/select read it
    // learned (pf_slots): x_pred takes the file's gates, so the mean-gate EWMA blocks would only add 8 CTAs
    const int lg_ewma = cfg.pf_slots && cfg.pred == PredMode::Learned ? -1 : lg;
    gpu::k_pred_prep<<<R + 8, 256, 0, st>>>(D, hdr, v.hyper, v.mw, v.mixed, lg_ewma, mm);
    VX_CK(cudaGetLastError());
    if (mm < 0) {
      gpu::k_pred_select<<<1, 512, 0, st>>>(D, hdr, -1, 0, lg, 0);  // the mean-gate count of layer lg only
      VX_CK(cudaGetLastError());
      return;
    }
    cudaStream_t ps = side;
    if (cfg.pf_slots) {
      VX_CK(cudaEventRecord(ev_pmain, st));
      VX_CK(cudaStreamWaitEvent(pred_st, ev_pmain, 0));
      pred_forked = true;
      ps = pred_st;
    } else {
      fork(st);
    }
    gpu::k_pred_score<<<(E + 7) / 8, 256, 0, ps>>>(D, hdr, mm);
    VX_CK(cudaGetLastError());
    if (cfg.pf_slots)
      gpu::k_pfs_select<<<1, 32, 0, ps>>>(D, hdr, mm, lg);  // one warp, no shared memory: co-runs with the main stream
    else
      gpu::k_pred_select<<<1, 512, 0, ps>>>(D, hdr, mm, 0, lg, 1);
    VX_CK(cudaGetLastError());
    VX_CK(cudaEventRecord(ev_sel[mm & 1], ps));
    sel_rec[mm & 1] = true;
    pf_side_layer = mm;
    pf_hdr = hdr;
  }
  void window_begin(cudaStream_t st) {
    if (static_at_load()) return;
    forked = false;
    pred_forked = false;
    pf_side_layer = -1;
    sel_rec[0] = sel_rec[1] = false;
    if (cfg.a6 & 4)
      gpu::k_window_begin2<<<1, 512, 0, st>>>(D, ctl_dev);
    else
      gpu::k_window_begin<<<1, 512, 0, st>>>(D, ctl_dev);
    VX_CK(cudaGetLastError());
    if (source_window) {
      gpu::k_source_window_begin<<<1, 1, 0, st>>>(D, ctl_dev);
      VX_CK(cudaGetLastError());
    }
  }
  void attn_begin(int l, int R, cudaStream_t st, const DeviceView& v) {
    if (static_at_load()) return;
    if (cfg.pred == PredMode::Off || !cfg.pred0 || cfg.reproducible) return;
    predict(-1, l, 1, R, st, v);
  }
  // s3:ssd_pf: prep of the target layer on the main stream (it copies rows the main stream overwrites later), score +
  // SSD-only pick on the side stream, joined at this layer's end (the tier's layer_end join); no VRAM prefetch, no victims
  void predict_ssd(int lg, int m, int R, cudaStream_t st, const DeviceView& v) {
    const auto* hdr = static_cast<const exec::WindowHeader*>(v.hdr);
    const int mm = m < NL ? m : -1;
    if (mm >= 0 && sel_rec[mm & 1]) VX_CK(cudaStreamWaitEvent(st, ev_sel[mm & 1], 0));  // the half's last pick read it
    gpu::k_pred_prep<<<R + 8, 256, 0, st>>>(D, hdr, v.hyper, v.mw, v.mixed, lg, mm);
    VX_CK(cudaGetLastError());
    if (mm < 0) {
      gpu::k_ssd_pf<<<1, 32, 0, st>>>(D, hdr, -1, lg, pf_args);  // the mean-gate count of layer lg only
      VX_CK(cudaGetLastError());
      return;
    }
    fork(st);
    gpu::k_pred_score<<<(E + 7) / 8, 256, 0, side>>>(D, hdr, mm);
    VX_CK(cudaGetLastError());
    gpu::k_ssd_pf<<<1, 32, 0, side>>>(D, hdr, mm, lg, pf_args);
    VX_CK(cudaGetLastError());
    VX_CK(cudaEventRecord(ev_sel[mm & 1], side));
    sel_rec[mm & 1] = true;
  }
  void ffn_mixed(int l, int R, cudaStream_t st, const DeviceView& v) {
    if (static_at_load()) return;
    if (ssd_pf_on) return predict_ssd(v.mw ? l : -1, l + cfg.ssd_pf_d, R, st, v);
    if (cfg.pred == PredMode::Off || cfg.reproducible) return;
    if (cfg.pred_side) return predict_side(v.mw ? l : -1, l + 1, R, st, v);
    predict(v.mw ? l : -1, l + 1, 0, R, st, v);  // no mw (fused HC mix): no online mean-gate update
  }
  void plan(int l, int R, cudaStream_t st, const DeviceView& v) {
    if (((cfg.tail_rank >= 0 && cfg.tail_mode != 0) || cfg.tail_depth >= 0) && !v.rows)
      fail("s3: request/window tail requires real exec::Row request mapping");
    if (cfg.p1_rank >= 0 && (!v.chosen_w || !v.rlog || v.chosen_w != v.chosen))
      fail("s3: P1 requires writable chosen alias and router logits");
    if (cfg.tail_rank >= 0 && cfg.tail_mode == 0)
      loss::require_slice(D.protected_at_plan, cfg.global_layer_begin, NL, E);
    if (cfg.q2_rank >= 0)
      loss::require_slice(D.q2_targets, cfg.global_layer_begin, NL, E);
    if (v.cell_ptr_pull && !cfg.pull_async) fail("s3: cell_ptr_pull without pull_async");
    if (cfg.pred_side && !cfg.pf_slots && sel_rec[l & 1]) {
      // Legacy pred_side writes D.land[l] / D.land_n[l] on side stream; wait for layer l's select before planning layer l.
      VX_CK(cudaStreamWaitEvent(st, ev_sel[l & 1], 0));
    }
    const auto* hdr = static_cast<const exec::WindowHeader*>(v.hdr);
    gpu::k_plan<<<1, 512, 0, st>>>(D, hdr, l, v.chosen, v.wts, v.mixed, v.cell_ptr, v.s1_stats, v.prune, v.chosen_w, v.rlog,
                                   static_cast<const exec::Row*>(v.rows), v.cell_ptr_pull);
    VX_CK(cudaGetLastError());
    if (D.tdef && D.tdef_fetch && l < NL - 1) {  // the defer stream copies this layer's tail-only experts, then computes their cells
      const int sl = l % D.def_nb;
      const int64_t cells = static_cast<int64_t>(MR) * NU;
      const uint64_t* cp = D.dcell + sl * cells;
      VX_CK(cudaEventRecord(ev_defplan, st));
      VX_CK(cudaStreamWaitEvent(def_st, ev_defplan, 0));
      if (D.n_dslot > 0) {
        const double dy_ns = std::isfinite(cfg.defer_yield_us) ? std::clamp(cfg.defer_yield_us * 1e3, 0.0, 4e9) : 0.0;
        gpu::k_defer_pull<<<cfg.pull_ctas, 256, 0, def_st>>>(D, l, static_cast<uint32_t>(dy_ns));
      }
      VX_CK(cudaGetLastError());
      vx::kern::launch_expert_gate_up(static_cast<int>(L[l].t_gu), hdr, cp, L[l].slab_gu, D.xdef + static_cast<int64_t>(sl) * MR * H,
                                      def_dims, def_hbuf, R * NU, def_st, &def_canon);
      vx::kern::launch_expert_down(static_cast<int>(L[l].t_down), hdr, cp, L[l].slab_gu, L[l].down_row, def_hbuf, def_dims,
                                   D.dc + sl * cells * H, R * NU, def_st);
      VX_CK(cudaEventRecord(ev_def[static_cast<size_t>(sl)], def_st));
    }
  }
  bool can_route_plan() const {
    return (cfg.a6 & 1) && !cfg.tier && cfg.p1_rank < 0 && !cfg.tail_defer && (!cfg.pf_slots || pf_route_plan);
  }
  // Fuse bit 1: the engine's route and this plan in one launch (k_route_plan); false = the caller keeps both launches
  bool route_plan(int l, int R, cudaStream_t st, const DeviceView& v, const MoeStage::RouteArgs& ra) {
    // tail_defer: its cell decisions live in k_plan only (not ported to k_route_plan): the two launches
    // Dedicated PF lists are closed, joined and promoted by k_plan; VX_PF_ROUTE_PLAN=1 enables k_route_plan's port.
    if (!can_route_plan()) return false;
    if (!ra.logits || !ra.sh_logit || !ra.sg || !ra.dims || !ra.chosen || !ra.wts || ra.chosen != v.chosen || ra.wts != v.wts)
      fail("s3: route_plan needs the router logits, the shared gate and the view's chosen / wts buffers");
    if (((cfg.tail_rank >= 0 && cfg.tail_mode != 0) || cfg.tail_depth >= 0) && !v.rows)
      fail("s3: request/window tail requires real exec::Row request mapping");
    if (cfg.tail_rank >= 0 && cfg.tail_mode == 0)
      loss::require_slice(D.protected_at_plan, cfg.global_layer_begin, NL, E);
    if (cfg.q2_rank >= 0)
      loss::require_slice(D.q2_targets, cfg.global_layer_begin, NL, E);
    if (v.cell_ptr_pull && !cfg.pull_async) fail("s3: cell_ptr_pull without pull_async");
    if (R > gpu::kMaxRows) fail("s3: route_plan with {} rows (at most {})", R, gpu::kMaxRows);
    if (cfg.pred_side && !cfg.pf_slots && sel_rec[l & 1]) {
      // Legacy pred_side writes D.land[l] / D.land_n[l] on side stream; wait for layer l's select before route_plan(l).
      VX_CK(cudaStreamWaitEvent(st, ev_sel[l & 1], 0));
    }
    const auto* hdr = static_cast<const exec::WindowHeader*>(v.hdr);
    const auto& dims = *static_cast<const vx::kern::Dims*>(ra.dims);
    // Fuse bit 8: the two-barrier top-k (same bits) where its shape holds: 16 warps, <= 512 experts, <= 16 used
    const int rv2 = (cfg.a6 & 8) && dims.n_expert <= 512 && dims.n_used <= 16 ? 1 : 0;
    const gpu::RouteK rk{ra.logits, ra.sh_logit, ra.chosen, ra.wts, ra.sg, dims, rv2,
                         ra.sh_logit_mut, ra.shg_w, ra.shg_type, ra.fitq_xq};
    // Select the lean kernel instance (omitting Tree pruning, dynamic pruning rules, drain records, tier gates, and tail_where)
    // whenever none of them is on for this launch
    const bool lean_rest = cfg.union_cap < 0 && !(cfg.mass_k > 0.f) && !(cfg.route_tau > 0.f) && cfg.tail_where == 0 &&
                           !D.drain_records && !D.source_window && !D.tier_error_device;
    const bool lean = !v.prune.n && lean_rest;
    // a6 bit 16: speculative Tree windows attach the prune view (where prune_n is 0
    // without an `@lambda` policy - the lean instance with the view: pruning out of line when prune_n > 0
    const bool lean_prune = !lean && (cfg.a6 & 16) && v.prune.n && lean_rest;
    if (lean)
      gpu::k_route_plan<true><<<R, 512, 0, st>>>(D, hdr, l, rk, v.mixed, v.cell_ptr, v.s1_stats, v.prune,
                                                 static_cast<const exec::Row*>(v.rows), v.cell_ptr_pull);
    else if (lean_prune)
      gpu::k_route_plan<true, true><<<R, 512, 0, st>>>(D, hdr, l, rk, v.mixed, v.cell_ptr, v.s1_stats, v.prune,
                                                       static_cast<const exec::Row*>(v.rows), v.cell_ptr_pull);
    else
      gpu::k_route_plan<false><<<R, 512, 0, st>>>(D, hdr, l, rk, v.mixed, v.cell_ptr, v.s1_stats, v.prune,
                                                  static_cast<const exec::Row*>(v.rows), v.cell_ptr_pull);
    VX_CK(cudaGetLastError());
    ++(lean || lean_prune ? a6_lean_captured : a6_generic_captured);  // outside acc: graphs are captured before reset_report
    if (lean_prune) ++a6_lean_prune_captured;
    return true;
  }
  // pf_slots: the next layer's prefetch copies start right after this layer's demand pull bytes (not after the pulled
  // cells' kernels or the join), so they overlap the routed experts (many waves) more and the next layer's dense kernels
  // less; still never next to this layer's demand pulls
  void pf_copy_after_pull(int l, cudaStream_t s) {
    if (!cfg.pf_slots || pf_side_layer != l + 1) return;
    VX_CK(cudaEventRecord(ev_pulldone, s));
    VX_CK(cudaStreamWaitEvent(side, ev_pulldone, 0));
    VX_CK(cudaStreamWaitEvent(side, ev_sel[(l + 1) & 1], 0));  // the select of layer l + 1 (pred stream)
    forked = true;
    gpu::k_pfs_pull<<<1, 256, 0, side>>>(D, pf_hdr, l + 1);
    VX_CK(cudaGetLastError());
    pf_side_layer = -1;
  }
  void pull(int l, cudaStream_t st) {
    if (static_at_load()) return;
    const int def_ctas = cfg.tier ? std::max(vx::gpu::recommended_pull_ctas(sm_count), 8) : vx::gpu::recommended_pull_ctas(sm_count);
    const int n_ctas = cfg.pull_ctas > 0 ? cfg.pull_ctas : def_ctas;
    gpu::k_pull<<<n_ctas, 256, 0, st>>>(D, l);
    VX_CK(cudaGetLastError());
    pf_copy_after_pull(l, st);
  }
  cudaStream_t pull_begin(int l, cudaStream_t st) {
    if (!cfg.pull_async || pull_forked) fail("s3: pull_begin without pull_async or twice in layer {}", l);
    VX_CK(cudaEventRecord(ev_plan, st));
    VX_CK(cudaStreamWaitEvent(pull_st, ev_plan, 0));
    const int def_ctas = cfg.tier ? std::max(vx::gpu::recommended_pull_ctas(sm_count), 8) : vx::gpu::recommended_pull_ctas(sm_count);
    const int n_ctas = cfg.pull_ctas > 0 ? cfg.pull_ctas : def_ctas;
    gpu::k_pull<<<n_ctas, 256, 0, pull_st>>>(D, l);
    VX_CK(cudaGetLastError());
    if (async_gate_on && gate_dev_bound && D.ssd_pend) {
      const int ssd_ctas = std::max(n_ctas, 8);
      if (pipe_pull_on) {
        gpu::k_pull_ssd_pipe<<<ssd_ctas, 256, 0, pull_st>>>(D, gate_dev, l);
        VX_CK(cudaGetLastError());
        tier::ssd_gate_publish(gate_dev, D.ssd_pend, l, pull_st);
        VX_CK(cudaGetLastError());
      } else {
        tier::ssd_gate_wait(gate_dev, D.ssd_pend, l, pull_st);
        VX_CK(cudaGetLastError());
        gpu::k_pull_ssd<<<ssd_ctas, 256, 0, pull_st>>>(D, l);
        VX_CK(cudaGetLastError());
      }
    }
    pf_copy_after_pull(l, pull_st);
    pull_forked = true;
    return pull_st;
  }
  void layer_end(int l, cudaStream_t st) {
    if (source_window) {
      // Called after all main-stream expert/down/fallback/assemble readers.
      // Predictors only target this or the next layer; join every earlier side
      // reader before releasing this layer source. This is independent of diag.
      if (pred_forked) {
        VX_CK(cudaEventRecord(ev_pend, pred_st));
        VX_CK(cudaStreamWaitEvent(st, ev_pend, 0));
        pred_forked = false;
      }
      if (forked) {
        VX_CK(cudaEventRecord(ev_side, side));
        VX_CK(cudaStreamWaitEvent(st, ev_side, 0));
        forked = false;
      }
      gpu::k_source_layer_done<<<1, 1, 0, st>>>(D, l);
      VX_CK(cudaGetLastError());
    }
    if (!cfg.diag) return;
    gpu::k_stamp<<<1, 1, 0, st>>>(&D.st[l].t_end);
    VX_CK(cudaGetLastError());
  }
  void shared_begin(int l, cudaStream_t st) {
    if (!cfg.diag) return;
    gpu::k_stamp<<<1, 1, 0, st>>>(&D.st[l].t_sh0);
    VX_CK(cudaGetLastError());
  }
  void join(int l, int R, cudaStream_t st, const DeviceView& v) {
    if (static_at_load()) return;
    const auto* hdr = static_cast<const exec::WindowHeader*>(v.hdr);
    if (slog) {  // sched_log: end of the main stream's GPU work (hit cells, shared expert) before any wait
      gpu::k_stamp<<<1, 1, 0, st>>>(&D.st[l].t_main1);
      VX_CK(cudaGetLastError());
    }
    if (pull_forked) {  // the pulled cells' outputs (and the pull count k_join resets) before the join
      if (slog) {  // sched_log: end of the pull stream (pulls + the pulled cells' kernels)
        gpu::k_stamp<<<1, 1, 0, pull_st>>>(&D.st[l].t_pk1);
        VX_CK(cudaGetLastError());
      }
      VX_CK(cudaEventRecord(ev_pulled, pull_st));
      VX_CK(cudaStreamWaitEvent(st, ev_pulled, 0));
      pull_forked = false;
    }
    pf_copy_after_pull(l, st);  // pf_slots, when the pull hooks did not run this layer (st already waits for the pulls)
    if (pf_side_layer == l + 1) {  // pred_side: next layer's prefetch copies after this layer's demand pulls
      if (!cfg.pull_async) VX_CK(cudaEventRecord(ev_pulled, st));
      VX_CK(cudaStreamWaitEvent(side, ev_pulled, 0));
      if (cfg.pf_slots)
        gpu::k_pfs_pull<<<1, 256, 0, side>>>(D, hdr, l + 1);
      else
        gpu::k_pf_pull<<<1, 256, 0, side>>>(D, hdr, l + 1);
      VX_CK(cudaGetLastError());
      pf_side_layer = -1;
    }
    if (cfg.a6 & 2) {  // join, fallback CTAs and one assemble block per cell in one launch
      gpu::k_post<<<1 + cfg.fb_ctas + R * NU, 256, static_cast<size_t>(IR) * 2 * geom.max_nn * 4, st>>>(D, hdr, l, v.mixed, v.dbuf,
                                                                                                           cfg.fb_ctas);
      VX_CK(cudaGetLastError());
    } else {
      gpu::k_join<<<1, 256, 0, st>>>(D, hdr, l);
      VX_CK(cudaGetLastError());
      gpu::k_fallback<<<cfg.fb_ctas, 256, static_cast<size_t>(IR) * 2 * geom.max_nn * 4, st>>>(D, hdr, l, v.mixed);
      VX_CK(cudaGetLastError());
      gpu::k_assemble<<<dim3(static_cast<unsigned>((H + 255) / 256), static_cast<unsigned>(R * NU)), 256, 0, st>>>(D, hdr, l, v.dbuf);
      VX_CK(cudaGetLastError());
    }
    if (cfg.diag) {
      gpu::k_stamp<<<1, 1, 0, st>>>(&D.st[l].t_asm1);
      VX_CK(cudaGetLastError());
    }
    if ((D.tdef && D.tdef_inj) || D.late) {  // into the streams with the source layers' injection weights
      const int s0 = !D.tdef ? 0 : l == NL - 1 ? std::max(0, NL - 1 - D.tdef) : l - D.tdef;
      const int s1 = !D.tdef ? -1 : l == NL - 1 ? NL - 2 : l - D.tdef;
      if (!v.inj || !v.hyper_rw) fail("s3: tail_defer / late join need the engine's injection weights and streams (DeviceView)");
      const bool src = D.tdef && s0 >= 0 && s0 <= s1;
      if (src && D.tdef_fetch) {
        if (cfg.diag) gpu::k_stamp<<<1, 1, 0, st>>>(&D.dtime[l * 4 + 2]);
        for (int s = s0; s <= s1; ++s) VX_CK(cudaStreamWaitEvent(st, ev_def[static_cast<size_t>(s % D.def_nb)], 0));
        if (cfg.diag) gpu::k_stamp<<<1, 1, 0, st>>>(&D.dtime[l * 4 + 3]);
      }
      gpu::k_carry_inj<<<static_cast<unsigned>(R), 256, 0, st>>>(D, hdr, l, src ? s0 : 0, src ? s1 : -1, v.inj, v.hyper_rw);
      VX_CK(cudaGetLastError());
    } else if (D.tdef) {  // the deferred contributions targeting this layer (source l - delay; the last layer takes the tail)
      const int s0 = l == NL - 1 ? std::max(0, NL - 1 - D.tdef) : l - D.tdef, s1 = l == NL - 1 ? NL - 2 : l - D.tdef;
      if (s0 >= 0 && s0 <= s1) {
        if (cfg.diag) gpu::k_stamp<<<1, 1, 0, st>>>(&D.dtime[l * 4 + 2]);
        if (D.tdef_fetch)
          for (int s = s0; s <= s1; ++s) VX_CK(cudaStreamWaitEvent(st, ev_def[static_cast<size_t>(s % D.def_nb)], 0));
        if (cfg.diag) gpu::k_stamp<<<1, 1, 0, st>>>(&D.dtime[l * 4 + 3]);
        gpu::k_carry_add<<<dim3(static_cast<unsigned>((H + 255) / 256), static_cast<unsigned>(R)), 256, 0, st>>>(D, hdr, s0, s1, v.wts,
                                                                                                             v.dbuf);
        VX_CK(cudaGetLastError());
      }
    }
  }
  void window_tail(cudaStream_t st, const void* hdr) {
    if (static_at_load()) return;
    fork(st);
    if (cfg.g2_async)
      gpu::k_g2_pull<true><<<1, 256, 0, side>>>(D, static_cast<const exec::WindowHeader*>(hdr));
    else
      gpu::k_g2_pull<false><<<1, 256, 0, side>>>(D, static_cast<const exec::WindowHeader*>(hdr));
    VX_CK(cudaGetLastError());
  }
  void window_end(cudaStream_t st) {
    if (static_at_load()) return;
    if (pred_forked) {
      VX_CK(cudaEventRecord(ev_pend, pred_st));
      VX_CK(cudaStreamWaitEvent(st, ev_pend, 0));
      pred_forked = false;
    }
    if (forked) {
      VX_CK(cudaEventRecord(ev_side, side));
      VX_CK(cudaStreamWaitEvent(st, ev_side, 0));
    }
    gpu::k_window_end<<<1, 512, 0, st>>>(D, rep_dev);
    VX_CK(cudaGetLastError());
    if (source_window) {
      gpu::k_source_window_done<<<1, 1, 0, st>>>(D);
      VX_CK(cudaGetLastError());
    }
    forked = false;
  }

  // Called only at the next window boundary. A hold keeps the Ready set unchanged even if the event is complete.
  void poll_refill() {
    if (!refill_in_flight || held > 0) return;
    const cudaError_t r = cudaEventQuery(ev_refill);
    if (r == cudaErrorNotReady) {
      ++refill_pending_windows;
      return;
    }
    VX_CK(r);
    for (const RefillTicket& t : refill_tickets)
      if (!mk->finish_refill(t, true)) fail("s3: stale g2 refill completion epoch {} slot {}", t.epoch, t.slot);
    refill_published += refill_tickets.size();
    refill_tickets.clear();
    refill_in_flight = false;
  }

  void launch_refill() {
    if (refill_tickets.empty()) return;
    if (!cfg.g2_async || cfg.tier || refill_in_flight) fail("s3: g2 refill owner/batch overlap");
    struct RefillRollbackGuard {
      Impl* self;
      bool committed = false;
      ~RefillRollbackGuard() {
        if (committed) return;
        if (self->refill) (void)cudaStreamSynchronize(self->refill);
        if (self->mk) {
          for (const RefillTicket& t : self->refill_tickets) {
            try { (void)self->mk->finish_refill(t, false); } catch (...) {}
          }
        }
        self->refill_tickets.clear();
        self->refill_in_flight = false;
      }
    } refill_guard{this, false};
    if (refill_tickets.size() > gpu::kMaxG2) fail("s3: g2 refill batch exceeds fixed capacity");
    for (size_t i = 0; i < refill_tickets.size(); ++i) {
      const RefillTicket& t = refill_tickets[i];
      const uint64_t src = host_ptr[static_cast<size_t>(t.layer) * E + t.expert];
      const uint64_t dst = mk->ptr(t.layer, t.expert);
      if (!src || !dst) fail("s3: g2 refill lost its fixed RAM source or reserved slot");
      refill_host[i] = {src, dst, static_cast<uint32_t>(L[t.layer].blob), -1, t.layer, t.expert};
    }
    // This publication owns a separate batch across windows; ctl/rep and D.g2 may be reused immediately.
    std::atomic_thread_fence(std::memory_order_seq_cst);
    unsigned long long* ts = nullptr;  // sched_log: this batch's copy span on the refill stream
    if (refill_ts_dev) {
      const uint64_t b = refill_batches++ % 64;
      ts = refill_ts_dev + 2 * b;
      uint64_t bytes = 0;
      for (const RefillTicket& t : refill_tickets) bytes += static_cast<uint64_t>(L[t.layer].blob);
      refill_meta[b] = {refill_tickets.front().epoch, static_cast<uint32_t>(refill_tickets.size()), bytes};
      gpu::k_stamp<<<1, 1, 0, refill>>>(ts);
      VX_CK(cudaGetLastError());
    }
    if (cfg.g2_dma && !cfg.g2_yield) {  // the copy engine: same bytes from the pinned pool (host address) to the same slots
      const bool pool_pinned = pool_reg || pool_host_alloc || !pool_reg_spans.empty() || !pool_fallback_chunks.empty();
      for (size_t i = 0; i < refill_tickets.size(); ++i) {
        const RefillTicket& t = refill_tickets[i];
        const gpu::PullJob& j = refill_host[i];
        const size_t it = static_cast<size_t>(t.layer) * E + t.expert;
        const uint8_t* hsrc = (it < hex.size()) ? hex[it].blob : nullptr;
        if (!pool_pinned || !hsrc) fail("s3: g2 refill source outside the pinned pool");
        VX_CK(cudaMemcpyAsync(reinterpret_cast<void*>(j.dst), hsrc, j.bytes,
                              cudaMemcpyHostToDevice, refill));
      }
    } else if (cfg.g2_yield) {  // yields the link to the next window's demand pulls (copies between windows / in pull-free layers)
      const double gy_ns = std::isfinite(cfg.g2_yield_us) ? std::clamp(cfg.g2_yield_us * 1e3, 0.0, 4e9) : 0.0;
      gpu::k_g2_refill_yield<<<1, 256, 0, refill>>>(refill_dev, static_cast<int>(refill_tickets.size()), D.n_pulls,
                                                    static_cast<uint32_t>(gy_ns), D.pf_busy);
    } else
      gpu::k_g2_refill<<<1, 256, 0, refill>>>(refill_dev, static_cast<int>(refill_tickets.size()));
    VX_CK(cudaGetLastError());
    if (ts) {
      gpu::k_stamp<<<1, 1, 0, refill>>>(ts + 1);
      VX_CK(cudaGetLastError());
    }
    VX_CK(cudaEventRecord(ev_refill, refill));
    refill_in_flight = true;
    refill_issued += refill_tickets.size();
    refill_guard.committed = true;
  }

  // ---- s3:excl: exclusive VRAM / RAM placement with a tier --------------------------------------------------------
  // The victim zone of a class = its cheapest Ready experts by VRAM value per byte: the larger of excl_zone x the victims
  // a window pops and the victims the market asks for (both EWMA; at the start the excl_seed share) + victims_extra; the
  // keep band is twice that, P(leaves VRAM) = 1 there (a RAM copy stays), 0 deeper (the hot core: its RAM copy goes
  // first). Zone experts without a RAM copy are the write-back candidates, cheapest first (the next victims). Values are
  // the previous window (after_sync_rest). Sizing the zone solely from realized pops causes write-back supply
  // feedback collapse, shrinking landings and inflating VRAM misses per window.
  void excl_zone(const std::vector<int>& popped, std::vector<size_t>& wb_cand) {
    const size_t ncls = cls_bytes.size();
    std::vector<std::vector<std::pair<double, size_t>>> by(ncls);
    for (int l = 0; l < NL; ++l)
      for (int e = 0; e < E; ++e)
        if (mk->resident(l, e) && !mk->pinned(l, e))
          by[static_cast<size_t>(cls_of_layer[l])].push_back({mk->value(l, e) / static_cast<double>(L[l].blob), static_cast<size_t>(l) * E + e});
    std::fill(zone_keep.begin(), zone_keep.end(), 0);
    std::fill(wb_worth.begin(), wb_worth.end(), zero_wb_on ? 0 : 1);
    std::vector<std::pair<double, size_t>> cand;
    const double eff_seed = (std::isfinite(cfg.excl_seed) && cfg.excl_seed > 0.0) ? std::clamp(cfg.excl_seed, 0.0, 1.0) : 0.0;
    const double eff_zone = (std::isfinite(cfg.excl_zone) && cfg.excl_zone > 0.0) ? std::clamp(cfg.excl_zone, 1e-9, 1e6) : 1.0;
    for (size_t c = 0; c < ncls; ++c) {
      auto& v = by[c];
      if (!excl_windows) popped_avg[c] = want_avg[c] = eff_seed * static_cast<double>(v.size()) / eff_zone;
      popped_avg[c] = 0.9 * popped_avg[c] + 0.1 * static_cast<double>(c < popped.size() ? popped[c] : 0);
      want_avg[c] = 0.9 * want_avg[c] + 0.1 * static_cast<double>(want_req[c]);
      const double zn = std::max(eff_zone * popped_avg[c], want_avg[c]);
      const double zn_clamped = std::isfinite(zn) ? std::clamp(std::ceil(zn), 0.0, static_cast<double>(v.size())) : 0.0;
      const size_t z_base = static_cast<size_t>(zn_clamped);
      const size_t z_extra = static_cast<size_t>(std::max(0, cfg.victims_extra));
      const size_t z = (z_base >= v.size() || z_extra >= v.size() - z_base) ? v.size() : (z_base + z_extra);
      const size_t k = std::min(v.size(), 2 * z);
      if (!k) continue;
      auto by_pb = [](const auto& a, const auto& b) { return a.first != b.first ? a.first < b.first : a.second < b.second; };
      std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k - 1), v.end(), by_pb);
      std::sort(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), by_pb);
      for (size_t j = 0; j < k; ++j) zone_keep[v[j].second] = 1;
      if (!zero_wb_on) {
        for (size_t j = 0; j < z; ++j)
          if (!cfg.tier->in_ram(v[j].second) && !wb_pend[v[j].second]) cand.push_back(v[j]);
      }
      excl_zone_n += z;
    }
    ++excl_windows;
    if (!cand.empty())
      std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first != b.first ? a.first < b.first : a.second < b.second; });
    wb_cand.clear();
    for (const auto& x : cand) wb_cand.push_back(x.second);
  }

  // Same noexcl keep-band membership as the measured S4b diagnostic; other placement policies stay intact.
  void ram_core_after(uint32_t epoch, const std::vector<int>& popped) {
    if (ram_core_flags.empty()) return;
    if (!std::isfinite(cfg.excl_seed) || !std::isfinite(cfg.excl_zone)) { ram_core_epoch = 0; return; }
    const size_t ncls = cls_bytes.size();
    std::vector<std::vector<std::pair<double, size_t>>> by(ncls);
    std::fill(ram_core_flags.begin(), ram_core_flags.end(), 0);
    for (int l = 0; l < NL; ++l)
      for (int e = 0; e < E; ++e) {
        const size_t i = static_cast<size_t>(l) * E + e;
        if (!mk->resident(l, e)) continue;
        const bool pin = mk->pinned(l, e);
        ram_core_flags[i] = static_cast<uint8_t>(3u | (pin ? 4u : 0u));
        if (!pin) {
          const double pb = mk->value(l, e) / static_cast<double>(L[l].blob);
          if (!std::isfinite(pb)) { ram_core_epoch = 0; return; }
          by[static_cast<size_t>(cls_of_layer[l])].push_back({pb, i});
        }
      }
    const double eff_seed = (std::isfinite(cfg.excl_seed) && cfg.excl_seed > 0.0) ? std::clamp(cfg.excl_seed, 0.0, 1.0) : 0.0;
    const double eff_zone = (std::isfinite(cfg.excl_zone) && cfg.excl_zone > 0.0) ? std::clamp(cfg.excl_zone, 1e-9, 1e6) : 1.0;
    for (size_t c = 0; c < ncls; ++c) {
      auto& v = by[c];
      if (!ram_core_windows)
        ram_core_popped_avg[c] = ram_core_want_avg[c] = eff_seed * static_cast<double>(v.size()) / eff_zone;
      ram_core_popped_avg[c] = 0.9 * ram_core_popped_avg[c] + 0.1 * static_cast<double>(c < popped.size() ? popped[c] : 0);
      ram_core_want_avg[c] = 0.9 * ram_core_want_avg[c] + 0.1 * static_cast<double>(ram_core_want_req[c]);
      const double zn = std::max(eff_zone * ram_core_popped_avg[c], ram_core_want_avg[c]);
      const double zn_clamped = std::isfinite(zn) ? std::clamp(std::ceil(zn), 0.0, static_cast<double>(v.size())) : 0.0;
      const size_t z_base = static_cast<size_t>(zn_clamped);
      const size_t z_extra = static_cast<size_t>(std::max(0, cfg.victims_extra));
      const size_t z = (z_base >= v.size() || z_extra >= v.size() - z_base) ? v.size() : (z_base + z_extra);
      const size_t k = std::min(v.size(), 2 * z);
      if (!k) continue;
      auto by_pb = [](const auto& a, const auto& b) { return a.first != b.first ? a.first < b.first : a.second < b.second; };
      std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k - 1), v.end(), by_pb);
      for (size_t j = 0; j < k; ++j) ram_core_flags[v[j].second] &= static_cast<uint8_t>(~2u);
    }
    ++ram_core_windows;
    ram_core_epoch = epoch;
  }

  // The return path: a zone expert without a RAM copy that is worth a RAM slot is copied D2H from its VRAM slot into one
  // (the tier evicts a cheaper resident for it); it may be a victim once the copy landed (poll_writeback). One batch per
  // window, at most excl_wb experts, up to kWbBatches in flight, on its own stream (the D2H direction of the link; the
  // window's pulls go H2D). A zone expert not worth one may be a victim at once: it drops to the SSD (no write, the file
  // is authoritative).
  static constexpr size_t kWbBatches = 4;
  void excl_writeback(const std::vector<size_t>& cand) {
    if (zero_wb_on) return;  // Zero-Writeback Clean Drop: GGUF / S5 tier backing is immutable read-only
    std::vector<uint8_t> worth;
    cfg.tier->writeback_worth(cand, worth);
    for (size_t k = 0; k < cand.size(); ++k) wb_worth[cand[k]] = worth[k];
    if (last_fixed || wb_q.size() >= kWbBatches || cfg.excl_wb <= 0) return;
    if (!wb_st) VX_CK(cudaStreamCreateWithFlags(&wb_st, cudaStreamNonBlocking));
    WbBatch b;
    struct WbRollback {
      Impl* self;
      WbBatch* batch;
      bool armed = true;
      ~WbRollback() {
        if (!armed || !batch) return;
        if (self->wb_st) (void)cudaStreamSynchronize(self->wb_st);
        for (size_t item : batch->items) {
          self->cfg.tier->writeback_end(item, false);
          self->wb_pend[item] = 0;
        }
        if (batch->ev) {
          (void)cudaEventDestroy(batch->ev);
          batch->ev = nullptr;
        }
      }
    } rollback{this, &b};
    for (size_t k = 0; k < cand.size() && static_cast<int>(b.items.size()) < cfg.excl_wb; ++k) {
      if (!worth[k]) continue;
      const size_t i = cand[k];
      const int l = static_cast<int>(i / E), e = static_cast<int>(i % E);
      uint8_t* dst = cfg.tier->writeback_begin(i);
      if (!dst) {
        ++wb_refused;
        continue;
      }
      b.items.push_back(i);
      wb_pend[i] = 1;
      VX_CK(cudaMemcpyAsync(dst, reinterpret_cast<const void*>(mk->ptr(l, e)), static_cast<size_t>(L[l].blob), cudaMemcpyDeviceToHost, wb_st));
    }
    if (b.items.empty()) {
      rollback.armed = false;
      return;
    }
    if (!wb_ev_free.empty()) b.ev = wb_ev_free.back(), wb_ev_free.pop_back();
    else VX_CK(cudaEventCreateWithFlags(&b.ev, cudaEventDisableTiming));
    VX_CK(cudaEventRecord(b.ev, wb_st));
    wb_q.push_back(std::move(b));
    rollback.armed = false;
    ++wb_batches;
  }
  size_t wb_open() const {
    size_t n = 0;
    for (const auto& b : wb_q) n += b.items.size();
    return n;
  }

  // Ends the batches whose copies finished, oldest first (wait: block for all - close / exit). Their experts become
  // Ready in the tier, published by its next prepare_window.
  void poll_writeback(bool wait) {
    while (!wb_q.empty()) {
      WbBatch& b = wb_q.front();
      const cudaError_t r = wait ? cudaEventSynchronize(b.ev) : cudaEventQuery(b.ev);
      if (r == cudaErrorNotReady) return;
      VX_CK(r);
      for (size_t i : b.items) cfg.tier->writeback_end(i, true), wb_pend[i] = 0;
      wb_done += b.items.size();
      wb_ev_free.push_back(b.ev);
      wb_q.pop_front();
    }
  }

#include "offload/moe_stage_window.cuh"
}  // namespace vx::offload
