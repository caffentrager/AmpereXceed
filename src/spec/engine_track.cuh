// =====================================================================================================================
// MODULE MAP & CONTRIBUTOR GUIDE: src/spec/engine_track.cuh (S2 Speculative Tree & MTP Engine Track)
// =====================================================================================================================
// This header orchestrates the S2 Speculative Decoding & Multi-Token Prediction (MTP) runtime inside the single CUDA
// translation unit (`src/gpu/engine.cu`). To keep the codebase modular while preserving an identical C++/CUDA token
// sequence for `nvcc`, `SpecEngine::Impl` and its supporting kernels are partitioned into three in-place sub-headers:
//
//   1. `src/spec/spec_env_config.cuh`      : Standalone utility kernels (`l1_pooled_copy_kernel`, `s7_ple_wait_copy_kernel`,
//                                            `l3::relax_tests_*`), `SpecEngine::Impl` state & environment variable parsers,
//                                            window/activation/scratch allocators, drafter weight & vocabulary loaders,
//                                            and GPU device-sampler (`ds_*`) setup.
//   2. `src/spec/spec_drafter_kernels.cuh` : Kernel registry declarations (`register_kernels`), dense/MoE/HC forward
//                                            dispatchers (`gemv`, `try_h7_q6_kv`, `experts`, `hc_mix`), target & MTP
//                                            layer steps (`main_*`, `enqueue_main`, `enqueue_mtp`), and CUDA Graph
//                                            capture/instantiation (`capture`, `upload_graphs`).
//   3. `src/spec/engine_track.cuh` (here)  : Window descriptor assembly (`WRow`, `WReq`, `fill`, `fill_main`), PLE
//                                            read-ahead (`ple_ahead_*`), L1 multi-GPU pipeline window overlap state
//                                            machine (`PwWin`, `PwSnap`, `pw_*`), and graph launch (`launch_main`).
//   4. `src/spec/spec_step_runtime.cuh`    : Attached pipeline step hooks (`begin_attached`, `attached_step`,
//                                            `commit_attached`), S4/chain prefill (`prefill_hch`, `prefill`), MTP
//                                            true-step & pass-0 execution (`run_true_steps`, `issue_pass0`), tree
//                                            `draft()`, `verify()`, `device_walk()`, `l3_walk()`, `commit()`,
//                                            `step_certain()`, snapshot slots, and `SpecEngine` public entry points.
// =====================================================================================================================
// S2 engine track: everything of S2 that runs inside the
// engine's single CUDA translation unit. src/gpu/tracks.cuh includes this file after engine_api.cuh; it drives the S1
// kernels (src/kern/*.cuh) and the S2 tree kernels (src/spec/tree_ops.cuh) on the engine's weights and state pools.
//   windows : rows of several requests; per request a certain chain then speculative rows. R buckets
//             1, 2, 4, 8, 16, ... up to SpecConfig::max_rows; GEMVs run per 8-row chunk (S1's kernel holds 8 rows),
//             which keeps every row's bits (the lane partition depends only on format and width).
//   MoE     : S1 route / pull / expert kernels; the plan is tree_moe_plan (staging overflow, miss-aware pruning).
//   commit  : commit_* kernels from the window's scratch (rollback = the scratch is dropped).
//   MTP     : one QSA + MoE layer (all experts resident), tree rows across passes (scratch slots per drafted node),
//             true steps as certain rows that write its KV.
// Standalone SpecEngine preserves the original graph path. The internal pipeline
// caller uses registered Tree Step functions over per-stage state, with one
// terminal MTP controller and the same kernels/tables.
#include <array>
#include <fstream>
#include <iterator>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <thread>

#include "exec/close_coordinator.h"
#include "gpu/weight_cache.h"  // bench --arms: drafter weights the next engine of this process takes over
#include "kern/h7_q6_kv_ks4.cuh"
#include "kern/h6_combine_u.cuh"
#include "kern/h8_upm6_t4.cuh"

#include "offload/moe_stage.h"
#include "spec/dsampler_gpu.cuh"
#include "spec/topk_sliced_ampere.cuh"
#include "spec/topk_fast.cuh"
#include "spec/qsa_tree_fast.cuh"
#include "spec/token_recycling.h"
#include "spec/suffix_drafter.h"
#include "spec/dflash2_bridge.h"
#include "spec/lang_guard.h"

// stage_ts: one thread writes the card's globaltimer (the stage decomposition's stamp)
__global__ void stage_ts_kernel(unsigned long long* p) {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  *p = t;
}
#include "spec/draft_vocab.h"
#include "spec/snapshot_validation.h"
#include "spec/spec_engine.h"
#include "spec/stage_attachment.h"
#include "spec/prefill_bridge.h"
#include "spec/pipeline_caller.h"
#include "multi/multi_engine.h"
#include "multi/split_plan.h"
#include "plan/ledger.h"
#include "platform/platform.h"
#include "platform/ram_probe.h"
#include "spec/tree_ops.cuh"

namespace vx::spec {
namespace sd = vx::spec::dev;
using namespace vx::kern;

#include "spec/spec_env_config.cuh"
#include "spec/spec_drafter_kernels.cuh"
  // ---- window input --------------------------------------------------------------------------------------------------
  struct WRow {
    int req = -1, pos = 0, parent = -1;
    int32_t token = 0;
    bool cert = false, want = false;
    int base = 0;
    std::vector<int32_t> anc;  // positions [base, pos]
    int slot = -1, save = -1, oslot = -1;
    const float* src = nullptr;
    std::array<int64_t, 3> ngram{};  // PLE: tokens at pos, pos-1, pos-2 (EOS-substituted)
  };
  struct WReq {
    int first, count, n_certain, req;
  };

  void fill(const std::vector<WRow>& rows, const std::vector<WReq>& rq, int R, int n4, bool ple,
            const std::vector<int32_t>& porder = {}, const std::vector<float>& gain = {}, const std::vector<int32_t>& subtree = {},
            float lambda = 0.f, bool ple_defer = false, MtpStepKind mtp_kind = MtpStepKind::Full) {
    const int n = static_cast<int>(rows.size());
    if (n > R) fail("spec: {} rows over bucket {}", n, R);
    ple_finish();  // a deferred gather writes into h_in: before this fill rewrites it
    cur_short = short_graphs;  // every row with at most ix_top_blocks complete indexer blocks
    for (const auto& w : rows)
      if ((w.pos + 1) / D.ix_ratio > D.ix_top_blocks) cur_short = false;
    cur_long = false;  // every row at or past the bucket's long-class threshold (its request's committed prefix is long)
    if (!cur_short)
      if (const auto it = long_from.find(R); it != long_from.end()) {
        cur_long = n > 0;
        for (const auto& w : rows)
          if (w.pos < it->second) cur_long = false;
      }
    drop_pass0();
    if (f_mroute) {
      flush_mroute();
      // Flush the preceding completed Full pass, but do not reserve stale router output for a prefix pass.
      if (!ple && mtp_kind == MtpStepKind::Full) mroute_rows = n;
    }
    // Every row's token and position in range before anything is written (a position at max_context would
    // land in the next layer's page table - another request's position 0 - and a token outside the vocabulary outside
    // the embedding table)
    for (const WRow& w : rows) {
      if (w.token < 0 || w.token >= D.vocab) fail_request(w.req, "spec: token {} outside the vocabulary ({})", w.token, D.vocab);
      if (w.pos < 0 || w.pos >= E->cfg.max_context) fail_request(w.req, "spec: position {} outside the context ({})", w.pos, E->cfg.max_context);
    }
    if (static_cast<int>(rq.size()) > nreq_grid())
      fail_resource(rq.empty() ? -1 : rq.back().req, "spec: {} requests in a window, the limit is {}", rq.size(), nreq_grid());
    if (ple && !attached_steps && E && E->kv_pool.enabled) {
      struct Span { int min_pos = INT_MAX, max_end = 0; };
      std::map<int, Span> spans;
      for (const WRow& w : rows) {
        auto& sp = spans[w.req];
        sp.min_pos = std::min(sp.min_pos, w.pos);
        sp.max_end = std::max(sp.max_end, w.pos + 1);
      }
      for (const auto& [r_id, sp] : spans)
        E->ensure_kv_pages(r_id, sp.max_end, sp.min_pos == INT_MAX ? -1 : sp.min_pos);
    }
    auto* hdr = reinterpret_cast<exec::WindowHeader*>(h_in + lay.hdr);
    *hdr = {n, n, ple ? (attached_steps ? E->epoch : ++E->epoch) : ++epoch, 0};  // main windows: the engine's epoch (S3's market leases); MTP passes: S2's
    auto* hr = reinterpret_cast<exec::Row*>(h_in + lay.rows);
    auto* hg = reinterpret_cast<exec::RowGroup*>(h_in + lay.groups);
    auto* th = reinterpret_cast<sd::TreeHdr*>(h_in + lay.thdr);
    auto* tq = reinterpret_cast<sd::TreeReq*>(h_in + lay.treq);
    auto* tr = reinterpret_cast<sd::TreeRow*>(h_in + lay.trow);
    auto* an = reinterpret_cast<int32_t*>(h_in + lay.anc);
    auto* sub = reinterpret_cast<exec::WindowHeader*>(h_in + lay.sub);
    auto* sub4 = reinterpret_cast<exec::WindowHeader*>(h_in + lay.sub4);
    auto* po = reinterpret_cast<int32_t*>(h_in + lay.porder);
    auto* ga = reinterpret_cast<float*>(h_in + lay.gain);
    auto* stt = reinterpret_cast<int32_t*>(h_in + lay.subtree);
    auto* src = reinterpret_cast<const float**>(h_in + lay.src);
    auto* osl = reinterpret_cast<int32_t*>(h_in + lay.oslot);
    *th = {static_cast<int32_t>(rq.size()), 0, static_cast<int32_t>(porder.size()), lambda};
    for (size_t i = 0; i < rq.size(); ++i) tq[i] = {rq[i].first, rq[i].count, rq[i].n_certain, rq[i].req};
    int off = 0;
    std::vector<int64_t> pids;  // PLE rows of the window, gathered once through the engine (direct I/O)
    std::vector<uint8_t*> pdst;
    for (int i = 0; i < n; ++i) {
      const WRow& w = rows[static_cast<size_t>(i)];
      hr[i] = {w.req, w.pos, i, w.parent, w.token, (w.cert ? exec::kRowCommit : 0u) | (w.want ? exec::kRowLogits : 0u)};
      hg[i] = {i, 1, w.req, exec::GroupKind::Decode};
      if (static_cast<int>(w.anc.size()) != w.pos - w.base + 1) fail("spec: row {} has {} ancestors for [{}, {}]", i, w.anc.size(), w.base, w.pos);
      if (off + static_cast<int>(w.anc.size()) > lay.n_anc) fail("spec: ancestor table overflow");
      tr[i] = {w.base, off, w.slot, w.save};
      for (int32_t a : w.anc) an[off++] = a;
      src[i] = w.src;
      osl[i] = w.oslot;
      std::memcpy(h_in + lay.embd + lay.embd_stride * i, E->embd_host + static_cast<uint64_t>(w.token) * E->embd_row_bytes,
                  static_cast<size_t>(E->embd_row_bytes));
      if (ple && E->ple_layer >= 0) {
        if (E->d_ple_tab != nullptr) {
          std::vector<int64_t> row_pids;
          row_pids.reserve(static_cast<size_t>(E->ple_rows));
          ple_row_ids(w.ngram, row_pids);
          auto* id_dst = reinterpret_cast<int64_t*>(h_in + lay.ple + E->ple_id_stride * i);
          for (size_t h = 0; h < row_pids.size(); ++h) {
            if (row_pids[h] < 0 || row_pids[h] >= E->ple_table_rows)
              fail("spec: PLE row id {} out of range [0, {})", row_pids[h], E->ple_table_rows);
            id_dst[h] = row_pids[h];
          }
        } else {
          ple_ids(w.ngram, h_in + lay.ple + lay.ple_stride * i, pids, pdst);
        }
      }
    }
    if (!pids.empty()) {
      if (ple_defer && (E->ple_reader || s7_late_ple_on())) {  // --ple-ahead >= 1: reads start now, the copy waits for the graph launch
        if (E->ple_reader) E->ple_reader->prefetch(pids.data(), static_cast<int>(pids.size()));
        ple_pend_ids = std::move(pids);
        ple_pend_dst = std::move(pdst);
        ple_pend_epoch = hdr->epoch;
        if (ple_ready_host)
          std::atomic_ref<uint32_t>(*ple_ready_host).store(0u, std::memory_order_relaxed);
      } else {
        const auto t0 = std::chrono::steady_clock::now();
        E->ple_gather(pids, pdst);
        E->ple_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        ++E->ple_windows;
        if (ple_ready_host)
          std::atomic_ref<uint32_t>(*ple_ready_host).store(hdr->epoch, std::memory_order_release);
      }
    } else if (ple_ready_host) {
      std::atomic_ref<uint32_t>(*ple_ready_host).store(hdr->epoch, std::memory_order_release);
    }
    for (int k = 0; k < lay.n_sub; ++k) {
      sub[k] = {std::clamp(n - k * kGemvRows, 0, kGemvRows), 0, 0, 0};
      sub4[k] = {std::clamp(n4 - k * kGemvRows, 0, kGemvRows), 0, 0, 0};
    }
    if (porder.size() > static_cast<size_t>(max_rows_all) || gain.size() > static_cast<size_t>(max_rows_all) ||
        subtree.size() > static_cast<size_t>(max_rows_all))
      fail("spec: prune table length exceeds max_rows_all ({})", max_rows_all);
    for (size_t i = 0; i < porder.size(); ++i) po[i] = porder[i];
    for (size_t i = 0; i < gain.size(); ++i) ga[i] = gain[i];
    for (size_t i = 0; i < subtree.size(); ++i) stt[i] = subtree[i];
  }
  uint32_t epoch = 0;

  gpu::Engine::Impl* ple_engine() const {
    if (E && E->ple_layer >= 0 && E->ple_reader) return E;
    if (vx_s7_opt_on()) {
      for (auto* stage : controller_stages)
        if (stage && stage->E && stage->E->ple_layer >= 0 && stage->E->ple_reader) return stage->E;
    }
    return nullptr;
  }
  void ple_prefetch_all(const int64_t* ids, int n) {
    if (n <= 0) return;
    if (vx_s7_opt_on() && controller_stages.size() > 1) {
      for (auto* stage : controller_stages)
        if (stage && stage->E && stage->E->ple_layer >= 0 && stage->E->ple_reader)
          stage->E->ple_reader->prefetch(ids, n);
      return;
    }
    if (gpu::Engine::Impl* pe = ple_engine()) pe->ple_reader->prefetch(ids, n);
  }

  // PLE n-gram table row ids (Engine::Impl::ple_rows_for with the tokens given)
  void ple_row_ids(const std::array<int64_t, 3>& shifted, std::vector<int64_t>& ids) const {
    const gpu::Engine::Impl* pe = (E && E->ple_layer >= 0) ? E : ple_engine();
    if (!pe) return;
    if (pe->ple_ngram > 3) fail("spec: ple_ngram {} exceeds supported max 3", pe->ple_ngram);
    int head_i = 0;
    for (int n = 2; n <= pe->ple_ngram; ++n) {
      uint64_t m = static_cast<uint64_t>(shifted[0]) * static_cast<uint64_t>(pe->ple_mult[0]);
      for (int k = 1; k < n; ++k) m ^= static_cast<uint64_t>(shifted[static_cast<size_t>(k)]) * static_cast<uint64_t>(pe->ple_mult[static_cast<size_t>(k)]);
      for (int h = 0; h < pe->ple_heads_per; ++h, ++head_i) {
        const int64_t mod = pe->ple_sizes[static_cast<size_t>(head_i)];
        int64_t r = static_cast<int64_t>(m) % mod;
        if (r < 0) r += mod;
        ids.push_back(r + pe->ple_off[static_cast<size_t>(head_i)]);
      }
    }
  }
  // ... and their places in the window input
  void ple_ids(const std::array<int64_t, 3>& shifted, uint8_t* dst, std::vector<int64_t>& ids, std::vector<uint8_t*>& dsts) const {
    const size_t k0 = ids.size();
    ple_row_ids(shifted, ids);
    for (size_t h = 0; h < ids.size() - k0; ++h) dsts.push_back(dst + h * static_cast<size_t>(E->ple_row_bytes));
  }

  // ---- PLE read-ahead (SpecConfig::ple_ahead) --------------------------------------------------------------------------
  // Rows are named by tokens only (pos, pos-1, pos-2, EOS-substituted), so a row can be read as soon as the token that
  // names it is known: the root's at commit, a drafted node's after the drafter pass that made it. The window's gather
  // then copies them from the row cache and waits only for rows still in flight (PleTier::gather).
  std::vector<int64_t> ple_pend_ids;  // a main window's rows queued by fill, gathered at the graph launch (ple_ahead >= 1)
  std::vector<uint8_t*> ple_pend_dst;
  void ple_finish() {
    if (ple_pend_ids.empty()) return;
    struct PleGuard {
      SpecEngine::Impl* self;
      ~PleGuard() {
        self->ple_pend_ids.clear();
        self->ple_pend_dst.clear();
        if (self->ple_ready_host && self->ple_pend_epoch != 0) {
          std::atomic_ref<uint32_t>(*self->ple_ready_host).store(self->ple_pend_epoch, std::memory_order_release);
        }
      }
    } guard{this};
    const auto t0 = std::chrono::steady_clock::now();
    E->ple_gather(ple_pend_ids, ple_pend_dst);
    E->ple_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    ++E->ple_windows;
  }
  bool ple_ahead_on() const {
    if (vx_s7_opt_on() && pipeline) return ple_engine() != nullptr;
    return (sc.ple_ahead >= 2 || vx_s7_opt_on()) && E->ple_layer >= 0 && E->ple_reader && !pipeline && !attached_steps;
  }
  // the rows of a token at `pos` of request `q`, given the token lookup at positions <= pos
  template <class Tok>
  void ple_ahead_at(int pos, const Tok& tok) {
    if (!ple_engine()) return;
    std::vector<int64_t> ids;
    ple_row_ids(ngram_of(pos, tok), ids);
    if (!ids.empty()) ple_prefetch_all(ids.data(), static_cast<int>(ids.size()));
  }
  // the rows of the nodes of a tree being drafted from node `from` on (the root is node 0)
  void ple_ahead_nodes(const SReq& q, const DraftTree& t, size_t from) {
    if (!ple_engine()) return;
    std::vector<int64_t> ids;
    std::vector<int32_t> path;
    for (size_t v = from; v < t.nodes.size(); ++v) {
      path.clear();
      for (int a = static_cast<int>(v); a >= 0; a = a == 0 ? -1 : t.nodes[static_cast<size_t>(a)].parent) path.push_back(a);
      std::reverse(path.begin(), path.end());
      const auto tok = [&](int p) { return p < q.pos ? tok_at(q, p) : t.nodes[static_cast<size_t>(path[static_cast<size_t>(p - q.pos)])].token; };
      ple_row_ids(ngram_of(q.pos + t.nodes[v].depth, tok), ids);
    }
    if (!ids.empty()) ple_prefetch_all(ids.data(), static_cast<int>(ids.size()));
  }
  // tokens at pos, pos-1, pos-2 for PLE given a token lookup; positions before the segment start become EOS (the segment
  // starts after the last EOS strictly before pos, as Engine::Impl::ple_rows_for). Only an EOS at pos-1 or pos-2 changes
  // the three tokens (an earlier one leaves seg <= pos-2), so only those two are read (O(1) per row)
  template <class Tok>
  std::array<int64_t, 3> ngram_of(int pos, const Tok& tok) const {
    int seg = std::max(0, pos - 2);
    for (int p = pos - 1; p >= std::max(0, pos - 2); --p)
      if (tok(p) == E->eos) {
        seg = p + 1;
        break;
      }
    std::array<int64_t, 3> s{};
    for (int k = 0; k < 3; ++k) s[static_cast<size_t>(k)] = (pos - seg >= k) ? tok(pos - k) : E->eos;
    return s;
  }

  // The existing controller packs exactly one TreeWindow. Engine::begin_run on
  // each stage fills its canonical header and owns that stage's sole epoch.
  void fill_main(const std::vector<WRow>& rows, const std::vector<WReq>& requests, int R, int n4,
                 const std::vector<int32_t>& porder = {}, const std::vector<float>& gain = {},
                 const std::vector<int32_t>& subtree = {}, float lambda = 0.f) {
    if (!pipeline) {
      const bool defer_ple = (sc.ple_ahead >= 1 || s7_late_ple_on()) && !attached_steps;
      fill(rows, requests, R, n4, true, porder, gain, subtree, lambda, defer_ple);
      return;
    }
    if (!porder.empty() || lambda != 0) fail("spec: pipeline Tree pruning is not supported");
    controller_window = {}; controller_tree = {};
    controller_window.kind = gpu::WindowKind::Tree;
    for (size_t i = 0; i < rows.size(); ++i) {
      const auto& r = rows[i];
      const int base = rq(r.req).base_req;
      controller_window.rows.push_back({base, r.pos, static_cast<int>(i), r.parent, r.token,
        (r.cert ? exec::kRowCommit : 0u) | ((!vx_s7_opt_on() && r.want) ? exec::kRowLogits : 0u)});
      controller_tree.rows.push_back({r.base, r.slot, r.save, r.anc});
    }
    for (const auto& r : requests)
      controller_tree.requests.push_back({r.first, r.count, r.n_certain, rq(r.req).base_req});
    controller_window.track_data = &controller_tree;
    if (ple_ahead_on()) {
      if (ple_engine()) {
        std::vector<int64_t> ids;
        for (const auto& r : rows) ple_row_ids(r.ngram, ids);
        if (!ids.empty()) ple_prefetch_all(ids.data(), static_cast<int>(ids.size()));
      }
    }
  }

  mutable bool tp_commit_inflight = false;
  void sync_inflight_tp_commit() const {
    if (!tp_commit_inflight) return;
    struct DevGuard {
      int dev;
      ~DevGuard() noexcept { if (dev >= 0) (void)cudaSetDevice(dev); }
    } dg{prepared_device};
    for (auto* stage : controller_stages) {
      if (stage && stage->prepared_device >= 0) {
        VX_CK(cudaSetDevice(stage->prepared_device));
        VX_CK(cudaStreamSynchronize(stage->st));
      }
    }
    tp_commit_inflight = false;
  }
  void sync_inflight_tp_commit_nothrow() noexcept {
    if (!tp_commit_inflight) return;
    for (auto* stage : controller_stages) {
      if (stage && stage->prepared_device >= 0) {
        (void)cudaSetDevice(stage->prepared_device);
        (void)cudaStreamSynchronize(stage->st);
      }
    }
    if (prepared_device >= 0) (void)cudaSetDevice(prepared_device);
    tp_commit_inflight = false;
  }

  void commit_pipeline(const std::vector<internal::AcceptedPath>& paths, bool pass0, bool side_hit = false, bool sync_tp = true) {
    struct DevGuard {
      int dev;
      ~DevGuard() noexcept { if (dev >= 0) (void)cudaSetDevice(dev); }
    } dev_guard{prepared_device};
    try {
      sync_inflight_tp_commit();
      // Patch 12: when side drafter is active, defer TP+EP-4 MTP true steps across consecutive hits by appending into
      // the expanded d_pend ring (pend_stride()=256), and only flush with PrefixCacheOnly when full or on a miss
      // whose backlog + new rows exceeds Rmtp!
      std::vector<int> pend_base_offs(paths.size(), 0);
      const bool d2_solo = standalone_dflash2_active();
      if (m_tp_active && is_mtp_controller() && !d2_solo) {
        if (side_pool && paths.size() == 1) {
          const auto& p = paths[0];
          auto& q = reqs.at(static_cast<size_t>(p.base_req));
          const int cur_p = static_cast<int>(q.pend.size());
          const int add_p = static_cast<int>(p.rows.size());
          if (cur_p > 0) {
            continue_slot(p.base_req, attached_rows[static_cast<size_t>(p.rows.front())].token);
            int next_row = 0;
            for (const auto& pe : q.pend) next_row = std::max(next_row, pe.row + 1);
            const bool need_flush = side_hit ? (next_row + add_p > pend_stride())
                                             : (cur_p + add_p > Rmtp || next_row + add_p > pend_stride() || !pass0);
            if (need_flush) {
              run_true_steps({p.base_req}, false, {}, {},
                             mtp_prefix_supported() ? MtpStepKind::PrefixCacheOnly : MtpStepKind::Full);
              pend_base_offs[0] = 0;
            } else {
              pend_base_offs[0] = next_row;
            }
          }
        } else {
          for (const auto& p : paths) {
            if (!reqs.at(static_cast<size_t>(p.base_req)).pend.empty()) {
              continue_slot(p.base_req, attached_rows[static_cast<size_t>(p.rows.front())].token);
              run_true_steps({p.base_req}, false, {});
            }
          }
        }
      }
      if (vx_s7_opt_on() && controller_stages.size() > 1) {
        const bool eff_pass0 = pass0 && !side_hit && !d2_solo;
        const bool async_p0 = tp_commit_async_on() && eff_pass0 && m_tp_active && is_mtp_controller() && sc.commit_pass0;
        const size_t ng = pipeline ? pipeline->n_groups() : 0;
        if (pipeline && ng > 0) {
          for (size_t gi = 0; gi < ng; ++gi) {
            pipeline->group_run(gi, [&](size_t k) { controller_stages[k]->begin_commit_attached(paths, pend_base_offs); });
          }
          VX_CK(cudaSetDevice(prepared_device));
          const auto& tgrp = pipeline->group(ng - 1);
          if (async_p0 && tgrp.is_tp_ep()) {
            for (size_t gi = 0; gi + 1 < ng; ++gi) {
              const auto& grp = pipeline->group(gi);
              if (grp.is_tp_ep()) {
                pipeline->group_run(gi, [&](size_t k) {
                  Impl* stg = controller_stages[k];
                  VX_CK(cudaSetDevice(stg->prepared_device));
                  VX_CK(cudaStreamSynchronize(stg->st));
                });
                VX_CK(cudaSetDevice(prepared_device));
                for (size_t k = grp.stage_begin; k < grp.stage_end; ++k)
                  controller_stages[k]->end_commit_attached(paths, /*pass0=*/false, /*sync_stream=*/false);
              } else {
                controller_stages[grp.stage_begin]->end_commit_attached(paths, /*pass0=*/false, /*sync_stream=*/true);
              }
            }
            for (size_t k = tgrp.stage_begin; k < tgrp.stage_end; ++k)
              controller_stages[k]->end_commit_attached(paths, /*pass0=*/false, /*sync_stream=*/false);
            VX_CK(cudaSetDevice(prepared_device));
            std::vector<int> ids;
            std::vector<int32_t> next;
            ids.reserve(paths.size());
            next.reserve(paths.size());
            for (const auto& p : paths) { ids.push_back(p.base_req); next.push_back(p.next_token); }
            issue_pass0(ids, next);
            if (!p0.live) {
              pipeline->group_run(ng - 1, [&](size_t k) {
                Impl* stg = controller_stages[k];
                VX_CK(cudaSetDevice(stg->prepared_device));
                VX_CK(cudaStreamSynchronize(stg->st));
              });
              VX_CK(cudaSetDevice(prepared_device));
            }
          } else {
            for (size_t gi = 0; gi < ng; ++gi) {
              const auto& grp = pipeline->group(gi);
              const bool is_term = (gi + 1 == ng);
              const bool term_needs_p0 = is_term && eff_pass0 && is_mtp_controller() && mtp && sc.commit_pass0;
              if (grp.is_tp_ep()) {
                if (sync_tp || term_needs_p0 || !is_term) {
                  pipeline->group_run(gi, [&](size_t k) {
                    Impl* stg = controller_stages[k];
                    VX_CK(cudaSetDevice(stg->prepared_device));
                    VX_CK(cudaStreamSynchronize(stg->st));
                  });
                  VX_CK(cudaSetDevice(prepared_device));
                } else {
                  tp_commit_inflight = true;
                }
                for (size_t k = grp.stage_begin; k < grp.stage_end; ++k)
                  controller_stages[k]->end_commit_attached(paths, is_term ? eff_pass0 : false, /*sync_stream=*/false);
              } else {
                controller_stages[grp.stage_begin]->end_commit_attached(paths, is_term ? eff_pass0 : false, /*sync_stream=*/true);
              }
            }
          }
        } else {
          for (auto* stage : controller_stages) stage->begin_commit_attached(paths, pend_base_offs);
          for (size_t k = 0; k < controller_stages.size(); ++k)
            controller_stages[k]->end_commit_attached(paths, (k + 1 == controller_stages.size()) ? eff_pass0 : false, /*sync_stream=*/true);
        }
      } else {
        for (auto* stage : controller_stages) stage->commit_attached(paths, pass0 && !side_hit && !d2_solo);
      }
    } catch (...) {
      const auto error = std::current_exception();
      try { pipeline->begin_close(); } catch (...) {}
      std::rethrow_exception(error);
    }
    VX_CK(cudaSetDevice(prepared_device));
  }

  // ---- L1: multi-card pipeline window overlap --------------------------------------------------------------------------
  // VX_L1_PW: 1 = default on for pipeline (suppressed on strict-greedy PP-2 offloading windows when auto), 0 = off,
  // 2 = always overlap + rollback check, 3 = diagnosis (at every pipeline commit the next window B is drafted on the terminal card:
  // its root g = the drafter's top-1 after the window's last node, then the policy's chain from g; full acceptance, g hits
  // and, for the hits, B's drafts against the tokens that commit later are counted; nothing overlaps).
  // Single-request deterministic chains only. The chain's speculative MTP steps sit at MTP positions n_mtp + j with their
  // K/V and hidden in scratch slot pw_ctx[j]; B's steps take slot group 1 (slots 1 + G .. 2G of the request, G = 2 Rm),
  // apart from the slots draft() hands out from 1.
  int pw_mode() const {
    if (pipeline && pipeline->is_tp_ep()) return 0;
    const int env_m = [] {
      const char* e = std::getenv("VX_L1_PW");
      if (!e || !*e) return -1;
      std::string s(e);
      for (char& ch : s)
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
      if (s == "auto") return -1;
      return std::atoi(e);
    }();
    if (env_m >= 0) return env_m;
    if (sc.l1_pw >= 0) return sc.l1_pw;
    if (pipeline) return pipeline->n_pw_stages() >= 2 ? 1 : 0;
    return 0;
  }
  size_t pw_n_stages() const { return pipeline ? pipeline->n_pw_stages() : 1; }
  bool pw_alloc_overlap() const {
    const int m = pw_mode();
    return m == 1 || m == 2;
  }
  bool pw_deep_alloc() const {
    return pw_alloc_overlap() && multi_stage && (n_gdn + n_qsa <= 26);
  }
  bool pw_earlier_offload() const {
    if (!pipeline) return false;
    const size_t n_pre = pw_n_stages() > 0 ? pw_n_stages() - 1 : 0;
    for (size_t k = 0; k < n_pre; ++k) {
      const auto& grp = pipeline->group(k);
      for (size_t j = grp.stage_begin; j < grp.stage_end && j < controller_stages.size(); ++j)
        if (controller_stages[j] && controller_stages[j]->s3 && !controller_stages[j]->s3->all_vram_static()) return true;
    }
    return false;
  }
  int pw_rolling_mode() const {
    const char* er = std::getenv("VX_L1_ROLLING");
    if (er && *er) return std::atoi(er);
    return 0;
  }
  int pw_roll_min_q() const {
    const char* em = std::getenv("VX_L1_ROLL_MIN_Q");
    if (em && *em) return std::max(1, std::atoi(em));
    return 1;
  }
  int pw_max_step() const {
    const char* ems = std::getenv("VX_L1_MAX_STEP");
    if (ems && *ems) return std::atoi(ems);
    return (pw_rolling_mode() >= 2) ? 2 : 0;
  }
  bool pw_all_stages_deep_alloc() const {
    if (!pipeline || controller_stages.empty()) return false;
    const size_t ng = pipeline->n_groups();
    const size_t lim = pipeline->has_terminal_tp_ep() ? (ng > 0 ? ng - 1 : 0) : ng;
    for (size_t k = 0; k < lim; ++k) {
      const auto& grp = pipeline->group(k);
      for (size_t j = grp.stage_begin; j < grp.stage_end && j < controller_stages.size(); ++j)
        if (!controller_stages[j] || !controller_stages[j]->pw_deep_alloc()) return false;
    }
    return true;
  }
  int pw_wave_max() const {
    if (!pipeline) return 1;
    const int n = static_cast<int>(pw_n_stages());
    const size_t n_pre = n > 0 ? static_cast<size_t>(n - 1) : 0;
    int min_snaps = controller_stages.empty() ? 1 : 8;
    for (size_t k = 0; k < n_pre; ++k) {
      const auto& grp = pipeline->group(k);
      for (size_t j = grp.stage_begin; j < grp.stage_end && j < controller_stages.size(); ++j)
        if (controller_stages[j]) min_snaps = std::min(min_snaps, controller_stages[j]->pw_nsnaps);
    }
    const int hard_max = (n >= 3 && !pw_earlier_offload() && min_snaps >= 2 && pw_all_stages_deep_alloc())
                             ? std::min({n, min_snaps + 1, 8})
                             : std::min(n, 2);
    const char* ew = std::getenv("VX_L1_WAVE_MAX");
    if (ew && *ew) return std::clamp(std::atoi(ew), 1, hard_max);
    const char* ed = std::getenv("VX_L1_DEPTH");
    if (ed && *ed) return std::clamp(std::atoi(ed), 2, hard_max);
    const int def_w = 3;
    return std::min(def_w, hard_max);
  }
  int pw_wave_init() const {
    const int wm = pw_wave_max();
    const char* ei = std::getenv("VX_L1_WAVE_INIT");
    if (ei && *ei) return std::clamp(std::atoi(ei), 1, wm);
    return wm;
  }
  int pw_depth() const {
    return pw_wave_max();
  }
  int pw_stair_mode() const {
    const char* es = std::getenv("VX_L1_STAIR");
    return (es && *es) ? std::atoi(es) : 1;
  }
  size_t pw_target_stage(size_t N, size_t r, int stair) const {
    if (r >= N) return 0;
    const int base = static_cast<int>(N - 1 - r);
    if (N >= 5 && r >= 2) return static_cast<size_t>(std::clamp(base, 0, 1));
    const int hold = (stair == 2 && r >= 3) ? static_cast<int>(r - 2) : 0;
    return static_cast<size_t>(std::max(0, base - hold));
  }
  struct PwStats {
    uint64_t windows = 0, chain = 0, full = 0, hit = 0, b_rows = 0, extra = 0, passes = 0, eval = 0, eval_drafts = 0, eval_ok = 0;
    double ms = 0;
    void add(const PwStats& o) {
      windows += o.windows, chain += o.chain, full += o.full, hit += o.hit, b_rows += o.b_rows, extra += o.extra;
      passes += o.passes, eval += o.eval, eval_drafts += o.eval_drafts, eval_ok += o.eval_ok, ms += o.ms;
    }
  };
  PwStats pw_req, pw_all;
  std::vector<int32_t> pw_q1;  // drafter top-1 at each node of the last drafted tree (-1: the node's step did not run)
  std::vector<float> pw_qp;    // drafter top-1 probability corresponding to pw_q1
  TreePolicy pw_pol;
  PhiloxDecider pw_fallback_dec{0};
  Decider* pw_dec = nullptr;
  bool pw_pol_ok = false;
  std::vector<int32_t> pw_ctx;  // scratch slot of the speculative MTP step at MTP position n_mtp + j
  struct PwEval {
    int root_pos = 0;
    std::vector<int32_t> toks;  // toks[k] at root_pos + k (toks[0] = g, already matched)
  };
  std::vector<PwEval> pw_evals;

  // ---- Async 2-lane micro-batch pipelining on multi-stage PP (Default mode, disjoint requests per lane) ----
  struct PpLaneRec {
    bool active = false;
    bool begun_prefix = false;
    bool ended_prefix = false;
    bool prepared_last = false;
    bool begun_last = false;
    bool ended_last = false;
    size_t prepared_prefix_n = 0;
    size_t begun_prefix_n = 0;
    size_t ended_prefix_n = 0;
    int R = 0;
    int n_rows = 0;
    uint32_t epoch_prefix = 0;
    std::chrono::steady_clock::time_point t_start;
    gpu::WindowIn w;
    gpu::WindowIn ws;
    internal::TreeWindow tree;
    std::vector<VRow> rows;
    std::vector<std::vector<int>> row_of;
    std::vector<int> reqs;
    std::vector<VerifyItem> items_copy;
    gpu::StepOut out_last;
  };
  // Snapshot of per-stage live recurrent/indexer/host state for L1 rollback and 2-lane PP abort recovery.
  struct PwSnap {
    bool live = false;
    int of = -1, req = -1, b0 = 0, nb = 0, ngdn = 0, nqsa = 0;
    float *gdn = nullptr, *conv = nullptr, *ple = nullptr, *raw = nullptr, *pooled = nullptr;
    __half* gdn_f16 = nullptr;
    int pos = 0, last_eos = -1, qpos = 0;
    size_t hist_n = 0, qhist_n = 0;
    std::vector<exec::Row> rows;
    internal::TreeWindow tree;
  };
  PpLaneRec pp_lane[2];
  // Pre-allocated per-request-slot rollback snapshots (1 per req slot, shared across lanes 0/1;
  // budgeted in sizing_only and allocated inside pw_alloc() before S3 placement — zero runtime cudaMalloc).
  std::vector<PwSnap> pp_pre_snap_pool;

  static bool pp_lanes_env_on() {
    static const bool env_on = [] {
      const char* s = std::getenv("VX_PP_LANES");
      return !s || !*s || std::atoi(s) != 0;
    }();
    return env_on;
  }

  void pp_pre_snap_clear(int lane) noexcept {
    if (lane < 0 || lane > 1) return;
    for (auto& sn : pp_pre_snap_pool) {
      if (sn.of == lane) sn.live = false;
    }
  }

  void pp_pre_snap_take(int lane, const PpLaneRec& L) {
    if (lane < 0 || lane > 1) return;
    const size_t nr = L.tree.requests.size();
    VX_CK(cudaSetDevice(prepared_device));
    for (auto& sn : pp_pre_snap_pool) {
      if (sn.of == lane) sn.live = false;
    }
    for (size_t i = 0; i < nr; ++i) {
      const auto& tr = L.tree.requests[i];
      if (tr.first < 0 || static_cast<size_t>(tr.first) >= L.ws.rows.size()) continue;
      const auto& row = L.ws.rows[static_cast<size_t>(tr.first)];
      const int req = row.req;
      if (req < 0 || static_cast<size_t>(req) >= pp_pre_snap_pool.size())
        fail("pp-lane: req {} out of pre-allocated snapshot pool (size {})", req, pp_pre_snap_pool.size());
      PwSnap& sn = pp_pre_snap_pool[static_cast<size_t>(req)];
      if (sn.live && sn.of != lane)
        fail("pp-lane: req {} already snapshotted in active lane {}", req, sn.of);
      const int pos0 = row.pos;
      int pos1 = pos0;
      for (const auto& rr : L.ws.rows) {
        if (rr.req == req && rr.pos > pos1) pos1 = rr.pos;
      }
      const int ixr = std::max(1, D.ix_ratio);
      const int reach = std::max(pos1, pos0 + Rm);
      sn.b0 = pos0 / ixr;
      sn.nb = std::min(pw_nb_max(), reach / ixr - sn.b0 + 1);
      pw_snap_copy(sn, req, 0);
      const auto& base = E->reqs.at(static_cast<size_t>(req));
      const SReq& q = reqs.at(static_cast<size_t>(req));
      sn.pos = base.pos;
      sn.last_eos = base.last_eos;
      sn.hist_n = base.hist.size();
      sn.qpos = q.pos;
      sn.qhist_n = q.hist.size();
      sn.req = req;
      sn.of = lane;
      sn.live = true;
    }
  }

  bool pp_pre_snap_restore_all(int lane) noexcept {
    if (lane < 0 || lane > 1) return true;
    bool any = false;
    for (const auto& sn : pp_pre_snap_pool) if (sn.live && sn.of == lane) { any = true; break; }
    if (!any) return true;
    bool ok = true;
    if (cudaSetDevice(prepared_device) != cudaSuccess) ok = false;
    for (auto& sn : pp_pre_snap_pool) {
      if (!sn.live || sn.of != lane) continue;
      try {
        pw_snap_copy(sn, sn.req, 1);
      } catch (...) {
        ok = false;
      }
      try {
        if (sn.req >= 0 && static_cast<size_t>(sn.req) < E->reqs.size()) {
          auto& base = E->reqs[static_cast<size_t>(sn.req)];
          base.pos = sn.pos;
          base.last_eos = sn.last_eos;
          if (sn.hist_n <= base.hist.size()) base.hist.resize(sn.hist_n);
        }
        if (sn.req >= 0 && static_cast<size_t>(sn.req) < reqs.size()) {
          SReq& q = reqs[static_cast<size_t>(sn.req)];
          q.pos = sn.qpos;
          if (sn.qhist_n <= q.hist.size()) q.hist.resize(sn.qhist_n);
        }
      } catch (...) {
        ok = false;
      }
      sn.live = false;
    }
    try {
      lsa_state.invalidate(st);
    } catch (...) {
      ok = false;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) ok = false;
    return ok;
  }

  bool pp_has_inflight() const {
    return pp_lane[0].active || pp_lane[1].active;
  }

  bool pp_lanes_available() const {
    if (!pp_lanes_env_on() || !pipeline || pipeline->is_tp_ep() || pipeline->is_hybrid() || pipeline->n_stages() < 2)
      return false;
    if (max_req_slots < 2) return false;
    if (!pw_alloc_overlap() || scr.n_slots < 2 * Rm) return false;
    if (!E || E->cfg.sel.mode != gpu::Mode::Default || E->cfg.sel.require_batch_invariance) return false;
    if (controller_stages.size() < pipeline->n_stages()) return false;
    for (size_t k = 0; k < pipeline->n_stages(); ++k) {
      const auto* stg = controller_stages[k];
      if (!stg || static_cast<int>(stg->pp_pre_snap_pool.size()) < max_req_slots) return false;
    }
    return true;
  }

  void pp_end_prefix(PpLaneRec& L) {
    if (!L.begun_prefix || L.ended_prefix) return;
    struct DevGuard {
      int dev;
      ~DevGuard() noexcept { if (dev >= 0) (void)cudaSetDevice(dev); }
    } dev_guard{prepared_device};
    const size_t N = pipeline->n_stages();
    const size_t n_end = std::min(L.begun_prefix_n, N > 0 ? N - 1 : size_t{0});
    gpu::StepOut tmp;
    for (size_t k = L.ended_prefix_n; k < n_end; ++k) {
      gpu::Engine& ek = pipeline->stage(k);
      VX_CK(cudaSetDevice(ek.device()));
      L.ended_prefix_n = k + 1;
      ek.end_run(L.ws, tmp, false);
    }
    L.ended_prefix = true;
  }

  void pp_begin_prefix(int lane, PpLaneRec& L) {
    struct DevGuard {
      int dev;
      ~DevGuard() noexcept { if (dev >= 0) (void)cudaSetDevice(dev); }
    } dev_guard{prepared_device};
    const size_t N = pipeline->n_stages();
    L.prepared_prefix_n = 0;
    L.begun_prefix = false;
    L.begun_prefix_n = 0;
    L.ended_prefix_n = 0;
    L.ended_prefix = false;
    L.ws.track_data = &L.tree;
    L.w.track_data = &L.tree;
    for (size_t k = 0; k + 1 < N; ++k) {
      gpu::Engine& ek = pipeline->stage(k);
      VX_CK(cudaSetDevice(ek.device()));
      multi::set_stage_wavefront(ek, true);
      controller_stages[k]->attached_window_live = false;
      controller_stages[k]->attached_window_done = false;
      ek.prepare_window(L.ws, false);
      L.prepared_prefix_n = k + 1;
    }
    for (size_t k = 0; k + 1 < N; ++k) {
      gpu::Engine& ek = pipeline->stage(k);
      VX_CK(cudaSetDevice(ek.device()));
      controller_stages[k]->pp_pre_snap_take(lane, L);
      ek.begin_run(L.ws, false);
      L.begun_prefix_n = k + 1;
      L.begun_prefix = true;
      controller_stages[k]->ple_finish();
    }
    L.epoch_prefix = pipeline->stage(0).impl().epoch;
  }

  void pp_begin_last(int lane, PpLaneRec& L) {
    if (L.begun_last) return;
    struct DevGuard {
      int dev;
      ~DevGuard() noexcept { if (dev >= 0) (void)cudaSetDevice(dev); }
    } dev_guard{prepared_device};
    const size_t N = pipeline->n_stages();
    L.w.track_data = &L.tree;
    gpu::Engine& el = pipeline->stage(N - 1);
    VX_CK(cudaSetDevice(el.device()));
    multi::set_stage_wavefront(el, true);
    el.prepare_window(L.w, false);
    L.prepared_last = true;
    controller_stages[N - 1]->pp_pre_snap_take(lane, L);
    el.begin_run(L.w, false);
    L.begun_last = true;
    L.ended_last = false;
    controller_stages[N - 1]->ple_finish();
    if (el.impl().epoch != L.epoch_prefix)
      fail("pp-lane: terminal stage epoch {} != prefix epoch {}", el.impl().epoch, L.epoch_prefix);
  }

  void pp_abort_lanes() noexcept {
    if (!pipeline) return;
    const size_t N = pipeline->n_stages();
    bool abort_failed = false;
    for (int l = 0; l < 2; ++l) {
      PpLaneRec& L = pp_lane[l];
      if (!L.active) continue;
      const size_t n_pref = N > 0 ? N - 1 : size_t{0};
      const size_t n_begun = std::min(L.begun_prefix_n, n_pref);
      const size_t n_prep = std::min(L.prepared_prefix_n, n_pref);
      if (L.begun_prefix && !L.ended_prefix) {
        for (size_t k = L.ended_prefix_n; k < n_begun; ++k) {
          L.ended_prefix_n = k + 1;
          try {
            gpu::Engine& ek = pipeline->stage(k);
            if (cudaSetDevice(ek.device()) != cudaSuccess) abort_failed = true;
            gpu::StepOut tmp;
            ek.end_run(L.ws, tmp, false);
          } catch (...) {
            abort_failed = true;
          }
        }
        L.ended_prefix = true;
      }
      for (size_t k = n_begun; k < n_prep; ++k) {
        pipeline->stage(k).abort_unstaged_window();
      }
      if (N > 0) {
        if (L.begun_last && !L.ended_last) {
          L.ended_last = true;
          try {
            gpu::Engine& el = pipeline->stage(N - 1);
            if (cudaSetDevice(el.device()) != cudaSuccess) abort_failed = true;
            gpu::StepOut tmp;
            el.end_run(L.w, tmp, false);
          } catch (...) {
            abort_failed = true;
          }
        } else if (L.prepared_last && !L.begun_last) {
          pipeline->stage(N - 1).abort_unstaged_window();
        }
      }
      // Restore every stage's pre-root snapshot for uncommitted lane `l` after in-flight runs have drained.
      for (size_t k = 0; k < N; ++k) {
        if (k < controller_stages.size() && controller_stages[k]) {
          if (!controller_stages[k]->pp_pre_snap_restore_all(l)) abort_failed = true;
        }
      }
      L = {};
    }
    uint32_t max_ep = 0;
    for (size_t k = 0; k < N; ++k) {
      max_ep = std::max(max_ep, pipeline->stage(k).impl().epoch);
    }
    for (size_t k = 0; k < N; ++k) {
      pipeline->stage(k).advance_epoch_to(max_ep);
      multi::set_stage_wavefront(pipeline->stage(k), false);
      if (k < controller_stages.size() && controller_stages[k]) {
        controller_stages[k]->attached_window_live = false;
        controller_stages[k]->attached_window_done = false;
      }
    }
    if (abort_failed) {
      try {
        pipeline->begin_close();
      } catch (...) {}
    }
    (void)cudaSetDevice(prepared_device);
  }

  void pw_note_draft(const TreePolicy& pol, Decider* dec, const std::vector<int32_t>& tok, const std::vector<float>& p, bool ok) {
    pw_pol = pol;
    pw_dec = dec ? dec : &pw_fallback_dec;
    pw_pol_ok = dec && pol.chain() && pol.max_nodes >= 1 && std::max(pol.max_nodes, pol.burst_max_nodes) + 1 <= Rm;
    int32_t best = -1;
    size_t bi = 0;
    for (size_t i = 0; ok && i < tok.size() && i < p.size(); ++i)
      if (tok[i] >= 0 && (best < 0 || p[i] > p[bi] || (p[i] == p[bi] && tok[i] < best))) best = tok[i], bi = i;
    pw_q1.assign(1, best);
    pw_qp.assign(1, best >= 0 ? p[bi] : 0.f);
  }
  void pw_note_q(int32_t v, const Dist& q) {
    if (v < 0) return;
    if (pw_q1.size() <= static_cast<size_t>(v)) pw_q1.resize(static_cast<size_t>(v) + 1, -1);
    if (pw_qp.size() <= static_cast<size_t>(v)) pw_qp.resize(static_cast<size_t>(v) + 1, 0.f);
    const int32_t ag = q.empty() ? -1 : q.argmax();
    pw_q1[static_cast<size_t>(v)] = ag;
    pw_qp[static_cast<size_t>(v)] = ag >= 0 ? static_cast<float>(q.prob(ag)) : 0.f;
  }
  int pw_slot(int req, int group, int k) const {
    const int g = Rm;
    if (k < 0 || k >= g || group < 0 || group >= 8) fail("l1: chain slot {} of group {} outside {} slots", k, group, g);
    return req_index(req) * mslots_per_req + 1 + g * group + k;
  }
  // one drafter step of the chain at MTP position n_mtp + j (its ancestors: pw_ctx[0 .. j)), into scratch slot `slot`
  Dist pw_step(int req, int j, int32_t token, int slot) {
    SReq& q = rq(req);
    if (j < 0 || j > static_cast<int>(pw_ctx.size())) fail("l1: chain step {} past the context ({})", j, pw_ctx.size());
    WRow w;
    w.req = req;
    w.pos = q.n_mtp + j;
    w.parent = -1;
    w.token = token;
    w.cert = false;
    w.base = q.n_mtp;
    for (int a = 0; a < j; ++a) {
      if (pw_ctx[static_cast<size_t>(a)] < 0) fail("l1: chain step {} has no slot", a);
      w.anc.push_back(-1 - pw_ctx[static_cast<size_t>(a)]);
    }
    w.anc.push_back(0);
    w.slot = slot;
    w.oslot = slot;
    w.src = m_multi + static_cast<size_t>(j == 0 ? root_slot(req) : pw_ctx[static_cast<size_t>(j - 1)]) * D.HCH;
    if (static_cast<int>(pw_ctx.size()) <= j) pw_ctx.resize(static_cast<size_t>(j) + 1, -1);
    pw_ctx[static_cast<size_t>(j)] = slot;
    const int R = bucket_for(mbuckets, 1);
    fill_mtp_all({w}, {{0, 1, 0, req}}, R, 4);
    double ms = 0;
    launch_mtp_all(false, R, &ms);
    pw_req.ms += ms;
    ++pw_req.passes;
    const int K = std::max(1, sc.draft_topk);
    std::vector<std::pair<int32_t, float>> v;
    for (int k = 0; k < K; ++k) v.push_back({h_topk_tok[k], h_topk_p[k]});
    std::sort(v.begin(), v.end());
    Dist d;
    for (const auto& [tk, p] : v) d.tok.push_back(tk), d.p.push_back(p);
    return d;
  }
  // the next window after a chain of `dl` speculative steps (pw_ctx[0 .. dl)): root g, then the policy's chain from g.
  // next_g = the drafter's top-1 at its last node when that node's step ran (else -1).
  struct PwChain {
    DraftTree tree;
    int32_t next_g = -1;
    float next_gp = 0.f;
    std::vector<int32_t> q1;  // drafter top-1 per node (-1: its step did not run)
    std::vector<float> qp;
  };
  PwChain pw_extend(int req, int dl, int32_t g, int group, bool is_terminal_z = false) {
    SReq& q = rq(req);
    if (static_cast<int>(pw_ctx.size()) < dl) fail("l1: chain of {} steps, context {}", dl, pw_ctx.size());
    pw_ctx.resize(static_cast<size_t>(dl));
    TreePolicy ext_pol = pw_pol;
    static const int pw_burst_all = [] {
      const char* s_pba = std::getenv("VX_PW_BURST_ALL");
      return (!s_pba || !*s_pba) ? 1 : std::atoi(s_pba);
    }();
    if (!pw_burst_all) ext_pol.burst_max_nodes = 0;
    if (is_terminal_z && ext_pol.chain() && !ext_pol.prose_now && ext_pol.max_nodes == 3 && std::min(Rm, Rw) >= 6) {
      const char* etb = std::getenv("VX_PW_TAIL_BURST");
      const int tb = (etb && *etb) ? std::atoi(etb) : 0;
      if (tb > 0) {
        const char* epq = std::getenv("VX_MTP_BURST_PATH_Q");
        const char* eqc = std::getenv("VX_MTP_BURST_QCONF");
        ext_pol.burst_max_nodes = std::min<int32_t>(std::min(Rm, Rw) - 1, tb >= 2 ? tb : 5);
        ext_pol.burst_path_q = (epq && *epq && std::atof(epq) > 0.0) ? std::atof(epq) : 0.65;
        ext_pol.burst_q_conf = (eqc && *eqc && std::atof(eqc) > 0.0) ? static_cast<float>(std::atof(eqc)) : 0.68f;
      }
    }
    TreeBuilder b(g, q.n_mtp + dl + 1, ext_pol, *pw_dec);
    std::vector<int32_t> q1;
    std::vector<float> qp;
    while (!b.done()) {
      const std::vector<int32_t> want = b.want();
      std::vector<Dist> qs;
      for (int32_t v : want) {
        const DraftNode& nv = b.tree().nodes[static_cast<size_t>(v)];
        if (nv.depth != v || (v > 0 && nv.parent != v - 1)) fail("l1: the chain builder asked for node {} at depth {}", v, nv.depth);
        qs.push_back(pw_step(req, dl + nv.depth, nv.token, pw_slot(req, group, nv.depth)));
        if (q1.size() <= static_cast<size_t>(v)) q1.resize(static_cast<size_t>(v) + 1, -1);
        if (qp.size() <= static_cast<size_t>(v)) qp.resize(static_cast<size_t>(v) + 1, 0.f);
        const int32_t ag = qs.back().empty() ? -1 : qs.back().argmax();
        q1[static_cast<size_t>(v)] = ag;
        qp[static_cast<size_t>(v)] = ag >= 0 ? static_cast<float>(qs.back().prob(ag)) : 0.f;
      }
      b.feed(qs);
    }
    PwChain out;
    out.tree = b.take();
    const size_t last = out.tree.nodes.size() - 1;
    out.next_g = last < q1.size() ? q1[last] : -1;
    out.next_gp = last < qp.size() ? qp[last] : 0.f;
    out.q1 = std::move(q1);
    out.qp = std::move(qp);
    return out;
  }
  void pw_report(bool final_line) {
    const PwStats& s = final_line ? pw_all : pw_req;
    const auto r = [](uint64_t a, uint64_t b) { return b ? static_cast<double>(a) / static_cast<double>(b) : 0.0; };
    std::printf("l1 diag%s: windows %llu chain %llu full %llu (a %.3f) g-hit %llu (b %.3f) h %.3f | B rows/window %.2f | hit-B drafts "
                "accepted-if-run %llu/%llu (%.3f) over %llu B | drafter passes %llu (extra %llu) %.3f ms/window\n",
                final_line ? " total" : "", static_cast<unsigned long long>(s.windows), static_cast<unsigned long long>(s.chain),
                static_cast<unsigned long long>(s.full), r(s.full, s.chain), static_cast<unsigned long long>(s.hit), r(s.hit, s.full),
                r(s.hit, s.chain), r(s.b_rows, s.chain), static_cast<unsigned long long>(s.eval_ok),
                static_cast<unsigned long long>(s.eval_drafts), r(s.eval_ok, s.eval_drafts), static_cast<unsigned long long>(s.eval),
                static_cast<unsigned long long>(s.passes), static_cast<unsigned long long>(s.extra), s.chain ? s.ms / static_cast<double>(s.chain) : 0.0);
    std::fflush(stdout);
  }
  // VX_L1_PW=3, before the pipeline commit of the last window (the terminal stream is idle, pass 0 not issued yet)
  void pw_diag(const std::vector<VerifyItem>& items, const std::vector<std::vector<int32_t>>& paths, const std::vector<int32_t>& finals,
               bool more) {
    if (items.size() != 1 || !mtp || paths.size() != 1 || finals.size() != 1) return;
    const int req = items[0].req;
    SReq& q = rq(req);
    const DraftTree& t = *items[0].tree;
    const auto& path = paths[0];
    // tokens known now: committed history, this window's accepted path, its final token
    const int known_end = q.pos + static_cast<int>(path.size()) + 2;
    const auto known = [&](int p) -> int32_t {
      if (p < q.pos) return q.hist.at(static_cast<size_t>(p));
      const int k = p - q.pos;
      if (k == 0) return t.nodes[0].token;
      if (k <= static_cast<int>(path.size())) return t.nodes[static_cast<size_t>(path[static_cast<size_t>(k - 1)])].token;
      if (k == static_cast<int>(path.size()) + 1) return finals[0];
      return -1;
    };
    for (size_t e = 0; e < pw_evals.size();) {
      const PwEval& ev = pw_evals[e];
      int ok = 0;
      bool done = true;
      for (size_t k = 1; k < ev.toks.size(); ++k) {
        const int p = ev.root_pos + static_cast<int>(k);
        if (p >= known_end) { done = false; break; }
        if (known(p) != ev.toks[k]) break;
        ++ok;
      }
      if (done || !more) {
        ++pw_req.eval;
        pw_req.eval_drafts += ev.toks.size() - 1;
        pw_req.eval_ok += static_cast<uint64_t>(ok);
        pw_evals.erase(pw_evals.begin() + static_cast<std::ptrdiff_t>(e));
      } else {
        ++e;
      }
    }
    ++pw_req.windows;
    bool chain = pw_pol_ok && !t.nodes.empty() && q.n_mtp == t.root_pos && q.pos == t.root_pos;
    const int dl = static_cast<int>(t.nodes.size()) - 1;
    for (int v = 1; chain && v <= dl; ++v) {
      const DraftNode& n = t.nodes[static_cast<size_t>(v)];
      chain = n.parent == v - 1 && n.depth == v && !n.pruned;
      if (chain && v < dl) chain = static_cast<size_t>(v) < q.mslot.size() && q.mslot[static_cast<size_t>(v)] >= 0;
    }
    if (chain) {
      ++pw_req.chain;
      const bool full = static_cast<int>(path.size()) == dl;
      pw_ctx.assign(static_cast<size_t>(dl), -1);
      for (int v = 1; v < dl; ++v) pw_ctx[static_cast<size_t>(v - 1)] = req_index(req) * mslots_per_req + q.mslot[static_cast<size_t>(v)];
      int32_t g = static_cast<size_t>(dl) < pw_q1.size() ? pw_q1[static_cast<size_t>(dl)] : -1;
      if (dl > 0 && (g < 0 || static_cast<size_t>(dl) >= q.mslot.size() || q.mslot[static_cast<size_t>(dl)] < 0)) {
        // the last node's step did not run in draft(): one more step for the guess
        const Dist d = pw_step(req, dl - 1, t.nodes[static_cast<size_t>(dl)].token, node_slot(req, dl));
        g = d.empty() ? -1 : d.argmax();
        ++pw_req.extra;
      } else if (dl > 0) {
        pw_ctx[static_cast<size_t>(dl - 1)] = req_index(req) * mslots_per_req + q.mslot[static_cast<size_t>(dl)];
      }
      if (g >= 0) {
        const bool hit = full && finals[0] == g;
        pw_req.full += full ? 1 : 0;
        pw_req.hit += hit ? 1 : 0;
        const PwChain b = pw_extend(req, dl, g, 1);
        pw_req.b_rows += b.tree.nodes.size();
        if (hit) {
          PwEval ev;
          ev.root_pos = t.root_pos + dl + 1;
          for (const auto& n : b.tree.nodes) ev.toks.push_back(n.token);
          pw_evals.push_back(std::move(ev));
        }
      }
    }
    if (!more) {
      pw_report(false);
      pw_all.add(pw_req);
      pw_req = {};
      pw_evals.clear();
      pw_report(true);
    }
  }

  // ---- L1 overlap (VX_L1_PW = 1 / 2) ----------------------------------------------------------------------------------
  // Two windows in flight: X under verification and its successor Y (X's drafts all accepted, X's final = Y's root g). Y runs
  // on the earlier stages right after X leaves each (end X@k -> snapshot + speculative commit of X's whole path -> begin
  // Y@k: every stage engine still sees one window at a time); the last stage runs Y only after X's verdict, so its logits,
  // outputs, hyper rows and the drafter stream serve one window at a time as before. A wrong guess (or mode 2) restores the
  // snapshot on the earlier stages, commits X's true path with the serial commit kernels there and on the last stage, and
  // skips Y's epoch on the last stage. Y's speculative rows use scratch slots Rm .. 2 Rm - 1 (the other half from X's), its
  // drafter steps MTP slot group 1 - X's (draft() hands out group 0).
  bool pw_suppress_next = false;
  bool pw_suppress_window = false;
  bool pw_overlap() const {
    const int m = pw_mode();
    if (m != 1 && m != 2) return false;
    if (pw_suppress_window && !pw_has_inflight()) return false;
    return true;
  }
  struct PwWin {
    bool live = false, fresh = false;
    gpu::WindowIn w, ws;               // the last stage's window / the earlier stages' (logits and hyper flags stripped)
    internal::TreeWindow tree;
    DraftTree dt;                      // a successor's chain (draft() hands it to the caller)
    int req = -1, root_pos = 0, n = 0, half = 0, last_node = 0;
    int32_t g = -1;                    // a successor's root = the assumed final token of its predecessor
    std::vector<int32_t> toks, slot_of;  // row tokens; MTP scratch slot of each row's drafter step (-1: did not run)
    int32_t next_g = -1;               // drafter top-1 after the last row (-1: that step did not run)
    float next_gp = 0.f;               // drafter top-1 probability of next_g
    std::vector<uint8_t> begun, ended;
    std::vector<uint32_t> epoch;
  };
  static constexpr int kPwMaxWins = 16;
  PwWin pw_win[kPwMaxWins];
  std::vector<int> pw_q;
  int pw_x = -1, pw_y = -1, pw_z = -1;  // synced from pw_q[0..2]
  void pw_sync_xyz() {
    pw_x = pw_q.size() >= 1 ? pw_q[0] : -1;
    pw_y = pw_q.size() >= 2 ? pw_q[1] : -1;
    pw_z = pw_q.size() >= 3 ? pw_q[2] : -1;
  }
  bool pw_in_q(int wi) const {
    for (int x : pw_q)
      if (x == wi) return true;
    return false;
  }
  DraftTree pw_dt;                     // the tree the last draft() built
  bool pw_armed = false;               // draft() built pw_dt for the next main window
  struct PwCount {
    uint64_t windows = 0, fresh = 0, succ = 0, valid = 0, doom = 0, not_full = 0, g_miss = 0, ended = 0, forced = 0, spec_n = 0, undo_n = 0;
    double spec_us = 0, undo_us = 0, issue_us = 0;
    uint64_t deferred = 0, settle_n = 0;  // b4
    double settle_us = 0;
    void add(const PwCount& o) {
      windows += o.windows, fresh += o.fresh, succ += o.succ, valid += o.valid, doom += o.doom, not_full += o.not_full;
      g_miss += o.g_miss, ended += o.ended, forced += o.forced, spec_n += o.spec_n, undo_n += o.undo_n;
      spec_us += o.spec_us, undo_us += o.undo_us, issue_us += o.issue_us;
      deferred += o.deferred, settle_n += o.settle_n, settle_us += o.settle_us;
    }
  };
  PwCount pw_c, pw_ct;
  // per earlier stage: the state a speculative commit replaced (state after the window's own rows)
  static constexpr int kPwMaxSnaps = 8;
  static constexpr int kPwMaxPreSnaps = kPwMaxSnaps + 1;
  PwSnap pw_snap[kPwMaxSnaps];
  PwSnap pw_pre_root[kPwMaxPreSnaps];
  int pw_nsnaps = 1;
  int pw_npre = 2;
  struct PwMtpSnap {
    bool live = false;
    int of = -1, req = -1, n_mtp = 0, b0 = 0, nb = 0;
    decltype(SReq::pend) pend;
  } pw_mtp_snap;
  std::vector<exec::RequestSlot> pw_rs;
  int pw_nb_max() const { return ((pw_deep_alloc() ? 8 : 2) * Rm + 2) / std::max(1, D.ix_ratio) + 2; }
  void pw_alloc_one(PwSnap& s) {
    s.ngdn = n_gdn;
    s.nqsa = n_qsa;
    const size_t gs = static_cast<size_t>(D.v_heads) * D.kd * D.vd;
    const size_t gn = std::max<size_t>(1, static_cast<size_t>(n_gdn)) * gs;
    if (gdn_state_fp16) s.gdn_f16 = dalloc<__half>(gn);
    else s.gdn = dalloc<float>(gn);
    s.conv = dalloc<float>(std::max<size_t>(1, static_cast<size_t>(n_gdn)) * 3 * D.conv_dim);
    s.ple = dalloc<float>(9 * static_cast<size_t>(D.HCH));
    s.raw = dalloc<float>(std::max<size_t>(1, static_cast<size_t>(n_qsa)) * 4 * D.ix_dim);
    s.pooled = dalloc<float>(std::max<size_t>(1, static_cast<size_t>(n_qsa)) * static_cast<size_t>(pw_nb_max()) * D.ix_dim);
  }
  size_t pw_snap_bytes() const {
    const size_t gs = static_cast<size_t>(D.v_heads) * D.kd * D.vd;
    const size_t gn = std::max<size_t>(1, static_cast<size_t>(n_gdn)) * gs;
    const auto align256 = [](size_t n_elems, size_t elem_sz) -> size_t {
      return static_cast<size_t>(ru(static_cast<int64_t>(n_elems * elem_sz) + 64, 256));
    };
    return align256(gn, gdn_state_fp16 ? sizeof(__half) : sizeof(float))
         + align256(std::max<size_t>(1, static_cast<size_t>(n_gdn)) * 3 * D.conv_dim, sizeof(float))
         + align256(9 * static_cast<size_t>(D.HCH), sizeof(float))
         + align256(std::max<size_t>(1, static_cast<size_t>(n_qsa)) * 4 * D.ix_dim, sizeof(float))
         + align256(std::max<size_t>(1, static_cast<size_t>(n_qsa)) * static_cast<size_t>(pw_nb_max()) * D.ix_dim, sizeof(float));
  }
  void pw_alloc() {  // S2 allocation (before expert placement)
    pw_nsnaps = pw_deep_alloc() ? ((n_gdn + n_qsa <= 10) ? 7 : 4) : 1;
    pw_npre = std::min(kPwMaxPreSnaps, pw_nsnaps + 1);
    for (int i = 0; i < pw_nsnaps; ++i) pw_alloc_one(pw_snap[i]);
    for (int i = 0; i < pw_npre; ++i) pw_alloc_one(pw_pre_root[i]);
    pp_pre_snap_pool.clear();
    if (sc.pp_lanes_budget && max_req_slots >= 2) {
      const uint64_t one_b = pw_snap_bytes();
      const uint64_t need_b = static_cast<uint64_t>(max_req_slots) * one_b;
      const uint64_t cap_b = prepared_card_vram > 0
          ? std::max<uint64_t>(256ull << 20, prepared_card_vram / 8)
          : (2048ull << 20);
      if (one_b > 0 && need_b <= cap_b) {
        pp_pre_snap_pool.resize(static_cast<size_t>(max_req_slots));
        for (int i = 0; i < max_req_slots; ++i) pw_alloc_one(pp_pre_snap_pool[static_cast<size_t>(i)]);
      }
    }
  }
  exec::RequestSlot pw_rslot(int req) {
    if (pw_rs.size() <= static_cast<size_t>(req)) pw_rs.resize(static_cast<size_t>(req) + 1, exec::RequestSlot{0, -1, 0, 0});
    exec::RequestSlot& r = pw_rs[static_cast<size_t>(req)];
    if (r.state < 0) VX_CK(cudaMemcpy(&r, E->d_slots + req, sizeof r, cudaMemcpyDeviceToHost));
    return r;
  }
  void pw_snap_copy(PwSnap& sn, int req, int dir) {  // on this stage's stream: 0 = live -> snapshot, 1 = snapshot -> live
    const exec::RequestSlot rs = pw_rslot(req);
    const kern::Pools& P = E->P;
    if (P.n_gdn > sn.ngdn || P.n_qsa > sn.nqsa) fail("l1: stage holds {} GDN / {} QSA layers, snapshot {} / {}", P.n_gdn, P.n_qsa, sn.ngdn, sn.nqsa);
    const size_t gs = static_cast<size_t>(D.v_heads) * D.kd * D.vd;
    const size_t gn = static_cast<size_t>(P.n_gdn) * gs;
    if (gn > 0) {
      float* live_gdn = P.gdn_state + static_cast<size_t>(rs.state) * gn;
      if (sn.gdn_f16) {
        const unsigned blk = static_cast<unsigned>((gn + 255) / 256);
        if (dir == 0) pack_f32_to_f16_kernel<<<blk, 256, 0, st>>>(live_gdn, sn.gdn_f16, gn);
        else unpack_f16_to_f32_kernel<<<blk, 256, 0, st>>>(sn.gdn_f16, live_gdn, gn);
        ck();
      } else {
        VX_CK(cudaMemcpyAsync(dir ? live_gdn : sn.gdn, dir ? sn.gdn : live_gdn, gn * sizeof(float), cudaMemcpyDeviceToDevice, st));
      }
    }
    struct Part { float* live; float* snap; size_t n; };
    const Part parts[] = {
        {P.gdn_conv + static_cast<size_t>(rs.state) * P.n_gdn * 3 * D.conv_dim, sn.conv, static_cast<size_t>(P.n_gdn) * 3 * D.conv_dim},
        {P.ple_hist + static_cast<size_t>(rs.ple_slot) * 9 * D.HCH, sn.ple, 9 * static_cast<size_t>(D.HCH)},
        {P.raw_keys + static_cast<size_t>(rs.state) * P.n_qsa * 4 * D.ix_dim, sn.raw, static_cast<size_t>(P.n_qsa) * 4 * D.ix_dim}};
    for (const Part& p : parts)
      if (p.n) VX_CK(cudaMemcpyAsync(dir ? p.live : p.snap, dir ? p.snap : p.live, p.n * sizeof(float), cudaMemcpyDeviceToDevice, st));
    if (P.n_qsa > 0 && sn.nb > 0) {
      l1_pooled_copy_kernel<<<dim3(static_cast<unsigned>(sn.nb), static_cast<unsigned>(P.n_qsa)), 128, 0, st>>>(P, D, rs, sn.b0, sn.nb,
                                                                                                             sn.pooled, dir);
      ck();
    }
  }
  PwSnap* pw_snap_find(int of) {
    for (int i = 0; i < pw_nsnaps; ++i)
      if (pw_snap[i].live && pw_snap[i].of == of) return &pw_snap[i];
    return nullptr;
  }
  bool pw_snap_has(int of) const {
    for (int i = 0; i < pw_nsnaps; ++i)
      if (pw_snap[i].live && pw_snap[i].of == of) return true;
    return false;
  }
  void pw_snap_drop(int of) {
    for (int i = 0; i < pw_nsnaps; ++i)
      if (pw_snap[i].live && pw_snap[i].of == of) pw_snap[i].live = false;
  }
  void pw_snap_clear() {
    for (int i = 0; i < pw_nsnaps; ++i) pw_snap[i].live = false;
  }
  // before a speculative commit of window `of` on this (earlier) stage: positions [pos0, pos1] may change pooled blocks
  void pw_snap_take(int of, int req, int pos0, int pos1) {
    int idx = -1;
    for (int i = 0; i < pw_nsnaps; ++i)
      if (!pw_snap[i].live) { idx = i; break; }
    if (idx < 0) fail("l1: no free snapshot slot on stage (nsnaps={})", pw_nsnaps);
    PwSnap& sn = pw_snap[idx];
    VX_CK(cudaSetDevice(prepared_device));
    const int reach = std::max(pos1, pos0 + (pw_nsnaps > 1 ? (pw_nsnaps + 1) * Rm : Rm));
    sn.b0 = pos0 / D.ix_ratio;
    sn.nb = std::min(pw_nb_max(), reach / D.ix_ratio - sn.b0 + 1);
    pw_snap_copy(sn, req, 0);
    const auto& base = E->reqs.at(static_cast<size_t>(req));
    const SReq& q = reqs.at(static_cast<size_t>(req));
    sn.pos = base.pos, sn.last_eos = base.last_eos, sn.hist_n = base.hist.size();
    sn.qpos = q.pos, sn.qhist_n = q.hist.size();
    sn.rows = attached_rows;
    sn.tree = attached_tree;
    sn.live = true, sn.of = of, sn.req = req;
  }
  // the speculative commit was wrong: the state after the window's own rows, its host view and its attached record
  void pw_snap_restore(int of = -1) {
    PwSnap* sn = of >= 0 ? pw_snap_find(of) : nullptr;
    if (!sn) {
      for (int i = 0; i < pw_nsnaps; ++i)
        if (pw_snap[i].live && (!sn || pw_snap[i].pos < sn->pos)) sn = &pw_snap[i];
    }
    if (!sn) fail("l1: restore without a snapshot");
    VX_CK(cudaSetDevice(prepared_device));
    pw_snap_copy(*sn, sn->req, 1);
    lsa_state.invalidate(st);
    auto& base = E->reqs.at(static_cast<size_t>(sn->req));
    SReq& q = reqs.at(static_cast<size_t>(sn->req));
    base.pos = sn->pos, base.last_eos = sn->last_eos, base.hist.resize(sn->hist_n);
    q.pos = sn->qpos, q.hist.resize(sn->qhist_n);
    attached_rows = sn->rows;
    attached_tree = sn->tree;
    attached_window_live = true, attached_window_done = true;
    pw_snap_clear();
  }
  PwSnap* pw_pre_root_find(int of) {
    for (int i = 0; i < pw_npre; ++i)
      if (pw_pre_root[i].live && pw_pre_root[i].of == of) return &pw_pre_root[i];
    return nullptr;
  }
  bool pw_pre_root_has(int of) const {
    for (int i = 0; i < pw_npre; ++i)
      if (pw_pre_root[i].live && pw_pre_root[i].of == of) return true;
    return false;
  }
  void pw_pre_root_drop(int of) {
    for (int i = 0; i < pw_npre; ++i)
      if (pw_pre_root[i].live && pw_pre_root[i].of == of) pw_pre_root[i].live = false;
  }
  void pw_pre_root_clear() {
    for (int i = 0; i < pw_npre; ++i) pw_pre_root[i].live = false;
  }
  void pw_pre_root_take(int of, int req, int pos0, int pos1, const Impl* ctrl = nullptr) {
    const Impl& c = ctrl ? *ctrl : *this;
    int idx = -1;
    for (int i = 0; i < pw_npre; ++i)
      if (pw_pre_root[i].live && pw_pre_root[i].of == of) { idx = i; break; }
    if (idx < 0) {
      for (int i = 0; i < pw_npre; ++i)
        if (!pw_pre_root[i].live) { idx = i; break; }
    }
    if (idx < 0) {
      // Reclaim any stale pre-root snapshot slot whose window index is neither live nor queued on the controller.
      for (int i = 0; i < pw_npre; ++i) {
        const int w_of = pw_pre_root[i].of;
        if (w_of < 0 || w_of >= kPwMaxWins || (!c.pw_win[w_of].live && !c.pw_in_q(w_of))) {
          pw_pre_root[i].live = false;
          idx = i;
          break;
        }
      }
    }
    if (idx < 0) fail_resource(req, "l1: no free pre-root snapshot slot for window {}", of);
    PwSnap& sn = pw_pre_root[idx];
    VX_CK(cudaSetDevice(prepared_device));
    const int reach = std::max(pos1, pos0 + (pw_nsnaps > 1 ? (pw_nsnaps + 1) * Rm : Rm));
    sn.b0 = pos0 / D.ix_ratio;
    sn.nb = std::min(pw_nb_max(), reach / D.ix_ratio - sn.b0 + 1);
    pw_snap_copy(sn, req, 0);
    const auto& base = E->reqs.at(static_cast<size_t>(req));
    const SReq& q = reqs.at(static_cast<size_t>(req));
    sn.pos = base.pos, sn.last_eos = base.last_eos, sn.hist_n = base.hist.size();
    sn.qpos = q.pos, sn.qhist_n = q.hist.size();
    sn.rows.clear();
    sn.tree = {};
    sn.live = true, sn.of = of, sn.req = req;
  }
  void pw_pre_root_restore(int of) {
    PwSnap* sn = of >= 0 ? pw_pre_root_find(of) : nullptr;
    if (!sn) {
      for (int i = 0; i < pw_npre; ++i)
        if (pw_pre_root[i].live && (!sn || pw_pre_root[i].pos < sn->pos)) sn = &pw_pre_root[i];
    }
    if (!sn) return;
    VX_CK(cudaSetDevice(prepared_device));
    pw_snap_copy(*sn, sn->req, 1);
    lsa_state.invalidate(st);
    VX_CK(cudaStreamSynchronize(st));
    auto& base = E->reqs.at(static_cast<size_t>(sn->req));
    SReq& q = reqs.at(static_cast<size_t>(sn->req));
    base.pos = sn->pos, base.last_eos = sn->last_eos, base.hist.resize(sn->hist_n);
    q.pos = sn->qpos, q.hist.resize(sn->qhist_n);
    attached_rows.clear();
    attached_tree = {};
    attached_window_live = false;
    attached_window_done = false;
    pw_pre_root_clear();
  }
  void pw_mtp_snap_take_local(int req, int b0, int nb, size_t np) {
    if (!mtp || !pw_mtp_raw || !pw_mtp_pooled || !pw_mtp_pend) return;
    VX_CK(cudaSetDevice(prepared_device));
    VX_CK(cudaMemcpyAsync(pw_mtp_raw, mp.raw_keys + static_cast<size_t>(req) * 4 * D.ix_dim,
                          4 * static_cast<size_t>(D.ix_dim) * sizeof(float), cudaMemcpyDeviceToDevice, st));
    if (nb > 0) {
      const exec::RequestSlot mrs{0, req, req * D.max_pages, 0};
      l1_pooled_copy_kernel<<<dim3(static_cast<unsigned>(nb), 1u), 128, 0, st>>>(
          mp, D_full, mrs, b0, nb, pw_mtp_pooled, 0);
      ck();
    }
    if (np > 0) {
      VX_CK(cudaMemcpyAsync(pw_mtp_pend, d_pend + static_cast<size_t>(req) * static_cast<size_t>(pend_stride()) * D.HCH,
                            np * static_cast<size_t>(D.HCH) * sizeof(float), cudaMemcpyDeviceToDevice, st));
    }
  }
  void pw_mtp_snap_restore_local(int req, int b0, int nb, size_t np) {
    if (!mtp || !pw_mtp_raw || !pw_mtp_pooled || !pw_mtp_pend) return;
    VX_CK(cudaSetDevice(prepared_device));
    VX_CK(cudaMemcpyAsync(mp.raw_keys + static_cast<size_t>(req) * 4 * D.ix_dim, pw_mtp_raw,
                          4 * static_cast<size_t>(D.ix_dim) * sizeof(float), cudaMemcpyDeviceToDevice, st));
    if (nb > 0) {
      const exec::RequestSlot mrs{0, req, req * D.max_pages, 0};
      l1_pooled_copy_kernel<<<dim3(static_cast<unsigned>(nb), 1u), 128, 0, st>>>(
          mp, D_full, mrs, b0, nb, pw_mtp_pooled, 1);
      ck();
    }
    if (np > 0) {
      VX_CK(cudaMemcpyAsync(d_pend + static_cast<size_t>(req) * static_cast<size_t>(pend_stride()) * D.HCH, pw_mtp_pend,
                            np * static_cast<size_t>(D.HCH) * sizeof(float), cudaMemcpyDeviceToDevice, st));
    }
    lsa_state.invalidate(st);
    VX_CK(cudaStreamSynchronize(st));
  }
  void pw_mtp_snap_take(int of, int req, int reach_pos) {
    if (!mtp || !pw_mtp_raw || !pw_mtp_pooled || !pw_mtp_pend) return;
    pw_mtp_snap.live = false;
    const SReq& q = rq(req);
    pw_mtp_snap.of = of;
    pw_mtp_snap.req = req;
    pw_mtp_snap.n_mtp = q.n_mtp;
    pw_mtp_snap.pend = q.pend;
    pw_mtp_snap.b0 = std::max(0, q.n_mtp) / D.ix_ratio;
    pw_mtp_snap.nb = std::min(pw_nb_max(), std::max(reach_pos, q.n_mtp) / D.ix_ratio - pw_mtp_snap.b0 + 1);
    const size_t np = std::min<size_t>(q.pend.size(), static_cast<size_t>(pend_stride()));
    if (m_tp_active && pipeline && pipeline->tp_world() > 1) {
      pipeline->tp_run([&](size_t k) {
        controller_stages[k]->pw_mtp_snap_take_local(req, pw_mtp_snap.b0, pw_mtp_snap.nb, np);
      });
      VX_CK(cudaSetDevice(prepared_device));
    } else {
      pw_mtp_snap_take_local(req, pw_mtp_snap.b0, pw_mtp_snap.nb, np);
    }
    pw_mtp_snap.live = true;
  }
  void pw_mtp_snap_restore() {
    if (!mtp || !pw_mtp_snap.live || !pw_mtp_raw || !pw_mtp_pooled || !pw_mtp_pend) return;
    const int req = pw_mtp_snap.req;
    SReq& q = rq(req);
    q.n_mtp = pw_mtp_snap.n_mtp;
    q.pend = pw_mtp_snap.pend;
    const size_t np = std::min<size_t>(q.pend.size(), static_cast<size_t>(pend_stride()));
    if (m_tp_active && pipeline && pipeline->tp_world() > 1) {
      pipeline->tp_run([&](size_t k) {
        Impl* stg = controller_stages[k];
        stg->rq(req).n_mtp = pw_mtp_snap.n_mtp;
        stg->rq(req).pend = pw_mtp_snap.pend;
        stg->pw_mtp_snap_restore_local(req, pw_mtp_snap.b0, pw_mtp_snap.nb, np);
      });
      VX_CK(cudaSetDevice(prepared_device));
    } else {
      pw_mtp_snap_restore_local(req, pw_mtp_snap.b0, pw_mtp_snap.nb, np);
    }
    pw_mtp_snap.live = false;
  }
  void pw_require_idle() {
    if (!pw_q.empty() || pw_x >= 0 || pw_y >= 0 || pw_z >= 0)
      fail("l1: a pipeline call outside draft / verify / commit while windows are in flight");
    pw_settle_all();  // b4: deferred stage undos
  }
  int pw_free() const {
    for (int i = 0; i < kPwMaxWins; ++i)
      if (!pw_win[i].live && !pw_in_q(i)) return i;
    fail("l1: no free window record");
  }
  static double pw_us(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  }
  void pw_begin(int wi, size_t k) {
    struct DevGuard {
      int dev;
      ~DevGuard() noexcept { if (dev >= 0) (void)cudaSetDevice(dev); }
    } dev_guard{prepared_device};
    pw_settle(k, false);  // b4: a doomed successor's undo, deferred until this stage's next window (async on same stream)
    PwWin& w = pw_win[wi];
    const size_t n_phys = pipeline->n_stages();
    const auto& grp = pipeline->group(k);
    if (grp.is_tp_ep()) {
      const int base_req = rq(w.req).base_req;
      for (size_t j = grp.stage_begin; j < grp.stage_end; ++j) {
        gpu::Engine& ej = pipeline->stage(j);
        VX_CK(cudaSetDevice(ej.device()));
        ej.prepare_window(j + 1 < n_phys ? w.ws : w.w, false);
        if (j < controller_stages.size() && controller_stages[j]) {
          controller_stages[j]->pw_pre_root_take(wi, base_req, w.root_pos, w.root_pos + w.n, this);
        }
      }
      const size_t world = grp.world();
      std::vector<uint8_t> staged(world, 0);
      try {
        pipeline->group_run(k, [&](size_t j) {
          gpu::Engine& ej = pipeline->stage(j);
          VX_CK(cudaSetDevice(ej.device()));
          ej.stage_run(j + 1 < n_phys ? w.ws : w.w, false);
          staged[j - grp.stage_begin] = 1;
        });
      } catch (...) {
        uint32_t max_ep = 0;
        for (size_t j = grp.stage_begin; j < grp.stage_end; ++j) {
          gpu::Engine& ej = pipeline->stage(j);
          if (staged[j - grp.stage_begin]) ej.abort_staged_run();
          max_ep = std::max(max_ep, ej.impl().epoch);
        }
        for (size_t j = grp.stage_begin; j < grp.stage_end; ++j) {
          pipeline->stage(j).advance_epoch_to(max_ep);
        }
        throw;
      }
      std::vector<uint8_t> launched(world, 0);
      try {
        pipeline->group_run(k, [&](size_t j) {
          gpu::Engine& ej = pipeline->stage(j);
          VX_CK(cudaSetDevice(ej.device()));
          ej.launch_staged_run();
          launched[j - grp.stage_begin] = 1;
          if (j < controller_stages.size() && controller_stages[j]) controller_stages[j]->ple_finish();
        });
      } catch (...) {
        bool all_launched = true;
        for (uint8_t v : launched)
          if (!v) all_launched = false;
        if (all_launched) {
          w.begun[k] = 1;
          w.epoch[k] = pipeline->stage(grp.stage_end - 1).impl().epoch;
        } else {
          uint32_t max_ep = 0;
          for (size_t j = grp.stage_begin; j < grp.stage_end; ++j) {
            gpu::Engine& ej = pipeline->stage(j);
            if (launched[j - grp.stage_begin]) {
              try {
                (void)cudaSetDevice(ej.device());
                gpu::StepOut tmp;
                ej.end_run(j + 1 < n_phys ? w.ws : w.w, tmp, false);
              } catch (...) {}
            } else {
              ej.abort_staged_run();
            }
            max_ep = std::max(max_ep, ej.impl().epoch);
          }
          for (size_t j = grp.stage_begin; j < grp.stage_end; ++j) {
            pipeline->stage(j).advance_epoch_to(max_ep);
          }
        }
        throw;
      }
      w.begun[k] = 1;
      w.epoch[k] = pipeline->stage(grp.stage_end - 1).impl().epoch;
      return;
    }
    const size_t j = grp.stage_begin;
    gpu::Engine& e = pipeline->stage(j);
    VX_CK(cudaSetDevice(e.device()));
    e.prepare_window(j + 1 < n_phys ? w.ws : w.w, false);
    if (j < controller_stages.size() && controller_stages[j]) {
      controller_stages[j]->pw_pre_root_take(wi, rq(w.req).base_req, w.root_pos, w.root_pos + w.n, this);
    }
    VX_CK(cudaSetDevice(e.device()));
    e.begin_run(j + 1 < n_phys ? w.ws : w.w, false);
    w.begun[k] = 1;
    w.epoch[k] = e.impl().epoch;
    if (j < controller_stages.size() && controller_stages[j]) {
      controller_stages[j]->ple_finish();  // b3: the deferred PLE gather now (serial: end_run's before_sync, right after the begins)
    }
  }
  void pw_end(int wi, size_t k, gpu::StepOut* out) {
    struct DevGuard {
      int dev;
      ~DevGuard() noexcept { if (dev >= 0) (void)cudaSetDevice(dev); }
    } dev_guard{prepared_device};
    PwWin& w = pw_win[wi];
    if (!w.begun[k] || w.ended[k]) fail("l1: end of window record {} on stage {} (begun {}, ended {})", wi, k, w.begun[k], w.ended[k]);
    const size_t n_phys = pipeline->n_stages();
    const auto& grp = pipeline->group(k);
    if (grp.is_tp_ep()) {
      w.ended[k] = 1;
      std::vector<gpu::StepOut> tmps(grp.world());
      pipeline->group_run(k, [&](size_t j) {
        gpu::Engine& ej = pipeline->stage(j);
        VX_CK(cudaSetDevice(ej.device()));
        ej.end_run(j + 1 < n_phys ? w.ws : w.w, (j + 1 == n_phys && out) ? *out : tmps[j - grp.stage_begin], false);
      });
      return;
    }
    w.ended[k] = 1;
    const size_t j = grp.stage_begin;
    gpu::Engine& e = pipeline->stage(j);
    VX_CK(cudaSetDevice(e.device()));
    gpu::StepOut tmp;
    e.end_run(j + 1 < n_phys ? w.ws : w.w, out ? *out : tmp, false);
  }
  void pw_window_init(PwWin& w) {
    const size_t N = pw_n_stages();
    w.w.track_data = &w.tree;
    w.ws = w.w;
    for (auto& r : w.ws.rows) r.flags &= ~(exec::kRowLogits | exec::kRowHyper);
    w.ws.track_data = &w.tree;
    w.begun.assign(N, 0);
    w.ended.assign(N, 0);
    w.epoch.assign(N, 0);
  }
  // the main window fill_main just built, when it is the chain draft() made: a fresh window record (else -1: serial path)
  int pw_fresh() {
    if (!pw_armed || controller_tree.requests.size() != 1 || controller_window.rows.empty()) return -1;
    const auto& rows = controller_window.rows;
    const int n = static_cast<int>(rows.size());
    const int req = rows[0].req;
    if (pw_dt.nodes.empty() || pw_dt.root_pos != rows[0].pos || n > Rm) return -1;
    const auto order = pw_dt.dfs_order();
    if (static_cast<int>(order.size()) != n) return -1;
    SReq& q = rq(req);
    for (int j = 0; j < n; ++j) {
      const DraftNode& nd = pw_dt.nodes[static_cast<size_t>(order[static_cast<size_t>(j)])];
      const auto& r = rows[static_cast<size_t>(j)];
      if (nd.token != r.token || nd.depth != j || r.pos != rows[0].pos + j || r.parent != j - 1 || r.req != req ||
          controller_tree.rows[static_cast<size_t>(j)].slot != (j == 0 ? -1 : j))
        return -1;
    }
    const int i = pw_free();
    PwWin& w = pw_win[i];
    w = PwWin{};
    w.live = true, w.fresh = true;
    w.w = controller_window;
    w.tree = controller_tree;
    w.req = req, w.root_pos = rows[0].pos, w.n = n, w.half = 0, w.last_node = order.back();
    for (int j = 0; j < n; ++j) {
      const int v = order[static_cast<size_t>(j)];
      w.toks.push_back(rows[static_cast<size_t>(j)].token);
      const int sl = static_cast<size_t>(v) < q.mslot.size() ? q.mslot[static_cast<size_t>(v)] : -1;
      w.slot_of.push_back(j > 0 && sl >= 0 ? req_index(req) * mslots_per_req + sl : -1);
    }
    w.next_g = static_cast<size_t>(w.last_node) < pw_q1.size() ? pw_q1[static_cast<size_t>(w.last_node)] : -1;
    w.next_gp = static_cast<size_t>(w.last_node) < pw_qp.size() ? pw_qp[static_cast<size_t>(w.last_node)] : 0.f;
    pw_window_init(w);
    return i;
  }
  // the successor of the chain of active windows `chain` (where chain[0].root_pos == q.n_mtp and chain.back() is the parent window)
  int pw_make_successor_chain(const std::vector<int>& chain, bool is_terminal_z = false) {
    if (chain.empty()) return -1;
    VX_CK(cudaSetDevice(prepared_device));
    const int xi = chain.back();
    PwWin& x = pw_win[xi];
    SReq& q = rq(x.req);
    if (!pw_pol_ok || x.n > Rm) return -1;
    if (q.n_mtp != pw_win[chain[0]].root_pos) return -1;
    if (E && x.root_pos + x.n + std::max<int>(1, std::max(pw_pol.max_nodes, pw_pol.burst_max_nodes)) >= E->cfg.max_context) return -1;
    for (size_t r = 0; r < chain.size(); ++r) {
      const PwWin& cw = pw_win[chain[r]];
      if (cw.n > Rm) return -1;
      if (r > 0) {
        const PwWin& prv = pw_win[chain[r - 1]];
        if (cw.root_pos != prv.root_pos + prv.n) return -1;
      }
    }
    pw_ctx.clear();
    if (chain.size() >= 2) {
      const PwWin& prev = pw_win[chain[chain.size() - 2]];
      const char* ez_pre = std::getenv("VX_L1_Z_CONF");
      const char* ezf = std::getenv("VX_L1_Z_FULL_ONLY");
      const bool has_z_conf = (pw_pol.l1_z_conf > -50.f) || (ez_pre && *ez_pre);
      const bool deep_wave = (pw_wave_max() >= 4) || (pipeline && pipeline->is_hybrid());
      const int zf = (pw_pol.l1_z_full_only >= 0) ? pw_pol.l1_z_full_only
                     : ((ezf && *ezf) ? std::atoi(ezf) : ((has_z_conf || deep_wave) ? 0 : 2));
      if ((zf == 1 || zf == 2) && prev.n <= pw_pol.max_nodes) return -1;
      if ((zf == 2 || zf == 3) && x.n <= pw_pol.max_nodes) return -1;
      if (zf == 4 && chain.size() >= 3 && prev.n <= pw_pol.max_nodes) return -1;
      if (!has_z_conf && prev.next_gp < (deep_wave ? 0.18f : 0.35f)) return -1;
      for (size_t r = 0; r + 1 < chain.size(); ++r) {
        const PwWin& cw = pw_win[chain[r]];
        const int v_start = (r == 0) ? 1 : 0;
        for (int v = v_start; v < cw.n; ++v) {
          if (cw.slot_of[static_cast<size_t>(v)] < 0) return -1;
          pw_ctx.push_back(cw.slot_of[static_cast<size_t>(v)]);
        }
      }
    }
    const int v0 = chain.size() == 1 ? 1 : 0;
    const int dl = x.n - 1;
    for (int v = v0; v < dl; ++v) {
      if (x.slot_of[static_cast<size_t>(v)] < 0) return -1;
      pw_ctx.push_back(x.slot_of[static_cast<size_t>(v)]);
    }
    int32_t g = x.next_g;
    float gp = x.next_gp;
    if (dl >= v0) {
      const int step_idx = static_cast<int>(pw_ctx.size());
      pw_ctx.push_back(-1);
      if (g < 0 || x.slot_of[static_cast<size_t>(dl)] < 0) {  // the last row's drafter step did not run: one more for the guess
        const int slot = x.slot_of[static_cast<size_t>(dl)] >= 0 ? x.slot_of[static_cast<size_t>(dl)]
                         : x.fresh ? node_slot(x.req, x.last_node) : pw_slot(x.req, x.half, dl);
        const Dist d = pw_step(x.req, step_idx, x.toks[static_cast<size_t>(dl)], slot);
        g = d.empty() ? -1 : d.argmax();
        gp = g >= 0 ? static_cast<float>(d.prob(g)) : 0.f;
        x.next_g = g;
        x.next_gp = gp;
        x.slot_of[static_cast<size_t>(dl)] = slot;
        pw_ctx[static_cast<size_t>(step_idx)] = slot;
        ++pw_req.extra;
      } else {
        pw_ctx[static_cast<size_t>(step_idx)] = x.slot_of[static_cast<size_t>(dl)];
      }
    }
    if (g < 0) return -1;
    const char* eg = std::getenv("VX_L1_G_CONF");
    const char* ez = std::getenv("VX_L1_Z_CONF");
    const char* ew_conf = std::getenv("VX_L1_W_CONF");
    const bool has_g = (pw_pol.l1_g_conf > -50.f) || (eg && *eg);
    const bool has_z = (pw_pol.l1_z_conf > -50.f) || (ez && *ez);
    const float g_env = (pw_pol.l1_g_conf > -50.f) ? pw_pol.l1_g_conf : ((eg && *eg) ? static_cast<float>(std::atof(eg)) : 0.f);
    const float z_env = (pw_pol.l1_z_conf > -50.f) ? pw_pol.l1_z_conf : ((ez && *ez) ? static_cast<float>(std::atof(ez)) : 0.f);
    const float g_thr = has_g
                            ? (g_env <= -1.5f ? (x.n <= pw_pol.max_nodes ? static_cast<float>(pw_pol.q_conf) : 0.f)
                                              : (g_env < 0.f ? static_cast<float>(pw_pol.q_conf) : g_env))
                            : ((pw_earlier_offload() || (pipeline && pipeline->is_hybrid())) ? 0.25f : 0.f);
    const float z_thr = has_z ? (z_env < 0.f ? static_cast<float>(pw_pol.q_conf) : z_env) : (pw_wave_max() >= 4 ? 0.18f : 0.30f);
    const float w_thr = (ew_conf && *ew_conf) ? static_cast<float>(std::atof(ew_conf)) : z_thr;
    const char* ew3 = std::getenv("VX_L1_W3_CONF");
    const float w3_thr = (pw_pol.l1_w3_conf > -50.f) ? pw_pol.l1_w3_conf : ((ew3 && *ew3) ? static_cast<float>(std::atof(ew3)) : w_thr);
    const char* ew4 = std::getenv("VX_L1_W4_CONF");
    const float w4_thr = (ew4 && *ew4) ? static_cast<float>(std::atof(ew4)) : w3_thr;
    const char* eye = std::getenv("VX_L1_Y_EARLY_CONF");
    const float y_early_thr = (eye && *eye) ? static_cast<float>(std::atof(eye)) : 0.f;
    if (g_thr > 0.f && gp < g_thr) return -1;
    if (chain.size() == 1 && y_early_thr > 0.f && x.n <= pw_pol.max_nodes && gp < y_early_thr) return -1;
    if (chain.size() == 2 && z_thr > 0.f && gp < z_thr) return -1;
    if (chain.size() == 3 && w3_thr > 0.f && gp < w3_thr) return -1;
    if (chain.size() >= 4 && w4_thr > 0.f && gp < w4_thr) return -1;
    const int yh = (pw_wave_max() >= 3 && pw_all_stages_deep_alloc()) ? ((x.half + 1) & 7) : (1 - x.half);
    const int total_dl = static_cast<int>(pw_ctx.size());
    PwChain c = pw_extend(x.req, total_dl, g, yh, is_terminal_z);
    const int yi = pw_free();
    PwWin& y = pw_win[yi];
    y = PwWin{};
    y.live = true, y.fresh = false;
    y.req = x.req, y.half = yh, y.g = g;
    y.root_pos = x.root_pos + x.n;
    y.dt = std::move(c.tree);
    y.n = static_cast<int>(y.dt.nodes.size());
    y.last_node = y.n - 1;
    for (int j = 0; j < y.n; ++j) {
      y.toks.push_back(y.dt.nodes[static_cast<size_t>(j)].token);
      y.slot_of.push_back(static_cast<size_t>(j) < c.q1.size() && c.q1[static_cast<size_t>(j)] >= 0 ? pw_slot(y.req, yh, j) : -1);
    }
    y.next_g = c.next_g;
    y.next_gp = c.next_gp;
    const int base_req = q.base_req;
    y.w.kind = gpu::WindowKind::Tree;
    y.tree = {};
    for (int j = 0; j < y.n; ++j) {
      y.w.rows.push_back({base_req, y.root_pos + j, j, j - 1, y.toks[static_cast<size_t>(j)],
                          (j == 0 ? exec::kRowCommit : 0u) | (!vx_s7_opt_on() ? exec::kRowLogits : 0u)});
      internal::TreeRowMeta m;
      m.base = y.root_pos;
      m.slot = j == 0 ? -1 : Rm * yh + j;
      m.save = -1;
      for (int a = 0; a <= j; ++a) m.ancestors.push_back(a);
      y.tree.rows.push_back(std::move(m));
    }
    y.tree.requests.push_back({0, y.n, 1, base_req});
    pw_window_init(y);
    if (ple_ahead_on()) {  // as fill_main: the rows' PLE n-grams read ahead
      if (ple_engine()) {
        const auto tok = [&](int p) -> int64_t {
          if (p < q.pos) return tok_at(q, p);
          for (int cwi : chain) {
            const PwWin& cw = pw_win[cwi];
            if (p >= cw.root_pos && p < cw.root_pos + cw.n)
              return cw.toks[static_cast<size_t>(p - cw.root_pos)];
          }
          return y.toks[static_cast<size_t>(p - y.root_pos)];
        };
        std::vector<int64_t> ids;
        for (int j = 0; j < y.n; ++j) ple_row_ids(ngram_of(y.root_pos + j, tok), ids);
        if (!ids.empty()) ple_prefetch_all(ids.data(), static_cast<int>(ids.size()));
      }
    }
    return yi;
  }
  // earlier macro-stage k: X ended there; snapshot, X's whole path committed (next token = its successor's root)
  void pw_spec_commit(int xi, size_t k, int32_t next) {
    struct DevGuard {
      int dev;
      ~DevGuard() noexcept { if (dev >= 0) (void)cudaSetDevice(dev); }
    } dev_guard{prepared_device};
    const auto t0 = std::chrono::steady_clock::now();
    PwWin& x = pw_win[xi];
    const auto& grp = pipeline->group(k);
    internal::AcceptedPath p;
    p.base_req = rq(x.req).base_req;
    p.next_token = next;
    for (int j = 0; j < x.n; ++j) p.rows.push_back(j);
    pipeline->group_run(k, [&](size_t j) {
      Impl* s = controller_stages[j];
      s->pw_snap_take(xi, p.base_req, x.root_pos, x.root_pos + x.n);
      s->begin_commit_attached({p});
    });
    for (size_t j = grp.stage_begin; j < grp.stage_end; ++j) {
      controller_stages[j]->end_commit_attached({p}, false, false);
    }
    VX_CK(cudaSetDevice(prepared_device));
    pw_c.spec_us += pw_us(t0);
    ++pw_c.spec_n;
  }
  bool pw_same(const PwWin& x) const {
    if (static_cast<int>(controller_window.rows.size()) != x.n) return false;
    for (int j = 0; j < x.n; ++j) {
      const auto& r = controller_window.rows[static_cast<size_t>(j)];
      if (r.req != x.req || r.pos != x.root_pos + j || r.token != x.toks[static_cast<size_t>(j)]) return false;
    }
    return true;
  }
  // launch_main's pipeline branch for a verify window (false: not ours, the serial path runs it)
  bool pw_launch(int R, int n_rows, double* ms) {
    const bool armed = pw_armed;
    pw_armed = false;
    const size_t N = pw_n_stages();
    if (N < 2) return false;
    const auto start = std::chrono::steady_clock::now();
    gpu::StepOut out;
    if (pw_x >= 0) {  // the successor accepted at the last commit: its earlier stages ran, its last stage is running
      PwWin& x = pw_win[pw_x];
      if (x.fresh || !pw_same(x) || !x.begun[N - 1]) fail("l1: the window to verify is not the accepted successor");
      pw_end(pw_x, N - 1, &out);
    } else {
      if (!pw_q.empty() || pw_y >= 0 || pw_z >= 0) fail("l1: a successor without its window");
      if (pw_suppress_window && !pw_has_inflight()) {
        pw_suppress_window = false;
        return false;
      }
      pw_armed = armed;
      const int xi = pw_fresh();
      pw_armed = false;
      if (xi < 0) return false;
      pw_q.push_back(xi);
      pw_sync_xyz();
      ++pw_c.fresh;
      const auto t0 = std::chrono::steady_clock::now();
      pw_begin(xi, 0);  // launch stage 0 first so GPU 0 runs xi while stage N-1 drafts yi
      size_t k_beg = 1;
      for (; k_beg + 1 < N; ++k_beg) {
        if (k_beg < pw_pend.size() && pw_pend[k_beg].live && pw_pend[k_beg].z >= 0 &&
            pw_win[pw_pend[k_beg].z].begun[k_beg] && !pw_win[pw_pend[k_beg].z].ended[k_beg] && pw_stage_busy(k_beg))
          break;  // let busy stage drain its doomed window in parallel with drafting yi on stage N-1
        pw_begin(xi, k_beg);
      }
      const int W = pw_wave_init();
      const int stair = pw_stair_mode();
      const int yi = (W >= 2) ? pw_make_successor_chain(pw_q, W <= 2) : -1;
      struct YiGuard {
        PwWin* w = nullptr;
        bool committed = false;
        ~YiGuard() noexcept { if (w && !committed) w->live = false; }
      } yi_guard{yi >= 0 ? &pw_win[yi] : nullptr, false};
      for (; k_beg + 1 < N; ++k_beg) pw_begin(xi, k_beg);
      if (yi >= 0) {
        pw_q.push_back(yi);
        yi_guard.committed = true;
        pw_sync_xyz();
        ++pw_c.succ;
        const auto run_diag = [&](size_t d, size_t L_cur, bool end_tail) {
          for (size_t r = 1; r <= L_cur && r <= d; ++r) {
            const size_t k = d - r;
            if (k + 1 >= N) continue;
            if (r < L_cur) {
              const size_t k_lim = pw_target_stage(N, r, stair);
              if (k <= k_lim && !pw_win[pw_q[r]].begun[k]) {
                if (!pw_win[pw_q[r - 1]].ended[k]) pw_end(pw_q[r - 1], k, nullptr);
                pw_spec_commit(pw_q[r - 1], k, pw_win[pw_q[r]].g);
                pw_begin(pw_q[r], k);
              }
            }
            if (end_tail && stair >= 1) {
              const int w_prev = pw_q[r - 1];
              if (pw_win[w_prev].begun[k] && !pw_win[w_prev].ended[k] && k + 1 < N && pw_win[w_prev].begun[k + 1]) {
                pw_end(w_prev, k, nullptr);
              }
            }
          }
        };
        while (static_cast<int>(pw_q.size()) < W) {
          const size_t d_next = pw_q.size() - 1;
          if (stair >= 1 && N >= 3 && d_next >= 1 && d_next < N && !pipeline->is_hybrid()) {
            run_diag(d_next, pw_q.size(), false);
          }
          const bool is_last = (static_cast<int>(pw_q.size()) + 1 == W);
          const int next_wi = pw_make_successor_chain(pw_q, is_last);
          if (next_wi < 0) break;
          pw_q.push_back(next_wi);
          pw_sync_xyz();
          ++pw_c.succ;
        }
        pw_begin(xi, N - 1);
        pw_c.issue_us += pw_us(t0);
        const size_t L_final = pw_q.size();
        for (size_t d = 1; d < N; ++d) {
          run_diag(d, L_final, true);
        }
      } else {
        pw_begin(xi, N - 1);
        pw_c.issue_us += pw_us(t0);
        for (size_t k = 0; k + 1 < N; ++k) pw_end(xi, k, nullptr);
      }
      pw_end(xi, N - 1, &out);
    }
    const PwWin& x = pw_win[pw_x];
    for (size_t k = 1; k < N; ++k)
      if (x.epoch[k] != x.epoch[0]) fail("l1: stage {} ran the window at epoch {}, stage 0 at {}", k, x.epoch[k], x.epoch[0]);
    ++pw_c.windows;
    VX_CK(cudaSetDevice(prepared_device));
    main_last_R = R;
    main_logits_deferred = (E && E->tp_dense_active && vx_s7_opt_on() &&
        E->cfg.sel.mode != kern::Mode::Exact && !E->cfg.sel.require_batch_invariance &&
        R <= 128 && gpu::s7track::tp_main_argmax_supported(*E));
    if (out.next.size() != static_cast<size_t>(n_rows)) fail("spec: incomplete pipeline output");
    std::copy(out.next.begin(), out.next.end(), h_out);
    std::fill(h_pruned, h_pruned + R, 0);
    if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return true;
  }
  // draft(): the accepted successor's chain is the next tree
  bool pw_draft(int req, int32_t root, const TreePolicy& pol, Decider* dec, std::vector<DraftTree>& out) {
    if (pw_x < 0) return false;
    const PwWin& x = pw_win[pw_x];
    const SReq& q = rq(req);
    if (x.fresh || x.req != req || x.dt.nodes.empty() || x.dt.nodes[0].token != root || x.root_pos != q.pos ||
        !x.begun.back())
      fail("l1: draft() while windows are in flight, not for the accepted successor (req {} root {} at {})", req, root, q.pos);
    pw_pol = pol;
    pw_dec = dec ? dec : &pw_fallback_dec;
    pw_pol_ok = dec && pol.chain() && pol.max_nodes >= 1 && std::max(pol.max_nodes, pol.burst_max_nodes) + 1 <= Rm;
    out.assign(1, x.dt);
    return true;
  }
  void pw_commit_valid(const internal::AcceptedPath& acc) {
    struct DevGuard {
      int dev;
      ~DevGuard() noexcept { if (dev >= 0) (void)cudaSetDevice(dev); }
    } dev_guard{prepared_device};
    const size_t N = pw_n_stages();
    const size_t L = pw_q.size();
    if (L < 2) fail("l1: pw_commit_valid with queue size {}", L);
    const int xi = pw_q[0];
    const int yi = pw_q[1];
    PwWin& x = pw_win[xi];
    PwWin& y = pw_win[yi];
    const int req = x.req;
    ++pw_c.valid;
    // Validate all earlier stages and terminal ownership BEFORE dropping any snapshot.
    for (size_t k = 0; k + 1 < N; ++k) {
      const auto& grp = pipeline->group(k);
      for (size_t j = grp.stage_begin; j < grp.stage_end; ++j) {
        Impl* s = controller_stages[j];
        if (!s->pw_snap_has(xi)) fail("l1: stage {} holds no speculative commit of the window", j);
      }
    }
    if (controller_stages.back() != this) fail("l1: the controller is not the terminal stage");
    const bool term_tp = pipeline->has_terminal_tp_ep();
    try {
      if (term_tp) {
        const size_t tb = pipeline->tp_begin();
        pipeline->tp_run([&](size_t j) {
          controller_stages[j]->begin_commit_attached({acc});
        });
        VX_CK(cudaSetDevice(prepared_device));
        for (size_t j = tb; j < controller_stages.size(); ++j)
          controller_stages[j]->end_commit_attached({acc}, false, false);
        for (size_t j = tb; j < controller_stages.size(); ++j)
          controller_stages[j]->pw_pre_root_drop(xi);
      } else {
        begin_commit_attached({acc});  // the last stage: X's commit (Y has not run here)
        end_commit_attached({acc}, false, false);
        pw_pre_root_drop(xi);
      }
    } catch (...) {
      if (term_tp || (mtp && !pw_mtp_snap.live)) {
        try {
          pipeline->begin_close();
        } catch (...) {}
      }
      throw;
    }
    for (size_t k = 0; k + 1 < N; ++k) {  // X's speculative commits were right: drop their rollback snapshots now
      const auto& grp = pipeline->group(k);
      for (size_t j = grp.stage_begin; j < grp.stage_end; ++j) {
        Impl* s = controller_stages[j];
        s->pw_snap_drop(xi);
        s->pw_pre_root_drop(xi);
      }
    }
    if (dflash2_sess) dflash2::invalidate_req(dflash2_sess, req);
    // Publish the shifted queue (head -> yi) and clear xi's MTP snapshot BEFORE taking yi's MTP snapshot
    // or running true steps so any throw leaves pw_q[0] == yi without a stale xi snapshot.
    pw_mtp_snap.live = false;
    x.live = false;
    pw_q.erase(pw_q.begin());
    pw_sync_xyz();
    {  // the drafter: X's rows as true steps, the last with Y's root (n_mtp -> Y's root position)
      SReq& q = rq(req);
      if (q.pend.empty() || q.pend.back().token >= 0) fail("l1: no waiting drafter step after the commit");
      if (mtp) pw_mtp_snap_take(yi, req, y.root_pos);
      q.pend.back().token = acc.next_token;
      const auto rq2 = run_true_steps({req}, false, {});
      if (q.n_mtp != y.root_pos) fail("l1: drafter at {} after the true steps, successor root at {}", q.n_mtp, y.root_pos);
      if (y.n == 1 && y.next_g < 0 && !rq2.empty() && rq2[0].ok) {  // a successor without drafts: its guess from the true step
        int32_t best = -1;
        size_t bi = 0;
        for (size_t i = 0; i < rq2[0].tok.size() && i < rq2[0].p.size(); ++i)
          if (rq2[0].tok[i] >= 0 && (best < 0 || rq2[0].p[i] > rq2[0].p[bi] || (rq2[0].p[i] == rq2[0].p[bi] && rq2[0].tok[i] < best)))
            best = rq2[0].tok[i], bi = i;
        y.next_g = best;
      }
    }

    const int stair = pw_stair_mode();
    const int roll = pw_rolling_mode();
    const int max_step = pw_max_step();
    const size_t L_old = pw_q.size();
    std::vector<size_t> prev_begun(L_old, 0);
    for (size_t r = 0; r < L_old; ++r) {
      const PwWin& w = pw_win[pw_q[r]];
      size_t nb = 0;
      while (nb + 1 < N && w.begun[nb]) ++nb;
      prev_begun[r] = nb;
    }

    if (roll >= 1) {
      if (static_cast<int>(pw_q.size()) < pw_wave_max() &&
          static_cast<int>(pw_q.size()) >= pw_roll_min_q() && pw_wave_max() >= 3) {
        const int last_wi = pw_q.back();
        if (y.n > pw_pol.max_nodes && pw_win[last_wi].n > pw_pol.max_nodes) {
          const int w_new = pw_make_successor_chain(pw_q, true);
          if (w_new >= 0) {
            pw_q.push_back(w_new);
            pw_sync_xyz();
            ++pw_c.succ;
          }
        }
      }
    } else if (L >= 3) {
      const char* ecw = std::getenv("VX_L1_CONT_W");
      const float cw_thr = (ecw && *ecw) ? static_cast<float>(std::atof(ecw)) : 0.f;
      const int last_wi = pw_q.back();
      const bool allow_w = (N <= 3 && pw_q.size() < N) ||
                           (cw_thr > 0.f && pw_q.size() + 1 == N && !pw_earlier_offload() && !pw_pol.prose_now &&
                            y.n > pw_pol.max_nodes && pw_win[last_wi].n > pw_pol.max_nodes &&
                            pw_win[pw_q[pw_q.size() - 2]].next_gp >= cw_thr);
      if (allow_w && pw_wave_max() >= 3) {
        const int w_new = pw_make_successor_chain(pw_q, true);
        if (w_new >= 0) {
          pw_q.push_back(w_new);
          pw_sync_xyz();
          ++pw_c.succ;
        }
      }
    } else {
      const int zi = pw_make_successor_chain(pw_q, pw_wave_max() <= 2 || N >= 4);
      if (zi >= 0) {
        pw_q.push_back(zi);
        pw_sync_xyz();
        ++pw_c.succ;
        if (pw_wave_max() >= 3 && N <= 3) {
          const int wi = pw_make_successor_chain(pw_q, true);
          if (wi >= 0) {
            pw_q.push_back(wi);
            pw_sync_xyz();
            ++pw_c.succ;
          }
        }
      }
    }

    // Launch yi on terminal stage N-1 immediately so GPU N-1 starts verifying yi right away
    pw_begin(yi, N - 1);

    const size_t L_new = pw_q.size();
    for (size_t r = 0; r < L_new; ++r) {
      const int wi = pw_q[r];
      const size_t k_self = (r == 0) ? (N - 1) : pw_target_stage(N, r, stair);
      if (r + 1 < L_new) {
        const int next_wi = pw_q[r + 1];
        const size_t k_ideal = pw_target_stage(N, r + 1, stair);
        const size_t k_prev_max = (r < L_old && prev_begun[r] > 0) ? (prev_begun[r] - 1) : 0;
        const size_t k_step_cap = (r + 1 >= 2 && max_step > 0) ? ((r + 1 < L_old ? prev_begun[r + 1] : 0) + static_cast<size_t>(max_step) - 1) : (N - 2);
        const size_t k_next = (r < L_old && prev_begun[r] > 0) ? std::min({k_ideal, k_prev_max, k_step_cap}) : 0;
        if (r < L_old && prev_begun[r] > 0) {
          for (size_t k = 0; k <= k_next && k + 1 < N; ++k) {
            if (!pw_win[next_wi].begun[k]) {
              if (!pw_win[wi].ended[k]) pw_end(wi, k, nullptr);
              pw_spec_commit(wi, k, pw_win[next_wi].g);
              pw_begin(next_wi, k);
            }
          }
        }
      }
      if (r == 0 || stair == 0) {
        for (size_t k = 0; k < k_self && k + 1 < N; ++k) {
          if (pw_win[wi].begun[k] && !pw_win[wi].ended[k])
            pw_end(wi, k, nullptr);
        }
      } else if (stair >= 1 && r + 1 < L_new) {
        const size_t k_prev_max = (r < L_old) ? prev_begun[r] : 0;
        for (size_t k = 0; k < k_prev_max && k + 1 < N; ++k) {
          if (pw_win[wi].begun[k] && !pw_win[wi].ended[k] && pw_win[wi].begun[k + 1])
            pw_end(wi, k, nullptr);
        }
      }
    }
  }
  // b4: an earlier stage's undo after a doom: restore (when the stage holds the speculative commit), then the true commit;
  // deferred while the doomed successor still runs there (it ends before the stage's next window begins)
  struct PwPend {
    bool live = false, restore = false, undo_counted = false;
    int snap_of = -1;
    int z = -1;  // primary doomed window record whose run on this stage must end first (-1: none)
    std::vector<int> extra_z;  // any earlier unended windows on this stage (when pw_q.size() >= 3 or x unended)
    internal::AcceptedPath acc;
    std::vector<uint8_t> stage_begun;
    std::vector<uint8_t> stage_ended;
  };
  std::vector<PwPend> pw_pend;
  bool pw_has_inflight() const {
    if (!pw_q.empty() || pw_x >= 0 || pw_y >= 0 || pw_z >= 0) return true;
    for (const auto& p : pw_pend)
      if (p.live) return true;
    return false;
  }
  bool pw_pend_uses(int wi) const {
    for (const auto& p : pw_pend) {
      if (!p.live) continue;
      if (p.z == wi) return true;
      for (int ez : p.extra_z)
        if (ez == wi) return true;
    }
    return false;
  }
  bool pw_stage_busy(size_t k) const {
    struct DevRestore {
      int dev;
      ~DevRestore() { if (dev >= 0) (void)cudaSetDevice(dev); }
    } restore{prepared_device};
    const auto& grp = pipeline->group(k);
    for (size_t j = grp.stage_begin; j < grp.stage_end; ++j) {
      gpu::Engine& e = pipeline->stage(j);
      VX_CK(cudaSetDevice(e.device()));
      if (cudaStreamQuery(e.impl().st) == cudaErrorNotReady) return true;
    }
    return false;
  }
  void pw_settle(size_t k, bool sync = true) {
    if (k >= pw_pend.size() || !pw_pend[k].live) return;
    struct DevGuard {
      int dev;
      ~DevGuard() noexcept { if (dev >= 0) (void)cudaSetDevice(dev); }
    } dev_guard{prepared_device};
    const auto t0 = std::chrono::steady_clock::now();
    PwPend& pref = pw_pend[k];
    const auto& grp = pipeline->group(k);
    if (pref.stage_begun.size() < grp.world()) pref.stage_begun.assign(grp.world(), 0);
    if (pref.stage_ended.size() < grp.world()) pref.stage_ended.assign(grp.world(), 0);
    for (int ez : pref.extra_z) {
      if (ez >= 0 && pw_win[ez].begun[k] && !pw_win[ez].ended[k]) pw_end(ez, k, nullptr);
    }
    if (pref.z >= 0 && pw_win[pref.z].begun[k] && !pw_win[pref.z].ended[k]) pw_end(pref.z, k, nullptr);
    bool any_unbegun = false;
    for (size_t r = 0; r < grp.world(); ++r) {
      if (!pref.stage_begun[r]) { any_unbegun = true; break; }
    }
    if (any_unbegun) {
      const bool need_restore = pref.restore;
      pipeline->group_run(k, [&](size_t j) {
        const size_t r = j - grp.stage_begin;
        if (pref.stage_begun[r]) return;
        Impl* s = controller_stages[j];
        if (need_restore && s->pw_snap_has(pref.snap_of)) s->pw_snap_restore(pref.snap_of);
        s->pw_pre_root_clear();
        s->begin_commit_attached({pref.acc});
        pref.stage_begun[r] = 1;
      });
      pref.restore = false;
      if (need_restore && !pref.undo_counted) { ++pw_c.undo_n; pref.undo_counted = true; }
    }
    if (sync) {
      pipeline->group_run(k, [&](size_t j) {
        const size_t r = j - grp.stage_begin;
        if (pref.stage_ended[r]) return;
        Impl* s = controller_stages[j];
        VX_CK(cudaSetDevice(s->prepared_device));
        VX_CK(cudaStreamSynchronize(s->st));
      });
    }
    for (size_t j = grp.stage_begin; j < grp.stage_end; ++j) {
      const size_t r = j - grp.stage_begin;
      if (pref.stage_ended[r]) continue;
      controller_stages[j]->end_commit_attached({pref.acc}, false, false);
      pref.stage_ended[r] = 1;
    }
    const int pz = pref.z;
    const std::vector<int> pez = std::move(pref.extra_z);
    pw_pend[k] = PwPend{};
    if (pz >= 0 && !pw_in_q(pz) && !pw_pend_uses(pz)) pw_win[pz].live = false;
    for (int ez : pez)
      if (ez >= 0 && !pw_in_q(ez) && !pw_pend_uses(ez)) pw_win[ez].live = false;
    VX_CK(cudaSetDevice(prepared_device));
    pw_c.settle_us += pw_us(t0);
    ++pw_c.settle_n;
  }
  void pw_settle_all() {
    for (size_t k = 0; k < pw_pend.size(); ++k) pw_settle(k);
  }
  void pw_abort_inflight() {
    if (!pipeline) return;
    struct DevGuard {
      int dev;
      ~DevGuard() noexcept { if (dev >= 0) (void)cudaSetDevice(dev); }
    } dev_guard{prepared_device};
    const size_t N = pw_n_stages();
    std::exception_ptr first_err;
    bool had_pw = !pw_q.empty();
    for (const auto& p : pw_pend)
      if (p.live) had_pw = true;
    for (size_t k = 0; k < pw_pend.size(); ++k) {
      if (!pw_pend[k].live) continue;
      const int pz = pw_pend[k].z;
      const std::vector<int> pez = pw_pend[k].extra_z;
      try {
        pw_settle(k);
      } catch (...) {
        if (!first_err) first_err = std::current_exception();
        for (int ez : pez) {
          if (ez >= 0 && pw_win[ez].begun[k] && !pw_win[ez].ended[k]) {
            try {
              pw_end(ez, k, nullptr);
            } catch (...) {
              pw_win[ez].ended[k] = 1;
            }
          }
        }
        if (pz >= 0 && pw_win[pz].begun[k] && !pw_win[pz].ended[k]) {
          try {
            pw_end(pz, k, nullptr);
          } catch (...) {
            pw_win[pz].ended[k] = 1;
          }
        }
        pw_pend[k] = PwPend{};
        if (pz >= 0 && !pw_in_q(pz) && !pw_pend_uses(pz)) pw_win[pz].live = false;
        for (int ez : pez)
          if (ez >= 0 && !pw_in_q(ez) && !pw_pend_uses(ez)) pw_win[ez].live = false;
      }
    }
    if (!pw_q.empty()) {
      const int root_wi = pw_x;
      for (int wi : pw_q) {
        if (wi < 0) continue;
        PwWin& w = pw_win[wi];
        for (size_t k = 0; k < N; ++k) {
          if (w.begun[k] && !w.ended[k]) {
            try {
              pw_end(wi, k, nullptr);
            } catch (...) {
              if (!first_err) first_err = std::current_exception();
              w.ended[k] = true;
            }
          }
        }
      }
      uint32_t max_ep = 0;
      const size_t n_phys = pipeline->n_stages();
      for (size_t j = 0; j < n_phys; ++j)
        max_ep = std::max(max_ep, pipeline->stage(j).impl().epoch);
      for (size_t j = 0; j < n_phys; ++j)
        pipeline->stage(j).advance_epoch_to(max_ep);
      const size_t term_begin = pipeline->group(N - 1).stage_begin;
      for (size_t k = 0; k < controller_stages.size(); ++k) {
        Impl* s = controller_stages[k];
        if (!s) continue;
        try {
          if (root_wi >= 0 && s->pw_pre_root_has(root_wi)) {
            s->pw_pre_root_restore(root_wi);
          } else if (k < term_begin && root_wi >= 0 && s->pw_snap_has(root_wi)) {
            s->pw_snap_restore(root_wi);
          }
          s->pw_snap_clear();
          s->pw_pre_root_clear();
        } catch (...) {
          if (!first_err) first_err = std::current_exception();
          s->pw_snap_clear();
          s->pw_pre_root_clear();
        }
      }
      if (mtp && pw_mtp_snap.live) {
        try {
          if (root_wi >= 0 && pw_mtp_snap.of == root_wi) pw_mtp_snap_restore();
          else pw_mtp_snap.live = false;
          drop_pass0();
        } catch (...) {
          if (!first_err) first_err = std::current_exception();
          pw_mtp_snap.live = false;
        }
      }
      for (int wi : pw_q)
        if (wi >= 0) pw_win[wi].live = false;
      pw_q.clear();
      pw_sync_xyz();
    } else {
      pw_mtp_snap.live = false;
      for (size_t k = 0; k < controller_stages.size(); ++k) {
        if (controller_stages[k]) {
          controller_stages[k]->pw_snap_clear();
          controller_stages[k]->pw_pre_root_clear();
        }
      }
    }
    if (had_pw) {
      for (size_t k = 0; k < controller_stages.size(); ++k) {
        Impl* s = controller_stages[k];
        if (!s) continue;
        s->attached_window_live = false;
        s->attached_window_done = false;
        s->attached_rows.clear();
        s->attached_tree = {};
      }
    }
    pw_armed = false;
    pw_suppress_window = false;
    try {
      VX_CK(cudaSetDevice(prepared_device));
    } catch (...) {
      if (!first_err) first_err = std::current_exception();
    }
    if (first_err) {
      if (pipeline) {
        try {
          pipeline->begin_close();
        } catch (...) {}
      }
      std::rethrow_exception(first_err);
    }
  }
  void pw_commit_doom(const internal::AcceptedPath& acc, bool more, bool allow_defer = true) {
    struct DevGuard {
      int dev;
      ~DevGuard() noexcept { if (dev >= 0) (void)cudaSetDevice(dev); }
    } dev_guard{prepared_device};
    static const bool defer_undo = [] {
      const char* e = std::getenv("VX_L1_DEFER_UNDO");
      return !e || !*e || *e != '0';
    }();
    const size_t N = pw_n_stages();
    const size_t n_phys = pipeline->n_stages();
    PwWin& x = pw_win[pw_x];
    if (pw_q.size() >= 2) ++pw_c.doom;
    const auto t0 = std::chrono::steady_clock::now();
    if (pw_pend.size() < N) pw_pend.resize(N);
    // Validate pw_pend[0..N-2] and pre-build all next_pend entries BEFORE mutating terminal state
    // so Pass 1 executes purely noexcept moves after terminal GPU commit kernels are launched.
    for (size_t k = 0; k + 1 < N; ++k) {
      if (pw_pend[k].live) fail("l1: stage {} still holds an undo", k);
    }
    std::vector<PwPend> next_pend(N > 0 ? N - 1 : size_t{0});
    for (size_t k = 0; k + 1 < N; ++k) {
      const auto& grp = pipeline->group(k);
      Impl* s0 = controller_stages[grp.stage_begin];
      PwPend p{};
      p.acc = acc;
      std::vector<int> unended_doomed;
      for (size_t r = 1; r < pw_q.size(); ++r) {
        const int wi = pw_q[r];
        if (wi >= 0 && pw_win[wi].begun[k] && !pw_win[wi].ended[k]) unended_doomed.push_back(wi);
      }
      if (s0->pw_snap_has(pw_x)) {
        p.restore = true;
        p.snap_of = pw_x;
        if (!unended_doomed.empty()) {
          p.z = unended_doomed.back();
          unended_doomed.pop_back();
          p.extra_z = std::move(unended_doomed);
        }
      } else {
        if (x.begun[k] && !x.ended[k]) p.extra_z.push_back(pw_x);
        for (int wi : unended_doomed) p.extra_z.push_back(wi);
      }
      p.live = true;
      next_pend[k] = std::move(p);
    }
    // Launch terminal-stage GPU commit kernels first (preserving pw_pre_root / pw_mtp_snap if validation throws).
    const bool term_tp = pipeline->has_terminal_tp_ep();
    const size_t tb = term_tp ? pipeline->tp_begin() : size_t{0};
    try {
      if (term_tp) {
        pipeline->tp_run([&](size_t j) {
          controller_stages[j]->begin_commit_attached({acc});
        });
      } else {
        begin_commit_attached({acc});
      }
    } catch (...) {
      // Fence pipeline if partial terminal TP/EP launch or unsnapped MTP mutation could leave split state.
      if (term_tp || (mtp && !pw_mtp_snap.live)) {
        try {
          pipeline->begin_close();
        } catch (...) {}
      }
      throw;
    }
    // Terminal commit kernels are now in flight: clear terminal rollback state and immediately run Pass 1
    // (pure noexcept host state: move next_pend[0..N-2], align epochs, clear pw_q) BEFORE any terminal
    // cudaStreamSynchronize or end_commit_attached/issue_pass0 can throw.
    pw_mtp_snap.live = false;
    if (term_tp) {
      for (size_t j = tb; j < n_phys; ++j) controller_stages[j]->pw_pre_root_clear();
    } else {
      pw_pre_root_clear();
    }
    for (size_t k = 0; k + 1 < N; ++k) {
      pw_pend[k] = std::move(next_pend[k]);
    }
    for (size_t r = 1; r < pw_q.size(); ++r) {
      const int wi = pw_q[r];
      if (wi < 0) continue;
      for (size_t k = 0; k < N; ++k) {
        if (!pw_win[wi].begun[k]) {
          const auto& grp = pipeline->group(k);
          for (size_t j = grp.stage_begin; j < grp.stage_end; ++j) ++pipeline->stage(j).impl().epoch;
        }
      }
    }
    {
      const std::vector<int> old_q = std::move(pw_q);
      pw_q.clear();
      pw_sync_xyz();
      for (int wi : old_q) {
        if (wi >= 0 && !pw_pend_uses(wi)) pw_win[wi].live = false;
      }
    }
    // Complete terminal-stage sync + host publication + MTP pass 0 now that Pass 1 has secured earlier-stage commits.
    // Any failure here leaves terminal host state behind pw_pend[0..N-2], so fence the pipeline immediately.
    try {
      if (term_tp) {
        if (!more || !allow_defer) {
          pipeline->tp_run([&](size_t j) {
            VX_CK(cudaSetDevice(controller_stages[j]->prepared_device));
            VX_CK(cudaStreamSynchronize(controller_stages[j]->st));
          });
        }
        VX_CK(cudaSetDevice(prepared_device));
        for (size_t j = tb; j < n_phys; ++j)
          controller_stages[j]->end_commit_attached({acc}, (j + 1 == n_phys), false);
      } else {
        end_commit_attached({acc}, true, !more || !allow_defer);
      }
    } catch (...) {
      try {
        pipeline->begin_close();
      } catch (...) {}
      throw;
    }
    std::vector<uint8_t> later(N, 0);
    for (size_t k = 0; k + 1 < N; ++k) {
      PwPend& p = pw_pend[k];
      for (int ez : p.extra_z) {
        if (ez >= 0 && pw_win[ez].begun[k] && !pw_win[ez].ended[k]) pw_end(ez, k, nullptr);
      }
      const bool z_busy = (allow_defer && defer_undo && p.z >= 0 && more && pw_win[p.z].begun[k] && !pw_win[p.z].ended[k])
                              ? pw_stage_busy(k)
                              : false;
      if (z_busy) {
        later[k] = 1;
        ++pw_c.deferred;
      }
    }
    // Settle non-deferred earlier macro-stages in parallel with the terminal stage's commit
    {
      const auto ts0 = std::chrono::steady_clock::now();
      size_t n_settled = 0;
      for (size_t k = 0; k + 1 < N; ++k) {
        if (later[k] || !pw_pend[k].live) continue;
        PwPend& p = pw_pend[k];
        const auto& grp = pipeline->group(k);
        if (p.stage_begun.size() < grp.world()) p.stage_begun.assign(grp.world(), 0);
        if (p.stage_ended.size() < grp.world()) p.stage_ended.assign(grp.world(), 0);
        if (p.z >= 0 && pw_win[p.z].begun[k] && !pw_win[p.z].ended[k]) pw_end(p.z, k, nullptr);
        bool any_unbegun = false;
        for (size_t r = 0; r < grp.world(); ++r) {
          if (!p.stage_begun[r]) { any_unbegun = true; break; }
        }
        if (any_unbegun) {
          const bool need_restore = p.restore;
          pipeline->group_run(k, [&](size_t j) {
            const size_t r = j - grp.stage_begin;
            if (p.stage_begun[r]) return;
            Impl* s = controller_stages[j];
            if (need_restore && s->pw_snap_has(p.snap_of)) s->pw_snap_restore(p.snap_of);
            s->pw_pre_root_clear();
            s->begin_commit_attached({p.acc});
            p.stage_begun[r] = 1;
          });
          p.restore = false;
          if (need_restore && !p.undo_counted) { ++pw_c.undo_n; p.undo_counted = true; }
        }
        ++n_settled;
      }
      for (size_t k = 0; k + 1 < N; ++k) {
        if (later[k] || !pw_pend[k].live) continue;
        PwPend& p = pw_pend[k];
        const auto& grp = pipeline->group(k);
        if (!more) {
          pipeline->group_run(k, [&](size_t j) {
            const size_t r = j - grp.stage_begin;
            if (p.stage_ended[r]) return;
            Impl* s = controller_stages[j];
            VX_CK(cudaSetDevice(s->prepared_device));
            VX_CK(cudaStreamSynchronize(s->st));
          });
        }
        for (size_t j = grp.stage_begin; j < grp.stage_end; ++j) {
          const size_t r = j - grp.stage_begin;
          if (p.stage_ended[r]) continue;
          controller_stages[j]->end_commit_attached({p.acc}, false, false);
          p.stage_ended[r] = 1;
        }
        const int pz = p.z;
        const std::vector<int> pez = std::move(p.extra_z);
        pw_pend[k] = PwPend{};
        if (pz >= 0 && !pw_in_q(pz) && !pw_pend_uses(pz)) pw_win[pz].live = false;
        for (int ez : pez)
          if (ez >= 0 && !pw_in_q(ez) && !pw_pend_uses(ez)) pw_win[ez].live = false;
      }
      if (n_settled) {
        pw_c.settle_us += pw_us(ts0);
        pw_c.settle_n += n_settled;
      }
    }
    // S3 as the serial commit does, on the stages whose next window starts clean (a deferred one: its next before_launch)
    if (vx_s7_opt_on()) {
      for (size_t k = 0; k < N; ++k) {
        if (later[k]) continue;
        const auto& grp = pipeline->group(k);
        for (size_t j = grp.stage_begin; j < grp.stage_end && j < controller_stages.size(); ++j) {
          Impl* stage = controller_stages[j];
          if (!stage || !stage->E || !stage->s3) continue;
          if (more && stage->s3->pre_launch()) stage->s3->pre_begin(stage->E->epoch + 1);
          else stage->s3->flush_deferred();
        }
      }
    }
    pw_c.undo_us += pw_us(t0);
    VX_CK(cudaSetDevice(prepared_device));
  }
  // commit()'s pipeline branch for the overlapped window (false: not ours)
  bool pw_commit(const std::vector<VerifyItem>& items, const std::vector<std::vector<int32_t>>& paths, const std::vector<int32_t>& finals,
                 bool more) {
    if (pw_x < 0) {
      if (pw_y >= 0 || pw_z >= 0) fail("l1: a successor without its window");
      return false;
    }
    PwWin& x = pw_win[pw_x];
    if (items.size() != 1 || items[0].req != x.req || last_row_of.size() != 1 || paths.size() != 1 || finals.size() != 1)
      fail("l1: the commit is not the overlapped window's");
    internal::AcceptedPath acc;
    acc.base_req = rq(x.req).base_req;
    acc.next_token = finals[0];
    acc.rows.push_back(last_row_of[0][0]);
    for (int node : paths[0]) {
      const int row = last_row_of[0].at(static_cast<size_t>(node));
      if (row < 0) fail("spec: accepted node was absent from the window");
      acc.rows.push_back(row);
    }
    const int dl = x.n - 1;
    const bool full = static_cast<int>(paths[0].size()) == dl;
    const PwWin* y = pw_y >= 0 ? &pw_win[pw_y] : nullptr;
    const bool suppress_now = pw_suppress_window || items[0].suppress_overlap;
    pw_suppress_window = false;
    const bool bonus_matches_y = !suppress_now && y != nullptr && more && full && finals[0] == y->g;
    bool valid = detail::should_activate_pw(!suppress_now && y != nullptr && pw_mode() != 2, bonus_matches_y);
    if (y) {
      if (!more) ++pw_c.ended;
      else if (suppress_now) ++pw_c.forced;
      else if (!full) ++pw_c.not_full;
      else if (finals[0] != y->g) ++pw_c.g_miss;
      else if (pw_mode() == 2) ++pw_c.forced;
    }
    if (valid) pw_commit_valid(acc);
    else pw_commit_doom(acc, more, !suppress_now);
    if (!more) {
      pw_report2();
      pw_state_hash(items[0].req);
    }
    return true;
  }
  void pw_report2() {
    pw_ct.add(pw_c);
    pw_all.add(pw_req);
    for (int t = 0; t < 2; ++t) {
      const PwCount& c = t ? pw_ct : pw_c;
      const PwStats& s = t ? pw_all : pw_req;
      const auto r = [](uint64_t a, uint64_t b) { return b ? static_cast<double>(a) / static_cast<double>(b) : 0.0; };
      std::printf("l1 pw%s: windows %llu fresh %llu successors %llu valid %llu (%.3f) doom %llu (not full %llu, g miss %llu, end %llu, "
                  "forced %llu) | drafter passes %llu (extra %llu) %.3f ms/window | issue %.1f us/fresh, spec commit %.1f us x %llu, "
                  "undo %.1f us/doom x %llu\n",
                  t ? " total" : "", static_cast<unsigned long long>(c.windows), static_cast<unsigned long long>(c.fresh),
                  static_cast<unsigned long long>(c.succ), static_cast<unsigned long long>(c.valid), r(c.valid, c.windows),
                  static_cast<unsigned long long>(c.doom), static_cast<unsigned long long>(c.not_full), static_cast<unsigned long long>(c.g_miss),
                  static_cast<unsigned long long>(c.ended), static_cast<unsigned long long>(c.forced), static_cast<unsigned long long>(s.passes),
                  static_cast<unsigned long long>(s.extra), c.windows ? s.ms / static_cast<double>(c.windows) : 0.0,
                  c.fresh ? c.issue_us / static_cast<double>(c.fresh) : 0.0, c.spec_n ? c.spec_us / static_cast<double>(c.spec_n) : 0.0,
                  static_cast<unsigned long long>(c.spec_n), (c.doom + c.ended) ? c.undo_us / static_cast<double>(c.doom + c.ended) : 0.0,
                  static_cast<unsigned long long>(c.undo_n));
    }
    std::printf("l1 pw stages: deferred undos %llu (total %llu), settles %llu at %.1f us each\n", static_cast<unsigned long long>(pw_c.deferred),
                static_cast<unsigned long long>(pw_ct.deferred), static_cast<unsigned long long>(pw_ct.settle_n),
                pw_ct.settle_n ? pw_ct.settle_us / static_cast<double>(pw_ct.settle_n) : 0.0);
    std::fflush(stdout);
    pw_c = {};
    pw_req = {};
  }
  // VX_L1_PW_CK=1: FNV-1a of each stage's committed request state (also on the serial path; at request end)
  uint64_t pw_hash_local(int req) {
    const exec::RequestSlot rs = pw_rslot(req);
    const kern::Pools& P = E->P;
    const int pos = E->reqs.at(static_cast<size_t>(req)).pos;
    uint64_t h = 1469598103934665603ull;
    std::vector<uint8_t> buf;
    const auto dev = [&](const void* d, size_t bytes) {
      buf.resize(bytes);
      if (bytes) VX_CK(cudaMemcpy(buf.data(), d, bytes, cudaMemcpyDefault));
      for (uint8_t b : buf) h = (h ^ b) * 1099511628211ull;
    };
    const size_t gs = static_cast<size_t>(D.v_heads) * D.kd * D.vd;
    dev(P.gdn_state + static_cast<size_t>(rs.state) * P.n_gdn * gs, static_cast<size_t>(P.n_gdn) * gs * sizeof(float));
    dev(P.gdn_conv + static_cast<size_t>(rs.state) * P.n_gdn * 3 * D.conv_dim, static_cast<size_t>(P.n_gdn) * 3 * D.conv_dim * sizeof(float));
    dev(P.ple_hist + static_cast<size_t>(rs.ple_slot) * 9 * D.HCH, 9 * static_cast<size_t>(D.HCH) * sizeof(float));
    dev(P.raw_keys + static_cast<size_t>(rs.state) * P.n_qsa * 4 * D.ix_dim, static_cast<size_t>(P.n_qsa) * 4 * D.ix_dim * sizeof(float));
    std::vector<int32_t> bt(static_cast<size_t>(P.n_qsa) * D.max_pages);
    if (!bt.empty()) VX_CK(cudaMemcpy(bt.data(), P.block_table + rs.kv_table, bt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    const size_t row = static_cast<size_t>(D.kv_heads) * D.hd;
    const int per_page = D.page / D.ix_ratio;
    for (int ql = 0; ql < P.n_qsa; ++ql)
      for (int t0 = 0; t0 < pos; t0 += D.page) {
        const int pg = t0 / D.page;
        const int64_t pid = static_cast<int64_t>(exec::kv_slot(static_cast<uint32_t>(bt[static_cast<size_t>(ql * D.max_pages + pg)])));
        const int nt = std::min(D.page, pos - t0);
        const bool rm = P.is_ram_page(static_cast<int>(pid));
        const int64_t t_np = rm ? P.n_ram_pages : P.vram_pages_stride();
        const int64_t t_pid = rm ? (pid - P.vram_pages_stride()) : pid;
        const uint64_t e0 = static_cast<uint64_t>(((static_cast<int64_t>(ql) * t_np + t_pid) * D.page)) * static_cast<uint64_t>(row);
        const uint64_t n_el = static_cast<uint64_t>(nt) * static_cast<uint64_t>(row);
        dev(P.k_tier_as<const uint8_t>(rm) + kv_k_span_bytes(P.kv_mode, e0), static_cast<size_t>(kv_k_span_bytes(P.kv_mode, n_el)));
        dev(P.v_tier_as<const uint8_t>(rm) + kv_v_span_bytes(P.kv_mode, e0), static_cast<size_t>(kv_v_span_bytes(P.kv_mode, n_el)));
        if (const size_t ksb = static_cast<size_t>(kv_k_scale_span_bytes(P.kv_mode, n_el)); ksb > 0) {
          dev(reinterpret_cast<const uint8_t*>(P.k_scale_tier(rm)) + static_cast<size_t>(kv_k_scale_span_bytes(P.kv_mode, e0)), ksb);
        }
        if (const size_t vsb = static_cast<size_t>(kv_v_scale_span_bytes(P.kv_mode, n_el)); vsb > 0) {
          dev(reinterpret_cast<const uint8_t*>(P.v_scale_tier(rm)) + static_cast<size_t>(kv_v_scale_span_bytes(P.kv_mode, e0)), vsb);
        }
        if (const uint32_t* qp = P.k_qjl_tier(rm)) {
          dev(reinterpret_cast<const uint8_t*>(qp) + static_cast<size_t>(kv_qjl_span_bytes(P.kv_mode, e0)),
              static_cast<size_t>(kv_qjl_span_bytes(P.kv_mode, n_el)));
        }
        const int nb = std::min(per_page, pos / D.ix_ratio - pg * per_page);  // complete blocks of this page
        if (nb > 0)
          dev(P.pooled + ((static_cast<int64_t>(ql) * P.n_pages_total + pid) * per_page) * D.ix_dim, static_cast<size_t>(nb) * D.ix_dim * sizeof(float));
      }
    return h;
  }
  void pw_state_hash(int req) {
    static const bool on = [] { const char* e = std::getenv("VX_L1_PW_CK"); return e && *e == '1'; }();
    if (!on || !pipeline) return;
    struct DevGuard {
      int dev;
      ~DevGuard() noexcept { if (dev >= 0) (void)cudaSetDevice(dev); }
    } dev_guard{prepared_device};
    pw_settle_all();
    for (size_t k = 0; k < controller_stages.size(); ++k) {
      Impl* s = controller_stages[k];
      VX_CK(cudaSetDevice(s->prepared_device));
      VX_CK(cudaStreamSynchronize(s->st));
      const uint64_t h = s->pw_hash_local(req);
      std::printf("l1 state: stage %zu req %d pos %d fnv %016llx\n", k, req, s->E->reqs.at(static_cast<size_t>(req)).pos,
                  static_cast<unsigned long long>(h));
    }
    std::fflush(stdout);
    VX_CK(cudaSetDevice(prepared_device));
  }

  // a main window: with S3 the stage's host cog runs around it (market moves, the window's tables, the CPU lane)
  void launch_main(int R, int n_rows, double* ms) {
    stats_valid = false;  // the plan counters move (verify re-reads them unless it ran this window itself)
    if (pipeline) {
      if (pw_overlap()) {  // L1
        if (ms && pw_launch(R, n_rows, ms)) return;
        pw_require_idle();
      }
      const auto start = std::chrono::steady_clock::now();
      gpu::StepOut result;
      pipeline->run_window(controller_window, result, false);
      tp_commit_inflight = false;
      VX_CK(cudaSetDevice(prepared_device));
      main_last_R = R;
      main_logits_deferred = (E && E->tp_dense_active && vx_s7_opt_on() &&
          E->cfg.sel.mode != kern::Mode::Exact && !E->cfg.sel.require_batch_invariance &&
          R <= 128 && gpu::s7track::tp_main_argmax_supported(*E));
      if (result.next.size() != static_cast<size_t>(n_rows)) fail("spec: incomplete pipeline output");
      std::copy(result.next.begin(), result.next.end(), h_out);
      std::fill(h_pruned, h_pruned + R, 0);
      if (ms) *ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
      gmark(G_MAIN);
      sts_collect();
      l2_collect(R);
      return;
    }
    if (!s3) {
      launch(g_main, R, ms);
      stats_in_host = async_stats_d2h_on() && !attached_steps && E && E->L.size() <= stats_layer_cap;
      gmark(G_MAIN);
      sts_collect();
      l2_collect(R);
      return;
    }
    finish_after();  // finish any deferred after_sync of the previous window before starting this one
    struct S3MainGuard {
      offload::MoeStage* stage = nullptr;
      cudaStream_t stream = nullptr;
      bool active = false;
      bool gpu_launched = false;
      ~S3MainGuard() {
        if (active && stage) stage->abort_window(stream, !gpu_launched);
      }
    } s3_guard{s3, E ? E->st : st, pre_epoch != 0, false};
    const auto* hdr = reinterpret_cast<const exec::WindowHeader*>(h_in + lay.hdr);
    const auto* rows = reinterpret_cast<const exec::Row*>(h_in + lay.rows);
    if (s3_tier) {  // direct main path publishes the ordinary begin_window metadata too
      if (pre_epoch) {
        pre_epoch = 0;
        fail("spec: an S5 tier window cannot use pre_launch");
      }
      if (hdr->epoch != E->epoch || hdr->n_rows != n_rows || n_rows < 1 || n_rows > R)
        fail("spec: tier metadata does not match the actual main window");
    }
    std::map<int, double> activity;
    for (int r = 0; r < n_rows; ++r) {
      const int req = rows[r].req;
      if (req < 0 || req >= static_cast<int>(reqs.size()) || !reqs[static_cast<size_t>(req)].used) {
        if (s3_tier) fail("spec: tier metadata names a closed request {}", req);
        continue;
      }
      activity[req] += 1.0;
    }
    if (s3_tier) {
      offload::set_tier_window_for_engine(E->engine_id, {activity.begin(), activity.end()});
    }
    if (pre_epoch) {  // S3 pre_launch: this window's before_launch ran on the stage's helper since the commit
      const uint32_t pe = pre_epoch;
      pre_epoch = 0;
      if (pe != E->epoch) fail("spec: S3 pre-launched window {} but the main window is {}", pe, E->epoch);
      s3->pre_join(E->epoch);
      if (!s3_tier) {
        s3->set_conv_rows({activity.begin(), activity.end()});
        s3->set_window_mode(static_cast<int>(activity.size()), 1);
      }
    } else {
      if (!s3_tier) {
        s3->set_conv_rows({activity.begin(), activity.end()});
        s3->set_window_mode(static_cast<int>(activity.size()), 1);
      }
      s3_guard.active = true;
      s3->before_launch(E->epoch, n_rows);
    }
    const bool late_ple = s7_late_ple_on();
    if (!late_ple) ple_finish();  // --ple-ahead >= 1: the window's PLE rows, read while S3's before_launch ran (gap ts: s3 before)
    gmark(G_S3_BEFORE);
    const auto t0 = std::chrono::steady_clock::now();
    launch(g_main, R, ms, &s3_guard.gpu_launched);
    stats_in_host = async_stats_d2h_on() && !attached_steps && E && E->L.size() <= stats_layer_cap;
    gmark(G_MAIN);
    sts_collect();
    l2_collect(R);
    const double window_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    const bool can_defer_after = after_late_now && !(s3_tier && s3->tier_gate_err_count() > 0);
    after_late_now = false;
    s3_guard.active = false;
    if (can_defer_after) pend_after = {true, E->epoch, window_us};  // commit() calls after_sync after pass 0 is issued
    else s3->after_sync(E->epoch, window_us);
    gmark(G_S3_AFTER);
  }
  int mtp_last_scatter_R = 0;
  bool mtp_scattered = true;
  bool mtp_tp_top1_deferred = false;
  bool main_logits_deferred = false;
  int main_last_R = 0;
  void ensure_mtp_logits(bool sync_host = false) {
    if (mtp_tp_top1_deferred && m_tp_active && pipeline && controller_stages.size() > 1 && mtp_last_scatter_R > 0) {
      const int R = mtp_last_scatter_R;
      pipeline->tp_run([&](size_t k) {
        Impl* stg = controller_stages[k];
        VX_CK(cudaSetDevice(stg->prepared_device));
        gpu::s7track::tp_push_gather_logits(*stg->E, stg->d_hdr, stg->E->tp_sync_mtp_logits() + 11, R,
                                            stg->m_vocab_logits_local, stg->m_head_off, stg->m_head.nrows,
                                            stg->m_head_full_rows, stg->non_terminal_stage ? nullptr : stg->m_vocab_logits,
                                            2, stg->st);
        VX_CK(cudaStreamSynchronize(stg->st));
      });
      VX_CK(cudaSetDevice(prepared_device));
      mtp_tp_top1_deferred = false;
      mtp_scattered = false;
    }
    if (mtp_scattered || !m_vocab_logits || !m_vocab_ids || mtp_last_scatter_R <= 0) return;
    const int R = mtp_last_scatter_R;
    sd::draft_vocab_clear_kernel<<<dim3(64, R), 256, 0, st>>>(d_hdr, logits, D.vocab);
    ck();
    sd::draft_vocab_scatter_kernel<<<dim3(64, R), 256, 0, st>>>(d_hdr, m_vocab_logits, m_vocab_ids, m_vocab_rows(), D.vocab, logits);
    ck();
    if (sync_host) VX_CK(cudaStreamSynchronize(st));
    mtp_scattered = true;
  }
  void ensure_main_logits() {
    if (!main_logits_deferred || !pipeline || controller_stages.size() <= 1 || main_last_R <= 0) return;
    const int R = main_last_R;
    pipeline->tp_run([&](size_t k) {
      Impl* stg = controller_stages[k];
      VX_CK(cudaSetDevice(stg->prepared_device));
      gpu::s7track::tp_push_gather_logits(*stg->E, stg->E->d_hdr, stg->E->tp_sync_logits() + 10, R,
                                          stg->logits_local, stg->E->tp_head_off, stg->E->head.nrows,
                                          D.vocab, stg->non_terminal_stage ? nullptr : logits, 1, stg->st);
      VX_CK(cudaStreamSynchronize(stg->st));
    });
    VX_CK(cudaSetDevice(prepared_device));
    main_logits_deferred = false;
  }
  void run_tp_relax_tests(const l3::Tests& a) {
    if (!pipeline || controller_stages.size() <= 1 || !l3_tp_hcnt || !h_maxv) {
      ensure_main_logits();
      l3::relax_tests_kernel<<<a.n, l3::kBlock, 0, st>>>(logits, a, l3_dout);
      VX_CK(cudaGetLastError());
      VX_CK(cudaStreamSynchronize(st));
      return;
    }
    const size_t tb = pipeline->tp_begin();
    const size_t n_stg = controller_stages.size();
    const size_t tw = n_stg > tb ? (n_stg - tb) : 0;
    l3::TpCountBatch batch{};
    batch.n = 0;
    int pass_j[l3::kMaxTests];
    float pass_zt[l3::kMaxTests], pass_zm[l3::kMaxTests];
    struct DevRestore {
      int dev;
      ~DevRestore() { if (dev >= 0) (void)cudaSetDevice(dev); }
    } dev_restore{prepared_device};
    for (int j = 0; j < a.n; ++j) {
      const l3::Test& t = a.t[j];
      const float zm = h_maxv[t.row];
      float zt = -INFINITY;
      for (size_t k = tb; k < n_stg; ++k) {
        Impl* stg = controller_stages[k];
        const int off = stg->E->tp_head_off, nr = stg->E->head.nrows;
        if (t.tok >= off && t.tok < off + nr) {
          VX_CK(cudaSetDevice(stg->prepared_device));
          VX_CK(cudaMemcpy(&zt, stg->logits_local + static_cast<int64_t>(t.row) * nr + (t.tok - off),
                           sizeof(float), cudaMemcpyDeviceToHost));
          break;
        }
      }
      if (!std::isfinite(zm) || !std::isfinite(zt) || static_cast<double>(zt) - static_cast<double>(zm) < t.lnr_lo) {
        l3_hout[j] = l3::Out{zt, zm, -1, 0.f};
      } else {
        const int pi = batch.n++;
        batch.t[pi] = l3::TpCountItem{t.row, t.tok, zt};
        pass_j[pi] = j;
        pass_zt[pi] = zt;
        pass_zm[pi] = zm;
      }
    }
    VX_CK(cudaSetDevice(prepared_device));
    if (batch.n > 0) {
      pipeline->tp_run([&](size_t k) {
        Impl* stg = controller_stages[k];
        VX_CK(cudaSetDevice(stg->prepared_device));
        l3::relax_tp_count_kernel<<<batch.n, l3::kBlock, 0, stg->st>>>(
            stg->logits_local, stg->E->tp_head_off, stg->E->head.nrows, batch,
            l3_tp_dcnt + (k - tb) * l3::kMaxTests);
        VX_CK(cudaGetLastError());
        VX_CK(cudaStreamSynchronize(stg->st));
      });
      VX_CK(cudaSetDevice(prepared_device));
      for (int pi = 0; pi < batch.n; ++pi) {
        uint32_t total = 0;
        for (size_t r = 0; r < tw; ++r) total += l3_tp_hcnt[r * l3::kMaxTests + pi];
        l3_hout[pass_j[pi]] = l3::Out{pass_zt[pi], pass_zm[pi], static_cast<int32_t>(total), 0.f};
      }
    }
  }
  void note_mtp_head(int R) {
    mtp_last_scatter_R = R;
    mtp_scattered = !(m_vocab_logits && m_tf.idx && mtp_lazy_scatter_on());
    ++wstats.mtp_head_passes;
    wstats.mtp_head_rows += static_cast<uint64_t>(reinterpret_cast<const exec::WindowHeader*>(h_in + lay.hdr)->n_rows);
    wstats.mtp_head_bucket_rows += static_cast<uint64_t>(R);
  }
  void fill_mtp_all(const std::vector<WRow>& rows, const std::vector<WReq>& wr, int R, int n4,
                    MtpStepKind mtp_kind = MtpStepKind::Full) {
    fill(rows, wr, R, n4, false, {}, {}, {}, 0.f, false, mtp_kind);
    if (!m_tp_active || !pipeline || controller_stages.size() <= 1) return;
    const uint32_t target_epoch = epoch;
    const size_t tb = pipeline->tp_begin();
    for (size_t k = tb; k < controller_stages.size(); ++k) {
      auto* stg = controller_stages[k];
      if (!stg || stg == this || !stg->m_tp_active) continue;
      std::vector<WRow> srows = rows;
      for (auto& w : srows) {
        if (!w.src) continue;
        if (d_pend && w.src >= d_pend && w.src < d_pend + d_pend_elems) {
          w.src = stg->d_pend + (w.src - d_pend);
        } else if (m_multi && w.src >= m_multi && w.src < m_multi + m_multi_elems) {
          w.src = stg->m_multi + (w.src - m_multi);
        } else {
          fail("spec: TP-MTP cannot map src pointer across stages");
        }
      }
      stg->epoch = target_epoch - 1;
      stg->fill(srows, wr, R, n4, false, {}, {}, {}, 0.f, false, mtp_kind);
    }
  }

  static std::pair<cudaGraphExec_t, int> resolve_graph(const std::map<int, cudaGraphExec_t>& gs, int graph_key, int base_R) {
    if (const auto it = gs.find(graph_key); it != gs.end()) return {it->second, graph_key};
    return {gs.at(base_R), base_R};
  }

  std::pair<cudaGraphExec_t, int> resolve_or_capture_graph(std::map<int, cudaGraphExec_t>& gs, int R,
                                                           bool want_short, bool want_long, bool need_lg) {
    const bool has_short = want_short && gs.find(R + kShortKey) != gs.end();
    const bool has_long = !has_short && want_long && gs.find(R + kLongKey) != gs.end();
    const int var_off = has_short ? kShortKey : (has_long ? kLongKey : 0);
    if (!need_lg) {
      const int key = R + var_off;
      return {gs.at(key), key};
    }
    const int lg_key = R + var_off + kLangGuardKey;
    if (const auto it = gs.find(lg_key); it != gs.end()) return {it->second, lg_key};
    VX_CK(cudaStreamSynchronize(st));
    struct CapGuard {
      bool& cs;
      bool& cl;
      bool& lg;
      bool old_cs, old_cl, old_lg;
      ~CapGuard() { cs = old_cs; cl = old_cl; lg = old_lg; }
    } cg{cap_short, cap_long, cap_lang_guard, cap_short, cap_long, cap_lang_guard};
    cap_short = has_short;
    cap_long = has_long;
    cap_lang_guard = true;
    if (&gs == &g_main) {
      FloorGraphUse floor_use;
      cudaGraphExec_t ge = capture_spec_graph_exec([&] {
        struct Clear { FloorGraphUse*& p; ~Clear() { p = nullptr; } } clear{floor_capture};
        floor_capture = &floor_use;
        enqueue_main(R);
      }, true);
      g_main[lg_key] = ge;
      floor_main_use[lg_key] = floor_use;
      return {ge, lg_key};
    }
    if (&gs == &g_mtp) {
      cudaGraphExec_t ge = capture_spec_graph_exec([&] { enqueue_mtp(R); }, false);
      g_mtp[lg_key] = ge;
      return {ge, lg_key};
    }
    const int fallback_key = R + var_off;
    return {gs.at(fallback_key), fallback_key};
  }

  void launch_mtp_all(bool prefix, int R, double* ms, bool async_only = false) {
    const bool need_lg = !prefix && sc.lang_guard_standby && has_lang_guard_dev() && any_lang_guard_slot_active();
    if (!m_tp_active || !pipeline || controller_stages.size() <= 1) {
      if (!async_only) {
        launch(prefix ? g_mtp_prefix : g_mtp, R, ms);
      } else {
        auto& gs = prefix ? g_mtp_prefix : g_mtp;
        const auto [ge, used_key] = resolve_or_capture_graph(gs, R, cur_short, cur_long, need_lg);
        VX_CK(cudaEventRecord(ev0, st));
        VX_CK(cudaGraphLaunch(ge, st));
        if ((used_key % kLangGuardKey) == R + kLongKey && !prefix) ++wstats.qsa_long_mtp;
        if (!prefix) note_mtp_head(R);
        VX_CK(cudaEventRecord(ev1, st));
      }
      return;
    }
    const size_t n_stg = controller_stages.size();
    // Ensure on-demand lang-guard MTP graphs exist across all TP ranks before entering parallel tp_run launch.
    if (need_lg) {
      for (size_t k = 0; k < n_stg; ++k) {
        Impl* stg = controller_stages[k];
        if (!stg || !stg->mtp || stg->g_mtp.empty()) continue;
        VX_CK(cudaSetDevice(stg->prepared_device));
        (void)stg->resolve_or_capture_graph(stg->g_mtp, R, cur_short, cur_long, true);
      }
      VX_CK(cudaSetDevice(prepared_device));
    }
    const int base_var = (cur_short ? kShortKey : cur_long ? kLongKey : 0);
    bool any_long = false;
    pipeline->tp_run([&](size_t k) {
      Impl* stg = controller_stages[k];
      VX_CK(cudaSetDevice(stg->prepared_device));
      auto& gs = prefix ? stg->g_mtp_prefix : stg->g_mtp;
      const int var_off = (base_var != 0 && gs.find(R + base_var) != gs.end()) ? base_var : 0;
      const int graph_key = R + var_off + (need_lg ? kLangGuardKey : 0);
      const auto [ge, used_key] = resolve_graph(gs, graph_key, need_lg ? (R + kLangGuardKey) : R);
      const bool time_this = (k + 1 == n_stg) && (ms != nullptr || async_only);
      if (k + 1 == n_stg && (used_key % kLangGuardKey) == R + kLongKey) any_long = true;
      if (time_this) VX_CK(cudaEventRecord(stg->ev0, stg->st));
      VX_CK(cudaGraphLaunch(ge, stg->st));
      if (time_this) VX_CK(cudaEventRecord(stg->ev1, stg->st));
      if (!async_only) VX_CK(cudaStreamSynchronize(stg->st));
    });
    VX_CK(cudaSetDevice(prepared_device));
    if (any_long && !prefix) ++wstats.qsa_long_mtp;
    if (!prefix) {
      note_mtp_head(R);
      mtp_tp_top1_deferred = (m_tp_active && m_head_tp && m_use_compact_vocab && !m_pph &&
          std::max(1, sc.draft_topk) == 1 && m_vocab_sorted && E &&
          E->cfg.sel.mode != kern::Mode::Exact && !E->cfg.sel.require_batch_invariance &&
          R <= 128 && gpu::s7track::tp_mtp_top1_supported(*E));
    }
    if (!async_only) {
      if (ms) {
        float elapsed = 0;
        VX_CK(cudaEventElapsedTime(&elapsed, ev0, ev1));
        *ms = elapsed;
      }
      flush_mroute();
    }
  }

  void launch(std::map<int, cudaGraphExec_t>& gs, int R, double* ms, bool* launched_out = nullptr) {
    const bool late_ple = (&gs == &g_main) && s7_late_ple_on();
    if (!late_ple) ple_finish();  // --ple-ahead >= 1: the main window's PLE rows, read while S3's before_launch ran (the graph copies h_in)
    const bool need_lg = (&gs == &g_main || &gs == &g_mtp) &&
                         sc.lang_guard_standby && has_lang_guard_dev() && any_lang_guard_slot_active();
    const auto [ge, used_key] = resolve_or_capture_graph(gs, R, cur_short, cur_long, need_lg);
    const int used_base = used_key % kLangGuardKey;
    const bool used_short = (used_base == R + kShortKey);
    const bool used_long = (used_base == R + kLongKey);
    if (ms) VX_CK(cudaEventRecord(ev0, st));
    VX_CK(cudaGraphLaunch(ge, st));
    if (launched_out) *launched_out = true;
    if (used_long && &gs != &g_mtp_prefix) ++(&gs == &g_mtp ? wstats.qsa_long_mtp : wstats.qsa_long_main);
    if (&gs == &g_mtp) note_mtp_head(R);  // capture does not execute or increment this counter
    if (ms) VX_CK(cudaEventRecord(ev1, st));
    std::exception_ptr ple_err;
    if (late_ple) {
      try {
        ple_finish();
      } catch (...) {
        ple_err = std::current_exception();
        ple_pend_ids.clear();
        ple_pend_dst.clear();
        if (ple_ready_host && ple_pend_epoch != 0) {
          std::atomic_ref<uint32_t>(*ple_ready_host).store(ple_pend_epoch, std::memory_order_release);
        }
      }
    }
    VX_CK(cudaStreamSynchronize(st));
    if (ple_err) std::rethrow_exception(ple_err);
    if (&gs == &g_main) {  // QSA: actual completed executions, not graph construction or capture
      check_ple_timeout("launch(main)");
      const int variant = used_short ? 0 : used_long ? 2 : 1;
      ++wstats.qsa_main_graphs[variant];
      const auto& floor_use = floor_main_use.at(used_key);
      if (floor_use.h7_kv_pairs) {
        ++wstats.h7_kv_graphs[variant];
        wstats.h7_kv_pairs[variant] += floor_use.h7_kv_pairs;
      }
      for (int b = 0; b < 4; ++b) if (floor_use.h6_u_pairs[b]) {
        ++wstats.h6_u_graphs[b];
        wstats.h6_u_pairs[b] += floor_use.h6_u_pairs[b];
      }
      for (int b = 0; b < 4; ++b) if (floor_use.h8_m6_nodes[b]) {
        ++wstats.h8_m6_graphs[b];
        wstats.h8_m6_nodes[b] += floor_use.h8_m6_nodes[b];
      }
      if (floor_use.h8_t4_nodes) {
        ++wstats.h8_t4_graphs;
        wstats.h8_t4_nodes += floor_use.h8_t4_nodes;
      }
      wstats.h8_t4_contract_fallback += floor_use.h8_t4_contract_fallback;
      const int fb = R <= 1 ? 0 : R <= 2 ? 1 : R <= 4 ? 2 : 3;  // mask classes
      ++wstats.floor_main_graphs[fb];
      if (floor_use.g5_late_layers) {
        ++wstats.g5_late_graphs[fb];
        wstats.g5_late_layers[fb] += floor_use.g5_late_layers;
      }
      for (int b = 0; b < 5; ++b) if (floor_use.h5_norm2s_nodes[b]) {
        ++wstats.h5_norm2s_graphs[b];
        wstats.h5_norm2s_nodes[b] += floor_use.h5_norm2s_nodes[b];
      }
      if (n_qsa > 0 && attn2 && !(sc.diag_s1 & 4)) {  // main implies !attn_mtp; diag bit 4 returns before the fold branch
        if (sc.qsa_fold > 0 && used_short) ++wstats.qsa_f1_graphs[variant];
        if ((used_short && sc.qsa_fold > 0) || (!used_short && sc.qsa_fold >= 2)) ++wstats.qsa_f4_graphs[variant];
      }
    }
    if (&gs == &g_mtp) flush_mroute();
    if (ms) {
      float f = 0;
      VX_CK(cudaEventElapsedTime(&f, ev0, ev1));
      *ms = f;
    }
  }

#include "spec/spec_step_runtime.cuh"
}  // namespace vx::spec
