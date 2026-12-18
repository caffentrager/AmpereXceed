#pragma once
// Prefill engine track: the prefill executor (prefill/pf_engine.cuh with
// the kernels src/kern/pf_*.cuh) inside the engine's translation unit, through src/gpu/tracks.cuh. It executes Prefill
// and Mixed windows itself (Track::serves / run_window): layer-ordered passes over the window's prefill rows with each
// layer's non-resident experts streamed once per pass, a Mixed window's decode rows through the decode steps on the
// same pass. Tools: the vx-prefill executable (src/prefill/prefill.cmake).
#include "prefill/pf_engine.cuh"

namespace vx::gpu {
namespace s4track {

void on_load(Engine::Impl& e) {
  // Placement registers this engine before on_load; both owners share its close lifetime.
  auto* state = s3track::state_of(e);
  pf_bind_offload(e, state ? state->stage.get() : nullptr, state ? state->tier.get() : nullptr);
}

// Workspace lending at load: with s3:ws_lend, allocate the deferred prefill workspace once every graph exists (after
// S3's grow, an earlier track) and lend it immediately, as between runs, so decode before the first prefill gets the same
// residency as decode between prefills. VX_PF_LEND_AT_LOAD=0 keeps deferred allocation; a failure leaves it to the first prefill.
void after_capture(Engine::Impl& e) {
  if (!e.cfg.prefill_allowed || e.cfg.prefill_workspace_bytes > 0) return;
  if (const char* s = std::getenv("VX_PF_LEND_AT_LOAD"); s && std::atoi(s) == 0) return;
  int prev = 0;
  VX_CK(cudaGetDevice(&prev));
  try {
    auto* owner = pf_offload_owner(e);
    if (owner && owner->ws_lend_enabled()) {
      VX_CK(cudaSetDevice(e.cfg.device));
      pf_executor(e).ws_lend_now();
      e.expert_vram_bytes = owner->vram_bytes();
    }
  } catch (const std::exception& x) {
    std::fprintf(stderr, "prefill: workspace not lent at load (%s); the first prefill allocates it\n", x.what());
  }
  VX_CK(cudaSetDevice(prev));
}

bool serves(WindowKind k) { return k == WindowKind::Prefill || k == WindowKind::Mixed; }

// The window's rows: Prefill groups are prefill chunks (a request's committed chain at its next positions); Decode
// groups (Mixed windows) ride on the pass, one row per request. Without groups, a Prefill window's rows group by
// request in order and a Mixed window's single committed rows of a request are decode rows. StepOut: `next` for the rows
// whose logits the pass computes (each prefill request's last row, kRowLogits rows, decode rows), -1 for the others;
// logits of the kRowLogits rows. The engine advances the committed rows after the window (the executor leaves them).
bool run_window(Engine::Impl& e, const WindowIn& w, StepOut& out) {
  const int n = static_cast<int>(w.rows.size());
  std::vector<exec::RowGroup> groups = w.groups;
  if (groups.empty())
    for (int i = 0; i < n;) {
      int j = i + 1;
      while (j < n && w.rows[static_cast<size_t>(j)].req == w.rows[static_cast<size_t>(i)].req) ++j;
      const bool dec = w.kind == WindowKind::Mixed && j - i == 1;
      groups.push_back({i, j - i, w.rows[static_cast<size_t>(i)].req, dec ? exec::GroupKind::Decode : exec::GroupKind::Prefill});
      i = j;
    }
  std::vector<PfRequest> reqs;
  std::vector<int> req_first, req_count;
  std::vector<PfDecodeRow> dec;
  std::vector<int> dec_row;
  for (const auto& g : groups) {
    if (g.first < 0 || g.count < 0 || g.first + g.count > n)
      fail("prefill track: group [{}, +{}) out of bounds ({} rows)", g.first, g.count, n);
    for (int i = g.first; i < g.first + g.count; ++i) {
      const exec::Row& r = w.rows[static_cast<size_t>(i)];
      if (!(r.flags & exec::kRowCommit)) fail("prefill track: row {} is not a committed row (speculative rows are S2's)", i);
      if (r.req != g.req) fail("prefill track: row {} outside its group's request", i);
    }
    if (g.kind == exec::GroupKind::Prefill) {
      if (g.count == 0) continue;
      PfRequest q;
      q.req = g.req;
      for (int i = g.first; i < g.first + g.count; ++i) {
        q.tokens.push_back(w.rows[static_cast<size_t>(i)].token);
        if (i + 1 < g.first + g.count && (w.rows[static_cast<size_t>(i)].flags & exec::kRowLogits)) q.all_logits = true;
      }
      reqs.push_back(std::move(q));
      req_first.push_back(g.first), req_count.push_back(g.count);
    } else {
      for (int i = g.first; i < g.first + g.count; ++i) {
        const exec::Row& r = w.rows[static_cast<size_t>(i)];
        PfDecodeRow d;
        d.req = r.req, d.token = r.token, d.want_logits = (r.flags & exec::kRowLogits) != 0;
        dec.push_back(d);
        dec_row.push_back(i);
      }
    }
  }
  if (reqs.empty() && !dec.empty()) fail("prefill track: a Mixed window without prefill rows (run it as a Decode window)");
  pf_executor(e).run(reqs, 0, 0, dec.empty() ? nullptr : &dec, false);
  out.next.assign(static_cast<size_t>(n), -1);
  out.logits.assign(static_cast<size_t>(n), {});
  out.hyper.assign(static_cast<size_t>(n), {});
  for (size_t k = 0; k < reqs.size(); ++k) {
    if (req_count[k] <= 0) continue;
    const int last = req_first[k] + req_count[k] - 1;
    out.next[static_cast<size_t>(last)] = reqs[k].next;
    if (reqs[k].all_logits) {  // one logits row per position, in order
      for (int i = 0; i < req_count[k] && static_cast<size_t>(i) < reqs[k].logits.size(); ++i)
        if (w.rows[static_cast<size_t>(req_first[k] + i)].flags & exec::kRowLogits)
          out.logits[static_cast<size_t>(req_first[k] + i)] = std::move(reqs[k].logits[static_cast<size_t>(i)]);
    } else if ((w.rows[static_cast<size_t>(last)].flags & exec::kRowLogits) && !reqs[k].logits.empty()) {
      out.logits[static_cast<size_t>(last)] = std::move(reqs[k].logits.back());
    }
  }
  for (size_t k = 0; k < dec.size(); ++k) {
    out.next[static_cast<size_t>(dec_row[k])] = dec[k].next;
    if (dec[k].want_logits) out.logits[static_cast<size_t>(dec_row[k])] = std::move(dec[k].logits);
  }
  return true;
}

}  // namespace s4track

const Track kS4Track{"s4", &register_prefill, nullptr, &s4track::on_load, nullptr, nullptr, nullptr, nullptr, &s4track::serves, &s4track::run_window,
                     &pf_unload, &pf_begin_close, &pf_drain, exec::kReleasePrefill, nullptr, nullptr, nullptr,
                     &s4track::after_capture};
VX_TRACK(kS4Track);

}  // namespace vx::gpu

// Internal S2 caller: uses the existing engine-keyed S4 executor and its original
// begin/advance/finish implementation, including the HCH export reader contract.
namespace vx::spec::internal {
void run_hch_prefill(gpu::Engine::Impl& e, std::vector<gpu::PfRequest>& requests, bool& drained) {
  drained = true;
  auto& pf = gpu::pf_executor(e);  // admission failure has submitted no run
  drained = false;
  try {
    pf.run(requests, 0, 0, nullptr, true);
    drained = true;  // run_finish joined cs, ks and actual HCH reader events
  } catch (...) {
    pf.run_cancel();  // if this throws, drained deliberately remains false
    drained = !pf.close_failed && !pf.hjob_close_failed.load(std::memory_order_acquire);
    throw;
  }
}
struct ScopedSharedDevices {
  std::vector<int> devs;
  explicit ScopedSharedDevices(const std::vector<gpu::Engine::Impl*>& stages) {
    int counts[64] = {};
    for (auto* st : stages) {
      if (!st) continue;
      const int d = st->cfg.device;
      if (d >= 0 && d < 64) ++counts[d];
    }
    for (int d = 0; d < 64; ++d) {
      if (counts[d] >= 2) {
        gpu::pf_tpep_shared_device_enter(d);
        devs.push_back(d);
      }
    }
  }
  ~ScopedSharedDevices() {
    for (int d : devs) gpu::pf_tpep_shared_device_leave(d);
  }
};

inline void lend_prefill_stages_parallel(const std::vector<gpu::Engine::Impl*>& stages,
                                         const std::vector<gpu::Prefiller::Impl*>& ex,
                                         int prev_dev) {
  std::vector<size_t> to_lend;
  to_lend.reserve(ex.size());
  for (size_t k = 0; k < ex.size(); ++k) {
    auto* ek = ex[k];
    if (ek && !ek->ws_lent && ek->placement_owner && ek->placement_owner->ws_lend_enabled()) {
      to_lend.push_back(k);
    }
  }
  if (to_lend.empty()) return;
  if (to_lend.size() == 1) {
    const size_t k = to_lend[0];
    VX_CK(cudaSetDevice(stages[k]->cfg.device));
    ex[k]->ws_lend_now();
    (void)cudaSetDevice(prev_dev);
    return;
  }
  std::vector<std::exception_ptr> lerr(to_lend.size());
  std::vector<std::thread> lth;
  lth.reserve(to_lend.size());
  for (size_t idx = 0; idx < to_lend.size(); ++idx) {
    lth.emplace_back([&, idx] {
      const size_t k = to_lend[idx];
      try {
        VX_CK(cudaSetDevice(stages[k]->cfg.device));
        ex[k]->ws_lend_now();
      } catch (...) {
        lerr[idx] = std::current_exception();
      }
    });
  }
  for (auto& t : lth) t.join();
  (void)cudaSetDevice(prev_dev);
  for (auto& ep : lerr) {
    if (ep) std::rethrow_exception(ep);
  }
}

// Pipelined prefill (VX_PF_PP=1): one executor per stage engine (its layers [lb, le)), each driven by its own host
// thread - one issuing thread per card - and the passes flowing stage to stage (PfPipe, pf_engine.cuh).
// requests[k]: stage k's requests (same slots and tokens; the last stage's carry the HCH consumer and get the logits).
// Every stage packs the same passes: the chunk is the smallest stage executor's (VX_PF_PP_CHUNK lowers it: more passes,
// shorter pipeline fill and drain, more expert streaming per row).
void run_hch_prefill_pp(const std::vector<gpu::Engine::Impl*>& stages, std::vector<std::vector<gpu::PfRequest>*>& requests,
                        bool& drained) {
  const int n = static_cast<int>(stages.size());
  if (n < 2 || requests.size() != stages.size()) fail("prefill pipeline: {} stages, {} request lists", n, requests.size());
  ScopedSharedDevices shared_devs(stages);
  drained = true;
  int prev_dev = 0;
  VX_CK(cudaGetDevice(&prev_dev));
  struct DevRestore {
    int dev;
    ~DevRestore() { (void)cudaSetDevice(dev); }
  } dev_restore{prev_dev};
  std::vector<gpu::Prefiller::Impl*> ex(static_cast<size_t>(n), nullptr);
  int chunk = INT_MAX;
  int stream_stages = 0;
  int ram_stream_stages = 0;
  for (int k = 0; k < n; ++k) {
    VX_CK(cudaSetDevice(stages[static_cast<size_t>(k)]->cfg.device));
    ex[static_cast<size_t>(k)] = &gpu::pf_executor(*stages[static_cast<size_t>(k)]);  // admission failure has submitted no run
    if (ex[static_cast<size_t>(k)]->pp) fail("prefill pipeline: stage {} executor is in another pipelined run", k);
    chunk = std::min(chunk, ex[static_cast<size_t>(k)]->C);
    if (!ex[static_cast<size_t>(k)]->sbuf.empty() || ex[static_cast<size_t>(k)]->tier_owner != nullptr) ++stream_stages;
    if (stages[static_cast<size_t>(k)]->n_ram > 0 || ex[static_cast<size_t>(k)]->tier_owner != nullptr) ++ram_stream_stages;
  }
  size_t tokens = 0;
  for (const auto& r : *requests[0]) tokens += r.tokens.size();
  int sub_run = 0;
  const char* env_pp_chunk = std::getenv("VX_PF_PP_CHUNK");
  const char* env_pf_chunk = std::getenv("VX_PF_CHUNK");
  if (env_pp_chunk && std::atoi(env_pp_chunk) > 0) {
    chunk = std::min(chunk, std::atoi(env_pp_chunk));
  } else if (!(env_pf_chunk && std::atoi(env_pf_chunk) > 0) &&
             stages[0]->cfg.sel.mode == gpu::Mode::Default && !stages[0]->cfg.sel.require_batch_invariance) {
    if (ram_stream_stages == 0 && stream_stages <= 1 && n >= 3) {
      // V regime (all weights in VRAM across pipeline stages; at most terminal MTP stage has pre-grow sbuf):
      // adaptive smaller chunks reduce pipeline fill/drain bubble and enable zero-extra-VRAM P2P double buffering.
      const int target = tokens <= 24576 ? 1024 : (tokens <= 65536 ? 1536 : 2048);
      chunk = std::min(chunk, target);
      sub_run = chunk;
    } else if (n >= 2 && tokens > 8192) {
      // VR/VRS offloading regime on multi-card PP: cap pass chunk to 8192 (4 passes at 32K, 8 passes at 64K)
      // to amortize expert H2D copies while avoiding the 2-pass pipeline bubble of C=16384 and enabling P2P double buffering.
      chunk = std::min(chunk, 8192);
    }
  }
  bool pp_host_link = false;
  for (int k = 0; k + 1 < n && !pp_host_link; ++k) {
    const int da = stages[static_cast<size_t>(k)]->cfg.device;
    const int db = stages[static_cast<size_t>(k + 1)]->cfg.device;
    if (auto* s7 = gpu::s7track::stage_of(*stages[static_cast<size_t>(k + 1)]); s7 && (s7->host_link || s7->pp_in_host_link)) {
      pp_host_link = true;
      break;
    }
    if (da == db) continue;
    auto it = stages[static_cast<size_t>(k + 1)]->cfg.track_opts.find("s7");
    if (it != stages[static_cast<size_t>(k + 1)]->cfg.track_opts.end() &&
        it->second.find("host=1") != std::string::npos) {
      pp_host_link = true;
      break;
    }
    int ok_ab = 0, ok_ba = 0, native_atomic = 0;
    if (cudaDeviceCanAccessPeer(&ok_ab, da, db) != cudaSuccess || !ok_ab ||
        cudaDeviceCanAccessPeer(&ok_ba, db, da) != cudaSuccess || !ok_ba ||
        cudaDeviceGetP2PAttribute(&native_atomic, cudaDevP2PAttrNativeAtomicSupported, da, db) != cudaSuccess ||
        !native_atomic) {
      (void)cudaGetLastError();
      pp_host_link = true;
    }
  }
  gpu::PfPipe pipe;
  pipe.passes = static_cast<int>((tokens + static_cast<size_t>(chunk) - 1) / static_cast<size_t>(chunk));
  pipe.host_link = pp_host_link;
  pipe.balanced_passes = ex[0]->pf_fast_sm70();
  pipe.st.resize(static_cast<size_t>(n));
  struct PfPipeSetupGuard {
    gpu::PfPipe& pipe;
    int prev_dev;
    bool active = true;
    ~PfPipeSetupGuard() {
      if (!active) return;
      for (auto& s : pipe.st) {
        if (s.ex) {
          (void)cudaSetDevice(s.device);
          for (auto ev : s.out_ready) if (ev) (void)cudaEventDestroy(ev);
          for (auto& evs : s.in_done_ranks)
            for (auto ev : evs) if (ev) (void)cudaEventDestroy(ev);
          s.ex->pp = nullptr;
          s.ex->pp_k = -1;
          s.ex->pp_rank = 0;
          s.ex->pp_is_sender = true;
        }
        s.h_stage[0] = nullptr;
        s.h_stage[1] = nullptr;
      }
      (void)cudaSetDevice(prev_dev);
    }
  } setup_guard{pipe, prev_dev, true};
  const size_t h_elems = static_cast<size_t>(chunk) * static_cast<size_t>(stages[0]->D.HCH);
  const size_t h_bytes = h_elems * sizeof(float);
  for (int k = 0; k < n; ++k) {
    auto& s = pipe.st[static_cast<size_t>(k)];
    s.ex = ex[static_cast<size_t>(k)];
    s.device = stages[static_cast<size_t>(k)]->cfg.device;
    VX_CK(cudaSetDevice(s.device));
    if (pipe.host_link && k + 1 < n) {
      s.h_stage[0] = s.ex->ensure_pp_h_stage(0, h_bytes);
      s.h_stage[1] = s.ex->ensure_pp_h_stage(1, h_bytes);
    }
    s.out_ready.assign(static_cast<size_t>(pipe.passes), nullptr);
    s.in_done_ranks.assign(1, std::vector<cudaEvent_t>(static_cast<size_t>(pipe.passes), nullptr));
    s.in_rec_ranks.assign(1, -1);
    for (int p = 0; p < pipe.passes; ++p) {
      VX_CK(cudaEventCreateWithFlags(&s.out_ready[static_cast<size_t>(p)], cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&s.in_done_ranks[0][static_cast<size_t>(p)], cudaEventDisableTiming));
    }
    s.ex->pp = &pipe, s.ex->pp_k = k, s.ex->pp_rank = 0, s.ex->pp_is_sender = true;
  }
  drained = false;
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::exception_ptr> err(static_cast<size_t>(n));
  int first = -1;
  std::vector<std::thread> th;
  for (int k = 0; k < n; ++k)
    th.emplace_back([&, k] {
      auto* e = ex[static_cast<size_t>(k)];
      try {
        VX_CK(cudaSetDevice(pipe.st[static_cast<size_t>(k)].device));
        e->run_begin(*requests[static_cast<size_t>(k)], chunk, sub_run, nullptr, true);
        e->run_advance(std::numeric_limits<int>::max(), false);
        e->run_finish(/*defer_ws_lend=*/true);
        if (const unsigned f = e->flags())
          fail_device(pipe.st[static_cast<size_t>(k)].device, "prefill pipeline: stage {} device flags {} (1=fixed-point overflow, 2=missing expert, 16=unhandled gdn overflow)", k, f);
      } catch (...) {
        err[static_cast<size_t>(k)] = std::current_exception();
        try {
          throw;
        } catch (const std::exception& x) {
          std::fprintf(stderr, "prefill pipeline: stage %d failed: %s\n", k, x.what());
        } catch (...) {
          std::fprintf(stderr, "prefill pipeline: stage %d failed\n", k);
        }
        {
          std::lock_guard lk(pipe.m);
          if (first < 0) first = k;
        }
        pipe.stop();
      }
    });
  for (auto& t : th) t.join();
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  setup_guard.active = false;
  bool clean = true;  // after a failure: drain without throwing, so the stage's own error is the one reported
  for (int k = 0; k < n; ++k) {
    auto& s = pipe.st[static_cast<size_t>(k)];
    clean = cudaSetDevice(s.device) == cudaSuccess && clean;
    if (s.ex->run_) {  // a stage stopped by another stage's failure
      try {
        s.ex->run_cancel();
      } catch (const std::exception& x) {
        std::fprintf(stderr, "prefill pipeline: stage %d cancel: %s\n", k, x.what());
        clean = false;
      }
    }
    if (s.ex->close_failed || s.ex->hjob_close_failed.load(std::memory_order_acquire)) clean = false;
    clean = cudaDeviceSynchronize() == cudaSuccess && clean;
    s.ex->pp = nullptr, s.ex->pp_k = -1, s.ex->pp_rank = 0, s.ex->pp_is_sender = true;
  }
  for (int k = 0; k < n; ++k) {
    auto& s = pipe.st[static_cast<size_t>(k)];
    if (clean) {
      (void)cudaSetDevice(s.device);
      for (auto ev : s.out_ready) if (ev) (void)cudaEventDestroy(ev);
      for (auto& evs : s.in_done_ranks) {
        for (auto ev : evs) if (ev) (void)cudaEventDestroy(ev);
      }
    } else {
      if (s.ex) s.ex->detach_pp_h_stage();
    }
    s.h_stage[0] = nullptr;
    s.h_stage[1] = nullptr;
    s.out_ready.clear();
    for (auto& evs : s.in_done_ranks) evs.clear();
  }
  (void)cudaSetDevice(prev_dev);
  drained = clean;
  if (first >= 0) std::rethrow_exception(err[static_cast<size_t>(first)]);
  if (!clean) fail("prefill pipeline: a stage did not drain");
  lend_prefill_stages_parallel(stages, ex, prev_dev);
  std::fprintf(stderr, "pp prefill: %zu tokens over %d stages (%s), chunk %d, %d passes: wall %.3f s = %.1f tok/s\n",
               tokens, n, pipe.host_link ? "host" : "p2p", chunk, pipe.passes, wall,
               wall > 0 ? static_cast<double>(tokens) / wall : 0.0);
}

// TP+EP lockstep S4 prefill (VX_PF_TPEP=1): all TP+EP ranks run the same passes/sub-chunks in parallel
// with NVLink P2P AllReduce at GDN/QSA output and MoE combine, and vocab-sharded head logits gather to rank n-1.
void run_hch_prefill_tpep(const std::vector<gpu::Engine::Impl*>& stages, std::vector<std::vector<gpu::PfRequest>*>& requests,
                          bool& drained, bool host_link) {
  const int n = static_cast<int>(stages.size());
  if (n < 2 || n > gpu::kPfTpMaxWorld || requests.size() != stages.size())
    fail("prefill tp_ep: {} ranks, {} request lists", n, requests.size());
  ScopedSharedDevices shared_devs(stages);
  drained = true;
  int prev_dev = 0;
  VX_CK(cudaGetDevice(&prev_dev));
  std::vector<gpu::Prefiller::Impl*> ex(static_cast<size_t>(n), nullptr);
  struct TpEpSetupGuard {
    std::vector<gpu::Prefiller::Impl*>& ex;
    int prev_dev;
    bool attached = false;
    ~TpEpSetupGuard() {
      if (attached) {
        for (auto* ek : ex) {
          if (!ek) continue;
          ek->tpep = nullptr;
          ek->tpep_view = {};
        }
      }
      (void)cudaSetDevice(prev_dev);
    }
  } tpep_guard{ex, prev_dev, false};
  int chunk = INT_MAX, sub = INT_MAX, lrows = INT_MAX;
  for (int k = 0; k < n; ++k) {
    VX_CK(cudaSetDevice(stages[static_cast<size_t>(k)]->cfg.device));
    ex[static_cast<size_t>(k)] = &gpu::pf_executor(*stages[static_cast<size_t>(k)]);
    if (ex[static_cast<size_t>(k)]->pp || ex[static_cast<size_t>(k)]->tpep)
      fail("prefill tp_ep: rank {} executor is busy in another multi-GPU run", k);
    chunk = std::min(chunk, ex[static_cast<size_t>(k)]->C);
    sub = std::min(sub, ex[static_cast<size_t>(k)]->S);
    lrows = std::min(lrows, ex[static_cast<size_t>(k)]->cfg.logit_rows);
  }
  size_t tokens = 0;
  for (const auto& r : *requests[0]) tokens += r.tokens.size();
  const char* env_chunk = std::getenv("VX_PF_TPEP_CHUNK");
  if (env_chunk && std::atoi(env_chunk) > 0) chunk = std::min(chunk, std::atoi(env_chunk));
  const char* env_sub = std::getenv("VX_PF_TPEP_SUB");
  if (env_sub && std::atoi(env_sub) > 0) sub = std::min(sub, std::atoi(env_sub));
  sub = std::min(sub, chunk);
  gpu::PfTpEp coord;
  coord.world = n;
  coord.logit_rows = std::max(1, lrows);
  {
    bool ld_ok = true;
    const auto& r0 = *requests[0];
    for (int k = 0; k < n && ld_ok; ++k) {
      const auto* st = stages[static_cast<size_t>(k)];
      const auto* ek = ex[static_cast<size_t>(k)];
      const auto& rk = *requests[static_cast<size_t>(k)];
      if (st->le != st->n_model_layers || rk.size() != r0.size() || ek->dbg || ek->dbg_rl ||
          ek->cfg.last_dead != ex[0]->cfg.last_dead ||
          st->cfg.sel.pf_lastdead != stages[0]->cfg.sel.pf_lastdead ||
          st->cfg.sel.mode != stages[0]->cfg.sel.mode ||
          st->cfg.sel.require_batch_invariance != stages[0]->cfg.sel.require_batch_invariance) {
        ld_ok = false;
        break;
      }
      for (size_t i = 0; i < rk.size(); ++i) {
        if (rk[i].tokens.size() != r0[i].tokens.size() || rk[i].all_logits != r0[i].all_logits ||
            static_cast<bool>(rk[i].hch.consume) != static_cast<bool>(r0[i].hch.consume) ||
            (rk[i].hch.mtp_batch != nullptr) != (r0[i].hch.mtp_batch != nullptr) ||
            rk[i].hch.d2_taps_needed || r0[i].hch.d2_taps_needed) {
          ld_ok = false;
          break;
        }
      }
    }
    coord.allow_last_dead = ld_ok;
  }
  const int H = stages[0]->D.H, HC = stages[0]->D.HC, vocab_full = stages[0]->D.vocab;
  auto* term_ex = ex[static_cast<size_t>(n - 1)];
  for (int k = 0; k < n; ++k) {
    VX_CK(cudaSetDevice(stages[static_cast<size_t>(k)]->cfg.device));
    auto* ek = ex[static_cast<size_t>(k)];
    if (!ek->ybuf_ar[0] || !ek->ybuf_ar[1] || !ek->tpep_flag || !ek->tpep_lflag || !ek->tpep_timeout)
      fail("prefill tp_ep: rank {} missing TP+EP workspace buffers", k);
    const size_t fbytes = 4ull * static_cast<size_t>(n) * gpu::kPfTpFlagStride64 * sizeof(uint64_t);
    const size_t lfbytes = 2ull * static_cast<size_t>(n) * gpu::kPfTpFlagStride64 * sizeof(uint64_t);
    VX_CK(cudaMemset(ek->tpep_flag, 0, fbytes));
    VX_CK(cudaMemset(ek->tpep_lflag, 0, lfbytes));
    VX_CK(cudaMemset(ek->tpep_timeout, 0, sizeof(unsigned long long)));
    ek->tpep_seq = 0;
    ek->tpep_lseq = 0;
    VX_CK(cudaDeviceSynchronize());
  }
  auto& hs = ex[0]->tpep_h_stage;
  auto host_barrier_cb = +[](void* ctx) { static_cast<gpu::PfTpEp*>(ctx)->host_barrier(); };
  if (host_link) {
    const int numa_dev = stages[0]->cfg.device;
    VX_CK(cudaSetDevice(numa_dev));
    const size_t y_elems = static_cast<size_t>(sub) * static_cast<size_t>(H);
    const size_t h_elems = static_cast<size_t>(chunk) * static_cast<size_t>(HC) * static_cast<size_t>(H);
    const size_t tl_elems = static_cast<size_t>(coord.logit_rows) * static_cast<size_t>(vocab_full);
    const size_t k_cap = static_cast<size_t>(std::max(32, stages[0]->D.n_used));
    const size_t m_ch_elems = static_cast<size_t>(sub) * k_cap;
    const size_t m_wt_elems = static_cast<size_t>(sub) * k_cap;
    const size_t m_sg_elems = static_cast<size_t>(sub);
    hs.ensure(n, y_elems, h_elems, tl_elems, m_ch_elems, m_wt_elems, m_sg_elems, numa_dev);
  }
  for (int k = 0; k < n; ++k) {
    auto* ek = ex[static_cast<size_t>(k)];
    gpu::PfTpEpView v{};
    v.rank = k;
    v.world = n;
    v.host_mode = host_link ? 1 : 0;
    v.H = H;
    v.HC = HC;
    v.ar_cap_rows = sub;
    v.tp_head_off = stages[static_cast<size_t>(k)]->tp_head_off;
    v.tp_head_nrows = stages[static_cast<size_t>(k)]->head.nrows;
    v.vocab_full = vocab_full;
    for (int p = 0; p < n; ++p) {
      v.peer_ybuf[p][0] = host_link ? hs.ybuf[p][0] : ex[static_cast<size_t>(p)]->ybuf_ar[0];
      v.peer_ybuf[p][1] = host_link ? hs.ybuf[p][1] : ex[static_cast<size_t>(p)]->ybuf_ar[1];
      v.peer_rbuf[p][0] = ex[static_cast<size_t>(p)]->rbuf_ar[0];
      v.peer_rbuf[p][1] = ex[static_cast<size_t>(p)]->rbuf_ar[1];
      v.peer_hyper[p] = host_link ? hs.hyper : ex[static_cast<size_t>(p)]->hyper;
      v.peer_flag[p] = ex[static_cast<size_t>(p)]->tpep_flag;
    }
    v.local_timeout = ek->tpep_timeout;
    v.term_logits = host_link ? hs.term_logits : term_ex->logits;
    v.term_logits_flag = term_ex->tpep_lflag;
    if (host_link) {
      v.host_barrier_fn = host_barrier_cb;
      v.host_barrier_ctx = &coord;
      v.local_ybuf[0] = ek->ybuf_ar[0];
      v.local_ybuf[1] = ek->ybuf_ar[1];
      v.local_rbuf[0] = ek->rbuf_ar[0];
      v.local_rbuf[1] = ek->rbuf_ar[1];
      v.host_red_buf[0] = hs.red[0];
      v.host_red_buf[1] = hs.red[1];
      v.host_meta_ch[0] = hs.meta_ch[0];
      v.host_meta_ch[1] = hs.meta_ch[1];
      v.host_meta_wt[0] = hs.meta_wt[0];
      v.host_meta_wt[1] = hs.meta_wt[1];
      v.host_meta_sg[0] = hs.meta_sg[0];
      v.host_meta_sg[1] = hs.meta_sg[1];
    }
    ek->tpep = &coord;
    ek->tpep_view = v;
  }
  tpep_guard.attached = true;
  drained = false;
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::exception_ptr> err(static_cast<size_t>(n));
  int first = -1;
  std::vector<std::thread> th;
  th.reserve(static_cast<size_t>(n));
  for (int k = 0; k < n; ++k)
    th.emplace_back([&, k] {
      auto* e = ex[static_cast<size_t>(k)];
      try {
        VX_CK(cudaSetDevice(stages[static_cast<size_t>(k)]->cfg.device));
        e->run_begin(*requests[static_cast<size_t>(k)], chunk, sub, nullptr, true);
        e->run_advance(std::numeric_limits<int>::max(), false);
        e->run_finish();
        if (const unsigned f = e->flags())
          fail_device(stages[static_cast<size_t>(k)]->cfg.device, "prefill tp_ep: rank {} device flags {} (1=fixed-point overflow, 2=missing expert, 16=unhandled gdn overflow)", k, f);
      } catch (...) {
        err[static_cast<size_t>(k)] = std::current_exception();
        try {
          throw;
        } catch (const std::exception& x) {
          std::fprintf(stderr, "prefill tp_ep: rank %d failed: %s\n", k, x.what());
        } catch (...) {
          std::fprintf(stderr, "prefill tp_ep: rank %d failed\n", k);
        }
        {
          std::lock_guard lk(coord.m);
          if (first < 0) first = k;
        }
        coord.stop();
      }
    });
  for (auto& t : th) t.join();
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  bool clean = true;
  for (int k = 0; k < n; ++k) {
    auto* ek = ex[static_cast<size_t>(k)];
    clean = cudaSetDevice(stages[static_cast<size_t>(k)]->cfg.device) == cudaSuccess && clean;
    if (ek->run_) {
      try {
        ek->run_cancel();
      } catch (const std::exception& x) {
        std::fprintf(stderr, "prefill tp_ep: rank %d cancel: %s\n", k, x.what());
        clean = false;
      }
    }
    if (ek->close_failed || ek->hjob_close_failed.load(std::memory_order_acquire)) clean = false;
    clean = cudaDeviceSynchronize() == cudaSuccess && clean;
    ek->tpep = nullptr;
    ek->tpep_view = {};
  }
  if (!clean) hs.detach();
  cudaSetDevice(prev_dev);
  drained = clean;
  if (first >= 0) std::rethrow_exception(err[static_cast<size_t>(first)]);
  if (!clean) fail("prefill tp_ep: a rank did not drain");
  const int passes = static_cast<int>((tokens + static_cast<size_t>(chunk) - 1) / static_cast<size_t>(chunk));
  std::fprintf(stderr, "tp_ep prefill (%s): %zu tokens over %d ranks, chunk %d sub %d, %d passes: wall %.3f s = %.1f tok/s\n",
               host_link ? "host" : "p2p", tokens, n, chunk, sub, passes, wall, wall > 0 ? static_cast<double>(tokens) / wall : 0.0);
}

// Hybrid / multi-group StageGroup S4 prefill (VX_PF_HYBRID=1): executes arbitrary ordered PP (world=1) and
// TP+EP (world>=2) macro-stage groups in pipeline overlap using double-buffered NUMA-local pinned host staging
// between groups and per-group NVLink P2P or host-staged AllReduce inside each TP+EP group.
void run_hch_prefill_hybrid(const std::vector<gpu::Engine::Impl*>& stages,
                            const std::vector<HybridPrefillGroup>& groups,
                            std::vector<std::vector<gpu::PfRequest>*>& requests, bool& drained) {
  const int n = static_cast<int>(stages.size());
  const int G = static_cast<int>(groups.size());
  if (n < 2 || G < 2 || requests.size() != stages.size())
    fail("prefill hybrid: {} stages, {} groups, {} request lists", n, G, requests.size());
  size_t expect_k = 0;
  for (int g = 0; g < G; ++g) {
    const auto& grp = groups[static_cast<size_t>(g)];
    if (grp.stage_begin != expect_k || grp.stage_end <= grp.stage_begin ||
        grp.stage_end > stages.size() || (grp.stage_end - grp.stage_begin) > static_cast<size_t>(gpu::kPfTpMaxWorld))
      fail("prefill hybrid: invalid group {} range [{}, {})", g, grp.stage_begin, grp.stage_end);
    expect_k = grp.stage_end;
  }
  if (expect_k != stages.size()) fail("prefill hybrid: groups cover {} of {} stages", expect_k, stages.size());

  ScopedSharedDevices shared_devs(stages);
  drained = true;
  int prev_dev = 0;
  VX_CK(cudaGetDevice(&prev_dev));
  struct DevRestore {
    int dev;
    ~DevRestore() { (void)cudaSetDevice(dev); }
  } dev_restore{prev_dev};
  std::vector<gpu::Prefiller::Impl*> ex(static_cast<size_t>(n), nullptr);
  int chunk = INT_MAX;
  int ram_stream_stages = 0;
  for (int k = 0; k < n; ++k) {
    VX_CK(cudaSetDevice(stages[static_cast<size_t>(k)]->cfg.device));
    ex[static_cast<size_t>(k)] = &gpu::pf_executor(*stages[static_cast<size_t>(k)]);
    if (ex[static_cast<size_t>(k)]->pp || ex[static_cast<size_t>(k)]->tpep)
      fail("prefill hybrid: stage {} executor is busy in another multi-GPU run", k);
    chunk = std::min(chunk, ex[static_cast<size_t>(k)]->C);
    if (stages[static_cast<size_t>(k)]->n_ram > 0 || ex[static_cast<size_t>(k)]->tier_owner != nullptr)
      ++ram_stream_stages;
  }
  size_t tokens = 0;
  for (const auto& r : *requests[0]) tokens += r.tokens.size();
  const char* env_hyb_chunk = std::getenv("VX_PF_HYBRID_CHUNK");
  const char* env_tpep_chunk = std::getenv("VX_PF_TPEP_CHUNK");
  const char* env_pp_chunk = std::getenv("VX_PF_PP_CHUNK");
  const char* env_pf_chunk = std::getenv("VX_PF_CHUNK");
  if (env_hyb_chunk && std::atoi(env_hyb_chunk) > 0) {
    chunk = std::min(chunk, std::atoi(env_hyb_chunk));
  } else if (env_tpep_chunk && std::atoi(env_tpep_chunk) > 0) {
    chunk = std::min(chunk, std::atoi(env_tpep_chunk));
  } else if (env_pp_chunk && std::atoi(env_pp_chunk) > 0) {
    chunk = std::min(chunk, std::atoi(env_pp_chunk));
  } else if (!(env_pf_chunk && std::atoi(env_pf_chunk) > 0) &&
             stages[0]->cfg.sel.mode == gpu::Mode::Default && !stages[0]->cfg.sel.require_batch_invariance) {
    if (ram_stream_stages == 0) {
      const int target = tokens <= 8192 ? 1024 : (tokens <= 32768 ? 1536 : 2048);
      if (tokens > static_cast<size_t>(target)) chunk = std::min(chunk, target);
    } else if (tokens > 8192) {
      chunk = std::min(chunk, 8192);
    }
  }
  const char* env_sub = std::getenv("VX_PF_TPEP_SUB");
  std::vector<int> sub_g(static_cast<size_t>(G), chunk);
  std::vector<int> lrows_g(static_cast<size_t>(G), INT_MAX);
  std::vector<int> group_of(static_cast<size_t>(n), 0);
  for (int g = 0; g < G; ++g) {
    const auto& grp = groups[static_cast<size_t>(g)];
    for (size_t k = grp.stage_begin; k < grp.stage_end; ++k) {
      group_of[k] = g;
      sub_g[static_cast<size_t>(g)] = std::min(sub_g[static_cast<size_t>(g)], ex[k]->S);
      lrows_g[static_cast<size_t>(g)] = std::min(lrows_g[static_cast<size_t>(g)], ex[k]->cfg.logit_rows);
    }
    if (grp.stage_end - grp.stage_begin > 1 && env_sub && std::atoi(env_sub) > 0)
      sub_g[static_cast<size_t>(g)] = std::min(sub_g[static_cast<size_t>(g)], std::atoi(env_sub));
    sub_g[static_cast<size_t>(g)] = std::min(sub_g[static_cast<size_t>(g)], chunk);
  }

  gpu::PfPipe pipe;
  pipe.passes = static_cast<int>((tokens + static_cast<size_t>(chunk) - 1) / static_cast<size_t>(chunk));
  pipe.host_link = true;
  pipe.balanced_passes = !ex[0]->pf_repro_or_exact();
  pipe.st.resize(static_cast<size_t>(G));
  std::vector<std::unique_ptr<gpu::PfTpEp>> coords(static_cast<size_t>(G));
  std::vector<gpu::Prefiller::Impl::TpEpHostStaging*> hs_list(static_cast<size_t>(G), nullptr);

  struct HybridSetupGuard {
    gpu::PfPipe& pipe;
    const std::vector<gpu::Engine::Impl*>& stages;
    const std::vector<HybridPrefillGroup>& groups;
    std::vector<gpu::Prefiller::Impl*>& ex;
    int prev_dev;
    bool active = true;
    ~HybridSetupGuard() {
      if (!active) return;
      for (size_t g = 0; g < groups.size(); ++g) {
        auto& s = pipe.st[g];
        if (!s.out_ready.empty()) {
          (void)cudaSetDevice(s.device);
          for (auto ev : s.out_ready) if (ev) (void)cudaEventDestroy(ev);
        }
        const auto& grp = groups[g];
        for (size_t r = 0; r < s.in_done_ranks.size() && grp.stage_begin + r < stages.size(); ++r) {
          (void)cudaSetDevice(stages[grp.stage_begin + r]->cfg.device);
          for (auto ev : s.in_done_ranks[r]) if (ev) (void)cudaEventDestroy(ev);
        }
        s.h_stage[0] = nullptr;
        s.h_stage[1] = nullptr;
      }
      for (auto* ek : ex) {
        if (!ek) continue;
        ek->pp = nullptr;
        ek->pp_k = -1;
        ek->pp_rank = 0;
        ek->pp_is_sender = true;
        ek->tpep = nullptr;
        ek->tpep_view = {};
      }
      (void)cudaSetDevice(prev_dev);
    }
  } setup_guard{pipe, stages, groups, ex, prev_dev, true};

  const int H = stages[0]->D.H, HC = stages[0]->D.HC, vocab_full = stages[0]->D.vocab;
  const size_t h_elems = static_cast<size_t>(chunk) * static_cast<size_t>(stages[0]->D.HCH);
  const size_t h_bytes = h_elems * sizeof(float);
  auto host_barrier_cb = +[](void* ctx) { static_cast<gpu::PfTpEp*>(ctx)->host_barrier(); };

  for (int g = 0; g < G; ++g) {
    const auto& grp = groups[static_cast<size_t>(g)];
    const size_t W = grp.stage_end - grp.stage_begin;
    const size_t sender_k = grp.stage_end - 1;
    const bool is_term_g = (g + 1 == G);
    auto& ps = pipe.st[static_cast<size_t>(g)];
    ps.ex = ex[sender_k];
    ps.device = stages[sender_k]->cfg.device;
    if (!is_term_g) {
      VX_CK(cudaSetDevice(ps.device));
      ps.h_stage[0] = ps.ex->ensure_pp_h_stage(0, h_bytes);
      ps.h_stage[1] = ps.ex->ensure_pp_h_stage(1, h_bytes);
      ps.out_ready.assign(static_cast<size_t>(pipe.passes), nullptr);
      for (int p = 0; p < pipe.passes; ++p)
        VX_CK(cudaEventCreateWithFlags(&ps.out_ready[static_cast<size_t>(p)], cudaEventDisableTiming));
    }
    ps.in_done_ranks.resize(W);
    ps.in_rec_ranks.assign(W, -1);
    for (size_t r = 0; r < W; ++r) {
      const size_t k = grp.stage_begin + r;
      if (g > 0) {
        VX_CK(cudaSetDevice(stages[k]->cfg.device));
        ps.in_done_ranks[r].assign(static_cast<size_t>(pipe.passes), nullptr);
        for (int p = 0; p < pipe.passes; ++p)
          VX_CK(cudaEventCreateWithFlags(&ps.in_done_ranks[r][static_cast<size_t>(p)], cudaEventDisableTiming));
      }
      ex[k]->pp = &pipe;
      ex[k]->pp_k = g;
      ex[k]->pp_rank = static_cast<int>(r);
      ex[k]->pp_is_sender = (k == sender_k);
    }
    if (W > 1) {
      coords[static_cast<size_t>(g)] = std::make_unique<gpu::PfTpEp>();
      auto& coord = *coords[static_cast<size_t>(g)];
      coord.world = static_cast<int>(W);
      coord.logit_rows = is_term_g ? std::max(1, lrows_g[static_cast<size_t>(g)]) : 1;
      if (is_term_g) {
        bool ld_ok = true;
        const auto& r0 = *requests[grp.stage_begin];
        const auto* st0 = stages[grp.stage_begin];
        const auto* ex0 = ex[grp.stage_begin];
        for (size_t r = 0; r < W && ld_ok; ++r) {
          const size_t k = grp.stage_begin + r;
          const auto* st = stages[k];
          const auto* ek = ex[k];
          const auto& rk = *requests[k];
          if (st->le != st->n_model_layers || rk.size() != r0.size() || ek->dbg || ek->dbg_rl ||
              ek->cfg.last_dead != ex0->cfg.last_dead ||
              st->cfg.sel.pf_lastdead != st0->cfg.sel.pf_lastdead ||
              st->cfg.sel.mode != st0->cfg.sel.mode ||
              st->cfg.sel.require_batch_invariance != st0->cfg.sel.require_batch_invariance) {
            ld_ok = false;
            break;
          }
          for (size_t i = 0; i < rk.size(); ++i) {
            if (rk[i].tokens.size() != r0[i].tokens.size() || rk[i].all_logits != r0[i].all_logits ||
                static_cast<bool>(rk[i].hch.consume) != static_cast<bool>(r0[i].hch.consume) ||
                (rk[i].hch.mtp_batch != nullptr) != (r0[i].hch.mtp_batch != nullptr) ||
                rk[i].hch.d2_taps_needed || r0[i].hch.d2_taps_needed) {
              ld_ok = false;
              break;
            }
          }
        }
        coord.allow_last_dead = ld_ok;
      }
      for (size_t r = 0; r < W; ++r) {
        const size_t k = grp.stage_begin + r;
        VX_CK(cudaSetDevice(stages[k]->cfg.device));
        auto* ek = ex[k];
        if (!ek->ybuf_ar[0] || !ek->ybuf_ar[1] || !ek->tpep_flag || !ek->tpep_lflag || !ek->tpep_timeout)
          fail("prefill hybrid: group {} rank {} missing TP+EP workspace buffers", g, r);
        const size_t fbytes = 4ull * W * gpu::kPfTpFlagStride64 * sizeof(uint64_t);
        const size_t lfbytes = 2ull * W * gpu::kPfTpFlagStride64 * sizeof(uint64_t);
        VX_CK(cudaMemset(ek->tpep_flag, 0, fbytes));
        VX_CK(cudaMemset(ek->tpep_lflag, 0, lfbytes));
        VX_CK(cudaMemset(ek->tpep_timeout, 0, sizeof(unsigned long long)));
        ek->tpep_seq = 0;
        ek->tpep_lseq = 0;
        VX_CK(cudaDeviceSynchronize());
      }
      gpu::Prefiller::Impl::TpEpHostStaging* hs = nullptr;
      if (grp.host_link) {
        hs = &ex[grp.stage_begin]->tpep_h_stage;
        hs_list[static_cast<size_t>(g)] = hs;
        const int numa_dev = stages[grp.stage_begin]->cfg.device;
        VX_CK(cudaSetDevice(numa_dev));
        const int sg_sub = sub_g[static_cast<size_t>(g)];
        const size_t y_elems = static_cast<size_t>(sg_sub) * static_cast<size_t>(H);
        const size_t k_cap = static_cast<size_t>(std::max(32, stages[grp.stage_begin]->D.n_used));
        const size_t tl_elems = is_term_g ? (static_cast<size_t>(coord.logit_rows) * static_cast<size_t>(vocab_full)) : 0u;
        hs->ensure(static_cast<int>(W), y_elems, h_elems, tl_elems,
                   static_cast<size_t>(sg_sub) * k_cap, static_cast<size_t>(sg_sub) * k_cap,
                   static_cast<size_t>(sg_sub), numa_dev);
      }
      auto* term_ex = ex[sender_k];
      for (size_t r = 0; r < W; ++r) {
        const size_t k = grp.stage_begin + r;
        auto* ek = ex[k];
        gpu::PfTpEpView v{};
        v.rank = static_cast<int>(r);
        v.world = static_cast<int>(W);
        v.host_mode = grp.host_link ? 1 : 0;
        v.H = H;
        v.HC = HC;
        v.ar_cap_rows = sub_g[static_cast<size_t>(g)];
        v.tp_head_off = stages[k]->tp_head_off;
        v.tp_head_nrows = stages[k]->head.nrows;
        v.vocab_full = vocab_full;
        for (size_t p = 0; p < W; ++p) {
          const size_t pk = grp.stage_begin + p;
          v.peer_ybuf[p][0] = grp.host_link ? hs->ybuf[p][0] : ex[pk]->ybuf_ar[0];
          v.peer_ybuf[p][1] = grp.host_link ? hs->ybuf[p][1] : ex[pk]->ybuf_ar[1];
          v.peer_rbuf[p][0] = ex[pk]->rbuf_ar[0];
          v.peer_rbuf[p][1] = ex[pk]->rbuf_ar[1];
          v.peer_hyper[p] = grp.host_link ? hs->hyper : ex[pk]->hyper;
          v.peer_flag[p] = ex[pk]->tpep_flag;
        }
        v.local_timeout = ek->tpep_timeout;
        v.term_logits = is_term_g ? (grp.host_link ? hs->term_logits : term_ex->logits) : nullptr;
        v.term_logits_flag = is_term_g ? term_ex->tpep_lflag : nullptr;
        if (grp.host_link) {
          v.host_barrier_fn = host_barrier_cb;
          v.host_barrier_ctx = &coord;
          v.local_ybuf[0] = ek->ybuf_ar[0];
          v.local_ybuf[1] = ek->ybuf_ar[1];
          v.local_rbuf[0] = ek->rbuf_ar[0];
          v.local_rbuf[1] = ek->rbuf_ar[1];
          v.host_red_buf[0] = hs->red[0];
          v.host_red_buf[1] = hs->red[1];
          v.host_meta_ch[0] = hs->meta_ch[0];
          v.host_meta_ch[1] = hs->meta_ch[1];
          v.host_meta_wt[0] = hs->meta_wt[0];
          v.host_meta_wt[1] = hs->meta_wt[1];
          v.host_meta_sg[0] = hs->meta_sg[0];
          v.host_meta_sg[1] = hs->meta_sg[1];
        }
        ek->tpep = &coord;
        ek->tpep_view = v;
      }
    }
  }

  drained = false;
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::exception_ptr> err(static_cast<size_t>(n));
  int first = -1;
  std::vector<std::thread> th;
  th.reserve(static_cast<size_t>(n));
  for (int k = 0; k < n; ++k) {
    th.emplace_back([&, k] {
      auto* e = ex[static_cast<size_t>(k)];
      const int g = group_of[static_cast<size_t>(k)];
      try {
        VX_CK(cudaSetDevice(stages[static_cast<size_t>(k)]->cfg.device));
        e->run_begin(*requests[static_cast<size_t>(k)], chunk, sub_g[static_cast<size_t>(g)], nullptr, true);
        e->run_advance(std::numeric_limits<int>::max(), false);
        e->run_finish();
        if (const unsigned f = e->flags())
          fail_device(stages[static_cast<size_t>(k)]->cfg.device,
                      "prefill hybrid: stage {} (group {}) device flags {} (1=fixed-point overflow, 2=missing expert, 16=unhandled gdn overflow)",
                      k, g, f);
      } catch (...) {
        err[static_cast<size_t>(k)] = std::current_exception();
        try {
          throw;
        } catch (const std::exception& x) {
          std::fprintf(stderr, "prefill hybrid: stage %d (group %d) failed: %s\n", k, g, x.what());
        } catch (...) {
          std::fprintf(stderr, "prefill hybrid: stage %d (group %d) failed\n", k, g);
        }
        {
          std::lock_guard lk(pipe.m);
          if (first < 0) first = k;
        }
        pipe.stop();
        for (auto& cg : coords)
          if (cg) cg->stop();
      }
    });
  }
  for (auto& t : th) t.join();
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  setup_guard.active = false;
  bool clean = true;
  for (int k = 0; k < n; ++k) {
    auto* ek = ex[static_cast<size_t>(k)];
    clean = cudaSetDevice(stages[static_cast<size_t>(k)]->cfg.device) == cudaSuccess && clean;
    if (ek->run_) {
      try {
        ek->run_cancel();
      } catch (const std::exception& x) {
        std::fprintf(stderr, "prefill hybrid: stage %d cancel: %s\n", k, x.what());
        clean = false;
      }
    }
    if (ek->close_failed || ek->hjob_close_failed.load(std::memory_order_acquire)) clean = false;
    clean = cudaDeviceSynchronize() == cudaSuccess && clean;
    ek->pp = nullptr;
    ek->pp_k = -1;
    ek->pp_rank = 0;
    ek->pp_is_sender = true;
    ek->tpep = nullptr;
    ek->tpep_view = {};
  }
  for (int g = 0; g < G; ++g) {
    auto& ps = pipe.st[static_cast<size_t>(g)];
    if (clean) {
      if (!ps.out_ready.empty()) {
        (void)cudaSetDevice(ps.device);
        for (auto ev : ps.out_ready) if (ev) (void)cudaEventDestroy(ev);
      }
      const auto& grp = groups[static_cast<size_t>(g)];
      for (size_t r = 0; r < ps.in_done_ranks.size(); ++r) {
        if (!ps.in_done_ranks[r].empty()) {
          (void)cudaSetDevice(stages[grp.stage_begin + r]->cfg.device);
          for (auto ev : ps.in_done_ranks[r]) if (ev) (void)cudaEventDestroy(ev);
        }
      }
    } else {
      if (ps.ex) ps.ex->detach_pp_h_stage();
      if (hs_list[static_cast<size_t>(g)]) hs_list[static_cast<size_t>(g)]->detach();
    }
    ps.h_stage[0] = nullptr;
    ps.h_stage[1] = nullptr;
    ps.out_ready.clear();
    for (auto& evs : ps.in_done_ranks) evs.clear();
  }
  (void)cudaSetDevice(prev_dev);
  drained = clean;
  if (first >= 0) std::rethrow_exception(err[static_cast<size_t>(first)]);
  if (!clean) fail("prefill hybrid: a stage did not drain");
  std::fprintf(stderr, "hybrid prefill: %zu tokens over %d groups (%d GPUs), chunk %d, %d passes: wall %.3f s = %.1f tok/s\n",
               tokens, G, n, chunk, pipe.passes, wall, wall > 0 ? static_cast<double>(tokens) / wall : 0.0);
}
}  // namespace vx::spec::internal

namespace vx::gpu {
PfTimes pf_run_tpep_stages(const std::vector<Engine*>& stages,
                           const std::vector<PfRequest>& base_reqs,
                           bool host_link,
                           int32_t* next_out) {
  const size_t n = stages.size();
  if (n < 2) fail("pf_run_tpep_stages: need >= 2 stages, got {}", n);
  std::vector<Engine::Impl*> impls;
  impls.reserve(n);
  for (Engine* e : stages) {
    if (!e) fail("pf_run_tpep_stages: null stage");
    impls.push_back(&e->impl());
  }
  std::vector<std::vector<PfRequest>> per_reqs(n, base_reqs);
  std::vector<std::vector<PfRequest>*> per_ptrs(n);
  for (size_t k = 0; k < n; ++k) per_ptrs[k] = &per_reqs[k];
  bool drained = false;
  const auto t0 = std::chrono::steady_clock::now();
  vx::spec::internal::run_hch_prefill_tpep(impls, per_ptrs, drained, host_link);
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  PfTimes out{};
  out.total_s = wall;
  out.gpu_s = wall;
  size_t toks = 0;
  for (const auto& r : base_reqs) toks += r.tokens.size();
  int ch = INT_MAX;
  for (auto* im : impls) ch = std::min(ch, pf_executor(*im).C);
  if (const char* ec = std::getenv("VX_PF_TPEP_CHUNK"); ec && std::atoi(ec) > 0) ch = std::min(ch, std::atoi(ec));
  out.passes = ch > 0 ? static_cast<int>((toks + static_cast<size_t>(ch) - 1) / static_cast<size_t>(ch)) : 1;
  if (next_out && !per_reqs.back().empty()) *next_out = per_reqs.back().back().next;
  return out;
}

PfTimes pf_run_hybrid_stages(const std::vector<Engine*>& stages,
                             const std::vector<PfHybridGroup>& groups,
                             const std::vector<PfRequest>& base_reqs,
                             int32_t* next_out) {
  const size_t n = stages.size();
  if (n < 2 || groups.size() < 2) fail("pf_run_hybrid_stages: need >= 2 stages and >= 2 groups");
  std::vector<Engine::Impl*> impls;
  impls.reserve(n);
  for (Engine* e : stages) {
    if (!e) fail("pf_run_hybrid_stages: null stage");
    impls.push_back(&e->impl());
  }
  std::vector<vx::spec::internal::HybridPrefillGroup> hgs;
  hgs.reserve(groups.size());
  for (const auto& g : groups) hgs.push_back({g.stage_begin, g.stage_end, g.host_link});
  std::vector<std::vector<PfRequest>> per_reqs(n, base_reqs);
  std::vector<std::vector<PfRequest>*> per_ptrs(n);
  for (size_t k = 0; k < n; ++k) per_ptrs[k] = &per_reqs[k];
  bool drained = false;
  const auto t0 = std::chrono::steady_clock::now();
  vx::spec::internal::run_hch_prefill_hybrid(impls, hgs, per_ptrs, drained);
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  PfTimes out{};
  out.total_s = wall;
  out.gpu_s = wall;
  size_t toks = 0;
  for (const auto& r : base_reqs) toks += r.tokens.size();
  int ch = INT_MAX;
  for (auto* im : impls) ch = std::min(ch, pf_executor(*im).C);
  if (const char* ec = std::getenv("VX_PF_PP_CHUNK"); ec && std::atoi(ec) > 0) ch = std::min(ch, std::atoi(ec));
  out.passes = ch > 0 ? static_cast<int>((toks + static_cast<size_t>(ch) - 1) / static_cast<size_t>(ch)) : 1;
  if (next_out && !per_reqs.back().empty()) *next_out = per_reqs.back().back().next;
  return out;
}

PfTimes pf_run_pp_stages(const std::vector<Engine*>& stages,
                         const std::vector<PfRequest>& base_reqs,
                         int32_t* next_out) {
  const size_t n = stages.size();
  if (n < 2) fail("pf_run_pp_stages: need >= 2 stages, got {}", n);
  std::vector<Engine::Impl*> impls;
  impls.reserve(n);
  for (Engine* e : stages) {
    if (!e) fail("pf_run_pp_stages: null stage");
    impls.push_back(&e->impl());
  }
  std::vector<std::vector<PfRequest>> per_reqs(n, base_reqs);
  std::vector<std::vector<PfRequest>*> per_ptrs(n);
  for (size_t k = 0; k < n; ++k) per_ptrs[k] = &per_reqs[k];
  bool drained = false;
  const auto t0 = std::chrono::steady_clock::now();
  vx::spec::internal::run_hch_prefill_pp(impls, per_ptrs, drained);
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  PfTimes out{};
  out.total_s = wall;
  out.gpu_s = wall;
  size_t toks = 0;
  for (const auto& r : base_reqs) toks += r.tokens.size();
  int ch = INT_MAX;
  for (auto* im : impls) ch = std::min(ch, pf_executor(*im).C);
  if (const char* ec = std::getenv("VX_PF_PP_CHUNK"); ec && std::atoi(ec) > 0) ch = std::min(ch, std::atoi(ec));
  out.passes = ch > 0 ? static_cast<int>((toks + static_cast<size_t>(ch) - 1) / static_cast<size_t>(ch)) : 1;
  if (next_out && !per_reqs.back().empty()) *next_out = per_reqs.back().back().next;
  return out;
}
}  // namespace vx::gpu
