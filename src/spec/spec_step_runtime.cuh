// =====================================================================================================================
// MODULE MAP & CONTRIBUTOR GUIDE: src/spec/spec_step_runtime.cuh
// =====================================================================================================================
// Included in-place by `src/spec/engine_track.cuh` starting inside `struct SpecEngine::Impl` and extending to the end
// of `namespace vx::spec`.
// Responsibilities:
//   - Attached stage execution hooks (`begin_attached`, `attached_step`, `begin_commit_attached`, `end_commit_attached`,
//     `commit_attached`) used by multi-GPU S7 pipeline stages.
//   - Request slot management (`open_request`), S4 high-throughput prefill bridge (`prefill_hch`), and certain-chain
//     prefill (`prefill`).
//   - MTP drafter runtime (`run_true_steps`, `issue_pass0`, `collect_pass0`, `draft`, `drafter_logits`) with adaptive
//     tree/chain depth policies and token-recycling integration.
//   - Target tree verification (`verify`), GPU device-sampler tree walk (`device_walk`), GPU relaxed greedy
//     walk (`l3_prebuild_tests`, `l3_walk`), state commitment (`commit`, `step_certain`), KV/GDN/PLE state snapshots
//     (`save_slot`, `load_slot`), and public `StageAttachment`, `PipelineCaller`, `step_track`, and `SpecEngine` APIs.
// =====================================================================================================================
  // The payload is consumed before launch, on the serialized control owner.
  // It owns no device addresses; every stage builds its own immutable input copy.
  void begin_attached(const gpu::WindowIn& w) {
    require_open();
    if (attached_window_live) fail("spec: previous Tree window is not committed");
    const auto* tree = static_cast<const internal::TreeWindow*>(w.track_data);
    if (!tree || tree->identity != internal::TreeWindow::tag || tree->allow_pruning ||
        tree->rows.size() != w.rows.size() || w.rows.empty() || w.rows.size() > static_cast<size_t>(Rw))
      fail("spec: attached Tree requires an immutable non-pruning payload");
    if (tree->requests.empty() || tree->requests.size() > static_cast<size_t>(nreq_grid()))
      fail("spec: invalid attached Tree request count");
    std::vector<WRow> rows(w.rows.size());
    std::vector<WReq> requests;
    std::vector<bool> covered(w.rows.size(), false);
    std::vector<int> seen;
    for (const auto& tr : tree->requests) {
      if (tr.first < 0 || tr.count < 1 || tr.first > static_cast<int>(rows.size()) - tr.count ||
          tr.certain < 1 || tr.certain > tr.count || tr.base_req < 0 || tr.base_req >= max_req_slots ||
          std::find(seen.begin(), seen.end(), tr.base_req) != seen.end())
        fail("spec: invalid or duplicate Tree request");
      seen.push_back(tr.base_req);
      const auto& base = E->reqs.at(static_cast<size_t>(tr.base_req));
      if (!base.used) fail("spec: Tree request is closed");
      SReq& q = reqs.at(static_cast<size_t>(tr.base_req));
      if (!q.used) { q = {}; q.used = true; q.base_req = tr.base_req; q.pos = base.pos; q.hist = base.hist; }
      if (q.pos != base.pos || q.hist != base.hist) fail("spec: stage request history diverged");
      if (is_mtp_controller() && q.n_mtp + static_cast<int>(q.pend.size()) != q.pos)
        fail("spec: terminal MTP state does not cover the target prefix");
      requests.push_back({tr.first, tr.count, tr.certain, tr.base_req});
      for (int j = 0; j < tr.count; ++j) {
        const size_t ri = static_cast<size_t>(tr.first + j);
        const auto& r = w.rows[ri]; const auto& m = tree->rows[ri];
        if (covered[ri] || r.req != tr.base_req || r.pos != base.pos + static_cast<int>(m.ancestors.size()) - 1 ||
            m.base != base.pos || m.ancestors.empty() || m.ancestors.back() != static_cast<int>(ri) ||
            r.node != static_cast<int>(ri) || ((r.flags & exec::kRowCommit) != 0) != (j < tr.certain) ||
            m.save < -1 || m.save >= sc.max_save || m.slot < -1 || m.slot >= scr.n_slots)
          fail("spec: invalid Tree row metadata");
        int previous = -1;
        for (size_t a = 0; a < m.ancestors.size(); ++a) {
          const int ar = m.ancestors[a];
          if (ar < tr.first || ar > static_cast<int>(ri) || ar >= tr.first + tr.count ||
              w.rows[static_cast<size_t>(ar)].req != tr.base_req ||
              w.rows[static_cast<size_t>(ar)].parent != previous ||
              w.rows[static_cast<size_t>(ar)].pos != base.pos + static_cast<int>(a))
            fail("spec: invalid Tree ancestor path");
          previous = ar;
        }
        if (j < tr.certain && (r.pos != base.pos + j || r.parent != (j ? static_cast<int>(ri) - 1 : -1)))
          fail("spec: certain rows are not a prefix chain");
        WRow& out = rows[ri];
        out.req = r.req; out.pos = r.pos; out.parent = r.parent; out.token = r.token;
        out.cert = (r.flags & exec::kRowCommit) != 0; out.want = (r.flags & exec::kRowLogits) != 0;
        out.base = m.base; out.slot = m.slot; out.save = m.save; out.anc = m.ancestors;
        out.ngram = ngram_of(r.pos, [&](int pos) {
          return pos < base.pos ? base.hist.at(static_cast<size_t>(pos)) :
            w.rows.at(static_cast<size_t>(m.ancestors.at(static_cast<size_t>(pos - base.pos)))).token;
        });
        covered[ri] = true;
      }
    }
    if (std::find(covered.begin(), covered.end(), false) != covered.end()) fail("spec: uncovered Tree rows");
    // fill uses E.epoch without increment. E.fill_inputs was the sole main-epoch owner.
    // Pass main=true so E->d_hdr is always updated (fill() guards PLE reads with E->ple_layer >= 0).
    const bool late_ple = s7_late_ple_on() && E->ple_reader != nullptr;
    const bool defer_ple = late_ple;
    fill(rows, requests, bucket_for(buckets, static_cast<int>(rows.size())), 4 * static_cast<int>(rows.size()), true, {}, {}, {}, 0.f, defer_ple);
    const bool has_head_here = E && (E->last_stage || (E->tp_dense_active && E->le == E->n_model_layers));
    const bool need_lg = has_head_here && sc.lang_guard_standby && has_lang_guard_dev() && any_lang_guard_slot_active();
    E->graph_key_offset = (vx_s7_opt_on() ? (cur_short ? kShortKey : (cur_long ? kLongKey : 0)) : 0) +
                          (need_lg ? kLangGuardKey : 0);
    const size_t copy_bytes = !vx_s7_opt_on()
        ? lay.total
        : (!late_ple
            ? (E->ple_layer < 0 && !E->first_stage
                   ? lay.embd
                   : (E->d_ple_tab != nullptr
                          ? std::min(lay.total, lay.ple + E->ple_id_stride * rows.size())
                          : lay.total))
            : (E->first_stage ? (lay.embd + lay.embd_stride * rows.size()) : lay.embd));
    VX_CK(cudaMemcpyAsync(d_in, h_in, copy_bytes, cudaMemcpyHostToDevice, st));
    if (!vx_s7_opt_on()) VX_CK(cudaMemsetAsync(d_pruned, 0, sizeof(int32_t) * Rw, st));
    attached_rows = w.rows; attached_tree = *tree;
    attached_window_live = true; attached_window_done = false;
    if (dflash2_sess && dflash2_tap_buf && E->last_stage) {
      if (!dflash2_in_prefill && tree->requests.size() == 1 &&
          tree->requests[0].certain == 1 &&
          !w.rows.empty() && w.rows.size() <= 16) {
        const auto& tr = tree->requests[0];
        const int base_pos = E->reqs.at(static_cast<size_t>(tr.base_req)).pos;
        const int nr = static_cast<int>(w.rows.size());
        bool valid_single = (tr.first == 0 && tr.count == nr);
        bool is_chain = valid_single;
        int32_t rtoks[16];
        int rpos[16];
        for (int j = 0; j < nr && valid_single; ++j) {
          const auto& rw = w.rows[static_cast<size_t>(j)];
          if (rw.req != tr.base_req || rw.pos < base_pos) {
            valid_single = false;
            is_chain = false;
            break;
          }
          if (rw.pos != base_pos + j || rw.parent != (j ? j - 1 : -1)) {
            is_chain = false;
          }
          rtoks[j] = rw.token;
          rpos[j] = rw.pos;
        }
        if (valid_single) {
          int32_t mnt = -1;
          float mnp = 0.0f;
          if (is_chain && d2_mtp_next_req == tr.base_req && d2_mtp_next_pos == base_pos + nr) {
            mnt = d2_mtp_next_tok;
            mnp = d2_mtp_next_p;
          }
          dflash2::on_window_begin(dflash2_sess, tr.base_req, dflash2_tap_buf, base_pos, nr, rtoks, rpos,
                                   mnt, mnp, d2_mtp_next_rel, is_chain);
        } else {
          dflash2::on_window_disarm(dflash2_sess, /*is_multi=*/false, /*skip_dmtp_multi=*/false);
        }
      } else {
        const bool is_multi = !dflash2_in_prefill && tree->requests.size() > 1;
        dflash2::on_window_disarm(dflash2_sess, is_multi, is_multi && d2_dmtp_bypass_next);
      }
    }
  }

  bool attached_step(gpu::Step which, gpu::StepCtx& c) {
    // The graph stores canonical Engine addresses. Restore private addresses
    // after capture so MTP retains its separate header, rows, hyper and epoch.
    struct Alias {
      Impl& p; exec::WindowHeader* hdr; exec::Row* rows; float* hyper;
      explicit Alias(Impl& p_) : p(p_), hdr(p.d_hdr), rows(p.d_rows), hyper(p.hyper) {
        p.d_hdr = p.E->d_hdr; p.d_rows = p.E->d_rows; p.hyper = p.E->hyper;
      }
      ~Alias() { p.d_hdr = hdr; p.d_rows = rows; p.hyper = hyper; }
    } alias(*this);
    struct AttachedCapGuard {
      bool& cs;
      bool& cl;
      bool& lg;
      bool old_cs, old_cl, old_lg;
      bool active;
      ~AttachedCapGuard() {
        if (active) { cs = old_cs; cl = old_cl; lg = old_lg; }
      }
    } acg{cap_short, cap_long, cap_lang_guard, cap_short, cap_long, cap_lang_guard, E && E->cap_lang_guard_pass};
    if (acg.active) {
      cap_short = (E->cap_variant_offset == kShortKey);
      cap_long = (E->cap_variant_offset == kLongKey);
      cap_lang_guard = true;
    }
    const int R = c.R;
    if (vx_s7_opt_on()) cap_bucket = R;
    step_timed = c.timed;
    switch (which) {
      case gpu::Step::Input:
        // A correctly ordered S7 consumes Input on every non-first stage.
        if (!E->first_stage) fail("spec: S7 must own non-first Input");
        if (l2_dev) { l2_layer = static_cast<int>(E->L.size()); l2s(4); }
        need_all(R, true); main_input(R); return true;
      case gpu::Step::Ple:
        if (l2_dev) { l2_layer = c.layer; l2s(0); }
        main_ple(R); return true;
      case gpu::Step::HcAttn:
        need_all(R, true);
        if (l2_dev) { l2_layer = c.layer; if (c.layer != E->ple_layer) l2s(0); }
        sts(4 * c.layer); l2s(1);
        main_hc_attn(c.layer, E->L.at(c.layer), R);
        if (dflash2_tap_buf && E->last_stage && dflash2_tap_cfg.attn_mix) {
          const int gl = E->lb + c.layer;
          const int tap_slot = dflash2_tap_cfg.slot_for_layer(gl);
          if (tap_slot >= 0) {
            dflash2::enqueue_tap_mixed(tap_slot, d_hdr, R, mixed, D.H, dflash2_tap_buf, dflash2_tap_max_rows, st);
            if (dflash2_tap_cfg.is_last_tap_layer(gl) && dflash2_sess)
              dflash2::enqueue_l45_signal(dflash2_sess, st);
          }
        }
        sts(4 * c.layer + 1); l2s(2);
        return true;
      case gpu::Step::Gdn:
        if (l2_dev) l2_layer = c.layer;
        step_fused = main_gdn(E->L.at(c.layer), R);
        sts(4 * c.layer + 2); l2s(7);
        return true;
      case gpu::Step::Qsa:
        if (l2_dev) l2_layer = c.layer;
        step_fused = main_qsa(E->L.at(c.layer), R);
        sts(4 * c.layer + 2); l2s(7);
        return true;
      case gpu::Step::Inject:
        if (l2_dev) l2_layer = c.layer;
        main_inject(c.layer, R, step_fused); return true;
      case gpu::Step::HcFfn:
        if (l2_dev) l2_layer = c.layer;
        main_hc_ffn(c.layer, E->L.at(c.layer), R);
        sts(4 * c.layer + 3); l2s(8);
        return true;
      case gpu::Step::Moe:
        if (l2_dev) l2_layer = c.layer;
        main_moe(c.layer, E->L.at(c.layer), R);
        if (dflash2_tap_buf && E->last_stage && !dflash2_tap_cfg.attn_mix) {
          const int gl = E->lb + c.layer;
          const int tap_slot = dflash2_tap_cfg.slot_for_layer(gl);
          if (tap_slot >= 0) {
            dflash2::enqueue_tap_hc4_mean(tap_slot, d_hdr, R, hyper, D.H, D.HC, dflash2_tap_buf, dflash2_tap_max_rows, st);
            if (dflash2_tap_cfg.is_last_tap_layer(gl) && dflash2_sess)
              dflash2::enqueue_l45_signal(dflash2_sess, st);
          }
        }
        return true;
      case gpu::Step::Head:
        if (!E->last_stage && !(E->tp_dense_active && E->le == E->n_model_layers)) fail("spec: S7 must own non-terminal Head");
        if (l2_dev) { l2_layer = static_cast<int>(E->L.size()); l2s(0); }
        sts(4 * static_cast<int>(E->L.size()));
        main_head(R);
        sts(4 * static_cast<int>(E->L.size()) + 1); l2s(3);
        l2_layer = -1;
        if (!E->last_stage) return true;
        if (!vx_s7_opt_on())
          VX_CK(cudaMemcpyAsync(E->logits, logits, static_cast<size_t>(R) * D.vocab * sizeof(float), cudaMemcpyDeviceToDevice, st));
        VX_CK(cudaMemcpyAsync(E->d_out, d_out, static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
        return true;
      case gpu::Step::Output:
        if (!E->last_stage) return false;
        VX_CK(cudaMemcpyAsync(E->h_out, E->d_out, static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        return true;
      default: return false;
    }
  }

  void begin_commit_attached(const std::vector<internal::AcceptedPath>& paths, const std::vector<int>& pend_base_offs = {}) {
    require_open();
    VX_CK(cudaSetDevice(prepared_device));
    if (!attached_window_live || !attached_window_done || paths.size() != attached_tree.requests.size())
      fail("spec: commit must follow a completed Tree window exactly once");
    int offset = 0;
    const int eff_v = target_valid_vocab > 0 ? target_valid_vocab : D.vocab;
    for (size_t i = 0; i < paths.size(); ++i) {
      const auto& p = paths[i]; const auto& tr = attached_tree.requests[i];
      if (p.base_req != tr.base_req || p.rows.size() < static_cast<size_t>(tr.certain) ||
          p.rows.size() > static_cast<size_t>(tr.count) || p.next_token < 0 || p.next_token >= eff_v)
        fail("spec: invalid accepted path");
      const auto& base = E->reqs.at(static_cast<size_t>(p.base_req));
      if (base.pos + p.rows.size() > static_cast<size_t>(E->cfg.max_context)) fail("spec: accepted path exceeds context");
      int parent = -1;
      for (size_t j = 0; j < p.rows.size(); ++j) {
        const int ri = p.rows[j];
        if (ri < tr.first || ri >= tr.first + tr.count) fail("spec: accepted row outside request");
        const auto& row = attached_rows[static_cast<size_t>(ri)];
        if (row.parent != parent || row.pos != base.pos + static_cast<int>(j) ||
            (j < static_cast<size_t>(tr.certain) && ri != tr.first + static_cast<int>(j)))
          fail("spec: accepted rows do not extend the certain prefix");
        parent = ri;
      }
      h_creq[i] = {p.base_req, static_cast<int>(p.rows.size()) - tr.certain, offset, 0};
      for (size_t j = static_cast<size_t>(tr.certain); j < p.rows.size(); ++j) {
        const int slot = attached_tree.rows[static_cast<size_t>(p.rows[j])].slot;
        h_cent[offset++] = {slot >= 0 ? slot : p.rows[j], base.pos + static_cast<int>(j)};
      }
    }
    // Resolve a previous prefill's unknown tail before replacing its pending HCH.
    if (mtp && !m_tp_active) for (const auto& p : paths) {
      continue_slot(p.base_req, attached_rows[static_cast<size_t>(p.rows.front())].token);
      run_true_steps({p.base_req}, false, {});
    }
    const int nq = static_cast<int>(paths.size());
    VX_CK(cudaMemcpyAsync(d_creq, h_creq, sizeof(sd::CommitReq) * nq, cudaMemcpyHostToDevice, st));
    if (offset) VX_CK(cudaMemcpyAsync(d_cent, h_cent, sizeof(sd::CommitEntry) * offset, cudaMemcpyHostToDevice, st));
    if (n_gdn) {
      if (gdn_state_fp16) {
        commit_gdn_fp16_kernel<<<dim3(D.v_heads, D.vd / 32, nq * n_gdn), dim3(32, 4), 0, st>>>(
            nq, d_creq, d_cent, E->d_slots, E->P, d_A, d_dt, D, scr_gkv_f16, scr.gab, scr.n_slots);
        ck();
        commit_conv_fp16_kernel<<<dim3((D.conv_dim + 255) / 256, n_gdn, nq), 256, 0, st>>>(
            nq, d_creq, d_cent, E->d_slots, E->P, D, scr_gx_f16, scr.n_slots);
        ck();
      } else {
        sd::commit_gdn_kernel<<<dim3(D.v_heads, D.vd / 32, nq * n_gdn), dim3(32, 4), 0, st>>>(nq, d_creq, d_cent, E->d_slots, E->P, d_A, d_dt, D, scr); ck();
        sd::commit_conv_kernel<<<dim3((D.conv_dim + 255) / 256, n_gdn, nq), 256, 0, st>>>(nq, d_creq, d_cent, E->d_slots, E->P, D, scr); ck();
      }
    }
    if (n_qsa) {
      sd::launch_commit_qsa(dim3(n_qsa, nq), st, nq, d_creq, d_cent, E->d_slots, E->P, D, scr); ck();
    }
    if (E->ple_layer >= 0) {
      sd::commit_ple_kernel<<<dim3((D.HCH + 255) / 256, nq), 256, 0, st>>>(nq, d_creq, d_cent, E->d_slots, E->P, D, scr); ck();
    }
    const int pstr = pend_stride();
    for (size_t pi = 0; pi < paths.size(); ++pi) {
      const auto& p = paths[pi];
      auto& q = reqs.at(static_cast<size_t>(p.base_req));
      if (mtp) {
        const int base_off = (pi < pend_base_offs.size() && pend_base_offs[pi] > 0) ? pend_base_offs[pi] : 0;
        if (base_off == 0) q.pend.clear();
        bool contig = !p.rows.empty();
        for (size_t j = 1; j < p.rows.size() && contig; ++j)
          if (p.rows[j] != p.rows[j - 1] + 1) contig = false;
        if (contig) {
          VX_CK(cudaMemcpyAsync(
              d_pend + (static_cast<size_t>(p.base_req) * static_cast<size_t>(pstr) + static_cast<size_t>(base_off)) * D.HCH,
              E->hyper + static_cast<size_t>(p.rows[0]) * D.HCH,
              sizeof(float) * D.HCH * p.rows.size(), cudaMemcpyDeviceToDevice, st));
        }
        for (size_t j = 0; j < p.rows.size(); ++j) {
          const auto& row = attached_rows[static_cast<size_t>(p.rows[j])];
          if (!contig) {
            VX_CK(cudaMemcpyAsync(
                d_pend + (static_cast<size_t>(p.base_req) * static_cast<size_t>(pstr) + static_cast<size_t>(base_off) + j) * D.HCH,
                E->hyper + static_cast<size_t>(p.rows[j]) * D.HCH, sizeof(float) * D.HCH, cudaMemcpyDeviceToDevice, st));
          }
          const int next = j + 1 < p.rows.size() ? attached_rows[static_cast<size_t>(p.rows[j + 1])].token : -1;
          q.pend.push_back({row.pos, next, base_off + static_cast<int>(j)});
        }
      }
    }
  }

  void end_commit_attached(const std::vector<internal::AcceptedPath>& paths, bool pass0 = true, bool sync_stream = true) {
    if (sync_stream) {
      VX_CK(cudaSetDevice(prepared_device));
      VX_CK(cudaStreamSynchronize(st));
    }
    // The common finish_window excludes attached Tree rows. Publish both views
    // here after target GPU commit, including the root exactly once.
    for (const auto& p : paths) {
      auto& base = E->reqs.at(static_cast<size_t>(p.base_req));
      auto& q = reqs.at(static_cast<size_t>(p.base_req));
      for (int ri : p.rows) {
        const int token = attached_rows[static_cast<size_t>(ri)].token;
        base.hist.push_back(token); if (token == E->eos) base.last_eos = base.pos; ++base.pos;
      }
      q.hist = base.hist; q.pos = base.pos;
    }
    if (is_mtp_controller() && ple_ahead_on()) {
      for (const auto& p : paths) {
        const auto& q = reqs.at(static_cast<size_t>(p.base_req));
        if (q.pos >= E->cfg.max_context) continue;
        ple_ahead_at(q.pos, [&](int pos) { return pos < q.pos ? tok_at(q, pos) : p.next_token; });
      }
    }
    attached_window_live = false; attached_window_done = false;
    if (pass0 && is_mtp_controller() && sc.commit_pass0) {
      std::vector<int> ids; std::vector<int32_t> next;
      for (const auto& p : paths) { ids.push_back(p.base_req); next.push_back(p.next_token); }
      issue_pass0(ids, next);  // caller commits earlier stages before this terminal stage
    }
  }

  void commit_attached(const std::vector<internal::AcceptedPath>& paths, bool pass0 = true) {
    begin_commit_attached(paths);
    end_commit_attached(paths, pass0);
  }

  void abort_uncommitted_verify() noexcept {
    // Settle/abort any live L1 pw_pend/pw_q BEFORE clearing attached_window_live/done, since non-restore
    // pw_pend stages require attached_window_live to commit acc consistently with terminal stage N-1.
    if (pipeline && pw_has_inflight()) {
      try {
        pw_abort_inflight();
      } catch (...) {}
    }
    attached_window_live = false;
    attached_window_done = false;
    for (auto* stage : controller_stages) {
      if (stage) {
        stage->attached_window_live = false;
        stage->attached_window_done = false;
      }
    }
    last_rows.clear();
    last_row_of.clear();
    last_reqs.clear();
    if (s3 && (pend_after.live || s3_async_after_live)) {
      try {
        finish_after();
      } catch (...) {
        pend_after.live = false;
        s3_async_after_live = false;
      }
    } else {
      pend_after.live = false;
    }
  }

  // ---- requests --------------------------------------------------------------------------------------------------------
  int open_request() {
    drop_pass0();
    struct OpenDevGuard {
      int dev = -1;
      OpenDevGuard() {
        if (cudaGetDevice(&dev) != cudaSuccess) {
          (void)cudaGetLastError();
          dev = -1;
        }
      }
      ~OpenDevGuard() noexcept {
        if (dev >= 0) (void)cudaSetDevice(dev);
      }
    } dev_guard;
    const int s = pipeline ? pipeline->open_request() : E->open_request();
    if (s < 0) return -1;
    struct OpenRollback {
      Impl* self;
      int slot;
      bool committed = false;
      ~OpenRollback() noexcept {
        if (committed) return;
        try {
          if (self->pipeline) {
            for (auto* stage : self->controller_stages) {
              if (stage && static_cast<size_t>(slot) < stage->reqs.size()) stage->reqs[static_cast<size_t>(slot)] = {};
            }
          }
          if (static_cast<size_t>(slot) < self->reqs.size()) self->reqs[static_cast<size_t>(slot)] = {};
          if (self->pipeline) self->pipeline->close_request(slot);
          else if (self->eng) self->eng->close_request(slot);
        } catch (...) {
        }
      }
    } rollback{this, s, false};
    if (pipeline) for (auto* stage : controller_stages) {
      stage->reqs.at(static_cast<size_t>(s)) = {};
      auto& q = stage->reqs.at(static_cast<size_t>(s));
      q.used = true; q.base_req = s; q.generation = ++stage->request_serial;
      if (stage != this) {
        VX_CK(cudaSetDevice(stage->prepared_device));
        if (stage->mtp) {
          VX_CK(cudaMemsetAsync(stage->mp.raw_keys + static_cast<size_t>(s) * 4 * stage->D.ix_dim, 0,
                                sizeof(float) * 4 * stage->D.ix_dim, stage->st));
          stage->set_mtp_rope_delta(s, 0);
        }
        stage->lsa_state.invalidate(stage->st);
      }
    }
    VX_CK(cudaSetDevice(E->cfg.device));
    reqs[static_cast<size_t>(s)] = {};
    reqs[static_cast<size_t>(s)].used = true;
    reqs[static_cast<size_t>(s)].generation = ++request_serial;
    reqs[static_cast<size_t>(s)].base_req = s;
    if (mtp) {
      VX_CK(cudaMemsetAsync(mp.raw_keys + static_cast<size_t>(s) * 4 * D.ix_dim, 0,
                            sizeof(float) * 4 * D.ix_dim, st));
      set_mtp_rope_delta(s, 0);
    }
    lsa_state.invalidate(st);
    side_reset_req(s);
    if (dflash2_sess) dflash2::reset_req(dflash2_sess, s);
    rollback.committed = true;
    return s;
  }
  SReq& rq(int req) {
    if (req < 0 || req >= static_cast<int>(reqs.size()) || !reqs[static_cast<size_t>(req)].used) fail("spec: request {} is not open", req);
    return reqs[static_cast<size_t>(req)];
  }
  // the token at committed position p (or a window token beyond)
  int32_t tok_at(const SReq& q, int p) const { return q.hist.at(static_cast<size_t>(p)); }

  bool s4_prefill_enabled() const {
    return E && E->cfg.prefill_allowed &&
           std::any_of(E->active.begin(), E->active.end(), [](const gpu::Track* t) { return std::string(t->name) == "s4"; });
  }
  bool token_recycle_active() const {
    return env_token_recycling_mode() > 0 && E && E->cfg.sel.mode == gpu::Mode::Default && !E->cfg.sel.require_batch_invariance;
  }
  bool suffix_draft_active() const {
    return env_suffix_draft_mode() > 0 && E && E->cfg.sel.mode == gpu::Mode::Default && !E->cfg.sel.require_batch_invariance;
  }
  // S7 pipelined S4 prefill (VX_PF_PP=1, on by default): every stage engine has S4 and admits prefill
  bool pp_prefill_enabled() const {
    static const bool on = [] { const char* s = std::getenv("VX_PF_PP"); return !s || !*s || std::atoi(s) > 0; }();
    if (!on || !pipeline || pipeline->has_tp_ep() || pipeline->n_stages() < 2) return false;
    for (size_t k = 0; k < pipeline->n_stages(); ++k) {
      auto& e = pipeline->stage(k).impl();
      if (!e.cfg.prefill_allowed ||
          std::none_of(e.active.begin(), e.active.end(), [](const gpu::Track* t) { return std::string(t->name) == "s4"; }))
        return false;
    }
    return true;
  }
  // TP+EP S4 prefill (VX_PF_TPEP=1, VX_PF_TPEP_HOST=1, on by default): lockstep over NVLink P2P or pinned host PCIe
  bool tpep_prefill_enabled() const {
    static const bool on = [] { const char* s = std::getenv("VX_PF_TPEP"); return !s || !*s || std::atoi(s) > 0; }();
    static const bool host_on = [] { const char* s = std::getenv("VX_PF_TPEP_HOST"); return !s || !*s || std::atoi(s) > 0; }();
    if (!on || !pipeline || !pipeline->is_tp_ep() || pipeline->n_stages() < 2 || pipeline->n_stages() > 8) return false;
    if (pipeline->tp_ep_host_link() && !host_on) return false;
    for (size_t k = 0; k < pipeline->n_stages(); ++k) {
      auto& e = pipeline->stage(k).impl();
      if (!e.cfg.prefill_allowed || !e.tp_dense_active || e.tp_shard_hc || e.tp_ep_hi <= e.tp_ep_lo ||
          (e.D.vocab % 4) != 0 || (e.tp_head_off % 4) != 0 || (e.head.nrows % 4) != 0 ||
          std::none_of(e.active.begin(), e.active.end(), [](const gpu::Track* t) { return std::string(t->name) == "s4"; }))
        return false;
      for (const auto& w : e.L) if (w.exp_tp) return false;
    }
    return true;
  }
  // Hybrid / multi-group StageGroup S4 prefill (VX_PF_HYBRID=1, on by default): arbitrary PP + TP+EP chains
  bool hybrid_prefill_enabled() const {
    static const bool on = [] { const char* s = std::getenv("VX_PF_HYBRID"); return !s || !*s || std::atoi(s) > 0; }();
    static const bool pp_on = [] { const char* s = std::getenv("VX_PF_PP"); return !s || !*s || std::atoi(s) > 0; }();
    static const bool tp_on = [] { const char* s = std::getenv("VX_PF_TPEP"); return !s || !*s || std::atoi(s) > 0; }();
    static const bool host_on = [] { const char* s = std::getenv("VX_PF_TPEP_HOST"); return !s || !*s || std::atoi(s) > 0; }();
    if (!on || !pp_on || !tp_on || !pipeline || !pipeline->is_hybrid() || pipeline->n_groups() < 2) return false;
    for (size_t gi = 0; gi < pipeline->n_groups(); ++gi) {
      const auto& grp = pipeline->group(gi);
      const bool is_term = (gi + 1 == pipeline->n_groups());
      if (grp.is_tp_ep()) {
        if (grp.world() < 2 || grp.world() > 8) return false;
        if (pipeline->group_tp_ep_host_link(gi) && !host_on) return false;
        for (size_t k = grp.stage_begin; k < grp.stage_end; ++k) {
          auto& e = pipeline->stage(k).impl();
          if (!e.cfg.prefill_allowed || !e.tp_dense_active || e.tp_shard_hc || e.tp_ep_hi <= e.tp_ep_lo ||
              std::none_of(e.active.begin(), e.active.end(), [](const gpu::Track* t) { return std::string(t->name) == "s4"; }))
            return false;
          if (is_term && ((e.D.vocab % 4) != 0 || (e.tp_head_off % 4) != 0 || (e.head.nrows % 4) != 0))
            return false;
          for (const auto& w : e.L) if (w.exp_tp) return false;
        }
      } else {
        for (size_t k = grp.stage_begin; k < grp.stage_end; ++k) {
          auto& e = pipeline->stage(k).impl();
          if (!e.cfg.prefill_allowed ||
              std::none_of(e.active.begin(), e.active.end(), [](const gpu::Track* t) { return std::string(t->name) == "s4"; }))
            return false;
        }
      }
    }
    return true;
  }

  std::vector<float> prefill_hch(int req, const std::vector<int32_t>& tokens,
                                std::vector<std::vector<float>>* all, bool allow_d2_taps = true,
                                const std::vector<vision::VisionSpan>& vision_spans = {},
                                size_t total_prompt_tokens = 0, size_t prompt_token_offset = 0) {
    require_open();
    SReq& q = rq(req);
    if (tokens.empty()) return {};
    // S7 pipelined / Hybrid / TP+EP S4: the stages' executors run their layers; this terminal stage holds MTP and the head
    const bool pp = pipeline && pipeline->n_stages() > 1;
    const bool tpep = pp && pipeline->is_tp_ep();
    const bool hybrid = pp && pipeline->is_hybrid();
    const bool term_tpep = pp && pipeline->has_terminal_tp_ep();
    if (pp) VX_CK(cudaSetDevice(prepared_device));
    if (!pp && (!E->first_stage || !E->last_stage)) fail("spec: S4 prefill requires a whole target engine");
    if (tokens.size() > static_cast<size_t>(E->cfg.max_context - q.pos)) fail_request(req, "spec: prefill exceeds context");
    const int eff_v = target_valid_vocab > 0 ? target_valid_vocab : D.vocab;
    for (int32_t t : tokens) if (t < 0 || t >= eff_v) fail_request(req, "spec: prefill token {} outside vocabulary ({})", t, eff_v);
    if (q.base_req < 0 || q.base_req >= static_cast<int>(E->reqs.size()) || !E->reqs[q.base_req].used)
      fail("spec: prefill base request is closed");
    if (mtp && q.n_mtp + static_cast<int>(q.pend.size()) != q.pos) fail("spec: MTP prefix does not cover target context");
    if (token_recycle_active()) token_recycle_.ingest_prompt(tokens.data(), tokens.size());
    if (pipeline && pw_overlap()) pw_require_idle();
    drop_pass0();
    VX_CK(cudaStreamSynchronize(st));
    const int start = q.pos;
    const uint64_t generation = q.generation, ticket = ++hch_serial;
    const int base_req = q.base_req;
    auto& base = E->reqs[base_req];
    // The legacy S2 direct path owns its host history. Its GPU state is complete
    // here; initialize the S4 base view from that committed state before any run.
    base.hist = q.hist; base.pos = q.pos; base.last_eos = -1;
    for (size_t i = 0; i < q.hist.size(); ++i) if (q.hist[i] == E->eos) base.last_eos = static_cast<int>(i);
    const int end_pos = start + static_cast<int>(tokens.size());
    if (E->kv_pool.enabled) E->ensure_kv_pages(base_req, end_pos, start);
    if (pp) {  // every stage keeps the request's history and position alike (each executor advances its own copy)
      struct PrefillDevGuard {
        int dev;
        ~PrefillDevGuard() noexcept { if (dev >= 0) (void)cudaSetDevice(dev); }
      } pf_dev_guard{prepared_device};
      for (size_t k = 0; k + 1 < pipeline->n_stages(); ++k) {
        auto& se = pipeline->stage(k).impl();
        auto& sb = se.reqs.at(static_cast<size_t>(base_req));
        if (!sb.used) fail("spec: prefill base request is closed on stage {}", k);
        sb.hist = base.hist; sb.pos = base.pos; sb.last_eos = base.last_eos;
        if (se.kv_pool.enabled) {
          VX_CK(cudaSetDevice(se.cfg.device));
          se.ensure_kv_pages(base_req, end_pos, start);
        }
      }
      VX_CK(cudaSetDevice(prepared_device));
    }
    std::vector<gpu::PfRequest> inputs(1);
    auto& input = inputs.front();
    input.req = base_req; input.tokens = tokens; input.vision_spans = vision_spans; input.all_logits = all != nullptr;
    input.total_prompt_tokens = static_cast<int>(total_prompt_tokens);
    input.prompt_token_offset = static_cast<int>(prompt_token_offset);
    size_t consumed = 0;
    uint64_t owner = 0, run = 0, buffer = 0;
    bool s4_drained = true;
    prefill_active = true;  // public position/snapshot/reuse methods use require_open
    try {
      if (mtp) {
        continue_slot(req, tokens.front());
        run_true_steps({req}, false, {});
      }
      input.hch.spec_req = req;
      input.hch.request_generation = generation;
      input.hch.window_epoch = ticket;
      input.hch.max_rows = (mtp_prefix_supported() && mtp_hch_fast) ? Rmtp : Rm + 1;
      input.hch.stream = st;
      size_t d2_tapped_rows = 0;
      if (dflash2_sess && allow_d2_taps && !dflash2::tap_dump_enabled()) {
        input.hch.d2_taps_needed = true;
        input.hch.d2_tap_attn_mix = dflash2_tap_cfg.attn_mix;
        input.hch.d2_tap_layers = dflash2_tap_cfg.layers;
        input.hch.d2_tap_commit = [&](const void* d_tap_buf, int row_off, int count, int first_pos, int token_offset, void* stream) {
          if (!d_tap_buf || count <= 0) return;
          std::vector<int> dpos(static_cast<size_t>(count));
          std::vector<int32_t> dtok(static_cast<size_t>(count));
          for (int j = 0; j < count; ++j) {
            dpos[static_cast<size_t>(j)] = first_pos + j;
            dtok[static_cast<size_t>(j)] = tokens[static_cast<size_t>(token_offset + j)];
          }
          const auto* base_ptr = static_cast<const uint16_t*>(d_tap_buf) +
                                 static_cast<size_t>(row_off) * static_cast<size_t>(dflash2::kNumTapLayers) * static_cast<size_t>(D.H);
          dflash2::on_commit(dflash2_sess, req, base_ptr, nullptr, dpos.data(), dtok.data(), count,
                             /*is_prefill=*/true, static_cast<cudaStream_t>(stream));
          d2_tapped_rows += static_cast<size_t>(count);
        };
      }
      const auto check_view = [&](const gpu::PfHchView& v) {
        if (!prefill_active || !q.used || q.generation != generation || q.base_req != base_req ||
            v.engine_id != E->engine_id || v.spec_req != req || v.base_req != base_req ||
            v.request_generation != generation || v.window_epoch != ticket || !v.owner_generation || !v.run_epoch ||
            !v.buffer_generation || !v.ready_event || !v.device_hch || v.hch != D.HCH || v.stride_elems < D.HCH ||
            v.count <= 0 || v.token_offset < 0 || static_cast<size_t>(v.token_offset) != consumed ||
            v.first_pos != start + static_cast<int>(consumed) || v.total_tokens != static_cast<int>(tokens.size()) ||
            static_cast<size_t>(v.count) > tokens.size() - consumed)
          fail("spec: stale or non-contiguous S4 HCH view");
        if (!owner) { owner = v.owner_generation; run = v.run_epoch; }
        if (owner != v.owner_generation || run != v.run_epoch || v.buffer_generation < buffer)
          fail("spec: S4 HCH owner/run/buffer changed");
        buffer = v.buffer_generation;
      };
      // VX_S4_MTP_BATCH: S4 runs the MTP rows (pf_engine.cuh mtp_batch_view); commit keeps S2's host state as the per-step
      // consumer below leaves it (no MTP graph: no epoch, route record or draft-time entry)
      gpu::PfMtpBatch mbatch;
      const int mb = (mtp && (!term_tpep || m_tp_active)) ? mtp_batch_mode() : 0;
      if (mb) {
        mbatch.fc_e = &m_fc_e, mbatch.fc_h = &m_fc_h, mbatch.k = &m_k, mbatch.v = &m_v, mbatch.ik = &m_ixk, mbatch.hc_attn = &m_hc_attn;
        mbatch.norm_emb = m_norm_emb, mbatch.norm_hid = m_norm_hid, mbatch.k_norm = m_k_norm, mbatch.ik_norm = m_ixk_norm;
        mbatch.pools = &mp, mbatch.slots = d_mslots, mbatch.slot = req, mbatch.joint_norm = sc.mtp_joint_norm;
        mbatch.hilo = mb == 2 ? -1 : 1;
        mbatch.pend_row = d_pend + static_cast<size_t>(req) * static_cast<size_t>(pend_stride()) * D.HCH;
        mbatch.commit = [&](const gpu::PfHchView& v, int known) {
          check_view(v);
          if (!q.pend.empty() || q.n_mtp != v.first_pos || known < 0 || known > v.count ||
              (known < v.count && (known != v.count - 1 || v.token_offset + v.count != v.total_tokens)))
            fail("spec: MTP batch view at {} (+{}, {} known) with {} pending rows after {} MTP steps", v.first_pos, v.count, known,
                 q.pend.size(), q.n_mtp);
          for (int j = 0; j < v.count; ++j) q.hist.push_back(tokens[consumed + static_cast<size_t>(j)]);
          consumed += static_cast<size_t>(v.count);
          q.pos = start + static_cast<int>(consumed);  // staged only; public methods remain sealed
          q.n_mtp += known;
          if (known < v.count) q.pend.push_back({q.pos - 1, -1, 0});  // S4 copies its HCH to d_pend row 0
          if (q.n_mtp + static_cast<int>(q.pend.size()) != q.pos) fail("spec: incomplete MTP batch consumption");
        };
        input.hch.mtp_batch = &mbatch;
      }
      input.hch.consume = [&](const gpu::PfHchView& v) -> int {
        check_view(v);
        static const bool pp_debug = [] { const char* s = std::getenv("VX_PF_PP_DEBUG"); return s && std::atoi(s) > 0; }();
        const auto dbg = [&](const char* where) {
          if (!pp || !pp_debug) return;
          const cudaError_t e1 = cudaStreamSynchronize(st), e2 = cudaGetLastError();
          std::fprintf(stderr, "pp debug: consumer view %d+%d %s: %s / %s\n", v.token_offset, v.count, where, cudaGetErrorString(e1),
                       cudaGetErrorString(e2));
          if (e1 != cudaSuccess || e2 != cudaSuccess) fail("spec: pipelined prefill debug: fault before '{}'", where);
        };
        dbg("entry");
        VX_CK(cudaStreamWaitEvent(st, static_cast<cudaEvent_t>(v.ready_event), 0));
        dbg("wait ready");
        if (mtp && q.pend.size() >= static_cast<size_t>(Rm + 1))
          run_true_steps({req}, true, {}, {}, MtpStepKind::PrefixCacheOnly);
        dbg("flush full pend");
        const int room = mtp ? Rm + 1 - static_cast<int>(q.pend.size()) : v.count;
        if (room <= 0) fail("spec: pending MTP rows cannot make progress");
        const int take = std::min(room, v.count);
        for (int j = 0; j < take; ++j) {
          const size_t at = consumed + static_cast<size_t>(j);
          if (mtp) {
            const int prow = static_cast<int>(q.pend.size());
            const float* src_hch = v.device_hch + static_cast<size_t>(j) * v.stride_elems;
            VX_CK(cudaMemcpyAsync(d_pend + (static_cast<size_t>(req) * static_cast<size_t>(pend_stride()) + prow) * D.HCH,
              src_hch, sizeof(float) * D.HCH, cudaMemcpyDeviceToDevice, st));
            if (term_tpep && m_tp_active && controller_stages.size() > 1) {
              std::vector<float> h_pend_tmp;
              for (auto* stg : controller_stages) {
                if (!stg || stg == this || !stg->m_tp_active) continue;
                int native_atomic = 0;
                const bool use_p2p =
                    stg->prepared_device == prepared_device ||
                    (cudaDeviceGetP2PAttribute(&native_atomic, cudaDevP2PAttrNativeAtomicSupported,
                                               prepared_device, stg->prepared_device) == cudaSuccess &&
                     native_atomic != 0);
                if (!use_p2p) (void)cudaGetLastError();
                float* dst_p = stg->d_pend + (static_cast<size_t>(req) * static_cast<size_t>(stg->pend_stride()) + prow) * stg->D.HCH;
                if (use_p2p) {
                  VX_CK(cudaMemcpyPeerAsync(dst_p, stg->prepared_device, src_hch, prepared_device, sizeof(float) * D.HCH, st));
                } else {
                  struct DevRestore {
                    int dev;
                    ~DevRestore() { if (dev >= 0) (void)cudaSetDevice(dev); }
                  } dev_restore{prepared_device};
                  if (h_pend_tmp.empty()) {
                    h_pend_tmp.resize(static_cast<size_t>(D.HCH));
                    VX_CK(cudaSetDevice(prepared_device));
                    VX_CK(cudaMemcpyAsync(h_pend_tmp.data(), src_hch, sizeof(float) * D.HCH, cudaMemcpyDeviceToHost, st));
                    VX_CK(cudaStreamSynchronize(st));
                  }
                  VX_CK(cudaSetDevice(stg->prepared_device));
                  VX_CK(cudaMemcpy(dst_p, h_pend_tmp.data(), sizeof(float) * D.HCH, cudaMemcpyHostToDevice));
                }
              }
            }
            // Whole input determines next token: pass boundaries are not unknown tails.
            const int32_t next = at + 1 < tokens.size() ? tokens[at + 1] : -1;
            q.pend.push_back({start + static_cast<int>(at), next, prow});
          }
          q.hist.push_back(tokens[at]);
        }
        dbg("pend copies");
        consumed += static_cast<size_t>(take);
        q.pos = start + static_cast<int>(consumed);  // staged only; public methods remain sealed
        if (mtp) {
          if (term_tpep && m_tp_active && controller_stages.size() > 1) VX_CK(cudaStreamSynchronize(st));
          run_true_steps({req}, true, {}, {}, MtpStepKind::PrefixCacheOnly);
          dbg("true steps");
          if (q.n_mtp + static_cast<int>(q.pend.size()) != q.pos) fail("spec: incomplete MTP HCH consumption");
        }
        return take;  // all reads were enqueued (and current true steps drained) before returning
      };
      if (tpep) {
        std::vector<gpu::Engine::Impl*> stages;
        std::vector<std::vector<gpu::PfRequest>> lead(pipeline->n_stages() - 1);
        std::vector<gpu::PfMtpBatch> lead_mb(pipeline->n_stages() - 1);
        std::vector<std::vector<gpu::PfRequest>*> per;
        for (size_t k = 0; k < pipeline->n_stages(); ++k) {
          stages.push_back(&pipeline->stage(k).impl());
          if (k + 1 == pipeline->n_stages()) {
            per.push_back(&inputs);  // rank n-1: logits gather target & MTP controller commit
            break;
          }
          gpu::PfRequest r;
          r.req = base_req, r.tokens = tokens, r.vision_spans = vision_spans, r.all_logits = (all != nullptr);
          r.total_prompt_tokens = input.total_prompt_tokens;
          r.prompt_token_offset = input.prompt_token_offset;
          r.hch.d2_taps_needed = input.hch.d2_taps_needed;
          r.hch.d2_tap_attn_mix = input.hch.d2_tap_attn_mix;
          r.hch.d2_tap_layers = input.hch.d2_tap_layers;
          if (mb && m_tp_active && k < controller_stages.size() && controller_stages[k] && controller_stages[k]->m_tp_active) {
            auto* stg = controller_stages[k];
            auto& lm = lead_mb[k];
            lm.fc_e = &stg->m_fc_e, lm.fc_h = &stg->m_fc_h, lm.k = &stg->m_k, lm.v = &stg->m_v, lm.ik = &stg->m_ixk, lm.hc_attn = &stg->m_hc_attn;
            lm.norm_emb = stg->m_norm_emb, lm.norm_hid = stg->m_norm_hid, lm.k_norm = stg->m_k_norm, lm.ik_norm = stg->m_ixk_norm;
            lm.pools = &stg->mp, lm.slots = stg->d_mslots, lm.slot = req, lm.joint_norm = stg->sc.mtp_joint_norm;
            lm.hilo = mb == 2 ? -1 : 1;
            lm.pend_row = stg->d_pend + static_cast<size_t>(req) * static_cast<size_t>(stg->pend_stride()) * stg->D.HCH;
            lm.commit = [](const gpu::PfHchView&, int) {};
            r.hch.mtp_batch = &lm;
          }
          lead[k].push_back(std::move(r));
          per.push_back(&lead[k]);
        }
        internal::run_hch_prefill_tpep(stages, per, s4_drained, pipeline->tp_ep_host_link());
        VX_CK(cudaSetDevice(prepared_device));
      } else if (hybrid) {
        std::vector<gpu::Engine::Impl*> stages;
        std::vector<std::vector<gpu::PfRequest>> lead(pipeline->n_stages() - 1);
        std::vector<gpu::PfMtpBatch> lead_mb(pipeline->n_stages() - 1);
        std::vector<std::vector<gpu::PfRequest>*> per;
        for (size_t k = 0; k < pipeline->n_stages(); ++k) {
          stages.push_back(&pipeline->stage(k).impl());
          if (k + 1 == pipeline->n_stages()) {
            per.push_back(&inputs);  // last stage / last rank of terminal group: logits & MTP controller commit
            break;
          }
          gpu::PfRequest r;
          r.req = base_req, r.tokens = tokens, r.vision_spans = vision_spans;
          r.total_prompt_tokens = input.total_prompt_tokens;
          r.prompt_token_offset = input.prompt_token_offset;
          const bool in_term_grp = (k >= pipeline->group(pipeline->n_groups() - 1).stage_begin);
          r.all_logits = in_term_grp && (all != nullptr);
          r.hch.d2_taps_needed = in_term_grp && input.hch.d2_taps_needed;
          r.hch.d2_tap_attn_mix = input.hch.d2_tap_attn_mix;
          r.hch.d2_tap_layers = input.hch.d2_tap_layers;
          if (term_tpep && in_term_grp && mb && m_tp_active &&
              k < controller_stages.size() && controller_stages[k] && controller_stages[k]->m_tp_active) {
            auto* stg = controller_stages[k];
            auto& lm = lead_mb[k];
            lm.fc_e = &stg->m_fc_e, lm.fc_h = &stg->m_fc_h, lm.k = &stg->m_k, lm.v = &stg->m_v, lm.ik = &stg->m_ixk, lm.hc_attn = &stg->m_hc_attn;
            lm.norm_emb = stg->m_norm_emb, lm.norm_hid = stg->m_norm_hid, lm.k_norm = stg->m_k_norm, lm.ik_norm = stg->m_ixk_norm;
            lm.pools = &stg->mp, lm.slots = stg->d_mslots, lm.slot = req, lm.joint_norm = stg->sc.mtp_joint_norm;
            lm.hilo = mb == 2 ? -1 : 1;
            lm.pend_row = stg->d_pend + static_cast<size_t>(req) * static_cast<size_t>(stg->pend_stride()) * stg->D.HCH;
            lm.commit = [](const gpu::PfHchView&, int) {};
            r.hch.mtp_batch = &lm;
          }
          lead[k].push_back(std::move(r));
          per.push_back(&lead[k]);
        }
        std::vector<internal::HybridPrefillGroup> hgroups;
        hgroups.reserve(pipeline->n_groups());
        for (size_t gi = 0; gi < pipeline->n_groups(); ++gi) {
          const auto& grp = pipeline->group(gi);
          hgroups.push_back({grp.stage_begin, grp.stage_end, grp.is_tp_ep() && pipeline->group_tp_ep_host_link(gi)});
        }
        internal::run_hch_prefill_hybrid(stages, hgroups, per, s4_drained);
        VX_CK(cudaSetDevice(prepared_device));
      } else if (pp) {
        std::vector<gpu::Engine::Impl*> stages;
        std::vector<std::vector<gpu::PfRequest>> lead(pipeline->n_stages() - 1);
        std::vector<std::vector<gpu::PfRequest>*> per;
        for (size_t k = 0; k < pipeline->n_stages(); ++k) {
          stages.push_back(&pipeline->stage(k).impl());
          if (k + 1 == pipeline->n_stages()) {
            per.push_back(&inputs);  // the last stage: HCH consumer and logits
            break;
          }
          gpu::PfRequest r;
          r.req = base_req, r.tokens = tokens, r.vision_spans = vision_spans;
          r.total_prompt_tokens = input.total_prompt_tokens;
          r.prompt_token_offset = input.prompt_token_offset;
          lead[k].push_back(std::move(r));
          per.push_back(&lead[k]);
        }
        internal::run_hch_prefill_pp(stages, per, s4_drained);
        (void)pipeline->release_prefill_workspace();
        VX_CK(cudaSetDevice(prepared_device));
      } else {
        internal::run_hch_prefill(*E, inputs, s4_drained);
      }
      // S4 finish has joined its producer and reader events. Also join S2's actual
      // stream before publishing target GDN/QSA/PLE/EOS and MTP state together.
      VX_CK(cudaStreamSynchronize(st));
      if (dflash2_sess && (!input.hch.d2_taps_needed || d2_tapped_rows != tokens.size())) {
        dflash2::invalidate_req(dflash2_sess, req);
      }
      if (side_pool) side_reset_req(req);
      if (!s4_drained || consumed != tokens.size() || base.pos != q.pos || base.hist != q.hist ||
          (mtp && q.n_mtp + static_cast<int>(q.pend.size()) != q.pos))
        fail("spec: prefill ended before target/MTP state converged");
      int last_eos = -1;
      for (size_t i = 0; i < q.hist.size(); ++i) if (q.hist[i] == E->eos) last_eos = static_cast<int>(i);
      if (base.last_eos != last_eos) fail("spec: prefill EOS state mismatch");
      if (input.logits.empty()) fail("spec: prefill did not produce final logits");
      std::vector<float> last = input.logits.back();
      if (all) *all = std::move(input.logits);
      if (has_lang_guard_host() && req >= 0 && static_cast<size_t>(req) < h_lang_slot_on.size() &&
          h_lang_slot_on[static_cast<size_t>(req)] != 0) {
        const int32_t gcode = h_lang_slot_on[static_cast<size_t>(req)];
        apply_lang_guard_logits(last.data(), last.size(), h_lang_ban_bits, h_lang_soft_bits, gcode);
        if (all) {
          for (auto& row_z : *all) apply_lang_guard_logits(row_z.data(), row_z.size(), h_lang_ban_bits, h_lang_soft_bits, gcode);
        }
      }
      static const bool logit_hash = [] { const char* s = std::getenv("VX_PF_LOGIT_HASH"); return s && std::atoi(s) > 0; }();
      if (logit_hash) {  // bit comparison of the S4 producers (one card / pipelined): FNV-1a over the last row's logits
        uint64_t h = 1469598103934665603ull;
        for (const float x : last) {
          uint32_t u;
          std::memcpy(&u, &x, 4);
          h = (h ^ u) * 1099511628211ull;
        }
        std::fprintf(stderr, "prefill logits: %zu tokens, %s, argmax %d, fnv1a %016llx\n", tokens.size(),
                     tpep ? "tp_ep S4" : (hybrid ? "hybrid S4" : (pp ? "pipelined S4" : "S4")),
                     static_cast<int>(std::max_element(last.begin(), last.end()) - last.begin()), static_cast<unsigned long long>(h));
      }
      if (!vision_spans.empty()) {
        const int32_t md = E->slot_rope_delta_of(base_req);
        if (mtp) set_mtp_rope_delta(req, md);
        if (pp) {
          for (auto* stage : controller_stages) {
            if (stage && stage != this && stage->mtp) stage->set_mtp_rope_delta(req, md);
          }
        }
      }
      if (pp) {
        for (size_t k = 0; k + 1 < pipeline->n_stages(); ++k) {
          const auto& sb = pipeline->stage(k).impl().reqs.at(static_cast<size_t>(base_req));
          if (sb.pos != q.pos || sb.hist != q.hist) fail("spec: pipelined prefill left stage {} at {} (target {})", k, sb.pos, q.pos);
        }
        for (auto* stage : controller_stages)  // the attached stages' views of the request, as end_commit_attached keeps them
          if (stage != this) {
            auto& sq = stage->reqs.at(static_cast<size_t>(req));
            sq.hist = q.hist, sq.pos = q.pos;
            if (term_tpep && stage->m_tp_active) { sq.n_mtp = q.n_mtp; sq.pend = q.pend; }
          }
      }
      mtp_state_dump(req);  // VX_S4_MTP_DUMP
      if (pf_prewake_cpu_on() && s3 && !s3->all_vram_static()) s3->open_cpu_window();
      prefill_active = false;
      return last;
    } catch (...) {
      // A failed pass may have changed GDN/QSA/PLE. Never restore only pos/hist.
      if (!s4_drained || cudaStreamSynchronize(st) != cudaSuccess) {
        close_failed = true; closing = true;
        throw;  // no completion ACK and no slot reuse
      }
      if (E->kv_pool.enabled) {
        if (pp && cudaSetDevice(prepared_device) != cudaSuccess) {
          close_failed = true; closing = true;
          throw;
        }
        E->kv_release_slot(base_req);
      }
      if (pp) {
        for (size_t k = 0; k + 1 < pipeline->n_stages(); ++k) {
          auto& se = pipeline->stage(k).impl();
          if (se.kv_pool.enabled) {
            if (cudaSetDevice(se.cfg.device) != cudaSuccess) {
              close_failed = true; closing = true;
              throw;
            }
            se.kv_release_slot(base_req);
          }
        }
        if (cudaSetDevice(prepared_device) != cudaSuccess) {
          close_failed = true; closing = true;
          throw;
        }
      }
      lsa_state.invalidate(st);
      if (pipeline) {
        for (auto* stage : controller_stages) {
          if (stage && stage != this) {
            if (stage->prepared_device >= 0 && cudaSetDevice(stage->prepared_device) == cudaSuccess) {
              stage->lsa_state.invalidate(stage->st);
            } else {
              (void)cudaGetLastError();
            }
            if (req >= 0 && static_cast<size_t>(req) < stage->reqs.size()) {
              stage->reqs[static_cast<size_t>(req)].used = false;
              stage->reqs[static_cast<size_t>(req)].pend.clear();
            }
          }
        }
        (void)cudaSetDevice(prepared_device);
      }
      base.used = false; q.used = false; q.pend.clear(); p0.live = false;
      if (pp)
        for (size_t k = 0; k + 1 < pipeline->n_stages(); ++k) pipeline->stage(k).impl().reqs.at(static_cast<size_t>(base_req)).used = false;
      prefill_active = false;
      throw;
    }
  }

  // ---- prefill: certain chains -------------------------------------------------------------------------------------
  int recommended_short_prefill_cap() const {
    const char* env_short = std::getenv("VX_PF_SHORT_MAX");
    if (env_short && *env_short) return std::max(0, std::atoi(env_short));
    if (sc.pf_short_max >= 0) return sc.pf_short_max;
    const bool s4_available = ((!pipeline || pipeline->n_stages() == 1) && s4_prefill_enabled()) ||
                              pp_prefill_enabled() || tpep_prefill_enabled() || hybrid_prefill_enabled();
    if (!s4_available) return 256;

    std::vector<offload::MoeStage*> stages;
    if (pipeline && !controller_stages.empty()) {
      for (auto* stg : controller_stages)
        if (stg && stg->s3) stages.push_back(stg->s3);
    } else if (s3) {
      stages.push_back(s3);
    }
    if (stages.empty()) return 256;

    bool any_offload = false;
    double tot_exp_gb = 0.0, tot_vram_gb = 0.0, sum_win_ms = 0.0;
    for (auto* ms : stages) {
      const offload::SsdRegime reg = ms->regime();
      if (reg.tier && reg.ssd_only > 0.01) return 32;
      if (!ms->all_vram_static()) any_offload = true;
      tot_exp_gb += std::max(0.0, reg.expert_gb);
      tot_vram_gb += std::max(0.0, reg.vram_gb);
      sum_win_ms += std::max(0.0, ms->pred_win_ms());
    }
    const double vram_res = tot_exp_gb > 0.0 ? std::clamp(tot_vram_gb / tot_exp_gb, 0.0, 1.0) : 1.0;
    if (!any_offload || vram_res >= 0.98) return 256;

    const int step_rows = std::max(1, mtp ? std::min(Rw, Rm) : Rw);
    const int n_exp = std::max(1, D.n_expert);
    const int top_k = std::max(1, D.n_used);
    const double p_miss_one = std::clamp(1.0 - static_cast<double>(top_k) / static_cast<double>(n_exp), 0.0, 1.0);
    const double u_spec = std::max(1.0, static_cast<double>(n_exp) * (1.0 - std::pow(p_miss_one, 4.0)));
    const double u_step = std::max(1.0, static_cast<double>(n_exp) * (1.0 - std::pow(p_miss_one, static_cast<double>(step_rows))));
    const double win_ms = std::max(8.0, sum_win_ms);
    const double step_ms = (u_step / u_spec) * win_ms;
    const double f_ms = 800.0 + (1.0 - vram_res) * 5600.0;
    const double raw_tokens = (f_ms / std::max(1.0, step_ms)) * static_cast<double>(step_rows);
    return std::clamp(8 * static_cast<int>(std::lround(raw_tokens / 8.0)), 32, 256);
  }

  std::vector<float> prefill(int req, const std::vector<int32_t>& tokens, std::vector<std::vector<float>>* all = nullptr,
                             PrefillRoute route = PrefillRoute::Existing,
                             const std::vector<vision::VisionSpan>& vision_spans = {},
                             size_t total_prompt_tokens = 0, size_t prompt_token_offset = 0) {
    struct PrefillStageGuard {
      Impl& self;
      explicit PrefillStageGuard(Impl& s) : self(s) { self.dflash2_in_prefill = true; set(true); }
      ~PrefillStageGuard() { self.dflash2_in_prefill = false; set(false); }
      void set(bool on) {
        if (self.pipeline && !self.controller_stages.empty()) {
          for (auto* stg : self.controller_stages)
            if (stg && stg->s3) stg->s3->set_prefill_window(on);
        } else if (self.s3) {
          self.s3->set_prefill_window(on);
        }
      }
    } pf_stage_guard(*this);
    const bool tpep_s4 = tpep_prefill_enabled();
    const bool hybrid_s4 = hybrid_prefill_enabled();
    const bool s4_available = ((!pipeline || pipeline->n_stages() == 1) && s4_prefill_enabled()) ||
                              pp_prefill_enabled() || tpep_s4 || hybrid_s4;
    static const bool d2_s4_env = [] {
      const char* s = std::getenv("VX_DFLASH2_S4_PREFILL");
      return !s || !*s || std::atoi(s) != 0;
    }();
    const bool d2_s4_ok = (!dflash2_sess) ||
                          (d2_s4_env && !dflash2::tap_dump_enabled() &&
                           (!pipeline || pipeline->n_stages() == 1 || pipeline->is_tp_ep()));
    if (!vision_spans.empty()) {
      if (!s4_available || !E->cfg.prefill_allowed)
        fail_resource(req, "spec: multimodal vision prefill requires S4 prefill to be enabled");
      return prefill_hch(req, tokens, all, d2_s4_ok, vision_spans, total_prompt_tokens, prompt_token_offset);
    }
    switch (route) {
      case PrefillRoute::Existing:
        if (s4_available) {
          if (tpep_s4 || hybrid_s4) {
            const char* env_tp_short = std::getenv("VX_PF_TPEP_SHORT_MAX");
            const int tp_short_max = (env_tp_short && *env_tp_short) ? std::max(0, std::atoi(env_tp_short)) : 256;
            const bool use_short_tp = !all && E->cfg.sel.mode == Mode::Default && !E->cfg.sel.require_batch_invariance &&
                                      static_cast<int>(tokens.size()) <= tp_short_max;
            if (!use_short_tp && d2_s4_ok) return prefill_hch(req, tokens, all, true, {}, total_prompt_tokens, prompt_token_offset);
            break;
          }
          const bool s3_short_ok = s3 && (pf_short_keep_ws_on() ? (!s3->all_vram_static() || s3->ws_lend_enabled() || rq(req).pos > 0)
                                                                : !s3->all_vram_static());
          bool pp_short_ok = false;
          if (pipeline != nullptr) {
            if (rq(req).pos > 0) pp_short_ok = true;
            else {
              for (auto* stg : controller_stages) {
                if (stg && stg->s3 && (pf_short_keep_ws_on() ? (!stg->s3->all_vram_static() || stg->s3->ws_lend_enabled())
                                                             : !stg->s3->all_vram_static())) {
                  pp_short_ok = true;
                  break;
                }
              }
            }
          }
          const char* env_short = std::getenv("VX_PF_SHORT_MAX");
          const char* auto_cap = std::getenv("VX_AUTO_PF_SHORT_CAP");
          const bool auto_short_off = !(env_short && *env_short) && sc.pf_short_max < 0 &&
                                      ((auto_cap && auto_cap[0] == '0') || (E && E->cfg.sel.verify));
          const int short_limit = auto_short_off ? 32 : recommended_short_prefill_cap();
          const bool use_short_chain = !all && E->cfg.sel.mode == Mode::Default && !E->cfg.sel.require_batch_invariance &&
                                       (s3_short_ok || pp_short_ok) &&
                                       static_cast<int>(tokens.size()) <= short_limit;
          if (!use_short_chain && d2_s4_ok) return prefill_hch(req, tokens, all, true, {}, total_prompt_tokens, prompt_token_offset);
        }
        break;
      case PrefillRoute::CertainChain: break;
      case PrefillRoute::S4:
        if (!s4_available || !E->cfg.prefill_allowed) fail_resource(req, "spec: explicit S4 prefill route is unavailable");
        return prefill_hch(req, tokens, all, d2_s4_ok, {}, total_prompt_tokens, prompt_token_offset);
      default: fail_request(req, "spec: invalid prefill route");
    }
    SReq& q = rq(req);
    // Check that the whole feed fits the context and the vocabulary (no chunk commits before a later one is refused)
    if (q.pos + tokens.size() > static_cast<size_t>(E->cfg.max_context))
      fail_request(req, "spec: prefill of {} tokens at {} passes the context ({})", tokens.size(), q.pos, E->cfg.max_context);
    const int eff_v = target_valid_vocab > 0 ? target_valid_vocab : D.vocab;
    for (int32_t t : tokens)
      if (t < 0 || t >= eff_v) fail_request(req, "spec: prefill token {} outside the vocabulary ({})", t, eff_v);
    if (!tokens.empty()) {
      if (token_recycle_active()) token_recycle_.ingest_prompt(tokens.data(), tokens.size());
      if (pipeline && pw_overlap()) pw_require_idle();
      drop_pass0();
      if (mtp && !q.pend.empty()) {
        continue_slot(req, tokens.front());
        run_true_steps({req}, false, {});
      }
    }
    std::vector<float> last;
    size_t i = 0;
    while (i < tokens.size()) {
      const int max_k = mtp ? std::max(1, std::min(Rw, Rm)) : Rw;
      const int k = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_k), tokens.size() - i));
      const int C = q.pos;
      std::vector<WRow> rows(static_cast<size_t>(k));
      const auto tok = [&](int p) { return p < C ? tok_at(q, p) : tokens[i + static_cast<size_t>(p - C)]; };
      for (int j = 0; j < k; ++j) {
        WRow& w = rows[static_cast<size_t>(j)];
        w.req = req;
        w.pos = C + j;
        w.parent = j - 1;
        w.token = tokens[i + static_cast<size_t>(j)];
        w.cert = true;
        w.want = j == k - 1;
        w.base = C;
        for (int a = 0; a <= j; ++a) w.anc.push_back(a);
        w.ngram = ngram_of(w.pos, tok);
      }
      const int R = bucket_for(buckets, k);
      fill_main(rows, {{0, k, k, req}}, R, 4 * k);
      if (dflash2_sess) dflash2::on_window_disarm(dflash2_sess, false, false);
      double ms = 0;
      launch_main(R, k, &ms);
      wstats.windows++, wstats.rows += k, wstats.ms += ms;
      const bool final_chunk = i + static_cast<size_t>(k) == tokens.size();
      if (all || final_chunk) ensure_main_logits();
      if (all)  // every position's logits (teacher-forced comparison)
        for (int j = 0; j < k; ++j) {
          all->emplace_back(static_cast<size_t>(D.vocab));
          VX_CK(cudaMemcpy(all->back().data(), logits + static_cast<size_t>(j) * D.vocab, sizeof(float) * D.vocab, cudaMemcpyDeviceToHost));
        }
      // MTP true steps for the chunk's positions whose next token is known; the last prompt position waits
      if (final_chunk) {  // before the MTP passes reuse the logits buffer
        last.resize(static_cast<size_t>(D.vocab));
        VX_CK(cudaMemcpy(last.data(), logits + static_cast<size_t>(k - 1) * D.vocab, sizeof(float) * D.vocab, cudaMemcpyDeviceToHost));
      }
      if (pipeline) {
        internal::AcceptedPath accepted;
        accepted.base_req = q.base_req;
        for (int j = 0; j < k; ++j) accepted.rows.push_back(j);
        // This is a certain prefill, so no draft pass 0 is launched here. The
        // final pending HCH remains unknown; a following chunk resolves it.
        accepted.next_token = 0;
        struct SideD2hGuard {
          Impl* self;
          bool active = false;
          ~SideD2hGuard() {
            if (!active) return;
            try { self->side_wait_d2h(); } catch (...) {}
          }
        } side_d2h_guard{this, false};
        if (side_pool) {
          std::vector<int> srows(static_cast<size_t>(k)), spos(static_cast<size_t>(k));
          std::vector<int32_t> stoks(static_cast<size_t>(k));
          for (int j = 0; j < k; ++j) {
            srows[static_cast<size_t>(j)] = j;
            spos[static_cast<size_t>(j)] = C + j;
            stoks[static_cast<size_t>(j)] = tokens[i + static_cast<size_t>(j)];
          }
          side_record_commit(req, E->hyper, srows, spos, stoks, /*is_prefill_chunk=*/true);
          side_d2h_guard.active = true;
        }
        if (dflash2_sess && dflash2_tap_buf) {
          std::vector<int> dpos(static_cast<size_t>(k));
          for (int j = 0; j < k; ++j) dpos[static_cast<size_t>(j)] = C + j;
          dflash2::on_commit(dflash2_sess, req, dflash2_tap_buf, nullptr, dpos.data(),
                             tokens.data() + i, k, /*is_prefill=*/true, st);
        } else if (dflash2_sess) {
          dflash2::invalidate_req(dflash2_sess, req);
        }
        commit_pipeline({accepted}, false);
        if (side_d2h_guard.active) {
          side_d2h_guard.active = false;
          side_wait_d2h();
        }
        if (mtp) {
          if (!final_chunk) continue_slot(req, tokens[i + static_cast<size_t>(k)]);
          if (route == PrefillRoute::Existing && mtp_prefix_supported()) {
            const bool prev_pf = prefill_active;
            prefill_active = true;
            try {
              run_true_steps({req}, true, {}, {}, MtpStepKind::PrefixCacheOnly);
            } catch (...) {
              prefill_active = prev_pf;
              throw;
            }
            prefill_active = prev_pf;
          } else {
            run_true_steps({req}, true, {});
          }
        }
        i += static_cast<size_t>(k);
        continue;
      }
      if (mtp) {
        for (int j = 0; j < k; ++j) {
          const int pos = C + j;
          const bool next_known = !(final_chunk && j == k - 1);
          const int prow = static_cast<int>(q.pend.size());
          if (prow >= pend_stride()) fail("spec: too many pending MTP steps");
          VX_CK(cudaMemcpyAsync(d_pend + (static_cast<size_t>(req) * static_cast<size_t>(pend_stride()) + prow) * D.HCH, hyper + static_cast<size_t>(j) * D.HCH,
                                sizeof(float) * D.HCH, cudaMemcpyDeviceToDevice, st));
          q.pend.push_back({pos, next_known ? tok(pos + 1) : -1, prow});
        }
      }
      if (dflash2_sess && dflash2_tap_buf) {
        std::vector<int> dpos(static_cast<size_t>(k));
        for (int j = 0; j < k; ++j) dpos[static_cast<size_t>(j)] = C + j;
        dflash2::on_commit(dflash2_sess, req, dflash2_tap_buf, nullptr, dpos.data(),
                           tokens.data() + i, k, /*is_prefill=*/true, st);
      } else if (dflash2_sess) {
        dflash2::invalidate_req(dflash2_sess, req);
      }
      for (int j = 0; j < k; ++j) q.hist.push_back(tokens[i + static_cast<size_t>(j)]);
      q.pos += k;
      if (mtp) {
        if (route == PrefillRoute::Existing && mtp_prefix_supported()) {
          const bool prev_pf = prefill_active;
          prefill_active = true;
          try {
            run_true_steps({req}, /*keep_last_unknown=*/true, {}, {}, MtpStepKind::PrefixCacheOnly);
          } catch (...) {
            prefill_active = prev_pf;
            throw;
          }
          prefill_active = prev_pf;
        } else {
          run_true_steps({req}, /*keep_last_unknown=*/true, {});
        }
      }
      i += static_cast<size_t>(k);
    }
    if (pf_prewake_cpu_on() && s3 && !s3->all_vram_static()) s3->open_cpu_window();
    return last;
  }

  // MTP certain rows for the pending true steps of `rs` whose next token is known (all of them, after a commit; all
  // but the last unknown one after a prefill), batched over requests in passes of at most Rmtp rows. The last step of
  // each request keeps its multi-stream output in the request's root slot (the parent of the next tree's depth-1
  // nodes), and its drafter output - the root's q - is saved: top-k, and the full logits row when want_z[i].
  struct RootQ {
    std::vector<int32_t> tok;
    std::vector<float> p;
    std::vector<float> z;
    bool dmtp_hid_staged = false;  // DMTP: post-norm Native MTP head input `mixed` staged asynchronously
    bool ok = false;
  };
  std::vector<RootQ> run_true_steps(const std::vector<int>& rs, bool keep_last_unknown, const std::vector<uint8_t>& want_z,
                                    const std::vector<int32_t>& dev_slot = {}, MtpStepKind requested = MtpStepKind::Full) {
    // Decide before fill: route reservation, graph choice and output handling must describe the same pass.
    // Only explicit HCH / prefix-only callers request PrefixCacheOnly; even empty-output generic true steps stay Full.
    const bool hch_request = requested == MtpStepKind::PrefixCacheOnly;
    bool any_want = false;
    for (uint8_t w : want_z) if (w) { any_want = true; break; }
    for (int32_t d : dev_slot) if (d >= 0) { any_want = true; break; }
    const bool dump_mtp_hid = dflash2_sess && dflash2::mtp_hid_dump_enabled();
    const bool prefix = hch_request && mtp_prefix_supported() && !any_want &&
                        (!prefill_active || keep_last_unknown) && !dump_mtp_hid;
    const MtpStepKind actual = prefix ? MtpStepKind::PrefixCacheOnly : MtpStepKind::Full;
    const int K = std::max(1, sc.draft_topk);
    std::vector<RootQ> out(rs.size());
    std::vector<std::vector<PendTrue>> todo(rs.size());
    for (size_t i = 0; i < rs.size(); ++i) {
      SReq& q = rq(rs[i]);
      for (const auto& p : q.pend)
        if (p.token >= 0) todo[i].push_back(p);
      if (!keep_last_unknown && !q.pend.empty() && q.pend.back().token < 0) fail("spec: a true step without its next token");
    }
    std::vector<size_t> at(rs.size(), 0);
    for (;;) {
      std::vector<WRow> rows;
      std::vector<WReq> wr;
      std::vector<std::pair<size_t, int>> taken;  // (request index, last row of it in this pass)
      for (size_t i = 0; i < rs.size(); ++i) {
        const int room = Rmtp - static_cast<int>(rows.size());
        const int k = std::min(room, static_cast<int>(todo[i].size() - at[i]));
        if (k <= 0) continue;
        SReq& q = rq(rs[i]);
        const int first = static_cast<int>(rows.size());
        for (int j = 0; j < k; ++j) {
          const PendTrue& p = todo[i][at[i] + static_cast<size_t>(j)];
          if (p.pos != q.n_mtp + j) fail("spec: MTP true step at {} after {} committed steps", p.pos, q.n_mtp + j);
          WRow w;
          w.req = rs[i];
          w.pos = p.pos;
          w.parent = j > 0 ? first + j - 1 : -1;
          w.token = p.token;
          w.cert = true;
          w.base = q.n_mtp;
          for (int a = 0; a <= j; ++a) w.anc.push_back(first + a);
          w.src = d_pend + (static_cast<size_t>(rs[i]) * static_cast<size_t>(pend_stride()) + p.row) * D.HCH;
          rows.push_back(std::move(w));
        }
        rows.back().oslot = root_slot(rs[i]);
        wr.push_back({first, k, k, rs[i]});
        taken.push_back({i, first + k - 1});
        at[i] += static_cast<size_t>(k);
      }
      if (rows.empty()) break;
      const int R = bucket_for(mbuckets, static_cast<int>(rows.size()));
      fill_mtp_all(rows, wr, R, 4 * static_cast<int>(rows.size()), actual);
      double ms = 0;
      launch_mtp_all(prefix, R, &ms);
      draft_ms_sum += ms;  // prefix work remains in the existing timing ledger
      if (dump_mtp_hid && mixed && D.H > 0 && !rows.empty()) {
        std::vector<int> mreqs(rows.size());
        std::vector<int> mpos(rows.size());
        for (size_t ri = 0; ri < rows.size(); ++ri) {
          mreqs[ri] = rows[ri].req;
          mpos[ri] = rows[ri].pos;
        }
        dflash2::on_mtp_hid_rows(dflash2_sess, mreqs.data(), mpos.data(), mixed,
                                 static_cast<int>(rows.size()), D.H, st);
      }
      if (hch_request && prefill_active) {  // successful graph completion; not capture, pass-0, or the final request verdict
        const int cls = cur_short ? 0 : cur_long ? 2 : 1;
        auto& work = prefix ? wstats.mtp_hch_prefix : wstats.mtp_hch_full;
        ++work.graphs[cls];
        work.rows[cls] += static_cast<uint64_t>(rows.size());
        work.bucket_rows[cls] += static_cast<uint64_t>(R);
        work.ms += ms;
      }
      for (const auto& [i, row] : taken) {
        SReq& q = rq(rs[i]);
        for (const auto& w : wr)
          if (w.req == rs[i]) q.n_mtp += w.count;
        if (prefix || at[i] < todo[i].size()) continue;  // prefix has no RootQ; committed state above is still advanced
        RootQ& r = out[i];
        r.tok.assign(h_topk_tok + row * K, h_topk_tok + (row + 1) * K);
        r.p.assign(h_topk_p + row * K, h_topk_p + (row + 1) * K);
        if (dflash2_sess && dflash2::is_dmtp(dflash2_sess) && mixed && D.H > 0) {
          if (rs.size() == 1 && rs[i] == 0) {
            r.dmtp_hid_staged = dflash2::capture_dmtp_hidden(dflash2_sess, rs[i], mixed + static_cast<size_t>(row) * D.H, D.H, st);
          } else if (rs[i] >= 0 && rs[i] < dflash2::dmtp_max_batch_slots(dflash2_sess)) {
            r.dmtp_hid_staged = dflash2::capture_dmtp_hidden_slot(dflash2_sess, rs[i], mixed + static_cast<size_t>(row) * D.H, D.H, st);
          }
        }
        if (i < want_z.size() && want_z[i]) {
          ensure_mtp_logits(true);
          r.z.resize(static_cast<size_t>(D.vocab));
          VX_CK(cudaMemcpy(r.z.data(), logits + static_cast<size_t>(row) * D.vocab, sizeof(float) * D.vocab, cudaMemcpyDeviceToHost));
        }
        if (i < dev_slot.size() && dev_slot[i] >= 0) {  // device sampler: the root's drafter row stays on the device as q'
          ensure_mtp_logits();
          VX_CK(cudaMemcpyAsync(ds_qrows + static_cast<size_t>(dev_slot[i]) * D.vocab, logits + static_cast<size_t>(row) * D.vocab,
                                sizeof(float) * D.vocab, cudaMemcpyDeviceToDevice, st));
        }
        r.ok = true;
      }
    }
    for (size_t i = 0; i < rs.size(); ++i) {
      SReq& q = rq(rs[i]);
      std::vector<PendTrue> keep;
      for (const auto& p : q.pend)
        if (p.token < 0) keep.push_back({p.pos, -1, 0});
      if (!keep.empty()) {  // move the waiting hidden row to row 0
        const auto& old = q.pend.back();
        if (old.row != 0) {
          if (m_tp_active && pipeline && controller_stages.size() > 1) {
            struct DevRestore {
              int dev;
              ~DevRestore() { if (dev >= 0) (void)cudaSetDevice(dev); }
            } dev_restore{prepared_device};
            for (size_t k = pipeline->tp_begin(); k < controller_stages.size(); ++k) {
              auto* stg = controller_stages[k];
              if (!stg || !stg->m_tp_active) continue;
              VX_CK(cudaSetDevice(stg->prepared_device));
              VX_CK(cudaMemcpyAsync(stg->d_pend + static_cast<size_t>(rs[i]) * static_cast<size_t>(stg->pend_stride()) * stg->D.HCH,
                                    stg->d_pend + (static_cast<size_t>(rs[i]) * static_cast<size_t>(stg->pend_stride()) + old.row) * stg->D.HCH,
                                    sizeof(float) * stg->D.HCH, cudaMemcpyDeviceToDevice, stg->st));
              if (!vx_commit_fuse_on()) VX_CK(cudaStreamSynchronize(stg->st));
            }
          } else {
            VX_CK(cudaMemcpyAsync(d_pend + static_cast<size_t>(rs[i]) * static_cast<size_t>(pend_stride()) * D.HCH,
                                  d_pend + (static_cast<size_t>(rs[i]) * static_cast<size_t>(pend_stride()) + old.row) * D.HCH, sizeof(float) * D.HCH,
                                  cudaMemcpyDeviceToDevice, st));
            if (!vx_commit_fuse_on()) VX_CK(cudaStreamSynchronize(st));
          }
        }
      }
      q.pend = keep;
    }
    return out;
  }
  // pass 0 of the next window issued at commit time (Pass0 above). One pass only (rows <= Rmtp), else no.
  void issue_pass0(const std::vector<int>& rs, const std::vector<int32_t>& roots) {
    if (dflash2_sess && dflash2::mtp_hid_dump_enabled()) return;
    if (standalone_dflash2_active()) return;
    std::vector<WRow> rows;
    std::vector<WReq> wr;
    Pass0 p;
    for (size_t i = 0; i < rs.size(); ++i) {
      const SReq& q = rq(rs[i]);
      if (q.pend.empty() || q.pend.back().token >= 0 || q.pend.back().pos != q.pos - 1) return;
      const int k = static_cast<int>(q.pend.size()), first = static_cast<int>(rows.size());
      if (first + k > Rmtp) return;
      for (int j = 0; j < k; ++j) {
        const PendTrue& e = q.pend[static_cast<size_t>(j)];
        if (e.pos != q.n_mtp + j) return;
        WRow w;
        w.req = rs[i];
        w.pos = e.pos;
        w.parent = j > 0 ? first + j - 1 : -1;
        w.token = j + 1 < k ? e.token : roots[i];
        w.cert = j + 1 < k;
        if (!w.cert) w.slot = root_slot(rs[i]);  // the speculative last step: K/V, raw key, pooled key into scratch
        w.base = q.n_mtp;
        for (int a = 0; a <= j; ++a) w.anc.push_back(first + a);
        w.src = d_pend + (static_cast<size_t>(rs[i]) * static_cast<size_t>(pend_stride()) + e.row) * D.HCH;
        rows.push_back(std::move(w));
      }
      rows.back().oslot = root_slot(rs[i]);
      wr.push_back({first, k, k - 1, rs[i]});
      p.e.push_back({rs[i], roots[i], first + k - 1, q.pend.back().pos});
    }
    if (rows.empty()) return;
    const int R = bucket_for(mbuckets, static_cast<int>(rows.size()));
    fill_mtp_all(rows, wr, R, 4 * static_cast<int>(rows.size()), MtpStepKind::Full);
    launch_mtp_all(false, R, nullptr, /*async_only=*/true);
    // the certain steps are done (stream order keeps them ahead of anything later); the last one waits as before
    for (size_t i = 0; i < rs.size(); ++i) {
      SReq& q = rq(rs[i]);
      q.n_mtp += static_cast<int>(q.pend.size()) - 1;
      const PendTrue last = q.pend.back();
      q.pend = {last};
    }
    p.live = true;
    p0 = std::move(p);
  }
  // draft()'s pass 0 from the issued one, per request (same root, nothing ran in between): its q, and the speculative
  // step committed into the MTP pools. taken[i] = 1 for the requests served here.
  void collect_pass0(const std::vector<int>& rs, const std::vector<int32_t>& roots, const std::vector<uint8_t>& want_z,
                     const std::vector<int32_t>& dev_slot, std::vector<RootQ>& out, std::vector<uint8_t>& taken) {
    out.assign(rs.size(), {});
    taken.assign(rs.size(), 0);
    if (!p0.live) return;
    account_pass0_time();
    const int K = std::max(1, sc.draft_topk);
    int nq = 0;
    for (size_t i = 0; i < rs.size(); ++i) {
      const Pass0Req* e = nullptr;
      for (const auto& x : p0.e)
        if (x.req == rs[i] && x.root == roots[i]) e = &x;
      SReq& q = rq(rs[i]);
      if (!e || q.pend.size() != 1 || q.pend.back().pos != e->pos || q.n_mtp != e->pos) continue;
      const int row = e->row;
      RootQ& r = out[i];
      r.tok.assign(h_topk_tok + row * K, h_topk_tok + (row + 1) * K);
      r.p.assign(h_topk_p + row * K, h_topk_p + (row + 1) * K);
      if (dflash2_sess && dflash2::is_dmtp(dflash2_sess) && mixed && D.H > 0) {
        if (rs.size() == 1 && rs[i] == 0) {
          r.dmtp_hid_staged = dflash2::capture_dmtp_hidden(dflash2_sess, rs[i], mixed + static_cast<size_t>(row) * D.H, D.H, st);
        } else if (rs[i] >= 0 && rs[i] < dflash2::dmtp_max_batch_slots(dflash2_sess)) {
          r.dmtp_hid_staged = dflash2::capture_dmtp_hidden_slot(dflash2_sess, rs[i], mixed + static_cast<size_t>(row) * D.H, D.H, st);
        }
      }
      if (i < want_z.size() && want_z[i]) {
        ensure_mtp_logits(true);
        r.z.resize(static_cast<size_t>(D.vocab));
        VX_CK(cudaMemcpy(r.z.data(), logits + static_cast<size_t>(row) * D.vocab, sizeof(float) * D.vocab, cudaMemcpyDeviceToHost));
      }
      if (i < dev_slot.size() && dev_slot[i] >= 0) {
        ensure_mtp_logits();
        VX_CK(cudaMemcpyAsync(ds_qrows + static_cast<size_t>(dev_slot[i]) * D.vocab, logits + static_cast<size_t>(row) * D.vocab,
                              sizeof(float) * D.vocab, cudaMemcpyDeviceToDevice, st));
      }
      r.ok = true;
      if (!(vx_commit_fuse_on() && h_p0_creq && d_p0_creq && h_p0_cent && d_p0_cent)) {
        sync_inflight_tp_commit();
      }
      sd::CommitReq* hc_r = (vx_commit_fuse_on() && h_p0_creq) ? h_p0_creq : h_creq;
      sd::CommitEntry* hc_e = (vx_commit_fuse_on() && h_p0_cent) ? h_p0_cent : h_cent;
      hc_r[nq] = {rs[i], 1, nq, 0};
      hc_e[nq] = {root_slot(rs[i]), e->pos};
      ++nq;
      taken[i] = 1;
      q.n_mtp += 1;
      q.pend.clear();
    }
    if (nq > 0) {  // the speculative steps' K/V, pooled keys and ring entries into the MTP pools (as a certain row writes them)
      const bool use_p0_buf = vx_commit_fuse_on() && h_p0_creq && d_p0_creq && h_p0_cent && d_p0_cent;
      const sd::CommitReq* src_r = use_p0_buf ? h_p0_creq : h_creq;
      const sd::CommitEntry* src_e = use_p0_buf ? h_p0_cent : h_cent;
      if (m_tp_active && pipeline && controller_stages.size() > 1) {
        pipeline->tp_run([&](size_t k) {
          Impl* stg = controller_stages[k];
          VX_CK(cudaSetDevice(stg->prepared_device));
          const bool sb = vx_commit_fuse_on() && stg->h_p0_creq && stg->d_p0_creq && stg->h_p0_cent && stg->d_p0_cent;
          sd::CommitReq* hr = sb ? stg->h_p0_creq : stg->h_creq;
          sd::CommitEntry* he = sb ? stg->h_p0_cent : stg->h_cent;
          sd::CommitReq* dr = sb ? stg->d_p0_creq : stg->d_creq;
          sd::CommitEntry* de = sb ? stg->d_p0_cent : stg->d_cent;
          if (stg != this) {
            std::memcpy(hr, src_r, sizeof(sd::CommitReq) * static_cast<size_t>(nq));
            std::memcpy(he, src_e, sizeof(sd::CommitEntry) * static_cast<size_t>(nq));
          }
          VX_CK(cudaMemcpyAsync(dr, hr, sizeof(sd::CommitReq) * static_cast<size_t>(nq), cudaMemcpyHostToDevice, stg->st));
          VX_CK(cudaMemcpyAsync(de, he, sizeof(sd::CommitEntry) * static_cast<size_t>(nq), cudaMemcpyHostToDevice, stg->st));
          sd::launch_commit_qsa(dim3(1, nq), stg->st, nq, dr, de, stg->d_mslots, stg->mp, stg->D, stg->mscr);
          stg->ck();
          if (!sb) VX_CK(cudaStreamSynchronize(stg->st));
        });
        VX_CK(cudaSetDevice(prepared_device));
      } else {
        sd::CommitReq* dc_r = use_p0_buf ? d_p0_creq : d_creq;
        sd::CommitEntry* dc_e = use_p0_buf ? d_p0_cent : d_cent;
        VX_CK(cudaMemcpyAsync(dc_r, src_r, sizeof(sd::CommitReq) * nq, cudaMemcpyHostToDevice, st));
        VX_CK(cudaMemcpyAsync(dc_e, src_e, sizeof(sd::CommitEntry) * nq, cudaMemcpyHostToDevice, st));
        sd::launch_commit_qsa(dim3(1, nq), st, nq, dc_r, dc_e, d_mslots, mp, D_full, mscr);
        ck();
        if (!use_p0_buf) VX_CK(cudaStreamSynchronize(st));  // h_creq / h_cent are the main commit's staging too
      }
      ++wstats.pass0_taken;
    }
    p0.live = false;
  }
  int req_index(int req) const { return req; }  // MTP scratch is laid out per engine request slot
  int root_slot(int req) const { return req_index(req) * mslots_per_req; }
  // MTP scratch slot of a drafted node: given when the node first runs a drafter step, so the probe nodes of a
  // best-first tree that never expand take none (slot 0 of a request is its root)
  int node_slot(int req, int node) {
    SReq& q = rq(req);
    if (static_cast<int>(q.mslot.size()) <= node) q.mslot.resize(static_cast<size_t>(node) + 1, -1);
    int32_t& sl = q.mslot[static_cast<size_t>(node)];
    if (sl < 0) {
      if (q.mnext >= mslots_per_req) fail_resource(req, "spec: a drafted tree needs more than {} MTP scratch slots", mslots_per_req);
      sl = q.mnext++;
    }
    return req_index(req) * mslots_per_req + sl;
  }

  // ---- drafting -------------------------------------------------------------------------------------------------------
  std::vector<DraftTree> draft(const std::vector<int>& rs, const std::vector<int32_t>& roots, const std::vector<TreePolicy>& pols,
                               const std::vector<const SamplerConfig*>& cfgs, const std::vector<const SamplerState*>& sts,
                               std::vector<Decider*>& decs) {
    const size_t N = rs.size();
    if (roots.size() != N || pols.size() != N || cfgs.size() != N || sts.size() != N || decs.size() != N)
      fail("spec: draft() input vector size mismatch (reqs={})", N);
    const int eff_v = target_valid_vocab > 0 ? target_valid_vocab : D.vocab;
    for (size_t i = 0; i < N; ++i) {
      if (roots[i] < 0 || roots[i] >= eff_v)
        fail_request(rs[i], "spec: draft root token {} outside vocabulary ({})", roots[i], eff_v);
      for (size_t j = i + 1; j < N; ++j)
        if (rs[i] == rs[j]) fail("spec: request {} duplicated in draft()", rs[i]);
      rq(rs[i]).allow_cross_req_suffix = pols[i].allow_cross_req_suffix;
    }
    std::vector<DraftTree> out(N);
    if (standalone_dflash2_active() && N >= 1) {
      drop_pass0();
      std::vector<dflash2::DraftReq> dreqs;
      std::vector<size_t> dmap;
      dreqs.reserve(N);
      dmap.reserve(N);
      const int max_win_total = std::max(0, std::min(Rm, Rw));
      const int per_req_win = std::max(0, (max_win_total / static_cast<int>(N)) - 1);
      bool any_grammar = false;
      for (size_t i = 0; i < N; ++i) {
        const bool has_gram = (cfgs[i] != nullptr && cfgs[i]->grammar != nullptr && sts[i] != nullptr);
        const bool greedy_unshaped = (cfgs[i] == nullptr || cfgs[i]->greedy()) &&
                                     (!cfgs[i] || (!cfgs[i]->grammar && cfgs[i]->repeat_penalty == 1.f &&
                                                   cfgs[i]->presence_penalty == 0.f && cfgs[i]->frequency_penalty == 0.f &&
                                                   cfgs[i]->dry_multiplier <= 0.f && cfgs[i]->logit_bias.empty()));
        // Standalone DFlash2 emits ProposalMode::Deterministic draft chains, which both verify_tree()
        // and the GPU device sampler verify 100% losslessly at any temperature (T>=0), penalty, or grammar.
        if (pols[i].max_nodes <= 0)
          continue;
        auto& sq = rq(rs[i]);
        const int ctx_room = (E && E->cfg.max_context > 0) ? std::max<int>(0, E->cfg.max_context - 1 - sq.pos) : 15;
        const int cap_base = std::min({static_cast<int>(pols[i].max_nodes), ctx_room, per_req_win});
        const int cap_burst = std::min({std::max(cap_base, static_cast<int>(pols[i].burst_max_nodes)),
                                        (per_req_win >= 15 ? 15 : per_req_win), ctx_room});
        if (cap_base <= 0 && cap_burst <= 0) continue;
        dflash2::DraftReq dr{};
        dr.req = rs[i];
        dr.root_token = roots[i];
        dr.root_pos = sq.pos;
        dr.max_draft = cap_base;
        dr.burst_max_draft = cap_burst;
        dr.hist = sq.hist.empty() ? nullptr : sq.hist.data();
        dr.hist_len = static_cast<int>(sq.hist.size());
        dr.eos_token = E ? E->eos : -1;
        dr.allow_suffix = suffix_draft_active() && !has_gram;
        dr.prose_now = pols[i].prose_now;
        dr.greedy_unshaped = greedy_unshaped;
        dr.has_grammar = has_gram;
        dr.relaxed_now = (cfgs[i] != nullptr && cfgs[i]->relaxed()) &&
                         (!cfgs[i]->relax_domain || pols[i].relax_r > 0.f);
        if (has_gram) any_grammar = true;
        dreqs.push_back(dr);
        dmap.push_back(i);
      }
      if (!dreqs.empty() && dreqs.size() == N) {
        // Pre-DFlash2 ~5 us CPU Suffix Bypass (100% lossless via target verify):
        // Default mode (1) queries ONLY the current request's own history (cross_req=false) so repeated benchmark reps
        // never leak cross-request outputs while true intra-request spans (structured/code/JSON/RAG) bypass DFlash2.
        // Mode 2 (VX_DFLASH2_PRE_SUFFIX=2) opts in to cross-request pre-suffix lookup for template-heavy serving.
        static const int pre_sfx_mode = [] {
          const char* ev = std::getenv("VX_DFLASH2_PRE_SUFFIX");
          if (!ev || !*ev) return 1;
          const int v = std::atoi(ev);
          return v <= 0 ? 0 : (v >= 2 ? 2 : 1);
        }();
        bool bypassed_by_suffix = false;
        if (pre_sfx_mode > 0 && N == 1 && dreqs[0].allow_suffix && !dreqs[0].has_grammar) {
          const size_t i0 = dmap[0];
          auto& sq0 = rq(rs[i0]);
          sq0.allow_cross_req_suffix = pols[i0].allow_cross_req_suffix;
          const int cap_max = std::max(dreqs[0].max_draft, dreqs[0].burst_max_draft);
          if (cap_max >= 4) {
            shared_suffix_pool_.sync_slot_history(rs[i0], sq0.generation, sq0.hist, sq0.allow_cross_req_suffix);
            const bool is_greedy = (cfgs[i0] == nullptr || cfgs[i0]->greedy());
            const int min_m = is_greedy ? 5 : 6;
            const int32_t root_tok = roots[i0];
            const bool allow_cross = (pre_sfx_mode >= 2) && sq0.allow_cross_req_suffix && env_suffix_cross_req();
            const SuffixMatch sm = shared_suffix_pool_.query(
                rs[i0], sq0.generation, sq0.hist, &root_tok, 1,
                cap_max, eff_v, dreqs[0].eos_token, min_m, allow_cross, /*adaptive_len=*/true,
                /*my_shareable=*/sq0.allow_cross_req_suffix);
            if (sm.len >= std::min(cap_max, 12) && sm.len >= 4) {
              out[i0] = build_suffix_draft_tree(root_tok, sq0.pos, sm, 0.96);
              if (ple_ahead_on()) ple_ahead_nodes(sq0, out[i0], 0);
              bypassed_by_suffix = true;
            }
          }
        }
        if (bypassed_by_suffix) return out;
        std::vector<std::vector<int32_t>> btoks;
        std::vector<std::vector<float>> bq;
        std::vector<std::vector<int32_t>> btopi;
        std::vector<dflash2::DmtpFreeSlotBranch> d2_branches;
        std::vector<uint8_t> bhandled;
        double dms = 0.0;
        const int max_br0 = (N == 1 && !any_grammar) ? std::max(0, sc.max_save) : 0;
        if (dflash2::propose_standalone_batch(dflash2_sess, dreqs, btoks, bq, bhandled, &dms,
                                              any_grammar ? &btopi : nullptr,
                                              max_br0 > 0 ? &d2_branches : nullptr,
                                              max_win_total, max_br0)) {
          bool all_ok = true;
          for (size_t k = 0; k < dreqs.size(); ++k) {
            if (!bhandled[k]) { all_ok = false; break; }
          }
          if (all_ok) {
            draft_ms_sum += dms;
            for (size_t k = 0; k < dreqs.size(); ++k) {
              const size_t i = dmap[k];
              auto& sq = rq(rs[i]);
              std::vector<int32_t> chain = btoks[k];
              std::vector<float> qvals = bq[k];
              if (dreqs[k].has_grammar && cfgs[i] && cfgs[i]->grammar && sts[i]) {
                static const std::vector<int32_t> kEmptyTopi;
                static const bool gram_jump_on = [] {
                  const char* s = std::getenv("VX_GRAMMAR_JUMP");
                  return !s || !*s || std::atoi(s) != 0;
                }();
                const Grammar& gram = *cfgs[i]->grammar;
                const auto& topi = (k < btopi.size()) ? btopi[k] : kEmptyTopi;
                const int cap_max = std::max(dreqs[k].max_draft, dreqs[k].burst_max_draft);
                const int d2_pos = static_cast<int>(std::min<size_t>(
                    static_cast<size_t>(cap_max),
                    std::max(chain.size(), topi.size() / 16)));
                const int m_pos = gram_jump_on ? cap_max : d2_pos;
                std::vector<int32_t> gchain;
                std::vector<float> gq;
                gchain.reserve(static_cast<size_t>(m_pos));
                gq.reserve(static_cast<size_t>(m_pos));
                with_req_slot(rs[i], [&] {
                  uint64_t gs = advance(*sts[i], *cfgs[i], roots[i]).grammar_state;
                  double running_pq = 1.0;
                  for (int c = 0; c < m_pos; ) {
                    if (c >= 7 && running_pq < 0.01) break;
                    int32_t pick = -1;
                    float pick_q = 0.99f;
                    if (c < static_cast<int>(chain.size())) {
                      const int32_t cand = chain[static_cast<size_t>(c)];
                      if (cand >= 0 && cand < eff_v && gram.is_allowed(gs, cand)) {
                        pick = cand;
                        pick_q = (c < static_cast<int>(qvals.size()) && qvals[static_cast<size_t>(c)] > 0.f)
                                     ? qvals[static_cast<size_t>(c)]
                                     : 0.99f;
                      }
                    }
                    if (pick < 0 && static_cast<size_t>(c + 1) * 16 <= topi.size()) {
                      const size_t base = static_cast<size_t>(c) * 16;
                      for (size_t j = 0; j < 16; ++j) {
                        const int32_t cand = topi[base + j];
                        if (cand >= 0 && cand < eff_v && gram.is_allowed(gs, cand)) {
                          pick = cand;
                          pick_q = 0.75f;
                          break;
                        }
                      }
                    }
                    if (pick >= 0) {
                      gchain.push_back(pick);
                      gq.push_back(pick_q);
                      running_pq *= static_cast<double>(std::clamp(pick_q, 1e-6f, 1.0f));
                      ++c;
                      if (dreqs[k].eos_token >= 0 && pick == dreqs[k].eos_token) break;
                      gs = gram.advance(gs, pick);
                      continue;
                    }
                    if (gram_jump_on) {
                      // O(1) DFA Jump-Forward: emit entire mandatory literal span (e.g. JSON key / tool boilerplate) losslessly.
                      const auto jf = gram.forced_tokens(gs, m_pos - c);
                      if (jf.empty()) break;
                      bool hit_eos = false;
                      for (int32_t ft : jf) {
                        if (ft < 0 || ft >= eff_v) { hit_eos = true; break; }
                        gchain.push_back(ft);
                        gq.push_back(0.995f);
                        running_pq *= 0.995;
                        ++c;
                        if (dreqs[k].eos_token >= 0 && ft == dreqs[k].eos_token) { hit_eos = true; break; }
                        gs = gram.advance(gs, ft);
                      }
                      if (hit_eos) break;
                      continue;
                    }
                    const int32_t single = gram.unique_allowed_token(gs);
                    if (single < 0 || single >= eff_v) break;
                    gchain.push_back(single);
                    gq.push_back(0.99f);
                    running_pq *= 0.99;
                    ++c;
                    if (dreqs[k].eos_token >= 0 && single == dreqs[k].eos_token) break;
                    gs = gram.advance(gs, single);
                  }
                });
                if (N == 1 && !gchain.empty()) {
                  const int g_keep = dflash2::select_grammar_cutoff(dflash2_sess, gq, false, 1.0f, m_pos);
                  if (g_keep < static_cast<int>(gchain.size())) {
                    gchain.resize(static_cast<size_t>(g_keep));
                    gq.resize(static_cast<size_t>(g_keep));
                  }
                }
                chain = std::move(gchain);
                qvals = std::move(gq);
              } else if (dreqs[k].allow_suffix && !dreqs[k].has_grammar) {
                // v0.5.0 M1: O(1) 256K SharedSuffixPool extension (covers 64K prompts + cross-request pool, T>=0 lossless).
                sq.allow_cross_req_suffix = pols[i].allow_cross_req_suffix;
                shared_suffix_pool_.sync_slot_history(rs[i], sq.generation, sq.hist, sq.allow_cross_req_suffix);
                const int cap_max = std::max(dreqs[k].max_draft, dreqs[k].burst_max_draft);
                const bool eos_tail = (!chain.empty() && dreqs[k].eos_token >= 0 && chain.back() == dreqs[k].eos_token);
                if (!eos_tail && static_cast<int>(chain.size()) < cap_max) {
                  std::vector<int32_t> tail_c;
                  tail_c.reserve(1u + chain.size());
                  tail_c.push_back(roots[i]);
                  tail_c.insert(tail_c.end(), chain.begin(), chain.end());
                  const bool is_greedy = (cfgs[i] == nullptr || cfgs[i]->greedy());
                  const int min_m = is_greedy ? 4 : 5;
                  const int rem = cap_max - static_cast<int>(chain.size());
                  const bool allow_cross = sq.allow_cross_req_suffix && env_suffix_cross_req();
                  const SuffixMatch sm = shared_suffix_pool_.query(
                      rs[i], sq.generation, sq.hist, tail_c.data(), static_cast<int>(tail_c.size()),
                      rem, eff_v, dreqs[k].eos_token, min_m, allow_cross, /*adaptive_len=*/true,
                      /*my_shareable=*/sq.allow_cross_req_suffix);
                  for (int j = 0; j < sm.len; ++j) {
                    chain.push_back(sm.toks[static_cast<size_t>(j)]);
                    qvals.push_back(0.90f);
                  }
                }
              }
              DraftTree t;
              t.root_pos = sq.pos;
              DraftNode root;
              root.token = roots[i];
              root.parent = -1;
              root.depth = 0;
              root.id = 0;
              root.path_q = 1.0;
              root.kind = ProposalMode::Deterministic;
              root.expanded = !chain.empty();
              t.nodes.push_back(std::move(root));
              double pq = 1.0;
              for (size_t c = 0; c < chain.size(); ++c) {
                const int32_t parent_idx = static_cast<int32_t>(c);
                const int32_t node_idx = static_cast<int32_t>(c + 1);
                const float qk = (c < qvals.size() && qvals[c] > 0.f) ? qvals[c] : 0.99f;
                pq *= static_cast<double>(qk);
                t.nodes[static_cast<size_t>(parent_idx)].children.push_back(node_idx);
                t.nodes[static_cast<size_t>(parent_idx)].order.push_back(node_idx);
                t.nodes[static_cast<size_t>(parent_idx)].expanded = true;
                DraftNode nd;
                nd.token = chain[c];
                nd.parent = parent_idx;
                nd.depth = node_idx;
                nd.id = node_idx;
                nd.path_q = pq;
                nd.kind = ProposalMode::Deterministic;
                nd.pruned = false;
                nd.expanded = false;
                t.nodes.push_back(std::move(nd));
                t.inclusion.push_back(node_idx);
              }
              if (N == 1 && k == 0 && !d2_branches.empty() && !chain.empty()) {
                const size_t chain_len = chain.size();
                for (const auto& br : d2_branches) {
                  if (static_cast<int>(t.nodes.size()) >= max_win_total) break;
                  if (br.chain_ext_idx < 0 || static_cast<size_t>(br.chain_ext_idx) >= chain_len) continue;
                  if (br.token < 0 || br.token >= eff_v) continue;
                  const int32_t par_idx = br.chain_ext_idx;  // 0 = root (alt to T1), 1 = T1 (alt to T2), ...
                  bool dup = false;
                  for (int32_t c : t.nodes[static_cast<size_t>(par_idx)].children) {
                    if (c >= 0 && static_cast<size_t>(c) < t.nodes.size() &&
                        t.nodes[static_cast<size_t>(c)].token == br.token) {
                      dup = true;
                      break;
                    }
                  }
                  if (dup) continue;
                  const int32_t new_idx = static_cast<int32_t>(t.nodes.size());
                  const int32_t par_depth = t.nodes[static_cast<size_t>(par_idx)].depth;
                  t.nodes[static_cast<size_t>(par_idx)].expanded = true;
                  t.nodes[static_cast<size_t>(par_idx)].kind = ProposalMode::Deterministic;
                  t.nodes[static_cast<size_t>(par_idx)].children.push_back(new_idx);
                  t.nodes[static_cast<size_t>(par_idx)].order.push_back(new_idx);
                  DraftNode nd;
                  nd.token = br.token;
                  nd.parent = par_idx;
                  nd.depth = par_depth + 1;
                  nd.id = new_idx;
                  nd.path_q = static_cast<double>(br.path_q);
                  nd.kind = ProposalMode::Deterministic;
                  nd.pruned = false;
                  nd.expanded = false;
                  t.nodes.push_back(std::move(nd));
                  t.inclusion.push_back(new_idx);
                }
              }
              out[i] = std::move(t);
              if (ple_ahead_on()) ple_ahead_nodes(sq, out[i], 0);
            }
            return out;
          }
        }
      }
    }
    if (!mtp) {
      static const bool gram_jump_on = [] {
        const char* s = std::getenv("VX_GRAMMAR_JUMP");
        return !s || !*s || std::atoi(s) != 0;
      }();
      const bool allow_no_draft_jf =
          gram_jump_on && E && E->cfg.sel.mode == kern::Mode::Default && !E->cfg.sel.require_batch_invariance;
      const int max_win_total = std::max(0, std::min(Rm, Rw));
      const int per_req_win = (N > 0) ? std::max(0, (max_win_total / static_cast<int>(N)) - 1) : 0;
      for (size_t i = 0; i < N; ++i) {
        auto& sq = rq(rs[i]);
        out[i].root_pos = sq.pos;
        DraftNode root;
        root.token = roots[i];
        root.parent = -1;
        root.depth = 0;
        root.id = 0;
        root.path_q = 1.0;
        root.kind = ProposalMode::Deterministic;
        out[i].nodes.push_back(root);
        if (allow_no_draft_jf && cfgs[i] && cfgs[i]->grammar && sts[i] && pols[i].max_nodes > 0 && per_req_win > 0) {
          const int ctx_room = (E && E->cfg.max_context > 0) ? std::max<int>(0, E->cfg.max_context - 1 - sq.pos) : 15;
          const int max_jf = std::min({static_cast<int>(pols[i].max_nodes), ctx_room, per_req_win, 15});
          if (max_jf > 0) {
            const Grammar& gram = *cfgs[i]->grammar;
            with_req_slot(rs[i], [&] {
              const uint64_t gs = advance(*sts[i], *cfgs[i], roots[i]).grammar_state;
              const auto jf = gram.forced_tokens(gs, max_jf);
              double pq = 1.0;
              for (size_t c = 0; c < jf.size(); ++c) {
                const int32_t ft = jf[c];
                if (ft < 0 || ft >= eff_v) break;
                const int32_t parent_idx = static_cast<int32_t>(c);
                const int32_t node_idx = static_cast<int32_t>(c + 1);
                pq *= 0.995;
                out[i].nodes[static_cast<size_t>(parent_idx)].children.push_back(node_idx);
                out[i].nodes[static_cast<size_t>(parent_idx)].order.push_back(node_idx);
                out[i].nodes[static_cast<size_t>(parent_idx)].expanded = true;
                DraftNode nd;
                nd.token = ft;
                nd.parent = parent_idx;
                nd.depth = node_idx;
                nd.id = node_idx;
                nd.path_q = pq;
                nd.kind = ProposalMode::Deterministic;
                out[i].nodes.push_back(std::move(nd));
                out[i].inclusion.push_back(node_idx);
                if (E && E->eos >= 0 && ft == E->eos) break;
              }
            });
          }
        } else if (suffix_draft_active() && (!cfgs[i] || !cfgs[i]->grammar) && pols[i].max_nodes > 0 && per_req_win > 0) {
          // v0.5.0 M1: Zero-VRAM Suffix Decoding 2.0 on --no-drafter (O(1) 256K SharedSuffixPool, T>=0 lossless).
          sq.allow_cross_req_suffix = pols[i].allow_cross_req_suffix;
          shared_suffix_pool_.sync_slot_history(rs[i], sq.generation, sq.hist, sq.allow_cross_req_suffix);
          const int ctx_room = (E && E->cfg.max_context > 0) ? std::max<int>(0, E->cfg.max_context - 1 - sq.pos) : 15;
          const int max_sfx = std::min({static_cast<int>(pols[i].max_nodes), ctx_room, per_req_win, 15});
          if (max_sfx > 0) {
            const bool is_greedy = (cfgs[i] == nullptr || cfgs[i]->greedy());
            const int min_m = is_greedy ? 3 : 4;
            const int32_t rt = roots[i];
            const bool allow_cross = sq.allow_cross_req_suffix && env_suffix_cross_req();
            const SuffixMatch sm = shared_suffix_pool_.query(
                rs[i], sq.generation, sq.hist, &rt, 1, max_sfx, eff_v,
                E ? E->eos : -1, min_m, allow_cross, /*adaptive_len=*/true,
                /*my_shareable=*/sq.allow_cross_req_suffix);
            double pq = 1.0;
            for (int c = 0; c < sm.len; ++c) {
              const int32_t st = sm.toks[static_cast<size_t>(c)];
              if (st < 0 || st >= eff_v) break;
              const int32_t parent_idx = static_cast<int32_t>(c);
              const int32_t node_idx = static_cast<int32_t>(c + 1);
              pq *= 0.90;
              out[i].nodes[static_cast<size_t>(parent_idx)].children.push_back(node_idx);
              out[i].nodes[static_cast<size_t>(parent_idx)].order.push_back(node_idx);
              out[i].nodes[static_cast<size_t>(parent_idx)].expanded = true;
              DraftNode nd;
              nd.token = st;
              nd.parent = parent_idx;
              nd.depth = node_idx;
              nd.id = node_idx;
              nd.path_q = pq;
              nd.kind = ProposalMode::Deterministic;
              out[i].nodes.push_back(std::move(nd));
              out[i].inclusion.push_back(node_idx);
              if (E && E->eos >= 0 && st == E->eos) break;
            }
          }
        }
      }
      return out;
    }
    static const double env_row_scale = [] {
      const char* s = std::getenv("VX_MTP_ROW_SCALE");
      return (s && *s) ? std::atof(s) : -1.0;
    }();
    static const bool auto_cost_on = [] {
      const char* s = std::getenv("VX_MTP_AUTOCOST");
      return !s || !*s || std::atoi(s) != 0;
    }();
    static const int dyn_chain5 = [] {
      const char* s = std::getenv("VX_MTP_DYN_CHAIN5");
      if (!s || !*s) return 5;
      const int v = std::atoi(s);
      return v == 1 ? 5 : v;
    }();
    static const double code_qconf = [] {
      const char* s = std::getenv("VX_MTP_CODE_QCONF");
      return (s && *s) ? std::atof(s) : -1.0;
    }();
    auto stage_local_exp_b = [](const gpu::Engine::Impl* eng) -> uint64_t {
      if (!eng) return 0;
      const int n_ep = (eng->cfg.ep_world > 1 && eng->cfg.ep_rank >= 0 && eng->cfg.ep_rank < eng->cfg.ep_world)
                           ? (((eng->cfg.ep_rank + 1) * eng->D.n_expert) / eng->cfg.ep_world -
                              (eng->cfg.ep_rank * eng->D.n_expert) / eng->cfg.ep_world)
                           : eng->D.n_expert;
      uint64_t b = 0;
      for (const auto& w : eng->L)
        b += static_cast<uint64_t>(w.blob) * static_cast<uint64_t>(w.exp_tp ? eng->D.n_expert : n_ep);
      return b;
    };
    const uint64_t stage_exp_b = stage_local_exp_b(E);
    double stage_fv = (E && stage_exp_b > 0)
                          ? std::min(1.0, static_cast<double>(E->expert_vram_bytes) / static_cast<double>(stage_exp_b))
                          : 1.0;
    bool pipe_all_vram = (s3 ? s3->all_vram_static() : (E && E->n_ram == 0));
    bool any_stage_tier = s3_tier;
    if (pipeline && !controller_stages.empty()) {
      pipe_all_vram = true;
      for (const Impl* stg : controller_stages) {
        if (!stg || !stg->E) continue;
        const bool stg_all = stg->s3 ? stg->s3->all_vram_static() : (stg->E->n_ram == 0);
        if (!stg_all) pipe_all_vram = false;
        const uint64_t stg_exp_b = stage_local_exp_b(stg->E);
        if (stg_exp_b > 0)
          stage_fv = std::min(stage_fv, std::min(1.0, static_cast<double>(stg->E->expert_vram_bytes) / static_cast<double>(stg_exp_b)));
        if (stg->s3_tier) any_stage_tier = true;
      }
    }
    double auto_row_scale = 1.0;
    if (env_row_scale > 0.0) {
      auto_row_scale = env_row_scale;
    } else if (auto_cost_on) {
      if (pipe_all_vram || (!any_stage_tier && stage_fv >= 0.95)) auto_row_scale = 0.45;
      else if (any_stage_tier) auto_row_scale = 1.15;
      else if (stage_fv >= 0.45) auto_row_scale = 0.65;
    }
    static const int env_ba = [] {
      const char* s_ba = std::getenv("VX_MTP_BATCH_ADAPT");
      return (!s_ba || !*s_ba) ? 1 : std::atoi(s_ba);
    }();
    const bool batch_inv = E && E->cfg.sel.require_batch_invariance;
    const int batch_adapt_mode = batch_inv ? 0 : (sc.batch_adapt >= 0 ? sc.batch_adapt : env_ba);
    const int n_active = static_cast<int>(N);
    const auto has_spec_opt_in = [&](const char* a, const char*, const char*) {
      if (!E || E->cfg.sel.mode != kern::Mode::Default || E->cfg.sel.require_batch_invariance) return false;
      return a && !E->cfg.sel.has_disable(a) && E->cfg.sel.has_opt_in(a);
    };
    const int env_prose_v2 = [] {
      const char* s = std::getenv("VX_PROSE_V2");
      return (!s || !*s) ? 1 : std::atoi(s);
    }();
    const bool prose_v2_tier_opted = has_spec_opt_in("prose-v2-tier", "prose_v2_tier", "spec_prose_v2_tier");
    if (env_prose_v2 >= 2 && !prose_v2_tier_opted) {
      fail("spec: VX_PROSE_V2={} requires Default mode (non-reproducible) and --opt-in prose-v2-tier", env_prose_v2);
    }
    const bool prose_v2_tier_on = prose_v2_tier_opted && env_prose_v2 > 0;
    if (prose_v2_tier_on && any_stage_tier && E) E->record_lossy("prose-v2-tier (opt-in)");
    const bool prose_cap3 = [] {
      const char* s = std::getenv("VX_PROSE_CAP3");
      return !s || !*s || std::atoi(s) != 0;
    }();
    const char* s_bn = std::getenv("VX_MTP_BURST_NODES");
    const int env_burst_nodes = (s_bn && *s_bn) ? std::atoi(s_bn) : -7;
    const char* s_bpq = std::getenv("VX_MTP_BURST_PATH_Q");
    const double env_burst_pq = (s_bpq && *s_bpq) ? std::atof(s_bpq) : -1.0;
    const char* s_bqc = std::getenv("VX_MTP_BURST_QCONF");
    const double env_burst_qc = (s_bqc && *s_bqc) ? std::atof(s_bqc) : -1.0;
    const int max_cap_rows = buckets.empty()
                                 ? std::min({Rm, Rw, E ? E->rows_cap : Rw})
                                 : std::min({Rm, Rw, E ? E->rows_cap : Rw, buckets.back()});
    static const std::shared_ptr<const DepthRule> offload_burst_rule = [] {
      auto r = std::make_shared<DepthRule>(*DepthRule::default_16g());
      if (r->win_ms.size() >= 8) {
        // Keep R=4 base depths (1..3) identical; calibrate R=4->R=8 step + intra-R=8 rows (4..7)
        // to S3 / PP-2 RAM offload bucket costs so burst_path_q (0.58) + burst_q_conf (0.75) govern extension.
        r->win_ms[4] = 34.800;
        r->win_ms[5] = 36.600;
        r->win_ms[6] = 38.400;
        r->win_ms[7] = 40.200;
      }
      return std::shared_ptr<const DepthRule>(std::move(r));
    }();
    std::vector<TreePolicy> eff_pols = pols;
    for (size_t i = 0; i < N; ++i) {
      auto& ep = eff_pols[i];
      if (any_stage_tier && !prose_v2_tier_on) ep.prose_now = false;
      if (ep.row_scale == 1.0) ep.row_scale = auto_row_scale;
      if (N == 1 && prose_cap3 && ep.chain() && ep.prose_now && ep.row_scale <= 0.65 && ep.max_depth > 3) {
        ep.max_depth = 3;
        ep.max_nodes = std::min<int32_t>(ep.max_nodes, 3);
      }
      static const int pw_auto_l = [] {
        const char* s = std::getenv("VX_PW_AUTO_L");
        return (!s || !*s) ? -1 : std::atoi(s);
      }();
      const bool pw_auto_l_on = (pw_auto_l >= 0) ? (pw_auto_l > 0) : !(pipeline && pipeline->is_hybrid());
      if (N == 1 && pw_auto_l_on && pw_overlap() && ep.chain() && ep.max_depth > 3 && pw_c.windows >= 4) {
        const double full_rate = static_cast<double>(pw_c.windows - std::min(pw_c.windows, pw_c.not_full)) /
                                 static_cast<double>(pw_c.windows);
        if (full_rate < 0.72) {
          ep.max_depth = 3;
          ep.max_nodes = std::min<int32_t>(ep.max_nodes, 3);
        } else if (full_rate < 0.85 && ep.max_depth > 5) {
          ep.max_depth = 5;
          ep.max_nodes = std::min<int32_t>(ep.max_nodes, 5);
        }
      }
      // Patch 10e: Calibrated R=8 -> R=16 MTP burst on all-VRAM TP-EP-4 (with bit-exact T=16 single-read GEMV)
      static const int tpep_b16_nodes = [] { const char* s = std::getenv("VX_TPEP_BURST16_NODES"); return (s && *s) ? std::atoi(s) : 15; }();
      static const double tpep_b16_pq = [] { const char* s = std::getenv("VX_TPEP_BURST16_PQ"); return (s && *s) ? std::atof(s) : 0.65; }();
      static const float tpep_b16_qc = [] { const char* s = std::getenv("VX_TPEP_BURST16_QC"); return (s && *s) ? static_cast<float>(std::atof(s)) : 0.65f; }();
      if (!batch_inv && tpep_b16_nodes > 7 && !any_stage_tier &&
          ((pipeline && pipeline->has_tp_ep() && (pipe_all_vram || stage_fv >= 0.95)) ||
           (!pipeline && stage_fv >= 0.95)) &&
          N == 1 && ep.chain() && !ep.prose_now &&
          max_cap_rows >= 16 && ep.max_depth == 7 && ep.max_nodes == 7) {
        ep.burst_max_nodes = std::min<int32_t>(max_cap_rows - 1, tpep_b16_nodes);
        ep.burst_path_q = tpep_b16_pq;
        ep.burst_q_conf = tpep_b16_qc;
      }
      if (!batch_inv && dyn_chain5 > 0 && !pw_overlap() && (stage_fv >= 0.95) && N == 1 && ep.chain() && !ep.prose_now && ep.row_scale <= 0.65 && max_cap_rows >= 6 && ep.max_depth == 3 && ep.max_nodes == 3) {
        const int32_t d = std::min<int32_t>(max_cap_rows - 1, dyn_chain5);
        ep.max_depth = d;
        ep.max_nodes = d;
      } else if (!batch_inv && env_burst_nodes != 0 &&
                 N == 1 && ep.chain() && !any_stage_tier &&
                 max_cap_rows >= 6 && ep.max_depth == 3 && ep.max_nodes == 3 &&
                 (!ep.prose_now || stage_fv < 0.58 || pw_overlap())) {
        // Cost-Aware Confidence-Gated Chain Expansion (chain3 -> chain7 in R=8 verify bucket):
        // Keep base max_nodes=3 / max_depth=3 so low-confidence windows stay in R=4 (<= 3 drafts),
        // and extend up to 7 drafts (clamped to max_cap_rows - 1) on S3 offload, PP-2 offload (l1_pw),
        // and mid-VRAM regimes whenever cumulative MTP draft probability stays high (cum_p >= 0.58, step p >= 0.75).
        const bool offload_regime = (stage_fv < 0.58) || pw_overlap();
        ep.burst_max_nodes = std::min<int32_t>(max_cap_rows - 1, std::abs(env_burst_nodes));
        if (offload_regime) {
          ep.burst_path_q = env_burst_pq > 0.0 ? env_burst_pq : (ep.prose_now ? 0.64 : 0.58);
          ep.burst_q_conf = env_burst_qc > 0.0 ? static_cast<float>(env_burst_qc) : (ep.prose_now ? 0.78f : 0.75f);
        } else {
          ep.burst_path_q = env_burst_pq > 0.0 ? env_burst_pq : (0.50 + 0.45 * std::max(0.0, 1.0 - stage_fv));
          ep.burst_q_conf = env_burst_qc > 0.0 ? static_cast<float>(env_burst_qc) : 0.62f;
        }
        if (ep.burst_max_nodes > 3 && ep.depth_rule == DepthRule::default_16g()) {
          ep.depth_rule = offload_burst_rule;
        }
      }
      const double eff_code_qconf = (code_qconf >= 0.0)
                                        ? code_qconf
                                        : ((pw_overlap() && pipeline && pipeline->n_pw_stages() >= 5 && !pw_earlier_offload()) ? 0.30 : -1.0);
      if (N == 1 && eff_code_qconf >= 0.0 && ep.chain() && !ep.prose_now && ep.row_scale <= 0.65) {
        ep.q_conf = static_cast<float>(eff_code_qconf);
      }
      if (!batch_inv && batch_adapt_mode > 0 && n_active >= 2 && ep.max_nodes > 0) {
        const int32_t hard_cap = std::max<int32_t>(0, (std::min(Rm, Rw) / n_active) - 1);
        ep.max_depth = std::min<int32_t>(ep.max_depth, hard_cap);
        ep.max_nodes = std::min<int32_t>(ep.max_nodes, hard_cap);
        ep.burst_max_nodes = 0;
        const bool pipe_heavy_offload = pipeline && E &&
                                        ((stage_fv < 0.45) ||
                                         (gpu::link_below_hyst(E->cfg.device, E->link_gbs, 5.0, E->cfg.cached_h2d_gbs,
                                                               E->cfg.card.pcie_gen, E->cfg.card.pcie_width) &&
                                          stage_fv < 0.98));
        const bool low_residency = (!pipeline || pipe_heavy_offload) && s3 && !s3->all_vram_static() && E &&
                                   (stage_fv < 0.45);
        static const int env_conc_spec = [] {
          const char* s = std::getenv("VX_SERVE_CONC_SPEC");
          return (s && *s) ? std::atoi(s) : -1;
        }();
        const char* s_ms = std::getenv("VX_SERVE_MULTI_SPEC");
        const bool multi_spec_on = (s_ms && *s_ms && std::atoi(s_ms) != 0);
        const double conc_fv_min = (n_active <= 4) ? 0.45 : 0.80;
        const bool allow_conc34_spec = (env_conc_spec > 0) ||
                                       (env_conc_spec < 0 && !low_residency &&
                                        (pipe_all_vram || (!any_stage_tier && stage_fv >= conc_fv_min)));
        const bool tpep_all_vram = !any_stage_tier &&
                                   ((pipeline && pipeline->has_tp_ep() && (pipe_all_vram || stage_fv >= 0.95)) ||
                                    (!pipeline && stage_fv >= 0.999));
        if (!tpep_all_vram && (low_residency || n_active >= 3)) {
          if (low_residency) ep.row_scale *= static_cast<double>(n_active);
          const int32_t max_conc_spec = multi_spec_on ? 8 : 4;
          const int32_t cap_d = (n_active == 2 ? (batch_adapt_mode == 3 ? 2 : 3)
                                : (allow_conc34_spec && n_active <= max_conc_spec && std::min(Rm, Rw) >= 2 * n_active ? 1
                                : (batch_adapt_mode == 2 ? 1 : 0)));
          if (n_active >= 3 && cap_d == 0 && ep.max_nodes > 0) {
            static bool logged_conc_cap = false;
            if (!logged_conc_cap) {
              logged_conc_cap = true;
              const bool offload = !pipe_all_vram && (any_stage_tier || stage_fv < 0.999);
              if (offload) {
                std::fprintf(stderr, "spec: note: concurrent active requests (%d) capped draft depth to 0 under offload residency policy\n",
                             n_active);
              } else {
                std::fprintf(stderr, "spec: note: concurrent active requests (%d) capped draft depth to 0 (set VX_SERVE_MULTI_SPEC=1 to opt into m<=8 chain1)\n",
                             n_active);
              }
            }
          }
          ep.max_depth = std::min<int32_t>(ep.max_depth, cap_d);
          ep.max_nodes = std::min<int32_t>(ep.max_nodes, cap_d);
        }
      }
      if (E && E->cfg.max_context > 0) {
        const int32_t ctx_room = std::max<int32_t>(0, E->cfg.max_context - 1 - rq(rs[i]).pos);
        ep.max_depth = std::min<int32_t>(ep.max_depth, ctx_room);
        ep.max_nodes = std::min<int32_t>(ep.max_nodes, ctx_room);
        if (ep.burst_max_nodes > ctx_room) ep.burst_max_nodes = ctx_room <= 3 ? 0 : ctx_room;
      }
    }
    if (pw_overlap()) {  // L1: the accepted successor's chain is already in flight
      if (N != 1) pw_require_idle();
      std::vector<DraftTree> pt;
      if (N == 1 && pw_draft(rs[0], roots[0], eff_pols[0], decs[0], pt)) return pt;
    }
    const int K = std::max(1, sc.draft_topk);
    if (sc.gap_ts) {  // a decode cycle starts here (the first one of a loop opens the timer)
      gmark(G_LOOP);
      gts.live = true;
    }
    // pass 0: true steps up to the root (the last one embeds the root token)
    for (size_t i = 0; i < N; ++i) {
      SReq& q = rq(rs[i]);
      if (q.pend.empty() || q.pend.back().token >= 0) fail("spec: request {} has no step waiting for its root", rs[i]);
      if (q.pend.back().pos != q.pos - 1) fail("spec: request {} waits at {} but has {} positions", rs[i], q.pend.back().pos, q.pos);
      if (roots[i] < 0 || roots[i] >= D.vocab) fail_request(rs[i], "spec: root token {} outside the vocabulary", roots[i]);
    }
    // the drafter's q goes through the request's transforms on the host (exact q') for sampled trees, and whenever a
    // grammar or a penalty shapes the target (rule 4: the drafter uses the same mask and penalties); a plain greedy or
    // temperature-only target drafts from the device top-k
    // with the device sampler a sampled tree's q' is built and drawn from on the device and stays there for the
    // walk (dev_q); the host reads the drawn tokens and q'(token) only
    std::vector<uint8_t> want_z(N, 0), host_q(N, 0), dev_q(N, 0), dev_det(N, 0);
    std::vector<uint64_t> seeds(N, 0);
    std::vector<ds::Params> dparams(N);
    std::vector<int32_t> root_dev(N, -1);
    const int ds_cap = std::max(sc.max_req, 1);
    int ds_used = 0;
    int qbase = 0;
    int qend = ds_qcap;
    if (ds_on && ds_qcap >= 2 * Rm) {
      bool half0_used = false, half1_used = false;
      for (int l = 0; l < 2; ++l) {
        if (!pp_lane[l].active) continue;
        for (int r_id : pp_lane[l].reqs) {
          if (r_id < 0 || static_cast<size_t>(r_id) >= reqs.size()) continue;
          for (int sl : reqs[static_cast<size_t>(r_id)].qslot) {
            if (sl >= 0 && sl < Rm) half0_used = true;
            else if (sl >= Rm && sl < 2 * Rm) half1_used = true;
          }
        }
      }
      if (half0_used && half1_used) {
        fail_resource(N > 0 ? rs[0] : -1, "spec: both device-sampler q' halves are occupied by in-flight PP lanes");
      }
      qbase = half0_used ? Rm : 0;
      qend = qbase + Rm;
    }
    int qnext = qbase;
    for (size_t i = 0; i < N; ++i) {
      const SamplerConfig& c = *cfgs[i];
      const bool shaped = c.grammar || c.repeat_penalty != 1.f || c.presence_penalty != 0.f || c.frequency_penalty != 0.f ||
                          c.dry_multiplier > 0.f || !c.logit_bias.empty();
      const bool plain_greedy = c.greedy() && (!c.relaxed() || pols[i].max_nodes <= 0) && !shaped;
      const bool want_ds = ds_on && !plain_greedy && ds_supported(c);
      if (want_ds && ++ds_used <= ds_cap && static_cast<int>(i) < ds_nreq) {
        dev_q[i] = (pols[i].kind == ProposalMode::Sampled && decs[i]->philox_seed(&seeds[i])) ? 1 : 0;
        dev_det[i] = (pols[i].kind == ProposalMode::Deterministic && shaped) ? 1 : 0;
      }
      host_q[i] = ((pols[i].kind == ProposalMode::Sampled || shaped) && !dev_q[i] && !dev_det[i]) ? 1 : 0;
      want_z[i] = host_q[i];
      // deterministic trees filter by q-min-p themselves without renormalising (TreeBuilder), so the list is plain q
      dparams[i] = ds_params_of(pols[i].kind == ProposalMode::Sampled ? c : cand_cfg(c), pols[i].kind == ProposalMode::Sampled ? pols[i].q_min_p : 0.f,
                                seeds[i]);
      rq(rs[i]).qslot.clear();
      rq(rs[i]).mslot.clear();
      rq(rs[i]).mnext = 1;
      if (dev_q[i]) {
        if (qnext >= qend) fail_resource(rs[i], "spec: more sampled drafter rows than the device sampler holds ({})", qend - qbase);
        root_dev[i] = qnext++;
      }
      if (dev_det[i]) root_dev[i] = ds_qcap + static_cast<int>(i);  // a temporary slot within ds_qall
    }
    if (m_pph)
      for (size_t i = 0; i < N; ++i)
        if (want_z[i] || dev_q[i] || dev_det[i])
          fail_request(rs[i], "spec: --draft-pph drafts deterministic, unshaped policies only (sampled or shaped drafts read the full-vocabulary logits)");
    if (side_pool && N == 1) {
      const bool greedy_unshaped = (cfgs[0] == nullptr || cfgs[0]->greedy()) &&
                                   (!cfgs[0] || (!cfgs[0]->grammar && cfgs[0]->repeat_penalty == 1.f && cfgs[0]->logit_bias.empty()));
      side_last_pol = eff_pols[0];
      side_last_pol_valid = greedy_unshaped && eff_pols[0].kind == ProposalMode::Deterministic;
      side_last_sfx_on = suffix_draft_active() && greedy_unshaped && eff_pols[0].chain();
      const int eff_lim0 = std::max<int>(eff_pols[0].max_nodes, eff_pols[0].burst_max_nodes);
      side_last_sfx_cap_base = std::max(0, std::min<int>(eff_lim0, std::min(Rm, Rw) - 1));
      const bool allow_b16 = (env_suffix_burst16() > 0) && (pipe_all_vram || (!any_stage_tier && stage_fv >= 0.95)) &&
                             (std::min(Rm, Rw) >= 16) && (eff_pols[0].max_nodes >= 7);
      side_last_sfx_cap_burst = allow_b16 ? std::min(15, std::min(Rm, Rw) - 1) : side_last_sfx_cap_base;
      auto& sq = rq(rs[0]);
      if (sq.side_ready_valid && sq.side_ready_root == roots[0] && sq.side_ready_pos == sq.pos &&
          side_last_pol_valid && !sq.side_ready_tree.nodes.empty()) {
        sq.side_ready_valid = false;
        side_cur_from_side = true;
        ++side_streak;
        out[0] = std::move(sq.side_ready_tree);
        if (ple_ahead_on()) ple_ahead_nodes(sq, out[0], 0);
        gmark(G_TREE_HOST);
        return out;
      }
      sq.side_ready_valid = false;
      side_cur_from_side = false;
      side_streak = 0;
    }
    for (size_t i = 0; i < N; ++i) rq(rs[i]).pend.back().token = roots[i];
    std::vector<TreeBuilder> bs;
    bs.reserve(N);
    bool all_done = true;
    for (size_t i = 0; i < N; ++i) {
      with_req_slot(rs[i], [&] { bs.emplace_back(roots[i], rq(rs[i]).pos, eff_pols[i], *decs[i]); });
      if (!bs[i].done()) all_done = false;
    }
    // --ple-ahead 2: overlap host TreeBuilder init + root PLE prefetch with in-flight GPU pass 0 before synchronizing
    std::vector<size_t> ple_seen(N, 0);
    const auto ple_ahead_new = [&] {
      if (!ple_ahead_on()) return;
      for (size_t i = 0; i < N; ++i) {
        const DraftTree& t = bs[i].tree();
        if (ple_seen[i] < t.nodes.size()) ple_ahead_nodes(rq(rs[i]), t, ple_seen[i]);
        ple_seen[i] = t.nodes.size();
      }
    };
    if (vx_mtp_fast_chain_on()) ple_ahead_new();

    std::vector<RootQ> rootq;
    std::vector<uint8_t> took;
    collect_pass0(rs, roots, want_z, root_dev, rootq, took);
    {  // the requests the issued pass 0 did not serve: their waiting step runs now, as before
      std::vector<int> rest;
      std::vector<uint8_t> rz;
      std::vector<int32_t> rd;
      for (size_t i = 0; i < N; ++i)
        if (!took[i]) rest.push_back(rs[i]), rz.push_back(want_z[i]), rd.push_back(root_dev[i]);
      if (!rest.empty()) {
        const bool skip_head = all_done && !(pw_mode() && N == 1);
        const auto kind = (skip_head && mtp_prefix_supported()) ? MtpStepKind::PrefixCacheOnly : MtpStepKind::Full;
        const auto rq2 = run_true_steps(rest, skip_head, rz, rd, kind);
        for (size_t i = 0, j = 0; i < N; ++i)
          if (!took[i]) rootq[i] = rq2[j++];
      }
    }
    gmark(G_P0_COLLECT);
    const bool d2_runtime_ok = sc.allow_dflash2 && E &&
                               (E->cfg.sel.mode == kern::Mode::Default || E->cfg.sel.lossless_preset) &&
                               !E->cfg.sel.require_batch_invariance && !E->cfg.sel.verify;
    const bool d2_dmtp_on = mtp && d2_runtime_ok && (dflash2_sess != nullptr) && dflash2::is_dmtp(dflash2_sess) && (N == 1) && (rs[0] == 0) && !(pw_mode() && N == 1);
    const bool d2_dmtp_batch_on = mtp && d2_runtime_ok && (dflash2_sess != nullptr) && dflash2::is_dmtp(dflash2_sess) && !d2_dmtp_on &&
                                  (dflash2::dmtp_max_batch_slots(dflash2_sess) > 1) && !(pw_mode() && N == 1);
    d2_dmtp_bypass_next = false;
    const int cap_dmtp = [&]() -> int {
      if (!d2_dmtp_on) return 0;
      const int ctx_room = (E && E->cfg.max_context > 0) ? std::max(0, E->cfg.max_context - 1 - rq(rs[0]).pos) : 7;
      // Use pols[0].max_nodes so VX_PROSE_CAP3=1 (intended for sequential MTP) does not clip single-pass parallel DMTP.
      const int pol_max = std::max<int>({pols[0].max_nodes, eff_pols[0].max_nodes, eff_pols[0].burst_max_nodes});
      return std::max(0, std::min<int>({pol_max, std::min(Rm, Rw) - 1, ctx_room}));
    }();
    if (d2_dmtp_on && eff_pols[0].chain() && !host_q[0] && !dev_q[0] && !dev_det[0] &&
        !rootq.empty() && rootq[0].ok && rootq[0].dmtp_hid_staged && !rootq[0].tok.empty() && cap_dmtp >= 2) {
      int32_t k_tok = rootq[0].tok[0];
      float k_p = rootq[0].p.empty() ? 0.0f : rootq[0].p[0];
      const size_t nk = std::min(rootq[0].tok.size(), rootq[0].p.size());
      for (size_t k = 1; k < nk; ++k) {
        if (rootq[0].p[k] > k_p || (rootq[0].p[k] == k_p && rootq[0].tok[k] < k_tok)) {
          k_p = rootq[0].p[k];
          k_tok = rootq[0].tok[k];
        }
      }
      const int32_t eos_tok0 = E ? E->eos : -1;
      const bool is_rel0 = (cfgs[0] != nullptr && cfgs[0]->relaxed());
      if (k_tok >= 0 && k_tok != eos_tok0 && k_p >= dflash2::dmtp_min_t1_p(dflash2_sess, is_rel0)) {
        (void)dflash2::kick_dmtp_async(dflash2_sess, rs[0], roots[0], rq(rs[0]).pos, k_tok);
      }
    }
    if (pw_mode() && N == 1 && rootq.size() == 1) pw_note_draft(eff_pols[0], decs[0], rootq[0].tok, rootq[0].p, rootq[0].ok);  // L1
    if (!vx_mtp_fast_chain_on()) ple_ahead_new();
    // q of a drafted node: top-k from the device (deterministic trees), or the exact q' of the request's transforms
    // from the full logits row (sampled trees)
    const auto q_from = [&](size_t i, const int32_t* tk_, const float* p_, const std::vector<float>& z, const DraftTree& t, int node) {
      if (!host_q[i]) {
        int32_t btk = K >= 1 ? tk_[0] : -1;
        float bp = K >= 1 ? p_[0] : 0.f;
        for (int k = 1; k < K; ++k) {
          if (p_[k] > bp || (p_[k] == bp && tk_[k] < btk)) {
            bp = p_[k];
            btk = tk_[k];
          }
        }
        TokenRecyclingCache::Proposal rec_prop{};
        if (token_recycle_active() && node >= 0 && static_cast<size_t>(node) < t.nodes.size()) {
          const int32_t cur_tok = t.nodes[static_cast<size_t>(node)].token;
          const int par = t.nodes[static_cast<size_t>(node)].parent;
          const int32_t prev_tok = (node > 0 && par >= 0 && static_cast<size_t>(par) < t.nodes.size())
                                       ? t.nodes[static_cast<size_t>(par)].token
                                       : (!rq(rs[i]).hist.empty() ? rq(rs[i]).hist.back() : -1);
          const float thresh = env_token_recycling_mode() >= 2 ? 0.52f : 0.45f;
          rec_prop = token_recycle_.propose_continuation(cur_tok, prev_tok, bp, btk, thresh);
          if (rec_prop.source != TokenRecyclingCache::kNone && rec_prop.top1 >= 0 && rec_prop.top1 < D.vocab) {
            btk = rec_prop.top1;
            bp = rec_prop.synthetic_q;
          }
        }
        if (vx_mtp_fast_chain_on() && eff_pols[i].chain() && K >= 1) {
          Dist d;
          d.tok.push_back(btk);
          d.p.push_back(bp);
          return d;
        }
        Dist d;
        std::vector<std::pair<int32_t, float>> v;
        for (int k = 0; k < K; ++k) v.push_back({tk_[k], p_[k]});
        if (rec_prop.source != TokenRecyclingCache::kNone && rec_prop.top1 >= 0 && rec_prop.top1 < D.vocab) {
          bool found = false;
          for (auto& kv : v) {
            if (kv.first == rec_prop.top1) {
              kv.second = std::max(kv.second, rec_prop.synthetic_q);
              found = true;
              break;
            }
          }
          if (!found) v.push_back({rec_prop.top1, rec_prop.synthetic_q});
        }
        std::sort(v.begin(), v.end());
        for (const auto& [tk, p] : v) d.tok.push_back(tk), d.p.push_back(p);
        return d;
      }
      return with_req_slot(rs[i], [&]() -> Dist {
        SamplerState s = *sts[i];
        std::vector<int32_t> path;
        for (int k = node; k > 0; k = t.nodes[static_cast<size_t>(k)].parent) path.push_back(t.nodes[static_cast<size_t>(k)].token);
        s = advance(s, *cfgs[i], t.nodes[0].token);
        for (size_t k = path.size(); k-- > 0;) s = advance(s, *cfgs[i], path[k]);
        try {
          return make_dist(z.data(), D.vocab, cand_cfg(*cfgs[i]), s);
        } catch (const RequestError& e) {
          if (std::string_view(e.what()).find("every token is masked") != std::string_view::npos) {
            return Dist{};
          }
          throw;
        }
      });
    };
    const auto q_of_row = [&](size_t i, int row, const DraftTree& t, int node) {
      std::vector<float> z;
      if (host_q[i]) {
        ensure_mtp_logits(true);
        z.resize(static_cast<size_t>(D.vocab));
        VX_CK(cudaMemcpy(z.data(), logits + static_cast<size_t>(row) * D.vocab, sizeof(float) * D.vocab, cudaMemcpyDeviceToHost));
      }
      return q_from(i, h_topk_tok + row * K, h_topk_p + row * K, z, t, node);
    };
    // the sampler state at a drafted node (its children's position): committed + root + the path to the node
    const auto state_at = [&](size_t i, const DraftTree& t, int node) {
      return with_req_slot(rs[i], [&] {
        std::vector<int32_t> path;
        for (int k = node; k > 0; k = t.nodes[static_cast<size_t>(k)].parent) path.push_back(t.nodes[static_cast<size_t>(k)].token);
        SamplerState s = advance(*sts[i], *cfgs[i], t.nodes[0].token);
        for (size_t k = path.size(); k-- > 0;) s = advance(s, *cfgs[i], path[k]);
        return s;
      });
    };
    const auto set_qslot = [&](size_t i, int node, int slot) {
      auto& qs = rq(rs[i]).qslot;
      if (static_cast<int>(qs.size()) <= node) qs.resize(static_cast<size_t>(node) + 1, -1);
      qs[static_cast<size_t>(node)] = slot;
    };
    if (dflash2_sess && N == 1) {
      d2_mtp_next_req = rs[0];
      d2_mtp_next_pos = -1;
      d2_mtp_next_tok = -1;
      d2_mtp_next_p = 0.0f;
      d2_mtp_next_rel = (cfgs[0] != nullptr && cfgs[0]->relaxed());
    }
    const auto d2_note_mtp_dist = [&](const Dist& d, int npos) {
      if (d.tok.empty() || npos < d2_mtp_next_pos) return;
      double bp = -1.0;
      int32_t bt = -1;
      for (size_t k = 0; k < d.tok.size(); ++k) {
        if (d.p[k] > bp) { bp = d.p[k]; bt = d.tok[k]; }
      }
      if (bt >= 0) {
        d2_mtp_next_pos = npos;
        d2_mtp_next_tok = bt;
        d2_mtp_next_p = static_cast<float>(bp);
      }
    };
    {
      std::vector<DsDraw> dl;
      std::vector<size_t> dli;
      for (size_t i = 0; i < N; ++i)
        if (!bs[i].done()) {
          if (bs[i].want().size() != 1 || bs[i].want()[0] != 0) fail("spec: the builder must start at the root");
          if (!rootq[i].ok) fail("spec: no drafter output for the root of request {}", rs[i]);
          if (dev_q[i]) {
            dl.push_back({i, 0, root_dev[i], bs[i].draws()[0], bs[i].tree().root_pos + 1, 0, state_at(i, bs[i].tree(), 0)});
            dli.push_back(i);
            set_qslot(i, 0, root_dev[i]);
          } else if (dev_det[i]) {
            const auto q = ds_q_lists({{i, 0, root_dev[i], 0, bs[i].tree().root_pos + 1, 0, state_at(i, bs[i].tree(), 0)}}, rs, cfgs, dparams);
            with_req_slot(rs[i], [&] { bs[i].feed(q); });
          } else {
            const Dist q0 = q_from(i, rootq[i].tok.data(), rootq[i].p.data(), rootq[i].z, bs[i].tree(), 0);
            if (i == 0 && dflash2_sess && N == 1) d2_note_mtp_dist(q0, bs[0].tree().root_pos + 1);
            with_req_slot(rs[i], [&] { bs[i].feed({q0}); });
          }
        }
      if (!dl.empty()) {
        const auto drawn = ds_draw_nodes(dl, rs, cfgs, dparams);
        for (size_t j = 0; j < dl.size(); ++j) {
          const size_t ri = dli[j];
          with_req_slot(rs[ri], [&] { bs[ri].feed_drawn(std::vector<std::vector<std::pair<int32_t, double>>>{drawn[j]}); });
        }
      }
    }
    ple_ahead_new();  // the first drafted level, while the next drafter pass runs
    // Patch 10b: 0-ms Online Suffix-Match + MTP Hybrid Drafter
    const bool sfx_on = suffix_draft_active() && !(pw_mode() && N == 1);
    const int sfx_take_m = env_suffix_take_m();
    const int sfx_agree_m = env_suffix_agree_m();
    const int sfx_pad_m = env_suffix_pad_m();
    const int sfx_min_burst = env_suffix_min_burst();
    const bool sfx_burst16 = (env_suffix_burst16() > 0) && (N == 1) && (pipe_all_vram || (!any_stage_tier && stage_fv >= 0.95)) &&
                             (std::min(Rm, Rw) >= 16);
    std::vector<uint8_t> sfx_done(N, 0);
    std::vector<uint8_t> d2_tried(N, 0);
    std::vector<DraftTree> sfx_trees(N);
    std::vector<SuffixMatch> sfx_prev(N);
    const bool d2_hybrid_on = mtp && d2_runtime_ok && (dflash2_sess != nullptr) && dflash2::live_enabled() && !d2_dmtp_on && (N == 1) && !(pw_mode() && N == 1);
    const int d2_handoff_d = d2_hybrid_on ? dflash2::hybrid_handoff_depth() : 999;
    auto sfx_eligible = [&](size_t i) -> bool {
      return sfx_on && eff_pols[i].chain() && !host_q[i] && !dev_q[i] && !dev_det[i] && eff_pols[i].max_nodes > 0;
    };
    auto sfx_max_cap = [&](size_t i, bool allow_burst16) -> int {
      const int ctx_room = (E && E->cfg.max_context > 0) ? std::max(0, E->cfg.max_context - 1 - rq(rs[i]).pos) : 40;
      const int eff_lim = std::max<int>(eff_pols[i].max_nodes, eff_pols[i].burst_max_nodes);
      int cap = std::min<int>(eff_lim, ctx_room);
      if (allow_burst16 && sfx_burst16 && eff_pols[i].max_nodes >= 7) {
        cap = std::min<int>({15, std::min(Rm, Rw) - 1, ctx_room});
      }
      return std::max(0, cap);
    };
    // Synergy 1A/1B: Early 0-ms Suffix Takeover right after pass 0 (before sequential MTP passes)
    if (sfx_on) {
      for (size_t i = 0; i < N; ++i) {
        if (!sfx_eligible(i)) continue;
        const DraftTree& bt = bs[i].tree();
        const int cap_burst = sfx_max_cap(i, true);
        const int cap_base = sfx_max_cap(i, false);
        if (cap_burst <= 1) continue;
        const int32_t root_tok = roots[i];
        const int32_t eos_tok = E ? E->eos : -1;
        // Match ending at [...hist, root]
        const SuffixMatch m0 = find_longest_suffix(rq(rs[i]).hist, &root_tok, 1, cap_burst, D.vocab, eos_tok, sfx_agree_m);
        const bool have_t1 = bt.nodes.size() >= 2;
        const int32_t t1 = have_t1 ? bt.nodes[1].token : -1;
        bool took_early = false;
        if (have_t1 && m0.m >= sfx_agree_m && m0.len >= 3 && m0.toks[0] == t1) {
          // MTP pass 0 independently agreed with the suffix match! Take over at 0 ms!
          const int want_total = (m0.m >= sfx_take_m && m0.len >= sfx_min_burst && cap_burst > cap_base) ? cap_burst : cap_base;
          const int add_n = std::min(m0.len - 1, std::max(0, want_total - 1));
          if (add_n >= 2) {
            sfx_trees[i] = bt;
            append_chain_suffix(sfx_trees[i], m0.toks.data() + 1, add_n);
            sfx_done[i] = 1;
            took_early = true;
          }
        } else if (!have_t1 && m0.m >= sfx_take_m && m0.len >= 3) {
          // MTP pass 0 stopped at 0 drafts (e.g. prompt-specific key/identifier), but exact >=4-gram suffix matches!
          const int want_total = (m0.len >= sfx_min_burst && cap_burst > cap_base) ? cap_burst : cap_base;
          const int add_n = std::min(m0.len, want_total);
          if (add_n >= 3) {
            sfx_trees[i] = bt;
            append_chain_suffix(sfx_trees[i], m0.toks.data(), add_n);
            sfx_done[i] = 1;
            took_early = true;
          }
        }
        if (!took_early && have_t1 && !bs[i].done()) {
          // Check post-t1 suffix match ending at [...hist, root, t1]
          const int32_t c2[2] = {root_tok, t1};
          const SuffixMatch m1 = find_longest_suffix(rq(rs[i]).hist, c2, 2, cap_burst - 1, D.vocab, eos_tok, sfx_agree_m);
          sfx_prev[i] = m1;
          if (m1.m >= sfx_take_m + 1 && m1.len >= 3) {
            const int want_total = (m1.len + 1 >= sfx_min_burst && cap_burst > cap_base) ? cap_burst : cap_base;
            const int add_n = std::min(m1.len, std::max(0, want_total - 1));
            if (add_n >= 2) {
              sfx_trees[i] = bt;
              append_chain_suffix(sfx_trees[i], m1.toks.data(), add_n);
              sfx_done[i] = 1;
            }
          }
        }
        if (sfx_done[i] && ple_ahead_on()) {
          if (ple_seen[i] < sfx_trees[i].nodes.size()) ple_ahead_nodes(rq(rs[i]), sfx_trees[i], ple_seen[i]);
          ple_seen[i] = sfx_trees[i].nodes.size();
        }
      }
    }
    // DMTP (Experimental: Native MTP T1 + DFlash2 Parallel Continuation): collects Worker-0 async draft
    // right after pass-0 MTP & 0-ms suffix takeover, gated by T1 confidence so low-confidence prose
    // windows fall back cleanly to cheap sequential Native MTP passes.
    static const bool dmtp_force_t1 = [] {
      const char* s = std::getenv("VX_DMTP_FORCE_T1");
      return s && *s && std::atoi(s) != 0;
    }();
    const bool dmtp_gram_ok = (cfgs[0] != nullptr && cfgs[0]->grammar != nullptr && sts[0] != nullptr &&
                               pols[0].kind == ProposalMode::Deterministic);
    if (d2_dmtp_on && !sfx_done[0] && eff_pols[0].chain() && (!host_q[0] || dmtp_gram_ok) && !dev_q[0] &&
        (!dev_det[0] || dmtp_gram_ok) &&
        !rootq.empty() && rootq[0].ok && rootq[0].dmtp_hid_staged && cap_dmtp >= 2) {
      const DraftTree& bt = bs[0].tree();
      const int32_t eos_tok = E ? E->eos : -1;
      bool have_t1 = (bt.nodes.size() >= 2);
      int32_t t1_tok = have_t1 ? bt.nodes[1].token : -1;
      float t1_p = have_t1 ? static_cast<float>(bt.nodes[1].path_q) : 0.0f;
      bool forced_t1 = false;
      if (!have_t1 && !dmtp_gram_ok && dmtp_force_t1 && !rootq[0].tok.empty() && rootq[0].tok[0] >= 0) {
        t1_tok = rootq[0].tok[0];
        t1_p = rootq[0].p.empty() ? 0.5f : rootq[0].p[0];
        have_t1 = true;
        forced_t1 = true;
      }
      if (have_t1 && t1_tok != eos_tok) {
        const bool is_rel = (cfgs[0] != nullptr && cfgs[0]->relaxed());
        const float min_t1 = dflash2::dmtp_min_t1_p(dflash2_sess, is_rel);
        if (!dmtp_gram_ok && t1_p < min_t1) {
          dflash2::note_dmtp_skip_low_t1(dflash2_sess);
        } else {
          std::vector<int32_t> ext_toks;
          std::vector<float> ext_q;
          std::vector<dflash2::DmtpFreeSlotBranch> dmtp_branches;
          std::vector<int32_t> dmtp_topi;
          double dms = 0.0;
          const int max_ver_rows = std::min(Rm, Rw);
          const int max_br = std::max(0, sc.max_save);
          if (dflash2::propose_dmtp_chain(dflash2_sess, rs[0], roots[0], rq(rs[0]).pos,
                                          t1_tok, t1_p, cap_dmtp, eos_tok, is_rel, ext_toks, ext_q, &dms,
                                          dmtp_gram_ok ? nullptr : &dmtp_branches, max_ver_rows, max_br, &buckets,
                                          dmtp_gram_ok ? &dmtp_topi : nullptr)) {
            draft_ms_sum += dms;
            if (dmtp_gram_ok) {
              static const bool gram_jump_on = [] {
                const char* s = std::getenv("VX_GRAMMAR_JUMP");
                return !s || !*s || std::atoi(s) != 0;
              }();
              const Grammar& gram = *cfgs[0]->grammar;
              const int cap_ext = std::max(0, cap_dmtp - 1);
              const int d2_pos = static_cast<int>(std::min<size_t>(
                  static_cast<size_t>(cap_ext),
                  std::max(ext_toks.size(), dmtp_topi.size() / 16)));
              const int m_pos = gram_jump_on ? cap_ext : d2_pos;
              std::vector<int32_t> gchain;
              std::vector<float> gq;
              gchain.reserve(static_cast<size_t>(m_pos));
              gq.reserve(static_cast<size_t>(m_pos));
              with_req_slot(rs[0], [&] {
                uint64_t gs = advance(advance(*sts[0], *cfgs[0], roots[0]), *cfgs[0], t1_tok).grammar_state;
                double running_pq = static_cast<double>(std::clamp(t1_p, 1e-6f, 1.0f));
                for (int c = 0; c < m_pos; ) {
                  if (c >= 6 && running_pq < 0.01) break;
                  int32_t pick = -1;
                  float pick_q = 0.99f;
                  if (c < static_cast<int>(ext_toks.size())) {
                    const int32_t cand = ext_toks[static_cast<size_t>(c)];
                    if (cand >= 0 && cand < eff_v && gram.is_allowed(gs, cand)) {
                      pick = cand;
                      pick_q = (c < static_cast<int>(ext_q.size()) && ext_q[static_cast<size_t>(c)] > 0.f)
                                   ? ext_q[static_cast<size_t>(c)]
                                   : 0.99f;
                    }
                  }
                  if (pick < 0 && static_cast<size_t>(c + 1) * 16 <= dmtp_topi.size()) {
                    const size_t base = static_cast<size_t>(c) * 16;
                    for (size_t j = 0; j < 16; ++j) {
                      const int32_t cand = dmtp_topi[base + j];
                      if (cand >= 0 && cand < eff_v && gram.is_allowed(gs, cand)) {
                        pick = cand;
                        pick_q = 0.75f;
                        break;
                      }
                    }
                  }
                  if (pick >= 0) {
                    gchain.push_back(pick);
                    gq.push_back(pick_q);
                    running_pq *= static_cast<double>(std::clamp(pick_q, 1e-6f, 1.0f));
                    ++c;
                    if (eos_tok >= 0 && pick == eos_tok) break;
                    gs = gram.advance(gs, pick);
                    continue;
                  }
                  if (gram_jump_on) {
                    const auto jf = gram.forced_tokens(gs, m_pos - c);
                    if (jf.empty()) break;
                    bool hit_eos = false;
                    for (int32_t ft : jf) {
                      if (ft < 0 || ft >= eff_v) { hit_eos = true; break; }
                      gchain.push_back(ft);
                      gq.push_back(0.995f);
                      running_pq *= 0.995;
                      ++c;
                      if (eos_tok >= 0 && ft == eos_tok) { hit_eos = true; break; }
                      gs = gram.advance(gs, ft);
                    }
                    if (hit_eos) break;
                    continue;
                  }
                  const int32_t single = gram.unique_allowed_token(gs);
                  if (single < 0 || single >= eff_v) break;
                  gchain.push_back(single);
                  gq.push_back(0.99f);
                  running_pq *= 0.99;
                  ++c;
                  if (eos_tok >= 0 && single == eos_tok) break;
                  gs = gram.advance(gs, single);
                }
              });
              if (!gchain.empty()) {
                const int g_keep = dflash2::select_grammar_cutoff(dflash2_sess, gq, true, t1_p, m_pos);
                if (g_keep < static_cast<int>(gchain.size())) {
                  gchain.resize(static_cast<size_t>(g_keep));
                  gq.resize(static_cast<size_t>(g_keep));
                }
              }
              ext_toks = std::move(gchain);
              ext_q = std::move(gq);
              dmtp_branches.clear();
            }
            sfx_trees[0] = bt;
            if (forced_t1) {
              append_chain_suffix(sfx_trees[0], &t1_tok, 1);
            } else {
              // Ensure any pending TreeBuilder leaf on bt (e.g. T1) is unpruned even when ext_toks is empty.
              append_chain_suffix(sfx_trees[0], nullptr, 0);
            }
            if (!ext_toks.empty())
              append_chain_suffix(sfx_trees[0], ext_toks.data(), static_cast<int>(ext_toks.size()));
            // Attach Free-Slot Top-2 sibling branches (0.00 ms extra verify cost inside the already-chosen bucket).
            if (!dmtp_branches.empty() && !ext_toks.empty()) {
              std::vector<int32_t> chain_nodes;
              chain_nodes.reserve(sfx_trees[0].nodes.size());
              int32_t cur = 0;
              chain_nodes.push_back(0);
              while (true) {
                int32_t nxt = -1;
                for (int32_t c : sfx_trees[0].nodes[static_cast<size_t>(cur)].children) {
                  if (c > 0 && static_cast<size_t>(c) < sfx_trees[0].nodes.size() &&
                      !sfx_trees[0].nodes[static_cast<size_t>(c)].pruned) {
                    nxt = c;
                    break;
                  }
                }
                if (nxt < 0) break;
                chain_nodes.push_back(nxt);
                cur = nxt;
              }
              for (const auto& br : dmtp_branches) {
                if (static_cast<int>(sfx_trees[0].nodes.size()) >= max_ver_rows) break;
                const size_t par_pos = static_cast<size_t>(1 + br.chain_ext_idx);
                if (br.chain_ext_idx < 0 || par_pos >= chain_nodes.size()) continue;
                if (br.token < 0 || br.token >= D.vocab) continue;
                const int32_t par_idx = chain_nodes[par_pos];
                bool dup = false;
                for (int32_t c : sfx_trees[0].nodes[static_cast<size_t>(par_idx)].children) {
                  if (c >= 0 && static_cast<size_t>(c) < sfx_trees[0].nodes.size() &&
                      sfx_trees[0].nodes[static_cast<size_t>(c)].token == br.token) {
                    dup = true;
                    break;
                  }
                }
                if (dup) continue;
                const int32_t new_idx = static_cast<int32_t>(sfx_trees[0].nodes.size());
                const int32_t par_depth = sfx_trees[0].nodes[static_cast<size_t>(par_idx)].depth;
                sfx_trees[0].nodes[static_cast<size_t>(par_idx)].expanded = true;
                sfx_trees[0].nodes[static_cast<size_t>(par_idx)].kind = ProposalMode::Deterministic;
                sfx_trees[0].nodes[static_cast<size_t>(par_idx)].children.push_back(new_idx);
                sfx_trees[0].nodes[static_cast<size_t>(par_idx)].order.push_back(new_idx);
                DraftNode nd;
                nd.token = br.token;
                nd.parent = par_idx;
                nd.depth = par_depth + 1;
                nd.id = new_idx;
                nd.path_q = static_cast<double>(br.path_q);
                nd.kind = ProposalMode::Deterministic;
                nd.pruned = false;
                nd.expanded = false;
                sfx_trees[0].nodes.push_back(std::move(nd));
                sfx_trees[0].inclusion.push_back(new_idx);
              }
            }
            sfx_done[0] = 1;
            if (ple_ahead_on()) {
              if (ple_seen[0] < sfx_trees[0].nodes.size()) ple_ahead_nodes(rq(rs[0]), sfx_trees[0], ple_seen[0]);
              ple_seen[0] = sfx_trees[0].nodes.size();
            }
          }
        }
      }
    } else if (d2_dmtp_batch_on) {
      // Multi-slot Batched DMTP (N = 2..8 concurrent requests or tail N = 1 on slot > 0 in ONE GPU pass):
      const int max_slots = dflash2::dmtp_max_batch_slots(dflash2_sess);
      const int min_batch_cap = (N > 1) ? dflash2::dmtp_batch_min_cap(dflash2_sess) : 2;
      bool any_cap_elig = false;
      for (size_t i = 0; i < N; ++i) {
        if (rs[i] < 0 || rs[i] >= max_slots || !eff_pols[i].chain() || host_q[i] || dev_q[i] || dev_det[i]) continue;
        const int ctx_room_i = (E && E->cfg.max_context > 0) ? std::max(0, E->cfg.max_context - 1 - rq(rs[i]).pos) : 7;
        const int cap_chk = (N == 1)
            ? std::max(0, std::min<int>({std::max<int>({pols[i].max_nodes, eff_pols[i].max_nodes, eff_pols[i].burst_max_nodes}),
                                         std::min(Rm, Rw) - 1, ctx_room_i}))
            : std::max(0, std::min<int>({eff_pols[i].max_nodes, (std::min(Rm, Rw) / static_cast<int>(N)) - 1, ctx_room_i}));
        if (cap_chk >= min_batch_cap) {
          any_cap_elig = true;
          break;
        }
      }
      d2_dmtp_bypass_next = (N > 1 && !any_cap_elig);
      const int32_t eos_tok = E ? E->eos : -1;
      std::vector<dflash2::DmtpBatchReq> breqs;
      std::vector<size_t> b_idx;
      std::vector<uint8_t> b_forced;
      breqs.reserve(N);
      b_idx.reserve(N);
      b_forced.reserve(N);
      bool any_pass_t1 = false;
      for (size_t i = 0; i < N; ++i) {
        if (d2_dmtp_bypass_next) break;
        if (sfx_done[i] || !eff_pols[i].chain() || host_q[i] || dev_q[i] || dev_det[i]) continue;
        if (i >= rootq.size() || !rootq[i].ok || !rootq[i].dmtp_hid_staged) continue;
        if (rs[i] < 0 || rs[i] >= max_slots) continue;
        const int ctx_room = (E && E->cfg.max_context > 0) ? std::max(0, E->cfg.max_context - 1 - rq(rs[i]).pos) : 7;
        const int cap_i = (N == 1)
            ? std::max(0, std::min<int>({std::max<int>({pols[i].max_nodes, eff_pols[i].max_nodes, eff_pols[i].burst_max_nodes}),
                                         std::min(Rm, Rw) - 1, ctx_room}))
            : std::max(0, std::min<int>({eff_pols[i].max_nodes, (std::min(Rm, Rw) / static_cast<int>(N)) - 1, ctx_room}));
        if (cap_i < min_batch_cap) continue;
        const DraftTree& bt = bs[i].tree();
        bool have_t1 = (bt.nodes.size() >= 2);
        int32_t t1_tok = have_t1 ? bt.nodes[1].token : -1;
        float t1_p = have_t1 ? static_cast<float>(bt.nodes[1].path_q) : 0.0f;
        uint8_t forced_t1 = 0;
        if (!have_t1 && dmtp_force_t1 && !rootq[i].tok.empty() && rootq[i].tok[0] >= 0) {
          t1_tok = rootq[i].tok[0];
          t1_p = rootq[i].p.empty() ? 0.5f : rootq[i].p[0];
          have_t1 = true;
          forced_t1 = 1;
        }
        if (!have_t1 || t1_tok == eos_tok) continue;
        const bool is_rel = (cfgs[i] != nullptr && cfgs[i]->relaxed());
        const float min_t1 = dflash2::dmtp_min_t1_p(dflash2_sess, is_rel);
        if (t1_p >= min_t1) any_pass_t1 = true;
        dflash2::DmtpBatchReq br{};
        br.req = rs[i];
        br.root_token = roots[i];
        br.root_pos = rq(rs[i]).pos;
        br.t1_token = t1_tok;
        br.t1_prob = t1_p;
        // Allow asymmetric joint knapsack reallocation across shared verify rows while keeping M_tot <= 8 (HALF_M MMA!)
        if (N > 1) {
          const int max_ver_tot = std::min(Rm, Rw);
          const int asym_cap = std::max(cap_i, std::min({static_cast<int>(pols[i].max_nodes),
                                                         static_cast<int>(pols[i].max_depth),
                                                         max_ver_tot - 2 * static_cast<int>(N) + 1,
                                                         (8 / static_cast<int>(N)) + 1,
                                                         ctx_room}));
          br.cap = asym_cap;
        } else {
          br.cap = cap_i;
        }
        br.eos_token = eos_tok;
        br.is_relaxed = is_rel;
        breqs.push_back(br);
        b_idx.push_back(i);
        b_forced.push_back(forced_t1);
      }
      if (!breqs.empty() && !any_pass_t1) {
        dflash2::note_dmtp_skip_low_t1(dflash2_sess);
      } else if (!breqs.empty()) {
        std::vector<std::vector<int32_t>> ext_toks_all;
        std::vector<std::vector<float>> ext_q_all;
        std::vector<uint8_t> handled;
        double dms = 0.0;
        const int max_win_rows = std::min(Rm, Rw);
        auto worst_mtp_rows = [&](size_t i) -> int {
          if (sfx_done[i]) return static_cast<int>(sfx_trees[i].nodes.size());
          if (bs[i].done()) return static_cast<int>(bs[i].tree().nodes.size());
          const int ctx_room_i = (E && E->cfg.max_context > 0) ? std::max(0, E->cfg.max_context - 1 - rq(rs[i]).pos) : 7;
          int lim_i = std::max<int>(eff_pols[i].max_nodes, eff_pols[i].burst_max_nodes);
          if (sfx_eligible(i)) lim_i = std::max(lim_i, sfx_max_cap(i, true));
          return 1 + std::max(0, std::min<int>({lim_i, ctx_room_i, max_win_rows - 1}));
        };
        int reserved_other = 0;
        for (size_t i = 0; i < N; ++i) {
          if (std::find(b_idx.begin(), b_idx.end(), i) == b_idx.end()) {
            reserved_other += worst_mtp_rows(i);
          }
        }
        const int batch_row_budget = max_win_rows - reserved_other;
        if (batch_row_budget >= static_cast<int>(2 * breqs.size()) &&
            dflash2::propose_dmtp_batch(dflash2_sess, breqs, ext_toks_all, ext_q_all, handled, &dms, batch_row_budget)) {
          draft_ms_sum += dms;
          std::vector<int> breq_of(N, -1);
          for (size_t k = 0; k < breqs.size(); ++k) breq_of[b_idx[k]] = static_cast<int>(k);
          int total_est = 0;
          for (size_t i = 0; i < N; ++i) {
            const int k = breq_of[i];
            if (k >= 0 && handled[static_cast<size_t>(k)]) {
              const size_t ku = static_cast<size_t>(k);
              total_est += static_cast<int>(bs[i].tree().nodes.size()) + (b_forced[ku] ? 1 : 0) +
                           static_cast<int>(ext_toks_all[ku].size());
            } else {
              total_est += worst_mtp_rows(i);
            }
          }
          while (total_est > max_win_rows) {
            size_t best_k = breqs.size();
            size_t best_len = 0;
            for (size_t k = 0; k < breqs.size(); ++k) {
              if (handled[k] && ext_toks_all[k].size() > best_len) {
                best_len = ext_toks_all[k].size();
                best_k = k;
              }
            }
            if (best_k == breqs.size()) break;
            ext_toks_all[best_k].pop_back();
            if (ext_q_all[best_k].size() > ext_toks_all[best_k].size()) ext_q_all[best_k].pop_back();
            --total_est;
          }
          for (size_t k = 0; k < breqs.size(); ++k) {
            if (!handled[k]) continue;
            const size_t idx = b_idx[k];
            sfx_trees[idx] = bs[idx].tree();
            if (b_forced[k]) append_chain_suffix(sfx_trees[idx], &breqs[k].t1_token, 1);
            else append_chain_suffix(sfx_trees[idx], nullptr, 0);
            if (!ext_toks_all[k].empty()) {
              append_chain_suffix(sfx_trees[idx], ext_toks_all[k].data(), static_cast<int>(ext_toks_all[k].size()));
            }
            sfx_done[idx] = 1;
            if (ple_ahead_on()) {
              if (ple_seen[idx] < sfx_trees[idx].nodes.size()) ple_ahead_nodes(rq(rs[idx]), sfx_trees[idx], ple_seen[idx]);
              ple_seen[idx] = sfx_trees[idx].nodes.size();
            }
          }
        }
      }
    }
    // tree passes: every request's wanted nodes in one MTP pass
    for (;;) {
      std::vector<WRow> rows;
      std::vector<WReq> wr;
      std::vector<std::pair<size_t, std::vector<int32_t>>> asked;
      for (size_t i = 0; i < N; ++i) {
        if (sfx_done[i] || bs[i].done()) continue;
        const DraftTree& t = bs[i].tree();
        const int first = static_cast<int>(rows.size());
        std::vector<int32_t> nodes;
        for (int32_t v : bs[i].want()) {
          if (static_cast<int>(rows.size()) >= Rmtp) break;
          const DraftNode& nv = t.nodes[static_cast<size_t>(v)];
          WRow w;
          w.req = rs[i];
          w.pos = t.root_pos + nv.depth - 1;  // MTP position of the step that drafts v's children
          w.parent = -1;
          w.token = nv.token;
          w.cert = false;
          w.base = rq(rs[i]).n_mtp;
          std::vector<int32_t> path;
          for (int k = nv.parent; k > 0; k = t.nodes[static_cast<size_t>(k)].parent) path.push_back(k);
          for (size_t k = path.size(); k-- > 0;) w.anc.push_back(-1 - node_slot(rs[i], path[k]));
          w.anc.push_back(static_cast<int32_t>(rows.size()));
          w.slot = node_slot(rs[i], v);
          w.oslot = w.slot;
          w.src = m_multi + static_cast<size_t>(nv.parent == 0 ? root_slot(rs[i]) : node_slot(rs[i], nv.parent)) * D.HCH;
          rows.push_back(std::move(w));
          nodes.push_back(v);
        }
        if (nodes.size() != bs[i].want().size()) fail_resource(rs[i], "spec: a drafter pass needs more than {} rows", Rmtp);
        wr.push_back({first, static_cast<int>(nodes.size()), 0, rs[i]});
        asked.push_back({i, nodes});
      }
      if (rows.empty()) break;
      const int R = bucket_for(mbuckets, static_cast<int>(rows.size()));
      fill_mtp_all(rows, wr, R, 4 * static_cast<int>(rows.size()), MtpStepKind::Full);
      gmark(G_TREE_HOST);
      double ms = 0;
      launch_mtp_all(false, R, &ms);
      draft_ms_sum += ms;
      gmark(G_TREE_GPU);
      if (gts.live) ++gts.tree_passes;
      int row = 0;
      std::vector<DsDraw> dl;
      std::vector<std::pair<size_t, size_t>> dli;  // (request index, its draws in dl from)
      for (auto& [i, nodes] : asked) {
        if (dev_q[i]) {
          ensure_mtp_logits();
          dli.push_back({i, dl.size()});
          const DraftTree& t = bs[i].tree();
          for (size_t j = 0; j < nodes.size(); ++j, ++row) {
            const int32_t v = nodes[j];
            if (qnext >= qend) fail_resource(rs[i], "spec: more sampled drafter rows than the device sampler holds ({})", qend - qbase);
            const int slot = qnext++;
            VX_CK(cudaMemcpyAsync(ds_qrows + static_cast<size_t>(slot) * D.vocab, logits + static_cast<size_t>(row) * D.vocab, sizeof(float) * D.vocab,
                                  cudaMemcpyDeviceToDevice, st));
            const DraftNode& nv = t.nodes[static_cast<size_t>(v)];
            dl.push_back({i, v, slot, bs[i].draws()[j], t.root_pos + nv.depth + 1, nv.id, state_at(i, t, v)});
            set_qslot(i, v, slot);
          }
          continue;
        }
        if (dev_det[i]) {  // the pass's rows sit in temporary slots until their lists are read back
          ensure_mtp_logits();
          std::vector<DsDraw> ql;
          const DraftTree& t = bs[i].tree();
          for (size_t j = 0; j < nodes.size(); ++j, ++row) {
            const int slot = ds_qcap + row;
            VX_CK(cudaMemcpyAsync(ds_qrows + static_cast<size_t>(slot) * D.vocab, logits + static_cast<size_t>(row) * D.vocab, sizeof(float) * D.vocab,
                                  cudaMemcpyDeviceToDevice, st));
            const DraftNode& nv = t.nodes[static_cast<size_t>(nodes[j])];
            ql.push_back({i, nodes[j], slot, 0, t.root_pos + nv.depth + 1, nv.id, state_at(i, t, nodes[j])});
          }
          const auto ql_res = ds_q_lists(ql, rs, cfgs, dparams);
          with_req_slot(rs[i], [&] { bs[i].feed(ql_res); });
          continue;
        }
        std::vector<Dist> qs;
        for (int32_t v : nodes) {
          qs.push_back(q_of_row(i, row++, bs[i].tree(), v));
          if (pw_mode() && N == 1) pw_note_q(v, qs.back());
          if (i == 0 && d2_hybrid_on) {
            const auto& nv = bs[0].tree().nodes[static_cast<size_t>(v)];
            d2_note_mtp_dist(qs.back(), bs[0].tree().root_pos + nv.depth + 1);
          }
        }
        with_req_slot(rs[i], [&] { bs[i].feed(qs); });
        // Synergy 1C: Mid-Chain 0-ms Suffix Takeover inside MTP loop (exact history match has priority!)
        if (sfx_eligible(i) && !sfx_done[i] && !bs[i].done()) {
          const DraftTree& bt = bs[i].tree();
          const int cur_d = bt.draft_nodes();
          const int cap_burst = sfx_max_cap(i, true);
          const int cap_base = sfx_max_cap(i, false);
          if (cur_d >= 2 && cur_d < cap_burst) {
            const int32_t last_tok = bt.nodes.back().token;
            const int32_t eos_tok = E ? E->eos : -1;
            bool took_mid = false;
            if (sfx_prev[i].m >= sfx_agree_m && sfx_prev[i].len >= 2 && sfx_prev[i].toks[0] == last_tok) {
              const int avail_rem = sfx_prev[i].len - 1;
              const int want_total = (sfx_prev[i].m >= sfx_take_m && cur_d + avail_rem >= sfx_min_burst && cap_burst > cap_base) ? cap_burst : cap_base;
              const int add_n = std::min(avail_rem, std::max(0, want_total - cur_d));
              if (add_n >= 2) {
                sfx_trees[i] = bt;
                append_chain_suffix(sfx_trees[i], sfx_prev[i].toks.data() + 1, add_n);
                sfx_done[i] = 1;
                took_mid = true;
              }
            }
            if (!took_mid) {
              std::array<int32_t, 48> cbuf{};
              const int clen = extract_chain_tokens(bt, cbuf);
              const SuffixMatch mc = find_longest_suffix(rq(rs[i]).hist, cbuf.data(), clen, cap_burst - cur_d, D.vocab, eos_tok, sfx_agree_m);
              sfx_prev[i] = mc;
              if (mc.m >= sfx_take_m && mc.len >= 2) {
                const int want_total = (cur_d + mc.len >= sfx_min_burst && cap_burst > cap_base) ? cap_burst : cap_base;
                const int add_n = std::min(mc.len, std::max(0, want_total - cur_d));
                if (add_n >= 2) {
                  sfx_trees[i] = bt;
                  append_chain_suffix(sfx_trees[i], mc.toks.data(), add_n);
                  sfx_done[i] = 1;
                }
              }
            }
            if (sfx_done[i] && ple_ahead_on()) {
              if (ple_seen[i] < sfx_trees[i].nodes.size()) ple_ahead_nodes(rq(rs[i]), sfx_trees[i], ple_seen[i]);
              ple_seen[i] = sfx_trees[i].nodes.size();
            }
          }
        }
        // 4+1 Async MTP + DFlash2 Collaborative Handoff: runs AFTER 0-ms exact suffix match so we never
        // preempt exact history suffix bursts, while splicing aux GPU 0's parallel 15-token predictions otherwise!
        if (d2_hybrid_on && i == 0 && !sfx_done[0] && !d2_tried[0] &&
            eff_pols[0].chain() && !host_q[0] && !dev_q[0] && !dev_det[0]) {
          const DraftTree& bt = bs[0].tree();
          const int cur_d = bt.draft_nodes();
          if (cur_d >= d2_handoff_d && (!bs[0].done() || cur_d >= static_cast<int>(eff_pols[0].max_nodes))) {
            std::array<int32_t, 48> cbuf{};
            const int clen = extract_chain_tokens(bt, cbuf, true);
            if (clen >= d2_handoff_d + 1) {
              const int ctx_room = (E && E->cfg.max_context > 0) ? std::max(0, E->cfg.max_context - 1 - rq(rs[0]).pos) : 15;
              const int cap_burst = std::min<int>({15, std::min(Rm, Rw) - 1, ctx_room});
              const int32_t eos_tok = E ? E->eos : -1;
              const bool is_rel = (cfgs[0] != nullptr && cfgs[0]->relaxed());
              const double cur_pq = bt.nodes.empty() ? 1.0 : bt.nodes.back().path_q;
              std::vector<int32_t> ext_toks;
              std::vector<float> ext_q;
              double wms = 0.0;
              const int hrc = dflash2::try_handoff(dflash2_sess, rs[0], roots[0], rq(rs[0]).pos,
                                                   cbuf.data() + 1, clen - 1, cur_pq, cap_burst, eos_tok, is_rel,
                                                   ext_toks, ext_q, &wms);
              draft_ms_sum += wms;
              if (hrc != 0) d2_tried[0] = 1;
              if (hrc == 2) {
                sfx_trees[0] = bt;
                if (!ext_toks.empty())
                  append_chain_suffix(sfx_trees[0], ext_toks.data(), static_cast<int>(ext_toks.size()));
                sfx_done[0] = 1;
                if (ple_ahead_on()) {
                  if (ple_seen[0] < sfx_trees[0].nodes.size()) ple_ahead_nodes(rq(rs[0]), sfx_trees[0], ple_seen[0]);
                  ple_seen[0] = sfx_trees[0].nodes.size();
                }
              }
            } else {
              d2_tried[0] = 1;
            }
          }
        }
      }
      if (!dl.empty()) {
        const auto drawn = ds_draw_nodes(dl, rs, cfgs, dparams);
        for (size_t k = 0; k < dli.size(); ++k) {
          const size_t from = dli[k].second, to = k + 1 < dli.size() ? dli[k + 1].second : dl.size();
          const size_t ri = dli[k].first;
          with_req_slot(rs[ri], [&] {
            bs[ri].feed_drawn(std::vector<std::vector<std::pair<int32_t, double>>>(
                drawn.begin() + static_cast<std::ptrdiff_t>(from),
                drawn.begin() + static_cast<std::ptrdiff_t>(to)));
          });
        }
      }
      ple_ahead_new();
    }
    for (size_t i = 0; i < N; ++i) {
      out[i] = sfx_done[i] ? std::move(sfx_trees[i]) : bs[i].take();
      // Synergy 2 (Free Bucket Padding) & Synergy 3 (R=8 -> R=16 High-Confidence Suffix Burst)
      if (sfx_eligible(i) && !sfx_done[i]) {
        const int cur_d = out[i].draft_nodes();
        const int cur_rows = cur_d + 1;
        const int bkt = target_bucket_of_rows(cur_rows);
        const int cap_base = sfx_max_cap(i, false);
        const int cap_burst = sfx_max_cap(i, true);
        const int free_cap = std::min(bkt - 1, cap_base);
        const int max_want = std::max(free_cap, cap_burst > cap_base ? cap_burst : 0);
        if (cur_d < max_want && !out[i].nodes.empty()) {
          const int32_t eos_tok = E ? E->eos : -1;
          if (eos_tok < 0 || out[i].nodes.back().token != eos_tok) {
            std::array<int32_t, 48> cbuf{};
            const int clen = extract_chain_tokens(out[i], cbuf, false);
            const SuffixMatch mp = find_longest_suffix(rq(rs[i]).hist, cbuf.data(), clen, max_want - cur_d, D.vocab, eos_tok, sfx_pad_m);
            int add_n = 0;
            if (mp.m >= sfx_take_m && cap_burst > cap_base && cur_d + mp.len >= sfx_min_burst) {
              add_n = std::min(mp.len, cap_burst - cur_d);
            } else if (cur_d < free_cap && mp.m >= sfx_pad_m && mp.len > 0) {
              add_n = std::min(mp.len, free_cap - cur_d);
            }
            if (add_n > 0) {
              const size_t before_n = out[i].nodes.size();
              append_chain_suffix(out[i], mp.toks.data(), add_n);
              if (ple_ahead_on()) ple_ahead_nodes(rq(rs[i]), out[i], before_n);
            }
          }
        }
      }
    }
    if (pw_mode() && N == 1) pw_dt = out[0], pw_armed = true;  // L1
    gmark(G_TREE_HOST);
    return out;
  }

  // ---- drafter logits over a given tree (distribution tests) -------------------------------------------------------
  std::vector<int32_t> dl_done;  // nodes of the current fixed tree whose MTP step ran (their multi is in their slot)
  std::vector<float> dl_root;    // root logits from pass 0
  std::vector<std::vector<float>> drafter_logits(int req, const DraftTree& t, const std::vector<int32_t>& nodes) {
    if (m_pph) fail("spec: drafter_logits needs the full-vocabulary draft head (not --draft-pph)");
    if (!mtp) fail("spec: no drafter");
    if (t.nodes.empty()) fail("spec: drafter_logits called with empty tree");
    for (int32_t v : nodes) {
      if (v < 0 || static_cast<size_t>(v) >= t.nodes.size())
        fail("spec: drafter_logits node index {} out of range (size {})", v, t.nodes.size());
    }
    drop_pass0();
    SReq& q = rq(req);
    if (!q.pend.empty()) {  // first call: true steps up to the root
      if (q.pend.back().token >= 0) fail("spec: request {} is not waiting for a root", req);
      q.pend.back().token = t.nodes[0].token;
      auto rootq = run_true_steps({req}, false, {1});
      dl_root = std::move(rootq[0].z);
      dl_done.assign(1, 0);
      q.mslot.clear();
      q.mnext = 1;
    }
    std::vector<std::vector<float>> out(nodes.size());
    std::vector<int32_t> todo;
    for (size_t k = 0; k < nodes.size(); ++k) {
      if (nodes[k] == 0) out[k] = dl_root;
      else todo.push_back(nodes[k]);
    }
    std::map<int32_t, std::vector<float>> got;
    while (!todo.empty()) {
      std::vector<WRow> rows;
      std::vector<int32_t> pass;
      std::vector<int32_t> rest;
      for (int32_t v : todo) {
        const DraftNode& nv = t.nodes[static_cast<size_t>(v)];
        const bool parent_ready = std::find(dl_done.begin(), dl_done.end(), nv.parent) != dl_done.end();
        if (!parent_ready || static_cast<int>(rows.size()) >= Rmtp) {
          rest.push_back(v);
          continue;
        }
        WRow w;
        w.req = req;
        w.pos = t.root_pos + nv.depth - 1;
        w.token = nv.token;
        w.base = q.n_mtp;
        std::vector<int32_t> path;
        for (int k = nv.parent; k > 0; k = t.nodes[static_cast<size_t>(k)].parent) path.push_back(k);
        for (size_t k = path.size(); k-- > 0;) w.anc.push_back(-1 - node_slot(req, path[k]));
        w.anc.push_back(static_cast<int32_t>(rows.size()));
        w.slot = node_slot(req, v);
        w.oslot = w.slot;
        w.src = m_multi + static_cast<size_t>(nv.parent == 0 ? root_slot(req) : node_slot(req, nv.parent)) * D.HCH;
        rows.push_back(std::move(w));
        pass.push_back(v);
      }
      if (pass.empty()) fail("spec: drafter_logits: a node's parent was never computed");
      const int R = bucket_for(mbuckets, static_cast<int>(rows.size()));
      fill_mtp_all(rows, {{0, static_cast<int>(rows.size()), 0, req}}, R, 4 * static_cast<int>(rows.size()), MtpStepKind::Full);
      double ms = 0;
      launch_mtp_all(false, R, &ms);
      draft_ms_sum += ms;
      ensure_mtp_logits(true);
      for (size_t k = 0; k < pass.size(); ++k) {
        std::vector<float> z(static_cast<size_t>(D.vocab));
        VX_CK(cudaMemcpy(z.data(), logits + k * D.vocab, sizeof(float) * D.vocab, cudaMemcpyDeviceToHost));
        got[pass[k]] = std::move(z);
        dl_done.push_back(pass[k]);
      }
      todo = rest;
    }
    for (size_t k = 0; k < nodes.size(); ++k)
      if (nodes[k] != 0) out[k] = got.at(nodes[k]);
    return out;
  }

  // ---- verify --------------------------------------------------------------------------------------------------------
  template <class Sel>
  static bool sel_is_disabled(const Sel& sel, const char* name) {
    if constexpr (requires { sel.has_disable(name); }) {
      return sel.has_disable(name);
    }
    if constexpr (requires { sel.disabled(name); }) {
      if (sel.disabled(name)) return true;
    }
    return std::find(sel.disable.begin(), sel.disable.end(), name) != sel.disable.end() ||
           std::find(sel.disable.begin(), sel.disable.end(), "all") != sel.disable.end() ||
           std::find(sel.disable.begin(), sel.disable.end(), "*") != sel.disable.end();
  }

  void pp_verify_launch(int lane, const std::vector<VerifyItem>& items) {
    if (lane < 0 || lane > 1) fail("pp-lane: invalid lane {}", lane);
    if (!pp_lanes_available()) fail("pp-lane: unavailable on this engine");
    PpLaneRec& L = pp_lane[lane];
    PpLaneRec& O = pp_lane[1 - lane];
    if (L.active) fail("pp-lane: lane {} already active", lane);
    if (pw_overlap()) pw_require_idle();
    if (items.empty()) fail("spec: verify() called with empty items");
    if (static_cast<int>(items.size()) > nreq_grid())
      fail_resource(items.back().req, "spec: {} requests in a window, the limit is {}", items.size(), nreq_grid());
    for (const auto& item : items) {
      if (!item.tree || item.tree->nodes.empty()) fail("spec: verify item for request {} has null/empty tree", item.req);
    }
    for (size_t a = 0; a < items.size(); ++a)
      for (size_t b = a + 1; b < items.size(); ++b)
        if (items[a].req == items[b].req) fail("spec: request {} twice in one window", items[a].req);
    for (const auto& item : items) {
      if (item.allow_pruning) fail_request(item.req, "spec: pipeline Tree requires allow_pruning=false");
      if (O.active) {
        for (int oreq : O.reqs)
          if (oreq == item.req) fail("pp-lane: request {} already in flight on peer lane", item.req);
      }
      const float eff_rr = item.relax_r >= 0.f ? item.relax_r : (item.cfg ? item.cfg->relax_r : 0.f);
      const bool any_rel = eff_rr > 0.f || (item.cfg && item.cfg->relaxed());
      if (any_rel) {
        if (E && (sel_is_disabled(E->cfg.sel, "relax") || sel_is_disabled(E->cfg.sel, "spec_relax")))
          fail_request(item.req, "spec: relaxed acceptance is disabled");
        if (item.cfg && (item.cfg->grammar != nullptr || !item.cfg->greedy()))
          fail_request(item.req, "spec: relaxed acceptance requires unshaped greedy sampling without grammar");
        if (E) E->record_lossy("relax");
      }
    }
    L = {};
    L.t_start = std::chrono::steady_clock::now();
    L.items_copy = items;
    L.row_of.assign(items.size(), {});
    L.reqs.reserve(items.size());
    for (const auto& vi : items) L.reqs.push_back(vi.req);
    std::vector<WRow> rows;
    std::vector<WReq> wr;
    int save_next = 0;
    const int slot_base = lane * Rm;
    for (size_t it = 0; it < items.size(); ++it) {
      const VerifyItem& vi = items[it];
      const DraftTree& t = *vi.tree;
      SReq& q = rq(vi.req);
      if (t.root_pos != q.pos) fail_request(vi.req, "spec: tree rooted at {} for a request at {}", t.root_pos, q.pos);
      const auto order = t.dfs_order();
      const int first = static_cast<int>(rows.size());
      if (first + static_cast<int>(order.size()) > Rw)
        fail_resource(vi.req, "spec: {} window rows over the limit {} (the trees' live nodes and roots together)",
                      first + order.size(), Rw);
      L.row_of[it].assign(t.nodes.size(), -1);
      for (size_t k = 0; k < order.size(); ++k) L.row_of[it][static_cast<size_t>(order[k])] = first + static_cast<int>(k);
      for (size_t k = 0; k < order.size(); ++k) {
        const int32_t v = order[k];
        const DraftNode& nv = t.nodes[static_cast<size_t>(v)];
        WRow w;
        w.req = vi.req;
        w.pos = q.pos + nv.depth;
        w.parent = v == 0 ? -1 : L.row_of[it][static_cast<size_t>(nv.parent)];
        w.token = nv.token;
        w.cert = v == 0;
        w.want = true;
        w.base = q.pos;
        std::vector<int32_t> path;
        for (int a = v; a >= 0; a = a == 0 ? -1 : t.nodes[static_cast<size_t>(a)].parent) path.push_back(a);
        std::reverse(path.begin(), path.end());
        for (int32_t a : path) w.anc.push_back(L.row_of[it][static_cast<size_t>(a)]);
        const auto tok = [&](int p) {
          return p < q.pos ? tok_at(q, p) : t.nodes[static_cast<size_t>(path[static_cast<size_t>(p - q.pos)])].token;
        };
        w.ngram = ngram_of(w.pos, tok);
        if (v != 0) {
          w.slot = slot_base + first + static_cast<int>(k);
          int live_children = 0;
          for (int32_t c : nv.children) live_children += t.nodes[static_cast<size_t>(c)].pruned ? 0 : 1;
          if (live_children >= 2) {
            if (save_next >= sc.max_save)
              fail_resource(vi.req, "spec: more than {} branch points in a window (SpecConfig::max_save)", sc.max_save);
            w.save = save_next++;
          }
        }
        rows.push_back(std::move(w));
        L.rows.push_back({static_cast<int>(it), v});
      }
      wr.push_back({first, static_cast<int>(order.size()), 1, vi.req});
    }
    L.n_rows = static_cast<int>(rows.size());
    L.R = bucket_for(buckets, L.n_rows);
    L.w.kind = gpu::WindowKind::Tree;
    L.w.rows.reserve(rows.size());
    L.tree.rows.reserve(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
      const auto& r = rows[i];
      const int base = rq(r.req).base_req;
      L.w.rows.push_back({base, r.pos, static_cast<int>(i), r.parent, r.token,
                          (r.cert ? exec::kRowCommit : 0u) | ((!vx_s7_opt_on() && r.want) ? exec::kRowLogits : 0u)});
      L.tree.rows.push_back({r.base, r.slot, r.save, r.anc});
    }
    for (const auto& r : wr) L.tree.requests.push_back({r.first, r.count, r.n_certain, rq(r.req).base_req});
    L.ws = L.w;
    for (auto& r : L.ws.rows) r.flags &= ~(exec::kRowLogits | exec::kRowHyper);
    L.w.track_data = &L.tree;
    L.ws.track_data = &L.tree;
    if (ple_ahead_on() && ple_engine()) {
      std::vector<int64_t> ids;
      for (const auto& r : rows) ple_row_ids(r.ngram, ids);
      if (!ids.empty()) ple_prefetch_all(ids.data(), static_cast<int>(ids.size()));
    }
    L.active = true;
    try {
      // Overlap protocol:
      // - If peer lane O is already staged at prefix end, release O onto Stage N-1 AND launch L onto Stages 0..N-2 in parallel!
      // - If peer lane O is not active (ramp-up), launch L onto Stages 0..N-2 now and leave Stage N-1 idle for O's draft().
      if (O.active && !O.begun_last) {
        pp_end_prefix(O);
        last_rows = O.rows;
        last_row_of = O.row_of;
        last_reqs = O.reqs;
        l3_prebuild_tests(O.items_copy, O.R);
        pp_begin_last(1 - lane, O);
      }
      pp_begin_prefix(lane, L);
    } catch (...) {
      pp_abort_lanes();
      throw;
    }
  }

  VerifyOut pp_verify_finish(int lane, const std::vector<VerifyItem>& items) {
    if (lane < 0 || lane > 1) fail("pp-lane: invalid lane {}", lane);
    PpLaneRec& L = pp_lane[lane];
    if (!L.active) fail("pp-lane: finish on inactive lane {}", lane);
    const size_t N = pipeline->n_stages();
    try {
      if (!L.begun_last) {
        pp_end_prefix(L);
        last_rows = L.rows;
        last_row_of = L.row_of;
        last_reqs = L.reqs;
        l3_prebuild_tests(items, L.R);
        pp_begin_last(lane, L);
      }
      gpu::Engine& el = pipeline->stage(N - 1);
      VX_CK(cudaSetDevice(el.device()));
      L.out_last = {};
      L.ended_last = true;
      el.end_run(L.w, L.out_last, false);
      VX_CK(cudaSetDevice(prepared_device));
      last_rows = L.rows;
      last_row_of = L.row_of;
      last_reqs = L.reqs;
      main_last_R = L.R;
      main_logits_deferred = false;
      if (L.out_last.next.size() != static_cast<size_t>(L.n_rows)) fail("spec: incomplete pipeline output (pp-lane)");
      std::copy(L.out_last.next.begin(), L.out_last.next.end(), h_out);
      std::fill(h_pruned, h_pruned + L.R, 0);
      VerifyOut vo;
      vo.rows = L.n_rows;
      vo.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - L.t_start).count();
      const auto t_post = std::chrono::steady_clock::now();
      size_t sb = 0;
      const auto before = stats_valid ? stats_after : read_stats(&sb);
      const auto after = read_stats(&sb);
      stats_after = after;
      stats_valid = true;
      vo.d2h_bytes = 2 * sizeof(int32_t) * static_cast<size_t>(L.R) + sb;
      vo.misses = after.misses >= before.misses ? (after.misses - before.misses) : 0;
      vo.miss_bytes = after.miss_bytes >= before.miss_bytes ? (after.miss_bytes - before.miss_bytes) : 0;
      vo.overflow = after.overflow >= before.overflow ? (after.overflow - before.overflow) : 0;
      vo.pruned_rows = 0;
      vo.cells = after.cells >= before.cells ? (after.cells - before.cells) : 0;
      wstats.windows++;
      wstats.rows += L.n_rows;
      wstats.ms += vo.ms;
      wstats.misses += vo.misses;
      wstats.miss_bytes += vo.miss_bytes;
      wstats.overflow += vo.overflow;
      wstats.cells += vo.cells;
      vo.nodes.assign(items.size(), {});
      for (size_t it = 0; it < items.size(); ++it) vo.nodes[it].assign(items[it].tree->nodes.size(), {});
      for (int r = 0; r < L.n_rows; ++r) {
        const VRow& vr = L.rows[static_cast<size_t>(r)];
        RowOut& o = vo.nodes[static_cast<size_t>(vr.item)][static_cast<size_t>(vr.node)];
        o.argmax = h_out[r];
        o.pruned = false;
        if (items[static_cast<size_t>(vr.item)].want_logits) {
          ensure_main_logits();
          o.logits.resize(static_cast<size_t>(D.vocab));
          VX_CK(cudaMemcpy(o.logits.data(), logits + static_cast<size_t>(r) * D.vocab, sizeof(float) * D.vocab,
                           cudaMemcpyDeviceToHost));
          vo.d2h_bytes += sizeof(float) * static_cast<size_t>(D.vocab);
        }
      }
      if (dsamp) device_walk(items, vo);
      if (l3_htests) l3_htests->n = 0;
      l3_graph_ready = false;
      vo.post_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_post).count();
      return vo;
    } catch (...) {
      pp_abort_lanes();
      throw;
    }
  }

  void pp_commit_lane(int lane, const std::vector<VerifyItem>& items, const std::vector<std::vector<int32_t>>& paths,
                      const std::vector<int32_t>& finals, bool more = false) {
    (void)more;
    if (lane < 0 || lane > 1) fail("pp-lane: invalid lane {}", lane);
    PpLaneRec& L = pp_lane[lane];
    PpLaneRec& O = pp_lane[1 - lane];
    if (!L.active) fail("pp-lane: commit on inactive lane {}", lane);
    if (items.size() != L.row_of.size() || paths.size() != items.size() || finals.size() != items.size())
      fail("pp-lane: commit mismatch for lane {}", lane);
    for (size_t it = 0; it < items.size(); ++it) {
      if (it >= L.reqs.size() || items[it].req != L.reqs[it]) fail("pp-lane: commit item {} mismatch", it);
      const DraftTree& t = *items[it].tree;
      int32_t prev = 0;
      for (int32_t v : paths[it]) {
        if (v <= 0 || v >= static_cast<int32_t>(t.nodes.size()) || t.nodes[static_cast<size_t>(v)].parent != prev)
          fail("pp-lane: commit path of request {} invalid (node {})", items[it].req, v);
        prev = v;
      }
      if (finals[it] < 0 || finals[it] >= D.vocab)
        fail_request(items[it].req, "spec: final token {} outside the vocabulary", finals[it]);
      if (rq(items[it].req).pos + static_cast<int>(paths[it].size()) >= E->cfg.max_context)
        fail_request(items[it].req, "spec: commit of request {} would pass the context ({} + {} >= {})", items[it].req,
                     rq(items[it].req).pos, paths[it].size(), E->cfg.max_context);
    }
    try {
      // Drain peer lane's prefix stages before committing L on stages 0..N-2 (O ran in parallel with L on Stage N-1).
      if (O.active) pp_end_prefix(O);
      last_rows = L.rows;
      last_row_of = L.row_of;
      last_reqs = L.reqs;
      const size_t N = pipeline->n_stages();
      // Restore L's attached window descriptors on prefix stages 0..N-2 (O overwrote them during its prefix pass).
      // Stage N-1 already holds L's attached_rows, attached_tree, and E->hyper.
      for (size_t k = 0; k + 1 < N; ++k) {
        Impl* stg = controller_stages[k];
        stg->attached_rows = L.ws.rows;
        stg->attached_tree = L.tree;
        stg->attached_window_live = true;
        stg->attached_window_done = true;
      }
      std::vector<internal::AcceptedPath> accepted;
      accepted.reserve(items.size());
      for (size_t i = 0; i < items.size(); ++i) {
        internal::AcceptedPath p;
        p.base_req = rq(items[i].req).base_req;
        p.next_token = finals[i];
        p.rows.push_back(L.row_of[i][0]);
        for (int node : paths[i]) {
          const int row = L.row_of[i].at(static_cast<size_t>(node));
          if (row < 0) fail("pp-lane: accepted node absent from window");
          p.rows.push_back(row);
        }
        accepted.push_back(std::move(p));
      }
      if (vx_s7_opt_on()) {
        for (auto* stage : controller_stages) {
          if (stage && stage->E && stage->s3) stage->s3->flush_deferred();
        }
      }
      commit_pipeline(accepted, /*pass0=*/false);
      for (size_t k = 0; k < N; ++k) {
        if (k < controller_stages.size() && controller_stages[k]) {
          controller_stages[k]->pp_pre_snap_clear(lane);
        }
      }
      if (dflash2_sess) {
        for (const auto& item : items) dflash2::invalidate_req(dflash2_sess, item.req);
      }
      L = {};
      if (!O.active) {
        for (size_t k = 0; k < N; ++k) multi::set_stage_wavefront(pipeline->stage(k), false);
      }
      VX_CK(cudaSetDevice(prepared_device));
    } catch (...) {
      pp_abort_lanes();
      throw;
    }
  }

  VerifyOut verify(const std::vector<VerifyItem>& items) {
    // Check request count and duplicates at the entry, rows against the window limit below, both before any host
    // table (gain / subtree / last_row_of) is written
    if (items.empty()) fail("spec: verify() called with empty items");
    if (static_cast<int>(items.size()) > nreq_grid())
      fail_resource(items.back().req, "spec: {} requests in a window, the limit is {}", items.size(), nreq_grid());
    for (const auto& item : items) {
      if (!item.tree || item.tree->nodes.empty()) fail("spec: verify item for request {} has null/empty tree", item.req);
    }
    for (size_t a = 0; a < items.size(); ++a)
      for (size_t b = a + 1; b < items.size(); ++b)
        if (items[a].req == items[b].req) fail("spec: request {} twice in one window", items[a].req);
    // Builder candidates marked pruned have no target rows: dfs_order() below maps only live nodes.
    // Runtime pruning of that immutable pipeline TreeWindow remains disabled.
    if (pipeline) for (const auto& item : items) {
      if (item.allow_pruning) fail_request(item.req, "spec: pipeline Tree requires allow_pruning=false");
    }
    for (const auto& item : items) {
      const float eff_rr = item.relax_r >= 0.f ? item.relax_r : (item.cfg ? item.cfg->relax_r : 0.f);
      const bool any_rel = eff_rr > 0.f || (item.cfg && item.cfg->relaxed());
      if (any_rel) {
        if (E && (E->cfg.sel.mode != kern::Mode::Default || E->cfg.sel.require_batch_invariance)) {
          fail_request(item.req, "spec: relaxed acceptance (relax_r > 0) is lossy and cannot be used in exact or reproducible mode");
        }
        if (E && (sel_is_disabled(E->cfg.sel, "relax") || sel_is_disabled(E->cfg.sel, "spec_relax"))) {
          fail_request(item.req, "spec: relaxed acceptance is disabled");
        }
        if (item.cfg && (item.cfg->grammar != nullptr || !item.cfg->greedy())) {
          fail_request(item.req, "spec: relaxed acceptance requires unshaped greedy sampling without grammar");
        }
        if (E) E->record_lossy("relax");
      }
    }
    pw_suppress_window = pw_suppress_next;
    pw_suppress_next = false;
    for (const auto& vi : items)
      if (vi.suppress_overlap) pw_suppress_window = true;
    VerifyOut vo;
    std::vector<WRow> rows;
    std::vector<WReq> wr;
    std::vector<int32_t> porder;
    std::vector<float> gain(static_cast<size_t>(Rm), 0.f);
    std::vector<int32_t> subtree(static_cast<size_t>(Rm), 1);
    bool any_prune = false;
    last_rows.clear();
    last_row_of.assign(items.size(), {});
    last_reqs.clear();
    for (const auto& vi : items) last_reqs.push_back(vi.req);
    int save_next = 0;
    for (size_t it = 0; it < items.size(); ++it) {
      const VerifyItem& vi = items[it];
      const DraftTree& t = *vi.tree;
      SReq& q = rq(vi.req);
      if (t.root_pos != q.pos) fail_request(vi.req, "spec: tree rooted at {} for a request at {}", t.root_pos, q.pos);
      const auto order = t.dfs_order();
      const int first = static_cast<int>(rows.size());
      if (first + static_cast<int>(order.size()) > Rw)
        fail_resource(vi.req, "spec: {} window rows over the limit {} (the trees' live nodes and roots together)", first + order.size(), Rw);
      last_row_of[it].assign(t.nodes.size(), -1);
      for (size_t k = 0; k < order.size(); ++k) last_row_of[it][static_cast<size_t>(order[k])] = first + static_cast<int>(k);
      // token lookup along a node's path: committed history, then the window's path tokens
      for (size_t k = 0; k < order.size(); ++k) {
        const int32_t v = order[k];
        const DraftNode& nv = t.nodes[static_cast<size_t>(v)];
        WRow w;
        w.req = vi.req;
        w.pos = q.pos + nv.depth;
        w.parent = v == 0 ? -1 : last_row_of[it][static_cast<size_t>(nv.parent)];
        w.token = nv.token;
        w.cert = v == 0;
        w.want = true;
        w.base = q.pos;
        std::vector<int32_t> path;  // node indices root .. v
        for (int a = v; a >= 0; a = a == 0 ? -1 : t.nodes[static_cast<size_t>(a)].parent) path.push_back(a);
        std::reverse(path.begin(), path.end());
        for (int32_t a : path) w.anc.push_back(last_row_of[it][static_cast<size_t>(a)]);
        const auto tok = [&](int p) { return p < q.pos ? tok_at(q, p) : t.nodes[static_cast<size_t>(path[static_cast<size_t>(p - q.pos)])].token; };
        w.ngram = ngram_of(w.pos, tok);
        if (v != 0) {
          w.slot = first + static_cast<int>(k);
          int live_children = 0;
          for (int32_t c : nv.children) live_children += t.nodes[static_cast<size_t>(c)].pruned ? 0 : 1;
          if (live_children >= 2) {
            if (save_next >= sc.max_save)
              fail_resource(vi.req, "spec: more than {} branch points in a window (SpecConfig::max_save)", sc.max_save);
            w.save = save_next++;
          }
        }
        rows.push_back(std::move(w));
        last_rows.push_back({static_cast<int>(it), v});
      }
      wr.push_back({first, static_cast<int>(order.size()), 1, vi.req});
      // miss-aware pruning order for deterministic candidates: best-first inclusion order
      if (vi.allow_pruning) {
        bool det = true;
        for (const auto& nd : t.nodes) det &= nd.kind == ProposalMode::Deterministic;
        if (!det) fail_request(vi.req, "spec: miss-aware pruning is for deterministic candidates only");
        any_prune = true;
        // subtree sizes and gains (sum of path q over the live subtree) in row terms
        for (size_t k = order.size(); k-- > 1;) {
          const int32_t v = order[k];
          const int r = last_row_of[it][static_cast<size_t>(v)];
          gain[static_cast<size_t>(r)] += static_cast<float>(t.nodes[static_cast<size_t>(v)].path_q);
          const int pr = last_row_of[it][static_cast<size_t>(t.nodes[static_cast<size_t>(v)].parent)];
          if (t.nodes[static_cast<size_t>(v)].parent != 0) {
            gain[static_cast<size_t>(pr)] += gain[static_cast<size_t>(r)];
            subtree[static_cast<size_t>(pr)] += subtree[static_cast<size_t>(r)];
          }
        }
        for (int32_t v : t.inclusion)
          if (!t.nodes[static_cast<size_t>(v)].pruned) porder.push_back(last_row_of[it][static_cast<size_t>(v)]);
      }
    }
    const int n = static_cast<int>(rows.size());
    vo.rows = n;
    const int R = bucket_for(buckets, n);
    gmark(G_VERIFY_PREP);
    fill_main(rows, wr, R, 4 * n, any_prune ? porder : std::vector<int32_t>{}, gain, subtree, any_prune ? lambda_bytes() : 0.f);
    l3_prebuild_tests(items, R);
    gmark(G_FILL_MAIN);
    // the counters before the window: the last window's `after` while nothing ran in between
    size_t sb = 0;
    const auto before = stats_valid ? stats_after : read_stats(&sb);
    struct UncommittedVerifyGuard {
      Impl& self;
      bool active = true;
      ~UncommittedVerifyGuard() {
        if (active) self.abort_uncommitted_verify();
      }
    } verify_guard{*this};
    after_late_now = sc.after_late && s3 && !pipeline;  // this window's after_sync waits for commit()
    if (side_pool && pipeline && items.size() == 1 && items[0].tree && side_last_pol_valid) {
      side_start_speculative(items[0].req, *items[0].tree);
    }
    if (!pipeline && dflash2_sess && dflash2_tap_buf) {
      if (!dflash2_in_prefill && items.size() == 1 && n > 0 && n <= 16) {
        const int base_req = items[0].req;
        const int base_pos = rq(base_req).pos;
        bool valid_single = true;
        bool is_chain = true;
        int32_t rtoks[16];
        int rpos[16];
        for (int j = 0; j < n; ++j) {
          const auto& rw = rows[static_cast<size_t>(j)];
          if (rw.req != base_req || rw.pos < base_pos) {
            valid_single = false;
            is_chain = false;
            break;
          }
          if (rw.pos != base_pos + j || rw.parent != (j ? j - 1 : -1)) {
            is_chain = false;
          }
          rtoks[j] = rw.token;
          rpos[j] = rw.pos;
        }
        if (valid_single) {
          int32_t mnt = -1;
          float mnp = 0.0f;
          if (is_chain && d2_mtp_next_req == base_req && d2_mtp_next_pos == base_pos + n) {
            mnt = d2_mtp_next_tok;
            mnp = d2_mtp_next_p;
          }
          dflash2::on_window_begin(dflash2_sess, base_req, dflash2_tap_buf, base_pos, n, rtoks, rpos,
                                   mnt, mnp, d2_mtp_next_rel, is_chain);
        } else {
          dflash2::on_window_disarm(dflash2_sess, /*is_multi=*/false, /*skip_dmtp_multi=*/false);
        }
      } else {
        const bool is_multi = !dflash2_in_prefill && items.size() > 1;
        dflash2::on_window_disarm(dflash2_sess, is_multi, is_multi && d2_dmtp_bypass_next);
      }
    }
    launch_main(R, n, &vo.ms);
    if (dflash2_sess && !dflash2_in_prefill && vo.ms > 0.0) {
      dflash2::observe_verify_ms(dflash2_sess, static_cast<int>(items.size()), R, vo.ms, n);
    }
    const auto t_post = std::chrono::steady_clock::now();
    const auto after = read_stats(&sb);
    stats_after = after;
    stats_valid = true;
    vo.d2h_bytes = 2 * sizeof(int32_t) * static_cast<size_t>(R) + sb;
    vo.misses = after.misses - before.misses;
    vo.miss_bytes = after.miss_bytes - before.miss_bytes;
    vo.overflow = after.overflow - before.overflow;
    vo.pruned_rows = after.pruned_rows - before.pruned_rows;
    if (s3) {  // S3's counters carry no pruned rows: the window's dropped rows from the read-back flags
      vo.pruned_rows = 0;
      for (int r = 0; r < n; ++r) vo.pruned_rows += h_pruned[r] != 0 ? 1u : 0u;
    }
    vo.cells = after.cells - before.cells;
    wstats.windows++, wstats.rows += n, wstats.ms += vo.ms, wstats.misses += vo.misses, wstats.miss_bytes += vo.miss_bytes;
    wstats.overflow += vo.overflow, wstats.pruned_rows += vo.pruned_rows, wstats.cells += vo.cells;
    vo.nodes.assign(items.size(), {});
    for (size_t it = 0; it < items.size(); ++it) vo.nodes[it].assign(items[it].tree->nodes.size(), {});
    for (int r = 0; r < n; ++r) {
      const VRow& vr = last_rows[static_cast<size_t>(r)];
      RowOut& o = vo.nodes[static_cast<size_t>(vr.item)][static_cast<size_t>(vr.node)];
      o.argmax = h_out[r];
      o.pruned = h_pruned[r] != 0;
      if (items[static_cast<size_t>(vr.item)].want_logits && !o.pruned) {
        ensure_main_logits();
        o.logits.resize(static_cast<size_t>(D.vocab));
        VX_CK(cudaMemcpy(o.logits.data(), logits + static_cast<size_t>(r) * D.vocab, sizeof(float) * D.vocab, cudaMemcpyDeviceToHost));
        vo.d2h_bytes += sizeof(float) * static_cast<size_t>(D.vocab);
      }
    }
    if (dsamp) device_walk(items, vo);
    if (l3_htests) l3_htests->n = 0;
    l3_graph_ready = false;
    vo.post_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_post).count();
    gmark(G_POST);
    verify_guard.active = false;
    return vo;
  }

  // Device sampler after the Head step - each live row of the items that carry their sampler is built on the device
  // (mask, penalties, temperature, top-k / top-p / min-p), then one block per request walks its tree (rules 2-5) and
  // writes exec::VerifyOut; the host reads those bytes only. Rows are transformed in place in the logits buffer.
  void device_walk(const std::vector<VerifyItem>& items, VerifyOut& vo) {
    const int ds_cap = std::max(sc.max_req, 1);
    int ds_used = 0;
    std::vector<size_t> dev, host_fallback;
    for (size_t it = 0; it < items.size(); ++it)
      if (items[it].cfg) {
        if (!ds_supported(*items[it].cfg))
          fail_request(items[it].req, "spec: request {}: the device sampler does not cover this sampler (DRY, logit_bias, or penalty window outside 1..{})",
                       items[it].req, kDsPen);
        if (items[it].want_logits) fail("spec: an item asks for logits and the device sampler (rows are transformed in place)");
        if (++ds_used <= ds_cap) dev.push_back(it);
        else host_fallback.push_back(it);
      }
    vo.walk.assign(items.size(), {});
    for (size_t it : host_fallback) {
      vo.walk[it].done = false;
      vo.walk[it].flags = exec::kVerifyHost;
      for (size_t v = 0; v < items[it].tree->nodes.size(); ++v) {
        const int r = last_row_of[it][v];
        RowOut& o = vo.nodes[it][v];
        if (r >= 0 && !o.pruned && o.logits.empty()) {
          ensure_main_logits();
          o.logits.resize(static_cast<size_t>(D.vocab));
          VX_CK(cudaMemcpy(o.logits.data(), logits + static_cast<size_t>(r) * D.vocab, sizeof(float) * D.vocab, cudaMemcpyDeviceToHost));
          vo.d2h_bytes += sizeof(float) * static_cast<size_t>(D.vocab);
        }
      }
    }
    if (dev.empty()) return;
    if (l3_pairs() && l3_walk(items, dev, vo)) return;  // greedy relax without the full device-sampler build
    // Bit-exact lazy greedy grammar walk: when every dev item is unpenalized greedy + grammar-only with a
    // deterministic tree and every accepted + bonus node's unconstrained GPU argmax `h_out[row]` is already
    // allowed by the grammar, no full-vocab mask, H2D transfer, deferred logit materialization, or ds_build is needed.
    {
      bool all_gg_elig = true;
      for (size_t it : dev) {
        const VerifyItem& vi = items[it];
        if (!vi.cfg || !vi.st || !vi.tree) {
          all_gg_elig = false;
          break;
        }
        const SamplerConfig& c = *vi.cfg;
        const bool has_pen = c.penalty_last_n != 0 &&
                             (c.repeat_penalty != 1.f || c.presence_penalty != 0.f || c.frequency_penalty != 0.f);
        if (!c.greedy() || c.relaxed() || !c.grammar || has_pen || c.dry_multiplier > 0.f || !c.logit_bias.empty() ||
            static_cast<int>(vi.tree->nodes.size()) > ds_ncap) {
          all_gg_elig = false;
          break;
        }
        for (const auto& nv : vi.tree->nodes) {
          if (nv.kind != ProposalMode::Deterministic) {
            all_gg_elig = false;
            break;
          }
        }
        if (!all_gg_elig) break;
      }
      if (all_gg_elig) {
        std::vector<WalkResult> fast_walks(dev.size());
        bool all_fast_ok = true;
        for (size_t di = 0; di < dev.size() && all_fast_ok; ++di) {
          const size_t it = dev[di];
          const VerifyItem& vi = items[it];
          const DraftTree& t = *vi.tree;
          const Grammar& gram = *vi.cfg->grammar;
          with_req_slot(vi.req, [&] {
            if (t.nodes.empty()) {
              all_fast_ok = false;
              return;
            }
            uint64_t gs = gram.advance(vi.st->grammar_state, t.nodes[0].token);
            WalkResult wr{};
            int32_t v = 0;
            for (;;) {
              const int row = (v >= 0 && static_cast<size_t>(v) < last_row_of[it].size())
                                  ? last_row_of[it][static_cast<size_t>(v)]
                                  : -1;
              if (row < 0 || h_pruned[row]) {
                all_fast_ok = false;
                return;
              }
              const int32_t am = vo.nodes[it][static_cast<size_t>(v)].argmax;
              if (am < 0 || am >= D.vocab || !gram.is_allowed(gs, am)) {
                all_fast_ok = false;
                return;
              }
              int32_t acc = -1;
              for (int32_t ch : t.nodes[static_cast<size_t>(v)].order) {
                if (ch < 0 || static_cast<size_t>(ch) >= t.nodes.size()) continue;
                const int ch_row = last_row_of[it][static_cast<size_t>(ch)];
                if (!t.nodes[static_cast<size_t>(ch)].pruned && ch_row >= 0 && !h_pruned[ch_row] &&
                    t.nodes[static_cast<size_t>(ch)].token == am) {
                  acc = ch;
                  break;
                }
              }
              if (acc >= 0) {
                wr.path.push_back(acc);
                gs = gram.advance(gs, am);
                v = acc;
              } else {
                wr.bonus = am;
                wr.done = true;
                wr.flags = 0;
                break;
              }
            }
            fast_walks[di] = std::move(wr);
          });
        }
        if (all_fast_ok) {
          for (size_t di = 0; di < dev.size(); ++di) {
            vo.walk[dev[di]] = std::move(fast_walks[di]);
          }
          return;
        }
      }
    }
    std::vector<ds::Params> params;
    std::vector<ds::BuildJob> jobs;
    std::vector<uint32_t> hm;
    std::vector<DsMaskCacheEntry> hm_dedup;
    std::vector<int32_t> hpt, hpc;
    std::vector<ds::WNode> nodes;
    std::vector<int32_t> cand;
    std::vector<ds::WalkJob> wj;
    for (size_t di = 0; di < dev.size(); ++di) {
      const size_t it = dev[di];
      const VerifyItem& vi = items[it];
      with_req_slot(vi.req, [&] {
        const DraftTree& t = *vi.tree;
        const SamplerConfig& c = *vi.cfg;
        if (!vi.st) fail("spec: device walk item for request {} has null sampler state", vi.req);
        if (static_cast<int>(t.nodes.size()) > ds_ncap)
          fail_resource(vi.req, "spec: tree of {} nodes (device sampler table holds {})", t.nodes.size(), ds_ncap);
        params.push_back(ds_params_of(c, 0.f, vi.seed));
        params.back().special_start = special_token_floor;
        if (c.relaxed()) {
          if (E && (sel_is_disabled(E->cfg.sel, "relax") || sel_is_disabled(E->cfg.sel, "spec_relax")))
            fail_request(vi.req, "spec: relaxed acceptance is disabled");
          if (c.grammar != nullptr || !c.greedy())
            fail_request(vi.req, "spec: relaxed acceptance requires unshaped greedy sampling without grammar");
          params.back().relax_r = vi.relax_r >= 0.f ? vi.relax_r : c.relax_r;
          params.back().mtp3_runner_up = resolve_mtp3_runner_up() ? 1 : 0;
        }
        const auto& qslot = rq(vi.req).qslot;
        std::vector<SamplerState> sts(t.nodes.size());
        const int node0 = static_cast<int>(nodes.size()), cand0 = static_cast<int>(cand.size());
        for (size_t v = 0; v < t.nodes.size(); ++v) {
          const DraftNode& nv = t.nodes[v];
          sts[v] = v == 0 ? advance(*vi.st, c, nv.token) : advance(sts[static_cast<size_t>(nv.parent)], c, nv.token);
          const int row = last_row_of[it][v];
          ds::WNode w{};
          w.token = nv.token;
          w.depth = nv.depth;
          w.id = nv.id;
          w.pruned = (nv.pruned || row < 0 || (row >= 0 && h_pruned[row])) ? 1 : 0;
          w.row = row < 0 ? 0 : row;
          w.sampled = nv.kind == ProposalMode::Sampled ? 1 : 0;
          w.qrow = -1;
          if (w.sampled && !nv.order.empty()) {
            if (v >= qslot.size() || qslot[v] < 0) fail("spec: sampled node {} of request {} has no device q' (draft with the device sampler)", v, vi.req);
            w.qrow = qslot[v];
          }
          if (nv.order.size() > static_cast<size_t>(ds::kMaxCand))
            fail_resource(vi.req, "spec: {} candidates at a node (device walk holds {})", nv.order.size(), ds::kMaxCand);
          w.first_ch = static_cast<int32_t>(cand.size()) - cand0;
          w.n_ch = static_cast<int32_t>(nv.order.size());
          cand.insert(cand.end(), nv.order.begin(), nv.order.end());
          nodes.push_back(w);
          if (!w.pruned) {
            ds::BuildJob b{};
            ds_row_in(c, sts[v], row, hm, hpt, hpc, b, &hm_dedup);
            b.row = row;
            b.param = static_cast<int32_t>(di);
            b.drafter = 0;
            b.out = row;
            jobs.push_back(b);
          }
        }
        wj.push_back(ds::WalkJob{static_cast<int32_t>(it), node0, cand0, t.root_pos, static_cast<int32_t>(di), {0, 0, 0}});
      });
    }
    VX_CK(cudaMemcpyAsync(ds_params, params.data(), sizeof(ds::Params) * params.size(), cudaMemcpyHostToDevice, st));
    if (!jobs.empty()) {
      VX_CK(cudaMemcpyAsync(ds_jobs, jobs.data(), sizeof(ds::BuildJob) * jobs.size(), cudaMemcpyHostToDevice, st));
    }
    if (!hpt.empty()) {
      VX_CK(cudaMemcpyAsync(ds_pt, hpt.data(), sizeof(int32_t) * hpt.size(), cudaMemcpyHostToDevice, st));
      VX_CK(cudaMemcpyAsync(ds_pc, hpc.data(), sizeof(int32_t) * hpc.size(), cudaMemcpyHostToDevice, st));
    }
    if (!hm.empty()) VX_CK(cudaMemcpyAsync(ds_masks, hm.data(), sizeof(uint32_t) * hm.size(), cudaMemcpyHostToDevice, st));
    VX_CK(cudaMemcpyAsync(ds_nodes, nodes.data(), sizeof(ds::WNode) * nodes.size(), cudaMemcpyHostToDevice, st));
    if (!cand.empty()) VX_CK(cudaMemcpyAsync(ds_cand, cand.data(), sizeof(int32_t) * cand.size(), cudaMemcpyHostToDevice, st));
    VX_CK(cudaMemcpyAsync(ds_wjobs, wj.data(), sizeof(ds::WalkJob) * wj.size(), cudaMemcpyHostToDevice, st));
    ensure_main_logits();
    VX_CK(cudaEventRecord(ev2, st));
    if (!jobs.empty()) {
      bool sliced_ok = false;
      if (E && E->cfg.sel.mode == kern::Mode::Default && !E->cfg.sel.require_batch_invariance &&
          E->cfg.card.cc_major >= 8) {
        bool any_elig = false;
        for (const auto& jb : jobs) {
          const auto& pp = params[static_cast<size_t>(jb.param)];
          if (jb.mask < 0 && jb.pen_n == 0 && pp.temperature > 0.f &&
              pp.top_k >= 0 && pp.top_k <= ds::kSlicedTopKMaxK) {
            any_elig = true;
            break;
          }
        }
        sliced_ok = ds::try_launch_sliced_ds_build(
            ds_jobs, ds_params, logits, D.vocab, ds_masks, ds_pt, ds_pc,
            ds_tdist, ds_tids, ds_te, ds::kMaxList,
            static_cast<int>(jobs.size()), any_elig, st);
      }
      if (!sliced_ok) {
        ds::ds_build<<<static_cast<int>(jobs.size()), ds::kBuildBlock, 0, st>>>(ds_jobs, ds_params, logits, D.vocab, ds_masks, ds_pt, ds_pc, ds_tdist, ds_tids,
                                                                                ds_te, ds::kMaxList);
      }
      VX_CK(cudaGetLastError());
    }
    ds::ds_walk<<<static_cast<int>(wj.size()), ds::kBlock, 0, st>>>(
        ds_wjobs, ds_nodes, ds_cand, ds_params, ds::RowSet{ds_tdist, logits, ds_tids, ds_te, nullptr, ds::kMaxList, D.vocab},
        ds::RowSet{ds_qdist, ds_qrows, ds_qids, ds_qe, nullptr, ds::kMaxList, D.vocab}, ds_vout);
    VX_CK(cudaGetLastError());
    VX_CK(cudaEventRecord(ev3, st));
    VX_CK(cudaMemcpyAsync(h_vout, ds_vout, sizeof(ds::DeviceWalkOut) * wj.size(), cudaMemcpyDeviceToHost, st));
    VX_CK(cudaStreamSynchronize(st));
    float f = 0;
    VX_CK(cudaEventElapsedTime(&f, ev2, ev3));
    vo.sampler_gpu_ms = f;
    vo.d2h_bytes += sizeof(ds::DeviceWalkOut) * wj.size();
    for (size_t di = 0; di < dev.size(); ++di) {
      const exec::VerifyOut& o = h_vout[di].verify;
      WalkResult& w = vo.walk[dev[di]];
      w.flags = o.flags;
      w.done = (o.flags & exec::kVerifyHost) == 0;
      if (!w.done) continue;
      for (int k = 0; k < o.n_accept; ++k) w.path.push_back(last_rows[static_cast<size_t>(o.path[k])].node);
      w.bonus = o.bonus;
      w.relaxed = h_vout[di].relaxed;
    }
  }
  // verify_relaxed (spec/tree.cpp) for unshaped greedy relax requests without their logits rows. A row's
  // argmax is the head's (h_out: argmax_final_kernel over the same logits, ties to the lower id, as verify_relaxed's
  // loop). A node with no live argmax child sends each live child as one pair to l3::relax_tests_kernel; the walk then
  // tests exp(z - zmax) >= R in double on the returned floats and rank < 20 on the returned count, as the host rule.
  // false: not every device item qualifies (or more pairs than the kernel holds) - the full device-sampler walk runs instead.
  static bool l3_eligible(const SamplerConfig& c) {
    return c.greedy() && c.relaxed() && !c.grammar && c.repeat_penalty == 1.f && c.presence_penalty == 0.f &&
           c.frequency_penalty == 0.f && c.dry_multiplier <= 0.f && c.logit_bias.empty();
  }
  // counters of the process, printed at exit: walks, pairs sent, pairs ranked (a full-row pass); with
  // VX_L3_GPU_RELAX=3 the windows checked against verify_relaxed and the mismatches
  struct L3Stats {
    std::atomic<unsigned long long> walks{0}, pairs{0}, ranked{0}, relaxed{0}, checked{0}, mismatches{0};
    ~L3Stats() {
      const char* env_p = std::getenv("VX_L3_STATS_PRINT");
      const unsigned long long w = walks.load(std::memory_order_relaxed);
      if (w && env_p && *env_p && std::atoi(env_p) != 0)
        std::fprintf(stderr, "L3 relax walk: %llu walks, %llu pairs (%.3f per walk), %llu ranked, %llu relaxed; check vs verify_relaxed: "
                     "%llu walks, %llu mismatches\n", w, pairs.load(std::memory_order_relaxed),
                     static_cast<double>(pairs.load(std::memory_order_relaxed)) / static_cast<double>(w),
                     ranked.load(std::memory_order_relaxed), relaxed.load(std::memory_order_relaxed),
                     checked.load(std::memory_order_relaxed), mismatches.load(std::memory_order_relaxed));
    }
  };
  static L3Stats& l3_stats() { static L3Stats s; return s; }
  // VX_L3_GPU_RELAX=3: host rule on the same window - the rows copied back, the tree pruned as gen_spec
  // prunes it from the window's flags - against the walk's path, final token and relaxed count
  void l3_check(const VerifyItem& vi, size_t it, double R, const WalkResult& w) {
    DraftTree t = *vi.tree;
    for (size_t v = 1; v < t.nodes.size(); ++v) {
      const int row = last_row_of[it][v];
      if (!t.nodes[v].pruned && (row < 0 || h_pruned[row])) t.prune(static_cast<int32_t>(v));
    }
    const AcceptResult ar = verify_relaxed(t, [&](int32_t v) {
      std::vector<float> z(static_cast<size_t>(D.vocab));
      const int row = last_row_of[it][static_cast<size_t>(v)];
      ensure_main_logits();
      VX_CK(cudaMemcpy(z.data(), logits + static_cast<size_t>(row) * D.vocab, sizeof(float) * D.vocab, cudaMemcpyDeviceToHost));
      return z;
    }, R, resolve_mtp3_runner_up());
    L3Stats& s = l3_stats();
    ++s.checked;
    const bool same = ar.path == w.path && !ar.tokens.empty() && ar.tokens.back() == w.bonus && ar.rejections == w.relaxed;
    if (!same && s.mismatches++ < 20) {
      std::string a, b;
      for (int32_t v : ar.path) a += std::to_string(t.nodes[static_cast<size_t>(v)].token) + " ";
      for (int32_t v : w.path) b += std::to_string(t.nodes[static_cast<size_t>(v)].token) + " ";
      std::fprintf(stderr, "L3 check MISMATCH (request %d, R %.3f): host path [%s] final %d relaxed %d | L3 path [%s] final %d relaxed %d\n",
                   vi.req, R, a.c_str(), ar.tokens.empty() ? -1 : ar.tokens.back(), ar.rejections, b.c_str(), w.bonus, w.relaxed);
    }
  }
  bool spec_opt_in_enabled(const char* a, const char*, const char*) const {
    if (!E || E->cfg.sel.mode != kern::Mode::Default || E->cfg.sel.require_batch_invariance) return false;
    return a && !E->cfg.sel.has_disable(a) && E->cfg.sel.has_opt_in(a);
  }
  bool resolve_mtp3_runner_up() const {
    const char* s = std::getenv("VX_MTP3_RUNNER_UP");
    const bool env_on = s && *s && std::atoi(s) != 0;
    const bool env_off = s && *s && std::atoi(s) == 0;
    const bool opted = spec_opt_in_enabled("mtp3-runner-up", "mtp3_runner_up", "spec_mtp3_runner_up");
    if (env_on && !opted) {
      fail("spec: VX_MTP3_RUNNER_UP=1 requires Default mode (non-reproducible) and --opt-in mtp3-runner-up");
    }
    const bool on = opted && !env_off;
    if (on && E) E->record_lossy("mtp3-runner-up (opt-in)");
    return on;
  }
  bool resolve_l1_relax_g() const {
    const char* s = std::getenv("VX_L1_RELAX_G");
    const bool env_on = s && *s && std::atoi(s) != 0;
    const bool env_off = s && *s && std::atoi(s) == 0;
    const bool opted = spec_opt_in_enabled("l1-relax-g", "l1_relax_g", "spec_l1_relax_g");
    if (env_on && !opted) {
      fail("spec: VX_L1_RELAX_G=1 requires Default mode (non-reproducible) and --opt-in l1-relax-g");
    }
    const bool on = opted && !env_off;
    if (on && E) E->record_lossy("l1-relax-g (opt-in)");
    return on;
  }
  bool resolve_l1_relax_wave(bool active_wave) const {
    const char* s = std::getenv("VX_L1_RELAX_WAVE");
    const bool env_on = s && *s && std::atoi(s) != 0;
    const bool env_off = s && *s && std::atoi(s) == 0;
    const bool opted = spec_opt_in_enabled("l1-relax-wave", "l1_relax_wave", "spec_l1_relax_wave");
    if (env_on && !opted) {
      fail("spec: VX_L1_RELAX_WAVE=1 requires Default mode (non-reproducible) and --opt-in l1-relax-wave");
    }
    if (!active_wave || !opted || env_off) return false;
    const bool topo_ok = (!s || !*s) ? (pipeline && pipeline->n_stages() >= 5 && !pw_earlier_offload()) : env_on;
    if (topo_ok && E) E->record_lossy("l1-relax-wave (opt-in)");
    return topo_ok;
  }
  static float env_relax_max_pmax() {
    static const float v = [] {
      const char* s = std::getenv("VX_RELAX_MAX_PMAX");
      return (s && *s) ? static_cast<float>(std::atof(s)) : 0.0f;
    }();
    return v;
  }
  static double env_relax_min_qdraft() {
    static const double v = [] {
      const char* s = std::getenv("VX_RELAX_MIN_QDRAFT");
      return (s && *s) ? std::atof(s) : 0.0;
    }();
    return v;
  }
  void l3_prebuild_tests(const std::vector<VerifyItem>& items, int R_bucket) {
    l3_graph_ready = false;
    if (l3_htests) l3_htests->n = 0;
    if (R_bucket <= 1 || !dsamp || !l3_pairs() || !l3_in_graph_on() || !l3_htests || !l3_dout || pipeline || attached_steps) return;
    const int l3_grid = std::min<int>(l3::kMaxTests, R_bucket);
    std::vector<size_t> dev;
    for (size_t it = 0; it < items.size(); ++it) {
      if (items[it].cfg) {
        if (!ds_supported(*items[it].cfg) || items[it].want_logits || !l3_eligible(*items[it].cfg)) return;
        dev.push_back(it);
      }
    }
    if (dev.empty() || dev.size() > static_cast<size_t>(std::max(sc.max_req, 1))) return;
    const bool mtp3_ru = resolve_mtp3_runner_up();
    const float r_max_pmax = env_relax_max_pmax();
    l3_pre_pair_of.assign(dev.size(), {});
    l3_htests->vocab = D.vocab;
    l3_htests->want_pmax = ((l3_mode() != 3) && (r_max_pmax > 0.0f && r_max_pmax < 1.0f)) ? 1 : 0;
    int32_t n_tests = 0;
    for (size_t di = 0; di < dev.size(); ++di) {
      const size_t it = dev[di];
      const VerifyItem& vi = items[it];
      const DraftTree& t = *vi.tree;
      const float rf = vi.relax_r >= 0.f ? vi.relax_r : vi.cfg->relax_r;
      const double r_val = static_cast<double>(rf);
      l3_pre_pair_of[di].assign(t.nodes.size(), -1);
      if (!(r_val > 0.0)) continue;
      const double lnr_lo = std::log((mtp3_ru ? 0.65 : 1.0) * r_val) - 1e-9;
      for (size_t v = 0; v < t.nodes.size(); ++v) {
        const int row = last_row_of[it][v];
        if (row < 0 || t.nodes[v].order.empty()) continue;
        for (int32_t ch : t.nodes[v].order) {
          const int ch_row = last_row_of[it][static_cast<size_t>(ch)];
          if (t.nodes[static_cast<size_t>(ch)].pruned || ch_row < 0 || l3_pre_pair_of[di][static_cast<size_t>(ch)] >= 0) continue;
          if (n_tests >= l3_grid) {
            l3_htests->n = 0;
            return;
          }
          l3_htests->t[n_tests] = l3::Test{row, t.nodes[static_cast<size_t>(ch)].token, -1, ch_row, lnr_lo};
          l3_pre_pair_of[di][static_cast<size_t>(ch)] = n_tests++;
        }
      }
    }
    l3_htests->n = n_tests;
    std::atomic_thread_fence(std::memory_order_release);
    l3_graph_ready = true;
  }
  bool l3_walk(const std::vector<VerifyItem>& items, const std::vector<size_t>& dev, VerifyOut& vo) {
    if (!l3_dout) return false;
    for (size_t it : dev)
      if (!l3_eligible(*items[it].cfg)) return false;
    const float relax_max_pmax = env_relax_max_pmax();
    const double relax_min_qdraft = env_relax_min_qdraft();
    const bool relax_cert_guard = (l3_mode() != 3) && (relax_max_pmax > 0.0f && relax_max_pmax < 1.0f);
    const bool relax_q_guard = (l3_mode() != 3) && (relax_min_qdraft > 0.0);
    const auto t0 = std::chrono::steady_clock::now();
    const bool use_graph = l3_graph_ready && l3_pre_pair_of.size() == dev.size();
    const bool relax_g_fast = resolve_l1_relax_g();
    const bool active_wave_fast = relax_g_fast && l3_mode() != 3 && dev.size() == 1 &&
                                  pw_x >= 0 && pw_y >= 0 && items[dev[0]].req == pw_win[pw_x].req;
    if (!use_graph && l3_mode() != 3 && !active_wave_fast) {
      const bool mtp3_ru_fast = resolve_mtp3_runner_up();
      const int32_t special_start = special_token_floor;
      const auto live_fast = [&](size_t it, int32_t c) {
        if (c < 0 || static_cast<size_t>(c) >= last_row_of[it].size()) return false;
        const int row = last_row_of[it][static_cast<size_t>(c)];
        return !items[it].tree->nodes[static_cast<size_t>(c)].pruned && row >= 0 && !h_pruned[row];
      };
      bool fits_per_node = true;
      for (size_t di = 0; di < dev.size() && fits_per_node; ++di) {
        const size_t it = dev[di];
        const VerifyItem& vi = items[it];
        const double r_di = static_cast<double>(vi.relax_r >= 0.f ? vi.relax_r : vi.cfg->relax_r);
        if (!(r_di > 0.0)) continue;
        (void)resolve_l1_relax_wave(false);
        const DraftTree& t = *vi.tree;
        for (size_t vn = 0; vn < t.nodes.size(); ++vn) {
          if (static_cast<int>(t.nodes[vn].order.size()) > l3::kMaxTests) {
            int live_cnt = 0;
            for (int32_t ch : t.nodes[vn].order) {
              if (live_fast(it, ch) && t.nodes[static_cast<size_t>(ch)].token < special_start) ++live_cnt;
            }
            if (live_cnt > l3::kMaxTests) {
              fits_per_node = false;
              break;
            }
          }
        }
      }
      if (fits_per_node) {
        int32_t tot_pairs = 0;
        unsigned long long tot_ranked = 0;
        for (size_t di = 0; di < dev.size(); ++di) {
          const size_t it = dev[di];
          const VerifyItem& vi = items[it];
          const DraftTree& t = *vi.tree;
          const double r_di = static_cast<double>(vi.relax_r >= 0.f ? vi.relax_r : vi.cfg->relax_r);
          const double node_scale = mtp3_ru_fast ? 0.65 : 1.0;
          const double r_min = node_scale * r_di;
          const double lnr_lo = (r_di > 0.0) ? (std::log(r_min) - 1e-9) : 0.0;
          WalkResult& w = vo.walk[it];
          w = WalkResult{};
          bool masked_all = false;
          int32_t v = 0;
          for (;;) {
            const int row = (v >= 0 && static_cast<size_t>(v) < last_row_of[it].size())
                                ? last_row_of[it][static_cast<size_t>(v)]
                                : -1;
            if (row < 0) fail("spec: L3 walk reached node {} of request {} without a window row", v, vi.req);
            const int32_t am = h_out[row];
            if (am < 0 || am >= D.vocab) {
              w.done = false;
              w.flags = exec::kVerifyGrammarEnd;
              masked_all = true;
              break;
            }
            int32_t acc = -1;
            for (int32_t ch : t.nodes[static_cast<size_t>(v)].order) {
              if (live_fast(it, ch) && t.nodes[static_cast<size_t>(ch)].token == am) { acc = ch; break; }
            }
            if (acc < 0 && r_di > 0.0 && am < special_start && !t.nodes[static_cast<size_t>(v)].order.empty()) {
              l3::Tests step_a{};
              step_a.vocab = D.vocab;
              step_a.want_pmax = relax_cert_guard ? 1 : 0;
              int32_t step_ch[l3::kMaxTests];
              for (int32_t ch : t.nodes[static_cast<size_t>(v)].order) {
                if (!live_fast(it, ch)) continue;
                const int32_t ch_tok = t.nodes[static_cast<size_t>(ch)].token;
                if (ch_tok >= special_start) continue;
                bool dup = false;
                for (int d_i = 0; d_i < step_a.n; ++d_i) {
                  if (step_ch[d_i] == ch) { dup = true; break; }
                }
                if (dup) continue;
                step_ch[step_a.n] = ch;
                step_a.t[step_a.n++] = l3::Test{row, ch_tok, am, 0, lnr_lo};
              }
              if (step_a.n > 0) {
                if (main_logits_deferred) {
                  run_tp_relax_tests(step_a);
                } else {
                  l3::relax_tests_kernel<<<step_a.n, l3::kBlock, 0, st>>>(logits, step_a, l3_dout);
                  VX_CK(cudaGetLastError());
                  VX_CK(cudaStreamSynchronize(st));
                }
                tot_pairs += step_a.n;
                for (int k = 0; k < step_a.n; ++k) {
                  if (l3_hout[k].above >= 0) ++tot_ranked;
                }
                for (int k = 0; k < step_a.n; ++k) {
                  const l3::Out& o = l3_hout[k];
                  if (!std::isfinite(o.zm)) fail("spec: L3 row {} has a non-finite argmax logit", row);
                  if (!std::isfinite(o.zt)) continue;
                  const double rel = std::exp(static_cast<double>(o.zt) - static_cast<double>(o.zm));
                  if (!(rel >= r_min)) continue;
                  if (o.above < 0) fail("spec: L3 rank not counted for a pair that passes exp(z - zmax) >= R (row {})", row);
                  if (relax_cert_guard && o.pmax > 0.0f && o.pmax >= relax_max_pmax) continue;
                  if (relax_q_guard) {
                    const int32_t ch_k = step_ch[k];
                    const double pq_v = t.nodes[static_cast<size_t>(v)].path_q;
                    const double pq_c = t.nodes[static_cast<size_t>(ch_k)].path_q;
                    const double q_draft = (pq_v > 1e-12 && pq_c > 0.0) ? (pq_c / pq_v) : 1.0;
                    if (q_draft < relax_min_qdraft && rel < 0.65) continue;
                  }
                  if ((rel >= r_di && o.above < 20) || (mtp3_ru_fast && o.above == 1 && rel >= r_min)) {
                    acc = step_ch[k];
                    ++w.relaxed;
                    break;
                  }
                }
              }
            }
            if (acc < 0) {
              w.bonus = am;
              break;
            }
            w.path.push_back(acc);
            v = acc;
          }
          if (!masked_all) w.done = true;
          l3_stats().relaxed += static_cast<unsigned long long>(w.relaxed);
        }
        {
          L3Stats& s = l3_stats();
          ++s.walks;
          s.pairs += static_cast<unsigned long long>(tot_pairs);
          s.ranked += tot_ranked;
        }
        vo.d2h_bytes += sizeof(l3::Out) * static_cast<size_t>(tot_pairs);
        vo.sampler_gpu_ms = (tot_pairs > 0) ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() : 0.0;
        return true;
      }
    }
    l3::Tests a{};
    a.vocab = D.vocab;
    a.want_pmax = relax_cert_guard ? 1 : 0;
    std::vector<std::vector<int32_t>> pair_of(dev.size());  // [device item][child node] -> pair index, -1 = none
    std::vector<double> R(dev.size());
    const bool relax_g = resolve_l1_relax_g();
    const bool mtp3_ru_walk = resolve_mtp3_runner_up();
    int32_t pw_g_pair = -1;
    const auto live = [&](size_t it, int32_t c) {  // as device_walk's WNode::pruned (and gen_spec's prune of the tree)
      const int row = last_row_of[it][static_cast<size_t>(c)];
      return !items[it].tree->nodes[static_cast<size_t>(c)].pruned && row >= 0 && !h_pruned[row];
    };
    for (size_t di = 0; di < dev.size(); ++di) {
      const size_t it = dev[di];
      const VerifyItem& vi = items[it];
      const DraftTree& t = *vi.tree;
      const float rf = vi.relax_r >= 0.f ? vi.relax_r : vi.cfg->relax_r;  // ds::Params::relax_r of device_walk
      R[di] = static_cast<double>(rf);
      if (use_graph) {
        pair_of[di] = l3_pre_pair_of[di];
        continue;
      }
      pair_of[di].assign(t.nodes.size(), -1);
      if (!(R[di] > 0.0)) continue;
      const bool active_wave = relax_g && l3_mode() != 3 && dev.size() == 1 && pw_x >= 0 && pw_y >= 0 && vi.req == pw_win[pw_x].req;
      const bool relax_wave = resolve_l1_relax_wave(active_wave);
      const char* s_rgs = std::getenv("VX_L1_RELAX_G_SCALE");
      double rg_scale = (pw_pol.l1_relax_g_scale >= 0.0) ? pw_pol.l1_relax_g_scale
                                                         : ((s_rgs && *s_rgs) ? std::atof(s_rgs) : 0.65);
      if (!(rg_scale > 0.0 && std::isfinite(rg_scale))) rg_scale = 0.65;
      const double node_scale = relax_wave ? std::min(rg_scale, mtp3_ru_walk ? 0.65 : 1.0) : (mtp3_ru_walk ? 0.65 : 1.0);
      const double lnr_lo = std::log(node_scale * R[di]) - 1e-9;
      for (size_t v = 0; v < t.nodes.size(); ++v) {
        const int row = last_row_of[it][v];
        if (row < 0 || t.nodes[v].order.empty()) continue;
        const int32_t am = h_out[row];
        bool am_child = false;
        for (int32_t ch : t.nodes[v].order)
          if (live(it, ch) && t.nodes[static_cast<size_t>(ch)].token == am) { am_child = true; break; }
        if (am_child) continue;
        for (int32_t ch : t.nodes[v].order) {
          if (!live(it, ch) || pair_of[di][static_cast<size_t>(ch)] >= 0) continue;
          if (a.n >= l3::kMaxTests) return false;
          a.t[a.n] = l3::Test{row, t.nodes[static_cast<size_t>(ch)].token, am, 0, lnr_lo};
          pair_of[di][static_cast<size_t>(ch)] = a.n++;
        }
      }
      if (active_wave) {
        const PwWin& x = pw_win[pw_x];
        const PwWin& y = pw_win[pw_y];
        const int lv = x.last_node;
        const int lrow = (lv >= 0 && static_cast<size_t>(lv) < last_row_of[it].size()) ? last_row_of[it][static_cast<size_t>(lv)] : -1;
        if (lrow >= 0 && !h_pruned[lrow] && y.g >= 0 && y.g < D.vocab && y.g != h_out[lrow] && a.n < l3::kMaxTests) {
          const double lnr_lo_g = std::log(std::min(rg_scale, mtp3_ru_walk ? 0.65 : 1.0) * R[di]) - 1e-9;
          a.t[a.n] = l3::Test{lrow, y.g, h_out[lrow], 0, lnr_lo_g};
          pw_g_pair = a.n++;
        }
      }
    }
    if (!use_graph && a.n > 0) {
      if (main_logits_deferred) {
        run_tp_relax_tests(a);
      } else {
        l3::relax_tests_kernel<<<a.n, l3::kBlock, 0, st>>>(logits, a, l3_dout);
        VX_CK(cudaGetLastError());
        VX_CK(cudaStreamSynchronize(st));
      }
    }
    const int32_t n_pairs = use_graph ? (l3_htests ? l3_htests->n : 0) : a.n;
    const bool active_wave2 = relax_g && l3_mode() != 3 && dev.size() == 1 && pw_x >= 0 && pw_y >= 0 && items[dev[0]].req == pw_win[pw_x].req;
    const bool relax_wave2 = resolve_l1_relax_wave(active_wave2);
    const char* s_rgs2 = std::getenv("VX_L1_RELAX_G_SCALE");
    double rg_scale2 = (pw_pol.l1_relax_g_scale >= 0.0) ? pw_pol.l1_relax_g_scale
                                                        : ((s_rgs2 && *s_rgs2) ? std::atof(s_rgs2) : 0.65);
    if (!(rg_scale2 > 0.0 && std::isfinite(rg_scale2))) rg_scale2 = 0.65;
    const char* s_rgr2 = std::getenv("VX_L1_RELAX_G_RANK");
    const int rg_rank2 = (pw_pol.l1_relax_g_rank >= 0) ? pw_pol.l1_relax_g_rank
                                                       : ((s_rgr2 && *s_rgr2) ? std::atoi(s_rgr2) : 8);
    const int32_t special_start = special_token_floor;
    for (size_t di = 0; di < dev.size(); ++di) {
      const size_t it = dev[di];
      const DraftTree& t = *items[it].tree;
      WalkResult& w = vo.walk[it];
      w = WalkResult{};
      w.done = true;
      int32_t v = 0;
      for (;;) {
        const int row = last_row_of[it][static_cast<size_t>(v)];
        if (row < 0) fail("spec: L3 walk reached node {} of request {} without a window row", v, items[it].req);
        const int32_t am = h_out[row];
        int32_t acc = -1;
        for (int32_t ch : t.nodes[static_cast<size_t>(v)].order)
          if (live(it, ch) && t.nodes[static_cast<size_t>(ch)].token == am) { acc = ch; break; }
        if (acc < 0 && R[di] > 0.0 && am < special_start)
          for (int32_t ch : t.nodes[static_cast<size_t>(v)].order) {
            if (!live(it, ch)) continue;
            if (t.nodes[static_cast<size_t>(ch)].token >= special_start) continue;
            const int k = pair_of[di][static_cast<size_t>(ch)];
            if (k < 0) fail("spec: L3 pair missing for node {} of request {}", ch, items[it].req);
            const l3::Out& o = l3_hout[k];
            if (!std::isfinite(o.zm)) fail("spec: L3 row {} has a non-finite argmax logit", row);
            if (!std::isfinite(o.zt)) continue;
            const double rel = std::exp(static_cast<double>(o.zt) - static_cast<double>(o.zm));
            const double r_min = (relax_wave2 ? std::min(rg_scale2, mtp3_ru_walk ? 0.65 : 1.0) : (mtp3_ru_walk ? 0.65 : 1.0)) * R[di];
            if (!(rel >= r_min)) continue;
            if (o.above < 0) fail("spec: L3 rank not counted for a pair that passes exp(z - zmax) >= R (row {})", row);
            if (relax_cert_guard && o.pmax > 0.0f && o.pmax >= relax_max_pmax) continue;
            if (relax_q_guard) {
              const double pq_v = t.nodes[static_cast<size_t>(v)].path_q;
              const double pq_c = t.nodes[static_cast<size_t>(ch)].path_q;
              const double q_draft = (pq_v > 1e-12 && pq_c > 0.0) ? (pq_c / pq_v) : 1.0;
              if (q_draft < relax_min_qdraft && rel < 0.65) continue;
            }
            if ((rel >= R[di] && o.above < 20) ||
                (mtp3_ru_walk && o.above == 1 && rel >= r_min) ||
                (relax_wave2 && o.above <= rg_rank2 && rel >= rg_scale2 * R[di])) {
              acc = ch;
              ++w.relaxed;
              break;
            }
          }
        if (acc < 0) {
          if (pw_g_pair >= 0 && v == pw_win[pw_x].last_node && am < special_start && pw_win[pw_y].g < special_start) {
            const l3::Out& o = l3_hout[pw_g_pair];
            if (!std::isfinite(o.zm)) fail("spec: L3 row {} has a non-finite argmax logit", row);
            if (std::isfinite(o.zt)) {
              const double rel = std::exp(static_cast<double>(o.zt) - static_cast<double>(o.zm));
              const double r_min = std::min(rg_scale2, mtp3_ru_walk ? 0.65 : 1.0) * R[di];
              if (rel >= r_min) {
                if (o.above < 0) fail("spec: L3 rank not counted for a pair that passes exp(z - zmax) >= R (row {})", row);
                const bool cert_blocked = relax_cert_guard && o.pmax > 0.0f && o.pmax >= relax_max_pmax;
                if (!cert_blocked &&
                    ((rel >= R[di] && o.above < 20) ||
                     (o.above == 1 && rel >= rg_scale2 * R[di]) ||
                     (o.above <= rg_rank2 && rel >= rg_scale2 * R[di]))) {
                  w.bonus = pw_win[pw_y].g;
                  ++w.relaxed;
                  break;
                }
              }
            }
          }
          w.bonus = am;
          break;
        }
        w.path.push_back(acc);
        v = acc;
      }
      l3_stats().relaxed += static_cast<unsigned long long>(w.relaxed);
      if (l3_mode() == 3) l3_check(items[it], it, R[di], w);
    }
    {
      L3Stats& s = l3_stats();
      ++s.walks;
      s.pairs += static_cast<unsigned long long>(n_pairs);
      for (int k = 0; k < n_pairs; ++k) s.ranked += l3_hout[k].above >= 0 ? 1ull : 0ull;
    }
    vo.d2h_bytes += sizeof(l3::Out) * static_cast<size_t>(n_pairs);
    vo.sampler_gpu_ms = (!use_graph && a.n > 0) ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() : 0.0;
    return true;
  }
  float lambda_bytes() const { return static_cast<float>(sc.prune_lambda_mb * 1e6); }

  static bool tp_fast_stats_on() {
    static const bool on = [] {
      const char* e = std::getenv("VX_TP_FAST_STATS");
      return !(e && *e && e[0] == '0');
    }();
    return on;
  }
  static bool tp_commit_async_on() {
    static const bool on = [] {
      const char* e = std::getenv("VX_TP_COMMIT_ASYNC");
      return !(e && *e && e[0] == '0');
    }();
    return on;
  }
  sd::PlanStats read_stats(size_t* transferred = nullptr) const {
    if (!pipeline) return read_stats_local(transferred);
    if (tp_fast_stats_on() && E && E->tp_dense_active && E->n_ram == 0 && !s3) {
      return sd::PlanStats{};  // 100%-VRAM TP+EP: 0 host misses/overflow/pruned; avoid 4x sync PCIe D2H of zero pstats
    }
    struct DevRestore {
      int dev;
      ~DevRestore() { if (dev >= 0) (void)cudaSetDevice(dev); }
    } dev_restore{prepared_device};
    sd::PlanStats total{};
    for (auto* stage : controller_stages) {
      VX_CK(cudaSetDevice(stage->prepared_device));
      const auto v = stage->read_stats_local(transferred);
      total.cells += v.cells; total.misses += v.misses; total.miss_bytes += v.miss_bytes;
      total.overflow += v.overflow; total.pruned_rows += v.pruned_rows;
    }
    return total;
  }
  sd::PlanStats read_stats_local(size_t* bytes = nullptr) const {
    if (s3) {  // the stage's S1-style counters: cells, misses, miss bytes, windows per layer
      if (s3->all_vram_static()) {
        sd::PlanStats t{};
        t.cells = s3->report().cells;
        return t;
      }
      const size_t n = 4 * E->L.size();
      std::vector<unsigned long long> q;
      const unsigned long long* src = nullptr;
      if (stats_in_host && h_s3_stats && E->L.size() <= stats_layer_cap) {
        src = h_s3_stats;
      } else {
        q.resize(n);
        VX_CK(cudaMemcpy(q.data(), s3_stats, n * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        src = q.data();
      }
      if (bytes) *bytes += n * sizeof(unsigned long long);
      sd::PlanStats t{};
      for (size_t l = 0; l < E->L.size(); ++l) t.cells += src[4 * l], t.misses += src[4 * l + 1], t.miss_bytes += src[4 * l + 2];
      return t;
    }
    const size_t n = E->L.size();
    std::vector<sd::PlanStats> s;
    const sd::PlanStats* src = nullptr;
    if (stats_in_host && h_pstats && E->L.size() <= stats_layer_cap) {
      src = h_pstats;
    } else {
      s.resize(n);
      VX_CK(cudaMemcpy(s.data(), pstats, n * sizeof(sd::PlanStats), cudaMemcpyDeviceToHost));
      src = s.data();
    }
    if (bytes) *bytes += n * sizeof(sd::PlanStats);
    sd::PlanStats t{};
    for (size_t l = 0; l < n; ++l) {
      const auto& x = src[l];
      t.cells += x.cells, t.misses += x.misses, t.miss_bytes += x.miss_bytes, t.overflow += x.overflow, t.pruned_rows += x.pruned_rows;
    }
    return t;
  }

  // ---- commit ----------------------------------------------------------------------------------------------------------
  void commit(const std::vector<VerifyItem>& items, const std::vector<std::vector<int32_t>>& paths, const std::vector<int32_t>& finals,
              bool more = false) {
    struct CommitGuard {
      Impl& self;
      bool active = true;
      ~CommitGuard() {
        if (active) self.abort_uncommitted_verify();
      }
    } commit_guard{*this};
    if (items.size() != last_row_of.size()) fail("spec: commit does not match the last window");
    // Check that the commit matches the last window (same requests, paths from the root through the tree) and stays
    // inside the context, all checked before anything is written
    if (paths.size() != items.size() || finals.size() != items.size())
      fail("spec: commit with {} paths / {} finals for {} items", paths.size(), finals.size(), items.size());
    for (size_t it = 0; it < items.size(); ++it) {
      if (it >= last_reqs.size() || items[it].req != last_reqs[it]) fail("spec: commit item {} is not the last window's request", it);
      const DraftTree& t = *items[it].tree;
      int32_t prev = 0;
      for (int32_t v : paths[it]) {
        if (v <= 0 || v >= static_cast<int32_t>(t.nodes.size()) || t.nodes[static_cast<size_t>(v)].parent != prev)
          fail("spec: commit path of request {} does not run from the root through the tree (node {})", items[it].req, v);
        prev = v;
      }
      if (finals[it] < 0 || finals[it] >= D.vocab) fail_request(items[it].req, "spec: final token {} outside the vocabulary", finals[it]);
      if (rq(items[it].req).pos + static_cast<int>(paths[it].size()) >= E->cfg.max_context)
        fail_request(items[it].req, "spec: commit of request {} would pass the context ({} + {} >= {})", items[it].req,
                     rq(items[it].req).pos, paths[it].size(), E->cfg.max_context);
    }
    gmark(G_ACCEPT);
    if (token_recycle_active()) {
      for (size_t it = 0; it < items.size(); ++it) {
        const DraftTree& t = *items[it].tree;
        const SReq& q = rq(items[it].req);
        const int32_t prev_root = !q.hist.empty() ? q.hist.back() : -1;
        const int n_nodes = static_cast<int>(t.nodes.size());
        if (n_nodes > 0) {
          std::vector<uint8_t> acc_mask(static_cast<size_t>(n_nodes), 0);
          acc_mask[0] = 1;
          for (int32_t v : paths[it])
            if (v >= 0 && v < n_nodes) acc_mask[static_cast<size_t>(v)] = 1;
          for (int u = 0; u < n_nodes; ++u) {
            const int32_t cur_tok = t.nodes[static_cast<size_t>(u)].token;
            const int par = t.nodes[static_cast<size_t>(u)].parent;
            const int32_t prev_tok = (u == 0) ? prev_root : ((par >= 0 && par < n_nodes) ? t.nodes[static_cast<size_t>(par)].token : -1);
            int32_t next_tok = -1;
            if (h_out && static_cast<size_t>(u) < last_row_of[it].size()) {
              const int row = last_row_of[it][static_cast<size_t>(u)];
              if (row >= 0) next_tok = h_out[row];
            }
            if (next_tok >= 0 && next_tok < D.vocab) {
              token_recycle_.record_transition(prev_tok, cur_tok, next_tok, -1, /*from_target_verify=*/true,
                                               /*is_rejected_carryover=*/acc_mask[static_cast<size_t>(u)] == 0);
            }
          }
          // Record the final bonus token transition along the accepted path as well
          const int last_acc = paths[it].empty() ? 0 : paths[it].back();
          const int last_par = t.nodes[static_cast<size_t>(last_acc)].parent;
          const int32_t last_prev = (last_acc == 0) ? prev_root
                                    : ((last_par >= 0 && last_par < n_nodes) ? t.nodes[static_cast<size_t>(last_par)].token : -1);
          token_recycle_.record_transition(last_prev, t.nodes[static_cast<size_t>(last_acc)].token, finals[it], -1,
                                           /*from_target_verify=*/true, /*is_rejected_carryover=*/false);
        }
      }
    }
    if (pipeline) {
      if (pw_mode() == 3) pw_diag(items, paths, finals, more);
      if (pw_overlap() && pw_commit(items, paths, finals, more)) { commit_guard.active = false; return; }
      std::vector<internal::AcceptedPath> accepted;
      for (size_t i = 0; i < items.size(); ++i) {
        internal::AcceptedPath p;
        p.base_req = rq(items[i].req).base_req; p.next_token = finals[i];
        p.rows.push_back(last_row_of[i][0]);
        for (int node : paths[i]) {
          const int row = last_row_of[i].at(static_cast<size_t>(node));
          if (row < 0) fail("spec: accepted node was absent from the window");
          p.rows.push_back(row);
        }
        accepted.push_back(std::move(p));
      }
      if (vx_s7_opt_on()) {
        for (auto* stage : controller_stages) {
          if (!stage || !stage->E || !stage->s3) continue;
          if (more && stage->s3->pre_launch()) {
            stage->s3->pre_begin(stage->E->epoch + 1);
          } else {
            stage->s3->flush_deferred();
          }
        }
      }
      bool side_hit = false;
      DraftTree side_matched;
      if (side_pool && items.size() == 1 && more && side_last_pol_valid) {
        side_hit = side_try_take(items[0].req, paths[0], finals[0], side_matched, side_streak);
      }
      struct SideD2hGuard {
        Impl* self;
        bool active = false;
        ~SideD2hGuard() {
          if (!active) return;
          try { self->side_wait_d2h(); } catch (...) {}
        }
      } side_d2h_guard{this, false};
      if (side_pool && items.size() == 1 && !accepted.empty()) {
        const auto& a0 = accepted[0];
        const int n_win_rows = attached_tree.requests.empty() ? static_cast<int>(a0.rows.size())
                                                              : attached_tree.requests[0].count;
        side_note_window_result(side_cur_from_side, static_cast<int>(a0.rows.size()), n_win_rows, side_streak,
                                side_hit);
        const int base_p = rq(items[0].req).pos;
        std::vector<int> spos(a0.rows.size());
        std::vector<int32_t> stoks(a0.rows.size());
        for (size_t j = 0; j < a0.rows.size(); ++j) {
          spos[j] = base_p + static_cast<int>(j);
          stoks[j] = attached_rows[static_cast<size_t>(a0.rows[j])].token;
        }
        side_record_commit(items[0].req, E->hyper, a0.rows, spos, stoks, /*is_prefill_chunk=*/false);
        side_d2h_guard.active = true;
      }
      if (dflash2_sess && dflash2_tap_buf) {
        if (accepted.size() >= 2) {
          std::vector<std::vector<int>> dpos_all(accepted.size());
          std::vector<std::vector<int32_t>> dtoks_all(accepted.size());
          std::vector<dflash2::CommitItem> citems;
          citems.reserve(accepted.size());
          for (size_t it = 0; it < accepted.size(); ++it) {
            const auto& ai = accepted[it];
            if (ai.rows.empty()) continue;
            const int base_p = rq(items[it].req).pos;
            auto& dpos = dpos_all[it];
            auto& dtoks = dtoks_all[it];
            dpos.resize(ai.rows.size());
            dtoks.resize(ai.rows.size());
            for (size_t j = 0; j < ai.rows.size(); ++j) {
              dpos[j] = base_p + static_cast<int>(j);
              dtoks[j] = attached_rows[static_cast<size_t>(ai.rows[j])].token;
            }
            citems.push_back({items[it].req, ai.rows.data(), dpos.data(), dtoks.data(),
                              static_cast<int>(ai.rows.size())});
          }
          if (!citems.empty()) {
            dflash2::on_commit_batch(dflash2_sess, dflash2_tap_buf, citems.data(),
                                     static_cast<int>(citems.size()), /*is_prefill=*/false, st);
          }
          for (size_t it = 0; it < accepted.size(); ++it) {
            const auto& ai = accepted[it];
            if (ai.rows.empty()) continue;
            const int base_p = rq(items[it].req).pos;
            if (it < finals.size())
              dflash2::on_bonus_token(dflash2_sess, items[it].req, base_p + static_cast<int>(ai.rows.size()), finals[it]);
          }
        } else {
          for (size_t it = 0; it < accepted.size(); ++it) {
            const auto& ai = accepted[it];
            if (ai.rows.empty()) continue;
            const int base_p = rq(items[it].req).pos;
            std::vector<int> dpos(ai.rows.size());
            std::vector<int32_t> dtoks(ai.rows.size());
            for (size_t j = 0; j < ai.rows.size(); ++j) {
              dpos[j] = base_p + static_cast<int>(j);
              dtoks[j] = attached_rows[static_cast<size_t>(ai.rows[j])].token;
            }
            dflash2::on_commit(dflash2_sess, items[it].req, dflash2_tap_buf, ai.rows.data(),
                               dpos.data(), dtoks.data(), static_cast<int>(ai.rows.size()), /*is_prefill=*/false, st);
            if (it < finals.size())
              dflash2::on_bonus_token(dflash2_sess, items[it].req, base_p + static_cast<int>(ai.rows.size()), finals[it]);
          }
        }
      }
      if (side_hit) {
        auto& sq = rq(items[0].req);
        sq.side_ready_valid = true;
        sq.side_ready_root = finals[0];
        sq.side_ready_pos = sq.pos + static_cast<int>(accepted[0].rows.size());
        sq.side_ready_tree = std::move(side_matched);
      }
      commit_pipeline(accepted, true, side_hit, sc.commit_sync || !more);
      if (side_d2h_guard.active) {
        side_d2h_guard.active = false;
        side_wait_d2h();
      }
      commit_guard.active = false;
      if (!more && !items.empty()) pw_state_hash(items[0].req);
      return;
    }
    bool s3_pre_started = false;
    if (vx_s7_opt_on() && s3 && more && s3->pre_launch() && pend_after.live && s3->pre_after()) {
      pre_epoch = E->epoch + 1;
      pend_after.live = false;
      if (!s3_tier) s3->set_window_mode(static_cast<int>(items.size()), 1);
      s3->pre_begin_after(pre_epoch, pend_after.epoch, pend_after.us);
      s3_pre_started = true;
    } else if (tier_async_after_on() && s3 && s3_tier && more && pend_after.live) {
      pend_after.live = false;
      s3->async_after_begin(pend_after.epoch, pend_after.us);
      s3_async_after_live = true;
      s3_pre_started = true;
    }
    const bool fuse_commit = vx_commit_fuse_on();
    int off = 0;
    for (size_t it = 0; it < items.size(); ++it) {
      const auto& path = paths[it];
      const int root_row = (mtp && !last_row_of[it].empty()) ? last_row_of[it][0] : -1;
      h_creq[it] = {items[it].req, static_cast<int32_t>(path.size()), off, root_row};
      for (size_t k = 0; k < path.size(); ++k) {
        const int row = last_row_of[it][static_cast<size_t>(path[k])];
        if (row < 0) fail("spec: accepted node {} was not in the window", path[k]);
        h_cent[off++] = {row, rq(items[it].req).pos + static_cast<int32_t>(k) + 1};
      }
    }
    const int nq = static_cast<int>(items.size());
    VX_CK(cudaMemcpyAsync(d_creq, h_creq, sizeof(sd::CommitReq) * nq, cudaMemcpyHostToDevice, st));
    VX_CK(cudaMemcpyAsync(d_cent, h_cent, sizeof(sd::CommitEntry) * std::max(off, 1), cudaMemcpyHostToDevice, st));
    if (gdn_state_fp16) {
      commit_gdn_fp16_kernel<<<dim3(D.v_heads, D.vd / 32, nq * n_gdn), dim3(32, 4), 0, st>>>(
          nq, d_creq, d_cent, E->d_slots, E->P, d_A, d_dt, D, scr_gkv_f16, scr.gab, scr.n_slots);
    } else {
      sd::commit_gdn_kernel<<<dim3(D.v_heads, D.vd / 32, nq * n_gdn), dim3(32, 4), 0, st>>>(nq, d_creq, d_cent, E->d_slots, E->P, d_A, d_dt, D, scr);
    }
    ck();
    sd::launch_commit_qsa(dim3(n_qsa, nq), st, nq, d_creq, d_cent, E->d_slots, E->P, D, scr);
    ck();
    if (fuse_commit) {
      const unsigned gx = static_cast<unsigned>(( std::max(D.conv_dim, D.HCH) + 255 ) / 256);
      const unsigned gy = static_cast<unsigned>(n_gdn + 1 + (mtp ? (Rm + 1) : 0));
      sd::commit_conv_ple_pend_kernel<<<dim3(gx, gy, nq), 256, 0, st>>>(
          nq, d_creq, d_cent, E->d_slots, E->P, D, scr, mtp ? d_pend : nullptr, hyper, pend_stride(),
          gdn_state_fp16 ? scr_gx_f16 : nullptr);
      ck();
    } else {
      if (gdn_state_fp16) {
        commit_conv_fp16_kernel<<<dim3((D.conv_dim + 255) / 256, n_gdn, nq), 256, 0, st>>>(
            nq, d_creq, d_cent, E->d_slots, E->P, D, scr_gx_f16, scr.n_slots);
      } else {
        sd::commit_conv_kernel<<<dim3((D.conv_dim + 255) / 256, n_gdn, nq), 256, 0, st>>>(nq, d_creq, d_cent, E->d_slots, E->P, D, scr);
      }
      ck();
      sd::commit_ple_kernel<<<dim3((D.HCH + 255) / 256, nq), 256, 0, st>>>(nq, d_creq, d_cent, E->d_slots, E->P, D, scr);
      ck();
    }
    // MTP: the window's root and accepted rows become true steps (their next tokens are now known)
    const bool batch_d2_commit = (dflash2_sess && dflash2_tap_buf && items.size() >= 2);
    std::vector<std::vector<int>> batch_drows;
    std::vector<std::vector<int>> batch_dpos;
    std::vector<std::vector<int32_t>> batch_dtoks;
    std::vector<dflash2::CommitItem> batch_citems;
    std::vector<std::pair<int, int>> batch_bonus;
    if (batch_d2_commit) {
      batch_drows.resize(items.size());
      batch_dpos.resize(items.size());
      batch_dtoks.resize(items.size());
      batch_citems.reserve(items.size());
      batch_bonus.reserve(items.size());
    }
    for (size_t it = 0; it < items.size(); ++it) {
      SReq& q = rq(items[it].req);
      const auto& path = paths[it];
      const DraftTree& t = *items[it].tree;
      std::vector<int32_t> toks{t.nodes[0].token};
      for (int32_t v : path) toks.push_back(t.nodes[static_cast<size_t>(v)].token);
      if (mtp) {
        q.pend.clear();
        for (size_t k = 0; k < toks.size(); ++k) {
          if (!fuse_commit) {
            const int node = k == 0 ? 0 : path[k - 1];
            const int row = last_row_of[it][static_cast<size_t>(node)];
            VX_CK(cudaMemcpyAsync(d_pend + (static_cast<size_t>(items[it].req) * static_cast<size_t>(pend_stride()) + k) * D.HCH, hyper + static_cast<size_t>(row) * D.HCH,
                                  sizeof(float) * D.HCH, cudaMemcpyDeviceToDevice, st));
          }
          const int32_t next = k + 1 < toks.size() ? toks[k + 1] : -1;  // the last waits for the next root (= final token)
          q.pend.push_back({q.pos + static_cast<int>(k), next, static_cast<int>(k)});
        }
      }
      if (dflash2_sess && dflash2_tap_buf && !toks.empty()) {
        if (batch_d2_commit) {
          auto& drows = batch_drows[it];
          auto& dpos = batch_dpos[it];
          auto& dtoks = batch_dtoks[it];
          drows.resize(toks.size());
          dpos.resize(toks.size());
          dtoks = toks;
          for (size_t k = 0; k < toks.size(); ++k) {
            const int node = k == 0 ? 0 : path[k - 1];
            drows[k] = last_row_of[it][static_cast<size_t>(node)];
            dpos[k] = q.pos + static_cast<int>(k);
          }
          batch_citems.push_back({items[it].req, drows.data(), dpos.data(), dtoks.data(),
                                  static_cast<int>(toks.size())});
          if (it < finals.size())
            batch_bonus.push_back({static_cast<int>(it), q.pos + static_cast<int>(toks.size())});
        } else {
          std::vector<int> drows(toks.size()), dpos(toks.size());
          for (size_t k = 0; k < toks.size(); ++k) {
            const int node = k == 0 ? 0 : path[k - 1];
            drows[k] = last_row_of[it][static_cast<size_t>(node)];
            dpos[k] = q.pos + static_cast<int>(k);
          }
          dflash2::on_commit(dflash2_sess, items[it].req, dflash2_tap_buf, drows.data(),
                             dpos.data(), toks.data(), static_cast<int>(toks.size()), /*is_prefill=*/false, st);
          if (it < finals.size())
            dflash2::on_bonus_token(dflash2_sess, items[it].req, q.pos + static_cast<int>(toks.size()), finals[it]);
        }
      }
      for (int32_t tk : toks) q.hist.push_back(tk);
      q.pos += static_cast<int>(toks.size());  // n_ctx published last
    }
    if (batch_d2_commit && !batch_citems.empty()) {
      dflash2::on_commit_batch(dflash2_sess, dflash2_tap_buf, batch_citems.data(),
                               static_cast<int>(batch_citems.size()), /*is_prefill=*/false, st);
      for (const auto& bp : batch_bonus) {
        dflash2::on_bonus_token(dflash2_sess, items[static_cast<size_t>(bp.first)].req, bp.second,
                                finals[static_cast<size_t>(bp.first)]);
      }
    }
    if (ple_ahead_on())  // the next window's root rows (its token is the final one) while the commit kernels run
      for (size_t it = 0; it < items.size(); ++it) {
        const SReq& q = rq(items[it].req);
        if (q.pos >= E->cfg.max_context) continue;
        ple_ahead_at(q.pos, [&](int p) { return p < q.pos ? tok_at(q, p) : finals[it]; });
      }
    gmark(G_COMMIT_HOST);
    if (sc.commit_sync || !more) VX_CK(cudaStreamSynchronize(st));  // with a next window, stream order is enough
    gmark(G_COMMIT_SYNC);
    static const int env_ba_commit = [] {
      const char* s_ba = std::getenv("VX_MTP_BATCH_ADAPT");
      return (!s_ba || !*s_ba) ? 1 : std::atoi(s_ba);
    }();
    const int batch_adapt_commit = sc.batch_adapt >= 0 ? sc.batch_adapt : env_ba_commit;
    bool skip_p0_batch = batch_adapt_commit > 0 && !items.empty() && items.size() >= 3 && items.size() <= 4 && s3 && !s3->all_vram_static();
    if (skip_p0_batch) {
      for (const auto& vi : items) {
        if (!vi.tree || vi.tree->nodes.size() > 1) { skip_p0_batch = false; break; }
      }
    }
    if (mtp && sc.commit_pass0 && !skip_p0_batch) {  // the next window's pass 0 now (the final tokens are the next roots)
      std::vector<int> rs;
      for (const auto& vi : items) rs.push_back(vi.req);
      issue_pass0(rs, finals);
    }
    gmark(G_P0_ISSUE);
    // S3, while the issued pass 0 runs on the GPU: pre_launch (the caller goes on to the next window: the stage's flush
    // and the next window's before_launch on its helper, joined by launch_main), else defer_after's rest here
    if (!s3_pre_started) {
      if (s3 && more && s3->pre_launch()) {
        pre_epoch = E->epoch + 1;  // fill_main's ++E->epoch: the next main window
        if (!s3_tier) s3->set_window_mode(static_cast<int>(items.size()), 1);
        if (pend_after.live && s3->pre_after()) {  // pre_launch 3: the verify window's late after_sync goes to the helper too
          pend_after.live = false;
          s3->pre_begin_after(pre_epoch, pend_after.epoch, pend_after.us);
        } else {
          finish_after();  // the verify window's after_sync, now that the commit kernels and pass 0 are queued
          s3->pre_begin(pre_epoch);
        }
      } else if (s3) {
        finish_after();
        s3->flush_deferred();
      }
    }
    commit_guard.active = false;
    gmark(G_S3_NEXT);
    if (gts.live) ++gts.cycles;
    if (!more) gts.live = false;
  }

  std::vector<float> step_certain(int req, int32_t token) {
    if (pipeline && pw_overlap()) pw_require_idle();
    SReq& q = rq(req);
    if (token < 0 || token >= D.vocab) fail_request(req, "spec: step_certain token {} outside vocabulary ({})", token, D.vocab);
    if (q.pos < 0 || q.pos >= E->cfg.max_context) fail_request(req, "spec: step_certain position {} outside context ({})", q.pos, E->cfg.max_context);
    drop_pass0();
    if (side_pool) side_reset_req(req);
    WRow w;
    w.req = req;
    w.pos = q.pos;
    w.token = token;
    w.cert = true;
    w.want = true;
    w.base = q.pos;
    w.anc = {0};
    const auto tok = [&](int p) { return p < q.pos ? tok_at(q, p) : token; };
    w.ngram = ngram_of(w.pos, tok);
    fill_main({w}, {{0, 1, 1, req}}, 1, 4);
    if (dflash2_sess) dflash2::on_window_disarm(dflash2_sess, false, false);
    launch_main(1, 1, nullptr);
    ensure_main_logits();
    std::vector<float> z(static_cast<size_t>(D.vocab));
    VX_CK(cudaMemcpyAsync(z.data(), logits, sizeof(float) * D.vocab, cudaMemcpyDeviceToHost, st));
    VX_CK(cudaStreamSynchronize(st));
    if (dflash2_sess) {
      if (dflash2_tap_buf) {
        const int cur_pos = q.pos;
        dflash2::on_commit(dflash2_sess, req, dflash2_tap_buf, nullptr, &cur_pos, &token, 1, /*is_prefill=*/false, st);
      } else {
        dflash2::invalidate_req(dflash2_sess, req);
      }
    }
    if (pipeline) {
      if (mtp && !q.pend.empty()) {
        for (auto& p : q.pend)
          if (p.token < 0) p.token = token;
        run_true_steps({req}, false, {});
      }
      commit_pipeline({internal::AcceptedPath{q.base_req, {0}, 0}}, false);
      if (mtp) run_true_steps({req}, true, {});
      return z;
    }
    if (mtp) {  // keep the MTP in step: this position becomes a true step once its next token is known
      for (auto& p : q.pend)
        if (p.token < 0) p.token = token;
      const int prow = static_cast<int>(q.pend.size());
      if (prow >= pend_stride()) fail("spec: too many pending MTP steps in step_certain");
      VX_CK(cudaMemcpyAsync(d_pend + (static_cast<size_t>(req) * static_cast<size_t>(pend_stride()) + prow) * D.HCH, hyper, sizeof(float) * D.HCH, cudaMemcpyDeviceToDevice, st));
      q.pend.push_back({q.pos, -1, prow});
      run_true_steps({req}, true, {});
    }
    q.hist.push_back(token);
    q.pos += 1;
    return z;
  }

  // ---- state dumps (bit comparisons) -----------------------------------------------------------------------------------
  template <class T>
  void append(std::vector<uint8_t>& out, const T* dev, size_t n) const {
    const size_t at = out.size();
    out.resize(at + n * sizeof(T));
    VX_CK(cudaMemcpy(out.data() + at, dev, n * sizeof(T), cudaMemcpyDefault));
  }
  // ---- request-slot snapshots (SpecEngine::save_slot / load_slot) ----------------------------------------------------
  // One slot's device state in a fixed order. Build a read-only copy plan first, before a restore can write. S1 pools (GDN state,
  // conv, PLE ring, raw-key ring, the KV / pooled pages of `pos` positions) then the MTP layer (raw-key ring, pages of
  // `n_mtp` positions, the pending true steps' hidden rows).
  std::vector<detail::SlotRegion> slot_regions(int slot, int pos, int n_mtp, const std::vector<std::array<int32_t, 3>>& pend) {
    VX_CK(cudaStreamSynchronize(st));
    std::vector<detail::SlotRegion> regions;
    const auto io = [&](void* dev, size_t bytes) { regions.push_back({dev, bytes}); };
    auto pages = [&](const Pools& p, const Dims& pd, int nq, int n) {
      if (!nq) return;
      std::vector<int32_t> bt(static_cast<size_t>(nq) * D.max_pages);
      VX_CK(cudaMemcpy(bt.data(), p.block_table + static_cast<size_t>(slot) * nq * D.max_pages, bt.size() * 4, cudaMemcpyDeviceToHost));
      const size_t pe = static_cast<size_t>(D.page) * pd.kv_heads * pd.hd;    // K or V elements per page
      const size_t pp = static_cast<size_t>(D.page / D.ix_ratio) * D.ix_dim;  // pooled floats per page
      for (int ql = 0; ql < nq; ++ql)
        for (int pg = 0; pg < (n + D.page - 1) / D.page; ++pg) {
          const int pid = static_cast<int>(exec::kv_slot(static_cast<uint32_t>(bt[static_cast<size_t>(ql) * D.max_pages + pg])));
          const bool rm = p.is_ram_page(pid);
          const int64_t t_np = rm ? p.n_ram_pages : p.vram_pages_stride();
          const int64_t t_pid = rm ? (static_cast<int64_t>(pid) - p.vram_pages_stride()) : static_cast<int64_t>(pid);
          const int64_t kv_base = static_cast<int64_t>(ql) * t_np + t_pid;
          const int64_t pool_base = static_cast<int64_t>(ql) * p.n_pages_total + static_cast<int64_t>(pid);
          const KvSliceBytes sl = kv_slice_bytes(p.kv_mode, static_cast<uint64_t>(kv_base) * pe, pe);
          io(p.k_tier_as<uint8_t>(rm) + sl.k_off, static_cast<size_t>(sl.k_bytes));
          io(p.v_tier_as<uint8_t>(rm) + sl.v_off, static_cast<size_t>(sl.v_bytes));
          if (sl.k_scale_bytes > 0) {
            io(reinterpret_cast<uint8_t*>(p.k_scale_tier(rm)) + sl.k_scale_off, static_cast<size_t>(sl.k_scale_bytes));
          }
          if (sl.v_scale_bytes > 0) {
            io(reinterpret_cast<uint8_t*>(p.v_scale_tier(rm)) + sl.v_scale_off, static_cast<size_t>(sl.v_scale_bytes));
          }
          if (uint32_t* qp = p.k_qjl_tier(rm)) {
            const uint64_t qoff = kv_qjl_span_bytes(p.kv_mode, static_cast<uint64_t>(kv_base) * pe);
            const uint64_t qlen = kv_qjl_span_bytes(p.kv_mode, pe);
            io(reinterpret_cast<uint8_t*>(qp) + qoff, static_cast<size_t>(qlen));
          }
          io(p.pooled + pool_base * static_cast<int64_t>(pp), pp * sizeof(float));
        }
    };
    const Pools& P = E->P;
    const size_t ns = static_cast<size_t>(n_gdn) * D.v_heads * D.kd * D.vd, nc = static_cast<size_t>(n_gdn) * 3 * D.conv_dim;
    const size_t nr = static_cast<size_t>(n_qsa) * 4 * D.ix_dim;
    if (ns) io(P.gdn_state + slot * ns, ns * sizeof(float));
    if (nc) io(P.gdn_conv + slot * nc, nc * sizeof(float));
    if (E->ple_layer >= 0) io(P.ple_hist + static_cast<size_t>(slot) * 9 * D.HCH, static_cast<size_t>(9) * D.HCH * sizeof(float));
    if (nr) io(P.raw_keys + slot * nr, nr * sizeof(float));
    pages(P, D, n_qsa, pos);
    if (!mtp) return regions;
    const Dims& md = m_tp_active ? D : D_full;
    io(mp.raw_keys + static_cast<size_t>(slot) * 4 * D.ix_dim, static_cast<size_t>(4) * D.ix_dim * sizeof(float));
    pages(mp, md, 1, n_mtp);
    for (const auto& e : pend) {
      if (e[2] < 0 || e[2] >= pend_stride()) fail("spec: slot snapshot pending row {} outside this engine's {} rows", e[2], pend_stride());
      io(d_pend + (static_cast<size_t>(slot) * static_cast<size_t>(pend_stride()) + static_cast<size_t>(e[2])) * D.HCH, D.HCH * sizeof(float));
    }
    return regions;
  }
  size_t slot_expected_bytes(int pos, int n_mtp, size_t n_pend) const {
    const Pools& P = E->P;
    const size_t ns = static_cast<size_t>(n_gdn) * D.v_heads * D.kd * D.vd;
    const size_t nc = static_cast<size_t>(n_gdn) * 3 * D.conv_dim;
    const size_t nr = static_cast<size_t>(n_qsa) * 4 * D.ix_dim;
    const auto pages_bytes = [&](const Pools& p, const Dims& pd, int nq, int n) -> size_t {
      if (!nq || n <= 0) return 0;
      const size_t pe = static_cast<size_t>(D.page) * pd.kv_heads * pd.hd;
      const size_t pp = static_cast<size_t>(D.page / D.ix_ratio) * D.ix_dim;
      const KvSliceBytes sl = kv_slice_bytes(p.kv_mode, 0, pe);
      const size_t qlen = p.k_qjl ? static_cast<size_t>(kv_qjl_span_bytes(p.kv_mode, pe)) : 0u;
      const size_t per_pg = static_cast<size_t>(sl.k_bytes + sl.v_bytes + sl.k_scale_bytes + sl.v_scale_bytes) + qlen + pp * sizeof(float);
      const size_t npg = static_cast<size_t>((n + D.page - 1) / D.page);
      return static_cast<size_t>(nq) * npg * per_pg;
    };
    size_t total = ns * sizeof(float) + nc * sizeof(float) + nr * sizeof(float);
    if (E->ple_layer >= 0) total += static_cast<size_t>(9) * D.HCH * sizeof(float);
    total += pages_bytes(P, D, n_qsa, pos);
    if (!mtp) return total;
    const Dims& md = m_tp_active ? D : D_full;
    total += static_cast<size_t>(4) * D.ix_dim * sizeof(float);
    total += pages_bytes(mp, md, 1, n_mtp);
    total += n_pend * static_cast<size_t>(D.HCH) * sizeof(float);
    return total;
  }
  std::vector<detail::SlotRegion> mtp_regions(int slot, int n_mtp, const std::vector<std::array<int32_t, 3>>& pend) {
    VX_CK(cudaStreamSynchronize(st));
    std::vector<detail::SlotRegion> regions;
    if (!mtp) return regions;
    const auto io = [&](void* dev, size_t bytes) { regions.push_back({dev, bytes}); };
    io(mp.raw_keys + static_cast<size_t>(slot) * 4 * D.ix_dim, static_cast<size_t>(4) * D.ix_dim * sizeof(float));
    if (n_mtp > 0) {
      std::vector<int32_t> bt(static_cast<size_t>(D.max_pages));
      VX_CK(cudaMemcpy(bt.data(), mp.block_table + static_cast<size_t>(slot) * D.max_pages, bt.size() * 4, cudaMemcpyDeviceToHost));
      const Dims& md = m_tp_active ? D : D_full;
      const size_t pe = static_cast<size_t>(D.page) * md.kv_heads * md.hd;
      const size_t pp = static_cast<size_t>(D.page / D.ix_ratio) * D.ix_dim;
      for (int pg = 0; pg < (n_mtp + D.page - 1) / D.page; ++pg) {
        const int64_t base = static_cast<int64_t>(exec::kv_slot(static_cast<uint32_t>(bt[static_cast<size_t>(pg)])));
        const KvSliceBytes sl = kv_slice_bytes(mp.kv_mode, static_cast<uint64_t>(base) * pe, pe);
        io(static_cast<uint8_t*>(mp.k) + sl.k_off, static_cast<size_t>(sl.k_bytes));
        io(static_cast<uint8_t*>(mp.v) + sl.v_off, static_cast<size_t>(sl.v_bytes));
        if (sl.k_scale_bytes > 0) {
          io(reinterpret_cast<uint8_t*>(mp.k_scale) + sl.k_scale_off, static_cast<size_t>(sl.k_scale_bytes));
        }
        if (sl.v_scale_bytes > 0) {
          io(reinterpret_cast<uint8_t*>(mp.v_scale) + sl.v_scale_off, static_cast<size_t>(sl.v_scale_bytes));
        }
        if (mp.k_qjl) {
          const uint64_t qoff = kv_qjl_span_bytes(mp.kv_mode, static_cast<uint64_t>(base) * pe);
          const uint64_t qlen = kv_qjl_span_bytes(mp.kv_mode, pe);
          io(reinterpret_cast<uint8_t*>(mp.k_qjl) + qoff, static_cast<size_t>(qlen));
        }
        io(mp.pooled + base * static_cast<int64_t>(pp), pp * sizeof(float));
      }
    }
    for (const auto& e : pend) {
      if (e[2] < 0 || e[2] >= pend_stride()) fail("spec: prefix checkpoint pending row {} outside this engine's {} rows", e[2], pend_stride());
      io(d_pend + (static_cast<size_t>(slot) * static_cast<size_t>(pend_stride()) + static_cast<size_t>(e[2])) * D.HCH, D.HCH * sizeof(float));
    }
    return regions;
  }
  SpecEngine::SlotSnapshot save_slot_local(int slot) {
    const SReq& q = reqs.at(static_cast<size_t>(slot));
    SpecEngine::SlotSnapshot s;
    s.position = q.pos;
    s.mrope_delta = E->slot_rope_delta_of(q.base_req);
    s.history = q.hist;
    s.n_mtp = mtp ? q.n_mtp : 0;
    if (mtp)
      for (const auto& e : q.pend) s.pend.push_back({e.pos, e.token, e.row});
    const auto regions = slot_regions(slot, s.position, s.n_mtp, s.pend);
    s.bytes.resize(detail::slot_region_bytes(regions));
    size_t at = 0;
    for (const auto& region : regions) {
      VX_CK(cudaMemcpy(s.bytes.data() + at, region.data, region.bytes, cudaMemcpyDefault));
      at += region.bytes;
    }
    return s;
  }
  void load_slot_local(int slot, const SpecEngine::SlotSnapshot& s) {
    SReq& q = reqs.at(static_cast<size_t>(slot));
    if (!q.used) fail("spec: load_slot into request {} that is not open", slot);
    auto& r = E->reqs.at(static_cast<size_t>(q.base_req));
    detail::validate_slot_snapshot(s, E->cfg.max_context, D.vocab, mtp, pend_stride() - 1);
    const size_t expected = slot_expected_bytes(s.position, s.n_mtp, s.pend.size());
    if (expected != s.bytes.size()) fail("spec: slot snapshot holds {} B, this engine's slot state is {} B", s.bytes.size(), expected);
    if (E->kv_pool.enabled) E->ensure_kv_pages(q.base_req, std::max(1, s.position), 0);
    const auto regions = slot_regions(slot, s.position, s.n_mtp, s.pend);
    if (detail::slot_region_bytes(regions) != s.bytes.size())
      fail("spec: slot snapshot holds {} B, this engine's slot state is {} B", s.bytes.size(), detail::slot_region_bytes(regions));
    // Allocate both host ledgers before mutation as well. Shape/length failures must not drop an issued pass 0 or
    // partially overwrite a request. CUDA/device failures during the actual copies are not transactional rollback.
    SReq restored;
    restored.used = true;
    restored.base_req = q.base_req;
    restored.generation = ++request_serial;
    restored.hist = s.history;
    restored.n_mtp = s.n_mtp;
    for (const auto& e : s.pend) restored.pend.push_back({e[0], e[1], e[2]});
    auto base_history = s.history;
    int last_eos = -1;
    for (size_t i = 0; i < s.history.size(); ++i)
      if (s.history[i] == E->eos) last_eos = static_cast<int>(i);
    drop_pass0();
    size_t at = 0;
    for (const auto& region : regions) {
      VX_CK(cudaMemcpy(region.data, s.bytes.data() + at, region.bytes, cudaMemcpyDefault));
      at += region.bytes;
    }
    q = std::move(restored);
    r.hist = std::move(base_history);
    r.last_eos = last_eos;
    q.pos = s.position;  // publish both positions after device state and host histories
    r.pos = s.position;
    E->set_slot_rope_delta(q.base_req, s.mrope_delta);
    if (mtp) set_mtp_rope_delta(slot, s.mrope_delta);
    if (dflash2_sess) {
      if (s.position == 0) dflash2::reset_req(dflash2_sess, slot);
      else dflash2::invalidate_req(dflash2_sess, slot);
    }
    side_reset_req(slot);
    lsa_state.invalidate(st);
  }
  SpecEngine::SlotSnapshot save_slot(int slot) {
    if (pipeline && pw_overlap()) pw_require_idle();
    if (!pipeline) return save_slot_local(slot);
    struct DevRestore {
      int dev;
      ~DevRestore() { if (dev >= 0) (void)cudaSetDevice(dev); }
    } dev_restore{prepared_device};
    SpecEngine::SlotSnapshot result;
    std::vector<uint8_t> bytes_all;
    for (auto* stage : controller_stages) {
      VX_CK(cudaSetDevice(stage->prepared_device));
      if (stage->m_tp_active && stage != this) {
        auto& sq = stage->reqs.at(static_cast<size_t>(slot));
        sq.n_mtp = rq(slot).n_mtp;
        sq.pend = rq(slot).pend;
      }
      auto part = stage->save_slot_local(slot);
      if (part.position != rq(slot).pos || part.history != rq(slot).hist)
        fail("spec: pipeline snapshot histories diverged");
      bytes_all.insert(bytes_all.end(), part.bytes.begin(), part.bytes.end());
      if (stage == this) result = std::move(part);
    }
    result.bytes = std::move(bytes_all);
    return result;
  }
  void load_slot(int slot, const SpecEngine::SlotSnapshot& snapshot) {
    if (pipeline && pw_overlap()) pw_require_idle();
    if (!pipeline) { load_slot_local(slot, snapshot); return; }
    struct DevRestore {
      int dev;
      ~DevRestore() { if (dev >= 0) (void)cudaSetDevice(dev); }
    } dev_restore{prepared_device};
    // Validate every stage and the entire payload before mutating KV pools, invalidating pass 0, or writing state.
    std::vector<SpecEngine::SlotSnapshot> pieces;
    size_t offset = 0;
    for (auto* stage : controller_stages) {
      stage->rq(slot);
      SpecEngine::SlotSnapshot local;
      local.position = snapshot.position; local.mrope_delta = snapshot.mrope_delta; local.history = snapshot.history;
      if (stage == this || stage->m_tp_active) { local.n_mtp = snapshot.n_mtp; local.pend = snapshot.pend; }
      detail::validate_slot_snapshot(local, stage->E->cfg.max_context, stage->D.vocab, stage->mtp, stage->pend_stride() - 1);
      const size_t bytes = stage->slot_expected_bytes(local.position, local.n_mtp, local.pend.size());
      if (offset > snapshot.bytes.size() || bytes > snapshot.bytes.size() - offset)
        fail("spec: truncated pipeline snapshot");
      local.bytes.assign(snapshot.bytes.begin() + offset, snapshot.bytes.begin() + offset + bytes);
      offset += bytes; pieces.push_back(std::move(local));
    }
    if (offset != snapshot.bytes.size()) fail("spec: extra bytes in pipeline snapshot");
    try {
      for (size_t i = 0; i < controller_stages.size(); ++i) {
        auto* stage = controller_stages[i]; VX_CK(cudaSetDevice(stage->prepared_device));
        stage->load_slot_local(slot, pieces[i]);
      }
    } catch (...) {
      const auto error = std::current_exception();
      try { pipeline->begin_close(); } catch (...) {}
      std::rethrow_exception(error);
    }
    VX_CK(cudaSetDevice(prepared_device));
    dev_restore.dev = -1;
  }
  void continue_slot(int slot, int32_t first_token) {
    if (first_token < 0 || first_token >= D.vocab) fail("spec: continuation token {} outside the vocabulary", first_token);
    SReq& q = rq(slot);
    if (!q.pend.empty() && q.pend.back().token < 0 && q.pend.back().pos == q.pos - 1) q.pend.back().token = first_token;
  }

  std::vector<uint8_t> dump_slot(const Pools& p, int slot, int n_ctx, int nq, int ng, bool ple, int kv_heads_override = -1) const {
    if (slot < 0 || slot >= max_req_slots) fail("spec: dump_slot slot {} out of range (cap {})", slot, max_req_slots);
    if (n_ctx < 0 || (E && n_ctx > E->cfg.max_context)) fail("spec: dump_slot n_ctx {} out of range", n_ctx);
    if (attached_steps) VX_CK(cudaSetDevice(prepared_device));
    VX_CK(cudaStreamSynchronize(st));  // an issued pass 0 may still be writing (the copies below are on the legacy stream)
    std::vector<uint8_t> out;
    if (ng > 0) {
      append(out, p.gdn_state + static_cast<size_t>(slot) * ng * D.v_heads * D.kd * D.vd, static_cast<size_t>(ng) * D.v_heads * D.kd * D.vd);
      append(out, p.gdn_conv + static_cast<size_t>(slot) * ng * 3 * D.conv_dim, static_cast<size_t>(ng) * 3 * D.conv_dim);
    }
    if (ple) append(out, p.ple_hist + static_cast<size_t>(slot) * 9 * D.HCH, static_cast<size_t>(9) * D.HCH);
    if (!nq) return out;
    append(out, p.raw_keys + static_cast<size_t>(slot) * nq * 4 * D.ix_dim, static_cast<size_t>(nq) * 4 * D.ix_dim);
    std::vector<int32_t> bt(static_cast<size_t>(nq) * D.max_pages);
    VX_CK(cudaMemcpy(bt.data(), p.block_table + static_cast<size_t>(slot) * nq * D.max_pages, bt.size() * 4, cudaMemcpyDeviceToHost));
    const size_t row = static_cast<size_t>(kv_heads_override > 0 ? kv_heads_override : D.kv_heads) * D.hd;
    const int per_page = D.page / D.ix_ratio;
    for (int ql = 0; ql < nq; ++ql)
      for (int t = 0; t < n_ctx; ++t) {
        const int pid = static_cast<int>(exec::kv_slot(static_cast<uint32_t>(bt[static_cast<size_t>(ql * D.max_pages + t / D.page)])));
        const bool rm = p.is_ram_page(pid);
        const int64_t t_np = rm ? p.n_ram_pages : p.vram_pages_stride();
        const int64_t t_pid = rm ? (static_cast<int64_t>(pid) - p.vram_pages_stride()) : static_cast<int64_t>(pid);
        const size_t idx = static_cast<size_t>(((static_cast<int64_t>(ql) * t_np + t_pid) * D.page + t % D.page)) * row;
        const KvSliceBytes sl = kv_slice_bytes(p.kv_mode, idx, row);
        append(out, p.k_tier_as<const uint8_t>(rm) + sl.k_off, static_cast<size_t>(sl.k_bytes));
        append(out, p.v_tier_as<const uint8_t>(rm) + sl.v_off, static_cast<size_t>(sl.v_bytes));
        if (sl.k_scale_bytes > 0) {
          append(out, reinterpret_cast<const uint8_t*>(p.k_scale_tier(rm)) + sl.k_scale_off, static_cast<size_t>(sl.k_scale_bytes));
        }
        if (sl.v_scale_bytes > 0) {
          append(out, reinterpret_cast<const uint8_t*>(p.v_scale_tier(rm)) + sl.v_scale_off, static_cast<size_t>(sl.v_scale_bytes));
        }
        if (const uint32_t* qp = p.k_qjl_tier(rm)) {
          append(out, reinterpret_cast<const uint8_t*>(qp) + kv_qjl_span_bytes(p.kv_mode, idx),
                 static_cast<size_t>(kv_qjl_span_bytes(p.kv_mode, row)));
        }
        if (t % D.ix_ratio == D.ix_ratio - 1)
          append(out, p.pooled + ((static_cast<int64_t>(ql) * p.n_pages_total + pid) * per_page + (t / D.ix_ratio) % per_page) * D.ix_dim,
                 static_cast<size_t>(D.ix_dim));
      }
    return out;
  }
};

#include "spec/side_drafter.cuh"

inline void SpecEngine::Impl::dflash2_alloc_tap() {
  if (!sc.allow_dflash2 || !dflash2::enabled() || dflash2_tap_buf) return;
  if (E && ((E->cfg.sel.mode != kern::Mode::Default && !E->cfg.sel.lossless_preset) ||
            E->cfg.sel.require_batch_invariance || E->cfg.sel.verify)) return;
  if (const auto d2m = platform::env_utf8("VX_DFLASH2_MODEL");
      d2m && !d2m->empty() && dflash2::checkpoint_is_dmtp(*d2m) && sc.drafter.empty()) {
    return;
  }
  const int dev = prepared_device >= 0 ? prepared_device : (E ? E->cfg.device : 0);
  const int mr = std::max(max_rows_all, 64);
  const int hh = D.H > 0 ? D.H : 2560;
  dflash2_tap_buf = dflash2::alloc_tap_buffer(dev, mr, hh);
  dflash2_tap_max_rows = mr;
  dflash2_tap_dev = dev;
}

inline void SpecEngine::Impl::dflash2_init_session(const gguf::ModelFiles& mf, int max_ctx_hint) {
  if (!sc.allow_dflash2 || !dflash2::enabled() || dflash2_sess) return;
  if (E && ((E->cfg.sel.mode != kern::Mode::Default && !E->cfg.sel.lossless_preset) ||
            E->cfg.sel.require_batch_invariance || E->cfg.sel.verify)) return;
  if (const auto d2m = platform::env_utf8("VX_DFLASH2_MODEL");
      d2m && !d2m->empty() && dflash2::checkpoint_is_dmtp(*d2m) && sc.drafter.empty()) {
    return;
  }
  const int dev = prepared_device >= 0 ? prepared_device : (E ? E->cfg.device : 0);
  const int hh = D.H > 0 ? D.H : 2560;
  const int vc = target_valid_vocab > 0 ? target_valid_vocab : (D.vocab > 0 ? D.vocab : 248320);
  const int mctx = max_ctx_hint > 0 ? max_ctx_hint : ((E && E->cfg.max_context > 0) ? E->cfg.max_context : 4096);
  const int n_body_layers = (E && E->n_model_layers > 0) ? E->n_model_layers : 0;
  const int ep_world = (sc.dflash2_ep_world > 1) ? sc.dflash2_ep_world
                                                : ((E && E->cfg.ep_world > 0) ? E->cfg.ep_world : 1);
  dflash2::ModelFootprintHint model_hint = sc.dflash2_model_hint;
  if (model_hint.total_model_vram_bytes == 0 && E) {
    const uint64_t world_div = static_cast<uint64_t>(ep_world);
    const double layer_frac = (E->n_model_layers > 0 && E->le > E->lb)
                                  ? std::clamp(static_cast<double>(E->le - E->lb) / static_cast<double>(E->n_model_layers),
                                               0.05, 1.0)
                                  : 1.0;
    model_hint.dense_bytes =
        static_cast<uint64_t>(static_cast<double>(E->mb.bytes.dense) * layer_frac) / world_div;
    model_hint.routed_expert_bytes =
        static_cast<uint64_t>(static_cast<double>(E->mb.bytes.routed_expert) * layer_frac) / world_div;
    model_hint.total_model_vram_bytes = model_hint.dense_bytes + model_hint.routed_expert_bytes;
  }
  dflash2_sess = dflash2::create_session(mf, dev, hh, vc, std::max(1, max_req_slots), mctx, n_body_layers,
                                         model_hint, ep_world, sc.dflash2_plan, sc.dflash2_tp_devices);
  if (dflash2_sess) {
    dflash2_tap_cfg = dflash2::session_tap_config(dflash2_sess);
    if (!sc.lang_guard_ban_bits.empty() || !sc.lang_guard_en_soft_bits.empty()) {
      dflash2::set_lang_guard_mask(dflash2_sess,
                                   sc.lang_guard_ban_bits.empty() ? nullptr : sc.lang_guard_ban_bits.data(),
                                   sc.lang_guard_ban_bits.size(),
                                   sc.lang_guard_en_soft_bits.empty() ? nullptr : sc.lang_guard_en_soft_bits.data(),
                                   sc.lang_guard_en_soft_bits.size());
    }
    if (E) {
      const uint64_t exp_tot = model_hint.routed_expert_bytes;
      const double cov = (exp_tot > 0 && E->expert_vram_bytes > 0)
                             ? std::min(1.0, static_cast<double>(E->expert_vram_bytes) / static_cast<double>(exp_tot))
                             : ((E->n_ram == 0) ? 1.0 : 0.45);
      dflash2::set_offload_coverage(dflash2_sess, cov);
    }
  }
}

inline void SpecEngine::Impl::dflash2_release() {
  bool tap_safe = true;
  if (dflash2_sess) {
    tap_safe = dflash2::destroy_session(dflash2_sess);
    dflash2_sess = nullptr;
  }
  if (dflash2_tap_buf) {
    if (tap_safe) {
      dflash2::free_tap_buffer(dflash2_tap_dev >= 0 ? dflash2_tap_dev : 0, dflash2_tap_buf);
    } else {
      std::fprintf(stderr, "spec: dflash2 target copy streams did not drain; retaining tap buffer\n");
    }
    dflash2_tap_buf = nullptr;
    dflash2_tap_max_rows = 0;
  }
}

inline SpecEngine::Impl::~Impl() {
  if (sizing_only) return;
  if (side_mtp_worker) {
    bool drained = false;
    try {
      if (cudaSetDevice(prepared_device) == cudaSuccess) {
        if (eng) eng->close();
        else if (st) VX_CK(cudaStreamSynchronize(st));
        if (sh_st) VX_CK(cudaStreamSynchronize(sh_st));
        drained = true;
      }
    } catch (const std::exception& e) {
      std::fprintf(stderr, "spec: side_mtp_worker drain failed (%s); retaining allocations\n", e.what());
    } catch (...) {
      std::fprintf(stderr, "spec: side_mtp_worker drain failed; retaining allocations\n");
    }
    if (drained) {
      try {
        release_buffers();
        close_released = true;
      } catch (...) {}
      eng.reset();
      dflash2_release();
      if (side_pool) side_pool.reset();
    } else {
      lsa_state.abandon();
      (void)side_pool.release();
      (void)eng.release();
    }
    return;
  }
  if (attached_steps) {
    if (E && !close_released) {
      std::fprintf(stderr, "spec: attached buffers destroyed before Engine close; retaining allocations\n");
      lsa_state.abandon();
      (void)side_pool.release();
      return;
    }
    if (!close_released) {
      bool buf_released = false;
      if (cudaSetDevice(prepared_device) == cudaSuccess) {
        try {
          release_buffers();
          buf_released = true;
        } catch (const std::exception& e) {
          std::fprintf(stderr, "spec: attached buffer release failed (%s); retaining allocations\n", e.what());
        } catch (...) {
          std::fprintf(stderr, "spec: attached buffer release failed; retaining allocations\n");
        }
      } else {
        (void)cudaGetLastError();
      }
      if (!buf_released) {
        lsa_state.abandon();
        (void)side_pool.release();
        return;
      }
    }
    dflash2_release();
    if (side_pool) side_pool.reset();
    return;
  }
  try { close_engine(); }
  catch (const std::exception& e) {
    std::fprintf(stderr, "spec: close completion not proven during destruction (%s); retaining engine\n", e.what());
    lsa_state.abandon();
    (void)side_pool.release();
    (void)eng.release();
    return;
  } catch (...) {
    std::fprintf(stderr, "spec: close completion not proven during destruction; retaining engine\n");
    lsa_state.abandon();
    (void)side_pool.release();
    (void)eng.release();
    return;
  }
  eng.reset();
  dflash2_release();
  if (side_pool) side_pool.reset();
}

inline void SpecEngine::Impl::side_init_pool(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                                             const gpu::Config& cfg, const SpecConfig& base_sc) {
  const auto devs = parse_side_draft_devs_env();
  if (devs.empty() || !mtp) return;
  side_pool = std::make_unique<SideDrafterPool>(mf, mb, cfg, base_sc, prepared_device, D.HCH, max_req_slots, devs);
}

inline void SpecEngine::Impl::side_reset_req(int req) {
  side_cur_from_side = false;
  side_streak = 0;
  if (side_pool) side_pool->reset_req(req);
}

inline void SpecEngine::Impl::side_stop_pool() {
  if (side_pool) side_pool->stop_and_join();
}

inline std::string SpecEngine::Impl::side_stats_report() const {
  return side_pool ? side_pool->stats_report() : std::string{};
}

inline void SpecEngine::Impl::side_reset_stats() {
  if (side_pool) side_pool->reset_stats();
}

inline void SpecEngine::Impl::side_record_commit(int req, const float* d_hyper_c8, const std::vector<int>& rows,
                                                 const std::vector<int>& positions, const std::vector<int32_t>& tokens,
                                                 bool is_prefill_chunk) {
  if (side_pool) side_pool->record_commit_from_gpu(req, d_hyper_c8, rows, positions, tokens, is_prefill_chunk);
}

inline void SpecEngine::Impl::side_wait_d2h() {
  if (side_pool) side_pool->wait_d2h();
}

inline exec::DrainState SpecEngine::Impl::side_query_d2h_drain() noexcept {
  return side_pool ? side_pool->query_d2h_drain() : exec::DrainState::Complete;
}

inline void SpecEngine::Impl::side_note_window_result(bool from_side, int acc_toks, int n_rows, int streak,
                                                      bool next_hit) {
  if (side_pool) side_pool->note_window_result(from_side, acc_toks, n_rows, streak, next_hit);
}

inline void SpecEngine::Impl::side_sync_prefill(int req) {
  if (side_pool) side_pool->sync_prefill_workers(req);
}

inline void SpecEngine::Impl::side_start_speculative(int req, const DraftTree& y_tree) {
  if (!side_pool) return;
  const auto& q = rq(req);
  side_pool->start_speculative(req, y_tree, side_last_pol, q.hist, E ? E->eos : -1, side_last_sfx_on,
                               side_last_sfx_cap_base, side_last_sfx_cap_burst, Rm, buckets);
}

inline bool SpecEngine::Impl::side_try_take(int req, const std::vector<int32_t>& accepted_path, int32_t bonus_tok,
                                            DraftTree& out_tree, int cur_streak) {
  return side_pool ? side_pool->try_take(req, accepted_path, bonus_tok, out_tree, cur_streak) : false;
}

// =====================================================================================================================
StageAttachment::StageAttachment() = default;
StageAttachment::~StageAttachment() = default;
namespace internal {
StageLedger measure_stage(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                          const gpu::Config& cfg, const SpecConfig& sc) {
  StageLedger ledger;
  SpecEngine::Impl measured(SpecEngine::Impl::StageOnly{}, mf, mb, cfg, sc, ledger, true);
  return ledger;
}
std::shared_ptr<StageAttachment> prepare_stage(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                                              const gpu::Config& cfg, const SpecConfig& sc) {
  if (cfg.spec_stage) fail("spec: stage already prepared");
  if (std::find(cfg.tracks_off.begin(), cfg.tracks_off.end(), "s2") != cfg.tracks_off.end())
    fail("spec: attached stage requires the s2 track");
  auto a = std::make_shared<StageAttachment>();
  a->state = std::make_shared<SpecEngine::Impl>(SpecEngine::Impl::StageOnly{}, mf, mb, cfg, sc, a->ledger);
  return a;
}
void attach_stage(StageAttachment& a, gpu::Engine::Impl& e) {
  if (!a.state || e.cfg.spec_stage.get() != &a) fail("spec: engine does not own this attachment");
  a.state->attach(e); a.engine_id = e.engine_id;
}
void attach_stage(StageAttachment& a, gpu::Engine& e) { attach_stage(a, e.impl()); }
void commit_stage(StageAttachment& a, const std::vector<AcceptedPath>& paths) {
  if (!a.state || !a.engine_id) fail("spec: stage is not attached");
  a.state->commit_attached(paths);
}

struct PipelineCaller {
  static std::unique_ptr<SpecEngine> make(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                                         gpu::Config cfg, SpecConfig sc, const std::map<std::string, std::string>& options) {
    if (!options.count("stages")) return std::make_unique<SpecEngine>(mf, mb, std::move(cfg), std::move(sc));
    if (std::find(cfg.tracks_off.begin(), cfg.tracks_off.end(), "s2") != cfg.tracks_off.end())
      fail("spec: pipeline Tree requires the S2 track");
    auto pc = multi::pipeline_from_options(options, cfg, mf, mb, &sc);
    auto classify_pc = [](const multi::PipelineConfig& p) {
      const auto gs = multi::derive_stage_groups(p.stages);
      bool any_tp = false;
      for (const auto& g : gs) if (g.is_tp_ep()) any_tp = true;
      const bool tp_ep = (gs.size() == 1 && gs[0].is_tp_ep());
      const bool hyb = (gs.size() > 1 && any_tp);
      return std::make_tuple(gs, tp_ep, hyb);
    };
    auto [groups, is_tp_ep, is_hybrid] = classify_pc(pc);
    {
      bool replan = false;
      const bool s3_off = std::find(cfg.tracks_off.begin(), cfg.tracks_off.end(), "s3") != cfg.tracks_off.end();
      if (!is_tp_ep && !s3_off && sc.auto_max_rows && (cfg.max_rows > 64 || sc.max_rows > 64)) {
        cfg.max_rows = std::min(cfg.max_rows, 64);
        sc.max_rows = std::min(sc.max_rows, 64);
        replan = true;
      }
      if (!dflash2::topology_allows_attach(true, pc.stages.size(), is_tp_ep)) {
        if (sc.drafter.empty() && !sc.pp_fallback_drafter.empty()) {
          sc.drafter = sc.pp_fallback_drafter;
          if (sc.draft_vocab.empty() && !sc.pp_fallback_draft_vocab.empty()) {
            sc.draft_vocab = sc.pp_fallback_draft_vocab;
          }
          std::printf("s2: final plan is %s (%zu stages; standalone DFlash2 cannot attach) -> restoring fallback MTP drafter %s\n",
                      is_hybrid ? "hybrid" : "pp", pc.stages.size(), sc.drafter.c_str());
          replan = true;
        }
        if (replan) {
          // Monotonic convergence: once final topology fell back to PP/Hybrid, keep DFlash2 disabled for the replan.
          sc.allow_dflash2 = false;
        }
      }
      if (replan) {
        pc = multi::pipeline_from_options(options, cfg, mf, mb, &sc);
        std::tie(groups, is_tp_ep, is_hybrid) = classify_pc(pc);
      }
    }
    const int n_stages = static_cast<int>(pc.stages.size());
    std::vector<size_t> group_of(static_cast<size_t>(n_stages), 0);
    for (size_t gi = 0; gi < groups.size(); ++gi) {
      for (size_t k = groups[gi].stage_begin; k < groups[gi].stage_end; ++k) group_of[k] = gi;
    }
    if (is_tp_ep) {
      sc.l1_pw = 0;
      sc.l1_pw_auto = false;
    } else if (sc.l1_pw < 0) {
      const char* e = std::getenv("VX_L1_PW");
      std::string es = (e && *e) ? std::string(e) : std::string();
      for (char& ch : es)
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
      if (!es.empty() && es != "auto") {
        sc.l1_pw = std::atoi(e);
        sc.l1_pw_auto = false;
      } else {
        sc.l1_pw = groups.size() >= 2 ? 1 : 0;
        sc.l1_pw_auto = (groups.size() >= 2);
      }
    }
    for (int k = 0; k < n_stages; ++k) {
      auto& stage = pc.stages[static_cast<size_t>(k)];
      const size_t gi = group_of[static_cast<size_t>(k)];
      const auto& grp = groups[gi];
      const bool is_tp_rank = grp.is_tp_ep();
      const bool in_terminal_group = (gi + 1 == groups.size());
      auto local = cfg; local.device = stage.device;
      if (stage.card_vram) local.card.vram = stage.card_vram;
      local.sim_vram_applied = stage.sim_vram_applied;
      local.layer_begin = stage.layer_begin; local.layer_end = stage.layer_end;
      local.ep_rank = is_tp_rank ? static_cast<int>(static_cast<size_t>(k) - grp.stage_begin) : 0;
      local.ep_world = is_tp_rank ? static_cast<int>(grp.world()) : 1;
      SpecConfig stage_sc = sc;
      const bool is_pure_pp_multi = (n_stages >= 2 && !is_tp_ep && !is_hybrid);
      stage_sc.pp_lanes_budget = is_pure_pp_multi && SpecEngine::Impl::pp_lanes_env_on() &&
                                 local.max_requests >= 2 && local.sel.mode == Mode::Default &&
                                 !local.sel.require_batch_invariance;
      if (is_tp_rank) {
        if (std::find(local.tracks_off.begin(), local.tracks_off.end(), "s3") == local.tracks_off.end())
          local.tracks_off.push_back("s3");
      } else if (is_hybrid) {
        if (local.prefill_workspace_bytes < 0) local.prefill_workspace_bytes = 0;
      }
      if (in_terminal_group && is_tp_rank) {
        const bool tp_mtp_on = SpecEngine::Impl::vx_tp_mtp_on() && !sc.drafter.empty() && sc.draft_pph.empty();
        if (k + 1 < n_stages && !tp_mtp_on) { stage_sc.drafter.clear(); stage_sc.draft_vocab.clear(); }
      } else if (!in_terminal_group) {
        stage_sc.drafter.clear();
        stage_sc.draft_vocab.clear();
      }
      const auto estimated = measure_stage(mf, mb, local, stage_sc);
      stage.spec_stage = prepare_stage(mf, mb, local, stage_sc);
      if (estimated.total_device_bytes != stage.spec_stage->ledger.total_device_bytes)
        fail("spec: measured stage ledger differs from actual allocation");
      std::printf("s2 stage device=%d layers=[%d,%d) bytes=%llu measured=%llu mtp=%d\n",
        stage.device, stage.layer_begin, stage.layer_end,
        static_cast<unsigned long long>(stage.spec_stage->ledger.total_device_bytes),
        static_cast<unsigned long long>(estimated.total_device_bytes), stage.spec_stage->ledger.has_drafter ? 1 : 0);
    }
    // Reuse the existing multi-card load spacing for the MTP preload -> stage0 transition.
    if (pc.stages.size() > 1 && pc.stages.back().spec_stage->ledger.has_drafter && pc.load_gap_s > 0) {
      std::printf("s2: %.0f s pause after terminal MTP preload before stage 0 load\n", pc.load_gap_s);
      std::fflush(stdout);
      std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<int64_t>(pc.load_gap_s * 1000)));
    }
    auto result = std::unique_ptr<SpecEngine>(new SpecEngine());
    result->impl_ = pc.stages.back().spec_stage->state;
    if (result->impl_->local_begin == 0 && sc.allow_dflash2 &&
        (cfg.sel.mode == kern::Mode::Default || cfg.sel.lossless_preset) &&
        !cfg.sel.require_batch_invariance && !cfg.sel.verify) {
      // Populate terminal TP+EP world, device set, and per-rank model footprint BEFORE MultiEngine attaches `E`
      // so 2x/4x TP+EP ranks (e.g. 2x CMP 170HX) never fall back to unsharded ep_world=1 sizing.
      const auto& term_grp = groups.back();
      const int term_ep_world = term_grp.is_tp_ep() ? static_cast<int>(term_grp.world()) : 1;
      auto& term_sc = result->impl_->sc;
      term_sc.dflash2_ep_world = std::max(1, term_ep_world);
      term_sc.dflash2_tp_devices.clear();
      if (term_grp.is_tp_ep()) {
        for (size_t si = term_grp.stage_begin; si < term_grp.stage_end && si < pc.stages.size(); ++si) {
          term_sc.dflash2_tp_devices.push_back(pc.stages[si].device);
        }
      } else {
        term_sc.dflash2_tp_devices.push_back(pc.stages.back().device);
      }
      if (term_sc.dflash2_model_hint.total_model_vram_bytes == 0) {
        const uint64_t wdiv = static_cast<uint64_t>(term_sc.dflash2_ep_world);
        const auto& last_stg = pc.stages.back();
        const int n_total_l = std::max(1, mb.hp.n_layer);
        const int lb_i = std::max(0, last_stg.layer_begin);
        const int le_i = (last_stg.layer_end > lb_i && last_stg.layer_end <= n_total_l) ? last_stg.layer_end : n_total_l;
        const double lfrac = std::clamp(static_cast<double>(le_i - lb_i) / static_cast<double>(n_total_l), 0.05, 1.0);
        term_sc.dflash2_model_hint.dense_bytes =
            static_cast<uint64_t>(static_cast<double>(mb.bytes.dense) * lfrac) / wdiv;
        term_sc.dflash2_model_hint.routed_expert_bytes =
            static_cast<uint64_t>(static_cast<double>(mb.bytes.routed_expert) * lfrac) / wdiv;
        term_sc.dflash2_model_hint.total_model_vram_bytes =
            term_sc.dflash2_model_hint.dense_bytes + term_sc.dflash2_model_hint.routed_expert_bytes;
      }
      result->impl_->dflash2_alloc_tap();
      result->impl_->dflash2_init_session(mf, cfg.max_context);
    }
    result->pipeline_ = std::make_unique<multi::MultiEngine>(mf, mb, pc);
    auto& state = *result->impl_;
    state.pipeline = result->pipeline_.get();
    if (state.pipeline->has_terminal_tp_ep()) {
      multi::bind_tp_ep_logits(*state.pipeline, state.logits);
      if (state.m_tp_active && state.m_vocab_logits) multi::bind_tp_ep_mtp_logits(*state.pipeline, state.m_vocab_logits);
    }
    for (const auto& stage : pc.stages) state.controller_stages.push_back(stage.spec_stage->state.get());
    if (is_tp_ep && state.mtp) state.side_init_pool(mf, mb, cfg, sc);
    state.require_open();
    return result;
  }
  static multi::MultiEngine* get(SpecEngine& engine) { return engine.pipeline_.get(); }
  static SpecEngine::Impl& state(SpecEngine& engine) { return *engine.impl_; }
};
std::unique_ptr<SpecEngine> make_pipeline_spec(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                                              gpu::Config cfg, SpecConfig sc, const std::map<std::string, std::string>& options) {
  return PipelineCaller::make(mf, mb, std::move(cfg), std::move(sc), options);
}
multi::MultiEngine* pipeline_of(SpecEngine& engine) { return PipelineCaller::get(engine); }
HchCheckResult check_hch_consumer(SpecEngine& engine, const std::vector<int32_t>& tokens) {
  auto& I = PipelineCaller::state(engine);
  I.require_open();
  if (!I.mtp || !I.s4_prefill_enabled() || !I.E->first_stage || !I.E->last_stage || tokens.empty())
    fail("spec: HCH consumer check needs one whole-engine S4 stage, drafter and a nonempty prompt");
  const int live = engine.open_request(), target_only = engine.open_request(), replay = engine.open_request();
  if (live < 0 || target_only < 0 || replay < 0) fail("spec: HCH consumer check needs three free request slots");
  const auto z = engine.prefill(live, tokens, PrefillRoute::S4);  // production bounded consumer
  const auto state = engine.dump_state(live);
  const auto mtp = engine.dump_mtp_state(live);

  gpu::PfRequest baseline;
  baseline.req = I.rq(target_only).base_req; baseline.tokens = tokens;
  if (I.E->kv_pool.enabled) I.E->ensure_kv_pages(baseline.req, static_cast<int>(tokens.size()), 0);
  std::vector<gpu::PfRequest> plain{std::move(baseline)};
  bool drained = false;
  run_hch_prefill(*I.E, plain, drained);  // same producer, no HCH callback/MTP
  if (!drained) fail("spec: HCH target-only producer did not finish");
  const auto base_state = I.dump_slot(I.E->P, plain[0].req, static_cast<int>(tokens.size()), I.n_qsa, I.n_gdn, I.E->ple_layer >= 0);
  HchCheckResult result;
  result.tokens = static_cast<int>(tokens.size());
  result.target_logits = !plain[0].logits.empty() && plain[0].logits.back().size() == z.size() &&
    std::memcmp(plain[0].logits.back().data(), z.data(), z.size() * sizeof(float)) == 0;
  result.target_state = state == base_state;

  // Record raw HCH from that same S4 producer; the reference does not use the
  // production pending/chunk callback. Replay these exact floats one row at a
  // time through the unchanged MTP true-step kernels after S4 has finished.
  std::vector<float> hidden(tokens.size() * static_cast<size_t>(I.D.HCH));
  gpu::PfRequest recorded;
  auto& q = I.rq(replay);
  recorded.req = q.base_req; recorded.tokens = tokens;
  recorded.hch.spec_req = replay; recorded.hch.request_generation = q.generation;
  recorded.hch.window_epoch = ++I.hch_serial; recorded.hch.max_rows = 1;
  recorded.hch.stream = reinterpret_cast<void*>(I.st);
  int received = 0;
  recorded.hch.consume = [&](const gpu::PfHchView& view) {
    if (view.base_req != q.base_req || view.spec_req != replay || view.token_offset != received ||
        view.count != 1 || view.first_pos != received || view.hch != I.D.HCH)
      fail("spec: noncontiguous recorded HCH reference");
    VX_CK(cudaStreamWaitEvent(I.st, reinterpret_cast<cudaEvent_t>(view.ready_event), 0));
    VX_CK(cudaMemcpyAsync(hidden.data() + static_cast<size_t>(received) * I.D.HCH, view.device_hch,
                         sizeof(float) * I.D.HCH, cudaMemcpyDeviceToHost, I.st));
    VX_CK(cudaStreamSynchronize(I.st));
    ++received;
    return 1;
  };
  if (I.E->kv_pool.enabled) I.E->ensure_kv_pages(q.base_req, static_cast<int>(tokens.size()), 0);
  std::vector<gpu::PfRequest> reference{std::move(recorded)};
  run_hch_prefill(*I.E, reference, drained);
  if (!drained || received != result.tokens) fail("spec: recorded HCH reference did not finish");
  q.hist = tokens; q.pos = result.tokens;
  for (int pos = 0; pos < result.tokens; ++pos) {
    VX_CK(cudaMemcpyAsync(I.d_pend + static_cast<size_t>(replay) * static_cast<size_t>(I.pend_stride()) * I.D.HCH,
      hidden.data() + static_cast<size_t>(pos) * I.D.HCH, sizeof(float) * I.D.HCH, cudaMemcpyHostToDevice, I.st));
    q.pend.push_back({pos, pos + 1 < result.tokens ? tokens[static_cast<size_t>(pos + 1)] : -1, 0});
    if (pos + 1 < result.tokens) I.run_true_steps({replay}, false, {});
  }
  VX_CK(cudaStreamSynchronize(I.st));
  result.mtp_state = mtp == engine.dump_mtp_state(replay);
  const auto& actual = I.rq(live);
  result.true_steps = actual.n_mtp; result.pending_rows = static_cast<int>(actual.pend.size());
  result.pending = actual.pos == q.pos && actual.hist == q.hist && actual.n_mtp == q.n_mtp && actual.pend.size() == q.pend.size();
  for (size_t i = 0; result.pending && i < q.pend.size(); ++i) {
    const auto& a = actual.pend[i]; const auto& b = q.pend[i];
    result.pending = a.pos == b.pos && a.token == b.token;
    std::vector<float> ah(static_cast<size_t>(I.D.HCH)), bh(ah.size());
    VX_CK(cudaMemcpy(ah.data(), I.d_pend + (static_cast<size_t>(live) * static_cast<size_t>(I.pend_stride()) + a.row) * I.D.HCH,
                    ah.size() * sizeof(float), cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(bh.data(), I.d_pend + (static_cast<size_t>(replay) * static_cast<size_t>(I.pend_stride()) + b.row) * I.D.HCH,
                    bh.size() * sizeof(float), cudaMemcpyDeviceToHost));
    result.pending = result.pending && ah == bh;
  }
  engine.close_request(replay); engine.close_request(target_only); engine.close_request(live);
  return result;
}

}  // namespace internal

namespace step_track {
SpecEngine::Impl* state(gpu::Engine::Impl& e) {
  return e.cfg.spec_stage ? e.cfg.spec_stage->state.get() : nullptr;
}
void on_load(gpu::Engine::Impl& e) { if (e.cfg.spec_stage) internal::attach_stage(*e.cfg.spec_stage, e); }
void buckets(const gpu::Config& cfg, gpu::WindowKind kind, std::vector<int>& out) {
  if (kind != gpu::WindowKind::Tree || !cfg.spec_stage || !cfg.spec_stage->state) return;
  const auto& b = cfg.spec_stage->state->buckets; out.insert(out.end(), b.begin(), b.end());
}
bool step(gpu::Step which, gpu::StepCtx& c) {
  auto* p = state(c.e);
  if (!p || c.kind != gpu::WindowKind::Tree) return false;
  return p->attached_step(which, c);
}
void begin_window(gpu::Engine::Impl& e, const gpu::WindowIn& w) {
  if (auto* p = state(e); p && w.kind == gpu::WindowKind::Tree) p->begin_attached(w);
}
void end_window(gpu::Engine::Impl& e, const gpu::WindowIn& w, gpu::StepOut&) {
  if (auto* p = state(e); p && w.kind == gpu::WindowKind::Tree) {
    p->attached_window_done = true;
    p->check_ple_timeout("step_track::end_window");
  }
}
void begin_close(gpu::Engine::Impl& e) { if (auto* p = state(e); p && p->E) p->begin_close(); }
exec::DrainState drain(gpu::Engine::Impl& e) {
  auto* p = state(e); return p && p->E && !p->close_released ? p->drain_close() : exec::DrainState::Complete;
}
void unload(gpu::Engine::Impl& e) {
  if (auto* p = state(e); p && p->E) { p->release_close(); p->E = nullptr; p->st = nullptr; }
}
void abort_window(gpu::Engine::Impl& e, bool /*victims_untouched*/) {
  if (auto* p = state(e)) {
    p->attached_window_live = false;
    p->attached_window_done = false;
    p->ple_pend_ids.clear();
    p->ple_pend_dst.clear();
    if (p->ple_ready_host && p->ple_pend_epoch != 0) {
      std::atomic_ref<uint32_t>(*p->ple_ready_host).store(p->ple_pend_epoch, std::memory_order_release);
    }
    if (p->ple_timeout_host) {
      std::atomic_ref<uint32_t>(*p->ple_timeout_host).store(0u, std::memory_order_release);
    }
  }
}
const gpu::Track kS2Track{"s2", nullptr, nullptr, &on_load, &step, &begin_window, &end_window, &buckets,
                         nullptr, nullptr, &unload, &begin_close, &drain, exec::kReleaseSpec,
                         nullptr, nullptr, nullptr, nullptr, &abort_window};
VX_TRACK(kS2Track);
}  // namespace step_track

SpecEngine::SpecEngine(const gguf::ModelFiles& mf, const model::ModelBinding& mb, gpu::Config cfg, SpecConfig sc)
    : impl_(std::make_unique<Impl>(mf, mb, std::move(cfg), std::move(sc))) {}
SpecEngine::~SpecEngine() {
  if (impl_) {
    if (pipeline_) {
      try {
        if (impl_->pp_has_inflight()) impl_->pp_abort_lanes();
      } catch (...) {}
      try {
        if (impl_->pw_has_inflight()) impl_->pw_abort_inflight();
      } catch (...) {}
    }
    try { impl_->side_stop_pool(); } catch (...) {}
  }
  pipeline_.reset();
  if (impl_) impl_->pipeline = nullptr;
  impl_.reset();
}
void SpecEngine::close() {
  if (impl_->prefill_active) fail("spec: synchronous prefill must finish or drain before close");
  std::exception_ptr abort_err;
  if (pipeline_) {
    if (impl_->pp_has_inflight()) impl_->pp_abort_lanes();
    if (impl_->pw_has_inflight()) {
      try {
        impl_->pw_abort_inflight();
      } catch (...) {
        abort_err = std::current_exception();
      }
    }
  }
  impl_->sync_inflight_tp_commit_nothrow();
  impl_->side_stop_pool();
  if (pipeline_) pipeline_->close(); else impl_->close_engine();
  impl_->dflash2_release();
  if (abort_err) std::rethrow_exception(abort_err);
}
gpu::Engine& SpecEngine::base() { impl_->require_open();
  if (pipeline_) {
    if (pipeline_->n_stages() != 1) fail("spec: a multi-stage pipeline has no single base Engine");
    return pipeline_->stage(0);
  }
  return *impl_->eng;
}
bool SpecEngine::has_dflash2() const {
  impl_->require_open();
  return impl_->sc.allow_dflash2 && impl_->dflash2_sess && dflash2::live_enabled() &&
         impl_->E && (impl_->E->cfg.sel.mode == kern::Mode::Default || impl_->E->cfg.sel.lossless_preset) &&
         !impl_->E->cfg.sel.require_batch_invariance && !impl_->E->cfg.sel.verify;
}
bool SpecEngine::has_dflash2_session() const {
  impl_->require_open();
  return impl_->dflash2_sess != nullptr;
}
int SpecEngine::effective_max_rows() const {
  impl_->require_open();
  return impl_->Rw;
}
std::string SpecEngine::effective_drafter_path() const {
  impl_->require_open();
  return impl_->mtp ? impl_->sc.drafter : std::string{};
}
std::string SpecEngine::effective_draft_vocab_path() const {
  impl_->require_open();
  return impl_->mtp ? impl_->sc.draft_vocab : std::string{};
}
bool SpecEngine::has_drafter() const {
  impl_->require_open();
  return impl_->mtp || has_dflash2();
}
bool SpecEngine::has_native_mtp() const { impl_->require_open(); return impl_->mtp; }
int SpecEngine::mtp_shard_count() const {
  impl_->require_open();
  const auto& I = *impl_;
  if (!I.mtp) return 0;
  if (!pipeline_ || !I.m_tp_active) return 1;
  int n = 0;
  for (auto* stage : I.controller_stages)
    if (stage && stage->mtp && stage->m_tp_active) ++n;
  return std::max(1, n);
}
int SpecEngine::mtp_shard_kv_heads() const {
  impl_->require_open();
  const auto& I = *impl_;
  if (!I.mtp) return 0;
  return (I.m_tp_active ? I.D : I.D_full).kv_heads;
}
bool SpecEngine::mtp_has_k_qjl() const {
  if (!impl_) return false;
  impl_->require_open();
  const auto& I = *impl_;
  if (!I.mtp) return false;
  if (I.mp.k_qjl != nullptr) return true;
  if (pipeline_) {
    for (const Impl* stg : I.controller_stages) {
      if (stg && stg->mp.k_qjl != nullptr) return true;
    }
  }
  return false;
}
int SpecEngine::mtp_committed_tokens(int req) const {
  impl_->require_open();
  const auto& I = *impl_;
  if (!I.mtp) return 0;
  return I.reqs.at(static_cast<size_t>(req)).n_mtp;
}
std::string SpecEngine::report() const { impl_->require_open();
  const auto& I = *impl_;
  std::string s = pipeline_ ? pipeline_->load_report() : I.eng->load_report();
  s += std::format("  S2: windows up to {} rows (buckets", I.Rm);
  for (int b : I.buckets) s += std::format(" {}", b);
  s += std::format("), {} requests, {} frontier slots, staging {} slots ({:.2f} GB); S2 buffers {:.3f} GB\n", I.sc.max_req, I.sc.max_save,
                   I.sc.staging_slots, I.slot_bytes * I.sc.staging_slots / 1e9, (I.bytes - I.mtp_bytes) / 1e9);
  if (I.mtp)
    s += std::format("  MTP drafter {} ({:.3f} GB: experts {} x {:.2f} MB {}, head {}), hidden norm {}, MTP buckets up to {}{}\n", I.sc.drafter,
                     I.mtp_bytes / 1e9, I.D.n_expert, I.m_blob / 1e6, ggml_type_name(I.m_t_gu),
                     I.m_pph ? std::format("PPH r{} preview + main Q6_K re-score of {}, tail kappa {:.4g}", I.pph_r, sd::kPphM, I.pph_kappa)
                             : I.m_head_own ? std::string(ggml_type_name(I.m_head.type)) : std::string("main"),
                     I.sc.mtp_joint_norm ? "joint" : "per stream",
                     I.Rmtp,
                     I.m_K ? std::format("; mtp-resident {} of {} experts in VRAM (LRU, pulls from {:.3f} GB mapped host; {})", I.m_K,
                                         I.D.n_expert, static_cast<double>(I.m_blob) * I.D.n_expert / 1e9, I.mtp_res_note)
                           : (I.mtp_res_note.empty() ? std::string() : "; " + I.mtp_res_note));
  else s += "  MTP drafter: none\n";
  if (I.mtp) {
    const auto* fingerprint = (I.dmf && !I.dmf_embedded) ? I.dmf->kv("vx.drafter.fingerprint") : nullptr;
    const std::string fp_str = fingerprint ? fingerprint->as_string()
                                           : (!I.sc.drafter_fingerprint.empty() ? I.sc.drafter_fingerprint : std::string("none"));
    s += std::format("  MTP head rows {}/{}{}; VXD fingerprint {}; selection SHA256 {}\n", I.m_vocab_rows(), I.D.vocab,
                     I.m_tp_active ? std::format(" [TP-{} sharded: head {}x{}, exp {}, sh {}, hc_q8 {}]", I.m_tp_world, I.m_head.nrows, I.m_tp_world, I.m_exp_ep ? std::format("EP{}/{}", I.m_n_local_exp, I.D.n_expert) : std::format("TP-ff{}", I.m_exp_ff), I.m_sh_sharded ? 1 : 0, I.m_hc_q8_active ? 1 : 0) : std::string(),
                     fp_str,
                     I.m_vocab_sha256.empty() ? std::string("full") : I.m_vocab_sha256);
    s += std::format("  MTP head device allocation: head {} B + global-ID map {} B + compact logits {} B = {} B (allocator padding included)\n",
                     I.m_head_alloc_bytes, I.m_vocab_map_alloc_bytes, I.m_vocab_logits_alloc_bytes,
                     I.m_head_alloc_bytes + I.m_vocab_map_alloc_bytes + I.m_vocab_logits_alloc_bytes);
  }
  return s;
}
int SpecEngine::open_request() {
  impl_->require_open();
  impl_->sync_inflight_tp_commit();
  VX_CK(cudaSetDevice(impl_->prepared_device >= 0 ? impl_->prepared_device : impl_->E->cfg.device));
  const int s = impl_->open_request();
  if (s >= 0 && impl_->has_lang_guard_host()) set_slot_lang_guard_code(s, 0);
  return s;
}
void SpecEngine::set_slot_lang_guard(int req, bool on) {
  set_slot_lang_guard_code(req, on ? 1 : 0);
}
void SpecEngine::set_slot_lang_guard_code(int req, int32_t code) {
  if (!impl_ || !impl_->has_lang_guard_host()) return;
  impl_->require_open();
  auto& I = *impl_;
  const int orig_dev = I.prepared_device >= 0 ? I.prepared_device : I.E->cfg.device;
  struct DevRestore {
    int dev;
    ~DevRestore() { if (dev >= 0) (void)cudaSetDevice(dev); }
  } dev_restore{orig_dev};
  const std::vector<Impl*> stgs = pipeline_ ? I.controller_stages : std::vector<Impl*>{&I};
  for (Impl* stg : stgs) {
    if (stg) {
      stg->set_slot_lang_guard_code_local(req, code);
      if (stg->E && stg->E->has_lang_guard_dev()) stg->E->set_slot_lang_guard_code(req, code);
    }
  }
  if (I.dflash2_sess) dflash2::set_slot_lang_guard_code(I.dflash2_sess, req, code);
  if (I.side_pool) I.side_pool->set_slot_lang_guard_code(req, code);
}
bool SpecEngine::has_inflight_overlap() const { return impl_ && (impl_->pw_has_inflight() || impl_->pp_has_inflight()); }
void SpecEngine::suppress_next_overlap() {
  if (!impl_) return;
  impl_->require_open();
  impl_->pw_suppress_next = true;
}
void SpecEngine::abort_inflight_overlap() {
  if (!impl_) return;
  impl_->require_open();
  VX_CK(cudaSetDevice(impl_->prepared_device >= 0 ? impl_->prepared_device : impl_->E->cfg.device));
  if (pipeline_ && impl_->pp_has_inflight()) {
    impl_->pp_abort_lanes();
  }
  if (pipeline_ && impl_->pw_has_inflight()) {
    impl_->pw_abort_inflight();
  }
}
void SpecEngine::close_request(int req) { impl_->require_open(); VX_CK(cudaSetDevice(impl_->prepared_device >= 0 ? impl_->prepared_device : impl_->E->cfg.device));
  if (impl_->suffix_draft_active() && req >= 0 && static_cast<size_t>(req) < impl_->reqs.size() &&
      impl_->reqs[static_cast<size_t>(req)].used) {
    const auto& rq_c = impl_->reqs[static_cast<size_t>(req)];
    if (rq_c.allow_cross_req_suffix) {
      impl_->shared_suffix_pool_.sync_slot_history(req, rq_c.generation, rq_c.hist, /*shareable=*/true);
    }
  }
  const int base_req = (req >= 0 && static_cast<size_t>(req) < impl_->reqs.size() && impl_->reqs[static_cast<size_t>(req)].used)
                           ? impl_->reqs[static_cast<size_t>(req)].base_req
                           : -1;
  if (pipeline_ && impl_->pp_has_inflight()) {
    bool owns_pp = false;
    for (int l = 0; l < 2 && !owns_pp; ++l) {
      const auto& L = impl_->pp_lane[l];
      if (!L.active) continue;
      for (int r : L.reqs) {
        if (r == req) {
          owns_pp = true;
          break;
        }
      }
    }
    if (owns_pp) impl_->pp_abort_lanes();
  }
  if (pipeline_ && impl_->pw_has_inflight()) {
    bool owns_pw = (impl_->pw_x >= 0 && impl_->pw_win[impl_->pw_x].req == req) ||
                   (impl_->pw_y >= 0 && impl_->pw_win[impl_->pw_y].req == req);
    for (int wi : impl_->pw_q)
      if (wi >= 0 && impl_->pw_win[wi].req == req) owns_pw = true;
    for (const auto& p : impl_->pw_pend)
      if (p.live && base_req >= 0 && p.acc.base_req == base_req) owns_pw = true;
    if (owns_pw) {
      try {
        impl_->pw_abort_inflight();
      } catch (const std::exception& e) {
        std::fprintf(stderr, "spec: close_request(%d) suppressed pw_abort_inflight error: %s\n", req, e.what());
      }
    }
  }
  try {
    impl_->drop_pass0();
  } catch (const std::exception& e) {
    impl_->p0.live = false;
    std::fprintf(stderr, "spec: close_request(%d) suppressed drop_pass0 error: %s\n", req, e.what());
  }
  bool owns_attached = false;
  for (int r : impl_->last_reqs) {
    if (r == req) {
      owns_attached = true;
      break;
    }
  }
  if (!owns_attached && base_req >= 0) {
    for (const auto& tr : impl_->attached_tree.requests) {
      if (tr.base_req == base_req) {
        owns_attached = true;
        break;
      }
    }
  }
  if (owns_attached && !impl_->pp_has_inflight() && !impl_->pw_has_inflight()) {
    impl_->attached_window_live = false;
    impl_->attached_window_done = false;
    for (auto* stage : impl_->controller_stages) {
      if (stage) {
        stage->attached_window_live = false;
        stage->attached_window_done = false;
      }
    }
    if (impl_->s3) {
      try {
        impl_->finish_after();  // a verify without its commit still ends its stage window
      } catch (const std::exception& e) {
        impl_->pend_after.live = false;
        impl_->s3_async_after_live = false;
        std::fprintf(stderr, "spec: close_request(%d) suppressed finish_after error: %s\n", req, e.what());
      }
    } else {
      impl_->pend_after.live = false;
    }
  }
  std::exception_ptr tier_err;
  if (!pipeline_ && impl_->s3_tier && req >= 0 && req < static_cast<int>(impl_->reqs.size()) &&
      impl_->reqs[static_cast<size_t>(req)].used) {
    try {
      if (impl_->pre_epoch) fail("spec: an S5 tier request cannot close with pre_launch pending");
      offload::end_tier_conversation_for_engine(impl_->E->engine_id, req);
    } catch (...) {
      tier_err = std::current_exception();
    }
  }
  if (impl_->dflash2_sess) dflash2::reset_req(impl_->dflash2_sess, req);
  std::exception_ptr side_err;
  try {
    impl_->side_reset_req(req);
  } catch (...) {
    side_err = std::current_exception();
  }
  if (req >= 0 && req < static_cast<int>(impl_->reqs.size())) impl_->reqs[static_cast<size_t>(req)] = {};
  if (pipeline_) {
    impl_->sync_inflight_tp_commit_nothrow();
    pipeline_->close_request(req);
    for (auto* stage : impl_->controller_stages) {
      if (!stage) continue;
      if (req >= 0 && req < static_cast<int>(stage->reqs.size())) stage->reqs[static_cast<size_t>(req)] = {};
      if (stage->prepared_device >= 0) (void)cudaSetDevice(stage->prepared_device);
      stage->lsa_state.invalidate(stage->st);
    }
    (void)cudaSetDevice(impl_->prepared_device);
  } else {
    impl_->eng->close_request(req);
    impl_->lsa_state.invalidate(impl_->st);
  }
  if (tier_err) std::rethrow_exception(tier_err);
  if (side_err) std::rethrow_exception(side_err);
}
int SpecEngine::position(int req) const { impl_->require_open(); return impl_->reqs.at(static_cast<size_t>(req)).pos; }
const std::vector<int32_t>& SpecEngine::history(int req) const { impl_->require_open(); return impl_->reqs.at(static_cast<size_t>(req)).hist; }
std::vector<float> SpecEngine::prefill(int req, const std::vector<int32_t>& tokens, PrefillRoute route,
                                       const std::vector<vision::VisionSpan>& vision_spans,
                                       size_t total_prompt_tokens, size_t prompt_token_offset) {
  impl_->require_open();
  impl_->sync_inflight_tp_commit();
  VX_CK(cudaSetDevice(impl_->prepared_device >= 0 ? impl_->prepared_device : impl_->E->cfg.device));
  return impl_->prefill(req, tokens, nullptr, route, vision_spans, total_prompt_tokens, prompt_token_offset);
}
std::vector<std::vector<float>> SpecEngine::prefill_logits(int req, const std::vector<int32_t>& tokens, PrefillRoute route) { impl_->require_open();
  impl_->sync_inflight_tp_commit();
  VX_CK(cudaSetDevice(impl_->prepared_device >= 0 ? impl_->prepared_device : impl_->E->cfg.device));
  std::vector<std::vector<float>> all;
  impl_->prefill(req, tokens, &all, route);
  return all;
}
std::vector<DraftTree> SpecEngine::draft(const std::vector<int>& reqs, const std::vector<int32_t>& roots, const std::vector<TreePolicy>& pols,
                                         const std::vector<const SamplerConfig*>& cfgs, const std::vector<const SamplerState*>& states,
                                         std::vector<Decider*>& decs) { impl_->require_open();
  VX_CK(cudaSetDevice(impl_->prepared_device >= 0 ? impl_->prepared_device : impl_->E->cfg.device));
  return impl_->draft(reqs, roots, pols, cfgs, states, decs);
}
VerifyOut SpecEngine::verify(const std::vector<VerifyItem>& items) { impl_->require_open(); VX_CK(cudaSetDevice(impl_->prepared_device >= 0 ? impl_->prepared_device : impl_->E->cfg.device)); return impl_->verify(items); }
std::vector<std::vector<float>> SpecEngine::drafter_logits(int req, const DraftTree& t, const std::vector<int32_t>& nodes) { impl_->require_open();
  VX_CK(cudaSetDevice(impl_->prepared_device >= 0 ? impl_->prepared_device : impl_->E->cfg.device));
  return impl_->drafter_logits(req, t, nodes);
}
void SpecEngine::commit(const std::vector<VerifyItem>& items, const std::vector<std::vector<int32_t>>& paths,
                        const std::vector<int32_t>& finals, bool more) { impl_->require_open();
  VX_CK(cudaSetDevice(impl_->prepared_device >= 0 ? impl_->prepared_device : impl_->E->cfg.device));
  impl_->commit(items, paths, finals, more);
}
bool SpecEngine::pp_lanes_available() const {
  return impl_ && impl_->pp_lanes_available();
}
void SpecEngine::pp_verify_launch(int lane, const std::vector<VerifyItem>& items) {
  impl_->require_open();
  impl_->sync_inflight_tp_commit();
  VX_CK(cudaSetDevice(impl_->prepared_device >= 0 ? impl_->prepared_device : impl_->E->cfg.device));
  impl_->pp_verify_launch(lane, items);
}
VerifyOut SpecEngine::pp_verify_finish(int lane, const std::vector<VerifyItem>& items) {
  impl_->require_open();
  VX_CK(cudaSetDevice(impl_->prepared_device >= 0 ? impl_->prepared_device : impl_->E->cfg.device));
  return impl_->pp_verify_finish(lane, items);
}
void SpecEngine::pp_commit_lane(int lane, const std::vector<VerifyItem>& items, const std::vector<std::vector<int32_t>>& paths,
                                const std::vector<int32_t>& finals, bool more) {
  impl_->require_open();
  VX_CK(cudaSetDevice(impl_->prepared_device >= 0 ? impl_->prepared_device : impl_->E->cfg.device));
  impl_->pp_commit_lane(lane, items, paths, finals, more);
}
void SpecEngine::pp_abort_lanes() {
  if (impl_) impl_->pp_abort_lanes();
}
std::vector<float> SpecEngine::step_certain(int req, int32_t token) { impl_->require_open(); impl_->sync_inflight_tp_commit(); VX_CK(cudaSetDevice(impl_->prepared_device >= 0 ? impl_->prepared_device : impl_->E->cfg.device)); return impl_->step_certain(req, token); }
SpecEngine::SlotSnapshot SpecEngine::save_slot(int req) { impl_->require_open(); impl_->sync_inflight_tp_commit(); VX_CK(cudaSetDevice(impl_->prepared_device >= 0 ? impl_->prepared_device : impl_->E->cfg.device)); return impl_->save_slot(req); }
void SpecEngine::load_slot(int req, const SlotSnapshot& s) { impl_->require_open(); impl_->sync_inflight_tp_commit(); VX_CK(cudaSetDevice(impl_->prepared_device >= 0 ? impl_->prepared_device : impl_->E->cfg.device)); impl_->load_slot(req, s); }
void SpecEngine::continue_slot(int req, int32_t first_token) { impl_->require_open(); VX_CK(cudaSetDevice(impl_->prepared_device >= 0 ? impl_->prepared_device : impl_->E->cfg.device)); impl_->continue_slot(req, first_token); }
std::vector<uint8_t> SpecEngine::dump_state(int req) const { impl_->require_open();
  impl_->sync_inflight_tp_commit();
  const auto& I = *impl_;
  struct DumpDevGuard {
    int dev;
    ~DumpDevGuard() noexcept { if (dev >= 0) (void)cudaSetDevice(dev); }
  } dev_guard{I.prepared_device};
  if (!pipeline_) return I.dump_slot(I.E->P, req, I.reqs.at(static_cast<size_t>(req)).pos, I.n_qsa, I.n_gdn, true);
  std::vector<uint8_t> result;
  for (auto* stage : I.controller_stages) {
    const auto part = stage->dump_slot(stage->E->P, req, stage->rq(req).pos, stage->n_qsa, stage->n_gdn, stage->E->ple_layer >= 0);
    result.insert(result.end(), part.begin(), part.end());
  }
  VX_CK(cudaSetDevice(I.prepared_device));
  return result;
}
std::vector<uint8_t> SpecEngine::dump_mtp_state(int req) const { impl_->require_open();
  impl_->sync_inflight_tp_commit();
  const auto& I = *impl_;
  if (!I.mtp) return {};
  if (!pipeline_ || !I.m_tp_active) {
    return I.dump_slot(I.mp, req, I.reqs.at(static_cast<size_t>(req)).n_mtp, 1, 0, false,
                       (I.m_tp_active ? I.D : I.D_full).kv_heads);
  }
  struct DumpDevGuard {
    int dev;
    ~DumpDevGuard() noexcept { if (dev >= 0) (void)cudaSetDevice(dev); }
  } dev_guard{I.prepared_device};
  const int n_mtp = I.reqs.at(static_cast<size_t>(req)).n_mtp;
  std::vector<uint8_t> result;
  for (auto* stage : I.controller_stages) {
    if (!stage || !stage->mtp || !stage->m_tp_active) continue;
    VX_CK(cudaSetDevice(stage->E->cfg.device));
    const auto part = stage->dump_slot(stage->mp, req, n_mtp, 1, 0, false, stage->D.kv_heads);
    result.insert(result.end(), part.begin(), part.end());
  }
  VX_CK(cudaSetDevice(I.prepared_device));
  return result;
}
std::vector<uint8_t> SpecEngine::dump_base_state(int base_req, int n_ctx) const { impl_->require_open();
  impl_->sync_inflight_tp_commit();
  const auto& I = *impl_;
  struct DumpDevGuard {
    int dev;
    ~DumpDevGuard() noexcept { if (dev >= 0) (void)cudaSetDevice(dev); }
  } dev_guard{I.prepared_device};
  if (!pipeline_) return I.dump_slot(I.E->P, base_req, n_ctx, I.n_qsa, I.n_gdn, true);
  std::vector<uint8_t> result;
  for (auto* stage : I.controller_stages) {
    const auto part = stage->dump_slot(stage->E->P, base_req, n_ctx, stage->n_qsa, stage->n_gdn, stage->E->ple_layer >= 0);
    result.insert(result.end(), part.begin(), part.end());
  }
  VX_CK(cudaSetDevice(I.prepared_device));
  return result;
}
std::vector<SpecEngine::StatePart> SpecEngine::state_parts(int slot, int n_ctx) const { impl_->require_open();
  impl_->sync_inflight_tp_commit();
  struct PartsDevGuard {
    int dev;
    ~PartsDevGuard() noexcept { if (dev >= 0) (void)cudaSetDevice(dev); }
  } dev_guard{impl_->prepared_device};
  if (slot < 0 || slot >= impl_->max_req_slots) fail("spec: state_parts slot {} out of range (cap {})", slot, impl_->max_req_slots);
  if (n_ctx < 0 || n_ctx > impl_->E->cfg.max_context) fail("spec: state_parts n_ctx {} out of range (max {})", n_ctx, impl_->E->cfg.max_context);
  const auto collect = [&](const Impl& I) {
  VX_CK(cudaSetDevice(I.E->cfg.device));
  VX_CK(cudaStreamSynchronize(I.st));
  const Pools& p = I.E->P;
  const Dims& D = I.D;
  std::vector<StatePart> out;
  auto take = [&](const std::string& name, const void* dev, size_t bytes, int eb) {
    StatePart sp;
    sp.name = name;
    sp.elem_bytes = eb;
    sp.bytes.resize(bytes);
    VX_CK(cudaMemcpy(sp.bytes.data(), dev, bytes, cudaMemcpyDeviceToHost));
    out.push_back(std::move(sp));
  };
  std::vector<int32_t> bt(static_cast<size_t>(I.n_qsa) * D.max_pages);
  if (I.n_qsa) VX_CK(cudaMemcpy(bt.data(), p.block_table + static_cast<size_t>(slot) * I.n_qsa * D.max_pages, bt.size() * 4, cudaMemcpyDeviceToHost));
  const size_t row = static_cast<size_t>(D.kv_heads) * D.hd;
  const int per_page = D.page / D.ix_ratio;
  int gl = 0, ql = 0;
  for (size_t l = 0; l < I.E->L.size(); ++l) {
    if (I.E->L[l].kind == model::LayerKind::GDN) {
      const size_t ns = static_cast<size_t>(D.v_heads) * D.kd * D.vd;
      take(std::format("L{} gdn{} conv", l + I.E->lb, gl), p.gdn_conv + (static_cast<size_t>(slot) * I.n_gdn + gl) * 3 * D.conv_dim,
           sizeof(float) * 3 * D.conv_dim, 4);
      take(std::format("L{} gdn{} state", l + I.E->lb, gl), p.gdn_state + (static_cast<size_t>(slot) * I.n_gdn + gl) * ns, sizeof(float) * ns, 4);
      ++gl;
    } else {
      StatePart k, v, pl;
      k.name = std::format("L{} qsa{} K", l + I.E->lb, ql);
      v.name = std::format("L{} qsa{} V", l + I.E->lb, ql);
      pl.name = std::format("L{} qsa{} pooled", l + I.E->lb, ql);
      const size_t kb = static_cast<size_t>(kv_k_bytes(p.kv_mode));
      const size_t vb = static_cast<size_t>(kv_v_bytes(p.kv_mode));
      const size_t k_row_b = static_cast<size_t>(kv_k_span_bytes(p.kv_mode, row));
      const size_t v_row_b = static_cast<size_t>(kv_v_span_bytes(p.kv_mode, row));
      k.elem_bytes = (p.kv_mode == KvMode::Q4) ? 1 : static_cast<int>(kb);
      v.elem_bytes = (p.kv_mode == KvMode::Q4 || p.kv_mode == KvMode::K8V4) ? 1 : static_cast<int>(vb);
      for (int t = 0; t < n_ctx; ++t) {
        const int pid = static_cast<int>(exec::kv_slot(static_cast<uint32_t>(bt[static_cast<size_t>(ql * D.max_pages + t / D.page)])));
        const bool rm = p.is_ram_page(pid);
        const int64_t t_np = rm ? p.n_ram_pages : p.vram_pages_stride();
        const int64_t t_pid = rm ? (static_cast<int64_t>(pid) - p.vram_pages_stride()) : static_cast<int64_t>(pid);
        const size_t idx = static_cast<size_t>(((static_cast<int64_t>(ql) * t_np + t_pid) * D.page + t % D.page)) * row;
        const size_t kat = k.bytes.size();
        const size_t vat = v.bytes.size();
        k.bytes.resize(kat + k_row_b);
        v.bytes.resize(vat + v_row_b);
        VX_CK(cudaMemcpy(k.bytes.data() + kat, p.k_tier_as<const uint8_t>(rm) + kv_k_span_bytes(p.kv_mode, idx), k_row_b, cudaMemcpyDefault));
        VX_CK(cudaMemcpy(v.bytes.data() + vat, p.v_tier_as<const uint8_t>(rm) + kv_v_span_bytes(p.kv_mode, idx), v_row_b, cudaMemcpyDefault));
        if (t % D.ix_ratio == D.ix_ratio - 1) {
          const size_t a2 = pl.bytes.size();
          pl.bytes.resize(a2 + sizeof(float) * D.ix_dim);
          VX_CK(cudaMemcpy(pl.bytes.data() + a2,
                           p.pooled + ((static_cast<int64_t>(ql) * p.n_pages_total + pid) * per_page + (t / D.ix_ratio) % per_page) * D.ix_dim,
                           sizeof(float) * D.ix_dim, cudaMemcpyDeviceToHost));
        }
      }
      out.push_back(std::move(k));
      out.push_back(std::move(v));
      out.push_back(std::move(pl));
      for (int part = 0; part < 2; ++part) {
        const size_t sc_row_b = static_cast<size_t>(part == 0 ? kv_k_scale_span_bytes(p.kv_mode, row) : kv_v_scale_span_bytes(p.kv_mode, row));
        if (sc_row_b == 0) continue;
        StatePart sp;
        sp.name = std::format("L{} qsa{} {} scale", l + I.E->lb, ql, part == 0 ? "K" : "V");
        sp.elem_bytes = ((part == 0 && p.kv_mode == KvMode::Q4) || (part == 1 && (p.kv_mode == KvMode::Q4 || p.kv_mode == KvMode::K8V4))) ? 1 : 2;
        for (int t = 0; t < n_ctx; ++t) {
          const int pid = static_cast<int>(exec::kv_slot(static_cast<uint32_t>(bt[static_cast<size_t>(ql * D.max_pages + t / D.page)])));
          const bool rm = p.is_ram_page(pid);
          const int64_t t_np = rm ? p.n_ram_pages : p.vram_pages_stride();
          const int64_t t_pid = rm ? (static_cast<int64_t>(pid) - p.vram_pages_stride()) : static_cast<int64_t>(pid);
          const size_t idx = static_cast<size_t>(((static_cast<int64_t>(ql) * t_np + t_pid) * D.page + t % D.page)) * row;
          const size_t at = sp.bytes.size();
          sp.bytes.resize(at + sc_row_b);
          const uint64_t sc_off = (part == 0) ? kv_k_scale_span_bytes(p.kv_mode, idx) : kv_v_scale_span_bytes(p.kv_mode, idx);
          const uint8_t* src_sc = reinterpret_cast<const uint8_t*>(part == 0 ? p.k_scale_tier(rm) : p.v_scale_tier(rm)) + static_cast<size_t>(sc_off);
          VX_CK(cudaMemcpy(sp.bytes.data() + at, src_sc, sc_row_b, cudaMemcpyDefault));
        }
        out.push_back(std::move(sp));
      }
      take(std::format("L{} qsa{} raw ring", l + I.E->lb, ql), p.raw_keys + (static_cast<size_t>(slot) * I.n_qsa + ql) * 4 * D.ix_dim,
           sizeof(float) * 4 * D.ix_dim, 4);
      ++ql;
    }
  }
  if (I.E->ple_layer >= 0) take("PLE ring", p.ple_hist + static_cast<size_t>(slot) * 9 * D.HCH, sizeof(float) * 9 * D.HCH, 4);
  return out;
  };
  if (!pipeline_) return collect(*impl_);
  std::vector<StatePart> result;
  for (const auto* stage : impl_->controller_stages) {
    auto local = collect(*stage);
    for (auto& part : local) result.push_back(std::move(part));
  }
  VX_CK(cudaSetDevice(impl_->prepared_device));
  return result;
}
const WindowStats& SpecEngine::stats() const { impl_->require_open(); return impl_->wstats; }
void SpecEngine::reset_stats() { impl_->require_open();
  impl_->account_pass0_time();  // settle the old interval without discarding the reusable pass 0
  impl_->wstats = {};
  impl_->draft_ms_sum = 0;
  impl_->pw_c = {};
  impl_->pw_ct = {};
  impl_->pw_req = {};
  impl_->pw_all = {};
  if (impl_->dflash2_sess) dflash2::reset_stats(impl_->dflash2_sess);
  impl_->side_reset_stats();
  if (impl_->pipeline && !impl_->controller_stages.empty()) {
    for (auto* stg : impl_->controller_stages)
      if (stg && stg->s3) stg->s3->reset_report();
  } else if (impl_->s3) {
    impl_->s3->reset_report();
  }
}
double SpecEngine::draft_ms() const { impl_->require_open(); return impl_->draft_ms_sum; }
std::string SpecEngine::gap_report() const {
  impl_->require_open();
  if (impl_->pipeline && !impl_->controller_stages.empty()) {
    for (auto* stg : impl_->controller_stages)
      if (stg) stg->lsa_state.report();
  } else {
    impl_->lsa_state.report();
  }
  std::string g = impl_->gap_report();
  if (const std::string sr = impl_->side_stats_report(); !sr.empty()) {
    if (!g.empty()) g += " | ";
    g += sr;
  }
  if (impl_->dflash2_sess) {
    if (const std::string dr = dflash2::stats_report(impl_->dflash2_sess); !dr.empty()) {
      if (!g.empty()) g += " | ";
      g += dr;
    }
  }
  return g;
}
void SpecEngine::set_prune_lambda(double mb) { impl_->require_open(); impl_->sc.prune_lambda_mb = mb; }
void SpecEngine::set_pf_short_max(int cap) {
  impl_->require_open();
  impl_->sc.pf_short_max = cap;
  for (auto* stg : impl_->controller_stages) {
    if (stg) stg->sc.pf_short_max = cap;
  }
}
int SpecEngine::recommended_short_prefill_cap() const {
  if (!impl_) return 32;
  impl_->require_open();
  return impl_->recommended_short_prefill_cap();
}
void SpecEngine::set_device_sampler(bool on) { impl_->require_open();
  if (on && !impl_->dsamp) fail("spec: the device sampler is not allocated (SpecConfig::device_sampler)");
  impl_->ds_on = on;
}

bool SpecEngine::paged_kv_enabled() const {
  if (!impl_) return false;
  impl_->require_open();
  if (!pipeline_) return impl_->E && impl_->E->kv_pool.enabled;
  for (const auto* stg : impl_->controller_stages) {
    if (stg && stg->n_qsa > 0 && (!stg->E || !stg->E->kv_pool.enabled)) return false;
  }
  return true;
}

int SpecEngine::kv_free_pages() const {
  if (!paged_kv_enabled()) return -1;
  if (!pipeline_) return impl_->E ? impl_->E->kv_free_pages() : -1;
  int min_free = -1;
  for (const auto* stg : impl_->controller_stages) {
    if (!stg || stg->n_qsa <= 0 || !stg->E) continue;
    const int f = stg->E->kv_free_pages();
    if (f >= 0 && (min_free < 0 || f < min_free)) min_free = f;
  }
  return min_free;
}

int SpecEngine::kv_total_pages() const {
  if (!paged_kv_enabled()) return -1;
  if (!pipeline_) return impl_->E ? impl_->E->kv_total_pages() : -1;
  int min_total = -1;
  for (const auto* stg : impl_->controller_stages) {
    if (!stg || stg->n_qsa <= 0 || !stg->E) continue;
    const int t = stg->E->kv_total_pages();
    if (t >= 0 && (min_total < 0 || t < min_total)) min_total = t;
  }
  return min_total;
}

int SpecEngine::kv_pages_needed(int req, size_t cur_len, size_t add_len) const {
  if (!paged_kv_enabled() || add_len == 0) return 0;
  const int page_tok = (impl_ && impl_->D.page > 0) ? impl_->D.page : 64;
  if (req < 0) {
    const size_t pt = static_cast<size_t>(page_tok);
    return static_cast<int>((cur_len + add_len + pt - 1) / pt - (cur_len + pt - 1) / pt);
  }
  const int end_pos = static_cast<int>(cur_len + add_len);
  const int write_from = static_cast<int>(cur_len);
  if (!pipeline_) {
    if (!impl_ || !impl_->E || req >= static_cast<int>(impl_->reqs.size()) || !impl_->reqs[static_cast<size_t>(req)].used) return 0;
    return impl_->E->kv_pages_needed(impl_->reqs[static_cast<size_t>(req)].base_req, end_pos, write_from);
  }
  int max_need = 0;
  for (const auto* stg : impl_->controller_stages) {
    if (!stg || stg->n_qsa <= 0 || !stg->E) continue;
    if (req >= static_cast<int>(stg->reqs.size()) || !stg->reqs[static_cast<size_t>(req)].used) continue;
    max_need = std::max(max_need, stg->E->kv_pages_needed(stg->reqs[static_cast<size_t>(req)].base_req, end_pos, write_from));
  }
  return max_need;
}

SpecEngine::PrefixCheckpoint SpecEngine::save_prefix_checkpoint(int req) {
  impl_->require_open();
  impl_->sync_inflight_tp_commit();
  auto& I = *impl_;
  const int orig_dev = I.prepared_device >= 0 ? I.prepared_device : I.E->cfg.device;
  struct DevRestore {
    int dev;
    ~DevRestore() { if (dev >= 0) (void)cudaSetDevice(dev); }
  } dev_restore{orig_dev};
  VX_CK(cudaSetDevice(orig_dev));
  if (pipeline_ && I.pw_overlap()) I.pw_require_idle();
  const auto& q = I.rq(req);
  if (q.pos < 0)
    fail("spec: invalid prefix checkpoint position {}", q.pos);
  PrefixCheckpoint cp;
  cp.position = q.pos;
  cp.mrope_delta = I.E->slot_rope_delta_of(q.base_req);
  cp.history = q.hist;
  if (I.mtp) {
    cp.n_mtp = q.n_mtp;
    for (const auto& e : q.pend) cp.pend.push_back({e.pos, e.token, e.row});
  }
  const std::vector<Impl*> stgs = pipeline_ ? I.controller_stages : std::vector<Impl*>{&I};
  struct RetainedGuard {
    std::vector<std::pair<Impl*, std::vector<int32_t>>> retained;
    bool commit = false;
    ~RetainedGuard() {
      if (commit) return;
      for (const auto& [stg, pages] : retained) {
        if (stg && stg->E && stg->E->kv_pool.enabled && !pages.empty()) {
          try { stg->E->release_kv_pages(pages); } catch (...) {}
        }
      }
    }
  } retained_guard;
  retained_guard.retained.reserve(stgs.size());
  const char* s_rad = std::getenv("VX_RADIX_GDN_FP16");
  const bool rad_explicit_on = s_rad && *s_rad && std::atoi(s_rad) != 0;
  const bool rad_explicit_off = s_rad && *s_rad && std::atoi(s_rad) == 0;
  for (Impl* stg : stgs) {
    VX_CK(cudaSetDevice(stg->E->cfg.device));
    VX_CK(cudaStreamSynchronize(stg->st));
    if (rad_explicit_on && !stg->gdn_state_fp16) {
      fail("spec: VX_RADIX_GDN_FP16=1 requires Default mode (non-reproducible) and --opt-in gdn-fp16");
    }
    const int base_req = stg->rq(req).base_req;
    const int n_pages = (cp.position + stg->D.page - 1) / stg->D.page;
    StagePrefixState sp;
    if (stg->n_qsa > 0 && n_pages > 0 && stg->E->kv_pool.enabled) {
      sp.kv_pages = stg->E->get_request_kv_pages(base_req, n_pages);
      // VX-14: copy page list into rollback guard BEFORE incrementing refcounts so bad_alloc cannot leak refs.
      retained_guard.retained.emplace_back(stg, std::vector<int32_t>{});
      retained_guard.retained.back().second = sp.kv_pages;
      stg->E->retain_kv_pages(sp.kv_pages);
    }
    const Pools& P = stg->E->P;
    const size_t ns = static_cast<size_t>(stg->n_gdn) * stg->D.v_heads * stg->D.kd * stg->D.vd;
    const size_t nc = static_cast<size_t>(stg->n_gdn) * 3 * stg->D.conv_dim;
    const size_t nr = static_cast<size_t>(stg->n_qsa) * 4 * stg->D.ix_dim;
    sp.gdn_fp16 = stg->gdn_state_fp16 && !rad_explicit_off &&
                  stg->E->cfg.sel.mode == Mode::Default && !stg->E->cfg.sel.require_batch_invariance;
    if (ns > 0) {
      const float* live_gdn = P.gdn_state + static_cast<size_t>(base_req) * ns;
      if (sp.gdn_fp16) {
        if (stg->gdn_ckpt_tmp_elems < ns) {
          stg->gdn_ckpt_tmp = stg->dalloc<__half>(ns);
          stg->gdn_ckpt_tmp_elems = ns;
        }
        pack_f32_to_f16_kernel<<<static_cast<unsigned>((ns + 255) / 256), 256, 0, stg->st>>>(
            live_gdn, stg->gdn_ckpt_tmp, ns);
        stg->ck();
        sp.gdn_state.resize(ns * sizeof(__half));
        VX_CK(cudaMemcpyAsync(sp.gdn_state.data(), stg->gdn_ckpt_tmp, sp.gdn_state.size(), cudaMemcpyDeviceToHost, stg->st));
        VX_CK(cudaStreamSynchronize(stg->st));
      } else {
        sp.gdn_state.resize(ns * sizeof(float));
        VX_CK(cudaMemcpy(sp.gdn_state.data(), live_gdn, sp.gdn_state.size(), cudaMemcpyDeviceToHost));
      }
    }
    if (nc > 0) {
      sp.gdn_conv.resize(nc);
      VX_CK(cudaMemcpy(sp.gdn_conv.data(), P.gdn_conv + static_cast<size_t>(base_req) * nc, nc * sizeof(float), cudaMemcpyDeviceToHost));
    }
    if (stg->E->ple_layer >= 0) {
      sp.ple_hist.resize(static_cast<size_t>(9) * stg->D.HCH);
      VX_CK(cudaMemcpy(sp.ple_hist.data(), P.ple_hist + static_cast<size_t>(base_req) * 9 * stg->D.HCH,
                       sp.ple_hist.size() * sizeof(float), cudaMemcpyDeviceToHost));
    }
    if (nr > 0) {
      sp.raw_keys.resize(nr);
      VX_CK(cudaMemcpy(sp.raw_keys.data(), P.raw_keys + static_cast<size_t>(base_req) * nr, nr * sizeof(float), cudaMemcpyDeviceToHost));
    }
    cp.stages.push_back(std::move(sp));
  }
  if (I.mtp) {
    std::vector<Impl*> mstgs;
    if (I.m_tp_active && pipeline_) {
      for (size_t k = pipeline_->tp_begin(); k < I.controller_stages.size(); ++k) mstgs.push_back(I.controller_stages[k]);
    } else {
      mstgs.push_back(&I);
    }
    size_t total = 0;
    std::vector<std::vector<detail::SlotRegion>> all_mreg;
    all_mreg.reserve(mstgs.size());
    for (Impl* stg : mstgs) {
      VX_CK(cudaSetDevice(stg->E->cfg.device));
      all_mreg.push_back(stg->mtp_regions(req, cp.n_mtp, cp.pend));
      total += detail::slot_region_bytes(all_mreg.back());
    }
    cp.mtp_bytes.resize(total);
    size_t at = 0;
    for (size_t si = 0; si < mstgs.size(); ++si) {
      VX_CK(cudaSetDevice(mstgs[si]->E->cfg.device));
      for (const auto& r : all_mreg[si]) {
        VX_CK(cudaMemcpy(cp.mtp_bytes.data() + at, r.data, r.bytes, cudaMemcpyDeviceToHost));
        at += r.bytes;
      }
    }
  }
  retained_guard.commit = true;
  return cp;
}

void SpecEngine::restore_prefix_checkpoint(int req, const PrefixCheckpoint& cp) {
  impl_->require_open();
  impl_->sync_inflight_tp_commit();
  auto& I = *impl_;
  const int orig_dev = I.prepared_device >= 0 ? I.prepared_device : I.E->cfg.device;
  struct DevRestore {
    int dev;
    ~DevRestore() { if (dev >= 0) (void)cudaSetDevice(dev); }
  } dev_restore{orig_dev};
  VX_CK(cudaSetDevice(orig_dev));
  if (pipeline_ && I.pw_overlap()) I.pw_require_idle();
  if (cp.position < 0 || cp.position > I.E->cfg.max_context ||
      static_cast<int>(cp.history.size()) != cp.position)
    fail("spec: invalid prefix checkpoint position {}", cp.position);
  const int eff_v = I.target_valid_vocab > 0 ? I.target_valid_vocab : I.D.vocab;
  for (int32_t tok : cp.history) {
    if (tok < 0 || tok >= eff_v) fail("spec: prefix checkpoint token {} outside vocabulary ({})", tok, eff_v);
  }
  const std::vector<Impl*> stgs = pipeline_ ? I.controller_stages : std::vector<Impl*>{&I};
  if (cp.stages.size() != stgs.size())
    fail("spec: prefix checkpoint stage count {} != engine stages {}", cp.stages.size(), stgs.size());
  // Pre-validate every stage and MTP payload before mutating any device or host state.
  for (size_t si = 0; si < stgs.size(); ++si) {
    Impl* stg = stgs[si];
    const StagePrefixState& sp = cp.stages[si];
    (void)stg->rq(req);
    const size_t ns = static_cast<size_t>(stg->n_gdn) * stg->D.v_heads * stg->D.kd * stg->D.vd;
    const size_t nc = static_cast<size_t>(stg->n_gdn) * 3 * stg->D.conv_dim;
    const size_t nr = static_cast<size_t>(stg->n_qsa) * 4 * stg->D.ix_dim;
    if (ns > 0) {
      const size_t want_gdn = sp.gdn_fp16 ? (ns * sizeof(__half)) : (ns * sizeof(float));
      if (sp.gdn_state.size() != want_gdn)
        fail("spec: prefix checkpoint stage {} GDN size {} != expected {}", si, sp.gdn_state.size(), want_gdn);
    }
    if (nc > 0 && sp.gdn_conv.size() != nc)
      fail("spec: prefix checkpoint stage {} GDN conv size {} != expected {}", si, sp.gdn_conv.size(), nc);
    if (stg->E->ple_layer >= 0 && sp.ple_hist.size() != static_cast<size_t>(9) * stg->D.HCH)
      fail("spec: prefix checkpoint stage {} PLE hist size {} != expected {}", si, sp.ple_hist.size(), static_cast<size_t>(9) * stg->D.HCH);
    if (nr > 0 && sp.raw_keys.size() != nr)
      fail("spec: prefix checkpoint stage {} raw_keys size {} != expected {}", si, sp.raw_keys.size(), nr);
    if (stg->n_qsa > 0 && stg->E->kv_pool.enabled) {
      const int need_pages = (cp.position + stg->D.page - 1) / stg->D.page;
      if (cp.on_host) {
        const size_t want_pg_b = stg->E->kv_page_host_bytes();
        if (sp.kv_num_pages != need_pages || sp.kv_page_bytes != want_pg_b ||
            sp.kv_host_bytes.size() != static_cast<size_t>(need_pages) * want_pg_b) {
          fail("spec: host prefix checkpoint stage {} KV mismatch (pages {}/{}, pg_b {}/{}, bytes {}/{})",
               si, sp.kv_num_pages, need_pages, sp.kv_page_bytes, want_pg_b,
               sp.kv_host_bytes.size(), static_cast<size_t>(need_pages) * want_pg_b);
        }
      } else if (static_cast<int>(sp.kv_pages.size()) != need_pages) {
        fail("spec: prefix checkpoint stage {} KV page count {} != expected {}", si, sp.kv_pages.size(), need_pages);
      }
    }
  }
  std::vector<Impl*> mstgs;
  std::vector<std::vector<detail::SlotRegion>> all_mreg;
  if (I.mtp) {
    if (cp.n_mtp < 0 || cp.n_mtp > cp.position)
      fail("spec: prefix checkpoint invalid n_mtp {} for position {}", cp.n_mtp, cp.position);
    if (I.m_tp_active && pipeline_) {
      for (size_t k = pipeline_->tp_begin(); k < I.controller_stages.size(); ++k) mstgs.push_back(I.controller_stages[k]);
    } else {
      mstgs.push_back(&I);
    }
    size_t total = 0;
    all_mreg.reserve(mstgs.size());
    for (Impl* stg : mstgs) {
      VX_CK(cudaSetDevice(stg->E->cfg.device));
      all_mreg.push_back(stg->mtp_regions(req, cp.n_mtp, cp.pend));
      total += detail::slot_region_bytes(all_mreg.back());
    }
    if (total != cp.mtp_bytes.size())
      fail("spec: prefix checkpoint MTP byte size {} != expected {}", cp.mtp_bytes.size(), total);
  }
  int last_eos = -1;
  for (size_t i = 0; i < cp.history.size(); ++i)
    if (cp.history[i] == I.E->eos) last_eos = static_cast<int>(i);
  for (size_t si = 0; si < stgs.size(); ++si) {
    Impl* stg = stgs[si];
    const StagePrefixState& sp = cp.stages[si];
    VX_CK(cudaSetDevice(stg->E->cfg.device));
    stg->drop_pass0();
    VX_CK(cudaStreamSynchronize(stg->st));
    auto& sq = stg->rq(req);
    const int base_req = sq.base_req;
    auto& br = stg->E->reqs.at(static_cast<size_t>(base_req));
    if (stg->n_qsa > 0 && stg->E->kv_pool.enabled) {
      if (cp.on_host) {
        const int need_pages = (cp.position + stg->D.page - 1) / stg->D.page;
        if (need_pages > 0) {
          stg->E->kv_upload_pages_into_slot(base_req, sp.kv_host_bytes.data(), need_pages, cp.position);
        } else {
          stg->E->kv_release_slot(base_req, 0);
        }
      } else {
        stg->E->install_request_kv_pages(base_req, sp.kv_pages, cp.position);
        VX_CK(cudaStreamSynchronize(stg->E->st));
      }
    } else {
      stg->E->set_request_position(base_req, cp.position, last_eos, cp.history);
    }
    const Pools& P = stg->E->P;
    const size_t ns = static_cast<size_t>(stg->n_gdn) * stg->D.v_heads * stg->D.kd * stg->D.vd;
    const size_t nc = static_cast<size_t>(stg->n_gdn) * 3 * stg->D.conv_dim;
    const size_t nr = static_cast<size_t>(stg->n_qsa) * 4 * stg->D.ix_dim;
    if (ns > 0) {
      float* live_gdn = P.gdn_state + static_cast<size_t>(base_req) * ns;
      if (sp.gdn_fp16) {
        if (stg->gdn_ckpt_tmp_elems < ns) {
          stg->gdn_ckpt_tmp = stg->dalloc<__half>(ns);
          stg->gdn_ckpt_tmp_elems = ns;
        }
        VX_CK(cudaMemcpyAsync(stg->gdn_ckpt_tmp, sp.gdn_state.data(), sp.gdn_state.size(), cudaMemcpyHostToDevice, stg->st));
        unpack_f16_to_f32_kernel<<<static_cast<unsigned>((ns + 255) / 256), 256, 0, stg->st>>>(
            stg->gdn_ckpt_tmp, live_gdn, ns);
        stg->ck();
        VX_CK(cudaStreamSynchronize(stg->st));
      } else {
        VX_CK(cudaMemcpy(live_gdn, sp.gdn_state.data(), sp.gdn_state.size(), cudaMemcpyHostToDevice));
      }
    }
    if (nc > 0)
      VX_CK(cudaMemcpy(P.gdn_conv + static_cast<size_t>(base_req) * nc, sp.gdn_conv.data(), nc * sizeof(float), cudaMemcpyHostToDevice));
    if (stg->E->ple_layer >= 0)
      VX_CK(cudaMemcpy(P.ple_hist + static_cast<size_t>(base_req) * 9 * stg->D.HCH, sp.ple_hist.data(),
                       sp.ple_hist.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (nr > 0)
      VX_CK(cudaMemcpy(P.raw_keys + static_cast<size_t>(base_req) * nr, sp.raw_keys.data(), nr * sizeof(float), cudaMemcpyHostToDevice));
    Impl::SReq restored;
    restored.used = true;
    restored.base_req = base_req;
    restored.generation = ++stg->request_serial;
    restored.hist = cp.history;
    restored.pos = cp.position;
    if (I.mtp && (stg == &I || stg->m_tp_active)) {
      restored.n_mtp = cp.n_mtp;
      for (const auto& e : cp.pend) restored.pend.push_back({e[0], e[1], e[2]});
    }
    sq = std::move(restored);
    br.hist = cp.history;
    br.last_eos = last_eos;
    br.pos = cp.position;
    stg->E->set_slot_rope_delta(base_req, cp.mrope_delta);
    if (stg->mtp) stg->set_mtp_rope_delta(req, cp.mrope_delta);
    stg->lsa_state.invalidate(stg->st);
  }
  if (I.mtp) {
    size_t at = 0;
    for (size_t si = 0; si < mstgs.size(); ++si) {
      VX_CK(cudaSetDevice(mstgs[si]->E->cfg.device));
      for (const auto& r : all_mreg[si]) {
        VX_CK(cudaMemcpy(r.data, cp.mtp_bytes.data() + at, r.bytes, cudaMemcpyHostToDevice));
        at += r.bytes;
      }
    }
  }
  if (I.dflash2_sess) {
    if (cp.position == 0) dflash2::reset_req(I.dflash2_sess, req);
    else dflash2::invalidate_req(I.dflash2_sess, req);
  }
  I.side_reset_req(req);
}

void SpecEngine::release_prefix_checkpoint(const PrefixCheckpoint& cp) {
  if (!impl_ || cp.on_host) return;
  auto& I = *impl_;
  const std::vector<Impl*> stgs = pipeline_ ? I.controller_stages : std::vector<Impl*>{&I};
  for (size_t si = 0; si < cp.stages.size() && si < stgs.size(); ++si) {
    Impl* stg = stgs[si];
    if (stg && stg->E && stg->E->kv_pool.enabled && !cp.stages[si].kv_pages.empty()) {
      stg->E->release_kv_pages(cp.stages[si].kv_pages);
    }
  }
}

uint64_t SpecEngine::prefix_checkpoint_demoted_bytes(const PrefixCheckpoint& cp) const {
  uint64_t total = cp.host_bytes();
  if (!impl_ || cp.on_host) return total;
  const auto& I = *impl_;
  const std::vector<Impl*> stgs = pipeline_ ? I.controller_stages : std::vector<Impl*>{const_cast<Impl*>(&I)};
  const size_t n = std::min(cp.stages.size(), stgs.size());
  for (size_t si = 0; si < n; ++si) {
    const Impl* stg = stgs[si];
    const auto& sp = cp.stages[si];
    if (stg && stg->E && stg->E->kv_pool.enabled && stg->n_qsa > 0 && !sp.kv_pages.empty()) {
      total += static_cast<uint64_t>(sp.kv_pages.size()) * static_cast<uint64_t>(stg->E->kv_page_host_bytes());
    }
  }
  return total;
}

bool SpecEngine::demote_prefix_checkpoint(PrefixCheckpoint& cp) {
  if (!impl_ || cp.on_host) return false;
  impl_->require_open();
  impl_->sync_inflight_tp_commit();
  auto& I = *impl_;
  const int orig_dev = I.prepared_device >= 0 ? I.prepared_device : I.E->cfg.device;
  struct DevRestore {
    int dev;
    ~DevRestore() { if (dev >= 0) (void)cudaSetDevice(dev); }
  } dev_restore{orig_dev};
  const std::vector<Impl*> stgs = pipeline_ ? I.controller_stages : std::vector<Impl*>{&I};
  if (cp.stages.size() != stgs.size()) return false;
  // Phase 1: Download all stage KV pages to temporary host buffers before mutating any VRAM refcounts.
  std::vector<std::vector<uint8_t>> host_bufs(stgs.size());
  std::vector<uint32_t> pg_bytes(stgs.size(), 0);
  bool any_pages = false;
  for (size_t si = 0; si < stgs.size(); ++si) {
    Impl* stg = stgs[si];
    const auto& sp = cp.stages[si];
    if (!stg || !stg->E || !stg->E->kv_pool.enabled || stg->n_qsa <= 0 || sp.kv_pages.empty()) continue;
    const size_t pb = stg->E->kv_page_host_bytes();
    if (pb == 0) continue;
    host_bufs[si].resize(sp.kv_pages.size() * pb);
    pg_bytes[si] = static_cast<uint32_t>(pb);
    stg->E->kv_download_pages(sp.kv_pages, host_bufs[si].data());
    any_pages = true;
  }
  // Phase 2: Commit host buffers and release VRAM page refcounts.
  for (size_t si = 0; si < stgs.size(); ++si) {
    Impl* stg = stgs[si];
    auto& sp = cp.stages[si];
    if (!sp.kv_pages.empty() && stg && stg->E && stg->E->kv_pool.enabled) {
      sp.kv_num_pages = static_cast<int32_t>(sp.kv_pages.size());
      sp.kv_page_bytes = pg_bytes[si];
      sp.kv_host_bytes = std::move(host_bufs[si]);
      stg->E->release_kv_pages(sp.kv_pages);
      sp.kv_pages.clear();
      sp.kv_pages.shrink_to_fit();
    }
  }
  cp.on_host = true;
  return any_pages;
}

uint64_t SpecEngine::prefix_compat_hash() const {
  if (!impl_) return 0;
  auto& I = *impl_;
  const std::vector<Impl*> stgs = pipeline_ ? I.controller_stages : std::vector<Impl*>{&I};
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&](const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) {
      h ^= static_cast<uint64_t>(b[i]);
      h *= 1099511628211ULL;
    }
  };
  auto mix_u64 = [&](uint64_t v) { mix(&v, sizeof(v)); };
  mix_u64(0x5658504658303034ULL);  // "VXPFX004"
  mix_u64(static_cast<uint64_t>(I.D.vocab));
  mix_u64(static_cast<uint64_t>(I.D.H));
  mix_u64(static_cast<uint64_t>(I.D.page));
  mix_u64(static_cast<uint64_t>(I.D.q_heads));
  mix_u64(static_cast<uint64_t>(I.D.kv_heads));
  mix_u64(static_cast<uint64_t>(I.D.hd));
  mix_u64(static_cast<uint64_t>(I.D.v_heads));
  mix_u64(static_cast<uint64_t>(I.D.kd));
  mix_u64(static_cast<uint64_t>(I.D.vd));
  mix_u64(static_cast<uint64_t>(I.D.conv_dim));
  mix_u64(static_cast<uint64_t>(I.mtp ? 1u : 0u));
  mix_u64(static_cast<uint64_t>(kern::fast_fp32_math_env_on() ? 1u : 0u));
  mix_u64(static_cast<uint64_t>(stgs.size()));
  const bool pf_hi_dense64 = gpu::pf_hi_dense64_env_on();
  for (Impl* stg : stgs) {
    if (!stg || !stg->E) continue;
    const auto& E = *stg->E;
    mix_u64(static_cast<uint64_t>(stg->n_qsa));
    mix_u64(static_cast<uint64_t>(stg->n_gdn));
    mix_u64(static_cast<uint64_t>(E.P.kv_mode));
    mix_u64(static_cast<uint64_t>(E.P.k_qjl != nullptr ? 1u : 0u));
    mix_u64(static_cast<uint64_t>(E.kv_page_host_bytes()));
    mix_u64(static_cast<uint64_t>(E.ple_layer >= 0 ? 1u : 0u));
    mix_u64(static_cast<uint64_t>(E.lb));
    mix_u64(static_cast<uint64_t>(E.le));
    mix_u64(static_cast<uint64_t>(E.L.size()));
    mix_u64(static_cast<uint64_t>(stg->D.n_expert));
    mix_u64(static_cast<uint64_t>(stg->D.n_used));
    // Per-stage MTP drafter identity (full content hash for external drafters, plus embedded/config metadata)
    mix_u64(static_cast<uint64_t>(stg->mtp ? 1u : 0u));
    if (stg->mtp) {
      mix_u64(static_cast<uint64_t>(stg->dmf_embedded ? 1u : 0u));
      mix_u64(static_cast<uint64_t>(stg->sc.mtp_joint_norm ? 1u : 0u));
      mix_u64(static_cast<uint64_t>(stg->sc.draft_with_main_head ? 1u : 0u));
      mix_u64(static_cast<uint64_t>(stg->sc.drafter_fingerprint.size()));
      if (!stg->sc.drafter_fingerprint.empty()) {
        mix(stg->sc.drafter_fingerprint.data(), stg->sc.drafter_fingerprint.size());
      }
      if (!stg->dmf_embedded && stg->dmf) {
        uint64_t dh = 0;
        {
          std::lock_guard lk(stg->pfx_drafter_hash_mu);
          if (stg->pfx_drafter_content_hash == 0) {
            stg->pfx_drafter_content_hash = gguf::hash_model_files_content(*stg->dmf);
          }
          dh = stg->pfx_drafter_content_hash;
        }
        mix_u64(dh);
      }
    }
    // Compute-affecting runtime precision, requantization, GDN state, routing, TP/EP, and prefill/Dense-R/Far settings
    mix_u64(static_cast<uint64_t>(E.cfg.sel.mode));
    const bool eff_pf_hilo = gpu::pf_resolve_hilo(E.cfg.sel, E.cfg.card.cc_major, E.cfg.card.cc_minor, /*throw_on_invalid=*/false);
    mix_u64(gpu::pf_compute_env_compat_hash(E.cfg.sel, E.pf_r_gemm_on, E.pf_r_max_rows, pf_hi_dense64,
                                            E.cfg.card.cc_major, E.cfg.card.cc_minor));
    const uint64_t flags =
        (E.cfg.sel.require_batch_invariance ? 1ULL : 0ULL) |
        (E.cfg.sel.lossless_preset ? 2ULL : 0ULL) |
        (E.cfg.sel.fast_preset ? 4ULL : 0ULL) |
        (E.hc_q8_active ? 8ULL : 0ULL) |
        (stg->gdn_state_fp16 ? 16ULL : 0ULL) |
        (E.P.gdn_state_f16 != nullptr ? 32ULL : 0ULL) |
        (E.tp_dense_active ? 64ULL : 0ULL) |
        (eff_pf_hilo ? 128ULL : 0ULL) |
        (E.cfg.prefill_allowed ? 256ULL : 0ULL) |
        (E.pf_r_gemm_on ? 512ULL : 0ULL) |
        (pf_hi_dense64 ? 1024ULL : 0ULL);
    mix_u64(flags);
    mix_u64(static_cast<uint64_t>(E.applied_dense_rq_fmt));
    mix_u64(static_cast<uint64_t>(E.applied_head_rq_fmt));
    mix_u64(static_cast<uint64_t>(E.cfg.auto_dense_rq.size()));
    if (!E.cfg.auto_dense_rq.empty()) mix(E.cfg.auto_dense_rq.data(), E.cfg.auto_dense_rq.size());
    mix_u64(static_cast<uint64_t>(E.cfg.auto_head_rq.size()));
    if (!E.cfg.auto_head_rq.empty()) mix(E.cfg.auto_head_rq.data(), E.cfg.auto_head_rq.size());
    uint32_t tau_bits = 0;
    std::memcpy(&tau_bits, &E.cfg.sel.route_tau, sizeof(tau_bits));
    mix_u64(static_cast<uint64_t>(tau_bits));
    mix_u64(static_cast<uint64_t>(E.tp_world));
    mix_u64(static_cast<uint64_t>(E.tp_rank));
    mix_u64(static_cast<uint64_t>(E.cfg.ep_world));
    mix_u64(static_cast<uint64_t>(E.cfg.ep_rank));
    mix_u64(static_cast<uint64_t>(static_cast<int64_t>(E.cfg.sel.pf_far_topk)));
    mix_u64(static_cast<uint64_t>(static_cast<int64_t>(E.cfg.sel.pf_far_near)));
    mix_u64(static_cast<uint64_t>(static_cast<int64_t>(E.cfg.sel.pf_lastdead)));
    auto mix_sorted_vec = [&](const std::vector<std::string>& vec) {
      std::vector<std::string> sorted = vec;
      std::sort(sorted.begin(), sorted.end());
      mix_u64(static_cast<uint64_t>(sorted.size()));
      for (const auto& s : sorted) {
        mix_u64(static_cast<uint64_t>(s.size()));
        if (!s.empty()) mix(s.data(), s.size());
      }
    };
    mix_sorted_vec(E.cfg.sel.opt_in);
    mix_sorted_vec(E.cfg.sel.disable);
    mix_sorted_vec(E.cfg.tracks_off);
  }
  const auto ads = lora_adapters();
  mix_u64(static_cast<uint64_t>(ads.size()));
  for (const auto& ad : ads) {
    mix_u64(static_cast<uint64_t>(ad.name.size()));
    mix(ad.name.data(), ad.name.size());
    uint32_t alpha_bits = 0, scale_bits = 0;
    std::memcpy(&alpha_bits, &ad.alpha, sizeof(alpha_bits));
    std::memcpy(&scale_bits, &ad.scale, sizeof(scale_bits));
    mix_u64((static_cast<uint64_t>(alpha_bits) << 32) | static_cast<uint64_t>(scale_bits));
    mix_u64(static_cast<uint64_t>(ad.n_pairs));
    mix_u64(ad.content_hash);
  }
  return h ? h : 1ULL;
}

std::vector<uint8_t> SpecEngine::serialize_prefix_checkpoint(const PrefixCheckpoint& cp) {
  impl_->require_open();
  impl_->sync_inflight_tp_commit();
  auto& I = *impl_;
  const int orig_dev = I.prepared_device >= 0 ? I.prepared_device : I.E->cfg.device;
  struct DevRestore {
    int dev;
    ~DevRestore() { if (dev >= 0) (void)cudaSetDevice(dev); }
  } dev_restore{orig_dev};
  const std::vector<Impl*> stgs = pipeline_ ? I.controller_stages : std::vector<Impl*>{&I};
  if (cp.stages.size() != stgs.size()) fail("spec: serialize_prefix_checkpoint stage count mismatch");

  std::vector<uint8_t> out;
  auto wr = [&](const void* p, size_t n) {
    if (n == 0) return;
    const size_t at = out.size();
    out.resize(at + n);
    std::memcpy(out.data() + at, p, n);
  };
  auto wr_u32 = [&](uint32_t v) { wr(&v, sizeof(v)); };
  auto wr_i32 = [&](int32_t v) { wr(&v, sizeof(v)); };
  auto wr_u64 = [&](uint64_t v) { wr(&v, sizeof(v)); };

  wr_u32(0x56584350u);  // "VXCP"
  wr_u32(1u);
  wr_i32(cp.position);
  wr_i32(cp.mrope_delta);
  wr_i32(cp.n_mtp);
  wr_u32(static_cast<uint32_t>(cp.history.size()));
  wr(cp.history.data(), cp.history.size() * sizeof(int32_t));
  wr_u32(static_cast<uint32_t>(cp.pend.size()));
  for (const auto& a : cp.pend) wr(a.data(), 3 * sizeof(int32_t));
  wr_u64(static_cast<uint64_t>(cp.mtp_bytes.size()));
  wr(cp.mtp_bytes.data(), cp.mtp_bytes.size());
  wr_u32(static_cast<uint32_t>(cp.stages.size()));

  for (size_t si = 0; si < cp.stages.size(); ++si) {
    Impl* stg = stgs[si];
    const auto& sp = cp.stages[si];
    wr_u32(sp.gdn_fp16 ? 1u : 0u);
    if (cp.on_host) {
      wr_i32(sp.kv_num_pages);
      wr_u32(sp.kv_page_bytes);
      wr_u64(static_cast<uint64_t>(sp.kv_host_bytes.size()));
      wr(sp.kv_host_bytes.data(), sp.kv_host_bytes.size());
    } else if (stg && stg->E && stg->E->kv_pool.enabled && stg->n_qsa > 0 && !sp.kv_pages.empty()) {
      const size_t pb = stg->E->kv_page_host_bytes();
      std::vector<uint8_t> tmp(sp.kv_pages.size() * pb);
      stg->E->kv_download_pages(sp.kv_pages, tmp.data());
      wr_i32(static_cast<int32_t>(sp.kv_pages.size()));
      wr_u32(static_cast<uint32_t>(pb));
      wr_u64(static_cast<uint64_t>(tmp.size()));
      wr(tmp.data(), tmp.size());
    } else {
      wr_i32(0);
      wr_u32(0);
      wr_u64(0);
    }
    wr_u64(static_cast<uint64_t>(sp.gdn_state.size()));
    wr(sp.gdn_state.data(), sp.gdn_state.size());
    wr_u64(static_cast<uint64_t>(sp.gdn_conv.size()));
    wr(sp.gdn_conv.data(), sp.gdn_conv.size() * sizeof(float));
    wr_u64(static_cast<uint64_t>(sp.ple_hist.size()));
    wr(sp.ple_hist.data(), sp.ple_hist.size() * sizeof(float));
    wr_u64(static_cast<uint64_t>(sp.raw_keys.size()));
    wr(sp.raw_keys.data(), sp.raw_keys.size() * sizeof(float));
  }
  return out;
}

SpecEngine::PrefixCheckpoint SpecEngine::deserialize_prefix_checkpoint(const uint8_t* data, size_t n) const {
  if (!data || n < 32) fail("spec: deserialize_prefix_checkpoint truncated input");
  size_t off = 0;
  auto rd = [&](void* dst, size_t len) {
    if (len > n - off) fail("spec: deserialize_prefix_checkpoint unexpected EOF");
    if (len > 0) std::memcpy(dst, data + off, len);
    off += len;
  };
  auto rd_u32 = [&]() { uint32_t v = 0; rd(&v, sizeof(v)); return v; };
  auto rd_i32 = [&]() { int32_t v = 0; rd(&v, sizeof(v)); return v; };
  auto rd_u64 = [&]() { uint64_t v = 0; rd(&v, sizeof(v)); return v; };

  const uint32_t magic = rd_u32();
  const uint32_t ver = rd_u32();
  if (magic != 0x56584350u || ver != 1u) fail("spec: deserialize_prefix_checkpoint invalid header");

  PrefixCheckpoint cp;
  cp.on_host = true;
  cp.position = rd_i32();
  cp.mrope_delta = rd_i32();
  cp.n_mtp = rd_i32();
  const uint32_t nh = rd_u32();
  if (nh > (1u << 22)) fail("spec: deserialize_prefix_checkpoint history too large");
  cp.history.resize(nh);
  rd(cp.history.data(), static_cast<size_t>(nh) * sizeof(int32_t));
  const uint32_t np = rd_u32();
  if (np > 1024u) fail("spec: deserialize_prefix_checkpoint pend too large");
  cp.pend.resize(np);
  for (uint32_t i = 0; i < np; ++i) rd(cp.pend[i].data(), 3 * sizeof(int32_t));
  const uint64_t mtp_b = rd_u64();
  if (mtp_b > n - off) fail("spec: deserialize_prefix_checkpoint mtp_bytes invalid");
  cp.mtp_bytes.resize(static_cast<size_t>(mtp_b));
  rd(cp.mtp_bytes.data(), static_cast<size_t>(mtp_b));
  const uint32_t ns = rd_u32();
  if (ns == 0 || ns > 64u) fail("spec: deserialize_prefix_checkpoint invalid stage count");
  cp.stages.resize(ns);
  for (uint32_t si = 0; si < ns; ++si) {
    auto& sp = cp.stages[si];
    sp.gdn_fp16 = (rd_u32() != 0);
    sp.kv_num_pages = rd_i32();
    sp.kv_page_bytes = rd_u32();
    const uint64_t kv_b = rd_u64();
    if (kv_b > n - off) fail("spec: deserialize_prefix_checkpoint kv_host_bytes invalid");
    sp.kv_host_bytes.resize(static_cast<size_t>(kv_b));
    rd(sp.kv_host_bytes.data(), static_cast<size_t>(kv_b));
    const uint64_t gs_b = rd_u64();
    if (gs_b > n - off) fail("spec: deserialize_prefix_checkpoint gdn_state invalid");
    sp.gdn_state.resize(static_cast<size_t>(gs_b));
    rd(sp.gdn_state.data(), static_cast<size_t>(gs_b));
    const uint64_t gc_n = rd_u64();
    if (gc_n > (n - off) / sizeof(float)) fail("spec: deserialize_prefix_checkpoint gdn_conv invalid");
    sp.gdn_conv.resize(static_cast<size_t>(gc_n));
    rd(sp.gdn_conv.data(), static_cast<size_t>(gc_n) * sizeof(float));
    const uint64_t ph_n = rd_u64();
    if (ph_n > (n - off) / sizeof(float)) fail("spec: deserialize_prefix_checkpoint ple_hist invalid");
    sp.ple_hist.resize(static_cast<size_t>(ph_n));
    rd(sp.ple_hist.data(), static_cast<size_t>(ph_n) * sizeof(float));
    const uint64_t rk_n = rd_u64();
    if (rk_n > (n - off) / sizeof(float)) fail("spec: deserialize_prefix_checkpoint raw_keys invalid");
    sp.raw_keys.resize(static_cast<size_t>(rk_n));
    rd(sp.raw_keys.data(), static_cast<size_t>(rk_n) * sizeof(float));
  }
  if (off != n) fail("spec: deserialize_prefix_checkpoint trailing bytes");
  return cp;
}

void SpecEngine::set_kv_evict_callback(std::function<int(int)> cb) {
  impl_->require_open();
  if (!pipeline_) {
    if (impl_->eng) impl_->eng->set_kv_evict_callback(std::move(cb));
    return;
  }
  for (size_t k = 0; k < pipeline_->n_stages(); ++k) {
    pipeline_->stage(k).set_kv_evict_callback(cb);
  }
}

uint64_t SpecEngine::release_prefill_workspace() {
  impl_->require_open();
  impl_->sync_inflight_tp_commit();
  if (pipeline_) return pipeline_->release_prefill_workspace();
  return impl_->eng ? impl_->eng->release_prefill_workspace() : 0;
}

void SpecEngine::acquire_prefill_workspace() {
  impl_->require_open();
  impl_->sync_inflight_tp_commit();
  if (pipeline_) {
    pipeline_->acquire_prefill_workspace();
    return;
  }
  if (impl_->eng) impl_->eng->acquire_prefill_workspace();
}

bool SpecEngine::set_lora_scale(const std::string& name_or_idx, float scale) {
  impl_->require_open();
  if (pipeline_) {
    const size_t ns = pipeline_->n_stages();
    if (ns == 0) return false;
    // Snapshot original per-stage scales for the resolved adapter before mutating any stage.
    std::vector<int> resolved_idx(ns, -1);
    std::vector<float> prev_scales(ns, 0.0f);
    for (size_t k = 0; k < ns; ++k) {
      const auto ads = pipeline_->stage(k).lora_adapters();
      if (ads.empty()) return false;
      int ti = -1;
      char* end = nullptr;
      const long parsed = std::strtol(name_or_idx.c_str(), &end, 10);
      if (end && end != name_or_idx.c_str() && *end == '\0' && parsed >= 0 &&
          static_cast<size_t>(parsed) < ads.size()) {
        ti = static_cast<int>(parsed);
      } else {
        for (size_t i = 0; i < ads.size(); ++i) {
          if (ads[i].name == name_or_idx || ads[i].path == name_or_idx) {
            ti = static_cast<int>(i);
            break;
          }
        }
      }
      if (ti < 0) return false;
      resolved_idx[k] = ti;
      prev_scales[k] = ads[static_cast<size_t>(ti)].scale;
    }
    auto rollback_stages = [&](size_t upto_inclusive) {
      bool all_ok = true;
      for (size_t j = 0; j <= upto_inclusive && j < ns; ++j) {
        bool rb = false;
        try {
          rb = pipeline_->stage(j).set_lora_scale(std::to_string(resolved_idx[j]), prev_scales[j]);
        } catch (...) {
          rb = false;
        }
        if (!rb) all_ok = false;
      }
      if (!all_ok) {
        throw DeviceFaultError(-1, "spec: LoRA scale rollback failed across pipeline stages");
      }
    };
    for (size_t k = 0; k < ns; ++k) {
      bool ok = false;
      try {
        ok = pipeline_->stage(k).set_lora_scale(std::to_string(resolved_idx[k]), scale);
      } catch (...) {
        rollback_stages(k);
        throw;
      }
      if (!ok) {
        rollback_stages(k);
        return false;
      }
    }
    return true;
  }
  return impl_->eng ? impl_->eng->set_lora_scale(name_or_idx, scale) : false;
}

std::vector<lora::AdapterInfo> SpecEngine::lora_adapters() const {
  if (!impl_) return {};
  if (pipeline_ && pipeline_->n_stages() > 0) return pipeline_->stage(0).lora_adapters();
  return impl_->eng ? impl_->eng->lora_adapters() : std::vector<lora::AdapterInfo>{};
}


