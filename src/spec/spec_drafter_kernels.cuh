// =====================================================================================================================
// MODULE MAP & CONTRIBUTOR GUIDE: src/spec/spec_drafter_kernels.cuh
// =====================================================================================================================
// Included in-place by `src/spec/engine_track.cuh` inside `struct SpecEngine::Impl`.
// Responsibilities:
//   - Kernel registry registration (`register_kernels`) and precision/batch-invariance verdicts for
//     S2 tree kernels (`tree_gdn_*`, `tree_qsa_*`, `tree_moe_plan`, `tree_ple`, `commit_*`, `hc_combine_u`, `hc_up_m6`).
//   - Target & drafter forward building blocks: chunked 8-row GEMV (`gemv`), fused Q6_K K/V projection
//     (`try_h7_q6_kv`), fused inject/combine GEMV epilogues (`gemv_ep`), MoE expert dispatch (`experts`), and
//     Hyper-Connection down/up mixing (`hc_mix`, `try_h6_combine`).
//   - Per-layer step builders (`main_input`, `main_ple`, `main_hc_attn`, `main_gdn`, `main_qsa`, `main_inject`,
//     `main_hc_ffn`, `main_moe`, `main_head`), full 48-layer target window capture (`enqueue_main`, `moe_s3`,
//     `attention`), 1-layer MTP drafter graph capture (`enqueue_mtp`), and CUDA Graph instantiation (`capture`,
//     `upload_graphs`).
// =====================================================================================================================
  void register_kernels() {
    auto add_spec_alias = [&](const char* from, const char* to) {
      if (std::find(E->cfg.sel.opt_in.begin(), E->cfg.sel.opt_in.end(), from) != E->cfg.sel.opt_in.end() &&
          std::find(E->cfg.sel.opt_in.begin(), E->cfg.sel.opt_in.end(), to) == E->cfg.sel.opt_in.end()) {
        E->cfg.sel.opt_in.push_back(to);
      }
      if (std::find(E->cfg.sel.disable.begin(), E->cfg.sel.disable.end(), from) != E->cfg.sel.disable.end() &&
          std::find(E->cfg.sel.disable.begin(), E->cfg.sel.disable.end(), to) == E->cfg.sel.disable.end()) {
        E->cfg.sel.disable.push_back(to);
      }
    };
    add_spec_alias("gdn_fp16", "gdn-fp16");
    add_spec_alias("spec_gdn_fp16", "gdn-fp16");
    add_spec_alias("l1_relax_g", "l1-relax-g");
    add_spec_alias("spec_l1_relax_g", "l1-relax-g");
    add_spec_alias("l1_relax_wave", "l1-relax-wave");
    add_spec_alias("spec_l1_relax_wave", "l1-relax-wave");
    add_spec_alias("mtp3_runner_up", "mtp3-runner-up");
    add_spec_alias("spec_mtp3_runner_up", "mtp3-runner-up");
    add_spec_alias("prose_v2_tier", "prose-v2-tier");
    add_spec_alias("spec_prose_v2_tier", "prose-v2-tier");
    add_spec_alias("spec_relax", "relax");
    kern::register_s2_spec_entries(E->reg, max_rows_all, kGemvRows, gpu::kMaxWindowRows, h6_u_on, E->P.kv_mode == KvMode::F16,
                                   h8_m6_on, h8_all_t_on);
    if (gdn_state_fp16) E->record_lossy("gdn-fp16 (opt-in)");
    (void)resolve_mtp3_runner_up();
    (void)resolve_l1_relax_g();
    {
      const char* s_lw = std::getenv("VX_L1_RELAX_WAVE");
      const bool lw_env_on = s_lw && *s_lw && std::atoi(s_lw) != 0;
      const bool lw_env_off = s_lw && *s_lw && std::atoi(s_lw) == 0;
      const bool lw_opted = spec_opt_in_enabled("l1-relax-wave", "l1_relax_wave", "spec_l1_relax_wave");
      if (lw_env_on && !lw_opted) {
        fail("spec: VX_L1_RELAX_WAVE=1 requires Default mode (non-reproducible) and --opt-in l1-relax-wave");
      }
      if (lw_opted && !lw_env_off && E->cfg.track_opts.count("s7")) {
        E->record_lossy("l1-relax-wave (opt-in)");
      }
    }
    {
      const char* s_pv = std::getenv("VX_PROSE_V2");
      const int env_pv = (!s_pv || !*s_pv) ? 1 : std::atoi(s_pv);
      const bool pv_opted = spec_opt_in_enabled("prose-v2-tier", "prose_v2_tier", "spec_prose_v2_tier");
      if (env_pv >= 2 && !pv_opted) {
        fail("spec: VX_PROSE_V2={} requires Default mode (non-reproducible) and --opt-in prose-v2-tier", env_pv);
      }
      if (pv_opted && env_pv > 0) {
        E->record_lossy("prose-v2-tier (opt-in)");
      }
    }
  }

  // ---- forward building blocks ---------------------------------------------------------------------------------------
  struct Seg {
    const gpu::W* w;
    float* y;
    int ldy;
    int epi;
  };
  // GEMV over R rows in chunks of kGemvRows (sub-headers give each chunk its active rows); `sub` = d_sub or d_sub4
  void gemv(const std::vector<Seg>& segs_in, const float* x, int ldx, int R, const exec::WindowHeader* sub, bool allow_l1x = true) {
    const bool disable_dp4a = E && (E->cfg.sel.mode != kern::Mode::Default || E->cfg.sel.require_batch_invariance);
    dense::ScopedSm61Dp4aDisable sm61_guard(disable_dp4a);
    kern::fitq_k::ScopedDenseDp4aDisable fitq_dp4a_guard(disable_dp4a);
    bool defer_epi = false;
    if (E && !E->lora_slots.empty()) {
      for (const Seg& sg : segs_in) {
        if (sg.w && sg.w->lora_slot >= 0 && sg.epi != EPI_NONE) { defer_epi = true; break; }
      }
    }
    std::vector<Seg> segs_buf;
    const std::vector<Seg>& segs = [&]() -> const std::vector<Seg>& {
      if (!defer_epi) return segs_in;
      segs_buf = segs_in;
      for (Seg& sg : segs_buf) {
        if (sg.w && sg.w->lora_slot >= 0 && sg.epi != EPI_NONE) sg.epi = EPI_NONE;
      }
      return segs_buf;
    }();
    auto apply_lora = [&] {
      if (E && !E->lora_slots.empty()) {
        for (const Seg& sg : segs_in) {
          if (sg.w && sg.w->lora_slot >= 0) {
            E->apply_lora_on_stream(sg.w->lora_slot, x, ldx, sg.y, sg.ldy, R, st);
            if (sg.epi != EPI_NONE) {
              E->apply_deferred_epi_on_stream(d_hdr, sg.y, sg.w->nrows, sg.ldy, R, sg.epi, st);
            }
          }
        }
      }
    };
    const std::vector<Seg>* active_segs = &segs;
    std::vector<Seg> rem_segs;
    if (R >= gpu::Engine::Impl::pf_r_min_rows() && sub == d_sub && sc.diag_s1 == 0 && E && E->pf_r_gemm_on) {
      gpu::Engine::Impl::PfRPrep& pfp = E->pf_r_prep_for(st);
      int prepped_ncols = -1;
      bool any_pf = false;
      for (const Seg& sg : segs) {
        if (sg.w && E->try_gemv_pf_r_seg(*sg.w, x, ldx, R, sg.y, sg.ldy, sg.epi, st, pfp, prepped_ncols)) {
          ck();
          any_pf = true;
        } else {
          rem_segs.push_back(sg);
        }
      }
      if (any_pf) {
        if (rem_segs.empty()) {
          apply_lora();
          return;
        }
        active_segs = &rem_segs;
      } else {
        rem_segs.clear();
      }
    }
    // Single-weight-read Tensor Core (Ampere 1-pass R=9..16 tc2_16816 / BF16-F16-Q8 TC, or Volta tc2x NP=4)
    std::vector<Seg> tc2_r16_rem;
    if (R >= 9 && R <= 16 && sub == d_sub && sc.diag_s1 == 0 &&
        E->cfg.sel.mode == kern::Mode::Default && !E->cfg.sel.require_batch_invariance) {
      const auto& svec = *active_segs;
      size_t i = 0;
      bool any_tc16 = false;
      while (i < svec.size()) {
        const size_t i0 = i;
        GemvArgs a{};
        a.nseg = 0;
        a.ncols = svec[i].w->ncols;
        const uint32_t t = svec[i].w->type;
        while (i < svec.size() && a.nseg < 3 && svec[i].w->type == t && svec[i].w->ncols == a.ncols) {
          GemvSeg& g = a.seg[a.nseg++];
          g.w = svec[i].w->d;
          g.row_bytes = svec[i].w->row_bytes;
          g.rows = svec[i].w->nrows;
          g.y = svec[i].y;
          g.ldy = svec[i].ldy;
          g.epi = svec[i].epi;
          a.total_rows += g.rows;
          ++i;
        }
        a.x = x;
        a.ldx = ldx;
        a.hdr = d_hdr;
        a.rows = R;
        if (dense::hc_tc::try_launch_f16_or_q8_tc(static_cast<int>(t), a, R, st) ||
            dense::tc2_16816::try_launch_r16(static_cast<int>(t), a, R, dense::EpStore{}, st) ||
            (allow_l1x && dense::p15::l1x_try_launch(static_cast<int>(t), a, R, st)) ||
            (R == 16 && dense::tc2x::tx_dispatch(static_cast<int>(t), a, 16, dense::EpStore{}, st))) {
          (void)E->need("gemv", t, kGemvRows);
          ck();
          any_tc16 = true;
        } else {
          for (size_t k = i0; k < i; ++k) tc2_r16_rem.push_back(svec[k]);
        }
      }
      if (any_tc16) {
        if (tc2_r16_rem.empty()) {
          apply_lora();
          return;
        }
        active_segs = &tc2_r16_rem;
      }
    }
    // Optional scalar FP32 T=16 dense2 GEMV (default OFF: tc2x Tensor Cores win)
    static const bool s2_gemv_t16_on = [] {
      const char* env = std::getenv("VX_GEMV_T16");
      return env && *env && std::atoi(env) != 0;
    }();
    std::vector<Seg> t16_rem;
    const bool sm61_dp4a_active = E && E->cfg.card.cc_major == 6 && (dense::gemv2_sm61_dp4a_flag() != 0);
    if (s2_gemv_t16_on && !sm61_dp4a_active && R == 16 && sub == d_sub && sc.diag_s1 == 0) {
      const auto& svec = *active_segs;
      size_t i = 0;
      bool any_t16 = false;
      while (i < svec.size()) {
        const size_t i0 = i;
        GemvArgs a{};
        a.nseg = 0;
        a.ncols = svec[i].w->ncols;
        const uint32_t t = svec[i].w->type;
        while (i < svec.size() && a.nseg < 3 && svec[i].w->type == t && svec[i].w->ncols == a.ncols) {
          GemvSeg& g = a.seg[a.nseg++];
          g.w = svec[i].w->d;
          g.row_bytes = svec[i].w->row_bytes;
          g.rows = svec[i].w->nrows;
          g.y = svec[i].y;
          g.ldy = svec[i].ldy;
          g.epi = svec[i].epi;
          a.total_rows += g.rows;
          ++i;
        }
        const kern::Entry* e = E->need("gemv", t, kGemvRows);
        if (dense::gemv2_t16_supported(static_cast<int>(t), a.ncols) && e && e->impl == "dense2") {
          a.x = x;
          a.ldx = ldx;
          a.hdr = d_hdr;
          a.rows = 16;
          dense::launch_gemv2_t16(static_cast<int>(t), a, st);
          ck();
          any_t16 = true;
        } else {
          for (size_t k = i0; k < i; ++k) t16_rem.push_back(svec[k]);
        }
      }
      if (any_t16) {
        if (t16_rem.empty()) {
          apply_lora();
          return;
        }
        active_segs = &t16_rem;
      }
    }
    for (int c0 = 0; c0 < R; c0 += kGemvRows) {
      const int rows = std::min(kGemvRows, R - c0);
      size_t i = 0;
      while (i < active_segs->size()) {
        const auto& svec = *active_segs;
        GemvArgs a{};
        a.nseg = 0;
        a.ncols = svec[i].w->ncols;
        const uint32_t t = svec[i].w->type;
        while (i < svec.size() && a.nseg < 3 && svec[i].w->type == t && svec[i].w->ncols == a.ncols) {
          GemvSeg& g = a.seg[a.nseg++];
          g.w = svec[i].w->d;
          g.row_bytes = svec[i].w->row_bytes;
          g.rows = svec[i].w->nrows;
          g.y = svec[i].y + static_cast<int64_t>(c0) * svec[i].ldy;
          g.ldy = svec[i].ldy;
          g.epi = svec[i].epi;
          a.total_rows += g.rows;
          ++i;
        }
        a.x = x + static_cast<int64_t>(c0) * ldx;
        a.ldx = ldx;
        a.hdr = sub + c0 / kGemvRows;
        a.rows = rows;
        // the registry's family for this (format, R) - S1's kernel or the dense track's gemv2 - with the engine's rule:
        // a shape gemv2 does not serve keeps S1's kernel (Engine::Impl::gemv), so S2 windows and the engine's decode
        // run the same GEMV family in a mode
        const kern::Entry* e = E->need("gemv", t, rows);
        const bool own = e->launcher && !(e->impl == "dense2" && !dense::gemv2_supported(static_cast<int>(t), a.ncols));
        // floor-dense G-1a: VX_TC2_EXT=1 sends bucket-4 GDN GEMVs of Q5_K / Q4_K / IQ4_XS to TC2 (dense_tc2x.cuh);
        // excluded when mode != Default or require_batch_invariance (reproducible / exact)
        if (E->cfg.sel.mode == kern::Mode::Default && !E->cfg.sel.require_batch_invariance &&
            dense::hc_tc::try_launch_f16_or_q8_tc(static_cast<int>(t), a, rows, st)) { ck(); continue; }
        if (allow_l1x && E->cfg.sel.mode == kern::Mode::Default && !E->cfg.sel.require_batch_invariance && sc.diag_s1 == 0 &&
            dense::p15::l1x_try_launch(static_cast<int>(t), a, rows, st)) { ck(); continue; }
        if (E->cfg.sel.mode == kern::Mode::Default && !E->cfg.sel.require_batch_invariance &&
            dense::tc2x::tx_dispatch(static_cast<int>(t), a, rows, dense::EpStore{}, st)) { ck(); continue; }
        if (own) reinterpret_cast<gpu::Engine::Impl::GemvLaunch>(e->launcher)(static_cast<int>(t), a, rows, st);
        else launch_gemv(static_cast<int>(t), a, st);
      }
    }
    apply_lora();
  }
  // merge only the original main-QSA Q6 K/V gemv2 calls, preserving their per-segment shape and registry choice.
  // Every false path is launch-free and falls through to the original gemv() calls below.
  bool try_h7_q6_kv(const gpu::W& k, const gpu::W& v, int R) {
    const bool disable_dp4a = E && (E->cfg.sel.mode != kern::Mode::Default || E->cfg.sel.require_batch_invariance);
    dense::ScopedSm61Dp4aDisable sm61_guard(disable_dp4a);
    kern::fitq_k::ScopedDenseDp4aDisable fitq_dp4a_guard(disable_dp4a);
    if (!h7_q6_kv || k.lora_slot >= 0 || v.lora_slot >= 0 || (!floor_capture && !(attached_steps && vx_s7_opt_on())) ||
        ((attached_steps || pipeline) && !vx_s7_opt_on()) || attn_mtp || sc.diag_s1 != 0 ||
        R < 1 || R > 4 || D.H != 2560 || D.kv_heads * D.hd != 512 ||
        k.type != T_Q6_K || v.type != T_Q6_K || k.ncols != 2560 || v.ncols != 2560 ||
        k.nrows != 512 || v.nrows != 512 || k.row_bytes != 2100 || v.row_bytes != 2100) return false;
    // need() preserves the original mode/opt-in rejection and the existing registry-use report.
    // The two tensors have identical type/R here, hence the same original registry entry.
    const kern::Entry* e = E->need("gemv", k.type, R);
    if (!e->launcher) return false;
    const auto fn = reinterpret_cast<gpu::Engine::Impl::GemvLaunch>(e->launcher);
    if (fn != &dense::launch_gemv2 && fn != &dense::launch_tc2_dispatch) return false;
    if (E->cfg.sel.mode == kern::Mode::Default && !E->cfg.sel.require_batch_invariance &&
        (dense::tc2x::tx_on() || dense::tc2x::l2_txq_on()) &&
        (dense::tc2x::tx_winner(static_cast<int>(k.type), k.ncols, k.nrows, R) ||
         dense::tc2x::tx_winner(static_cast<int>(v.type), v.ncols, v.nrows, R))) return false;
    if (fn == &dense::launch_tc2_dispatch &&
        (dense::tc2_dispatch_winner(static_cast<int>(k.type), k.ncols, k.nrows, R) ||
         dense::tc2_dispatch_winner(static_cast<int>(v.type), v.ncols, v.nrows, R))) return false;
    GemvArgs ka{}, va{};
    ka.seg[0] = {k.d, k.row_bytes, k.nrows, kb, 512, EPI_NONE};
    va.seg[0] = {v.d, v.row_bytes, v.nrows, vb, 512, EPI_NONE};
    for (GemvArgs* a : {&ka, &va}) {
      a->nseg = 1; a->total_rows = 512; a->ncols = 2560;
      a->x = mixed; a->ldx = D.H; a->hdr = d_sub; a->rows = R;
    }
    if (!dense::h7::launch_q6_kv_ks4(static_cast<int>(k.type), ka, static_cast<int>(v.type), va, R, st)) return false;
    ck();
    if (floor_capture) ++floor_capture->h7_kv_pairs;
    return true;
  }
  // the dense track's GEMV with a fused epilogue (Engine::Impl::gemv with Fuse::Inject / Fuse::Combine) on S2's buffers
  void gemv_ep(const gpu::W& w, float* y, const float* x, int ldx, int R, bool combine, float* hyp = nullptr) {
    const bool disable_dp4a = E && (E->cfg.sel.mode != kern::Mode::Default || E->cfg.sel.require_batch_invariance);
    dense::ScopedSm61Dp4aDisable sm61_guard(disable_dp4a);
    kern::fitq_k::ScopedDenseDp4aDisable fitq_dp4a_guard(disable_dp4a);
    float* dst_hyp = hyp ? hyp : hyper;
    static const bool s2_gemv_t16_ep_on = [] {
      const char* env = std::getenv("VX_GEMV_T16");
      return env && *env && std::atoi(env) != 0;
    }();
    const bool sm61_dp4a_active = E && E->cfg.card.cc_major == 6 && (dense::gemv2_sm61_dp4a_flag() != 0);
    if (!combine && R >= 9 && R <= 16 && sc.diag_s1 == 0 &&
        E && E->cfg.sel.mode == kern::Mode::Default && !E->cfg.sel.require_batch_invariance) {
      GemvArgs a{};
      a.nseg = 1;
      a.ncols = w.ncols;
      a.seg[0] = {w.d, w.row_bytes, w.nrows, y, D.H, EPI_NONE};
      a.total_rows = w.nrows;
      a.x = x;
      a.ldx = ldx;
      a.hdr = d_hdr;
      a.rows = R;
      if (dense::tc2_16816::try_launch_r16(static_cast<int>(w.type), a, R,
                                           dense::EpInject{dst_hyp, inj, D.H, D.HCH, D.HC}, st)) {
        ck();
        return;
      }
    }
    if (s2_gemv_t16_ep_on && !sm61_dp4a_active && R == 16 && dense::gemv2_t16_supported(static_cast<int>(w.type), w.ncols)) {
      GemvArgs a{};
      a.nseg = 1;
      a.ncols = w.ncols;
      a.seg[0] = {w.d, w.row_bytes, w.nrows, y, D.H, EPI_NONE};
      a.total_rows = w.nrows;
      a.x = x;
      a.ldx = ldx;
      a.hdr = d_hdr;
      a.rows = 16;
      if (combine) {
        dense::launch_gemv2_t16_ep(
            static_cast<int>(w.type), a,
            dense::EpCombine{dst_hyp, inj, dbuf, wts, sg, D.H, D.HCH, D.HC, D.n_used}, st);
      } else {
        dense::launch_gemv2_t16_ep(
            static_cast<int>(w.type), a,
            dense::EpInject{dst_hyp, inj, D.H, D.HCH, D.HC}, st);
      }
      ck();
      return;
    }
    for (int c0 = 0; c0 < R; c0 += kGemvRows) {
      const int rc = std::min(kGemvRows, R - c0);
      const int64_t q = c0;
      GemvArgs a{};
      a.nseg = 1;
      a.ncols = w.ncols;
      a.seg[0] = {w.d, w.row_bytes, w.nrows, y + q * D.H, D.H, EPI_NONE};
      a.total_rows = w.nrows;
      a.x = x + q * ldx, a.ldx = ldx, a.hdr = d_sub + c0 / kGemvRows, a.rows = rc;
      if (combine)
        dense::launch_gemv2_ep(static_cast<int>(w.type), a, rc,
                               dense::EpCombine{dst_hyp + q * D.HCH, inj + q * D.HC, dbuf + q * D.n_used * D.H, wts + q * D.n_used, sg + q, D.H, D.HCH,
                                                D.HC, D.n_used},
                               st);
      else {
        const kern::Entry* e = E->pick("gemv_inject", w.type, rc);
        const dense::EpInject ep{dst_hyp + q * D.HCH, inj + q * D.HC, D.H, D.HCH, D.HC};
        if (E->cfg.sel.mode == kern::Mode::Default && !E->cfg.sel.require_batch_invariance &&
            dense::tc2x::tx_dispatch(static_cast<int>(w.type), a, rc, ep, st)) {
        } else if (e && e->impl == dense::kTc2Impl) {  // floor-dense G-1a hook above (VX_TC2_EXT)
          dense::launch_tc2_dispatch_ep(static_cast<int>(w.type), a, rc, ep, st);
        } else {
          dense::launch_gemv2_ep(static_cast<int>(w.type), a, rc, ep, st);
        }
      }
      ck();
    }
  }
  bool fuse_inject(const gpu::W& w, int R) const { return E->fusable(gpu::Engine::Impl::Fuse::Inject, w, R); }
  bool fuse_combine(const gpu::W& w, int R) const { return E->fusable(gpu::Engine::Impl::Fuse::Combine, w, R); }
  // the routed experts over the window's GPU cells with the registry's family (Engine::Impl::launch_experts)
  // cells: S3 pull_async's pulled cells (cell_ptr_pull), else cell_ptr
  void experts(const gpu::LayerW& w, int R, int C, const uint64_t* cells = nullptr, bool skip_prep = false) {
    const uint64_t* cp = cells ? cells : cell_ptr;
    Dims de = D;
    if (w.exp_ff > 0) de.ff = w.exp_ff;
    // int8-activation (q8_1) experts where they serve and the registry allows them (hc3_expert: default mode only,
    // not the reproducible / exact modes; --disable hc3_expert/hc3)
    const int layer = &w >= E->L.data() && &w < E->L.data() + E->L.size() ? (E->lb + static_cast<int>(&w - E->L.data())) : -1;
    // NL3/NL4 gate / up (types 51-54): hc3's gulop_g3/g4 only, on the hc3_expert grade (default mode; see launch_experts)
    const bool nl3 = kern::lane::is_nl3(static_cast<int>(w.t_gu)) || kern::lane::is_nl4(static_cast<int>(w.t_gu));
    const int rb = std::min(R, kGemvRows);
    if (hc3_sc[0].groups && E->pick("hc3_expert", kAnyFormat, rb) &&
        (nl3 || E->need("expert_gate_up", static_cast<uint32_t>(kern::lane::base(static_cast<int>(w.t_gu))), rb)->impl == "dense2") &&
        kern::hc3::serves(static_cast<int>(w.t_gu), de, C, layer)) {
      const auto* dn_e = E->need("expert_down", w.t_down, rb);
      const bool all_vram = (s3 && s3->all_vram_static()) || (E && E->n_ram == 0);
      if (dense::expert_down2_supported(static_cast<int>(w.t_down), de, w.down_row) && dn_e->impl == "dense2") {
        E->hc3_active = true;
        if (E->cfg.sel.mode != kern::Mode::Exact) E->record_lossy("hc3-int8");
        kern::hc3::launch(static_cast<int>(w.t_gu), static_cast<int>(w.t_down), d_hdr, cp, w.slab_gu, w.down_row, mixed, de, hbuf, dbuf, C,
                          hc3_sc[cells ? 1 : 0], st, layer, all_vram, skip_prep, &s2_canon[cells ? 1 : 0]);
        ck();
        return;
      }
      if (gpu::Engine::Impl::launch_hc3_gu_to_hbuf(static_cast<int>(w.t_gu), d_hdr, cp, w.slab_gu, w.down_row, mixed, de, hbuf, C,
                                                   hc3_sc[cells ? 1 : 0], st, layer, all_vram)) {
        E->hc3_active = true;
        if (E->cfg.sel.mode != kern::Mode::Exact) E->record_lossy("hc3-int8");
        ck();
        launch_expert_down(static_cast<int>(w.t_down), d_hdr, cp, w.slab_gu, w.down_row, hbuf, de, dbuf, C, st);
        ck();
        return;
      }
    }
    if (dense::expert_gate_up2_supported(static_cast<int>(w.t_gu), de, w.slab_gu) &&
        E->need("expert_gate_up", static_cast<uint32_t>(kern::lane::base(static_cast<int>(w.t_gu))), rb)->impl == "dense2")
      dense::launch_expert_gate_up2(static_cast<int>(w.t_gu), d_hdr, cp, w.slab_gu, mixed, de, hbuf, C, st, &s2_canon[cells ? 1 : 0]);
    else {
      (void)E->need("expert_gate_up", static_cast<uint32_t>(kern::lane::base(static_cast<int>(w.t_gu))), rb);
      launch_expert_gate_up(static_cast<int>(w.t_gu), d_hdr, cp, w.slab_gu, mixed, de, hbuf, C, st, &s2_canon[cells ? 1 : 0]);
    }
    ck();
    if (dense::expert_down2_supported(static_cast<int>(w.t_down), de, w.down_row) &&
        E->need("expert_down", w.t_down, rb)->impl == "dense2")
      dense::launch_expert_down2(static_cast<int>(w.t_down), d_hdr, cp, w.slab_gu, w.down_row, hbuf, de, dbuf, C, st);
    else {
      (void)E->need("expert_down", w.t_down, rb);
      launch_expert_down(static_cast<int>(w.t_down), d_hdr, cp, w.slab_gu, w.down_row, hbuf, de, dbuf, C, st);
    }
    ck();
  }
  // the launches of f on stream s (gemv / experts launch on st)
  template <class F>
  void on_stream(cudaStream_t s, F&& f) {
    struct Back { cudaStream_t& st; cudaStream_t keep; ~Back() { st = keep; } } back{st, st};
    // floor-dense R2-6 prototype (VX_SIDE_TC2_CAP=k): TC2 launches on the side stream keep <= k resident blocks per SM
    struct Cap { int keep; ~Cap() { dense::tc2_bps_cap_tls() = keep; } } cap{dense::tc2_bps_cap_tls()};
    if (s == sh_st && cap_bucket <= 4) dense::tc2_bps_cap_tls() = side_tc2_cap();  // v2: T 8 loses (z NP 2 slows)
    st = s;
    f();
  }
  int cap_bucket = 0;  // the bucket being enqueued (enqueue_main / enqueue_mtp), for the side TC2 cap
  static int side_tc2_cap() {
    static const int v = [] { const char* e = std::getenv("VX_SIDE_TC2_CAP"); return e ? std::atoi(e) : 1; }();
    return v;
  }
  void ck() { VX_CK(cudaGetLastError()); }
  dim3 grid_h(int R) const { return dim3(static_cast<unsigned>((D.H + 255) / 256), static_cast<unsigned>(R)); }
  // HC mix as Engine::Impl::hc_mix: the dense track's fused down (norm folded) + up-mix when the registry grades it for
  // these weights (then mw is not written), else S1's chain - so S2's rows take the engine decode's arithmetic
  bool h6_shape(const gpu::HcW& h, int R) const {
    static const int env_h6r8 = [] {
      const char* s = std::getenv("VX_H6_R8");
      return s ? (s[0] != '0' ? 1 : 0) : -1;
    }();
    const bool h6_r8 = env_h6r8 >= 0 ? (env_h6r8 != 0) : (E && E->cfg.sel.mode == Mode::Default && !E->cfg.sel.require_batch_invariance);
    return h6_u_on && h6_sums && (floor_capture || (attached_steps && vx_s7_opt_on())) &&
           ((!attached_steps && !pipeline) || (attached_steps && vx_s7_opt_on())) && !attn_mtp && sc.diag_s1 == 0 &&
           R >= 1 && R <= (h6_r8 ? kGemvRows : 4) && dense::h6u::supported(true, D) && dense::hc_norm2_slice_on() &&
           h.has_inject && h.norm && h.down.type == T_Q8_0 && h.down.ncols == D.HCH && h.down.nrows == 320 &&
           h.inject.type == T_BF16 && h.inject.ncols == D.HCH && h.inject.nrows == 4 &&
           h.up.type == T_Q8_0 && h.up.ncols == 320 && h.up.nrows == D.HCH && E->hc_fused(h, R) &&
           E->reg.find("hc_combine_u", T_Q8_0, R, E->cfg.card, E->cfg.sel) != nullptr;
  }
  bool try_h6_combine(int l, int R) {
    h6_offer = nullptr;
    // Only a nonfused combine followed by the next layer's HC-attn: PLE is an intervening hyper writer.
    // Last-layer/head, fused EpCombine, MTP, attached/pipeline and every other shape retain original kernels.
    if (l < 0 || l + 1 >= static_cast<int>(E->L.size()) || l + 1 == E->ple_layer) return false;
    const auto& h = E->L[static_cast<size_t>(l + 1)].hc_attn;
    if (!h6_shape(h, R)) return false;
    (void)E->need("hc_combine_u", T_Q8_0, R);  // original selection-use report, after admission above
    if (R == 2)
      dense::h6u::combine_u_lane_t2<<<grid_h(R), 256, 0, st>>>(d_hdr, dbuf, wts, sg, ds, inj, D, hyper,
                                                            h.norm, normed, h6_sums, kH6Capacity);
    else
      dense::h6u::combine_u<<<grid_h(R), 256, 0, st>>>(d_hdr, dbuf, wts, sg, ds, inj, D, hyper,
                                                    h.norm, normed, h6_sums, kH6Capacity);
    ck();
    h6_offer = &h; h6_offer_norm = h.norm; h6_offer_rows = R; h6_offer_epoch = h6_capture_epoch;
    return true;
  }
  bool take_h6_offer(const gpu::HcW& h, int R, float* hyp) {
    const bool use = h6_offer == &h && h6_offer_norm == h.norm && h6_offer_rows == R &&
                     h6_offer_epoch == h6_capture_epoch && hyp == hyper && h6_shape(h, R);
    h6_offer = nullptr;  // single use, including mismatch; never carried to a later HC call
    return use;
  }
  bool s2_hc_prenormed = false;
  bool s2_hc_q8s_will_run(const gpu::HcW& h) const {
    if (!E || (E->tp_dense_active && E->tp_shard_hc)) return false;
    if (h.down.lora_slot >= 0 || h.up.lora_slot >= 0 || (h.has_inject && h.inject.lora_slot >= 0)) return false;
    return h.down.hc_q8s && h.up.hc_q8s && h.norm &&
           dense::p15::hc_q8s_supported(h.down.ncols, h.down.nrows, h.up.ncols, h.up.nrows, D.H, D.HC,
                                        h.has_inject, static_cast<int>(h.inject.type), h.inject.ncols, h.inject.nrows);
  }
  bool s2_hc_tc_will_run(const gpu::HcW& h, int R) const {
    if (!E || (E->tp_dense_active && E->tp_shard_hc)) return false;
    if (E->cfg.sel.mode != kern::Mode::Default || E->cfg.sel.require_batch_invariance || sc.diag_s1 != 0) return false;
    if (!dense::hc_tc::hc_tc_fp16_on() || !E->hc_fused(h, R) || !h.norm) return false;
    const uint32_t ht = h.down.type, it = h.has_inject ? h.inject.type : ht;
    return dense::hc_tc::hc_tc_supported(static_cast<int>(ht), static_cast<int>(h.up.type),
                                         static_cast<int>(it), h.has_inject, h.down.ncols, h.down.nrows, D.H, D.HC, R);
  }
  void hc_mix(const gpu::HcW& h, int R, float* hyp, int sync_base = -1) {
    if (h.down.nrows > t320_stride)
      fail("spec: HC down rows {} exceeds t320 capacity {}", h.down.nrows, t320_stride);
    const bool pre_normed = s2_hc_prenormed;
    s2_hc_prenormed = false;
    if (s2_hc_q8s_will_run(h)) {
      h6_offer = nullptr;
#if defined(CX_ARCH_PACK_AMPERE)
      const bool all_vram = (s3 && s3->all_vram_static()) || (E && E->n_ram == 0);
      const bool r5_coop = all_vram && E && !E->tp_dense_active &&
                           E->cfg.sel.mode == kern::Mode::Default && !E->cfg.sel.require_batch_invariance &&
                           sc.diag_s1 == 0;
      if (R == 1 && r5_coop) {
        const int slot = dense::tc2_slot(st);
        vx::arch::ampere::r5::R5HcDesc desc{};
        desc.wdn_q8s = h.down.d;
        desc.wup_q8s = h.up.d;
        desc.winj = h.has_inject ? h.inject.d : nullptr;
        desc.norm = h.norm;
        desc.inj_rb = h.has_inject ? h.inject.row_bytes : 0;
        desc.inj_type = h.has_inject ? static_cast<int>(h.inject.type) : T_F16;
        desc.has_inject = h.has_inject ? 1 : 0;
        const float* leg_ss4 = pre_normed ? dense::p15::hc_q8s_ss4_ptr(slot) : nullptr;
        if (vx::arch::ampere::r5::try_launch_hc_q8s_r1_mega(
                d_hdr, D.H, slot, D.eps, pre_normed, leg_ss4,
                desc, hyp, normed, t320, inj, mixed, st, true, 75)) {
          ck();
          return;
        }
      }
      dense::p15::launch_hc_q8s(
          d_hdr, R, h.down.d, h.up.d,
          h.has_inject ? h.inject.d : nullptr, h.has_inject ? static_cast<int>(h.inject.type) : T_F16,
          h.has_inject ? h.inject.row_bytes : 0, h.has_inject,
          h.norm, D.eps, hyp, D.HCH, normed, t320, h.down.nrows, inj, mixed, pre_normed, st, D.H);
#else
      dense::p15::launch_hc_q8s(
          d_hdr, R, h.down.d, h.up.d,
          h.has_inject ? h.inject.d : nullptr, h.has_inject ? static_cast<int>(h.inject.type) : T_F16,
          h.has_inject ? h.inject.row_bytes : 0, h.has_inject,
          h.norm, D.eps, hyp, D.HCH, normed, t320, h.down.nrows, inj, mixed, pre_normed, st, D.H);
#endif
      ck();
      return;
    }
    if (sync_base >= 0 && E && E->tp_dense_active && E->tp_shard_hc) {
      h6_offer = nullptr;
      hc_norm_shard_kernel<<<dim3(E->tp_hc_local, R), 256, 0, st>>>(d_hdr, hyp, h.norm, D, E->tp_hc_s0, E->tp_hc_local, normed);
      ck();
      const int in_cols = E->tp_hc_local * D.H;
      std::vector<Seg> s{{&h.down, t320, h.down.nrows, EPI_NONE}};
      if (h.has_inject) s.push_back({&h.inject, inj, D.HC, EPI_NONE});
      gemv(s, normed, in_cols, R, d_sub);
      gpu::s7track::tp_push_allreduce_hc_down(*E, d_hdr, sync_base, R, t320, h.down.nrows,
                                              h.has_inject ? inj : nullptr, h.has_inject ? 1 : 0, st);
      gemv({{&h.up, mw, in_cols, EPI_NONE}}, t320, h.down.nrows, R, d_sub);
      gpu::s7track::tp_push_allreduce_hc_mix(*E, d_hdr, sync_base + 1, R, mw, normed, E->tp_hc_local, mixed, st);
      return;
    }
    const bool h6_use = take_h6_offer(h, R, hyp);
    if (E->hc_fused(h, R)) {
      const uint32_t ht = h.down.type, it = h.has_inject ? h.inject.type : ht;
      const bool hc_tc_mode = E->cfg.sel.mode == kern::Mode::Default && !E->cfg.sel.require_batch_invariance && sc.diag_s1 == 0;
      if (R > kGemvRows && hc_tc_mode &&
          dense::hc_tc::hc_tc_supported(static_cast<int>(ht), static_cast<int>(h.up.type),
                                        static_cast<int>(it), h.has_inject, h.down.ncols, h.down.nrows, D.H, D.HC, R)) {
        GemvArgs a{};
        a.nseg = 0;
        a.ncols = h.down.ncols;
        a.seg[a.nseg++] = {h.down.d, h.down.row_bytes, h.down.nrows, t320, h.down.nrows, EPI_SILU_DIV4};
        if (h.has_inject) a.seg[a.nseg++] = {h.inject.d, h.inject.row_bytes, h.inject.nrows, inj, D.HC, EPI_2SIGMOID_DIV4};
        a.total_rows = h.down.nrows + (h.has_inject ? h.inject.nrows : 0);
        a.x = hyp, a.ldx = D.HCH, a.hdr = d_hdr, a.rows = R;
        dense::hc_tc::launch_hc_tc(a, h.up.d, h.up.row_bytes, h.norm, D.eps, D.H,
                                   rr, normed, D.HCH, t320, h.down.nrows, mixed, R, st, false);
        ck();
        return;
      }
      for (int c0 = 0; c0 < R; c0 += kGemvRows) {
        const int rc = std::min(kGemvRows, R - c0);
        const exec::WindowHeader* hh = d_sub + c0 / kGemvRows;
        const int64_t q = c0;
        GemvArgs a{};
        a.nseg = 0;
        a.ncols = h.down.ncols;
        a.seg[a.nseg++] = {h.down.d, h.down.row_bytes, h.down.nrows, t320 + q * h.down.nrows, h.down.nrows, EPI_SILU_DIV4};
        if (h.has_inject) a.seg[a.nseg++] = {h.inject.d, h.inject.row_bytes, h.inject.nrows, inj + q * D.HC, D.HC, EPI_2SIGMOID_DIV4};
        a.total_rows = h.down.nrows + (h.has_inject ? h.inject.nrows : 0);
        a.x = hyp + q * D.HCH, a.ldx = D.HCH, a.hdr = hh, a.rows = rc;
        if (!h6_use && hc_tc_mode && dense::hc_tc::hc_tc_supported(static_cast<int>(ht), static_cast<int>(h.up.type),
                static_cast<int>(it), h.has_inject, h.down.ncols, h.down.nrows, D.H, D.HC, rc)) {
          dense::hc_tc::launch_hc_tc(a, h.up.d, h.up.row_bytes, h.norm, D.eps, D.H,
                                     rr + q * D.HC, normed + q * D.HCH, D.HCH,
                                     t320 + q * h.down.nrows, h.down.nrows, mixed + q * D.H, rc, st,
                                     pre_normed && c0 == 0 && R <= kGemvRows);
          ck();
          continue;
        }
        int n2s_t = 0;
        if (h6_use) {  // eligibility is R<=kGemvRows, hence exactly one chunk with q==0
          const int blocks = (a.total_rows + 1) / 2;
          if (D.H == 2048) {
            if (rc == 1) dense::h6u::down_u<1, 2, false, 2048><<<blocks, 256, 0, st>>>(a, normed, h6_sums, kH6Capacity, D.eps, D.H, rr);
            else if (rc == 2) dense::h6u::down_u<2, 2, true, 2048><<<blocks, 256, 0, st>>>(a, normed, h6_sums, kH6Capacity, D.eps, D.H, rr);
            else if (rc == 3) dense::h6u::down_u<3, 2, false, 2048><<<blocks, 256, 0, st>>>(a, normed, h6_sums, kH6Capacity, D.eps, D.H, rr);
            else if (rc == 4) dense::h6u::down_u<4, 2, false, 2048><<<blocks, 256, 0, st>>>(a, normed, h6_sums, kH6Capacity, D.eps, D.H, rr);
            else dense::h6u::down_u<8, 2, false, 2048><<<blocks, 256, 0, st>>>(a, normed, h6_sums, kH6Capacity, D.eps, D.H, rr);
          } else {
            if (rc == 1) dense::h6u::down_u<1, 2, false, 2560><<<blocks, 256, 0, st>>>(a, normed, h6_sums, kH6Capacity, D.eps, D.H, rr);
            else if (rc == 2) dense::h6u::down_u<2, 2, true, 2560><<<blocks, 256, 0, st>>>(a, normed, h6_sums, kH6Capacity, D.eps, D.H, rr);
            else if (rc == 3) dense::h6u::down_u<3, 2, false, 2560><<<blocks, 256, 0, st>>>(a, normed, h6_sums, kH6Capacity, D.eps, D.H, rr);
            else if (rc == 4) dense::h6u::down_u<4, 2, false, 2560><<<blocks, 256, 0, st>>>(a, normed, h6_sums, kH6Capacity, D.eps, D.H, rr);
            else dense::h6u::down_u<8, 2, false, 2560><<<blocks, 256, 0, st>>>(a, normed, h6_sums, kH6Capacity, D.eps, D.H, rr);
          }
          ck();
          if (floor_capture) ++floor_capture->h6_u_pairs[std::min(rc, 4) - 1];
        } else {
          n2s_t = dense::launch_hc_down2_t(static_cast<int>(ht), static_cast<int>(it), a, h.norm, D.eps, D.H, rr + q * D.HC, rc, st,
                                         normed + q * D.HCH, D.HCH);
          ck();
        }
        if (floor_capture && n2s_t) {
          const int b = n2s_t == 1 ? 0 : n2s_t == 2 ? 1 : n2s_t == 3 ? 2 : n2s_t == 4 ? 3 : 4;
          ++floor_capture->h5_norm2s_nodes[b];
        }
        const bool h8_ok = h8_m6_on && (floor_capture || (attached_steps && vx_s7_opt_on())) &&
                           ((!attached_steps && !pipeline) || (attached_steps && vx_s7_opt_on())) && !attn_mtp && sc.diag_s1 == 0 &&
                           (h8_all_t_on ? (rc >= 1 && rc <= kGemvRows) : (rc >= 1 && rc <= 4)) &&
                           D.H == 2560 && D.HC == 4 && ht == T_Q8_0 && h.up.type == T_Q8_0 &&
                           h.up.ncols == 320 && h.up.nrows == D.HCH && h.down.nrows == 320 && h.norm &&
                           (h8_m6_on || dense::hc_up_direct_on()) && dense::hc_up_q8d_supported(h.up.ncols, h.up.row_bytes) &&
                           E->reg.find("hc_up_m6", T_Q8_0, rc, E->cfg.card, E->cfg.sel) != nullptr;
        if (h8_ok && h.up.hc_up_positive) {
          (void)E->need("hc_up_m6", T_Q8_0, rc);  // original registry selection-use report
          const size_t smem = dense::hc_up_q8d_smem(rc <= 4 ? rc : 8, h.up.ncols);
          const int blocks = (D.H + 7) / 8;
          if (rc == 1)
            dense::h8m6::upm6_kernel<1, 8><<<blocks, 256, smem, st>>>(hh, rc, h.up.d, h.up.row_bytes, h.up.ncols,
                t320 + q * h.down.nrows, h.down.nrows, hyp + q * D.HCH, rr + q * D.HC, h.norm, D.H, mixed + q * D.H);
          else if (rc == 2)
            dense::h8m6::upm6_kernel<2, 8><<<blocks, 256, smem, st>>>(hh, rc, h.up.d, h.up.row_bytes, h.up.ncols,
                t320 + q * h.down.nrows, h.down.nrows, hyp + q * D.HCH, rr + q * D.HC, h.norm, D.H, mixed + q * D.H);
          else if (rc == 3)
            dense::h8m6::upm6_kernel<3, 8><<<blocks, 256, smem, st>>>(hh, rc, h.up.d, h.up.row_bytes, h.up.ncols,
                t320 + q * h.down.nrows, h.down.nrows, hyp + q * D.HCH, rr + q * D.HC, h.norm, D.H, mixed + q * D.H);
          else if (rc == 4)
            dense::h8m6::upm6_kernel<4, 8><<<blocks, 256, smem, st>>>(hh, rc, h.up.d, h.up.row_bytes, h.up.ncols,
                t320 + q * h.down.nrows, h.down.nrows, hyp + q * D.HCH, rr + q * D.HC, h.norm, D.H, mixed + q * D.H);
          else
            dense::h8m6::upm6_kernel<8, 8><<<blocks, 256, smem, st>>>(hh, rc, h.up.d, h.up.row_bytes, h.up.ncols,
                t320 + q * h.down.nrows, h.down.nrows, hyp + q * D.HCH, rr + q * D.HC, h.norm, D.H, mixed + q * D.H);
          if (floor_capture) {
            ++floor_capture->h8_m6_nodes[std::min(rc, 4) - 1];
            if (rc == 4) ++floor_capture->h8_t4_nodes;
          }
        } else {
          if (h8_ok && floor_capture) ++floor_capture->h8_t4_contract_fallback;
          dense::launch_hc_up_mix2_t(static_cast<int>(ht), hh, rc, h.up.d, h.up.row_bytes, h.up.ncols, t320 + q * h.down.nrows, h.down.nrows,
                                     hyp + q * D.HCH, rr + q * D.HC, h.norm, D.H, mixed + q * D.H, rc, st);
        }
        ck();
      }
      return;
    }
    hc_norm_kernel<<<dim3(D.HC, R), 256, 0, st>>>(d_hdr, hyp, h.norm, D, normed);
    ck();
    std::vector<Seg> s{{&h.down, t320, h.down.nrows, EPI_SILU_DIV4}};
    if (h.has_inject) s.push_back({&h.inject, inj, D.HC, EPI_2SIGMOID_DIV4});
    gemv(s, normed, D.HCH, R, d_sub);
    gemv({{&h.up, mw, D.HCH, EPI_NONE}}, t320, h.down.nrows, R, d_sub);
    hc_mix_kernel<<<grid_h(R), 256, 0, st>>>(d_hdr, mw, normed, D, mixed);
    ck();
  }
  int nreq_grid() const { return std::max(sc.max_req, 1); }

  // The 48-layer forward of a window of R rows (bucket); tree kernels for the request-dependent parts.
  // the registry decides what may run in this mode: S1 per-row kernels at their R range, S2 entries at R
  void need_all(int R, bool main) const {
    const int r8 = std::min(R, kGemvRows);
    if (main && s3)
      for (const char* op : {"s3_plan", "s3_pull", "s3_join", "s3_assemble", "s3_pred"}) E->need(op, kAnyFormat, R);
    E->need("kv", kv_format_of((main ? E->P : mp).kv_mode), r8);  // the KV store per (K, V) pair (S1)
    for (const char* op : {"hc_norm", "hc_mix", "qsa_select", "moe_route", "moe_combine"}) E->need(op, kAnyFormat, r8);
    for (const char* op : {"tree_qsa_prep", "tree_qsa_scores", "tree_qsa_attn", "tree_rings"}) E->need(op, kAnyFormat, R);
    if (main) {
      for (const char* op : {"gdn_out_norm", "moe_pull", "argmax"}) E->need(op, kAnyFormat, r8);
      for (const char* op : {"tree_gdn_conv", "tree_gdn_step", "tree_moe_plan", "tree_ple"}) E->need(op, kAnyFormat, R);
    } else {
      for (const char* op : {"mtp_misc", "topk_softmax"}) E->need(op, kAnyFormat, R);
    }
  }

  offload::DeviceView s3_view() const {
    offload::DeviceView v;
    v.hdr = d_hdr, v.hyper = hyper, v.mw = mw, v.mixed = mixed, v.chosen = chosen, v.wts = wts, v.cell_ptr = cell_ptr, v.dbuf = dbuf;
    // S3 request-tail groups all tree rows by their engine request; P1 rewrites the same routing buffer that experts
    // consume. These buffers outlive captured graphs; enqueue_main copies rows, then moe_s3 routes before plan on st.
    v.rows = d_rows;
    v.inj = inj, v.hyper_rw = hyper;  // tail-defer: the deferred outputs enter the streams with their source layer's weights
    v.chosen_w = chosen, v.rlog = rlog;
    v.s1_stats = s3_stats;
    // Tree windows (miss-aware pruning through S3):
    // S3's k_plan prunes with the order / gain / subtree / lambda verify() writes into the window input and d_pruned
    // (zeroed per window by main_input, read back as h_pruned). prune_n = 0 (no `@lambda`) leaves every row in: the
    // same cells as without the view. SpecConfig::s3_prune = false keeps the old unconnected view.
    if (sc.s3_prune) v.prune = offload::TreePrune{&d_thdr->prune_n, &d_thdr->prune_lambda_bytes, d_porder, d_gain, d_subtree, d_pruned};
    return v;
  }

  // Private stage boundaries for the existing Ph2 Step migration. The direct caller below still owns the
  // window: this does not register a second executor or change the graph, buffers, stream, or commit owner.
  int fuse_chain_mask() const {
    if (E && (E->cfg.sel.mode != kern::Mode::Default || E->cfg.sel.require_batch_invariance)) return 0;
    if (sc.fuse_chain >= 0x100) return sc.fuse_chain & 0xff;
    const int env_fc = [] {
      const char* s = std::getenv("VX_FUSE_CHAIN");
      if (!s || !*s) return -1;
      if (std::string(s) == "all") return 15;
      return std::max(0, std::atoi(s));
    }();
    const int v = sc.fuse_chain > 0 ? sc.fuse_chain : (env_fc >= 0 ? env_fc : 15);
    return v & 0xff;
  }

  // Late PLE defers direct-SSD PLE gather past cudaGraphLaunch so layers 0..ple_layer-1 overlap I/O.
  // Disabled on Windows WDDM (cudaGraphLaunch may block synchronously inside WDDM under memory pressure,
  // deadlocking s7_ple_wait_copy_kernel before the calling thread reaches ple_finish()) and when PLE is
  // already RAM-resident (E->ple_reader == nullptr, <5 us memcpy).
  bool s7_late_ple_on() const {
    return !wddm_driver && vx_s7_opt_on() && !s3_tier && E && E->ple_layer > 0 && E->ple_reader != nullptr && E->d_ple_tab == nullptr && h_in_dev != nullptr;
  }

  void main_input(int R) {
    h6_offer = nullptr; s2_hc_prenormed = false; ++h6_capture_epoch;
    if (s3 && !attached_steps) s3->window_begin(st);  // first node: the stage's table patches, victims and window tables (S3 Input step)
    if (attached_steps) VX_CK(cudaMemcpyAsync(E->d_in, E->h_in, vx_s7_opt_on() ? E->embd_off : E->in_bytes, cudaMemcpyHostToDevice, st));
    else {
      const size_t copy_b = s7_late_ple_on()
          ? lay.ple
          : ((E && E->ple_layer >= 0 && E->d_ple_tab != nullptr)
                 ? std::min(lay.total, lay.ple + E->ple_id_stride * static_cast<size_t>(R))
                 : lay.total);
      VX_CK(cudaMemcpyAsync(d_in, h_in, copy_b, cudaMemcpyHostToDevice, st));
    }
    const bool fuse_pruned = (fuse_chain_mask() & 8) != 0;
    if (!fuse_pruned) VX_CK(cudaMemsetAsync(d_pruned, 0, sizeof(int32_t) * R, st));
    embed_kernel<<<R, 128, 0, st>>>(d_hdr, static_cast<int>(E->embd_type), d_in + lay.embd, static_cast<int64_t>(lay.embd_stride), D, hyper,
                                    fuse_pruned ? d_pruned : nullptr);
    ck();
  }

  void main_ple(int R) {
    h6_offer = nullptr; s2_hc_prenormed = false;  // PLE changes hyper before HC; a prior U/partial is no longer valid
    if (s7_late_ple_on()) {
      s7_ple_wait_copy_kernel<<<1, 256, 0, st>>>(
          d_hdr, ple_ready_dev, h_in_dev + lay.ple, d_in + lay.ple, lay.ple_stride, ple_timeout_dev);
      ck();
    }
    if (E->d_ple_tab != nullptr) {
      ple_embed_vram_kernel<<<R, 128, 0, st>>>(d_hdr, static_cast<int>(E->ple_type), E->d_ple_tab, d_in + lay.ple,
                                               static_cast<int64_t>(E->ple_id_stride), E->ple_rows, E->ple_row_bytes, E->ple_dim, emb);
    } else {
      ple_embed_kernel<<<R, 128, 0, st>>>(d_hdr, static_cast<int>(E->ple_type), d_in + lay.ple, static_cast<int64_t>(lay.ple_stride),
                                          E->ple_rows, E->ple_row_bytes, E->ple_dim, emb);
    }
    ck();
    gemv({{&E->ple_key, keyb, D.HCH, EPI_NONE}, {&E->ple_value, valb, D.H, EPI_NONE}}, emb, D.H, R, d_sub);
    if (sc.diag_s1 & 8) {
      ple_mix_kernel<<<dim3(D.HC, R), 256, 0, st>>>(d_hdr, d_rows, E->d_slots, E->P, keyb, valb, E->ple_norm_key, E->ple_norm_query,
                                                    E->ple_norm_conv, E->ple_conv_w, E->ple_kernel, E->ple_ngram, D, hyper);
      ck();
    } else if ((fuse_chain_mask() & 4) != 0) {
      sd::tree_ple_gate_kernel<<<dim3(D.HC, R), 256, 0, st>>>(d_hdr, d_rows, d_trow, keyb, valb, E->ple_norm_key, E->ple_norm_query,
                                                              E->ple_norm_conv, D, hyper, gvn_buf, sig_buf, scr);
      ck();
      sd::tree_ple_conv_ring_kernel<<<(D.HCH + 127) / 128, 128, 0, st>>>(
          d_hdr, d_thdr, d_treq, d_rows, E->d_slots, d_trow, d_anc, E->P, valb, E->ple_norm_conv, E->ple_conv_w,
          E->ple_kernel, E->ple_ngram, D, gvn_buf, sig_buf, hyper);
      ck();
    } else {
    sd::tree_ple_gate_kernel<<<dim3(D.HC, R), 256, 0, st>>>(d_hdr, d_rows, d_trow, keyb, valb, E->ple_norm_key, E->ple_norm_query,
                                                            E->ple_norm_conv, D, hyper, gvn_buf, sig_buf, scr);
    ck();
    sd::tree_ple_conv_kernel<<<dim3(D.HC, R), 256, 0, st>>>(d_hdr, d_rows, E->d_slots, d_trow, d_anc, E->P, valb, E->ple_norm_conv,
                                                            E->ple_conv_w,
                                                            E->ple_kernel, E->ple_ngram, D, gvn_buf, sig_buf, hyper);
    ck();
    sd::tree_ple_ring_kernel<<<dim3((D.HCH + 255) / 256, nreq_grid()), 256, 0, st>>>(d_thdr, d_treq, d_rows, E->d_slots, d_trow, d_anc,
                                                                                     E->P, D, gvn_buf);
    ck();
    }
  }

  void main_hc_attn(int l, const gpu::LayerW& w, int R) {
    if (s3 && !attached_steps) s3->attn_begin(static_cast<int>(l), R, st, s3_view());
    hc_mix(w.hc_attn, R, hyper, E ? E->tp_sync_attn_hc(l) : -1);
  }

  // gdn_fork (Strata 8183c6b6 GDN stream fork, MIT (c) 2026 Niko1221 and the Strata contributors): a/b then z on sh_st beside qkv + conv + hist;
  // the recurrence waits for a/b, the output norm for z. Independent outputs of the same kernels: bits unchanged.
  bool gdn_fork_on(int R) const {
    const int b = R <= 1 ? 1 : R <= 2 ? 2 : R <= 4 ? 4 : 8;
    return (sc.gdn_fork & b) && sh_st && sc.diag_s1 == 0;
  }
  static int gdn_fork_late_mask() {
    static const int v = [] { const char* e = std::getenv("VX_GDN_FORK_LATE"); return (e && *e) ? std::atoi(e) : 15; }();
    return v;
  }
  bool gdn_fork_late(int R) const {
    const int b = R <= 1 ? 1 : R <= 2 ? 2 : R <= 4 ? 4 : 8;
    return (gdn_fork_late_mask() & b) != 0;
  }
  bool qsa_fork_on(int R) const {
    const int b = R <= 1 ? 1 : R <= 2 ? 2 : R <= 4 ? 4 : 8;
    return (sc.qsa_fork & b) && sh_st && sc.diag_s1 == 0;
  }
  bool shared_fork_on(int R) const {
    const int b = R <= 1 ? 1 : R <= 2 ? 2 : R <= 4 ? 4 : 8;
    return (sc.shared_fork & b) && sh_st && sc.diag_s1 == 0;
  }
  bool main_gdn(const gpu::LayerW& w, int R) {
    const bool fork = gdn_fork_on(R);
    if (fork && gdn_fork_late(R)) {  // GDN late fork: a / b now, z after qkv
      VX_CK(cudaEventRecord(ev_gf0, st));
      VX_CK(cudaStreamWaitEvent(sh_st, ev_gf0, 0));
      on_stream(sh_st, [&] {
        gemv({{&w.alpha, ab_a, D.v_heads, EPI_NONE}, {&w.beta, ab_b, D.v_heads, EPI_NONE}}, mixed, D.H, R, d_sub);
        VX_CK(cudaEventRecord(ev_gf_ab, sh_st));
      });
      gemv({{&w.qkv, qkvb, D.conv_dim, EPI_NONE}}, mixed, D.H, R, d_sub);
      l2s(13);
      VX_CK(cudaEventRecord(ev_gq, st));
      VX_CK(cudaStreamWaitEvent(sh_st, ev_gq, 0));
      on_stream(sh_st, [&] {
        gemv({{&w.z, zb, D.v_heads * D.vd, EPI_NONE}}, mixed, D.H, R, d_sub);
        VX_CK(cudaEventRecord(ev_gf_z, sh_st));
      });
      if (floor_capture) ++floor_capture->g5_late_layers;
    } else if (fork) {
      VX_CK(cudaEventRecord(ev_gf0, st));
      VX_CK(cudaStreamWaitEvent(sh_st, ev_gf0, 0));
      on_stream(sh_st, [&] {
        gemv({{&w.alpha, ab_a, D.v_heads, EPI_NONE}, {&w.beta, ab_b, D.v_heads, EPI_NONE}}, mixed, D.H, R, d_sub);
        VX_CK(cudaEventRecord(ev_gf_ab, sh_st));
        gemv({{&w.z, zb, D.v_heads * D.vd, EPI_NONE}}, mixed, D.H, R, d_sub);
        VX_CK(cudaEventRecord(ev_gf_z, sh_st));
      });
      gemv({{&w.qkv, qkvb, D.conv_dim, EPI_NONE}}, mixed, D.H, R, d_sub);
      l2s(13);
    } else {
      if (E && E->cfg.sel.mode != kern::Mode::Exact && w.qkv.type == w.z.type && w.qkv.ncols == D.H && w.z.ncols == D.H) {
        if (w.alpha.type == w.qkv.type && w.beta.type == w.qkv.type && w.alpha.ncols == D.H && w.beta.ncols == D.H) {
          gemv({{&w.qkv, qkvb, D.conv_dim, EPI_NONE},
                {&w.z, zb, D.v_heads * D.vd, EPI_NONE},
                {&w.alpha, ab_a, D.v_heads, EPI_NONE},
                {&w.beta, ab_b, D.v_heads, EPI_NONE}},
               mixed, D.H, R, d_sub);
          l2s(13);
        } else {
          gemv({{&w.qkv, qkvb, D.conv_dim, EPI_NONE}, {&w.z, zb, D.v_heads * D.vd, EPI_NONE}}, mixed, D.H, R, d_sub);
          l2s(13);
          gemv({{&w.alpha, ab_a, D.v_heads, EPI_NONE}, {&w.beta, ab_b, D.v_heads, EPI_NONE}}, mixed, D.H, R, d_sub);
        }
      } else {
        gemv({{&w.qkv, qkvb, D.conv_dim, EPI_NONE}}, mixed, D.H, R, d_sub);
        l2s(13);
        gemv({{&w.z, zb, D.v_heads * D.vd, EPI_NONE}}, mixed, D.H, R, d_sub);
        gemv({{&w.alpha, ab_a, D.v_heads, EPI_NONE}, {&w.beta, ab_b, D.v_heads, EPI_NONE}}, mixed, D.H, R, d_sub);
      }
    }
    l2s(3);
    sd::Scratch sc_conv = scr;
    if (gdn_state_fp16 && gdn_gx_bounce && gdn_gkv_bounce) {
      const uintptr_t gx_off = static_cast<uintptr_t>(w.gl) * static_cast<uintptr_t>(scr.n_slots) *
                               static_cast<uintptr_t>(D.conv_dim) * sizeof(float);
      const uintptr_t gkv_off = static_cast<uintptr_t>(w.gl) * static_cast<uintptr_t>(scr.n_slots) *
                                static_cast<uintptr_t>(D.conv_dim - D.k_heads * D.kd) * sizeof(float);
      sc_conv.gx = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(gdn_gx_bounce) - gx_off);
      sc_conv.gkv = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(gdn_gkv_bounce) - gkv_off);
    }
    if (sc.diag_s1 & 1) {
      gdn_conv_kernel<<<dim3(D.conv_dim / 128, R), 128, 0, st>>>(d_hdr, d_rows, E->d_slots, E->P, w.gl, qkvb, w.conv_w, D, conv_out);
      ck();
    } else if ((fuse_chain_mask() & 1) != 0 && R >= 1 && R <= 8) {
      const int gx = D.conv_dim / 128;
      if (R == 1)
        sd::tree_gdn_conv_hist_kernel<1><<<gx, 128 * 1, 0, st>>>(d_hdr, d_thdr, d_treq, d_rows, E->d_slots, d_trow, d_anc, E->P, w.gl, qkvb, w.conv_w, D, conv_out, sc_conv);
      else if (R == 2)
        sd::tree_gdn_conv_hist_kernel<2><<<gx, 128 * 2, 0, st>>>(d_hdr, d_thdr, d_treq, d_rows, E->d_slots, d_trow, d_anc, E->P, w.gl, qkvb, w.conv_w, D, conv_out, sc_conv);
      else if (R == 3)
        sd::tree_gdn_conv_hist_kernel<3><<<gx, 128 * 3, 0, st>>>(d_hdr, d_thdr, d_treq, d_rows, E->d_slots, d_trow, d_anc, E->P, w.gl, qkvb, w.conv_w, D, conv_out, sc_conv);
      else if (R == 4)
        sd::tree_gdn_conv_hist_kernel<4><<<gx, 128 * 4, 0, st>>>(d_hdr, d_thdr, d_treq, d_rows, E->d_slots, d_trow, d_anc, E->P, w.gl, qkvb, w.conv_w, D, conv_out, sc_conv);
      else
        sd::tree_gdn_conv_hist_kernel<8><<<gx, 128 * 8, 0, st>>>(d_hdr, d_thdr, d_treq, d_rows, E->d_slots, d_trow, d_anc, E->P, w.gl, qkvb, w.conv_w, D, conv_out, sc_conv);
      ck();
      if (gdn_state_fp16 && scr_gx_f16 && scr_gkv_f16) {
        pack_gdn_scratch_fp16_kernel<<<dim3(static_cast<unsigned>((D.conv_dim + 255) / 256), static_cast<unsigned>(R)), 256, 0, st>>>(
            d_hdr, d_trow, w.gl, scr.n_slots, D, gdn_gx_bounce, gdn_gkv_bounce, scr_gx_f16, scr_gkv_f16);
        ck();
      }
    } else if ([] { static const bool on = [] { const char* ev = std::getenv("VX_P14A_CONV16"); return ev && *ev && std::atoi(ev) != 0; }(); return on; }() &&
               (fuse_chain_mask() & 1) != 0 && R >= 9 && R <= 16) {
      const int gx = D.conv_dim / 128;
      sd::tree_gdn_conv_hist_16_kernel<<<gx, 1024, 0, st>>>(d_hdr, d_thdr, d_treq, d_rows, E->d_slots, d_trow, d_anc, E->P, w.gl, qkvb, w.conv_w, D, conv_out, sc_conv);
      ck();
      if (gdn_state_fp16 && scr_gx_f16 && scr_gkv_f16) {
        pack_gdn_scratch_fp16_kernel<<<dim3(static_cast<unsigned>((D.conv_dim + 255) / 256), static_cast<unsigned>(R)), 256, 0, st>>>(
            d_hdr, d_trow, w.gl, scr.n_slots, D, gdn_gx_bounce, gdn_gkv_bounce, scr_gx_f16, scr_gkv_f16);
        ck();
      }
    } else {
      sd::tree_gdn_conv_kernel<<<dim3(D.conv_dim / 128, R), 128, 0, st>>>(d_hdr, d_rows, E->d_slots, d_trow, d_anc, E->P, w.gl, qkvb,
                                                                          w.conv_w, D, conv_out, sc_conv);
      ck();
      if (gdn_state_fp16 && scr_gx_f16 && scr_gkv_f16) {
        pack_gdn_scratch_fp16_kernel<<<dim3(static_cast<unsigned>((D.conv_dim + 255) / 256), static_cast<unsigned>(R)), 256, 0, st>>>(
            d_hdr, d_trow, w.gl, scr.n_slots, D, gdn_gx_bounce, gdn_gkv_bounce, scr_gx_f16, scr_gkv_f16);
        ck();
      }
      sd::tree_gdn_hist_kernel<<<dim3((D.conv_dim + 255) / 256, nreq_grid()), 256, 0, st>>>(d_thdr, d_treq, d_rows, E->d_slots, d_trow,
                                                                                            d_anc, E->P, w.gl, qkvb, D);
      ck();
    }
    l2s(4);
    if (fork) VX_CK(cudaStreamWaitEvent(st, ev_gf_ab, 0));  // the recurrence reads a / b
    if (sc.diag_s1 & 2) {
      launch_gdn_step(R, d_hdr, d_rows, E->d_slots, E->P, w.gl, conv_out, ab_a, ab_b, w.A, w.dt, D, ob, st);
      ck();
    } else {
      sd::launch_tree_gdn_step(nreq_grid(), d_thdr, d_treq, d_rows, E->d_slots, d_trow, E->P, w.gl, conv_out, ab_a, ab_b,
                               w.A, w.dt, D, ob, scr, st);
      ck();
    }
    l2s(5);
    if (fork) VX_CK(cudaStreamWaitEvent(st, ev_gf_z, 0));  // the output norm reads z
    gdn_out_norm_kernel<<<dim3(D.v_heads, R), 128, 0, st>>>(d_hdr, ob, zb, w.ssm_norm, D, ob2);
    ck();
    l2s(6);
    const bool fused = !(E && E->tp_dense_active) && fuse_inject(w.out, R);
    if (fused) gemv_ep(w.out, ybuf, ob2, D.v_heads * D.vd, R, false);
    else gemv({{&w.out, ybuf, D.H, EPI_NONE}}, ob2, D.v_heads * D.vd, R, d_sub);
    return fused;
  }

  bool main_qsa(const gpu::LayerW& w, int R) {
    return attention(w.q, w.k, w.v, w.o, w.iq, w.ik, w.q_norm, w.k_norm, w.iq_norm, w.ik_norm, w.ql, E->P, E->d_slots, scr, R, true);
  }

  void main_inject(int layer, int R, bool fused) {
    if (E && E->tp_dense_active) {
      const gpu::HcW& next_h = E->L[static_cast<size_t>(layer)].hc_ffn;
      if (s2_hc_q8s_will_run(next_h)) {
        s2_hc_prenormed = gpu::s7track::tp_push_allreduce_inject_hcnorm(
            *E, d_hdr, E->tp_sync_inject(layer), R, ybuf, inj, hyper, next_h.norm, rr, normed, D.HCH, st, true);
        return;
      }
      if (s2_hc_tc_will_run(next_h, R)) {
        s2_hc_prenormed = gpu::s7track::tp_push_allreduce_inject_hcnorm(
            *E, d_hdr, E->tp_sync_inject(layer), R, ybuf, inj, hyper, next_h.norm, rr, normed, D.HCH, st, false);
        return;
      }
      gpu::s7track::tp_push_allreduce_inject(*E, d_hdr, E->tp_sync_inject(layer), R, ybuf, inj, hyper, st);
      return;
    }
    if (!fused) {  // the fused output projection already added the attention output into the streams
      inject_kernel<<<grid_h(R), 256, 0, st>>>(d_hdr, ybuf, inj, D, hyper);
      ck();
    }
  }

  void main_hc_ffn(int layer, const gpu::LayerW& w, int R) {
    hc_mix(w.hc_ffn, R, hyper, E ? E->tp_sync_ffn_hc(layer) : -1);
  }

  void main_moe(int l, const gpu::LayerW& w, int R) {
    const int C = R * D.n_used;
    const int fast_fp32 = E ? E->fast_fp32_math_flag() : 0;
    if (gpu::s7track::tp_ep_active(*E)) {
      static const int tp_sh_at = [] {
        const char* ev = std::getenv("VX_TP_SH_AT");
        return (ev && *ev) ? std::atoi(ev) : 0;
      }();
      const bool sh_ovl = E->tp_dense_active && sh_st && shared_fork_on(R);
      auto fork_sh = [&] {
        VX_CK(cudaEventRecord(ev_sh0, st));
        VX_CK(cudaStreamWaitEvent(sh_st, ev_sh0, 0));
        on_stream(sh_st, [&] { shared_expert(w.gate_sh, w.up_sh, w.down_sh, R); });
        VX_CK(cudaEventRecord(ev_sh1, sh_st));
      };
      if (sh_ovl && tp_sh_at == 0) fork_sh();
      const int ep_n = E->tp_ep_hi - E->tp_ep_lo;
      const int rp_gum =
          (dense::p15::fused_rp_on() && E->cfg.sel.mode == kern::Mode::Default && !E->cfg.sel.require_batch_invariance &&
           sc.diag_s1 == 0 && !w.exp_tp && E->n_ram == 0 && (ep_n > 0 && ep_n <= 512) && R >= 1 && R <= 16 &&
           hc3_sc[0].groups && E->pick("hc3_expert", kAnyFormat, std::min(R, kGemvRows)) &&
           (kern::lane::is_nl3(static_cast<int>(w.t_gu)) || kern::lane::is_nl4(static_cast<int>(w.t_gu)) ||
            E->need("expert_gate_up", static_cast<uint32_t>(kern::lane::base(static_cast<int>(w.t_gu))), std::min(R, kGemvRows))->impl == "dense2") &&
           E->need("expert_down", w.t_down, std::min(R, kGemvRows))->impl == "dense2" &&
           dense::expert_down2_supported(static_cast<int>(w.t_down), D, w.down_row))
              ? kern::hc3::fused_rp_gum(static_cast<int>(w.t_gu), static_cast<int>(w.t_down), D, C, E->lb + l, true)
              : 0;
      const bool will_fused_rp = rp_gum > 0;
      const bool inline_shg =
          will_fused_rp && w.shg.lora_slot < 0 && w.shg.nrows == 1 && w.shg.ncols == D.H &&
          kern::hc3::can_inline_shg(w.shg.d, static_cast<int>(w.shg.type), D.H);
      if (inline_shg) {
        gemv({{&w.router, rlog, D.n_expert, EPI_NONE}}, mixed, D.H, R, d_sub);
      } else {
        gemv({{&w.router, rlog, D.n_expert, EPI_NONE}, {&w.shg, shl, 1, EPI_NONE}}, mixed, D.H, R, d_sub);
      }
      l2s(9);
      if (sh_ovl && tp_sh_at == 1) fork_sh();
      bool fused_rp = false;
      if (will_fused_rp) {
        kern::hc3::launch_fused_route_prep_ep4(
            R, d_hdr, rlog, shl, l, E->d_vram_ptr, E->tp_ep_lo, ep_n,
            chosen, wts, sg, cell_ptr, E->stats, hc3_sc[0], mixed, D, st,
            vx::quant::fitq::is_fitq(static_cast<int>(w.t_gu)),
            inline_shg ? w.shg.d : nullptr, inline_shg ? static_cast<int>(w.shg.type) : T_F32, rp_gum == 2);
        ck();
        fused_rp = true;
      } else if (E->cfg.sel.mode != kern::Mode::Exact) {
        const uint32_t eb = static_cast<uint32_t>(w.blob);
        kern::dense::launch_moe_route2(
            R, d_hdr, rlog, shl, D, chosen, wts, sg, fast_fp32, st,
            l, E->d_vram_ptr, E->d_host_ptr, eb, cell_ptr, E->stats);
        ck();
      } else {
        moe_route_kernel<<<R, 512, 0, st>>>(d_hdr, rlog, shl, D, chosen, wts, sg, fast_fp32);
        ck();
        gpu::s7track::tp_ep_plan_cells(*E, d_hdr, l, chosen, cell_ptr, st);
      }
      l2s(10);
      if (sh_ovl && tp_sh_at >= 2) fork_sh();
      experts(w, R, C, nullptr, fused_rp);
      l2s(12);
      if (E->tp_dense_active) {
        if (sh_ovl) VX_CK(cudaStreamWaitEvent(st, ev_sh1, 0));
        else shared_expert(w.gate_sh, w.up_sh, w.down_sh, R);
        const int sh_sharded = (static_cast<size_t>(l) < E->tp_sh_sharded.size() && E->tp_sh_sharded[static_cast<size_t>(l)]) ? 1 : 0;
        const gpu::HcW* next_h = nullptr;
        if (l + 1 < static_cast<int>(E->L.size())) {
          if (l + 1 != E->ple_layer) next_h = &E->L[static_cast<size_t>(l + 1)].hc_attn;
        } else if (E->le == E->n_model_layers) {
          next_h = &E->hc_out;
        }
        if (next_h && s2_hc_q8s_will_run(*next_h)) {
          s2_hc_prenormed = gpu::s7track::tp_push_allreduce_moe_inject_hcnorm(
              *E, d_hdr, E->tp_sync_moe(l), R, cell_ptr, dbuf, wts, sg, ds, sh_sharded, inj, hyper,
              next_h->norm, rr, normed, D.HCH, st, true);
          return;
        }
        if (next_h && s2_hc_tc_will_run(*next_h, R)) {
          s2_hc_prenormed = gpu::s7track::tp_push_allreduce_moe_inject_hcnorm(
              *E, d_hdr, E->tp_sync_moe(l), R, cell_ptr, dbuf, wts, sg, ds, sh_sharded, inj, hyper,
              next_h->norm, rr, normed, D.HCH, st, false);
          return;
        }
        gpu::s7track::tp_push_allreduce_moe_inject(*E, d_hdr, E->tp_sync_moe(l), R, cell_ptr, dbuf, wts, sg, ds, sh_sharded, inj, hyper, st);
        return;
      }
      gpu::s7track::tp_ep_publish_partial(*E, d_hdr, l, R, cell_ptr, dbuf, wts, st);
      shared_expert(w.gate_sh, w.up_sh, w.down_sh, R);
      gpu::s7track::tp_ep_reduce_combine(*E, d_hdr, l, R, sg, ds, inj, hyper, st);
      return;
    }
    const double link_Bpus = (E->link_gbs > 0 ? E->link_gbs : 6.4) * 1e3;
    if (s3) {  // S3's Moe step on S2's buffers: prediction, routing, plan / pull, the experts, shared expert, join, combine
      moe_s3(static_cast<int>(l), w, R, C);
      return;
    }
    gemv({{&w.router, rlog, D.n_expert, EPI_NONE}, {&w.shg, shl, 1, EPI_NONE}}, mixed, D.H, R, d_sub);
    moe_route_kernel<<<R, 512, 0, st>>>(d_hdr, rlog, shl, D, chosen, wts, sg, fast_fp32);
    ck();
    if (sc.diag_s1 & 16)
      moe_plan_kernel<<<1, 512, 0, st>>>(d_hdr, d_groups, static_cast<int>(l), chosen, E->d_vram_ptr, reinterpret_cast<uint64_t>(staging),
                                         slot_bytes, static_cast<uint32_t>(w.blob), static_cast<float>(w.blob / link_Bpus), D, cell_ptr,
                                         wlist, wlist_hdr, E->stats);
    else
    sd::tree_moe_plan_kernel<<<1, 512, 0, st>>>(d_hdr, d_groups, d_thdr, d_porder, d_gain, d_subtree, d_pruned, static_cast<int>(l), chosen,
                                                E->d_vram_ptr, E->d_host_ptr, reinterpret_cast<uint64_t>(staging), slot_bytes,
                                                sc.staging_slots, static_cast<uint32_t>(w.blob), static_cast<float>(w.blob / link_Bpus), D,
                                                cell_ptr, wlist, wlist_hdr, pstats);
    ck();
    moe_pull_kernel<<<E->cfg.pull_ctas, 256, 0, st>>>(static_cast<int>(l), E->d_host_ptr, reinterpret_cast<uint64_t>(staging), slot_bytes,
                                                      static_cast<uint32_t>(w.blob), D, wlist, wlist_hdr);
    ck();
    experts(w, R, C);
    shared_and_combine(w, R, nullptr, l);
  }

  void main_head(int R) {
    if (s3 && !attached_steps) s3->window_tail(st, d_hdr);  // grade-2 refills on the stage's side stream, overlapping the head
    if (E && E->tp_dense_active && E->le == E->n_model_layers) {
      hc_mix(E->hc_out, R, hyper, E->tp_sync_head_hc());
      if (dflash2_tap_buf && E->last_stage && dflash2::tap_dump_enabled())
        dflash2::enqueue_tap_final_mixed(d_hdr, R, mixed, D.H, dflash2_tap_buf, dflash2_tap_max_rows, st);
      l2s(1);
      gemv({{&E->head, logits_local, E->head.nrows, EPI_NONE}}, mixed, D.H, R, d_sub);
      if (lang_guard_in_pass()) {
        apply_lang_guard_logits_kernel<<<dim3(64, R), 256, 0, st>>>(
            d_hdr, d_rows, logits_local, E->head.nrows, E->tp_head_off, nullptr,
            d_lang_ban_bits, lang_ban_words, d_lang_soft_bits, lang_soft_words,
            d_lang_slot_on, max_req_slots);
        ck();
      }
      const bool use_dist_am = attached_steps && vx_s7_opt_on() &&
          E->cfg.sel.mode != kern::Mode::Exact && !E->cfg.sel.require_batch_invariance &&
          R <= 128 && gpu::s7track::tp_main_argmax_supported(*E);
      if (use_dist_am) {
        gpu::s7track::tp_push_main_argmax(*E, d_hdr, E->tp_sync_logits(), R, logits_local, E->tp_head_off, E->head.nrows,
                                          am_v, am_i, non_terminal_stage ? nullptr : d_out,
                                          non_terminal_stage ? nullptr : d_maxv, st);
        l2s(2);
        return;
      }
      gpu::s7track::tp_push_gather_logits(*E, d_hdr, E->tp_sync_logits(), R, logits_local, E->tp_head_off, E->head.nrows,
                                          D.vocab, logits, true, st);
      l2s(2);
      if (non_terminal_stage) return;
      argmax_partial_kernel<<<dim3(kArgmaxParts, R), 256, 0, st>>>(d_hdr, logits, D.vocab, am_v, am_i);
      ck();
      argmax_final_kernel<<<R, 32, 0, st>>>(d_hdr, am_v, am_i, kArgmaxParts, d_out);
      ck();
      if (l3_in_graph_on() && R > 1 && l3_dtests && l3_dout && !attached_steps) {
        const int l3_grid = std::min<int>(l3::kMaxTests, R);
        l3::relax_tests_graph_kernel<<<l3_grid, l3::kBlock, 0, st>>>(logits, d_out, d_pruned, l3_dtests, l3_dout);
        ck();
      }
      return;
    }
    hc_mix(E->hc_out, R, hyper);
    if (dflash2_tap_buf && E->last_stage && dflash2::tap_dump_enabled())
      dflash2::enqueue_tap_final_mixed(d_hdr, R, mixed, D.H, dflash2_tap_buf, dflash2_tap_max_rows, st);
    l2s(1);
    static const bool fused_head_am_on = [] {
      const char* ev = std::getenv("VX_FUSED_HEAD_ARGMAX");
      return !ev || !*ev || std::atoi(ev) != 0;
    }();
    int fused_am_parts = 0;
    if (fused_head_am_on && !lang_guard_in_pass() && E->head.lora_slot < 0 && R >= 2 && R <= 16 && sc.diag_s1 == 0 && E &&
        E->cfg.sel.mode == kern::Mode::Default && !E->cfg.sel.require_batch_invariance) {
      GemvArgs ha{};
      ha.nseg = 1;
      ha.ncols = E->head.ncols;
      ha.seg[0] = {E->head.d, E->head.row_bytes, E->head.nrows, logits, D.vocab, EPI_NONE};
      ha.total_rows = E->head.nrows;
      ha.x = mixed;
      ha.ldx = D.H;
      ha.hdr = d_hdr;
      ha.rows = R;
      if (dense::tc2_16816::try_launch_head_argmax(static_cast<int>(E->head.type), ha, R, am_v, am_i,
                                                   kArgmaxParts, &fused_am_parts, st)) {
        (void)E->need("gemv", E->head.type, std::min(R, kGemvRows));
        ck();
      } else {
        fused_am_parts = 0;
      }
    }
    if (fused_am_parts > 0) {
      l2s(2);
      argmax_final_kernel<<<R, 32, 0, st>>>(d_hdr, am_v, am_i, fused_am_parts, d_out);
      ck();
    } else {
      gemv({{&E->head, logits, D.vocab, EPI_NONE}}, mixed, D.H, R, d_sub);
      if (lang_guard_in_pass()) {
        apply_lang_guard_logits_kernel<<<dim3(64, R), 256, 0, st>>>(
            d_hdr, d_rows, logits, D.vocab, 0, nullptr,
            d_lang_ban_bits, lang_ban_words, d_lang_soft_bits, lang_soft_words,
            d_lang_slot_on, max_req_slots);
        ck();
      }
      l2s(2);
      argmax_partial_kernel<<<dim3(kArgmaxParts, R), 256, 0, st>>>(d_hdr, logits, D.vocab, am_v, am_i);
      ck();
      argmax_final_kernel<<<R, 32, 0, st>>>(d_hdr, am_v, am_i, kArgmaxParts, d_out);
      ck();
    }
    if (l3_in_graph_on() && R > 1 && l3_dtests && l3_dout && !attached_steps) {
      const int l3_grid = std::min<int>(l3::kMaxTests, R);
      l3::relax_tests_graph_kernel<<<l3_grid, l3::kBlock, 0, st>>>(logits, d_out, d_pruned, l3_dtests, l3_dout);
      ck();
    }
  }

  void main_output(int R) {
    if (s3 && !attached_steps) s3->window_end(st);  // joins the side stream, the window's report
    VX_CK(cudaMemcpyAsync(h_out, d_out, sizeof(int32_t) * R, cudaMemcpyDeviceToHost, st));
    VX_CK(cudaMemcpyAsync(h_pruned, d_pruned, sizeof(int32_t) * R, cudaMemcpyDeviceToHost, st));
    if (async_stats_d2h_on() && !attached_steps && E && E->L.size() <= static_cast<size_t>(stats_layer_cap)) {
      if (s3 && s3_stats && h_s3_stats && !s3->all_vram_static())
        VX_CK(cudaMemcpyAsync(h_s3_stats, s3_stats, 4 * E->L.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost, st));
      else if (!s3 && pstats && h_pstats)
        VX_CK(cudaMemcpyAsync(h_pstats, pstats, E->L.size() * sizeof(sd::PlanStats), cudaMemcpyDeviceToHost, st));
    }
  }

  void enqueue_main(int R) {
    cap_bucket = R;
    need_all(R, true);
    struct L2Off { int& l; ~L2Off() { l = -1; } } l2_off{l2_layer};
    l2_layer = static_cast<int>(E->L.size()), l2s(4);  // L2a: the window's start
    main_input(R);
    for (size_t l = 0; l < E->L.size(); ++l) {
      const gpu::LayerW& w = E->L[l];
      const int layer = static_cast<int>(l);
      l2_layer = layer, l2s(0);
      if (layer == E->ple_layer) main_ple(R);
      sts(4 * layer);
      l2s(1);
      main_hc_attn(layer, w, R);
      if (dflash2_tap_buf && E->last_stage && dflash2_tap_cfg.attn_mix) {
        const int tap_slot = dflash2_tap_cfg.slot_for_layer(layer);
        if (tap_slot >= 0) {
          dflash2::enqueue_tap_mixed(tap_slot, d_hdr, R, mixed, D.H, dflash2_tap_buf, dflash2_tap_max_rows, st);
          if (dflash2_tap_cfg.is_last_tap_layer(layer) && dflash2_sess)
            dflash2::enqueue_l45_signal(dflash2_sess, st);
        }
      }
      sts(4 * layer + 1);
      l2s(2);
      const bool fused = w.kind == model::LayerKind::GDN ? main_gdn(w, R) : main_qsa(w, R);
      sts(4 * layer + 2);
      l2s(7);
      main_inject(layer, R, fused);
      main_hc_ffn(layer, w, R);
      sts(4 * layer + 3);
      l2s(8);
      main_moe(layer, w, R);
      if (dflash2_tap_buf && E->last_stage && !dflash2_tap_cfg.attn_mix) {
        const int tap_slot = dflash2_tap_cfg.slot_for_layer(layer);
        if (tap_slot >= 0) {
          dflash2::enqueue_tap_hc4_mean(tap_slot, d_hdr, R, hyper, D.H, D.HC, dflash2_tap_buf, dflash2_tap_max_rows, st);
          if (dflash2_tap_cfg.is_last_tap_layer(layer) && dflash2_sess)
            dflash2::enqueue_l45_signal(dflash2_sess, st);
        }
      }
    }
    l2_layer = static_cast<int>(E->L.size()), l2s(0);
    sts(4 * static_cast<int>(E->L.size()));
    main_head(R);
    sts(4 * static_cast<int>(E->L.size()) + 1);
    l2s(3);
    main_output(R);
  }

  // The MoE of layer l through S3's stage (its engine_track Moe step, on S2's window buffers): the stage plans the cells
  // (hits in its market, misses to the CPU lane or demand pulls), the expert kernels run over the GPU cells, and the join
  // assembles the CPU cells into dbuf before the combine reads it.
  // S3 pull_async: the stage's pull stream carries the demand pulls and then the pulled cells' expert kernels, next to
  // the hit cells' kernels here; the join waits for it. S3 shared_async: the shared expert's gate/up + silu (they read
  // only `mixed`) on sh_st from the step's start (s3:shared_at: or after the router GEMV / the route + plan), next to the
  // router, the plan (one CTA) and the routed experts; the shared down waits for it. SpecConfig::shared_fork: the shared
  // down there too when the combine is not fused into it (it reads only hs; the combine after the join reads ds). Same
  // kernels on the same cells: bits unchanged.
  void moe_s3(int l, const gpu::LayerW& w, int R, int C) {
    offload::DeviceView v = s3_view();
    if (s2_hc_q8s_will_run(w.hc_ffn) || E->hc_fused(w.hc_ffn, R)) v.mw = nullptr;  // fused/Q8S HC mix writes no mw (S3's mean gates read it)
    cudaEvent_t sh_done = nullptr;
    bool down_done = false;
    // s3:shared_at: where the shared gate/up + silu (+ down) forks onto sh_st - 0 the MoE step start
    // (its GEMV blocks then hold SMs while the router GEMV and the top-k run), 1 after
    // the router GEMV, 2 after the route + plan. Same kernels, same inputs (mixed is not rewritten before the shared
    // down): bits unchanged.
    const int sh_at = (s3->shared_async() && sh_st) ? s3->shared_at() : -1;
    const bool use_ss4 = (s2_ss4_combine_target(l, R) != nullptr);
    auto fork_shared = [&] {
      down_done = shared_fork_on(R) && (use_ss4 || !fuse_combine(w.down_sh, R));
      VX_CK(cudaEventRecord(ev_sh0, st));
      VX_CK(cudaStreamWaitEvent(sh_st, ev_sh0, 0));
      on_stream(sh_st, [&] {
        shared_gate_up(w, R);
        if (down_done) gemv({{&w.down_sh, ds, D.H, EPI_NONE}}, hs, w.gate_sh.nrows, R, d_sub);
      });
      VX_CK(cudaEventRecord(ev_sh1, sh_st));
      sh_done = ev_sh1;
    };
    if (sh_at == 0) fork_shared();
    s3->ffn_mixed(l, R, st, v);
    if (s3->pull_async()) v.cell_ptr_pull = cell_ptr_pull;
    // Single-GPU All-VRAM fast path for Tree windows (0 misses -> 0 pruned rows):
    // 1-launch fused route + plan + Groups prep + xq (+ optional F32 shg dot product), matching offload/engine_track.cuh.
    const uint64_t* svp = (!v.cell_ptr_pull && sc.diag_s1 == 0 && s3->all_vram_static() &&
                           (w.exp_ff <= 0 || w.exp_ff == D.ff) && hc3_sc[0].groups != nullptr)
                              ? s3->static_vram_ptr_fast()
                              : nullptr;
    const int rp_gum = (svp != nullptr && E) ? E->fused_route_prep_gum(w, l, R, svp) : 0;
    const bool fuse_shg = (rp_gum > 0) && w.shg.lora_slot < 0 && w.shg.ncols == D.H && w.shg.nrows == 1 &&
                          kern::hc3::can_inline_shg(w.shg.d, static_cast<int>(w.shg.type), D.H);
    if (fuse_shg) {
      gemv({{&w.router, rlog, D.n_expert, EPI_NONE}}, mixed, D.H, R, d_sub);
    } else {
      gemv({{&w.router, rlog, D.n_expert, EPI_NONE}, {&w.shg, shl, 1, EPI_NONE}}, mixed, D.H, R, d_sub);
    }
    if (sh_at == 1) fork_shared();
    l2s(9);
    bool fused_rp = false;
    if (rp_gum > 0) {
      kern::hc3::launch_fused_route_prep(
          R, d_hdr, rlog, shl, l, svp, 0, D.n_expert,
          chosen, wts, sg, cell_ptr, E->stats, hc3_sc[0], mixed, D, st,
          vx::quant::fitq::is_fitq(static_cast<int>(w.t_gu)), true, rp_gum == 2,
          fuse_shg ? w.shg.d : nullptr, fuse_shg ? static_cast<int>(w.shg.type) : T_F32);
      ck();
      fused_rp = true;
    }
    // bit 1: the route and the plan in one launch (the stage refuses it with an S5 tier, whose gate runs between)
    const bool routed_planned = fused_rp || s3->route_plan(l, R, st, v, {rlog, shl, chosen, wts, sg, &D});
    if (!routed_planned) {
      moe_route_kernel<<<R, 512, 0, st>>>(d_hdr, rlog, shl, D, chosen, wts, sg, E ? E->fast_fp32_math_flag() : 0);
      ck();
    }
    if (!fused_rp) offload::demand_gate_for_engine(E->engine_id, l, st, v);  // no tier when routed_planned: its binding checks only
    if (!routed_planned) s3->plan(l, R, st, v);
    if (sh_at == 2) fork_shared();
    l2s(10);
    if (attached_steps) E->stamp(step_timed, E->stamp_base(l) + 2);
    if (v.cell_ptr_pull) {
      const cudaStream_t ps = s3->pull_begin(l, st);
      on_stream(ps, [&] { experts(w, R, C, cell_ptr_pull); });
    } else {
      s3->pull(l, st);
    }
    if (attached_steps) E->stamp(step_timed, E->stamp_base(l) + 3);
    l2s(11);
    experts(w, R, C, nullptr, fused_rp);
    l2s(12);
    if (attached_steps) E->stamp(step_timed, E->stamp_base(l) + 4);
    s3->shared_begin(l, st);
    shared_and_combine(w, R, &v, l, sh_done, down_done);
    s3->layer_end(l, st);
    if (attached_steps) E->stamp(step_timed, E->stamp_base(l) + 5);
  }

  const gpu::HcW* s2_ss4_combine_target(int l, int R) const {
#if defined(CX_ARCH_PACK_AMPERE)
    if (!E || l < 0 || E->tp_dense_active || !E->hc_ss4_fuse_on() || R < 1 || R > 16 || D.HC != 4 ||
        (D.H != 2048 && D.H != 2560) || D.n_used > 16 || sc.diag_s1 != 0 ||
        E->cfg.sel.mode == kern::Mode::Exact || E->cfg.sel.require_batch_invariance ||
        dense::p15::hc_q8s_r1_dp4a_on())
      return nullptr;
    const gpu::HcW* nh = nullptr;
    if (l + 1 < static_cast<int>(E->L.size())) {
      if (l + 1 != E->ple_layer) nh = &E->L[static_cast<size_t>(l + 1)].hc_attn;
    } else if (E->last_stage) {
      nh = &E->hc_out;
    }
    return (nh && s2_hc_q8s_will_run(*nh) && nh->norm) ? nh : nullptr;
#else
    (void)l; (void)R;
    return nullptr;
#endif
  }

  void s2_combine_or_ss4(int l, int R) {
#if defined(CX_ARCH_PACK_AMPERE)
    if (const gpu::HcW* nh = s2_ss4_combine_target(l, R)) {
      dense::p15::launch_moe_combine_ss4(
          d_hdr, R, D.H, dbuf, wts, sg, ds, inj, D.n_used, hyper, nh->norm, normed, st);
      ck();
      s2_hc_prenormed = true;
      return;
    }
#endif
    (void)l;
    moe_combine_kernel<<<grid_h(R), 256, 0, st>>>(d_hdr, dbuf, wts, sg, ds, inj, D, hyper);
    ck();
  }

  void shared_gate_up(const gpu::LayerW& w, int R) {
    const int fs = w.gate_sh.nrows;
    if (fs > 640 * 4) fail("spec: shared expert width {} exceeds the buffer", fs);
#if defined(CX_ARCH_PACK_AMPERE)
    if (R >= 1 && R <= 16 && E && w.gate_sh.lora_slot < 0 && w.up_sh.lora_slot < 0 &&
        E->cfg.sel.mode == kern::Mode::Default && !E->cfg.sel.require_batch_invariance &&
        dense::try_launch_shared_gu_silu_q8_r1(
            d_hdr, static_cast<int>(w.gate_sh.type), static_cast<int>(w.up_sh.type),
            w.gate_sh.d, w.up_sh.d, w.gate_sh.row_bytes, w.up_sh.row_bytes,
            D.H, fs, R, mixed, hs, st)) {
      (void)E->need("gemv", w.gate_sh.type, R);
      ck();
      return;
    }
#endif
    gemv({{&w.gate_sh, gs, fs, EPI_NONE}, {&w.up_sh, us, fs, EPI_NONE}}, mixed, D.H, R, d_sub);
    silu_mul_kernel<<<dim3((fs + 255) / 256, R), 256, 0, st>>>(d_hdr, gs, us, fs, hs);
    ck();
  }

  // shared expert (gate / up, silu, down) and the combine of the routed outputs into the streams - fused into the down
  // GEMV's epilogue when the registry grades it (Engine::Impl), with S3's join between the silu and the down (dbuf
  // complete before the combine reads it). gate_up_done: the gate/up + silu ran on another stream (S3 shared_async),
  // recorded by this event; the down waits for it after the join. down_done: that stream ran the down as well (ds ready
  // at the event), the combine is left.
  void shared_and_combine(const gpu::LayerW& w, int R, const offload::DeviceView* v = nullptr, int l = -1,
                          cudaEvent_t gate_up_done = nullptr, bool down_done = false) {
    const int fs = w.gate_sh.nrows;
    if (!gate_up_done) shared_gate_up(w, R);
    if (v) s3->join(l, R, st, *v);
    if (gate_up_done) VX_CK(cudaStreamWaitEvent(st, gate_up_done, 0));
    if (down_done) {
      if (!try_h6_combine(l, R)) {
        s2_combine_or_ss4(l, R);
      }
      return;
    }
    const bool use_ss4 = (s2_ss4_combine_target(l, R) != nullptr);
    if (!use_ss4 && fuse_combine(w.down_sh, R)) {
      h6_offer = nullptr;  // fused epilogue is an unsupported producer
      gemv_ep(w.down_sh, ds, hs, fs, R, true);
      return;
    }
    gemv({{&w.down_sh, ds, D.H, EPI_NONE}}, hs, fs, R, d_sub);
    if (!try_h6_combine(l, R)) {
      s2_combine_or_ss4(l, R);
    }
  }

  void shared_expert(const gpu::W& g, const gpu::W& u, const gpu::W& dn, int R) {
    const int fs = g.nrows;
    if (fs > 640 * 4) fail("spec: shared expert width {} exceeds the buffer", fs);
    gemv({{&g, gs, fs, EPI_NONE}, {&u, us, fs, EPI_NONE}}, mixed, D.H, R, d_sub);
    silu_mul_kernel<<<dim3((fs + 255) / 256, R), 256, 0, st>>>(d_hdr, gs, us, fs, hs);
    ck();
    gemv({{&dn, ds, D.H, EPI_NONE}}, hs, fs, R, d_sub);
  }

  // returns true when the output projection fused the inject (main windows, fuse = true, the registry grades it)
  bool attention(const gpu::W& q, const gpu::W& k, const gpu::W& v, const gpu::W& o, const gpu::W& iq, const gpu::W& ik,
                 const float* q_norm, const float* k_norm, const float* iq_norm, const float* ik_norm, int ql, const Pools& pools,
                 const exec::RequestSlot* slots, const sd::Scratch& s, int R, bool fuse = false,
                 MtpStepKind mtp_kind = MtpStepKind::Full) {
    const Dims& ad = (attn_mtp && !m_tp_active) ? D_full : D;
    const bool fi = fuse && !((!attn_mtp && E && E->tp_dense_active) || (attn_mtp && m_tp_active)) && fuse_inject(o, R);
    const bool fuse_qsa_ring = (fuse_chain_mask() & 2) != 0;
    const int qq = ad.q_heads * ad.hd;
    const int fast_fp32 = E ? E->fast_fp32_math_flag() : 0;
    static const bool kv_fuse = [] { const char* e = std::getenv("VX_QSA_KV_FUSE"); return !(e && *e && e[0] == '0'); }();
    if (mtp_kind == MtpStepKind::PrefixCacheOnly && mtp_hch_fast) {
      if (!try_h7_q6_kv(k, v, R)) {
        if (kv_fuse) gemv({{&k, kb, ad.kv_heads * ad.hd, EPI_NONE}, {&v, vb, ad.kv_heads * ad.hd, EPI_NONE}}, mixed, ad.H, R, d_sub);
        else {
          gemv({{&k, kb, ad.kv_heads * ad.hd, EPI_NONE}}, mixed, ad.H, R, d_sub);
          gemv({{&v, vb, ad.kv_heads * ad.hd, EPI_NONE}}, mixed, ad.H, R, d_sub);
        }
      }
      gemv({{&ik, rkb, ad.ix_dim, EPI_NONE}}, mixed, ad.H, R, d_sub);
      sd::launch_tree_qsa_prep<true>(
          dim3(ad.kv_heads + 1, R), st, d_hdr, d_rows, slots, d_trow, d_anc, pools, ql, qg, kb, vb, iqb, rkb, q_norm, k_norm, iq_norm, ik_norm,
          E->d_inv_freq, ad, q_out, iq_out, s, fuse_qsa_ring ? d_thdr : nullptr, fuse_qsa_ring ? d_treq : nullptr, fast_fp32);
      ck();
      if (!fuse_qsa_ring) {
        sd::tree_qsa_ring_kernel<<<nreq_grid(), 128, 0, st>>>(d_thdr, d_treq, d_rows, slots, d_trow, d_anc, pools, ql, rkb, ad);
        ck();
      }
      return false;
    }
    const bool fork = qsa_fork_on(R);
    const bool shrt = cap_short && !((sc.diag_s1 & 4) && slots == E->d_slots);
    const bool lsa_allowed = E && E->cfg.sel.mode == kern::Mode::Default && !E->cfg.sel.require_batch_invariance;
    const bool lng = (cap_long || (lsa_allowed && sd::vx_qsa_lsa_mode() > 0)) && R >= 2 && pools.window_blocks <= 0 && !((sc.diag_s1 & 4) && slots == E->d_slots);
    auto kvi = [&] {
      if (!try_h7_q6_kv(k, v, R)) {
        if (kv_fuse) gemv({{&k, kb, ad.kv_heads * ad.hd, EPI_NONE}, {&v, vb, ad.kv_heads * ad.hd, EPI_NONE}}, mixed, ad.H, R, d_sub);
        else {
          gemv({{&k, kb, ad.kv_heads * ad.hd, EPI_NONE}}, mixed, ad.H, R, d_sub);
          gemv({{&v, vb, ad.kv_heads * ad.hd, EPI_NONE}}, mixed, ad.H, R, d_sub);
        }
      }
      if (shrt) gemv({{&ik, rkb, ad.ix_dim, EPI_NONE}}, mixed, ad.H, R, d_sub);
      else gemv({{&iq, iqb, ad.ix_heads * ad.ix_dim, EPI_NONE}, {&ik, rkb, ad.ix_dim, EPI_NONE}}, mixed, ad.H, R, d_sub);
    };
    if (fork) {
      VX_CK(cudaEventRecord(ev_qf0, st));
      VX_CK(cudaStreamWaitEvent(sh_st, ev_qf0, 0));
      on_stream(sh_st, kvi);
      VX_CK(cudaEventRecord(ev_qf1, sh_st));
    }
    gemv({{&q, qg, 2 * qq, EPI_NONE}}, mixed, ad.H, R, d_sub);
    l2s(13);
    if (fork) VX_CK(cudaStreamWaitEvent(st, ev_qf1, 0));
    else kvi();
    l2s(3);
    if ((sc.diag_s1 & 4) && slots == E->d_slots) {
      launch_qsa_prep(dim3(ad.q_heads + ad.kv_heads + ad.ix_heads + 1, R), st, d_hdr, d_rows, slots, pools, ql, qg, kb, vb, iqb, rkb,
                      q_norm, k_norm, iq_norm, ik_norm, E->d_inv_freq, ad, q_out, iq_out, fast_fp32);
      ck();
      qsa_scores_kernel<<<dim3((ad.max_blocks + 7) / 8, R), 256, 0, st>>>(d_hdr, d_rows, slots, pools, ql, iq_out, ad, scores);
      ck();
      qsa_select_kernel<<<R, 1024, 0, st>>>(d_hdr, d_rows, scores, ad, sel, n_sel, E->sel_stride);
      ck();
      launch_qsa_attn(dim3(ad.q_heads, R), static_cast<size_t>(E->sel_stride) * 4, st, d_hdr, d_rows, slots, pools, ql, q_out, qg, sel,
                      n_sel, E->sel_stride, ad, att);
      ck();
      if (fi) gemv_ep(o, ybuf, att, qq, R, false, attn_mtp ? m_hyper : hyper);
      else gemv({{&o, ybuf, ad.H, EPI_NONE}}, att, qq, R, d_sub, false);
      return fi;
    }
    sd::launch_tree_qsa_prep<false>(
        dim3(ad.q_heads + ad.kv_heads + ad.ix_heads + 1, R), st, d_hdr, d_rows, slots, d_trow, d_anc, pools, ql, qg, kb, vb, iqb, rkb, q_norm,
        k_norm, iq_norm, ik_norm, E->d_inv_freq, ad, q_out, iq_out, s, fuse_qsa_ring ? d_thdr : nullptr, fuse_qsa_ring ? d_treq : nullptr,
        fast_fp32);
    ck();
    if (!fuse_qsa_ring) {
      if (fork) {
        VX_CK(cudaEventRecord(ev_qr0, st));
        VX_CK(cudaStreamWaitEvent(sh_st, ev_qr0, 0));
      }
      sd::tree_qsa_ring_kernel<<<nreq_grid(), 128, 0, fork ? sh_st : st>>>(d_thdr, d_treq, d_rows, slots, d_trow, d_anc, pools, ql, rkb, ad);
      ck();
      if (fork) VX_CK(cudaEventRecord(ev_qr1, sh_st));
    }
    l2s(4);
    if (mtp_kind == MtpStepKind::PrefixCacheOnly) {
      if (fork && !fuse_qsa_ring) VX_CK(cudaStreamWaitEvent(st, ev_qr1, 0));
      return false;
    }
    if (!shrt) {
    if (lng)
      sd::tree_qsa_scores_long_launch(R, nreq_grid(), d_thdr, d_treq, d_hdr, d_rows, slots, d_trow, d_anc, pools, ql, iq_out, ad, scores, s, st, attn_mtp, lsa_allowed, &lsa_state);
    else if (const int gx = (ad.max_blocks + 7) / 8, cap = kern::qsa_score_cap(R); ad.ix_heads == 4 && gx > cap)
      sd::tree_qsa_scores_fast_kernel<1><<<dim3(cap, R), 256, 0, st>>>(d_hdr, d_rows, slots, d_trow, d_anc, pools, ql, iq_out, ad, scores, s);
    else
      sd::tree_qsa_scores_kernel<<<dim3(gx, R), 256, 0, st>>>(d_hdr, d_rows, slots, d_trow, d_anc, pools, ql, iq_out, ad, scores, s);
    ck();
    }
    const int fold = sc.qsa_fold > 0 && attn2 && !attn_mtp ? sc.qsa_fold : 0;
    if (!(fold && shrt)) {
      qsa_select_kernel<<<R, 1024, 0, st>>>(d_hdr, d_rows, scores, ad, sel, n_sel, E->sel_stride);
      ck();
    }
    const int c16 = (E->sel_stride + 15) / 16;
    if (attn2 && attn_mtp && sc.mtp_attn_c16 && R * c16 <= max_rows_all * a2_chunks) {
      sd::launch_tree_qsa_attn2_part<16>(dim3(c16, ad.kv_heads, R), st, d_hdr, d_rows, slots, d_trow, d_anc, pools, ql, q_out, sel,
                                         n_sel, E->sel_stride, ad, c16, a2_o, a2_ml, s);
      ck();
      sd::tree_qsa_attn2_combine_kernel<16><<<dim3(ad.q_heads, R), 256, 0, st>>>(d_hdr, qg, n_sel, ad, c16, a2_o, a2_ml, att);
    } else if (fold && shrt) {
      sd::launch_tree_qsa_attn2_part<kern::dense::kQsaChunk, true, 2>(
          dim3(a2_chunks, ad.kv_heads, R), st, d_hdr, d_rows, slots, d_trow, d_anc, pools, ql, q_out, sel, n_sel, E->sel_stride, ad, a2_chunks, a2_o, a2_ml, s);
      ck();
      sd::tree_qsa_attn2_combine_self_kernel<<<dim3(ad.q_heads, R), 256, 0, st>>>(d_hdr, d_rows, qg, ad, a2_chunks, a2_o, a2_ml, att);
    } else if (fold >= 2) {
      sd::launch_tree_qsa_attn2_part<kern::dense::kQsaChunk, false, 2>(
          dim3(a2_chunks, ad.kv_heads, R), st, d_hdr, d_rows, slots, d_trow, d_anc, pools, ql, q_out, sel, n_sel, E->sel_stride, ad, a2_chunks, a2_o, a2_ml, s);
      ck();
      kern::dense::qsa_attn2_combine_kernel<<<dim3(ad.q_heads, R), 256, 0, st>>>(d_hdr, qg, n_sel, ad, a2_chunks, a2_o, a2_ml, att);
    } else if (attn2) {
      sd::launch_tree_qsa_attn2_part<kern::dense::kQsaChunk>(
          dim3(a2_chunks, ad.kv_heads, R), st, d_hdr, d_rows, slots, d_trow, d_anc, pools, ql, q_out, sel, n_sel, E->sel_stride, ad, a2_chunks, a2_o, a2_ml, s);
      ck();
      kern::dense::qsa_attn2_combine_kernel<<<dim3(ad.q_heads, R), 256, 0, st>>>(d_hdr, qg, n_sel, ad, a2_chunks, a2_o, a2_ml, att);
    } else {
      sd::launch_tree_qsa_attn(
          dim3(ad.q_heads, R), static_cast<size_t>(E->sel_stride) * 4, st, d_hdr, d_rows, slots, d_trow, d_anc, pools, ql, q_out, qg, sel, n_sel,
          E->sel_stride, ad, att, s);
    }
    ck();
    l2s(5);
    if (fork && !fuse_qsa_ring) VX_CK(cudaStreamWaitEvent(st, ev_qr1, 0));  // the ring joins before the projection (and the capture's end)
    l2s(6);
    if (fi) gemv_ep(o, ybuf, att, qq, R, false, attn_mtp ? m_hyper : hyper);
    else gemv({{&o, ybuf, D.H, EPI_NONE}}, att, qq, R, d_sub, false);
    return fi;
  }

  // The MTP layer over R rows: rows' hidden streams come through the per-row source table.
  void enqueue_mtp(int R, MtpStepKind mtp_kind = MtpStepKind::Full) {
    cap_bucket = R;
    need_all(R, false);
    const size_t mtp_in_bytes = mtp_stream_hide_on() ? (lay.embd + lay.embd_stride * static_cast<size_t>(R)) : lay.total;
    VX_CK(cudaMemcpyAsync(d_in, h_in, mtp_in_bytes, cudaMemcpyHostToDevice, st));
    const bool in_fuse = sc.mtp_in_fuse && D.H <= kern::kEmbedSmem;  //
    const bool in_fork = mtp_stream_hide_on() && sh_st && sc.diag_s1 == 0;
    if (in_fork) {
      VX_CK(cudaEventRecord(ev_ms0, st));
      VX_CK(cudaStreamWaitEvent(sh_st, ev_ms0, 0));
      on_stream(sh_st, [&] {
        if (in_fuse) {
          sd::mtp_gather_hnorm_kernel<<<dim3(sc.mtp_joint_norm ? 1 : D.HC, R), 256, 0, st>>>(d_hdr, d_src, m_norm_hid, D, sc.mtp_joint_norm ? 1 : 0,
                                                                                             normed);
          ck();
        } else {
          sd::gather_rows_kernel<<<dim3(16, R), 256, 0, st>>>(d_hdr, d_src, D.HCH, m_hidden);
          ck();
          sd::mtp_hnorm_kernel<<<dim3(sc.mtp_joint_norm ? 1 : D.HC, R), 256, 0, st>>>(d_hdr, m_hidden, m_norm_hid, D, sc.mtp_joint_norm ? 1 : 0, normed);
          ck();
        }
      });
      VX_CK(cudaEventRecord(ev_ms1, sh_st));
    }
    if (in_fuse) {
      sd::mtp_embed_norm_kernel<<<R, 256, 0, st>>>(d_hdr, static_cast<int>(E->embd_type), d_in + lay.embd, static_cast<int64_t>(lay.embd_stride),
                                                   m_norm_emb, D, m_enorm);
      ck();
    } else {
      embed_kernel<<<R, 128, 0, st>>>(d_hdr, static_cast<int>(E->embd_type), d_in + lay.embd, static_cast<int64_t>(lay.embd_stride), D, emb4);
      ck();
      sd::mtp_enorm_kernel<<<R, 256, 0, st>>>(d_hdr, emb4, m_norm_emb, D, m_enorm);
      ck();
    }
    gemv({{&m_fc_e, m_e, D.H, EPI_NONE}}, m_enorm, D.H, R, d_sub);
    if (in_fork) {
      VX_CK(cudaStreamWaitEvent(st, ev_ms1, 0));
    } else if (in_fuse) {
      sd::mtp_gather_hnorm_kernel<<<dim3(sc.mtp_joint_norm ? 1 : D.HC, R), 256, 0, st>>>(d_hdr, d_src, m_norm_hid, D, sc.mtp_joint_norm ? 1 : 0,
                                                                                       normed);
      ck();
    } else {
      sd::gather_rows_kernel<<<dim3(16, R), 256, 0, st>>>(d_hdr, d_src, D.HCH, m_hidden);
      ck();
      sd::mtp_hnorm_kernel<<<dim3(sc.mtp_joint_norm ? 1 : D.HC, R), 256, 0, st>>>(d_hdr, m_hidden, m_norm_hid, D, sc.mtp_joint_norm ? 1 : 0, normed);
      ck();
    }
    gemv({{&m_fc_h, m_hf, D.H, EPI_NONE}}, normed, D.H, 4 * R, d_sub4);  // the 4 streams as 4 rows each
    sd::mtp_combine_kernel<<<grid_h(R), 256, 0, st>>>(d_hdr, m_hf, m_e, D, m_hyper);
    ck();
    s2_hc_prenormed = false;
    hc_mix(m_hc_attn, R, m_hyper);
    attn_mtp = true;  // the MTP layer's attention
    const bool mtp_att_fused =
        attention(m_q, m_k, m_v, m_o, m_ixq, m_ixk, m_q_norm, m_k_norm, m_ixq_norm, m_ixk_norm, 0, mp, d_mslots, mscr, R, mtp_stream_hide_on(), mtp_kind);
    attn_mtp = false;
    if (mtp_kind == MtpStepKind::PrefixCacheOnly) return;  // no stale root/top-k/route output is consumed
    if (m_tp_active) {
      if (s2_hc_q8s_will_run(m_hc_ffn)) {
        s2_hc_prenormed = gpu::s7track::tp_push_allreduce_inject_hcnorm(
            *E, d_hdr, E->tp_sync_mtp_attn(), R, ybuf, inj, m_hyper, m_hc_ffn.norm, rr, normed, D.HCH, st, true);
      } else if (s2_hc_tc_will_run(m_hc_ffn, R)) {
        s2_hc_prenormed = gpu::s7track::tp_push_allreduce_inject_hcnorm(
            *E, d_hdr, E->tp_sync_mtp_attn(), R, ybuf, inj, m_hyper, m_hc_ffn.norm, rr, normed, D.HCH, st, false);
      } else {
        gpu::s7track::tp_push_allreduce_inject(*E, d_hdr, E->tp_sync_mtp_attn(), R, ybuf, inj, m_hyper, st);
      }
    } else if (!mtp_att_fused) {
      inject_kernel<<<grid_h(R), 256, 0, st>>>(d_hdr, ybuf, inj, D, m_hyper);
      ck();
    }
    hc_mix(m_hc_ffn, R, m_hyper);
    // shared_fork: the shared expert (it reads only `mixed`) on sh_st beside the router and the routed experts; the
    // combine waits for it. Same kernels: bits unchanged.
    const bool shf = shared_fork_on(R);
    if (shf) {
      VX_CK(cudaEventRecord(ev_ms0, st));
      VX_CK(cudaStreamWaitEvent(sh_st, ev_ms0, 0));
      on_stream(sh_st, [&] { shared_expert(m_gate_sh, m_up_sh, m_down_sh, R); });
      VX_CK(cudaEventRecord(ev_ms1, sh_st));
    }
    gemv({{&m_router, rlog, D.n_expert, EPI_NONE}, {&m_shg, shl, 1, EPI_NONE}}, mixed, D.H, R, d_sub);
    const bool mtp_fused_ep_cells = (E && E->cfg.sel.mode != kern::Mode::Exact && !m_K && m_exp_ep &&
        kern::dense::moe_route_1bar_on() && D.n_expert > 0 && D.n_expert <= 512 && (D.n_expert % 4) == 0 &&
        (D.n_used == 8 || D.n_used == 10));
    if (mtp_fused_ep_cells) {
      kern::dense::launch_moe_route2(
          R, d_hdr, rlog, shl, D, chosen, wts, sg, E->fast_fp32_math_flag(), st,
          -1, nullptr, nullptr, 0, cell_ptr, nullptr,
          reinterpret_cast<uint64_t>(m_experts), static_cast<uint64_t>(m_blob), m_ep_lo, m_ep_hi);
    } else if (E && E->cfg.sel.mode != kern::Mode::Exact) {
      kern::dense::launch_moe_route2(R, d_hdr, rlog, shl, D, chosen, wts, sg, E->fast_fp32_math_flag(), st);
    } else {
      moe_route_kernel<<<R, 512, 0, st>>>(d_hdr, rlog, shl, D, chosen, wts, sg, E ? E->fast_fp32_math_flag() : 0);
    }
    ck();
    if (h_mroute) VX_CK(cudaMemcpyAsync(h_mroute, chosen, sizeof(int32_t) * R * D.n_used, cudaMemcpyDeviceToHost, st));
    const bool miss_skip = m_K && sc.mtp_miss_skip && sh_st;
    if (m_K) {  // LRU slots - the plan (and the cells), then the pulls of the missing experts before their kernels
      sd::mtp_lru_plan_kernel<<<1, sd::kMtpMaxPull, 0, st>>>(d_hdr, chosen, D, m_lru, reinterpret_cast<uint64_t>(m_experts),
                                                             static_cast<uint64_t>(m_blob), cell_ptr, wts, miss_skip ? 1 : 0);
      ck();
      if (miss_skip) {  // this pass skips its misses; their pulls run on sh_st beside the rest of the pass
        VX_CK(cudaEventRecord(ev_mp0, st));
        VX_CK(cudaStreamWaitEvent(sh_st, ev_mp0, 0));
        sd::mtp_pull_kernel<<<64, 256, 0, sh_st>>>(m_lru, h_mexp_dev, m_experts, static_cast<uint64_t>(m_blob));
        ck();
        VX_CK(cudaEventRecord(ev_mp1, sh_st));
      } else {
        sd::mtp_pull_kernel<<<64, 256, 0, st>>>(m_lru, h_mexp_dev, m_experts, static_cast<uint64_t>(m_blob));
        ck();
      }
    } else if (m_exp_ep) {
      if (!mtp_fused_ep_cells) {
        sd::mtp_cells_ep_kernel<<<(R * D.n_used + 255) / 256, 256, 0, st>>>(
            d_hdr, chosen, reinterpret_cast<uint64_t>(m_experts), static_cast<uint64_t>(m_blob),
            m_ep_lo, m_ep_hi, D, cell_ptr);
        ck();
      }
    } else {
      sd::mtp_cells_kernel<<<(R * D.n_used + 255) / 256, 256, 0, st>>>(d_hdr, chosen, reinterpret_cast<uint64_t>(m_experts),
                                                                       static_cast<uint64_t>(m_blob), D, cell_ptr);
      ck();
    }
    const int C = R * D.n_used;
    // the drafter's experts on dense2's gate / up v2 and down
    // v4 where they serve its formats (IQ4_NL), else S1's; VX_MTP_EXP_S1=1 (default in Exact/Reproducible or verify mode) keeps S1's, VX_MTP_EXP_S1=0 opts in.
    static const int mtp_s1_env = [] {
      const char* e = std::getenv("VX_MTP_EXP_S1");
      return (e && *e) ? (*e != '0' ? 1 : 0) : -1;
    }();
    const int rb_m = std::min(R, kGemvRows);
    // Speculative drafter experts never alter the target distribution (drafter_file.h): in Exact/Reproducible or
    // verify mode (mtp_s1 == true) run S1 directly without demanding a target-model Exact verdict on drafter formats.
    const bool mtp_s1 = mtp_s1_env >= 0 ? (mtp_s1_env != 0) : (E->cfg.sel.mode != kern::Mode::Default || E->cfg.sel.verify);
    const auto* m_gu_e = mtp_s1 ? nullptr : E->pick("expert_gate_up", static_cast<uint32_t>(kern::lane::base(static_cast<int>(m_t_gu))), rb_m);
    const auto* m_dn_e = mtp_s1 ? nullptr : E->pick("expert_down", m_t_down, rb_m);
    Dims dm = D;
    if (m_exp_ff > 0) dm.ff = m_exp_ff;
    if (!mtp_s1 && (m_gu_e && m_gu_e->impl == "dense2") &&
        dense::expert_gate_up2_supported(static_cast<int>(m_t_gu), dm, m_slab_gu))
      dense::launch_expert_gate_up2(static_cast<int>(m_t_gu), d_hdr, cell_ptr, m_slab_gu, mixed, dm, hbuf, C, st, &s2_canon[0]);
    else
      launch_expert_gate_up(static_cast<int>(m_t_gu), d_hdr, cell_ptr, m_slab_gu, mixed, dm, hbuf, C, st, &s2_canon[0]);
    if (!mtp_s1 && (m_dn_e && m_dn_e->impl == "dense2") &&
        dense::expert_down2_supported(static_cast<int>(m_t_down), dm, m_down_row))
      dense::launch_expert_down2(static_cast<int>(m_t_down), d_hdr, cell_ptr, m_slab_gu, m_down_row, hbuf, dm, dbuf, C, st);
    else
      launch_expert_down(static_cast<int>(m_t_down), d_hdr, cell_ptr, m_slab_gu, m_down_row, hbuf, dm, dbuf, C, st);
    if (shf) VX_CK(cudaStreamWaitEvent(st, ev_ms1, 0));
    else shared_expert(m_gate_sh, m_up_sh, m_down_sh, R);
    if (m_tp_active) {
      if (mtp_kind != MtpStepKind::NoHead && s2_hc_q8s_will_run(m_hc_mix)) {
        s2_hc_prenormed = gpu::s7track::tp_push_allreduce_moe_inject_hcnorm(
            *E, d_hdr, E->tp_sync_mtp_moe(), R, cell_ptr, dbuf, wts, sg, ds,
            m_sh_sharded ? 1 : 0, inj, m_hyper, m_hc_mix.norm, rr, normed, D.HCH, st, true);
      } else if (mtp_kind != MtpStepKind::NoHead && s2_hc_tc_will_run(m_hc_mix, R)) {
        s2_hc_prenormed = gpu::s7track::tp_push_allreduce_moe_inject_hcnorm(
            *E, d_hdr, E->tp_sync_mtp_moe(), R, cell_ptr, dbuf, wts, sg, ds,
            m_sh_sharded ? 1 : 0, inj, m_hyper, m_hc_mix.norm, rr, normed, D.HCH, st, false);
      } else {
        gpu::s7track::tp_push_allreduce_moe_inject(*E, d_hdr, E->tp_sync_mtp_moe(), R, cell_ptr, dbuf, wts, sg, ds,
                                                   m_sh_sharded ? 1 : 0, inj, m_hyper, st);
      }
    } else {
      moe_combine_kernel<<<grid_h(R), 256, 0, st>>>(d_hdr, dbuf, wts, sg, ds, inj, D, m_hyper);
      ck();
    }
    const bool hide_store = mtp_stream_hide_on() && sh_st && sc.diag_s1 == 0;
    if (hide_store) {
      VX_CK(cudaEventRecord(ev_mm0, st));
      VX_CK(cudaStreamWaitEvent(sh_st, ev_mm0, 0));
      sd::store_multi_kernel<<<dim3(16, R), 256, 0, sh_st>>>(d_hdr, d_oslot, m_hyper, D.HCH, m_multi);
      ck();
      VX_CK(cudaEventRecord(ev_mm1, sh_st));
    } else {
      sd::store_multi_kernel<<<dim3(16, R), 256, 0, st>>>(d_hdr, d_oslot, m_hyper, D.HCH, m_multi);
      ck();
    }
    if (mtp_kind == MtpStepKind::NoHead) {
      if (hide_store) VX_CK(cudaStreamWaitEvent(st, ev_mm1, 0));
      if (miss_skip) VX_CK(cudaStreamWaitEvent(st, ev_mp1, 0));
      return;
    }
    hc_mix(m_hc_mix, R, m_hyper);
    if (m_pph) {  // preview GEMVs, slices, exact re-score + mixed softmax straight into the top-k outputs
      if (!kern::deq32_rt_supported(static_cast<int>(E->head.type)) || D.H % 32 != 0)
        fail("spec: --draft-pph cannot re-score main head format {} (type {}, hidden {})",
             ggml_type_name(E->head.type), E->head.type, D.H);
      const int Kp = std::max(1, sc.draft_topk);
      gemv({{&m_pph_P, pph_g, pph_r, EPI_NONE}}, mixed, D.H, R, d_sub);
      gemv({{&m_pph_A, pph_z, pph_V, EPI_NONE}}, pph_g, pph_r, R, d_sub);
      if (lang_guard_in_pass() && m_vocab_ids) {
        apply_lang_guard_logits_kernel<<<dim3(64, R), 256, 0, st>>>(
            d_hdr, d_rows, pph_z, pph_V, 0, m_vocab_ids,
            d_lang_ban_bits, lang_ban_words, d_lang_soft_bits, lang_soft_words,
            d_lang_slot_on, max_req_slots);
        ck();
      }
      sd::pph_slice_kernel<<<dim3(sd::kPphSlices, R), 256, 0, st>>>(d_hdr, pph_z, pph_V, pph_smax, pph_ssum, pph_cval, pph_cidx);
      ck();
      sd::pph_final_kernel<<<R, sd::kPphFinalThreads, 0, st>>>(d_hdr, pph_smax, pph_ssum, pph_cval, pph_cidx, E->head.d, E->head.row_bytes, m_vocab_ids,
                                             mixed, pph_g, D.H, pph_r, pph_kappa, Kp, h_topk_tok_dev ? h_topk_tok_dev : d_topk_tok,
                                             h_topk_p_dev ? h_topk_p_dev : d_topk_p, static_cast<int>(E->head.type));
      ck();
      if (!h_topk_tok_dev) {
        VX_CK(cudaMemcpyAsync(h_topk_tok, d_topk_tok, sizeof(int32_t) * R * Kp, cudaMemcpyDeviceToHost, st));
        VX_CK(cudaMemcpyAsync(h_topk_p, d_topk_p, sizeof(float) * R * Kp, cudaMemcpyDeviceToHost, st));
      }
      if (hide_store) VX_CK(cudaStreamWaitEvent(st, ev_mm1, 0));
      if (miss_skip) VX_CK(cudaStreamWaitEvent(st, ev_mp1, 0));  // the pulls join before the pass ends
      return;
    }
    if (m_tp_active && m_head_tp) {
      gemv({{&m_head, m_vocab_logits_local, m_head.nrows, EPI_NONE}}, mixed, D.H, R, d_sub);
      if (lang_guard_in_pass() && (!m_use_compact_vocab || m_vocab_ids)) {
        apply_lang_guard_logits_kernel<<<dim3(64, R), 256, 0, st>>>(
            d_hdr, d_rows, m_vocab_logits_local, m_head.nrows, m_head_off,
            m_use_compact_vocab ? m_vocab_ids : nullptr,
            d_lang_ban_bits, lang_ban_words, d_lang_soft_bits, lang_soft_words,
            d_lang_slot_on, max_req_slots);
        ck();
      }
      const int K_tp = std::max(1, sc.draft_topk);
      const bool use_tp_top1 = m_use_compact_vocab && K_tp == 1 && m_vocab_sorted &&
          E && E->cfg.sel.mode != kern::Mode::Exact && !E->cfg.sel.require_batch_invariance &&
          R <= 128 && gpu::s7track::tp_mtp_top1_supported(*E);
      if (use_tp_top1) {
        int32_t* tk_tok_tp = h_topk_tok_dev ? h_topk_tok_dev : d_topk_tok;
        float* tk_p_tp = h_topk_p_dev ? h_topk_p_dev : d_topk_p;
        gpu::s7track::tp_push_mtp_top1(*E, d_hdr, E->tp_sync_mtp_logits(), R, m_vocab_logits_local,
                                       m_head_off, m_head.nrows, non_terminal_stage ? nullptr : m_vocab_ids,
                                       non_terminal_stage ? nullptr : tk_tok_tp,
                                       non_terminal_stage ? nullptr : tk_p_tp, st);
        if (!non_terminal_stage && !h_topk_tok_dev) {
          VX_CK(cudaMemcpyAsync(h_topk_tok, d_topk_tok, sizeof(int32_t) * R, cudaMemcpyDeviceToHost, st));
          VX_CK(cudaMemcpyAsync(h_topk_p, d_topk_p, sizeof(float) * R, cudaMemcpyDeviceToHost, st));
        }
        if (hide_store) VX_CK(cudaStreamWaitEvent(st, ev_mm1, 0));
        if (miss_skip) VX_CK(cudaStreamWaitEvent(st, ev_mp1, 0));
        return;
      }
      gpu::s7track::tp_push_gather_logits(*E, d_hdr, E->tp_sync_mtp_logits(), R, m_vocab_logits_local,
                                          m_head_off, m_head.nrows, m_head_full_rows,
                                          m_use_compact_vocab ? m_vocab_logits : logits,
                                          m_use_compact_vocab ? 2 : 1, st);
      if (non_terminal_stage) {
        if (hide_store) VX_CK(cudaStreamWaitEvent(st, ev_mm1, 0));
        if (miss_skip) VX_CK(cudaStreamWaitEvent(st, ev_mp1, 0));
        return;
      }
      if (m_use_compact_vocab && (!m_tf.idx || !mtp_lazy_scatter_on())) {
        sd::draft_vocab_clear_kernel<<<dim3(64, R), 256, 0, st>>>(d_hdr, logits, D.vocab); ck();
        sd::draft_vocab_scatter_kernel<<<dim3(64, R), 256, 0, st>>>(d_hdr, m_vocab_logits, m_vocab_ids, m_head_full_rows, D.vocab, logits); ck();
      }
    } else if (m_tp_active && non_terminal_stage) {
      // Non-terminal TP rank with unsharded MTP head: terminal rank computes the head locally and
      // alloc_activations() only reserved a 1-float dummy `logits` buffer here, so never write into `logits`.
      if (hide_store) VX_CK(cudaStreamWaitEvent(st, ev_mm1, 0));
      if (miss_skip) VX_CK(cudaStreamWaitEvent(st, ev_mp1, 0));
      return;
    } else if (m_vocab_logits) {
      gemv({{&m_head, m_vocab_logits, m_head.nrows, EPI_NONE}}, mixed, D.H, R, d_sub);
      if (lang_guard_in_pass() && m_vocab_ids) {
        apply_lang_guard_logits_kernel<<<dim3(64, R), 256, 0, st>>>(
            d_hdr, d_rows, m_vocab_logits, m_head.nrows, 0, m_vocab_ids,
            d_lang_ban_bits, lang_ban_words, d_lang_soft_bits, lang_soft_words,
            d_lang_slot_on, max_req_slots);
        ck();
      }
      if (!m_tf.idx || !mtp_lazy_scatter_on()) {
        // 64 CTAs a row (was 16: 4.6 + 10.0 us a call); every element is written once, so the grid changes no value
        sd::draft_vocab_clear_kernel<<<dim3(64, R), 256, 0, st>>>(d_hdr, logits, D.vocab); ck();
        sd::draft_vocab_scatter_kernel<<<dim3(64, R), 256, 0, st>>>(d_hdr, m_vocab_logits, m_vocab_ids, m_head.nrows, D.vocab, logits); ck();
      }
    } else {
      gemv({{&m_head, logits, D.vocab, EPI_NONE}}, mixed, D.H, R, d_sub);
      if (lang_guard_in_pass()) {
        apply_lang_guard_logits_kernel<<<dim3(64, R), 256, 0, st>>>(
            d_hdr, d_rows, logits, D.vocab, 0, nullptr,
            d_lang_ban_bits, lang_ban_words, d_lang_soft_bits, lang_soft_words,
            d_lang_slot_on, max_req_slots);
        ck();
      }
    }
    const int K = std::max(1, sc.draft_topk);
    int32_t* tk_tok = h_topk_tok_dev ? h_topk_tok_dev : d_topk_tok;  // mapped pinned memory, read after the pass's sync
    float* tk_p = h_topk_p_dev ? h_topk_p_dev : d_topk_p;
    const int vrows = m_vocab_rows();
    if (m_vocab_logits && m_tf.idx) {  // same bits from the compact row (topk_fast.cuh)
      sd::topk_fast_a_kernel<<<dim3(sd::kTopkFastA, R), 256, 0, st>>>(d_hdr, m_vocab_logits, m_vocab_ids, vrows, 1.f, K, m_tf);
      ck();
      sd::topk_fast_b_kernel<<<dim3(32, R), 32, 0, st>>>(d_hdr, m_vocab_logits, vrows, sd::kTopkFastA, 1.f, K, m_tf, tk_tok,
                                                         tk_p);
    } else if (d_topk_part) {  // gap work: vocabulary slices + merge (SpecConfig::topk_parts), the full-vocabulary path only
      sd::topk_part_kernel<<<dim3(sc.topk_parts, R), 256, 0, st>>>(d_hdr, logits, D.vocab, 1.f, K, d_topk_part);
      ck();
      sd::topk_merge_kernel<<<R, 256, 0, st>>>(d_hdr, d_topk_part, sc.topk_parts, 1.f, K, tk_tok, tk_p);
    } else sd::topk_softmax_kernel<<<R, 1024, 0, st>>>(d_hdr, logits, D.vocab, 1.f, K, tk_tok, tk_p);
    ck();
    if (!h_topk_tok_dev) {
      VX_CK(cudaMemcpyAsync(h_topk_tok, d_topk_tok, sizeof(int32_t) * R * K, cudaMemcpyDeviceToHost, st));
      VX_CK(cudaMemcpyAsync(h_topk_p, d_topk_p, sizeof(float) * R * K, cudaMemcpyDeviceToHost, st));
    }
    if (hide_store) VX_CK(cudaStreamWaitEvent(st, ev_mm1, 0));
    if (miss_skip) VX_CK(cudaStreamWaitEvent(st, ev_mp1, 0));  // the pulls join before the pass ends
  }

  // Exception-safe CUDA graph capture helper: always terminates stream capture on unwind so a fallback path
  // never inherits a stream stuck in capture mode ("capturing stream has unjoined work").
  template <class Fn>
  cudaGraphExec_t capture_spec_graph_exec(Fn&& fn, bool keep_for_s3) {
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    VX_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    try {
      fn();
      VX_CK(cudaStreamEndCapture(st, &g));
      VX_CK(cudaGraphInstantiateWithFlags(&ge, g, ::vx_fd::graph_inst_flags()));
      if (keep_for_s3) E->keep_or_destroy(g, ge);  // S3 may keep it for its run-time static path
      else VX_CK(cudaGraphDestroy(g));
      g = nullptr;
      return ge;
    } catch (...) {
      cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(st, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) {
        cudaGraph_t abandoned = nullptr;
        (void)cudaStreamEndCapture(st, &abandoned);
        if (abandoned) cudaGraphDestroy(abandoned);
      }
      (void)cudaGetLastError();
      if (g) cudaGraphDestroy(g);
      if (ge) cudaGraphExecDestroy(ge);
      throw;
    }
  }

  void capture() {
    if (!s2_canon[0].buf && E) {
      const int C_s2 = max_rows_all * D.n_used;
      int64_t max_lane_slab = 0;
      bool need_lane_canon = false;
      for (size_t l = 0; l < E->L.size(); ++l) {
        const auto& lw = E->L[l];
        if (kern::lane::is_lane(static_cast<int>(lw.t_gu))) {
          max_lane_slab = std::max(max_lane_slab, lw.slab_gu);
          const int bt = kern::lane::base(static_cast<int>(lw.t_gu));
          Dims de = D;
          if (lw.exp_ff > 0) de.ff = lw.exp_ff;
          bool use_gu4_all = dense::g_expert_gu4 && dense::expert4_gate_up_supported(bt, de.H, lw.slab_gu, de.ff);
          if (use_gu4_all) {
            for (int R_b : buckets) {
              const int rb = std::min(R_b, kGemvRows);
              const kern::Entry* ge = E->reg.find("expert_gate_up", static_cast<uint32_t>(bt), rb, E->cfg.card, E->cfg.sel);
              if (!ge || ge->impl != "dense2") {
                use_gu4_all = false;
                break;
              }
            }
          }
          if (!use_gu4_all) need_lane_canon = true;
        }
      }
      if (mtp && kern::lane::is_lane(static_cast<int>(m_t_gu))) {
        max_lane_slab = std::max(max_lane_slab, m_slab_gu);
        need_lane_canon = true;
      }
      if (need_lane_canon && max_lane_slab > 0 && C_s2 > 0) {
        for (auto& cb : s2_canon) {
          cb.buf = dalloc<uint8_t>(static_cast<size_t>(C_s2) * 2 * static_cast<size_t>(max_lane_slab));
          cb.cells = dalloc<uint64_t>(static_cast<size_t>(C_s2));
          cb.max_cells = C_s2;
          cb.max_slab = max_lane_slab;
        }
      }
    }
    if (E && E->cfg.sel.mode == kern::Mode::Default && !E->cfg.sel.require_batch_invariance) {
      lsa_state.init();
    }
    if (E && E->cfg.sel.mode == kern::Mode::Default && !E->cfg.sel.require_batch_invariance && mtp) {
      const std::array<const gpu::W*, 14> m_weights = {&m_fc_e, &m_fc_h, &m_q, &m_k, &m_v, &m_o, &m_ixq, &m_ixk,
                                                        &m_router, &m_shg, &m_gate_sh, &m_up_sh, &m_down_sh, &m_head};
      uint32_t m_mask = 0;
      for (const gpu::W* w : m_weights) {
        if (!w->d) continue;
        const int fi = dense::tc2_fmt_idx(static_cast<int>(w->type));
        if (fi >= 0) m_mask |= (1u << static_cast<unsigned>(fi));
      }
      if (m_mask) {
        dense::tc2_maybe_autotune(st, &E->reg, &E->cfg.card, m_mask);
        for (const gpu::W* w : m_weights) {
          if (!w->d || dense::tc2_fmt_idx(static_cast<int>(w->type)) < 0) continue;
          for (int b : {2, 4, 8}) {
            GemvArgs a{};
            a.ncols = w->ncols;
            a.total_rows = w->nrows;
            a.rows = b;
            a.nseg = 1;
            a.seg[0].rows = w->nrows;
            a.seg[0].row_bytes = w->row_bytes;
            if (const kern::Entry* e = E->pick("gemv", w->type, b); e && e->impl == dense::kTc2Impl)
              dense::prepare_tc2_dispatch<dense::EpStore>(static_cast<int>(w->type), a, b, st);
            if (const kern::Entry* e = E->pick("gemv_inject", w->type, b); e && e->impl == dense::kTc2Impl)
              dense::prepare_tc2_dispatch<dense::EpInject>(static_cast<int>(w->type), a, b, st);
          }
          if (dense::tc2_16816::r16_enabled()) {
            GemvArgs a16{};
            a16.ncols = w->ncols;
            a16.total_rows = w->nrows;
            a16.rows = 16;
            a16.nseg = 1;
            a16.seg[0].rows = w->nrows;
            a16.seg[0].row_bytes = w->row_bytes;
            if (dense::tc2_16816::supported(static_cast<int>(w->type), a16, 16)) {
              dense::tc2_16816::prepare_ep<dense::EpStore>(static_cast<int>(w->type), a16, 16, st);
              dense::tc2_16816::prepare_ep<dense::EpInject>(static_cast<int>(w->type), a16, 16, st);
            }
          }
        }
      }
    }
    if (E && E->cfg.sel.mode == kern::Mode::Default && !E->cfg.sel.require_batch_invariance) {
      if (dense::tc2x::tx_on() || dense::tc2x::l2_txq_on()) dense::tc2x::tx_init_device();
      dense::p15::init_device();
    }
    short_graphs = sc.qsa_short && sc.diag_s1 == 0;
    long_from.clear();
    const bool need_long = sc.qsa_long && sc.diag_s1 == 0 &&
                           ((!E || E->cfg.max_context > 2048) ||
                            (std::getenv("VX_QSA_LONG_FROM") && *std::getenv("VX_QSA_LONG_FROM")));
    if (need_long) {  // the long class's first position per bucket, measured here
      std::vector<int> bs;
      if (!attached_steps || (vx_s7_opt_on() && n_qsa > 0)) bs = buckets;
      if (mtp) bs.insert(bs.end(), mbuckets.begin(), mbuckets.end());
      const sd::QsaLongCal cal = sd::tree_qsa_long_calibrate(D, bs, nreq_grid(), st);
      for (const auto& [R, from] : cal.min_pos)
        if (from < D.max_blocks * D.ix_ratio) long_from[R] = from;
      std::fprintf(stderr, "%s\n", cal.log.c_str());
      if (const char* f = std::getenv("VX_QSA_LONG_FROM")) {  // diagnosis (bit checks): every bucket 2..8 from this position
        for (int R : bs)
          if (R >= 2 && R <= 8) long_from[R] = std::atoi(f);
        std::fprintf(stderr, "qsa long: VX_QSA_LONG_FROM=%s overrides the measured first positions\n", f);
      }
    }
    auto capture_spec_graph = [&](auto&& fn, bool keep_for_s3) -> cudaGraphExec_t {
      return capture_spec_graph_exec(fn, keep_for_s3);
    };
    struct ResetCap { bool& s; bool& l; bool& lg; ~ResetCap() { s = false; l = false; lg = false; } } reset_cap{cap_short, cap_long, cap_lang_guard};
    // In attached_steps mode, Engine::capture_graphs() runs AFTER spec::capture() for mandatory sv=0 Tree graphs;
    // keep 512 MiB headroom so optional short/long variants never starve mandatory base graph instantiation.
    const size_t kOptGraphMinFreeBytes = attached_steps ? (512ULL << 20) : (192ULL << 20);
    auto opt_vram_ok = [&]() -> bool {
      size_t fb = 0, tb = 0;
      return cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb >= kOptGraphMinFreeBytes;
    };
    bool opt_graph_trimmed = false;
    for (int sv = 0; sv < 3; ++sv) {
      if ((sv == 1 && !short_graphs) || (sv == 2 && long_from.empty())) continue;
      if (sv >= 1 && !opt_vram_ok()) {
        opt_graph_trimmed = true;
        if (sv == 1) short_graphs = false;
        if (sv == 2) long_from.clear();
        continue;
      }
      cap_short = sv == 1;
      cap_long = sv == 2;
      const int key = sv == 1 ? kShortKey : sv == 2 ? kLongKey : 0;
      bool sv_trimmed = false;
      if (!attached_steps) for (int R : buckets) {
        if (sv == 2 && !long_from.count(R)) continue;
        if (sv >= 1 && !opt_vram_ok()) { opt_graph_trimmed = sv_trimmed = true; break; }
        FloorGraphUse floor_use;
        cudaGraphExec_t ge = capture_spec_graph([&] {
          struct Clear { FloorGraphUse*& p; ~Clear() { p = nullptr; } } clear{floor_capture};
          floor_capture = &floor_use;
          enqueue_main(R);
        }, true);
        g_main[R + key] = ge;
        floor_main_use[R + key] = floor_use;
      } else if (vx_s7_opt_on() && (sv == 1 || (sv == 2 && n_qsa > 0)) && E) {
        for (int R : buckets) {
          if (sv == 2 && !long_from.count(R)) continue;
          if (!opt_vram_ok()) { opt_graph_trimmed = sv_trimmed = true; break; }
          for (int timed = 0; timed < (E->cfg.timing ? 2 : 1); ++timed) {
            (timed ? E->tgraphs : E->graphs)[{static_cast<int>(gpu::WindowKind::Tree), R + key}] = E->capture_exec([&] {
              E->enqueue_window(gpu::WindowKind::Tree, R, timed != 0);
            });
          }
        }
      }
      if (mtp)
        for (int R : mbuckets) {
          if (sv == 2 && !long_from.count(R)) continue;
          if (sv >= 1 && !opt_vram_ok()) { opt_graph_trimmed = sv_trimmed = true; break; }
          g_mtp[R + key] = capture_spec_graph([&] { enqueue_mtp(R); }, false);
          if (mtp_prefix_supported()) {
            // Keep every Full graph for continuation/root/draft and unsupported modes.
            // This map does not use main-only FloorGraphUse/capture metadata.
            g_mtp_prefix[R + key] = capture_spec_graph([&] { enqueue_mtp(R, MtpStepKind::PrefixCacheOnly); }, false);
          }
          if (side_mtp_worker && R == 1) {
            g_mtp_nohead[R + key] = capture_spec_graph([&] { enqueue_mtp(R, MtpStepKind::NoHead); }, false);
          }
        }
      if (sv_trimmed) {
        if (sv == 1) short_graphs = false;
        if (sv == 2) long_from.clear();
      }
    }
    if (opt_graph_trimmed) {
      std::fprintf(stderr, "spec: skipped optional short/long graph variants due to tight free VRAM (< %zu MiB); base graphs active\n",
                   kOptGraphMinFreeBytes >> 20);
    }
  }
  void upload_graphs() {
    if (!gpu::Engine::Impl::prewarm_graphs_on() || !st) return;
    for (const auto& [k, ge] : g_main)
      if (ge) VX_CK(cudaGraphUpload(ge, st));
    for (const auto& [k, ge] : g_mtp)
      if (ge) VX_CK(cudaGraphUpload(ge, st));
    for (const auto& [k, ge] : g_mtp_prefix)
      if (ge) VX_CK(cudaGraphUpload(ge, st));
    for (const auto& [k, ge] : g_mtp_nohead)
      if (ge) VX_CK(cudaGraphUpload(ge, st));
    VX_CK(cudaStreamSynchronize(st));
  }
  int bucket_for(const std::vector<int>& bs, int n) const {
    for (int b : bs)
      if (b >= n) return b;
    fail("spec: window of {} rows exceeds the largest bucket {}", n, bs.back());
  }

