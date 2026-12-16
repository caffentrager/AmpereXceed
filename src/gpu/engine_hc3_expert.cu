// Separate No-RDC CUDA translation unit for HC3 grouped routed experts (dp4a / IMMA / NL3 / NL4 / FITQ).
#include "gpu/engine_tu_tables.cuh"
#include "kern/hc3_expert.cuh"
#include "kern/hc3_expert_impl.cuh"

namespace vx::gpu {
void hc3_expert_init_device_tables() { copy_deq_device_tables_tu(); }
}  // namespace vx::gpu

namespace vx::kern::hc3 {

bool launch_gu_to_hbuf(int gu_type, const exec::WindowHeader* hdr, const uint64_t* cp, int64_t slab, int64_t down_row,
                       const float* x, const Dims& d, float* hbuf, int cells, const Scratch& sc,
                       cudaStream_t s, int layer, bool all_vram) {
  static const bool av_q8 = [] {
    const char* e = std::getenv("VX_HC3_ALL_VRAM_Q8");
    return !e || !*e || std::atoi(e) != 0;
  }();
  const int rows = (d.n_used > 0) ? (cells / d.n_used) : 1;
  const bool use_av_q8 = all_vram && av_q8;
  const Knobs& K = knobs();
  const bool ea = !use_av_q8 && early(layer);
  const int base_gu = vx::kern::lane::base(gu_type);
  const bool gu_is_iq4_q4k = (base_gu == T_IQ4_XS || base_gu == T_Q4_K);
  const int def_gu = gu_is_iq4_q4k ? 2 : 1;
  const int gsel = ea ? K.early_gu : (K.gu_set ? K.gu : (use_av_q8 ? def_gu : (gu_is_iq4_q4k ? 2 : K.gu)));
  const uint64_t gu_mask = K.gu_types | K.gu_types_v4;
  const bool gu_q8_dis = (base_gu == T_Q8_0) && !q8_on();
  const bool gu_nvfp4_dis = (base_gu == T_MXFP4 || base_gu == T_NVFP4) && !nvfp4_on(rows);
  const bool gu_iq4_dis = gu_is_iq4_q4k && !iq4_q4k_on(rows);
  const int gum = (!gu_q8_dis && !gu_nvfp4_dis && !gu_iq4_dis && ((gu_mask >> base_gu) & 1ull)) ? gsel : 0;
  if (gum == 0) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) dev = 0;
  int cc_maj = 7, cc_min = 0;
  (void)cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev);
  (void)cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, dev);
  const int cc = cc_maj * 10 + cc_min;
  const int max_bps = (cc >= 80) ? 4 : 3;
  int sms = 80, bps1 = 3, bps2 = 3, bps_g3 = 3, bps_imma = 2;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) sms = 80;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps1, gulop_kernel<21, 1, false>, 256, 0) != cudaSuccess || bps1 <= 0)
    bps1 = 3;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps2, gulop_kernel<21, 2, false>, 256, 0) != cudaSuccess || bps2 <= 0)
    bps2 = bps1;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps_g3, gulop_g3_kernel<16, 1>, 256, 0) != cudaSuccess || bps_g3 <= 0)
    bps_g3 = bps1;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps_imma, gulop_imma16832_cta_kernel<21, 1, false>, 256, 0) != cudaSuccess ||
      bps_imma <= 0)
    bps_imma = 2;
  bps1 = std::clamp(bps1, 1, max_bps);
  bps2 = std::clamp(bps2, 1, max_bps);
  bps_g3 = std::clamp(bps_g3, 1, max_bps);
  bps_imma = std::clamp(bps_imma, 1, max_bps);
  const bool gu_fitq = quant::fitq::is_fitq(gu_type) && ((d.H % 128) == 0);
  const int64_t nx = gu_fitq ? 0 : (static_cast<int64_t>(rows) * d.H);
  prep_kernel<<<1 + static_cast<unsigned>((nx + 255) / 256), 256, 0, s>>>(
      hdr, cp, cells, d.n_used, sc.groups, x, nx, sc.xq, gum == 2 ? sc.xq2 : nullptr);
  if (gu_fitq) {
    const unsigned qblks = static_cast<unsigned>((static_cast<int64_t>(rows) * (d.H / 128) + 7) / 8);
    fitq_k::fitq_hc3_quant_x_kernel<<<qblks, 256, 0, s>>>(
        hdr, x, d.H, rows, reinterpret_cast<fitq_k::FitqAct128*>(sc.xq));
  }
  Layout lay{slab, 2 * slab, slab / d.ff, down_row, d.ff, d.H, vx::kern::lane::base(gu_type), 0};
  const Groups* G = sc.groups;
  const bool is_g3 = vx::kern::lane::is_nl3(gu_type) || vx::kern::lane::is_nl4(gu_type);
  const int im_mode = imma_mode();
  const bool use_imma = (cc >= 80) && compiled_imma_sm80(dev) &&
                        (im_mode == 2 || (im_mode == 3 && rows >= 4) || (im_mode == 1 && rows >= 8));
  const int bps = use_imma ? bps_imma : (is_g3 ? (gum == 2 ? std::min(bps_g3, bps2) : bps_g3) : (gum == 2 ? bps2 : bps1));
  const unsigned nb = static_cast<unsigned>(bps * sms);
  switch (gu_type) {
#define VX_HC3_GU_CASE(T) case T: launch_gulop<T>(gum, nb, s, G, sc, lay, K.guw, use_imma); break;
    VX_HC3_GU_CASE(12) VX_HC3_GU_CASE(16) VX_HC3_GU_CASE(17) VX_HC3_GU_CASE(18) VX_HC3_GU_CASE(21) VX_HC3_GU_CASE(22) VX_HC3_GU_CASE(23)
#undef VX_HC3_GU_CASE
    case T_Q8_0: launch_gulop<kGulQ8>(gum, nb, s, G, sc, lay, K.guw, use_imma); break;
    case T_MXFP4: launch_gulop<kGulMxfp4>(gum, nb, s, G, sc, lay, K.guw, use_imma); break;
    case T_NVFP4: launch_gulop<kGulNvfp4>(gum, nb, s, G, sc, lay, K.guw, use_imma); break;
    case vx::kern::lane::kIQ3_XXS_L4: launch_gulop<18, true>(gum, nb, s, G, sc, lay, K.guw, use_imma); break;
    case vx::kern::lane::kIQ3_S_L4: launch_gulop<21, true>(gum, nb, s, G, sc, lay, K.guw, use_imma); break;
    case vx::kern::lane::kIQ2_S_L4: launch_gulop<22, true>(gum, nb, s, G, sc, lay, K.guw, use_imma); break;
    case vx::kern::lane::kNL3_32: launch_g3<32>(gum, nb, s, G, sc, lay, K.guw, use_imma); break;
    case vx::kern::lane::kNL3_16: launch_g3<16>(gum, nb, s, G, sc, lay, K.guw, use_imma); break;
    case vx::kern::lane::kNL3_8: launch_g3<8>(gum, nb, s, G, sc, lay, K.guw, use_imma); break;
    case vx::kern::lane::kNL4_32: launch_g4<32>(gum, nb, s, G, sc, lay, K.guw, use_imma); break;
    case vx::kern::lane::kNL4_16: launch_g4<16>(gum, nb, s, G, sc, lay, K.guw, use_imma); break;
#define VX_HC3_FQ_CASE(T)                                                                                            \
  case T:                                                                                                            \
    fitq_k::launch_fitq_hc3_gulop<T>(                                                                                \
        nb, dev, cc, sms, rows, s, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok,                               \
        reinterpret_cast<const fitq_k::FitqAct128*>(sc.xq), lay.up_off, lay.gu_row, lay.n_ff, lay.n_embd,            \
        sc.gate, sc.up);                                                                                             \
    break;
    VX_HC3_FQ_CASE(T_FITQ_T2) VX_HC3_FQ_CASE(T_FITQ_T2P5) VX_HC3_FQ_CASE(T_FITQ_T3)
    VX_HC3_FQ_CASE(T_FITQ_T3P5) VX_HC3_FQ_CASE(T_FITQ_T4) VX_HC3_FQ_CASE(T_FITQ_T5)
#undef VX_HC3_FQ_CASE
    default: fail("hc3: no gulop kernel for ggml type {}", gu_type);
  }
  const unsigned sw_blocks = static_cast<unsigned>((static_cast<int64_t>(cells) * d.ff + 255) / 256);
  swiglu_cells_kernel<<<sw_blocks, 256, 0, s>>>(sc.gate, sc.up, G->grp_start, &G->n_groups, G->ent_dst, d.ff, hbuf);
  return true;
}

void kcheck_prep(unsigned grid, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int cells, int n_used,
                 Groups* G, const float* x, int64_t nx, block_q8_1* xq, block_q8_1* xq2) {
  prep_kernel<<<grid, 256>>>(hdr, cell_ptr, cells, n_used, G, x, nx, xq, xq2);
}

void kcheck_fitq_imma_pair(int ftype, int Rcur, int cells, int n_ff, int n_embd, int64_t slab, int64_t gu_rb, int64_t dn_rb,
                           const exec::WindowHeader* dhdr, const float* dx, const Scratch& sc, float* dref, float* dim,
                           std::vector<float>& hg_ref, std::vector<float>& hu_ref,
                           std::vector<float>& hg_im, std::vector<float>& hu_im,
                           std::vector<float>& href_v, std::vector<float>& him_v,
                           bool run_fused, std::vector<float>* out_fused_v) {
  const Groups* G = sc.groups;
  const unsigned qblks = static_cast<unsigned>((static_cast<int64_t>(Rcur) * (n_embd / 128) + 7) / 8);
  fitq_k::fitq_hc3_quant_x_kernel<<<qblks, 256>>>(dhdr, dx, n_embd, Rcur,
                                                  reinterpret_cast<fitq_k::FitqAct128*>(sc.xq));
  const auto* xq = reinterpret_cast<const fitq_k::FitqAct128*>(sc.xq);
  auto* hq = reinterpret_cast<fitq_k::FitqAct128*>(sc.hq);
  const size_t gu_elems = static_cast<size_t>(cells) * n_ff;
  const size_t dn_elems = static_cast<size_t>(cells) * n_embd;
  switch (ftype) {
#define XFI(T)                                                                                                          \
  case T:                                                                                                               \
    fitq_k::fitq_hc3_gulop_kernel<T><<<16, 256>>>(G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, xq, slab, gu_rb, \
                                                  n_ff, n_embd, sc.gate, sc.up);                                        \
    VX_CK(cudaMemcpy(hg_ref.data(), sc.gate, gu_elems * sizeof(float), cudaMemcpyDeviceToHost));                        \
    VX_CK(cudaMemcpy(hu_ref.data(), sc.up, gu_elems * sizeof(float), cudaMemcpyDeviceToHost));                          \
    fitq_k::fitq_hc3_swiglu_entries_kernel<<<static_cast<unsigned>(cells), 256>>>(sc.gate, sc.up, G->grp_start,         \
                                                                                  &G->n_groups, n_ff, hq);              \
    fitq_k::fitq_hc3_exp_down_kernel<T><<<dim3(static_cast<unsigned>((n_embd + 7) / 8), 4), 256>>>(                     \
        G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, hq, 2 * slab, dn_rb, n_ff, n_embd, dref);                   \
    fitq_k::fitq_hc3_exp_down_imma16832_kernel<T><<<dim3(static_cast<unsigned>((n_embd + 63) / 64), 4), 128>>>(         \
        G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, hq, 2 * slab, dn_rb, n_ff, n_embd, dim);                    \
    VX_CK(cudaMemset(sc.gate, 0, gu_elems * sizeof(float)));                                                            \
    VX_CK(cudaMemset(sc.up, 0, gu_elems * sizeof(float)));                                                              \
    fitq_k::fitq_hc3_gulop_imma16832_kernel<T><<<16, 128>>>(G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, xq,     \
                                                            slab, gu_rb, n_ff, n_embd, sc.gate, sc.up);                 \
    break;
    XFI(T_FITQ_T2) XFI(T_FITQ_T2P5) XFI(T_FITQ_T3) XFI(T_FITQ_T3P5) XFI(T_FITQ_T4) XFI(T_FITQ_T5)
#undef XFI
    default: break;
  }
  VX_CK(cudaGetLastError());
  VX_CK(cudaMemcpy(href_v.data(), dref, dn_elems * sizeof(float), cudaMemcpyDeviceToHost));
  VX_CK(cudaMemcpy(him_v.data(), dim, dn_elems * sizeof(float), cudaMemcpyDeviceToHost));
  VX_CK(cudaMemcpy(hg_im.data(), sc.gate, gu_elems * sizeof(float), cudaMemcpyDeviceToHost));
  VX_CK(cudaMemcpy(hu_im.data(), sc.up, gu_elems * sizeof(float), cudaMemcpyDeviceToHost));
  if (run_fused && out_fused_v) {
    VX_CK(cudaMemset(dim, 0, static_cast<size_t>(cells) * n_embd * sizeof(float)));
    auto* hq_sc = reinterpret_cast<fitq_k::FitqAct128*>(sc.hq);
    switch (ftype) {
#define XFAF(T)                                                                                                         \
  case T: {                                                                                                             \
    const bool hq_ready = fitq_k::launch_fitq_ampere_gu_swiglu<T>(                                                      \
        4, Rcur, nullptr, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, xq,                                       \
        slab, gu_rb, n_ff, n_embd, sc.gate, cells, hq_sc);                                                              \
    fitq_k::launch_fitq_ampere_down_fused<T>(4, nullptr, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, sc.gate,   \
                                             2 * slab, dn_rb, n_ff, n_embd, dim,                                        \
                                             Rcur, cells, hq_sc, hq_ready);                                             \
    break;                                                                                                              \
  }
      XFAF(T_FITQ_T2) XFAF(T_FITQ_T2P5) XFAF(T_FITQ_T3) XFAF(T_FITQ_T3P5) XFAF(T_FITQ_T4) XFAF(T_FITQ_T5)
#undef XFAF
      default: break;
    }
    VX_CK(cudaGetLastError());
    VX_CK(cudaMemcpy(out_fused_v->data(), dim, out_fused_v->size() * sizeof(float), cudaMemcpyDeviceToHost));
  }
}

void kcheck_nl_gulop(int nl_type, const Groups* dG, const block_q8_1* dxq, const block_q8_1* dxq2,
                     const Layout& L, float* dgate, float* dup, bool use_imma) {
  if (use_imma) {
    if (nl_type == 56)
      gulop_g4_imma16832_cta_kernel<32, 2><<<16, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, dxq, dxq2, L, dgate, dup, 1);
    else
      gulop_g4_imma16832_cta_kernel<16, 2><<<16, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, dxq, dxq2, L, dgate, dup, 1);
    return;
  }
  if (nl_type == 51)
    gulop_g3_kernel<32, 2><<<16, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, dxq, dxq2, L, dgate, dup, 1, 1);
  else if (nl_type == 52)
    gulop_g3_kernel<16, 2><<<16, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, dxq, dxq2, L, dgate, dup, 1, 1);
  else if (nl_type == 53)
    gulop_g3_kernel<8, 2><<<16, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, dxq, dxq2, L, dgate, dup, 1, 1);
  else if (nl_type == 56)
    gulop_g4_kernel<32, 2><<<16, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, dxq, dxq2, L, dgate, dup, 1, 1);
  else
    gulop_g4_kernel<16, 2><<<16, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, dxq, dxq2, L, dgate, dup, 1, 1);
}

void kcheck_imma16832_tile(const int32_t* dA, const int32_t* dB, int32_t* dD) {
  gulop_g3_imma16832_kernel<<<1, 32>>>(dA, dB, dD);
}

void kcheck_gulop_multi(int ftype, unsigned grid, bool multi_opt, const Groups* dG, const block_q8_1* dxq,
                        const Layout& L, float* dg, float* du) {
  if (ftype == 21) {
    if (multi_opt)
      gulop_kernel<21, 1, true, true><<<grid, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, dxq, nullptr, L, dg, du, 1);
    else
      gulop_kernel<21, 1, true, false><<<grid, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, dxq, nullptr, L, dg, du, 1);
  } else {
    if (multi_opt)
      gulop_g3_kernel<32, 1, true><<<grid, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, dxq, nullptr, L, dg, du, 1, 1);
    else
      gulop_g3_kernel<32, 1, false><<<grid, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, dxq, nullptr, L, dg, du, 1, 0);
  }
}

void kcheck_hc3_v4_imma_cmp(int gu_t, const Scratch& sc, const Layout& L,
                            float* dg0, float* du0, float* dg1, float* du1) {
  if (gu_t == T_Q8_0) {
    gulop_kernel<kGulQ8, 1><<<64, 256>>>(sc.groups->grp_ptr, sc.groups->grp_start, &sc.groups->n_groups, sc.groups->ent_tok, sc.xq, nullptr, L, dg0, du0, 1);
    gulop_imma16832_cta_kernel<kGulQ8, 1><<<64, 256>>>(sc.groups->grp_ptr, sc.groups->grp_start, &sc.groups->n_groups, sc.groups->ent_tok, sc.xq, nullptr, L, dg1, du1, 1);
  } else if (gu_t == T_MXFP4) {
    gulop_kernel<kGulMxfp4, 1><<<64, 256>>>(sc.groups->grp_ptr, sc.groups->grp_start, &sc.groups->n_groups, sc.groups->ent_tok, sc.xq, nullptr, L, dg0, du0, 1);
    gulop_imma16832_cta_kernel<kGulMxfp4, 1><<<64, 256>>>(sc.groups->grp_ptr, sc.groups->grp_start, &sc.groups->n_groups, sc.groups->ent_tok, sc.xq, nullptr, L, dg1, du1, 1);
  } else if (gu_t == T_NVFP4) {
    gulop_kernel<kGulNvfp4, 1><<<64, 256>>>(sc.groups->grp_ptr, sc.groups->grp_start, &sc.groups->n_groups, sc.groups->ent_tok, sc.xq, nullptr, L, dg0, du0, 1);
    gulop_imma16832_cta_kernel<kGulNvfp4, 1><<<64, 256>>>(sc.groups->grp_ptr, sc.groups->grp_start, &sc.groups->n_groups, sc.groups->ent_tok, sc.xq, nullptr, L, dg1, du1, 1);
  } else if (gu_t == T_IQ4_XS) {
    gulop_kernel<23, 1><<<64, 256>>>(sc.groups->grp_ptr, sc.groups->grp_start, &sc.groups->n_groups, sc.groups->ent_tok, sc.xq, nullptr, L, dg0, du0, 1);
    gulop_imma16832_cta_kernel<23, 1><<<64, 256>>>(sc.groups->grp_ptr, sc.groups->grp_start, &sc.groups->n_groups, sc.groups->ent_tok, sc.xq, nullptr, L, dg1, du1, 1);
  } else {
    gulop_kernel<12, 1><<<64, 256>>>(sc.groups->grp_ptr, sc.groups->grp_start, &sc.groups->n_groups, sc.groups->ent_tok, sc.xq, nullptr, L, dg0, du0, 1);
    gulop_imma16832_cta_kernel<12, 1><<<64, 256>>>(sc.groups->grp_ptr, sc.groups->grp_start, &sc.groups->n_groups, sc.groups->ent_tok, sc.xq, nullptr, L, dg1, du1, 1);
  }
}

void kcheck_hc3_v4_2l_run(int gu_t, int dn_t, int cells, const Dims& d, const Scratch& sc, const Layout& L, float* d_ygot) {
  if (gu_t == T_Q8_0)
    gulop_kernel<kGulQ8, 2><<<64, 256>>>(sc.groups->grp_ptr, sc.groups->grp_start, &sc.groups->n_groups, sc.groups->ent_tok, sc.xq, sc.xq2, L, sc.gate, sc.up, 1);
  else if (gu_t == T_MXFP4)
    gulop_kernel<kGulMxfp4, 2><<<64, 256>>>(sc.groups->grp_ptr, sc.groups->grp_start, &sc.groups->n_groups, sc.groups->ent_tok, sc.xq, sc.xq2, L, sc.gate, sc.up, 1);
  else if (gu_t == T_NVFP4)
    gulop_kernel<kGulNvfp4, 2><<<64, 256>>>(sc.groups->grp_ptr, sc.groups->grp_start, &sc.groups->n_groups, sc.groups->ent_tok, sc.xq, sc.xq2, L, sc.gate, sc.up, 1);
  else if (gu_t == T_IQ4_XS)
    gulop_kernel<23, 2><<<64, 256>>>(sc.groups->grp_ptr, sc.groups->grp_start, &sc.groups->n_groups, sc.groups->ent_tok, sc.xq, sc.xq2, L, sc.gate, sc.up, 1);
  else
    gulop_kernel<12, 2><<<64, 256>>>(sc.groups->grp_ptr, sc.groups->grp_start, &sc.groups->n_groups, sc.groups->ent_tok, sc.xq, sc.xq2, L, sc.gate, sc.up, 1);
  const unsigned sw_b = static_cast<unsigned>((static_cast<int64_t>(cells) * d.ff + 255) / 256);
  swiglu_q8_2l_entries_kernel<<<sw_b, 256>>>(sc.gate, sc.up, sc.groups->grp_start, &sc.groups->n_groups, d.ff, sc.hq, sc.hq2);
  const dim3 dn_grid(static_cast<unsigned>((d.H + 31) / 32), static_cast<unsigned>(cells));
  if (dn_t == T_Q8_0)
    exp_down_pre2_kernel<8, 2><<<dn_grid, 256>>>(sc.groups->grp_ptr, sc.groups->grp_start, &sc.groups->n_groups, sc.groups->ent_dst, sc.hq, sc.hq2, L, d_ygot);
  else if (dn_t == T_MXFP4)
    exp_down_pre2_kernel<39, 2><<<dn_grid, 256>>>(sc.groups->grp_ptr, sc.groups->grp_start, &sc.groups->n_groups, sc.groups->ent_dst, sc.hq, sc.hq2, L, d_ygot);
  else if (dn_t == T_NVFP4)
    exp_down_pre2_kernel<54, 2><<<dn_grid, 256>>>(sc.groups->grp_ptr, sc.groups->grp_start, &sc.groups->n_groups, sc.groups->ent_dst, sc.hq, sc.hq2, L, d_ygot);
  else
    exp_down_pre2_kernel<20, 2><<<dn_grid, 256>>>(sc.groups->grp_ptr, sc.groups->grp_start, &sc.groups->n_groups, sc.groups->ent_dst, sc.hq, sc.hq2, L, d_ygot);
}

}  // namespace vx::kern::hc3
