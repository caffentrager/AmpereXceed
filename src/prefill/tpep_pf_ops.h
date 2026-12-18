#pragma once
// Separate fast-compiling CUDA TU declarations for 4x V100 NVLink TP+EP S4 prefill:
// - Q8S (16B-aligned Split-Q8_0) Volta TC GEMM for Patch 15e HC down/up
// - TP-4 GDN WY 32-row chunked TC recurrence (<4, 12, 2560>)
// - TP-4 QSA Tensor-Core G=6 attention (opt-in/tunable)
// - EP-filtered MoE routing plan + dynamic-row silu_mul / prep_x
// - NVLink P2P AllReduce + fused HC inject / MoE combine + vocab-sharded logits gather
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "core/kv_mode.h"
#include "exec/window.h"
#include "kern/kcommon.cuh"
#include "kern/pf_gemm.cuh"
#include "kern/pf_ops.cuh"

namespace vx::gpu {

static constexpr int kPfTpMaxWorld = 8;
static constexpr int kPfTpFlagStride64 = 16;  // 128 B cache-line separated uint64_t flags

struct PfTpEpView {
  int rank = 0;
  int world = 1;
  int host_mode = 0;  // 0 = direct NVLink P2P, 1 = mapped pinned host fallback
  int H = 0;
  int HC = 0;
  int ar_cap_rows = 0;
  int tp_head_off = 0;
  int tp_head_nrows = 0;
  int vocab_full = 0;
  float* peer_ybuf[kPfTpMaxWorld][2];   // [rank][slot]: [ar_cap_rows * H] floats
  float* peer_rbuf[kPfTpMaxWorld][2];   // [rank][slot]: [ar_cap_rows * (H / world)] floats (RS-AG & SP route pack)
  float* peer_hyper[kPfTpMaxWorld];     // [rank]: [C * HC * H] floats (SP end-of-pass hyper AllGather)
  uint64_t* peer_flag[kPfTpMaxWorld];   // [rank]: [4][world][kPfTpFlagStride64] uint64_t
  unsigned long long* local_timeout = nullptr;  // [1] sticky timeout indicator
  float* term_logits = nullptr;         // terminal rank: [logit_rows * vocab_full]
  uint64_t* term_logits_flag = nullptr; // terminal rank: [2][world][kPfTpFlagStride64]
  // Copy-Engine DMA + 4-rank parallel host AVX2/F16C staging (host_mode != 0)
  void (*host_barrier_fn)(void*) = nullptr;
  void* host_barrier_ctx = nullptr;
  float* local_ybuf[2] = {nullptr, nullptr};     // rank's own VRAM ybuf_ar[0..1]
  float* local_rbuf[2] = {nullptr, nullptr};     // rank's own VRAM rbuf_ar[0..1]
  float* host_red_buf[2] = {nullptr, nullptr};   // shared pinned host [ar_cap_rows * H]
  int32_t* host_meta_ch[2] = {nullptr, nullptr}; // shared pinned host [ar_cap_rows * k_cap]
  float* host_meta_wt[2] = {nullptr, nullptr};   // shared pinned host [ar_cap_rows * k_cap]
  float* host_meta_sg[2] = {nullptr, nullptr};   // shared pinned host [ar_cap_rows]
};

__host__ __device__ __forceinline__ void pf_tpep_sp_range(int rank, int world, int n, int& r_lo, int& n_loc) {
  const int base = n / world, rem = n % world;
  r_lo = rank * base + (rank < rem ? rank : rem);
  n_loc = base + (rank < rem ? 1 : 0);
}

void pf_tpep_init_kernel_attrs(int optin_smem);
bool pf_tpep_sp_enabled();
bool pf_tpep_fp16_wire_enabled(bool hilo);
bool pf_tpep_cublas_fmt_supported(uint32_t type);
bool pf_tpep_can_skip_prep_dense_ex(int dev, bool hilo, int n_tok, int K, size_t max_w_elems,
                                    bool all_native_ok, bool all_cublas_ok, cudaStream_t s);
void pf_tpep_cublas_set_active(int dev, bool active);
void pf_tpep_cublas_invalidate_x(int dev);
void pf_tpep_clear_moe_ntiles(int dev);
bool pf_tpep_is_t64_ntiles(const int32_t* n_tiles);
void pf_tpep_prof_set_dev(int dev);
void pf_tpep_prof_dump(const char* tag);
void pf_tpep_shared_device_enter(int dev);
void pf_tpep_shared_device_leave(int dev);
bool pf_tpep_device_shared(int dev);
bool pf_tpep_can_hc_f16_io(int dev, int n_tok, int K, int up_k, size_t max_w_elems,
                           bool down_native_ok, bool up_native_ok, bool all_cublas_ok, cudaStream_t s);
void pf_tpep_rebind_normed_f16(int dev, const float* normed, int HCH, int n_tok, cudaStream_t s);
// Synthetic GPU regression test verifying external FP16 x_hi_ext preservation across down(EPI_SILU_DIV4)->inject->up.
// Returns 1 when executed, 0 when cuBLAS is unavailable/disabled, or -1 when external cache registration failed.
int pf_tpep_kcheck_hc_ext_cache(int dev, double* down_rel_out, double* inj_rel_out, double* up_rel_out);
bool pf_tpep_f32_pair_f16x(int dev, const uint8_t* w1, int64_t rb1, const uint8_t* w2, int64_t rb2,
                           const float* raw_x, int64_t raw_ldx, int n_tok, int M, int K,
                           float* y1, int64_t ldy1, float* y2, int64_t ldy2, cudaStream_t s);

// Stage A1 unified external S4 workspace slices (eliminates 415 MB side-channel cudaMalloc fallback cliffs).
struct PfFitqImmaExtWs {
  void* xq = nullptr;
  size_t xq_bytes = 0;
  void* hq = nullptr;
  size_t hq_bytes = 0;
  __half* y_f16 = nullptr;
  size_t y_elems = 0;
  int32_t* inv_pos = nullptr;
  size_t inv_elems = 0;
  void* chunks = nullptr;
  int chunks_cap = 0;
  int32_t* meta = nullptr;  // >= 16 int32_t
};
void pf_ampere_fitq_imma_bind_ext_ws(int dev, const PfFitqImmaExtWs* ws);
bool pf_ampere_fitq_imma_env_enabled(int dev);

struct PfGdnAmpereExtWs {
  void* base = nullptr;
  size_t bytes = 0;
};
void pf_ampere_gdn_bind_ext_ws(int dev, const PfGdnAmpereExtWs* ws);

struct PfQ8ImmaExtWs {
  void* base = nullptr;
  size_t bytes = 0;
};
void pf_ampere_q8_imma_bind_ext_ws(int dev, const PfQ8ImmaExtWs* ws);
void pf_ampere_q8_imma_set_ext_protected(int dev, bool protect);

// Stage A4 hook: optional Ampere transposed head-major GDN conv (returns false -> default pf_gdn_conv_tiled_kernel).
bool pf_tpep_try_gdn_conv_ampere(int dev, int cc_major, const exec::WindowHeader* hdr, const exec::Row* rows,
                                 const int32_t* gfirst, const exec::RequestSlot* slots, kern::Pools p, int gl,
                                 const float* qkv, const float* conv_w, kern::Dims d, int n_rows,
                                 float* conv_out, cudaStream_t s);

// Patch 15e 16B-aligned Split-Q8_0 (Q8S) Volta TC GEMM (bit-identical to pf_gemm_kernel<T_Q8_0>)
void pf_launch_hc_q8s(const kern::PfGemmArgs& a, bool is_up, dim3 grid, cudaStream_t s);
// FP16-output cuBLAS fast path for hc.up (writes __half[n * HCH] directly = half write BW + FP16 TC epilogue)
bool pf_hc_up_q8s_f16_out(int dev, const kern::PfGemmArgs& a, __half* y_f16, cudaStream_t s);
bool pf_hc_up_mix_q8s_f16_fused(int dev, const exec::WindowHeader* hdr, const kern::PfGemmArgs& a,
                                const __half* normed_f16, kern::Dims d, float* mixed, cudaStream_t s);

// TP-4 GDN chunked TC recurrence for (HK=4, HV=12, CC=2560) and native Ampere 2-stage m16n8k16 GDN
void pf_launch_gdn_gch_tpep(bool use_gch6, dim3 grid, cudaStream_t s,
                            const kern::PfGroup* groups, const exec::RequestSlot* slots, kern::Pools p, int gl,
                            const float* conv_out, const float* a_in, const float* b_in,
                            const float* A, const float* dt_bias, kern::Dims d, float* o_out,
                            int gch_min, unsigned* flag, int max_group_rows = 0);

// Native Ampere QSA Prefill Attention (FA2 dense causal for pos < 2048 + coalesced cp.async sparse for pos >= 2048)
bool pf_tpep_try_launch_qsa_attn_ampere(int cc_major, int optin_smem, bool is_dense_causal, int n_rows, cudaStream_t s,
                                        const exec::WindowHeader* hdr, const exec::Row* rows,
                                        const exec::RequestSlot* slots, kern::Pools p, int ql,
                                        const float* q, const float* qg, const int32_t* sel, const int32_t* n_sel,
                                        int sel_stride, kern::Dims d, float* att, bool hilo);

// TP-4 QSA Tensor Core attention for G = 6 (q_heads = 6, kv_heads = 1, hd = 256) and G = 4 (Qwen4)
bool pf_tpep_qsa_attn_tc_g6_supported(vx::KvMode kv_mode, int cc_major, int optin_smem);
void pf_launch_qsa_attn_tc_g6(dim3 grid, cudaStream_t s, const exec::WindowHeader* hdr, const exec::Row* rows,
                              const exec::RequestSlot* slots, kern::Pools p, int ql, const float* q, const float* qg,
                              const int32_t* sel, const int32_t* n_sel, int sel_stride, kern::Dims d, float* att,
                              bool hilo = true);
bool pf_tpep_qsa_attn_tc_g4_supported(vx::KvMode kv_mode, int cc_major, int optin_smem);
void pf_launch_qsa_attn_tc_g4(dim3 grid, cudaStream_t s, const exec::WindowHeader* hdr, const exec::Row* rows,
                              const exec::RequestSlot* slots, kern::Pools p, int ql, const float* q, const float* qg,
                              const int32_t* sel, const int32_t* n_sel, int sel_stride, kern::Dims d, float* att,
                              bool hilo = true);

// EP-filtered MoE hist + plan + scatter for local slice [ep_lo, ep_hi)
void pf_tpep_moe_plan(const int32_t* chosen, int cells, int ep_lo, int ep_hi, const uint64_t* eptr,
                      int32_t* cnt, int32_t* off, int32_t* fill, kern::PfTile* tiles, int32_t* n_tiles,
                      unsigned long long* route, unsigned int* flags, int32_t* order, cudaStream_t s,
                      bool allow_t64 = true);

// Fused gate_exps + up_exps + silu_mul writing directly to hbuf (implemented in engine_pf_gemm.cu)
bool pf_tpep_launch_moe_gu_silu(uint32_t type, const kern::PfGemmArgs& a, int64_t slab_gu, float* hbuf,
                                dim3 grid, cudaStream_t s);

// Ampere+ (sm_80+) cuBLAS Grouped-Batched FP16 Tensor Core FITQ MoE prefill fast path (--opt-in pf_hi):
// Dequantizes active experts once in the rotated basis, runs cublasGemmGroupedBatchedEx for stacked [gate;up] & down,
// and combines directly with zero 64-bit atomics (supports both single-GPU and multi-GPU TP-EP [ep_lo, ep_lo+n_local)).
bool pf_ampere_fitq_cublas_moe_available(int dev, int cc_major, uint32_t t_gu, uint32_t t_down,
                                         int n_f, int n_local, int H, int ff, int k_keep, int npos);
bool pf_ampere_fitq_cublas_moe_run(int dev, uint32_t t_gu, uint32_t t_down,
                                   const float* raw_x, int64_t raw_ldx,
                                   const int32_t* fill_cnt, const int32_t* off, const int32_t* order,
                                   const int32_t* n_tiles,
                                   const uint64_t* eptr, int ep_lo, int64_t slab_gu, int64_t gu_row, int64_t down_row,
                                   int n_f, int n_local, int H, int ff, int k_keep, int npos,
                                   unsigned int* d_flags, cudaStream_t s);
void pf_ampere_fitq_cublas_combine(int dev, const exec::WindowHeader* hdr, int n_f, int k_keep,
                                   const float* wts, const float* sg, const float* shared,
                                   const float* inj, kern::Dims d, float* hyper, cudaStream_t s);
void pf_ampere_fitq_cublas_combine_hc_norm(int dev, const exec::WindowHeader* hdr, int n_f, int k_keep,
                                           const float* wts, const float* sg, const float* shared,
                                           const float* inj, const float* next_nw, kern::Dims d,
                                           float* hyper, float* normed, bool want_xhi, bool normed_as_f16,
                                           cudaStream_t s);
void pf_ampere_fitq_cublas_to_yfx(int dev, int n_f, int k_keep, const float* wts, int H,
                                  unsigned long long* yfx, cudaStream_t s);

// Track B1 + v4: Vectorized float4/FP16 prefill glue kernels + zero-copy cuBLAS x_hi cache (--opt-in pf_hi)
void pf_hc_norm_f16_fused(int dev, const exec::WindowHeader* hdr, const float* hyper, const float* w,
                          kern::Dims d, int n, float* normed, bool want_xhi, cudaStream_t s,
                          bool normed_as_f16 = false);
void pf_inject_hc_norm_f16_fused(int dev, const exec::WindowHeader* hdr, const float* y, const float* inj,
                                 const float* w, kern::Dims d, int n, float* hyper, float* normed,
                                 bool want_xhi, cudaStream_t s, bool normed_as_f16 = false);
void pf_hc_mix_f16_fused(int dev, const exec::WindowHeader* hdr, const float* mw, const float* normed,
                         kern::Dims d, int n, float* mixed, bool want_xhi, cudaStream_t s,
                         bool io_f16 = false);
void pf_gdn_out_norm_f16_fused(int dev, const exec::WindowHeader* hdr, const float* o, const float* z,
                               const float* w, kern::Dims d, int n, float* ob2, bool want_xhi, cudaStream_t s,
                               bool skip_f32 = false);
void pf_silu_mul_f16_fused(int dev, const exec::WindowHeader* hdr, const float* g, const float* u,
                           int fs, int n, float* hs, bool want_xhi, cudaStream_t s,
                           bool skip_f32 = false);
void pf_inject_v4_fused(const exec::WindowHeader* hdr, const float* y, const float* inj,
                        kern::Dims d, int n, float* hyper, cudaStream_t s);
bool pf_ampere_q8_imma_try_dense(const kern::PfGemmArgs& a, cudaStream_t s, int cc);
bool pf_ampere_dense_imma_try(uint32_t type, const kern::PfGemmArgs& a, cudaStream_t s, int cc);

// Dynamic-row SiLU*mul (supports in-place h == g) and dynamic-row prep_x gated on n_tiles[1]
void pf_tpep_silu_mul_dyn(const float* g, const float* u, int ff, float* h, int max_npos,
                          const int32_t* n_tiles, const int32_t* order, cudaStream_t s);
void pf_tpep_prep_x_dyn(const float* x, int K, int max_npos, const int32_t* n_tiles, const int32_t* order,
                        __half* xh, __half* xl, float* xs, float* xsum, cudaStream_t s);

// Sequence-Parallel HC mix + NVLink AllGather / ReduceScatter+Inject / End-of-pass Hyper AllGather
void pf_tpep_hc_mix_sp(const float* mw, const float* normed, kern::Dims d, int n_loc,
                       float* wire_out, float* fp32_loc_out, bool hilo, cudaStream_t s);
void pf_tpep_ag_mixed(const PfTpEpView& view, int slot, uint64_t seq, int n, float* mixed,
                      bool hilo, cudaStream_t s);
void pf_tpep_ag_ffn(const PfTpEpView& view, int slot, uint64_t seq, int n, int k_keep, float* mixed,
                    int32_t* chosen, float* wts, float* sg, bool hilo, cudaStream_t s);
void pf_tpep_rs_inject(const PfTpEpView& view, int slot, uint64_t seq, int n, const float* inj_loc,
                       float* hy, bool hilo, cudaStream_t s, bool repro_or_exact = false);
void pf_tpep_moe_combine_rs_inject(const PfTpEpView& view, int slot, uint64_t seq, int n,
                                   unsigned long long* yfx, const float* sg, const float* shared,
                                   int sh_sharded, const float* inj_loc, float* hy, bool hilo, cudaStream_t s,
                                   bool repro_or_exact = false);
void pf_tpep_pack_ybuf(const float* src, float* dst, int H, int n, bool fp16_wire, cudaStream_t s);
void pf_tpep_allgather_hyper(const PfTpEpView& view, uint64_t seq0, int r0, int n, float* hyper_base, cudaStream_t s);

// Non-SP NVLink P2P AllReduce + fused HC inject (fallback for tiny n < 16 or term_dead)
void pf_tpep_allreduce_inject(const PfTpEpView& view, int slot, uint64_t seq, int n,
                              const float* inj, float* hyper, cudaStream_t s);
void pf_tpep_moe_combine_allreduce_inject(const PfTpEpView& view, int slot, uint64_t seq, int n,
                                          unsigned long long* yfx, const float* sg, const float* shared,
                                          int sh_sharded, const float* inj, float* hyper, cudaStream_t s);

// Vocab-sharded head logits gather to terminal rank (rank == world - 1)
void pf_tpep_gather_logits(const PfTpEpView& view, int lslot, uint64_t seq, int n,
                           float* logits_local, cudaStream_t s);

}  // namespace vx::gpu
