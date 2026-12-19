#pragma once
// Ampere sm_80/sm_86 native CUDA kernel launchers for Mistral 5 / NemoChonk (src/mistral5/mistral5_kernels.cu).
// Compiled in its own translation unit to keep mistral5_engine.cu fast to compile and clean.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "core/kv_mode.h"
#include "kern/fitq_common.cuh"

namespace vx::mistral5::kern {

using FitqAct128 = vx::kern::fitq_k::FitqAct128;

// Per-device dynamic cuBLAS state (loaded via vx::gpu::dlopen_cublas, zero link-time dependency).
struct CublasCtx {
  int dev = 0;
  bool tried = false;
  bool usable = false;
  void* handle = nullptr;
  void* ws = nullptr;
  __half* w_f16 = nullptr;
  size_t w_cap = 0;  // in 16-bit elements
  __half* x_f16 = nullptr;
  size_t x_cap = 0;  // in 16-bit elements (reused as __half or __nv_bfloat16)
};

void cublas_init(CublasCtx& ctx, int dev, cudaStream_t s);
void cublas_destroy(CublasCtx& ctx);

// ---- Dense Linear Projections (Q8_0, BF16, F16, F32) ----
// Computes Y [R, M] = X [R, K] @ W^T [K, M] (optional + Y if add_to_y).
// Uses Ampere dp4a Q8_0 / vectorized Split-K float GEMV (R < 16), native cuBLAS FP16 / BF16 / F32 Tensor Core GEMM
// (R >= 16), and exact FP32 dequant GEMV when exact_mode == true.
// When det_mode == true (reproducible/exact), cuBLAS and R-dependent Split-K are bypassed so per-row
// FP32 accumulation order is bit-identical across all batch sizes R.
// `q8_x_scratch` must hold at least R * (K / 32) * 36 bytes when type == Q8_0 && !exact_mode && (det_mode || R < 16).
void launch_m5_linear(CublasCtx* cb, uint32_t w_type, const void* W, const float* X, float* Y,
                      int R, int M, int K, int ld_x, int ld_y, bool add_to_y, bool exact_mode,
                      bool det_mode, void* q8_x_scratch, cudaStream_t s);

// Dual-output linear projection: writes rows [0, split_m) -> Y1 (stride ld_y1) and [split_m, M) -> Y2 (stride ld_y2).
// Fuses GDP (qkv + attn_gate) and (ssm_alpha + ssm_beta) into a single HBM pass for Q8_0 / BF16 / F16 / F32!
void launch_m5_linear_split2(CublasCtx* cb, uint32_t w_type, const void* W, const float* X,
                             float* Y1, int ld_y1, float* Y2, int ld_y2,
                             int R, int split_m, int M, int K, int ld_x,
                             bool exact_mode, bool det_mode, void* q8_x_scratch, cudaStream_t s);

// Fused vocab-sharded Q8_0 LM head + 2-stage Argmax (ZERO global d_logits write/read when !want_logits!).
// Optional `mask_words` ([R, mask_stride_words], bit (v0+row) == 1 => allowed) skips masked weight rows completely!
// `blk_val_scratch` and `blk_idx_scratch` hold at least R * 1024 floats / int32s (used for block reduction).
// Returns true if handled natively (w_type == Q8_0 && R <= 16 && (K & 31) == 0); caller falls back otherwise.
bool launch_m5_lm_head_q8_0_argmax(const void* W, const float* X, int R, int V_local, int v0, int K,
                                   bool exact_mode, void* q8_x_scratch,
                                   float* blk_val_scratch, int32_t* blk_idx_scratch,
                                   float* max_val_out, int32_t* argmax_out, cudaStream_t s,
                                   const uint32_t* mask_words = nullptr, int mask_stride_words = 0);

// ---- Wide Residual & Normalization ----
void launch_m5_init_streams(const float* emb, float* streams, int R, int D, cudaStream_t s);
void launch_m5_wide_res_read_rmsnorm(const float* streams, float r0, float r1, float r2,
                                     const float* norm_w, float eps, float* out, int R, int D,
                                     cudaStream_t s);
void launch_m5_wide_res_dual_read_rmsnorm(const float* streams,
                                          float r0_a, float r1_a, float r2_a, const float* nw_a,
                                          float r0_b, float r1_b, float r2_b, const float* nw_b,
                                          float eps, float* out_a, float* out_b, int R, int D,
                                          cudaStream_t s);
void launch_m5_wide_res_write(float* streams, float ret0, float ret1, float ret2,
                              float wr0, float wr1, float wr2,
                              const float* u1, const float* u2, int R, int D, cudaStream_t s);
// Bit-exact fused WideResWrite(u1 [+ u2]) + next WideRes[Dual]Read_RMSNorm (eliminates 1 launch + 3*R*D read!).
void launch_m5_wide_res_write_read_rmsnorm(float* streams,
                                           float ret0, float ret1, float ret2,
                                           float wr0, float wr1, float wr2,
                                           const float* u1, const float* u2,
                                           float r0, float r1, float r2, const float* norm_w,
                                           float eps, float* out, int R, int D, cudaStream_t s);
void launch_m5_wide_res_write_dual_read_rmsnorm(float* streams,
                                                float ret0, float ret1, float ret2,
                                                float wr0, float wr1, float wr2,
                                                const float* u1, const float* u2,
                                                float r0_a, float r1_a, float r2_a, const float* nw_a,
                                                float r0_b, float r1_b, float r2_b, const float* nw_b,
                                                float eps, float* out_a, float* out_b, int R, int D,
                                                cudaStream_t s);
void launch_m5_rmsnorm(const float* x, const float* norm_w, float eps, float* out, int R, int D,
                       cudaStream_t s);
void launch_m5_rmsnorm_concat2(const float* a, const float* nw_a, const float* b, const float* nw_b,
                               float eps, float* out_2d, int R, int D, cudaStream_t s);
void launch_m5_layernorm(const float* x, const float* w, const float* b, float eps, float* out,
                         int R, int D, cudaStream_t s);
void launch_m5_clamped_relu2_inplace(float* x, int64_t n, float clamp_c, cudaStream_t s);
void launch_m5_clamped_relu2_counted(float* h, int n_cells_max, int K, float clamp_c, cudaStream_t s,
                                     const int* d_counts = nullptr);
void launch_m5_add2(float* dst, const float* a, const float* b, const float* c_opt, int64_t n,
                    cudaStream_t s);

// ---- GDP (Gated Delta Product, H_l local heads, P=3, Dk=128, Dv=64, conv_K=4) ----
void launch_m5_gdp_conv_decode(const float* qkv_in, const float* conv_w, float* conv_state_pool,
                               const int32_t* slot_ids, int n_gdp_layers, int gdp_l,
                               int R, int conv_C, float* qkv_out, cudaStream_t s);
void launch_m5_gdp_conv_verify(const float* qkv_in, const float* conv_w,
                               const float* conv_state_pool, float* conv_ver_pool,
                               const int32_t* chain_slots, const int32_t* chain_offs,
                               const int32_t* chain_lens, int n_chains, int max_chain_len,
                               int n_gdp_layers, int gdp_l, int conv_C, float* qkv_out,
                               cudaStream_t s);
void launch_m5_gdp_conv_prefill(const float* qkv_in, const float* conv_w, float* conv_state_slot,
                                int T, int conv_C, float* qkv_out, cudaStream_t s);

void launch_m5_gdp_chain_fused(const float* qkv_conv, const float* z_in,
                               const float* a_in, const float* b_in,
                               const float* ssm_a, const float* dt_bias, const float* ssm_norm,
                               float rms_eps, float decay_min, int H_l,
                               float* S_live_pool, float* S_ver_pool,
                               const int32_t* chain_slots, const int32_t* chain_offs,
                               const int32_t* chain_lens, int n_chains, int max_chain_len,
                               int n_gdp_layers, int gdp_l, bool write_live,
                               float* u_out, cudaStream_t s, int R_total = 0);

// Native Ampere sm_80+ mma.m16n8k16.f32.f16 chunked parallel WY prefill for GDP (M=16, C=48, exact FP32 S).
size_t m5_gdp_wy_workspace_floats(int T, int H_l);
void launch_m5_gdp_prefill_wy(const float* qkv_conv, const float* z_in,
                              const float* a_in, const float* b_in,
                              const float* ssm_a, const float* dt_bias, const float* ssm_norm,
                              float rms_eps, float decay_min, int T, int H_l,
                              float* S_live_slot, float* workspace, float* u_out, cudaStream_t s);

// ---- Sparse MQA (16Q / 1KV, D=256, NoPE) + DSA Indexer (4H x 128D, topk=2048) ----
// Supports all 7 AmpereXceed KvModes (F16, K32V16, F32, Int8, Q4, K16V8, K8V4);
// `kv_k_scale_pool`/`kv_v_scale_pool` hold per-64 FP16 (Int8) or per-16 E4M3 (Q4) scales (nullptr when unused).
void launch_m5_kv_append(const float* k_in, const float* v_in, const float* k_idx_in,
                         void* kv_k_pool, void* kv_v_pool, void* idx_k_pool,
                         const int32_t* slot_ids, const int32_t* pos_ids,
                         int R, int max_ctx, int n_kv_layers, int kv_l,
                         KvMode kv_mode, cudaStream_t s,
                         void* kv_k_scale_pool = nullptr, void* kv_v_scale_pool = nullptr);

void launch_m5_dsa_topk(const float* q_idx, const float* w_idx, const void* idx_k_pool,
                        const int32_t* slot_ids, const int32_t* pos_ids,
                        int R, int max_ctx, int n_kv_layers, int kv_l,
                        int idx_H, int idx_D, int topk, bool idx_is_f32,
                        float* scores_scratch, int32_t* idx_out, cudaStream_t s,
                        bool det_mode = false, bool single_slot_prefill = false, int max_kv_len = 0);

void launch_m5_mqa_decode(const float* q_in, const void* kv_k_pool, const void* kv_v_pool,
                          const int32_t* slot_ids, const int32_t* pos_ids,
                          const int32_t* sparse_idx, int topk,
                          int R, int Q_l, int max_ctx, int n_kv_layers, int kv_l,
                          int max_kv_len, KvMode kv_mode,
                          float* split_scratch, float* attn_out, cudaStream_t s,
                          int fixed_splits = 0,
                          const void* kv_k_scale_pool = nullptr, const void* kv_v_scale_pool = nullptr);

void launch_m5_mqa_prefill(const float* q_in, const void* kv_k_slot, const void* kv_v_slot,
                           const int32_t* sparse_idx, int topk,
                           int T, int pos0, int Q_l, KvMode kv_mode,
                           float* attn_out, cudaStream_t s,
                           const void* kv_k_scale_slot = nullptr, const void* kv_v_scale_slot = nullptr);

// ---- MoE Routing, FITQ-128 & Standard GGUF Grouped Projection Wrappers, and Combine ----
void launch_m5_router_topk(const float* router_logits, const float* exp_bias,
                           int R, int n_exp, int K_top, bool bias_in_logits,
                           bool weights_norm, float routed_scale,
                           int32_t* top_ids, float* top_w, cudaStream_t s);

void launch_m5_moe_bucket_resident(const int32_t* top_ids, const float* top_w,
                                   int R, int K_top, int e0, int E_l,
                                   const uint8_t* d_up_slab, size_t up_exp_bytes,
                                   const uint8_t* d_down_slab, size_t down_exp_bytes,
                                   uint64_t* d_ptrs_up, uint64_t* d_ptrs_down,
                                   int32_t* d_starts, int32_t* d_cell_row, float* d_cell_w,
                                   int32_t* d_counts, cudaStream_t s);

void launch_m5_router_topk_bucket_resident(const float* router_logits, const float* exp_bias,
                                           int R, int n_exp, int K_top, bool bias_in_logits,
                                           bool weights_norm, float routed_scale,
                                           int e0, int E_l, int D_lat,
                                           const uint8_t* d_up_slab, size_t up_exp_bytes,
                                           const uint8_t* d_down_slab, size_t down_exp_bytes,
                                           int32_t* top_ids, float* top_w,
                                           uint64_t* d_ptrs_up, uint64_t* d_ptrs_down,
                                           int32_t* d_starts, int32_t* d_cell_row, float* d_cell_w,
                                           int32_t* d_counts, float* d_ar_buf_zero, cudaStream_t s);

void launch_m5_moe_fitq_quant_act(const float* x, FitqAct128* dst, int n_rows, int K, cudaStream_t s);
void launch_m5_moe_fitq_relu2_quant_act(const float* h, FitqAct128* dst, int n_cells, int K,
                                        float clamp_c, cudaStream_t s, const int* d_counts = nullptr);
void launch_m5_moe_fitq_rot_f32(const float* x, float* dst_rot, int n_rows, int K,
                                bool apply_relu2, float clamp_c, cudaStream_t s,
                                const int* d_counts = nullptr);
void launch_m5_moe_fitq_up(int ftype, int ng_max, int K, int M, bool exact_mode,
                           const uint64_t* ptr_up, const int* starts, const int* cell_row,
                           const void* act_in, float* h_out, cudaStream_t s,
                           const int* d_counts = nullptr, bool decode_fast = false);
void launch_m5_moe_fitq_down(int ftype, int ng_max, int K, int M, bool exact_mode, bool atomic_out,
                             const uint64_t* ptr_down, const int* starts,
                             const int* cell_row, const float* cell_w,
                             const void* act_in, float* z_out, cudaStream_t s,
                             const int* d_counts = nullptr, bool decode_fast = false);

// Standard GGUF (Q8_0, BF16, F16, F32) grouped routed-expert kernels (no FWHT rotation).
void launch_m5_moe_q8_quant_act(const float* x, void* dst_q8, int n_rows_max, int K,
                                bool apply_relu2, float clamp_c, cudaStream_t s,
                                const int* d_counts = nullptr);
void launch_m5_moe_std_up(uint32_t w_type, int ng_max, int K, int M, bool exact_mode,
                          const uint64_t* ptr_up, const int* starts, const int* cell_row,
                          const float* x_f32, const void* x_q8, float* h_out, cudaStream_t s,
                          const int* d_counts = nullptr);
void launch_m5_moe_std_down(uint32_t w_type, int ng_max, int K, int M, bool exact_mode, bool atomic_out,
                            const uint64_t* ptr_down, const int* starts,
                            const int* cell_row, const float* cell_w,
                            const float* h_f32, const void* h_q8, float* z_out, cudaStream_t s,
                            const int* d_counts = nullptr);

void launch_m5_moe_reduce_cells(const float* cell_out, const int* cell_row, int n_cells,
                                int R, int D_lat, float* z_out, cudaStream_t s,
                                const int* d_counts = nullptr);

// ---- Multi-GPU Zero-Fence LL8 Direct-PUSH & P2P AllReduce + Row Gather/Scatter ----
struct PeerPtrs8 {
  const void* ptr[8] = {};
};

struct Ll8Peers8 {
  uint2* ptr[8] = {};
};

void launch_m5_bump_epoch(uint32_t* d_epoch, cudaStream_t s);

void launch_m5_ll8_allreduce(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                             const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
                             float* ar_buf, int64_t n, cudaStream_t s, bool use_f16 = false);

void launch_m5_ll8_allreduce_wide_res_write(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                                            const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
                                            const float* ar_buf, float* streams,
                                            float ret0, float ret1, float ret2,
                                            float wr0, float wr1, float wr2,
                                            int R, int D, cudaStream_t s, bool use_f16 = false);

void launch_m5_gather_rows(const float* pool, const int32_t* slot_ids, float* dst, int R, int D, cudaStream_t s);
void launch_m5_scatter_rows(const float* src, const int32_t* slot_ids, float* pool, int R, int D, cudaStream_t s);

void launch_m5_f32_to_f16(const float* src, __half* dst, int64_t n, cudaStream_t s);
void launch_m5_p2p_allreduce_f16(PeerPtrs8 peers, int rank, int world, float* dst, int64_t n, cudaStream_t s);
void launch_m5_p2p_allreduce_f16_root(PeerPtrs8 peers, int world, float* dst_f32, __half* bcast_f16,
                                      int64_t n, cudaStream_t s);
void launch_m5_p2p_allreduce_f32(PeerPtrs8 peers, int rank, int world, float* dst, int64_t n, cudaStream_t s);

// Per-row GPU penalty descriptor (matches spec::apply_mask_and_penalties for penalty_last_n <= 64).
struct M5PenaltyDesc {
  int32_t n = 0;
  float repeat_penalty = 1.0f;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  int32_t ids[64] = {};
  int32_t cnts[64] = {};
};

// Applies repeat/presence/frequency penalties in-place to local vocab shard logits [R, V_local].
void launch_m5_apply_logit_penalties(float* logits, int R, int V_local, int v0,
                                     const M5PenaltyDesc* pen_descs, cudaStream_t s);

// Computes per-row (max_val, global_argmax) over local vocab shard [v0, v0 + V_local) with optional bitmask.
void launch_m5_argmax(const float* logits, int R, int V_local, int v0,
                      float* max_val_out, int32_t* argmax_out, cudaStream_t s,
                      const uint32_t* mask_words = nullptr, int mask_stride_words = 0);

// Extracts exact local Top-K (1 <= K_req <= 128) finite allowed (val, global_id) pairs per row
// using 3-pass 11-11-10 radix histogram (deterministic lowest-id tie-break, zero full-vocab D2H).
void launch_m5_logits_topk(const float* logits, int R, int V_local, int v0, int K_req,
                           const uint32_t* mask_words, int mask_stride_words,
                           float* topk_vals_out, int32_t* topk_ids_out, int32_t* topk_cnt_out,
                           cudaStream_t s);

void launch_m5_stream_trace(const float* streams, int D, float* out7, cudaStream_t s);

// Synthetic GPU kernel self-check for Ampere Mistral 5 kernels (FITQ-128 T2..T5 exact/dp4a/IMMA,
// Q8_0/BF16 routed experts, Ampere mma.m16n8k16 WY GDP prefill vs FP32 chain, Q8_0 LM head argmax, DSA top-k).
int run_synthetic_kcheck(int dev);

}  // namespace vx::mistral5::kern
