#pragma once
// DFlash2 block-diffusion drafter & 5-layer HC-mean tap bridge.
// Implemented in a separate fast-compiling translation unit (`src/spec/dflash2_cuda.cu`)
// so `src/gpu/engine.cu` needs to compile only once while DFlash2 kernels iterate in ~5s.
// Zero allocations, zero kernels, and zero overhead when VX_DFLASH2_MODEL and VX_DFLASH2_TAP_DIR are unset.

#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include <cuda_runtime.h>

#include "spec/dmtp_policy.h"

namespace vx::gguf { class ModelFiles; }
namespace vx::exec { struct WindowHeader; }

namespace vx::spec::dflash2 {

bool enabled();          // true if VX_DFLASH2_MODEL or VX_DFLASH2_TAP_DIR is set
bool live_enabled();     // true if VX_DFLASH2_MODEL is set
bool tap_dump_enabled(); // true if VX_DFLASH2_TAP_DIR is set
bool mtp_hid_dump_enabled(); // true if VX_DFLASH2_TAP_DIR and VX_DFLASH2_DUMP_MTP_HID=1
TapConfig resolve_tap_config(int hidden_size, int target_body_layers);

// Fixed-address tap buffer on the target terminal GPU (`E->last_stage`), layout [max_rows, 5, H] fp16.
void* alloc_tap_buffer(int device, int max_rows, int hidden_size);
void  free_tap_buffer(int device, void* ptr);

// CUDA-Graph safe tap for configured tap `tap_slot` (0..4; no-op outside [0, kNumTapLayers)).
// Computes 4-stream HC mean 0.25 * sum_{s=0..3} hyper[r, s, i] and stores fp16 into tap_buf[(r * row_layers + tap_slot) * H + i].
void enqueue_tap_hc4_mean(int tap_slot, const exec::WindowHeader* d_hdr, int R_bucket,
                          const float* hyper, int H, int HC,
                          void* tap_buf, int max_rows, cudaStream_t st);

void enqueue_tap_hc4_mean_plain(int tap_slot, int n_rows,
                                const float* hyper, int H, int HC,
                                void* tap_buf, int max_rows, cudaStream_t st);

// CUDA-Graph safe tap of post-attn_hc collapsed `mixed` [R, H] fp32 at start of layer (target_layer_id + 1).
void enqueue_tap_mixed(int tap_slot, const exec::WindowHeader* d_hdr, int R_bucket,
                       const float* mixed, int H,
                       void* tap_buf, int max_rows, cudaStream_t st);

void enqueue_tap_mixed_plain(int tap_slot, int row_offset, int n_rows,
                             const float* mixed, int H,
                             void* tap_buf, int max_rows, cudaStream_t st);

// CUDA-Graph safe tap of post-HC-mix final-RMSNorm `mixed` [R, H] fp32 right before `E->head` (no-op unless tap_dump_enabled()).
// Stored into slot 5 of 6-slot tap_buf for exact 248K Soft-KL distillation (`D2TAP02`).
void enqueue_tap_final_mixed(const exec::WindowHeader* d_hdr, int R_bucket,
                             const float* mixed, int H,
                             void* tap_buf, int max_rows, cudaStream_t st);

void enqueue_tap_final_mixed_plain(int n_rows, const float* mixed, int H,
                                   void* tap_buf, int max_rows, cudaStream_t st);

struct Session;
bool is_dmtp(const Session* s); // true if loaded checkpoint is a DMTP T1-conditioned model
bool checkpoint_is_dmtp(const std::string& model_dir); // fast header check (true on DMTP or unknown/error)
TapConfig session_tap_config(const Session* s);

// Layer-45 Early-Tap Streaming & 4+2 Dual-DFlash2 hooks:
// Called on CPU right before launching a target decode verify CUDA Graph on `E->last_stage`.
void on_window_begin(Session* s, int req, const void* d_tap_buf, int base_pos,
                     int n_rows, const int32_t* row_tokens, const int* row_positions,
                     int32_t mtp_next_tok = -1, float mtp_next_p = 0.0f, bool is_relaxed = false,
                     bool is_chain = true);
void on_window_disarm(Session* s, bool is_multi = true, bool skip_dmtp_multi = false);
// CUDA-Graph safe 1-thread system-fence signal launched right after Layer 45 tap inside target CUDA Graph.
void enqueue_l45_signal(Session* s, cudaStream_t st);

Session* create_session(const gguf::ModelFiles& mf, int target_device, int hidden_size,
                        int vocab_size, int max_req_slots, int max_context,
                        int target_body_layers = 0,
                        const ModelFootprintHint& model_hint_override = {},
                        int target_ep_world = 1,
                        const DraftPlanOverride& draft_plan = {},
                        const std::vector<int>& tp_group_devices = {});
// Returns true iff target_device copy streams drained cleanly (safe to free target tap buffer).
bool destroy_session(Session* s);
void reset_req(Session* s, int req);
// Invalidate a request slot's live DFlash2/DMTP context KV (e.g. after Radix Prefix Cache or snapshot restore to pos > 0)
// so that request cleanly falls back to target-native MTP until the next fresh pos==0 prefill or reset_req().
void invalidate_req(Session* s, int req);

// Ingest newly committed target rows' 5-layer taps from target_device `d_tap_buf` (`[max_rows, 5, H]` fp16).
// `rows` = row indices into `d_tap_buf` (nullptr => 0..count-1 contiguous).
// Waits on `target_stream` and guarantees `d_tap_buf` is safe to overwrite before returning.
void on_commit(Session* s, int req, const void* d_tap_buf,
               const int* rows, const int* positions, const int32_t* tokens, int count,
               bool is_prefill, cudaStream_t target_stream);

struct CommitItem {
  int req = 0;
  const int* rows = nullptr;
  const int* positions = nullptr;
  const int32_t* tokens = nullptr;
  int count = 0;
};

// Batched multi-slot commit: coalesces N >= 2 same-GPU commits into ONE DFlash2 fc + 5-layer KV ingest pass.
void on_commit_batch(Session* s, const void* d_tap_buf, const CommitItem* items, int n_items,
                     bool is_prefill, cudaStream_t target_stream);

// Record target bonus token at `pos` (used by tap dumper for exact target trajectory verification).
void on_bonus_token(Session* s, int req, int pos, int32_t token);

struct DraftReq {
  int req = 0;
  int32_t root_token = -1;
  int root_pos = 0;
  int max_draft = 7;
  int burst_max_draft = 15;
  const int32_t* hist = nullptr;
  int hist_len = 0;
  int32_t eos_token = -1;
  bool allow_suffix = true;
  bool prose_now = false;
  bool greedy_unshaped = true;
  bool has_grammar = false;
  bool relaxed_now = false;
};

// Propose draft chain for one request (tokens AFTER root_token, length 0..burst_max_draft).
// Returns true if DFlash2 handled this draft call, false to fall back to MTP/root-only.
bool propose_chain(Session* s, const DraftReq& req,
                   std::vector<int32_t>& out_tokens,
                   std::vector<float>& out_q,
                   double* out_ms,
                   std::vector<DmtpFreeSlotBranch>* out_branches = nullptr,
                   int max_verify_rows = 16,
                   int max_save_branches = 0);

// Multi-slot batched standalone DFlash2 (N = 1..16 concurrent requests in ONE GPU pass).
// When out_topi != nullptr, emits top-16 candidate token IDs per position ([slot][m * 16 + r]) for grammar-guided drafting.
int standalone_max_batch_slots(const Session* s);
bool propose_standalone_batch(Session* s, const std::vector<DraftReq>& reqs,
                              std::vector<std::vector<int32_t>>& out_tokens,
                              std::vector<std::vector<float>>& out_q,
                              std::vector<uint8_t>& out_handled,
                              double* out_ms,
                              std::vector<std::vector<int32_t>>* out_topi = nullptr,
                              std::vector<DmtpFreeSlotBranch>* out_branches0 = nullptr,
                              int max_verify_rows = 16,
                              int max_save_branches = 0);

// 4+1 Async MTP + DFlash2 Collaborative Handoff:
// Called mid-chain after MTP has drafted `mtp_len` tokens (`mtp_toks[0..mtp_len-1]` after `root_token`).
// Checks the already-in-flight aux GPU 0 DFlash2 block (launched inside on_bonus_token):
//   returns -1: unavailable (not in-flight / eos / cap reached) -> stop trying this window
//   returns  0: aux GPU 0 still running (VX_DFLASH2_NONBLOCK=1, 0.00 ms wait) -> retry on next MTP pass
//   returns  1: aux GPU 0 finished, disagreed or no net gain -> stop trying this window
//   returns  2: aux GPU 0 finished, agreed, and emitted `out_ext_tokens` -> caller stops MTP loop!
int try_handoff(Session* s, int req, int32_t root_token, int root_pos,
                const int32_t* mtp_toks, int mtp_len, double mtp_pq,
                int cap, int32_t eos_token, bool is_relaxed,
                std::vector<int32_t>& out_ext_tokens,
                std::vector<float>& out_ext_q,
                double* out_wait_ms);

int hybrid_handoff_depth(); // env VX_DFLASH2_HANDOFF_D (default 2)

// DMTP (Experimental: Native MTP T1 + DFlash2 Parallel Continuation):
// 1) capture_dmtp_hidden(): stages target post-norm MTP head input `d_mixed_row[hidden_dim]`
//    asynchronously (direct GPU-to-GPU P2P when supported, else pinned async D2H).
// 2) dmtp_min_t1_p(): effective T1 confidence gate (0 when VX_DMTP_FULL=1 or gate disabled).
// 3) kick_dmtp_async(): non-blocking dispatch on Worker 0 right after pass-0 collect so DMTP
//    overlaps with PLE prefetch, TreeBuilder, and suffix matching (~200 ns on main thread).
// 4) propose_dmtp_chain(): collects the async DMTP result (or launches on demand if not kicked /
//    T1 changed) and applies discrete bucket-aware cutoff (R=2/4/8/16) or full B-2 emission.
bool capture_dmtp_hidden(Session* s, int req, const float* d_mixed_row, int hidden_dim, cudaStream_t target_st);
float dmtp_min_t1_p(const Session* s, bool is_relaxed);
void note_dmtp_skip_low_t1(Session* s);
bool kick_dmtp_async(Session* s, int req, int32_t root_token, int root_pos, int32_t t1_token);
void set_offload_coverage(Session* s, double exp_cov);
void observe_verify_ms(Session* s, int n_reqs, int r_bucket, double verify_ms, int live_rows = 0);
bool propose_dmtp_chain(Session* s, int req, int32_t root_token, int root_pos,
                        int32_t t1_token, float t1_prob,
                        int cap, int32_t eos_token, bool is_relaxed,
                        std::vector<int32_t>& out_ext_tokens,
                        std::vector<float>& out_ext_q,
                        double* out_ms,
                        std::vector<DmtpFreeSlotBranch>* out_branches = nullptr,
                        int max_verify_rows = 0,
                        int max_save_branches = 0,
                        const std::vector<int>* verify_buckets = nullptr,
                        std::vector<int32_t>* out_topi = nullptr);

// Bucket-aware expected-throughput cutoff for grammar-guided draft chains (DFlash2 & DMTP).
int select_grammar_cutoff(const Session* s, const std::vector<float>& probs,
                          bool is_dmtp, float t1_prob, int cap);

// Multi-slot batched DMTP (N = 1..8 concurrent requests in ONE GPU pass):
int dmtp_max_batch_slots(const Session* s);
int dmtp_batch_min_cap(const Session* s);
void on_mtp_hid_rows(Session* s, const int* reqs, const int* positions,
                     const float* d_mixed, int n_rows, int hidden_size, cudaStream_t st);
bool capture_dmtp_hidden_slot(Session* s, int req, const float* d_mixed_row,
                              int hidden_dim, cudaStream_t target_st);
struct DmtpBatchReq {
  int req = -1;
  int32_t root_token = -1;
  int root_pos = 0;
  int32_t t1_token = -1;
  float t1_prob = 0.0f;
  int cap = 0;
  int32_t eos_token = -1;
  bool is_relaxed = false;
};
bool propose_dmtp_batch(Session* s, const std::vector<DmtpBatchReq>& reqs,
                        std::vector<std::vector<int32_t>>& out_ext_tokens,
                        std::vector<std::vector<float>>& out_ext_q,
                        std::vector<uint8_t>& out_handled,
                        double* out_ms,
                        int max_total_rows = 0);

void reset_stats(Session* s);
std::string stats_report(Session* s);

// Optional zero-overhead 1-bit language-guard vocabulary masks on the draft GPU (applied in top-k stage 1).
void set_lang_guard_mask(Session* s, const uint32_t* ban_bits, size_t n_words,
                         const uint32_t* soft_bits = nullptr, size_t n_soft_words = 0);
void set_slot_lang_guard(Session* s, int req, bool on);
void set_slot_lang_guard_code(Session* s, int req, int32_t code);

} // namespace vx::spec::dflash2
