#pragma once
// src/arch/ampere/pf_attn_gdn_sm86.h
// Stage A3/A4: sm_86/sm_89/sm_120 (GeForce/Workstation Ampere+) High-Speed Prefill QSA & GDN kernels.
//   - Br=2 Exact Sorted-Union Sparse QSA (G in {2,4,6,8}, F16/Int8/Q4 KV) with full-rate HMMA.16816.F16.
//   - Dense Causal FlashAttention-2 (Br=64, Bc=32, HD=256) with full-rate HMMA.16816.F16.
//   - Strictly gated to prefer_imma_over_hmma_f32 (sm_86/87/89/120) & !hilo (pf_hi); sm_80 (A100/CMP) untouched.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "core/kv_mode.h"
#include "exec/window.h"

namespace vx::arch::ampere_pf_attn_sm86 {

struct QsaSm86Params {
  const vx::exec::WindowHeader* hdr = nullptr;
  const vx::exec::Row* rows = nullptr;
  const vx::exec::RequestSlot* slots = nullptr;
  const void* k = nullptr;
  const void* v = nullptr;
  const __half* k_scale = nullptr;
  const __half* v_scale = nullptr;
  const void* k_ram = nullptr;
  const void* v_ram = nullptr;
  const __half* k_scale_ram = nullptr;
  const __half* v_scale_ram = nullptr;
  const int32_t* block_table = nullptr;
  int n_pages_total = 0;
  int n_vram_pages = 0;
  int n_ram_pages = 0;
  vx::KvMode kv_mode = vx::KvMode::F16;
  int ql = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int hd = 0;
  int page = 0;
  int max_pages = 0;
  const float* q = nullptr;
  const float* qg = nullptr;
  const int32_t* sel = nullptr;
  const int32_t* n_sel = nullptr;
  int sel_stride = 0;
  float* att = nullptr;
};

bool try_launch_qsa_sm86(int dev, int cc_major, int optin_smem, bool is_dense_causal, int n_rows, bool hilo,
                         const QsaSm86Params& qp, cudaStream_t s);

}  // namespace vx::arch::ampere_pf_attn_sm86
