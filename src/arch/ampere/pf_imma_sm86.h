#pragma once
// src/arch/ampere/pf_imma_sm86.h
// Stage A2: Native zero-dependency Ampere (sm_86/sm_89/sm_120 + cuBLAS-less fallback) prefill dense & HC kernels.
//   - Fast 128-bit 8-lane sub-warp dynamic INT8 quantizer (FP32 and FP16 inputs) with shared X-cache.
//   - 128x64 INT8 IMMA (mma.m16n8k32.s32.s8) Dense Q8_0 GEMM with 16B cp.async + ldmatrix + coalesced float4 epilogue.
//   - 64x64 / 128x64 INT8 IMMA Split-Q8_0 (HC Q8S Down & Up, optional FP16 output) with 100% ldmatrix on both A and B.
//   - Native raw_x BF16 / F16 Tensor Core GEMM (small-M bandwidth-optimal + 64x64 mma.m16n8k16) so prep_x is skipped.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "kern/pf_gemm.cuh"

namespace vx::arch::ampere_pf_imma_dense {

// True when native sm_86+ INT8 IMMA dense/HC path should handle pf_hi Default prefill on `dev`.
// `cublas_available` preserves 100% untouched cuBLAS FP16 behavior on sm_80 (A100 / CMP 170HX) when cuBLAS is present.
bool is_active(int dev, int cc, bool cublas_available);

// Bind / unbind external S4 workspace slice (zero cudaMalloc in hot path).
void bind_ext_ws(int dev, void* base, size_t bytes);

// Protect / unprotect the currently bound external S4 workspace slice (e.g. when aliased to live PA.h).
void set_ext_ws_protected(int dev, bool protect);

// Invalidate cached dynamic INT8 X and external FP16 X registration for `dev`.
void invalidate_x_cache(int dev);

// Register that `raw_x` currently holds FP16 (__half) elements in-place at `ext_f16` (used for HC FP16 I/O).
void register_ext_f16(int dev, const float* raw_x, const __half* ext_f16, int64_t raw_ldx,
                      int n_tok, int K, cudaStream_t s);

// Acquire our external S4 FP16 X-cache buffer so fused glue kernels (gdn_out_norm, silu_mul, hc_mix) write FP16
// directly with zero extra VRAM and zero redundant cast_x_f16 launches (HMMA.F16 mode only).
__half* acquire_x_f16(int dev, const float* raw_x, int64_t raw_ldx, int n_tok, int K, cudaStream_t s);

// Ensure X quantization buffer capacity is ready (returns true if external WS or fallback buffer can hold (n_tok, K)).
bool ensure_x_ws(int dev, int n_tok, int K);

// Pre-allocate BOTH FP16 and INT8 X scratch buffers before CUDA Graph capture for R>=17 decode/verify buckets.
void prewarm_capture_ws(int dev, int n_tok, int K);

// Try launching native dense GEMM for T_Q8_0, T_BF16, or T_F16 (pf_hi Default mode only).
bool try_launch_dense(uint32_t type, const vx::kern::PfGemmArgs& a, cudaStream_t s, int cc, bool cublas_available);

// Try launching fast tiled FP32 GEMM for small-M F32 dense matrices (e.g. GDN alpha/beta 32x2048) without cuBLAS.
bool try_launch_f32_dense(const vx::kern::PfGemmArgs& a, cudaStream_t s, int cc);

// Try launching native HC Q8S Down or Up GEMM (optional FP16 output for hc_up when `out_f16 != nullptr`).
bool try_launch_hc_q8s(const vx::kern::PfGemmArgs& a, bool is_up, __half* out_f16, cudaStream_t s,
                       int cc, bool cublas_available);

// Stage A5.3: Fused HC Q8S Up + HC Mix (HC == 4, H % 32 == 0, FP16 normed input -> FP32 mixed output).
// Eliminates 67 MB mw_f16 HBM write + 67 MB read + 81 hc_mix kernel launches per pass.
bool try_launch_hc_q8s_up_mix(const vx::kern::PfGemmArgs& a, const int32_t* d_n_rows,
                              const __half* normed_f16, int H, int HC, float* mixed,
                              cudaStream_t s, int cc, bool cublas_available);

}  // namespace vx::arch::ampere_pf_imma_dense
