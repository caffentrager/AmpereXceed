#pragma once
// Lightweight dense GEMV v2 API header (zero __global__ kernels).
// Heavy kernel instantiations live in three parallel No-RDC translation units:
//   - src/gpu/engine_dense_gemv_store.cu   (EpStore + t16 + shared_gu_silu_q8)
//   - src/gpu/engine_dense_gemv_inject.cu  (EpInject + EpInjectSs4)
//   - src/gpu/engine_dense_gemv_combine.cu (EpCombine)
#include "kern/dense_gemv_dec.cuh"

namespace vx::kern::dense {

void launch_gemv2(int type, const GemvArgs& a, int T, cudaStream_t st);
void launch_gemv2_t16(int type, const GemvArgs& a, cudaStream_t st);

void launch_gemv2_ep(int type, const GemvArgs& a, int T, const EpStore& ep, cudaStream_t st);
void launch_gemv2_ep(int type, const GemvArgs& a, int T, const EpInject& ep, cudaStream_t st);
void launch_gemv2_ep(int type, const GemvArgs& a, int T, const EpInjectSs4& ep, cudaStream_t st);
void launch_gemv2_ep(int type, const GemvArgs& a, int T, const EpCombine& ep, cudaStream_t st);

void launch_gemv2_t16_ep(int type, const GemvArgs& a, const EpStore& ep, cudaStream_t st);
void launch_gemv2_t16_ep(int type, const GemvArgs& a, const EpInject& ep, cudaStream_t st);
void launch_gemv2_t16_ep(int type, const GemvArgs& a, const EpInjectSs4& ep, cudaStream_t st);
void launch_gemv2_t16_ep(int type, const GemvArgs& a, const EpCombine& ep, cudaStream_t st);

bool try_launch_shared_gu_silu_q8_r1(
    const exec::WindowHeader* hdr, int t_g, int t_u, const uint8_t* wg, const uint8_t* wu,
    int64_t rb_g, int64_t rb_u, int ncols, int fs, int R, const float* x, float* hs, cudaStream_t st);

bool launch_gemv2_q8_r1_inject_ss4(const GemvArgs& a, const EpInjectSs4& ep, cudaStream_t st);

void launch_dec_wide_test(int ftype, int nr, const uint8_t* dw, int64_t rb, int ncols, float* dout);

}  // namespace vx::kern::dense
