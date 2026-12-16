#pragma once
// No-RDC multi-TU device table initialization helpers for split engine CUDA translation units.
// Each .cu TU that instantiates quantized dequantization kernels has its own static __device__
// lookup tables (src/kern/kcommon.cuh) and exposes a *_init_device_tables() function called
// from vx::gpu::engine_init_device_tables().
#include <cuda_runtime.h>

#include "kern/kcommon.cuh"
#include "quant/ggml_tables.h"

namespace vx::gpu {

void s1_gemv_init_device_tables();
void dense_gemv_store_init_device_tables();
void dense_gemv_inject_init_device_tables();
void dense_gemv_combine_init_device_tables();
void dense_gdn_input_init_device_tables();
void dense_expert_init_device_tables();
void dense_tc2_init_device_tables();
void hc3_expert_init_device_tables();

#if defined(__CUDACC__)
// MUST be static (internal linkage) so the linker never COMDAT-folds copies across No-RDC TUs;
// each TU must initialize its own TU-private static __device__ dequantization lookup tables.
static inline void copy_deq_device_tables_tu() {
  using namespace vx::kern;
  VX_CK(cudaMemcpyToSymbol(d_iq1s_grid_gpu, quant::iq1s_grid_gpu, sizeof quant::iq1s_grid_gpu));
  VX_CK(cudaMemcpyToSymbol(d_iq2xxs_grid, quant::iq2xxs_grid, sizeof quant::iq2xxs_grid));
  VX_CK(cudaMemcpyToSymbol(d_iq2xs_grid, quant::iq2xs_grid, sizeof quant::iq2xs_grid));
  VX_CK(cudaMemcpyToSymbol(d_iq2s_grid, quant::iq2s_grid, sizeof quant::iq2s_grid));
  VX_CK(cudaMemcpyToSymbol(d_iq3xxs_grid, quant::iq3xxs_grid, sizeof quant::iq3xxs_grid));
  VX_CK(cudaMemcpyToSymbol(d_iq3s_grid, quant::iq3s_grid, sizeof quant::iq3s_grid));
  VX_CK(cudaMemcpyToSymbol(d_ksigns_iq2xs, quant::ksigns_iq2xs, sizeof quant::ksigns_iq2xs));
  VX_CK(cudaMemcpyToSymbol(d_kvalues_iq4nl, quant::kvalues_iq4nl, sizeof quant::kvalues_iq4nl));
}
#endif

}  // namespace vx::gpu
