#pragma once
// Lightweight FITQ common helpers header (zero __global__ kernels).
// Heavy FITQ kernel families live in separate No-RDC translation units:
//   - fitq_dense_gemv.cuh  -> src/gpu/engine_dense_gemv_{store,inject,combine}.cu
//   - fitq_expert_f32.cuh  -> src/gpu/engine_dense_expert.cu
//   - fitq_hc3.cuh         -> src/gpu/engine_hc3_expert.cu
#include "kern/fitq_common.cuh"
