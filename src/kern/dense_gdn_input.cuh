#pragma once
// Lightweight API header for fused GDN input GEMV (implementation in src/gpu/engine_dense_gdn_input.cu).
#include "kern/dense_gemv.cuh"

namespace vx::kern::dense {

bool try_launch_gdn_inputs(int tq, int tz, int tab, const GemvArgs& q, const GemvArgs& z,
                           const GemvArgs& ab, int rows, cudaStream_t stream, int fast_q8 = 0);

}  // namespace vx::kern::dense
