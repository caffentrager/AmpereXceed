#pragma once
// Host launcher API for S1 generic GEMV and routed-expert fallback kernels
// (compiled in separate No-RDC translation unit src/gpu/engine_s1_gemv.cu).
#include <cstdint>
#include <cuda_runtime.h>

#include "exec/window.h"
#include "kern/expert_lane_layout.h"
#include "kern/ops.cuh"

namespace vx::kern {

bool gemv_supported(int type);
void launch_gemv(int type, const GemvArgs& a, cudaStream_t s);
bool expert_gate_up_accepts(int type);
void launch_expert_gate_up(int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab,
                           const float* x, const Dims& d, float* h, int cells, cudaStream_t s,
                           const vx::kern::lane::CanonBuf* canon = nullptr);
void launch_expert_down(int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab,
                        int64_t down_row, const float* h, const Dims& d, float* out, int cells, cudaStream_t s);

}  // namespace vx::kern
