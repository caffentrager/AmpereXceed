#pragma once
// Lightweight dense routed-expert v2/v4 API header (zero __global__ kernels).
// Heavy kernel instantiations live in src/gpu/engine_dense_expert.cu.
#include <cstdint>
#include <cuda_runtime.h>

#include "exec/window.h"
#include "kern/expert_lane_layout.h"
#include "kern/ops.cuh"

namespace vx::kern::dense {

extern int g_expert_down4;
extern int g_expert_gu4;

inline constexpr bool is_nl3_type(int type) { return (type >= 51 && type <= 53) || (type == 56 || type == 57); }

bool expert4_down_supported(int type, int H, int ff, int64_t down_row_bytes);
bool expert4_gate_up_supported(int type, int H, int64_t slab_bytes, int ff);
bool expert_gate_up2_accepts(int type);
bool expert_gate_up2_supported(int type, const Dims& d, int64_t slab);
bool expert_down2_supported(int type, const Dims& d, int64_t down_row);

void launch_expert_gate_up4(int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab,
                            const float* x, const Dims& d, float* h, int cells, cudaStream_t s);
void launch_expert_down4(int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab,
                         int64_t down_row, const float* h, const Dims& d, float* out, int cells, cudaStream_t s);
void launch_expert_down4_fused(int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab,
                               int64_t down_row, const float* gate, const float* up, const int32_t* cell_ent,
                               const Dims& d, float* out, int cells, cudaStream_t s);

void launch_expert_gate_up2(int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab,
                            const float* x, const Dims& d, float* h, int cells, cudaStream_t s,
                            const lane::CanonBuf* canon = nullptr);
void launch_expert_down2(int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab,
                         int64_t down_row, const float* h, const Dims& d, float* out, int cells, cudaStream_t s);
void launch_expert_gate_up_r4(int src_type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t mat_bytes,
                              int64_t codes_bytes, const float* x, const Dims& d, float* h, int cells, cudaStream_t s);

}  // namespace vx::kern::dense
