// Separate No-RDC CUDA translation unit for dense2/v4 routed-expert kernels + FITQ FP32 expert kernels.
#include "gpu/engine_tu_tables.cuh"
#include "kern/dense_expert.cuh"
#include "kern/dense_expert_impl.cuh"

namespace vx::gpu {
void dense_expert_init_device_tables() { copy_deq_device_tables_tu(); }
}  // namespace vx::gpu
