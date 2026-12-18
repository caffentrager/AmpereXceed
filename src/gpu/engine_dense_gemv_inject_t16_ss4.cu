// Separate No-RDC CUDA translation unit for dense GEMV v2 T16 (EpInjectSs4).
#include "gpu/engine_tu_tables.cuh"
#include "kern/dense_gemv.cuh"
#include "kern/dense_gemv_impl.cuh"

namespace vx::gpu {
void dense_gemv_inject_t16_ss4_init_device_tables() { copy_deq_device_tables_tu(); }
}  // namespace vx::gpu

namespace vx::kern::dense {

void launch_gemv2_t16_ep(int type, const GemvArgs& a, const EpInjectSs4& ep, cudaStream_t st) {
  launch_gemv2_t16_ep_impl<EpInjectSs4>(type, a, ep, st);
}

}  // namespace vx::kern::dense
