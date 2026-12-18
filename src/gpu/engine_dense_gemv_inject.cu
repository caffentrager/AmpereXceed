// Separate No-RDC CUDA translation unit for dense GEMV v2 (EpInject only; split 4-way for parallel cicc builds).
#include "gpu/engine_tu_tables.cuh"
#include "kern/dense_gemv.cuh"
#include "kern/dense_gemv_impl.cuh"

namespace vx::gpu {
void dense_gemv_inject_ss4_init_device_tables();
void dense_gemv_inject_t16_init_device_tables();
void dense_gemv_inject_t16_ss4_init_device_tables();
void dense_gemv_inject_init_device_tables() {
  copy_deq_device_tables_tu();
  dense_gemv_inject_ss4_init_device_tables();
  dense_gemv_inject_t16_init_device_tables();
  dense_gemv_inject_t16_ss4_init_device_tables();
}
}  // namespace vx::gpu

namespace vx::kern::dense {

void launch_gemv2_ep(int type, const GemvArgs& a, int T, const EpInject& ep, cudaStream_t st) {
  launch_gemv2_ep_impl<EpInject>(type, a, T, ep, st);
}

}  // namespace vx::kern::dense
