// Separate No-RDC CUDA translation unit for dense GEMV v2 (EpStore + t16 + shared_gu_silu_q8 + FITQ EpStore).
#include "gpu/engine_tu_tables.cuh"
#include "kern/dense_gemv.cuh"
#include "kern/dense_gemv_store_extras.cuh"

namespace vx::gpu {
void dense_gemv_store_init_device_tables() { copy_deq_device_tables_tu(); }
}  // namespace vx::gpu

namespace vx::kern::fitq_k {
int& fitq_disable_dense_dp4a_tls() {
  static thread_local int v = 0;
  return v;
}
}  // namespace vx::kern::fitq_k

namespace vx::kern::dense {

int& gemv2_disable_sm61_dp4a_tls() {
  static thread_local int v = 0;
  return v;
}

void launch_gemv2(int type, const GemvArgs& a, int T, cudaStream_t st) {
  launch_gemv2_ep_impl<EpStore>(type, a, T, EpStore{}, st);
}

void launch_gemv2_t16(int type, const GemvArgs& a, cudaStream_t st) {
  launch_gemv2_t16_ep_impl<EpStore>(type, a, EpStore{}, st);
}

void launch_gemv2_ep(int type, const GemvArgs& a, int T, const EpStore& ep, cudaStream_t st) {
  launch_gemv2_ep_impl<EpStore>(type, a, T, ep, st);
}

void launch_gemv2_t16_ep(int type, const GemvArgs& a, const EpStore& ep, cudaStream_t st) {
  launch_gemv2_t16_ep_impl<EpStore>(type, a, ep, st);
}

void launch_gemv2_q6k_ks4(const GemvArgs& a, const Shape& s, int R, cudaStream_t st) {
  switch (R) {
    case 1: gemv2_launch_t<T_Q6_K, 1, EpStore>(a, s, st); break;
    case 2: gemv2_launch_t<T_Q6_K, 2, EpStore>(a, s, st); break;
    default: gemv2_launch_t<T_Q6_K, 4, EpStore>(a, s, st); break;
  }
}

}  // namespace vx::kern::dense
