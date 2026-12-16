// Separate No-RDC CUDA translation unit for dense GEMV v2 (EpInject + EpInjectSs4 + FITQ EpInject).
#include "gpu/engine_tu_tables.cuh"
#include "kern/dense_gemv.cuh"
#include "kern/dense_gemv_impl.cuh"

namespace vx::gpu {
void dense_gemv_inject_init_device_tables() { copy_deq_device_tables_tu(); }
}  // namespace vx::gpu

namespace vx::kern::dense {

void launch_gemv2_ep(int type, const GemvArgs& a, int T, const EpInject& ep, cudaStream_t st) {
  launch_gemv2_ep_impl<EpInject>(type, a, T, ep, st);
}

void launch_gemv2_ep(int type, const GemvArgs& a, int T, const EpInjectSs4& ep, cudaStream_t st) {
  launch_gemv2_ep_impl<EpInjectSs4>(type, a, T, ep, st);
}

void launch_gemv2_t16_ep(int type, const GemvArgs& a, const EpInject& ep, cudaStream_t st) {
  launch_gemv2_t16_ep_impl<EpInject>(type, a, ep, st);
}

void launch_gemv2_t16_ep(int type, const GemvArgs& a, const EpInjectSs4& ep, cudaStream_t st) {
  launch_gemv2_t16_ep_impl<EpInjectSs4>(type, a, ep, st);
}

bool launch_gemv2_q8_r1_inject_ss4(const GemvArgs& a, const EpInjectSs4& ep, cudaStream_t st) {
  if (a.ncols <= 0 || (a.ncols % 256) != 0) return false;
  const int dp4a = gemv2_sm61_dp4a_flag();
#if defined(CX_ARCH_PACK_AMPERE)
  if (dp4a != 0 && try_launch_gemv2_q8_r1_dp4a(a, ep, st)) return true;
#endif
  const Shape s = gemv2_shape<T_Q8_0>(a.ncols, a.total_rows, 1);
  if (!s.wide) return false;
#define VX_W_ISS4(RW, KS)                                                                                   \
  if (s.rw == RW && s.ks == KS) {                                                                           \
    gemv2_wide_kernel<T_Q8_0, 1, RW, KS, EpInjectSs4><<<s.blocks, 256, 0, st>>>(a, ep, dp4a);               \
    return true;                                                                                            \
  }
  VX_W_ISS4(1, 1) VX_W_ISS4(1, 2) VX_W_ISS4(1, 4) VX_W_ISS4(1, 8)
  VX_W_ISS4(2, 1) VX_W_ISS4(2, 2) VX_W_ISS4(2, 4) VX_W_ISS4(2, 8)
#undef VX_W_ISS4
  return false;
}


}  // namespace vx::kern::dense
