// Separate No-RDC CUDA translation unit for Tensor Core GEMV dispatch (tc2 / tc2v3 / tc2_16816 / tc2x).
#define VX_IN_DENSE_TC2_TU 1
#include "gpu/engine_tu_tables.cuh"
#include "kern/dense_tc2_dispatch.cuh"
#include "kern/dense_tc2_dispatch_impl.cuh"

namespace vx::gpu {
void dense_tc2_init_device_tables() { copy_deq_device_tables_tu(); }
}  // namespace vx::gpu

namespace vx::kern::dense {

int& tc2_bps_cap_tls() {
  static thread_local int v = 0;
  return v;
}

void launch_tc2_dispatch_ep(int type, const GemvArgs& a, int R, const EpStore& ep, cudaStream_t st) {
  launch_tc2_dispatch_ep_impl<EpStore>(type, a, R, ep, st);
}
void launch_tc2_dispatch_ep(int type, const GemvArgs& a, int R, const EpInject& ep, cudaStream_t st) {
  launch_tc2_dispatch_ep_impl<EpInject>(type, a, R, ep, st);
}
void launch_tc2_dispatch_ep(int type, const GemvArgs& a, int R, const EpInjectSs4& ep, cudaStream_t st) {
  launch_tc2_dispatch_ep_impl<EpInjectSs4>(type, a, R, ep, st);
}
void launch_tc2_dispatch_ep(int type, const GemvArgs& a, int R, const EpCombine& ep, cudaStream_t st) {
  launch_tc2_dispatch_ep_impl<EpCombine>(type, a, R, ep, st);
}

void prepare_tc2_dispatch_store(int type, const GemvArgs& a, int R, cudaStream_t st) {
  prepare_tc2_dispatch_impl<EpStore>(type, a, R, st);
}
void prepare_tc2_dispatch_inject(int type, const GemvArgs& a, int R, cudaStream_t st) {
  prepare_tc2_dispatch_impl<EpInject>(type, a, R, st);
}
void prepare_tc2_dispatch_combine(int type, const GemvArgs& a, int R, cudaStream_t st) {
  prepare_tc2_dispatch_impl<EpCombine>(type, a, R, st);
}

namespace tc2_16816 {

void prepare_ep_store(int type, const GemvArgs& a, int R, cudaStream_t st) { prepare_ep_tpl<EpStore>(type, a, R, st); }
void prepare_ep_inject(int type, const GemvArgs& a, int R, cudaStream_t st) { prepare_ep_tpl<EpInject>(type, a, R, st); }
void prepare_ep_combine(int type, const GemvArgs& a, int R, cudaStream_t st) { prepare_ep_tpl<EpCombine>(type, a, R, st); }

void launch_ep_s(int type, const GemvArgs& a, int T, const EpStore& ep, cudaStream_t st, int s_override, int fp4_mode_override) {
  launch_ep_s_tpl<EpStore>(type, a, T, ep, st, s_override, fp4_mode_override);
}
void launch_ep_s(int type, const GemvArgs& a, int T, const EpInject& ep, cudaStream_t st, int s_override, int fp4_mode_override) {
  launch_ep_s_tpl<EpInject>(type, a, T, ep, st, s_override, fp4_mode_override);
}
void launch_ep_s(int type, const GemvArgs& a, int T, const EpInjectSs4& ep, cudaStream_t st, int s_override, int fp4_mode_override) {
  launch_ep_s_tpl<EpInjectSs4>(type, a, T, ep, st, s_override, fp4_mode_override);
}
void launch_ep_s(int type, const GemvArgs& a, int T, const EpCombine& ep, cudaStream_t st, int s_override, int fp4_mode_override) {
  launch_ep_s_tpl<EpCombine>(type, a, T, ep, st, s_override, fp4_mode_override);
}

void launch_ep(int type, const GemvArgs& a, int T, const EpStore& ep, cudaStream_t st) { launch_ep_tpl<EpStore>(type, a, T, ep, st); }
void launch_ep(int type, const GemvArgs& a, int T, const EpInject& ep, cudaStream_t st) { launch_ep_tpl<EpInject>(type, a, T, ep, st); }
void launch_ep(int type, const GemvArgs& a, int T, const EpInjectSs4& ep, cudaStream_t st) { launch_ep_tpl<EpInjectSs4>(type, a, T, ep, st); }
void launch_ep(int type, const GemvArgs& a, int T, const EpCombine& ep, cudaStream_t st) { launch_ep_tpl<EpCombine>(type, a, T, ep, st); }

bool try_launch_r16(int type, const GemvArgs& a, int R, const EpStore& ep, cudaStream_t st) { return try_launch_r16_tpl<EpStore>(type, a, R, ep, st); }
bool try_launch_r16(int type, const GemvArgs& a, int R, const EpInject& ep, cudaStream_t st) { return try_launch_r16_tpl<EpInject>(type, a, R, ep, st); }
bool try_launch_r16(int type, const GemvArgs& a, int R, const EpInjectSs4& ep, cudaStream_t st) { return try_launch_r16_tpl<EpInjectSs4>(type, a, R, ep, st); }
bool try_launch_r16(int type, const GemvArgs& a, int R, const EpCombine& ep, cudaStream_t st) { return try_launch_r16_tpl<EpCombine>(type, a, R, ep, st); }
bool try_launch_head_argmax(int type, const GemvArgs& a, int R, float* am_v, int32_t* am_i, int max_parts, int* out_parts, cudaStream_t st) {
  return try_launch_head_argmax_tpl(type, a, R, am_v, am_i, max_parts, out_parts, st);
}

}  // namespace tc2_16816

namespace tc2x {

bool tx_dispatch(int type, const GemvArgs& a, int R, const EpStore& ep, cudaStream_t st) { return tx_dispatch_tpl<EpStore>(type, a, R, ep, st); }
bool tx_dispatch(int type, const GemvArgs& a, int R, const EpInject& ep, cudaStream_t st) { return tx_dispatch_tpl<EpInject>(type, a, R, ep, st); }
bool tx_dispatch(int type, const GemvArgs& a, int R, const EpInjectSs4& ep, cudaStream_t st) { return tx_dispatch_tpl<EpInjectSs4>(type, a, R, ep, st); }
bool tx_dispatch(int type, const GemvArgs& a, int R, const EpCombine& ep, cudaStream_t st) { return tx_dispatch_tpl<EpCombine>(type, a, R, ep, st); }

}  // namespace tc2x

}  // namespace vx::kern::dense
