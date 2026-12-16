#pragma once
// src/arch/portable/arch_decode_hooks.cuh
// Portable CUDAXceed default stubs for architecture-specialized decode kernels.
// Compiles cleanly on any CUDA SM (sm_61..sm_121a) with zero runtime overhead.
// Architecture forks replace this header inside src/arch/<pack>/arch_decode_hooks.cuh.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "kern/dense_tc2_dispatch.cuh"
#include "kern/dense_ops.cuh"

namespace vx::kern::dense::p15 {

inline constexpr bool hc_q8s_on() { return false; }
inline constexpr bool ss4_on() { return false; }
inline constexpr bool l1x_on() { return false; }
inline constexpr bool rtf16_on() { return false; }
inline constexpr bool fused_rp_on() { return false; }

inline constexpr int kQ8sDownRowBytes = 40 * 272;
inline constexpr int kQ8sUpRowBytes = 352;
inline constexpr int q8s_down_row_bytes(int K) { return (K / 256) * 272; }
inline constexpr int q8s_up_row_bytes(int K) {
  return (K == 256) ? 272 : (((K + (K / 32) * 2) + 15) & ~15);
}
inline constexpr int kQ8sSlots = 1;

// Minimal placeholder device symbols so multi-GPU kernels compile cleanly;
// never written when ss4_on() == false.
__device__ float g_q8s_ss4[1][1];

inline void pack_q8_to_q8s_down(const uint8_t*, uint8_t*, int, int) {}
inline void pack_q8_to_q8s_up(const uint8_t*, uint8_t*, int, int) {}

inline constexpr bool hc_q8s_supported(int, int, int, int, int, int, bool = false, int = T_F16, int = 10240, int = 4) {
  return false;
}

inline void launch_hc_q8s(
    const exec::WindowHeader*, int,
    const uint8_t*, const uint8_t*,
    const uint8_t*, int, int64_t, bool,
    const float*, float, const float*, int,
    float*, float*, int, float*, float*,
    bool, cudaStream_t, int = 2560) {}

inline constexpr bool l1x_try_launch(int, const GemvArgs&, int, cudaStream_t) { return false; }
inline constexpr bool try_launch_router_f16_hilo(int, const GemvArgs&, int, cudaStream_t) { return false; }
inline void init_device() {}

}  // namespace vx::kern::dense::p15

namespace vx::kern::dense::hc_tc {

inline constexpr int kSlots = 1;

// Minimal placeholder device symbols so multi-GPU fused kernels compile cleanly;
// never written when hc_tc_fp16_on() == false.
__device__ __half g_hc_xnh[1][1];
__device__ float g_hc_xnscl[1][1];

inline constexpr bool hc_tc_on() { return false; }
inline constexpr bool hc_tc_fp16_on() { return false; }
inline constexpr int hc_tc_min_r() { return 999; }
inline constexpr bool router_f16_tc_on() { return false; }
inline constexpr int router_f16_min_r() { return 999; }
inline constexpr bool q8_tc_on() { return false; }
inline constexpr int router_bf16_tc_mode() { return 0; }

inline constexpr bool hc_tc_supported(int, int, int, bool, int, int, int, int, int) { return false; }
inline constexpr bool try_launch_router_bf16_tc(int, const GemvArgs&, int, cudaStream_t) { return false; }
inline constexpr bool try_launch_f16_or_q8_tc(int, const GemvArgs&, int, cudaStream_t) { return false; }

inline void init_device() {}

inline void launch_hc_tc(
    const GemvArgs&, const uint8_t*, int64_t,
    const float*, float, int, float*, float*, int,
    const float*, int, float*, int, cudaStream_t,
    bool = false) {}

}  // namespace vx::kern::dense::hc_tc
