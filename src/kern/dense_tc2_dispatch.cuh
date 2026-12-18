#pragma once
// Lightweight Tensor Core GEMV dispatcher API header (zero __global__ kernels).
// Heavy TC2 / tc2v3 / tc2_16816 / tc2x MMA kernel instantiations live in src/gpu/engine_dense_tc2.cu.
#include <cstdint>
#include <cuda_runtime.h>

#include "kern/dense_gemv.cuh"
#include "kern/dense_register.h"
#include "kern/registry.h"

namespace vx::kern::dense {

inline constexpr int kTc2Slots = 6;
inline constexpr int kNumShapeClasses = 7;
inline constexpr int kTc2FmtSuperBytes[kNumTc2Fmts] = {
    210, 176, 144, 272, 136, 144, 110, 98,
    82,  110, 84,  512, 512, 136, 144,
};
inline constexpr const char* kTc2FmtLabels[kNumTc2Fmts] = {
    "Q6_K",  "Q5_K", "Q4_K", "Q8_0", "IQ4_XS", "IQ4_NL", "IQ3_S", "IQ3_XXS",
    "IQ2_S", "Q3_K", "Q2_K", "BF16", "F16",    "MXFP4",  "NVFP4",
};

inline constexpr uint64_t kTc2StaticDeviceBytes =
#if defined(CX_ARCH_PACK_AMPERE)
    static_cast<uint64_t>(kTc2Slots) * (sizeof(float) * (16 * 32768) + sizeof(unsigned) * 4096);
#else
    static_cast<uint64_t>(kTc2Slots) * (sizeof(float) * (8 * 12288) + sizeof(unsigned) * 192) +
    static_cast<uint64_t>(kTc2Slots) * (sizeof(float) * (16 * 32768) + sizeof(unsigned) * 4096);
#endif

// Winner codes per (shape_class, bucket): 0 = gemv2, 1 = tc2 (m8n8k4), 2 = tc2v3 (m8n8k4 smem), 3 = tc2_16816 (sm_75+ m16n8k16).
struct Tc2AutotuneState {
  bool done = false;
  bool active = false;
  int cc_major = 0;
  int cc_minor = 0;
  uint32_t tried_mask = 0;
  uint32_t tuned_mask = 0;
  uint8_t win[kNumShapeClasses][3] = {
      {0, 2, 1},  // 0: (6144, 2560)
      {1, 2, 1},  // 1: (2560, 248320)
      {0, 2, 1},  // 2: (2560, 12288)
      {0, 2, 1},  // 3: (2560, 10240)
      {0, 2, 0},  // 4: (2560, 6144)
      {0, 0, 1},  // 5: (2560, 640/512)
      {0, 0, 0},  // 6: generic valid (K % 256 == 0 && M % 16 == 0)
  };
  float best_us[kNumShapeClasses][3] = {};
  float gemv_us[kNumShapeClasses][3] = {};
  uint8_t win_fmt[kNumTc2Fmts][kNumShapeClasses][3] = {};
  float best_us_fmt[kNumTc2Fmts][kNumShapeClasses][3] = {};
  float gemv_us_fmt[kNumTc2Fmts][kNumShapeClasses][3] = {};
  float tc16816_us_fmt[kNumTc2Fmts][kNumShapeClasses][3] = {};
};

int tc2_slot(cudaStream_t st);
void tc2_release_slot(int dev, cudaStream_t st) noexcept;
int& tc2_bps_cap_tls();

Tc2AutotuneState tc2_autotune_state(int dev = -1);
int tc2_shape_class(int K, int M);
bool tc2_dispatch_winner(int type, int K, int M, int R);
void tc2_maybe_autotune(cudaStream_t st, Registry* reg = nullptr, const CardKey* card = nullptr,
                        uint32_t fmt_mask = 0xFu);
void register_tc2_dispatch(Registry& reg);

void launch_tc2_dispatch(int type, const GemvArgs& a, int R, cudaStream_t st);
void launch_tc2_dispatch_ep(int type, const GemvArgs& a, int R, const EpStore& ep, cudaStream_t st);
void launch_tc2_dispatch_ep(int type, const GemvArgs& a, int R, const EpInject& ep, cudaStream_t st);
void launch_tc2_dispatch_ep(int type, const GemvArgs& a, int R, const EpInjectSs4& ep, cudaStream_t st);
void launch_tc2_dispatch_ep(int type, const GemvArgs& a, int R, const EpCombine& ep, cudaStream_t st);

void prepare_tc2_dispatch_store(int type, const GemvArgs& a, int R, cudaStream_t st);
void prepare_tc2_dispatch_inject(int type, const GemvArgs& a, int R, cudaStream_t st);
void prepare_tc2_dispatch_combine(int type, const GemvArgs& a, int R, cudaStream_t st);

template <class EP>
inline void prepare_tc2_dispatch(int type, const GemvArgs& a, int R, cudaStream_t st) {
  if constexpr (std::is_same_v<EP, EpStore>) prepare_tc2_dispatch_store(type, a, R, st);
  else if constexpr (std::is_same_v<EP, EpInject>) prepare_tc2_dispatch_inject(type, a, R, st);
  else prepare_tc2_dispatch_combine(type, a, R, st);
}

#ifndef VX_IN_DENSE_TC2_TU
namespace tc2_16816 {
bool enabled();
bool compiled_sm75();
bool hi_only_enabled();
bool r16_enabled();
bool supported(int type, const GemvArgs& a, int R = 4);

void prepare_ep_store(int type, const GemvArgs& a, int R, cudaStream_t st);
void prepare_ep_inject(int type, const GemvArgs& a, int R, cudaStream_t st);
void prepare_ep_combine(int type, const GemvArgs& a, int R, cudaStream_t st);

template <class EP>
inline void prepare_ep(int type, const GemvArgs& a, int R, cudaStream_t st) {
  if constexpr (std::is_same_v<EP, EpStore>) prepare_ep_store(type, a, R, st);
  else if constexpr (std::is_same_v<EP, EpInject>) prepare_ep_inject(type, a, R, st);
  else prepare_ep_combine(type, a, R, st);
}

void launch_ep_s(int type, const GemvArgs& a, int T, const EpStore& ep, cudaStream_t st, int s_override, int fp4_mode_override = -1);
void launch_ep_s(int type, const GemvArgs& a, int T, const EpInject& ep, cudaStream_t st, int s_override, int fp4_mode_override = -1);
void launch_ep_s(int type, const GemvArgs& a, int T, const EpInjectSs4& ep, cudaStream_t st, int s_override, int fp4_mode_override = -1);
void launch_ep_s(int type, const GemvArgs& a, int T, const EpCombine& ep, cudaStream_t st, int s_override, int fp4_mode_override = -1);

void launch_ep(int type, const GemvArgs& a, int T, const EpStore& ep, cudaStream_t st);
void launch_ep(int type, const GemvArgs& a, int T, const EpInject& ep, cudaStream_t st);
void launch_ep(int type, const GemvArgs& a, int T, const EpInjectSs4& ep, cudaStream_t st);
void launch_ep(int type, const GemvArgs& a, int T, const EpCombine& ep, cudaStream_t st);

bool try_launch_r16(int type, const GemvArgs& a, int R, const EpStore& ep, cudaStream_t st);
bool try_launch_r16(int type, const GemvArgs& a, int R, const EpInject& ep, cudaStream_t st);
bool try_launch_r16(int type, const GemvArgs& a, int R, const EpInjectSs4& ep, cudaStream_t st);
bool try_launch_r16(int type, const GemvArgs& a, int R, const EpCombine& ep, cudaStream_t st);
bool try_launch_head_argmax(int type, const GemvArgs& a, int R, float* am_v, int32_t* am_i, int max_parts, int* out_parts, cudaStream_t st);
}  // namespace tc2_16816

namespace tc2x {
bool tx_on();
bool l2_txq_on();
bool tx_winner(int type, int K, int M, int R);
void tx_init_device();
bool tx_dispatch(int type, const GemvArgs& a, int R, const EpStore& ep, cudaStream_t st);
bool tx_dispatch(int type, const GemvArgs& a, int R, const EpInject& ep, cudaStream_t st);
bool tx_dispatch(int type, const GemvArgs& a, int R, const EpInjectSs4& ep, cudaStream_t st);
bool tx_dispatch(int type, const GemvArgs& a, int R, const EpCombine& ep, cudaStream_t st);
}  // namespace tc2x
#endif

}  // namespace vx::kern::dense
