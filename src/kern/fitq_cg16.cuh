#pragma once
// Shared cp.async.cg.16B FITQ staging helpers used by both fitq_hc3.cuh and r5_mega_ampere.cuh.
#include <cstdint>
#include "gpu/arch_policy.cuh"

namespace vx::kern::fitq_k {

__device__ __forceinline__ int stage_fitq_bytes_cg16(
    const uint8_t* src, int nbytes, int lane, uint32_t* sm_u32,
    bool safe_head = true, bool safe_tail = true) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead16 = static_cast<int>(addr & 15u);
  const uint8_t* base16 = reinterpret_cast<const uint8_t*>(addr & ~uintptr_t(15));
  const int end_off = lead16 + nbytes;
  const int first_v16 = (lead16 + 15) >> 4;
  const int end_v16 = end_off >> 4;

  for (int v = first_v16 + lane; v < end_v16; v += 32) {
    vx::gpu::cp_async_cg_16B(sm_u32 + (v << 2), base16 + (v << 4));
  }
  if (lead16 != 0) {
    const int w_start = lead16 >> 2;
    const int lead4 = lead16 & 3;
    const int first_full_w = w_start + (lead4 ? 1 : 0);
    if (lead4 && lane == 0) {
      if (safe_head) {
        vx::gpu::cp_async_ca_4B(sm_u32 + w_start, base16 + (w_start << 2));
      } else {
        sm_u32[w_start] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(src))) << 16;
      }
    }
    const int w_idx = first_full_w + lane;
    if (w_idx < 4 && (w_idx << 2) + 4 <= end_off) {
      vx::gpu::cp_async_ca_4B(sm_u32 + w_idx, base16 + (w_idx << 2));
    }
  }
  const int tail_start = end_v16 << 4;
  if (tail_start < end_off) {
    const int w_tail_start = max(tail_start >> 2, (lead16 + 3) >> 2);
    const int w_tail_end = end_off >> 2;
    const int w_idx = w_tail_start + lane;
    if (w_idx < w_tail_end) {
      vx::gpu::cp_async_ca_4B(sm_u32 + w_idx, base16 + (w_idx << 2));
    }
    if ((end_off & 2) != 0 && lane == 0) {
      if (safe_tail) {
        vx::gpu::cp_async_ca_4B(sm_u32 + w_tail_end, base16 + (w_tail_end << 2));
      } else {
        sm_u32[w_tail_end] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(base16 + (w_tail_end << 2))));
      }
    }
  }
  return lead16;
}

__device__ __forceinline__ int stage_fitq_cg16_fast(
    const uint8_t* src, int nbytes, int lane, uint32_t* sm_u32) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead16 = static_cast<int>(addr & 15u);
  const uint8_t* base16 = reinterpret_cast<const uint8_t*>(addr & ~uintptr_t(15));
  const int nv16 = (lead16 + nbytes + 15) >> 4;
  for (int v = lane; v < nv16; v += 32) {
    vx::gpu::cp_async_cg_16B(sm_u32 + (v << 2), base16 + (v << 4));
  }
  return lead16;
}

}  // namespace vx::kern::fitq_k
