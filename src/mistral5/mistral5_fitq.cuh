#pragma once
// Ampere sm_80/sm_86 native ungated FITQ-128 (GGUF types 58..63: FITQ_T2..FITQ_T5) MoE kernels for Mistral 5.
//
// Mistral 5 routed experts are ungated 2-matrix MLPs in a 768-dim latent space:
//   up   : [M = 4096, K = 768]   (6 x 128-elem FITQ blocks per row, canonical GGUF row-major, 0 load-time swizzle)
//   act  : smooth tanh-clamped ReLU^2 fused with in-register R_128 = D(s_128)*H_128 + FitqAct128 quantization
//   down : [M = 768,  K = 4096]  (32 x 128-elem FITQ blocks per row, canonical GGUF row-major)
//
// Kernels provided:
//   1. Exact rotated FP32 grouped Up / Down (Mode::Exact / reference verification, bit-exact vs dequant_block).
//   2. Fast Ampere Decode / Verify grouped Up / Down (2-stage cp.async.cg.16B + dp4a.u32.s32, nc==1/2 fast paths,
//      Split-K KS=4 on Down when AtomicOut && decode_fast to saturate all Ampere SMs).
//   3. Fast Ampere Prefill grouped Up / Down (mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 INT8 Tensor Core,
//      64 rows/CTA x 16 cells/tile, 2-stage cp.async.ca.4B, 0 bank conflicts, 0 __syncthreads).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "core/error.h"
#include "core/ggml_types.h"
#include "gpu/arch_policy.cuh"
#include "kern/fitq_cg16.cuh"
#include "kern/fitq_common.cuh"
#include "quant/fitq.h"

namespace vx::mistral5::fitq {

using vx::kern::fitq_k::FitqAct128;
using vx::kern::fitq_k::decode_4steps_smem;
using vx::kern::fitq_k::dp4a_u8s8;
using vx::kern::fitq_k::fitq_smem_d;
using vx::kern::fitq_k::fwht128_sign_in_reg;
using vx::kern::fitq_k::quant_act128_in_reg;
using vx::kern::fitq_k::stage_fitq_bytes_cg16;
using vx::kern::fitq_k::stage_fitq_bytes_warp;

// Mistral 5 smooth tanh-clamped ReLU^2 activation: (c * tanh(relu(x) / c))^2.
__device__ __forceinline__ float clamped_relu2(float x, float clamp_c) {
  if (x <= 0.0f) return 0.0f;
  if (clamp_c > 0.0f) {
    const float y = clamp_c * tanhf(x / clamp_c);
    return y * y;
  }
  return x * x;
}

// ---- Activation Rotation & Quantization Kernels ----

// Quantizes X [n_rows, K] -> FitqAct128 [n_rows, K / 128] (1 warp per 128-elem block, 4 warps/CTA).
__global__ void __launch_bounds__(128) m5_fitq_quant_act128_kernel(
    const float* __restrict__ x, FitqAct128* __restrict__ dst, int n_rows, int K) {
  const int nb = K >> 7;
  const int total = n_rows * nb;
  const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (wid >= total) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = wid / nb;
  const int b = wid - row * nb;
  const float4 v = *reinterpret_cast<const float4*>(x + static_cast<int64_t>(row) * K + b * 128 + lane * 4);
  quant_act128_in_reg(v.x, v.y, v.z, v.w, lane, dst + wid);
}

// Fused clamped_relu2 + R_128 + FitqAct128 quantization for MoE hidden cells h [n_cells, K].
// If d_counts != nullptr, reads live cell count from d_counts[1] (CUDA-Graph safe).
__global__ void __launch_bounds__(128) m5_fitq_relu2_quant_act128_kernel(
    const float* __restrict__ h, FitqAct128* __restrict__ dst,
    int n_cells_max, int K, float clamp_c, const int* __restrict__ d_counts) {
  const int n_cells = d_counts ? d_counts[1] : n_cells_max;
  const int nb = K >> 7;
  const int total = n_cells * nb;
  const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (wid >= total) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int cell = wid / nb;
  const int b = wid - cell * nb;
  const float4 v = *reinterpret_cast<const float4*>(h + static_cast<int64_t>(cell) * K + b * 128 + lane * 4);
  quant_act128_in_reg(clamped_relu2(v.x, clamp_c), clamped_relu2(v.y, clamp_c),
                      clamped_relu2(v.z, clamp_c), clamped_relu2(v.w, clamp_c),
                      lane, dst + wid);
}

// Exact FP32 R_128 rotation (optional fused clamped_relu2) -> dst_rot [n_rows, K] linear float4 per lane.
__global__ void __launch_bounds__(128) m5_fitq_rot_f32_kernel(
    const float* __restrict__ x, float* __restrict__ dst_rot,
    int n_rows_max, int K, bool apply_relu2, float clamp_c, const int* __restrict__ d_counts) {
  const int n_rows = d_counts ? d_counts[1] : n_rows_max;
  const int nb = K >> 7;
  const int total = n_rows * nb;
  const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (wid >= total) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = wid / nb;
  const int b = wid - row * nb;
  const float4 v = *reinterpret_cast<const float4*>(x + static_cast<int64_t>(row) * K + b * 128 + lane * 4);
  float v0 = apply_relu2 ? clamped_relu2(v.x, clamp_c) : v.x;
  float v1 = apply_relu2 ? clamped_relu2(v.y, clamp_c) : v.y;
  float v2 = apply_relu2 ? clamped_relu2(v.z, clamp_c) : v.z;
  float v3 = apply_relu2 ? clamped_relu2(v.w, clamp_c) : v.w;
  fwht128_sign_in_reg(v0, v1, v2, v3, lane);
  *reinterpret_cast<float4*>(dst_rot + static_cast<int64_t>(row) * K + b * 128 + lane * 4) =
      make_float4(v0, v1, v2, v3);
}

// ---- 1. Exact Rotated FP32 Grouped FITQ-128 Up / Down Kernel ----

template <int FTYPE, bool IsDown, bool AtomicOut>
__global__ void __launch_bounds__(256) m5_fitq_exact_f32_kernel(
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const float* __restrict__ x_rot, float* __restrict__ out,
    int ng_max, int K, int M, const int* __restrict__ d_counts) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWords = ((4 * BB + 15) >> 2) | 1;
  constexpr int kGrpNc = 4;

  __shared__ uint32_t sm_w[8][kSmWords];

  const int ng = d_counts ? d_counts[0] : ng_max;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;   // 0..3 (which of the 4 staged 128-blocks)
  const int sub = lane & 7;   // 0..7 (which 16-elem chunk inside the 128-block)
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  if (o >= M) return;

  const int nb = K >> 7;
  const int64_t row_bytes = static_cast<int64_t>(nb) * BB;
  const uint8_t* wrow = reinterpret_cast<const uint8_t*>(ptrs[g]) + static_cast<int64_t>(o) * row_bytes;
  const int c0 = starts[g];
  const int c1 = starts[g + 1];

  for (int ec = c0; ec < c1; ec += kGrpNc) {
    const int nc = min(kGrpNc, c1 - ec);
    float acc[kGrpNc];
#pragma unroll
    for (int c = 0; c < kGrpNc; ++c) acc[c] = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 4) {
      const int rem = min(4, nb - b0);
      const int lead = stage_fitq_bytes_warp<true>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
      __syncwarp();

      float part[kGrpNc];
#pragma unroll
      for (int c = 0; c < kGrpNc; ++c) part[c] = 0.0f;

      if (bi < rem) {
        const int boff = lead + bi * BB;
        const int base_w = boff >> 2;
        const bool odd = (boff & 2) != 0;
        const float sc = fitq_smem_d(sm_w[warp], base_w, odd);
        uint32_t q[4];
        decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);

#pragma unroll
        for (int c = 0; c < kGrpNc; ++c) {
          if (c < nc) {
            const int act_row = IsDown ? (ec + c) : cell_row[ec + c];
            const float4* xr4 = reinterpret_cast<const float4*>(
                x_rot + static_cast<int64_t>(act_row) * K + (b0 + bi) * 128);
            float dot = 0.0f;
#pragma unroll
            for (int st = 0; st < 4; ++st) {
              const uint32_t qw = q[st];
              const float4 xv = __ldg(xr4 + (4 * sub + st));
              const float w0 = static_cast<float>(qw & 0xFFu) - Tr::kCentre;
              const float w1 = static_cast<float>((qw >> 8) & 0xFFu) - Tr::kCentre;
              const float w2 = static_cast<float>((qw >> 16) & 0xFFu) - Tr::kCentre;
              const float w3 = static_cast<float>((qw >> 24) & 0xFFu) - Tr::kCentre;
              dot = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, dot))));
            }
            part[c] = dot * sc;
          }
        }
      }
      __syncwarp();

#pragma unroll
      for (int c = 0; c < kGrpNc; ++c) {
        if (c < nc) {
          float v = part[c];
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
          acc[c] += v;
        }
      }
    }

    if (lane == 0) {
#pragma unroll
      for (int c = 0; c < kGrpNc; ++c) {
        if (c < nc) {
          if constexpr (IsDown) {
            const float val = acc[c] * cell_w[ec + c];
            if constexpr (AtomicOut) {
              atomicAdd(out + static_cast<int64_t>(cell_row[ec + c]) * M + o, val);
            } else {
              out[static_cast<int64_t>(ec + c) * M + o] = val;
            }
          } else {
            out[static_cast<int64_t>(ec + c) * M + o] = acc[c];
          }
        }
      }
    }
  }
}

// ---- 2. Fast Ampere Decode / Verify Grouped FITQ-128 dp4a + cp.async.cg.16B Kernel ----

template <int FTYPE, bool IsDown, bool AtomicOut, int KS>
__global__ void __launch_bounds__(256) m5_fitq_decode_dp4a_kernel(
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const FitqAct128* __restrict__ xq, float* __restrict__ out,
    int ng_max, int K, int M, const int* __restrict__ d_counts) {
  static_assert(KS == 1 || (IsDown && AtomicOut), "Split-K KS > 1 requires IsDown && AtomicOut");
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  // 16-byte aligned SMEM stride per warp per stage for cp.async.cg.16B (lead16 <= 14 + 4*BB + 15).
  constexpr int kSmStride = (((4 * BB + 31) + 15) / 16) * 4;
  constexpr int kGrpNc = 4;

  __shared__ __align__(16) uint32_t sm_w[2][8][kSmStride];

  const int ng = d_counts ? d_counts[0] : ng_max;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  if (o >= M) return;

  const int nb = K >> 7;
  int b_beg = 0;
  int b_end = nb;
  if constexpr (KS > 1) {
    const int ks = static_cast<int>(blockIdx.z);
    const int chunk = (nb + KS - 1) / KS;
    b_beg = ks * chunk;
    b_end = min(nb, b_beg + chunk);
    if (b_beg >= b_end) return;
  }

  const int64_t row_bytes = static_cast<int64_t>(nb) * BB;
  const uint8_t* wrow = reinterpret_cast<const uint8_t*>(ptrs[g]) + static_cast<int64_t>(o) * row_bytes;
  const int c0 = starts[g];
  const int c1 = starts[g + 1];

  auto stage_chunk = [&](int b0, int stg) -> int {
    const int rem = min(4, b_end - b0);
    const bool safe_head = (o > 0 || b0 > 0);
    const bool safe_tail = (o + 1 < M || b0 + rem < nb);
    const int lead = stage_fitq_bytes_cg16(
        wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[stg][warp], safe_head, safe_tail);
    vx::gpu::cp_async_commit();
    return lead;
  };

  for (int ec = c0; ec < c1; ec += kGrpNc) {
    const int nc = min(kGrpNc, c1 - ec);

    if (nc == 1) {
      const int ar0 = IsDown ? ec : cell_row[ec];
      const FitqAct128* ax0 = xq + static_cast<int64_t>(ar0) * nb;
      float acc0 = 0.0f;

      int lead_cur = stage_chunk(b_beg, 0);
      int step = 0;
      for (int b0 = b_beg; b0 < b_end; b0 += 4, ++step) {
        const int cur = step & 1;
        const int rem = min(4, b_end - b0);
        int lead_next = 0;
        if (b0 + 4 < b_end) {
          lead_next = stage_chunk(b0 + 4, cur ^ 1);
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncwarp();

        float sc = 0.0f;
        int32_t isum = 0;
        const FitqAct128* ah = nullptr;
        if (bi < rem) {
          const int boff = lead_cur + bi * BB;
          const int base_w = boff >> 2;
          const bool odd = (boff & 2) != 0;
          sc = fitq_smem_d(sm_w[cur][warp], base_w, odd);
          uint32_t q[4];
          decode_4steps_smem<FTYPE>(sm_w[cur][warp], base_w, odd, sub, q);
          ah = ax0 + (b0 + bi);
          const int4 a4 = __ldg(reinterpret_cast<const int4*>(ah->qs) + sub);
          isum = dp4a_u8s8(q[0], a4.x, isum);
          isum = dp4a_u8s8(q[1], a4.y, isum);
          isum = dp4a_u8s8(q[2], a4.z, isum);
          isum = dp4a_u8s8(q[3], a4.w, isum);
        }
        __syncwarp();

        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
        float v = 0.0f;
        if (bi < rem && sub == 0) {
          v = __fmaf_rn(-Tr::kCentre, __ldg(&ah->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ah->scale));
        }
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
        acc0 += v;
        lead_cur = lead_next;
      }

      if (lane == 0) {
        if constexpr (IsDown) {
          const float val = acc0 * cell_w[ec];
          if constexpr (AtomicOut) {
            atomicAdd(out + static_cast<int64_t>(cell_row[ec]) * M + o, val);
          } else {
            out[static_cast<int64_t>(ec) * M + o] = val;
          }
        } else {
          out[static_cast<int64_t>(ec) * M + o] = acc0;
        }
      }
    } else if (nc == 2) {
      const int ar0 = IsDown ? ec : cell_row[ec];
      const int ar1 = IsDown ? (ec + 1) : cell_row[ec + 1];
      const FitqAct128* ax0 = xq + static_cast<int64_t>(ar0) * nb;
      const FitqAct128* ax1 = xq + static_cast<int64_t>(ar1) * nb;
      float acc0 = 0.0f, acc1 = 0.0f;

      int lead_cur = stage_chunk(b_beg, 0);
      int step = 0;
      for (int b0 = b_beg; b0 < b_end; b0 += 4, ++step) {
        const int cur = step & 1;
        const int rem = min(4, b_end - b0);
        int lead_next = 0;
        if (b0 + 4 < b_end) {
          lead_next = stage_chunk(b0 + 4, cur ^ 1);
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncwarp();

        float sc = 0.0f;
        int32_t is0 = 0, is1 = 0;
        const FitqAct128* ah0 = nullptr;
        const FitqAct128* ah1 = nullptr;
        if (bi < rem) {
          const int boff = lead_cur + bi * BB;
          const int base_w = boff >> 2;
          const bool odd = (boff & 2) != 0;
          sc = fitq_smem_d(sm_w[cur][warp], base_w, odd);
          uint32_t q[4];
          decode_4steps_smem<FTYPE>(sm_w[cur][warp], base_w, odd, sub, q);
          ah0 = ax0 + (b0 + bi);
          ah1 = ax1 + (b0 + bi);
          const int4 a40 = __ldg(reinterpret_cast<const int4*>(ah0->qs) + sub);
          is0 = dp4a_u8s8(q[0], a40.x, is0);
          is0 = dp4a_u8s8(q[1], a40.y, is0);
          is0 = dp4a_u8s8(q[2], a40.z, is0);
          is0 = dp4a_u8s8(q[3], a40.w, is0);
          const int4 a41 = __ldg(reinterpret_cast<const int4*>(ah1->qs) + sub);
          is1 = dp4a_u8s8(q[0], a41.x, is1);
          is1 = dp4a_u8s8(q[1], a41.y, is1);
          is1 = dp4a_u8s8(q[2], a41.z, is1);
          is1 = dp4a_u8s8(q[3], a41.w, is1);
        }
        __syncwarp();

        is0 += __shfl_xor_sync(0xFFFFFFFFu, is0, 1);
        is0 += __shfl_xor_sync(0xFFFFFFFFu, is0, 2);
        is0 += __shfl_xor_sync(0xFFFFFFFFu, is0, 4);
        is1 += __shfl_xor_sync(0xFFFFFFFFu, is1, 1);
        is1 += __shfl_xor_sync(0xFFFFFFFFu, is1, 2);
        is1 += __shfl_xor_sync(0xFFFFFFFFu, is1, 4);
        float v0 = 0.0f, v1 = 0.0f;
        if (bi < rem && sub == 0) {
          v0 = __fmaf_rn(-Tr::kCentre, __ldg(&ah0->sum_a), static_cast<float>(is0)) * (sc * __ldg(&ah0->scale));
          v1 = __fmaf_rn(-Tr::kCentre, __ldg(&ah1->sum_a), static_cast<float>(is1)) * (sc * __ldg(&ah1->scale));
        }
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8);
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 16);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 16);
        acc0 += v0;
        acc1 += v1;
        lead_cur = lead_next;
      }

      if (lane == 0) {
        if constexpr (IsDown) {
          const float val0 = acc0 * cell_w[ec];
          const float val1 = acc1 * cell_w[ec + 1];
          if constexpr (AtomicOut) {
            atomicAdd(out + static_cast<int64_t>(cell_row[ec]) * M + o, val0);
            atomicAdd(out + static_cast<int64_t>(cell_row[ec + 1]) * M + o, val1);
          } else {
            out[static_cast<int64_t>(ec) * M + o] = val0;
            out[static_cast<int64_t>(ec + 1) * M + o] = val1;
          }
        } else {
          out[static_cast<int64_t>(ec) * M + o] = acc0;
          out[static_cast<int64_t>(ec + 1) * M + o] = acc1;
        }
      }
    } else {
      float acc[kGrpNc];
#pragma unroll
      for (int c = 0; c < kGrpNc; ++c) acc[c] = 0.0f;

      int lead_cur = stage_chunk(b_beg, 0);
      int step = 0;
      for (int b0 = b_beg; b0 < b_end; b0 += 4, ++step) {
        const int cur = step & 1;
        const int rem = min(4, b_end - b0);
        int lead_next = 0;
        if (b0 + 4 < b_end) {
          lead_next = stage_chunk(b0 + 4, cur ^ 1);
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncwarp();

        float sc = 0.0f;
        int32_t idot[kGrpNc];
#pragma unroll
        for (int c = 0; c < kGrpNc; ++c) idot[c] = 0;

        if (bi < rem) {
          const int boff = lead_cur + bi * BB;
          const int base_w = boff >> 2;
          const bool odd = (boff & 2) != 0;
          sc = fitq_smem_d(sm_w[cur][warp], base_w, odd);
          uint32_t q[4];
          decode_4steps_smem<FTYPE>(sm_w[cur][warp], base_w, odd, sub, q);
#pragma unroll
          for (int c = 0; c < kGrpNc; ++c) {
            if (c < nc) {
              const int ar = IsDown ? (ec + c) : cell_row[ec + c];
              const FitqAct128* ah = xq + static_cast<int64_t>(ar) * nb + (b0 + bi);
              const int4 a4 = __ldg(reinterpret_cast<const int4*>(ah->qs) + sub);
              int32_t isum = 0;
              isum = dp4a_u8s8(q[0], a4.x, isum);
              isum = dp4a_u8s8(q[1], a4.y, isum);
              isum = dp4a_u8s8(q[2], a4.z, isum);
              isum = dp4a_u8s8(q[3], a4.w, isum);
              idot[c] = isum;
            }
          }
        }
        __syncwarp();

#pragma unroll
        for (int c = 0; c < kGrpNc; ++c) {
          if (c < nc) {
            int32_t isum = idot[c];
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
            float v = 0.0f;
            if (bi < rem && sub == 0) {
              const int ar = IsDown ? (ec + c) : cell_row[ec + c];
              const FitqAct128* ah = xq + static_cast<int64_t>(ar) * nb + (b0 + bi);
              v = __fmaf_rn(-Tr::kCentre, __ldg(&ah->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ah->scale));
            }
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            acc[c] += v;
          }
        }
        lead_cur = lead_next;
      }

      if (lane == 0) {
#pragma unroll
        for (int c = 0; c < kGrpNc; ++c) {
          if (c < nc) {
            if constexpr (IsDown) {
              const float val = acc[c] * cell_w[ec + c];
              if constexpr (AtomicOut) {
                atomicAdd(out + static_cast<int64_t>(cell_row[ec + c]) * M + o, val);
              } else {
                out[static_cast<int64_t>(ec + c) * M + o] = val;
              }
            } else {
              out[static_cast<int64_t>(ec + c) * M + o] = acc[c];
            }
          }
        }
      }
    }
  }
}

// ---- 3. Fast Ampere sm_80+ Native INT8 Tensor Core (mma.m16n8k32.s32.u8.s8) Prefill Grouped Kernel ----

template <int BB>
__device__ __forceinline__ void stage_m5_fitq_blk_async_16l(
    const uint8_t* src, int wi, uint32_t* dst, uint8_t* odd_out) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead = static_cast<int>(addr & 3u);
  const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
  const int total = lead + BB;
  const int nw_full = total >> 2;
  const int first_full = lead ? 1 : 0;
  if (wi == 0) {
    *odd_out = static_cast<uint8_t>(lead != 0);
    if (lead != 0) {
      dst[0] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(src))) << 16;
    } else if ((total & 2) != 0) {
      dst[nw_full] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s4 + nw_full)));
    }
  }
  if (wi >= first_full && wi < nw_full) {
    vx::gpu::cp_async_ca_4B(dst + wi, s4 + wi);
  }
  if constexpr ((BB + 2) / 4 > 16) {
    const int i2 = wi + 16;
    if (i2 < nw_full) {
      vx::gpu::cp_async_ca_4B(dst + i2, s4 + i2);
    }
  }
}

template <int FTYPE, bool IsDown, bool AtomicOut>
__global__ void __launch_bounds__(128, 4) m5_fitq_imma16832_kernel(
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const FitqAct128* __restrict__ xq, float* __restrict__ out,
    int ng_max, int K, int M, const int* __restrict__ d_counts) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kWStride = ((BB + 7) / 4) | 1;  // odd stride -> zero SMEM bank conflicts
  constexpr int kGrpNcMax = 32;  // 4 N-tiles x 8 cells -> 2x fewer HBM weight reads & trellis decodes on prefill!

  __shared__ uint32_t sm_w[2][4][16][kWStride];
  __shared__ uint8_t sm_odd[2][4][16];
  __shared__ __align__(16) uint32_t sm_q[4][128];

  const int ng = d_counts ? d_counts[0] : ng_max;
  const int g = static_cast<int>(blockIdx.y);
  const int nb = K >> 7;
  if (g >= ng || nb <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;   // 0..7
  const int t_id = lane & 3;    // 0..3
  const int sub_r = lane >> 4;  // 0..1
  const int wi = lane & 15;     // 0..15
  const int dec_row = lane & 15;
  const int dec_hi = lane >> 4;

  const int row_base = static_cast<int>(blockIdx.x) * 64 + warp * 16;
  if (row_base >= M) return;

  const int64_t row_bytes = static_cast<int64_t>(nb) * BB;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(ptrs[g]);
  const int e0 = starts[g];
  const int e1 = starts[g + 1];

  for (int ec = e0; ec < e1; ec += kGrpNcMax) {
    const int nc = min(kGrpNcMax, e1 - ec);
    const bool has_t1 = (nc > 8);
    const bool has_t2 = (nc > 16);
    const bool has_t3 = (nc > 24);
    const int fallback_ar = IsDown ? ec : cell_row[ec];
    const int ar_g0 = (g_id < nc) ? (IsDown ? (ec + g_id) : cell_row[ec + g_id]) : fallback_ar;
    const int ar_g1 = (has_t1 && (8 + g_id) < nc) ? (IsDown ? (ec + 8 + g_id) : cell_row[ec + 8 + g_id]) : fallback_ar;
    const int ar_g2 = (has_t2 && (16 + g_id) < nc) ? (IsDown ? (ec + 16 + g_id) : cell_row[ec + 16 + g_id]) : fallback_ar;
    const int ar_g3 = (has_t3 && (24 + g_id) < nc) ? (IsDown ? (ec + 24 + g_id) : cell_row[ec + 24 + g_id]) : fallback_ar;

    auto stage_blk = [&](int blk, int stg) {
#pragma unroll 2
      for (int pr = 0; pr < 8; ++pr) {
        const int r_loc = pr * 2 + sub_r;
        const int row = row_base + r_loc;
        const int rc = (row < M) ? row : (M - 1);
        const uint8_t* src = base + static_cast<int64_t>(rc) * row_bytes + static_cast<int64_t>(blk) * BB;
        stage_m5_fitq_blk_async_16l<BB>(src, wi, sm_w[stg][warp][r_loc], &sm_odd[stg][warp][r_loc]);
      }
      vx::gpu::cp_async_commit();
    };

    stage_blk(0, 0);

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; ++b) {
      const int cur = b & 1;
      if (b + 1 < nb) {
        stage_blk(b + 1, cur ^ 1);
        vx::gpu::cp_async_wait<1>();
      } else {
        vx::gpu::cp_async_wait<0>();
      }
      __syncwarp();

      const uint32_t* w_dec = sm_w[cur][warp][dec_row];
      const bool odd_dec = sm_odd[cur][warp][dec_row] != 0;

      int32_t id0[4] = {0, 0, 0, 0};
      int32_t id1[4] = {0, 0, 0, 0};
      int32_t id2[4] = {0, 0, 0, 0};
      int32_t id3[4] = {0, 0, 0, 0};
#pragma unroll 1
      for (int s32 = 0; s32 < 4; ++s32) {
        uint32_t q[4];
        decode_4steps_smem<FTYPE>(w_dec, 0, odd_dec, 2 * s32 + dec_hi, q);
        reinterpret_cast<uint4*>(sm_q[warp])[lane] = make_uint4(q[0], q[1], q[2], q[3]);
        __syncwarp();

        const uint32_t a0 = sm_q[warp][lane];
        const uint32_t a1 = sm_q[warp][32 + lane];
        const uint32_t a2 = sm_q[warp][64 + lane];
        const uint32_t a3 = sm_q[warp][96 + lane];
        const FitqAct128* ax0 = xq + (static_cast<int64_t>(ar_g0) * nb + b);
        const int32_t b0 = __ldg(&ax0->qs[8 * s32 + t_id]);
        const int32_t b1 = __ldg(&ax0->qs[8 * s32 + 4 + t_id]);
        vx::gpu::mma_m16n8k32_s32_u8_s8(id0[0], id0[1], id0[2], id0[3], a0, a1, a2, a3, b0, b1);
        if (has_t1) {
          const FitqAct128* ax1 = xq + (static_cast<int64_t>(ar_g1) * nb + b);
          const int32_t b0_1 = __ldg(&ax1->qs[8 * s32 + t_id]);
          const int32_t b1_1 = __ldg(&ax1->qs[8 * s32 + 4 + t_id]);
          vx::gpu::mma_m16n8k32_s32_u8_s8(id1[0], id1[1], id1[2], id1[3], a0, a1, a2, a3, b0_1, b1_1);
        }
        if (has_t2) {
          const FitqAct128* ax2 = xq + (static_cast<int64_t>(ar_g2) * nb + b);
          const int32_t b0_2 = __ldg(&ax2->qs[8 * s32 + t_id]);
          const int32_t b1_2 = __ldg(&ax2->qs[8 * s32 + 4 + t_id]);
          vx::gpu::mma_m16n8k32_s32_u8_s8(id2[0], id2[1], id2[2], id2[3], a0, a1, a2, a3, b0_2, b1_2);
        }
        if (has_t3) {
          const FitqAct128* ax3 = xq + (static_cast<int64_t>(ar_g3) * nb + b);
          const int32_t b0_3 = __ldg(&ax3->qs[8 * s32 + t_id]);
          const int32_t b1_3 = __ldg(&ax3->qs[8 * s32 + 4 + t_id]);
          vx::gpu::mma_m16n8k32_s32_u8_s8(id3[0], id3[1], id3[2], id3[3], a0, a1, a2, a3, b0_3, b1_3);
        }
        __syncwarp();
      }

      const float sc_lo = fitq_smem_d(sm_w[cur][warp][g_id], 0, sm_odd[cur][warp][g_id] != 0);
      const float sc_hi = fitq_smem_d(sm_w[cur][warp][g_id + 8], 0, sm_odd[cur][warp][g_id + 8] != 0);
      auto fold_tile = [&](int ar_g, const int32_t (&id)[4], float (&acc)[4]) {
        const FitqAct128* ax = xq + (static_cast<int64_t>(ar_g) * nb + b);
        const float my_as = (t_id == 0) ? __ldg(&ax->scale) : 0.0f;
        const float my_am = (t_id == 0) ? __ldg(&ax->sum_a) : 0.0f;
        const float as0 = __shfl_sync(0xFFFFFFFFu, my_as, 8 * t_id);
        const float am0 = __shfl_sync(0xFFFFFFFFu, my_am, 8 * t_id);
        const float as1 = __shfl_sync(0xFFFFFFFFu, my_as, 8 * t_id + 4);
        const float am1 = __shfl_sync(0xFFFFFFFFu, my_am, 8 * t_id + 4);
        acc[0] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id[0])) * (sc_lo * as0);
        acc[1] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id[1])) * (sc_lo * as1);
        acc[2] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id[2])) * (sc_hi * as0);
        acc[3] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id[3])) * (sc_hi * as1);
      };
      fold_tile(ar_g0, id0, acc0);
      if (has_t1) fold_tile(ar_g1, id1, acc1);
      if (has_t2) fold_tile(ar_g2, id2, acc2);
      if (has_t3) fold_tile(ar_g3, id3, acc3);
      __syncwarp();
    }

    auto emit = [&](int r_out, int c_rel, float v) {
      if (r_out >= M || c_rel >= nc) return;
      const int cell = ec + c_rel;
      if constexpr (IsDown) {
        const float val = v * cell_w[cell];
        if constexpr (AtomicOut) {
          atomicAdd(out + static_cast<int64_t>(cell_row[cell]) * M + r_out, val);
        } else {
          out[static_cast<int64_t>(cell) * M + r_out] = val;
        }
      } else {
        out[static_cast<int64_t>(cell) * M + r_out] = v;
      }
    };

    const int c0 = 2 * t_id;
    const int c1 = c0 + 1;
    const int r_lo = row_base + g_id;
    const int r_hi = row_base + g_id + 8;
    emit(r_lo, c0, acc0[0]);
    emit(r_lo, c1, acc0[1]);
    emit(r_hi, c0, acc0[2]);
    emit(r_hi, c1, acc0[3]);
    if (has_t1) {
      emit(r_lo, 8 + c0, acc1[0]);
      emit(r_lo, 8 + c1, acc1[1]);
      emit(r_hi, 8 + c0, acc1[2]);
      emit(r_hi, 8 + c1, acc1[3]);
    }
    if (has_t2) {
      emit(r_lo, 16 + c0, acc2[0]);
      emit(r_lo, 16 + c1, acc2[1]);
      emit(r_hi, 16 + c0, acc2[2]);
      emit(r_hi, 16 + c1, acc2[3]);
    }
    if (has_t3) {
      emit(r_lo, 24 + c0, acc3[0]);
      emit(r_lo, 24 + c1, acc3[1]);
      emit(r_hi, 24 + c0, acc3[2]);
      emit(r_hi, 24 + c1, acc3[3]);
    }
  }
#else
  (void)ptrs; (void)starts; (void)cell_row; (void)cell_w;
  (void)xq; (void)out; (void)ng_max; (void)K; (void)M; (void)d_counts;
#endif
}

// ---- Host Launchers ----

inline void launch_m5_fitq_quant_act128(const float* x, FitqAct128* dst, int n_rows, int K, cudaStream_t s) {
  if (n_rows <= 0 || K <= 0) return;
  const int total = n_rows * (K >> 7);
  m5_fitq_quant_act128_kernel<<<(total + 3) >> 2, 128, 0, s>>>(x, dst, n_rows, K);
}

inline void launch_m5_fitq_relu2_quant_act128(const float* h, FitqAct128* dst,
                                              int n_cells_max, int K, float clamp_c, cudaStream_t s,
                                              const int* d_counts = nullptr) {
  if (n_cells_max <= 0 || K <= 0) return;
  const int total = n_cells_max * (K >> 7);
  m5_fitq_relu2_quant_act128_kernel<<<(total + 3) >> 2, 128, 0, s>>>(h, dst, n_cells_max, K, clamp_c, d_counts);
}

inline void launch_m5_fitq_rot_f32(const float* x, float* dst_rot,
                                   int n_rows_max, int K, bool apply_relu2, float clamp_c, cudaStream_t s,
                                   const int* d_counts = nullptr) {
  if (n_rows_max <= 0 || K <= 0) return;
  const int total = n_rows_max * (K >> 7);
  m5_fitq_rot_f32_kernel<<<(total + 3) >> 2, 128, 0, s>>>(x, dst_rot, n_rows_max, K, apply_relu2, clamp_c, d_counts);
}

template <int FTYPE, bool IsDown, bool AtomicOut>
inline void dispatch_m5_fitq_fast(int ng_max, int K, int M, cudaStream_t s,
                                  const uint64_t* ptrs, const int* starts,
                                  const int* cell_row, const float* cell_w,
                                  const FitqAct128* xq, float* out,
                                  const int* d_counts, bool decode_fast) {
  if (ng_max <= 0 || K <= 0 || M <= 0) return;
  if (!decode_fast) {
    // Prefill / large batch: Ampere sm_80+ native INT8 Tensor Core mma.m16n8k32 (64 rows/CTA x 16 cells/tile).
    const dim3 grid(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>(ng_max));
    m5_fitq_imma16832_kernel<FTYPE, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
        ptrs, starts, cell_row, cell_w, xq, out, ng_max, K, M, d_counts);
    return;
  }
  const int nb = K >> 7;
  if constexpr (IsDown && AtomicOut) {
    if (nb >= 16) {
      // Split-K KS=4 on Down (K=4096, M=768) keeps all Ampere SMs saturated during R=1..8 decode/verify.
      const dim3 grid(static_cast<unsigned>((M + 7) >> 3), static_cast<unsigned>(ng_max), 4u);
      m5_fitq_decode_dp4a_kernel<FTYPE, true, true, 4><<<grid, 256, 0, s>>>(
          ptrs, starts, cell_row, cell_w, xq, out, ng_max, K, M, d_counts);
      return;
    }
  }
  const dim3 grid(static_cast<unsigned>((M + 7) >> 3), static_cast<unsigned>(ng_max));
  m5_fitq_decode_dp4a_kernel<FTYPE, IsDown, AtomicOut, 1><<<grid, 256, 0, s>>>(
      ptrs, starts, cell_row, cell_w, xq, out, ng_max, K, M, d_counts);
}

template <bool IsDown, bool AtomicOut>
inline void launch_m5_fitq_exact(int ftype, int ng_max, int K, int M, cudaStream_t s,
                                 const uint64_t* ptrs, const int* starts,
                                 const int* cell_row, const float* cell_w,
                                 const float* x_rot, float* out,
                                 const int* d_counts = nullptr) {
  if (ng_max <= 0 || K <= 0 || M <= 0) return;
  const dim3 grid(static_cast<unsigned>((M + 7) >> 3), static_cast<unsigned>(ng_max));
  switch (ftype) {
    case vx::quant::fitq::kFITQ_T2:
      m5_fitq_exact_f32_kernel<vx::quant::fitq::kFITQ_T2, IsDown, AtomicOut><<<grid, 256, 0, s>>>(
          ptrs, starts, cell_row, cell_w, x_rot, out, ng_max, K, M, d_counts);
      return;
    case vx::quant::fitq::kFITQ_T2P5:
      m5_fitq_exact_f32_kernel<vx::quant::fitq::kFITQ_T2P5, IsDown, AtomicOut><<<grid, 256, 0, s>>>(
          ptrs, starts, cell_row, cell_w, x_rot, out, ng_max, K, M, d_counts);
      return;
    case vx::quant::fitq::kFITQ_T3:
      m5_fitq_exact_f32_kernel<vx::quant::fitq::kFITQ_T3, IsDown, AtomicOut><<<grid, 256, 0, s>>>(
          ptrs, starts, cell_row, cell_w, x_rot, out, ng_max, K, M, d_counts);
      return;
    case vx::quant::fitq::kFITQ_T3P5:
      m5_fitq_exact_f32_kernel<vx::quant::fitq::kFITQ_T3P5, IsDown, AtomicOut><<<grid, 256, 0, s>>>(
          ptrs, starts, cell_row, cell_w, x_rot, out, ng_max, K, M, d_counts);
      return;
    case vx::quant::fitq::kFITQ_T4:
      m5_fitq_exact_f32_kernel<vx::quant::fitq::kFITQ_T4, IsDown, AtomicOut><<<grid, 256, 0, s>>>(
          ptrs, starts, cell_row, cell_w, x_rot, out, ng_max, K, M, d_counts);
      return;
    case vx::quant::fitq::kFITQ_T5:
      m5_fitq_exact_f32_kernel<vx::quant::fitq::kFITQ_T5, IsDown, AtomicOut><<<grid, 256, 0, s>>>(
          ptrs, starts, cell_row, cell_w, x_rot, out, ng_max, K, M, d_counts);
      return;
    default:
      fail("mistral5: unsupported FITQ routed expert type {}", ftype);
  }
}

template <bool IsDown, bool AtomicOut>
inline void launch_m5_fitq_fast(int ftype, int ng_max, int K, int M, cudaStream_t s,
                                const uint64_t* ptrs, const int* starts,
                                const int* cell_row, const float* cell_w,
                                const FitqAct128* xq, float* out,
                                const int* d_counts = nullptr, bool decode_fast = false) {
  switch (ftype) {
    case vx::quant::fitq::kFITQ_T2:
      dispatch_m5_fitq_fast<vx::quant::fitq::kFITQ_T2, IsDown, AtomicOut>(
          ng_max, K, M, s, ptrs, starts, cell_row, cell_w, xq, out, d_counts, decode_fast);
      return;
    case vx::quant::fitq::kFITQ_T2P5:
      dispatch_m5_fitq_fast<vx::quant::fitq::kFITQ_T2P5, IsDown, AtomicOut>(
          ng_max, K, M, s, ptrs, starts, cell_row, cell_w, xq, out, d_counts, decode_fast);
      return;
    case vx::quant::fitq::kFITQ_T3:
      dispatch_m5_fitq_fast<vx::quant::fitq::kFITQ_T3, IsDown, AtomicOut>(
          ng_max, K, M, s, ptrs, starts, cell_row, cell_w, xq, out, d_counts, decode_fast);
      return;
    case vx::quant::fitq::kFITQ_T3P5:
      dispatch_m5_fitq_fast<vx::quant::fitq::kFITQ_T3P5, IsDown, AtomicOut>(
          ng_max, K, M, s, ptrs, starts, cell_row, cell_w, xq, out, d_counts, decode_fast);
      return;
    case vx::quant::fitq::kFITQ_T4:
      dispatch_m5_fitq_fast<vx::quant::fitq::kFITQ_T4, IsDown, AtomicOut>(
          ng_max, K, M, s, ptrs, starts, cell_row, cell_w, xq, out, d_counts, decode_fast);
      return;
    case vx::quant::fitq::kFITQ_T5:
      dispatch_m5_fitq_fast<vx::quant::fitq::kFITQ_T5, IsDown, AtomicOut>(
          ng_max, K, M, s, ptrs, starts, cell_row, cell_w, xq, out, d_counts, decode_fast);
      return;
    default:
      fail("mistral5: unsupported FITQ routed expert type {}", ftype);
  }
}

}  // namespace vx::mistral5::fitq
