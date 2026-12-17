#pragma once
#include "kern/fitq_common.cuh"
#include "kern/fitq_cg16.cuh"

namespace vx::kern::fitq_k {

// ============================================================================================================
// 3. HC3 Grouped dp4a.u32.s32 Routed-Expert Kernels (STACK:0, nc==1 fast path, 128-bit int4 loads, ld.cs.nc)
//    Reuses hc3::Scratch::xq and hc3::Scratch::hq directly via FitqAct128 (144 B == 4 * sizeof(block_q8_1)).
// ============================================================================================================

[[maybe_unused]] static __global__ void __launch_bounds__(256)
fitq_hc3_quant_x_kernel(const exec::WindowHeader* hdr, const float* x, int H, int max_rows, FitqAct128* dst) {
  const int n_rows = min(hdr->n_rows, max_rows);
  const int nb = H >> 7;
  const int idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (idx >= n_rows * nb) return;
  const int r = idx / nb;
  const int b = idx - r * nb;
  const int lane = threadIdx.x & 31;
  const float4 xv = __ldg(reinterpret_cast<const float4*>(
      x + static_cast<int64_t>(r) * H + static_cast<int64_t>(b) * 128 + lane * 4));
  quant_act128_in_reg(xv.x, xv.y, xv.z, xv.w, lane, dst + idx);
}

// Grouped gate/up dp4a kernel: flattens 2*n_ff rows (0..n_ff-1 = gate, n_ff..2*n_ff-1 = up) across persistent CTAs.
// Specialized nc==1 fast path cuts register & shuffle work 4x for decode R=1..4; multi-nc reuses decoded q[4] across tokens.
template <int FTYPE, int GRP_NC_MAX = 4>
__global__ void __launch_bounds__(256, 3)
fitq_hc3_gulop_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                      const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_tok,
                      const FitqAct128* __restrict__ xq, int64_t up_off, int64_t gu_row,
                      int n_ff, int n_embd, float* __restrict__ gate_out, float* __restrict__ up_out) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int n_groups = *n_groups_ptr;
  if (n_groups <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int nb = n_embd >> 7;
  const int total_rows = 2 * n_ff;
  const int row_tiles = (total_rows + 7) >> 3;
  const int stride = static_cast<int>(gridDim.x);

  int unit_base = 0;
  for (int g = 0; g < n_groups; ++g) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    for (int ec = e0; ec < e1; ec += GRP_NC_MAX) {
      const int nc = min(GRP_NC_MAX, e1 - ec);
      const int first_rt = ((static_cast<int>(blockIdx.x) - unit_base) % stride + stride) % stride;

      if (nc == 1) {
        const FitqAct128* xq0 = xq + static_cast<int64_t>(ent_tok[ec]) * nb;
        for (int rt = first_rt; rt < row_tiles; rt += stride) {
          const int row = rt * 8 + warp;
          const bool valid = row < total_rows;
          const int rc = valid ? row : (total_rows - 1);
          const bool is_up = rc >= n_ff;
          const int j = is_up ? (rc - n_ff) : rc;
          const uint8_t* w_ptr = base + (is_up ? up_off : 0) + static_cast<int64_t>(j) * gu_row;

          float acc0 = 0.0f;
          for (int b0 = 0; b0 < nb; b0 += 4) {
            const int rem = min(4, nb - b0);
            const int lead = stage_fitq_bytes_warp<true>(w_ptr + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
            __syncwarp();

            float sc = 0.0f;
            int32_t isum = 0;
            const FitqAct128* ax = nullptr;
            if (bi < rem) {
              const int boff = lead + bi * BB;
              const int base_w = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc = fitq_smem_d(sm_w[warp], base_w, odd);
              uint32_t q[4];
              decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
              ax = xq0 + (b0 + bi);
              const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
              isum = dp4a_u8s8(q[0], xq4.x, isum);
              isum = dp4a_u8s8(q[1], xq4.y, isum);
              isum = dp4a_u8s8(q[2], xq4.z, isum);
              isum = dp4a_u8s8(q[3], xq4.w, isum);
            }
            __syncwarp();
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
            float v = 0.0f;
            if (bi < rem && sub == 0) {
              v = __fmaf_rn(-Tr::kCentre, __ldg(&ax->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ax->scale));
            }
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            acc0 += v;
          }
          if (valid && lane == 0) {
            (is_up ? up_out : gate_out)[static_cast<int64_t>(ec) * n_ff + j] = acc0;
          }
        }
      } else {
        int toks[GRP_NC_MAX];
#pragma unroll
        for (int c = 0; c < GRP_NC_MAX; ++c) toks[c] = (c < nc) ? ent_tok[ec + c] : ent_tok[ec];

        for (int rt = first_rt; rt < row_tiles; rt += stride) {
          const int row = rt * 8 + warp;
          const bool valid = row < total_rows;
          const int rc = valid ? row : (total_rows - 1);
          const bool is_up = rc >= n_ff;
          const int j = is_up ? (rc - n_ff) : rc;
          const uint8_t* w_ptr = base + (is_up ? up_off : 0) + static_cast<int64_t>(j) * gu_row;

          float acc[GRP_NC_MAX];
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) acc[c] = 0.0f;

          for (int b0 = 0; b0 < nb; b0 += 4) {
            const int rem = min(4, nb - b0);
            const int lead = stage_fitq_bytes_warp<true>(w_ptr + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
            __syncwarp();

            float sc = 0.0f;
            int32_t idot[GRP_NC_MAX];
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) idot[c] = 0;

            if (bi < rem) {
              const int boff = lead + bi * BB;
              const int base_w = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc = fitq_smem_d(sm_w[warp], base_w, odd);
              uint32_t q[4];
              decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
#pragma unroll
              for (int c = 0; c < GRP_NC_MAX; ++c) {
                if (c < nc) {
                  const FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + bi);
                  const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
                  int32_t isum = 0;
                  isum = dp4a_u8s8(q[0], xq4.x, isum);
                  isum = dp4a_u8s8(q[1], xq4.y, isum);
                  isum = dp4a_u8s8(q[2], xq4.z, isum);
                  isum = dp4a_u8s8(q[3], xq4.w, isum);
                  idot[c] = isum;
                }
              }
            }
            __syncwarp();
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) {
                int32_t isum = idot[c];
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
                float v = 0.0f;
                if (bi < rem && sub == 0) {
                  const FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + bi);
                  v = __fmaf_rn(-Tr::kCentre, __ldg(&ax->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ax->scale));
                }
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                acc[c] += v;
              }
            }
          }

          if (valid && lane == 0) {
            float* dst = is_up ? up_out : gate_out;
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) dst[static_cast<int64_t>(ec + c) * n_ff + j] = acc[c];
            }
          }
        }
      }
      unit_base += row_tiles;
    }
  }
}

// Opt 3: Fused SwiGLU + In-Register BS=128 FWHT + INT8 Quant directly into FitqAct128 (reusing sc.hq).
[[maybe_unused]] static __global__ void __launch_bounds__(256)
fitq_hc3_swiglu_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                               const int* __restrict__ grp_start, const int* __restrict__ n_groups_ptr,
                               int n_ff, FitqAct128* __restrict__ hq) {
  const int ng = *n_groups_ptr;
  if (ng <= 0) return;
  const int total_entries = grp_start[ng];
  const int e = static_cast<int>(blockIdx.x);
  if (e >= total_entries) return;
  const int nb = n_ff >> 7;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const float* gr = gate + static_cast<int64_t>(e) * n_ff;
  const float* ur = up + static_cast<int64_t>(e) * n_ff;
  FitqAct128* dst = hq + static_cast<int64_t>(e) * nb;
  for (int b = warp; b < nb; b += 8) {
    const int off = b * 128 + lane * 4;
    const float4 gv = __ldg(reinterpret_cast<const float4*>(gr + off));
    const float4 uv = __ldg(reinterpret_cast<const float4*>(ur + off));
    quant_act128_in_reg(silu_f(gv.x) * uv.x, silu_f(gv.y) * uv.y, silu_f(gv.z) * uv.z, silu_f(gv.w) * uv.w, lane, dst + b);
  }
}

[[maybe_unused]] static __global__ void __launch_bounds__(256)
fitq_hc3_hbuf_entries_kernel(const float* __restrict__ hbuf, const int* __restrict__ grp_start,
                             const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                             int n_ff, FitqAct128* __restrict__ hq) {
  const int ng = *n_groups_ptr;
  if (ng <= 0) return;
  const int total_entries = grp_start[ng];
  const int e = static_cast<int>(blockIdx.x);
  if (e >= total_entries) return;
  const int nb = n_ff >> 7;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int cell = ent_dst[e];
  const float* hr = hbuf + static_cast<int64_t>(cell) * n_ff;
  FitqAct128* dst = hq + static_cast<int64_t>(e) * nb;
  for (int b = warp; b < nb; b += 8) {
    const int off = b * 128 + lane * 4;
    const float4 hv = __ldg(reinterpret_cast<const float4*>(hr + off));
    quant_act128_in_reg(hv.x, hv.y, hv.z, hv.w, lane, dst + b);
  }
}

// Grouped expert down dp4a kernel: STACK:0, nc==1 fast path, 128-bit int4 loads, streaming ld.cs.nc.
template <int FTYPE, int GRP_NC_MAX = 4>
__global__ void __launch_bounds__(256, 3)
fitq_hc3_exp_down_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                         const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                         const FitqAct128* __restrict__ hq, int64_t down_off, int64_t d_row,
                         int n_ff, int n_embd, float* __restrict__ dbuf) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int ng = *n_groups_ptr;
  if (ng <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < n_embd;
  const int oc = valid ? o : (n_embd - 1);
  const int nb = n_ff >> 7;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* wrow = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off + static_cast<int64_t>(oc) * d_row;

    for (int ec = e0; ec < e1; ec += GRP_NC_MAX) {
      const int nc = min(GRP_NC_MAX, e1 - ec);

      if (nc == 1) {
        const FitqAct128* hq0 = hq + static_cast<int64_t>(ec) * nb;
        float acc0 = 0.0f;
        for (int b0 = 0; b0 < nb; b0 += 4) {
          const int rem = min(4, nb - b0);
          const int lead = stage_fitq_bytes_warp<true>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
          __syncwarp();
          float sc = 0.0f;
          int32_t isum = 0;
          const FitqAct128* ah = nullptr;
          if (bi < rem) {
            const int boff = lead + bi * BB;
            const int base_w = boff >> 2;
            const bool odd = (boff & 2) != 0;
            sc = fitq_smem_d(sm_w[warp], base_w, odd);
            uint32_t q[4];
            decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
            ah = hq0 + (b0 + bi);
            const int4 hq4 = __ldg(reinterpret_cast<const int4*>(ah->qs) + sub);
            isum = dp4a_u8s8(q[0], hq4.x, isum);
            isum = dp4a_u8s8(q[1], hq4.y, isum);
            isum = dp4a_u8s8(q[2], hq4.z, isum);
            isum = dp4a_u8s8(q[3], hq4.w, isum);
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
        }
        if (valid && lane == 0) {
          dbuf[static_cast<int64_t>(ent_dst[ec]) * n_embd + o] = acc0;
        }
      } else {
        float acc[GRP_NC_MAX];
#pragma unroll
        for (int c = 0; c < GRP_NC_MAX; ++c) acc[c] = 0.0f;

        for (int b0 = 0; b0 < nb; b0 += 4) {
          const int rem = min(4, nb - b0);
          const int lead = stage_fitq_bytes_warp<true>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
          __syncwarp();
          float sc = 0.0f;
          int32_t idot[GRP_NC_MAX];
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) idot[c] = 0;
          if (bi < rem) {
            const int boff = lead + bi * BB;
            const int base_w = boff >> 2;
            const bool odd = (boff & 2) != 0;
            sc = fitq_smem_d(sm_w[warp], base_w, odd);
            uint32_t q[4];
            decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) {
                const FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + (b0 + bi);
                const int4 hq4 = __ldg(reinterpret_cast<const int4*>(ah->qs) + sub);
                int32_t isum = 0;
                isum = dp4a_u8s8(q[0], hq4.x, isum);
                isum = dp4a_u8s8(q[1], hq4.y, isum);
                isum = dp4a_u8s8(q[2], hq4.z, isum);
                isum = dp4a_u8s8(q[3], hq4.w, isum);
                idot[c] = isum;
              }
            }
          }
          __syncwarp();
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) {
            if (c < nc) {
              int32_t isum = idot[c];
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
              float v = 0.0f;
              if (bi < rem && sub == 0) {
                const FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + (b0 + bi);
                v = __fmaf_rn(-Tr::kCentre, __ldg(&ah->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ah->scale));
              }
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
              acc[c] += v;
            }
          }
        }

        if (valid && lane == 0) {
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) {
            if (c < nc) dbuf[static_cast<int64_t>(ent_dst[ec + c]) * n_embd + o] = acc[c];
          }
        }
      }
    }
  }
}

// ============================================================================================================
// 4. Ampere sm_80+ Native INT8 Tensor Core (mma.m16n8k32.s32.u8.s8.s32) FITQ-128 HC3 Routed-Expert Kernels
//    - 4 warps/CTA (128 threads) = 64 rows/CTA, GRP_NC_MAX = 8 (2x less weight bandwidth than dp4a's 4).
//    - 2-stage warp-private cp.async.ca.4B pipeline with odd W_STRIDE (0 bank conflicts) and ZERO __syncthreads().
//    - Conflict-free 128-bit sm_q[4][128] transpose into mma.m16n8k32 A-fragments; direct FitqAct128 -> B-fragments.
//    - Single per-128-block FP32 fold matching dp4a term-for-term; ZERO warp-shuffle epilogue reduction.
// ============================================================================================================

template <int BB>
__device__ __forceinline__ void stage_fitq_row_blk_async_16l(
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

template <int FTYPE>
__global__ void __launch_bounds__(128, 4)
fitq_hc3_gulop_imma16832_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                                const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_tok,
                                const FitqAct128* __restrict__ xq, int64_t up_off, int64_t gu_row,
                                int n_ff, int n_embd, float* __restrict__ gate_out, float* __restrict__ up_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int W_STRIDE = ((BB + 7) / 4) | 1;  // odd stride eliminates SMEM bank conflicts across 16 rows
  constexpr int GRP_NC_MAX = 16;

  __shared__ uint32_t sm_w[2][4][16][W_STRIDE];
  __shared__ uint8_t sm_odd[2][4][16];
  __shared__ __align__(16) uint32_t sm_q[4][128];

  const int n_groups = *n_groups_ptr;
  const int nb = n_embd >> 7;
  if (n_groups <= 0 || nb <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;   // 0..7 (MMA row/col group)
  const int t_id = lane & 3;    // 0..3 (MMA thread in group)
  const int sub_r = lane >> 4;  // 0..1 (2 rows staged in parallel per warp)
  const int wi = lane & 15;     // 0..15 (16 lanes per row = 64B coalesced)
  const int dec_row = lane & 15;
  const int dec_hi = lane >> 4;

  const int total_rows = 2 * n_ff;
  const int row_tiles = (total_rows + 63) >> 6;  // 64 rows/CTA (4 warps x 16 rows)
  const int stride = static_cast<int>(gridDim.x);

  int unit_base = 0;
  for (int g = 0; g < n_groups; ++g) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    for (int ec = e0; ec < e1; ec += GRP_NC_MAX) {
      const int nc = min(GRP_NC_MAX, e1 - ec);
      const bool has_t1 = (nc > 8);
      const int first_rt = ((static_cast<int>(blockIdx.x) - unit_base) % stride + stride) % stride;
      const int tok_g0 = (g_id < nc) ? ent_tok[ec + g_id] : ent_tok[ec];
      const int tok_g1 = (has_t1 && (8 + g_id) < nc) ? ent_tok[ec + 8 + g_id] : ent_tok[ec];
      const FitqAct128* xq_col0 = xq + static_cast<int64_t>(tok_g0) * nb;
      const FitqAct128* xq_col1 = xq + static_cast<int64_t>(tok_g1) * nb;

      for (int rt = first_rt; rt < row_tiles; rt += stride) {
        const int row_base = rt * 64 + warp * 16;

        auto stage_blk = [&](int blk, int stg) {
#pragma unroll
          for (int pr = 0; pr < 8; ++pr) {
            const int r_loc = pr * 2 + sub_r;
            const int row = row_base + r_loc;
            const int rc = (row < total_rows) ? row : (total_rows - 1);
            const bool is_up = rc >= n_ff;
            const int j = is_up ? (rc - n_ff) : rc;
            const uint8_t* src = base + (is_up ? up_off : 0) + static_cast<int64_t>(j) * gu_row +
                                 static_cast<int64_t>(blk) * BB;
            stage_fitq_row_blk_async_16l<BB>(src, wi, sm_w[stg][warp][r_loc], &sm_odd[stg][warp][r_loc]);
          }
          vx::gpu::cp_async_commit();
        };

        stage_blk(0, 0);

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < nb; ++b) {
          const int cur = b & 1;
          if (b + 1 < nb) {
            stage_blk(b + 1, cur ^ 1);
            vx::gpu::cp_async_wait<1>();
          } else {
            vx::gpu::cp_async_wait<0>();
          }
          __syncwarp();

          const FitqAct128* ax_g0 = xq_col0 + b;
          const FitqAct128* ax_g1 = xq_col1 + b;
          const uint32_t* w_dec = sm_w[cur][warp][dec_row];
          const bool odd_dec = sm_odd[cur][warp][dec_row] != 0;

          int32_t id0[4] = {0, 0, 0, 0};
          int32_t id1[4] = {0, 0, 0, 0};
#pragma unroll
          for (int s32 = 0; s32 < 4; ++s32) {
            uint32_t q[4];
            decode_4steps_smem<FTYPE>(w_dec, 0, odd_dec, 2 * s32 + dec_hi, q);
            reinterpret_cast<uint4*>(sm_q[warp])[lane] = make_uint4(q[0], q[1], q[2], q[3]);
            __syncwarp();

            const uint32_t a0 = sm_q[warp][lane];
            const uint32_t a1 = sm_q[warp][32 + lane];
            const uint32_t a2 = sm_q[warp][64 + lane];
            const uint32_t a3 = sm_q[warp][96 + lane];
            const int32_t b0 = __ldg(&ax_g0->qs[8 * s32 + t_id]);
            const int32_t b1 = __ldg(&ax_g0->qs[8 * s32 + 4 + t_id]);
            vx::gpu::mma_m16n8k32_s32_u8_s8(id0[0], id0[1], id0[2], id0[3], a0, a1, a2, a3, b0, b1);
            if (has_t1) {
              const int32_t b0_1 = __ldg(&ax_g1->qs[8 * s32 + t_id]);
              const int32_t b1_1 = __ldg(&ax_g1->qs[8 * s32 + 4 + t_id]);
              vx::gpu::mma_m16n8k32_s32_u8_s8(id1[0], id1[1], id1[2], id1[3], a0, a1, a2, a3, b0_1, b1_1);
            }
            __syncwarp();
          }

          const float sc_lo = fitq_smem_d(sm_w[cur][warp][g_id], 0, sm_odd[cur][warp][g_id] != 0);
          const float sc_hi = fitq_smem_d(sm_w[cur][warp][g_id + 8], 0, sm_odd[cur][warp][g_id + 8] != 0);
          {
            const float my_as = (t_id == 0) ? __ldg(&ax_g0->scale) : 0.0f;
            const float my_am = (t_id == 0) ? __ldg(&ax_g0->sum_a) : 0.0f;
            const float as0 = __shfl_sync(0xFFFFFFFFu, my_as, 8 * t_id);
            const float am0 = __shfl_sync(0xFFFFFFFFu, my_am, 8 * t_id);
            const float as1 = __shfl_sync(0xFFFFFFFFu, my_as, 8 * t_id + 4);
            const float am1 = __shfl_sync(0xFFFFFFFFu, my_am, 8 * t_id + 4);
            acc0[0] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id0[0])) * (sc_lo * as0);
            acc0[1] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id0[1])) * (sc_lo * as1);
            acc0[2] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id0[2])) * (sc_hi * as0);
            acc0[3] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id0[3])) * (sc_hi * as1);
          }
          if (has_t1) {
            const float my_as = (t_id == 0) ? __ldg(&ax_g1->scale) : 0.0f;
            const float my_am = (t_id == 0) ? __ldg(&ax_g1->sum_a) : 0.0f;
            const float as0 = __shfl_sync(0xFFFFFFFFu, my_as, 8 * t_id);
            const float am0 = __shfl_sync(0xFFFFFFFFu, my_am, 8 * t_id);
            const float as1 = __shfl_sync(0xFFFFFFFFu, my_as, 8 * t_id + 4);
            const float am1 = __shfl_sync(0xFFFFFFFFu, my_am, 8 * t_id + 4);
            acc1[0] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id1[0])) * (sc_lo * as0);
            acc1[1] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id1[1])) * (sc_lo * as1);
            acc1[2] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id1[2])) * (sc_hi * as0);
            acc1[3] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id1[3])) * (sc_hi * as1);
          }
          __syncwarp();
        }

        const int c0 = 2 * t_id;
        const int c1 = c0 + 1;
        const int r_lo = row_base + g_id;
        if (r_lo < total_rows) {
          const bool is_up = r_lo >= n_ff;
          const int j = is_up ? (r_lo - n_ff) : r_lo;
          float* dst = is_up ? up_out : gate_out;
          if (c0 < nc) dst[static_cast<int64_t>(ec + c0) * n_ff + j] = acc0[0];
          if (c1 < nc) dst[static_cast<int64_t>(ec + c1) * n_ff + j] = acc0[1];
          if (has_t1) {
            if (8 + c0 < nc) dst[static_cast<int64_t>(ec + 8 + c0) * n_ff + j] = acc1[0];
            if (8 + c1 < nc) dst[static_cast<int64_t>(ec + 8 + c1) * n_ff + j] = acc1[1];
          }
        }
        const int r_hi = row_base + g_id + 8;
        if (r_hi < total_rows) {
          const bool is_up = r_hi >= n_ff;
          const int j = is_up ? (r_hi - n_ff) : r_hi;
          float* dst = is_up ? up_out : gate_out;
          if (c0 < nc) dst[static_cast<int64_t>(ec + c0) * n_ff + j] = acc0[2];
          if (c1 < nc) dst[static_cast<int64_t>(ec + c1) * n_ff + j] = acc0[3];
          if (has_t1) {
            if (8 + c0 < nc) dst[static_cast<int64_t>(ec + 8 + c0) * n_ff + j] = acc1[2];
            if (8 + c1 < nc) dst[static_cast<int64_t>(ec + 8 + c1) * n_ff + j] = acc1[3];
          }
        }
      }
      unit_base += row_tiles;
    }
  }
#else
  (void)grp_ptr; (void)grp_start; (void)n_groups_ptr; (void)ent_tok;
  (void)xq; (void)up_off; (void)gu_row; (void)n_ff; (void)n_embd;
  (void)gate_out; (void)up_out;
#endif
}

template <int FTYPE>
__global__ void __launch_bounds__(128, 4)
fitq_hc3_exp_down_imma16832_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                                   const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                                   const FitqAct128* __restrict__ hq, int64_t down_off, int64_t d_row,
                                   int n_ff, int n_embd, float* __restrict__ dbuf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int W_STRIDE = ((BB + 7) / 4) | 1;
  constexpr int GRP_NC_MAX = 16;

  __shared__ uint32_t sm_w[2][4][16][W_STRIDE];
  __shared__ uint8_t sm_odd[2][4][16];
  __shared__ __align__(16) uint32_t sm_q[4][128];

  const int ng = *n_groups_ptr;
  const int nb = n_ff >> 7;
  if (ng <= 0 || nb <= 0 || static_cast<int>(blockIdx.y) >= ng) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int sub_r = lane >> 4;
  const int wi = lane & 15;
  const int dec_row = lane & 15;
  const int dec_hi = lane >> 4;

  const int row_base = static_cast<int>(blockIdx.x) * 64 + warp * 16;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* base_down = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off;

    for (int ec = e0; ec < e1; ec += GRP_NC_MAX) {
      const int nc = min(GRP_NC_MAX, e1 - ec);
      const bool has_t1 = (nc > 8);
      const int ent_g0 = (g_id < nc) ? (ec + g_id) : ec;
      const int ent_g1 = (has_t1 && (8 + g_id) < nc) ? (ec + 8 + g_id) : ec;
      const FitqAct128* hq_col0 = hq + static_cast<int64_t>(ent_g0) * nb;
      const FitqAct128* hq_col1 = hq + static_cast<int64_t>(ent_g1) * nb;

      auto stage_blk = [&](int blk, int stg) {
#pragma unroll
        for (int pr = 0; pr < 8; ++pr) {
          const int r_loc = pr * 2 + sub_r;
          const int row = row_base + r_loc;
          const int oc = (row < n_embd) ? row : (n_embd - 1);
          const uint8_t* src = base_down + static_cast<int64_t>(oc) * d_row + static_cast<int64_t>(blk) * BB;
          stage_fitq_row_blk_async_16l<BB>(src, wi, sm_w[stg][warp][r_loc], &sm_odd[stg][warp][r_loc]);
        }
        vx::gpu::cp_async_commit();
      };

      stage_blk(0, 0);

      float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int b = 0; b < nb; ++b) {
        const int cur = b & 1;
        if (b + 1 < nb) {
          stage_blk(b + 1, cur ^ 1);
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncwarp();

        const FitqAct128* ah_g0 = hq_col0 + b;
        const FitqAct128* ah_g1 = hq_col1 + b;
        const uint32_t* w_dec = sm_w[cur][warp][dec_row];
        const bool odd_dec = sm_odd[cur][warp][dec_row] != 0;

        int32_t id0[4] = {0, 0, 0, 0};
        int32_t id1[4] = {0, 0, 0, 0};
#pragma unroll
        for (int s32 = 0; s32 < 4; ++s32) {
          uint32_t q[4];
          decode_4steps_smem<FTYPE>(w_dec, 0, odd_dec, 2 * s32 + dec_hi, q);
          reinterpret_cast<uint4*>(sm_q[warp])[lane] = make_uint4(q[0], q[1], q[2], q[3]);
          __syncwarp();

          const uint32_t a0 = sm_q[warp][lane];
          const uint32_t a1 = sm_q[warp][32 + lane];
          const uint32_t a2 = sm_q[warp][64 + lane];
          const uint32_t a3 = sm_q[warp][96 + lane];
          const int32_t b0 = __ldg(&ah_g0->qs[8 * s32 + t_id]);
          const int32_t b1 = __ldg(&ah_g0->qs[8 * s32 + 4 + t_id]);
          vx::gpu::mma_m16n8k32_s32_u8_s8(id0[0], id0[1], id0[2], id0[3], a0, a1, a2, a3, b0, b1);
          if (has_t1) {
            const int32_t b0_1 = __ldg(&ah_g1->qs[8 * s32 + t_id]);
            const int32_t b1_1 = __ldg(&ah_g1->qs[8 * s32 + 4 + t_id]);
            vx::gpu::mma_m16n8k32_s32_u8_s8(id1[0], id1[1], id1[2], id1[3], a0, a1, a2, a3, b0_1, b1_1);
          }
          __syncwarp();
        }

        const float sc_lo = fitq_smem_d(sm_w[cur][warp][g_id], 0, sm_odd[cur][warp][g_id] != 0);
        const float sc_hi = fitq_smem_d(sm_w[cur][warp][g_id + 8], 0, sm_odd[cur][warp][g_id + 8] != 0);
        {
          const float my_as = (t_id == 0) ? __ldg(&ah_g0->scale) : 0.0f;
          const float my_am = (t_id == 0) ? __ldg(&ah_g0->sum_a) : 0.0f;
          const float as0 = __shfl_sync(0xFFFFFFFFu, my_as, 8 * t_id);
          const float am0 = __shfl_sync(0xFFFFFFFFu, my_am, 8 * t_id);
          const float as1 = __shfl_sync(0xFFFFFFFFu, my_as, 8 * t_id + 4);
          const float am1 = __shfl_sync(0xFFFFFFFFu, my_am, 8 * t_id + 4);
          acc0[0] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id0[0])) * (sc_lo * as0);
          acc0[1] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id0[1])) * (sc_lo * as1);
          acc0[2] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id0[2])) * (sc_hi * as0);
          acc0[3] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id0[3])) * (sc_hi * as1);
        }
        if (has_t1) {
          const float my_as = (t_id == 0) ? __ldg(&ah_g1->scale) : 0.0f;
          const float my_am = (t_id == 0) ? __ldg(&ah_g1->sum_a) : 0.0f;
          const float as0 = __shfl_sync(0xFFFFFFFFu, my_as, 8 * t_id);
          const float am0 = __shfl_sync(0xFFFFFFFFu, my_am, 8 * t_id);
          const float as1 = __shfl_sync(0xFFFFFFFFu, my_as, 8 * t_id + 4);
          const float am1 = __shfl_sync(0xFFFFFFFFu, my_am, 8 * t_id + 4);
          acc1[0] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id1[0])) * (sc_lo * as0);
          acc1[1] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id1[1])) * (sc_lo * as1);
          acc1[2] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id1[2])) * (sc_hi * as0);
          acc1[3] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id1[3])) * (sc_hi * as1);
        }
        __syncwarp();
      }

      const int c0 = 2 * t_id;
      const int c1 = c0 + 1;
      const int dst0 = (c0 < nc) ? ent_dst[ec + c0] : 0;
      const int dst1 = (c1 < nc) ? ent_dst[ec + c1] : 0;
      const int dst2 = (has_t1 && (8 + c0) < nc) ? ent_dst[ec + 8 + c0] : 0;
      const int dst3 = (has_t1 && (8 + c1) < nc) ? ent_dst[ec + 8 + c1] : 0;
      const int r_lo = row_base + g_id;
      if (r_lo < n_embd) {
        if (c0 < nc) dbuf[static_cast<int64_t>(dst0) * n_embd + r_lo] = acc0[0];
        if (c1 < nc) dbuf[static_cast<int64_t>(dst1) * n_embd + r_lo] = acc0[1];
        if (has_t1) {
          if (8 + c0 < nc) dbuf[static_cast<int64_t>(dst2) * n_embd + r_lo] = acc1[0];
          if (8 + c1 < nc) dbuf[static_cast<int64_t>(dst3) * n_embd + r_lo] = acc1[1];
        }
      }
      const int r_hi = row_base + g_id + 8;
      if (r_hi < n_embd) {
        if (c0 < nc) dbuf[static_cast<int64_t>(dst0) * n_embd + r_hi] = acc0[2];
        if (c1 < nc) dbuf[static_cast<int64_t>(dst1) * n_embd + r_hi] = acc0[3];
        if (has_t1) {
          if (8 + c0 < nc) dbuf[static_cast<int64_t>(dst2) * n_embd + r_hi] = acc1[2];
          if (8 + c1 < nc) dbuf[static_cast<int64_t>(dst3) * n_embd + r_hi] = acc1[3];
        }
      }
    }
  }
#else
  (void)grp_ptr; (void)grp_start; (void)n_groups_ptr; (void)ent_dst;
  (void)hq; (void)down_off; (void)d_row; (void)n_ff; (void)n_embd; (void)dbuf;
#endif
}

// ============================================================================================================
// 5. Ampere sm_80+ Native R=1..7 Fused 2-Stage cp.async.cg.16B FITQ-128 Routed-Expert Kernels
//    - Eliminates Volta synchronous stage_fitq_bytes_warp stalls (124 GB/s -> ~200+ GB/s on RTX 3060, 1.62x!).
//    - Fuses Gate + Up + SwiGLU into a single B=8 (528 B = 33x16B) 2-stage cp.async.cg.16B kernel (0 gate/up HBM
//      write/read, reuses sc.gate as flat hbuf_entries [cells, n_ff]).
//    - Fuses in-CTA hbuf -> FWHT128 -> INT8 quant directly into the 2-row-slab 2-stage cp.async.cg.16B down kernel
//      (eliminates fitq_hc3_swiglu_entries_kernel launch completely -> 2 kernels total instead of 3!).
//    - Controlled by VX_FITQ_AMPERE_R1 (default 1 on sm_80+, 0 to fall back to Volta dp4a for A/B).
// ============================================================================================================

// stage_fitq_bytes_cg16 & stage_fitq_cg16_fast live in kern/fitq_cg16.cuh

template <int FTYPE, bool SINGLE_TOK = true, int GRP_NC_MAX = 4>
__global__ void __launch_bounds__(128, (SINGLE_TOK || GRP_NC_MAX <= 2) ? 6 : 4)
fitq_hc3_gu_swiglu_ampere_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
    const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_tok,
    const FitqAct128* __restrict__ xq, int64_t up_off, int64_t gu_row,
    int n_ff, int n_embd, float* __restrict__ hbuf_entries) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmW = (((8 * BB + 32) >> 4) << 2);

  __shared__ alignas(16) uint32_t sm_w[4][2][2][kSmW];

  const int ng = *n_groups_ptr;
  if (static_cast<int>(blockIdx.y) >= ng) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int j = static_cast<int>(blockIdx.x) * 4 + warp;
  if (j >= n_ff) return;

  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int nb = n_embd >> 7;
  const int nchunks = (nb + 7) >> 3;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    if (e1 <= e0) continue;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const uint8_t* wg = base + static_cast<int64_t>(j) * gu_row;
    const uint8_t* wu = base + up_off + static_cast<int64_t>(j) * gu_row;

    for (int ec = e0; ec < e1; ec += (SINGLE_TOK ? 1 : GRP_NC_MAX)) {
    const int nc = SINGLE_TOK ? 1 : min(GRP_NC_MAX, e1 - ec);
    if (SINGLE_TOK || nc == 1) {
      const FitqAct128* xq0 = xq + static_cast<int64_t>(ent_tok[ec]) * nb;
      float acc_g = 0.0f, acc_u = 0.0f;
      int lg_cur = stage_fitq_cg16_fast(wg, min(8, nb) * BB, lane, sm_w[warp][0][0]);
      int lu_cur = stage_fitq_cg16_fast(wu, min(8, nb) * BB, lane, sm_w[warp][0][1]);
      vx::gpu::cp_async_commit();

#pragma unroll 1
      for (int ch = 0; ch < nchunks; ++ch) {
        const int cur = ch & 1;
        const int nxt = cur ^ 1;
        const int b0 = ch * 8;
        const int rem = min(8, nb - b0);
        int lg_nxt = 0, lu_nxt = 0;
        if (ch + 1 < nchunks) {
          const int bn = b0 + 8;
          const int rem_n = min(8, nb - bn);
          lg_nxt = stage_fitq_cg16_fast(wg + static_cast<int64_t>(bn) * BB, rem_n * BB, lane, sm_w[warp][nxt][0]);
          lu_nxt = stage_fitq_cg16_fast(wu + static_cast<int64_t>(bn) * BB, rem_n * BB, lane, sm_w[warp][nxt][1]);
          vx::gpu::cp_async_commit();
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncwarp();

#pragma unroll
        for (int bs = 0; bs < 8; bs += 4) {
          const int b_idx = bs + bi;
          float sc_g = 0.0f, sc_u = 0.0f;
          int32_t ig = 0, iu = 0;
          const FitqAct128* ax = nullptr;
          if (b_idx < rem) {
            ax = xq0 + (b0 + b_idx);
            const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
            {
              const int boff = lg_cur + b_idx * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc_g = fitq_smem_d(sm_w[warp][cur][0], bw, odd);
              uint32_t q[4];
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur][0], bw, odd, lane, sub, q);
              ig = dp4a_u8s8(q[0], xq4.x, 0);
              ig = dp4a_u8s8(q[1], xq4.y, ig);
              ig = dp4a_u8s8(q[2], xq4.z, ig);
              ig = dp4a_u8s8(q[3], xq4.w, ig);
            }
            {
              const int boff = lu_cur + b_idx * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc_u = fitq_smem_d(sm_w[warp][cur][1], bw, odd);
              uint32_t q[4];
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur][1], bw, odd, lane, sub, q);
              iu = dp4a_u8s8(q[0], xq4.x, 0);
              iu = dp4a_u8s8(q[1], xq4.y, iu);
              iu = dp4a_u8s8(q[2], xq4.z, iu);
              iu = dp4a_u8s8(q[3], xq4.w, iu);
            }
          }
          ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 1);
          ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 2);
          ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 4);
          iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 1);
          iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 2);
          iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 4);
          if (b_idx < rem && sub == 0) {
            const float sa = __ldg(&ax->sum_a);
            const float sx = __ldg(&ax->scale);
            acc_g = __fmaf_rn(__fmaf_rn(-Tr::kCentre, sa, static_cast<float>(ig)), sc_g * sx, acc_g);
            acc_u = __fmaf_rn(__fmaf_rn(-Tr::kCentre, sa, static_cast<float>(iu)), sc_u * sx, acc_u);
          }
        }
        __syncwarp();
        lg_cur = lg_nxt;
        lu_cur = lu_nxt;
      }
      acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 8);
      acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 16);
      acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 8);
      acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 16);
      if (lane == 0) {
        hbuf_entries[static_cast<int64_t>(ec) * n_ff + j] = silu_f(acc_g) * acc_u;
      }
    } else if constexpr (!SINGLE_TOK) {
      int toks[GRP_NC_MAX];
#pragma unroll
      for (int c = 0; c < GRP_NC_MAX; ++c) toks[c] = (c < nc) ? ent_tok[ec + c] : ent_tok[ec];
      float acc_g[GRP_NC_MAX], acc_u[GRP_NC_MAX];
#pragma unroll
      for (int c = 0; c < GRP_NC_MAX; ++c) { acc_g[c] = 0.0f; acc_u[c] = 0.0f; }

      int lg_cur = stage_fitq_cg16_fast(wg, min(8, nb) * BB, lane, sm_w[warp][0][0]);
      int lu_cur = stage_fitq_cg16_fast(wu, min(8, nb) * BB, lane, sm_w[warp][0][1]);
      vx::gpu::cp_async_commit();

#pragma unroll 1
      for (int ch = 0; ch < nchunks; ++ch) {
        const int cur = ch & 1;
        const int nxt = cur ^ 1;
        const int b0 = ch * 8;
        const int rem = min(8, nb - b0);
        int lg_nxt = 0, lu_nxt = 0;
        if (ch + 1 < nchunks) {
          const int bn = b0 + 8;
          const int rem_n = min(8, nb - bn);
          lg_nxt = stage_fitq_cg16_fast(wg + static_cast<int64_t>(bn) * BB, rem_n * BB, lane, sm_w[warp][nxt][0]);
          lu_nxt = stage_fitq_cg16_fast(wu + static_cast<int64_t>(bn) * BB, rem_n * BB, lane, sm_w[warp][nxt][1]);
          vx::gpu::cp_async_commit();
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncwarp();

#pragma unroll 1
        for (int bs = 0; bs < 8; bs += 4) {
          const int b_idx = bs + bi;
          float sc_g = 0.0f, sc_u = 0.0f;
          int32_t ig[GRP_NC_MAX], iu[GRP_NC_MAX];
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) { ig[c] = 0; iu[c] = 0; }
          if (b_idx < rem) {
            uint32_t qg[4], qu[4];
            {
              const int boff = lg_cur + b_idx * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc_g = fitq_smem_d(sm_w[warp][cur][0], bw, odd);
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur][0], bw, odd, lane, sub, qg);
            }
            {
              const int boff = lu_cur + b_idx * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc_u = fitq_smem_d(sm_w[warp][cur][1], bw, odd);
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur][1], bw, odd, lane, sub, qu);
            }
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) {
                const FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + b_idx);
                const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
                int32_t sg = dp4a_u8s8(qg[0], xq4.x, 0);
                sg = dp4a_u8s8(qg[1], xq4.y, sg);
                sg = dp4a_u8s8(qg[2], xq4.z, sg);
                ig[c] = dp4a_u8s8(qg[3], xq4.w, sg);
                int32_t su = dp4a_u8s8(qu[0], xq4.x, 0);
                su = dp4a_u8s8(qu[1], xq4.y, su);
                su = dp4a_u8s8(qu[2], xq4.z, su);
                iu[c] = dp4a_u8s8(qu[3], xq4.w, su);
              }
            }
          }
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) {
            if (c < nc) {
              int32_t sg = ig[c], su = iu[c];
              sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 1);
              sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 2);
              sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 4);
              su += __shfl_xor_sync(0xFFFFFFFFu, su, 1);
              su += __shfl_xor_sync(0xFFFFFFFFu, su, 2);
              su += __shfl_xor_sync(0xFFFFFFFFu, su, 4);
              if (b_idx < rem && sub == 0) {
                const FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + b_idx);
                const float sa = __ldg(&ax->sum_a);
                const float sx = __ldg(&ax->scale);
                acc_g[c] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, sa, static_cast<float>(sg)), sc_g * sx, acc_g[c]);
                acc_u[c] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, sa, static_cast<float>(su)), sc_u * sx, acc_u[c]);
              }
            }
          }
        }
        __syncwarp();
        lg_cur = lg_nxt;
        lu_cur = lu_nxt;
      }
#pragma unroll
      for (int c = 0; c < GRP_NC_MAX; ++c) {
        if (c < nc) {
          acc_g[c] += __shfl_xor_sync(0xFFFFFFFFu, acc_g[c], 8);
          acc_g[c] += __shfl_xor_sync(0xFFFFFFFFu, acc_g[c], 16);
          acc_u[c] += __shfl_xor_sync(0xFFFFFFFFu, acc_u[c], 8);
          acc_u[c] += __shfl_xor_sync(0xFFFFFFFFu, acc_u[c], 16);
        }
      }
      if (lane == 0) {
#pragma unroll
        for (int c = 0; c < GRP_NC_MAX; ++c) {
          if (c < nc) hbuf_entries[static_cast<int64_t>(ec + c) * n_ff + j] = silu_f(acc_g[c]) * acc_u[c];
        }
      }
    }
    }
  }
#else
  (void)grp_ptr; (void)grp_start; (void)n_groups_ptr; (void)ent_tok;
  (void)xq; (void)up_off; (void)gu_row; (void)n_ff; (void)n_embd; (void)hbuf_entries;
#endif
}

// Fused in-CTA FWHT128+INT8 quant (from L2-hot hbuf_entries) + 2-row-slab 2-stage cp.async.cg.16B down GEMV.
// Supports ff <= 640 (nb <= 5, exact Qwen4-35B-A3B ff=512 & Qwen3.8-Flash-Next ff=640), nc >= 1.
// Kept at 64 regs / launch_bounds(128, 8) (full 8 CTAs/SM occupancy on GA100): on 512-expert MoE average nc ~= 1.2
// through R=8 (R>=16 switches to IMMA), so full latency-hiding occupancy beats multi-entry batching by 0.3-0.9 ms.
template <int FTYPE, int GROUPS_PER_W = 4>
__global__ void __launch_bounds__(128, 8)
fitq_hc3_exp_down_fused_ampere_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
    const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
    const float* __restrict__ hbuf_entries, int64_t down_off, int64_t d_row,
    int n_ff, int n_embd, float* __restrict__ dbuf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmW = (((2 * 5 * BB + 31) >> 4) << 2);

  __shared__ alignas(16) uint32_t sm_w[4][2][kSmW];
  __shared__ alignas(16) FitqAct128 sm_hq[5];

  const int ng = *n_groups_ptr;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int e0 = grp_start[g];
  const int e1 = grp_start[g + 1];
  const int nb = n_ff >> 7;
  if (e1 <= e0 || nb <= 0 || nb > 5) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  constexpr int kRowsPerW = GROUPS_PER_W * 2;
  const int o_base = static_cast<int>(blockIdx.x) * (4 * kRowsPerW) + warp * kRowsPerW;
  const uint8_t* wbase = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off;
  const int row_bytes = static_cast<int>(d_row);

  const int sr0 = max(0, min(2, n_embd - o_base));
  for (int ec = e0; ec < e1; ++ec) {
    // Issue first 2-row weight cp.async BEFORE FWHT128+INT8 quantization so ~350-cycle HBM fetch hides FWHT128 completely!
    int lead_cur = 0;
    if (sr0 > 0) {
      lead_cur = stage_fitq_bytes_cg16(
          wbase + static_cast<int64_t>(o_base) * d_row, sr0 * row_bytes, lane, sm_w[warp][0],
          true, (o_base + sr0) < n_embd);
      vx::gpu::cp_async_commit();
    }

    const float* hr = hbuf_entries + static_cast<int64_t>(ec) * n_ff;
    for (int b = warp; b < nb; b += 4) {
      const float4 hv = __ldg(reinterpret_cast<const float4*>(hr + b * 128 + lane * 4));
      quant_act128_in_reg(hv.x, hv.y, hv.z, hv.w, lane, &sm_hq[b]);
    }
    __syncthreads();

    if (sr0 > 0) {
      int4 hq4_0 = make_int4(0, 0, 0, 0);
      float h_sum0 = 0.0f, h_sc0 = 0.0f;
      if (bi < nb) {
        hq4_0 = reinterpret_cast<const int4*>(sm_hq[bi].qs)[sub];
        h_sum0 = sm_hq[bi].sum_a;
        h_sc0 = sm_hq[bi].scale;
      }
      const int ent_cell = ent_dst[ec];
#pragma unroll 1
      for (int gi = 0; gi < GROUPS_PER_W; ++gi) {
        const int og = o_base + gi * 2;
        const int sr_cur = max(0, min(2, n_embd - og));
        if (sr_cur <= 0) break;
        const int cur = gi & 1;
        const int nxt = cur ^ 1;
        int lead_nxt = 0;
        const int og_nxt = og + 2;
        const int sr_nxt = (gi + 1 < GROUPS_PER_W) ? max(0, min(2, n_embd - og_nxt)) : 0;
        if (sr_nxt > 0) {
          lead_nxt = stage_fitq_bytes_cg16(
              wbase + static_cast<int64_t>(og_nxt) * d_row, sr_nxt * row_bytes, lane, sm_w[warp][nxt],
              true, (og_nxt + sr_nxt) < n_embd);
          vx::gpu::cp_async_commit();
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncwarp();
        // Hold row r=0 sum in bi==0 (lane 0) and row r=1 sum in bi==1 (lane 8) with zero extra registers,
        // so trailing nb==5 block 4 decodes BOTH r=0 (bi==0) and r=1 (bi==1) in parallel (2x throughput!).
        float acc_mine = 0.0f;
#pragma unroll 1
        for (int r = 0; r < sr_cur; ++r) {
          float sc = 0.0f;
          int32_t isum = 0;
          if (bi < nb) {
            const int boff = lead_cur + r * row_bytes + bi * BB;
            const int bw = boff >> 2;
            const bool odd = (boff & 2) != 0;
            sc = fitq_smem_d(sm_w[warp][cur], bw, odd);
            uint32_t q[4];
            decode_4steps_smem<FTYPE>(sm_w[warp][cur], bw, odd, sub, q);
            isum = dp4a_u8s8(q[0], hq4_0.x, 0);
            isum = dp4a_u8s8(q[1], hq4_0.y, isum);
            isum = dp4a_u8s8(q[2], hq4_0.z, isum);
            isum = dp4a_u8s8(q[3], hq4_0.w, isum);
          }
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
          float v = 0.0f;
          if (bi < nb && sub == 0) {
            v = __fmaf_rn(-Tr::kCentre, h_sum0, static_cast<float>(isum)) * (sc * h_sc0);
          }
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
          if (bi == r && sub == 0) acc_mine = v;
        }
        if (nb == 5) {
          float sc = 0.0f;
          int32_t isum = 0;
          if (bi < sr_cur) {
            const int boff = lead_cur + bi * row_bytes + 4 * BB;
            const int bw = boff >> 2;
            const bool odd = (boff & 2) != 0;
            sc = fitq_smem_d(sm_w[warp][cur], bw, odd);
            uint32_t q[4];
            decode_4steps_smem<FTYPE>(sm_w[warp][cur], bw, odd, sub, q);
            const int4 hq4 = reinterpret_cast<const int4*>(sm_hq[4].qs)[sub];
            isum = dp4a_u8s8(q[0], hq4.x, 0);
            isum = dp4a_u8s8(q[1], hq4.y, isum);
            isum = dp4a_u8s8(q[2], hq4.z, isum);
            isum = dp4a_u8s8(q[3], hq4.w, isum);
          }
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
          if (bi < sr_cur && sub == 0) {
            acc_mine += __fmaf_rn(-Tr::kCentre, sm_hq[4].sum_a, static_cast<float>(isum)) * (sc * sm_hq[4].scale);
          }
        }
        if (bi < sr_cur && sub == 0) {
          dbuf[static_cast<int64_t>(ent_cell) * n_embd + (og + bi)] = acc_mine;
        }
        __syncwarp();
        lead_cur = lead_nxt;
      }
    }
    if (ec + 1 < e1) __syncthreads();
  }
#else
  (void)grp_ptr; (void)grp_start; (void)n_groups_ptr; (void)ent_dst;
  (void)hbuf_entries; (void)down_off; (void)d_row; (void)n_ff; (void)n_embd; (void)dbuf;
#endif
}

// Pre-quantize flat hbuf_entries [total_entries, n_ff] -> FitqAct128 [total_entries, nb] ONCE per entry.
// Eliminates 160x redundant per-CTA FWHT128+INT8 quant, CALL.REL.NOINC outlining, and STACK:16 spills in down!
// 128 threads (4 warps) = 100% warp utilization on n_ff=512 (nb=4) and 2x occupancy vs 256T.
[[maybe_unused]] static __global__ void __launch_bounds__(128)
fitq_hc3_flat_hbuf_to_hq_kernel(const float* __restrict__ hbuf_entries, const int* __restrict__ grp_start,
                                const int* __restrict__ n_groups_ptr, int n_ff, FitqAct128* __restrict__ hq) {
  const int ng = *n_groups_ptr;
  if (ng <= 0) return;
  const int total_entries = grp_start[ng];
  const int e = static_cast<int>(blockIdx.x);
  if (e >= total_entries) return;
  const int nb = n_ff >> 7;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const float* hr = hbuf_entries + static_cast<int64_t>(e) * n_ff;
  FitqAct128* dst = hq + static_cast<int64_t>(e) * nb;
  for (int b = warp; b < nb; b += 4) {
    const int off = b * 128 + lane * 4;
    const float4 hv = __ldg(reinterpret_cast<const float4*>(hr + off));
    quant_act128_in_reg(hv.x, hv.y, hv.z, hv.w, lane, dst + b);
  }
}

// Pure 2-stage cp.async.cg.16B multi-token FITQ down kernel (ZERO FWHT128, ZERO __syncthreads, ZERO stack spill):
// - Reads pre-quantized L2-hot FitqAct128* hq directly into registers (or L1 on-the-fly for GRP_NC_MAX=8).
// - Decodes weights ONCE per SLAB_ROWS-row slab (SLAB_ROWS=4 for NB4 R>1 and NB5 = 100% block-4 warp efficiency)
//   and reuses across nc=1..8 tokens sharing an expert (eliminates HBM re-reads on hot experts).
// - Grid-strided over expert groups g to prevent GigaThread empty-CTA starvation of concurrent shared-expert streams.
template <int FTYPE, bool SINGLE_TOK = true, int GRP_NC_MAX = 4, int GROUPS_PER_W = 2, bool NB4 = false, int SLAB_ROWS = 2>
__global__ void __launch_bounds__(128, (SINGLE_TOK && NB4 && SLAB_ROWS == 2) ? 8 : ((SINGLE_TOK || (NB4 && GRP_NC_MAX <= 4) || GRP_NC_MAX <= 2) ? 6 : 4))
fitq_hc3_exp_down_ampere_v2_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
    const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
    const FitqAct128* __restrict__ hq, int64_t down_off, int64_t d_row,
    int n_ff, int n_embd, float* __restrict__ dbuf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(SLAB_ROWS == 2 || SLAB_ROWS == 4, "SLAB_ROWS must be 2 or 4");
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kMaxNb = NB4 ? 4 : 5;
  constexpr int kSmW = (((SLAB_ROWS * kMaxNb * BB + 32) >> 4) << 2);

  __shared__ alignas(16) uint32_t sm_w[4][2][kSmW];

  const int ng = *n_groups_ptr;
  const int nb = NB4 ? 4 : (n_ff >> 7);
  if (static_cast<int>(blockIdx.y) >= ng || nb <= 0 || nb > kMaxNb) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  constexpr int kRowsPerW = GROUPS_PER_W * SLAB_ROWS;
  const int o_base = static_cast<int>(blockIdx.x) * (4 * kRowsPerW) + warp * kRowsPerW;
  const int sr0 = max(0, min(SLAB_ROWS, n_embd - o_base));
  if (sr0 <= 0) return;

  const int row_bytes = static_cast<int>(d_row);

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    if (e1 <= e0) continue;
    const uint8_t* wbase = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off;

    auto stage_slab = [&](int og, int sr, int stg) -> int {
      const uint8_t* src = wbase + static_cast<int64_t>(og) * d_row;
      const int nb_bytes = sr * row_bytes;
      if ((og + sr) < n_embd) {
        return stage_fitq_cg16_fast(src, nb_bytes, lane, sm_w[warp][stg]);
      }
      return stage_fitq_bytes_cg16(src, nb_bytes, lane, sm_w[warp][stg], true, false);
    };

    for (int ec = e0; ec < e1; ec += (SINGLE_TOK ? 1 : GRP_NC_MAX)) {
    const int nc = SINGLE_TOK ? 1 : min(GRP_NC_MAX, e1 - ec);
    int lead_cur = stage_slab(o_base, sr0, 0);
    vx::gpu::cp_async_commit();

    if (SINGLE_TOK || nc == 1) {
      const FitqAct128* hq0 = hq + static_cast<int64_t>(ec) * nb;
      int4 hq4_0 = make_int4(0, 0, 0, 0);
      float h_sum0 = 0.0f, h_sc0 = 0.0f;
      if (bi < nb) {
        hq4_0 = __ldg(reinterpret_cast<const int4*>(hq0[bi].qs) + sub);
        h_sum0 = __ldg(&hq0[bi].sum_a);
        h_sc0 = __ldg(&hq0[bi].scale);
      }
      int4 hq4_4 = make_int4(0, 0, 0, 0);
      float h_sum4 = 0.0f, h_sc4 = 0.0f;
      if constexpr (!NB4) {
        if (nb == 5) {
          hq4_4 = __ldg(reinterpret_cast<const int4*>(hq0[4].qs) + sub);
          h_sum4 = __ldg(&hq0[4].sum_a);
          h_sc4 = __ldg(&hq0[4].scale);
        }
      }
      const int ent_cell = ent_dst[ec];
#pragma unroll 1
      for (int gi = 0; gi < GROUPS_PER_W; ++gi) {
        const int og = o_base + gi * SLAB_ROWS;
        const int sr_cur = max(0, min(SLAB_ROWS, n_embd - og));
        if (sr_cur <= 0) break;
        const int cur = gi & 1;
        const int nxt = cur ^ 1;
        int lead_nxt = 0;
        const int og_nxt = og + SLAB_ROWS;
        const int sr_nxt = (gi + 1 < GROUPS_PER_W) ? max(0, min(SLAB_ROWS, n_embd - og_nxt)) : 0;
        if (sr_nxt > 0) {
          lead_nxt = stage_slab(og_nxt, sr_nxt, nxt);
          vx::gpu::cp_async_commit();
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncwarp();

        float acc_mine = 0.0f;
#pragma unroll 1
        for (int r = 0; r < SLAB_ROWS; ++r) {
          if (r < sr_cur) {
            float sc = 0.0f;
            int32_t isum = 0;
            if (bi < nb) {
              const int boff = lead_cur + r * row_bytes + bi * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc = fitq_smem_d(sm_w[warp][cur], bw, odd);
              uint32_t q[4];
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur], bw, odd, lane, sub, q);
              isum = dp4a_u8s8(q[0], hq4_0.x, 0);
              isum = dp4a_u8s8(q[1], hq4_0.y, isum);
              isum = dp4a_u8s8(q[2], hq4_0.z, isum);
              isum = dp4a_u8s8(q[3], hq4_0.w, isum);
            }
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
            float v = 0.0f;
            if (bi < nb && sub == 0) {
              v = __fmaf_rn(-Tr::kCentre, h_sum0, static_cast<float>(isum)) * (sc * h_sc0);
            }
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            if (bi == r && sub == 0) acc_mine = v;
          }
        }
        if constexpr (!NB4) {
          if (nb == 5) {
            float sc = 0.0f;
            int32_t isum = 0;
            if (bi < sr_cur) {
              const int boff = lead_cur + bi * row_bytes + 4 * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc = fitq_smem_d(sm_w[warp][cur], bw, odd);
              uint32_t q[4];
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur], bw, odd, lane, sub, q);
              isum = dp4a_u8s8(q[0], hq4_4.x, 0);
              isum = dp4a_u8s8(q[1], hq4_4.y, isum);
              isum = dp4a_u8s8(q[2], hq4_4.z, isum);
              isum = dp4a_u8s8(q[3], hq4_4.w, isum);
            }
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
            if (bi < sr_cur && sub == 0) {
              acc_mine += __fmaf_rn(-Tr::kCentre, h_sum4, static_cast<float>(isum)) * (sc * h_sc4);
            }
          }
        }
        if (bi < sr_cur && sub == 0) {
          dbuf[static_cast<int64_t>(ent_cell) * n_embd + (og + bi)] = acc_mine;
        }
        __syncwarp();
        lead_cur = lead_nxt;
      }
    } else if constexpr (!SINGLE_TOK) {
      int dst_c[GRP_NC_MAX];
      constexpr bool kPreloadHq = (GRP_NC_MAX <= 4);
      int4 hq4_c[kPreloadHq ? GRP_NC_MAX : 1];
      float h_sum_c[GRP_NC_MAX], h_sc_c[GRP_NC_MAX];
#pragma unroll
      for (int c = 0; c < GRP_NC_MAX; ++c) {
        dst_c[c] = (c < nc) ? ent_dst[ec + c] : 0;
        if (c < nc && bi < nb) {
          const FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + bi;
          if constexpr (kPreloadHq) hq4_c[c] = __ldg(reinterpret_cast<const int4*>(ah->qs) + sub);
          h_sum_c[c] = __ldg(&ah->sum_a);
          h_sc_c[c] = __ldg(&ah->scale);
        } else {
          if constexpr (kPreloadHq) hq4_c[c] = make_int4(0, 0, 0, 0);
          h_sum_c[c] = 0.0f;
          h_sc_c[c] = 0.0f;
        }
      }
      if constexpr (!kPreloadHq) hq4_c[0] = make_int4(0, 0, 0, 0);
#pragma unroll 1
      for (int gi = 0; gi < GROUPS_PER_W; ++gi) {
        const int og = o_base + gi * SLAB_ROWS;
        const int sr_cur = max(0, min(SLAB_ROWS, n_embd - og));
        if (sr_cur <= 0) break;
        const int cur = gi & 1;
        const int nxt = cur ^ 1;
        int lead_nxt = 0;
        const int og_nxt = og + SLAB_ROWS;
        const int sr_nxt = (gi + 1 < GROUPS_PER_W) ? max(0, min(SLAB_ROWS, n_embd - og_nxt)) : 0;
        if (sr_nxt > 0) {
          lead_nxt = stage_slab(og_nxt, sr_nxt, nxt);
          vx::gpu::cp_async_commit();
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncwarp();

        float acc_mine[GRP_NC_MAX];
#pragma unroll
        for (int c = 0; c < GRP_NC_MAX; ++c) acc_mine[c] = 0.0f;

#pragma unroll 1
        for (int r = 0; r < SLAB_ROWS; ++r) {
          if (r < sr_cur) {
            float sc = 0.0f;
            int32_t idot[GRP_NC_MAX];
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) idot[c] = 0;
            if (bi < nb) {
              const int boff = lead_cur + r * row_bytes + bi * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc = fitq_smem_d(sm_w[warp][cur], bw, odd);
              uint32_t q[4];
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur], bw, odd, lane, sub, q);
#pragma unroll
              for (int c = 0; c < GRP_NC_MAX; ++c) {
                if (c < nc) {
                  int4 hv;
                  if constexpr (kPreloadHq) {
                    hv = hq4_c[c];
                  } else {
                    const FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + bi;
                    hv = __ldg(reinterpret_cast<const int4*>(ah->qs) + sub);
                  }
                  int32_t s0 = dp4a_u8s8(q[0], hv.x, 0);
                  s0 = dp4a_u8s8(q[1], hv.y, s0);
                  s0 = dp4a_u8s8(q[2], hv.z, s0);
                  idot[c] = dp4a_u8s8(q[3], hv.w, s0);
                }
              }
            }
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) {
                int32_t isum = idot[c];
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
                float v = 0.0f;
                if (bi < nb && sub == 0) {
                  v = __fmaf_rn(-Tr::kCentre, h_sum_c[c], static_cast<float>(isum)) * (sc * h_sc_c[c]);
                }
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                if (bi == r && sub == 0) acc_mine[c] = v;
              }
            }
          }
        }
        if constexpr (!NB4) {
          if (nb == 5) {
            float sc = 0.0f;
            int32_t idot[GRP_NC_MAX];
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) idot[c] = 0;
            if (bi < sr_cur) {
              const int boff = lead_cur + bi * row_bytes + 4 * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc = fitq_smem_d(sm_w[warp][cur], bw, odd);
              uint32_t q[4];
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur], bw, odd, lane, sub, q);
#pragma unroll
              for (int c = 0; c < GRP_NC_MAX; ++c) {
                if (c < nc) {
                  const FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + 4;
                  const int4 hq4 = __ldg(reinterpret_cast<const int4*>(ah->qs) + sub);
                  int32_t s0 = dp4a_u8s8(q[0], hq4.x, 0);
                  s0 = dp4a_u8s8(q[1], hq4.y, s0);
                  s0 = dp4a_u8s8(q[2], hq4.z, s0);
                  idot[c] = dp4a_u8s8(q[3], hq4.w, s0);
                }
              }
            }
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) {
                int32_t isum = idot[c];
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
                if (bi < sr_cur && sub == 0) {
                  const FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + 4;
                  acc_mine[c] +=
                      __fmaf_rn(-Tr::kCentre, __ldg(&ah->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ah->scale));
                }
              }
            }
          }
        }
        if (bi < sr_cur && sub == 0) {
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) {
            if (c < nc) dbuf[static_cast<int64_t>(dst_c[c]) * n_embd + (og + bi)] = acc_mine[c];
          }
        }
        __syncwarp();
        lead_cur = lead_nxt;
      }
    }
    }
  }
#else
  (void)grp_ptr; (void)grp_start; (void)n_groups_ptr; (void)ent_dst;
  (void)hq; (void)down_off; (void)d_row; (void)n_ff; (void)n_embd; (void)dbuf;
#endif
}

inline bool fitq_ampere_r1_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("VX_FITQ_AMPERE_R1");
    return !s || !*s || std::atoi(s) != 0;
  }();
  return on;
}

inline bool fitq_down_v2_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("VX_FITQ_DOWN_V2");
    return !s || !*s || std::atoi(s) != 0;
  }();
  return on;
}

inline int fitq_imma_mode() {
  static const int mode = [] {
    const char* s = std::getenv("VX_FITQ_IMMA");
    if (!s || !*s) return 1;  // auto: sm_80+ when rows >= 32 (for R<=16 on 256E/512E MoE, 2-kernel cp.async fused pair hits ~100% HBM roofline)
    const int v = std::atoi(s);
    return (v <= 0) ? 0 : (v >= 2 ? 2 : 1);
  }();
  return mode;
}

bool compiled_fitq_imma_sm80(int dev) {
  if (dev < 0 || dev >= 64) return false;
  static std::atomic<int> s_ok[64] = {};
  const int cached = s_ok[dev].load(std::memory_order_relaxed);
  if (cached != 0) return cached > 0;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, fitq_hc3_gulop_imma16832_kernel<T_FITQ_T4>) != cudaSuccess) {
    (void)cudaGetLastError();
    s_ok[dev].store(-1, std::memory_order_relaxed);
    return false;
  }
  const bool ok = fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
  s_ok[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
  return ok;
}

inline int fitq_imma_bps(int dev) {
  if (dev < 0 || dev >= 64) return 4;
  static std::atomic<int> s_bps[64] = {};
  const int cached = s_bps[dev].load(std::memory_order_relaxed);
  if (cached > 0) return cached;
  int bps = 4;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, fitq_hc3_gulop_imma16832_kernel<T_FITQ_T4>, 128, 0) !=
          cudaSuccess ||
      bps <= 0) {
    (void)cudaGetLastError();
    bps = 4;
  }
  bps = std::clamp(bps, 1, 6);
  s_bps[dev].store(bps, std::memory_order_relaxed);
  return bps;
}

inline bool use_fitq_imma(int dev, int cc, int rows) {
  const int m = fitq_imma_mode();
  if (m == 0 || cc < 80 || !compiled_fitq_imma_sm80(dev)) return false;
  static const int min_r = [] {
    const char* s = std::getenv("VX_FITQ_IMMA_MIN_R");
    return (s && *s) ? std::max(1, std::atoi(s)) : 32;
  }();
  // Physical A100 sm_80 sweep: on 512E/256E MoE at R<=16, active experts average nc=1..2 tokens, so the 8-CTA/SM
  // cp.async dp4a fused pair beats 8-col IMMA by ~1.8x! IMMA activates at R>=32 (tunable via VX_FITQ_IMMA_MIN_R).
  return (m == 2) || (rows >= min_r);
}

inline bool use_fitq_ampere_fused_pair(int dev, int cc, int rows, int n_ff) {
  return cc >= 80 && fitq_ampere_r1_enabled() && !use_fitq_imma(dev, cc, rows) &&
         compiled_fitq_imma_sm80(dev) && rows > 0 && rows <= 31 && n_ff > 0 && (n_ff % 128) == 0 && n_ff <= 640;
}

inline int fitq_amp_nc_for_rows(int rows, int sms = 0) {
  static const int ov = [] {
    const char* s = std::getenv("VX_FITQ_AMP_NC");
    return (s && *s) ? std::atoi(s) : 0;
  }();
  if (ov == 2 || ov == 4 || ov == 8) return ov;
  // Empirical Ampere sm_80/sm_86 sweeps (Qwen4-35B-A3B 256E):
  //   - R <= 8: NC=2 keeps 6 CTAs/SM occupancy across all SM counts (+10.2% RTX 3060 C8, +48% RTX 3090 T=0.7).
  //   - R = 9..31:
  //       * <= 48 SMs (RTX 3060/3070): NC=8 halves HBM weight re-reads on bandwidth-starved hot experts (+21.9%).
  //       * >  48 SMs (RTX 3080/3090/A100): NC=4 keeps kPreloadHq=true in registers and preserves SM occupancy
  //         across 68-128 SMs (+8.6% EN Code, +33.4% EN Prose, +3.7% C2 -> 912.9 tok/s on RTX 3090).
  if (rows <= 8) return 2;
  return (sms > 48) ? 4 : 8;
}

// Fused 4-rows/warp continuous cp.async.cg.16B Gate+Up+SwiGLU + last-CTA in-kernel FWHT128+INT8 quant directly into
// FitqAct128* hq_out (16 rows/CTA -> 8 CTAs per 128-row block; eliminates fitq_hc3_flat_hbuf_to_hq_kernel across R=1..16
// AND eliminates 75% of cp.async pipeline drain stalls + 4x fewer CTAs with 4x L1 reuse of xq!).
inline constexpr int kFitqGuSlots = 8;
inline constexpr int kFitqGuMaxEntries = 256;  // covers up to R=16 x n_used=16
static __device__ unsigned g_fitq_gu_cnt[kFitqGuSlots][kFitqGuMaxEntries * 5];

inline int fitq_gu_slot(cudaStream_t s) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
  struct Entry { int dev; cudaStream_t st; };
  static std::mutex mu;
  static Entry tbl[64][kFitqGuSlots] = {};
  static int nxt[64] = {};
  std::lock_guard<std::mutex> lk(mu);
  for (int i = 0; i < kFitqGuSlots; ++i) {
    if (tbl[dev][i].st == s && tbl[dev][i].dev == dev + 1) return i;
  }
  const int slot = nxt[dev]++ % kFitqGuSlots;
  tbl[dev][slot] = {dev + 1, s};
  return slot;
}

inline bool fitq_gu_quant_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("VX_FITQ_GU_QUANT");
    return (s && *s) ? (std::atoi(s) != 0) : false;
  }();
  return on;
}

template <int FTYPE, bool SINGLE_TOK = true, int GRP_NC_MAX = 4>
__global__ void __launch_bounds__(128, SINGLE_TOK ? 6 : 4)
fitq_hc3_gu_swiglu_quant_ampere_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
    const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_tok,
    const FitqAct128* __restrict__ xq, int64_t up_off, int64_t gu_row,
    int n_ff, int n_embd, float* __restrict__ hbuf_entries,
    FitqAct128* __restrict__ hq_out, int slot) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmW = (((8 * BB + 32) >> 4) << 2);
  constexpr int kRowsPerW = 4;

  __shared__ alignas(16) uint32_t sm_w[4][2][2][kSmW];
  __shared__ int s_last;

  const int ng = *n_groups_ptr;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int e0 = grp_start[g];
  const int e1 = grp_start[g + 1];
  if (e1 <= e0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j_base = static_cast<int>(blockIdx.x) * 16 + warp * kRowsPerW;
  if (j_base >= n_ff) return;

  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int nb = n_embd >> 7;
  const int nb_ff = n_ff >> 7;
  const int b128 = static_cast<int>(blockIdx.x) >> 3;
  const int nchunks = (nb + 7) >> 3;
  const int total_steps = kRowsPerW * nchunks;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);

  for (int ec = e0; ec < e1; ec += (SINGLE_TOK ? 1 : GRP_NC_MAX)) {
    const int nc = SINGLE_TOK ? 1 : min(GRP_NC_MAX, e1 - ec);
    if (SINGLE_TOK || nc == 1) {
      const FitqAct128* xq0 = xq + static_cast<int64_t>(ent_tok[ec]) * nb;
      float acc_g = 0.0f, acc_u = 0.0f;
      int lg_cur = stage_fitq_cg16_fast(base + static_cast<int64_t>(j_base) * gu_row, min(8, nb) * BB, lane, sm_w[warp][0][0]);
      int lu_cur = stage_fitq_cg16_fast(base + up_off + static_cast<int64_t>(j_base) * gu_row, min(8, nb) * BB, lane, sm_w[warp][0][1]);
      vx::gpu::cp_async_commit();

      int rw = 0, ch = 0;
#pragma unroll 1
      for (int step = 0; step < total_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int b0 = ch * 8;
        const int rem = min(8, nb - b0);
        int lg_nxt = 0, lu_nxt = 0;
        if (step + 1 < total_steps) {
          const int ch_n = (ch + 1 < nchunks) ? (ch + 1) : 0;
          const int rw_n = (ch + 1 < nchunks) ? rw : (rw + 1);
          const int bn = ch_n * 8;
          const int rem_n = min(8, nb - bn);
          const int jn = j_base + rw_n;
          lg_nxt = stage_fitq_cg16_fast(base + static_cast<int64_t>(jn) * gu_row + static_cast<int64_t>(bn) * BB,
                                        rem_n * BB, lane, sm_w[warp][nxt][0]);
          lu_nxt = stage_fitq_cg16_fast(base + up_off + static_cast<int64_t>(jn) * gu_row + static_cast<int64_t>(bn) * BB,
                                        rem_n * BB, lane, sm_w[warp][nxt][1]);
          vx::gpu::cp_async_commit();
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncwarp();

#pragma unroll
        for (int bs = 0; bs < 8; bs += 4) {
          const int b_idx = bs + bi;
          float sc_g = 0.0f, sc_u = 0.0f;
          int32_t ig = 0, iu = 0;
          const FitqAct128* ax = nullptr;
          if (b_idx < rem) {
            ax = xq0 + (b0 + b_idx);
            const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
            {
              const int boff = lg_cur + b_idx * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc_g = fitq_smem_d(sm_w[warp][cur][0], bw, odd);
              uint32_t q[4];
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur][0], bw, odd, lane, sub, q);
              ig = dp4a_u8s8(q[0], xq4.x, 0);
              ig = dp4a_u8s8(q[1], xq4.y, ig);
              ig = dp4a_u8s8(q[2], xq4.z, ig);
              ig = dp4a_u8s8(q[3], xq4.w, ig);
            }
            {
              const int boff = lu_cur + b_idx * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc_u = fitq_smem_d(sm_w[warp][cur][1], bw, odd);
              uint32_t q[4];
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur][1], bw, odd, lane, sub, q);
              iu = dp4a_u8s8(q[0], xq4.x, 0);
              iu = dp4a_u8s8(q[1], xq4.y, iu);
              iu = dp4a_u8s8(q[2], xq4.z, iu);
              iu = dp4a_u8s8(q[3], xq4.w, iu);
            }
          }
          ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 1);
          ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 2);
          ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 4);
          iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 1);
          iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 2);
          iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 4);
          float vg = 0.0f, vu = 0.0f;
          if (b_idx < rem && sub == 0) {
            const float sa = __ldg(&ax->sum_a);
            const float sx = __ldg(&ax->scale);
            vg = __fmaf_rn(-Tr::kCentre, sa, static_cast<float>(ig)) * (sc_g * sx);
            vu = __fmaf_rn(-Tr::kCentre, sa, static_cast<float>(iu)) * (sc_u * sx);
          }
          vg += __shfl_xor_sync(0xFFFFFFFFu, vg, 8);
          vg += __shfl_xor_sync(0xFFFFFFFFu, vg, 16);
          vu += __shfl_xor_sync(0xFFFFFFFFu, vu, 8);
          vu += __shfl_xor_sync(0xFFFFFFFFu, vu, 16);
          acc_g += vg;
          acc_u += vu;
        }
        __syncwarp();
        if (ch + 1 == nchunks) {
          if (lane == 0) {
            hbuf_entries[static_cast<int64_t>(ec) * n_ff + (j_base + rw)] = silu_f(acc_g) * acc_u;
          }
          acc_g = 0.0f;
          acc_u = 0.0f;
          ch = 0;
          ++rw;
        } else {
          ++ch;
        }
        lg_cur = lg_nxt;
        lu_cur = lu_nxt;
      }
    } else if constexpr (!SINGLE_TOK) {
      int toks[GRP_NC_MAX];
#pragma unroll
      for (int c = 0; c < GRP_NC_MAX; ++c) toks[c] = (c < nc) ? ent_tok[ec + c] : ent_tok[ec];
      float acc_g[GRP_NC_MAX], acc_u[GRP_NC_MAX];
#pragma unroll
      for (int c = 0; c < GRP_NC_MAX; ++c) { acc_g[c] = 0.0f; acc_u[c] = 0.0f; }

      int lg_cur = stage_fitq_cg16_fast(base + static_cast<int64_t>(j_base) * gu_row, min(8, nb) * BB, lane, sm_w[warp][0][0]);
      int lu_cur = stage_fitq_cg16_fast(base + up_off + static_cast<int64_t>(j_base) * gu_row, min(8, nb) * BB, lane, sm_w[warp][0][1]);
      vx::gpu::cp_async_commit();

      int rw = 0, ch = 0;
#pragma unroll 1
      for (int step = 0; step < total_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int b0 = ch * 8;
        const int rem = min(8, nb - b0);
        int lg_nxt = 0, lu_nxt = 0;
        if (step + 1 < total_steps) {
          const int ch_n = (ch + 1 < nchunks) ? (ch + 1) : 0;
          const int rw_n = (ch + 1 < nchunks) ? rw : (rw + 1);
          const int bn = ch_n * 8;
          const int rem_n = min(8, nb - bn);
          const int jn = j_base + rw_n;
          lg_nxt = stage_fitq_cg16_fast(base + static_cast<int64_t>(jn) * gu_row + static_cast<int64_t>(bn) * BB,
                                        rem_n * BB, lane, sm_w[warp][nxt][0]);
          lu_nxt = stage_fitq_cg16_fast(base + up_off + static_cast<int64_t>(jn) * gu_row + static_cast<int64_t>(bn) * BB,
                                        rem_n * BB, lane, sm_w[warp][nxt][1]);
          vx::gpu::cp_async_commit();
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncwarp();

#pragma unroll 1
        for (int bs = 0; bs < 8; bs += 4) {
          const int b_idx = bs + bi;
          float sc_g = 0.0f, sc_u = 0.0f;
          int32_t ig[GRP_NC_MAX], iu[GRP_NC_MAX];
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) { ig[c] = 0; iu[c] = 0; }
          if (b_idx < rem) {
            uint32_t qg[4], qu[4];
            {
              const int boff = lg_cur + b_idx * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc_g = fitq_smem_d(sm_w[warp][cur][0], bw, odd);
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur][0], bw, odd, lane, sub, qg);
            }
            {
              const int boff = lu_cur + b_idx * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc_u = fitq_smem_d(sm_w[warp][cur][1], bw, odd);
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur][1], bw, odd, lane, sub, qu);
            }
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) {
                const FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + b_idx);
                const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
                int32_t sg = dp4a_u8s8(qg[0], xq4.x, 0);
                sg = dp4a_u8s8(qg[1], xq4.y, sg);
                sg = dp4a_u8s8(qg[2], xq4.z, sg);
                ig[c] = dp4a_u8s8(qg[3], xq4.w, sg);
                int32_t su = dp4a_u8s8(qu[0], xq4.x, 0);
                su = dp4a_u8s8(qu[1], xq4.y, su);
                su = dp4a_u8s8(qu[2], xq4.z, su);
                iu[c] = dp4a_u8s8(qu[3], xq4.w, su);
              }
            }
          }
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) {
            if (c < nc) {
              int32_t sg = ig[c], su = iu[c];
              sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 1);
              sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 2);
              sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 4);
              su += __shfl_xor_sync(0xFFFFFFFFu, su, 1);
              su += __shfl_xor_sync(0xFFFFFFFFu, su, 2);
              su += __shfl_xor_sync(0xFFFFFFFFu, su, 4);
              float vg = 0.0f, vu = 0.0f;
              if (b_idx < rem && sub == 0) {
                const FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + b_idx);
                const float sa = __ldg(&ax->sum_a);
                const float sx = __ldg(&ax->scale);
                vg = __fmaf_rn(-Tr::kCentre, sa, static_cast<float>(sg)) * (sc_g * sx);
                vu = __fmaf_rn(-Tr::kCentre, sa, static_cast<float>(su)) * (sc_u * sx);
              }
              vg += __shfl_xor_sync(0xFFFFFFFFu, vg, 8);
              vg += __shfl_xor_sync(0xFFFFFFFFu, vg, 16);
              vu += __shfl_xor_sync(0xFFFFFFFFu, vu, 8);
              vu += __shfl_xor_sync(0xFFFFFFFFu, vu, 16);
              acc_g[c] += vg;
              acc_u[c] += vu;
            }
          }
        }
        __syncwarp();
        if (ch + 1 == nchunks) {
          if (lane == 0) {
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) hbuf_entries[static_cast<int64_t>(ec + c) * n_ff + (j_base + rw)] = silu_f(acc_g[c]) * acc_u[c];
            }
          }
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) { acc_g[c] = 0.0f; acc_u[c] = 0.0f; }
          ch = 0;
          ++rw;
        } else {
          ++ch;
        }
        lg_cur = lg_nxt;
        lu_cur = lu_nxt;
      }
    }

    if (hq_out) {
      if (lane == 0) __threadfence();
      __syncthreads();
      if (tid == 0) {
        const int key = ec * nb_ff + b128;
        s_last = (atomicAdd(&g_fitq_gu_cnt[slot][key], 1u) == 7u) ? 1 : 0;
      }
      __syncthreads();
      if (s_last) {
        if (tid == 0) g_fitq_gu_cnt[slot][ec * nb_ff + b128] = 0u;
        if (warp < nc) {
          const int e_cur = ec + warp;
          const float* hr = hbuf_entries + static_cast<int64_t>(e_cur) * n_ff + b128 * 128;
          const float4 hv = __ldcg(reinterpret_cast<const float4*>(hr + lane * 4));
          quant_act128_in_reg(hv.x, hv.y, hv.z, hv.w, lane, hq_out + static_cast<int64_t>(e_cur) * nb_ff + b128);
        }
      }
      if (ec + nc < e1) __syncthreads();
    }
  }
#else
  (void)grp_ptr; (void)grp_start; (void)n_groups_ptr; (void)ent_tok;
  (void)xq; (void)up_off; (void)gu_row; (void)n_ff; (void)n_embd; (void)hbuf_entries; (void)hq_out; (void)slot;
#endif
}

template <int FTYPE>
inline bool launch_fitq_ampere_gu_swiglu(int max_groups, int rows, cudaStream_t s,
                                         const unsigned long long* grp_ptr, const int* grp_start,
                                         const int* n_groups_ptr, const int* ent_tok,
                                         const FitqAct128* xq, int64_t up_off, int64_t gu_row,
                                         int n_ff, int n_embd, float* hbuf_entries,
                                         int max_entries = 0, FitqAct128* hq_scratch = nullptr,
                                         int sms = 0) {
#if defined(CX_ARCH_PACK_AMPERE)
  if (hq_scratch && max_entries > 0 && max_entries <= kFitqGuMaxEntries &&
      fitq_down_v2_enabled() && fitq_gu_quant_enabled() && (n_ff % 128) == 0 && n_ff <= 640) {
    const int slot = fitq_gu_slot(s);
    const dim3 g(static_cast<unsigned>(n_ff / 16), static_cast<unsigned>(max_groups));
    if (rows <= 1) {
      fitq_hc3_gu_swiglu_quant_ampere_kernel<FTYPE, true><<<g, 128, 0, s>>>(
          grp_ptr, grp_start, n_groups_ptr, ent_tok, xq, up_off, gu_row, n_ff, n_embd,
          hbuf_entries, hq_scratch, slot);
    } else {
      fitq_hc3_gu_swiglu_quant_ampere_kernel<FTYPE, false><<<g, 128, 0, s>>>(
          grp_ptr, grp_start, n_groups_ptr, ent_tok, xq, up_off, gu_row, n_ff, n_embd,
          hbuf_entries, hq_scratch, slot);
    }
    return true;
  }
#else
  (void)max_entries; (void)hq_scratch;
#endif
  const int gy_gu_cap = (sms > 48) ? 96 : 32;
  const int gy_gu = std::max(1, std::min(max_groups, gy_gu_cap));
  const dim3 g(static_cast<unsigned>((n_ff + 3) / 4), static_cast<unsigned>(gy_gu));
  if (rows <= 1) {
    fitq_hc3_gu_swiglu_ampere_kernel<FTYPE, true><<<g, 128, 0, s>>>(
        grp_ptr, grp_start, n_groups_ptr, ent_tok, xq, up_off, gu_row, n_ff, n_embd, hbuf_entries);
  } else {
    const int nc_cap = fitq_amp_nc_for_rows(rows, sms);
    if (nc_cap <= 2) {
      fitq_hc3_gu_swiglu_ampere_kernel<FTYPE, false, 2><<<g, 128, 0, s>>>(
          grp_ptr, grp_start, n_groups_ptr, ent_tok, xq, up_off, gu_row, n_ff, n_embd, hbuf_entries);
    } else if (nc_cap <= 4) {
      fitq_hc3_gu_swiglu_ampere_kernel<FTYPE, false, 4><<<g, 128, 0, s>>>(
          grp_ptr, grp_start, n_groups_ptr, ent_tok, xq, up_off, gu_row, n_ff, n_embd, hbuf_entries);
    } else {
      fitq_hc3_gu_swiglu_ampere_kernel<FTYPE, false, 8><<<g, 128, 0, s>>>(
          grp_ptr, grp_start, n_groups_ptr, ent_tok, xq, up_off, gu_row, n_ff, n_embd, hbuf_entries);
    }
  }
  return false;
}

template <int FTYPE>
inline void launch_fitq_ampere_down_fused(int max_groups, cudaStream_t s,
                                          const unsigned long long* grp_ptr, const int* grp_start,
                                          const int* n_groups_ptr, const int* ent_dst,
                                          const float* hbuf_entries, int64_t down_off, int64_t d_row,
                                          int n_ff, int n_embd, float* dbuf,
                                          int rows = 1, int max_entries = 0, FitqAct128* hq_scratch = nullptr,
                                          bool hq_ready = false, int sms = 0) {
#if defined(CX_ARCH_PACK_AMPERE)
  if (hq_scratch && max_entries > 0 && fitq_down_v2_enabled()) {
    if (!hq_ready) {
      fitq_hc3_flat_hbuf_to_hq_kernel<<<static_cast<unsigned>(max_entries), 128, 0, s>>>(
          hbuf_entries, grp_start, n_groups_ptr, n_ff, hq_scratch);
    }
    static const int r1_gpw = [] {
      const char* e = std::getenv("VX_FITQ_DOWN_GPW");
      return (e && *e) ? std::atoi(e) : 4;
    }();
    const bool is_nb4 = (n_ff == 512);
    const bool is_nb5 = (n_ff == 640);
    const int gy_dn_cap = (sms > 48) ? 128 : 64;
    const int gy_dn = std::max(1, std::min(max_groups, gy_dn_cap));
    if (rows <= 1) {
      if (is_nb4 && r1_gpw == 4) {
        // Proven Phase 2B winner for R=1 NB4: 2-row slab, GPW=2, 8 CTAs/SM (128x8=1024 CTAs -> 1.04x, 0 spills, bit-exact).
        const dim3 g(static_cast<unsigned>((n_embd + 15) / 16), static_cast<unsigned>(gy_dn));
        fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, true, 1, 2, true, 2><<<g, 128, 0, s>>>(
            grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
      } else if (is_nb5 && r1_gpw == 4) {
        // Flash-Next (NB5 d_ff=640) R=1: 4-row slab, GPW=2 -> 100% warp lane utilization on block 4 (vs 50% at SLAB_ROWS=2) + 2x cp.async burst!
        const dim3 g(static_cast<unsigned>((n_embd + 31) / 32), static_cast<unsigned>(gy_dn));
        fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, true, 1, 2, false, 4><<<g, 128, 0, s>>>(
            grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
      } else if (r1_gpw == 4) {
        const dim3 g(static_cast<unsigned>((n_embd + 31) / 32), static_cast<unsigned>(gy_dn));
        fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, true, 4, 4, false, 2><<<g, 128, 0, s>>>(
            grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
      } else {
        const dim3 g(static_cast<unsigned>((n_embd + 15) / 16), static_cast<unsigned>(gy_dn));
        fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, true, 4, 2, false, 2><<<g, 128, 0, s>>>(
            grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
      }
    } else {
      const int nc_cap = fitq_amp_nc_for_rows(rows, sms);
      const dim3 g(static_cast<unsigned>((n_embd + 31) / 32), static_cast<unsigned>(gy_dn));
      if (nc_cap <= 2) {
        if (is_nb4) {
          fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, false, 2, 2, true, 4><<<g, 128, 0, s>>>(
              grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
        } else if (is_nb5) {
          fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, false, 2, 2, false, 4><<<g, 128, 0, s>>>(
              grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
        } else {
          fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, false, 2, 4, false, 2><<<g, 128, 0, s>>>(
              grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
        }
      } else if (nc_cap <= 4) {
        if (is_nb4) {
          fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, false, 4, 2, true, 4><<<g, 128, 0, s>>>(
              grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
        } else if (is_nb5) {
          fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, false, 4, 2, false, 4><<<g, 128, 0, s>>>(
              grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
        } else {
          fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, false, 4, 4, false, 2><<<g, 128, 0, s>>>(
              grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
        }
      } else {
        // M5.2: GRP_NC_MAX=8 (L1-cached hq4 reload, 0 spills) halves HBM weight re-reads on hot experts (nc=5..16)
        // in DFlash2 B=16 verify & C8/C16 serving, while nc==1 groups still hit the 1-token fast path!
        if (is_nb4) {
          fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, false, 8, 2, true, 4><<<g, 128, 0, s>>>(
              grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
        } else if (is_nb5) {
          fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, false, 8, 2, false, 4><<<g, 128, 0, s>>>(
              grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
        } else {
          fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, false, 8, 4, false, 2><<<g, 128, 0, s>>>(
              grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
        }
      }
    }
    return;
  }
  (void)hq_ready; (void)sms;
  const dim3 g(static_cast<unsigned>((n_embd + 15) / 16), static_cast<unsigned>(max_groups));
  fitq_hc3_exp_down_fused_ampere_kernel<FTYPE, 2><<<g, 128, 0, s>>>(
      grp_ptr, grp_start, n_groups_ptr, ent_dst, hbuf_entries, down_off, d_row, n_ff, n_embd, dbuf);
#else
  (void)rows; (void)max_entries; (void)hq_scratch; (void)hq_ready; (void)sms;
  const dim3 g(static_cast<unsigned>((n_embd + 31) / 32), static_cast<unsigned>(max_groups));
  fitq_hc3_exp_down_fused_ampere_kernel<FTYPE, 4><<<g, 128, 0, s>>>(
      grp_ptr, grp_start, n_groups_ptr, ent_dst, hbuf_entries, down_off, d_row, n_ff, n_embd, dbuf);
#endif
}

template <int FTYPE>
inline void launch_fitq_hc3_gulop(unsigned nb_dp4a, int dev, int cc, int sms, int rows, cudaStream_t s,
                                  const unsigned long long* grp_ptr, const int* grp_start, const int* n_groups_ptr,
                                  const int* ent_tok, const FitqAct128* xq, int64_t up_off, int64_t gu_row,
                                  int n_ff, int n_embd, float* gate_out, float* up_out) {
  if (use_fitq_imma(dev, cc, rows)) {
    const unsigned nb_im = static_cast<unsigned>(fitq_imma_bps(dev) * (sms > 0 ? sms : 80));
    fitq_hc3_gulop_imma16832_kernel<FTYPE><<<nb_im, 128, 0, s>>>(
        grp_ptr, grp_start, n_groups_ptr, ent_tok, xq, up_off, gu_row, n_ff, n_embd, gate_out, up_out);
  } else {
    fitq_hc3_gulop_kernel<FTYPE><<<nb_dp4a, 256, 0, s>>>(
        grp_ptr, grp_start, n_groups_ptr, ent_tok, xq, up_off, gu_row, n_ff, n_embd, gate_out, up_out);
  }
}

template <int FTYPE>
inline void launch_fitq_hc3_exp_down(unsigned dn_gy, int dev, int cc, int rows, cudaStream_t s,
                                     const unsigned long long* grp_ptr, const int* grp_start, const int* n_groups_ptr,
                                     const int* ent_dst, const FitqAct128* hq, int64_t down_off, int64_t d_row,
                                     int n_ff, int n_embd, float* dbuf) {
  if (use_fitq_imma(dev, cc, rows)) {
    const dim3 fdn_grid(static_cast<unsigned>((n_embd + 63) / 64), dn_gy);
    fitq_hc3_exp_down_imma16832_kernel<FTYPE><<<fdn_grid, 128, 0, s>>>(
        grp_ptr, grp_start, n_groups_ptr, ent_dst, hq, down_off, d_row, n_ff, n_embd, dbuf);
  } else {
    const dim3 fdn_grid(static_cast<unsigned>((n_embd + 7) / 8), dn_gy);
    fitq_hc3_exp_down_kernel<FTYPE><<<fdn_grid, 256, 0, s>>>(
        grp_ptr, grp_start, n_groups_ptr, ent_dst, hq, down_off, d_row, n_ff, n_embd, dbuf);
  }
}

}  // namespace vx::kern::fitq_k
