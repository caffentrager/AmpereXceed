// Separate No-RDC CUDA translation unit for `kernel_check` (Track 4 multi-TU split).
// Compiles S1 dequantization, GEMV, expert, and QSA selection verification templates
// in parallel with `src/gpu/engine.cu` under `-rdc=false` (static __device__ tables in kcommon.cuh).
#include "gpu/engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "core/error.h"
#include "core/ggml_types.h"
#include "exec/window.h"
#include "kern/ops.cuh"
#include "kern/pf_ops.cuh"
#include "kern/dense_gemv.cuh"
#include "kern/dense_hcq8.h"
#include "kern/dense_tc2_dispatch.cuh"
#include "kern/dense_expert.cuh"
#include "kern/hc3_expert.cuh"
#include "kern/expert_lane_layout.h"
#include "quant/dequant.h"
#include "quant/ggml_tables.h"
#include "quant/nl3.h"
#include "quant/nl4.h"
#include "quant/nvfp4.h"

namespace vx::gpu {

void engine_init_device_tables();
void pf_init_gemm_tables();
void pf_launch(uint32_t type, const kern::PfGemmArgs& a, dim3 grid, cudaStream_t s);
bool pf_launch_ampere_t64_kcheck(uint32_t type, const kern::PfGemmArgs& a, dim3 grid, cudaStream_t s);
bool engine_try_launch_router_bf16_tc(int type, const kern::GemvArgs& a, int rc, cudaStream_t st);
int engine_kcheck_q8s_up_row_bytes(int K);
void engine_kcheck_pack_hc_q8s(const uint8_t* dn_q8, uint8_t* dn_q8s, const uint8_t* up_q8, uint8_t* up_q8s, int H);
bool engine_kcheck_launch_hc_q8s(
    const exec::WindowHeader* hdr, int R, int H,
    const uint8_t* wdn_q8s, const uint8_t* wup_q8s,
    const uint8_t* winj, int inj_type, int64_t inj_rb, bool has_inject,
    const float* norm, float eps, const float* hyper,
    float* hyp4s, float* t320, float* inj, float* mixed, cudaStream_t st);
bool engine_kcheck_r5_hc_mega(
    const exec::WindowHeader* hdr, int H,
    const uint8_t* wdn_q8s, const uint8_t* wup_q8s,
    const uint8_t* winj, int inj_type, int64_t inj_rb, bool has_inject,
    const float* norm, float eps, const float* hyper,
    float* hyp4s, float* t320, float* inj, float* mixed, cudaStream_t st);
bool engine_kcheck_r5_gdn_mega(
    const exec::WindowHeader* hdr, const exec::Row* rows, const exec::RequestSlot* slots,
    kern::Pools P, kern::Dims D, int ab_type,
    const float* mixed,
    const uint8_t* w_qkv, int64_t rb_qkv, const uint8_t* w_z, int64_t rb_z,
    const uint8_t* w_alpha, int64_t rb_alpha, const uint8_t* w_beta, int64_t rb_beta,
    const float* conv_w, const float* A, const float* dt_bias, const float* ssm_norm,
    const uint8_t* w_out, int64_t rb_out,
    float* qkvb, float* zb, float* ab_a, float* ab_b, float* conv_out, float* ob, float* ob2,
    const float* inj, float* hyper, const float* ffn_nw, float* hyp4s, cudaStream_t st);
bool engine_kcheck_r5_qsa_mega(
    const exec::WindowHeader* hdr, const exec::Row* rows, const exec::RequestSlot* slots,
    kern::Pools P, kern::Dims D, int sel_stride, int max_chunks, int iq_type, int ik_type,
    const float* mixed,
    const uint8_t* w_q, int64_t rb_q, const uint8_t* w_k, int64_t rb_k, const uint8_t* w_v, int64_t rb_v,
    const uint8_t* w_iq, int64_t rb_iq, const uint8_t* w_ik, int64_t rb_ik,
    const float* q_norm, const float* k_norm, const float* iq_norm, const float* ik_norm,
    const float* inv_freq, const uint8_t* w_o, int64_t rb_o,
    float* qg, float* kb, float* vb, float* iqb, float* rkb, float* q_out, float* iq_out,
    float* scores, int32_t* sel, int32_t* n_sel, float* part_o, float* part_ml, float* att,
    const float* inj, float* hyper, const float* ffn_nw, float* hyp4s, cudaStream_t st);
bool engine_kcheck_r5_moe_mega(
    const exec::WindowHeader* hdr, kern::Dims D, int gu_type, int dn_type, int fs,
    const uint8_t* ffn_dn, const uint8_t* ffn_up, const uint8_t* ffn_inj, int inj_type, int64_t inj_rb, const float* ffn_norm,
    const uint8_t* nxt_dn, const uint8_t* nxt_up, const uint8_t* nxt_inj, const float* nxt_norm,
    const uint8_t* w_router, int64_t rb_router, const float* w_shg,
    const uint8_t* w_gsh, const uint8_t* w_ush, int64_t rb_sh_gu,
    const uint8_t* w_dsh, int64_t rb_sh_dn,
    const uint64_t* d_vram_ptr, int64_t up_off, int64_t down_off, int64_t gu_row, int64_t down_row,
    float* hyper, float* hyp4s, float* t320, float* inj, float* mixed,
    float* rlog, float* shl, int32_t* chosen, float* wts, float* sg, uint64_t* cell_ptr,
    void* xq, float* hbuf_entries, void* hq, float* dbuf, float* hs, float* ds, cudaStream_t st);

void kcheck_init_device_tables() {
  using namespace vx::kern;
  VX_CK(cudaMemcpyToSymbol(d_iq1s_grid_gpu, quant::iq1s_grid_gpu, sizeof quant::iq1s_grid_gpu));
  VX_CK(cudaMemcpyToSymbol(d_iq2xxs_grid, quant::iq2xxs_grid, sizeof quant::iq2xxs_grid));
  VX_CK(cudaMemcpyToSymbol(d_iq2xs_grid, quant::iq2xs_grid, sizeof quant::iq2xs_grid));
  VX_CK(cudaMemcpyToSymbol(d_iq2s_grid, quant::iq2s_grid, sizeof quant::iq2s_grid));
  VX_CK(cudaMemcpyToSymbol(d_iq3xxs_grid, quant::iq3xxs_grid, sizeof quant::iq3xxs_grid));
  VX_CK(cudaMemcpyToSymbol(d_iq3s_grid, quant::iq3s_grid, sizeof quant::iq3s_grid));
  VX_CK(cudaMemcpyToSymbol(d_ksigns_iq2xs, quant::ksigns_iq2xs, sizeof quant::ksigns_iq2xs));
  VX_CK(cudaMemcpyToSymbol(d_kvalues_iq4nl, quant::kvalues_iq4nl, sizeof quant::kvalues_iq4nl));
}

namespace {

void init_kcheck_tables() {
  engine_init_device_tables();
  pf_init_gemm_tables();
  kcheck_init_device_tables();
}

int gemv_lpr(int ncols) {
  const int g = ncols / 32;
  for (int l : {32, 16, 8, 4, 2})
    if (g % l == 0) return l;
  return 1;
}

#define VX_KCHECK_FORMATS(X) VX_ALL_FORMAT_IDS(X)

bool gemv_supported(int type) {
  using namespace vx::kern;
  switch (type) {
#define X(T) case T:
    VX_KCHECK_FORMATS(X)
#undef X
    return true;
    default:
      return false;
  }
}

template <int T>
void gemv_t(int lpr, const vx::kern::GemvArgs& a, int blocks, cudaStream_t s) {
  using namespace vx::kern;
  switch (lpr) {
    case 32: gemv_kernel<T, 32><<<blocks, 128, 0, s>>>(a); break;
    case 16: gemv_kernel<T, 16><<<blocks, 128, 0, s>>>(a); break;
    case 8: gemv_kernel<T, 8><<<blocks, 128, 0, s>>>(a); break;
    case 4: gemv_kernel<T, 4><<<blocks, 128, 0, s>>>(a); break;
    case 2: gemv_kernel<T, 2><<<blocks, 128, 0, s>>>(a); break;
    default: gemv_kernel<T, 1><<<blocks, 128, 0, s>>>(a); break;
  }
}

void launch_gemv(int type, const vx::kern::GemvArgs& a, cudaStream_t s) {
  using namespace vx::kern;
  if (a.total_rows <= 0 || a.ncols <= 0 || !a.seg[0].w) fail("gemv: empty matrix ({} rows x {} cols)", a.total_rows, a.ncols);
  const int lpr = gemv_lpr(a.ncols);
  const int rows_per_block = 4 * (32 / lpr);
  const int blocks = (a.total_rows + rows_per_block - 1) / rows_per_block;
  switch (type) {
#define X(T) case T: gemv_t<T>(lpr, a, blocks, s); break;
    VX_KCHECK_FORMATS(X)
#undef X
    default:
      fail("gemv: weight format {} not supported", ggml_type_name(static_cast<uint32_t>(type)));
  }
  VX_CK(cudaGetLastError());
}

void launch_expert_gate_up(int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab, const float* x,
                           const vx::kern::Dims& d, float* h, int cells, cudaStream_t s, const vx::kern::lane::CanonBuf* canon = nullptr) {
  using namespace vx::kern;
  if (vx::kern::lane::is_nl3(type) || vx::kern::lane::is_nl4(type))
    return dense::launch_expert_gate_up2(type, hdr, cell_ptr, slab, x, d, h, cells, s, canon);
  if (vx::kern::lane::is_lane(type)) {
    cell_ptr = vx::kern::lane::canon_cells(type, cell_ptr, cells, slab, s, canon);
    type = vx::kern::lane::base(type);
  }
  if (d.H / 32 % 16) {
    launch_expert_gate_up_rt(type, hdr, cell_ptr, slab, x, d, h, cells, s);
    VX_CK(cudaGetLastError());
    return;
  }
  const dim3 grid(static_cast<unsigned>((d.ff + 7) / 8), static_cast<unsigned>(cells));
  switch (type) {
#define X(T) case T: expert_gate_up_kernel<T, 16><<<grid, 128, 0, s>>>(hdr, cell_ptr, slab, x, d, h); break;
    VX_KCHECK_FORMATS(X)
#undef X
    default:
      fail("expert gate/up: format {} not supported", ggml_type_name(static_cast<uint32_t>(type)));
  }
  VX_CK(cudaGetLastError());
}

void launch_expert_down(int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab, int64_t down_row,
                        const float* h, const vx::kern::Dims& d, float* out, int cells, cudaStream_t s) {
  using namespace vx::kern;
  if (d.ff / 32 % 4) {
    launch_expert_down_rt(type, hdr, cell_ptr, gu_slab, down_row, h, d, out, cells, s);
    VX_CK(cudaGetLastError());
    return;
  }
  const dim3 grid(static_cast<unsigned>((d.H + 31) / 32), static_cast<unsigned>(cells));
  switch (type) {
#define X(T) case T: expert_down_kernel<T, 4><<<grid, 128, 0, s>>>(hdr, cell_ptr, gu_slab, down_row, h, d, out); break;
    VX_KCHECK_FORMATS(X)
#undef X
    default:
      fail("expert down: format {} not supported", ggml_type_name(static_cast<uint32_t>(type)));
  }
  VX_CK(cudaGetLastError());
}

struct Checker {
  int fails = 0;
  void line(bool ok, const std::string& s) {
    if (!ok) ++fails;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", s.c_str());
    std::fflush(stdout);
  }
};

template <typename T>
T* dev_copy(const T* src, size_t n) {
  T* d = nullptr;
  VX_CK(cudaMalloc(&d, n + 64));
  VX_CK(cudaMemset(d, 0, n + 64));
  VX_CK(cudaMemcpy(d, src, n, cudaMemcpyHostToDevice));
  return d;
}

__global__ void blackwell_fp4_tc_check_kernel(float* out) {
  float dmxf4[4] = {0.f, 0.f, 0.f, 0.f};
  float dnvf4[4] = {0.f, 0.f, 0.f, 0.f};
  float dnvf4_2[4] = {0.f, 0.f, 0.f, 0.f};
  // E2M1 code 0x2 = 1.0f; packed byte 0x22 = (1.0f, 1.0f); word 0x22222222u = eight 1.0f values
  const uint32_t w_ones = 0x22222222u;
  // E2M1 code 0x3 = 1.5f; packed byte 0x33 = (1.5f, 1.5f); word 0x33333333u = eight 1.5f values
  const uint32_t w_1p5 = 0x33333333u;
  // UE8M0 scale 127 (0x7f) = 2^(127-127) = 1.0f; packed 4x bytes = 0x7f7f7f7fu
  const uint32_t sf_ue8m0_one = 0x7f7f7f7fu;
  // UE4M3 scale 0x38 (exp=7, mant=0) = 2^(7-7) * 1.0 = 1.0f; packed 4x bytes = 0x38383838u
  const uint32_t sf_ue4m3_one = 0x38383838u;
  vx::gpu::mma_m16n8k64_mxfp4_ue8m0(dmxf4[0], dmxf4[1], dmxf4[2], dmxf4[3], w_ones, w_ones, w_ones, w_ones, w_ones, w_ones, sf_ue8m0_one, sf_ue8m0_one);
  vx::gpu::mma_m16n8k64_nvfp4_ue4m3(dnvf4[0], dnvf4[1], dnvf4[2], dnvf4[3], w_ones, w_ones, w_ones, w_ones, w_ones, w_ones, sf_ue4m3_one, sf_ue4m3_one);
  vx::gpu::mma_m16n8k64_nvfp4_ue4m3(dnvf4_2[0], dnvf4_2[1], dnvf4_2[2], dnvf4_2[3], w_1p5, w_1p5, w_1p5, w_1p5, w_ones, w_ones, sf_ue4m3_one, sf_ue4m3_one);
  if (threadIdx.x == 0) {
    out[0] = dmxf4[0];
    out[1] = dnvf4[0];
    out[2] = dnvf4_2[0];
  }
}

template <bool USE_IMMA>
__global__ void __launch_bounds__(256)
bench_g3_multi_imma_vs_dp4a_kernel(const int32_t* __restrict__ A_w, const int32_t* __restrict__ B_w, int32_t* __restrict__ D_out, int k_iters) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  int acc[4] = {0, 0, 0, 0};
  const int base_a = (blockIdx.x * 8 + warp) * 128;
  for (int it = 0; it < k_iters; ++it) {
    const int off = (base_a + it * 16) & 4095;
    int a[4] = {A_w[off + g * 8 + t], A_w[off + (g + 8) * 8 + t], A_w[off + g * 8 + t + 4], A_w[off + (g + 8) * 8 + t + 4]};
    int b[2] = {B_w[(it * 64 + g * 8 + t) & 1023], B_w[(it * 64 + g * 8 + t + 4) & 1023]};
    if constexpr (USE_IMMA) {
      vx::gpu::mma_m16n8k32_s32_s8(acc[0], acc[1], acc[2], acc[3], a[0], a[1], a[2], a[3], b[0], b[1]);
    } else {
      int d[4] = {0, 0, 0, 0};
      for (int k = 0; k < 4; ++k) {
        const int src_a = 4 * g + k;
        const int src_b0 = 4 * (2 * t) + k;
        const int src_b1 = 4 * (2 * t + 1) + k;
        const int a0_k = __shfl_sync(0xffffffffu, a[0], src_a);
        const int a1_k = __shfl_sync(0xffffffffu, a[1], src_a);
        const int a2_k = __shfl_sync(0xffffffffu, a[2], src_a);
        const int a3_k = __shfl_sync(0xffffffffu, a[3], src_a);
        const int b00_k = __shfl_sync(0xffffffffu, b[0], src_b0);
        const int b01_k = __shfl_sync(0xffffffffu, b[1], src_b0);
        const int b10_k = __shfl_sync(0xffffffffu, b[0], src_b1);
        const int b11_k = __shfl_sync(0xffffffffu, b[1], src_b1);
        d[0] = vx::kern::hc3::ggml_cuda_dp4a(a0_k, b00_k, vx::kern::hc3::ggml_cuda_dp4a(a2_k, b01_k, d[0]));
        d[1] = vx::kern::hc3::ggml_cuda_dp4a(a0_k, b10_k, vx::kern::hc3::ggml_cuda_dp4a(a2_k, b11_k, d[1]));
        d[2] = vx::kern::hc3::ggml_cuda_dp4a(a1_k, b00_k, vx::kern::hc3::ggml_cuda_dp4a(a3_k, b01_k, d[2]));
        d[3] = vx::kern::hc3::ggml_cuda_dp4a(a1_k, b10_k, vx::kern::hc3::ggml_cuda_dp4a(a3_k, b11_k, d[3]));
      }
      acc[0] += d[0];
      acc[1] += d[1];
      acc[2] += d[2];
      acc[3] += d[3];
    }
  }
  if (lane == 0) D_out[blockIdx.x * 8 + warp] = acc[0] + acc[1] + acc[2] + acc[3];
}

template <bool FAST_DECODE>
__global__ void __launch_bounds__(256)
bench_pf_mxfp4_decode_kernel(const uint8_t* __restrict__ w_bytes, uint32_t* __restrict__ out, int n_blocks) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t acc = 0;
  for (int idx = tid; idx < n_blocks; idx += gridDim.x * blockDim.x) {
    const uint8_t* b = w_bytes + (idx & 4095) * 17;
    vx::kern::Words<4> q;
    q.load(b + 1);
    uint32_t c[16];
    if constexpr (FAST_DECODE) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float2 p0 = vx::kern::nvfp4_e2m1x2_to_f32x2(q.byte(2 * i));
        const float2 p1 = vx::kern::nvfp4_e2m1x2_to_f32x2(q.byte(2 * i + 1));
        c[i] = vx::kern::pf_pk(p0.x, p1.x);
        c[8 + i] = vx::kern::pf_pk(p0.y, p1.y);
      }
#else
      constexpr uint32_t kNvfp4Tab[4] = {0x03020100u, 0x0c080604u, 0xfdfeff00u, 0xf4f8fafcu};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint32_t lo, hi;
        vx::kern::pf_tab16(q.w[k], kNvfp4Tab, lo, hi);
        vx::kern::pf_bytes_h2(lo ^ 0x80808080u, vx::kern::kPfH1152, c[2 * k], c[2 * k + 1]);
        vx::kern::pf_bytes_h2(hi ^ 0x80808080u, vx::kern::kPfH1152, c[8 + 2 * k], c[9 + 2 * k]);
      }
#endif
    } else {
      constexpr uint32_t kLut0 = 0x03020100u, kLut1 = 0x0c080604u;
      auto dec1_sw = [&](uint32_t nib) -> float {
        const uint32_t mag2 = __byte_perm(kLut0, kLut1, nib & 7u) & 0xffu;
        const float v = static_cast<float>(mag2) * 0.5f;
        return (nib & 8u) ? -v : v;
      };
      auto dec2_sw = [&](uint32_t bv) -> float2 { return make_float2(dec1_sw(bv & 0xfu), dec1_sw((bv >> 4) & 0xfu)); };
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float2 p0 = dec2_sw(q.byte(2 * i));
        const float2 p1 = dec2_sw(q.byte(2 * i + 1));
        c[i] = vx::kern::pf_pk(p0.x, p1.x);
        c[8 + i] = vx::kern::pf_pk(p0.y, p1.y);
      }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) acc ^= c[i];
  }
  if (threadIdx.x == 0) out[blockIdx.x] = acc;
}

template <bool USE_FP4_BLOCK_SCALE>
__global__ void __launch_bounds__(256)
bench_blackwell_fp4_tc_vs_f16_kernel(const uint32_t* __restrict__ in_words, float* __restrict__ out, int k64_iters) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t a0 = in_words[(tid + 0) & 255];
  uint32_t a1 = in_words[(tid + 1) & 255];
  uint32_t a2 = in_words[(tid + 2) & 255];
  uint32_t a3 = in_words[(tid + 3) & 255];
  uint32_t b0 = in_words[(tid + 4) & 255];
  uint32_t b1 = in_words[(tid + 5) & 255];
  uint32_t sfa = 0x7f7f7f7fu, sfb = 0x7f7f7f7fu;
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  for (int it = 0; it < k64_iters; ++it) {
    if constexpr (USE_FP4_BLOCK_SCALE) {
      // 1 instruction does m16n8k64 block-scaled MXFP4 + dequant on Tensor Core
      vx::gpu::mma_m16n8k64_mxfp4_ue8m0(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
      a0 ^= static_cast<uint32_t>(it);
    } else {
      // Equivalent m16n8k64 in FP16 requires 4x m16n8k16 instructions + dequant to f16x2
      const uint32_t h0 = __byte_perm(a0, a1, 0x5410u);
      const uint32_t h1 = __byte_perm(a0, a1, 0x7632u);
      const uint32_t h2 = __byte_perm(a2, a3, 0x5410u);
      const uint32_t h3 = __byte_perm(a2, a3, 0x7632u);
      vx::gpu::mma_m16n8k16_f32_f16(d0, d1, d2, d3, h0, h1, h2, h3, b0, b1);
      vx::gpu::mma_m16n8k16_f32_f16(d0, d1, d2, d3, h1, h2, h3, h0, b1, b0);
      vx::gpu::mma_m16n8k16_f32_f16(d0, d1, d2, d3, h2, h3, h0, h1, b0, b1);
      vx::gpu::mma_m16n8k16_f32_f16(d0, d1, d2, d3, h3, h0, h1, h2, b1, b0);
      a0 ^= static_cast<uint32_t>(it);
    }
  }
  if (d0 == -123456.0f) out[threadIdx.x] = d0 + d1 + d2 + d3;
}

void fill_tc2_16816_test_superblock(int fmt, uint8_t* blk, std::mt19937& rng) {
  using namespace vx::kern;
  auto u32 = [&]() -> uint32_t { return rng(); };
  if (fmt == T_Q6_K) {
    for (int i = 0; i < 192; i += 4) {
      const uint32_t w = u32();
      std::memcpy(blk + i, &w, 4);
    }
    for (int j = 0; j < 16; ++j) {
      int sc = static_cast<int>(u32() % 63u) - 31;
      if (sc == 0) sc = 7;
      blk[192 + j] = static_cast<uint8_t>(static_cast<int8_t>(sc));
    }
    const uint16_t d_h = static_cast<uint16_t>(0x2c00u + ((u32() & 3u) << 8));  // normal positive fp16
    std::memcpy(blk + 208, &d_h, 2);
  } else if (fmt == T_Q5_K || fmt == T_Q4_K) {
    const size_t sb_bytes = (fmt == T_Q5_K) ? 176u : 144u;
    const uint16_t d_h = static_cast<uint16_t>(0x2c00u + ((u32() & 3u) << 8));
    const uint16_t dm_h = static_cast<uint16_t>(0x2800u + ((u32() & 3u) << 8));
    std::memcpy(blk + 0, &d_h, 2);
    std::memcpy(blk + 2, &dm_h, 2);
    for (size_t i = 4; i < sb_bytes; i += 4) {
      const uint32_t w = u32();
      std::memcpy(blk + i, &w, 4);
    }
  } else if (fmt == T_Q8_0) {
    for (int b8 = 0; b8 < 8; ++b8) {
      uint8_t* p = blk + 34 * b8;
      uint16_t d_h = static_cast<uint16_t>(0x2800u + ((u32() & 7u) << 7));
      if (u32() & 1u) d_h |= 0x8000u;  // exercise both positive and negative block scales
      std::memcpy(p, &d_h, 2);
      for (int i = 0; i < 32; i += 4) {
        const uint32_t w = u32();
        std::memcpy(p + 2 + i, &w, 4);
      }
      if (b8 == 0) {
        p[2] = 0x80u;  // -128 extreme
        p[3] = 0x7fu;  // +127 extreme
      }
    }
  } else if (fmt == T_IQ4_NL) {
    for (int b8 = 0; b8 < 8; ++b8) {
      uint8_t* p = blk + 18 * b8;
      uint16_t d_h = static_cast<uint16_t>(0x2a00u + ((u32() & 7u) << 7));
      if (u32() & 1u) d_h |= 0x8000u;
      std::memcpy(p, &d_h, 2);
      for (int i = 0; i < 16; i += 4) {
        const uint32_t w = u32();
        std::memcpy(p + 2 + i, &w, 4);
      }
    }
  } else if (fmt == T_IQ4_XS || fmt == T_IQ3_S || fmt == T_IQ3_XXS || fmt == T_IQ2_S) {
    const size_t sb_bytes = (fmt == T_IQ4_XS) ? 136u : (fmt == T_IQ3_S) ? 110u : (fmt == T_IQ3_XXS) ? 98u : 82u;
    uint16_t d_h = static_cast<uint16_t>(0x2c00u + ((u32() & 3u) << 8));
    if (u32() & 1u) d_h |= 0x8000u;
    std::memcpy(blk, &d_h, 2);
    for (size_t i = 2; i < sb_bytes; ++i) blk[i] = static_cast<uint8_t>(u32());
  } else if (fmt == T_Q3_K) {
    for (size_t i = 0; i < 108; ++i) blk[i] = static_cast<uint8_t>(u32());
    const uint16_t d_h = static_cast<uint16_t>(0x2c00u + ((u32() & 3u) << 8));
    std::memcpy(blk + 108, &d_h, 2);
  } else if (fmt == T_Q2_K) {
    for (size_t i = 0; i < 80; ++i) blk[i] = static_cast<uint8_t>(u32());
    const uint16_t d_h = static_cast<uint16_t>(0x2c00u + ((u32() & 3u) << 8));
    const uint16_t dm_h = static_cast<uint16_t>(0x2800u + ((u32() & 3u) << 8));
    std::memcpy(blk + 80, &d_h, 2);
    std::memcpy(blk + 82, &dm_h, 2);
  } else if (fmt == T_BF16) {
    for (int i = 0; i < 256; ++i) {
      const uint32_t r = u32();
      const uint16_t v = static_cast<uint16_t>(((r & 1u) << 15) | (0x3d80u + (r & 0x01ffu)));
      std::memcpy(blk + 2 * i, &v, 2);
    }
  } else if (fmt == T_F16) {
    for (int i = 0; i < 256; ++i) {
      const uint32_t r = u32();
      const uint16_t v = static_cast<uint16_t>(((r & 1u) << 15) | (0x2c00u + (r & 0x0fffu)));
      std::memcpy(blk + 2 * i, &v, 2);
    }
  } else if (fmt == T_MXFP4) {
    for (int b8 = 0; b8 < 8; ++b8) {
      uint8_t* p = blk + 17 * b8;
      p[0] = static_cast<uint8_t>(124u + (u32() & 5u));
      for (int i = 0; i < 16; i += 4) {
        const uint32_t w = u32();
        std::memcpy(p + 1 + i, &w, 4);
      }
    }
  } else if (fmt == T_NVFP4) {
    for (int b8 = 0; b8 < 8; ++b8) {
      uint8_t* p = blk + 18 * b8;
      p[0] = static_cast<uint8_t>((0x28u + (u32() & 0x0fu)) | ((u32() & 1u) ? 0x80u : 0u));
      p[1] = static_cast<uint8_t>((0x28u + (u32() & 0x0fu)) | ((u32() & 1u) ? 0x80u : 0u));
      for (int i = 0; i < 16; i += 4) {
        const uint32_t w = u32();
        std::memcpy(p + 2 + i, &w, 4);
      }
    }
  }
}

void check_tc2_16816(Checker& ck, int device, bool timing) {
  int cc_maj = 7, cc_min = 0;
  VX_CK(cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, device));
  VX_CK(cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, device));
  const int cc = cc_maj * 10 + cc_min;
  if (cc < 75) {
    std::printf("[SKIP] tc2_16816 (requires sm_75+, device is sm_%d%d)\n", cc_maj, cc_min);
    std::fflush(stdout);
    return;
  }
  if (!vx::kern::dense::tc2_16816::compiled_sm75()) {
    std::printf("[SKIP] tc2_16816 (not compiled into this binary on sm_%d%d)\n", cc_maj, cc_min);
    std::fflush(stdout);
    return;
  }
  if (!vx::kern::dense::tc2_16816::enabled()) {
    std::printf("[SKIP] tc2_16816 (disabled via VX_TC2_16816=0 on sm_%d%d)\n", cc_maj, cc_min);
    std::fflush(stdout);
    return;
  }

  constexpr int kNumFmts = 15;
  constexpr int kFmts[kNumFmts] = {
      kern::T_Q6_K,   kern::T_Q5_K,    kern::T_Q4_K,  kern::T_Q8_0,  kern::T_IQ4_XS,
      kern::T_IQ4_NL, kern::T_IQ3_S,   kern::T_IQ3_XXS, kern::T_IQ2_S, kern::T_Q3_K,
      kern::T_Q2_K,   kern::T_BF16,    kern::T_F16,   kern::T_MXFP4, kern::T_NVFP4,
  };
  constexpr int kSbBytes[kNumFmts] = {210, 176, 144, 272, 136, 144, 110, 98, 82, 110, 84, 512, 512, 136, 144};
  constexpr const char* kFmtNames[kNumFmts] = {
      "Q6_K", "Q5_K", "Q4_K", "Q8_0", "IQ4_XS", "IQ4_NL", "IQ3_S", "IQ3_XXS",
      "IQ2_S", "Q3_K", "Q2_K", "BF16", "F16", "MXFP4", "VX_NVFP4",
  };

  ck.line(vx::kern::dense::tc2_shape_class(2560, 384) == 6 && vx::kern::dense::tc2_shape_class(4096, 14336) == 6,
          "tc2-16816 generic shape class 6 mapping for arbitrary (K%256==0, M%16==0) TP/model shapes");

  std::mt19937 rng(20261111u);
  std::normal_distribution<float> nd(0.f, 1.f);

  // Max test dimensions: K <= 6144, M <= 6144, R <= 16, HC = 4 -> HCH <= 24576.
  constexpr int kMaxK = 6144, kMaxM = 6144, kMaxR = 16, kHc = 4;
  const size_t max_w_bytes = static_cast<size_t>(kMaxM) * (kMaxK / 256) * 512 + 256;
  uint8_t* d_w = nullptr;
  float *d_x = nullptr, *d_y = nullptr, *d_hyper = nullptr, *d_inj = nullptr;
  exec::WindowHeader* d_hdr = nullptr;
  VX_CK(cudaMalloc(&d_w, max_w_bytes));
  VX_CK(cudaMalloc(&d_x, static_cast<size_t>(kMaxR) * kMaxK * sizeof(float)));
  VX_CK(cudaMalloc(&d_y, static_cast<size_t>(kMaxR) * kMaxM * sizeof(float)));
  VX_CK(cudaMalloc(&d_hyper, static_cast<size_t>(kMaxR) * 2560 * kHc * sizeof(float)));
  VX_CK(cudaMalloc(&d_inj, static_cast<size_t>(kMaxR) * kHc * sizeof(float)));
  VX_CK(cudaMalloc(&d_hdr, sizeof(exec::WindowHeader)));

  std::vector<float> h_x(static_cast<size_t>(kMaxR) * kMaxK);
  const float row_scales[kMaxR] = {1.0f, 0.03125f, 24.0f, 0.0f, 3.5f, 0.25f, 12.0f, 0.75f,
                                   0.5f, 16.0f,    0.125f, 2.0f, 0.0f, 8.0f,  1.5f,  0.0625f};
  for (int r = 0; r < kMaxR; ++r)
    for (int k = 0; k < kMaxK; ++k) h_x[static_cast<size_t>(r) * kMaxK + k] = nd(rng) * row_scales[r];

  std::vector<uint8_t> h_w;
  std::vector<float> deq_row_buf(kMaxK);
  std::vector<double> ref_dot;
  std::vector<float> h_y, h_hyper, h_hyper_init, h_inj(static_cast<size_t>(kMaxR) * kHc);
  for (float& v : h_inj) v = 0.5f * nd(rng);
  VX_CK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice));

  auto silu_ref = [](double z) -> double { return z / (1.0 + std::exp(-z)); };

  for (int fi = 0; fi < kNumFmts; ++fi) {
    const int fmt = kFmts[fi];
    const int sb_bytes = kSbBytes[fi];
    double worst_rel_l2 = 0.0;
    double worst_max_rel = 0.0;
    bool sentinel_ok = true;

    auto eval_ep_store = [&](int K, int M, int R_bucket, int n_active, int s_override, bool two_seg_unaligned,
                             int fp4_mode_ov = -1, double* out_rel_l2 = nullptr) {
      const int n_sb_row = K / 256;
      const int64_t rb = static_cast<int64_t>(n_sb_row) * sb_bytes;
      const size_t total_sb = static_cast<size_t>(M) * static_cast<size_t>(n_sb_row);
      h_w.assign(total_sb * static_cast<size_t>(sb_bytes) + 64, 0);
      for (size_t sb = 0; sb < total_sb; ++sb)
        fill_tc2_16816_test_superblock(fmt, h_w.data() + sb * static_cast<size_t>(sb_bytes), rng);

      // Compute exact FP64 CPU reference using quant::dequant_row.
      ref_dot.assign(static_cast<size_t>(n_active) * static_cast<size_t>(M), 0.0);
      for (int m = 0; m < M; ++m) {
        quant::dequant_row(static_cast<uint32_t>(fmt), h_w.data() + static_cast<size_t>(m) * static_cast<size_t>(rb),
                           deq_row_buf.data(), K);
        for (int tok = 0; tok < n_active; ++tok) {
          const float* xr = h_x.data() + static_cast<size_t>(tok) * kMaxK;
          double s = 0.0;
          for (int k = 0; k < K; ++k) s += static_cast<double>(deq_row_buf[k]) * static_cast<double>(xr[k]);
          ref_dot[static_cast<size_t>(tok) * static_cast<size_t>(M) + static_cast<size_t>(m)] = s;
        }
      }

      // Stage input with NaNs in inactive rows [n_active, R_bucket) to verify active-row clamping.
      std::vector<float> h_x_in(static_cast<size_t>(R_bucket) * static_cast<size_t>(K),
                                std::numeric_limits<float>::quiet_NaN());
      for (int tok = 0; tok < n_active; ++tok)
        std::memcpy(h_x_in.data() + static_cast<size_t>(tok) * static_cast<size_t>(K),
                    h_x.data() + static_cast<size_t>(tok) * kMaxK, static_cast<size_t>(K) * sizeof(float));
      VX_CK(cudaMemcpy(d_x, h_x_in.data(), h_x_in.size() * sizeof(float), cudaMemcpyHostToDevice));

      constexpr float kSentinel = -777.25f;
      h_y.assign(static_cast<size_t>(R_bucket) * static_cast<size_t>(M), kSentinel);
      VX_CK(cudaMemcpy(d_y, h_y.data(), h_y.size() * sizeof(float), cudaMemcpyHostToDevice));

      exec::WindowHeader wh{};
      wh.n_rows = n_active;
      VX_CK(cudaMemcpy(d_hdr, &wh, sizeof(wh), cudaMemcpyHostToDevice));

      vx::kern::GemvArgs a{};
      a.hdr = d_hdr;
      a.rows = R_bucket;
      a.ncols = K;
      a.total_rows = M;
      a.x = d_x;
      a.ldx = K;

      if (!two_seg_unaligned) {
        VX_CK(cudaMemset(d_w, 0, static_cast<size_t>(M) * static_cast<size_t>(rb) + 64));
        VX_CK(cudaMemcpy(d_w, h_w.data(), static_cast<size_t>(M) * static_cast<size_t>(rb), cudaMemcpyHostToDevice));
        a.nseg = 1;
        a.seg[0] = {d_w, rb, M, d_y, M, vx::kern::EPI_NONE};
      } else {
        // Segment 0: M0 = 128 rows at 4-byte aligned base, EPI_NONE.
        // Segment 1: M1 = M - 128 rows at (4-aligned + 2) byte base, EPI_SILU_DIV4.
        const int M0 = 128, M1 = M - M0;
        const size_t bytes0 = static_cast<size_t>(M0) * static_cast<size_t>(rb);
        const size_t off1 = ((bytes0 + 63u) & ~size_t(63)) + 2u;  // 2 mod 4 alignment
        const size_t bytes1 = static_cast<size_t>(M1) * static_cast<size_t>(rb);
        VX_CK(cudaMemset(d_w, 0, off1 + bytes1 + 64));
        VX_CK(cudaMemcpy(d_w, h_w.data(), bytes0, cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(d_w + off1, h_w.data() + bytes0, bytes1, cudaMemcpyHostToDevice));
        a.nseg = 2;
        a.seg[0] = {d_w, rb, M0, d_y, M, vx::kern::EPI_NONE};
        a.seg[1] = {d_w + off1, rb, M1, d_y + M0, M, vx::kern::EPI_SILU_DIV4};
      }

      if (R_bucket > 8) {
        if (!vx::kern::dense::tc2_16816::try_launch_r16(fmt, a, R_bucket, vx::kern::dense::EpStore{}, nullptr)) return;
      } else {
        vx::kern::dense::tc2_16816::launch_ep_s(fmt, a, R_bucket, vx::kern::dense::EpStore{}, nullptr, s_override, fp4_mode_ov);
      }
      VX_CK(cudaGetLastError());
      VX_CK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));

      double num = 0.0, den = 0.0;
      for (int tok = 0; tok < n_active; ++tok) {
        for (int m = 0; m < M; ++m) {
          double r = ref_dot[static_cast<size_t>(tok) * static_cast<size_t>(M) + static_cast<size_t>(m)];
          if (two_seg_unaligned && m >= 128) r = silu_ref(0.25 * r);
          den += r * r;
        }
      }
      const double rms = std::sqrt(den / std::max<size_t>(1, static_cast<size_t>(n_active) * static_cast<size_t>(M)));
      double local_max_rel = 0.0;
      for (int tok = 0; tok < R_bucket; ++tok) {
        for (int m = 0; m < M; ++m) {
          const float got = h_y[static_cast<size_t>(tok) * static_cast<size_t>(M) + static_cast<size_t>(m)];
          if (tok >= n_active) {
            if (got != kSentinel) sentinel_ok = false;
            continue;
          }
          double r = ref_dot[static_cast<size_t>(tok) * static_cast<size_t>(M) + static_cast<size_t>(m)];
          if (two_seg_unaligned && m >= 128) r = silu_ref(0.25 * r);
          const double diff = std::fabs(static_cast<double>(got) - r);
          num += diff * diff;
          const double denom = std::max({std::fabs(r), rms, 1e-6});
          local_max_rel = std::max(local_max_rel, diff / denom);
        }
      }
      const double local_rel_l2 = std::sqrt(num / std::max(den, 1e-30));
      if (out_rel_l2) {
        *out_rel_l2 = std::max(*out_rel_l2, local_rel_l2);
      } else {
        worst_rel_l2 = std::max(worst_rel_l2, local_rel_l2);
        worst_max_rel = std::max(worst_max_rel, local_max_rel);
      }
    };

    // 1) (2560, 640): S=1, auto Split-K (S>1), uneven S=3, partial active rows R4(n=3) and R8(n=5).
    eval_ep_store(2560, 640, 2, 2, 1, false);
    eval_ep_store(2560, 640, 4, 3, 0, false);
    eval_ep_store(2560, 640, 8, 5, 3, false);
    // 2) (2560, 320): 2-segment + 2-byte-unaligned segment 1 + EPI_SILU_DIV4, plus generic shape (2560, 384) class 6.
    eval_ep_store(2560, 320, 4, 4, 1, true);
    eval_ep_store(2560, 384, 8, 7, 2, false);
    if (fi < 4) {
      // 3) (2560, 6144): multi-tile loop + (6144, 2560) EpInject across R = 2, 4, 8.
      eval_ep_store(2560, 6144, 4, 4, 0, false);
      eval_ep_store(2560, 6144, 8, 8, 0, false);
    }
    // 3b) Ampere 1-pass R=16 (NP=4) EpStore check with partial active rows (13/16) and sentinel guard.
    eval_ep_store(2560, 384, 16, 13, 0, false);

    // 4) (6144, 2560) with EpInject (R = 2, 4, 8 on primary 4; R = 8 on extended formats).
    {
      constexpr int K = 6144, M = 512;
      const int M_inj = (fi < 4) ? 2560 : M;
      const int64_t rb = static_cast<int64_t>(K / 256) * sb_bytes;
      const size_t total_sb = static_cast<size_t>(M_inj) * (K / 256);
      h_w.assign(total_sb * static_cast<size_t>(sb_bytes) + 64, 0);
      for (size_t sb = 0; sb < total_sb; ++sb)
        fill_tc2_16816_test_superblock(fmt, h_w.data() + sb * static_cast<size_t>(sb_bytes), rng);
      VX_CK(cudaMemset(d_w, 0, h_w.size()));
      VX_CK(cudaMemcpy(d_w, h_w.data(), total_sb * static_cast<size_t>(sb_bytes), cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_x, h_x.data(), static_cast<size_t>(kMaxR) * K * sizeof(float), cudaMemcpyHostToDevice));

      ref_dot.assign(static_cast<size_t>(kMaxR) * M_inj, 0.0);
      for (int m = 0; m < M_inj; ++m) {
        quant::dequant_row(static_cast<uint32_t>(fmt), h_w.data() + static_cast<size_t>(m) * static_cast<size_t>(rb),
                           deq_row_buf.data(), K);
        for (int tok = 0; tok < kMaxR; ++tok) {
          const float* xr = h_x.data() + static_cast<size_t>(tok) * kMaxK;
          double s = 0.0;
          for (int k = 0; k < K; ++k) s += static_cast<double>(deq_row_buf[k]) * static_cast<double>(xr[k]);
          ref_dot[static_cast<size_t>(tok) * M_inj + static_cast<size_t>(m)] = s;
        }
      }

      h_hyper_init.resize(static_cast<size_t>(kMaxR) * M_inj * kHc);
      for (float& v : h_hyper_init) v = 0.25f * nd(rng);

      for (int R_bucket : {2, 4, 8, 16}) {
        if (fi >= 4 && R_bucket != 8 && R_bucket != 16) continue;
        VX_CK(cudaMemcpy(d_hyper, h_hyper_init.data(), h_hyper_init.size() * sizeof(float), cudaMemcpyHostToDevice));
        exec::WindowHeader wh{};
        wh.n_rows = R_bucket;
        VX_CK(cudaMemcpy(d_hdr, &wh, sizeof(wh), cudaMemcpyHostToDevice));

        vx::kern::GemvArgs a{};
        a.hdr = d_hdr;
        a.rows = R_bucket;
        a.ncols = K;
        a.total_rows = M_inj;
        a.x = d_x;
        a.ldx = kMaxK;
        a.nseg = 1;
        a.seg[0] = {d_w, rb, M_inj, nullptr, M_inj, vx::kern::EPI_NONE};

        const vx::kern::dense::EpInject ep{d_hyper, d_inj, M_inj, M_inj * kHc, kHc};
        if (R_bucket > 8) {
          if (!vx::kern::dense::tc2_16816::try_launch_r16(fmt, a, R_bucket, ep, nullptr)) continue;
        } else {
          vx::kern::dense::tc2_16816::launch_ep(fmt, a, R_bucket, ep, nullptr);
        }
        VX_CK(cudaGetLastError());

        h_hyper.resize(h_hyper_init.size());
        VX_CK(cudaMemcpy(h_hyper.data(), d_hyper, h_hyper.size() * sizeof(float), cudaMemcpyDeviceToHost));

        double num = 0.0, den = 0.0;
        for (int tok = 0; tok < R_bucket; ++tok) {
          for (int s = 0; s < kHc; ++s) {
            const double w_inj = static_cast<double>(h_inj[static_cast<size_t>(tok) * kHc + s]);
            for (int m = 0; m < M_inj; ++m) {
              const size_t idx = (static_cast<size_t>(tok) * kHc + s) * M_inj + static_cast<size_t>(m);
              const double r = static_cast<double>(h_hyper_init[idx]) +
                               ref_dot[static_cast<size_t>(tok) * M_inj + static_cast<size_t>(m)] * w_inj;
              den += r * r;
            }
          }
        }
        const double rms = std::sqrt(den / static_cast<double>(R_bucket * kHc * M_inj));
        for (int tok = 0; tok < R_bucket; ++tok) {
          for (int s = 0; s < kHc; ++s) {
            const double w_inj = static_cast<double>(h_inj[static_cast<size_t>(tok) * kHc + s]);
            for (int m = 0; m < M_inj; ++m) {
              const size_t idx = (static_cast<size_t>(tok) * kHc + s) * M_inj + static_cast<size_t>(m);
              const double r = static_cast<double>(h_hyper_init[idx]) +
                               ref_dot[static_cast<size_t>(tok) * M_inj + static_cast<size_t>(m)] * w_inj;
              const double diff = std::fabs(static_cast<double>(h_hyper[idx]) - r);
              num += diff * diff;
              worst_max_rel = std::max(worst_max_rel, diff / std::max({std::fabs(r), rms, 1e-6}));
            }
          }
        }
        worst_rel_l2 = std::max(worst_rel_l2, std::sqrt(num / std::max(den, 1e-30)));
      }
    }

    const bool hi1 = vx::kern::dense::tc2_16816::hi_only_enabled();
    const double l2_lim = hi1 ? 1.0e-3 : 2e-5;
    const double max_lim = hi1 ? 5.0e-3 : 1.5e-4;
    const bool ok = sentinel_ok && worst_rel_l2 < l2_lim && worst_max_rel < max_lim;
    ck.line(ok, std::format("tc2-16816 {:7} m16n8k16{} vs FP64 dequant_row (Split-K, +2B silu, generic-cls6, EpInject): rel L2 = {:.2e}, max rel = {:.2e}, guard = {}",
                            kFmtNames[fi], hi1 ? " [1-limb]" : "", worst_rel_l2, worst_max_rel, sentinel_ok ? "ok" : "FAIL"));

    if ((cc == 120 || cc == 121) && (fmt == kern::T_MXFP4 || fmt == kern::T_NVFP4)) {
      double fp4_tc_rel_l2 = 0.0;
      eval_ep_store(2560, 640, 4, 4, 1, false, 2, &fp4_tc_rel_l2);
      eval_ep_store(2560, 640, 8, 7, 2, false, 2, &fp4_tc_rel_l2);
      ck.line(sentinel_ok && fp4_tc_rel_l2 < 5e-2,
              std::format("tc2-16816 {:7} sm_{}{} block_scale m16n8k64 FP4 TC (mode=2) vs FP64: rel L2 = {:.2e}",
                          kFmtNames[fi], cc_maj, cc_min, fp4_tc_rel_l2));
    }
  }

  cudaFree(d_hdr);
  cudaFree(d_inj);
  cudaFree(d_hyper);
  cudaFree(d_y);
  cudaFree(d_x);
  cudaFree(d_w);

  // Cold-L2 autotune across core + extended formats (Q6_K, Q5_K, Q4_K, Q8_0, IQ4_XS, IQ3_S, MXFP4, NVFP4).
  constexpr uint32_t kTuneMask = 0xFu | (1u << 4) | (1u << 6) | (1u << 13) | (1u << 14);
  vx::kern::dense::tc2_maybe_autotune(nullptr, nullptr, nullptr, kTuneMask);
  const auto& st = vx::kern::dense::tc2_autotune_state(device);
  ck.line(st.active && ((st.tuned_mask & kTuneMask) == kTuneMask),
          std::format("tc2-16816 cold-L2 autotune on sm_{}{}: tuned_mask = 0x{:x}", cc_maj, cc_min, st.tuned_mask));
  for (int fi = 0; fi < 4; ++fi) {
    auto sp = [&](int sc, int b) -> double {
      const float g = st.gemv_us_fmt[fi][sc][b], t = st.tc16816_us_fmt[fi][sc][b];
      return (g > 0.f && t > 0.f) ? static_cast<double>(g) / static_cast<double>(t) : 0.0;
    };
    std::printf("  [tc2-16816 %-4s L2-cold] 2560x16384 R4 %.1f->%.1fus (%.2fx) R8 %.1f->%.1fus (%.2fx) | "
                "2560x12288 R4 %.1f->%.1fus (%.2fx) R8 %.1f->%.1fus (%.2fx) | "
                "6144x2560 R4 %.1f->%.1fus (%.2fx) R8 %.1f->%.1fus (%.2fx)\n",
                kFmtNames[fi],
                st.gemv_us_fmt[fi][1][1], st.tc16816_us_fmt[fi][1][1], sp(1, 1),
                st.gemv_us_fmt[fi][1][2], st.tc16816_us_fmt[fi][1][2], sp(1, 2),
                st.gemv_us_fmt[fi][2][1], st.tc16816_us_fmt[fi][2][1], sp(2, 1),
                st.gemv_us_fmt[fi][2][2], st.tc16816_us_fmt[fi][2][2], sp(2, 2),
                st.gemv_us_fmt[fi][0][1], st.tc16816_us_fmt[fi][0][1], sp(0, 1),
                st.gemv_us_fmt[fi][0][2], st.tc16816_us_fmt[fi][0][2], sp(0, 2));
    if (timing) {
      constexpr const char* kShp[7] = {"6144x2560", "2560x16384", "2560x12288", "2560x10240", "2560x6144", "2560x640", "2560x4096"};
      for (int sc = 0; sc < 7; ++sc) {
        std::printf("    %-10s R2 %.1f->%.1fus (%.2fx w=%u) R4 %.1f->%.1fus (%.2fx w=%u) R8 %.1f->%.1fus (%.2fx w=%u)\n",
                    kShp[sc],
                    st.gemv_us_fmt[fi][sc][0], st.tc16816_us_fmt[fi][sc][0], sp(sc, 0), st.win_fmt[fi][sc][0],
                    st.gemv_us_fmt[fi][sc][1], st.tc16816_us_fmt[fi][sc][1], sp(sc, 1), st.win_fmt[fi][sc][1],
                    st.gemv_us_fmt[fi][sc][2], st.tc16816_us_fmt[fi][sc][2], sp(sc, 2), st.win_fmt[fi][sc][2]);
      }
    }
  }
  std::fflush(stdout);
}

}  // namespace

int kernel_check(const gguf::ModelFiles& mf, const model::ModelBinding& mb, int device, int rows_per_tensor, bool timing) {
  using namespace vx::kern;
  VX_CK(cudaSetDevice(device));
  init_kcheck_tables();
  Checker ck;
  std::mt19937 rng(1234);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::map<std::pair<uint32_t, uint64_t>, const gguf::TensorInfo*> dense;
  std::map<std::pair<uint32_t, std::string>, const gguf::TensorInfo*> experts;
  for (const auto& bt : mb.tensors) {
    const auto* t = bt.info;
    if (t->shape.size() < 2 || t->shape[0] % 32) continue;
    if (bt.category == model::Category::RoutedExpert) {
      const std::string role = bt.role.find("down") != std::string::npos ? "down" : "gate_up";
      experts.emplace(std::make_pair(t->type, role), t);
    } else if (bt.category == model::Category::Dense || bt.category == model::Category::TokenEmbd) {
      dense.emplace(std::make_pair(t->type, t->shape[0]), t);
    }
  }
  for (const auto& [key, t] : dense) {
    if (!gemv_supported(static_cast<int>(t->type))) {
      ck.line(false, std::format("{} {}: format has no GEMV", t->name, ggml_type_name(t->type)));
      continue;
    }
    const int ncols = static_cast<int>(t->shape[0]);
    const int64_t total_rows = static_cast<int64_t>(t->n_elems / t->shape[0]);
    const int nr = static_cast<int>(std::min<int64_t>(rows_per_tensor, total_rows));
    const int64_t rb = static_cast<int64_t>(*ggml_tensor_bytes(t->type, t->shape[0]));
    std::uniform_int_distribution<int64_t> pick(0, total_rows - nr);
    const int64_t r0 = total_rows > nr ? pick(rng) : 0;
    const uint8_t* src = mf.tensor_data(*t) + r0 * rb;
    uint8_t* dw = dev_copy(src, static_cast<size_t>(rb * nr));
    float* dout = nullptr;
    VX_CK(cudaMalloc(&dout, static_cast<size_t>(nr) * ncols * 4));
    deq_rows_kernel<<<nr, 128>>>(static_cast<int>(t->type), dw, rb, ncols, dout);
    VX_CK(cudaGetLastError());
    std::vector<float> g(static_cast<size_t>(nr) * ncols), c(static_cast<size_t>(nr) * ncols);
    VX_CK(cudaMemcpy(g.data(), dout, g.size() * 4, cudaMemcpyDeviceToHost));
    for (int r = 0; r < nr; ++r) quant::dequant_row(t->type, src + r * rb, c.data() + static_cast<size_t>(r) * ncols, ncols);
    size_t diff = 0;
    for (size_t i = 0; i < g.size(); ++i) diff += std::memcmp(&g[i], &c[i], 4) != 0;
    ck.line(diff == 0, std::format("dequant {:8} {:>6} cols, rows {}..{} of {}: {} of {} values differ in bits",
                                   ggml_type_name(t->type), ncols, r0, r0 + nr, t->name, diff, g.size()));
    const int R = 3;
    std::vector<float> x(static_cast<size_t>(R) * ncols);
    for (auto& v : x) v = nd(rng);
    float *dx = nullptr, *dy1 = nullptr, *dy3 = nullptr;
    VX_CK(cudaMalloc(&dx, x.size() * 4));
    VX_CK(cudaMalloc(&dy1, static_cast<size_t>(nr) * 4));
    VX_CK(cudaMalloc(&dy3, static_cast<size_t>(R) * nr * 4));
    VX_CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    GemvArgs a{};
    a.nseg = 1;
    a.seg[0] = {dw, rb, nr, dy3, nr, EPI_NONE};
    a.total_rows = nr;
    a.ncols = ncols;
    a.x = dx;
    a.ldx = ncols;
    a.rows = R;
    launch_gemv(static_cast<int>(t->type), a, nullptr);
    a.seg[0].y = dy1;
    a.rows = 1;
    launch_gemv(static_cast<int>(t->type), a, nullptr);
    std::vector<float> y3(static_cast<size_t>(R) * nr), y1(nr);
    VX_CK(cudaMemcpy(y3.data(), dy3, y3.size() * 4, cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(y1.data(), dy1, y1.size() * 4, cudaMemcpyDeviceToHost));
    double worst = 0;
    size_t inv = 0;
    for (int r = 0; r < R; ++r)
      for (int o = 0; o < nr; ++o) {
        double s = 0, sa = 0;
        for (int i = 0; i < ncols; ++i) {
          const double p = static_cast<double>(c[static_cast<size_t>(o) * ncols + i]) * x[static_cast<size_t>(r) * ncols + i];
          s += p;
          sa += std::fabs(p);
        }
        worst = std::max(worst, std::fabs(y3[static_cast<size_t>(r) * nr + o] - s) / (sa > 0 ? sa : 1.0));
      }
    for (int o = 0; o < nr; ++o) inv += std::memcmp(&y1[o], &y3[o], 4) != 0;
    ck.line(worst < 1e-5 && inv == 0, std::format("gemv    {:8} {:>6} cols, {} rows x R {}: max |err| / sum|w x| = {:.2e}, R=1 vs R=3 row 0: {} bit diffs",
                                                  ggml_type_name(t->type), ncols, nr, R, worst, inv));
    cudaFree(dx), cudaFree(dy1), cudaFree(dy3), cudaFree(dout), cudaFree(dw);
    if (timing) {
      uint8_t* dt = dev_copy(mf.tensor_data(*t), t->nbytes);
      float *tx = nullptr, *ty = nullptr;
      VX_CK(cudaMalloc(&tx, static_cast<size_t>(4) * ncols * 4));
      VX_CK(cudaMalloc(&ty, static_cast<size_t>(4) * total_rows * 4));
      VX_CK(cudaMemset(tx, 0, static_cast<size_t>(4) * ncols * 4));
      GemvArgs b{};
      b.nseg = 1;
      b.seg[0] = {dt, rb, static_cast<int>(total_rows), ty, static_cast<int>(total_rows), EPI_NONE};
      b.total_rows = static_cast<int>(total_rows);
      b.ncols = ncols;
      b.x = tx;
      b.ldx = ncols;
      std::string s;
      for (int rr : {1, 2, 4}) {
        b.rows = rr;
        cudaEvent_t e0, e1;
        VX_CK(cudaEventCreate(&e0));
        VX_CK(cudaEventCreate(&e1));
        for (int w = 0; w < 3; ++w) launch_gemv(static_cast<int>(t->type), b, nullptr);
        const int reps = 20;
        VX_CK(cudaEventRecord(e0));
        for (int k = 0; k < reps; ++k) launch_gemv(static_cast<int>(t->type), b, nullptr);
        VX_CK(cudaEventRecord(e1));
        VX_CK(cudaEventSynchronize(e1));
        float ms = 0;
        VX_CK(cudaEventElapsedTime(&ms, e0, e1));
        const double us = ms * 1e3 / reps;
        s += std::format("  R{} {:.1f} us ({:.0f} GB/s)", rr, us, static_cast<double>(t->nbytes) / (us * 1e-6) / 1e9);
        cudaEventDestroy(e0), cudaEventDestroy(e1);
      }
      std::printf("time    %-8s %6d cols x %7lld rows (%s, %.1f MB):%s\n", std::string(ggml_type_name(t->type)).c_str(), ncols,
                  static_cast<long long>(total_rows), t->name.c_str(), t->nbytes / 1e6, s.c_str());
      cudaFree(dt), cudaFree(tx), cudaFree(ty);
    }
  }
  const auto& hp = mb.hp;
  const int H = hp.n_embd, F = hp.expert_ff, E = hp.n_expert;
  std::map<std::pair<uint32_t, uint32_t>, int> pairs;
  for (int l = 0; l < hp.n_layer; ++l) {
    const auto* tg = mf.tensor("blk." + std::to_string(l) + ".ffn_gate_exps.weight");
    const auto* td = mf.tensor("blk." + std::to_string(l) + ".ffn_down_exps.weight");
    if (tg && td) pairs.emplace(std::make_pair(tg->type, td->type), l);
  }
  for (const auto& [types, l] : pairs) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const auto *tg = mf.tensor(p + "ffn_gate_exps.weight"), *tu = mf.tensor(p + "ffn_up_exps.weight"),
               *td = mf.tensor(p + "ffn_down_exps.weight");
    const int64_t sgu = static_cast<int64_t>(tg->nbytes / E), sd = static_cast<int64_t>(td->nbytes / E);
    const bool l4 = quant::dequant_l4_supported(tg->type);
    const int e = static_cast<int>(rng() % E);
    std::vector<uint8_t> blob(static_cast<size_t>(2 * sgu + sd));
    std::memcpy(blob.data(), mf.tensor_data(*tg) + e * sgu, sgu);
    std::memcpy(blob.data() + sgu, mf.tensor_data(*tu) + e * sgu, sgu);
    std::memcpy(blob.data() + 2 * sgu, mf.tensor_data(*td) + e * sd, sd);
    uint8_t* db = dev_copy(blob.data(), blob.size());
    Dims d;
    d.H = H, d.ff = F, d.n_used = 1;
    std::vector<float> x(H);
    for (auto& v : x) v = nd(rng);
    exec::WindowHeader hdr{1, 1, 1, 0};
    exec::WindowHeader* dh = nullptr;
    uint64_t* dcp = nullptr;
    float *dx = nullptr, *dhb = nullptr, *dout = nullptr;
    VX_CK(cudaMalloc(&dh, sizeof hdr));
    VX_CK(cudaMemcpy(dh, &hdr, sizeof hdr, cudaMemcpyHostToDevice));
    const uint64_t bp = reinterpret_cast<uint64_t>(db);
    VX_CK(cudaMalloc(&dcp, 8));
    VX_CK(cudaMemcpy(dcp, &bp, 8, cudaMemcpyHostToDevice));
    VX_CK(cudaMalloc(&dx, H * 4));
    VX_CK(cudaMalloc(&dhb, F * 4));
    VX_CK(cudaMalloc(&dout, H * 4));
    VX_CK(cudaMemcpy(dx, x.data(), H * 4, cudaMemcpyHostToDevice));
    launch_expert_gate_up(static_cast<int>(tg->type), dh, dcp, sgu, dx, d, dhb, 1, nullptr);
    launch_expert_down(static_cast<int>(td->type), dh, dcp, sgu, sd / H, dhb, d, dout, 1, nullptr);
    std::vector<float> hg(F), og(H);
    VX_CK(cudaMemcpy(hg.data(), dhb, F * 4, cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(og.data(), dout, H * 4, cudaMemcpyDeviceToHost));
    std::vector<float> row(std::max(H, F));
    double wh = 0, wo = 0;
    const int64_t rgu = sgu / F, rd = sd / H;
    for (int o = 0; o < F; ++o) {
      double g = 0, u = 0;
      if (l4) quant::dequant_row_l4(tg->type, blob.data(), o, row.data(), H);
      else quant::dequant_row(tg->type, blob.data() + o * rgu, row.data(), H);
      for (int i = 0; i < H; ++i) g += static_cast<double>(row[i]) * x[i];
      if (l4) quant::dequant_row_l4(tu->type, blob.data() + sgu, o, row.data(), H);
      else quant::dequant_row(tu->type, blob.data() + sgu + o * rgu, row.data(), H);
      for (int i = 0; i < H; ++i) u += static_cast<double>(row[i]) * x[i];
      const double h = g / (1.0 + std::exp(-g)) * u;
      wh = std::max(wh, std::fabs(hg[o] - h) / (std::fabs(h) + 1e-3));
    }
    for (int o = 0; o < H; ++o) {
      double s = 0, sa = 0;
      quant::dequant_row(td->type, blob.data() + 2 * sgu + o * rd, row.data(), F);
      for (int i = 0; i < F; ++i) s += static_cast<double>(row[i]) * hg[i], sa += std::fabs(static_cast<double>(row[i]) * hg[i]);
      wo = std::max(wo, std::fabs(og[o] - s) / (sa > 0 ? sa : 1.0));
    }
    ck.line(wh < 2e-4 && wo < 1e-5, std::format("expert  layer {:2} expert {:3} gate/up {:8} down {:8}: h rel err {:.2e}, down err / sum|w h| {:.2e}",
                                                l, e, ggml_type_name(tg->type), ggml_type_name(td->type), wh, wo));
    cudaFree(dh), cudaFree(dcp), cudaFree(dx), cudaFree(dhb), cudaFree(dout), cudaFree(db);
    if (timing) {
      const int cells = hp.n_expert_used;
      const size_t bl = static_cast<size_t>(2 * sgu + sd);
      std::vector<uint8_t> blobs(bl * cells);
      for (int c = 0; c < cells; ++c) {
        const int ex = (e + 37 * c) % E;
        std::memcpy(blobs.data() + c * bl, mf.tensor_data(*tg) + ex * sgu, sgu);
        std::memcpy(blobs.data() + c * bl + sgu, mf.tensor_data(*tu) + ex * sgu, sgu);
        std::memcpy(blobs.data() + c * bl + 2 * sgu, mf.tensor_data(*td) + ex * sd, sd);
      }
      uint8_t* dbl = dev_copy(blobs.data(), blobs.size());
      std::vector<uint64_t> ptr(cells);
      for (int c = 0; c < cells; ++c) ptr[c] = reinterpret_cast<uint64_t>(dbl + c * bl);
      uint64_t* dptr = nullptr;
      float *x2 = nullptr, *h2 = nullptr, *o2 = nullptr;
      exec::WindowHeader* dh2 = nullptr;
      VX_CK(cudaMalloc(&dptr, cells * 8));
      VX_CK(cudaMemcpy(dptr, ptr.data(), cells * 8, cudaMemcpyHostToDevice));
      VX_CK(cudaMalloc(&x2, H * 4));
      VX_CK(cudaMemset(x2, 0, H * 4));
      VX_CK(cudaMalloc(&h2, static_cast<size_t>(cells) * F * 4));
      VX_CK(cudaMalloc(&o2, static_cast<size_t>(cells) * H * 4));
      VX_CK(cudaMalloc(&dh2, sizeof hdr));
      VX_CK(cudaMemcpy(dh2, &hdr, sizeof hdr, cudaMemcpyHostToDevice));
      Dims d2 = d;
      d2.n_used = cells;
      cudaEvent_t e0, e1, e2;
      VX_CK(cudaEventCreate(&e0));
      VX_CK(cudaEventCreate(&e1));
      VX_CK(cudaEventCreate(&e2));
      const int reps = 20;
      float gu_ms = 0, dn_ms = 0;
      for (int k = 0; k < reps + 3; ++k) {
        if (k == 3) VX_CK(cudaEventRecord(e0));
        launch_expert_gate_up(static_cast<int>(tg->type), dh2, dptr, sgu, x2, d2, h2, cells, nullptr);
      }
      VX_CK(cudaEventRecord(e1));
      for (int k = 0; k < reps; ++k) launch_expert_down(static_cast<int>(td->type), dh2, dptr, sgu, sd / H, h2, d2, o2, cells, nullptr);
      VX_CK(cudaEventRecord(e2));
      VX_CK(cudaEventSynchronize(e2));
      VX_CK(cudaEventElapsedTime(&gu_ms, e0, e1));
      VX_CK(cudaEventElapsedTime(&dn_ms, e1, e2));
      const double gu = gu_ms * 1e3 / reps, dn = dn_ms * 1e3 / reps;
      std::printf("time    expert layer %2d (%d cells): gate/up %s %.1f us (%.0f GB/s), down %s %.1f us (%.0f GB/s)\n", l, cells,
                  std::string(ggml_type_name(tg->type)).c_str(), gu, 2.0 * sgu * cells / (gu * 1e-6) / 1e9,
                  std::string(ggml_type_name(td->type)).c_str(), dn, static_cast<double>(sd) * cells / (dn * 1e-6) / 1e9);
      cudaEventDestroy(e0), cudaEventDestroy(e1), cudaEventDestroy(e2);
      cudaFree(dbl), cudaFree(dptr), cudaFree(x2), cudaFree(h2), cudaFree(o2), cudaFree(dh2);
    }
  }
  {
    Dims d;
    d.ix_ratio = 4;
    for (int r : hp.compress_ratios)
      if (r > 0) d.ix_ratio = r;
    d.ix_top_blocks = hp.indexer_top_k / d.ix_ratio;
    const int sel_stride = d.ix_top_blocks * d.ix_ratio + d.ix_ratio;
    for (int variant = 0; variant < 3; ++variant) {
      const int pos = variant == 0 ? 4001 : variant == 1 ? 20002 : 262143;
      const int n_vis = pos + 1, n_blocks = n_vis / d.ix_ratio;
      d.max_blocks = n_blocks + 8;
      std::vector<float> sc(d.max_blocks, 0.f);
      std::uniform_int_distribution<int> few(0, 40);
      for (int b = 0; b < n_blocks; ++b) sc[b] = variant == 1 ? 0.25f * few(rng) : std::fabs(nd(rng)) * 10.f;
      exec::WindowHeader hdr{1, 1, 1, 0};
      exec::Row row{0, pos, 0, -1, 0, 0};
      exec::WindowHeader* dh = nullptr;
      exec::Row* drow = nullptr;
      float* dsc = nullptr;
      int32_t *dsel = nullptr, *dn = nullptr;
      VX_CK(cudaMalloc(&dh, sizeof hdr));
      VX_CK(cudaMalloc(&drow, sizeof row));
      VX_CK(cudaMalloc(&dsc, sc.size() * 4));
      VX_CK(cudaMalloc(&dsel, static_cast<size_t>(sel_stride) * 4));
      VX_CK(cudaMalloc(&dn, 4));
      VX_CK(cudaMemcpy(dh, &hdr, sizeof hdr, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(drow, &row, sizeof row, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(dsc, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice));
      qsa_select_kernel<<<1, 1024>>>(dh, drow, dsc, d, dsel, dn, sel_stride);
      VX_CK(cudaGetLastError());
      int32_t n = 0;
      VX_CK(cudaMemcpy(&n, dn, 4, cudaMemcpyDeviceToHost));
      std::vector<int32_t> got(static_cast<size_t>(std::max(n, 0)));
      VX_CK(cudaMemcpy(got.data(), dsel, got.size() * 4, cudaMemcpyDeviceToHost));
      std::vector<int> order(n_blocks);
      std::iota(order.begin(), order.end(), 0);
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sc[a] > sc[b]; });
      std::vector<char> pick(n_blocks, 0);
      for (int k = 0; k < std::min(d.ix_top_blocks, n_blocks); ++k) pick[order[k]] = 1;
      std::vector<int32_t> want;
      for (int b = 0; b < n_blocks; ++b)
        if (pick[b])
          for (int t = 0; t < d.ix_ratio; ++t) want.push_back(b * d.ix_ratio + t);
      for (int t = n_blocks * d.ix_ratio; t < n_vis; ++t) want.push_back(t);
      ck.line(got == want, std::format("qsa select pos {:6} ({:5} blocks, {}): {} tokens, {}", pos, n_blocks,
                                       variant == 1 ? "heavy ties" : "random scores", n, got == want ? "same set and order as CPU" : "DIFFERENT"));
      cudaFree(dh), cudaFree(drow), cudaFree(dsc), cudaFree(dsel), cudaFree(dn);
    }
  }
  // ---- Synthetic checks for custom 3-bit / 4-bit formats (MXFP4, NVFP4, NVFP3, NL3), FP8 KV, GDN, and HC mix ----
  {
    const int ncols = 2560, nr = 16, R = 3;
    std::vector<float> w_orig(static_cast<size_t>(nr) * ncols), x(static_cast<size_t>(R) * ncols);
    for (auto& v : w_orig) v = 0.5f * nd(rng);
    for (auto& v : x) v = nd(rng);
    float *dx = nullptr, *dy1 = nullptr, *dy3 = nullptr, *dy2 = nullptr, *dout = nullptr, *dpfy = nullptr;
    __half *d_xh = nullptr, *d_xl = nullptr;
    float *d_xs = nullptr, *d_xsum = nullptr;
    VX_CK(cudaMalloc(&dx, x.size() * 4));
    VX_CK(cudaMalloc(&dy1, static_cast<size_t>(nr) * 4));
    VX_CK(cudaMalloc(&dy3, static_cast<size_t>(R) * nr * 4));
    VX_CK(cudaMalloc(&dy2, static_cast<size_t>(R) * nr * 4));
    VX_CK(cudaMalloc(&dpfy, static_cast<size_t>(R) * nr * 4));
    VX_CK(cudaMalloc(&dout, static_cast<size_t>(nr) * ncols * 4));
    VX_CK(cudaMalloc(&d_xh, pf_x_rows(R) * ncols * sizeof(__half)));
    VX_CK(cudaMalloc(&d_xl, pf_x_rows(R) * ncols * sizeof(__half)));
    VX_CK(cudaMalloc(&d_xs, R * sizeof(float)));
    VX_CK(cudaMalloc(&d_xsum, static_cast<size_t>(R) * (ncols / 32) * sizeof(float)));
    VX_CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    pf_prep_x_kernel<<<R, 256>>>(dx, ncols, ncols, R, d_xh, d_xl, d_xs, d_xsum);

    exec::WindowHeader h_ehdr1{1, 1, 1, 0}, h_ehdr3{1, 1, 1, 0};
    h_ehdr1.n_rows = 1;
    h_ehdr3.n_rows = R;
    exec::WindowHeader *d_ehdr1_sh = nullptr, *d_ehdr3_sh = nullptr;
    uint64_t* d_ecp_sh = nullptr;
    float *d_gu_h1 = nullptr, *d_gu_h3 = nullptr, *d_dn_y1 = nullptr, *d_dn_y3 = nullptr;
    float *d_gv2_y1 = nullptr;
    VX_CK(cudaMalloc(&d_ehdr1_sh, sizeof(exec::WindowHeader)));
    VX_CK(cudaMalloc(&d_ehdr3_sh, sizeof(exec::WindowHeader)));
    VX_CK(cudaMemcpy(d_ehdr1_sh, &h_ehdr1, sizeof(exec::WindowHeader), cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_ehdr3_sh, &h_ehdr3, sizeof(exec::WindowHeader), cudaMemcpyHostToDevice));
    VX_CK(cudaMalloc(&d_ecp_sh, static_cast<size_t>(R) * sizeof(uint64_t)));
    VX_CK(cudaMalloc(&d_gu_h1, 8 * sizeof(float)));
    VX_CK(cudaMalloc(&d_gu_h3, static_cast<size_t>(R) * 8 * sizeof(float)));
    VX_CK(cudaMalloc(&d_dn_y1, 64 * sizeof(float)));
    VX_CK(cudaMalloc(&d_dn_y3, static_cast<size_t>(R) * 64 * sizeof(float)));
    VX_CK(cudaMalloc(&d_gv2_y1, static_cast<size_t>(nr) * sizeof(float)));

    auto run_dense2_expert_checks = [&](int ftype, const uint8_t* dw, int64_t rb, const std::vector<float>& c,
                                        double& worst_gu2, double& worst_dn2, double& worst_dn4, size_t& inv_diff) {
      const uint64_t ebp = reinterpret_cast<uint64_t>(dw);
      const uint64_t h_ecp[3] = {ebp, ebp, ebp};
      VX_CK(cudaMemcpy(d_ecp_sh, h_ecp, sizeof(h_ecp), cudaMemcpyHostToDevice));

      Dims d_gu{};
      d_gu.H = ncols, d_gu.ff = 8, d_gu.n_used = 1, d_gu.n_expert = 1;
      const int64_t gu_slab = 8 * rb;
      dense::launch_expert_gate_up2(ftype, d_ehdr3_sh, d_ecp_sh, gu_slab, dx, d_gu, d_gu_h3, R, nullptr);
      dense::launch_expert_gate_up2(ftype, d_ehdr1_sh, d_ecp_sh, gu_slab, dx, d_gu, d_gu_h1, 1, nullptr);
      VX_CK(cudaGetLastError());
      std::vector<float> gu_h3(static_cast<size_t>(R) * 8), gu_h1(8);
      VX_CK(cudaMemcpy(gu_h3.data(), d_gu_h3, gu_h3.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(gu_h1.data(), d_gu_h1, gu_h1.size() * 4, cudaMemcpyDeviceToHost));
      for (int o = 0; o < 8; ++o) inv_diff += std::memcmp(&gu_h1[o], &gu_h3[o], 4) != 0;
      for (int r = 0; r < R; ++r) {
        for (int o = 0; o < 8; ++o) {
          double g_ref = 0, u_ref = 0, sa_g = 0, sa_u = 0;
          for (int i = 0; i < ncols; ++i) {
            const double xv = x[static_cast<size_t>(r) * ncols + i];
            const double pg = static_cast<double>(c[static_cast<size_t>(o) * ncols + i]) * xv;
            const double pu = static_cast<double>(c[static_cast<size_t>(o + 8) * ncols + i]) * xv;
            g_ref += pg, sa_g += std::fabs(pg);
            u_ref += pu, sa_u += std::fabs(pu);
          }
          const double h_ref = (g_ref / (1.0 + std::exp(-g_ref))) * u_ref;
          const double den = 1.28 * (std::fabs(u_ref) + 1.0) * sa_g + (std::fabs(g_ref) + 1.0) * sa_u + std::fabs(h_ref) + 1.0;
          worst_gu2 = std::max(worst_gu2, std::fabs(gu_h3[static_cast<size_t>(r) * 8 + o] - h_ref) / den);
        }
      }

      Dims d_dn{};
      d_dn.H = 64, d_dn.ff = 512, d_dn.n_used = 1, d_dn.n_expert = 1;
      const int64_t dn_row = rb / 5;
      const int prev_dn4 = dense::g_expert_down4;
      dense::g_expert_down4 = 0;
      dense::launch_expert_down2(ftype, d_ehdr3_sh, d_ecp_sh, 0, dn_row, dx, d_dn, d_dn_y3, R, nullptr);
      dense::launch_expert_down2(ftype, d_ehdr1_sh, d_ecp_sh, 0, dn_row, dx, d_dn, d_dn_y1, 1, nullptr);
      dense::g_expert_down4 = prev_dn4;
      VX_CK(cudaGetLastError());
      std::vector<float> dn_y3(static_cast<size_t>(R) * 64), dn_y1(64);
      VX_CK(cudaMemcpy(dn_y3.data(), d_dn_y3, dn_y3.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(dn_y1.data(), d_dn_y1, dn_y1.size() * 4, cudaMemcpyDeviceToHost));
      for (int o = 0; o < 64; ++o) inv_diff += std::memcmp(&dn_y1[o], &dn_y3[o], 4) != 0;

      std::vector<double> dn_ref(static_cast<size_t>(R) * 64), dn_den(static_cast<size_t>(R) * 64);
      for (int r = 0; r < R; ++r) {
        for (int o = 0; o < 64; ++o) {
          double s = 0, sa = 0;
          for (int i = 0; i < 512; ++i) {
            const double p = static_cast<double>(c[static_cast<size_t>(o) * 512 + i]) * x[static_cast<size_t>(r) * 512 + i];
            s += p, sa += std::fabs(p);
          }
          dn_ref[static_cast<size_t>(r) * 64 + o] = s;
          dn_den[static_cast<size_t>(r) * 64 + o] = sa > 0 ? sa : 1.0;
          worst_dn2 = std::max(worst_dn2, std::fabs(dn_y3[static_cast<size_t>(r) * 64 + o] - s) / dn_den[static_cast<size_t>(r) * 64 + o]);
        }
      }

      if (dense::expert4_down_supported(ftype, 64, 512, dn_row)) {
        dense::launch_expert_down4(ftype, d_ehdr3_sh, d_ecp_sh, 0, dn_row, dx, d_dn, d_dn_y3, R, nullptr);
        dense::launch_expert_down4(ftype, d_ehdr1_sh, d_ecp_sh, 0, dn_row, dx, d_dn, d_dn_y1, 1, nullptr);
        VX_CK(cudaGetLastError());
        VX_CK(cudaMemcpy(dn_y3.data(), d_dn_y3, dn_y3.size() * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(dn_y1.data(), d_dn_y1, dn_y1.size() * 4, cudaMemcpyDeviceToHost));
        for (int o = 0; o < 64; ++o) inv_diff += std::memcmp(&dn_y1[o], &dn_y3[o], 4) != 0;
        for (int r = 0; r < R; ++r) {
          for (int o = 0; o < 64; ++o) {
            const size_t idx = static_cast<size_t>(r) * 64 + o;
            worst_dn4 = std::max(worst_dn4, std::fabs(dn_y3[idx] - dn_ref[idx]) / dn_den[idx]);
          }
        }
      }
    };

    for (int ftype : {static_cast<int>(T_MXFP4), static_cast<int>(T_NVFP4), static_cast<int>(T_NVFP3)}) {
      const int64_t rb = static_cast<int64_t>(*ggml_tensor_bytes(static_cast<uint32_t>(ftype), ncols));
      std::vector<uint8_t> qbuf(static_cast<size_t>(nr) * rb + 64, 0u);
      for (int r = 0; r < nr; ++r) {
        const float* src_r = w_orig.data() + static_cast<size_t>(r) * ncols;
        uint8_t* dst_r = qbuf.data() + static_cast<size_t>(r) * rb;
        if (ftype == T_MXFP4) quant::nvfp::quantize_row_mxfp4(src_r, ncols, dst_r);
        else if (ftype == T_NVFP4) quant::nvfp::quantize_row_nvfp4(src_r, ncols, dst_r);
        else quant::nvfp::quantize_row_nvfp3(src_r, ncols, dst_r);
      }
      uint8_t* dw = dev_copy(qbuf.data(), qbuf.size());
      deq_rows_kernel<<<nr, 128>>>(ftype, dw, rb, ncols, dout);
      VX_CK(cudaGetLastError());
      std::vector<float> g(static_cast<size_t>(nr) * ncols), c(static_cast<size_t>(nr) * ncols);
      VX_CK(cudaMemcpy(g.data(), dout, g.size() * 4, cudaMemcpyDeviceToHost));
      for (int r = 0; r < nr; ++r)
        quant::dequant_row(static_cast<uint32_t>(ftype), qbuf.data() + static_cast<size_t>(r) * rb,
                           c.data() + static_cast<size_t>(r) * ncols, ncols);
      size_t diff = 0;
      for (size_t i = 0; i < g.size(); ++i) diff += std::memcmp(&g[i], &c[i], 4) != 0;
      if (ftype == T_MXFP4) dense::dec_wide_test_kernel<T_MXFP4><<<nr, 32>>>(dw, rb, ncols, dout);
      else if (ftype == T_NVFP4) dense::dec_wide_test_kernel<T_NVFP4><<<nr, 32>>>(dw, rb, ncols, dout);
      else dense::dec_wide_test_kernel<T_NVFP3><<<nr, 32>>>(dw, rb, ncols, dout);
      VX_CK(cudaGetLastError());
      std::vector<float> gw(static_cast<size_t>(nr) * ncols);
      VX_CK(cudaMemcpy(gw.data(), dout, gw.size() * 4, cudaMemcpyDeviceToHost));
      size_t wdiff = 0;
      for (size_t i = 0; i < gw.size(); ++i)
        if (std::memcmp(&gw[i], &c[i], 4) != 0 && !(gw[i] == 0.f && c[i] == 0.f)) ++wdiff;
      ck.line(diff == 0 && wdiff == 0,
              std::format("dequant {:8} {:>6} cols, {} synthetic rows: deq32 bit diffs {}, dec_wide diffs {}",
                          ggml_type_name(static_cast<uint32_t>(ftype)), ncols, nr, diff, wdiff));
      GemvArgs a{};
      a.nseg = 1;
      a.seg[0] = {dw, rb, nr, dy3, nr, EPI_NONE};
      a.total_rows = nr;
      a.ncols = ncols;
      a.x = dx;
      a.ldx = ncols;
      a.rows = R;
      launch_gemv(ftype, a, nullptr);
      a.seg[0].y = dy1;
      a.rows = 1;
      launch_gemv(ftype, a, nullptr);
      a.seg[0].y = dy2;
      a.rows = R;
      dense::launch_gemv2(ftype, a, R, nullptr);
      a.seg[0].y = d_gv2_y1;
      a.rows = 1;
      dense::launch_gemv2(ftype, a, 1, nullptr);
      PfGemmArgs pfa{};
      pfa.w = dw, pfa.row_bytes = rb, pfa.M = nr, pfa.K = ncols;
      pfa.xh = d_xh, pfa.xl = d_xl, pfa.xs = d_xs, pfa.xsum = d_xsum;
      pfa.n_tok = R, pfa.y = dpfy, pfa.ldy = nr, pfa.hilo = 1, pfa.sk = 0;
      pf_launch(static_cast<uint32_t>(ftype), pfa, dim3(1, 1), nullptr);
      VX_CK(cudaGetLastError());
      std::vector<float> y3(static_cast<size_t>(R) * nr), y1(nr), y2(static_cast<size_t>(R) * nr), y2_1(nr), ypf(static_cast<size_t>(R) * nr);
      VX_CK(cudaMemcpy(y3.data(), dy3, y3.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(y1.data(), dy1, y1.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(y2.data(), dy2, y2.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(y2_1.data(), d_gv2_y1, y2_1.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(ypf.data(), dpfy, ypf.size() * 4, cudaMemcpyDeviceToHost));
      double worst1 = 0, worst2 = 0, worst_pf = 0, worst_gu2 = 0, worst_dn2 = 0, worst_dn4 = 0;
      size_t inv = 0;
      for (int r = 0; r < R; ++r)
        for (int o = 0; o < nr; ++o) {
          double s = 0, sa = 0;
          for (int i = 0; i < ncols; ++i) {
            const double p = static_cast<double>(c[static_cast<size_t>(o) * ncols + i]) * x[static_cast<size_t>(r) * ncols + i];
            s += p;
            sa += std::fabs(p);
          }
          const double den = sa > 0 ? sa : 1.0;
          worst1 = std::max(worst1, std::fabs(y3[static_cast<size_t>(r) * nr + o] - s) / den);
          worst2 = std::max(worst2, std::fabs(y2[static_cast<size_t>(r) * nr + o] - s) / den);
          worst_pf = std::max(worst_pf, std::fabs(ypf[static_cast<size_t>(r) * nr + o] - s) / den);
        }
      for (int o = 0; o < nr; ++o) {
        inv += std::memcmp(&y1[o], &y3[o], 4) != 0;
        inv += std::memcmp(&y2_1[o], &y2[o], 4) != 0;
      }
      run_dense2_expert_checks(ftype, dw, rb, c, worst_gu2, worst_dn2, worst_dn4, inv);
      ck.line(worst1 < 1e-5 && worst2 < 1e-5 && worst_pf < 2e-6 && worst_gu2 < 1e-5 && worst_dn2 < 1e-5 && inv == 0,
              std::format("gemv/pf {:8} {:>6} cols, {} rows x R {}: err gemv {:.2e}, gemv2 {:.2e}, pf_gemm {:.2e}, exp2 {:.2e}/{:.2e}, R=1 vs R=3 bit diffs {}",
                          ggml_type_name(static_cast<uint32_t>(ftype)), ncols, nr, R, worst1, worst2, worst_pf, worst_gu2, worst_dn2, inv));
      cudaFree(dw);
    }
    // Universal GGUF formats (Q4_0, Q4_1, Q5_0, Q5_1, Q8_1, Q1_0, GGML_NVFP4, Q2_K, Q3_K, Q8_K, IQ1_S, IQ1_M, TQ1_0, TQ2_0):
    // bit-exact deq32 vs host dequant_row, S1 launch_gemv, dense2 gemv2 / expert_gate_up2 / expert_down2 / expert_down4
    // (R=1 vs R=3 bit invariance), and native Tensor Core S4 pf_launch (pf_gemm_kernel<T>).
    for (int ftype : {static_cast<int>(T_Q4_0), static_cast<int>(T_Q4_1), static_cast<int>(T_Q5_0), static_cast<int>(T_Q5_1),
                      static_cast<int>(T_Q8_1), static_cast<int>(T_Q1_0), static_cast<int>(T_GGML_NVFP4),
                      static_cast<int>(T_Q2_K), static_cast<int>(T_Q3_K), static_cast<int>(T_Q8_K),
                      static_cast<int>(T_IQ1_S), static_cast<int>(T_IQ1_M), static_cast<int>(T_TQ1_0), static_cast<int>(T_TQ2_0),
                      static_cast<int>(T_FITQ_T2), static_cast<int>(T_FITQ_T2P5), static_cast<int>(T_FITQ_T3),
                      static_cast<int>(T_FITQ_T3P5), static_cast<int>(T_FITQ_T4), static_cast<int>(T_FITQ_T5)}) {
      const auto info = ggml_type_info(static_cast<uint32_t>(ftype));
      const int64_t rb = static_cast<int64_t>(*ggml_tensor_bytes(static_cast<uint32_t>(ftype), ncols));
      const int nblk = ncols / static_cast<int>(info->block_elems);
      std::vector<uint8_t> qbuf(static_cast<size_t>(nr) * rb + 64, 0u);
      for (size_t bi = 0; bi < static_cast<size_t>(nr) * rb; ++bi) qbuf[bi] = static_cast<uint8_t>(rng() & 0xffu);
      auto put_u16 = [](uint8_t* p, uint16_t v) {
        p[0] = static_cast<uint8_t>(v & 0xffu);
        p[1] = static_cast<uint8_t>(v >> 8);
      };
      for (int r = 0; r < nr; ++r) {
        for (int blk = 0; blk < nblk; ++blk) {
          uint8_t* b = qbuf.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(blk) * info->block_bytes;
          const uint16_t h0 = static_cast<uint16_t>(0x3400u + ((r * 31 + blk * 17) & 0x03ffu));
          const uint16_t h1 = static_cast<uint16_t>(0xb000u + ((r * 13 + blk * 29) & 0x03ffu));
          if (ftype == T_Q4_0 || ftype == T_Q5_0 || ftype == T_IQ1_S || ftype == T_Q1_0) {
            put_u16(b, h0);
          } else if (quant::fitq::is_fitq(ftype)) {
            const uint16_t hfq = static_cast<uint16_t>(0x2000u + ((r * 31 + blk * 17) & 0x03ffu));
            put_u16(b, hfq);
          } else if (ftype == T_GGML_NVFP4) {
            for (int s = 0; s < 4; ++s) b[s] = static_cast<uint8_t>(0x30u + ((r * 7 + blk * 3 + s) & 0x1fu));
          } else if (ftype == T_Q4_1 || ftype == T_Q5_1 || ftype == T_Q8_1) {
            put_u16(b, h0);
            put_u16(b + 2, h1);
          } else if (ftype == T_Q2_K) {
            put_u16(b + 80, h0);
            put_u16(b + 82, static_cast<uint16_t>(h1 & 0x7fffu));
          } else if (ftype == T_Q3_K) {
            put_u16(b + 108, h0);
          } else if (ftype == T_Q8_K) {
            const float df = 0.02f + 0.005f * static_cast<float>((r + blk) & 7);
            std::memcpy(b, &df, 4);
          } else if (ftype == T_IQ1_M) {
            for (int k = 0; k < 4; ++k) {
              uint16_t sc = static_cast<uint16_t>(b[48 + 2 * k] | (b[48 + 2 * k + 1] << 8));
              sc = static_cast<uint16_t>((sc & 0x0fffu) | (((h0 >> (4 * k)) & 0xfu) << 12));
              put_u16(b + 48 + 2 * k, sc);
            }
          } else if (ftype == T_TQ1_0) {
            put_u16(b + 52, h0);
          } else if (ftype == T_TQ2_0) {
            put_u16(b + 64, h0);
          }
        }
      }
      uint8_t* dw = dev_copy(qbuf.data(), qbuf.size());
      deq_rows_kernel<<<nr, 128>>>(ftype, dw, rb, ncols, dout);
      VX_CK(cudaGetLastError());
      std::vector<float> g(static_cast<size_t>(nr) * ncols), c(static_cast<size_t>(nr) * ncols);
      VX_CK(cudaMemcpy(g.data(), dout, g.size() * 4, cudaMemcpyDeviceToHost));
      for (int r = 0; r < nr; ++r)
        quant::dequant_row(static_cast<uint32_t>(ftype), qbuf.data() + static_cast<size_t>(r) * rb,
                           c.data() + static_cast<size_t>(r) * ncols, ncols);
      size_t diff = 0;
      for (size_t i = 0; i < g.size(); ++i) diff += std::memcmp(&g[i], &c[i], 4) != 0;
      ck.line(diff == 0, std::format("dequant {:8} {:>6} cols, {} synthetic rows: {} of {} values differ in bits",
                                     ggml_type_name(static_cast<uint32_t>(ftype)), ncols, nr, diff, g.size()));
      GemvArgs a{};
      a.nseg = 1;
      a.seg[0] = {dw, rb, nr, dy3, nr, EPI_NONE};
      a.total_rows = nr;
      a.ncols = ncols;
      a.x = dx;
      a.ldx = ncols;
      a.rows = R;
      launch_gemv(ftype, a, nullptr);
      a.seg[0].y = dy1;
      a.rows = 1;
      launch_gemv(ftype, a, nullptr);
      const bool has_gv2 = dense::gemv2_supported(ftype, ncols);
      if (has_gv2) {
        kern::fitq_k::ScopedDenseDp4aDisable fitq_f32_guard(true);
        a.seg[0].y = dy2;
        a.rows = R;
        dense::launch_gemv2(ftype, a, R, nullptr);
        a.seg[0].y = d_gv2_y1;
        a.rows = 1;
        dense::launch_gemv2(ftype, a, 1, nullptr);
      }
      PfGemmArgs pfa{};
      pfa.w = dw, pfa.row_bytes = rb, pfa.M = nr, pfa.K = ncols;
      pfa.xh = d_xh, pfa.xl = d_xl, pfa.xs = d_xs, pfa.xsum = d_xsum;
      pfa.n_tok = R, pfa.y = dpfy, pfa.ldy = nr, pfa.hilo = 1, pfa.sk = 0;
      pf_launch(static_cast<uint32_t>(ftype), pfa, dim3(1, 1), nullptr);
      VX_CK(cudaGetLastError());
      std::vector<float> y3(static_cast<size_t>(R) * nr), y1(nr), ypf(static_cast<size_t>(R) * nr);
      std::vector<float> y2(static_cast<size_t>(R) * nr), y2_1(nr);
      VX_CK(cudaMemcpy(y3.data(), dy3, y3.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(y1.data(), dy1, y1.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(ypf.data(), dpfy, ypf.size() * 4, cudaMemcpyDeviceToHost));
      if (has_gv2) {
        VX_CK(cudaMemcpy(y2.data(), dy2, y2.size() * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(y2_1.data(), d_gv2_y1, y2_1.size() * 4, cudaMemcpyDeviceToHost));
      }

      // Also check expert_gate_up_rt (LPR 16 and LPR 4), expert_down_rt (LPR 4 and LPR 2), and pf_launch tile + PF_OUT_FX paths
      exec::WindowHeader ehdr{1, 1, 1, 0};
      exec::WindowHeader* d_ehdr = nullptr;
      uint64_t* d_ecp = nullptr;
      float *d_eh1 = nullptr, *d_eh2 = nullptr, *d_eh_rt4 = nullptr, *d_edn1 = nullptr, *d_edn2 = nullptr, *d_edn_rt2 = nullptr;
      VX_CK(cudaMalloc(&d_ehdr, sizeof(ehdr)));
      VX_CK(cudaMemcpy(d_ehdr, &ehdr, sizeof(ehdr), cudaMemcpyHostToDevice));
      const uint64_t ebp = reinterpret_cast<uint64_t>(dw);
      VX_CK(cudaMalloc(&d_ecp, sizeof(uint64_t)));
      VX_CK(cudaMemcpy(d_ecp, &ebp, sizeof(uint64_t), cudaMemcpyHostToDevice));
      VX_CK(cudaMalloc(&d_eh1, 8 * sizeof(float)));
      VX_CK(cudaMalloc(&d_eh2, 8 * sizeof(float)));
      VX_CK(cudaMalloc(&d_eh_rt4, 8 * sizeof(float)));
      VX_CK(cudaMalloc(&d_edn1, nr * sizeof(float)));
      VX_CK(cudaMalloc(&d_edn2, nr * sizeof(float)));
      VX_CK(cudaMalloc(&d_edn_rt2, nr * sizeof(float)));
      Dims ed_gu{};
      ed_gu.H = ncols, ed_gu.ff = 8, ed_gu.n_used = 1, ed_gu.n_expert = 1;
      const int64_t gu_slab = 8 * rb;
      launch_expert_gate_up(ftype, d_ehdr, d_ecp, gu_slab, dx, ed_gu, d_eh1, 1, nullptr);
      launch_expert_gate_up_rt(ftype, d_ehdr, d_ecp, gu_slab, dx, ed_gu, d_eh2, 1, nullptr);
      Dims ed_gu_rt4 = ed_gu;
      ed_gu_rt4.H = 256;
      launch_expert_gate_up_rt(ftype, d_ehdr, d_ecp, gu_slab, dx, ed_gu_rt4, d_eh_rt4, 1, nullptr);
      Dims ed_dn{};
      ed_dn.H = nr, ed_dn.ff = 256, ed_dn.n_used = 1, ed_dn.n_expert = 1;
      launch_expert_down(ftype, d_ehdr, d_ecp, 0, rb, dx, ed_dn, d_edn1, 1, nullptr);
      launch_expert_down_rt(ftype, d_ehdr, d_ecp, 0, rb, dx, ed_dn, d_edn2, 1, nullptr);
      Dims ed_dn_rt2 = ed_dn;
      ed_dn_rt2.ff = 64;
      launch_expert_down_rt(ftype, d_ehdr, d_ecp, 0, rb, dx, ed_dn_rt2, d_edn_rt2, 1, nullptr);
      VX_CK(cudaGetLastError());
      std::vector<float> eh1(8), eh2(8), eh_rt4(8), edn1(nr), edn2(nr), edn_rt2(nr);
      VX_CK(cudaMemcpy(eh1.data(), d_eh1, 8 * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(eh2.data(), d_eh2, 8 * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(eh_rt4.data(), d_eh_rt4, 8 * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(edn1.data(), d_edn1, nr * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(edn2.data(), d_edn2, nr * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(edn_rt2.data(), d_edn_rt2, nr * 4, cudaMemcpyDeviceToHost));
      double worst_exp = 0;
      size_t exp_inv = 0;
      for (int o = 0; o < 8; ++o) {
        exp_inv += std::memcmp(&eh1[o], &eh2[o], 4) != 0;
        double g256 = 0, u256 = 0;
        for (int i = 0; i < 256; ++i) {
          g256 += static_cast<double>(c[static_cast<size_t>(o) * ncols + i]) * x[i];
          u256 += static_cast<double>(c[static_cast<size_t>(o + 8) * ncols + i]) * x[i];
        }
        const double h256 = (g256 / (1.0 + std::exp(-g256))) * u256;
        worst_exp = std::max(worst_exp, std::fabs(eh_rt4[o] - h256) / (std::fabs(h256) + 1e-3));
      }
      for (int o = 0; o < nr; ++o) {
        exp_inv += std::memcmp(&edn1[o], &edn2[o], 4) != 0;
        double s256 = 0, sa256 = 0, s64 = 0, sa64 = 0;
        for (int i = 0; i < 256; ++i) {
          const double p = static_cast<double>(c[static_cast<size_t>(o) * ncols + i]) * x[i];
          s256 += p, sa256 += std::fabs(p);
          if (i < 64) s64 += p, sa64 += std::fabs(p);
        }
        worst_exp = std::max(worst_exp, std::fabs(edn2[o] - s256) / (sa256 > 0 ? sa256 : 1.0));
        worst_exp = std::max(worst_exp, std::fabs(edn_rt2[o] - s64) / (sa64 > 0 ? sa64 : 1.0));
      }
      cudaFree(d_ehdr), cudaFree(d_ecp), cudaFree(d_eh1), cudaFree(d_eh2), cudaFree(d_eh_rt4);
      cudaFree(d_edn1), cudaFree(d_edn2), cudaFree(d_edn_rt2);

      // pf_launch Tensor Core tile + PF_OUT_FX check (2 tiles covering R=3 rows)
      PfTile h_tiles[2] = {{reinterpret_cast<uint64_t>(dw), 0, 2}, {reinterpret_cast<uint64_t>(dw), 2, 1}};
      int32_t h_order[3] = {0, 1, 2}, h_ntiles = 2;
      float h_wts[3] = {0.5f, 0.25f, 0.75f};
      PfTile* d_tiles = nullptr;
      int32_t *d_order = nullptr, *d_ntiles = nullptr;
      float *d_wts = nullptr, *dpfy_tile = nullptr;
      unsigned long long* d_yfx = nullptr;
      VX_CK(cudaMalloc(&d_tiles, sizeof(h_tiles)));
      VX_CK(cudaMalloc(&d_order, sizeof(h_order)));
      VX_CK(cudaMalloc(&d_ntiles, sizeof(int32_t)));
      VX_CK(cudaMalloc(&d_wts, sizeof(h_wts)));
      VX_CK(cudaMalloc(&dpfy_tile, static_cast<size_t>(R) * nr * 4));
      VX_CK(cudaMalloc(&d_yfx, static_cast<size_t>(R) * nr * sizeof(unsigned long long)));
      VX_CK(cudaMemset(d_yfx, 0, static_cast<size_t>(R) * nr * sizeof(unsigned long long)));
      VX_CK(cudaMemcpy(d_tiles, h_tiles, sizeof(h_tiles), cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_order, h_order, sizeof(h_order), cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_ntiles, &h_ntiles, sizeof(int32_t), cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_wts, h_wts, sizeof(h_wts), cudaMemcpyHostToDevice));
      PfGemmArgs pfa_t = pfa;
      pfa_t.tiles = d_tiles, pfa_t.n_tiles = d_ntiles, pfa_t.order = d_order;
      pfa_t.pos_x = 1, pfa_t.pos_o = 1, pfa_t.y = dpfy_tile;
      pf_launch(static_cast<uint32_t>(ftype), pfa_t, dim3(1, 2), nullptr);
      PfGemmArgs pfa_fx = pfa_t;
      pfa_fx.mode = PF_OUT_FX, pfa_fx.yfx = d_yfx, pfa_fx.wts = d_wts;
      pfa_fx.pos_x = 0, pfa_fx.pos_o = 0, pfa_fx.x_div = 1, pfa_fx.o_div = 1;
      pf_launch(static_cast<uint32_t>(ftype), pfa_fx, dim3(1, 2), nullptr);
      VX_CK(cudaGetLastError());
      std::vector<float> ypf_tile(static_cast<size_t>(R) * nr);
      std::vector<unsigned long long> yfx_host(static_cast<size_t>(R) * nr);
      VX_CK(cudaMemcpy(ypf_tile.data(), dpfy_tile, ypf_tile.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(yfx_host.data(), d_yfx, yfx_host.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < ypf.size(); ++i) exp_inv += std::memcmp(&ypf[i], &ypf_tile[i], 4) != 0;
      double worst_fx = 0;
      for (int r = 0; r < R; ++r) {
        for (int o = 0; o < nr; ++o) {
          const size_t idx = static_cast<size_t>(r) * nr + o;
          const double got_fx = static_cast<double>(static_cast<long long>(yfx_host[idx])) / 68719476736.0;
          const double ref_fx = static_cast<double>(ypf[idx]) * h_wts[r];
          worst_fx = std::max(worst_fx, std::fabs(got_fx - ref_fx) / (std::fabs(ref_fx) + 1e-3));
        }
      }
      cudaFree(d_tiles), cudaFree(d_order), cudaFree(d_ntiles), cudaFree(d_wts), cudaFree(dpfy_tile), cudaFree(d_yfx);

      double worst1 = 0, worst2 = 0, worst_pf = 0, worst_gu2 = 0, worst_dn2 = 0, worst_dn4 = 0;
      size_t inv = 0;
      for (int r = 0; r < R; ++r)
        for (int o = 0; o < nr; ++o) {
          double s = 0, sa = 0;
          for (int i = 0; i < ncols; ++i) {
            const double p = static_cast<double>(c[static_cast<size_t>(o) * ncols + i]) * x[static_cast<size_t>(r) * ncols + i];
            s += p;
            sa += std::fabs(p);
          }
          const double den = sa > 0 ? sa : 1.0;
          worst1 = std::max(worst1, std::fabs(y3[static_cast<size_t>(r) * nr + o] - s) / den);
          if (has_gv2) worst2 = std::max(worst2, std::fabs(y2[static_cast<size_t>(r) * nr + o] - s) / den);
          worst_pf = std::max(worst_pf, std::fabs(ypf[static_cast<size_t>(r) * nr + o] - s) / den);
        }
      for (int o = 0; o < nr; ++o) {
        inv += std::memcmp(&y1[o], &y3[o], 4) != 0;
        if (has_gv2) inv += std::memcmp(&y2_1[o], &y2[o], 4) != 0;
      }
      run_dense2_expert_checks(ftype, dw, rb, c, worst_gu2, worst_dn2, worst_dn4, exp_inv);
      const double worst_dense2 = std::max({worst2, worst_gu2, worst_dn2, worst_dn4});
      ck.line(worst1 < 1e-5 && worst_dense2 < 1e-5 && worst_pf < 2e-6 && worst_exp < 2e-4 && worst_fx < 1e-5 && inv == 0 && exp_inv == 0,
              std::format("gemv/pf {:8} {:>6} cols, {} rows x R {}: err gemv {:.2e}, dense2 {:.2e}, pf_gemm {:.2e}, exp_rt {:.2e}, pf_fx {:.2e}, bit diffs {}/{}",
                          ggml_type_name(static_cast<uint32_t>(ftype)), ncols, nr, R, worst1, worst_dense2, worst_pf, worst_exp, worst_fx, inv, exp_inv));
      if (ftype >= T_FITQ_T2 && ftype <= T_FITQ_T5) {
        // Also verify FITQ pf_hi (HILO=false) and FITQ dense dp4a (rel-L2 + R=1 vs R=3 bit invariance)
        pfa.hilo = 0;
        pf_launch(static_cast<uint32_t>(ftype), pfa, dim3(1, 1), nullptr);
        VX_CK(cudaGetLastError());
        std::vector<float> ypf_hi(static_cast<size_t>(R) * nr);
        VX_CK(cudaMemcpy(ypf_hi.data(), dpfy, ypf_hi.size() * 4, cudaMemcpyDeviceToHost));
        double worst_pfhi = 0.0;
        for (int r = 0; r < R; ++r) {
          for (int o = 0; o < nr; ++o) {
            double s = 0, sa = 0;
            for (int i = 0; i < ncols; ++i) {
              const double p = static_cast<double>(c[static_cast<size_t>(o) * ncols + i]) * x[static_cast<size_t>(r) * ncols + i];
              s += p;
              sa += std::fabs(p);
            }
            const double den = sa > 0 ? sa : 1.0;
            worst_pfhi = std::max(worst_pfhi, std::fabs(ypf_hi[static_cast<size_t>(r) * nr + o] - s) / den);
          }
        }
        double dp4a_rel = 0.0;
        size_t dp4a_inv = 0;
        if (has_gv2 && kern::fitq_k::dense_dp4a_enabled()) {
          a.seg[0].y = dy2;
          a.rows = R;
          dense::launch_gemv2(ftype, a, R, nullptr);
          a.seg[0].y = d_gv2_y1;
          a.rows = 1;
          dense::launch_gemv2(ftype, a, 1, nullptr);
          VX_CK(cudaGetLastError());
          VX_CK(cudaMemcpy(y2.data(), dy2, y2.size() * 4, cudaMemcpyDeviceToHost));
          VX_CK(cudaMemcpy(y2_1.data(), d_gv2_y1, y2_1.size() * 4, cudaMemcpyDeviceToHost));
          double sq_e = 0.0, sq_r = 0.0;
          for (int r = 0; r < R; ++r) {
            for (int o = 0; o < nr; ++o) {
              double s = 0;
              for (int i = 0; i < ncols; ++i)
                s += static_cast<double>(c[static_cast<size_t>(o) * ncols + i]) * x[static_cast<size_t>(r) * ncols + i];
              const double dv = static_cast<double>(y2[static_cast<size_t>(r) * nr + o]) - s;
              sq_e += dv * dv;
              sq_r += s * s;
            }
          }
          dp4a_rel = std::sqrt(sq_e / std::max(sq_r, 1e-12));
          for (int o = 0; o < nr; ++o) dp4a_inv += std::memcmp(&y2_1[o], &y2[o], 4) != 0;
        }
        ck.line(worst_pfhi < 5e-3 && dp4a_rel < 2e-2 && dp4a_inv == 0,
                std::format("fitq-aux {:8} pf_hi {:.2e}, dense2-dp4a rel-L2 {:.2e}, dp4a bit diffs {}",
                            ggml_type_name(static_cast<uint32_t>(ftype)), worst_pfhi, dp4a_rel, dp4a_inv));
      }
      cudaFree(dw);
    }
    cudaFree(d_ehdr1_sh), cudaFree(d_ehdr3_sh), cudaFree(d_ecp_sh);
    cudaFree(d_gu_h1), cudaFree(d_gu_h3), cudaFree(d_dn_y1), cudaFree(d_dn_y3), cudaFree(d_gv2_y1);
    cudaFree(dx), cudaFree(dy1), cudaFree(dy3), cudaFree(dy2), cudaFree(dpfy), cudaFree(dout);
    cudaFree(d_xh), cudaFree(d_xl), cudaFree(d_xs), cudaFree(d_xsum);
  }
  // FITQ (58-63) hc3 grouped dp4a routed-expert check (gate/up + fused SwiGLU+FWHT128+INT8 + down) on H=2560, ff=640
  {
    const int n_embd = 2560, n_ff = 640, R = 4, n_used = 2, cells = R * n_used;
    Dims fd{};
    fd.H = n_embd;
    fd.ff = n_ff;
    fd.n_expert = 2;
    fd.n_used = n_used;
    std::mt19937 frng(0xF1701234u);
    std::normal_distribution<float> fnd(0.0f, 0.4f);
    std::vector<float> hx(static_cast<size_t>(R) * n_embd);
    for (float& v : hx) v = fnd(frng);
    float* dx = dev_copy(hx.data(), hx.size() * sizeof(float));
    float* dhbuf = nullptr;
    float* ddbuf = nullptr;
    VX_CK(cudaMalloc(&dhbuf, static_cast<size_t>(cells) * n_ff * sizeof(float)));
    VX_CK(cudaMalloc(&ddbuf, static_cast<size_t>(cells) * n_embd * sizeof(float)));
    exec::WindowHeader hhdr{R, R, static_cast<uint32_t>(R), 0};
    exec::WindowHeader* dhdr = dev_copy(&hhdr, sizeof(hhdr));
    std::vector<void*> sc_allocs;
    auto sc_alloc = [&](size_t bytes) -> void* {
      void* p = nullptr;
      VX_CK(cudaMalloc(&p, bytes));
      sc_allocs.push_back(p);
      return p;
    };
    const hc3::Scratch sc = hc3::make_scratch(sc_alloc, R, fd);
    for (int ftype : {static_cast<int>(T_FITQ_T2), static_cast<int>(T_FITQ_T2P5), static_cast<int>(T_FITQ_T3),
                      static_cast<int>(T_FITQ_T3P5), static_cast<int>(T_FITQ_T4), static_cast<int>(T_FITQ_T5)}) {
      const int64_t gu_rb = static_cast<int64_t>(*ggml_tensor_bytes(static_cast<uint32_t>(ftype), n_embd));
      const int64_t dn_rb = static_cast<int64_t>(*ggml_tensor_bytes(static_cast<uint32_t>(ftype), n_ff));
      const int64_t slab = static_cast<int64_t>(n_ff) * gu_rb;
      const int64_t dn_slab = static_cast<int64_t>(n_embd) * dn_rb;
      const int64_t blob_bytes = 2 * slab + dn_slab;
      std::vector<uint8_t> blob0(static_cast<size_t>(blob_bytes)), blob1(static_cast<size_t>(blob_bytes));
      auto fill_blob = [&](std::vector<uint8_t>& b, uint32_t salt) {
        for (size_t i = 0; i < b.size(); ++i) b[i] = static_cast<uint8_t>((frng() + salt) & 0xffu);
        const auto info = ggml_type_info(static_cast<uint32_t>(ftype));
        const size_t bb = info->block_bytes;
        for (size_t off = 0; off < b.size(); off += bb) {
          const uint16_t hfq = static_cast<uint16_t>(0x2000u + ((off / bb + salt) & 0x01ffu));
          b[off + 0] = static_cast<uint8_t>(hfq & 0xffu);
          b[off + 1] = static_cast<uint8_t>(hfq >> 8);
        }
      };
      fill_blob(blob0, 11u);
      fill_blob(blob1, 37u);
      uint8_t* dblob0 = dev_copy(blob0.data(), blob0.size());
      uint8_t* dblob1 = dev_copy(blob1.data(), blob1.size());
      uint64_t hcp[8];
      for (int c = 0; c < cells; ++c)
        hcp[c] = reinterpret_cast<uint64_t>(((c % n_used) == 0) ? dblob0 : dblob1);
      uint64_t* dcp = dev_copy(hcp, sizeof(hcp));
      VX_CK(cudaMemset(ddbuf, 0, static_cast<size_t>(cells) * n_embd * sizeof(float)));
      hc3::launch(ftype, ftype, dhdr, dcp, slab, dn_rb, dx, fd, dhbuf, ddbuf, cells, sc, nullptr, -1, true, false, nullptr);
      VX_CK(cudaGetLastError());
      std::vector<float> got(static_cast<size_t>(cells) * n_embd);
      VX_CK(cudaMemcpy(got.data(), ddbuf, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
      // CPU FP64 reference on exact unrotated weights for cell 0 (blob0) and cell 5 (blob1)
      double max_rel = 0.0;
      for (int c : {0, 5}) {
        const int r = c / n_used;
        const auto& b = ((c % n_used) == 0) ? blob0 : blob1;
        std::vector<float> href(n_ff), wg(n_embd), wu(n_embd), wd(n_ff);
        for (int j = 0; j < n_ff; ++j) {
          quant::dequant_row(static_cast<uint32_t>(ftype), b.data() + j * gu_rb, wg.data(), n_embd);
          quant::dequant_row(static_cast<uint32_t>(ftype), b.data() + slab + j * gu_rb, wu.data(), n_embd);
          double dg = 0.0, du = 0.0;
          for (int k = 0; k < n_embd; ++k) {
            const double xv = hx[static_cast<size_t>(r) * n_embd + k];
            dg += static_cast<double>(wg[k]) * xv;
            du += static_cast<double>(wu[k]) * xv;
          }
          href[j] = static_cast<float>((dg / (1.0 + std::exp(-dg))) * du);
        }
        double sum_sq_err = 0.0, sum_sq_ref = 0.0;
        for (int o = 0; o < n_embd; ++o) {
          quant::dequant_row(static_cast<uint32_t>(ftype), b.data() + 2 * slab + o * dn_rb, wd.data(), n_ff);
          double dd = 0.0;
          for (int j = 0; j < n_ff; ++j) dd += static_cast<double>(wd[j]) * static_cast<double>(href[j]);
          const double diff_v = static_cast<double>(got[static_cast<size_t>(c) * n_embd + o]) - dd;
          sum_sq_err += diff_v * diff_v;
          sum_sq_ref += dd * dd;
        }
        const double rel_l2 = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12));
        max_rel = std::max(max_rel, rel_l2);
      }
      // Also verify nc==1 fast path (R=1, n_used=2 -> 2 distinct expert groups with nc=1 each)
      exec::WindowHeader hhdr1{1, 1, 1, 0};
      exec::WindowHeader* dhdr1 = dev_copy(&hhdr1, sizeof(hhdr1));
      VX_CK(cudaMemset(ddbuf, 0, static_cast<size_t>(n_used) * n_embd * sizeof(float)));
      hc3::launch(ftype, ftype, dhdr1, dcp, slab, dn_rb, dx, fd, dhbuf, ddbuf, n_used, sc, nullptr, -1, true, false, nullptr);
      VX_CK(cudaGetLastError());
      std::vector<float> got1(static_cast<size_t>(n_used) * n_embd);
      VX_CK(cudaMemcpy(got1.data(), ddbuf, got1.size() * sizeof(float), cudaMemcpyDeviceToHost));
      double max_rel_nc1 = 0.0;
      for (int c = 0; c < n_used; ++c) {
        const auto& b = (c == 0) ? blob0 : blob1;
        std::vector<float> href(n_ff), wg(n_embd), wu(n_embd), wd(n_ff);
        for (int j = 0; j < n_ff; ++j) {
          quant::dequant_row(static_cast<uint32_t>(ftype), b.data() + j * gu_rb, wg.data(), n_embd);
          quant::dequant_row(static_cast<uint32_t>(ftype), b.data() + slab + j * gu_rb, wu.data(), n_embd);
          double dg = 0.0, du = 0.0;
          for (int k = 0; k < n_embd; ++k) {
            const double xv = hx[k];
            dg += static_cast<double>(wg[k]) * xv;
            du += static_cast<double>(wu[k]) * xv;
          }
          href[j] = static_cast<float>((dg / (1.0 + std::exp(-dg))) * du);
        }
        double sum_sq_err = 0.0, sum_sq_ref = 0.0;
        for (int o = 0; o < n_embd; ++o) {
          quant::dequant_row(static_cast<uint32_t>(ftype), b.data() + 2 * slab + o * dn_rb, wd.data(), n_ff);
          double dd = 0.0;
          for (int j = 0; j < n_ff; ++j) dd += static_cast<double>(wd[j]) * static_cast<double>(href[j]);
          const double diff_v = static_cast<double>(got1[static_cast<size_t>(c) * n_embd + o]) - dd;
          sum_sq_err += diff_v * diff_v;
          sum_sq_ref += dd * dd;
        }
        max_rel_nc1 = std::max(max_rel_nc1, std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12)));
      }
      cudaFree(dhdr1);
      ck.line(max_rel < 2.5e-2 && max_rel_nc1 < 2.5e-2,
              std::format("hc3-fitq {:8} H=2560 ff=640 grouped dp4a rel-L2 nc=4 {:.4e}, nc=1 {:.4e}",
                          ggml_type_name(static_cast<uint32_t>(ftype)), max_rel, max_rel_nc1));
      cudaFree(dblob0);
      cudaFree(dblob1);
      cudaFree(dcp);
    }
    for (void* p : sc_allocs) cudaFree(p);
    cudaFree(dx);
    cudaFree(dhbuf);
    cudaFree(ddbuf);
    cudaFree(dhdr);
  }
  // FITQ (58-63) Ampere sm_80+ native INT8 TC (mma.m16n8k32.s32.u8.s8.s32) parity check vs dp4a across nc=8, nc=5, nc=1
  {
    int cur_dev = 0, cc_maj = 7, cc_min = 0;
    (void)cudaGetDevice(&cur_dev);
    (void)cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, cur_dev);
    (void)cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, cur_dev);
    const int cur_cc = cc_maj * 10 + cc_min;
    if (cur_cc >= 80 && fitq_k::compiled_fitq_imma_sm80(cur_dev)) {
      const int n_embd = 2560, n_ff = 640, Rmax = 8, n_used = 2, max_cells = Rmax * n_used;
      Dims fd{};
      fd.H = n_embd;
      fd.ff = n_ff;
      fd.n_expert = 2;
      fd.n_used = n_used;
      std::mt19937 frng(0xF1708086u);
      std::normal_distribution<float> fnd(0.0f, 0.4f);
      std::vector<float> hx(static_cast<size_t>(Rmax) * n_embd);
      for (float& v : hx) v = fnd(frng);
      float* dx = dev_copy(hx.data(), hx.size() * sizeof(float));
      float* dref = nullptr;
      float* dim = nullptr;
      VX_CK(cudaMalloc(&dref, static_cast<size_t>(max_cells) * n_embd * sizeof(float)));
      VX_CK(cudaMalloc(&dim, static_cast<size_t>(max_cells) * n_embd * sizeof(float)));
      std::vector<void*> sc_allocs;
      auto sc_alloc = [&](size_t bytes) -> void* {
        void* p = nullptr;
        VX_CK(cudaMalloc(&p, bytes));
        sc_allocs.push_back(p);
        return p;
      };
      const hc3::Scratch sc = hc3::make_scratch(sc_alloc, Rmax, fd);
      const hc3::Groups* G = sc.groups;

      auto run_fitq_pair = [&](int ftype, int Rcur, uint64_t* dcp, int64_t slab, int64_t gu_rb, int64_t dn_rb,
                               double* out_fused_err) -> double {
        const int cells = Rcur * n_used;
        exec::WindowHeader hhdr{Rcur, Rcur, static_cast<uint32_t>(Rcur), 0};
        exec::WindowHeader* dhdr = dev_copy(&hhdr, sizeof(hhdr));
        hc3::prep_kernel<<<1, 256>>>(dhdr, dcp, cells, n_used, sc.groups, dx, 0, sc.xq, nullptr);
        const unsigned qblks = static_cast<unsigned>((static_cast<int64_t>(Rcur) * (n_embd / 128) + 7) / 8);
        fitq_k::fitq_hc3_quant_x_kernel<<<qblks, 256>>>(dhdr, dx, n_embd, Rcur,
                                                        reinterpret_cast<fitq_k::FitqAct128*>(sc.xq));
        const auto* xq = reinterpret_cast<const fitq_k::FitqAct128*>(sc.xq);
        auto* hq = reinterpret_cast<fitq_k::FitqAct128*>(sc.hq);
        VX_CK(cudaMemset(dref, 0, static_cast<size_t>(cells) * n_embd * sizeof(float)));
        VX_CK(cudaMemset(dim, 0, static_cast<size_t>(cells) * n_embd * sizeof(float)));
        auto rel_l2_vec = [](const std::vector<float>& a, const std::vector<float>& b) {
          double sq_e = 0.0, sq_r = 0.0;
          for (size_t i = 0; i < a.size(); ++i) {
            const double d_v = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            sq_e += d_v * d_v;
            sq_r += static_cast<double>(b[i]) * static_cast<double>(b[i]);
          }
          return std::sqrt(sq_e / std::max(sq_r, 1e-12));
        };
        const size_t gu_elems = static_cast<size_t>(cells) * n_ff;
        const size_t dn_elems = static_cast<size_t>(cells) * n_embd;
        std::vector<float> hg_ref(gu_elems), hu_ref(gu_elems), hg_im(gu_elems), hu_im(gu_elems);
        std::vector<float> href_v(dn_elems), him_v(dn_elems);

        // 1. Reference dp4a gulop + swiglu INT8 quant -> shared hq + dp4a exp_down
        // 2. IMMA exp_down on the SAME hq (avoids discontinuous 1-ULP INT8 rounding flip across stages)
        // 3. IMMA gulop directly vs dp4a gate/up
        switch (ftype) {
#define XFI(T)                                                                                                          \
  case T:                                                                                                               \
    fitq_k::fitq_hc3_gulop_kernel<T><<<16, 256>>>(G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, xq, slab, gu_rb, \
                                                  n_ff, n_embd, sc.gate, sc.up);                                        \
    VX_CK(cudaMemcpy(hg_ref.data(), sc.gate, gu_elems * sizeof(float), cudaMemcpyDeviceToHost));                        \
    VX_CK(cudaMemcpy(hu_ref.data(), sc.up, gu_elems * sizeof(float), cudaMemcpyDeviceToHost));                          \
    fitq_k::fitq_hc3_swiglu_entries_kernel<<<static_cast<unsigned>(cells), 256>>>(sc.gate, sc.up, G->grp_start,         \
                                                                                  &G->n_groups, n_ff, hq);              \
    fitq_k::fitq_hc3_exp_down_kernel<T><<<dim3(static_cast<unsigned>((n_embd + 7) / 8), 4), 256>>>(                     \
        G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, hq, 2 * slab, dn_rb, n_ff, n_embd, dref);                   \
    fitq_k::fitq_hc3_exp_down_imma16832_kernel<T><<<dim3(static_cast<unsigned>((n_embd + 63) / 64), 4), 128>>>(         \
        G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, hq, 2 * slab, dn_rb, n_ff, n_embd, dim);                    \
    VX_CK(cudaMemset(sc.gate, 0, gu_elems * sizeof(float)));                                                            \
    VX_CK(cudaMemset(sc.up, 0, gu_elems * sizeof(float)));                                                              \
    fitq_k::fitq_hc3_gulop_imma16832_kernel<T><<<16, 128>>>(G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, xq,     \
                                                            slab, gu_rb, n_ff, n_embd, sc.gate, sc.up);                 \
    break;
          XFI(T_FITQ_T2) XFI(T_FITQ_T2P5) XFI(T_FITQ_T3) XFI(T_FITQ_T3P5) XFI(T_FITQ_T4) XFI(T_FITQ_T5)
#undef XFI
          default: break;
        }
        VX_CK(cudaGetLastError());
        VX_CK(cudaMemcpy(href_v.data(), dref, dn_elems * sizeof(float), cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(him_v.data(), dim, dn_elems * sizeof(float), cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hg_im.data(), sc.gate, gu_elems * sizeof(float), cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hu_im.data(), sc.up, gu_elems * sizeof(float), cudaMemcpyDeviceToHost));
        const double im_err = std::max({rel_l2_vec(hg_im, hg_ref), rel_l2_vec(hu_im, hu_ref), rel_l2_vec(him_v, href_v)});
        if (out_fused_err) {
          VX_CK(cudaMemset(dim, 0, static_cast<size_t>(cells) * n_embd * sizeof(float)));
          auto* hq_sc = reinterpret_cast<fitq_k::FitqAct128*>(sc.hq);
          switch (ftype) {
#define XFAF(T)                                                                                                         \
  case T: {                                                                                                             \
    const bool hq_ready = fitq_k::launch_fitq_ampere_gu_swiglu<T>(                                                      \
        4, Rcur, nullptr, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, xq,                                       \
        slab, gu_rb, n_ff, n_embd, sc.gate, cells, hq_sc);                                                              \
    fitq_k::launch_fitq_ampere_down_fused<T>(4, nullptr, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, sc.gate,   \
                                             2 * slab, dn_rb, n_ff, n_embd, dim,                                        \
                                             Rcur, cells, hq_sc, hq_ready);                                             \
    break;                                                                                                              \
  }
            XFAF(T_FITQ_T2) XFAF(T_FITQ_T2P5) XFAF(T_FITQ_T3) XFAF(T_FITQ_T3P5) XFAF(T_FITQ_T4) XFAF(T_FITQ_T5)
#undef XFAF
            default: break;
          }
          VX_CK(cudaGetLastError());
          VX_CK(cudaMemcpy(him_v.data(), dim, him_v.size() * sizeof(float), cudaMemcpyDeviceToHost));
          *out_fused_err = rel_l2_vec(him_v, href_v);
        }
        cudaFree(dhdr);
        return im_err;
      };

      for (int ftype : {static_cast<int>(T_FITQ_T2), static_cast<int>(T_FITQ_T2P5), static_cast<int>(T_FITQ_T3),
                        static_cast<int>(T_FITQ_T3P5), static_cast<int>(T_FITQ_T4), static_cast<int>(T_FITQ_T5)}) {
        const int64_t gu_rb = static_cast<int64_t>(*ggml_tensor_bytes(static_cast<uint32_t>(ftype), n_embd));
        const int64_t dn_rb = static_cast<int64_t>(*ggml_tensor_bytes(static_cast<uint32_t>(ftype), n_ff));
        const int64_t slab = static_cast<int64_t>(n_ff) * gu_rb;
        const int64_t dn_slab = static_cast<int64_t>(n_embd) * dn_rb;
        const int64_t blob_bytes = 2 * slab + dn_slab;
        std::vector<uint8_t> blob0(static_cast<size_t>(blob_bytes)), blob1(static_cast<size_t>(blob_bytes));
        auto fill_blob = [&](std::vector<uint8_t>& b, uint32_t salt) {
          for (size_t i = 0; i < b.size(); ++i) b[i] = static_cast<uint8_t>((frng() + salt) & 0xffu);
          const auto info = ggml_type_info(static_cast<uint32_t>(ftype));
          const size_t bb = info->block_bytes;
          for (size_t off = 0; off < b.size(); off += bb) {
            const uint16_t hfq = static_cast<uint16_t>(0x2000u + ((off / bb + salt) & 0x01ffu));
            b[off + 0] = static_cast<uint8_t>(hfq & 0xffu);
            b[off + 1] = static_cast<uint8_t>(hfq >> 8);
          }
        };
        fill_blob(blob0, 17u);
        fill_blob(blob1, 53u);
        uint8_t* dblob0 = dev_copy(blob0.data(), blob0.size());
        uint8_t* dblob1 = dev_copy(blob1.data(), blob1.size());
        uint64_t hcp[16];
        for (int c = 0; c < max_cells; ++c)
          hcp[c] = reinterpret_cast<uint64_t>(((c % n_used) == 0) ? dblob0 : dblob1);
        uint64_t* dcp = dev_copy(hcp, sizeof(hcp));
        double f8 = 0.0, f5 = 0.0, f1 = 0.0;
        const double e8 = run_fitq_pair(ftype, 8, dcp, slab, gu_rb, dn_rb, &f8);
        const double e5 = run_fitq_pair(ftype, 5, dcp, slab, gu_rb, dn_rb, &f5);
        const double e1 = run_fitq_pair(ftype, 1, dcp, slab, gu_rb, dn_rb, &f1);
        ck.line(e8 < 1e-5 && e5 < 1e-5 && e1 < 1e-5 && f8 < 1e-5 && f5 < 1e-5 && f1 < 1e-5,
                std::format("hc3-fitq-ampere {:8} imma/cp.async-fused vs dp4a rel-L2 nc=8 {:.2e}/{:.2e}, nc=5 {:.2e}/{:.2e}, nc=1 {:.2e}/{:.2e}",
                            ggml_type_name(static_cast<uint32_t>(ftype)), e8, f8, e5, f5, e1, f1));
        cudaFree(dblob0);
        cudaFree(dblob1);
        cudaFree(dcp);
      }
      for (void* p : sc_allocs) cudaFree(p);
      cudaFree(dx);
      cudaFree(dref);
      cudaFree(dim);
    }
  }
  // Ampere sm_80+ native BF16 Tensor Core 2-limb hi+lo router+shg check (512+1 x 2560 and 256+1 x 2048, R=2,4,8,16)
  {
    std::mt19937 brng(0xBF168086u);
    std::normal_distribution<float> bnd(0.0f, 0.7f);
    struct Bf16Case {
      int n_exp;
      int K;
    };
    for (const Bf16Case bc : {Bf16Case{512, 2560}, Bf16Case{256, 2048}}) {
      const int M0 = bc.n_exp, M1 = 1, K = bc.K, Rmax = 16;
      std::vector<uint16_t> hw0(static_cast<size_t>(M0) * K), hw1(static_cast<size_t>(M1) * K);
      auto f32_to_bf16 = [](float v) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
      };
      for (uint16_t& w : hw0) w = f32_to_bf16(bnd(brng));
      for (uint16_t& w : hw1) w = f32_to_bf16(bnd(brng));
      std::vector<float> hx(static_cast<size_t>(Rmax) * K);
      for (float& v : hx) v = bnd(brng);
      uint16_t* dw0 = dev_copy(hw0.data(), hw0.size() * sizeof(uint16_t));
      uint16_t* dw1 = dev_copy(hw1.data(), hw1.size() * sizeof(uint16_t));
      float* dx = dev_copy(hx.data(), hx.size() * sizeof(float));
      float *dy0_ref = nullptr, *dy1_ref = nullptr, *dy0_tc = nullptr, *dy1_tc = nullptr;
      VX_CK(cudaMalloc(&dy0_ref, static_cast<size_t>(Rmax) * M0 * sizeof(float)));
      VX_CK(cudaMalloc(&dy1_ref, static_cast<size_t>(Rmax) * M1 * sizeof(float)));
      VX_CK(cudaMalloc(&dy0_tc, static_cast<size_t>(Rmax) * M0 * sizeof(float)));
      VX_CK(cudaMalloc(&dy1_tc, static_cast<size_t>(Rmax) * M1 * sizeof(float)));

      bool launched_any = false;
      double worst_rel = 0.0;
      for (int rc : {2, 4, 8, 16}) {
        exec::WindowHeader hh{rc, rc, static_cast<uint32_t>(rc), 0};
        exec::WindowHeader* dh = dev_copy(&hh, sizeof(hh));
        GemvArgs a{};
        a.hdr = dh;
        a.rows = rc;
        a.x = dx;
        a.ldx = K;
        a.ncols = K;
        a.total_rows = M0 + M1;
        a.nseg = 2;
        a.seg[0] = {reinterpret_cast<const uint8_t*>(dw0), static_cast<int64_t>(K) * 2, M0, dy0_tc, M0, EPI_NONE};
        a.seg[1] = {reinterpret_cast<const uint8_t*>(dw1), static_cast<int64_t>(K) * 2, M1, dy1_tc, M1, EPI_NONE};
        VX_CK(cudaMemset(dy0_tc, 0, static_cast<size_t>(rc) * M0 * sizeof(float)));
        VX_CK(cudaMemset(dy1_tc, 0, static_cast<size_t>(rc) * M1 * sizeof(float)));
        if (!engine_try_launch_router_bf16_tc(T_BF16, a, rc, nullptr)) {
          cudaFree(dh);
          break;
        }
        launched_any = true;
        // Reference via dense2 gemv2 in chunks of <= 8 rows
        for (int r0 = 0; r0 < rc; r0 += 8) {
          const int chunk = std::min(8, rc - r0);
          exec::WindowHeader hc{chunk, chunk, static_cast<uint32_t>(chunk), 0};
          exec::WindowHeader* dhc = dev_copy(&hc, sizeof(hc));
          GemvArgs ar = a;
          ar.hdr = dhc;
          ar.rows = chunk;
          ar.x = dx + static_cast<int64_t>(r0) * K;
          ar.seg[0].y = dy0_ref + static_cast<int64_t>(r0) * M0;
          ar.seg[1].y = dy1_ref + static_cast<int64_t>(r0) * M1;
          dense::launch_gemv2(T_BF16, ar, chunk, nullptr);
          cudaFree(dhc);
        }
        VX_CK(cudaGetLastError());
        std::vector<float> h0_r(static_cast<size_t>(rc) * M0), h0_t(static_cast<size_t>(rc) * M0);
        std::vector<float> h1_r(static_cast<size_t>(rc) * M1), h1_t(static_cast<size_t>(rc) * M1);
        VX_CK(cudaMemcpy(h0_r.data(), dy0_ref, h0_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(h0_t.data(), dy0_tc, h0_t.size() * sizeof(float), cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(h1_r.data(), dy1_ref, h1_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(h1_t.data(), dy1_tc, h1_t.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double se = 0.0, sr = 0.0;
        for (size_t i = 0; i < h0_r.size(); ++i) {
          const double dv = static_cast<double>(h0_t[i]) - static_cast<double>(h0_r[i]);
          se += dv * dv;
          sr += static_cast<double>(h0_r[i]) * static_cast<double>(h0_r[i]);
        }
        for (size_t i = 0; i < h1_r.size(); ++i) {
          const double dv = static_cast<double>(h1_t[i]) - static_cast<double>(h1_r[i]);
          se += dv * dv;
          sr += static_cast<double>(h1_r[i]) * static_cast<double>(h1_r[i]);
        }
        worst_rel = std::max(worst_rel, std::sqrt(se / std::max(sr, 1e-12)));
        cudaFree(dh);
      }
      if (launched_any) {
        ck.line(worst_rel < 5e-5,
                std::format("ampere-bf16-tc ({}+1)x{} R=2,4,8,16 2-limb hi+lo vs gemv2 rel-L2 {:.2e}",
                            M0, K, worst_rel));
      }
      cudaFree(dw0);
      cudaFree(dw1);
      cudaFree(dx);
      cudaFree(dy0_ref);
      cudaFree(dy1_ref);
      cudaFree(dy0_tc);
      cudaFree(dy1_tc);
    }
  }
  // Ampere sm_80+ native Fused HC Q8S parity check (H=2048 & H=2560, R=1,4,8,16, BF16 inject)
  {
    int hc_dev = 0, hc_cc_maj = 7;
    (void)cudaGetDevice(&hc_dev);
    (void)cudaDeviceGetAttribute(&hc_cc_maj, cudaDevAttrComputeCapabilityMajor, hc_dev);
    if (hc_cc_maj >= 8) {
    std::mt19937 qrng(0x8C085086u);
    std::normal_distribution<float> qnd(0.0f, 0.5f);
    auto f32_to_bf16_q = [](float v) -> uint16_t {
      uint32_t u = 0;
      std::memcpy(&u, &v, 4);
      u += 0x7FFFu + ((u >> 16) & 1u);
      return static_cast<uint16_t>(u >> 16);
    };
    auto fill_q8_mat = [&](std::vector<uint8_t>& buf, int nrows, int ncols) {
      const int nb = ncols / 32;
      const size_t rb = static_cast<size_t>(nb) * 34u;
      buf.assign(static_cast<size_t>(nrows) * rb, 0);
      for (int r = 0; r < nrows; ++r) {
        for (int b = 0; b < nb; ++b) {
          uint8_t* p = buf.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * 34u;
          const uint16_t d16 = static_cast<uint16_t>(0x2400u + ((r * 31 + b * 7) & 0x03ffu));
          p[0] = static_cast<uint8_t>(d16 & 0xffu);
          p[1] = static_cast<uint8_t>(d16 >> 8);
          for (int i = 0; i < 32; ++i)
            p[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(qrng() % 221u) - 110));
        }
      }
    };
    for (int H_hc : {2048, 2560}) {
      const int K_hc = 4 * H_hc, M_hc = H_hc / 8, Rmax = 16;
      const int64_t dn_rb = static_cast<int64_t>(K_hc / 32) * 34;
      const int64_t up_rb = static_cast<int64_t>(M_hc / 32) * 34;
      const int64_t up_q8s_rb = engine_kcheck_q8s_up_row_bytes(M_hc);
      const int64_t inj_rb = static_cast<int64_t>(K_hc) * 2;
      std::vector<uint8_t> h_dn, h_up, h_dn_q8s(static_cast<size_t>(M_hc) * static_cast<size_t>(dn_rb)),
          h_up_q8s(static_cast<size_t>(K_hc) * static_cast<size_t>(up_q8s_rb));
      fill_q8_mat(h_dn, M_hc, K_hc);
      fill_q8_mat(h_up, K_hc, M_hc);
      engine_kcheck_pack_hc_q8s(h_dn.data(), h_dn_q8s.data(), h_up.data(), h_up_q8s.data(), H_hc);
      std::vector<uint16_t> h_inj_w(static_cast<size_t>(4) * K_hc);
      for (uint16_t& w : h_inj_w) w = f32_to_bf16_q(0.25f * qnd(qrng));
      std::vector<float> h_norm(K_hc), h_hyper(static_cast<size_t>(Rmax) * K_hc);
      for (float& v : h_norm) v = 0.7f + 0.3f * std::fabs(qnd(qrng));
      for (float& v : h_hyper) v = qnd(qrng);

      uint8_t* d_dn = dev_copy(h_dn.data(), h_dn.size());
      uint8_t* d_up = dev_copy(h_up.data(), h_up.size());
      uint8_t* d_dn_q8s = dev_copy(h_dn_q8s.data(), h_dn_q8s.size());
      uint8_t* d_up_q8s = dev_copy(h_up_q8s.data(), h_up_q8s.size());
      uint8_t* d_inj_w = dev_copy(reinterpret_cast<const uint8_t*>(h_inj_w.data()), h_inj_w.size() * sizeof(uint16_t));
      float* d_norm = dev_copy(h_norm.data(), h_norm.size() * sizeof(float));
      float* d_hyper = dev_copy(h_hyper.data(), h_hyper.size() * sizeof(float));
      float *d_hyp4s = nullptr, *d_t320 = nullptr, *d_mw = nullptr;
      float *d_inj_q = nullptr, *d_mix_q = nullptr, *d_inj_r = nullptr, *d_mix_r = nullptr;
      VX_CK(cudaMalloc(&d_hyp4s, static_cast<size_t>(Rmax) * K_hc * sizeof(float)));
      VX_CK(cudaMalloc(&d_t320, static_cast<size_t>(Rmax) * M_hc * sizeof(float)));
      VX_CK(cudaMalloc(&d_mw, static_cast<size_t>(Rmax) * K_hc * sizeof(float)));
      VX_CK(cudaMalloc(&d_inj_q, static_cast<size_t>(Rmax) * 4 * sizeof(float)));
      VX_CK(cudaMalloc(&d_mix_q, static_cast<size_t>(Rmax) * H_hc * sizeof(float)));
      VX_CK(cudaMalloc(&d_inj_r, static_cast<size_t>(Rmax) * 4 * sizeof(float)));
      VX_CK(cudaMalloc(&d_mix_r, static_cast<size_t>(Rmax) * H_hc * sizeof(float)));

      Dims hd{};
      hd.H = H_hc;
      hd.HC = 4;
      hd.HCH = K_hc;
      hd.eps = 1e-6f;
      bool ran_any = false;
      double worst_mix = 0.0, worst_inj = 0.0;
      for (int rc : {1, 4, 8, 16}) {
        exec::WindowHeader hh{rc, rc, static_cast<uint32_t>(rc), 0};
        exec::WindowHeader* dh = dev_copy(&hh, sizeof(hh));
        VX_CK(cudaMemset(d_inj_q, 0, static_cast<size_t>(rc) * 4 * sizeof(float)));
        VX_CK(cudaMemset(d_mix_q, 0, static_cast<size_t>(rc) * H_hc * sizeof(float)));
        if (!engine_kcheck_launch_hc_q8s(dh, rc, H_hc, d_dn_q8s, d_up_q8s, d_inj_w, T_BF16, inj_rb, true,
                                         d_norm, hd.eps, d_hyper, d_hyp4s, d_t320, d_inj_q, d_mix_q, nullptr)) {
          cudaFree(dh);
          break;
        }
        ran_any = true;
        // Reference: hc_norm_kernel + dense2 FP32-unpack gemv2 (down EPI_SILU_DIV4, inj EPI_2SIGMOID_DIV4, up EPI_NONE) + hc_mix_kernel
        {
          dense::ScopedSm61Dp4aDisable ref_fp32_guard(true);
          hc_norm_kernel<<<dim3(4, static_cast<unsigned>(rc)), 256>>>(dh, d_hyper, d_norm, hd, d_hyp4s);
          for (int r0 = 0; r0 < rc; r0 += 8) {
            const int chunk = std::min(8, rc - r0);
            exec::WindowHeader hc{chunk, chunk, static_cast<uint32_t>(chunk), 0};
            exec::WindowHeader* dhc = dev_copy(&hc, sizeof(hc));
            GemvArgs ad{};
            ad.hdr = dhc;
            ad.rows = chunk;
            ad.x = d_hyp4s + static_cast<int64_t>(r0) * K_hc;
            ad.ldx = K_hc;
            ad.ncols = K_hc;
            ad.total_rows = M_hc;
            ad.nseg = 1;
            ad.seg[0] = {d_dn, dn_rb, M_hc, d_t320 + static_cast<int64_t>(r0) * M_hc, M_hc, EPI_SILU_DIV4};
            dense::launch_gemv2(T_Q8_0, ad, chunk, nullptr);
            GemvArgs ai{};
            ai.hdr = dhc;
            ai.rows = chunk;
            ai.x = d_hyp4s + static_cast<int64_t>(r0) * K_hc;
            ai.ldx = K_hc;
            ai.ncols = K_hc;
            ai.total_rows = 4;
            ai.nseg = 1;
            ai.seg[0] = {d_inj_w, inj_rb, 4, d_inj_r + static_cast<int64_t>(r0) * 4, 4, EPI_2SIGMOID_DIV4};
            dense::launch_gemv2(T_BF16, ai, chunk, nullptr);
            GemvArgs au{};
            au.hdr = dhc;
            au.rows = chunk;
            au.x = d_t320 + static_cast<int64_t>(r0) * M_hc;
            au.ldx = M_hc;
            au.ncols = M_hc;
            au.total_rows = K_hc;
            au.nseg = 1;
            au.seg[0] = {d_up, up_rb, K_hc, d_mw + static_cast<int64_t>(r0) * K_hc, K_hc, EPI_NONE};
            dense::launch_gemv2(T_Q8_0, au, chunk, nullptr);
            cudaFree(dhc);
          }
        }
        hc_mix_kernel<<<dim3(static_cast<unsigned>((H_hc + 255) / 256), static_cast<unsigned>(rc)), 256>>>(
            dh, d_mw, d_hyp4s, hd, d_mix_r);
        VX_CK(cudaGetLastError());
        std::vector<float> hmq(static_cast<size_t>(rc) * H_hc), hmr(static_cast<size_t>(rc) * H_hc);
        std::vector<float> hiq(static_cast<size_t>(rc) * 4), hir(static_cast<size_t>(rc) * 4);
        VX_CK(cudaMemcpy(hmq.data(), d_mix_q, hmq.size() * sizeof(float), cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hmr.data(), d_mix_r, hmr.size() * sizeof(float), cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hiq.data(), d_inj_q, hiq.size() * sizeof(float), cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hir.data(), d_inj_r, hir.size() * sizeof(float), cudaMemcpyDeviceToHost));
        auto rel2 = [](const std::vector<float>& a, const std::vector<float>& b) {
          double se = 0.0, sr = 0.0;
          for (size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            se += d * d;
            sr += static_cast<double>(b[i]) * static_cast<double>(b[i]);
          }
          return std::sqrt(se / std::max(sr, 1e-12));
        };
        worst_mix = std::max(worst_mix, rel2(hmq, hmr));
        worst_inj = std::max(worst_inj, rel2(hiq, hir));
        cudaFree(dh);
      }
      if (ran_any) {
        const char* env_hc1 = std::getenv("VX_HC_Q8S_1LIMB");
        const bool hc_hi1 = (env_hc1 && *env_hc1) ? (std::atoi(env_hc1) != 0) : vx::kern::dense::tc2_16816::hi_only_enabled();
        const double hc_lim = hc_hi1 ? 4.0e-3 : 2e-5;
        ck.line(worst_mix < hc_lim && worst_inj < 2e-5,
                std::format("ampere-hc-q8s{} H={} R=1,4,8,16 +BF16-inject vs gemv2 rel-L2 mix={:.2e} inj={:.2e}",
                            hc_hi1 ? " [1-limb]" : "", H_hc, worst_mix, worst_inj));
        // Round 5 cooperative HC mega-kernel parity check (R=1 vs gemv2 ref)
        exec::WindowHeader hh1{1, 1, 1u, 0};
        exec::WindowHeader* dh1 = dev_copy(&hh1, sizeof(hh1));
        VX_CK(cudaMemset(d_inj_q, 0, 4 * sizeof(float)));
        VX_CK(cudaMemset(d_mix_q, 0, static_cast<size_t>(H_hc) * sizeof(float)));
        if (engine_kcheck_r5_hc_mega(dh1, H_hc, d_dn_q8s, d_up_q8s, d_inj_w, T_BF16, inj_rb, true,
                                     d_norm, hd.eps, d_hyper, d_hyp4s, d_t320, d_inj_q, d_mix_q, nullptr)) {
          hc_norm_kernel<<<dim3(4, 1), 256>>>(dh1, d_hyper, d_norm, hd, d_hyp4s);
          GemvArgs ad{}; ad.hdr = dh1; ad.rows = 1; ad.x = d_hyp4s; ad.ldx = K_hc; ad.ncols = K_hc; ad.total_rows = M_hc; ad.nseg = 1;
          ad.seg[0] = {d_dn, dn_rb, M_hc, d_t320, M_hc, EPI_SILU_DIV4}; dense::launch_gemv2(T_Q8_0, ad, 1, nullptr);
          GemvArgs ai{}; ai.hdr = dh1; ai.rows = 1; ai.x = d_hyp4s; ai.ldx = K_hc; ai.ncols = K_hc; ai.total_rows = 4; ai.nseg = 1;
          ai.seg[0] = {d_inj_w, inj_rb, 4, d_inj_r, 4, EPI_2SIGMOID_DIV4}; dense::launch_gemv2(T_BF16, ai, 1, nullptr);
          GemvArgs au{}; au.hdr = dh1; au.rows = 1; au.x = d_t320; au.ldx = M_hc; au.ncols = M_hc; au.total_rows = K_hc; au.nseg = 1;
          au.seg[0] = {d_up, up_rb, K_hc, d_mw, K_hc, EPI_NONE}; dense::launch_gemv2(T_Q8_0, au, 1, nullptr);
          hc_mix_kernel<<<dim3(static_cast<unsigned>((H_hc + 255) / 256), 1), 256>>>(dh1, d_mw, d_hyp4s, hd, d_mix_r);
          VX_CK(cudaGetLastError());
          std::vector<float> hmq(static_cast<size_t>(H_hc)), hmr(static_cast<size_t>(H_hc)), hiq(4), hir(4);
          VX_CK(cudaMemcpy(hmq.data(), d_mix_q, hmq.size() * 4, cudaMemcpyDeviceToHost));
          VX_CK(cudaMemcpy(hmr.data(), d_mix_r, hmr.size() * 4, cudaMemcpyDeviceToHost));
          VX_CK(cudaMemcpy(hiq.data(), d_inj_q, 16, cudaMemcpyDeviceToHost));
          VX_CK(cudaMemcpy(hir.data(), d_inj_r, 16, cudaMemcpyDeviceToHost));
          auto rel2 = [](const std::vector<float>& a, const std::vector<float>& b) {
            double se = 0.0, sr = 0.0;
            for (size_t i = 0; i < a.size(); ++i) { const double d = double(a[i]) - double(b[i]); se += d * d; sr += double(b[i]) * double(b[i]); }
            return std::sqrt(se / std::max(sr, 1e-12));
          };
          const double em = rel2(hmq, hmr), ei = rel2(hiq, hir);
          // 2-limb 14-bit dp4a on harsh synthetic std(mw)~832 weights shifts sigmoid(mw) by ~2.5e-4 (matching VX_HC_Q8S_R1_DP4A=1).
          ck.line(em < 5e-4 && ei < 2e-5,
                  std::format("ampere-r5-hc-mega H={} R=1 vs gemv2 rel-L2 mix={:.2e} inj={:.2e}", H_hc, em, ei));
        }
        cudaFree(dh1);
      }
      cudaFree(d_dn); cudaFree(d_up); cudaFree(d_dn_q8s); cudaFree(d_up_q8s); cudaFree(d_inj_w);
      cudaFree(d_norm); cudaFree(d_hyper); cudaFree(d_hyp4s); cudaFree(d_t320); cudaFree(d_mw);
      cudaFree(d_inj_q); cudaFree(d_mix_q); cudaFree(d_inj_r); cudaFree(d_mix_r);
    }

    // Round 5 cooperative GDN + QSA (short & long ctx) + MoE+NextHC mega-kernel parity checks (sm_80+)
    {
      auto rel2_f = [](const std::vector<float>& a, const std::vector<float>& b) {
        double se = 0.0, sr = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
          const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
          se += d * d;
          sr += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return std::sqrt(se / std::max(sr, 1e-12));
      };
      auto fill_bf16_mat = [&](std::vector<uint8_t>& buf, int nrows, int ncols, float amp) {
        buf.resize(static_cast<size_t>(nrows) * static_cast<size_t>(ncols) * 2u);
        auto* p = reinterpret_cast<uint16_t*>(buf.data());
        for (size_t i = 0; i < buf.size() / 2u; ++i) p[i] = f32_to_bf16_q(amp * qnd(qrng));
      };
      auto make_f32_dev = [&](size_t n, float mean, float amp) {
        std::vector<float> v(n);
        for (float& x : v) x = mean + amp * qnd(qrng);
        return dev_copy(v.data(), n * sizeof(float));
      };
      auto alloc_zero_f = [](size_t n) {
        float* p = nullptr;
        VX_CK(cudaMalloc(&p, n * sizeof(float)));
        VX_CK(cudaMemset(p, 0, n * sizeof(float)));
        return p;
      };

      const int H = 2048, K_hc = 4 * H, M_hc = H / 8;
      const int64_t rb_q8_h = static_cast<int64_t>(H / 32) * 34;
      const int64_t rb_bf16_h = static_cast<int64_t>(H) * 2;
      exec::WindowHeader h1{1, 1, 1u, 0};
      exec::WindowHeader* d_h1 = dev_copy(&h1, sizeof(h1));

      // 1) GDN Mega parity (H=2048, k_heads=16, v_heads=32, kd=vd=128)
      {
        Dims gd{};
        gd.H = H; gd.HC = 4; gd.HCH = K_hc; gd.eps = 1e-6f;
        gd.k_heads = 16; gd.v_heads = 32; gd.kd = 128; gd.vd = 128;
        gd.conv_dim = 2 * gd.k_heads * gd.kd + gd.v_heads * gd.vd;
        const int64_t rb_q8_v = static_cast<int64_t>(gd.v_heads * gd.vd / 32) * 34;
        std::vector<uint8_t> h_wqkv, h_wz, h_wout, h_wa, h_wb;
        fill_q8_mat(h_wqkv, gd.conv_dim, H);
        fill_q8_mat(h_wz, gd.v_heads * gd.vd, H);
        fill_q8_mat(h_wout, H, gd.v_heads * gd.vd);
        fill_bf16_mat(h_wa, gd.v_heads, H, 0.2f);
        fill_bf16_mat(h_wb, gd.v_heads, H, 0.2f);
        uint8_t *d_wqkv = dev_copy(h_wqkv.data(), h_wqkv.size()), *d_wz = dev_copy(h_wz.data(), h_wz.size()),
                *d_wout = dev_copy(h_wout.data(), h_wout.size()), *d_wa = dev_copy(h_wa.data(), h_wa.size()),
                *d_wb = dev_copy(h_wb.data(), h_wb.size());
        float *d_convw = make_f32_dev(gd.conv_dim * 4, 0.f, 0.2f), *d_A = make_f32_dev(gd.v_heads, -1.f, 0.2f),
              *d_dt = make_f32_dev(gd.v_heads, 0.f, 0.3f), *d_sn = make_f32_dev(128, 1.f, 0.1f),
              *d_nw = make_f32_dev(K_hc, 1.f, 0.1f), *d_mixed = make_f32_dev(H, 0.f, 0.4f),
              *d_inj = make_f32_dev(4, 0.8f, 0.1f);
        std::vector<float> h_hyp0(K_hc), h_st0(static_cast<size_t>(gd.v_heads) * 128 * 128), h_cv0(3 * gd.conv_dim);
        for (float& x : h_hyp0) x = qnd(qrng);
        for (float& x : h_st0) x = 0.1f * qnd(qrng);
        for (float& x : h_cv0) x = 0.2f * qnd(qrng);
        float *d_hyp_r = dev_copy(h_hyp0.data(), h_hyp0.size() * 4), *d_hyp_m = dev_copy(h_hyp0.data(), h_hyp0.size() * 4);
        float *d_hyp4s = alloc_zero_f(K_hc), *d_qkv = alloc_zero_f(gd.conv_dim), *d_z = alloc_zero_f(gd.v_heads * gd.vd),
              *d_aa = alloc_zero_f(gd.v_heads), *d_ab = alloc_zero_f(gd.v_heads), *d_cout = alloc_zero_f(gd.conv_dim),
              *d_ob = alloc_zero_f(gd.v_heads * gd.vd), *d_ob2 = alloc_zero_f(gd.v_heads * gd.vd), *d_yb = alloc_zero_f(H);
        Pools Pr{}, Pm{};
        Pr.n_gdn = 1; Pm.n_gdn = 1;
        Pr.gdn_state = dev_copy(h_st0.data(), h_st0.size() * 4); Pm.gdn_state = dev_copy(h_st0.data(), h_st0.size() * 4);
        Pr.gdn_conv = dev_copy(h_cv0.data(), h_cv0.size() * 4);  Pm.gdn_conv = dev_copy(h_cv0.data(), h_cv0.size() * 4);
        exec::Row row0{0, 16, 0, 0}; exec::RequestSlot sl0{}; sl0.state = 0;
        exec::Row* d_row0 = dev_copy(&row0, sizeof(row0));
        exec::RequestSlot* d_sl0 = dev_copy(&sl0, sizeof(sl0));

        if (engine_kcheck_r5_gdn_mega(d_h1, d_row0, d_sl0, Pm, gd, T_BF16, d_mixed,
                                      d_wqkv, rb_q8_h, d_wz, rb_q8_h, d_wa, rb_bf16_h, d_wb, rb_bf16_h,
                                      d_convw, d_A, d_dt, d_sn, d_wout, rb_q8_v,
                                      d_qkv, d_z, d_aa, d_ab, d_cout, d_ob, d_ob2, d_inj, d_hyp_m, d_nw, d_hyp4s, nullptr)) {
          // Reference standard pipeline
          GemvArgs qa{}; qa.hdr = d_h1; qa.rows = 1; qa.x = d_mixed; qa.ldx = H; qa.ncols = H; qa.total_rows = gd.conv_dim; qa.nseg = 1;
          qa.seg[0] = {d_wqkv, rb_q8_h, gd.conv_dim, d_qkv, gd.conv_dim, EPI_NONE}; dense::launch_gemv2(T_Q8_0, qa, 1, nullptr);
          GemvArgs za{}; za.hdr = d_h1; za.rows = 1; za.x = d_mixed; za.ldx = H; za.ncols = H; za.total_rows = gd.v_heads * gd.vd; za.nseg = 1;
          za.seg[0] = {d_wz, rb_q8_h, gd.v_heads * gd.vd, d_z, gd.v_heads * gd.vd, EPI_NONE}; dense::launch_gemv2(T_Q8_0, za, 1, nullptr);
          GemvArgs aba{}; aba.hdr = d_h1; aba.rows = 1; aba.x = d_mixed; aba.ldx = H; aba.ncols = H; aba.total_rows = 2 * gd.v_heads; aba.nseg = 2;
          aba.seg[0] = {d_wa, rb_bf16_h, gd.v_heads, d_aa, gd.v_heads, EPI_NONE};
          aba.seg[1] = {d_wb, rb_bf16_h, gd.v_heads, d_ab, gd.v_heads, EPI_NONE}; dense::launch_gemv2(T_BF16, aba, 1, nullptr);
          gdn_conv_kernel<<<dim3(static_cast<unsigned>(gd.conv_dim / 128), 1), 128>>>(d_h1, d_row0, d_sl0, Pr, 0, d_qkv, d_convw, gd, d_cout);
          launch_gdn_step(1, d_h1, d_row0, d_sl0, Pr, 0, d_cout, d_aa, d_ab, d_A, d_dt, gd, d_ob, nullptr);
          gdn_out_norm_kernel<<<dim3(static_cast<unsigned>(gd.v_heads), 1), 128>>>(d_h1, d_ob, d_z, d_sn, gd, d_ob2);
          GemvArgs oa{}; oa.hdr = d_h1; oa.rows = 1; oa.x = d_ob2; oa.ldx = gd.v_heads * gd.vd; oa.ncols = gd.v_heads * gd.vd; oa.total_rows = H; oa.nseg = 1;
          oa.seg[0] = {d_wout, rb_q8_v, H, d_yb, H, EPI_NONE}; dense::launch_gemv2(T_Q8_0, oa, 1, nullptr);
          inject_kernel<<<dim3(static_cast<unsigned>((H + 255) / 256), 1), 256>>>(d_h1, d_yb, d_inj, gd, d_hyp_r);
          VX_CK(cudaGetLastError());
          std::vector<float> hm(K_hc), hr(K_hc);
          VX_CK(cudaMemcpy(hm.data(), d_hyp_m, K_hc * 4, cudaMemcpyDeviceToHost));
          VX_CK(cudaMemcpy(hr.data(), d_hyp_r, K_hc * 4, cudaMemcpyDeviceToHost));
          const double eg = rel2_f(hm, hr);
          ck.line(eg < 2e-5, std::format("ampere-r5-gdn-mega H=2048 R=1 vs 6-kernel ref rel-L2={:.2e}", eg));
        }
        cudaFree(d_wqkv); cudaFree(d_wz); cudaFree(d_wout); cudaFree(d_wa); cudaFree(d_wb);
        cudaFree(d_convw); cudaFree(d_A); cudaFree(d_dt); cudaFree(d_sn); cudaFree(d_nw); cudaFree(d_mixed); cudaFree(d_inj);
        cudaFree(d_hyp_r); cudaFree(d_hyp_m); cudaFree(d_hyp4s); cudaFree(d_qkv); cudaFree(d_z);
        cudaFree(d_aa); cudaFree(d_ab); cudaFree(d_cout); cudaFree(d_ob); cudaFree(d_ob2); cudaFree(d_yb);
        cudaFree(Pr.gdn_state); cudaFree(Pr.gdn_conv); cudaFree(Pm.gdn_state); cudaFree(Pm.gdn_conv);
        cudaFree(d_row0); cudaFree(d_sl0);
      }

      // 2) QSA Mega parity (short ctx pos=127 fast-skip AND long ctx pos=2500 radix-select!)
      {
        Dims qd{};
        qd.H = H; qd.HC = 4; qd.HCH = K_hc; qd.eps = 1e-6f;
        qd.q_heads = 16; qd.kv_heads = 2; qd.hd = 256; qd.rot = 64;
        qd.ix_heads = 4; qd.ix_dim = 128; qd.ix_ratio = 4; qd.ix_top_blocks = 512;
        qd.page = 16; qd.max_pages = 256; qd.max_blocks = 1024;
        const int qq = qd.q_heads * qd.hd;
        const int sel_stride = qd.ix_top_blocks * qd.ix_ratio + qd.ix_ratio;
        const int max_chunks = (sel_stride + dense::kQsaChunk - 1) / dense::kQsaChunk;
        const int64_t rb_q8_qq = static_cast<int64_t>(qq / 32) * 34;

        std::vector<uint8_t> h_wq, h_wk, h_wv, h_wiq, h_wik, h_wo;
        fill_q8_mat(h_wq, 2 * qq, H);
        fill_q8_mat(h_wk, qd.kv_heads * qd.hd, H);
        fill_q8_mat(h_wv, qd.kv_heads * qd.hd, H);
        fill_q8_mat(h_wiq, qd.ix_heads * qd.ix_dim, H);
        fill_q8_mat(h_wik, qd.ix_dim, H);
        fill_q8_mat(h_wo, H, qq);
        uint8_t *d_wq = dev_copy(h_wq.data(), h_wq.size()), *d_wk = dev_copy(h_wk.data(), h_wk.size()),
                *d_wv = dev_copy(h_wv.data(), h_wv.size()), *d_wiq = dev_copy(h_wiq.data(), h_wiq.size()),
                *d_wik = dev_copy(h_wik.data(), h_wik.size()), *d_wo = dev_copy(h_wo.data(), h_wo.size());
        float *d_qn = make_f32_dev(qd.hd, 1.f, 0.1f), *d_kn = make_f32_dev(qd.hd, 1.f, 0.1f),
              *d_iqn = make_f32_dev(qd.ix_dim, 1.f, 0.1f), *d_ikn = make_f32_dev(qd.ix_dim, 1.f, 0.1f),
              *d_mixed = make_f32_dev(H, 0.f, 0.4f), *d_inj = make_f32_dev(4, 0.8f, 0.1f),
              *d_nw = make_f32_dev(K_hc, 1.f, 0.1f);
        std::vector<float> h_invf(qd.rot / 2);
        for (int i = 0; i < qd.rot / 2; ++i) h_invf[i] = std::pow(10000.0f, -2.0f * i / qd.rot);
        float* d_invf = dev_copy(h_invf.data(), h_invf.size() * 4);

        const int n_pages = 200;
        std::vector<int32_t> h_bt(qd.max_pages);
        for (int i = 0; i < qd.max_pages; ++i) h_bt[i] = i % n_pages;
        int32_t* d_bt = dev_copy(h_bt.data(), h_bt.size() * 4);
        const size_t kv_elems = static_cast<size_t>(n_pages) * qd.page * qd.kv_heads * qd.hd;
        std::vector<uint16_t> h_kv0(kv_elems);
        for (uint16_t& x : h_kv0) x = __half_as_ushort(__float2half(0.25f * qnd(qrng)));
        const size_t pool_elems = static_cast<size_t>(n_pages) * (qd.page / 4) * qd.ix_dim;
        std::vector<float> h_pool0(pool_elems), h_rk0(4 * qd.ix_dim), h_hyp0(K_hc);
        for (float& x : h_pool0) x = 0.25f * qnd(qrng);
        for (float& x : h_rk0) x = 0.25f * qnd(qrng);
        for (float& x : h_hyp0) x = qnd(qrng);

        auto make_pool = [&]() {
          Pools P{};
          P.n_qsa = 1; P.n_pages_total = n_pages; P.kv_mode = KvMode::F16;
          P.block_table = d_bt;
          P.k = dev_copy(h_kv0.data(), h_kv0.size() * 2);
          P.v = dev_copy(h_kv0.data(), h_kv0.size() * 2);
          P.pooled = dev_copy(h_pool0.data(), h_pool0.size() * 4);
          P.raw_keys = dev_copy(h_rk0.data(), h_rk0.size() * 4);
          return P;
        };
        float *d_qg = alloc_zero_f(2 * qq), *d_kb = alloc_zero_f(qd.kv_heads * qd.hd), *d_vb = alloc_zero_f(qd.kv_heads * qd.hd),
              *d_iqb = alloc_zero_f(qd.ix_heads * qd.ix_dim), *d_rkb = alloc_zero_f(qd.ix_dim),
              *d_qo = alloc_zero_f(qq), *d_iqo = alloc_zero_f(qd.ix_heads * qd.ix_dim),
              *d_sc = alloc_zero_f(qd.max_blocks), *d_po = alloc_zero_f(qd.kv_heads * max_chunks * (qd.q_heads / qd.kv_heads) * qd.hd),
              *d_pml = alloc_zero_f(qd.kv_heads * max_chunks * (qd.q_heads / qd.kv_heads) * 2),
              *d_att = alloc_zero_f(qq), *d_yb = alloc_zero_f(H), *d_hyp4s = alloc_zero_f(K_hc);
        int32_t *d_sel = nullptr, *d_nsel = nullptr;
        VX_CK(cudaMalloc(&d_sel, sel_stride * 4));
        VX_CK(cudaMalloc(&d_nsel, 16));
        exec::RequestSlot sl0{}; sl0.state = 0; sl0.kv_table = 0;
        exec::RequestSlot* d_sl0 = dev_copy(&sl0, sizeof(sl0));

        for (int test_pos : {127, 2500}) {
          Pools Pr = make_pool(), Pm = make_pool();
          float *d_hyp_r = dev_copy(h_hyp0.data(), K_hc * 4), *d_hyp_m = dev_copy(h_hyp0.data(), K_hc * 4);
          exec::Row r0{0, test_pos, 0, 0};
          exec::Row* d_r0 = dev_copy(&r0, sizeof(r0));
          if (engine_kcheck_r5_qsa_mega(d_h1, d_r0, d_sl0, Pm, qd, sel_stride, max_chunks, T_Q8_0, T_Q8_0,
                                        d_mixed, d_wq, rb_q8_h, d_wk, rb_q8_h, d_wv, rb_q8_h,
                                        d_wiq, rb_q8_h, d_wik, rb_q8_h, d_qn, d_kn, d_iqn, d_ikn, d_invf, d_wo, rb_q8_qq,
                                        d_qg, d_kb, d_vb, d_iqb, d_rkb, d_qo, d_iqo, d_sc, d_sel, d_nsel,
                                        d_po, d_pml, d_att, d_inj, d_hyp_m, d_nw, d_hyp4s, nullptr)) {
            // Reference standard pipeline
            auto run_g = [&](const uint8_t* w, int64_t rb, int nr, float* y) {
              GemvArgs a{}; a.hdr = d_h1; a.rows = 1; a.x = d_mixed; a.ldx = H; a.ncols = H; a.total_rows = nr; a.nseg = 1;
              a.seg[0] = {w, rb, nr, y, nr, EPI_NONE}; dense::launch_gemv2(T_Q8_0, a, 1, nullptr);
            };
            run_g(d_wq, rb_q8_h, 2 * qq, d_qg);
            run_g(d_wk, rb_q8_h, qd.kv_heads * qd.hd, d_kb);
            run_g(d_wv, rb_q8_h, qd.kv_heads * qd.hd, d_vb);
            run_g(d_wiq, rb_q8_h, qd.ix_heads * qd.ix_dim, d_iqb);
            run_g(d_wik, rb_q8_h, qd.ix_dim, d_rkb);
            launch_qsa_prep(dim3(static_cast<unsigned>(qd.q_heads + qd.kv_heads + qd.ix_heads + 1), 1), nullptr,
                            d_h1, d_r0, d_sl0, Pr, 0, d_qg, d_kb, d_vb, d_iqb, d_rkb, d_qn, d_kn, d_iqn, d_ikn, d_invf, qd, d_qo, d_iqo, 0);
            qsa_scores_kernel<<<dim3(static_cast<unsigned>((qd.max_blocks + 7) / 8), 1), 256>>>(d_h1, d_r0, d_sl0, Pr, 0, d_iqo, qd, d_sc);
            qsa_select_kernel<<<1, 1024>>>(d_h1, d_r0, d_sc, qd, d_sel, d_nsel, sel_stride);
            dense::launch_qsa_attn2_part(dim3(static_cast<unsigned>(max_chunks), static_cast<unsigned>(qd.kv_heads), 1),
                                         nullptr, d_h1, d_r0, d_sl0, Pr, 0, d_qo, d_sel, d_nsel, sel_stride, qd, max_chunks, d_po, d_pml);
            dense::qsa_attn2_combine_kernel<<<dim3(static_cast<unsigned>(qd.q_heads), 1), 256>>>(d_h1, d_qg, d_nsel, qd, max_chunks, d_po, d_pml, d_att);
            GemvArgs oa{}; oa.hdr = d_h1; oa.rows = 1; oa.x = d_att; oa.ldx = qq; oa.ncols = qq; oa.total_rows = H; oa.nseg = 1;
            oa.seg[0] = {d_wo, rb_q8_qq, H, d_yb, H, EPI_NONE}; dense::launch_gemv2(T_Q8_0, oa, 1, nullptr);
            inject_kernel<<<dim3(static_cast<unsigned>((H + 255) / 256), 1), 256>>>(d_h1, d_yb, d_inj, qd, d_hyp_r);
            VX_CK(cudaGetLastError());
            std::vector<float> hm(K_hc), hr(K_hc);
            VX_CK(cudaMemcpy(hm.data(), d_hyp_m, K_hc * 4, cudaMemcpyDeviceToHost));
            VX_CK(cudaMemcpy(hr.data(), d_hyp_r, K_hc * 4, cudaMemcpyDeviceToHost));
            const double eq = rel2_f(hm, hr);
            ck.line(eq < 5e-5, std::format("ampere-r5-qsa-mega pos={} R=1 vs 10-kernel ref rel-L2={:.2e}", test_pos, eq));
          }
          cudaFree(Pr.k); cudaFree(Pr.v); cudaFree(Pr.pooled); cudaFree(Pr.raw_keys);
          cudaFree(Pm.k); cudaFree(Pm.v); cudaFree(Pm.pooled); cudaFree(Pm.raw_keys);
          cudaFree(d_hyp_r); cudaFree(d_hyp_m); cudaFree(d_r0);
        }
        // Consecutive 6-step QSA decode parity reusing the SAME scratch buffers (catches stale L1/nc intra-grid coherence!)
        {
          Pools Pr = make_pool(), Pm = make_pool();
          float *d_hyp_r = dev_copy(h_hyp0.data(), K_hc * 4), *d_hyp_m = dev_copy(h_hyp0.data(), K_hc * 4);
          exec::Row* d_r0 = nullptr;
          VX_CK(cudaMalloc(&d_r0, sizeof(exec::Row)));
          double worst_seq = 0.0;
          bool ran_seq = true;
          for (int step = 0; step < 6; ++step) {
            exec::Row r0{0, 32 + step, 0, 0};
            VX_CK(cudaMemcpy(d_r0, &r0, sizeof(r0), cudaMemcpyHostToDevice));
            if (!engine_kcheck_r5_qsa_mega(d_h1, d_r0, d_sl0, Pm, qd, sel_stride, max_chunks, T_Q8_0, T_Q8_0,
                                           d_mixed, d_wq, rb_q8_h, d_wk, rb_q8_h, d_wv, rb_q8_h,
                                           d_wiq, rb_q8_h, d_wik, rb_q8_h, d_qn, d_kn, d_iqn, d_ikn, d_invf, d_wo, rb_q8_qq,
                                           d_qg, d_kb, d_vb, d_iqb, d_rkb, d_qo, d_iqo, d_sc, d_sel, d_nsel,
                                           d_po, d_pml, d_att, d_inj, d_hyp_m, d_nw, d_hyp4s, nullptr)) {
              ran_seq = false;
              break;
            }
            auto run_g = [&](const uint8_t* w, int64_t rb, int nr, float* y) {
              GemvArgs a{}; a.hdr = d_h1; a.rows = 1; a.x = d_mixed; a.ldx = H; a.ncols = H; a.total_rows = nr; a.nseg = 1;
              a.seg[0] = {w, rb, nr, y, nr, EPI_NONE}; dense::launch_gemv2(T_Q8_0, a, 1, nullptr);
            };
            run_g(d_wq, rb_q8_h, 2 * qq, d_qg);
            run_g(d_wk, rb_q8_h, qd.kv_heads * qd.hd, d_kb);
            run_g(d_wv, rb_q8_h, qd.kv_heads * qd.hd, d_vb);
            run_g(d_wiq, rb_q8_h, qd.ix_heads * qd.ix_dim, d_iqb);
            run_g(d_wik, rb_q8_h, qd.ix_dim, d_rkb);
            launch_qsa_prep(dim3(static_cast<unsigned>(qd.q_heads + qd.kv_heads + qd.ix_heads + 1), 1), nullptr,
                            d_h1, d_r0, d_sl0, Pr, 0, d_qg, d_kb, d_vb, d_iqb, d_rkb, d_qn, d_kn, d_iqn, d_ikn, d_invf, qd, d_qo, d_iqo, 0);
            qsa_scores_kernel<<<dim3(static_cast<unsigned>((qd.max_blocks + 7) / 8), 1), 256>>>(d_h1, d_r0, d_sl0, Pr, 0, d_iqo, qd, d_sc);
            qsa_select_kernel<<<1, 1024>>>(d_h1, d_r0, d_sc, qd, d_sel, d_nsel, sel_stride);
            dense::launch_qsa_attn2_part(dim3(static_cast<unsigned>(max_chunks), static_cast<unsigned>(qd.kv_heads), 1),
                                         nullptr, d_h1, d_r0, d_sl0, Pr, 0, d_qo, d_sel, d_nsel, sel_stride, qd, max_chunks, d_po, d_pml);
            dense::qsa_attn2_combine_kernel<<<dim3(static_cast<unsigned>(qd.q_heads), 1), 256>>>(d_h1, d_qg, d_nsel, qd, max_chunks, d_po, d_pml, d_att);
            GemvArgs oa{}; oa.hdr = d_h1; oa.rows = 1; oa.x = d_att; oa.ldx = qq; oa.ncols = qq; oa.total_rows = H; oa.nseg = 1;
            oa.seg[0] = {d_wo, rb_q8_qq, H, d_yb, H, EPI_NONE}; dense::launch_gemv2(T_Q8_0, oa, 1, nullptr);
            inject_kernel<<<dim3(static_cast<unsigned>((H + 255) / 256), 1), 256>>>(d_h1, d_yb, d_inj, qd, d_hyp_r);
            VX_CK(cudaGetLastError());
            std::vector<float> hm(K_hc), hr(K_hc);
            VX_CK(cudaMemcpy(hm.data(), d_hyp_m, K_hc * 4, cudaMemcpyDeviceToHost));
            VX_CK(cudaMemcpy(hr.data(), d_hyp_r, K_hc * 4, cudaMemcpyDeviceToHost));
            worst_seq = std::max(worst_seq, rel2_f(hm, hr));
          }
          if (ran_seq) {
            ck.line(worst_seq < 5e-5, std::format("ampere-r5-qsa-mega 6-step seq pos=32..37 rel-L2={:.2e}", worst_seq));
          }
          cudaFree(Pr.k); cudaFree(Pr.v); cudaFree(Pr.pooled); cudaFree(Pr.raw_keys);
          cudaFree(Pm.k); cudaFree(Pm.v); cudaFree(Pm.pooled); cudaFree(Pm.raw_keys);
          cudaFree(d_hyp_r); cudaFree(d_hyp_m); cudaFree(d_r0);
        }
        cudaFree(d_wq); cudaFree(d_wk); cudaFree(d_wv); cudaFree(d_wiq); cudaFree(d_wik); cudaFree(d_wo);
        cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_iqn); cudaFree(d_ikn); cudaFree(d_mixed); cudaFree(d_inj); cudaFree(d_nw); cudaFree(d_invf);
        cudaFree(d_bt); cudaFree(d_qg); cudaFree(d_kb); cudaFree(d_vb); cudaFree(d_iqb); cudaFree(d_rkb);
        cudaFree(d_qo); cudaFree(d_iqo); cudaFree(d_sc); cudaFree(d_po); cudaFree(d_pml); cudaFree(d_att); cudaFree(d_yb); cudaFree(d_hyp4s);
        cudaFree(d_sel); cudaFree(d_nsel); cudaFree(d_sl0);
      }

      // 3) MoE+NextHC Mega parity (H=2048, ff=512, E=256, K=8, FITQ T4+T4)
      {
        Dims md{};
        md.H = H; md.HC = 4; md.HCH = K_hc; md.eps = 1e-6f;
        md.n_expert = 256; md.n_used = 8; md.ff = 512;
        const int fs = 512;
        const int64_t dn_rb = static_cast<int64_t>(K_hc / 32) * 34;
        const int64_t up_q8s_rb = engine_kcheck_q8s_up_row_bytes(M_hc);
        const int64_t inj_rb = static_cast<int64_t>(K_hc) * 2;
        const int64_t rb_q8_fs = static_cast<int64_t>(fs / 32) * 34;
        const int64_t gu_row = static_cast<int64_t>(*ggml_tensor_bytes(T_FITQ_T4, H));
        const int64_t dn_row = static_cast<int64_t>(*ggml_tensor_bytes(T_FITQ_T4, md.ff));
        const int64_t slab_gu = static_cast<int64_t>(md.ff) * gu_row;
        const int64_t slab_dn = static_cast<int64_t>(H) * dn_row;
        const int64_t blob = 2 * slab_gu + slab_dn;

        std::vector<uint8_t> h_dn, h_up, h_dn_s(M_hc * dn_rb), h_up_s(K_hc * up_q8s_rb), h_inj_w, h_rtr, h_gsh, h_ush, h_dsh;
        fill_q8_mat(h_dn, M_hc, K_hc); fill_q8_mat(h_up, K_hc, M_hc);
        engine_kcheck_pack_hc_q8s(h_dn.data(), h_dn_s.data(), h_up.data(), h_up_s.data(), H);
        fill_bf16_mat(h_inj_w, 4, K_hc, 0.25f);
        fill_bf16_mat(h_rtr, md.n_expert, H, 0.3f);
        fill_q8_mat(h_gsh, fs, H); fill_q8_mat(h_ush, fs, H); fill_q8_mat(h_dsh, H, fs);
        uint8_t *d_dn_s = dev_copy(h_dn_s.data(), h_dn_s.size()), *d_up_s = dev_copy(h_up_s.data(), h_up_s.size()),
                *d_inj_w = dev_copy(h_inj_w.data(), h_inj_w.size()), *d_rtr = dev_copy(h_rtr.data(), h_rtr.size()),
                *d_gsh = dev_copy(h_gsh.data(), h_gsh.size()), *d_ush = dev_copy(h_ush.data(), h_ush.size()),
                *d_dsh = dev_copy(h_dsh.data(), h_dsh.size());
        float *d_norm = make_f32_dev(K_hc, 1.f, 0.1f), *d_wshg = make_f32_dev(H, 0.f, 0.1f);

        const int n_phys = 16;
        uint8_t* d_pool = nullptr;
        VX_CK(cudaMalloc(&d_pool, static_cast<size_t>(n_phys) * static_cast<size_t>(blob)));
        {
          std::vector<uint8_t> eb(static_cast<size_t>(blob));
          const size_t bb = ggml_type_info(T_FITQ_T4)->block_bytes;
          for (int e = 0; e < n_phys; ++e) {
            for (size_t i = 0; i < eb.size(); ++i) eb[i] = static_cast<uint8_t>(qrng() & 0xffu);
            for (size_t off = 0; off < eb.size(); off += bb) {
              const uint16_t hfq = static_cast<uint16_t>(0x2000u + ((off / bb + e * 13) & 0x01ffu));
              eb[off] = static_cast<uint8_t>(hfq & 0xffu);
              eb[off + 1] = static_cast<uint8_t>(hfq >> 8);
            }
            VX_CK(cudaMemcpy(d_pool + static_cast<size_t>(e) * static_cast<size_t>(blob), eb.data(), eb.size(), cudaMemcpyHostToDevice));
          }
        }
        std::vector<uint64_t> h_vptr(md.n_expert);
        for (int e = 0; e < md.n_expert; ++e) h_vptr[e] = reinterpret_cast<uint64_t>(d_pool + static_cast<size_t>(e % n_phys) * static_cast<size_t>(blob));
        uint64_t* d_vptr = dev_copy(h_vptr.data(), h_vptr.size() * 8);

        std::vector<float> h_hyp0(K_hc);
        for (float& x : h_hyp0) x = qnd(qrng);
        float *d_hyp_r = dev_copy(h_hyp0.data(), K_hc * 4), *d_hyp_m = dev_copy(h_hyp0.data(), K_hc * 4);
        float *d_hyp4s = alloc_zero_f(K_hc), *d_t320 = alloc_zero_f(M_hc), *d_inj = alloc_zero_f(4),
              *d_mix_r = alloc_zero_f(H), *d_mix_m = alloc_zero_f(H),
              *d_rlog = alloc_zero_f(md.n_expert), *d_shl = alloc_zero_f(4), *d_wts = alloc_zero_f(md.n_used), *d_sg = alloc_zero_f(4),
              *d_hbuf = alloc_zero_f(md.n_used * md.ff), *d_dbuf = alloc_zero_f(md.n_used * H),
              *d_gs = alloc_zero_f(fs), *d_us = alloc_zero_f(fs), *d_hs = alloc_zero_f(fs), *d_ds = alloc_zero_f(H);
        int32_t* d_chosen = nullptr; uint64_t* d_cp = nullptr;
        VX_CK(cudaMalloc(&d_chosen, md.n_used * 4)); VX_CK(cudaMalloc(&d_cp, md.n_used * 8));
        std::vector<void*> sc_allocs;
        auto sc = hc3::make_scratch([&](size_t n) { void* p = nullptr; VX_CK(cudaMalloc(&p, n + 256)); sc_allocs.push_back(p); return p; }, 1, md);

        if (engine_kcheck_r5_moe_mega(d_h1, md, T_FITQ_T4, T_FITQ_T4, fs,
                                      d_dn_s, d_up_s, d_inj_w, T_BF16, inj_rb, d_norm,
                                      d_dn_s, d_up_s, d_inj_w, d_norm,
                                      d_rtr, rb_bf16_h, d_wshg, d_gsh, d_ush, rb_q8_h, d_dsh, rb_q8_fs,
                                      d_vptr, slab_gu, 2 * slab_gu, gu_row, dn_row,
                                      d_hyp_m, d_hyp4s, d_t320, d_inj, d_mix_m,
                                      d_rlog, d_shl, d_chosen, d_wts, d_sg, d_cp,
                                      sc.xq, sc.gate, sc.hq, d_dbuf, d_hs, d_ds, nullptr)) {
          // Reference pipeline: hc_q8s -> router+shg -> route -> plan -> hc3 FITQ -> shared -> combine -> hc_q8s
          engine_kcheck_launch_hc_q8s(d_h1, 1, H, d_dn_s, d_up_s, d_inj_w, T_BF16, inj_rb, true, d_norm, md.eps, d_hyp_r, d_hyp4s, d_t320, d_inj, d_mix_r, nullptr);
          GemvArgs ra{}; ra.hdr = d_h1; ra.rows = 1; ra.x = d_mix_r; ra.ldx = H; ra.ncols = H; ra.total_rows = md.n_expert; ra.nseg = 1;
          ra.seg[0] = {d_rtr, rb_bf16_h, md.n_expert, d_rlog, md.n_expert, EPI_NONE}; dense::launch_gemv2(T_BF16, ra, 1, nullptr);
          GemvArgs sa{}; sa.hdr = d_h1; sa.rows = 1; sa.x = d_mix_r; sa.ldx = H; sa.ncols = H; sa.total_rows = 1; sa.nseg = 1;
          sa.seg[0] = {reinterpret_cast<const uint8_t*>(d_wshg), static_cast<int64_t>(H) * 4, 1, d_shl, 1, EPI_NONE}; dense::launch_gemv2(T_F32, sa, 1, nullptr);
          hc3::launch_fused_route_prep(1, d_h1, d_rlog, d_shl, 0, d_vptr, 0, md.n_expert, d_chosen, d_wts, d_sg, d_cp, nullptr, sc, d_mix_r, md, nullptr, true, true, false, nullptr);
          hc3::launch(T_FITQ_T4, T_FITQ_T4, d_h1, d_cp, slab_gu, dn_row, d_mix_r, md, d_hbuf, d_dbuf, md.n_used, sc, nullptr, 0, true, true, nullptr);
          GemvArgs sgu{}; sgu.hdr = d_h1; sgu.rows = 1; sgu.x = d_mix_r; sgu.ldx = H; sgu.ncols = H; sgu.total_rows = 2 * fs; sgu.nseg = 2;
          sgu.seg[0] = {d_gsh, rb_q8_h, fs, d_gs, fs, EPI_NONE}; sgu.seg[1] = {d_ush, rb_q8_h, fs, d_us, fs, EPI_NONE};
          dense::launch_gemv2(T_Q8_0, sgu, 1, nullptr);
          silu_mul_kernel<<<dim3(static_cast<unsigned>((fs + 255) / 256), 1), 256>>>(d_h1, d_gs, d_us, fs, d_hs);
          GemvArgs sdn{}; sdn.hdr = d_h1; sdn.rows = 1; sdn.x = d_hs; sdn.ldx = fs; sdn.ncols = fs; sdn.total_rows = H; sdn.nseg = 1;
          sdn.seg[0] = {d_dsh, rb_q8_fs, H, d_ds, H, EPI_NONE}; dense::launch_gemv2(T_Q8_0, sdn, 1, nullptr);
          moe_combine_kernel<<<dim3(static_cast<unsigned>((H + 255) / 256), 1), 256>>>(d_h1, d_dbuf, d_wts, d_sg, d_ds, d_inj, md, d_hyp_r);
          engine_kcheck_launch_hc_q8s(d_h1, 1, H, d_dn_s, d_up_s, d_inj_w, T_BF16, inj_rb, true, d_norm, md.eps, d_hyp_r, d_hyp4s, d_t320, d_inj, d_mix_r, nullptr);
          VX_CK(cudaGetLastError());
          std::vector<float> hhm(K_hc), hhr(K_hc), hmm(H), hmr(H);
          VX_CK(cudaMemcpy(hhm.data(), d_hyp_m, K_hc * 4, cudaMemcpyDeviceToHost));
          VX_CK(cudaMemcpy(hhr.data(), d_hyp_r, K_hc * 4, cudaMemcpyDeviceToHost));
          VX_CK(cudaMemcpy(hmm.data(), d_mix_m, H * 4, cudaMemcpyDeviceToHost));
          VX_CK(cudaMemcpy(hmr.data(), d_mix_r, H * 4, cudaMemcpyDeviceToHost));
          const double eh = rel2_f(hhm, hhr), em = rel2_f(hmm, hmr);
          // 2-limb 14-bit dp4a HC feeds quadratic FITQ SwiGLU + second HC on harsh synthetic 0x2400 weights.
          ck.line(eh < 1e-3 && em < 3e-3,
                  std::format("ampere-r5-moe-nexthc-mega H=2048 FITQ-T4 R=1 vs 13-kernel ref rel-L2 hyper={:.2e} next_mix={:.2e}", eh, em));
          // Optional All-VRAM 40L MoE+NextHC CUDA-Graph R=1 microbenchmark (VX_R5_BENCH=1)
          if (const char* eb = std::getenv("VX_R5_BENCH"); eb && std::atoi(eb) != 0) {
            cudaStream_t bs = nullptr;
            VX_CK(cudaStreamCreateWithFlags(&bs, cudaStreamNonBlocking));
            auto time_40l = [&](bool mega) -> float {
              auto run_once = [&]() {
                for (int l = 0; l < 40; ++l) {
                  if (mega) {
                    engine_kcheck_r5_moe_mega(d_h1, md, T_FITQ_T4, T_FITQ_T4, fs,
                                              d_dn_s, d_up_s, d_inj_w, T_BF16, inj_rb, d_norm,
                                              d_dn_s, d_up_s, d_inj_w, d_norm,
                                              d_rtr, rb_bf16_h, d_wshg, d_gsh, d_ush, rb_q8_h, d_dsh, rb_q8_fs,
                                              d_vptr, slab_gu, 2 * slab_gu, gu_row, dn_row,
                                              d_hyp_m, d_hyp4s, d_t320, d_inj, d_mix_m,
                                              d_rlog, d_shl, d_chosen, d_wts, d_sg, d_cp,
                                              sc.xq, sc.gate, sc.hq, d_dbuf, d_hs, d_ds, bs);
                  } else {
                    engine_kcheck_launch_hc_q8s(d_h1, 1, H, d_dn_s, d_up_s, d_inj_w, T_BF16, inj_rb, true, d_norm, md.eps, d_hyp_r, d_hyp4s, d_t320, d_inj, d_mix_r, bs);
                    GemvArgs ra{}; ra.hdr = d_h1; ra.rows = 1; ra.x = d_mix_r; ra.ldx = H; ra.ncols = H; ra.total_rows = md.n_expert; ra.nseg = 1;
                    ra.seg[0] = {d_rtr, rb_bf16_h, md.n_expert, d_rlog, md.n_expert, EPI_NONE}; dense::launch_gemv2(T_BF16, ra, 1, bs);
                    GemvArgs sa{}; sa.hdr = d_h1; sa.rows = 1; sa.x = d_mix_r; sa.ldx = H; sa.ncols = H; sa.total_rows = 1; sa.nseg = 1;
                    sa.seg[0] = {reinterpret_cast<const uint8_t*>(d_wshg), static_cast<int64_t>(H) * 4, 1, d_shl, 1, EPI_NONE}; dense::launch_gemv2(T_F32, sa, 1, bs);
                    hc3::launch_fused_route_prep(1, d_h1, d_rlog, d_shl, 0, d_vptr, 0, md.n_expert, d_chosen, d_wts, d_sg, d_cp, nullptr, sc, d_mix_r, md, bs, true, true, false, nullptr);
                    hc3::launch(T_FITQ_T4, T_FITQ_T4, d_h1, d_cp, slab_gu, dn_row, d_mix_r, md, d_hbuf, d_dbuf, md.n_used, sc, bs, 0, true, true, nullptr);
                    GemvArgs sgu{}; sgu.hdr = d_h1; sgu.rows = 1; sgu.x = d_mix_r; sgu.ldx = H; sgu.ncols = H; sgu.total_rows = 2 * fs; sgu.nseg = 2;
                    sgu.seg[0] = {d_gsh, rb_q8_h, fs, d_gs, fs, EPI_NONE}; sgu.seg[1] = {d_ush, rb_q8_h, fs, d_us, fs, EPI_NONE};
                    dense::launch_gemv2(T_Q8_0, sgu, 1, bs);
                    silu_mul_kernel<<<dim3(static_cast<unsigned>((fs + 255) / 256), 1), 256, 0, bs>>>(d_h1, d_gs, d_us, fs, d_hs);
                    GemvArgs sdn{}; sdn.hdr = d_h1; sdn.rows = 1; sdn.x = d_hs; sdn.ldx = fs; sdn.ncols = fs; sdn.total_rows = H; sdn.nseg = 1;
                    sdn.seg[0] = {d_dsh, rb_q8_fs, H, d_ds, H, EPI_NONE}; dense::launch_gemv2(T_Q8_0, sdn, 1, bs);
                    moe_combine_kernel<<<dim3(static_cast<unsigned>((H + 255) / 256), 1), 256, 0, bs>>>(d_h1, d_dbuf, d_wts, d_sg, d_ds, d_inj, md, d_hyp_r);
                    engine_kcheck_launch_hc_q8s(d_h1, 1, H, d_dn_s, d_up_s, d_inj_w, T_BF16, inj_rb, true, d_norm, md.eps, d_hyp_r, d_hyp4s, d_t320, d_inj, d_mix_r, bs);
                  }
                }
              };
              run_once();
              VX_CK(cudaStreamSynchronize(bs));
              cudaGraph_t gr = nullptr;
              cudaGraphExec_t ge = nullptr;
              VX_CK(cudaStreamBeginCapture(bs, cudaStreamCaptureModeRelaxed));
              run_once();
              VX_CK(cudaStreamEndCapture(bs, &gr));
              VX_CK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
              for (int i = 0; i < 5; ++i) VX_CK(cudaGraphLaunch(ge, bs));
              VX_CK(cudaStreamSynchronize(bs));
              cudaEvent_t e0 = nullptr, e1 = nullptr;
              VX_CK(cudaEventCreate(&e0)); VX_CK(cudaEventCreate(&e1));
              constexpr int kIters = 25;
              VX_CK(cudaEventRecord(e0, bs));
              for (int i = 0; i < kIters; ++i) VX_CK(cudaGraphLaunch(ge, bs));
              VX_CK(cudaEventRecord(e1, bs));
              VX_CK(cudaEventSynchronize(e1));
              float ms = 0.f;
              VX_CK(cudaEventElapsedTime(&ms, e0, e1));
              cudaEventDestroy(e0); cudaEventDestroy(e1);
              cudaGraphExecDestroy(ge); cudaGraphDestroy(gr);
              return ms / static_cast<float>(kIters);
            };
            const float ms_base = time_40l(false);
            const float ms_mega = time_40l(true);
            std::printf("bench ampere-r5-moe-nexthc-40L (CUDA Graph, All-VRAM FITQ-T4): base=%.3f ms (%.1f us/L) vs r5-mega=%.3f ms (%.1f us/L) -> %.2fx\n",
                        ms_base, ms_base * 25.0f, ms_mega, ms_mega * 25.0f, ms_base / std::max(ms_mega, 1e-6f));
            cudaStreamDestroy(bs);
          }
        }
        for (void* p : sc_allocs) cudaFree(p);
        cudaFree(d_dn_s); cudaFree(d_up_s); cudaFree(d_inj_w); cudaFree(d_rtr); cudaFree(d_gsh); cudaFree(d_ush); cudaFree(d_dsh);
        cudaFree(d_norm); cudaFree(d_wshg); cudaFree(d_pool); cudaFree(d_vptr);
        cudaFree(d_hyp_r); cudaFree(d_hyp_m); cudaFree(d_hyp4s); cudaFree(d_t320); cudaFree(d_inj);
        cudaFree(d_mix_r); cudaFree(d_mix_m); cudaFree(d_rlog); cudaFree(d_shl); cudaFree(d_wts); cudaFree(d_sg);
        cudaFree(d_hbuf); cudaFree(d_dbuf); cudaFree(d_gs); cudaFree(d_us); cudaFree(d_hs); cudaFree(d_ds);
        cudaFree(d_chosen); cudaFree(d_cp);
      }
      cudaFree(d_h1);
    }
    }
  }
  // Round 4 fused GDN split-norm (4 CTAs/head) + shared Q8_0 gate+up+SiLU R=1 parity check
  {
    std::mt19937 r4rng(0x5234A100u);
    std::normal_distribution<float> r4nd(0.0f, 0.5f);
    double worst_gdn_rel = 0.0;
    for (int vh : {32, 48}) {
      const int kh = 16, kd = 128, vd = 128, Rmax = 16;
      Dims gd{};
      gd.k_heads = kh;
      gd.v_heads = vh;
      gd.kd = kd;
      gd.vd = vd;
      gd.conv_dim = 2 * kh * kd + vh * vd;
      gd.eps = 1e-6f;
      const size_t state_elems = static_cast<size_t>(Rmax) * vh * kd * vd;
      std::vector<float> h_st(state_elems), h_conv(static_cast<size_t>(Rmax) * gd.conv_dim);
      std::vector<float> h_a(static_cast<size_t>(Rmax) * vh), h_b(static_cast<size_t>(Rmax) * vh);
      std::vector<float> h_A(vh), h_dt(vh), h_z(static_cast<size_t>(Rmax) * vh * vd), h_nw(vd);
      for (float& v : h_st) v = 0.25f * r4nd(r4rng);
      for (float& v : h_conv) v = r4nd(r4rng);
      for (float& v : h_a) v = r4nd(r4rng);
      for (float& v : h_b) v = r4nd(r4rng);
      for (float& v : h_A) v = -0.5f - std::fabs(r4nd(r4rng));
      for (float& v : h_dt) v = 0.1f * r4nd(r4rng);
      for (float& v : h_z) v = r4nd(r4rng);
      for (float& v : h_nw) v = 0.8f + 0.2f * std::fabs(r4nd(r4rng));
      std::vector<exec::Row> h_rows(Rmax);
      std::vector<exec::RequestSlot> h_slots(Rmax);
      for (int r = 0; r < Rmax; ++r) {
        h_rows[r] = {r, r, 0, -1, 0, 0};
        h_slots[r] = {};
        h_slots[r].state = r;
      }
      float *d_st_r = dev_copy(h_st.data(), h_st.size() * sizeof(float));
      float *d_st_g = dev_copy(h_st.data(), h_st.size() * sizeof(float));
      float *d_conv = dev_copy(h_conv.data(), h_conv.size() * sizeof(float));
      float *d_a = dev_copy(h_a.data(), h_a.size() * sizeof(float));
      float *d_b = dev_copy(h_b.data(), h_b.size() * sizeof(float));
      float *d_A = dev_copy(h_A.data(), h_A.size() * sizeof(float));
      float *d_dt = dev_copy(h_dt.data(), h_dt.size() * sizeof(float));
      float *d_z = dev_copy(h_z.data(), h_z.size() * sizeof(float));
      float *d_nw = dev_copy(h_nw.data(), h_nw.size() * sizeof(float));
      exec::Row* d_rw = dev_copy(h_rows.data(), h_rows.size() * sizeof(exec::Row));
      exec::RequestSlot* d_sl = dev_copy(h_slots.data(), h_slots.size() * sizeof(exec::RequestSlot));
      float *d_ob = nullptr, *d_yr = nullptr, *d_yg = nullptr;
      const size_t y_elems = static_cast<size_t>(Rmax) * vh * vd;
      VX_CK(cudaMalloc(&d_ob, y_elems * sizeof(float)));
      VX_CK(cudaMalloc(&d_yr, y_elems * sizeof(float)));
      VX_CK(cudaMalloc(&d_yg, y_elems * sizeof(float)));
      Pools pr{}, pg{};
      pr.n_gdn = 1; pr.gdn_state = d_st_r;
      pg.n_gdn = 1; pg.gdn_state = d_st_g;
      for (int rc : {1, 4, 16}) {
        VX_CK(cudaMemcpy(d_st_r, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(d_st_g, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice));
        exec::WindowHeader wh{rc, rc, static_cast<uint32_t>(rc), 0};
        exec::WindowHeader* dwh = dev_copy(&wh, sizeof(wh));
        gdn_step_kernel<<<dim3(vh, vd / 32, rc), dim3(32, 4)>>>(dwh, d_rw, d_sl, pr, 0, d_conv, d_a, d_b, d_A, d_dt, gd, d_ob);
        gdn_out_norm_kernel<<<dim3(vh, rc), 128>>>(dwh, d_ob, d_z, d_nw, gd, d_yr);
        VX_CK(cudaMemset(d_ob, 0, y_elems * sizeof(float)));
        gdn_step_norm_split_kernel<<<dim3(vh, 4, rc), dim3(32, 4)>>>(dwh, d_rw, d_sl, pg, 0, d_conv, d_a, d_b, d_A, d_dt, d_z, d_nw, gd, d_ob, d_yg);
        VX_CK(cudaGetLastError());
        const size_t n_cur = static_cast<size_t>(rc) * vh * vd;
        std::vector<float> hyr(n_cur), hyg(n_cur);
        VX_CK(cudaMemcpy(hyr.data(), d_yr, n_cur * sizeof(float), cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hyg.data(), d_yg, n_cur * sizeof(float), cudaMemcpyDeviceToHost));
        double se = 0.0, sr = 0.0;
        for (size_t i = 0; i < n_cur; ++i) {
          const double d = static_cast<double>(hyg[i]) - static_cast<double>(hyr[i]);
          se += d * d;
          sr += static_cast<double>(hyr[i]) * static_cast<double>(hyr[i]);
        }
        worst_gdn_rel = std::max(worst_gdn_rel, std::sqrt(se / std::max(sr, 1e-12)));
        cudaFree(dwh);
      }
      cudaFree(d_st_r); cudaFree(d_st_g); cudaFree(d_conv); cudaFree(d_a); cudaFree(d_b);
      cudaFree(d_A); cudaFree(d_dt); cudaFree(d_z); cudaFree(d_nw); cudaFree(d_rw); cudaFree(d_sl);
      cudaFree(d_ob); cudaFree(d_yr); cudaFree(d_yg);
    }
    ck.line(worst_gdn_rel < 1e-6,
            std::format("r4-gdn-split-norm (vh=32,48 R=1,4,16) vs ref rel-L2 {:.2e}", worst_gdn_rel));

    // Verify 1-warp COL_W=8 fused gdn_step_w8_norm_kernel (TP-2/TP-4 low-v_heads R=1,2) bit-exactness vs ref.
    double worst_w8_rel = 0.0, worst_w8_st_rel = 0.0;
    for (int vh : {8, 12}) {
      constexpr int kh = 4, kd = 128, vd = 128, Rmax = 2;
      Dims gd{};
      gd.k_heads = kh; gd.v_heads = vh; gd.kd = kd; gd.vd = vd;
      gd.conv_dim = 2 * kh * kd + vh * vd; gd.eps = 1e-6f;
      std::vector<float> h_st(static_cast<size_t>(Rmax) * vh * kd * vd);
      std::vector<float> h_conv(static_cast<size_t>(Rmax) * gd.conv_dim);
      std::vector<float> h_a(static_cast<size_t>(Rmax) * vh), h_b(static_cast<size_t>(Rmax) * vh);
      std::vector<float> h_A(vh), h_dt(vh), h_z(static_cast<size_t>(Rmax) * vh * vd), h_nw(vd);
      for (float& x : h_st) x = r4nd(r4rng) * 0.25f;
      for (float& x : h_conv) x = r4nd(r4rng) * 0.5f;
      for (float& x : h_a) x = r4nd(r4rng);
      for (float& x : h_b) x = r4nd(r4rng);
      for (float& x : h_A) x = -std::fabs(r4nd(r4rng)) - 0.1f;
      for (float& x : h_dt) x = r4nd(r4rng) * 0.2f;
      for (float& x : h_z) x = r4nd(r4rng);
      for (float& x : h_nw) x = 0.5f + std::fabs(r4nd(r4rng));
      std::vector<exec::Row> h_rows(Rmax);
      std::vector<exec::RequestSlot> h_slots(Rmax);
      for (int r = 0; r < Rmax; ++r) { h_rows[r] = {r, 0, r}; h_slots[r].state = r; }
      float *d_st_r = dev_copy(h_st.data(), h_st.size() * sizeof(float));
      float *d_st_g = dev_copy(h_st.data(), h_st.size() * sizeof(float));
      float *d_conv = dev_copy(h_conv.data(), h_conv.size() * sizeof(float));
      float *d_a = dev_copy(h_a.data(), h_a.size() * sizeof(float));
      float *d_b = dev_copy(h_b.data(), h_b.size() * sizeof(float));
      float *d_A = dev_copy(h_A.data(), h_A.size() * sizeof(float));
      float *d_dt = dev_copy(h_dt.data(), h_dt.size() * sizeof(float));
      float *d_z = dev_copy(h_z.data(), h_z.size() * sizeof(float));
      float *d_nw = dev_copy(h_nw.data(), h_nw.size() * sizeof(float));
      exec::Row* d_rw = dev_copy(h_rows.data(), h_rows.size() * sizeof(exec::Row));
      exec::RequestSlot* d_sl = dev_copy(h_slots.data(), h_slots.size() * sizeof(exec::RequestSlot));
      float *d_ob = nullptr, *d_yr = nullptr, *d_yg = nullptr;
      unsigned* d_cnt = nullptr;
      const size_t y_elems = static_cast<size_t>(Rmax) * vh * vd;
      VX_CK(cudaMalloc(&d_ob, y_elems * sizeof(float)));
      VX_CK(cudaMalloc(&d_yr, y_elems * sizeof(float)));
      VX_CK(cudaMalloc(&d_yg, y_elems * sizeof(float)));
      VX_CK(cudaMalloc(&d_cnt, static_cast<size_t>(Rmax) * vh * sizeof(unsigned)));
      VX_CK(cudaMemset(d_cnt, 0, static_cast<size_t>(Rmax) * vh * sizeof(unsigned)));
      Pools pr{}, pg{};
      pr.n_gdn = 1; pr.gdn_state = d_st_r;
      pg.n_gdn = 1; pg.gdn_state = d_st_g;
      for (int rc : {1, 2}) {
        VX_CK(cudaMemcpy(d_st_r, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(d_st_g, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice));
        exec::WindowHeader wh{rc, rc, static_cast<uint32_t>(rc), 0};
        exec::WindowHeader* dwh = dev_copy(&wh, sizeof(wh));
        gdn_step_kernel<<<dim3(vh, vd / 32, rc), dim3(32, 4)>>>(dwh, d_rw, d_sl, pr, 0, d_conv, d_a, d_b, d_A, d_dt, gd, d_ob);
        gdn_out_norm_kernel<<<dim3(vh, rc), 128>>>(dwh, d_ob, d_z, d_nw, gd, d_yr);
        VX_CK(cudaMemset(d_ob, 0, y_elems * sizeof(float)));
        launch_gdn_step_norm(rc, dwh, d_rw, d_sl, pg, 0, d_conv, d_a, d_b, d_A, d_dt, d_z, d_nw, d_cnt, gd, d_ob, d_yg, nullptr);
        VX_CK(cudaGetLastError());
        const size_t n_cur = static_cast<size_t>(rc) * vh * vd;
        std::vector<float> hyr(n_cur), hyg(n_cur);
        VX_CK(cudaMemcpy(hyr.data(), d_yr, n_cur * sizeof(float), cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hyg.data(), d_yg, n_cur * sizeof(float), cudaMemcpyDeviceToHost));
        double se = 0.0, sr = 0.0;
        for (size_t i = 0; i < n_cur; ++i) {
          const double diff = static_cast<double>(hyg[i]) - static_cast<double>(hyr[i]);
          se += diff * diff;
          sr += static_cast<double>(hyr[i]) * static_cast<double>(hyr[i]);
        }
        worst_w8_rel = std::max(worst_w8_rel, std::sqrt(se / std::max(sr, 1e-12)));
        const size_t st_cur = static_cast<size_t>(rc) * vh * kd * vd;
        std::vector<float> hsr(st_cur), hsg(st_cur);
        VX_CK(cudaMemcpy(hsr.data(), d_st_r, st_cur * sizeof(float), cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hsg.data(), d_st_g, st_cur * sizeof(float), cudaMemcpyDeviceToHost));
        double sse = 0.0, ssr = 0.0;
        for (size_t i = 0; i < st_cur; ++i) {
          const double diff = static_cast<double>(hsg[i]) - static_cast<double>(hsr[i]);
          sse += diff * diff;
          ssr += static_cast<double>(hsr[i]) * static_cast<double>(hsr[i]);
        }
        worst_w8_st_rel = std::max(worst_w8_st_rel, std::sqrt(sse / std::max(ssr, 1e-12)));
        cudaFree(dwh);
      }
      cudaFree(d_st_r); cudaFree(d_st_g); cudaFree(d_conv); cudaFree(d_a); cudaFree(d_b);
      cudaFree(d_A); cudaFree(d_dt); cudaFree(d_z); cudaFree(d_nw); cudaFree(d_rw); cudaFree(d_sl);
      cudaFree(d_ob); cudaFree(d_yr); cudaFree(d_yg); cudaFree(d_cnt);
    }
    ck.line(worst_w8_rel < 1e-6 && worst_w8_st_rel < 1e-6,
            std::format("gdn-w8-norm (vh=8,12 R=1,2) vs ref rel-L2 y={:.2e} state={:.2e}", worst_w8_rel, worst_w8_st_rel));

    double worst_sh_rel = 0.0;
    for (int K_sh : {2048, 2560}) {
      const int fs_sh = (K_sh == 2048) ? 512 : 640;
      const int64_t rb_sh = static_cast<int64_t>(K_sh / 32) * 34;
      std::vector<uint8_t> h_wg(static_cast<size_t>(fs_sh) * static_cast<size_t>(rb_sh));
      std::vector<uint8_t> h_wu(static_cast<size_t>(fs_sh) * static_cast<size_t>(rb_sh));
      auto fill_q8 = [&](std::vector<uint8_t>& buf) {
        for (size_t off = 0; off < buf.size(); off += 34) {
          const uint16_t d = static_cast<uint16_t>(0x2400u + (r4rng() & 0x03ffu));
          buf[off] = static_cast<uint8_t>(d & 0xffu);
          buf[off + 1] = static_cast<uint8_t>(d >> 8);
          for (int k = 0; k < 32; ++k) buf[off + 2 + k] = static_cast<uint8_t>(r4rng() & 0xffu);
        }
      };
      fill_q8(h_wg); fill_q8(h_wu);
      std::vector<float> h_xsh(K_sh);
      for (float& v : h_xsh) v = r4nd(r4rng);
      uint8_t* d_wg = dev_copy(h_wg.data(), h_wg.size());
      uint8_t* d_wu = dev_copy(h_wu.data(), h_wu.size());
      float* d_xsh = dev_copy(h_xsh.data(), h_xsh.size() * sizeof(float));
      float *d_gs = nullptr, *d_us = nullptr, *d_hr = nullptr, *d_hg = nullptr;
      VX_CK(cudaMalloc(&d_gs, static_cast<size_t>(fs_sh) * sizeof(float)));
      VX_CK(cudaMalloc(&d_us, static_cast<size_t>(fs_sh) * sizeof(float)));
      VX_CK(cudaMalloc(&d_hr, static_cast<size_t>(fs_sh) * sizeof(float)));
      VX_CK(cudaMalloc(&d_hg, static_cast<size_t>(fs_sh) * sizeof(float)));
      exec::WindowHeader wh1{1, 1, 1, 0};
      exec::WindowHeader* dwh1 = dev_copy(&wh1, sizeof(wh1));
      GemvArgs ag{};
      ag.hdr = dwh1; ag.rows = 1; ag.ncols = K_sh; ag.total_rows = 2 * fs_sh; ag.x = d_xsh; ag.ldx = K_sh; ag.nseg = 2;
      ag.seg[0] = {d_wg, rb_sh, fs_sh, d_gs, fs_sh, EPI_NONE};
      ag.seg[1] = {d_wu, rb_sh, fs_sh, d_us, fs_sh, EPI_NONE};
      {
        dense::ScopedSm61Dp4aDisable ref_fp32_guard(true);
        dense::launch_gemv2(T_Q8_0, ag, 1, nullptr);
      }
      silu_mul_kernel<<<(fs_sh + 255) / 256, 256>>>(dwh1, d_gs, d_us, fs_sh, d_hr);
      const bool ok_sh = dense::try_launch_shared_gu_silu_q8_r1(
          dwh1, T_Q8_0, T_Q8_0, d_wg, d_wu, rb_sh, rb_sh, K_sh, fs_sh, 1, d_xsh, d_hg, nullptr);
      VX_CK(cudaGetLastError());
      std::vector<float> hhr(fs_sh), hhg(fs_sh);
      VX_CK(cudaMemcpy(hhr.data(), d_hr, fs_sh * sizeof(float), cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hhg.data(), d_hg, fs_sh * sizeof(float), cudaMemcpyDeviceToHost));
      double se = 0.0, sr = 0.0;
      for (int i = 0; i < fs_sh; ++i) {
        const double d = static_cast<double>(hhg[i]) - static_cast<double>(hhr[i]);
        se += d * d;
        sr += static_cast<double>(hhr[i]) * static_cast<double>(hhr[i]);
      }
      worst_sh_rel = std::max(worst_sh_rel, ok_sh ? std::sqrt(se / std::max(sr, 1e-12)) : 1.0);
#if defined(CX_ARCH_PACK_AMPERE)
      // Also verify Ampere v4 128-bit cp.async + 2-limb dp4a Q8_0 R=1 GEMV parity vs FP32 gemv2 (<5e-5 rel-L2).
      if (dense::ampere_q8_r1_dp4a_on()) {
        float* d_g2 = nullptr;
        float* d_u2 = nullptr;
        VX_CK(cudaMalloc(&d_g2, fs_sh * sizeof(float)));
        VX_CK(cudaMalloc(&d_u2, fs_sh * sizeof(float)));
        GemvArgs ag2 = ag;
        ag2.seg[0].y = d_g2;
        ag2.seg[1].y = d_u2;
        dense::launch_gemv2(T_Q8_0, ag2, 1, nullptr);
        std::vector<float> hg1(fs_sh), hg2(fs_sh), hu1(fs_sh), hu2(fs_sh);
        VX_CK(cudaMemcpy(hg1.data(), d_gs, fs_sh * sizeof(float), cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hg2.data(), d_g2, fs_sh * sizeof(float), cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hu1.data(), d_us, fs_sh * sizeof(float), cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hu2.data(), d_u2, fs_sh * sizeof(float), cudaMemcpyDeviceToHost));
        double de = 0.0, dr = 0.0;
        for (int i = 0; i < fs_sh; ++i) {
          const double eg = static_cast<double>(hg2[i]) - static_cast<double>(hg1[i]);
          const double eu = static_cast<double>(hu2[i]) - static_cast<double>(hu1[i]);
          de += eg * eg + eu * eu;
          dr += static_cast<double>(hg1[i]) * hg1[i] + static_cast<double>(hu1[i]) * hu1[i];
        }
        const double dp4a_rel = std::sqrt(de / std::max(dr, 1e-12));
        ck.line(dp4a_rel < 5e-5,
                std::format("ampere-q8-r1-dp4a (K={} M=2x{}) 2-limb cp.async vs FP32 gemv2 rel-L2 {:.2e}",
                            K_sh, fs_sh, dp4a_rel));
        cudaFree(d_g2);
        cudaFree(d_u2);
      }
#endif
      cudaFree(dwh1); cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_xsh);
      cudaFree(d_gs); cudaFree(d_us); cudaFree(d_hr); cudaFree(d_hg);
    }
    ck.line(worst_sh_rel < 1e-5,
            std::format("r4-shared-gu-silu-q8-r1 (K=2048,2560) vs gemv2+silu rel-L2 {:.2e}", worst_sh_rel));
  }
  // Ampere sm_80+ native zero-shuffle S4 Prefill T64/Dynamic-NB parity check (GGML + FITQ, sk2 ntok=12 & shared ntok=53)
  {
    const int M = 192, K = 512, Nmax = 53;
    const int64_t xrows = pf_x_rows(Nmax);
    std::mt19937 prng(0xAF408086u);
    std::normal_distribution<float> pnd(0.0f, 0.5f);
    std::vector<float> hx(static_cast<size_t>(Nmax) * K);
    for (float& v : hx) v = pnd(prng);
    float* dx = dev_copy(hx.data(), hx.size() * sizeof(float));
    __half *dxh = nullptr, *dxl = nullptr, *dgh = nullptr, *dgl = nullptr;
    float *dxs = nullptr, *dxsum = nullptr, *dgs = nullptr, *dgsum = nullptr, *dy_ref = nullptr, *dy_t64 = nullptr;
    VX_CK(cudaMalloc(&dxh, static_cast<size_t>(xrows) * K * sizeof(__half)));
    VX_CK(cudaMalloc(&dxl, static_cast<size_t>(xrows) * K * sizeof(__half)));
    VX_CK(cudaMalloc(&dgh, static_cast<size_t>(xrows) * K * sizeof(__half)));
    VX_CK(cudaMalloc(&dgl, static_cast<size_t>(xrows) * K * sizeof(__half)));
    VX_CK(cudaMalloc(&dxs, static_cast<size_t>(Nmax) * sizeof(float)));
    VX_CK(cudaMalloc(&dxsum, static_cast<size_t>(Nmax) * (K / 32) * sizeof(float)));
    VX_CK(cudaMalloc(&dgs, static_cast<size_t>(Nmax) * sizeof(float)));
    VX_CK(cudaMalloc(&dgsum, static_cast<size_t>(Nmax) * (K / 32) * sizeof(float)));
    VX_CK(cudaMalloc(&dy_ref, static_cast<size_t>(Nmax) * M * sizeof(float)));
    VX_CK(cudaMalloc(&dy_t64, static_cast<size_t>(Nmax) * M * sizeof(float)));
    pf_prep_x_kernel<<<Nmax, 256>>>(dx, K, K, Nmax, dxh, dxl, dxs, dxsum);
    VX_CK(cudaGetLastError());

    std::vector<int32_t> hord(Nmax);
    std::iota(hord.begin(), hord.end(), 0);
    int32_t* dord = dev_copy(hord.data(), hord.size() * sizeof(int32_t));

    auto run_pf_t64_check = [&](uint32_t ftype) {
      const auto info = ggml_type_info(ftype);
      const int64_t rb = static_cast<int64_t>(*ggml_tensor_bytes(ftype, K));
      std::vector<uint8_t> hw(static_cast<size_t>(M) * static_cast<size_t>(rb));
      for (size_t i = 0; i < hw.size(); ++i) hw[i] = static_cast<uint8_t>(prng() & 0xffu);
      if (ftype == T_BF16) {
        auto* p16 = reinterpret_cast<uint16_t*>(hw.data());
        for (size_t i = 0; i < hw.size() / 2; ++i) p16[i] = static_cast<uint16_t>(0x3C00u + (prng() & 0x03FFu));
      } else {
        const size_t bb = info->block_bytes;
        const size_t d_off = (ftype == T_Q6_K) ? 208u : (ftype == T_Q3_K) ? 108u : (ftype == T_Q2_K) ? 80u : 0u;
        const bool has_dm = (ftype == T_Q4_K || ftype == T_Q5_K || ftype == T_Q2_K);
        const size_t dm_off = (ftype == T_Q2_K) ? 82u : 2u;
        for (size_t off = 0; off < hw.size(); off += bb) {
          const uint16_t hsc = static_cast<uint16_t>(0x2400u + ((off / bb) & 0x01FFu));
          hw[off + d_off + 0] = static_cast<uint8_t>(hsc & 0xffu);
          hw[off + d_off + 1] = static_cast<uint8_t>(hsc >> 8);
          if (has_dm) {
            const uint16_t hdm = static_cast<uint16_t>(0x2000u + (((off / bb) * 3u) & 0x01FFu));
            hw[off + dm_off + 0] = static_cast<uint8_t>(hdm & 0xffu);
            hw[off + dm_off + 1] = static_cast<uint8_t>(hdm >> 8);
          }
        }
      }
      uint8_t* dw = dev_copy(hw.data(), hw.size());
      const bool is_fq = quant::fitq::is_fitq(static_cast<int>(ftype));

      double e_sk2 = 0.0, e_sh = 0.0;
      bool ran = false;
      for (int ntok : {12, 53}) {
        PfTile htl{reinterpret_cast<uint64_t>(dw), 0, ntok};
        int32_t hnt[2] = {1, ntok};
        PfTile* dtl = dev_copy(&htl, sizeof(htl));
        int32_t* dnt = dev_copy(hnt, sizeof(hnt));

        PfGemmArgs a_ref{};
        a_ref.w = dw;
        a_ref.row_bytes = rb;
        a_ref.M = M;
        a_ref.K = K;
        a_ref.n_tok = ntok;
        a_ref.xh = dxh;
        a_ref.xl = dxl;
        a_ref.xs = dxs;
        a_ref.xsum = dxsum;
        a_ref.y = dy_ref;
        a_ref.ldy = M;
        a_ref.hilo = 1;
        a_ref.sk = 0;

        PfGemmArgs a_t64 = a_ref;
        a_t64.w = nullptr;
        a_t64.tiles = dtl;
        a_t64.n_tiles = dnt;
        a_t64.order = dord;
        a_t64.pos_x = 1;
        a_t64.pos_o = 1;
        a_t64.y = dy_t64;
        if (is_fq) {
          pf_fitq_gather_x_kernel<<<(ntok + 7) / 8, 256>>>(dxh, dxl, dxs, dord, ntok, K, 1, 1, dgh, dgl, dgs, dgsum, dnt);
          a_t64.xh = dgh;
          a_t64.xl = dgl;
          a_t64.xs = dgs;
          a_t64.xsum = dgsum;
          a_t64.fitq_prerot = 1;
        }
        VX_CK(cudaMemset(dy_ref, 0, static_cast<size_t>(ntok) * M * sizeof(float)));
        VX_CK(cudaMemset(dy_t64, 0, static_cast<size_t>(ntok) * M * sizeof(float)));

        const dim3 g_t64(static_cast<unsigned>((M + kPfRows - 1) / kPfRows), 1u);
        if (!pf_launch_ampere_t64_kcheck(ftype, a_t64, g_t64, nullptr)) {
          cudaFree(dtl);
          cudaFree(dnt);
          break;
        }
        ran = true;
        const dim3 g_ref(static_cast<unsigned>((M + kPfRows - 1) / kPfRows),
                         static_cast<unsigned>((ntok + kPfTok - 1) / kPfTok));
        pf_launch(ftype, a_ref, g_ref, nullptr);
        VX_CK(cudaGetLastError());

        std::vector<float> hr(static_cast<size_t>(ntok) * M), ht(static_cast<size_t>(ntok) * M);
        VX_CK(cudaMemcpy(hr.data(), dy_ref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(ht.data(), dy_t64, ht.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double se = 0.0, sr = 0.0;
        for (size_t i = 0; i < hr.size(); ++i) {
          const double dv = static_cast<double>(ht[i]) - static_cast<double>(hr[i]);
          se += dv * dv;
          sr += static_cast<double>(hr[i]) * static_cast<double>(hr[i]);
        }
        const double rel = std::sqrt(se / std::max(sr, 1e-12));
        if (ntok == 12) e_sk2 = rel;
        else e_sh = rel;
        cudaFree(dtl);
        cudaFree(dnt);
      }
      if (ran) {
        ck.line(e_sk2 < 1e-4 && e_sh < 1e-4,
                std::format("ampere-pf-t64 {:8} 192x512 zero-shfl m16n8k16 rel-L2 sk2(12) {:.2e}, shared(53) {:.2e}",
                            ggml_type_name(ftype), e_sk2, e_sh));
      }
      cudaFree(dw);
    };

    for (uint32_t ft : {static_cast<uint32_t>(T_Q8_0), static_cast<uint32_t>(T_Q6_K),
                        static_cast<uint32_t>(T_Q5_K), static_cast<uint32_t>(T_Q4_K),
                        static_cast<uint32_t>(T_Q3_K), static_cast<uint32_t>(T_Q2_K),
                        static_cast<uint32_t>(T_IQ4_NL), static_cast<uint32_t>(T_IQ2_S),
                        static_cast<uint32_t>(T_BF16), static_cast<uint32_t>(T_FITQ_T2),
                        static_cast<uint32_t>(T_FITQ_T3), static_cast<uint32_t>(T_FITQ_T4),
                        static_cast<uint32_t>(T_FITQ_T5)}) {
      run_pf_t64_check(ft);
    }
    cudaFree(dord);
    cudaFree(dx);
    cudaFree(dxh);
    cudaFree(dxl);
    cudaFree(dgh);
    cudaFree(dgl);
    cudaFree(dxs);
    cudaFree(dxsum);
    cudaFree(dgs);
    cudaFree(dgsum);
    cudaFree(dy_ref);
    cudaFree(dy_t64);
  }
  // NL3 (51 NL3_32, 52 NL3_16, 53 NL3_8) encode -> dequant_row_l4 -> gulop_g3_kernel & gulop_g3_imma16832_kernel
  {
    const int n_embd = 2560, n_ff = 640;
    std::vector<float> g4(4 * n_embd), u4(4 * n_embd), x_in(n_embd);
    for (auto& v : g4) v = 0.4f * nd(rng);
    for (auto& v : u4) v = 0.4f * nd(rng);
    for (auto& v : x_in) v = nd(rng);
    exec::WindowHeader hdr{1, 1, 1, 0};
    exec::WindowHeader* dh = nullptr;
    uint64_t* dcp = nullptr;
    hc3::Groups* dG = nullptr;
    float *dx = nullptr, *dgate = nullptr, *dup = nullptr, *dpf_nl = nullptr;
    __half *d_nl_xh = nullptr, *d_nl_xl = nullptr;
    float *d_nl_xs = nullptr, *d_nl_xsum = nullptr;
    hc3::block_q8_1 *dxq = nullptr, *dxq2 = nullptr;
    VX_CK(cudaMalloc(&dh, sizeof hdr));
    VX_CK(cudaMemcpy(dh, &hdr, sizeof hdr, cudaMemcpyHostToDevice));
    VX_CK(cudaMalloc(&dcp, 8));
    VX_CK(cudaMalloc(&dG, sizeof(hc3::Groups)));
    VX_CK(cudaMalloc(&dx, n_embd * 4));
    VX_CK(cudaMemcpy(dx, x_in.data(), n_embd * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMalloc(&dxq, (n_embd / 32) * sizeof(hc3::block_q8_1)));
    VX_CK(cudaMalloc(&dxq2, (n_embd / 32) * sizeof(hc3::block_q8_1)));
    VX_CK(cudaMalloc(&dgate, n_ff * 4));
    VX_CK(cudaMalloc(&dup, n_ff * 4));
    VX_CK(cudaMalloc(&dpf_nl, n_ff * 4));
    VX_CK(cudaMalloc(&d_nl_xh, pf_x_rows(1) * n_embd * sizeof(__half)));
    VX_CK(cudaMalloc(&d_nl_xl, pf_x_rows(1) * n_embd * sizeof(__half)));
    VX_CK(cudaMalloc(&d_nl_xs, sizeof(float)));
    VX_CK(cudaMalloc(&d_nl_xsum, (n_embd / 32) * sizeof(float)));
    pf_prep_x_kernel<<<1, 256>>>(dx, n_embd, n_embd, 1, d_nl_xh, d_nl_xl, d_nl_xs, d_nl_xsum);
    for (int nl_type : {51, 52, 53, 56, 57}) {
      const bool is_nl4 = lane::is_nl4(nl_type);
      const int gb = is_nl4 ? quant::nl4::group_bytes(nl_type) : quant::nl3::group_bytes(nl_type);
      const int64_t slab = static_cast<int64_t>(n_ff / 4) * gb;
      std::vector<uint8_t> g_grp(gb), u_grp(gb), blob(static_cast<size_t>(2 * slab));
      if (is_nl4) {
        quant::nl4::quantize_group4_nl4(nl_type, g4.data(), g_grp.data());
        quant::nl4::quantize_group4_nl4(nl_type, u4.data(), u_grp.data());
      } else {
        quant::nl3::quantize_group4_nl3(nl_type, g4.data(), g_grp.data());
        quant::nl3::quantize_group4_nl3(nl_type, u4.data(), u_grp.data());
      }
      for (int grp = 0; grp < n_ff / 4; ++grp) {
        std::memcpy(blob.data() + static_cast<size_t>(grp) * gb, g_grp.data(), gb);
        std::memcpy(blob.data() + slab + static_cast<size_t>(grp) * gb, u_grp.data(), gb);
      }
      uint8_t* dblob = dev_copy(blob.data(), blob.size());
      const uint64_t bptr = reinterpret_cast<uint64_t>(dblob);
      VX_CK(cudaMemcpy(dcp, &bptr, 8, cudaMemcpyHostToDevice));
      hc3::prep_kernel<<<1 + (n_embd + 255) / 256, 256>>>(dh, dcp, 1, 1, dG, dx, n_embd, dxq, dxq2);
      hc3::Layout L{};
      L.up_off = slab, L.down_off = 2 * slab, L.gu_row = gb / 4, L.d_row = 0, L.n_ff = n_ff, L.n_embd = n_embd, L.gu_type = nl_type;
      PfGemmArgs pfnl{};
      pfnl.w = dblob, pfnl.row_bytes = gb / 4, pfnl.M = n_ff, pfnl.K = n_embd;
      pfnl.xh = d_nl_xh, pfnl.xl = d_nl_xl, pfnl.xs = d_nl_xs, pfnl.xsum = d_nl_xsum;
      pfnl.n_tok = 1, pfnl.y = dpf_nl, pfnl.ldy = n_ff, pfnl.hilo = 1, pfnl.sk = 0;
      const dim3 nl_grid(static_cast<unsigned>((n_ff + kPfRows - 1) / kPfRows), 1);
      Dims nl_d{};
      nl_d.H = n_embd, nl_d.ff = n_ff, nl_d.n_used = 1, nl_d.n_expert = 1;
      float* d_gu2_h = nullptr;
      VX_CK(cudaMalloc(&d_gu2_h, n_ff * 4));
      dense::launch_expert_gate_up2(nl_type, dh, dcp, slab, dx, nl_d, d_gu2_h, 1, nullptr);
      if (nl_type == 51) {
        hc3::gulop_g3_kernel<32, 2><<<16, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, dxq, dxq2, L, dgate, dup, 1, 1);
        pf_gemm_nl3_kernel<51, true, false><<<nl_grid, kPfThreads>>>(pfnl);
      } else if (nl_type == 52) {
        hc3::gulop_g3_kernel<16, 2><<<16, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, dxq, dxq2, L, dgate, dup, 1, 1);
        pf_gemm_nl3_kernel<52, true, false><<<nl_grid, kPfThreads>>>(pfnl);
      } else if (nl_type == 53) {
        hc3::gulop_g3_kernel<8, 2><<<16, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, dxq, dxq2, L, dgate, dup, 1, 1);
        pf_gemm_nl3_kernel<53, true, false><<<nl_grid, kPfThreads>>>(pfnl);
      } else if (nl_type == 56) {
        hc3::gulop_g4_kernel<32, 2><<<16, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, dxq, dxq2, L, dgate, dup, 1, 1);
        pf_gemm_nl3_kernel<56, true, false><<<nl_grid, kPfThreads>>>(pfnl);
      } else {
        hc3::gulop_g4_kernel<16, 2><<<16, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, dxq, dxq2, L, dgate, dup, 1, 1);
        pf_gemm_nl3_kernel<57, true, false><<<nl_grid, kPfThreads>>>(pfnl);
      }
      VX_CK(cudaGetLastError());
      std::vector<float> h_gate(n_ff), h_up(n_ff), h_pf(n_ff), h_gu2(n_ff), row_deq(n_embd);
      VX_CK(cudaMemcpy(h_gate.data(), dgate, n_ff * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(h_up.data(), dup, n_ff * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(h_pf.data(), dpf_nl, n_ff * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(h_gu2.data(), d_gu2_h, n_ff * 4, cudaMemcpyDeviceToHost));
      cudaFree(d_gu2_h);
      double max_err = 0, max_pf_err = 0, max_gu2_err = 0;
      double sag_v[4] = {}, sau_v[4] = {};
      for (int r = 0; r < 4; ++r) {
        quant::dequant_row_l4(static_cast<uint32_t>(nl_type), blob.data(), r, row_deq.data(), n_embd);
        double sg = 0, sag = 0, su = 0, sau = 0;
        for (int i = 0; i < n_embd; ++i) {
          const double pg = static_cast<double>(row_deq[i]) * x_in[i];
          sg += pg, sag += std::fabs(pg);
        }
        quant::dequant_row_l4(static_cast<uint32_t>(nl_type), blob.data() + slab, r, row_deq.data(), n_embd);
        for (int i = 0; i < n_embd; ++i) {
          const double pu = static_cast<double>(row_deq[i]) * x_in[i];
          su += pu, sau += std::fabs(pu);
        }
        sag_v[r] = sag;
        sau_v[r] = sau;
        const double silu_sg = sg / (1.0 + std::exp(-sg));
        const double silu_ref = silu_sg * su;
        const double silu_scale = std::max({std::fabs(silu_ref), std::fabs(su) * sag, std::fabs(silu_sg) * sau, 1e-6});
        max_err = std::max(max_err, std::fabs(h_gate[r] - sg) / std::max(sag, 1e-6));
        max_err = std::max(max_err, std::fabs(h_up[r] - su) / std::max(sau, 1e-6));
        max_pf_err = std::max(max_pf_err, std::fabs(h_pf[r] - sg) / std::max(sag, 1e-6));
        max_gu2_err = std::max(max_gu2_err, std::fabs(h_gu2[r] - silu_ref) / silu_scale);
      }
      double max_imma_err = 0.0;
      if (is_nl4) {
        float *dg_im = nullptr, *du_im = nullptr;
        VX_CK(cudaMalloc(&dg_im, n_ff * 4));
        VX_CK(cudaMalloc(&du_im, n_ff * 4));
        if (nl_type == 56)
          hc3::gulop_g4_imma16832_cta_kernel<32, 2><<<16, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, dxq, dxq2, L, dg_im, du_im, 1);
        else
          hc3::gulop_g4_imma16832_cta_kernel<16, 2><<<16, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, dxq, dxq2, L, dg_im, du_im, 1);
        VX_CK(cudaGetLastError());
        std::vector<float> hg_im(n_ff), hu_im(n_ff);
        VX_CK(cudaMemcpy(hg_im.data(), dg_im, n_ff * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hu_im.data(), du_im, n_ff * 4, cudaMemcpyDeviceToHost));
        cudaFree(dg_im), cudaFree(du_im);
        for (int r = 0; r < 4; ++r) {
          max_imma_err = std::max(max_imma_err, static_cast<double>(std::fabs(hg_im[r] - h_gate[r])) / std::max(sag_v[r], 1e-6));
          max_imma_err = std::max(max_imma_err, static_cast<double>(std::fabs(hu_im[r] - h_up[r])) / std::max(sau_v[r], 1e-6));
        }
      }
      const int gr_val = is_nl4 ? quant::nl4::grain(nl_type) : quant::nl3::grain(nl_type);
      ck.line(max_err < 1e-4 && max_pf_err < 2e-6 && max_gu2_err < 1e-5 && max_imma_err < 1e-5,
              std::format("{} {:8} 640x2560 gate+up gulop<{}> {:.2e}, gu2 {:.2e}, pf_gemm {:.2e}, imma {:.2e}",
                          is_nl4 ? "nl4-g4 " : "nl3-g3 ", ggml_type_name(static_cast<uint32_t>(nl_type)), gr_val,
                          max_err, max_gu2_err, max_pf_err, max_imma_err));
      cudaFree(dblob);
    }
    cudaFree(dh), cudaFree(dcp), cudaFree(dG), cudaFree(dx), cudaFree(dxq), cudaFree(dxq2), cudaFree(dgate), cudaFree(dup), cudaFree(dpf_nl);
    cudaFree(d_nl_xh), cudaFree(d_nl_xl), cudaFree(d_nl_xs), cudaFree(d_nl_xsum);

    // IMMA.16832 INT8 Tensor Core tile check
    int cc_maj = 7, cc_min = 0;
    VX_CK(cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, device));
    VX_CK(cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, device));
    if (cc_maj * 10 + cc_min >= 80) {
      std::vector<int8_t> A_i8(16 * 32), B_i8(8 * 32);
      for (size_t i = 0; i < A_i8.size(); ++i) A_i8[i] = static_cast<int8_t>((static_cast<int>(i * 17 + 3) % 101) - 50);
      for (size_t i = 0; i < B_i8.size(); ++i) B_i8[i] = static_cast<int8_t>((static_cast<int>(i * 29 + 7) % 101) - 50);
      int32_t *dA = nullptr, *dB = nullptr, *dD = nullptr;
      VX_CK(cudaMalloc(&dA, 16 * 32));
      VX_CK(cudaMalloc(&dB, 8 * 32));
      VX_CK(cudaMalloc(&dD, 16 * 8 * 4));
      VX_CK(cudaMemcpy(dA, A_i8.data(), 16 * 32, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(dB, B_i8.data(), 8 * 32, cudaMemcpyHostToDevice));
      hc3::gulop_g3_imma16832_kernel<<<1, 32>>>(dA, dB, dD);
      VX_CK(cudaGetLastError());
      std::vector<int32_t> hD(16 * 8);
      VX_CK(cudaMemcpy(hD.data(), dD, 16 * 8 * 4, cudaMemcpyDeviceToHost));
      int imma_diffs = 0;
      for (int m = 0; m < 16; ++m)
        for (int n = 0; n < 8; ++n) {
          int32_t ref = 0;
          for (int k = 0; k < 32; ++k) ref += static_cast<int32_t>(A_i8[m * 32 + k]) * static_cast<int32_t>(B_i8[n * 32 + k]);
          if (hD[m * 8 + n] != ref) ++imma_diffs;
        }
      ck.line(imma_diffs == 0, std::format("imma    gulop_g3_imma16832_kernel 16x8x32 s8->s32: {} of 128 elements differ", imma_diffs));
      cudaFree(dA), cudaFree(dB), cudaFree(dD);
    } else {
      ck.line(true, std::format("imma    gulop_g3_imma16832_kernel skipped on sm_{}{} (requires sm_80+)", cc_maj, cc_min));
    }
  }
  // Multi-token routed expert (gulop_kernel & gulop_g3_kernel) MULTI_OPT=false vs MULTI_OPT=true bit-exactness + A/B timing,
  // plus Blackwell sm_120a 5th-gen FP4 Tensor Core check & Opt 1 / Opt 2 A/B benchmarks
  {
    const int n_embd = 2560, n_ff = 640;
    const int ng_chk = 4, ep_chk = 8, ne_chk = ng_chk * ep_chk;
    const int64_t rgu21 = static_cast<int64_t>(*ggml_tensor_bytes(T_IQ3_S, n_embd));
    const int64_t slab21 = rgu21 * n_ff;
    const int gb51 = quant::nl3::group_bytes(51);
    const int64_t slab51 = static_cast<int64_t>(n_ff / 4) * gb51;

    std::vector<uint8_t> h_blob21(static_cast<size_t>(ng_chk) * 2 * slab21, 0u);
    {
      const int nblk21 = n_embd / 256;
      for (size_t i = 0; i < h_blob21.size(); ++i) h_blob21[i] = static_cast<uint8_t>(rng() & 0xffu);
      for (int g = 0; g < ng_chk; ++g) {
        for (int s = 0; s < 2; ++s) {
          uint8_t* sb = h_blob21.data() + (static_cast<size_t>(g) * 2 + s) * slab21;
          for (int r = 0; r < n_ff; ++r) {
            for (int blk = 0; blk < nblk21; ++blk) {
              uint8_t* b = sb + static_cast<size_t>(r) * rgu21 + static_cast<size_t>(blk) * 110;
              const uint16_t d16 = static_cast<uint16_t>(0x3400u + ((g * 97 + s * 53 + r * 31 + blk * 17) & 0x03ffu));
              b[0] = static_cast<uint8_t>(d16 & 0xffu);
              b[1] = static_cast<uint8_t>(d16 >> 8);
            }
          }
        }
      }
    }
    std::vector<uint8_t> h_blob51(static_cast<size_t>(ng_chk) * 2 * slab51, 0u);
    {
      constexpr int kTemplates = 16;
      std::vector<uint8_t> tmpl(static_cast<size_t>(kTemplates) * gb51);
      std::vector<float> src4(static_cast<size_t>(4) * n_embd);
      for (int t = 0; t < kTemplates; ++t) {
        for (auto& v : src4) v = 0.35f * nd(rng);
        quant::nl3::quantize_group4_nl3(51, src4.data(), tmpl.data() + static_cast<size_t>(t) * gb51);
      }
      for (int g = 0; g < ng_chk; ++g) {
        for (int s = 0; s < 2; ++s) {
          uint8_t* sb = h_blob51.data() + (static_cast<size_t>(g) * 2 + s) * slab51;
          for (int grp = 0; grp < n_ff / 4; ++grp) {
            const int t = (g * 7 + s * 3 + grp * 5) % kTemplates;
            std::memcpy(sb + static_cast<size_t>(grp) * gb51, tmpl.data() + static_cast<size_t>(t) * gb51, gb51);
          }
        }
      }
    }
    uint8_t* d_blob21 = dev_copy(h_blob21.data(), h_blob21.size());
    uint8_t* d_blob51 = dev_copy(h_blob51.data(), h_blob51.size());

    hc3::Groups hG{};
    hG.n_groups = ng_chk;
    hG.n_entries = ne_chk;
    for (int g = 0; g <= ng_chk; ++g) hG.grp_start[g] = g * ep_chk;
    for (int e = 0; e < ne_chk; ++e) {
      hG.ent_tok[e] = e;
      hG.ent_dst[e] = e;
      hG.cell_ent[e] = e;
    }
    hc3::Groups* dG = nullptr;
    VX_CK(cudaMalloc(&dG, sizeof(hc3::Groups)));

    std::vector<float> h_x(static_cast<size_t>(ne_chk) * n_embd);
    for (auto& v : h_x) v = 0.25f * nd(rng);
    float* d_x = nullptr;
    hc3::block_q8_1* d_xq = nullptr;
    VX_CK(cudaMalloc(&d_x, h_x.size() * 4));
    VX_CK(cudaMalloc(&d_xq, static_cast<size_t>(ne_chk) * (n_embd / 32) * sizeof(hc3::block_q8_1)));
    VX_CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
    exec::WindowHeader hdr{1, 1, 1, 0};
    exec::WindowHeader* dh = nullptr;
    uint64_t* dcp = nullptr;
    VX_CK(cudaMalloc(&dh, sizeof hdr));
    VX_CK(cudaMemcpy(dh, &hdr, sizeof hdr, cudaMemcpyHostToDevice));
    VX_CK(cudaMalloc(&dcp, 8));
    const uint64_t bptr21 = reinterpret_cast<uint64_t>(d_blob21);
    VX_CK(cudaMemcpy(dcp, &bptr21, 8, cudaMemcpyHostToDevice));
    hc3::prep_kernel<<<1 + static_cast<unsigned>((ne_chk * n_embd + 255) / 256), 256>>>(
        dh, dcp, 1, 1, dG, d_x, static_cast<int64_t>(ne_chk) * n_embd, d_xq, nullptr);

    float *dg0 = nullptr, *du0 = nullptr, *dg1 = nullptr, *du1 = nullptr;
    VX_CK(cudaMalloc(&dg0, static_cast<size_t>(ne_chk) * n_ff * 4));
    VX_CK(cudaMalloc(&du0, static_cast<size_t>(ne_chk) * n_ff * 4));
    VX_CK(cudaMalloc(&dg1, static_cast<size_t>(ne_chk) * n_ff * 4));
    VX_CK(cudaMalloc(&du1, static_cast<size_t>(ne_chk) * n_ff * 4));

    for (int g = 0; g < ng_chk; ++g)
      hG.grp_ptr[g] = reinterpret_cast<unsigned long long>(d_blob21 + static_cast<size_t>(g) * 2 * slab21);
    VX_CK(cudaMemcpy(dG, &hG, sizeof(hc3::Groups), cudaMemcpyHostToDevice));
    hc3::Layout L21{slab21, 2 * slab21, rgu21, 0, n_ff, n_embd, T_IQ3_S, T_IQ4_NL};
    hc3::gulop_kernel<21, 1, true, false><<<24, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, d_xq, nullptr, L21, dg0, du0, 1);
    hc3::gulop_kernel<21, 1, true, true><<<24, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, d_xq, nullptr, L21, dg1, du1, 1);
    VX_CK(cudaGetLastError());
    std::vector<float> hg0(static_cast<size_t>(ne_chk) * n_ff), hu0(hg0.size()), hg1(hg0.size()), hu1(hg0.size());
    VX_CK(cudaMemcpy(hg0.data(), dg0, hg0.size() * 4, cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(hu0.data(), du0, hu0.size() * 4, cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(hg1.data(), dg1, hg1.size() * 4, cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(hu1.data(), du1, hu1.size() * 4, cudaMemcpyDeviceToHost));
    size_t diff21 = 0;
    for (size_t i = 0; i < hg0.size(); ++i) {
      diff21 += (std::memcmp(&hg0[i], &hg1[i], 4) != 0) + (std::memcmp(&hu0[i], &hu1[i], 4) != 0);
    }

    for (int g = 0; g < ng_chk; ++g)
      hG.grp_ptr[g] = reinterpret_cast<unsigned long long>(d_blob51 + static_cast<size_t>(g) * 2 * slab51);
    VX_CK(cudaMemcpy(dG, &hG, sizeof(hc3::Groups), cudaMemcpyHostToDevice));
    hc3::Layout L51{slab51, 2 * slab51, gb51 / 4, 0, n_ff, n_embd, 51, T_IQ4_NL};
    hc3::gulop_g3_kernel<32, 1, false><<<24, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, d_xq, nullptr, L51, dg0, du0, 1, 0);
    hc3::gulop_g3_kernel<32, 1, true><<<24, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, d_xq, nullptr, L51, dg1, du1, 1, 1);
    VX_CK(cudaGetLastError());
    VX_CK(cudaMemcpy(hg0.data(), dg0, hg0.size() * 4, cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(hu0.data(), du0, hu0.size() * 4, cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(hg1.data(), dg1, hg1.size() * 4, cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(hu1.data(), du1, hu1.size() * 4, cudaMemcpyDeviceToHost));
    size_t diff51 = 0;
    for (size_t i = 0; i < hg0.size(); ++i) {
      diff51 += (std::memcmp(&hg0[i], &hg1[i], 4) != 0) + (std::memcmp(&hu0[i], &hu1[i], 4) != 0);
    }
    ck.line(diff21 == 0 && diff51 == 0,
            std::format("gul-opt multi-token expert ({} groups x {} tokens): gulop<IQ3_S> bit diffs {}, gulop_g3<NL3_32> bit diffs {}",
                        ng_chk, ep_chk, diff21, diff51));

    int cc_maj2 = 7, cc_min2 = 0, n_sms = 20;
    VX_CK(cudaDeviceGetAttribute(&cc_maj2, cudaDevAttrComputeCapabilityMajor, device));
    VX_CK(cudaDeviceGetAttribute(&cc_min2, cudaDevAttrComputeCapabilityMinor, device));
    VX_CK(cudaDeviceGetAttribute(&n_sms, cudaDevAttrMultiProcessorCount, device));
    if (cc_maj2 == 12 && cc_min2 == 0) {
      float* d_fp4_out = nullptr;
      VX_CK(cudaMalloc(&d_fp4_out, 3 * sizeof(float)));
      VX_CK(cudaMemset(d_fp4_out, 0, 3 * sizeof(float)));
      blackwell_fp4_tc_check_kernel<<<1, 32>>>(d_fp4_out);
      VX_CK(cudaGetLastError());
      float h_fp4_out[3] = {0.f, 0.f, 0.f};
      VX_CK(cudaMemcpy(h_fp4_out, d_fp4_out, sizeof(h_fp4_out), cudaMemcpyDeviceToHost));
      cudaFree(d_fp4_out);
      const bool ok_fp4 = (h_fp4_out[0] == 64.0f && h_fp4_out[1] == 64.0f && h_fp4_out[2] == 96.0f);
      ck.line(ok_fp4, std::format("fp4-tc  Blackwell sm_{}{} 5th-gen FP4 MMA: m16n8k64.mxfp4.ue8m0={:.1f} (want 64), m16n8k64.nvfp4.ue4m3(1.0)={:.1f} (want 64), m16n8k64.nvfp4.ue4m3(1.5)={:.1f} (want 96)",
                                  cc_maj2, cc_min2, h_fp4_out[0], h_fp4_out[1], h_fp4_out[2]));
    } else {
      ck.line(true, std::format("fp4-tc  Blackwell 5th-gen FP4 MMA skipped on sm_{}{} (requires sm_120a)", cc_maj2, cc_min2));
    }

    if (timing) {
      cudaEvent_t ev0, ev1;
      VX_CK(cudaEventCreate(&ev0));
      VX_CK(cudaEventCreate(&ev1));
      auto bench_ab = [&](auto&& fn_a, auto&& fn_b, int reps) -> std::pair<double, double> {
        for (int w = 0; w < 3; ++w) { fn_a(); fn_b(); }
        VX_CK(cudaDeviceSynchronize());
        double sum_a = 0, sum_b = 0;
        for (int pair = 0; pair < 4; ++pair) {
          float ms_a = 0, ms_b = 0;
          VX_CK(cudaEventRecord(ev0));
          for (int r = 0; r < reps; ++r) fn_a();
          VX_CK(cudaEventRecord(ev1));
          VX_CK(cudaEventSynchronize(ev1));
          VX_CK(cudaEventElapsedTime(&ms_a, ev0, ev1));
          VX_CK(cudaEventRecord(ev0));
          for (int r = 0; r < reps; ++r) fn_b();
          VX_CK(cudaEventRecord(ev1));
          VX_CK(cudaEventSynchronize(ev1));
          VX_CK(cudaEventElapsedTime(&ms_b, ev0, ev1));
          sum_a += ms_a * 1e3 / reps;
          sum_b += ms_b * 1e3 / reps;
        }
        return {sum_a / 4.0, sum_b / 4.0};
      };

      // Opt 1-A: Multi-token routed expert (16 experts x 8 tokens/expert and 8 experts x 16 tokens/expert)
      const int max_ne = 128;
      float *d_bg = nullptr, *d_bu = nullptr;
      hc3::block_q8_1* d_bxq = nullptr;
      VX_CK(cudaMalloc(&d_bg, static_cast<size_t>(max_ne) * n_ff * 4));
      VX_CK(cudaMalloc(&d_bu, static_cast<size_t>(max_ne) * n_ff * 4));
      VX_CK(cudaMalloc(&d_bxq, static_cast<size_t>(max_ne) * (n_embd / 32) * sizeof(hc3::block_q8_1)));
      VX_CK(cudaMemset(d_bxq, 0, static_cast<size_t>(max_ne) * (n_embd / 32) * sizeof(hc3::block_q8_1)));
      std::vector<uint8_t*> exp21(16), exp51(16);
      for (int i = 0; i < 16; ++i) {
        exp21[i] = dev_copy(h_blob21.data() + static_cast<size_t>(i % ng_chk) * 2 * slab21, static_cast<size_t>(2 * slab21));
        exp51[i] = dev_copy(h_blob51.data() + static_cast<size_t>(i % ng_chk) * 2 * slab51, static_cast<size_t>(2 * slab51));
      }
      const unsigned grid_gu = static_cast<unsigned>((cc_maj2 >= 12 ? 2 : 3) * n_sms);
      for (int ep : {8, 16}) {
        const int ng_b = max_ne / ep;
        hc3::Groups bG{};
        bG.n_groups = ng_b;
        bG.n_entries = max_ne;
        for (int g = 0; g <= ng_b; ++g) bG.grp_start[g] = g * ep;
        for (int e = 0; e < max_ne; ++e) { bG.ent_tok[e] = e; bG.ent_dst[e] = e; bG.cell_ent[e] = e; }

        for (int g = 0; g < ng_b; ++g) bG.grp_ptr[g] = reinterpret_cast<unsigned long long>(exp21[g]);
        VX_CK(cudaMemcpy(dG, &bG, sizeof(hc3::Groups), cudaMemcpyHostToDevice));
        auto [us21_before, us21_after] = bench_ab(
            [&] { hc3::gulop_kernel<21, 1, true, false><<<grid_gu, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, d_bxq, nullptr, L21, d_bg, d_bu, 1); },
            [&] { hc3::gulop_kernel<21, 1, true, true><<<grid_gu, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, d_bxq, nullptr, L21, d_bg, d_bu, 1); },
            40);
        const double bytes21 = static_cast<double>(ng_b) * (2.0 * slab21);
        std::printf("ab-opt1 gulop<IQ3_S_L4>(%2d exps x %2d tok/exp = 128): Before %6.1f us (%5.1f GB/s) -> After %6.1f us (%5.1f GB/s)  [%.2fx, %+.1f%%]\n",
                    ng_b, ep, us21_before, bytes21 / (us21_before * 1e-6) / 1e9, us21_after, bytes21 / (us21_after * 1e-6) / 1e9,
                    us21_before / us21_after, (us21_before / us21_after - 1.0) * 100.0);

        for (int g = 0; g < ng_b; ++g) bG.grp_ptr[g] = reinterpret_cast<unsigned long long>(exp51[g]);
        VX_CK(cudaMemcpy(dG, &bG, sizeof(hc3::Groups), cudaMemcpyHostToDevice));
        auto [us51_before, us51_after] = bench_ab(
            [&] { hc3::gulop_g3_kernel<32, 1, false><<<grid_gu, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, d_bxq, nullptr, L51, d_bg, d_bu, 1, 0); },
            [&] { hc3::gulop_g3_kernel<32, 1, true><<<grid_gu, 256>>>(dG->grp_ptr, dG->grp_start, &dG->n_groups, dG->ent_tok, d_bxq, nullptr, L51, d_bg, d_bu, 1, 1); },
            40);
        const double bytes51 = static_cast<double>(ng_b) * (2.0 * slab51);
        std::printf("ab-opt1 gulop_g3<NL3>  (%2d exps x %2d tok/exp = 128): Before %6.1f us (%5.1f GB/s) -> After %6.1f us (%5.1f GB/s)  [%.2fx, %+.1f%%]\n",
                    ng_b, ep, us51_before, bytes51 / (us51_before * 1e-6) / 1e9, us51_after, bytes51 / (us51_after * 1e-6) / 1e9,
                    us51_before / us51_after, (us51_before / us51_after - 1.0) * 100.0);
      }
      for (int i = 0; i < 16; ++i) { cudaFree(exp21[i]); cudaFree(exp51[i]); }
      cudaFree(d_bg); cudaFree(d_bu); cudaFree(d_bxq);

      // Opt 1-B: IMMA.16832 INT8 Tensor Core vs DP4A on 16x8x32 multi-token tile loop
      if (cc_maj2 * 10 + cc_min2 >= 80) {
        int32_t *d_ia = nullptr, *d_ib = nullptr, *d_id = nullptr;
        const size_t id_elems = static_cast<size_t>(std::max(1024, 16 * n_sms));
        VX_CK(cudaMalloc(&d_ia, 8192 * sizeof(int32_t)));
        VX_CK(cudaMalloc(&d_ib, 2048 * sizeof(int32_t)));
        VX_CK(cudaMalloc(&d_id, id_elems * sizeof(int32_t)));
        VX_CK(cudaMemset(d_ia, 1, 8192 * sizeof(int32_t)));
        VX_CK(cudaMemset(d_ib, 1, 2048 * sizeof(int32_t)));
        const int blocks_imma = 2 * n_sms, k_iters = 160;
        auto [us_dp4a, us_imma] = bench_ab(
            [&] { bench_g3_multi_imma_vs_dp4a_kernel<false><<<blocks_imma, 256>>>(d_ia, d_ib, d_id, k_iters); },
            [&] { bench_g3_multi_imma_vs_dp4a_kernel<true><<<blocks_imma, 256>>>(d_ia, d_ib, d_id, k_iters); },
            50);
        std::printf("ab-opt1 imma.16832 vs dp4a (16x8x32 s8->s32 x %d tiles): dp4a %6.1f us -> imma.16832 %6.1f us  [%.2fx, %+.1f%%]\n",
                    blocks_imma * 8 * k_iters, us_dp4a, us_imma, us_dp4a / us_imma, (us_dp4a / us_imma - 1.0) * 100.0);
        cudaFree(d_ia); cudaFree(d_ib); cudaFree(d_id);
      }

      // Opt 2-A: pf_gemm MXFP4 decode (Before: nvfp4_e2m1x2_to_f32x2 + pf_pk vs After: cvt.rn.f16x2.e2m1x2 + __byte_perm / PRMT LUT)
      {
        uint8_t* d_mxf4_w = nullptr;
        uint32_t* d_mxf4_o = nullptr;
        const size_t mxf4_o_elems = static_cast<size_t>(std::max(256, 2 * n_sms));
        VX_CK(cudaMalloc(&d_mxf4_w, 8192 * 17));
        VX_CK(cudaMalloc(&d_mxf4_o, mxf4_o_elems * sizeof(uint32_t)));
        VX_CK(cudaMemset(d_mxf4_w, 0x25, 8192 * 17));
        const int n_blk_dec = 2560 * 2560 / 32;
        auto [us_dec_before, us_dec_after] = bench_ab(
            [&] { bench_pf_mxfp4_decode_kernel<false><<<2 * n_sms, 256>>>(d_mxf4_w, d_mxf4_o, n_blk_dec); },
            [&] { bench_pf_mxfp4_decode_kernel<true><<<2 * n_sms, 256>>>(d_mxf4_w, d_mxf4_o, n_blk_dec); },
            50);
        std::printf("ab-opt2 pf_codes_mxfp4 decode (2560x2560 = %d blocks): Before (f32x2+pf_pk) %6.1f us -> After (f16x2+PRMT) %6.1f us  [%.2fx, %+.1f%%]\n",
                    n_blk_dec, us_dec_before, us_dec_after, us_dec_before / us_dec_after, (us_dec_before / us_dec_after - 1.0) * 100.0);
        cudaFree(d_mxf4_w); cudaFree(d_mxf4_o);
      }

      // Opt 2-B: MXFP4 & NVFP4 2560x2560 GEMV (narrow launch_gemv vs wide launch_gemv2 + nvfp4_table PRMT LUT) & pf_gemm
      {
        const int M_b = 2560, K_b = 2560;
        for (int ftype : {static_cast<int>(T_MXFP4), static_cast<int>(T_NVFP4)}) {
          const int64_t rb_b = static_cast<int64_t>(*ggml_tensor_bytes(static_cast<uint32_t>(ftype), K_b));
          const size_t w_bytes = static_cast<size_t>(M_b) * rb_b;
          uint8_t* d_bw = nullptr;
          float *d_bx = nullptr, *d_by = nullptr;
          VX_CK(cudaMalloc(&d_bw, w_bytes));
          VX_CK(cudaMemset(d_bw, 0x22, w_bytes));
          VX_CK(cudaMalloc(&d_bx, 4 * K_b * sizeof(float)));
          VX_CK(cudaMemset(d_bx, 0, 4 * K_b * sizeof(float)));
          VX_CK(cudaMalloc(&d_by, 4 * M_b * sizeof(float)));
          GemvArgs ga{};
          ga.nseg = 1;
          ga.seg[0] = {d_bw, rb_b, M_b, d_by, M_b, EPI_NONE};
          ga.total_rows = M_b;
          ga.ncols = K_b;
          ga.x = d_bx;
          ga.ldx = K_b;
          for (int rr : {1, 4}) {
            ga.rows = rr;
            auto [us_narrow, us_wide] = bench_ab(
                [&] { launch_gemv(ftype, ga, nullptr); },
                [&] { dense::launch_gemv2(ftype, ga, rr, nullptr); },
                50);
            std::printf("ab-opt2 %-8s 2560x2560 R=%d: narrow gemv %6.1f us (%5.1f GB/s) -> wide gemv2+PRMT %6.1f us (%5.1f GB/s)  [%.2fx, %+.1f%%]\n",
                        std::string(ggml_type_name(static_cast<uint32_t>(ftype))).c_str(), rr,
                        us_narrow, static_cast<double>(w_bytes) / (us_narrow * 1e-6) / 1e9,
                        us_wide, static_cast<double>(w_bytes) / (us_wide * 1e-6) / 1e9,
                        us_narrow / us_wide, (us_narrow / us_wide - 1.0) * 100.0);
          }
          cudaFree(d_bw); cudaFree(d_bx); cudaFree(d_by);
        }
      }

      // Opt 2-C: Blackwell sm_120a 5th-gen Block-Scaled FP4 Tensor Core (m16n8k64.mxf4nvf4.block_scale) vs FP16 (4x m16n8k16)
      if (cc_maj2 == 12 && cc_min2 == 0) {
        uint32_t* d_tc_in = nullptr;
        float* d_tc_out = nullptr;
        VX_CK(cudaMalloc(&d_tc_in, 256 * sizeof(uint32_t)));
        VX_CK(cudaMalloc(&d_tc_out, 256 * sizeof(float)));
        VX_CK(cudaMemset(d_tc_in, 0x22, 256 * sizeof(uint32_t)));
        const int blocks_tc = 2 * n_sms, k64_iters = 512;
        auto [us_f16_tc, us_fp4_tc] = bench_ab(
            [&] { bench_blackwell_fp4_tc_vs_f16_kernel<false><<<blocks_tc, 256>>>(d_tc_in, d_tc_out, k64_iters); },
            [&] { bench_blackwell_fp4_tc_vs_f16_kernel<true><<<blocks_tc, 256>>>(d_tc_in, d_tc_out, k64_iters); },
            50);
        const double ops = static_cast<double>(blocks_tc) * 8.0 * k64_iters * (2.0 * 16.0 * 8.0 * 64.0);
        std::printf("ab-opt2 Blackwell sm_120a Tensor Core (m16n8k64 x %d): FP16 (4x m16n8k16) %6.1f us (%5.1f TFLOPS) -> Native MXFP4 (m16n8k64.block_scale) %6.1f us (%5.1f TFLOPS)  [%.2fx, %+.1f%%]\n",
                    blocks_tc * 8 * k64_iters, us_f16_tc, ops / (us_f16_tc * 1e-6) / 1e12,
                    us_fp4_tc, ops / (us_fp4_tc * 1e-6) / 1e12,
                    us_f16_tc / us_fp4_tc, (us_f16_tc / us_fp4_tc - 1.0) * 100.0);
        cudaFree(d_tc_in); cudaFree(d_tc_out);
      }

      cudaEventDestroy(ev0);
      cudaEventDestroy(ev1);
    }

    cudaFree(dg0), cudaFree(du0), cudaFree(dg1), cudaFree(du1);
    cudaFree(dh), cudaFree(dcp), cudaFree(d_x), cudaFree(d_xq), cudaFree(dG);
    cudaFree(d_blob21), cudaFree(d_blob51);
  }
  // FP8 (e4m3) KV cache store + attention kernel check
  {
    const int n_tok = 64, hd = 256;
    std::vector<float> hk(n_tok * hd), hv(n_tok * hd), hq(hd);
    for (auto& v : hk) v = 0.5f * nd(rng);
    for (auto& v : hv) v = 0.5f * nd(rng);
    for (auto& v : hq) v = 0.5f * nd(rng);
    float *dk = nullptr, *dv = nullptr, *dq = nullptr, *dout = nullptr;
    uint8_t *dkc = nullptr, *dvc = nullptr;
    __half *dks = nullptr, *dvs = nullptr;
    VX_CK(cudaMalloc(&dk, hk.size() * 4));
    VX_CK(cudaMalloc(&dv, hv.size() * 4));
    VX_CK(cudaMalloc(&dq, hq.size() * 4));
    VX_CK(cudaMalloc(&dout, hd * 4));
    VX_CK(cudaMalloc(&dkc, hk.size()));
    VX_CK(cudaMalloc(&dvc, hv.size()));
    VX_CK(cudaMalloc(&dks, (hk.size() / 64) * sizeof(__half)));
    VX_CK(cudaMalloc(&dvs, (hv.size() / 64) * sizeof(__half)));
    VX_CK(cudaMemcpy(dk, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(dv, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    kvfp8_store_kv_kernel<<<n_tok, 256>>>(dk, dv, dkc, dks, dvc, dvs, n_tok);
    qsa_fp8_kv_attn_kernel<<<1, 256>>>(dq, dkc, dks, dvc, dvs, n_tok, attn_scale, dout);
    VX_CK(cudaGetLastError());
    std::vector<float> got(hd);
    std::vector<uint8_t> hkc(hk.size()), hvc(hv.size());
    std::vector<uint16_t> hks(hk.size() / 64), hvs(hv.size() / 64);
    VX_CK(cudaMemcpy(got.data(), dout, hd * 4, cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(hkc.data(), dkc, hkc.size(), cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(hvc.data(), dvc, hvc.size(), cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(hks.data(), dks, hks.size() * 2, cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(hvs.data(), dvs, hvs.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<double> logits_fp32(n_tok), logits_fp8(n_tok);
    double max_l32 = -1e30, max_l8 = -1e30;
    for (int t = 0; t < n_tok; ++t) {
      double dot32 = 0, dot8 = 0;
      for (int d = 0; d < hd; ++d) {
        const size_t idx = static_cast<size_t>(t) * hd + d;
        const float k_deq = quant::nvfp::e4m3_to_f32(hkc[idx]) * quant::f16_to_f32(hks[idx / 64]);
        dot32 += static_cast<double>(hq[d]) * hk[idx];
        dot8 += static_cast<double>(hq[d]) * k_deq;
      }
      logits_fp32[t] = dot32 * attn_scale;
      logits_fp8[t] = dot8 * attn_scale;
      max_l32 = std::max(max_l32, logits_fp32[t]);
      max_l8 = std::max(max_l8, logits_fp8[t]);
    }
    double denom32 = 0, denom8 = 0;
    for (int t = 0; t < n_tok; ++t) {
      logits_fp32[t] = std::exp(logits_fp32[t] - max_l32);
      logits_fp8[t] = std::exp(logits_fp8[t] - max_l8);
      denom32 += logits_fp32[t];
      denom8 += logits_fp8[t];
    }
    double num_err32 = 0, den_err32 = 0, max_err_fp8_ref = 0;
    for (int d = 0; d < hd; ++d) {
      double acc32 = 0, acc8 = 0;
      for (int t = 0; t < n_tok; ++t) {
        const size_t idx = static_cast<size_t>(t) * hd + d;
        const float v_deq = quant::nvfp::e4m3_to_f32(hvc[idx]) * quant::f16_to_f32(hvs[idx / 64]);
        acc32 += (logits_fp32[t] / denom32) * hv[idx];
        acc8 += (logits_fp8[t] / denom8) * v_deq;
      }
      const double diff32 = got[d] - acc32;
      num_err32 += diff32 * diff32;
      den_err32 += acc32 * acc32;
      max_err_fp8_ref = std::max(max_err_fp8_ref, std::fabs(got[d] - acc8));
    }
    const double rel_l2 = std::sqrt(num_err32 / std::max(den_err32, 1e-30));
    ck.line(max_err_fp8_ref < 1e-6 && rel_l2 < 4e-2,
            std::format("kv-fp8  kvfp8_store_kv + qsa_fp8_kv_attn ({} tokens, hd 256): vs CPU FP8 max |err| {:.2e}, vs fp32 KV rel L2 {:.2e}",
                        n_tok, max_err_fp8_ref, rel_l2));
    cudaFree(dk), cudaFree(dv), cudaFree(dq), cudaFree(dout), cudaFree(dkc), cudaFree(dvc), cudaFree(dks), cudaFree(dvs);
  }
  // Runtime KvMode checks: F32, F16, K32V16, Int8 through launch_qsa_prep + launch_qsa_attn vs CPU double reference
  {
    Dims kd{};
    kd.q_heads = 4, kd.kv_heads = 1, kd.hd = 256, kd.rot = 64;
    kd.ix_heads = 2, kd.ix_dim = 128, kd.ix_ratio = 4;
    kd.page = 64, kd.max_pages = 1, kd.max_blocks = 16, kd.ix_top_blocks = 16, kd.eps = 1e-6f;
    const int n_tok = 16, sel_stride = 64;
    std::vector<float> h_qg(static_cast<size_t>(n_tok) * kd.q_heads * 2 * kd.hd);
    std::vector<float> h_kin(static_cast<size_t>(n_tok) * kd.kv_heads * kd.hd);
    std::vector<float> h_vin(static_cast<size_t>(n_tok) * kd.kv_heads * kd.hd);
    std::vector<float> h_iq(static_cast<size_t>(n_tok) * kd.ix_heads * kd.ix_dim);
    std::vector<float> h_rk(static_cast<size_t>(n_tok) * kd.ix_dim);
    std::vector<float> h_qn(kd.hd), h_kn(kd.hd), h_iqn(kd.ix_dim), h_ikn(kd.ix_dim), h_inv(kd.rot / 2);
    for (auto& v : h_qg) v = 0.5f * nd(rng);
    for (auto& v : h_kin) v = 0.5f * nd(rng);
    for (auto& v : h_vin) v = 0.5f * nd(rng);
    for (auto& v : h_iq) v = 0.5f * nd(rng);
    for (auto& v : h_rk) v = 0.5f * nd(rng);
    for (auto& v : h_qn) v = 0.8f + 0.2f * nd(rng);
    for (auto& v : h_kn) v = 0.8f + 0.2f * nd(rng);
    for (auto& v : h_iqn) v = 0.8f + 0.2f * nd(rng);
    for (auto& v : h_ikn) v = 0.8f + 0.2f * nd(rng);
    for (int i = 0; i < kd.rot / 2; ++i)
      h_inv[i] = static_cast<float>(std::pow(10000.0, -2.0 * static_cast<double>(i) / static_cast<double>(kd.rot)));

    auto norm_rope_cpu = [&](const float* src, int dim, const float* nw, int pos, std::vector<double>& out) {
      out.resize(static_cast<size_t>(dim));
      double ss = 0;
      for (int i = 0; i < dim; ++i) ss += static_cast<double>(src[i]) * src[i];
      const double rr = 1.0 / std::sqrt(ss / dim + kd.eps);
      for (int i = 0; i < dim; ++i) out[i] = static_cast<double>(src[i]) * rr * nw[i];
      const int half = kd.rot / 2;
      for (int i = 0; i < half; ++i) {
        const double ang = static_cast<double>(pos) * static_cast<double>(h_inv[i]);
        const double c = std::cos(ang), s = std::sin(ang);
        const double x1 = out[i], x2 = out[i + half];
        out[i] = x1 * c - x2 * s;
        out[i + half] = x2 * c + x1 * s;
      }
    };

    std::vector<std::vector<double>> k_ref(n_tok);
    for (int t = 0; t < n_tok; ++t)
      norm_rope_cpu(h_kin.data() + static_cast<size_t>(t) * kd.hd, kd.hd, h_kn.data(), t, k_ref[t]);

    std::vector<double> att_ref(static_cast<size_t>(kd.q_heads) * kd.hd, 0.0);
    const double scale = 1.0 / std::sqrt(static_cast<double>(kd.hd));
    for (int h = 0; h < kd.q_heads; ++h) {
      const float* qsrc = h_qg.data() + (static_cast<size_t>(n_tok - 1) * kd.q_heads + h) * 2 * kd.hd;
      std::vector<double> qv;
      norm_rope_cpu(qsrc, kd.hd, h_qn.data(), n_tok - 1, qv);
      std::vector<double> sc(n_tok);
      double mx = -1e30;
      for (int t = 0; t < n_tok; ++t) {
        double dot = 0;
        for (int i = 0; i < kd.hd; ++i) dot += qv[i] * k_ref[t][i];
        sc[t] = dot * scale;
        mx = std::max(mx, sc[t]);
      }
      double ssum = 0;
      for (int t = 0; t < n_tok; ++t) {
        sc[t] = std::exp(sc[t] - mx);
        ssum += sc[t];
      }
      for (int i = 0; i < kd.hd; ++i) {
        double acc = 0;
        for (int t = 0; t < n_tok; ++t)
          acc += (sc[t] / ssum) * static_cast<double>(h_vin[static_cast<size_t>(t) * kd.hd + i]);
        const double gate = static_cast<double>(qsrc[kd.hd + i]);
        att_ref[static_cast<size_t>(h) * kd.hd + i] = acc * (1.0 / (1.0 + std::exp(-gate)));
      }
    }

    exec::WindowHeader khdr{1, 1, 1, 0};
    exec::RequestSlot kslot{0, 0, 0, 0};
    const int32_t bt_val = static_cast<int32_t>(exec::kv_entry(exec::KvTier::Vram, 0));
    std::vector<int32_t> h_sel(sel_stride, 0);
    for (int t = 0; t < n_tok; ++t) h_sel[t] = t;
    const int32_t h_nsel = n_tok;

    exec::WindowHeader* d_khdr = dev_copy(&khdr, sizeof(khdr));
    exec::RequestSlot* d_kslot = dev_copy(&kslot, sizeof(kslot));
    exec::Row* d_krow = nullptr;
    VX_CK(cudaMalloc(&d_krow, sizeof(exec::Row)));
    int32_t* d_bt = dev_copy(&bt_val, sizeof(bt_val));
    int32_t* d_sel = dev_copy(h_sel.data(), h_sel.size() * sizeof(int32_t));
    int32_t* d_nsel = dev_copy(&h_nsel, sizeof(h_nsel));
    float* d_qg = dev_copy(h_qg.data(), h_qg.size() * 4);
    float* d_kin = dev_copy(h_kin.data(), h_kin.size() * 4);
    float* d_vin = dev_copy(h_vin.data(), h_vin.size() * 4);
    float* d_iq = dev_copy(h_iq.data(), h_iq.size() * 4);
    float* d_rk = dev_copy(h_rk.data(), h_rk.size() * 4);
    float* d_qn = dev_copy(h_qn.data(), h_qn.size() * 4);
    float* d_kn = dev_copy(h_kn.data(), h_kn.size() * 4);
    float* d_iqn = dev_copy(h_iqn.data(), h_iqn.size() * 4);
    float* d_ikn = dev_copy(h_ikn.data(), h_ikn.size() * 4);
    float* d_inv = dev_copy(h_inv.data(), h_inv.size() * 4);
    float *d_qout = nullptr, *d_iqout = nullptr, *d_att = nullptr;
    VX_CK(cudaMalloc(&d_qout, static_cast<size_t>(kd.q_heads) * kd.hd * 4));
    VX_CK(cudaMalloc(&d_iqout, static_cast<size_t>(kd.ix_heads) * kd.ix_dim * 4));
    VX_CK(cudaMalloc(&d_att, static_cast<size_t>(kd.q_heads) * kd.hd * 4));

    const size_t kv_elems = static_cast<size_t>(kd.page) * kd.kv_heads * kd.hd;
    Pools kp{};
    kp.n_qsa = 1;
    kp.n_pages_total = 1;
    kp.block_table = d_bt;
    VX_CK(cudaMalloc(&kp.raw_keys, static_cast<size_t>(4) * kd.ix_dim * 4));
    VX_CK(cudaMalloc(&kp.pooled, static_cast<size_t>(kd.page / kd.ix_ratio) * kd.ix_dim * 4));
    VX_CK(cudaMalloc(&kp.k, kv_elems * 4));
    VX_CK(cudaMalloc(&kp.v, kv_elems * 4));
    const size_t kv_scale_bytes = static_cast<size_t>(
        std::max(kv_scale_span_bytes(KvMode::Int8, kv_elems), kv_scale_span_bytes(KvMode::Q4, kv_elems)));
    VX_CK(cudaMalloc(&kp.k_scale, kv_scale_bytes));
    VX_CK(cudaMalloc(&kp.v_scale, kv_scale_bytes));

    auto run_kv_mode = [&](KvMode m, double& max_abs, double& rel_l2_out) {
      kp.kv_mode = m;
      VX_CK(cudaMemset(kp.k, 0, kv_elems * 4));
      VX_CK(cudaMemset(kp.v, 0, kv_elems * 4));
      VX_CK(cudaMemset(kp.k_scale, 0, kv_scale_bytes));
      VX_CK(cudaMemset(kp.v_scale, 0, kv_scale_bytes));
      for (int t = 0; t < n_tok; ++t) {
        exec::Row r{0, t, 0, -1, 0, exec::kRowCommit};
        VX_CK(cudaMemcpy(d_krow, &r, sizeof(r), cudaMemcpyHostToDevice));
        launch_qsa_prep(dim3(kd.q_heads + kd.kv_heads + kd.ix_heads + 1, 1), nullptr, d_khdr, d_krow, d_kslot, kp, 0,
                        d_qg + static_cast<size_t>(t) * kd.q_heads * 2 * kd.hd,
                        d_kin + static_cast<size_t>(t) * kd.kv_heads * kd.hd,
                        d_vin + static_cast<size_t>(t) * kd.kv_heads * kd.hd,
                        d_iq + static_cast<size_t>(t) * kd.ix_heads * kd.ix_dim,
                        d_rk + static_cast<size_t>(t) * kd.ix_dim,
                        d_qn, d_kn, d_iqn, d_ikn, d_inv, kd, d_qout, d_iqout, 0);
      }
      launch_qsa_attn(dim3(kd.q_heads, 1), static_cast<size_t>(sel_stride) * 4, nullptr, d_khdr, d_krow, d_kslot, kp, 0,
                      d_qout, d_qg + static_cast<size_t>(n_tok - 1) * kd.q_heads * 2 * kd.hd, d_sel, d_nsel, sel_stride, kd, d_att);
      VX_CK(cudaGetLastError());
      std::vector<float> got(att_ref.size());
      VX_CK(cudaMemcpy(got.data(), d_att, got.size() * 4, cudaMemcpyDeviceToHost));
      max_abs = 0.0;
      double num = 0.0, den = 0.0;
      for (size_t i = 0; i < att_ref.size(); ++i) {
        const double diff = static_cast<double>(got[i]) - att_ref[i];
        max_abs = std::max(max_abs, std::fabs(diff));
        num += diff * diff;
        den += att_ref[i] * att_ref[i];
      }
      rel_l2_out = std::sqrt(num / std::max(den, 1e-30));
    };

    double e_f32_abs = 0, e_f32_l2 = 0;
    double e_f16_abs = 0, e_f16_l2 = 0;
    double e_k32_abs = 0, e_k32_l2 = 0;
    double e_i8_abs = 0, e_i8_l2 = 0;
    double e_q4_abs = 0, e_q4_l2 = 0;
    run_kv_mode(KvMode::F32, e_f32_abs, e_f32_l2);
    run_kv_mode(KvMode::F16, e_f16_abs, e_f16_l2);
    run_kv_mode(KvMode::K32V16, e_k32_abs, e_k32_l2);
    run_kv_mode(KvMode::Int8, e_i8_abs, e_i8_l2);
    run_kv_mode(KvMode::Q4, e_q4_abs, e_q4_l2);
    ck.line(e_f32_abs < 1e-5 && e_f16_l2 < 3e-3 && e_k32_l2 < 3e-3 && e_i8_l2 < 2e-2 && e_q4_l2 < 0.15,
            std::format("kv-mode launch_qsa_prep+attn ({} tok): f32 max {:.2e}, f16 relL2 {:.2e}, k32v16 relL2 {:.2e}, int8 relL2 {:.2e}, q4 relL2 {:.2e}",
                        n_tok, e_f32_abs, e_f16_l2, e_k32_l2, e_i8_l2, e_q4_l2));

    cudaFree(kp.raw_keys), cudaFree(kp.pooled), cudaFree(kp.k), cudaFree(kp.v), cudaFree(kp.k_scale), cudaFree(kp.v_scale);
    cudaFree(d_khdr), cudaFree(d_kslot), cudaFree(d_krow), cudaFree(d_bt), cudaFree(d_sel), cudaFree(d_nsel);
    cudaFree(d_qg), cudaFree(d_kin), cudaFree(d_vin), cudaFree(d_iq), cudaFree(d_rk);
    cudaFree(d_qn), cudaFree(d_kn), cudaFree(d_iqn), cudaFree(d_ikn), cudaFree(d_inv);
    cudaFree(d_qout), cudaFree(d_iqout), cudaFree(d_att);
  }
  // HC mix (hc_norm_kernel + hc_mix_kernel) & GDN (gdn_conv_kernel + gdn_step_kernel + gdn_out_norm_kernel) checks
  {
    Dims d{};
    d.H = 2560, d.HC = 4, d.HCH = 10240, d.conv_dim = 10240, d.k_heads = 16, d.v_heads = 48, d.kd = 128, d.vd = 128, d.eps = 1e-6f;
    exec::WindowHeader hdr{1, 1, 1, 0};
    exec::Row row{0, 0, 0, -1, 0, 0};
    exec::RequestSlot slot{0, 0, 0, 0};
    exec::WindowHeader* dh = nullptr;
    exec::Row* drow = nullptr;
    exec::RequestSlot* dslot = nullptr;
    VX_CK(cudaMalloc(&dh, sizeof hdr));
    VX_CK(cudaMalloc(&drow, sizeof row));
    VX_CK(cudaMalloc(&dslot, sizeof slot));
    VX_CK(cudaMemcpy(dh, &hdr, sizeof hdr, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(drow, &row, sizeof row, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(dslot, &slot, sizeof slot, cudaMemcpyHostToDevice));

    std::vector<float> h_hyper(d.HCH), h_w(d.HCH), h_mw(d.HCH);
    for (auto& v : h_hyper) v = nd(rng);
    for (auto& v : h_w) v = 0.8f + 0.2f * nd(rng);
    for (auto& v : h_mw) v = 0.5f * nd(rng);
    float *d_hyper = nullptr, *d_w = nullptr, *d_mw = nullptr, *d_normed = nullptr, *d_mixed = nullptr;
    VX_CK(cudaMalloc(&d_hyper, d.HCH * 4));
    VX_CK(cudaMalloc(&d_w, d.HCH * 4));
    VX_CK(cudaMalloc(&d_mw, d.HCH * 4));
    VX_CK(cudaMalloc(&d_normed, d.HCH * 4));
    VX_CK(cudaMalloc(&d_mixed, d.H * 4));
    VX_CK(cudaMemcpy(d_hyper, h_hyper.data(), d.HCH * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_w, h_w.data(), d.HCH * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_mw, h_mw.data(), d.HCH * 4, cudaMemcpyHostToDevice));
    hc_norm_kernel<<<dim3(d.HC, 1), 256>>>(dh, d_hyper, d_w, d, d_normed);
    hc_mix_kernel<<<dim3((d.H + 255) / 256, 1), 256>>>(dh, d_mw, d_normed, d, d_mixed);
    VX_CK(cudaGetLastError());
    std::vector<float> got_mixed(d.H), ref_normed(d.HCH);
    VX_CK(cudaMemcpy(got_mixed.data(), d_mixed, d.H * 4, cudaMemcpyDeviceToHost));
    for (int s = 0; s < d.HC; ++s) {
      double ss = 0;
      for (int i = 0; i < d.H; ++i) {
        const double x = h_hyper[s * d.H + i];
        ss += x * x;
      }
      const double rr = 1.0 / std::sqrt(ss / d.H + d.eps);
      for (int i = 0; i < d.H; ++i) ref_normed[s * d.H + i] = static_cast<float>(h_hyper[s * d.H + i] * rr * h_w[s * d.H + i]);
    }
    double hc_err = 0;
    for (int i = 0; i < d.H; ++i) {
      double m = 0;
      for (int s = 0; s < d.HC; ++s) {
        const double sig = 1.0 / (1.0 + std::exp(-static_cast<double>(h_mw[s * d.H + i])));
        m += sig * ref_normed[s * d.H + i];
      }
      m /= d.HC;
      hc_err = std::max(hc_err, std::fabs(got_mixed[i] - m));
    }
    ck.line(hc_err < 1e-5, std::format("hc-mix  hc_norm_kernel + hc_mix_kernel (4 x 2560): max |err| = {:.2e}", hc_err));
    cudaFree(d_hyper), cudaFree(d_w), cudaFree(d_mw), cudaFree(d_normed), cudaFree(d_mixed);

    // GDN conv + step + out_norm check across 4 sequential steps from non-zero initial gdn_state and gdn_conv
    const int n_gdn_steps = 4;
    std::vector<float> h_qkv(static_cast<size_t>(n_gdn_steps) * d.conv_dim);
    std::vector<float> h_cw(static_cast<size_t>(d.conv_dim) * 4);
    std::vector<float> h_a(static_cast<size_t>(n_gdn_steps) * d.v_heads);
    std::vector<float> h_b(static_cast<size_t>(n_gdn_steps) * d.v_heads);
    std::vector<float> h_A(d.v_heads), h_dt(d.v_heads);
    std::vector<float> h_z(static_cast<size_t>(n_gdn_steps) * d.v_heads * d.vd);
    std::vector<float> h_nw(d.vd);
    std::vector<float> h_init_state(static_cast<size_t>(d.v_heads) * d.kd * d.vd);
    std::vector<float> h_init_conv(static_cast<size_t>(3) * d.conv_dim);
    for (auto& v : h_qkv) v = 0.4f * nd(rng);
    for (auto& v : h_cw) v = 0.25f * nd(rng);
    for (auto& v : h_a) v = 0.3f * nd(rng);
    for (auto& v : h_b) v = 0.3f * nd(rng);
    for (int h = 0; h < d.v_heads; ++h) h_A[h] = -0.1f - 0.01f * h, h_dt[h] = -1.0f;
    for (auto& v : h_z) v = 0.5f * nd(rng);
    for (auto& v : h_nw) v = 0.8f + 0.2f * nd(rng);
    for (auto& v : h_init_state) v = 0.15f * nd(rng);
    for (auto& v : h_init_conv) v = 0.25f * nd(rng);

    Pools p{};
    p.n_gdn = 1;
    VX_CK(cudaMalloc(&p.gdn_state, h_init_state.size() * 4));
    VX_CK(cudaMalloc(&p.gdn_conv, h_init_conv.size() * 4));
    VX_CK(cudaMemcpy(p.gdn_state, h_init_state.data(), h_init_state.size() * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(p.gdn_conv, h_init_conv.data(), h_init_conv.size() * 4, cudaMemcpyHostToDevice));

    float *d_qkv = nullptr, *d_cw = nullptr, *d_cout = nullptr, *d_a = nullptr, *d_b = nullptr, *d_A = nullptr, *d_dt = nullptr;
    float *d_o = nullptr, *d_z = nullptr, *d_nw = nullptr, *d_y = nullptr;
    VX_CK(cudaMalloc(&d_qkv, h_qkv.size() * 4));
    VX_CK(cudaMalloc(&d_cw, h_cw.size() * 4));
    VX_CK(cudaMalloc(&d_cout, d.conv_dim * 4));
    VX_CK(cudaMalloc(&d_a, h_a.size() * 4));
    VX_CK(cudaMalloc(&d_b, h_b.size() * 4));
    VX_CK(cudaMalloc(&d_A, h_A.size() * 4));
    VX_CK(cudaMalloc(&d_dt, h_dt.size() * 4));
    VX_CK(cudaMalloc(&d_o, static_cast<size_t>(d.v_heads) * d.vd * 4));
    VX_CK(cudaMalloc(&d_z, h_z.size() * 4));
    VX_CK(cudaMalloc(&d_nw, h_nw.size() * 4));
    VX_CK(cudaMalloc(&d_y, static_cast<size_t>(d.v_heads) * d.vd * 4));
    VX_CK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_a, h_a.data(), h_a.size() * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_b, h_b.data(), h_b.size() * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_A, h_A.data(), h_A.size() * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_z, h_z.data(), h_z.size() * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 4, cudaMemcpyHostToDevice));

    std::vector<double> ref_state(h_init_state.begin(), h_init_state.end());
    std::vector<float> ref_conv = h_init_conv;
    std::vector<float> got_y(static_cast<size_t>(d.v_heads) * d.vd), ref_c(d.conv_dim);
    double gdn_err = 0, gdn_state_err = 0;

    for (int stp = 0; stp < n_gdn_steps; ++stp) {
      row.pos = stp;
      VX_CK(cudaMemcpy(drow, &row, sizeof row, cudaMemcpyHostToDevice));
      const float* dqkv_s = d_qkv + static_cast<size_t>(stp) * d.conv_dim;
      const float* da_s = d_a + static_cast<size_t>(stp) * d.v_heads;
      const float* db_s = d_b + static_cast<size_t>(stp) * d.v_heads;
      const float* dz_s = d_z + static_cast<size_t>(stp) * d.v_heads * d.vd;
      gdn_conv_kernel<<<dim3(d.conv_dim / 128, 1), 128>>>(dh, drow, dslot, p, 0, dqkv_s, d_cw, d, d_cout);
      gdn_step_kernel<<<dim3(d.v_heads, d.vd / 32, 1), dim3(32, 4)>>>(dh, drow, dslot, p, 0, d_cout, da_s, db_s, d_A, d_dt, d, d_o);
      gdn_out_norm_kernel<<<dim3(d.v_heads, 1), 128>>>(dh, d_o, dz_s, d_nw, d, d_y);
      VX_CK(cudaGetLastError());
      VX_CK(cudaMemcpy(got_y.data(), d_y, got_y.size() * 4, cudaMemcpyDeviceToHost));

      const float* hqkv_s = h_qkv.data() + static_cast<size_t>(stp) * d.conv_dim;
      const float* ha_s = h_a.data() + static_cast<size_t>(stp) * d.v_heads;
      const float* hb_s = h_b.data() + static_cast<size_t>(stp) * d.v_heads;
      const float* hz_s = h_z.data() + static_cast<size_t>(stp) * d.v_heads * d.vd;
      for (int c = 0; c < d.conv_dim; ++c) {
        const float x = hqkv_s[c];
        const double h0 = ref_conv[c], h1 = ref_conv[d.conv_dim + c], h2 = ref_conv[2 * d.conv_dim + c];
        const double s = static_cast<double>(h_cw[c * 4 + 0]) * h0 + static_cast<double>(h_cw[c * 4 + 1]) * h1 +
                         static_cast<double>(h_cw[c * 4 + 2]) * h2 + static_cast<double>(h_cw[c * 4 + 3]) * x;
        ref_c[c] = static_cast<float>(s / (1.0 + std::exp(-s)));
        ref_conv[c] = static_cast<float>(h1);
        ref_conv[d.conv_dim + c] = static_cast<float>(h2);
        ref_conv[2 * d.conv_dim + c] = x;
      }
      for (int b = 0; b < 2 * d.k_heads; ++b) {
        double ss = 0;
        for (int i = 0; i < 128; ++i) ss += static_cast<double>(ref_c[b * 128 + i]) * ref_c[b * 128 + i];
        const double sc = (1.0 / std::sqrt(ss + 1e-6)) * (b < d.k_heads ? (1.0 / std::sqrt(static_cast<double>(d.kd))) : 1.0);
        for (int i = 0; i < 128; ++i) ref_c[b * 128 + i] = static_cast<float>(ref_c[b * 128 + i] * sc);
      }
      for (int h = 0; h < d.v_heads; ++h) {
        const int kh = h % d.k_heads;
        const double beta = 1.0 / (1.0 + std::exp(-static_cast<double>(hb_s[h])));
        const double av = static_cast<double>(ha_s[h]) + static_cast<double>(h_dt[h]);
        const double sp = av > 20.0 ? av : std::log1p(std::exp(av));
        const double decay = std::exp(static_cast<double>(h_A[h]) * sp);
        double* S = ref_state.data() + static_cast<size_t>(h) * d.kd * d.vd;
        std::vector<double> o_ref(d.vd, 0.0);
        double ss = 0;
        for (int j = 0; j < d.vd; ++j) {
          double kvc = 0;
          for (int k = 0; k < d.kd; ++k) {
            S[k * d.vd + j] *= decay;
            kvc += S[k * d.vd + j] * static_cast<double>(ref_c[d.k_heads * d.kd + kh * d.kd + k]);
          }
          const double v = static_cast<double>(ref_c[2 * d.k_heads * d.kd + h * d.vd + j]);
          const double delta = (v - kvc) * beta;
          double oj = 0;
          for (int k = 0; k < d.kd; ++k) {
            S[k * d.vd + j] += static_cast<double>(ref_c[d.k_heads * d.kd + kh * d.kd + k]) * delta;
            oj += S[k * d.vd + j] * static_cast<double>(ref_c[kh * d.kd + k]);
          }
          o_ref[j] = oj;
          ss += oj * oj;
        }
        const double rr = 1.0 / std::sqrt(ss / d.vd + d.eps);
        for (int j = 0; j < d.vd; ++j) {
          const int idx = h * d.vd + j;
          const double sig_z = 1.0 / (1.0 + std::exp(-static_cast<double>(hz_s[idx])));
          const double y_ref = o_ref[j] * rr * h_nw[j] * sig_z;
          gdn_err = std::max(gdn_err, std::fabs(got_y[idx] - y_ref));
        }
      }
    }
    std::vector<float> got_state(h_init_state.size()), got_conv(h_init_conv.size());
    VX_CK(cudaMemcpy(got_state.data(), p.gdn_state, got_state.size() * 4, cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(got_conv.data(), p.gdn_conv, got_conv.size() * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < got_state.size(); ++i)
      gdn_state_err = std::max(gdn_state_err, std::fabs(static_cast<double>(got_state[i]) - ref_state[i]));
    for (size_t i = 0; i < got_conv.size(); ++i)
      gdn_state_err = std::max(gdn_state_err, std::fabs(static_cast<double>(got_conv[i]) - ref_conv[i]));
    ck.line(gdn_err < 1e-5 && gdn_state_err < 1e-5,
            std::format("gdn     gdn_conv + gdn_step + gdn_out_norm ({} steps, non-zero init): out max |err| {:.2e}, state max |err| {:.2e}",
                        n_gdn_steps, gdn_err, gdn_state_err));
    cudaFree(p.gdn_state), cudaFree(p.gdn_conv);
    cudaFree(d_qkv), cudaFree(d_cw), cudaFree(d_cout), cudaFree(d_a), cudaFree(d_b), cudaFree(d_A), cudaFree(d_dt);
    cudaFree(d_o), cudaFree(d_z), cudaFree(d_nw), cudaFree(d_y);
    cudaFree(dh), cudaFree(drow), cudaFree(dslot);

    // Prefill GDN WY chunked kernel (pf_gdn_gch6_kernel) vs scalar loop (pf_gdn_loop_kernel)
    const int n_tok = 64;
    const size_t n_conv = static_cast<size_t>(n_tok) * d.conv_dim;
    const size_t n_ab = static_cast<size_t>(n_tok) * d.v_heads;
    const size_t n_out = static_cast<size_t>(n_tok) * d.v_heads * d.vd;
    const size_t n_state = static_cast<size_t>(d.v_heads) * d.kd * d.vd;
    std::vector<float> h_cout(n_conv), h_pa(n_ab), h_pb(n_ab), h_pA(d.v_heads), h_pdt(d.v_heads);
    for (int t = 0; t < n_tok; ++t) {
      for (int kh = 0; kh < 2 * d.k_heads; ++kh) {
        double ss = 0;
        for (int i = 0; i < d.kd; ++i) {
          const float v = 0.25f * nd(rng);
          h_cout[static_cast<size_t>(t) * d.conv_dim + kh * d.kd + i] = v;
          ss += static_cast<double>(v) * v;
        }
        const float sc = static_cast<float>((1.0 / std::sqrt(ss + 1e-6)) * (kh < d.k_heads ? (1.0 / std::sqrt(static_cast<double>(d.kd))) : 1.0));
        for (int i = 0; i < d.kd; ++i) h_cout[static_cast<size_t>(t) * d.conv_dim + kh * d.kd + i] *= sc;
      }
      for (int i = 2 * d.k_heads * d.kd; i < d.conv_dim; ++i)
        h_cout[static_cast<size_t>(t) * d.conv_dim + i] = 0.2f * nd(rng);
    }
    for (auto& v : h_pa) v = 0.2f * nd(rng);
    for (auto& v : h_pb) v = 0.2f * nd(rng);
    for (int i = 0; i < d.v_heads; ++i) {
      h_pA[i] = -0.1f - 0.05f * std::fabs(nd(rng));
      h_pdt[i] = 0.1f * nd(rng);
    }
    float *d_pcout = nullptr, *d_pa = nullptr, *d_pb = nullptr, *d_pA = nullptr, *d_pdt = nullptr;
    float *d_o_loop = nullptr, *d_o_gch6 = nullptr, *d_s_loop = nullptr, *d_s_gch6 = nullptr;
    unsigned* d_flag = nullptr;
    PfGroup grp{0, n_tok, 0, 0};
    RequestSlot rslot{0, 0, 0, 0};
    PfGroup* d_grp = nullptr;
    RequestSlot* d_rslot = nullptr;
    VX_CK(cudaMalloc(&d_pcout, n_conv * 4));
    VX_CK(cudaMalloc(&d_pa, n_ab * 4));
    VX_CK(cudaMalloc(&d_pb, n_ab * 4));
    VX_CK(cudaMalloc(&d_pA, d.v_heads * 4));
    VX_CK(cudaMalloc(&d_pdt, d.v_heads * 4));
    VX_CK(cudaMalloc(&d_o_loop, n_out * 4));
    VX_CK(cudaMalloc(&d_o_gch6, n_out * 4));
    VX_CK(cudaMalloc(&d_s_loop, n_state * 4));
    VX_CK(cudaMalloc(&d_s_gch6, n_state * 4));
    VX_CK(cudaMalloc(&d_flag, sizeof(unsigned)));
    VX_CK(cudaMalloc(&d_grp, sizeof(PfGroup)));
    VX_CK(cudaMalloc(&d_rslot, sizeof(RequestSlot)));
    VX_CK(cudaMemcpy(d_pcout, h_cout.data(), n_conv * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_pa, h_pa.data(), n_ab * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_pb, h_pb.data(), n_ab * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_pA, h_pA.data(), d.v_heads * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_pdt, h_pdt.data(), d.v_heads * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemset(d_s_loop, 0, n_state * 4));
    VX_CK(cudaMemset(d_s_gch6, 0, n_state * 4));
    VX_CK(cudaMemset(d_flag, 0, sizeof(unsigned)));
    VX_CK(cudaMemcpy(d_grp, &grp, sizeof(PfGroup), cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_rslot, &rslot, sizeof(RequestSlot), cudaMemcpyHostToDevice));
    Pools p_loop{}, p_gch6{};
    p_loop.n_gdn = 1;
    p_loop.gdn_state = d_s_loop;
    p_gch6.n_gdn = 1;
    p_gch6.gdn_state = d_s_gch6;
    pf_gdn_loop_kernel<<<dim3(d.v_heads, d.vd / 32, 1), dim3(32, 4)>>>(
        d_grp, d_rslot, p_loop, 0, d_pcout, d_pa, d_pb, d_pA, d_pdt, d, d_o_loop, 0);
    int max_smem_optin = 0, cc_maj = 7, cc_min = 0;
    VX_CK(cudaDeviceGetAttribute(&max_smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    VX_CK(cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, device));
    VX_CK(cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, device));
    if (static_cast<size_t>(max_smem_optin) >= kPfGch6Smem) {
      VX_CK(cudaFuncSetAttribute(pf_gdn_gch6_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kPfGch6Smem)));
      pf_gdn_gch6_kernel<<<dim3(d.v_heads, 1), 256, kPfGch6Smem>>>(
          d_grp, d_rslot, p_gch6, 0, d_pcout, d_pa, d_pb, d_pA, d_pdt, d, d_o_gch6, 32, d_flag);
      VX_CK(cudaGetLastError());
      std::vector<float> h_o_loop(n_out), h_o_gch6(n_out);
      unsigned h_flag = 0;
      VX_CK(cudaMemcpy(h_o_loop.data(), d_o_loop, n_out * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(h_o_gch6.data(), d_o_gch6, n_out * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(&h_flag, d_flag, sizeof(unsigned), cudaMemcpyDeviceToHost));
      double num_err = 0, den_err = 0, max_abs = 0;
      for (size_t i = 0; i < n_out; ++i) {
        const double diff = static_cast<double>(h_o_gch6[i]) - h_o_loop[i];
        num_err += diff * diff;
        den_err += static_cast<double>(h_o_loop[i]) * h_o_loop[i];
        max_abs = std::max(max_abs, std::fabs(diff));
      }
      const double rel_l2 = std::sqrt(num_err / std::max(den_err, 1e-30));
      ck.line(h_flag == 0 && rel_l2 < 1e-2,
              std::format("pf-gch6 pf_gdn_gch6_kernel vs pf_gdn_loop_kernel ({} rows, 48 heads): rel L2 = {:.2e}, max |diff| = {:.2e}, flag = {}",
                          n_tok, rel_l2, max_abs, h_flag));
    } else {
      VX_CK(cudaGetLastError());
      ck.line(true, std::format("pf-gch6 skipped on sm_{}{} (optin smem {} B < {} B; compact GCH active)",
                                cc_maj, cc_min, max_smem_optin, kPfGch6Smem));
    }
    // Compact-smem GDN 32-token chunk prefill (43,776 B <= 44 KB: runs on sm_61 Pascal, sm_75 Turing, and all sm_70+)
    {
      VX_CK(cudaMemset(d_o_gch6, 0, n_out * 4));
      VX_CK(cudaMemset(d_s_gch6, 0, n_state * 4));
      VX_CK(cudaMemset(d_flag, 0, sizeof(unsigned)));
      int max_smem_def = 0;
      VX_CK(cudaDeviceGetAttribute(&max_smem_def, cudaDevAttrMaxSharedMemoryPerBlock, device));
      if (static_cast<int>(kPfGchCompactSmem) > max_smem_def && max_smem_optin >= static_cast<int>(kPfGchCompactSmem)) {
        VX_CK(cudaFuncSetAttribute(pf_gdn_gch_compact_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(kPfGchCompactSmem)));
      }
      pf_gdn_gch_compact_kernel<<<dim3(d.v_heads, 1), 256, kPfGchCompactSmem>>>(
          d_grp, d_rslot, p_gch6, 0, d_pcout, d_pa, d_pb, d_pA, d_pdt, d, d_o_gch6, 32, d_flag);
      VX_CK(cudaGetLastError());
      std::vector<float> h_o_loop(n_out), h_o_comp(n_out), h_s_loop(n_state), h_s_comp(n_state);
      unsigned h_flag = 0;
      VX_CK(cudaMemcpy(h_o_loop.data(), d_o_loop, n_out * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(h_o_comp.data(), d_o_gch6, n_out * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(h_s_loop.data(), d_s_loop, n_state * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(h_s_comp.data(), d_s_gch6, n_state * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(&h_flag, d_flag, sizeof(unsigned), cudaMemcpyDeviceToHost));
      double num_o = 0, den_o = 0, max_o = 0, num_s = 0, den_s = 0;
      for (size_t i = 0; i < n_out; ++i) {
        const double diff = static_cast<double>(h_o_comp[i]) - h_o_loop[i];
        num_o += diff * diff;
        den_o += static_cast<double>(h_o_loop[i]) * h_o_loop[i];
        max_o = std::max(max_o, std::fabs(diff));
      }
      for (size_t i = 0; i < n_state; ++i) {
        const double diff = static_cast<double>(h_s_comp[i]) - h_s_loop[i];
        num_s += diff * diff;
        den_s += static_cast<double>(h_s_loop[i]) * h_s_loop[i];
      }
      const double rel_o = std::sqrt(num_o / std::max(den_o, 1e-30));
      const double rel_s = std::sqrt(num_s / std::max(den_s, 1e-30));
      ck.line(h_flag == 0 && rel_o < 1e-2 && rel_s < 1e-2,
              std::format("pf-gchc pf_gdn_gch_compact_kernel ({} B smem, {} rows): out rel L2 {:.2e} (max {:.2e}), state rel L2 {:.2e}, flag {}",
                          kPfGchCompactSmem, n_tok, rel_o, max_o, rel_s, h_flag));
    }
    cudaFree(d_pcout), cudaFree(d_pa), cudaFree(d_pb), cudaFree(d_pA), cudaFree(d_pdt);
    cudaFree(d_o_loop), cudaFree(d_o_gch6), cudaFree(d_s_loop), cudaFree(d_s_gch6), cudaFree(d_flag);
    cudaFree(d_grp), cudaFree(d_rslot);
  }
  // v4 hc3 routed expert check: kMaxCells=1024 (R=32, cells=320 > 256), IQ4_XS+Q8_0 & Q4_K+IQ4_NL, and IMMA 16832 CTA
  {
    Dims d_hc{};
    d_hc.H = 2560, d_hc.ff = 640, d_hc.n_used = 10, d_hc.n_expert = 16;
    const int R_hc = 32, n_act_hc = 30, cells_hc = R_hc * d_hc.n_used, n_exp_hc = 16;
    std::vector<void*> hc_allocs;
    hc3::Scratch sc_hc = hc3::make_scratch(
        [&](size_t nb) {
          void* ptr = nullptr;
          VX_CK(cudaMalloc(&ptr, nb));
          hc_allocs.push_back(ptr);
          return ptr;
        },
        R_hc, d_hc);
    std::vector<float> h_xhc(static_cast<size_t>(R_hc) * d_hc.H);
    for (int r = 0; r < n_act_hc; ++r)
      for (int k = 0; k < d_hc.H; ++k) h_xhc[static_cast<size_t>(r) * d_hc.H + k] = 0.25f * nd(rng);
    for (int r = n_act_hc; r < R_hc; ++r)
      std::fill_n(h_xhc.data() + static_cast<size_t>(r) * d_hc.H, d_hc.H, std::numeric_limits<float>::quiet_NaN());
    float *d_xhc = nullptr, *d_hbuf = nullptr, *d_yref = nullptr, *d_ygot = nullptr;
    float *d_imma_g0 = nullptr, *d_imma_u0 = nullptr, *d_imma_g1 = nullptr, *d_imma_u1 = nullptr;
    exec::WindowHeader h_whc{n_act_hc, n_act_hc, 1, 0};
    exec::WindowHeader* d_whc = nullptr;
    uint64_t* d_cphc = nullptr;
    VX_CK(cudaMalloc(&d_xhc, h_xhc.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_hbuf, static_cast<size_t>(cells_hc) * d_hc.ff * sizeof(float)));
    VX_CK(cudaMalloc(&d_yref, static_cast<size_t>(cells_hc) * d_hc.H * sizeof(float)));
    VX_CK(cudaMalloc(&d_ygot, static_cast<size_t>(cells_hc) * d_hc.H * sizeof(float)));
    VX_CK(cudaMalloc(&d_imma_g0, static_cast<size_t>(cells_hc) * d_hc.ff * sizeof(float)));
    VX_CK(cudaMalloc(&d_imma_u0, static_cast<size_t>(cells_hc) * d_hc.ff * sizeof(float)));
    VX_CK(cudaMalloc(&d_imma_g1, static_cast<size_t>(cells_hc) * d_hc.ff * sizeof(float)));
    VX_CK(cudaMalloc(&d_imma_u1, static_cast<size_t>(cells_hc) * d_hc.ff * sizeof(float)));
    VX_CK(cudaMalloc(&d_whc, sizeof(h_whc)));
    VX_CK(cudaMalloc(&d_cphc, static_cast<size_t>(cells_hc) * sizeof(uint64_t)));
    VX_CK(cudaMemcpy(d_xhc, h_xhc.data(), h_xhc.size() * sizeof(float), cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_whc, &h_whc, sizeof(h_whc), cudaMemcpyHostToDevice));

    const std::pair<int, int> hc_pairs[5] = {{T_Q8_0, T_Q8_0}, {T_IQ4_XS, T_Q8_0}, {T_Q4_K, T_IQ4_NL}, {T_MXFP4, T_MXFP4}, {T_NVFP4, T_NVFP4}};
    for (const auto& [gu_t, dn_t] : hc_pairs) {
      const int64_t gu_rb = static_cast<int64_t>(*ggml_tensor_bytes(static_cast<uint32_t>(gu_t), d_hc.H));
      const int64_t dn_rb = static_cast<int64_t>(*ggml_tensor_bytes(static_cast<uint32_t>(dn_t), d_hc.ff));
      const int64_t slab = static_cast<int64_t>(d_hc.ff) * gu_rb;
      const size_t one_blob = static_cast<size_t>(2 * slab + static_cast<int64_t>(d_hc.H) * dn_rb);
      const size_t blob_stride = (one_blob + 255u) & ~size_t(255);
      const size_t gu_sb_bytes = (gu_t == T_IQ4_XS) ? 136u : 144u;
      const size_t dn_blk_bytes = (dn_t == T_Q8_0) ? 34u : (dn_t == T_MXFP4) ? 17u : 18u;
      std::vector<uint8_t> h_one(one_blob, 0);
      for (int r = 0; r < 2 * d_hc.ff; ++r) {
        uint8_t* row_p = h_one.data() + static_cast<size_t>(r) * static_cast<size_t>(gu_rb);
        if (gu_t == T_Q8_0) {
          for (int b = 0; b < d_hc.H / 32; ++b) {
            uint8_t* bp = row_p + static_cast<size_t>(b) * 34u;
            uint16_t d_h = static_cast<uint16_t>(0x1400u + ((rng() & 3u) << 8));
            if (rng() & 1u) d_h |= 0x8000u;
            std::memcpy(bp, &d_h, 2);
            for (size_t q = 2; q < 34u; ++q) bp[q] = static_cast<uint8_t>(rng());
          }
        } else if (gu_t == T_MXFP4) {
          for (int b = 0; b < d_hc.H / 32; ++b) {
            uint8_t* bp = row_p + static_cast<size_t>(b) * 17u;
            bp[0] = static_cast<uint8_t>(119u + (rng() & 3u));
            for (size_t q = 1; q < 17u; ++q) bp[q] = static_cast<uint8_t>(rng());
          }
        } else if (gu_t == T_NVFP4) {
          for (int b = 0; b < d_hc.H / 32; ++b) {
            uint8_t* bp = row_p + static_cast<size_t>(b) * 18u;
            bp[0] = static_cast<uint8_t>((0x14u + (rng() & 7u)) | ((rng() & 1u) << 7));
            bp[1] = static_cast<uint8_t>((0x14u + (rng() & 7u)) | ((rng() & 1u) << 7));
            for (size_t q = 2; q < 18u; ++q) bp[q] = static_cast<uint8_t>(rng());
          }
        } else {
          for (int sb = 0; sb < d_hc.H / 256; ++sb) {
            uint8_t* sbp = row_p + static_cast<size_t>(sb) * gu_sb_bytes;
            fill_tc2_16816_test_superblock(gu_t, sbp, rng);
            // Scale superblock d into realistic SwiGLU range (RMS(gate, up) ~ 1..4) so silu(g)*u stays well inside fp16 q8_1 range
            if (gu_t == T_IQ4_XS) {
              uint16_t d_h = static_cast<uint16_t>(0x1200u + ((rng() & 3u) << 8));
              if (rng() & 1u) d_h |= 0x8000u;
              std::memcpy(sbp, &d_h, 2);
            } else if (gu_t == T_Q4_K) {
              const uint16_t d_h = static_cast<uint16_t>(0x1800u + ((rng() & 3u) << 8));
              const uint16_t dm_h = static_cast<uint16_t>(0x1600u + ((rng() & 3u) << 8));
              std::memcpy(sbp + 0, &d_h, 2);
              std::memcpy(sbp + 2, &dm_h, 2);
            }
          }
        }
      }
      uint8_t* dn_base = h_one.data() + static_cast<size_t>(2 * slab);
      for (int r = 0; r < d_hc.H; ++r) {
        uint8_t* row_p = dn_base + static_cast<size_t>(r) * static_cast<size_t>(dn_rb);
        for (int b = 0; b < d_hc.ff / 32; ++b) {
          uint8_t* bp = row_p + static_cast<size_t>(b) * dn_blk_bytes;
          if (dn_t == T_MXFP4) {
            bp[0] = static_cast<uint8_t>(122u + (rng() & 3u));
            for (size_t q = 1; q < 17u; ++q) bp[q] = static_cast<uint8_t>(rng());
          } else if (dn_t == T_NVFP4) {
            bp[0] = static_cast<uint8_t>((0x1cu + (rng() & 7u)) | ((rng() & 1u) << 7));
            bp[1] = static_cast<uint8_t>((0x1cu + (rng() & 7u)) | ((rng() & 1u) << 7));
            for (size_t q = 2; q < 18u; ++q) bp[q] = static_cast<uint8_t>(rng());
          } else {
            uint16_t d_h = static_cast<uint16_t>(0x2800u + ((rng() & 3u) << 7));
            if (rng() & 1u) d_h |= 0x8000u;
            std::memcpy(bp, &d_h, 2);
            for (size_t q = 2; q < dn_blk_bytes; ++q) bp[q] = static_cast<uint8_t>(rng());
          }
        }
      }
      uint8_t* d_blobs = nullptr;
      VX_CK(cudaMalloc(&d_blobs, static_cast<size_t>(n_exp_hc) * blob_stride));
      for (int e = 0; e < n_exp_hc; ++e)
        VX_CK(cudaMemcpy(d_blobs + static_cast<size_t>(e) * blob_stride, h_one.data(), one_blob, cudaMemcpyHostToDevice));

      std::vector<uint64_t> h_cp(cells_hc);
      for (int c = 0; c < cells_hc; ++c) {
        const int e = (c * 7 + (c / d_hc.n_used) * 3) % n_exp_hc;
        h_cp[c] = reinterpret_cast<uint64_t>(d_blobs + static_cast<size_t>(e) * blob_stride);
      }
      h_cp[13] = 0;   // active CPU-lane skipped cell
      h_cp[277] = 0;  // active CPU-lane skipped cell in high cell range (> 256)
      VX_CK(cudaMemcpy(d_cphc, h_cp.data(), cells_hc * sizeof(uint64_t), cudaMemcpyHostToDevice));

      constexpr float kHcSentinel = -555.25f;
      std::vector<float> h_init(static_cast<size_t>(cells_hc) * d_hc.H, kHcSentinel);
      VX_CK(cudaMemcpy(d_yref, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_ygot, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice));

      dense::launch_expert_gate_up2(gu_t, d_whc, d_cphc, slab, d_xhc, d_hc, d_hbuf, cells_hc, nullptr);
      dense::launch_expert_down2(dn_t, d_whc, d_cphc, slab, dn_rb, d_hbuf, d_hc, d_yref, cells_hc, nullptr);
      const bool serves_ok = hc3::serves(gu_t, d_hc, cells_hc);
      hc3::launch(gu_t, dn_t, d_whc, d_cphc, slab, dn_rb, d_xhc, d_hc, d_hbuf, d_ygot, cells_hc, sc_hc, nullptr);
      VX_CK(cudaGetLastError());

      std::vector<float> h_ref(h_init.size()), h_got(h_init.size());
      VX_CK(cudaMemcpy(h_ref.data(), d_yref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(h_got.data(), d_ygot, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
      double num = 0, den = 0;
      bool sent_ok = true;
      for (int c = 0; c < cells_hc; ++c) {
        const int r = c / d_hc.n_used;
        const bool skipped = (r >= n_act_hc) || (h_cp[c] == 0);
        for (int k = 0; k < d_hc.H; ++k) {
          const size_t idx = static_cast<size_t>(c) * d_hc.H + k;
          if (skipped) {
            if (h_got[idx] != kHcSentinel) sent_ok = false;
          } else {
            const double df = static_cast<double>(h_got[idx]) - h_ref[idx];
            num += df * df;
            den += static_cast<double>(h_ref[idx]) * h_ref[idx];
          }
        }
      }
      const double rel_1limb = std::sqrt(num / std::max(den, 1e-30));

      // Prepare grouped expert pointers/activations for this format's d_blobs (hc3::launch skips prep when !serves_ok).
      const int64_t nx_hc = static_cast<int64_t>(R_hc) * d_hc.H;
      hc3::prep_kernel<<<1 + static_cast<unsigned>((nx_hc + 255) / 256), 256>>>(d_whc, d_cphc, cells_hc, d_hc.n_used, sc_hc.groups,
                                                                                d_xhc, nx_hc, sc_hc.xq, sc_hc.xq2);
      // Verify gulop_imma16832_cta_kernel<gu_t, 1> directly against gulop_kernel<gu_t, 1> on all grouped entries
      hc3::Groups h_grp{};
      VX_CK(cudaMemcpy(&h_grp, sc_hc.groups, sizeof(h_grp), cudaMemcpyDeviceToHost));
      const int n_ent = h_grp.n_entries;
      hc3::Layout L_hc{slab, 2 * slab, gu_rb, dn_rb, d_hc.ff, d_hc.H, gu_t, dn_t};
      if (gu_t == T_Q8_0) {
        hc3::gulop_kernel<hc3::kGulQ8, 1><<<64, 256>>>(sc_hc.groups->grp_ptr, sc_hc.groups->grp_start, &sc_hc.groups->n_groups,
                                                       sc_hc.groups->ent_tok, sc_hc.xq, nullptr, L_hc, d_imma_g0, d_imma_u0, 1);
        hc3::gulop_imma16832_cta_kernel<hc3::kGulQ8, 1><<<64, 256>>>(sc_hc.groups->grp_ptr, sc_hc.groups->grp_start,
                                                                     &sc_hc.groups->n_groups, sc_hc.groups->ent_tok, sc_hc.xq,
                                                                     nullptr, L_hc, d_imma_g1, d_imma_u1, 1);
      } else if (gu_t == T_MXFP4) {
        hc3::gulop_kernel<hc3::kGulMxfp4, 1><<<64, 256>>>(sc_hc.groups->grp_ptr, sc_hc.groups->grp_start, &sc_hc.groups->n_groups,
                                                          sc_hc.groups->ent_tok, sc_hc.xq, nullptr, L_hc, d_imma_g0, d_imma_u0, 1);
        hc3::gulop_imma16832_cta_kernel<hc3::kGulMxfp4, 1><<<64, 256>>>(sc_hc.groups->grp_ptr, sc_hc.groups->grp_start,
                                                                        &sc_hc.groups->n_groups, sc_hc.groups->ent_tok, sc_hc.xq,
                                                                        nullptr, L_hc, d_imma_g1, d_imma_u1, 1);
      } else if (gu_t == T_NVFP4) {
        hc3::gulop_kernel<hc3::kGulNvfp4, 1><<<64, 256>>>(sc_hc.groups->grp_ptr, sc_hc.groups->grp_start, &sc_hc.groups->n_groups,
                                                          sc_hc.groups->ent_tok, sc_hc.xq, nullptr, L_hc, d_imma_g0, d_imma_u0, 1);
        hc3::gulop_imma16832_cta_kernel<hc3::kGulNvfp4, 1><<<64, 256>>>(sc_hc.groups->grp_ptr, sc_hc.groups->grp_start,
                                                                        &sc_hc.groups->n_groups, sc_hc.groups->ent_tok, sc_hc.xq,
                                                                        nullptr, L_hc, d_imma_g1, d_imma_u1, 1);
      } else if (gu_t == T_IQ4_XS) {
        hc3::gulop_kernel<23, 1><<<64, 256>>>(sc_hc.groups->grp_ptr, sc_hc.groups->grp_start, &sc_hc.groups->n_groups,
                                              sc_hc.groups->ent_tok, sc_hc.xq, nullptr, L_hc, d_imma_g0, d_imma_u0, 1);
        hc3::gulop_imma16832_cta_kernel<23, 1><<<64, 256>>>(sc_hc.groups->grp_ptr, sc_hc.groups->grp_start,
                                                            &sc_hc.groups->n_groups, sc_hc.groups->ent_tok, sc_hc.xq,
                                                            nullptr, L_hc, d_imma_g1, d_imma_u1, 1);
      } else {
        hc3::gulop_kernel<12, 1><<<64, 256>>>(sc_hc.groups->grp_ptr, sc_hc.groups->grp_start, &sc_hc.groups->n_groups,
                                              sc_hc.groups->ent_tok, sc_hc.xq, nullptr, L_hc, d_imma_g0, d_imma_u0, 1);
        hc3::gulop_imma16832_cta_kernel<12, 1><<<64, 256>>>(sc_hc.groups->grp_ptr, sc_hc.groups->grp_start,
                                                            &sc_hc.groups->n_groups, sc_hc.groups->ent_tok, sc_hc.xq,
                                                            nullptr, L_hc, d_imma_g1, d_imma_u1, 1);
      }
      VX_CK(cudaGetLastError());
      const size_t gu_cnt = static_cast<size_t>(n_ent) * d_hc.ff;
      std::vector<float> hg0(gu_cnt), hu0(gu_cnt), hg1(gu_cnt), hu1(gu_cnt);
      VX_CK(cudaMemcpy(hg0.data(), d_imma_g0, gu_cnt * sizeof(float), cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hu0.data(), d_imma_u0, gu_cnt * sizeof(float), cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hg1.data(), d_imma_g1, gu_cnt * sizeof(float), cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hu1.data(), d_imma_u1, gu_cnt * sizeof(float), cudaMemcpyDeviceToHost));
      double im_num = 0, im_den = 0;
      for (size_t i = 0; i < gu_cnt; ++i) {
        const double dg = static_cast<double>(hg1[i]) - hg0[i];
        const double du = static_cast<double>(hu1[i]) - hu0[i];
        im_num += dg * dg + du * du;
        im_den += static_cast<double>(hg0[i]) * hg0[i] + static_cast<double>(hu0[i]) * hu0[i];
      }
      const double rel_imma = std::sqrt(im_num / std::max(im_den, 1e-30));
      // Also verify 2-limb exact path (gulop<gu_t, 2> + swiglu_q8_2l + exp_down_pre2<dn_t, 2>) vs fp32 (< 5e-4 rel L2)
      VX_CK(cudaMemcpy(d_ygot, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice));
      if (gu_t == T_Q8_0)
        hc3::gulop_kernel<hc3::kGulQ8, 2><<<64, 256>>>(sc_hc.groups->grp_ptr, sc_hc.groups->grp_start, &sc_hc.groups->n_groups,
                                                       sc_hc.groups->ent_tok, sc_hc.xq, sc_hc.xq2, L_hc, sc_hc.gate, sc_hc.up, 1);
      else if (gu_t == T_MXFP4)
        hc3::gulop_kernel<hc3::kGulMxfp4, 2><<<64, 256>>>(sc_hc.groups->grp_ptr, sc_hc.groups->grp_start, &sc_hc.groups->n_groups,
                                                          sc_hc.groups->ent_tok, sc_hc.xq, sc_hc.xq2, L_hc, sc_hc.gate, sc_hc.up, 1);
      else if (gu_t == T_NVFP4)
        hc3::gulop_kernel<hc3::kGulNvfp4, 2><<<64, 256>>>(sc_hc.groups->grp_ptr, sc_hc.groups->grp_start, &sc_hc.groups->n_groups,
                                                          sc_hc.groups->ent_tok, sc_hc.xq, sc_hc.xq2, L_hc, sc_hc.gate, sc_hc.up, 1);
      else if (gu_t == T_IQ4_XS)
        hc3::gulop_kernel<23, 2><<<64, 256>>>(sc_hc.groups->grp_ptr, sc_hc.groups->grp_start, &sc_hc.groups->n_groups,
                                              sc_hc.groups->ent_tok, sc_hc.xq, sc_hc.xq2, L_hc, sc_hc.gate, sc_hc.up, 1);
      else
        hc3::gulop_kernel<12, 2><<<64, 256>>>(sc_hc.groups->grp_ptr, sc_hc.groups->grp_start, &sc_hc.groups->n_groups,
                                              sc_hc.groups->ent_tok, sc_hc.xq, sc_hc.xq2, L_hc, sc_hc.gate, sc_hc.up, 1);
      const unsigned sw_b = static_cast<unsigned>((static_cast<int64_t>(cells_hc) * d_hc.ff + 255) / 256);
      hc3::swiglu_q8_2l_entries_kernel<<<sw_b, 256>>>(sc_hc.gate, sc_hc.up, sc_hc.groups->grp_start, &sc_hc.groups->n_groups,
                                                      d_hc.ff, sc_hc.hq, sc_hc.hq2);
      if (dn_t == T_Q8_0)
        hc3::exp_down_pre2_kernel<8, 2><<<dim3(static_cast<unsigned>((d_hc.H + 31) / 32), static_cast<unsigned>(cells_hc)), 256>>>(
            sc_hc.groups->grp_ptr, sc_hc.groups->grp_start, &sc_hc.groups->n_groups, sc_hc.groups->ent_dst, sc_hc.hq, sc_hc.hq2,
            L_hc, d_ygot);
      else if (dn_t == T_MXFP4)
        hc3::exp_down_pre2_kernel<39, 2><<<dim3(static_cast<unsigned>((d_hc.H + 31) / 32), static_cast<unsigned>(cells_hc)), 256>>>(
            sc_hc.groups->grp_ptr, sc_hc.groups->grp_start, &sc_hc.groups->n_groups, sc_hc.groups->ent_dst, sc_hc.hq, sc_hc.hq2,
            L_hc, d_ygot);
      else if (dn_t == T_NVFP4)
        hc3::exp_down_pre2_kernel<54, 2><<<dim3(static_cast<unsigned>((d_hc.H + 31) / 32), static_cast<unsigned>(cells_hc)), 256>>>(
            sc_hc.groups->grp_ptr, sc_hc.groups->grp_start, &sc_hc.groups->n_groups, sc_hc.groups->ent_dst, sc_hc.hq, sc_hc.hq2,
            L_hc, d_ygot);
      else
        hc3::exp_down_pre2_kernel<20, 2><<<dim3(static_cast<unsigned>((d_hc.H + 31) / 32), static_cast<unsigned>(cells_hc)), 256>>>(
            sc_hc.groups->grp_ptr, sc_hc.groups->grp_start, &sc_hc.groups->n_groups, sc_hc.groups->ent_dst, sc_hc.hq, sc_hc.hq2,
            L_hc, d_ygot);
      VX_CK(cudaGetLastError());
      VX_CK(cudaMemcpy(h_got.data(), d_ygot, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
      double num2l = 0;
      for (int c = 0; c < cells_hc; ++c) {
        const int r = c / d_hc.n_used;
        if ((r >= n_act_hc) || (h_cp[c] == 0)) continue;
        for (int k = 0; k < d_hc.H; ++k) {
          const size_t idx = static_cast<size_t>(c) * d_hc.H + k;
          const double df = static_cast<double>(h_got[idx]) - h_ref[idx];
          num2l += df * df;
        }
      }
      const double rel_2limb = std::sqrt(num2l / std::max(den, 1e-30));
      const bool serves_req = (gu_t == T_Q8_0) ? hc3::q8_on() : (gu_t == T_MXFP4 || gu_t == T_NVFP4) ? hc3::nvfp4_on() : hc3::iq4_q4k_on();
      const bool ok_hc = (!serves_req || serves_ok) && sent_ok && rel_1limb < 2.0e-2 && rel_2limb < 5e-4 && rel_imma < 1e-5;
      ck.line(ok_hc, std::format("hc3-v4  {:6}+{:6} (R={} cells={} entries={}): 1L vs fp32 {:.2e}, 2L vs fp32 {:.2e}, imma16832 {:.2e}, sentinel {}",
                                 ggml_type_name(static_cast<uint32_t>(gu_t)), ggml_type_name(static_cast<uint32_t>(dn_t)),
                                 R_hc, cells_hc, n_ent, rel_1limb, rel_2limb, rel_imma, sent_ok ? "ok" : "FAIL"));
      cudaFree(d_blobs);
    }
    for (void* ptr : hc_allocs) cudaFree(ptr);
    cudaFree(d_xhc), cudaFree(d_hbuf), cudaFree(d_yref), cudaFree(d_ygot);
    cudaFree(d_imma_g0), cudaFree(d_imma_u0), cudaFree(d_imma_g1), cudaFree(d_imma_u1);
    cudaFree(d_whc), cudaFree(d_cphc);
  }
  // Qwen4-35B geometry (H=2048, ff=512, top-8): verify expert_down4_k256 (exact FP32) + hc3 2-limb IQ4_XS & Q4_K down
  {
    Dims d_q4{};
    d_q4.H = 2048;
    d_q4.ff = 512;
    d_q4.n_used = 8;
    d_q4.n_expert = 16;
    const int R_q4 = 8, cells_q4 = R_q4 * d_q4.n_used, n_exp_q4 = 8;
    std::vector<float> h_xq4(static_cast<size_t>(R_q4) * d_q4.H);
    for (float& v : h_xq4) v = (static_cast<float>(static_cast<int>(rng() % 2001u) - 1000)) * 0.002f;
    exec::WindowHeader h_wq4{R_q4, R_q4, 1, 0};
    std::vector<void*> q4_allocs;
    auto q4_alloc = [&](size_t bytes) -> void* {
      void* p = nullptr;
      VX_CK(cudaMalloc(&p, bytes));
      q4_allocs.push_back(p);
      return p;
    };
    const hc3::Scratch sc_q4 = hc3::make_scratch(q4_alloc, R_q4, d_q4);
    float *d_xq4 = nullptr, *d_hq4 = nullptr, *d_ref_v2 = nullptr, *d_ref_v4 = nullptr, *d_got_hc3 = nullptr;
    exec::WindowHeader* d_wq4 = nullptr;
    uint64_t* d_cpq4 = nullptr;
    VX_CK(cudaMalloc(&d_xq4, h_xq4.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_hq4, static_cast<size_t>(cells_q4) * d_q4.ff * sizeof(float)));
    VX_CK(cudaMalloc(&d_ref_v2, static_cast<size_t>(cells_q4) * d_q4.H * sizeof(float)));
    VX_CK(cudaMalloc(&d_ref_v4, static_cast<size_t>(cells_q4) * d_q4.H * sizeof(float)));
    VX_CK(cudaMalloc(&d_got_hc3, static_cast<size_t>(cells_q4) * d_q4.H * sizeof(float)));
    VX_CK(cudaMalloc(&d_wq4, sizeof(h_wq4)));
    VX_CK(cudaMalloc(&d_cpq4, static_cast<size_t>(cells_q4) * sizeof(uint64_t)));
    VX_CK(cudaMemcpy(d_xq4, h_xq4.data(), h_xq4.size() * sizeof(float), cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_wq4, &h_wq4, sizeof(h_wq4), cudaMemcpyHostToDevice));
    struct Q4Pair { int gu, dn; };
    for (Q4Pair pair : {Q4Pair{T_IQ4_XS, T_IQ4_XS}, Q4Pair{T_Q4_K, T_Q4_K}, Q4Pair{T_Q4_K, T_Q5_K}}) {
      const int gu_fmt = pair.gu, dn_fmt = pair.dn;
      const int64_t gu_rb = static_cast<int64_t>(*ggml_tensor_bytes(static_cast<uint32_t>(gu_fmt), d_q4.H));
      const int64_t dn_rb = static_cast<int64_t>(*ggml_tensor_bytes(static_cast<uint32_t>(dn_fmt), d_q4.ff));
      const int64_t slab = static_cast<int64_t>(d_q4.ff) * gu_rb;
      const size_t one_blob = static_cast<size_t>(2 * slab + static_cast<int64_t>(d_q4.H) * dn_rb);
      const size_t blob_stride = (one_blob + 255u) & ~size_t(255);
      auto sb_bytes_of = [](int f) -> size_t { return f == T_IQ4_XS ? 136u : (f == T_Q4_K ? 144u : 176u); };
      std::vector<uint8_t> h_one(one_blob, 0);
      auto fill_k256 = [&](uint8_t* dst, int f, int rows_n, int cols_n, int64_t rb_n) {
        const size_t sb_b = sb_bytes_of(f);
        for (int r = 0; r < rows_n; ++r) {
          uint8_t* rp = dst + static_cast<size_t>(r) * static_cast<size_t>(rb_n);
          for (int sb = 0; sb < cols_n / 256; ++sb) {
            uint8_t* sbp = rp + static_cast<size_t>(sb) * sb_b;
            for (size_t q = 0; q < sb_b; ++q) sbp[q] = static_cast<uint8_t>(rng());
            uint16_t d_h = static_cast<uint16_t>(0x1800u + ((rng() & 3u) << 8));
            if (rng() & 1u) d_h |= 0x8000u;
            std::memcpy(sbp + 0, &d_h, 2);
            if (f == T_Q4_K || f == T_Q5_K) {
              const uint16_t dm_h = static_cast<uint16_t>(0x1600u + ((rng() & 3u) << 8));
              std::memcpy(sbp + 2, &dm_h, 2);
            }
          }
        }
      };
      fill_k256(h_one.data(), gu_fmt, 2 * d_q4.ff, d_q4.H, gu_rb);
      fill_k256(h_one.data() + static_cast<size_t>(2 * slab), dn_fmt, d_q4.H, d_q4.ff, dn_rb);
      uint8_t* d_blobs = nullptr;
      VX_CK(cudaMalloc(&d_blobs, static_cast<size_t>(n_exp_q4) * blob_stride));
      for (int e = 0; e < n_exp_q4; ++e)
        VX_CK(cudaMemcpy(d_blobs + static_cast<size_t>(e) * blob_stride, h_one.data(), one_blob, cudaMemcpyHostToDevice));
      std::vector<uint64_t> h_cp(cells_q4);
      for (int c = 0; c < cells_q4; ++c) h_cp[c] = reinterpret_cast<uint64_t>(d_blobs + static_cast<size_t>((c * 5) % n_exp_q4) * blob_stride);
      VX_CK(cudaMemcpy(d_cpq4, h_cp.data(), cells_q4 * sizeof(uint64_t), cudaMemcpyHostToDevice));
      dense::launch_expert_gate_up2(gu_fmt, d_wq4, d_cpq4, slab, d_xq4, d_q4, d_hq4, cells_q4, nullptr);
      const int prev_dn4 = dense::g_expert_down4;
      dense::g_expert_down4 = 0;
      dense::launch_expert_down2(dn_fmt, d_wq4, d_cpq4, slab, dn_rb, d_hq4, d_q4, d_ref_v2, cells_q4, nullptr);
      dense::g_expert_down4 = 1;
      dense::launch_expert_down2(dn_fmt, d_wq4, d_cpq4, slab, dn_rb, d_hq4, d_q4, d_ref_v4, cells_q4, nullptr);
      dense::g_expert_down4 = prev_dn4;
      hc3::launch(gu_fmt, dn_fmt, d_wq4, d_cpq4, slab, dn_rb, d_xq4, d_q4, d_hq4, d_got_hc3, cells_q4, sc_q4, nullptr);
      VX_CK(cudaGetLastError());
      const size_t n_el = static_cast<size_t>(cells_q4) * d_q4.H;
      std::vector<float> v2(n_el), v4(n_el), h3(n_el);
      VX_CK(cudaMemcpy(v2.data(), d_ref_v2, n_el * sizeof(float), cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(v4.data(), d_ref_v4, n_el * sizeof(float), cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(h3.data(), d_got_hc3, n_el * sizeof(float), cudaMemcpyDeviceToHost));
      double n4 = 0, n3 = 0, den = 0;
      for (size_t i = 0; i < n_el; ++i) {
        const double d4 = static_cast<double>(v4[i]) - v2[i];
        const double d3 = static_cast<double>(h3[i]) - v2[i];
        n4 += d4 * d4;
        n3 += d3 * d3;
        den += static_cast<double>(v2[i]) * v2[i];
      }
      const double rel_v4 = std::sqrt(n4 / std::max(den, 1e-30));
      const double rel_hc3 = std::sqrt(n3 / std::max(den, 1e-30));
      ck.line(rel_v4 < 1e-5 && rel_hc3 < 5e-4,
              std::format("hc3-q4-k256 {:6}+{:6} (H=2048 ff=512 R=8): down4_k256 vs v2 {:.2e}, hc3-2L vs fp32 {:.2e}",
                          ggml_type_name(static_cast<uint32_t>(gu_fmt)), ggml_type_name(static_cast<uint32_t>(dn_fmt)), rel_v4, rel_hc3));
      cudaFree(d_blobs);
    }
    for (void* ptr : q4_allocs) cudaFree(ptr);
    cudaFree(d_xq4), cudaFree(d_hq4), cudaFree(d_ref_v2), cudaFree(d_ref_v4), cudaFree(d_got_hc3);
    cudaFree(d_wq4), cudaFree(d_cpq4);
  }
  // 128K multi-CTA launch_qsa_select bit-identity vs single-CTA qsa_select_kernel
  {
    const int R_qs = 4, max_blk_qs = 8192, top_blk_qs = 64, ratio_qs = 16;
    const int sel_stride_qs = top_blk_qs * ratio_qs + ratio_qs;
    Dims d_qs{};
    d_qs.max_blocks = max_blk_qs, d_qs.ix_top_blocks = top_blk_qs, d_qs.ix_ratio = ratio_qs;
    exec::WindowHeader h_qhdr{R_qs, R_qs, 1, 0};
    exec::Row h_qrows[R_qs] = {
        {0, 8192 * 16 - 1, 0, -1, 0, 0},
        {1, 7999 * 16 + 7 - 1, 0, -1, 0, 0},
        {2, 4096 * 16 + 13 - 1, 0, -1, 0, 0},
        {3, 32 * 16 + 5 - 1, 0, -1, 0, 0},
    };
    std::vector<float> h_scores(static_cast<size_t>(R_qs) * max_blk_qs);
    for (auto& sc : h_scores) sc = static_cast<float>(rng() % 32u) * 0.125f;  // heavy multi-partition ties
    exec::WindowHeader* d_qhdr = nullptr;
    exec::Row* d_qrows = nullptr;
    float* d_scores = nullptr;
    int32_t *d_sel_ref = nullptr, *d_nsel_ref = nullptr, *d_sel_got = nullptr, *d_nsel_got = nullptr;
    VX_CK(cudaMalloc(&d_qhdr, sizeof(h_qhdr)));
    VX_CK(cudaMalloc(&d_qrows, sizeof(h_qrows)));
    VX_CK(cudaMalloc(&d_scores, h_scores.size() * sizeof(float)));
    VX_CK(cudaMalloc(&d_sel_ref, static_cast<size_t>(R_qs) * sel_stride_qs * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_nsel_ref, R_qs * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_sel_got, static_cast<size_t>(R_qs) * sel_stride_qs * sizeof(int32_t)));
    VX_CK(cudaMalloc(&d_nsel_got, R_qs * sizeof(int32_t)));
    VX_CK(cudaMemcpy(d_qhdr, &h_qhdr, sizeof(h_qhdr), cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_qrows, h_qrows, sizeof(h_qrows), cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(float), cudaMemcpyHostToDevice));
    VX_CK(cudaMemset(d_sel_ref, 0xff, static_cast<size_t>(R_qs) * sel_stride_qs * sizeof(int32_t)));
    VX_CK(cudaMemset(d_sel_got, 0xff, static_cast<size_t>(R_qs) * sel_stride_qs * sizeof(int32_t)));

    qsa_select_kernel<<<R_qs, 1024>>>(d_qhdr, d_qrows, d_scores, d_qs, d_sel_ref, d_nsel_ref, sel_stride_qs);
    launch_qsa_select(d_qhdr, d_qrows, R_qs, max_blk_qs, d_scores, d_qs, d_sel_got, d_nsel_got, sel_stride_qs);
    VX_CK(cudaGetLastError());

    std::vector<int32_t> h_nsel_ref(R_qs), h_nsel_got(R_qs);
    std::vector<int32_t> h_sel_ref(static_cast<size_t>(R_qs) * sel_stride_qs);
    std::vector<int32_t> h_sel_got(static_cast<size_t>(R_qs) * sel_stride_qs);
    VX_CK(cudaMemcpy(h_nsel_ref.data(), d_nsel_ref, R_qs * sizeof(int32_t), cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(h_nsel_got.data(), d_nsel_got, R_qs * sizeof(int32_t), cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(h_sel_ref.data(), d_sel_ref, h_sel_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(h_sel_got.data(), d_sel_got, h_sel_got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    size_t qsa_diffs = 0;
    for (int r = 0; r < R_qs; ++r) {
      if (h_nsel_ref[r] != h_nsel_got[r]) {
        ++qsa_diffs;
        continue;
      }
      for (int i = 0; i < h_nsel_ref[r]; ++i) {
        if (h_sel_ref[static_cast<size_t>(r) * sel_stride_qs + i] != h_sel_got[static_cast<size_t>(r) * sel_stride_qs + i])
          ++qsa_diffs;
      }
    }
    ck.line(qsa_diffs == 0,
            std::format("qsa-128k launch_qsa_select split-select vs qsa_select_kernel (R={}, up to {} blocks / 128K ctx): {} diffs",
                        R_qs, max_blk_qs, qsa_diffs));
    cudaFree(d_qhdr), cudaFree(d_qrows), cudaFree(d_scores);
    cudaFree(d_sel_ref), cudaFree(d_nsel_ref), cudaFree(d_sel_got), cudaFree(d_nsel_got);
  }
  // Track D: load-time Q8_0 -> Q4_K / Q5_K / Q6_K re-quantizer round-trip vs quant::dequant_row
  {
    const int rq_nr = 32, rq_nc = 2560;
    const size_t q8_rb = static_cast<size_t>(rq_nc / 32) * 34u;
    std::vector<uint8_t> h_q8(static_cast<size_t>(rq_nr) * q8_rb);
    std::vector<float> h_ref(static_cast<size_t>(rq_nr) * rq_nc), h_got(rq_nc);
    std::normal_distribution<float> nd_rq(0.f, 0.08f);
    for (int r = 0; r < rq_nr; ++r) {
      std::vector<uint16_t> bf(rq_nc);
      for (int c = 0; c < rq_nc; ++c) {
        float v = nd_rq(rng);
        uint32_t u;
        std::memcpy(&u, &v, 4);
        bf[c] = static_cast<uint16_t>(u >> 16);
      }
      dense::bf16_to_q8_0(bf.data(), rq_nc, h_q8.data() + static_cast<size_t>(r) * q8_rb);
      quant::dequant_row(T_Q8_0, h_q8.data() + static_cast<size_t>(r) * q8_rb,
                         h_ref.data() + static_cast<size_t>(r) * rq_nc, rq_nc);
    }
    struct RqCase { uint32_t fmt; double max_l2; const char* name; };
    for (const auto& rc : {RqCase{T_Q6_K, 0.025, "Q6_K"}, RqCase{T_Q5_K, 0.045, "Q5_K"}, RqCase{T_Q4_K, 0.090, "Q4_K"}}) {
      const size_t drb = dense::requant_k_row_bytes(rc.fmt, rq_nc);
      std::vector<uint8_t> h_dst(static_cast<size_t>(rq_nr) * drb);
      dense::requant_q8_0_mat_parallel(h_q8.data(), rq_nr, rq_nc, rc.fmt, h_dst.data());
      double num = 0.0, den = 0.0;
      for (int r = 0; r < rq_nr; ++r) {
        quant::dequant_row(rc.fmt, h_dst.data() + static_cast<size_t>(r) * drb, h_got.data(), rq_nc);
        const float* ref = h_ref.data() + static_cast<size_t>(r) * rq_nc;
        for (int c = 0; c < rq_nc; ++c) {
          const double d = static_cast<double>(h_got[c]) - static_cast<double>(ref[c]);
          num += d * d;
          den += static_cast<double>(ref[c]) * static_cast<double>(ref[c]);
        }
      }
      const double rel_l2 = std::sqrt(num / std::max(den, 1e-30));
      ck.line(rel_l2 < rc.max_l2,
              std::format("dense-rq Q8_0 -> {:4} round-trip vs dequant_row ({}x{}): rel L2 = {:.4f} (lim {:.3f})",
                          rc.name, rq_nr, rq_nc, rel_l2, rc.max_l2));
    }
  }
  check_tc2_16816(ck, device, timing);
  VX_CK(cudaDeviceSynchronize());
  std::printf("kernel check: %d failure(s)\n", ck.fails);
  return ck.fails;
}

}  // namespace vx::gpu
