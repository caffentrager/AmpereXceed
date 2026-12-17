#pragma once
// Lightweight HC3 grouped routed-expert API header (zero __global__ kernels).
// Heavy gulop / IMMA / NL3 / NL4 / FITQ expert kernel instantiations live in src/gpu/engine_hc3_expert.cu.
#include <algorithm>
#include <cstdint>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "exec/window.h"
#include "kern/dense_expert.cuh"
#include "kern/expert_lane_layout.h"
#include "kern/ops.cuh"

namespace vx::kern::hc3 {

struct block_q8_1 { half2 ds; int8_t qs[32]; };
static_assert(sizeof(block_q8_1) == 36, "block_q8_1 size");

struct Layout {
  int64_t up_off, down_off, gu_row, d_row;
  int n_ff, n_embd, gu_type, d_type;
};

inline constexpr int kGulQ8 = 108;
inline constexpr int kGulMxfp4 = 139;
inline constexpr int kGulNvfp4 = 154;

__device__ __forceinline__ int ggml_cuda_dp4a(int a, int b, int c) { return __dp4a(a, b, c); }

inline constexpr int kMaxCells = 1024;
struct Groups {
  int32_t n_groups, n_entries;
  unsigned long long grp_ptr[kMaxCells];
  int32_t grp_start[kMaxCells + 1];
  int32_t ent_tok[kMaxCells], ent_dst[kMaxCells];
  int32_t cell_ent[kMaxCells];
  int32_t frp_cnt[512];
  int32_t frp_loc[160];
  uint64_t frp_ptr[512];
  unsigned frp_done;
};

struct Scratch {
  Groups* groups = nullptr;
  block_q8_1 *xq = nullptr, *xq2 = nullptr;
  float *gate = nullptr, *up = nullptr;
  block_q8_1* hq = nullptr;
  block_q8_1* hq2 = nullptr;
};

template <class Alloc>
inline Scratch make_scratch(Alloc&& alloc, int max_rows, const Dims& d) {
  Scratch sc;
  const size_t max_cells = std::max<size_t>(128, std::min<size_t>(kMaxCells, static_cast<size_t>(max_rows) * d.n_used));
  sc.groups = static_cast<Groups*>(alloc(sizeof(Groups)));
  sc.xq = static_cast<block_q8_1*>(alloc(static_cast<size_t>(max_rows) * d.H / 32 * sizeof(block_q8_1)));
  sc.xq2 = static_cast<block_q8_1*>(alloc(static_cast<size_t>(max_rows) * d.H / 32 * sizeof(block_q8_1)));
  sc.gate = static_cast<float*>(alloc(max_cells * d.ff * sizeof(float)));
  sc.up = static_cast<float*>(alloc(max_cells * d.ff * sizeof(float)));
  sc.hq = static_cast<block_q8_1*>(alloc(max_cells * d.ff / 32 * sizeof(block_q8_1)));
  sc.hq2 = static_cast<block_q8_1*>(alloc(max_cells * d.ff / 32 * sizeof(block_q8_1)));
  return sc;
}

extern int g_expert_hc3;

bool env_on();
bool q8_on();
bool iq4_q4k_on(int rows = 2);
bool nvfp4_on(int rows = 2);
bool serves(int gu_type, const Dims& d, int cells, int layer = -1);
int fused_rp_gum(int gu_type, int down_type, const Dims& d, int cells, int layer, bool all_vram);
bool can_inline_shg(const uint8_t* shg_w, int shg_type, int H);

void launch_fused_route_prep(
    int R, const exec::WindowHeader* hdr, const float* logits, const float* sh_logit,
    int tp_layer, const uint64_t* vram_ptr, int ep_lo, int ep_n,
    int32_t* chosen, float* wts, float* sg, uint64_t* cell_ptr, MoeStats* tp_stats,
    const Scratch& sc, const float* x, const Dims& d, cudaStream_t s, bool fitq_x = false, bool bump_windows = false,
    bool two_limb = false, const uint8_t* shg_w = nullptr, int shg_type = T_F32);

void launch_fused_route_prep_ep4(
    int R, const exec::WindowHeader* hdr, const float* logits, const float* sh_logit,
    int tp_layer, const uint64_t* vram_ptr, int ep_lo, int ep_n,
    int32_t* chosen, float* wts, float* sg, uint64_t* cell_ptr, MoeStats* tp_stats,
    const Scratch& sc, const float* x, const Dims& d, cudaStream_t s, bool fitq_x = false,
    const uint8_t* shg_w = nullptr, int shg_type = T_F32, bool two_limb = false);

void launch(int gu_type, int down_type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab, int64_t down_row,
            const float* x, const Dims& d, float* hbuf, float* dbuf, int cells, const Scratch& sc, cudaStream_t s,
            int layer = -1, bool all_vram = false, bool skip_prep = false, const vx::kern::lane::CanonBuf* canon = nullptr,
            bool xq_ready = false, const void* xq_override = nullptr);

bool launch_gu_to_hbuf(int gu_type, const exec::WindowHeader* hdr, const uint64_t* cp, int64_t slab, int64_t down_row,
                       const float* x, const Dims& d, float* hbuf, int cells, const Scratch& sc,
                       cudaStream_t s, int layer, bool all_vram);

// kcheck helpers (avoids duplicating hc3 / fitq_hc3 templates inside engine_kcheck.cu)
void kcheck_prep(unsigned grid, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int cells, int n_used,
                 Groups* G, const float* x, int64_t nx, block_q8_1* xq, block_q8_1* xq2);
void kcheck_fitq_imma_pair(int ftype, int Rcur, int cells, int n_ff, int n_embd, int64_t slab, int64_t gu_rb, int64_t dn_rb,
                           const exec::WindowHeader* dhdr, const float* dx, const Scratch& sc, float* dref, float* dim,
                           std::vector<float>& hg_ref, std::vector<float>& hu_ref,
                           std::vector<float>& hg_im, std::vector<float>& hu_im,
                           std::vector<float>& href_v, std::vector<float>& him_v,
                           bool run_fused, std::vector<float>* out_fused_v);
void kcheck_nl_gulop(int nl_type, const Groups* dG, const block_q8_1* dxq, const block_q8_1* dxq2,
                     const Layout& L, float* dgate, float* dup, bool use_imma);
void kcheck_imma16832_tile(const int32_t* dA, const int32_t* dB, int32_t* dD);
void kcheck_gulop_multi(int ftype, unsigned grid, bool multi_opt, const Groups* dG, const block_q8_1* dxq,
                        const Layout& L, float* dg, float* du);
void kcheck_hc3_v4_imma_cmp(int gu_t, const Scratch& sc, const Layout& L,
                            float* dg0, float* du0, float* dg1, float* du1);
void kcheck_hc3_v4_2l_run(int gu_t, int dn_t, int cells, const Dims& d, const Scratch& sc, const Layout& L, float* d_ygot);

}  // namespace vx::kern::hc3
