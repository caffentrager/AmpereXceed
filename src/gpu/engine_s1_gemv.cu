// Separate No-RDC CUDA translation unit for S1 generic GEMV and routed-expert fallback kernels
// (~310 template instantiations across all 30+ GGML formats x 6 LPR values).
#include "gpu/engine_s1_gemv.h"
#include "gpu/engine_tu_tables.cuh"
#include "core/error.h"
#include "core/ggml_types.h"
#include "kern/dense_expert.cuh"

namespace vx::gpu {
void s1_gemv_init_device_tables() { copy_deq_device_tables_tu(); }
}  // namespace vx::gpu

namespace vx::kern {
namespace {

int gemv_lpr(int ncols) {
  const int g = ncols / 32;
  for (int l : {32, 16, 8, 4, 2})
    if (g % l == 0) return l;
  return 1;
}

#define VX_FORMATS(X) VX_ALL_FORMAT_IDS(X)

template <int T>
void gemv_t(int lpr, const GemvArgs& a, int blocks, cudaStream_t s) {
  switch (lpr) {
    case 32: gemv_kernel<T, 32><<<blocks, 128, 0, s>>>(a); break;
    case 16: gemv_kernel<T, 16><<<blocks, 128, 0, s>>>(a); break;
    case 8: gemv_kernel<T, 8><<<blocks, 128, 0, s>>>(a); break;
    case 4: gemv_kernel<T, 4><<<blocks, 128, 0, s>>>(a); break;
    case 2: gemv_kernel<T, 2><<<blocks, 128, 0, s>>>(a); break;
    default: gemv_kernel<T, 1><<<blocks, 128, 0, s>>>(a); break;
  }
}

}  // namespace

bool gemv_supported(int type) {
  switch (type) {
#define X(T) case T:
    VX_FORMATS(X)
#undef X
    return true;
    default:
      return false;
  }
}

void launch_gemv(int type, const GemvArgs& a, cudaStream_t s) {
  if (a.total_rows <= 0 || a.ncols <= 0 || !a.seg[0].w)
    fail("gemv: empty matrix ({} rows x {} cols)", a.total_rows, a.ncols);
  const int lpr = gemv_lpr(a.ncols);
  const int rows_per_block = 4 * (32 / lpr);
  const int blocks = (a.total_rows + rows_per_block - 1) / rows_per_block;
  switch (type) {
#define X(T) case T: gemv_t<T>(lpr, a, blocks, s); break;
    VX_FORMATS(X)
#undef X
    default:
      fail("gemv: weight format {} not supported", ggml_type_name(static_cast<uint32_t>(type)));
  }
  VX_CK(cudaGetLastError());
}

bool expert_gate_up_accepts(int type) {
  if (vx::kern::lane::is_nl3(type) || vx::kern::lane::is_nl4(type)) return true;
  type = vx::kern::lane::base(type);
  return gemv_supported(type);
}

void launch_expert_gate_up(int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab,
                           const float* x, const Dims& d, float* h, int cells, cudaStream_t s,
                           const vx::kern::lane::CanonBuf* canon) {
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
    VX_FORMATS(X)
#undef X
    default:
      fail("expert gate/up: format {} not supported", ggml_type_name(static_cast<uint32_t>(type)));
  }
  VX_CK(cudaGetLastError());
}

void launch_expert_down(int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab,
                        int64_t down_row, const float* h, const Dims& d, float* out, int cells, cudaStream_t s) {
  if (d.ff / 32 % 4) {
    launch_expert_down_rt(type, hdr, cell_ptr, gu_slab, down_row, h, d, out, cells, s);
    VX_CK(cudaGetLastError());
    return;
  }
  const dim3 grid(static_cast<unsigned>((d.H + 31) / 32), static_cast<unsigned>(cells));
  switch (type) {
#define X(T) case T: expert_down_kernel<T, 4><<<grid, 128, 0, s>>>(hdr, cell_ptr, gu_slab, down_row, h, d, out); break;
    VX_FORMATS(X)
#undef X
    default:
      fail("expert down: format {} not supported", ggml_type_name(static_cast<uint32_t>(type)));
  }
  VX_CK(cudaGetLastError());
}

}  // namespace vx::kern
