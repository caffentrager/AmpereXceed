#pragma once
// Merged-grid Q6_K M512 kernel: preserve the two original Q6_K M512 shapes and merge only their grids.
// This isolated harness helper is not registered in or applied to the frozen engine.
// The future engine callsite must additionally preserve its original registry/TC2 fallback and capture guards.
#include "kern/dense_gemv.cuh"

namespace vx::kern::dense {
void launch_gemv2_q6k_ks4(const GemvArgs& a, const Shape& s, int R, cudaStream_t st);
}  // namespace vx::kern::dense

namespace vx::kern::dense::h7 {

// false means no kernel was launched; the caller may then issue its original two calls.
inline bool launch_q6_kv_ks4(int kt, const GemvArgs& k, int vt, const GemvArgs& v,
                            int R, cudaStream_t st) {
  if (kt != T_Q6_K || vt != T_Q6_K || R < 1 || R > 4 ||
      g_sweep_rw || g_sweep_ks || g_sweep_blocks) return false;
  const auto original = [R](const GemvArgs& a) {
    return a.nseg == 1 && a.total_rows == 512 && a.ncols == 2560 && a.ldx == 2560 &&
           a.rows == R && a.hdr && a.x && a.seg[0].w && a.seg[0].y &&
           a.seg[0].rows == 512 && a.seg[0].row_bytes == 2100 &&
           a.seg[0].ldy == 512 && a.seg[0].epi == EPI_NONE;
  };
  if (!original(k) || !original(v) || k.x != v.x || k.hdr != v.hdr) return false;
  const uintptr_t ky = reinterpret_cast<uintptr_t>(k.seg[0].y);
  const uintptr_t vy = reinterpret_cast<uintptr_t>(v.seg[0].y);
  const uintptr_t span = static_cast<uintptr_t>(R) * 512 * sizeof(float);
  if (ky < vy ? vy - ky < span : ky - vy < span) return false;
  const int T = R == 3 ? 4 : R;
  Shape s = gemv2_shape<T_Q6_K>(2560, 512, T);  // never recompute using merged M=1024 (KS would change)
  const int rw = T >= 4 ? 2 : 1;
  if (!s.wide || s.ks != 4 || s.rw != rw || s.blocks != 512 / (2 * rw)) return false;
  GemvArgs a = k;
  a.nseg = 2;
  a.seg[1] = v.seg[0];  // independent weight and output addresses, not adjacent-buffer assumptions
  a.total_rows = 1024;
  s.blocks *= 2;
  launch_gemv2_q6k_ks4(a, s, R, st);
  return true;
}

}  // namespace vx::kern::dense::h7
