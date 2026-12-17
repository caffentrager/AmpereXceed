// S6 base-model sizing metadata, included by src/gpu/tracks.cuh inside the engine TU.
// Snapshot save/load/continue are inline adapters to S2's public API in engine_hooks.h; no S2 internals are accessed.
#include "serve/engine_hooks.h"

namespace vx::serve::eng {

uint64_t dense_bytes(spec::SpecEngine& se) {
  const auto& E = se.base().impl();
  const auto& D = E.D;
  const uint64_t gdn = static_cast<uint64_t>(E.n_gdn) * D.v_heads * D.kd * D.vd;
  const uint64_t conv = static_cast<uint64_t>(E.n_gdn) * 3 * D.conv_dim;
  const uint64_t ple = static_cast<uint64_t>(9) * D.HCH;
  const uint64_t raw = static_cast<uint64_t>(E.n_qsa) * 4 * D.ix_dim;
  return (gdn + conv + ple + raw) * sizeof(float);
}

uint64_t kv_bytes_per_token(spec::SpecEngine& se) {
  const auto& E = se.base().impl();
  const uint64_t elems = static_cast<uint64_t>(E.D.page) * E.D.kv_heads * E.D.hd;
  const uint64_t qjl_b = E.P.k_qjl ? kv_qjl_span_bytes(E.P.kv_mode, elems) : 0ULL;
  uint64_t page_bytes = kv_k_span_bytes(E.P.kv_mode, elems) + kv_v_span_bytes(E.P.kv_mode, elems) +
                        kv_k_scale_span_bytes(E.P.kv_mode, elems) + kv_v_scale_span_bytes(E.P.kv_mode, elems) + qjl_b;
  page_bytes += static_cast<uint64_t>(E.D.page / E.D.ix_ratio) * E.D.ix_dim * sizeof(float);
  return static_cast<uint64_t>(E.n_qsa) * page_bytes / E.D.page;
}

}  // namespace vx::serve::eng
