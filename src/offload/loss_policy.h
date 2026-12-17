#pragma once
// Speculative-depth skip, window distinct-miss union cap, and per-row cumulative-mass routing policies.
// Original VoltaXceed host/device helpers shared by the CUDA routing plan and unit test fixtures.
#include <cstdint>
#include "exec/window.h"

#if defined(__CUDACC__)
#define VX_LOSS_POLICY_HD __host__ __device__
#else
#define VX_LOSS_POLICY_HD
#endif

namespace vx::offload::loss_policy {
// A chain head has depth zero. Parents are window row indices, not node ids. Unknown mappings retain the cell.
VX_LOSS_POLICY_HD inline int row_depth(const exec::Row* rows, int count, int row) {
  if (!rows || row < 0 || row >= count) return -1;
  const int request = rows[row].req;
  int depth = 0;
  for (int at = row; rows[at].parent >= 0;) {
    const int parent = rows[at].parent;
    if (parent >= at || rows[parent].req != request) return -1;
    at = parent;
    if (++depth >= count) return -1;
  }
  return depth;
}

// Speculative-depth miss skip: applies only to deep speculative tree rows. Committed/prefill rows and Ready VRAM experts are never dropped
// by this rule. The same request's non-pruned higher-rank use protects the expert (the existing request-tail rule).
VX_LOSS_POLICY_HD inline bool depth_drop(const exec::Row* rows, int count, int used, const int32_t* chosen,
                                  const int32_t* pruned, int cell, bool ready, int min_depth, int rank) {
  if (min_depth < 0 || !rows || !chosen || used <= 0 || cell < 0 || cell >= count * used || ready) return false;
  const int row = cell / used;
  if (cell % used < rank || (rows[row].flags & exec::kRowCommit) || row_depth(rows, count, row) < min_depth) return false;
  const int expert = chosen[cell], request = rows[row].req;
  for (int other = 0; other < count; ++other) {
    if (rows[other].req != request || (pruned && pruned[other])) continue;
    for (int k = 0; k < rank && k < used; ++k)
      if (chosen[other * used + k] == expert) return false;
  }
  return true;
}

VX_LOSS_POLICY_HD inline bool nonnegative_finite(float x) { return x >= 0.f && x <= 3.402823466e+38F; }
// K1: the router normalizes its selected slots to mass one (kern/ops.cuh moe_route_kernel). Keep the shortest
// original-rank prefix whose original weights reach p. No reordering, reweighting or renormalisation.
VX_LOSS_POLICY_HD inline int mass_keep(const float* weights, int used, float p) {
  if (!weights || !(p > 0.f && p < 1.f)) return used;
  for (int k = 0; k < used; ++k) if (!nonnegative_finite(weights[k])) return used;
  float mass = 0.f;
  for (int k = 0; k < used; ++k) {
    mass += weights[k];
    if (mass >= p) return k + 1;
  }
  return used;
}

// K2: scores[e] is -1 for a Ready/unused expert, otherwise the sum of original weights of its still-computed
// cells in this layer/window. Highest sum wins; ties keep the lower expert id. A zero budget drops all misses.
VX_LOSS_POLICY_HD inline bool union_keep(const float* scores, int experts, int expert, int cap) {
  if (cap < 0 || !scores || expert < 0 || expert >= experts || scores[expert] < 0.f) return true;
  int ahead = 0;
  for (int other = 0; other < experts; ++other) {
    const float score = scores[other];
    if (score != -1.f && !nonnegative_finite(score)) return true;
    if (score > scores[expert] || (score == scores[expert] && other < expert)) ++ahead;
  }
  return ahead < cap;
}

// Per-row dynamic routing gate threshold (rt_dyn_drop): drop slot when w[slot] < tau * sum(w),
// always keeping the highest-weight slot (lowest index on a tie). No renormalisation; non-finite/negative weights keep all.
VX_LOSS_POLICY_HD inline bool tau_drop_slot(const float* weights, int used, int slot, float tau) {
  if (!weights || !(tau > 0.f && tau < 1.f) || used <= 1 || slot < 0 || slot >= used) return false;
  float tot = 0.f;
  int km = 0;
  for (int k = 0; k < used; ++k) {
    if (!nonnegative_finite(weights[k])) return false;
    tot += weights[k];
    if (weights[k] > weights[km]) km = k;
  }
  if (!(tot > 0.f)) return false;
  return (slot != km) && (weights[slot] < tau * tot);
}
}  // namespace vx::offload::loss_policy
#undef VX_LOSS_POLICY_HD
