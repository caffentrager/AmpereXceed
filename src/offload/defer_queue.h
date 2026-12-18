#pragma once
// link-free tail-defer (StageConfig::defer_cpu): the deferred cells of tail-only experts outside VRAM go to the CPU
// lane as low-priority work. One slot = one cell (one row of one expert), in pinned RAM the GPU maps.
//  - k_plan publishes: the row's input and the slot's words, then (system fence) the claim word, then the tag. It
//    rewrites a slot only when every chunk of the slot's last publication is finished (fin == nch), so no worker still
//    writes into it, and only when no carry still reads it (a ring of slots much longer than the delay).
//  - A worker takes queue chunks only when no area has a unit to claim (CpuLane::try_dq after try_one), at most
//    DqView::max_workers at once: claim (CAS on claim), compute into the chunk's partial unless cancelled, count it in
//    agg; the last one sums the partials in chunk order into res and stores done = tag (nothing skipped), then fin.
//  - The target layer's carry (k_carry_inj) reads done: = tag -> res is added; else it stores cancel = tag and the cell
//    keeps the tail skip. Later chunks of a cancelled slot are skipped, so the slot still drains.
#include <cstdint>

namespace vx::offload {

struct alignas(64) DqSlot {
  uint32_t tag;      // publication tag (nonzero); stored last by the GPU
  int32_t layer, expert, nch;
  uint64_t claim;    // (tag << 32) | chunks claimed
  uint64_t agg;      // (tag << 32) | (chunks counted << 16) | chunks skipped
  uint64_t fin;      // (tag << 32) | chunks finished (each chunk's last access)
  uint32_t cancel;   // = tag: the carry no longer reads it (skip what is left)
  uint32_t done;     // = tag: res holds the cell's expert output
  uint32_t flags;    // bitmask of kItemFlag* (0 = full primary precision)
  uint32_t fill[3];  // explicit fill to the 64-byte line (MSVC C4324 otherwise; offsets and size unchanged)
};
static_assert(sizeof(DqSlot) == 64, "DqSlot: one 64-byte line");

struct DqView {
  DqSlot* slot = nullptr;          // [n] mapped
  const float* x = nullptr;        // [n][H] mapped: the row's MoE input (the layer's `mixed` row)
  double* part = nullptr;          // [n][NC][H] chunk partials (host)
  float* res = nullptr;            // [n][H] mapped: the summed output
  const uint32_t* head = nullptr;  // mapped: publications so far (a worker rescans the slots only after it moves)
  int n = 0, NC = 0;
  int max_workers = 1;             // workers on the queue at once
};

}  // namespace vx::offload
