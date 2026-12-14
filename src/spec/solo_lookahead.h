#pragma once
#include <algorithm>
#include <cstdint>

namespace vx::spec::dflash2 {
// Metadata is private to the single draft worker. A hit reuses draft logits
// only. Verification and sampling of every output remain on the target path.
struct SoloTicket {
  uint64_t seq = 0;
  int req = -1, root = -1, pos = -1, block = 0, guard = 0;

  bool matches(uint64_t s, int q, int token, int p, int b, int g) const {
    return s != 0 && seq == s && q == req && root == token && p == pos &&
           b == block && guard == g;
  }
};

inline int solo_next(const int32_t* chain, int n, int32_t predicted_root,
                     const int32_t* previous, const float* prob, int count, float min_p) {
  if (n < 1 || n > count || count > 15 || chain[0] != predicted_root ||
      previous[n - 1] < 0 || !(prob[n - 1] >= min_p && prob[n - 1] <= 1.0f)) return -1;
  if (!std::equal(chain + 1, chain + n, previous)) return -1;
  return previous[n - 1];
}
}  // namespace vx::spec::dflash2
