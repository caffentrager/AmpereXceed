#include "spec/solo_lookahead.h"
#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace vx::spec::dflash2;

#define VX_CHECK(cond)                                                                      \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "solo_fixture: FAIL at line %d: %s\n", __LINE__, #cond);         \
      return 1;                                                                             \
    }                                                                                       \
  } while (0)

int main() {
  int32_t input[16] = {10, 22, 99, 155};
  int32_t proposal[15] = {22, 99, 155, 789};
  float q[15] = {0.7f, 0.8f, 0.9f, 0.5f};
  auto get = [&](int n) { return solo_next(input, n, 10, proposal, q, 4, 0.35f); };
  VX_CHECK(get(0) == -1 && get(1) == 22 && get(4) == 789 && get(5) == -1 && get(16) == -1);
  input[0]++;
  VX_CHECK(get(4) == -1);
  input[0]--;
  input[1]++;
  VX_CHECK(get(4) == -1);
  input[1]--;
  q[3] = 0.1f;
  VX_CHECK(get(4) == -1);
  q[3] = std::numeric_limits<float>::quiet_NaN();
  VX_CHECK(get(4) == -1);
  SoloTicket t{9, 7, 133, 28, 16, 0};
  VX_CHECK(t.matches(9, 7, 133, 28, 16, 0));
  VX_CHECK(!t.matches(0, 7, 133, 28, 16, 0) && !t.matches(8, 7, 133, 28, 16, 0));
  VX_CHECK(!t.matches(9, 6, 133, 28, 16, 0) && !t.matches(9, 7, 134, 28, 16, 0));
  VX_CHECK(!t.matches(9, 7, 133, 29, 16, 0) && !t.matches(9, 7, 133, 28, 8, 0));
  VX_CHECK(!t.matches(9, 7, 133, 28, 16, 1));
  std::puts("solo_fixture: PASS");
  return 0;
}
