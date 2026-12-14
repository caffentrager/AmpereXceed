#pragma once
// Per-replica sticky drafter GPU lease and scoped thread-local session pin across multi-replica sleep/wake.
namespace vx::spec::dflash2 {

int acquire_replica_draft_device();
void release_replica_draft_device(int draft_device);

struct ScopedPinnedDraftDevice {
  int prev = -1;
  explicit ScopedPinnedDraftDevice(int dev);
  ~ScopedPinnedDraftDevice();
  ScopedPinnedDraftDevice(const ScopedPinnedDraftDevice&) = delete;
  ScopedPinnedDraftDevice& operator=(const ScopedPinnedDraftDevice&) = delete;
};

}  // namespace vx::spec::dflash2
