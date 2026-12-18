// src/spec/dflash2_stub.cpp
// Lightweight stub compiled when -DCX_ENABLE_DFLASH2=OFF.
#include <algorithm>

#include "spec/dflash2_bridge.h"
#include "spec/dflash2_pin.h"

namespace vx::spec::dflash2 {

bool enabled() { return false; }
bool live_enabled() { return false; }
bool tap_dump_enabled() { return false; }
bool mtp_hid_dump_enabled() { return false; }
TapConfig resolve_tap_config(int, int) { return TapConfig{}; }
TapConfig session_tap_config(const Session*) { return TapConfig{}; }
bool is_dmtp(const Session*) { return false; }
bool checkpoint_is_dmtp(const std::string&) { return true; }

void* alloc_tap_buffer(int, int, int) { return nullptr; }
void free_tap_buffer(int, void*) {}

void enqueue_tap_hc4_mean(int, const exec::WindowHeader*, int, const float*, int, int, void*, int, cudaStream_t) {}
void enqueue_tap_hc4_mean_plain(int, int, const float*, int, int, void*, int, cudaStream_t) {}
void enqueue_tap_mixed(int, const exec::WindowHeader*, int, const float*, int, void*, int, cudaStream_t) {}
void enqueue_tap_mixed_plain(int, int, int, const float*, int, void*, int, cudaStream_t) {}
void enqueue_tap_final_mixed(const exec::WindowHeader*, int, const float*, int, void*, int, cudaStream_t) {}
void enqueue_tap_final_mixed_plain(int, const float*, int, void*, int, cudaStream_t) {}

void on_window_begin(Session*, int, const void*, int, int, const int32_t*, const int*, int32_t, float, bool, bool) {}
void on_window_disarm(Session*, bool, bool) {}
void enqueue_l45_signal(Session*, cudaStream_t) {}

Session* create_session(const gguf::ModelFiles&, int, int, int, int, int, int, const ModelFootprintHint&, int, const DraftPlanOverride&, const std::vector<int>&) { return nullptr; }
bool destroy_session(Session*) { return true; }
void reset_req(Session*, int) {}
void invalidate_req(Session*, int) {}

void on_commit(Session*, int, const void*, const int*, const int*, const int32_t*, int, bool, cudaStream_t) {}
void on_commit_batch(Session*, const void*, const CommitItem*, int, bool, cudaStream_t) {}
void on_bonus_token(Session*, int, int, int32_t) {}

bool propose_chain(Session*, const DraftReq&, std::vector<int32_t>&, std::vector<float>&, double*,
                   std::vector<DmtpFreeSlotBranch>*, int, int) { return false; }
int standalone_max_batch_slots(const Session*) { return 0; }
bool propose_standalone_batch(Session*, const std::vector<DraftReq>&,
                              std::vector<std::vector<int32_t>>&,
                              std::vector<std::vector<float>>&,
                              std::vector<uint8_t>&, double*,
                              std::vector<std::vector<int32_t>>*,
                              std::vector<DmtpFreeSlotBranch>*, int, int) { return false; }
int try_handoff(Session*, int, int32_t, int, const int32_t*, int, double, int, int32_t, bool,
                std::vector<int32_t>&, std::vector<float>&, double*) { return -1; }
int hybrid_handoff_depth() { return 0; }
bool capture_dmtp_hidden(Session*, int, const float*, int, cudaStream_t) { return false; }
float dmtp_min_t1_p(const Session*, bool) { return 0.0f; }
void note_dmtp_skip_low_t1(Session*) {}
bool kick_dmtp_async(Session*, int, int32_t, int, int32_t) { return false; }
void set_offload_coverage(Session*, double) {}
void observe_verify_ms(Session*, int, int, double, int) {}
bool propose_dmtp_chain(Session*, int, int32_t, int, int32_t, float, int, int32_t, bool,
                        std::vector<int32_t>&, std::vector<float>&, double*,
                        std::vector<DmtpFreeSlotBranch>*, int, int, const std::vector<int>*,
                        std::vector<int32_t>*) { return false; }
int select_grammar_cutoff(const Session*, const std::vector<float>& probs, bool, float, int cap) {
  return std::min(static_cast<int>(probs.size()), std::max(0, cap));
}
int dmtp_max_batch_slots(const Session*) { return 0; }
int dmtp_batch_min_cap(const Session*) { return 4; }
void on_mtp_hid_rows(Session*, const int*, const int*, const float*, int, int, cudaStream_t) {}
bool capture_dmtp_hidden_slot(Session*, int, const float*, int, cudaStream_t) { return false; }
bool propose_dmtp_batch(Session*, const std::vector<DmtpBatchReq>&,
                        std::vector<std::vector<int32_t>>&,
                        std::vector<std::vector<float>>&,
                        std::vector<uint8_t>&, double*, int) { return false; }
void reset_stats(Session*) {}
std::string stats_report(Session*) { return {}; }
void set_lang_guard_mask(Session*, const uint32_t*, size_t, const uint32_t*, size_t) {}
void set_slot_lang_guard(Session*, int, bool) {}
void set_slot_lang_guard_code(Session*, int, int32_t) {}

int acquire_replica_draft_device() { return -1; }
void release_replica_draft_device(int) {}
ScopedPinnedDraftDevice::ScopedPinnedDraftDevice(int) {}
ScopedPinnedDraftDevice::~ScopedPinnedDraftDevice() = default;

}  // namespace vx::spec::dflash2
