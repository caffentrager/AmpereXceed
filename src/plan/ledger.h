#pragma once
// Memory capacity ledger and analytical per-window bandwidth floor across VRAM, host RAM, and SSD tiers.
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/kv_mode.h"
#include "model/qwen4exp.h"

namespace vx::plan {

struct Card {
  uint64_t vram = 0;      // bytes usable by the engine on this card
  std::string label;      // e.g. "GPU 0 V100-SXM2-16GB" or "32 GB (what-if)"
  bool integrated = false;
};

struct Inputs {
  // model
  uint64_t dense = 0, routed_expert = 0, ple_table = 0, token_embd = 0;
  double expert_avg = 0;            // bytes of one expert (gate+up+down)
  int n_layer = 0, n_expert = 0, n_expert_used = 0, n_qsa = 0, n_gdn = 0;
  uint64_t kv_bytes_per_token = 0;  // fp16 KV + indexer keys, from ledger v2 (state_bytes below)
  uint64_t state_bytes = 0;         // per-request recurrent state (GDN + conv + PLE + indexer ring), from ledger v2
  int requests = 1;                 // concurrent requests the KV and state are counted for
  // machine
  std::vector<Card> cards;
  uint64_t ram_total = 0, ram_available = 0;
  // run
  int ctx = 32768;
  int kv_page = 64;                // StateConfig KV allocation granularity; inputs_from_model keeps the same value
  uint64_t mtp_bytes = 0;           // external MTP drafter (not in the GGUF files)
  uint64_t mtp_head_bytes = 0;      // MTP drafter head-only footprint in bytes (0 = unknown)
  // PLE rows (IQ4_NL rows of 90 B, 16 rows per token); SSD reads occur in pages of `ssd_page` bytes
  int ple_rows_per_token = 16;
  uint32_t ple_row_bytes = 90;
  uint32_t ssd_page = 4096;
  // ledger assumptions, kept explicit so a measured value can replace each one
  uint64_t per_card_fixed = 1680000000ull;   // context + driver + workspace [assumption]
  uint64_t ram_reserved = 7000000000ull;     // OS + engine + pinned staging [assumption]
  uint64_t host_fixed = 0;                 // additional measured pinned / IO workspace, not included in ram_reserved
  // bandwidths for the floor (GB/s); 0 = unknown
  double bw_hbm = 830, bw_cpu = 0, bw_link = 0;
  // VRAM hit rate h(f) as (f, h) points; f = fraction of experts resident in VRAM
  std::vector<std::pair<double, double>> hit_curve;
  std::string hit_curve_label;
  uint64_t workspace_bytes = 0;  // selected subset's additional device workspace, excluded from fixed/state/MTP above
};

struct Result {
  std::string regime;               // V, VR, VRS
  uint64_t one_time = 0, kv = 0;
  uint64_t expert_vram = 0, expert_ram = 0, expert_ssd = 0;
  uint64_t ple_ram = 0, ple_ssd = 0;
  double vram_fraction = 0, hit = 0;
  std::vector<uint64_t> expert_vram_per_card;
  // floor per decode token at T=1 (ms)
  double t_dense_ms = 0, t_hit_ms = 0, t_miss_cpu_ms = 0, t_ssd_note = 0;
  std::vector<std::string> notes;
};

// ---- Whole-budget placement candidates ----------------------------------------------------------------------------------
// compute() fills RAM in a baseline order: token_embd -> experts -> PLE. A Candidate names every tier share; evaluate()
// checks it against the whole VRAM and RAM budget (fixed parts included) and counts the SSD demand of every tier
// together (experts + PLE + KV), so the regime follows the total SSD demand.
enum class MtpMode : uint8_t { Off = 0, HeadOnly = 1, Body = 2 };
enum class StagingMode : uint8_t { PerCell = 0, Ring = 1 };
struct Candidate {
  std::string name;
  uint64_t expert_vram = 0, expert_ram = 0;  // routed experts by tier; the rest are on SSD
  std::vector<uint64_t> expert_vram_per_card;
  uint64_t ple_ram = 0;                      // PLE bytes held in RAM: pinned table share, or the engine's row cache
  bool ple_row_cache = true;                 // PLE read with direct I/O into the engine's row cache (else page cache)
  int kv_ctx = 0;                            // context the KV is sized for, per request (0 = Inputs::ctx)
  MtpMode mtp = MtpMode::Body;
  StagingMode staging = StagingMode::PerCell;
  // Explicit tier shares for the whole-budget calculation. These nonzero shares are planning-only until the
  // corresponding execution path is certified; the first-release candidates keep PLE in RAM/SSD and KV/state in VRAM.
  uint64_t ple_vram = 0, kv_ram = 0, kv_ssd = 0, state_ram = 0, state_ssd = 0;
};
struct Evaluation {
  bool fits = false;
  bool execution_supported = true;
  std::string regime;                        // V / VR / VRS by the total SSD demand
  uint64_t vram_need = 0, vram_have = 0, ram_need = 0, ram_have = 0;
  uint64_t ssd_expert = 0, ssd_ple = 0, ssd_kv = 0;  // bytes that live on SSD
  uint64_t ssd_state = 0;
  double hit = 0;                            // VRAM hit rate h(f)
  // SSD demand per decode token at T = 1 [estimate]: expert misses that are not in RAM (uniform over the non-resident
  // experts) and PLE rows not held in RAM (uniform over the table, row cache reuse not counted), in SSD pages
  double ssd_expert_bytes_per_token = 0, ssd_ple_reads_per_token = 0;
  std::vector<std::string> notes;
};
Evaluation evaluate(const Inputs& in, const Candidate& c);
// Reference candidate set: "experts first" (= compute()'s order), "PLE first (part)", and "MTP off".
std::vector<Candidate> candidates(const Inputs& in);
void print_candidates(const Inputs& in, const std::vector<Candidate>& cs);

// Startup feasibility and regime classification thresholds.
enum class Storage : uint8_t { Unknown, Ssd, HddOnly };
struct BranchInputs {
  Storage storage = Storage::Unknown;
  uint64_t margin = 500000000;  // m = 0.5 decimal GB boundary headroom threshold
  double hit_threshold = 0.8;   // theta_h expert cache hit-rate threshold
};
struct StartupCandidate {
  std::vector<int> cards;
  Candidate placement;
  Evaluation budget;
  bool feasible = false, multi_card = false, a_boundary = false, spill_alternative = false;
  bool d = false, ple_ssd = false, kv_ssd = false;
  std::string property;  // A / B / C / E; D and storage properties are independent
  uint64_t expert_capacity = 0, headroom = 0;
  double rho = 0;
  int requested_ctx = 0, max_ctx = 0;
  std::vector<std::string> guidance;
};
StartupCandidate classify(const Inputs& in, const Candidate& c, const BranchInputs& policy);
// Evaluates whole-budget feasibility across nonempty card subsets without running device timing trials.
std::vector<StartupCandidate> startup_candidates(const Inputs& in, const BranchInputs& policy);
void print_startup(const std::vector<StartupCandidate>& cs, const BranchInputs& policy);

// ---- Request state and window scratch sizing ----------------------------------------------------------------------------
// The planner (admission, maximum concurrent requests, expert cache size) and the engine (its pools) use these numbers;
// the engine prints its allocation next to them at load. KV elements: StateConfig::kv_k_bytes / kv_v_bytes.
enum class IndexerStore : uint8_t {
  PooledF32 = 0,  // S1 engine: one pooled + normed + roped key per indexer block (ix_dim fp32 per ix_ratio tokens)
  RawF16 = 1,     // raw per-token keys in fp16 (the scheduler simulator's ledger: 27,648 B/token with fp16 KV)
};
struct StateShape {
  int n_qsa = 0, n_gdn = 0, kv_heads = 0, key_len = 0, value_len = 0, ix_dim = 0, ix_ratio = 4;
  int v_heads = 0, kd = 0, vd = 0, k_heads = 0, conv_dim = 0, conv_hist = 3, hch = 0, ple_slots = 9;
  // activations of one window row (the engine's per-row buffers: HC streams, GDN / QSA / MoE scratch, routed cells)
  uint64_t act_floats_per_row = 0;
  int vocab = 0;             // logits per row
};
StateShape state_shape(const model::ModelBinding& mb);

struct StateConfig {
  int ctx = 4096;              // positions per request
  int requests = 1;            // concurrent request slots
  int kv_page = 64;            // KV allocation granularity (tokens)
  int kv_k_bytes = 2, kv_v_bytes = 2;  // KV element sizes in bytes: 2 = fp16 (default), 4 = fp32 (exact mode / K of k32), 0 = sub-byte Q4
  int kv_group_scale_bytes = 0;  // scale bytes per 64 K or V values (int8: 2, q4: 4)
  std::optional<KvMode> kv_mode;  // exact mode when set (supports sub-byte KvMode::Q4)
  void set_kv(KvMode m) {
    kv_mode = m;
    kv_k_bytes = vx::kv_k_bytes(m);
    kv_v_bytes = vx::kv_v_bytes(m);
    kv_group_scale_bytes = vx::kv_group_scale_bytes(m);
  }
  IndexerStore indexer = IndexerStore::PooledF32;
  int gdn_state_bytes = 4;     // committed recurrent state dtype (fp32)
  // S2 tree windows (0 in S1): widest per-layer frontier of a window, and nodes whose GDN inputs are kept for the replay
  int frontier_nodes = 0;
  int replay_nodes = 0;
  int replay_bytes = 4;        // dtype of the stored replay inputs (q, k, v, gate, a, b)
  // miss staging: one slot per routed cell of the largest window (capped at the layer's experts), max blob size
  int max_rows = 8;
  int n_used = 10;
  int n_expert = 512;
  uint64_t max_blob = 0;
  int staging_buffers = 1;     // 2 = double-buffered (S3 overlap)
  uint64_t graph_reserve = 96'000'000;  // graph instantiation and lazily created module data [assumption until measured]
  uint64_t driver_reserve = 0;          // context + driver, measured by the engine as (total - free) before allocating
  // additional device and host scratch budgets (0 = not used by this configuration)
  uint64_t proposal_bytes = 0;      // speculative proposal store of a window (full-vocabulary proposals ~1 MB per node)
  int spec_kv_rows = 0;             // speculative rows whose KV / indexer entries sit in window scratch
  uint64_t mtp_state_per_request = 0;  // MTP drafter state per request
  uint64_t sampler_per_request = 0;    // sampler + grammar state per request
  uint64_t prefill_workspace = 0;   // prefill chunk workspace (~1.16 GiB at 2,048 rows)
  // host side (RAM): pinned expert pool, bounce ring (no host-register path), SSD IO ring, reserved demand buffers
  uint64_t host_pool = 0, bounce_ring = 0, io_ring = 0, demand_reserve = 0;
};
struct StateBytes {
  uint64_t kv_per_token = 0;        // KV + indexer keys, all QSA layers
  uint64_t kv_per_request = 0;      // rounded up to whole pages
  uint64_t gdn_per_request = 0, conv_per_request = 0, ple_per_request = 0, ring_per_request = 0;
  uint64_t per_request = 0;         // sum of the above
  uint64_t frontier = 0, replay = 0, staging = 0, reserve = 0;
  uint64_t activations = 0, logits = 0;  // per window: max_rows x (act_floats_per_row x 4 + indexer scores), max_rows x vocab x 4
  uint64_t spec = 0;                // proposal store + speculative KV scratch
  uint64_t prefill = 0;             // prefill workspace
  uint64_t per_request_extra = 0;   // MTP drafter + sampler / grammar state per request
  uint64_t total = 0;               // device: requests x per_request + frontier + replay + staging + activations + logits +
                                    // spec + prefill workspace + reserve
  uint64_t host_total = 0;          // host: pinned pool + bounce ring + IO ring + demand buffers
  // most requests that fit `budget` bytes: matches `total` - fixed parts once (frontier, replay, staging,
  // activations, logits, spec, prefill, reserve), per_request + per_request_extra per request
  int max_requests(uint64_t budget) const;
};
StateBytes state_bytes(const StateShape& s, const StateConfig& c);

// Prefill workspace model (StateConfig::prefill_workspace):
//   buffers * largest non-resident expert range of a single layer (~1.14-1.18 GB at long chunks, less at short ones)
//   + sub-chunk constant scratch (attention, indexer, head: ~0.80 GB at sub-chunk 2048, ~1.3 GB at 4096)
//   + chunk_rows * per-row activation bytes (HC streams 40 KB + pass inputs: ~42 KB).
struct PrefillWork {
  int buffers = 2;
  uint64_t layer_range_max = 1180000000ull;  // max non-resident expert stream per layer (IQ3_S, 16 GB cache)
  uint64_t sub_chunk_const = 800000000ull;   // sub-chunk 2048 scratch
  int chunk_rows = 16384;
  uint64_t row_bytes = 42000;                // per-row activation bytes
};
uint64_t prefill_workspace(const PrefillWork& w);
std::string describe(const StateBytes& b, const StateConfig& c);

// kv_k_bytes / kv_v_bytes: KV element sizes in bytes (2 = fp16 default, 4 = fp32)
Inputs inputs_from_model(const model::ModelBinding& mb, int kv_k_bytes = 2, int kv_v_bytes = 2);
Inputs inputs_from_model(const model::ModelBinding& mb, KvMode kv_mode);
Result compute(const Inputs& in);
void print(const Inputs& in, const Result& r);

// Default expert cache hit-rate curve h(f) as a function of VRAM resident fraction f.
std::vector<std::pair<double, double>> default_hit_curve();

}  // namespace vx::plan
