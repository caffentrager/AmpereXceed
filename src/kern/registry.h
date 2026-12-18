#pragma once
// Kernel registry: for every operation, entries per
// (weight format x row-count range R x card class) with a launcher, measured costs and where the code came from.
// The planner and the scheduler read the costs; the engine picks launchers here and nowhere else. There is no
// single-request path: small R ranges carry single-request performance.
// In Exact and Reproducible modes, every selected entry is batch invariant - a row's result does not depend on the other rows of the
// window, the R bucket, row order, padding, or other requests; lossy entries carry their quality-gate verdict and opt-in
// entries are candidates only when the run names them. Which cards an entry can run on (compatibility class)
// and what it costs on a given machine (cost profile with its measurement conditions) are separate keys; names are
// for reports only. An entry's precision grade is determined by its reference-check measurement (Verdict), not how the
// kernel was built; an entry nobody has checked is Unverified and stays out of every selection but a verification run.
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vx::kern {

// What the probe found about a card and its host link.
struct CardKey {
  int cc_major = 7, cc_minor = 0;
  uint64_t vram = 0;            // bytes
  double hbm_gbs = 0;           // measured device-memory bandwidth (load-time copy)
  int pcie_gen = 0, pcie_width = 0;
  int pcie_gen_max = 0, pcie_width_max = 0;
  void set_pcie_link(int cur_gen, int cur_w, int max_gen, int max_w, bool link_measured = false) noexcept {
    pcie_gen_max = max_gen > 0 ? max_gen : cur_gen;
    pcie_width_max = max_w > 0 ? max_w : cur_w;
    pcie_width = cur_w > 0 ? cur_w : max_w;
    const bool narrow = (cur_w > 0 && max_w > 0 && cur_w < max_w);
    pcie_gen = (link_measured || narrow) ? (cur_gen > 0 ? cur_gen : max_gen)
                                         : (max_gen > 0 ? max_gen : cur_gen);
  }
  int pci_device_id = 0;        // e.g. 0x1DB1 V100-SXM2-16GB, 0x1DB5 V100-SXM2-32GB, 0x1DB4 V100-PCIE-16GB,
                                // 0x1DB6 V100-PCIE-32GB, 0x1DF6 V100S-PCIE-32GB (0 = unknown)
  int driver = 0;               // CUDA driver version (cudaDriverGetVersion)
  int app_clock_mhz = 0;        // SM application clock while measured (recorded, never changed)
  bool link_shared = false;     // the host link is shared with another card measured at the same time
  std::string name;             // the driver's name, reports only
  std::string host;             // host fingerprint (probe), a cost profile is not reused across hosts
  bool v100s() const;           // by name or PCI id; the HBM speed is only a hint
  std::string cls() const;      // compatibility class label: "sm70-16g", "sm70-32g", "sm70-32g-v100s"
  std::string profile() const;  // cost-profile key: class + HBM bucket + clock + driver + link + sharing + host
  std::string label() const;    // report label: "V100-SXM2-16GB (PCIe x8 Gen3)" ...
};

// Which cards an entry can run on (compatibility only, no performance).
struct CardMatch {
  int cc_major = 7, cc_minor = 0;  // sm_70 default; cc_major < 0 = arch wildcard (subject to min_cc / max_cc)
  uint64_t vram_min = 0;
  uint64_t vram_max = UINT64_MAX;  // optional upper VRAM bound for capacity-class-specific entries
  int min_cc = -1;                 // optional floor: (cc_major * 10 + cc_minor) >= min_cc (e.g. 80 for sm_80+)
  int max_cc = -1;                 // optional ceiling: (cc_major * 10 + cc_minor) <= max_cc (e.g. 70 for sm_70 only)
  bool matches(const CardKey& k) const {
    const int cc = k.cc_major * 10 + k.cc_minor;
    if (min_cc >= 0 && cc < min_cc) return false;
    if (max_cc >= 0 && cc > max_cc) return false;
    if (cc_major < 0) return k.vram >= vram_min && k.vram <= vram_max;
    return ((k.cc_major == cc_major && k.cc_minor == cc_minor) || (cc_major == 7 && k.cc_major >= 6)) &&
           k.vram >= vram_min && k.vram <= vram_max;
  }
  bool matches_exact(const CardKey& k) const {
    const int cc = k.cc_major * 10 + k.cc_minor;
    if (min_cc >= 0 && cc < min_cc) return false;
    if (max_cc >= 0 && cc > max_cc) return false;
    if (cc_major < 0) return min_cc >= 0 && k.vram >= vram_min && k.vram <= vram_max;
    return k.cc_major == cc_major && k.cc_minor == cc_minor && k.vram >= vram_min && k.vram <= vram_max;
  }
};

// Run modes:
//   Exact        : Exact-grade entries only
//   Reproducible : Exact grade, or Lossy adopted as default-on; batch invariant, and the work split between paths (CPU <-> GPU
//                  fallback) is fixed as well, so a whole run repeats bit for bit
//   Default      : Exact grade or default-on Lossy; opt-in Lossy only when named in Selection::opt_in. Kernels are batch
//                  invariant, but which path computes a chunk (CPU or GPU fallback) may differ between runs, and those
//                  paths may round differently; each path is verified against the reference independently
enum class Mode : uint8_t { Exact = 0, Reproducible = 1, Default = 2 };

// Precision grade, filled from the reference check against src/ref: Exact = mean teacher-forced KL over
// the whole 28-segment evaluation set (28 segments) <= 0.001 and greedy decoding identical on the 4 standard check prompts (structured / ko / en /
// code); a tie flipped at the routing top-k boundary is allowed (it shows as a few large-KL positions, not as drift).
//   Exact      : meets the mean TF KL <= 0.001 and 4-prompt greedy match criteria above
//   Lossy      : checked and outside that bound; quality-gate evaluation decides how it may run (Entry::lossy)
//   Unverified : not checked (every new or borrowed entry starts here); left out of every selection but Selection::verify
// A grade holds for one (op, format) and the R buckets its verdict names: a bucket counts as checked when it was run
// directly or when the bitwise batch-invariance test shows its rows equal to those of a checked bucket.
enum class Precision : uint8_t { Unverified = 0, Exact = 1, Lossy = 2 };
// Quality-gate disposition of an entry graded Lossy. Pending = not yet finalized: a verification run, or a
// default-mode run that names its feature in Selection::opt_in, may use it.
enum class Lossy : uint8_t { Pending = 0, DefaultOn = 1, OptIn = 2, Rejected = 3 };

// Reference verification record: Exact requires mean TF KL over the 28-segment evaluation set (28 segments, 6,392 positions with a next
// token) against src/ref <= 0.001, plus greedy decoding equal on the 4 standard check prompts (structured / ko / en / code). Tie flips
// at the routing top-k boundary (rounding-level discrete splits) are allowed: a segment above 0.001 is no failure when
// a flip caused it. Lossy entries carry their quality-gate numbers. kl_p99 and flips_per_1k are diagnostic report metrics, not
// pass/fail criteria.
struct Verdict {
  Precision grade = Precision::Unverified;
  int r_lo = 1, r_hi = 1;          // R buckets the check covers (directly or through the invariance test)
  double kl_mean = 0;              // TF KL mean over check_set (the 28-segment evaluation whole-set mean, the judged value)
  double kl_max = 0;               // largest per-position TF KL over check_set
  bool greedy = false;             // greedy decoding identical on every check prompt (4 prompts)
  std::string source;              // verification source summary (evaluation set, positions, tie-flip notes)
  std::string check_set{};         // what kl_mean is over and against what, e.g. "28-segment evaluation (6,392 positions) vs src/ref + 4-prompt greedy"
  double kl_p99 = -1;              // p99 of the per-position TF KL over check_set (-1 = not measured)
  // tie flips at the routing top-10 boundary per 1,000 tokens, counted as steps (a segment's KL at rounding level up to
  // a position and above 1e-6 there). Only a segment's first flip shows: a lower bound.
  double flips_per_1k = -1;        // -1 = not measured
};

struct ModePreset {
  Mode mode = Mode::Default;
  bool fast_preset = false;     // --mode fast (bundles pf_hi, pf_far, pf_lastdead, relax; individually overridable)
  bool lossless_alias = false;  // --mode lossless (Mode::Exact + kcheck_compat lossless formats on Ampere/sm_80+)
};

// Parse mode string ("exact" | "lossless" | "reproducible" | "default" | "fast").
ModePreset parse_mode_preset(std::string_view raw, std::string_view label = "--mode");
// Resolve effective mode string: explicit CLI value > VX_MODE env var > fallback.
std::string resolve_mode_string(const std::optional<std::string>& cli_mode, std::string_view fallback = "default");

struct Selection {
  Mode mode = Mode::Exact;
  std::vector<std::string> opt_in;  // lossy features the user switched on (Entry::feature)
  bool verify = false;              // a reference-check run: Unverified entries may run too; Lossy ones follow the mode
  // kernel families left out, as "op/impl" (e.g. "gemv/s1"), "*/impl" (every op of a family), "op/*" or "op/impl@FMT" (one
  // format, e.g. "gemv/s1@Q4_K"): a reference check of a new family switches off the one it replaces, since validation lets one
  // (op, format) use one bit class per mode
  std::vector<std::string> disable;
  bool require_batch_invariance = false;  // Default with s3:repro=1 keeps Default lossy policy, but requires batch-invariant R arithmetic
  bool fast_preset = false;               // --mode fast bundle enabled (individually overridable via --disable / --no-relax / --pf-*)
  bool lossless_preset = false;           // --mode lossless: Mode::Exact with kcheck-verified lossless format-completeness fallback (FITQ/NL4/etc.)
  float route_tau = 0.0f;                 // --route-tau F / VX_ROUTE_TAU (0 = off; dynamic gate drop w_k < tau * sum(w))
  int pf_far_topk = -1;                   // --pf-far-topk N (-1 = env/default, 0 = force off, >0 = explicit far top-k)
  int pf_far_near = -1;                   // --pf-far-near N (-1 = env/default, >=0 = explicit protected tail tokens)
  int pf_lastdead = -1;                   // --pf-lastdead 0|1 (-1 = env/preset, 0 = force off, 1 = force on)
  bool has_opt_in(std::string_view feat) const;
  bool has_disable(std::string_view feat, bool include_wildcards = true) const;
};

// Shared eligibility for explicit load-time dense / lm_head requantization (VX_DENSE_RQ / VX_HEAD_RQ),
// used uniformly by both VRAM budget planning (vram_budget.cpp) and weight loading (engine_impl.cuh).
inline bool explicit_rq_mode_allowed(const Selection& sel) {
  return sel.mode == Mode::Default && !sel.require_batch_invariance;
}
inline bool explicit_dense_rq_allowed(const Selection& sel) {
  return explicit_rq_mode_allowed(sel) && !sel.has_disable("dense_rq");
}
inline bool explicit_head_rq_allowed(const Selection& sel) {
  return explicit_rq_mode_allowed(sel) && !sel.has_disable("head_rq");
}

inline constexpr bool pf_arch_pack_is_ampere() {
#if defined(CX_ARCH_PACK_AMPERE)
  return true;
#else
  return false;
#endif
}

// Automatic pf_hi (single-limb FP16 / INT8 IMMA) promotion in Mode::Default on Ampere+ (sm_80+: A100, CMP 170HX,
// RTX 30xx/40xx/50xx, H100, B200). Strictly preserves 2-limb hilo prefill in Mode::Exact, Mode::Reproducible,
// require_batch_invariance, --verify, --disable pf_hi, VX_PF_HILO=1, VX_PF_HI=0, and on sm_70 / pre-Ampere GPUs.
inline bool pf_hi_auto_default(int cc_major, int cc_minor, const Selection& sel) {
  if constexpr (!pf_arch_pack_is_ampere()) {
    (void)cc_major; (void)cc_minor; (void)sel;
    return false;
  }
  if (sel.mode != Mode::Default || sel.require_batch_invariance || sel.verify) return false;
  if (sel.has_disable("pf_hi") || sel.has_disable("all") || sel.has_disable("*")) return false;
  if (const char* eh = std::getenv("VX_PF_HILO"); eh && *eh && std::atoi(eh) != 0) return false;
  if (const char* ei = std::getenv("VX_PF_HI"); ei && *ei && std::atoi(ei) == 0) return false;
  return (cc_major * 10 + cc_minor) >= 80;
}

// Apply parsed ModePreset to Selection (sets mode / fast_preset / lossless_preset and injects un-disabled fast bundle opt-ins).
void apply_mode_preset(Selection& sel, const ModePreset& preset);

inline constexpr uint32_t kAnyFormat = 0xffffffffu;
// The KV store (op "kv") is graded per (K, V) element-type pair: format = kKvTag | K type << 8 | V type, with
// ggml type ids (F32 = 0, F16 = 1). The registry prints it as "K F32/V F16".
inline constexpr uint32_t kKvTag = 0x4b560000u;
inline constexpr uint32_t kv_format(uint32_t k_type, uint32_t v_type) { return kKvTag | (k_type << 8) | v_type; }
std::string format_name(uint32_t format);  // "Q4_K", "any", "K F32/V F16"

struct Origin {
  std::string source;   // "VoltaXceed", "Strata", "ggml/llama.cpp", "ik_llama.cpp" ...
  std::string where;    // file:line and function of the borrowed piece ("" for ours)
  std::string commit;   // pinned commit / snapshot hash of the source
  std::string license;  // "MIT (c) 2026 Niko1221 and the Strata contributors", "MIT (c) 2023-2026 The ggml authors" ...
  std::string what;     // what was taken: "code", "algorithm", "formula"
};

// Cost of one launch: fixed + per byte + per row. As Entry::model it is the estimate used where no measured record
// covers a call; r_lo..ctx_hi then say what the estimate was fitted on (documentation only).
struct Cost {
  double fixed_us = 0;     // per launch
  double per_byte_ps = 0;  // per weight / input byte read
  double per_row_us = 0;   // per active row
  bool measured = false;   // false = model estimate, true = fitted on a calibration run
  std::string source;      // where the cost parameters came from (calibration profile or analytical model)
  int r_lo = 1, r_hi = 1;  // rows it was fitted on
  int ctx_lo = 0, ctx_hi = 0;  // context it was fitted on (attention ops; 0 = not context dependent)
  double err_frac = 0.5;   // relative error width of predict_us (fit residual for records; [assumption] 0.5 for models)
  double predict_us(double bytes, int rows) const { return fixed_us + per_byte_ps * 1e-6 * bytes + per_row_us * rows; }
  bool covers(int rows, int ctx) const { return measured && rows >= r_lo && rows <= r_hi && (ctx_hi == 0 || (ctx >= ctx_lo && ctx <= ctx_hi)); }
};

// A measured cost belongs to one entry (op, impl, format) and holds for the card profile,
// row range, context range and shape it was measured on - nothing else. Records of other cells are never overwritten.
struct CostRecord {
  std::string profile;         // CardKey::profile() of the calibration run
  int r_lo = 1, r_hi = 1;      // window rows measured
  int ctx_lo = 0, ctx_hi = 0;  // context measured; 0 .. 0 = the op does not depend on context
  std::string shape;           // "" = every shape of the op; else the one it was measured on, e.g. "6144x2560"
  Cost cost;                   // fitted cost (cost.err_frac = fit residual)
  std::string source;          // run log / fit script
  bool covers(const std::string& prof, int rows, int ctx, const std::string& shp) const {
    const bool any_ctx = ctx_lo == 0 && ctx_hi == 0;
    return prof == profile && rows >= r_lo && rows <= r_hi && (any_ctx || (ctx >= ctx_lo && ctx <= ctx_hi)) &&
           (shape.empty() || shape == shp);
  }
  bool same_cell(const CostRecord& o) const {
    return profile == o.profile && r_lo == o.r_lo && r_hi == o.r_hi && ctx_lo == o.ctx_lo && ctx_hi == o.ctx_hi && shape == o.shape;
  }
};
// What a call is expected to cost: from the most specific covering record (measured), else the model (an estimate).
struct Estimate {
  double us = 0;
  bool measured = false;
  double err_us = 0;  // error width: err_frac x us
  const CostRecord* rec = nullptr;
};

struct Entry {
  std::string op;                 // "gemv", "expert_gate_up", "expert_down", "gdn_step", "qsa_attn", ...
  std::string impl;               // kernel family: entries of one implementation share it ("s1", "dense2", ...)
  uint32_t format = kAnyFormat;   // ggml type id of the weights, kAnyFormat for format-free ops
  int r_min = 1, r_max = 1;       // window rows this entry serves
  CardMatch card;
  bool batch_invariant = true;    // proved by the invariance tests (R bucket, row order, padding, other requests)
  uint16_t bit_class = 0;         // numeric bit-equivalence class: entries of one class give the same bits for a row. Invariant modes must use
                                  // one class per (op, format) across all R buckets, or a row's bits would depend on R
  std::vector<Verdict> verdicts;  // reference checks; a later verdict covering the same R replaces an earlier one
  Lossy lossy = Lossy::Pending;   // quality-gate disposition, used where the grade is Lossy
  std::string feature;            // lossy feature name (Selection::opt_in), "" for none
  Cost model;                     // estimate used where no measured record covers the call
  std::vector<CostRecord> measured;  // measured costs of this entry, one per (profile, R, ctx, shape) cell
  Origin origin;
  const void* launcher = nullptr;  // op-specific launch function (the engine casts it to the op's signature)
  bool default_mode_only = false;  // when true, a tensor/R dispatcher never participates in exact/reproducible mode
  bool kcheck_compat = false;      // kcheck-verified format-completeness fallback: eligible in Pass 2 (!Exact, !VX_STRICT_VERIFIED) when no reference-graded entry covers (op, fmt, R)
  // Estimated cost of a call on `card` with `rows` window rows at context `ctx` reading `bytes`. The most specific
  // covering record wins (narrowest R range, then a context range over none, then the narrower one, then a shape
  // match); outside every record the model gives an estimate (Estimate::measured = false).
  Estimate estimate(const CardKey& k, int rows, int ctx, double bytes, const std::string& shape = "") const;
  const Verdict* verdict(int rows) const;    // the latest verdict covering `rows`, nullptr = Unverified
  Precision grade(int rows) const;
  bool allowed(const Selection& s, int rows) const;
  bool compat_allowed(const Selection& s, int rows) const;
};

class Registry {
 public:
  void add(Entry e) { entries_.push_back(std::move(e)); }
  // The entry for (op, format, R, card) allowed by `sel`; among several, the cheapest estimate at (bytes, ctx).
  const Entry* find(const std::string& op, uint32_t format, int rows, const CardKey& card, const Selection& sel,
                    double bytes = 0, int ctx = 0) const;
  // Files a measured cost under the entry it was measured on - (op, impl, format) exactly; rec.profile is set from
  // `card`. A record of the same cell (profile, R range, context range, shape) is replaced, every other is kept.
  // Returns false when no such entry exists.
  bool set_measured(const std::string& op, const std::string& impl, uint32_t format, const CardKey& card, CostRecord rec);
  // Records a reference check on every entry of (op, format) - format-specific entries only, kAnyFormat for
  // format-free ops - of every family. Returns how many entries took it.
  int set_verdict(const std::string& op, uint32_t format, const Verdict& v);
  // The same for one family (impl): a check graded that family's kernels, not the other families' of (op, format).
  int set_verdict(const std::string& op, const std::string& impl, uint32_t format, const Verdict& v);
  // Bit-class validation: every entry the selection allows for one (op, format), whatever its cost or R range (within
  // 1 .. max_rows), must share one bit_class, so find() can only pick inside the validated class. "" = fine, else the list
  // of violations (the engine refuses to start).
  std::string validate(const CardKey& card, const Selection& sel, int max_rows) const;
  const std::vector<Entry>& entries() const { return entries_; }
  std::string to_json(const CardKey& card) const;
  std::string to_table(const CardKey& card) const;  // one line per entry, for the start-up summary report

  private:
  std::vector<Entry> entries_;
};

// Disables S1 fallback entries ("{op}/s1@{fmt}") where a non-S1 family covers all R buckets with at least S1's grade
// (never allowing an Unverified compat entry to displace a Precision::Exact S1 entry). Returns human-readable note.
std::string prefer_non_s1_families(const Registry& reg, const CardKey& card, Selection& sel,
                                   const std::vector<int>& buckets, int max_gemv_rows = 8);

// Canonicalizes lossy/opt-in/disable feature aliases (e.g. "kv-int8" -> "kv_int8", "spec_relax" -> "relax",
// "s3_tail_vram" -> "tail-vram") to the single feature name stored on Registry entries. Returns `raw` unchanged
// when not a known alias.
std::string canonical_feature_name(std::string_view raw);

// Shared host-side registration helpers called by both the GPU runtime engines (S1 / S2 / S4) and
// `validation_registry()`, keeping one source of truth for all op / impl / format / feature names.
void register_s1_kernels(Registry& reg, int max_gemv_rows = 8);
void apply_s1_verdicts(Registry& reg, int max_gemv_rows = 8);
Entry make_mtp_resident_entry(int max_window_rows = 40);
void register_s2_spec_entries(Registry& reg, int max_rows_all = 40, int max_gemv_rows = 8, int max_window_rows = 40,
                              bool h6_u_on = false, bool kv_f16 = false, bool h8_m6_on = false, bool h8_all_t_on = false);
void register_s4_prefill_entries(Registry& reg, int pf_rmax = (1 << 24), bool pf_far_default = false,
                                 bool pf_hi_default = false);

// Complete metadata registry covering S1, dense2, expert4, tc2, S2 spec, S3 offload (all CPU ISAs), and S4 prefill.
const Registry& validation_registry();

// Validates raw CLI `--opt-in` / `--disable` CSV strings (catching empty items like "a,,b" as well as unknown names)
// and parsed `Selection` vectors against `validation_registry()`. Throws `vx::Error` listing valid names on mismatch.
std::vector<std::string> split_selection_csv(std::string_view csv, const char* flag_name = nullptr);
void validate_selection_csv(std::string_view raw_opt_in, bool has_opt_in,
                            std::string_view raw_disable, bool has_disable);
void validate_selection_options(const Selection& sel);

// Startup gate for lossy environment-variable overrides so invalid combinations fail before serving begins rather
// than latching on the first request.
void validate_lossy_env_gates(const Selection& sel, bool prefill_allowed = true);

}  // namespace vx::kern
