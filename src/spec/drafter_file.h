#pragma once
// The drafter file: the MTP block fetched from Hugging Face (BF16 tensors,
// one `<name>.bin` per tensor + manifest_part*.json with sha256) converted once into a GGUF v3 file the engine loads.
// It is a derived cache: the fingerprint covers the format version, the recipe, every source tensor's sha256 and the
// main model's head bytes (the small draft head is derived from it); a mismatch rebuilds it.
// Precision only moves the acceptance rate, never the output: verification always uses the exact main head and the
// target distribution is preserved whatever the drafter proposes. So this is not a lossy feature.
//   recipe (default):
//     norms F32 (stored as 1 + w, Gemma style), HC mixers BF16 (as the main GGUF), router + shared-expert gate BF16,
//     other dense Q8_0, the 512 routed experts IQ4_NL (all resident), draft head Q4_K from the main Q6_K head
//     (4-bit full-vocabulary head preserves exact head acceptance; 521 -> 358 MB per draft step)
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

#include "gguf/gguf.h"

namespace vx::spec {

inline constexpr uint32_t kDrafterFormat = 1;

// Returns true iff `spec` names the main model's embedded GGUF MTP block rather than an external drafter path.
inline bool is_embedded_drafter_spec(std::string_view spec) {
  return spec == "@embedded" || spec == "embedded";
}

struct DrafterRecipe {
  uint32_t dense = 8;     // ggml type for the dense projections (Q8_0 = 8, BF16 = 30)
  uint32_t experts = 20;  // routed experts (IQ4_NL = 20, Q8_0 = 8)
  uint32_t head = 12;     // draft head (Q4_K = 12; 0 = none, draft with the main head)
  std::string describe() const;
};

// Identity of the inputs: format, recipe, sorted source sha256 list, main head checksum (when the head is derived).
std::string drafter_fingerprint(const std::filesystem::path& mtp_dir, const gguf::ModelFiles& main, const DrafterRecipe& r);

struct ConvertReport {
  std::string fingerprint;
  uint64_t bytes = 0;
  double seconds = 0;
  double max_rel_err_experts = 0, max_rel_err_dense = 0, max_rel_err_head = 0;  // round-trip checks on sample rows
};
ConvertReport convert_drafter(const std::filesystem::path& mtp_dir, const gguf::ModelFiles& main, const DrafterRecipe& r,
                              const std::filesystem::path& out, int threads);

// Returns the GGUF block index carrying an MTP block (`blk.<L>.nextn.eh_proj(.weight)`), or -1 if absent.
int find_gguf_mtp_layer(const gguf::ModelFiles& mf, int preferred_layer = -1);

// Computes a content-based fingerprint over GGUF MTP tensors (and optional shared main LM head).
std::string gguf_drafter_content_fingerprint(const gguf::ModelFiles& src, int mtp_layer, bool is_embedded,
                                             const gguf::ModelFiles* main_head_src = nullptr);

// Opens a drafter file (`.vxd` format-1 or GGUF with an embedded `blk.<L>.nextn.*` MTP block) and checks its format/fingerprint.
gguf::ModelFiles open_drafter(const std::filesystem::path& path, const std::string& expect_fingerprint);

// Verifies optional model/tokenizer metadata stored in a drafter file against the target model.
void check_drafter_matches_model(const gguf::ModelFiles& dmf, const gguf::ModelFiles& main, const std::string& drafter_path = "");

// fp32 -> fp16 / bf16 with round to nearest even (host)
uint16_t f32_to_f16(float f);

}  // namespace vx::spec
