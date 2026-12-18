#pragma once
// S3 kernel registry entries: provenance metadata and per-path precision grades. Every S3 entry starts Unverified;
// per-path reference checks (CPU lane / GPU pull / GPU fallback / mixed, fp32-KV build, standard check prompts)
// record their verdicts in apply_verdicts().
#include <cstdint>
#include <string>
#include <vector>

#include "kern/registry.h"
#include "offload/cpu_kernels.h"

namespace vx::offload {

void register_kernels(kern::Registry& reg, cpu::Isa isa);
void apply_verdicts(kern::Registry& reg, cpu::Isa isa);
// "" if the selection allows every S3 entry the run will use (layer formats, R buckets up to min(max_rows, 8)
// per Engine::Impl::sel_rows() / offload::kItemRows; max_rows bounded by S3 kMaxRows=64), else the list.
std::string check_selection(const kern::Registry& reg, const kern::CardKey& card, const kern::Selection& sel, int max_rows,
                            const std::vector<uint32_t>& gu_formats, const std::vector<uint32_t>& down_formats, bool cpu_lane, bool r4);

}  // namespace vx::offload
