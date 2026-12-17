// Dynamic loss-policy helpers and S3 registry entries; no CUDA/model execution.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include "offload/loss_policy.h"
#include "offload/s3_registry.h"

namespace {
int checks = 0;
void check(bool ok, const char* label) {
  ++checks;
  if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
}
int main() {
  using namespace vx;
  using namespace vx::offload::loss_policy;
  exec::Row rows[] = {{0,100,71,-1,1,exec::kRowCommit}, {0,101,19,0,2,0}, {0,102,88,1,3,0},
                      {1,100,0,-1,4,exec::kRowCommit}, {1,101,1,3,5,0}, {1,102,2,4,6,0}};
  int32_t chosen[] = {0,1,2,3, 4,5,6,7, 8,9,10,11, 12,13,14,15, 16,17,18,19, 20,21,22,23};
  int32_t pruned[6] = {};
  const auto drop = [&](bool ready = false, int depth = 2) {
    return depth_drop(rows, 6, 4, chosen, pruned, 10, ready, depth, 2);
  };
  check(row_depth(rows, 6, 0) == 0, "head depth zero, independent of node id");
  check(row_depth(rows, 6, 2) == 2, "window parents determine depth");
  check(row_depth(rows, 6, 5) == 2, "second request has its own depth");
  check(drop(), "deep missing low-rank speculative cell drops");
  check(!drop(true), "Ready VRAM expert is retained");
  check(!drop(false, -1), "depth default off");
  check(!drop(false, 3), "shallower speculative cell retained");
  check(!depth_drop(rows, 6, 4, chosen, pruned, 8, false, 2, 2), "high-rank cell retained");
  rows[2].flags = exec::kRowCommit;
  check(!drop(), "certain/prefill row retained even at deep position");
  rows[2].flags = 0;
  chosen[0] = 10;
  check(!drop(), "same-request high-rank use protects expert");
  pruned[0] = 1;
  check(drop(), "pruned high-rank use does not protect expert");
  pruned[0] = 0;
  chosen[0] = 0;
  chosen[12] = 10;
  check(drop(), "other request does not protect expert");
  chosen[12] = 12;
  rows[2].parent = 2;
  check(row_depth(rows, 6, 2) == -1 && !drop(), "invalid/cyclic mapping cannot cause extra loss");
  rows[2].parent = 1;
  check(!depth_drop(nullptr, 6, 4, chosen, pruned, 10, false, 2, 2), "unknown mapping retains cell");

  float weights[] = {0.5f, 0.25f, 0.125f, 0.125f};
  const auto original = std::to_array(weights);
  check(mass_keep(weights, 4, 0.5f) == 1, "mass exact first boundary");
  check(mass_keep(weights, 4, 0.75f) == 2, "mass exact second boundary");
  check(mass_keep(weights, 4, 0.875f) == 3, "mass keeps threshold-crossing slot");
  check(mass_keep(weights, 4, 0.9f) == 4, "mass includes final slot if required");
  check(mass_keep(weights, 4, 0.f) == 4 && mass_keep(weights, 4, 1.f) == 4, "mass off/full retain all");
  check(std::memcmp(weights, original.data(), sizeof(weights)) == 0, "weights are never renormalized");
  float concentrated[] = {0.9f,0.05f,0.03f,0.02f};
  check(mass_keep(concentrated, 4, 0.9f) == 1, "per-token dynamic k differs for concentrated mass");
  float bad[] = {0.9f,std::numeric_limits<float>::quiet_NaN(),0.f,0.f};
  check(mass_keep(bad, 4, 0.9f) == 4, "mass does not mask nonfinite router weights");

  float scores[] = {0.2f,0.7f,0.3f,0.7f,-1.f,0.f};
  check(union_keep(scores, 6, 1, 2) && union_keep(scores, 6, 3, 2), "cap retains two greatest weight sums");
  check(!union_keep(scores, 6, 0, 2) && !union_keep(scores, 6, 2, 2), "cap drops lower weight sums");
  check(union_keep(scores, 6, 1, 1) && !union_keep(scores, 6, 3, 1), "equal scores tie by lower expert id");
  check(union_keep(scores, 6, 4, 0), "Ready/unused sentinel is outside the budget");
  check(!union_keep(scores, 6, 5, 0), "zero budget drops a zero-weight miss as well");
  check(union_keep(scores, 6, 0, -1), "union default off");
  check(union_keep(scores, 6, 5, 6), "large cap keeps all misses");
  scores[2] = std::numeric_limits<float>::infinity();
  check(union_keep(scores, 6, 0, 1), "invalid scores cannot silently hide a router failure");

  kern::Registry reg;
  offload::register_kernels(reg, offload::cpu::Isa::Scalar);
  {
    const auto it_r6 = std::find_if(reg.entries().begin(), reg.entries().end(),
                                    [](const kern::Entry& e) { return e.op == "s3_tail_depth_r6"; });
    check(it_r6 != reg.entries().end(), "S3 registry contains verified 16 GB s3_tail_depth_r6");
    check(it_r6->lossy == kern::Lossy::DefaultOn, "s3_tail_depth_r6 is verified DefaultOn");
  }
  for (const char* op : {"s3_tail_depth","s3_union_cap","s3_mass_k"}) {
    const auto it = std::find_if(reg.entries().begin(), reg.entries().end(),
                                 [&](const kern::Entry& e) { return e.op == op; });
    check(it != reg.entries().end(), "actual S3 registry contains candidate");
    const auto& entry = *it;
    check(entry.lossy == kern::Lossy::OptIn, "measured opt-in lever stays OptIn");
    check(entry.batch_invariant == (entry.op == "s3_mass_k"), "window dependence is accurately registered");
    kern::Selection selection;
    selection.mode = kern::Mode::Default;
    check(!entry.allowed(selection,4), "default without named opt-in keeps candidate off");
    selection.opt_in.push_back(entry.feature);
    check(entry.allowed(selection,4), "default named opt-in is runnable");
    selection.require_batch_invariance = true;
    check(!entry.allowed(selection,4), "legacy Default+repro also excludes all three candidates");
    selection.require_batch_invariance = false;
    selection.mode = kern::Mode::Exact;
    check(!entry.allowed(selection,4), "exact mode excludes candidate even when named");
    selection.mode = kern::Mode::Reproducible;
    check(!entry.allowed(selection,4), "reproducible mode excludes candidate even when named");
    selection.verify = true;
    check(!entry.allowed(selection,4), "verify cannot override reproducible exclusion");
  }
  // Dynamic per-row routing gate threshold (tau_drop_slot): top-1 preserved even when below tau, ties keep lower slot, no renorm
  {
    const float w[] = {0.42f, 0.31f, 0.14f, 0.08f, 0.03f, 0.02f};
    check(!tau_drop_slot(w, 6, 0, 0.05f), "tau_drop_slot keeps rank 0 above threshold");
    check(!tau_drop_slot(w, 6, 3, 0.05f), "tau_drop_slot keeps 0.08 >= 0.05");
    check(tau_drop_slot(w, 6, 4, 0.05f), "tau_drop_slot drops 0.03 < 0.05");
    check(tau_drop_slot(w, 6, 5, 0.05f), "tau_drop_slot drops 0.02 < 0.05");
    const float uniform[] = {0.125f, 0.125f, 0.125f, 0.125f};
    check(!tau_drop_slot(uniform, 4, 0, 0.50f), "tau_drop_slot always preserves top-1 (lowest index on tie)");
    check(tau_drop_slot(uniform, 4, 1, 0.50f), "tau_drop_slot drops tied lower-priority slots when below tau");
    const float bad_tau[] = {0.5f, -0.1f, 0.6f};
    check(!tau_drop_slot(bad_tau, 3, 1, 0.50f), "tau_drop_slot keeps all slots on negative weight");
  }
  std::printf("loss policy and actual S3 selector: %d checks passed; no CUDA/whole-model quality verdict\n", checks);
}
