// S1 execution skeleton: loading, expert placement, CUDA graphs per R bucket, the step loop and the kernel check.
// One translation unit holds every S1 kernel (src/kern/*.cuh) so the device tables need no relocatable device code.
#include "gpu/engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#endif

#include "core/error.h"
#include "core/ggml_types.h"
#include "exec/lane.h"
#include "exec/close_coordinator.h"
#include "exec/window.h"
#include "exec/work.h"
#include "gpu/track.h"
#include "gpu/engine_s1_gemv.h"
#include "gpu/engine_tu_tables.cuh"
#include "gpu/weight_cache.h"  // bench --arms: weights the next engine of this process takes over
#include "kern/ops.cuh"
#include "kern/dense_register.h"
#include "kern/hc3_expert.cuh"   // q8_1 routed experts on the S3 cell layout (Default mode)
#include "kern/dense_tc2_dispatch.cuh"  // dense track kernels v2 (impl "dense2"), after ops.cuh
#include "kern/dense_gdn_input.cuh"  // candidate launch grouping; existing selected GEMV2 precision class only
#include "kern/dense_hcq8.h"     // "HC int8": BF16 HC down / up re-quantized to Q8_0 at load (dense track)
#include "kern/pf_gemm.cuh"
#include "kern/registry.h"
#include "mem/market.h"
#include "tier/ple_tier.h"  // S5: PLE rows read ahead
#include "plan/ledger.h"
#include "plan/loss_identity.h"
#include "platform/platform.h"
#include "platform/ram_probe.h"
#include "prefill/host_plan.h"
#include "quant/dequant.h"
#include "quant/ggml_tables.h"

namespace vx::gpu {
void pf_init_gemm_tables();
void pf_prepare_smem_for_capture();
void pf_launch(uint32_t type, const kern::PfGemmArgs& a, dim3 grid, cudaStream_t s);
void kcheck_init_device_tables();
void engine_set_fast_fp32_math(bool enable) { vx::kern::set_fast_fp32_math_device(enable); }
void engine_init_device_tables() {
  copy_deq_device_tables_tu();
  s1_gemv_init_device_tables();
  dense_gemv_store_init_device_tables();
  dense_gemv_inject_init_device_tables();
  dense_gemv_combine_init_device_tables();
  dense_gdn_input_init_device_tables();
  dense_expert_init_device_tables();
  dense_tc2_init_device_tables();
  hc3_expert_init_device_tables();
}
}  // namespace vx::gpu

namespace vx::kern {
namespace {

void init_device_tables() {
  vx::gpu::engine_init_device_tables();
  vx::gpu::pf_init_gemm_tables();
  vx::gpu::kcheck_init_device_tables();
}

void register_kernels(Registry& reg) { register_s1_kernels(reg, kGemvRows); }

}  // namespace
}  // namespace vx::kern

namespace vx::gpu {
void pf_launch_gemv_f32_s1(const kern::GemvArgs& a, cudaStream_t s) { kern::launch_gemv(kern::T_F32, a, s); }
// ---- engine hook v1: track registry ---------------------------------------------------------------------------------
namespace {
std::vector<Track>& track_store() {
  static std::vector<Track> v;  // function-local: the tracks register at static initialisation, in include order
  return v;
}
}  // namespace
bool add_track(const Track& t) {
  for (const Track& o : track_store())
    if (std::string(o.name) == t.name) fail("engine hook: track {} registered twice", t.name);
  track_store().push_back(t);
  return true;
}
const std::vector<Track>& tracks() { return track_store(); }
void register_engine_kernels(kern::Registry& reg) {
  kern::register_s1_kernels(reg, kern::kGemvRows);
  kern::apply_s1_verdicts(reg, kern::kGemvRows);
  kern::Registry dense_candidates;
  kern::dense::register_dense_kernels(dense_candidates);
  kern::dense::register_tc2_dispatch(dense_candidates);
  for (const kern::Entry& e : dense_candidates.entries())
    if (e.impl == kern::dense::kTc2Impl) reg.add(e);
  for (const kern::Entry& e : dense_candidates.entries())
    if (e.impl != kern::dense::kTc2Impl) reg.add(e);
  kern::dense::register_dense_expert_kernels(reg);
  for (const Track& t : tracks())
    if (t.add_kernels) t.add_kernels(reg);
}
const char* step_name(Step s) {
  static const char* const n[] = {"Input", "Ple", "HcAttn", "Gdn", "Qsa", "Inject", "HcFfn", "Moe", "Head", "Output"};
  return s < Step::Count ? n[static_cast<int>(s)] : "?";
}
size_t set_weight_cache(bool on) {
  auto& c = weight_cache();
  size_t taken = 0;
  {
    std::lock_guard<std::mutex> g(c.mu);
    taken = c.taken;
    c.taken = c.given = 0;
  }
  weight_cache_reset(on);
  return taken;
}
}  // namespace vx::gpu

#include "gpu/engine_impl.cuh"
#include "gpu/engine_api.cuh"
#include "gpu/tracks.cuh"  // the tracks' engine code (hook v1), one include per track in merge order

namespace vx::gpu {

uint64_t Engine::release_prefill_workspace() {
  if (!impl_ || !impl_->cfg.prefill_allowed) return 0;
  int prev = 0;
  VX_CK(cudaGetDevice(&prev));
  uint64_t gained = 0;
  try {
    auto* owner = pf_offload_owner(*impl_);
    if (owner && owner->ws_lend_enabled()) {
      const uint64_t before = impl_->expert_vram_bytes;
      VX_CK(cudaSetDevice(impl_->cfg.device));
      pf_executor(*impl_).ws_lend_now();
      impl_->expert_vram_bytes = owner->vram_bytes();
      if (impl_->expert_vram_bytes > before) gained = impl_->expert_vram_bytes - before;
    }
  } catch (...) {
    (void)cudaSetDevice(prev);
    throw;
  }
  VX_CK(cudaSetDevice(prev));
  return gained;
}

void Engine::acquire_prefill_workspace() {
  if (!impl_ || !impl_->cfg.prefill_allowed || !pf_offload_owner(*impl_)) return;
  int prev = 0;
  VX_CK(cudaGetDevice(&prev));
  try {
    VX_CK(cudaSetDevice(impl_->cfg.device));
    auto& pf = pf_executor(*impl_);
    if (pf.ws_lent && pf.placement_owner) {
      pf.placement_owner->ws_reclaim();
      for (const auto& r : pf.ws_regions) VX_CK(cudaMemset(r.first, 0, r.second));
      VX_CK(cudaDeviceSynchronize());
      pf.ws_lent = false;
      impl_->expert_vram_bytes = pf.placement_owner->vram_bytes();
    }
  } catch (...) {
    (void)cudaSetDevice(prev);
    throw;
  }
  VX_CK(cudaSetDevice(prev));
}

void Engine::Impl::clear_attached_spec_state() noexcept {
  if (auto* p = vx::spec::step_track::state(*this)) {
    p->attached_window_live = false;
    p->attached_window_done = false;
    p->attached_rows.clear();
    p->attached_tree = {};
  }
}

void Engine::stage_run(const WindowIn& w, bool timed) { impl_->stage_run(w, timed); }
void Engine::launch_staged_run() { impl_->launch_staged_run(); }
bool Engine::s1_logits_deferred(int R) const { return impl_->s1_dist_argmax_on(R); }
void Engine::materialize_s1_logits(int R) {
  if (!impl_ || !impl_->tp_dense_active) return;
  int prev = -1;
  const bool restore = (cudaGetDevice(&prev) == cudaSuccess && prev != impl_->cfg.device);
  struct DevGuard {
    int dev;
    bool restore;
    ~DevGuard() {
      if (restore) (void)cudaSetDevice(dev);
    }
  } guard{prev, restore};
  VX_CK(cudaSetDevice(impl_->cfg.device));
  s7track::tp_push_gather_logits(*impl_, impl_->d_hdr, impl_->tp_sync_logits() + 10, R, impl_->logits_local,
                                 impl_->tp_head_off, impl_->head.nrows, impl_->D.vocab,
                                 impl_->last_stage ? impl_->logits : nullptr, 0, impl_->st);
}
void Engine::abort_staged_run() noexcept {
  if (impl_) impl_->abort_staged_run();
}
void Engine::abort_unstaged_window() noexcept {
  if (impl_) impl_->abort_unstaged_window();
}
void Engine::advance_epoch_to(uint32_t target_ep) noexcept {
  if (impl_) impl_->advance_epoch_to(target_ep);
}
void Engine::clear_attached_spec_window() noexcept {
  if (impl_) impl_->clear_attached_spec_state();
}
std::vector<Engine::ReqStateSnap> Engine::snapshot_window_requests(const WindowIn& w) const {
  return impl_ ? impl_->snapshot_window_requests(w) : std::vector<ReqStateSnap>{};
}
void Engine::restore_window_requests(const std::vector<ReqStateSnap>& snaps) noexcept {
  if (impl_) impl_->restore_window_requests(snaps);
}

namespace {

void write_synthetic_qwen4exp_gguf(const std::filesystem::path& path) {
  struct KvRec {
    std::string key;
    uint32_t type = 0;
    uint32_t u32 = 0;
    float f32 = 0.0f;
    std::string str;
    std::vector<int32_t> i32_arr;
  };
  struct TensorSpec {
    std::string name;
    std::vector<uint64_t> shape;
    float fill_val = 0.0f;
    uint64_t offset = 0;
    uint64_t n_elems = 0;
  };

  auto kv_str = [](std::string k, std::string v) {
    KvRec r;
    r.key = std::move(k);
    r.type = 8u;  // STRING
    r.str = std::move(v);
    return r;
  };
  auto kv_u32 = [](std::string k, uint32_t v) {
    KvRec r;
    r.key = std::move(k);
    r.type = 4u;  // U32
    r.u32 = v;
    return r;
  };
  auto kv_f32 = [](std::string k, float v) {
    KvRec r;
    r.key = std::move(k);
    r.type = 6u;  // F32
    r.f32 = v;
    return r;
  };
  auto kv_i32_arr = [](std::string k, std::vector<int32_t> v) {
    KvRec r;
    r.key = std::move(k);
    r.type = 9u;  // ARRAY
    r.i32_arr = std::move(v);
    return r;
  };

  const std::vector<KvRec> kvs = {
      kv_str("general.architecture", "qwen4exp"),
      kv_u32("general.alignment", 32u),
      kv_u32("qwen4exp.block_count", 2u),
      kv_u32("qwen4exp.embedding_length", 64u),
      kv_u32("qwen4exp.context_length", 256u),
      kv_u32("qwen4exp.vocab_size", 64u),
      kv_u32("qwen4exp.attention.head_count", 12u),
      kv_u32("qwen4exp.attention.head_count_kv", 1u),
      kv_u32("qwen4exp.attention.key_length", 256u),
      kv_u32("qwen4exp.attention.value_length", 256u),
      kv_u32("qwen4exp.rope.dimension_count", 64u),
      kv_u32("qwen4exp.expert_count", 512u),
      kv_u32("qwen4exp.expert_used_count", 2u),
      kv_u32("qwen4exp.expert_feed_forward_length", 32u),
      kv_u32("qwen4exp.expert_shared_feed_forward_length", 32u),
      kv_u32("qwen4exp.ssm.conv_kernel", 4u),
      kv_u32("qwen4exp.ssm.state_size", 128u),
      kv_u32("qwen4exp.ssm.group_count", 1u),
      kv_u32("qwen4exp.ssm.time_step_rank", 1u),
      kv_u32("qwen4exp.ssm.inner_size", 128u),
      kv_u32("qwen4exp.full_attention_interval", 2u),
      kv_u32("qwen4exp.hyper_connection.count", 4u),
      kv_u32("qwen4exp.hyper_connection.low_rank", 32u),
      kv_u32("qwen4exp.attention.indexer.head_count", 1u),
      kv_u32("qwen4exp.attention.indexer.key_length", 128u),
      kv_u32("qwen4exp.attention.indexer.top_k", 64u),
      kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f),
      kv_f32("qwen4exp.rope.freq_base", 1e7f),
      kv_i32_arr("qwen4exp.attention.compress_ratios", {0, 4}),
  };

  std::vector<TensorSpec> tensors;
  auto add_t = [&](std::string name, std::initializer_list<uint64_t> dims, float fill_val = 1e-3f) {
    TensorSpec t;
    t.name = std::move(name);
    t.shape.assign(dims.begin(), dims.end());
    t.fill_val = fill_val;
    t.n_elems = 1;
    for (uint64_t d : t.shape) t.n_elems *= d;
    tensors.push_back(std::move(t));
  };

  add_t("token_embd.weight", {64, 64}, 0.02f);
  add_t("per_layer_token_embd.weight", {64, 64}, 0.01f);
  add_t("output_hc_norm.weight", {256}, 1.0f);
  add_t("output_hc_down.weight", {256, 32}, 0.01f);
  add_t("output_hc_up.weight", {32, 256}, 0.01f);
  add_t("output.weight", {64, 64}, 0.02f);

  for (int l = 0; l < 2; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    add_t(p + "hc_attn_norm.weight", {256}, 1.0f);
    add_t(p + "hc_attn_down.weight", {256, 32}, 0.01f);
    add_t(p + "hc_attn_up.weight", {32, 256}, 0.01f);
    add_t(p + "hc_attn_inject.weight", {256, 4}, 0.01f);
    add_t(p + "hc_ffn_norm.weight", {256}, 1.0f);
    add_t(p + "hc_ffn_down.weight", {256, 32}, 0.01f);
    add_t(p + "hc_ffn_up.weight", {32, 256}, 0.01f);
    add_t(p + "hc_ffn_inject.weight", {256, 4}, 0.01f);
    add_t(p + "ffn_gate_inp.weight", {64, 512}, 0.005f);
    add_t(p + "ffn_gate_inp_shexp.weight", {64, 1}, 0.005f);
    add_t(p + "ffn_gate_shexp.weight", {64, 32}, 0.01f);
    add_t(p + "ffn_up_shexp.weight", {64, 32}, 0.01f);
    add_t(p + "ffn_down_shexp.weight", {32, 64}, 0.01f);
    add_t(p + "ffn_gate_exps.weight", {64, 32, 512}, 0.005f);
    add_t(p + "ffn_up_exps.weight", {64, 32, 512}, 0.005f);
    add_t(p + "ffn_down_exps.weight", {32, 64, 512}, 0.005f);
    if (l == 0) {
      add_t(p + "attn_qkv.weight", {64, 384}, 0.01f);
      add_t(p + "attn_gate.weight", {64, 128}, 0.01f);
      add_t(p + "ssm_alpha.weight", {64, 1}, 0.01f);
      add_t(p + "ssm_beta.weight", {64, 1}, 0.01f);
      add_t(p + "ssm_out.weight", {128, 64}, 0.01f);
      add_t(p + "ssm_a", {1}, -1.0f);
      add_t(p + "ssm_dt.bias", {1}, 0.1f);
      add_t(p + "ssm_conv1d.weight", {4, 384}, 0.05f);
      add_t(p + "ssm_norm.weight", {128}, 1.0f);
    } else {
      add_t(p + "attn_q.weight", {64, 6144}, 0.01f);
      add_t(p + "attn_k.weight", {64, 256}, 0.01f);
      add_t(p + "attn_v.weight", {64, 256}, 0.01f);
      add_t(p + "attn_output.weight", {3072, 64}, 0.01f);
      add_t(p + "indexer.q_proj.weight", {64, 128}, 0.01f);
      add_t(p + "indexer.k_proj.weight", {64, 128}, 0.01f);
      add_t(p + "attn_q_norm.weight", {256}, 1.0f);
      add_t(p + "attn_k_norm.weight", {256}, 1.0f);
      add_t(p + "indexer.q_norm.weight", {128}, 1.0f);
      add_t(p + "indexer.k_norm.weight", {128}, 1.0f);
    }
  }

  auto align32 = [](uint64_t x) { return (x + 31ull) & ~31ull; };
  uint64_t data_off = 0;
  for (auto& t : tensors) {
    data_off = align32(data_off);
    t.offset = data_off;
    data_off += t.n_elems * sizeof(float);
  }

  std::vector<uint8_t> hdr;
  hdr.reserve(8192);
  auto put_raw = [&](const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    hdr.insert(hdr.end(), b, b + n);
  };
  auto put_u32 = [&](uint32_t v) { put_raw(&v, sizeof(v)); };
  auto put_i32 = [&](int32_t v) { put_raw(&v, sizeof(v)); };
  auto put_u64 = [&](uint64_t v) { put_raw(&v, sizeof(v)); };
  auto put_f32 = [&](float v) { put_raw(&v, sizeof(v)); };
  auto put_str = [&](const std::string& s) {
    put_u64(static_cast<uint64_t>(s.size()));
    put_raw(s.data(), s.size());
  };

  put_u32(0x46554747u);  // "GGUF"
  put_u32(3u);           // version 3
  put_u64(static_cast<uint64_t>(tensors.size()));
  put_u64(static_cast<uint64_t>(kvs.size()));

  for (const auto& kv : kvs) {
    put_str(kv.key);
    put_u32(kv.type);
    if (kv.type == 8u) {
      put_str(kv.str);
    } else if (kv.type == 4u) {
      put_u32(kv.u32);
    } else if (kv.type == 6u) {
      put_f32(kv.f32);
    } else if (kv.type == 9u) {
      put_u32(5u);  // I32 element type
      put_u64(static_cast<uint64_t>(kv.i32_arr.size()));
      for (int32_t x : kv.i32_arr) put_i32(x);
    }
  }

  for (const auto& t : tensors) {
    put_str(t.name);
    put_u32(static_cast<uint32_t>(t.shape.size()));
    for (uint64_t d : t.shape) put_u64(d);
    put_u32(0u);  // F32
    put_u64(t.offset);
  }

  const uint64_t padded_hdr = align32(static_cast<uint64_t>(hdr.size()));
  hdr.resize(static_cast<size_t>(padded_hdr), 0u);

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) fail("selftest: cannot create synthetic GGUF {}", path.string());
  out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));

  constexpr size_t kChunkFloats = 16384;
  std::vector<float> chunk(kChunkFloats);
  const char zeros[32] = {};
  uint64_t cur_off = 0;
  for (const auto& t : tensors) {
    if (t.offset > cur_off) {
      out.write(zeros, static_cast<std::streamsize>(t.offset - cur_off));
      cur_off = t.offset;
    }
    std::fill(chunk.begin(), chunk.end(), t.fill_val);
    uint64_t rem = t.n_elems;
    while (rem > 0) {
      const size_t n = static_cast<size_t>(std::min<uint64_t>(rem, kChunkFloats));
      out.write(reinterpret_cast<const char*>(chunk.data()), static_cast<std::streamsize>(n * sizeof(float)));
      rem -= n;
    }
    cur_off += t.n_elems * sizeof(float);
  }
  out.flush();
  if (!out) fail("selftest: failed writing synthetic GGUF {}", path.string());
}

}  // namespace

void selftest_engine_repairs(int device) {
  auto check = [](bool cond, const char* msg) {
    if (!cond) fail("selftest_engine_repairs: {}", msg);
  };

  int prev_dev = 0;
  VX_CK(cudaGetDevice(&prev_dev));
  struct RestoreCallerDev {
    int prev;
    ~RestoreCallerDev() { (void)cudaSetDevice(prev); }
  } restore_caller_dev{prev_dev};
  VX_CK(cudaSetDevice(device));

  cudaDeviceProp prop{};
  VX_CK(cudaGetDeviceProperties(&prop, device));

  const std::filesystem::path tmp_gguf =
      std::filesystem::temp_directory_path() /
      std::format("vx_selftest_repairs_{}_{}.gguf", device, platform::now_ns());
  struct TempGgufGuard {
    std::filesystem::path p;
    ~TempGgufGuard() {
      std::error_code ec;
      std::filesystem::remove(p, ec);
    }
  } gguf_guard{tmp_gguf};

  write_synthetic_qwen4exp_gguf(tmp_gguf);

  {
    const gguf::ModelFiles mf = gguf::ModelFiles::open(tmp_gguf);
    check(mf.validate().empty(), "synthetic 2-layer qwen4exp GGUF must pass ModelFiles::validate()");
    const model::ModelBinding mb = model::bind_qwen4exp(mf);
    check(mb.missing.empty() && mb.unknown.empty(), "synthetic qwen4exp ModelBinding must have zero missing/unknown tensors");

    Config base_cfg;
    base_cfg.device = device;
    base_cfg.sel.mode = kern::Mode::Reproducible;
    base_cfg.max_context = 256;
    base_cfg.max_requests = 1;
    base_cfg.max_rows = 2;
    base_cfg.prefill_allowed = false;
    base_cfg.ple_direct = false;
    base_cfg.tracks_off = {"s3", "s4", "s5"};
    base_cfg.card.name = prop.name;
    base_cfg.card.vram = prop.totalGlobalMem;
    base_cfg.card.cc_major = prop.major;
    base_cfg.card.cc_minor = prop.minor;
    base_cfg.card.set_pcie_link(3, 16, 3, 16, true);
    base_cfg.cached_h2d_gbs = 12.0;
    base_cfg.cached_d2h_gbs = 12.0;
    base_cfg.cached_hbm_gbs = 800.0;

    // 1. Real Engine::open_request() rollback with kv_pool_pages = 1.
    {
      Config c1 = base_cfg;
      c1.max_requests = 1;
      c1.max_rows = 1;
      c1.kv_pool_pages = 1;
      Engine eng(mf, mb, c1);
      check(eng.paged_kv_enabled() && eng.kv_total_pages() == 1 && eng.kv_free_pages() == 1,
            "open_request rollback setup must initialize 1 usable KV page");

      const int r0 = eng.open_request();
      check(r0 == 0 && eng.kv_free_pages() == 0, "initial open_request must allocate the sole KV page");
      const auto retained = eng.get_request_kv_pages(r0, 1);
      check(retained.size() == 1 && retained[0] == 0, "get_request_kv_pages must return page 0");
      eng.retain_kv_pages(retained);
      eng.close_request(r0);
      check(!eng.impl().reqs[0].used && eng.kv_free_pages() == 0,
            "closing slot 0 with external prefix retention must leave 0 free pages");

      bool threw_exhausted = false;
      try {
        (void)eng.open_request();
      } catch (const ResourceExhaustedError& e) {
        threw_exhausted = (e.slot == 0);
      }
      check(threw_exhausted, "open_request with 0 free KV pages must throw ResourceExhaustedError");
      check(!eng.impl().reqs[0].used, "open_request failure must roll back reqs[0].used to false");

      eng.release_kv_pages(retained);
      check(eng.kv_free_pages() == 1, "releasing retained KV page must restore free page count to 1");
      const int r1 = eng.open_request();
      check(r1 == 0, "open_request must succeed on slot 0 after rollback and page release");
      std::vector<int32_t> next;
      eng.step({{r1, 1, false}}, next, nullptr, false);
      check(next.size() == 1 && next[0] >= 0 && next[0] < 64 && eng.position(r1) == 1,
            "reopened slot 0 must execute a real GPU decode step cleanly");
      eng.close();
    }

    // 2. Real Engine::ensure_kv_pages() 2-phase CoW rollback + evict_cb + D2H P.block_table check
    //    (with kv_pool_pages = 2 and direct Phase 2 upload failure rollback verification).
    {
      Config c2 = base_cfg;
      c2.max_requests = 2;
      c2.max_rows = 2;
      c2.kv_pool_pages = 2;
      Engine eng(mf, mb, c2);
      check(eng.paged_kv_enabled() && eng.kv_total_pages() == 2 && eng.kv_free_pages() == 2,
            "CoW rollback setup must initialize 2 usable KV pages");

      const int r0 = eng.open_request();
      check(r0 == 0 && eng.kv_free_pages() == 1, "r0 must take physical page 0");
      eng.ensure_kv_pages(r0, 128, 0);
      check(eng.kv_free_pages() == 0, "r0 spanning 2 pages must consume both physical pages");
      const auto orig_pages = eng.get_request_kv_pages(r0, 2);
      check(orig_pages.size() == 2 && orig_pages[0] == 0 && orig_pages[1] == 1,
            "r0 must own physical pages {0, 1}");

      eng.retain_kv_pages(orig_pages);

      int evict_calls = 0;
      eng.set_kv_evict_callback([&](int) -> int {
        ++evict_calls;
        if (evict_calls == 1) {
          eng.release_kv_pages({orig_pages[0]});
          return 1;
        }
        return 0;
      });

      bool cow_threw = false;
      try {
        eng.ensure_kv_pages(r0, 128, 0);
      } catch (const ResourceExhaustedError& e) {
        cow_threw = (e.slot == r0);
      }
      check(cow_threw && evict_calls >= 1,
            "CoW ensure_kv_pages must throw ResourceExhaustedError when page 1 cannot split");
      check(eng.get_request_kv_pages(r0, 2) == orig_pages && eng.kv_free_pages() == 0,
            "failed CoW ensure_kv_pages must keep slot_pages[r0] == {0, 1} and leak zero pages");

      eng.set_kv_evict_callback(nullptr);
      eng.release_kv_pages({orig_pages[1]});
      eng.set_position(r0, 1, -1, {1});
      check(eng.kv_free_pages() == 1, "releasing logical page 1 must return physical page 1 to free_pages");
      eng.retain_kv_pages({orig_pages[0]});

      int evict_calls_2 = 0;
      eng.set_kv_evict_callback([&](int) -> int {
        ++evict_calls_2;
        return 0;
      });
      bool cow_d2d_threw = false;
      try {
        eng.ensure_kv_pages(r0, 128, 0);
      } catch (const ResourceExhaustedError&) {
        cow_d2d_threw = true;
      }
      check(cow_d2d_threw && evict_calls_2 >= 1,
            "2-page CoW with 1 free page must throw after Phase 1 D2D copy on page 0");
      check(eng.kv_free_pages() == 1 && eng.impl().kv_pool.ref_count[0] == 2 && eng.impl().kv_pool.ref_count[1] == 0,
            "Phase 1 unwind must return fresh physical page 1 to free_pages and preserve ref_count[0] == 2");

      VX_CK(cudaStreamSynchronize(eng.impl().st));
      const int max_pg = eng.impl().D.max_pages;
      std::vector<int32_t> dev_bt(static_cast<size_t>(max_pg), -1);
      VX_CK(cudaMemcpy(dev_bt.data(), eng.impl().P.block_table, dev_bt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
      const int32_t exp_p0 = static_cast<int32_t>(exec::kv_entry(exec::KvTier::Vram, 0u));
      const int32_t exp_sink =
          static_cast<int32_t>(exec::kv_entry(exec::KvTier::Vram, static_cast<uint32_t>(eng.impl().kv_pool.sink_page)));
      check(dev_bt[0] == exp_p0 && dev_bt[1] == exp_sink,
            "device P.block_table must remain unchanged at {phys 0, sink} after Phase 1 CoW rollback");

      {
        KvPagePool pool;
        std::vector<int32_t> host_bt(4, 0);
        pool.init(1, 1, 4, 64, 2, 3, 2, false, host_bt.data());
        pool.ensure_pages(0, 64, 0, [](int32_t, int32_t) {}, [](int) {});
        pool.retain_pages({0});
        bool upload_threw = false;
        try {
          pool.ensure_pages(
              0, 64, 0,
              [](int32_t, int32_t) {},
              [](int) { fail_device(0, "simulated block-table upload fault"); });
        } catch (const DeviceFaultError&) {
          upload_threw = true;
        }
        const int32_t ent0 = static_cast<int32_t>(exec::kv_entry(exec::KvTier::Vram, 0u));
        const int32_t ent_sink = static_cast<int32_t>(exec::kv_entry(exec::KvTier::Vram, 2u));
        check(upload_threw && pool.free_page_count() == 1 && pool.ref_count[0] == 2 && pool.ref_count[1] == 0,
              "Phase 2 upload throw must release new_phys back to free_pages and keep prev_phys ref_count");
        check(host_bt[0] == ent0 && host_bt[1] == ent_sink,
              "Phase 2 upload throw must rebuild h_bt so freed new_phys IDs never remain in host_bt");
      }

      eng.release_kv_pages({orig_pages[0]});
      eng.close();
    }

    // 3. 2-stage MultiEngine pre-launch and mid-window RequestError recovery.
    {
      multi::PipelineConfig pc;
      pc.base = base_cfg;
      pc.base.max_requests = 2;
      pc.base.max_rows = 2;
      pc.link = "auto";
      multi::StageSpec s0, s1;
      s0.device = device;
      s0.layer_begin = 0;
      s0.layer_end = 1;
      s1.device = device;
      s1.layer_begin = 1;
      s1.layer_end = 2;
      pc.stages = {s0, s1};

      multi::MultiEngine pipe(mf, mb, pc);
      const int req = pipe.open_request();
      check(req == 0, "2-stage MultiEngine open_request must return slot 0");

      auto make_win = [&](int r_id, int pos, int32_t tok) {
        WindowIn w;
        w.kind = WindowKind::Decode;
        w.rows.push_back({r_id, pos, 0, -1, tok, exec::kRowCommit});
        return w;
      };

      StepOut out;
      pipe.run_window(make_win(req, 0, 1), out, false);
      check(out.next.size() == 1 && pipe.position(req) == 1 &&
                multi::stage_epoch(pipe.stage(0)) == 1u &&
                multi::stage_epoch(pipe.stage(0)) == multi::stage_epoch(pipe.stage(1)),
            "baseline 2-stage window must advance both stages to epoch 1 and position 1");

      bool pre1_threw = false;
      try {
        pipe.run_window(make_win(req, 1, 999999), out, false);
      } catch (const RequestError&) {
        pre1_threw = true;
      }
      check(pre1_threw && multi::stage_epoch(pipe.stage(0)) == multi::stage_epoch(pipe.stage(1)) &&
                pipe.position(req) == 1,
            "Phase 1 pre-launch RequestError must preserve stage_epoch equality and request position");

      pipe.stage(1).impl().before_stage = [](Engine::Impl& e) {
        e.before_stage = nullptr;
        fail_request(0, "selftest injected stage 1 stage_run RequestError");
      };
      bool pre2_threw = false;
      try {
        pipe.run_window(make_win(req, 1, 2), out, false);
      } catch (const RequestError&) {
        pre2_threw = true;
      }
      const uint32_t ep_after_pre2 = multi::stage_epoch(pipe.stage(0));
      check(pre2_threw && ep_after_pre2 == 2u && ep_after_pre2 == multi::stage_epoch(pipe.stage(1)) &&
                pipe.position(req) == 1,
            "Phase 2 stage_run RequestError on stage 1 must abort stage 0 and align both stages to epoch 2");

      pipe.run_window(make_win(req, 1, 2), out, false);
      check(out.next.size() == 1 && pipe.position(req) == 2 &&
                multi::stage_epoch(pipe.stage(0)) == 3u &&
                multi::stage_epoch(pipe.stage(0)) == multi::stage_epoch(pipe.stage(1)),
            "window following Phase 2 recovery must succeed at epoch 3");

      pipe.stage(0).impl().before_sync = [](Engine::Impl& e) {
        e.before_sync = nullptr;
        fail_request(0, "selftest injected stage 0 mid-window RequestError");
      };
      bool mid0_threw = false;
      try {
        pipe.run_window(make_win(req, 2, 3), out, false);
      } catch (const RequestError&) {
        mid0_threw = true;
      }
      check(mid0_threw && multi::stage_epoch(pipe.stage(0)) == 4u &&
                multi::stage_epoch(pipe.stage(0)) == multi::stage_epoch(pipe.stage(1)) &&
                pipe.stage(0).position(req) == 2 && pipe.stage(1).position(req) == 2,
            "Phase 4 mid-window RequestError on stage 0 must drain all stages, keep epochs equal, and roll back position");

      pipe.stage(1).impl().before_sync = [](Engine::Impl& e) {
        e.before_sync = nullptr;
        fail_request(0, "selftest injected stage 1 mid-window RequestError");
      };
      bool mid1_threw = false;
      try {
        pipe.run_window(make_win(req, 2, 3), out, false);
      } catch (const RequestError&) {
        mid1_threw = true;
      }
      check(mid1_threw && multi::stage_epoch(pipe.stage(0)) == 5u &&
                multi::stage_epoch(pipe.stage(0)) == multi::stage_epoch(pipe.stage(1)) &&
                pipe.stage(0).position(req) == 2 && pipe.stage(1).position(req) == 2,
            "Phase 4 mid-window RequestError on stage 1 must roll back stage 0 position and keep epochs equal");

      const int req_clean = pipe.open_request();
      check(req_clean == 1, "pipeline must remain unsealed and admit a new request after mid-window RequestError");
      pipe.run_window(make_win(req_clean, 0, 4), out, false);
      check(out.next.size() == 1 && pipe.position(req_clean) == 1 &&
                multi::stage_epoch(pipe.stage(0)) == 6u &&
                multi::stage_epoch(pipe.stage(0)) == multi::stage_epoch(pipe.stage(1)),
            "next run_window after mid-window RequestError recovery must succeed at epoch 6");

      pipe.close();
    }
  }
}

bool engine_try_launch_router_bf16_tc(int type, const kern::GemvArgs& a, int rc, cudaStream_t st) {
  return kern::dense::hc_tc::try_launch_router_bf16_tc(type, a, rc, st);
}

int engine_kcheck_q8s_up_row_bytes(int K) {
  return kern::dense::p15::q8s_up_row_bytes(K);
}

void engine_kcheck_pack_hc_q8s(const uint8_t* dn_q8, uint8_t* dn_q8s, const uint8_t* up_q8, uint8_t* up_q8s, int H) {
  const int K = 4 * H;
  const int M = H / 8;
  kern::dense::p15::pack_q8_to_q8s_down(dn_q8, dn_q8s, M, K);
  kern::dense::p15::pack_q8_to_q8s_up(up_q8, up_q8s, K, M);
}

bool engine_kcheck_launch_hc_q8s(
    const exec::WindowHeader* hdr, int R, int H,
    const uint8_t* wdn_q8s, const uint8_t* wup_q8s,
    const uint8_t* winj, int inj_type, int64_t inj_rb, bool has_inject,
    const float* norm, float eps, const float* hyper,
    float* hyp4s, float* t320, float* inj, float* mixed, cudaStream_t st) {
  const int K = 4 * H;
  const int M = H / 8;
  if (!kern::dense::p15::hc_q8s_supported(K, M, M, K, H, 4, has_inject, inj_type, K, 4)) return false;
  kern::dense::p15::launch_hc_q8s(hdr, R, wdn_q8s, wup_q8s, winj, inj_type, inj_rb, has_inject,
                                  norm, eps, hyper, K, hyp4s, t320, M, inj, mixed, false, st, H);
  return true;
}

bool engine_kcheck_r5_hc_mega(
    const exec::WindowHeader* hdr, int H,
    const uint8_t* wdn_q8s, const uint8_t* wup_q8s,
    const uint8_t* winj, int inj_type, int64_t inj_rb, bool has_inject,
    const float* norm, float eps, const float* hyper,
    float* hyp4s, float* t320, float* inj, float* mixed, cudaStream_t st) {
#if defined(CX_ARCH_PACK_AMPERE)
  vx::arch::ampere::r5::R5HcDesc hc{};
  hc.wdn_q8s = wdn_q8s;
  hc.wup_q8s = wup_q8s;
  hc.winj = winj;
  hc.norm = norm;
  hc.inj_rb = inj_rb;
  hc.inj_type = inj_type;
  hc.has_inject = has_inject ? 1 : 0;
  return vx::arch::ampere::r5::try_launch_hc_q8s_r1_mega(
      hdr, H, 0, eps, false, nullptr, hc, hyper, hyp4s, t320, inj, mixed, st);
#else
  (void)hdr; (void)H; (void)wdn_q8s; (void)wup_q8s; (void)winj; (void)inj_type; (void)inj_rb;
  (void)has_inject; (void)norm; (void)eps; (void)hyper; (void)hyp4s; (void)t320; (void)inj; (void)mixed; (void)st;
  return false;
#endif
}

bool engine_kcheck_r5_gdn_mega(
    const exec::WindowHeader* hdr, const exec::Row* rows, const exec::RequestSlot* slots,
    kern::Pools P, kern::Dims D, int ab_type,
    const float* mixed,
    const uint8_t* w_qkv, int64_t rb_qkv, const uint8_t* w_z, int64_t rb_z,
    const uint8_t* w_alpha, int64_t rb_alpha, const uint8_t* w_beta, int64_t rb_beta,
    const float* conv_w, const float* A, const float* dt_bias, const float* ssm_norm,
    const uint8_t* w_out, int64_t rb_out,
    float* qkvb, float* zb, float* ab_a, float* ab_b, float* conv_out, float* ob, float* ob2,
    const float* inj, float* hyper, const float* ffn_nw, float* hyp4s, cudaStream_t st) {
#if defined(CX_ARCH_PACK_AMPERE)
  vx::arch::ampere::r5::R5GdnParams gp{};
  gp.hdr = hdr; gp.rows = rows; gp.slots = slots; gp.P = P; gp.D = D; gp.gl = 0; gp.slot = 0;
  gp.mixed = mixed;
  gp.w_qkv = w_qkv; gp.rb_qkv = rb_qkv; gp.w_z = w_z; gp.rb_z = rb_z;
  gp.w_alpha = w_alpha; gp.rb_alpha = rb_alpha; gp.w_beta = w_beta; gp.rb_beta = rb_beta;
  gp.conv_w = conv_w; gp.A = A; gp.dt_bias = dt_bias; gp.ssm_norm = ssm_norm;
  gp.w_out = w_out; gp.rb_out = rb_out;
  gp.qkvb = qkvb; gp.zb = zb; gp.ab_a = ab_a; gp.ab_b = ab_b;
  gp.conv_out = conv_out; gp.ob = ob; gp.ob2 = ob2;
  gp.inj = inj; gp.hyper = hyper; gp.ffn_nw = ffn_nw; gp.hyp4s = hyp4s;
  return vx::arch::ampere::r5::try_launch_gdn_r1_mega(ab_type, gp, st);
#else
  (void)hdr; (void)rows; (void)slots; (void)P; (void)D; (void)ab_type; (void)mixed;
  (void)w_qkv; (void)rb_qkv; (void)w_z; (void)rb_z; (void)w_alpha; (void)rb_alpha; (void)w_beta; (void)rb_beta;
  (void)conv_w; (void)A; (void)dt_bias; (void)ssm_norm; (void)w_out; (void)rb_out;
  (void)qkvb; (void)zb; (void)ab_a; (void)ab_b; (void)conv_out; (void)ob; (void)ob2;
  (void)inj; (void)hyper; (void)ffn_nw; (void)hyp4s; (void)st;
  return false;
#endif
}

bool engine_kcheck_r5_qsa_mega(
    const exec::WindowHeader* hdr, const exec::Row* rows, const exec::RequestSlot* slots,
    kern::Pools P, kern::Dims D, int sel_stride, int max_chunks, int iq_type, int ik_type,
    const float* mixed,
    const uint8_t* w_q, int64_t rb_q, const uint8_t* w_k, int64_t rb_k, const uint8_t* w_v, int64_t rb_v,
    const uint8_t* w_iq, int64_t rb_iq, const uint8_t* w_ik, int64_t rb_ik,
    const float* q_norm, const float* k_norm, const float* iq_norm, const float* ik_norm,
    const float* inv_freq, const uint8_t* w_o, int64_t rb_o,
    float* qg, float* kb, float* vb, float* iqb, float* rkb, float* q_out, float* iq_out,
    float* scores, int32_t* sel, int32_t* n_sel, float* part_o, float* part_ml, float* att,
    const float* inj, float* hyper, const float* ffn_nw, float* hyp4s, cudaStream_t st) {
#if defined(CX_ARCH_PACK_AMPERE)
  vx::arch::ampere::r5::R5QsaParams qp{};
  qp.hdr = hdr; qp.rows = rows; qp.slots = slots; qp.P = P; qp.D = D; qp.ql = 0; qp.slot = 0;
  qp.fast_fp32 = 0; qp.sel_stride = sel_stride; qp.max_chunks = max_chunks;
  qp.iq_type = iq_type; qp.ik_type = ik_type;
  qp.mixed = mixed;
  qp.w_q = w_q; qp.rb_q = rb_q; qp.w_k = w_k; qp.rb_k = rb_k; qp.w_v = w_v; qp.rb_v = rb_v;
  qp.w_iq = w_iq; qp.rb_iq = rb_iq; qp.w_ik = w_ik; qp.rb_ik = rb_ik;
  qp.q_norm = q_norm; qp.k_norm = k_norm; qp.iq_norm = iq_norm; qp.ik_norm = ik_norm;
  qp.inv_freq = inv_freq; qp.w_o = w_o; qp.rb_o = rb_o;
  qp.qg = qg; qp.kb = kb; qp.vb = vb; qp.iqb = iqb; qp.rkb = rkb;
  qp.q_out = q_out; qp.iq_out = iq_out; qp.scores = scores; qp.sel = sel; qp.n_sel = n_sel;
  qp.part_o = part_o; qp.part_ml = part_ml; qp.att = att;
  qp.inj = inj; qp.hyper = hyper; qp.ffn_nw = ffn_nw; qp.hyp4s = hyp4s;
  return vx::arch::ampere::r5::try_launch_qsa_r1_mega(qp, st);
#else
  (void)hdr; (void)rows; (void)slots; (void)P; (void)D; (void)sel_stride; (void)max_chunks;
  (void)iq_type; (void)ik_type; (void)mixed; (void)w_q; (void)rb_q; (void)w_k; (void)rb_k;
  (void)w_v; (void)rb_v; (void)w_iq; (void)rb_iq; (void)w_ik; (void)rb_ik; (void)q_norm; (void)k_norm;
  (void)iq_norm; (void)ik_norm; (void)inv_freq; (void)w_o; (void)rb_o; (void)qg; (void)kb; (void)vb;
  (void)iqb; (void)rkb; (void)q_out; (void)iq_out; (void)scores; (void)sel; (void)n_sel;
  (void)part_o; (void)part_ml; (void)att; (void)inj; (void)hyper; (void)ffn_nw; (void)hyp4s; (void)st;
  return false;
#endif
}

bool engine_kcheck_r5_moe_mega(
    const exec::WindowHeader* hdr, kern::Dims D, int gu_type, int dn_type, int fs,
    const uint8_t* ffn_dn, const uint8_t* ffn_up, const uint8_t* ffn_inj, int inj_type, int64_t inj_rb, const float* ffn_norm,
    const uint8_t* nxt_dn, const uint8_t* nxt_up, const uint8_t* nxt_inj, const float* nxt_norm,
    const uint8_t* w_router, int64_t rb_router, const float* w_shg,
    const uint8_t* w_gsh, const uint8_t* w_ush, int64_t rb_sh_gu,
    const uint8_t* w_dsh, int64_t rb_sh_dn,
    const uint64_t* d_vram_ptr, int64_t up_off, int64_t down_off, int64_t gu_row, int64_t down_row,
    float* hyper, float* hyp4s, float* t320, float* inj, float* mixed,
    float* rlog, float* shl, int32_t* chosen, float* wts, float* sg, uint64_t* cell_ptr,
    void* xq, float* hbuf_entries, void* hq, float* dbuf, float* hs, float* ds, cudaStream_t st) {
#if defined(CX_ARCH_PACK_AMPERE)
  vx::arch::ampere::r5::R5MoeMegaParams mp{};
  mp.hdr = hdr; mp.D = D; mp.layer = 0; mp.slot = 0;
  mp.pre_ss = 0; mp.run_next_hc = 1; mp.has_next_nw = 1; mp.bump_windows = 0;
  mp.hc_ffn = {ffn_dn, ffn_up, ffn_inj, ffn_norm, inj_rb, inj_type, 1};
  mp.hc_next = {nxt_dn, nxt_up, nxt_inj, nxt_norm, inj_rb, inj_type, 1};
  mp.w_router = w_router; mp.rb_router = rb_router; mp.w_shg = w_shg;
  mp.w_gate_sh = w_gsh; mp.w_up_sh = w_ush; mp.rb_sh_gu = rb_sh_gu;
  mp.w_down_sh = w_dsh; mp.rb_sh_dn = rb_sh_dn; mp.fs = fs;
  mp.d_vram_ptr = d_vram_ptr; mp.up_off = up_off; mp.down_off = down_off; mp.gu_row = gu_row; mp.down_row = down_row;
  mp.hyper = hyper; mp.hyp4s = hyp4s; mp.t320 = t320; mp.inj = inj; mp.mixed = mixed;
  mp.rlog = rlog; mp.shl = shl; mp.chosen = chosen; mp.wts = wts; mp.sg = sg; mp.cell_ptr = cell_ptr;
  mp.xq = reinterpret_cast<kern::fitq_k::FitqAct128*>(xq);
  mp.hbuf_entries = hbuf_entries;
  mp.hq = reinterpret_cast<kern::fitq_k::FitqAct128*>(hq);
  mp.dbuf = dbuf; mp.hs = hs; mp.ds = ds;
  return vx::arch::ampere::r5::try_launch_moe_nexthc_r1_mega(gu_type, dn_type, mp, st);
#else
  (void)hdr; (void)D; (void)gu_type; (void)dn_type; (void)fs;
  (void)ffn_dn; (void)ffn_up; (void)ffn_inj; (void)inj_type; (void)inj_rb; (void)ffn_norm;
  (void)nxt_dn; (void)nxt_up; (void)nxt_inj; (void)nxt_norm;
  (void)w_router; (void)rb_router; (void)w_shg; (void)w_gsh; (void)w_ush; (void)rb_sh_gu;
  (void)w_dsh; (void)rb_sh_dn; (void)d_vram_ptr; (void)up_off; (void)down_off; (void)gu_row; (void)down_row;
  (void)hyper; (void)hyp4s; (void)t320; (void)inj; (void)mixed; (void)rlog; (void)shl;
  (void)chosen; (void)wts; (void)sg; (void)cell_ptr; (void)xq; (void)hbuf_entries; (void)hq;
  (void)dbuf; (void)hs; (void)ds; (void)st;
  return false;
#endif
}

}  // namespace vx::gpu
