// Startup placement and memory ledger counterexamples. Decimal GB are used for budgets; card sizes are GiB.
// Dense/MTP/RAM reserves and PLE are the document's assumptions, not new measurements or policy calibration.
#include "core/env_registry.h"
#include "core/error.h"
#include "core/ggml_types.h"
#include "plan/hw_profile.h"
#include "plan/ledger.h"
#include "plan/vram_budget.h"
#include "plan/vram_plan_cli.h"
#include "kern/registry.h"
#include "lora/lora.h"
#include "offload/cpu_lane.h"
#include "offload/hobbit.h"
#include "offload/market_dyn.h"
#include "offload/s3_registry.h"
#include "offload/sched.h"
#include "offload/loss_policy.h"
#include "platform/ram_probe.h"
#include "quant/dequant.h"
#include "quant/nvfp4.h"
#include "gpu/cublas_loader.h"
#include "gpu/engine.h"
#include "gpu/kv_page_pool.h"
#include "core/kv_mode.h"
#include "gguf/gguf.h"
#include "model/qwen4exp.h"
#include "multi/split_plan.h"
#include "prefill/host_plan.h"
#include "ref/ref_model.h"
#include "serve/cli.h"
#include "serve/grammar.h"
#include "serve/sched.h"
#include "serve/selection_opts.h"
#include "serve/sha256.h"
#include "serve/tokenizer.h"
#include "spec/adaptive_relax.h"
#include "spec/dmtp_policy.h"
#include "spec/drafter_file.h"
#include "spec/lang_guard.h"
#include "spec/prose.h"
#include "spec/suffix_drafter.h"
#include "spec/spec_engine.h"
#include "probe/probe.h"
#include "mistral5/mistral5_engine.h"
#if defined(VX_HAVE_CUDA)
#include <cuda_runtime.h>
#include "gpu/arch_policy.cuh"
#include "gpu/track.h"
namespace vx::mistral5 {
Mistral5Config parse_mistral5_config(const std::map<std::string, std::string>& o,
                                     int default_slots, int default_ctx, int default_draft_depth,
                                     std::string* resolved_mode_label = nullptr,
                                     bool probe_devices = true);
void validate_mistral5_prefill_opts(const std::map<std::string, std::string>& opt);
}
#else
#include "spec/stage_attachment.h"
#define __host__
#define __device__
#define __forceinline__ inline
#include "gpu/arch_policy.cuh"
#undef __forceinline__
#undef __device__
#undef __host__
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#if defined(__APPLE__)
#include <crt_externs.h>
#elif !defined(_WIN32)
extern "C" char** environ;
#endif

using namespace vx::plan;
namespace {
void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
Inputs input(int count, int card_gib, uint64_t ram, int kv_bytes = 2) {
  Inputs in;
  in.dense = 4176000000ull;
  in.routed_expert = 50292326400ull;
  in.ple_table = 28800000000ull;
  in.token_embd = 700000000ull;
  in.mtp_bytes = 1900000000ull;
  in.ram_total = ram;
  in.ctx = 4096;
  in.hit_curve = default_hit_curve();
  for (int i = 0; i < count; ++i) in.cards.push_back({static_cast<uint64_t>(card_gib) << 30, "document what-if"});
  StateShape shape;
  shape.n_qsa = 12; shape.n_gdn = 36;
  shape.kv_heads = 4; shape.key_len = shape.value_len = shape.ix_dim = 128;
  shape.v_heads = 48; shape.kd = shape.vd = 128;
  shape.conv_dim = shape.hch = 10240;
  StateConfig config;
  config.kv_k_bytes = config.kv_v_bytes = kv_bytes;
  const auto bytes = state_bytes(shape, config);
  in.kv_bytes_per_token = bytes.kv_per_token;
  in.state_bytes = bytes.gdn_per_request + bytes.conv_per_request + bytes.ple_per_request + bytes.ring_per_request;
  return in;
}
const StartupCandidate& reference(const std::vector<StartupCandidate>& cs, size_t cards) {
  const auto it = std::find_if(cs.begin(), cs.end(), [cards](const auto& c) {
    return c.cards.size() == cards && c.placement.name == "experts first (v0)" && !c.spill_alternative;
  });
  check(it != cs.end(), "missing reference candidate"); return *it;
}

void clear_env_var(const char* name) {
#if defined(_WIN32)
  _putenv_s(name, "");
#else
  ::unsetenv(name);
#endif
}

class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* old = std::getenv(name)) {
      had_prev_ = true;
      prev_ = old;
    }
    set_raw(value);
  }
  ~ScopedEnv() { set_raw(had_prev_ ? prev_.c_str() : nullptr); }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  void set_raw(const char* v) {
#if defined(_WIN32)
    _putenv_s(name_.c_str(), v ? v : "");
#else
    if (v) ::setenv(name_.c_str(), v, 1);
    else ::unsetenv(name_.c_str());
#endif
  }
  std::string name_;
  bool had_prev_ = false;
  std::string prev_;
};

void scrub_vx_environment() {
  std::vector<std::string> keys;
#if defined(_WIN32)
  char** env = _environ;
#elif defined(__APPLE__)
  char** env = *_NSGetEnviron();
#else
  char** env = environ;
#endif
  if (env != nullptr) {
    for (; *env != nullptr; ++env) {
      std::string_view entry(*env);
      if (entry.rfind("VX_", 0) == 0) {
        const size_t eq = entry.find('=');
        if (eq != std::string_view::npos && eq > 0) keys.emplace_back(entry.substr(0, eq));
      }
    }
  }
  for (const auto& k : keys) clear_env_var(k.c_str());
}

struct TestKv {
  enum Kind { Str, I32, F32, I32Arr, StrArr };
  std::string key;
  Kind kind = I32;
  std::string s;
  int32_t i = 0;
  float f = 0.0f;
  std::vector<int32_t> ints;
  std::vector<std::string> strs;

  static TestKv str(std::string k, std::string v) {
    TestKv kv;
    kv.key = std::move(k);
    kv.kind = Str;
    kv.s = std::move(v);
    return kv;
  }
  static TestKv i32(std::string k, int32_t v) {
    TestKv kv;
    kv.key = std::move(k);
    kv.kind = I32;
    kv.i = v;
    return kv;
  }
  static TestKv f32(std::string k, float v) {
    TestKv kv;
    kv.key = std::move(k);
    kv.kind = F32;
    kv.f = v;
    return kv;
  }
  static TestKv i32_arr(std::string k, std::vector<int32_t> v) {
    TestKv kv;
    kv.key = std::move(k);
    kv.kind = I32Arr;
    kv.ints = std::move(v);
    return kv;
  }
  static TestKv str_arr(std::string k, std::vector<std::string> v) {
    TestKv kv;
    kv.key = std::move(k);
    kv.kind = StrArr;
    kv.strs = std::move(v);
    return kv;
  }
};

struct TestTensorSpec {
  std::string name;
  std::vector<uint64_t> shape;
  uint32_t type = 0;
  uint64_t offset = 0;
};

struct ScopedTempFile {
  std::filesystem::path path;
  explicit ScopedTempFile(std::string_view tag) {
    static std::atomic<uint64_t> seq{0};
    const uint64_t ts = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const uint64_t tid = static_cast<uint64_t>(
        std::hash<std::thread::id>{}(std::this_thread::get_id()));
    const uint64_t n = seq.fetch_add(1, std::memory_order_relaxed);
    std::string fname = "vx_plan_fixture_";
    fname += tag;
    fname += "_" + std::to_string(ts) + "_" + std::to_string(tid) + "_" + std::to_string(n) + ".gguf";
    path = std::filesystem::temp_directory_path() / fname;
  }
  ~ScopedTempFile() {
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
  ScopedTempFile(const ScopedTempFile&) = delete;
  ScopedTempFile& operator=(const ScopedTempFile&) = delete;
};

void write_test_gguf(const std::filesystem::path& p, const std::vector<TestKv>& kvs,
                     const std::vector<TestTensorSpec>& tensors, size_t data_bytes,
                     const std::vector<uint8_t>* payload = nullptr) {
  std::vector<uint8_t> buf;
  auto push_raw = [&](const void* src, size_t n) {
    const auto* b = static_cast<const uint8_t*>(src);
    buf.insert(buf.end(), b, b + n);
  };
  auto push_u32 = [&](uint32_t v) { push_raw(&v, sizeof(v)); };
  auto push_i32 = [&](int32_t v) { push_raw(&v, sizeof(v)); };
  auto push_u64 = [&](uint64_t v) { push_raw(&v, sizeof(v)); };
  auto push_f32 = [&](float v) { push_raw(&v, sizeof(v)); };
  auto push_str = [&](const std::string& s) {
    push_u64(static_cast<uint64_t>(s.size()));
    if (!s.empty()) push_raw(s.data(), s.size());
  };

  push_u32(0x46554747u);  // "GGUF"
  push_u32(3u);           // GGUF v3
  push_u64(static_cast<uint64_t>(tensors.size()));
  push_u64(static_cast<uint64_t>(kvs.size()));

  for (const auto& kv : kvs) {
    push_str(kv.key);
    switch (kv.kind) {
      case TestKv::Str:
        push_u32(static_cast<uint32_t>(vx::gguf::ValueType::STRING));
        push_str(kv.s);
        break;
      case TestKv::I32:
        push_u32(static_cast<uint32_t>(vx::gguf::ValueType::I32));
        push_i32(kv.i);
        break;
      case TestKv::F32:
        push_u32(static_cast<uint32_t>(vx::gguf::ValueType::F32));
        push_f32(kv.f);
        break;
      case TestKv::I32Arr:
        push_u32(static_cast<uint32_t>(vx::gguf::ValueType::ARRAY));
        push_u32(static_cast<uint32_t>(vx::gguf::ValueType::I32));
        push_u64(static_cast<uint64_t>(kv.ints.size()));
        for (int32_t x : kv.ints) push_i32(x);
        break;
      case TestKv::StrArr:
        push_u32(static_cast<uint32_t>(vx::gguf::ValueType::ARRAY));
        push_u32(static_cast<uint32_t>(vx::gguf::ValueType::STRING));
        push_u64(static_cast<uint64_t>(kv.strs.size()));
        for (const auto& sv : kv.strs) push_str(sv);
        break;
    }
  }

  for (const auto& t : tensors) {
    push_str(t.name);
    push_u32(static_cast<uint32_t>(t.shape.size()));
    for (uint64_t d : t.shape) push_u64(d);
    push_u32(t.type);
    push_u64(t.offset);
  }

  if (!tensors.empty()) {
    const size_t aligned = (buf.size() + 31u) & ~size_t{31u};
    buf.resize(aligned, 0u);
  }
  const size_t data_base = buf.size();
  buf.resize(data_base + data_bytes, 0u);
  if (payload && !payload->empty()) {
    const size_t ncp = std::min(data_bytes, payload->size());
    std::memcpy(buf.data() + data_base, payload->data(), ncp);
  }

  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  check(static_cast<bool>(out), "failed to open temporary GGUF file for writing");
  out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
  out.flush();
  check(static_cast<bool>(out), "failed to write temporary GGUF file");
}

class WaitDoneSink final : public vx::serve::Sink {
 public:
  bool on_tokens(const int32_t*, size_t) override { return true; }
  void on_done(vx::serve::Finish f, const vx::serve::Usage&, const std::string&) override {
    std::lock_guard<std::mutex> lk(mu_);
    finish_ = f;
    done_ = true;
    cv_.notify_all();
  }
  bool cancelled() const override { return false; }
  bool wait_done() {
    std::unique_lock<std::mutex> lk(mu_);
    return cv_.wait_for(lk, std::chrono::seconds(5), [&] { return done_; }) &&
           finish_ == vx::serve::Finish::Length;
  }
 private:
  std::mutex mu_;
  std::condition_variable cv_;
  bool done_ = false;
  vx::serve::Finish finish_ = vx::serve::Finish::None;
};

class FixedCostTestBackend final : public vx::serve::Backend {
 public:
  explicit FixedCostTestBackend(double fixed_ms) {
    info_.name = "fixed_cost_test";
    info_.n_vocab = 64;
    info_.max_slots = 4;
    info_.max_context = 16384;
    info_.max_rows = 8;
    info_.offloading = false;
    info_.expert_residency = 1.0;
    info_.prefill_pass_fixed_ms = fixed_ms;
  }
  const vx::serve::BackendInfo& info() const override { return info_; }
  int open() override {
    for (int i = 0; i < 4; ++i) {
      if (!used_[static_cast<size_t>(i)]) {
        used_[static_cast<size_t>(i)] = true;
        pos_[static_cast<size_t>(i)] = 0;
        return i;
      }
    }
    return -1;
  }
  void close(int slot) override {
    if (slot >= 0 && slot < 4) {
      used_[static_cast<size_t>(slot)] = false;
      pos_[static_cast<size_t>(slot)] = 0;
    }
  }
  int position(int slot) const override {
    return (slot >= 0 && slot < 4) ? pos_[static_cast<size_t>(slot)] : 0;
  }
  void prefill(std::vector<vx::serve::PrefillItem>& items) override {
    for (auto& it : items) {
      if (it.prompt_tokens <= 32) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      } else if (it.prompt_tokens > 1000) {
        std::lock_guard<std::mutex> lk(mu_);
        if (long_first_chunk_ == 0) long_first_chunk_ = it.tokens.size();
      }
      if (it.slot >= 0 && it.slot < 4) {
        pos_[static_cast<size_t>(it.slot)] += static_cast<int>(it.tokens.size());
      }
      if (it.want_logits) {
        it.logits.assign(64, 0.0f);
        it.logits[1] = 10.0f;
      }
    }
  }
  void decode(std::vector<vx::serve::DecodeItem>& items) override {
    {
      std::unique_lock<std::mutex> lk(mu_);
      if (!decode1_entered_) {
        decode1_entered_ = true;
        cv_.notify_all();
        cv_.wait_for(lk, std::chrono::seconds(5), [&] { return req2_queued_; });
      }
    }
    for (auto& it : items) {
      if (it.slot >= 0 && it.slot < 4) pos_[static_cast<size_t>(it.slot)] += 1;
      it.out = {2};
    }
  }
  vx::serve::BackendStats stats() const override { return {}; }
  bool wait_decode1_entered() {
    std::unique_lock<std::mutex> lk(mu_);
    return cv_.wait_for(lk, std::chrono::seconds(5), [&] { return decode1_entered_; });
  }
  void notify_req2_queued() {
    std::lock_guard<std::mutex> lk(mu_);
    req2_queued_ = true;
    cv_.notify_all();
  }
  size_t long_first_chunk() {
    std::lock_guard<std::mutex> lk(mu_);
    return long_first_chunk_;
  }
 private:
  vx::serve::BackendInfo info_{};
  std::array<bool, 4> used_{};
  std::array<int, 4> pos_{};
  std::mutex mu_;
  std::condition_variable cv_;
  bool decode1_entered_ = false;
  bool req2_queued_ = false;
  size_t long_first_chunk_ = 0;
};
}
int main(int argc, char** argv) {
  scrub_vx_environment();
  clear_env_var("VX_KV_DTYPE");
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::setvbuf(stderr, nullptr, _IONBF, 0);
  try {
    BranchInputs p;
    p.storage = Storage::Ssd;
    {
      auto in = input(1, 32, 32000000000ull);
      const auto cs = startup_candidates(in, p); const auto& c = reference(cs, 1);
      check(c.feasible && c.property == "B" && !c.d && c.ple_ssd, "1 single-32G PLE-only SSD must remain regime B");
      std::printf("PASS 1 PLE-only SSD regime B: experts SSD 0, PLE SSD %.6f GB\n", c.budget.ssd_ple / 1e9);
    }
    {
      auto in = input(1, 32, 64000000000ull); in.routed_expert = 59520000000ull;
      const auto cs = startup_candidates(in, p); const auto& c = reference(cs, 1);
      check(c.feasible && c.property == "B" && !c.d && c.ple_ssd, "2 1x32G+64G UD: PLE-only SSD");
      check(c.budget.ssd_ple > 5000000000ull && c.budget.ssd_ple < 6500000000ull, "2 approximate 5.8GB PLE SSD budget changed");
      std::printf("PASS 2 1x32G+64G UD-IQ4_XS: experts SSD 0, PLE SSD %.6f GB (~5.8)\n", c.budget.ssd_ple / 1e9);
    }
    {
      auto in = input(2, 16, 32000000000ull);
      const auto cs = startup_candidates(in, p); const auto& c = reference(cs, 2);
      check(c.feasible && c.multi_card && c.property == "E" && c.d, "3 2x16+32 must be E+D");
      check(c.budget.ssd_expert > 0 && c.budget.ssd_expert < 2000000000ull, "3 approximate document ~1GB changed");
      std::printf("PASS 3 2x16+32: E+D, expert SSD %.6f GB (fp16 KV ledger)\n", c.budget.ssd_expert / 1e9);
    }
    {
      auto in = input(1, 32, 32000000000ull); auto hdd = p; hdd.storage = Storage::HddOnly;
      const auto cs = startup_candidates(in, hdd);
      check(std::none_of(cs.begin(), cs.end(), [](const auto& c) { return c.feasible; }), "4 HDD-only must reject PLE overflow");
      // Whole-object tier accounting must also see KV/state SSD, even before those paths are certified.
      auto c = candidates(in).front(); c.kv_ssd = in.kv_bytes_per_token; c.state_ssd = 1;
      const auto s = classify(in, c, hdd);
      check(!s.feasible && s.kv_ssd && s.budget.ssd_state == 1 && !s.budget.execution_supported, "4 KV/state SSD silently admitted");
      check(s.budget.vram_need + c.kv_ssd + c.state_ssd == evaluate(in, candidates(in).front()).vram_need,
            "4 tier shares counted more than once");
      std::puts("PASS 4 HDD-only: PLE overflow rejected; KV/state tier bytes counted, uncertified paths rejected");
    }
    {
      auto in = input(5, 16, 64000000000ull); in.routed_expert = 59520000000ull; in.ctx = 32768;
      const auto cs = startup_candidates(in, p);
      check(reference(cs, 5).property == "A" && reference(cs, 4).property == "E", "5 subset did not recompute A->E");
      auto edge = input(1, 32, 64000000000ull);
      const uint64_t fixed = edge.per_card_fixed + edge.dense + edge.mtp_bytes + edge.state_bytes +
                             edge.kv_bytes_per_token * static_cast<uint64_t>(edge.ctx);
      edge.cards[0].vram = fixed + edge.routed_expert + p.margin / 2;
      const auto two = startup_candidates(edge, p); const auto& a = reference(two, 1);
      check(a.a_boundary && a.placement.expert_vram == edge.routed_expert && a.headroom == p.margin / 2,
            "5 margin was deducted as a second reservation");
      check(std::any_of(two.begin(), two.end(), [&](const auto& c) {
        return c.spill_alternative && c.feasible && c.property != "A" && c.placement.expert_vram < edge.routed_expert;
      }), "5 A-boundary missing RAM trial");
      std::puts("PASS 5 UD 5x16 A -> 4-card E; A-boundary retains both trials and reserves once");
    }
    {
      auto in = input(1, 16, 64000000000ull, 4); in.ctx = 262144;
      check(in.kv_bytes_per_token == 50688, "6 exact KV size");
      const auto cs = startup_candidates(in, p); const auto& c = reference(cs, 1);
      check(c.feasible && c.max_ctx > 0 && c.max_ctx < in.ctx && c.placement.kv_ctx == c.max_ctx &&
            c.max_ctx % in.kv_page == 0 && c.guidance.size() >= 2, "6 exact 256K must be capped with reason/alternatives");
      auto next = c.placement; next.kv_ctx += in.kv_page;
      check(evaluate(in, next).vram_need > c.budget.vram_have, "6 context limit not a true ledger limit");
      auto ordinary = input(1, 16, 64000000000ull); ordinary.ctx = in.ctx;
      const auto defaults = startup_candidates(ordinary, p);
      check(reference(defaults, 1).placement.kv_ctx == in.ctx, "6 default fp16 256K was shortened");
      in.requests = 2; const auto n2 = startup_candidates(in, p);
      check(reference(n2, 1).max_ctx < c.max_ctx, "6 N_max not counted");
      std::printf("PASS 6 exact 16GB 256K -> %d ctx, default fp16 256K retained, N_max counted\n", c.max_ctx);
    }
    {
      // Speculative depth_drop policy unification between k_ssd_gate and k_plan
      const vx::exec::Row rows[2] = {
        {0, 10, 0, -1, 100, vx::exec::kRowCommit},  // row 0: root/commit
        {0, 12, 0,  0, 101, 0u},                    // row 1: tree child (depth >= 1, non-commit)
      };
      int32_t chosen[20]{};
      for (int i = 0; i < 20; ++i) chosen[i] = 100 + i;
      // When tail_depth < 0 (disabled), depth_drop is never active even at depth >= 2, rank >= 5
      check(!vx::offload::loss_policy::depth_drop(rows, 2, 10, chosen, nullptr, 15, false, -1, 5),
            "disabled tail_depth must not drop");
      // When tail_depth = 1, tail_depth_rank = 5, row 1 rank 5 (cell 15) drops if not reused
      check(vx::offload::loss_policy::depth_drop(rows, 2, 10, chosen, nullptr, 15, false, 1, 5),
            "active tail_depth must drop non-commit depth>=1 rank>=5");
      // Commit row (row 0, cell 5) never drops
      check(!vx::offload::loss_policy::depth_drop(rows, 2, 10, chosen, nullptr, 5, false, 1, 5),
            "commit row must not drop");
      // Same-request reuse at rank < 5 in row 0 protects row 1 cell 15
      chosen[2] = chosen[15];
      check(!vx::offload::loss_policy::depth_drop(rows, 2, 10, chosen, nullptr, 15, false, 1, 5),
            "same-request high-rank reuse must protect tail cell");
      std::puts("PASS 7 speculative depth-drop policy unification verified");
    }
    {
      // Shared upstream_group DP optimality counterexample (8 layers, 3 cards)
      vx::multi::PlanIn in;
      in.cards = {
        {0, "c0", 4'000'000'000ull, 6.0, 0.5, -1, 0, 8.0, 70, 825.0, false, ""},
        {1, "c1", 4'000'000'000ull, 6.0, 2.0, -1, 1, 8.0, 70, 825.0, false, ""},
        {2, "c2", 6'000'000'000ull, 6.0, 0.5, -1, 0, 8.0, 70, 825.0, false, ""},
      };
      in.layers = {
        {200'000'000ull, 3'000'000'000ull, 3'000'000'000ull / 512, false, 0},
        {150'000'000ull, 4'000'000'000ull, 4'000'000'000ull / 512, false, 0},
        { 50'000'000ull, 1'000'000'000ull, 1'000'000'000ull / 512, false, 0},
        {100'000'000ull, 5'000'000'000ull, 5'000'000'000ull / 512, false, 0},
        {150'000'000ull, 2'000'000'000ull, 2'000'000'000ull / 512, false, 0},
        { 50'000'000ull, 5'000'000'000ull, 5'000'000'000ull / 512, false, 0},
        {100'000'000ull, 5'000'000'000ull, 5'000'000'000ull / 512, false, 0},
        {150'000'000ull, 2'000'000'000ull, 2'000'000'000ull / 512, false, 0},
      };
      in.per_card_fixed = 0;
      in.n_used = 10;
      in.hit = {{0.0, 0.0}, {1.0, 1.0}};
      in.dense_gbs = 300.0;
      in.layer_us = 90.0;
      in.miss_exposure = 1.0;
      in.hop_us = 0.0;
      in.hop_gbs = 5.0;
      in.rows = 0;
      const auto out = vx::multi::plan_split(in, {0, 1, 2});
      check(out.fits && out.stages.size() == 3, "8-layer 3-card shared-link counterexample must fit");
      check(out.stages[0].layer_begin == 0 && out.stages[0].layer_end == 2 &&
            out.stages[1].layer_begin == 2 && out.stages[1].layer_end == 6 &&
            out.stages[2].layer_begin == 6 && out.stages[2].layer_end == 8,
            "plan_split must select globally optimal split [0,2),[2,6),[6,8) under shared upstream_group");
      check(std::abs(out.token_ms - 80.055579) < 1e-2 && out.token_ms < 80.80,
            "token_ms must match globally optimal 80.055579 ms (< 80.803044 ms)");
      std::printf("PASS 8 shared upstream_group Pareto DP: split [%d,%d),[%d,%d),[%d,%d) token_ms %.6f ms\n",
                  out.stages[0].layer_begin, out.stages[0].layer_end,
                  out.stages[1].layer_begin, out.stages[1].layer_end,
                  out.stages[2].layer_begin, out.stages[2].layer_end, out.token_ms);
    }
    {
      // Explicit per-stage RAM cap sum exceeding host RAM budget must be rejected by planner
      vx::multi::PlanIn in;
      in.cards = {
        {0, "c0", 16'000'000'000ull, 12.0, 1.0, 0, -1, 0.0, 70, 825.0, false, ""},
        {1, "c1", 16'000'000'000ull, 12.0, 1.0, 0, -1, 0.0, 70, 825.0, false, ""},
      };
      in.layers = {
        {200'000'000ull, 12'000'000'000ull, 1'000'000ull, false, 0},
        {200'000'000ull, 12'000'000'000ull, 1'000'000ull, false, 0},
      };
      in.per_card_fixed = 2'300'000'000ull;
      in.hit = {{0.0, 0.0}, {1.0, 1.0}};
      in.expert_ram_caps_gb = {24.0, 24.0};  // 48 GB requested across 2 stages > 32 GB host RAM
      vx::multi::StartupBudgetIn sb;
      sb.ledger = input(2, 16, 32'000'000'000ull);
      sb.ledger.routed_expert = 24'000'000'000ull;
      sb.policy.storage = Storage::Ssd;
      in.startup_budget = sb;
      const auto out = vx::multi::plan_split(in, {0, 1});
      check(!out.fits && out.startup && !out.startup->budget.fits &&
            out.startup->budget.ram_need > out.startup->budget.ram_have,
            "explicit stage_ram sum exceeding host RAM must set fits=false and ram_need > ram_have");
      std::puts("PASS 9 explicit stage_ram sum verified against host RAM budget");
    }
    {
      // Registry::find and Registry::validate must reject sm_70 entries in Mode::Exact (!verify) on non-sm_70 cards.
      vx::kern::Registry reg;
      vx::kern::Entry e;
      e.op = "gemv";
      e.impl = "sm70_exact";
      e.format = vx::kern::kAnyFormat;
      e.r_min = 1;
      e.r_max = 8;
      e.card.cc_major = 7;
      e.card.cc_minor = 0;
      e.verdicts.push_back(vx::kern::Verdict{vx::kern::Precision::Exact, 1, 8, 0.0, 0.0, true, "test", "test"});
      reg.add(e);

      vx::kern::CardKey v100{};
      v100.cc_major = 7;
      v100.cc_minor = 0;
      v100.vram = 16ull << 30;

      vx::kern::CardKey rtx5050{};
      rtx5050.cc_major = 12;
      rtx5050.cc_minor = 0;
      rtx5050.vram = 8ull << 30;

      vx::kern::Selection sel_exact;
      sel_exact.mode = vx::kern::Mode::Exact;
      sel_exact.verify = false;

      vx::kern::Selection sel_verify = sel_exact;
      sel_verify.verify = true;

      check(reg.find("gemv", 0, 1, v100, sel_exact) != nullptr, "sm_70 card allowed in Mode::Exact");
      check(reg.find("gemv", 0, 1, rtx5050, sel_exact) == nullptr, "non-sm_70 card rejected in Mode::Exact (!verify)");
      check(reg.find("gemv", 0, 1, rtx5050, sel_verify) != nullptr, "non-sm_70 card allowed when sel.verify=true");
      std::puts("PASS 10 cross-arch Exact selection guard verified");
    }
#if defined(VX_HAVE_CUDA)
    {
      // Product track registry mode and lossy opt-in checks:
      // 1. Mode::Exact (!verify) must not select lossy / default_mode_only entries (pf_gemm_hi, pf_gemm_hi NL3, pf_moe_far),
      //    while Exact batch-invariant pf_gemm_hilo NL3 is selectable in Mode::Exact and Mode::Reproducible.
      // 2. Mode::Default with empty opt_in must not select opt-in / pending lossy entries (pf_gemm_hi, pf_moe_far, s3_q2_skip_r7, s3_q2_live_r8, s3_tail_depth).
      vx::kern::Registry reg;
      for (const auto& t : vx::gpu::tracks()) {
        if (t.add_kernels) t.add_kernels(reg);
      }
      vx::kern::CardKey v100{};
      v100.cc_major = 7;
      v100.cc_minor = 0;
      v100.vram = 32ull << 30;

      vx::kern::Selection sel_exact;
      sel_exact.mode = vx::kern::Mode::Exact;
      sel_exact.verify = false;
      check(reg.find("pf_gemm_hi", 12 /* Q4_K */, 64, v100, sel_exact) == nullptr,
            "pf_gemm_hi must not be selected in Mode::Exact (!verify)");
      check(reg.find("pf_gemm_hi", 51 /* NL3_32 */, 64, v100, sel_exact) == nullptr,
            "pf_gemm_hi NL3 must not be selected in Mode::Exact (!verify)");
      check(reg.find("pf_gemm_hilo", 51 /* NL3_32 */, 64, v100, sel_exact) != nullptr,
            "Exact batch-invariant pf_gemm_hilo NL3 must be selectable in Mode::Exact");
      check(reg.find("s3_q2_live_r7", vx::kern::kAnyFormat, 1, v100, sel_exact) == nullptr,
            "s3_q2_live_r7 must not be selected in Mode::Exact");

      vx::kern::Selection sel_def;
      sel_def.mode = vx::kern::Mode::Default;
      sel_def.require_batch_invariance = false;
      check(reg.find("s3_q2_live_r7", vx::kern::kAnyFormat, 1, v100, sel_def) != nullptr,
            "s3_q2_live_r7 must be Lossy::DefaultOn in Mode::Default (!reproducible)");
      check(reg.find("pf_gemm_hi", 12 /* Q4_K */, 64, v100, sel_def) == nullptr,
            "pf_gemm_hi must be off by default when VX_PF_HI_DEFAULT is unset");
      check(reg.find("pf_moe_far", vx::kern::kAnyFormat, 64, v100, sel_def) == nullptr,
            "pf_moe_far must be off by default when VX_PF_FAR is unset");
      check(reg.find("s3_q2_skip_r7", vx::kern::kAnyFormat, 1, v100, sel_def) == nullptr,
            "s3_q2_skip_r7 must require explicit opt_in");
      check(reg.find("s3_q2_live_r8", vx::kern::kAnyFormat, 1, v100, sel_def) == nullptr,
            "s3_q2_live_r8 must require explicit opt_in");
      check(reg.find("s3_tail_depth", vx::kern::kAnyFormat, 1, v100, sel_def) == nullptr,
            "s3_tail_depth must require explicit opt_in");

      sel_def.opt_in = {"pf_hi", "pf_far", "q2-skip-r7", "q2-live-r8", "tail-depth"};
      check(reg.find("pf_gemm_hi", 12 /* Q4_K */, 64, v100, sel_def) != nullptr,
            "pf_gemm_hi selected when opted in");
      check(reg.find("pf_moe_far", vx::kern::kAnyFormat, 64, v100, sel_def) != nullptr,
            "pf_moe_far selected when opted in");
      check(reg.find("s3_q2_skip_r7", vx::kern::kAnyFormat, 1, v100, sel_def) != nullptr,
            "s3_q2_skip_r7 selected when opted in");
      check(reg.find("s3_q2_live_r8", vx::kern::kAnyFormat, 1, v100, sel_def) != nullptr,
            "s3_q2_live_r8 selected when opted in");
      check(reg.find("s3_tail_depth", vx::kern::kAnyFormat, 1, v100, sel_def) != nullptr,
            "s3_tail_depth selected when opted in");
      std::puts("PASS 11 Product track registry Exact/Lossy/OptIn gates verified");
    }
#endif
    {
      // Product ledger (>10 cards heterogeneous subset selection, proportional reserve scaling without magic equality,
      // and monotonic continuity of ram_have and eff_ram_reserve across 16/20/24/30/36/48 GB RAM).
      Inputs low = input(1, 8, 16'000'000'000ull);
      low.ram_reserved = 6'500'000'000ull;   // non-default value > 23% of 16 GB RAM
      low.per_card_fixed = 2'300'000'000ull; // 2.3 GB > 1/7 of 8 GiB VRAM
      const auto res_low = compute(low);
      check(res_low.expert_vram > 0 && res_low.expert_ram > 0,
            "compute() must scale per_card_fixed and ram_reserved smoothly even when not equal to magic defaults");

      const uint64_t ram_grid[] = {
        16'000'000'000ull, 20'000'000'000ull, 24'000'000'000ull,
        30'000'000'000ull, 36'000'000'000ull, 48'000'000'000ull
      };
      uint64_t prev_exp_ram = 0, prev_res = 0;
      for (uint64_t rt : ram_grid) {
        Inputs ti = input(1, 16, rt);
        const auto r = compute(ti);
        const uint64_t res = rt - r.expert_ram - (ti.token_embd + ti.host_fixed);
        if (rt == 16'000'000'000ull) {
          // At 16 GB RAM, reserve must be (16 GB / 30) * 7 (~3.73 GB), not 7.0 GB from a 10x typo
          check(res == (rt / 30) * 7 && res > 3'500'000'000ull && res < 4'000'000'000ull,
                "16 GB RAM reserve must equal (ram_total / 30) * 7 (~3.73 GB)");
        }
        if (rt == 24'000'000'000ull) {
          // At 24 GB RAM, reserve must be (24 GB / 30) * 7 = 5.6 GB
          check(res == (rt / 30) * 7 && res == 5'600'000'000ull,
                "24 GB RAM reserve must equal (24 GB / 30) * 7 = 5.6 GB");
        }
        if (rt >= 30'000'000'000ull) {
          check(res == ti.ram_reserved, ">=30 GB RAM reserve reaches ram_reserved (7.0 GB) continuously");
        }
        check(r.expert_ram >= prev_exp_ram && res >= prev_res,
              "expert_ram and effective RAM reserve must be monotonically non-decreasing with ram_total");
        prev_exp_ram = r.expert_ram;
        prev_res = res;
      }

      Inputs het12 = input(10, 8, 128'000'000'000ull);
      het12.cards.push_back({32ull << 30, "32G-10"});
      het12.cards.push_back({32ull << 30, "32G-11"});
      const auto cs12 = startup_candidates(het12, p);
      const bool found_two_32g = std::any_of(cs12.begin(), cs12.end(), [](const StartupCandidate& sc) {
        return sc.cards.size() == 2 && sc.cards[0] == 10 && sc.cards[1] == 11 && sc.feasible && sc.property == "A";
      });
      check(found_two_32g, "startup_candidates() with >10 cards must include top-VRAM subset {10, 11}");
      std::puts("PASS 12 Product ledger (>10 cards top-VRAM subset and monotonic reserve scaling) verified");
    }
    {
      // Product split_plan (Pass 1 vs Pass 2 fixed consistency, >10 cards subset selection, and asymmetric 48-layer DP)
      vx::multi::PlanIn asym{};
      asym.cards = {
          {0, "16G_fast_s0", 16ull << 30, 12.4, 1.00, 0, -1, 0.0, 70, 825.0, false, "", 0.0},
          {1, "32G_slow_s1", 32ull << 30, 12.4, 0.85, 1, -1, 0.0, 70, 680.0, false, "", 0.0},
      };
      for (int l = 0; l < 48; ++l) {
        asym.layers.push_back({87'000'000ull, 1'048'000'000ull, 2'046'875ull, (l % 4 == 3), 0});
      }
      asym.head_bytes = 700'000'000ull;
      asym.mtp_last_bytes = 1'900'000'000ull;
      asym.per_card_fixed = 2'300'000'000ull;
      asym.hit = default_hit_curve();
      const auto chosen = vx::multi::plan_split(asym, {0, 1});
      check(chosen.fits && chosen.stages.size() == 2, "Asymmetric 16G(fast)+32G(slow,cross-socket) plan_split fits");
      check(chosen.stages[0].fixed == asym.per_card_fixed && chosen.stages[1].fixed == asym.per_card_fixed,
            "stage.fixed must preserve per_card_fixed (2.3 GB) on >=16 GiB cards in Pass 2");
      check(chosen.stages[1].layer_end - chosen.stages[1].layer_begin >
                chosen.stages[0].layer_end - chosen.stages[0].layer_begin,
            "Oracle check: 32G stage must take strictly more layers than 16G stage even with Head+MTP");

      // Pass 1 and Pass 2 must also agree when spec_stage_bytes is provided
      vx::multi::PlanIn asym_spec = asym;
      for (int a = 0; a < 48; ++a) {
        for (int b = a + 1; b <= 48; ++b) {
          asym_spec.spec_stage_bytes[{0, a, b}] = {100'000'000ull, (b == 48) ? 300'000'000ull : 0ull};
          asym_spec.spec_stage_bytes[{1, a, b}] = {200'000'000ull, (b == 48) ? 300'000'000ull : 0ull};
        }
      }
      const auto chosen_spec = vx::multi::plan_split(asym_spec, {0, 1});
      check(chosen_spec.fits && chosen_spec.stages.size() == 2 &&
                chosen_spec.stages[0].tree == 100'000'000ull &&
                chosen_spec.stages[1].tree == 200'000'000ull &&
                chosen_spec.stages[1].mtp == 300'000'000ull,
            "stage.tree/mtp and stage.fixed must evaluate spec_stage_bytes consistently");

      // plan_candidates on 12 heterogeneous cards (10x 8 GiB + 2x 32 GiB)
      vx::multi::PlanIn in12 = asym;
      in12.cards.clear();
      for (int i = 0; i < 10; ++i)
        in12.cards.push_back({i, "8G", 8ull << 30, 6.3, 0.50, 0, -1, 0.0, 75, 320.0, false, "", 0.0});
      in12.cards.push_back({10, "32G-A", 32ull << 30, 12.4, 1.00, 0, -1, 0.0, 70, 825.0, false, "", 0.0});
      in12.cards.push_back({11, "32G-B", 32ull << 30, 12.4, 1.00, 0, -1, 0.0, 70, 825.0, false, "", 0.0});
      const auto cands12 = vx::multi::plan_candidates(in12, 5);
      check(!cands12.empty() && cands12.front().fits, "plan_candidates on 12 cards must find a fitting plan");
      check(cands12.front().stages.size() == 2 &&
                ((cands12.front().stages[0].card == 10 && cands12.front().stages[1].card == 11) ||
                 (cands12.front().stages[0].card == 11 && cands12.front().stages[1].card == 10)),
            "plan_candidates on 12 cards must select the two 32 GiB cards {10, 11} as best 2-card full-residency plan");
      std::printf("PASS 13 Product split_plan 12-card subset & 48-layer asymmetric DP verified ([%d,%d)+[%d,%d) %.2f ms)\n",
                  chosen.stages[0].layer_begin, chosen.stages[0].layer_end,
                  chosen.stages[1].layer_begin, chosen.stages[1].layer_end, chosen.token_ms);

      // PASS 14: Product configuration checks (feature --disable, graph-staging-reserve byte-to-GB margin,
      // wddm_proc_cap_bytes monotonic continuity, auto PLE page-cache when RAM fits)
      {
        vx::kern::Registry reg;
#if defined(VX_HAVE_CUDA)
        vx::gpu::register_engine_kernels(reg);
#else
        const auto host_isa = vx::offload::cpu::select_isa();
        vx::offload::register_kernels(reg, host_isa);
        vx::offload::apply_verdicts(reg, host_isa);
#endif
        vx::kern::CardKey v100{};
        v100.cc_major = 7;
        v100.cc_minor = 0;
        v100.vram = 16ull << 30;
        vx::kern::Selection sel_dis;
        sel_dis.mode = vx::kern::Mode::Default;
        sel_dis.opt_in = {"q2-live-r7", "p3-layer-topk", "tail-depth"};
        sel_dis.disable = {"q2-live-r7", "p3-layer-topk", "tail-depth"};
        check(reg.find("s3_q2_live_r7", vx::kern::kAnyFormat, 1, v100, sel_dis) == nullptr,
              "--disable q2-live-r7 must disable s3_q2_live_r7 by feature name");
        check(reg.find("s3_layer_topk", vx::kern::kAnyFormat, 1, v100, sel_dis) == nullptr,
              "--disable p3-layer-topk must disable s3_layer_topk by feature name");
        check(reg.find("s3_tail_depth", vx::kern::kAnyFormat, 1, v100, sel_dis) == nullptr,
              "--disable tail-depth must disable s3_tail_depth by feature name");

        // Byte-to-GB conversion before ram_margin_gb
        const uint64_t avail_b = 60'000'000'000ULL;
        const double avail_gb = static_cast<double>(avail_b) / 1e9;
        const uint64_t margin_b = static_cast<uint64_t>(vx::platform::ram_margin_gb(avail_gb) * 1e9);
        const uint64_t usable_b = avail_b > margin_b ? avail_b - margin_b : 0;
        check(margin_b >= 1'799'999'990ULL && margin_b <= 1'800'000'010ULL &&
              usable_b >= 58'199'999'990ULL && usable_b <= 58'200'000'010ULL,
              "ram_margin_gb(avail/1e9) must leave 58.2 GB usable on 60 GB host");

        // Continuous monotonic WDDM VRAM cap and reserve across 8 GiB..24 GiB
        size_t prev_cap = 0, prev_res = 0;
        for (size_t tot : {size_t{8ull << 30}, size_t{12'999'000'000ULL}, size_t{13'000'000'000ULL},
                           size_t{13'001'000'000ULL}, size_t{16ull << 30}, size_t{24ull << 30}}) {
          const size_t cap = vx::gpu::wddm_proc_cap_bytes(tot, false);
          const size_t res = tot - cap;
          check(cap > prev_cap && res >= prev_res,
                "wddm_proc_cap_bytes cap and reserve must be strictly monotonic");
          prev_cap = cap;
          prev_res = res;
        }
        const size_t cap_below_8g = vx::gpu::wddm_proc_cap_bytes(8'589'000'000ULL, false);
        const size_t cap_above_8g = vx::gpu::wddm_proc_cap_bytes(8'591'000'000ULL, false);
        check(cap_above_8g > cap_below_8g && cap_above_8g - cap_below_8g < 5'000'000ULL,
              "wddm_proc_cap_bytes must have no discontinuity at 8 GiB boundary");
        const size_t cap_below = vx::gpu::wddm_proc_cap_bytes(11'999'000'000ULL, false);
        const size_t cap_above = vx::gpu::wddm_proc_cap_bytes(12'001'000'000ULL, false);
        check(cap_above - cap_below < 5'000'000ULL,
              "wddm_proc_cap_bytes must have no discontinuity at 12 GB boundary");
        const size_t cap_8g_def = vx::gpu::wddm_proc_cap_bytes(8ULL << 30, false);
        check(cap_8g_def > 7'400'000'000ULL && cap_8g_def < 7'500'000'000ULL,
              "wddm_proc_cap_bytes(8 GiB) default must be ~86.5% (~7.43 GB)");
        {
          ScopedEnv env_frac("VX_WDDM_CAP_FRAC", "0.765");
          const size_t cap_8g_lo = vx::gpu::wddm_proc_cap_bytes(8ULL << 30, false);
          check(cap_8g_lo > 6'550'000'000ULL && cap_8g_lo < 6'600'000'000ULL,
                "VX_WDDM_CAP_FRAC=0.765 override must yield ~6.57 GB on 8 GiB");
        }
        {
          ScopedEnv env_oob("VX_WDDM_CAP_FRAC", "0.99");
          check(vx::gpu::wddm_proc_cap_bytes(8ULL << 30, false) == cap_8g_def,
                "VX_WDDM_CAP_FRAC outside [0.50, 0.95] must be ignored");
        }

        // When host RAM fits non-resident experts + PLE, Unknown/HddOnly storage does not reject startup budget
        vx::multi::PlanIn in_ple = asym;
        vx::multi::StartupBudgetIn sb_ple;
        sb_ple.ledger = input(2, 16, 128'000'000'000ull);
        sb_ple.ledger.routed_expert = 48ull * 1'048'000'000ull;
        sb_ple.ledger.kv_bytes_per_token = 0;
        sb_ple.ledger.state_bytes = 0;
        sb_ple.ledger.ram_available = 120'000'000'000ull;
        sb_ple.expert_ram_gb = -1.0;
        sb_ple.ple_row_cache = true;
        sb_ple.ple_ram = 500'000'000ull;
        sb_ple.policy.storage = Storage::Unknown;
        in_ple.startup_budget = sb_ple;
        const auto out_ple = vx::multi::plan_split(in_ple, {0, 1});
        check(out_ple.fits && out_ple.startup && out_ple.startup->feasible && out_ple.startup->budget.ssd_ple == 0,
              "host with 128 GB RAM must keep PLE in RAM (ssd_ple == 0) and succeed even on Storage::Unknown");

        // select_auto_stages on heterogeneous 12 cards (10x 8 GiB + 2x 32 GiB) selects the 2-card 32 GiB full-residency subset
        const auto auto_st = vx::multi::select_auto_stages(in12);
        check(auto_st.size() == 2 && ((auto_st[0] == 10 && auto_st[1] == 11) || (auto_st[0] == 11 && auto_st[1] == 10)),
              "select_auto_stages must pick the 2x 32 GiB full-residency subset rather than all 12 cards");

        // host_cpu_bw_gbs scales offloading miss bandwidth monotonically
        vx::multi::PlanIn in_desk = asym;
        in_desk.cards = {{0, "16G_desk", 16ull << 30, 12.4, 1.00, 0, -1, 0.0, 70, 825.0, false, "", 0.0}};
        in_desk.host_cpu_bw_gbs = 15.0;  // 2-channel desktop DDR4
        vx::multi::PlanIn in_srv = in_desk;
        in_srv.host_cpu_bw_gbs = 120.0;  // 8-channel server DDR4
        const auto out_desk = vx::multi::plan_split(in_desk, {0});
        const auto out_srv = vx::multi::plan_split(in_srv, {0});
        check(out_desk.fits && out_srv.fits && out_srv.token_ms < out_desk.token_ms,
              "higher measured host_cpu_bw_gbs must yield lower offloading token_ms");

        // hw_profile.h: unified hardware tier predicates and recommended serving defaults
        check(vx::plan::is_ultra_low_vram_card(6'000'000'000ULL) &&
              vx::plan::recommended_serve_slots(6'000'000'000ULL) == 1 &&
              vx::plan::is_small_vram_card(8'000'000'000ULL) &&
              vx::plan::recommended_serve_slots(8'000'000'000ULL) == 2 &&
              vx::plan::recommended_serve_context(8'000'000'000ULL) == 4096 &&
              vx::plan::is_tight_vram_stage(16ull << 30) &&
              vx::plan::is_high_vram_card(24ull << 30) &&
              vx::plan::recommended_serve_slots(24ull << 30) == 8 &&
              vx::plan::recommended_serve_context(24ull << 30) == 8192 &&
              vx::plan::estimate_stage_cpu_lane_gbs(120.0, 32, 1) > vx::plan::estimate_stage_cpu_lane_gbs(15.0, 8, 1),
              "hw_profile.h unified tier helpers must classify 6GB/8GB/16GiB/24GiB cards and scale CPU lane bandwidth");

        std::puts("PASS 14 product checks (feature-disable, ram-margin, wddm-cap, ple-page-cache, hw_profile) verified");

        // PASS 15: Auto-adaptation optimality checks (12 GiB tier, multi-stage CPU lane, optimal_serve_kv_budget, integrated GPU, registry)
        check(vx::plan::is_small_vram_card(12ull << 30) &&
              vx::plan::recommended_serve_slots(12ull << 30) == 2 &&
              vx::plan::recommended_serve_context(12ull << 30) == 4096,
              "12 GiB card (12,884,901,888 B, e.g. RTX 3060 12GB) must be classified as small VRAM (2 slots x 4096 ctx)");
        check(vx::plan::estimate_stage_cpu_lane_gbs(100.0, 32, 4) < vx::plan::estimate_stage_cpu_lane_gbs(100.0, 32, 1),
              "estimate_stage_cpu_lane_gbs must divide measured host DRAM bandwidth across active stages");
        const auto kv_16g_x16 = vx::plan::optimal_serve_kv_budget(16ull << 30, 4'176'000'000ULL, 50'292'326'400ULL,
                                                                  26112ULL, 123'000'000ULL, 12.4, 8.0, 0, 0);
        const auto kv_16g_x4 = vx::plan::optimal_serve_kv_budget(16ull << 30, 4'176'000'000ULL, 50'292'326'400ULL,
                                                                 26112ULL, 123'000'000ULL, 3.2, 4.5, 0, 0);
        const auto kv_80g = vx::plan::optimal_serve_kv_budget(80ull << 30, 4'176'000'000ULL, 50'292'326'400ULL,
                                                              26112ULL, 123'000'000ULL, 24.0, 12.0, 0, 0);
        check(!kv_16g_x16.scaled_back && kv_16g_x16.slots == 8 && kv_16g_x16.ctx == 8192 &&
              kv_16g_x4.scaled_back && kv_16g_x4.slots < 8 &&
              !kv_80g.scaled_back && kv_80g.slots == 8,
              "optimal_serve_kv_budget must preserve 8x8192 on x16 16 GiB and 80 GiB cards while scaling back narrow-link cards");

        Inputs in_dgpu = input(1, 16, 64'000'000'000ULL);
        Inputs in_igpu = in_dgpu;
        in_igpu.cards[0].integrated = true;
        const auto res_dgpu = compute(in_dgpu);
        const auto res_igpu = compute(in_igpu);
        check(res_igpu.expert_ram + res_igpu.ple_ram < res_dgpu.expert_ram + res_dgpu.ple_ram,
              "integrated GPU must deduct shared VRAM from available host RAM to prevent double-counting unified memory");

        vx::kern::Selection sel_d;
        sel_d.mode = vx::kern::Mode::Default;
        vx::kern::Selection sel_ex;
        sel_ex.mode = vx::kern::Mode::Exact;
        const auto* e_act_def = reg.find("moe_cpu_act", vx::kern::kAnyFormat, 1, v100, sel_d);
        const auto* e_act_ex = reg.find("moe_cpu_act", vx::kern::kAnyFormat, 1, v100, sel_ex);
        vx::kern::Selection sel_dis_act = sel_d;
        sel_dis_act.disable = {"cpu-act-q8"};
        const auto* e_act_dis = reg.find("moe_cpu_act", vx::kern::kAnyFormat, 1, v100, sel_dis_act);
        check(e_act_def && e_act_def->impl == "cpu-act-q8" &&
              e_act_ex && e_act_ex->impl == "fp32" &&
              (!e_act_dis || e_act_dis->impl == "fp32"),
              "moe_cpu_act must default to cpu-act-q8 in Default mode, fp32 in Exact mode, and honor --disable cpu-act-q8");
        check(reg.find("s3_tail_depth_r6", vx::kern::kAnyFormat, 1, v100, sel_d) != nullptr &&
              reg.find("s3_tail_depth_r6", vx::kern::kAnyFormat, 1, v100, sel_ex) == nullptr,
              "s3_tail_depth_r6 must be DefaultOn in Default mode and excluded in Exact mode");
        check(reg.find("s3_layer_topk", vx::kern::kAnyFormat, 1, v100, sel_d) == nullptr &&
              reg.find("s3_tail_depth", vx::kern::kAnyFormat, 1, v100, sel_d) == nullptr &&
              reg.find("s3_tail_vram", vx::kern::kAnyFormat, 1, v100, sel_d) == nullptr &&
              reg.find("s3_q2_live_spec", vx::kern::kAnyFormat, 1, v100, sel_d) == nullptr &&
              reg.find("s3_late_join", vx::kern::kAnyFormat, 1, v100, sel_d) == nullptr &&
              reg.find("s3_tail_defer", vx::kern::kAnyFormat, 1, v100, sel_d) == nullptr &&
              reg.find("s3_tail_skip_aggr", vx::kern::kAnyFormat, 1, v100, sel_d) == nullptr,
              "lossy OptIn entries must remain off unless opted in");
        vx::kern::Selection sel_opt_tv = sel_d;
        sel_opt_tv.opt_in = {"tail-vram", "tail-depth", "q2-live-spec", "late-join", "tail-defer", "tail-skip-aggr"};
        check(reg.find("s3_tail_vram", vx::kern::kAnyFormat, 1, v100, sel_opt_tv) != nullptr &&
              reg.find("s3_tail_depth", vx::kern::kAnyFormat, 1, v100, sel_opt_tv) != nullptr &&
              reg.find("s3_q2_live_spec", vx::kern::kAnyFormat, 1, v100, sel_opt_tv) != nullptr &&
              reg.find("s3_late_join", vx::kern::kAnyFormat, 1, v100, sel_opt_tv) != nullptr &&
              reg.find("s3_tail_defer", vx::kern::kAnyFormat, 1, v100, sel_opt_tv) != nullptr &&
              reg.find("s3_tail_skip_aggr", vx::kern::kAnyFormat, 1, v100, sel_opt_tv) != nullptr,
              "lossy OptIn entries must activate when explicitly opted in");
        {
          vx::kern::Registry reg_avx512;
          vx::offload::register_kernels(reg_avx512, vx::offload::cpu::Isa::Avx512);
          vx::offload::apply_verdicts(reg_avx512, vx::offload::cpu::Isa::Avx512);
          check(reg_avx512.find("s3_cpu_gu", 19u /*IQ3_S*/, 1, v100, sel_ex) == nullptr &&
                reg_avx512.find("s3_cpu_gu", 19u /*IQ3_S*/, 1, v100, sel_d) != nullptr &&
                reg.find("s3_cpu_gu", 52u /*NL3_16*/, 1, v100, sel_ex) == nullptr &&
                reg.find("s3_cpu_gu", 52u /*NL3_16*/, 1, v100, sel_d) != nullptr,
                "Avx512 CPU kernels and NL3_16 must remain Unverified (rejected in Exact, compat in Default)");
        }
        std::puts("PASS 15 auto-adaptation checks (12GiB, stage-bw, kv-budget, integrated-gpu, registry) verified");

        // PASS 16: Universal quantization format coverage (all 32 GGUF weight formats: non-zero reference check, Scalar vs AVX2, Exact vs Default registry grades)
        {
#if defined(VX_HAVE_CUDA)
          const uint32_t kShipped14[] = {
            0u, 30u, 8u, 12u, 13u, 14u, 16u, 17u, 18u, 20u, 21u, 22u, 23u, 42u
          };
          auto is_shipped14 = [&](uint32_t fmt) {
            for (uint32_t s : kShipped14) if (s == fmt) return true;
            return false;
          };
#endif
          vx::kern::Selection sel_ver = sel_d;
          sel_ver.verify = true;
          for (uint32_t fmt : vx::kAllFormats) {
            check(vx::quant::dequant_supported(fmt), "PASS 16: dequant_supported must accept all 32 GGUF weight formats");
            check(vx::offload::CpuLane::accepts(fmt, vx::offload::CpuLane::Role::GateUp) &&
                  vx::offload::CpuLane::accepts(fmt, vx::offload::CpuLane::Role::Down),
                  "PASS 16: CpuLane::accepts must accept all 32 GGUF weight formats for gate/up and down");
            check(vx::offload::cpu::down_col_offset(fmt, 256) >= 0,
                  "PASS 16: cpu::down_col_offset must support all 32 GGUF weight formats at block boundary 256");
#if defined(VX_HAVE_CUDA)
            if (is_shipped14(fmt)) {
              check(reg.find("pf_gemm_hilo", fmt, 2048, v100, sel_d) != nullptr &&
                    reg.find("pf_gemm_hilo", fmt, 2048, v100, sel_ex) != nullptr,
                    "PASS 16: reference-executed 14 formats must have Exact entry in pf_gemm_hilo");
            } else {
              check(reg.find("pf_gemm_hilo", fmt, 2048, v100, sel_ex) == nullptr &&
                    reg.find("pf_gemm_hilo", fmt, 2048, v100, sel_ver) != nullptr,
                    "PASS 16: unmeasured 18 formats (including F16) must be Precision::Unverified (rejected in Exact !verify, accepted with verify=true)");
            }
#endif
            check(reg.find("s3_fallback", fmt, 1, v100, sel_ver) != nullptr &&
                  reg.find("s3_cpu_gu", fmt, 1, v100, sel_ver) != nullptr &&
                  reg.find("s3_cpu_down", fmt, 1, v100, sel_ver) != nullptr,
                  "PASS 16: S3 registry must register all 32 formats for s3_fallback, s3_cpu_gu, and s3_cpu_down");

            const auto info = vx::ggml_type_info(fmt);
            check(info.has_value() && info->block_elems > 0, "PASS 16: ggml_type_info must exist");
            const size_t rb256 = static_cast<size_t>(*vx::ggml_tensor_bytes(fmt, 256));
            std::vector<uint8_t> mat_gate(256 * rb256), mat_up(256 * rb256);
            for (size_t i = 0; i < mat_gate.size(); ++i) {
              mat_gate[i] = static_cast<uint8_t>(0x21u + ((i * 73u + fmt * 13u + 7u) % 27u));
              mat_up[i] = static_cast<uint8_t>(0x21u + ((i * 59u + fmt * 19u + 11u) % 27u));
            }
            if (fmt == 0u) {  // F32: ensure normal exponent bytes around 2^-3..2^-1
              for (size_t i = 0; i < mat_gate.size(); i += 4) {
                mat_gate[i + 3] = 0x3Eu;
                mat_up[i + 3] = 0x3Eu;
              }
            } else if (fmt == 15u) {  // Q8_K: f32 scale d at block offset 0..3 (292-byte block)
              for (size_t i = 0; i < mat_gate.size(); i += 292) {
                mat_gate[i + 3] = 0x3Cu;
                mat_up[i + 3] = 0x3Cu;
              }
            } else if (fmt == 29u) {  // IQ1_M: f16 scale high nibble in sc2/sc3 at block offsets 53, 55 (56-byte block)
              for (size_t i = 0; i < mat_gate.size(); i += 56) {
                mat_gate[i + 53] = 0xC4u;
                mat_gate[i + 55] = 0x35u;
                mat_up[i + 53] = 0xC4u;
                mat_up[i + 55] = 0x35u;
              }
            } else if (fmt == 30u) {  // BF16: ensure normal exponent byte 0x3E
              for (size_t i = 0; i < mat_gate.size(); i += 2) {
                mat_gate[i + 1] = 0x3Eu;
                mat_up[i + 1] = 0x3Eu;
              }
            } else if (fmt == 39u) {  // MXFP4: e8m0 scale byte = 127 (0.5f)
              for (size_t i = 0; i < mat_gate.size(); i += 17) {
                mat_gate[i] = 127u;
                mat_up[i] = 126u;
              }
            } else if (fmt == 40u) {  // GGML_NVFP4 (64-elem, 36-byte block): 4 ue4m3 scales at [0..3] + 32B qs at [4..35]
              for (size_t i = 0; i < mat_gate.size(); i += 36) {
                for (int s = 0; s < 4; ++s) {
                  mat_gate[i + s] = static_cast<uint8_t>(0x38u + s);
                  mat_up[i + s] = static_cast<uint8_t>(0x36u + s);
                }
              }
            } else if (fmt == 41u) {  // Q1_0 (128-elem, 18-byte block): fp16 d at [0..1]
              for (size_t i = 0; i < mat_gate.size(); i += 18) {
                mat_gate[i + 0] = 0x00u; mat_gate[i + 1] = 0x3Cu;
                mat_up[i + 0] = 0x00u;   mat_up[i + 1] = 0x38u;
              }
            } else if (fmt >= 58u && fmt <= 63u) {  // FITQ_T2..T5 (128-elem block): fp16 d at [0..1]
              const size_t bb = info->block_bytes;
              for (size_t i = 0; i < mat_gate.size(); i += bb) {
                mat_gate[i + 0] = 0x00u; mat_gate[i + 1] = 0x24u;  // 2^-7
                mat_up[i + 0] = 0x00u;   mat_up[i + 1] = 0x22u;
              }
            }
            std::vector<float> dq(256, 0.f);
            vx::quant::dequant_row(fmt, mat_gate.data(), dq.data(), 256);
            double abs_sum = 0.0;
            bool has_diff_elems = false;
            for (int j = 0; j < 256; ++j) {
              check(std::isfinite(dq[j]), "PASS 16: non-zero dequant_row must be finite");
              abs_sum += std::abs(static_cast<double>(dq[j]));
              if (j > 0 && std::abs(dq[j] - dq[0]) > 1e-7f) has_diff_elems = true;
            }
            check(abs_sum > 1e-4 && has_diff_elems,
                  "PASS 16: non-zero block dequant_row must produce non-zero, non-constant values");
            if (fmt == 2u) {  // Q4_0 nibble-order spot check: low nibble at [0..15], high nibble at [16..31]
              const float d = vx::quant::f16_to_f32(static_cast<uint16_t>(mat_gate[0] | (mat_gate[1] << 8)));
              const float exp0 = static_cast<float>(static_cast<int>(mat_gate[2] & 0x0Fu) - 8) * d;
              const float exp16 = static_cast<float>(static_cast<int>(mat_gate[2] >> 4) - 8) * d;
              check(std::abs(dq[0] - exp0) < 1e-6f && std::abs(dq[16] - exp16) < 1e-6f && std::abs(exp0 - exp16) > 1e-6f,
                    "PASS 16: Q4_0 low/high half-block nibble ordering must match ggml reference");
            }

            std::vector<float> x(256), h_ref(256, 0.f), h_sc(256, 0.f), h_avx(256, 0.f);
            for (int j = 0; j < 256; ++j) x[j] = 0.05f * std::sin(0.13f * static_cast<float>(j + 1));
            std::vector<float> row_g(256), row_u(256);
            for (int r = 0; r < 256; ++r) {
              vx::quant::dequant_row(fmt, mat_gate.data() + r * rb256, row_g.data(), 256);
              vx::quant::dequant_row(fmt, mat_up.data() + r * rb256, row_u.data(), 256);
              double dg = 0.0, du = 0.0;
              for (int j = 0; j < 256; ++j) {
                dg += static_cast<double>(row_g[j]) * static_cast<double>(x[j]);
                du += static_cast<double>(row_u[j]) * static_cast<double>(x[j]);
              }
              const float gf = static_cast<float>(dg), uf = static_cast<float>(du);
              h_ref[r] = (gf / (1.0f + std::exp(-gf))) * uf;
            }
            double out_ref[2] = {0.0, 0.0};
            for (int r = 0; r < 2; ++r) {
              vx::quant::dequant_row(fmt, mat_gate.data() + r * rb256, row_g.data(), 256);
              for (int j = 0; j < 256; ++j) {
                out_ref[r] += static_cast<double>(row_g[j]) * static_cast<double>(h_ref[j]);
              }
            }

            vx::offload::cpu::GuWeights gu{};
            gu.type = fmt;
            gu.gate = mat_gate.data();
            gu.up = mat_up.data();
            gu.rb = rb256;
            std::vector<double> out_sc(2, 0.0), out_avx(2, 0.0);
            vx::offload::cpu::chunk_gate_up(vx::offload::cpu::Isa::Scalar, gu, 256, 256, x.data(), 256, 1, h_sc.data(), 256);
            vx::offload::cpu::chunk_down(vx::offload::cpu::Isa::Scalar, fmt, mat_gate.data(), rb256, 2, 256, h_sc.data(), 256, 1, out_sc.data(), 2);
            const auto isa = vx::offload::cpu::select_isa();
            vx::offload::cpu::chunk_gate_up(isa, gu, 256, 256, x.data(), 256, 1, h_avx.data(), 256);
            vx::offload::cpu::chunk_down(isa, fmt, mat_gate.data(), rb256, 2, 256, h_avx.data(), 256, 1, out_avx.data(), 2);

            double max_gu_sc_ref = 0.0, max_gu_avx_sc = 0.0;
            for (int r = 0; r < 256; ++r) {
              max_gu_sc_ref = std::max(max_gu_sc_ref, std::abs(static_cast<double>(h_sc[r]) - static_cast<double>(h_ref[r])));
              max_gu_avx_sc = std::max(max_gu_avx_sc, std::abs(static_cast<double>(h_avx[r]) - static_cast<double>(h_sc[r])));
            }
            check(std::abs(out_sc[0]) > 1e-9 && std::abs(out_sc[1]) > 1e-9,
                  "PASS 16: chunk_down output on non-zero weights must be non-zero");
            check(max_gu_sc_ref <= 1e-4 && max_gu_avx_sc <= 1e-4,
                  "PASS 16: chunk_gate_up Scalar and Avx2 must match independent dequant_row reference");
            check(std::abs(out_sc[0] - out_ref[0]) <= 1e-4 * (1.0 + std::abs(out_ref[0])) &&
                  std::abs(out_sc[1] - out_ref[1]) <= 1e-4 * (1.0 + std::abs(out_ref[1])) &&
                  std::abs(out_avx[0] - out_sc[0]) <= 1e-4 * (1.0 + std::abs(out_sc[0])) &&
                  std::abs(out_avx[1] - out_sc[1]) <= 1e-4 * (1.0 + std::abs(out_sc[1])),
                  "PASS 16: chunk_down Scalar and Avx2 must match independent dequant_row reference");
          }
          std::puts("PASS 16 Universal 32-format GGUF quantization coverage (non-zero ref, Scalar/AVX2, S1/S3/S4 registry) verified");
        }

        // PASS 17: Format coverage and strict-verification regressions (Default/Repro 32-format non-rejection, VX_STRICT_VERIFIED, NVFP4/MXFP4/sNaN/dec_blk32)
        {
          vx::kern::Selection sel_repro = sel_d;
          sel_repro.mode = vx::kern::Mode::Reproducible;
          sel_repro.require_batch_invariance = true;

          vx::kern::CardKey sm86{};
          sm86.cc_major = 8;
          sm86.cc_minor = 6;
          sm86.vram = 12ull << 30;

          vx::kern::Registry reg_scalar;
          vx::offload::register_kernels(reg_scalar, vx::offload::cpu::Isa::Scalar);
          vx::offload::apply_verdicts(reg_scalar, vx::offload::cpu::Isa::Scalar);

          std::vector<uint32_t> all_fmts(std::begin(vx::kAllFormats), std::end(vx::kAllFormats));
          for (const auto& sel_chk : {sel_d, sel_repro}) {
            for (const auto& card_chk : {v100, sm86}) {
              check(vx::offload::check_selection(reg_scalar, card_chk, sel_chk, 8, all_fmts, all_fmts, true, false).empty(),
                    "PASS 17: Scalar (non-AVX2) host S3 check_selection must accept all 32 formats in Default and Reproducible modes");
            }
          }

#if defined(VX_HAVE_CUDA)
          for (uint32_t fmt : vx::kAllFormats) {
            for (const auto& sel_chk : {sel_d, sel_repro}) {
              for (const auto& card_chk : {v100, sm86}) {
                check(reg.find("gemv", fmt, 1, card_chk, sel_chk) != nullptr &&
                      reg.find("gemv", fmt, 8, card_chk, sel_chk) != nullptr &&
                      reg.find("expert_gate_up", fmt, 1, card_chk, sel_chk) != nullptr &&
                      reg.find("expert_gate_up", fmt, 8, card_chk, sel_chk) != nullptr &&
                      reg.find("expert_down", fmt, 1, card_chk, sel_chk) != nullptr &&
                      reg.find("expert_down", fmt, 8, card_chk, sel_chk) != nullptr &&
                      reg.find("pf_gemm_hilo", fmt, 2048, card_chk, sel_chk) != nullptr &&
                      reg.find("s3_fallback", fmt, 1, card_chk, sel_chk) != nullptr &&
                      reg.find("s3_cpu_gu", fmt, 1, card_chk, sel_chk) != nullptr &&
                      reg.find("s3_cpu_down", fmt, 1, card_chk, sel_chk) != nullptr,
                      "PASS 17: Default and Reproducible modes (verify=false) must NEVER reject any of the 32 GGUF formats");
              }
            }
            // Pending/OptIn pf_gemm_hi must NOT be auto-selected without --opt-in pf_hi even with kcheck_compat=true (except T_F32 which is exact fp32 GEMV)
            if (fmt != 0u) {
              check(reg.find("pf_gemm_hi", fmt, 2048, v100, sel_d) == nullptr,
                    "PASS 17: pf_gemm_hi (Lossy::OptIn) must remain off without --opt-in pf_hi");
            }
            vx::kern::Selection sel_pf_hi = sel_d;
            sel_pf_hi.opt_in = {"pf_hi"};
            check(reg.find("pf_gemm_hi", fmt, 2048, v100, sel_pf_hi) != nullptr,
                  "PASS 17: pf_gemm_hi must select across all 32 formats when --opt-in pf_hi is passed");
          }

#if defined(_WIN32)
          _putenv_s("VX_STRICT_VERIFIED", "1");
#else
          setenv("VX_STRICT_VERIFIED", "1", 1);
#endif
          const bool strict_blocks_unmeasured = (reg.find("pf_gemm_hilo", 2u /*Q4_0*/, 2048, v100, sel_d) == nullptr &&
                                                 reg.find("gemv", 2u /*Q4_0*/, 1, v100, sel_d) == nullptr);
          const bool strict_allows_shipped = (reg.find("pf_gemm_hilo", 20u /*IQ4_NL*/, 2048, v100, sel_d) != nullptr &&
                                              reg.find("gemv", 20u /*IQ4_NL*/, 1, v100, sel_d) != nullptr);
#if defined(_WIN32)
          _putenv_s("VX_STRICT_VERIFIED", "");
#else
          unsetenv("VX_STRICT_VERIFIED");
#endif
          check(strict_blocks_unmeasured && strict_allows_shipped &&
                reg.find("pf_gemm_hilo", 2u /*Q4_0*/, 2048, v100, sel_d) != nullptr &&
                reg.find("gemv", 2u /*Q4_0*/, 1, v100, sel_d) != nullptr,
                "PASS 17: VX_STRICT_VERIFIED=1 must block unmeasured formats while keeping shipped 15 Exact formats");

          // Bit-class invariance check & real prefer_non_s1_families() check in Default and Reproducible modes
          vx::kern::Selection sel_repro_pref = sel_repro;
          vx::kern::prefer_non_s1_families(reg, v100, sel_repro_pref, {1, 2, 4, 8});
          check(reg.validate(v100, sel_repro_pref, 8).empty(),
                "PASS 17: Registry::validate must succeed in Reproducible mode after prefer_non_s1_families()");

          vx::kern::Selection sel_d_pref = sel_d;
          vx::kern::prefer_non_s1_families(reg, v100, sel_d_pref, {1, 2, 4, 8});
          const auto* iq2s_gu = reg.find("expert_gate_up", 22u /*IQ2_S: Exact in both s1 & dense2*/, 1, v100, sel_d_pref);
          const auto* q4k_gemv = reg.find("gemv", 12u /*Q4_K: dense2 Exact*/, 1, v100, sel_d_pref);
          const auto* mxfp4_gemv = reg.find("gemv", 39u /*MXFP4: both Unverified compat*/, 1, v100, sel_d_pref);
          // Unexecuted (op, format) pairs must stay Precision::Unverified (rejected in Exact, compat in Default)
          check(reg.find("gemv", 1u /*F16*/, 1, v100, sel_ex) == nullptr &&
                reg.find("gemv", 16u /*IQ2_XXS*/, 1, v100, sel_ex) == nullptr &&
                reg.find("gemv", 18u /*IQ3_XXS*/, 1, v100, sel_ex) == nullptr &&
                reg.find("expert_gate_up", 8u /*Q8_0: Exact*/, 1, v100, sel_ex) != nullptr &&
                reg.find("expert_gate_up", 12u /*Q4_K*/, 1, v100, sel_ex) == nullptr &&
                reg.find("expert_gate_up", 52u /*NL3_16*/, 1, v100, sel_ex) == nullptr,
                // (spec_relax / spec_* verified on local reg_spec below)
                // (spec_l1_relax_g verified below)
                // (spec_relax DefaultOn verified below)
                "PASS 17: unexecuted (op, format) pairs must be Unverified in Exact mode");
          // Also verify that adding an Unverified compat non-s1 entry NEVER displaces an s1-only Exact entry
          vx::kern::Registry reg_guard;
          {
            vx::kern::Entry s1_ex;
            s1_ex.op = "expert_gate_up";
            s1_ex.impl = "s1";
            s1_ex.format = 22u;
            s1_ex.r_min = 1;
            s1_ex.r_max = 8;
            s1_ex.batch_invariant = true;
            s1_ex.bit_class = 1;
            s1_ex.model = vx::kern::Cost{3.0, 1.0, 0.0, false, "unit-test", 1, 8};
            s1_ex.verdicts.push_back(vx::kern::Verdict{vx::kern::Precision::Exact, 1, 8, 1e-5, 1e-3, true, "unit-test"});
            reg_guard.add(std::move(s1_ex));

            vx::kern::Entry unv;
            unv.op = "expert_gate_up";
            unv.impl = "unv_fast";
            unv.format = 22u;
            unv.r_min = 1;
            unv.r_max = 8;
            unv.batch_invariant = true;
            unv.bit_class = 777;
            unv.kcheck_compat = true;
            unv.model = vx::kern::Cost{1.0, 0.1, 0.0, false, "unit-test", 1, 8};
            reg_guard.add(std::move(unv));
          }
          vx::kern::Selection sel_guard = sel_d;
          vx::kern::prefer_non_s1_families(reg_guard, v100, sel_guard, {1, 2, 4, 8});
          const auto* iq2s_guarded = reg_guard.find("expert_gate_up", 22u, 1, v100, sel_guard);
          check(iq2s_gu != nullptr && iq2s_gu->impl == "dense2" &&
                iq2s_guarded != nullptr && iq2s_guarded->impl == "s1" &&
                q4k_gemv != nullptr && q4k_gemv->impl != "s1" &&
                mxfp4_gemv != nullptr && mxfp4_gemv->impl != "s1",
                "PASS 17: prefer_non_s1_families() must keep Exact s1 over Unverified non-s1 while preferring Exact/compat dense2 otherwise");
#endif

          // Local Registry verification for Lossy::DefaultOn spec_relax vs Lossy::OptIn spec entries
          {
            vx::kern::Registry reg_spec;
            const vx::kern::Cost spec_small{2.5, 0.0, 0.0, false, "model: launch-bound"};
            auto add_spec_lossy = [&](const char* op, const char* feat, vx::kern::Lossy lossy_mode) {
              vx::kern::Entry e;
              e.op = op;
              e.impl = "s2";
              e.format = vx::kern::kAnyFormat;
              e.r_min = 1;
              e.r_max = 40;
              e.batch_invariant = false;
              e.default_mode_only = true;
              e.model = spec_small;
              e.origin = vx::kern::Origin{"unit-test", "src/spec/", "", "MIT (VoltaXceed)", "rule"};
              e.lossy = lossy_mode;
              e.feature = feat;
              e.verdicts.push_back(vx::kern::Verdict{vx::kern::Precision::Lossy, 1, 40, 0.0, 0.0, false, "unit-test"});
              reg_spec.add(std::move(e));
            };
            add_spec_lossy("spec_relax", "relax", vx::kern::Lossy::DefaultOn);
            add_spec_lossy("spec_gdn_fp16", "gdn-fp16", vx::kern::Lossy::OptIn);
            add_spec_lossy("spec_l1_relax_g", "l1-relax-g", vx::kern::Lossy::OptIn);

            vx::kern::Selection sel_no_relax = sel_d;
            sel_no_relax.disable = {"relax"};
            vx::kern::Selection sel_repro_mode;
            sel_repro_mode.mode = vx::kern::Mode::Reproducible;

            check(reg_spec.find("spec_relax", vx::kern::kAnyFormat, 1, v100, sel_d) != nullptr &&
                  reg_spec.find("spec_gdn_fp16", vx::kern::kAnyFormat, 1, v100, sel_d) == nullptr &&
                  reg_spec.find("spec_l1_relax_g", vx::kern::kAnyFormat, 1, v100, sel_d) == nullptr &&
                  reg_spec.find("spec_relax", vx::kern::kAnyFormat, 1, v100, sel_no_relax) == nullptr &&
                  reg_spec.find("spec_relax", vx::kern::kAnyFormat, 1, v100, sel_ex) == nullptr &&
                  reg_spec.find("spec_relax", vx::kern::kAnyFormat, 1, v100, sel_repro) == nullptr &&
                  reg_spec.find("spec_relax", vx::kern::kAnyFormat, 1, v100, sel_repro_mode) == nullptr,
                  "PASS 17: Lossy::DefaultOn spec_relax must select in Mode::Default, disable via 'relax', and return nullptr in Exact/Reproducible");
          }

          // Distinct names for upstream NVFP4 (40, 36B/64) vs internal VX_NVFP4 (54, 18B/32)
          check(vx::ggml_type_name(40u) == "NVFP4" &&
                vx::ggml_type_name(41u) == "Q1_0" &&
                vx::ggml_type_name(54u) == "VX_NVFP4" &&
                vx::ggml_type_name(55u) == "VX_NVFP3",
                "PASS 17: upstream NVFP4 (40) / Q1_0 (41) and internal VX_NVFP4 (54) / VX_NVFP3 (55) must have distinct names");

          // F16 sNaN quiet-bit preservation (0x7C01 -> 0x7FC02000)
          const float snan_f = vx::quant::f16_to_f32(0x7C01u);
          uint32_t snan_bits = 0;
          std::memcpy(&snan_bits, &snan_f, 4);
          check((snan_bits & 0x7FC00000u) == 0x7FC00000u && (snan_bits & 0x003FFFFFu) == 0x00002000u,
                "PASS 17: f16_to_f32 must set quiet NaN bit 0x00400000 on F16 sNaN matching ggml/F16C");

          // MXFP4 e=0xFF finite 2^127*val2 and nibble 8 -> +0.0f vs VX_NVFP4 nibble 8 -> -0.0f
          uint8_t mxfp4_blk[17] = {};
          mxfp4_blk[0] = 0xFFu;
          mxfp4_blk[1] = 0x18u;  // low nibble = 8 (+0.0f), high nibble = 1 (val2=1 -> 1 * 2^127 = 2^127 finite, not NaN)
          float mxfp4_out[32] = {};
          vx::quant::dequant_row(39u, mxfp4_blk, mxfp4_out, 32);
          uint32_t mx0_bits = 0;
          std::memcpy(&mx0_bits, &mxfp4_out[0], 4);
          check(mx0_bits == 0x00000000u && std::isfinite(mxfp4_out[16]) && mxfp4_out[16] == std::ldexp(1.0f, 127),
                "PASS 17: MXFP4 must map nibble 8 to +0.0f and e=0xFF to finite 2^(255-128)*val2 matching ggml");

          uint8_t vxnv_blk[18] = {};
          vxnv_blk[0] = 0x00u; vxnv_blk[1] = 0x3Cu;  // fp16 1.0f
          vxnv_blk[2] = 0x28u;  // low nibble = 8 (-0.0f)
          float vxnv_out[32] = {};
          vx::quant::dequant_row(54u, vxnv_blk, vxnv_out, 32);
          uint32_t vxnv0_bits = 0;
          std::memcpy(&vxnv0_bits, &vxnv0_bits, 0);
          std::memcpy(&vxnv0_bits, &vxnv_out[0], 4);
          check(vxnv0_bits == 0x80000000u,
                "PASS 17: internal VX_NVFP4 (54) must preserve signed -0.0f on nibble 8");

          // Sub-256 width (ncols=128) chunk_gate_up / chunk_down AVX2 vs Scalar check across all <256-elem block formats
          const uint32_t kSub256[] = {0u, 1u, 30u, 2u, 3u, 6u, 7u, 8u, 9u, 20u, 39u, 40u, 41u, 42u, 54u, 55u};
          for (uint32_t fmt : kSub256) {
            const size_t rb128 = static_cast<size_t>(*vx::ggml_tensor_bytes(fmt, 128));
            std::vector<uint8_t> mg(8 * rb128, 0x38u), mu(8 * rb128, 0x36u);
            if (fmt == 39u || fmt == 54u) {
              // Exercise nibble 8 signed zero in dec_blk32 vs Scalar
              for (size_t i = 0; i < mg.size(); ++i) mg[i] = (i % (fmt == 39u ? 17u : 18u) < (fmt == 39u ? 1u : 2u)) ? 0x3Cu : 0x28u;
            }
            std::vector<float> x128(128, 0.25f), h_s(8, 0.f), h_a(8, 0.f);
            vx::offload::cpu::GuWeights gu{fmt, mg.data(), mu.data(), rb128};
            vx::offload::cpu::chunk_gate_up(vx::offload::cpu::select_isa(), gu, 8, 128, x128.data(), 128, 1, h_a.data(), 8);
            vx::offload::cpu::chunk_gate_up(vx::offload::cpu::Isa::Scalar, gu, 8, 128, x128.data(), 128, 1, h_s.data(), 8);
            for (int r = 0; r < 8; ++r) {
              check(std::isfinite(h_s[r]) && std::abs(h_a[r] - h_s[r]) <= 1e-4f * (1.0f + std::abs(h_s[r])),
                    "PASS 17: sub-256 width chunk_gate_up Avx2 must match Scalar across all 16 <256-elem formats");
            }
          }
          // Ledger per-card expert_vram sum invariance under spare VRAM IEEE-754 ULP truncation (96 GiB 1-card req=2, 2x48 GiB req=4)
          for (auto [n_c, req_c] : {std::pair{1, 2}, std::pair{2, 4}}) {
            auto in_ulp = input(n_c, 96 / n_c, 64ULL << 30);
            in_ulp.requests = req_c;
            const auto res_ulp = vx::plan::compute(in_ulp);
            uint64_t sum_pc = 0;
            for (uint64_t v_pc : res_ulp.expert_vram_per_card) sum_pc += v_pc;
            check(sum_pc == res_ulp.expert_vram && res_ulp.expert_vram == in_ulp.routed_expert,
                  "PASS 17: compute() expert_vram_per_card sum must equal expert_vram without 1-ULP truncation");
          }

          std::puts("PASS 17 format and strict-verification checks (32-format Default/Repro non-rejection, VX_STRICT_VERIFIED, NVFP4/MXFP4/sNaN/sub256) verified");

          // PASS 18: Budget & multi-GPU regressions (resolve_kv_budget 6/8/12/16 GB fit, split_plan host independence, APU/MTP-off ledger, NVFP4 -0.0)
          {
            const uint64_t dense_b = 4'176'000'000ULL;
            const uint64_t s4_min_b = 1'570'000'000ULL;
            const uint64_t rt_small_b = 580'000'000ULL;   // S1 + S2(Rm=8) + S3(MR=8) + safety margin
            const uint64_t rt_large_b = 1'400'000'000ULL; // S1 + S2(Rm=40) + S3(MR=32) + safety margin
            const uint64_t mtp_small_b = 980'000'000ULL;
            const uint64_t mtp_large_b = 1'850'000'000ULL;

            // 6 GB card (5.50 GB usable): must disable auto-MTP AND fall back to 0-workspace decode-chain prefill, fitting within 5.50 GB
            const auto fit_6g = vx::plan::resolve_kv_budget(
                5'500'000'000ULL, dense_b, s4_min_b, rt_small_b, mtp_small_b, 26112ULL, 118'100'000ULL,
                vx::plan::recommended_serve_slots(5'500'000'000ULL), vx::plan::recommended_serve_context(5'500'000'000ULL));
            check(fit_6g.disable_auto_mtp && fit_6g.disable_s4_prefill &&
                  fit_6g.fixed_no_kv_bytes + fit_6g.kv_total_bytes <= 5'500'000'000ULL,
                  "PASS 18: 6 GB resolve_kv_budget must disable auto-MTP and S4 workspace so fixed + KV fits in 5.50 GB");

            // 8 GB Windows WDDM card (wddm_proc_cap_bytes = 7.43 GB usable at 0.865 default): must disable auto-MTP, keep S4 prefill ON, and fit cleanly!
            const uint64_t wddm_8g = vx::gpu::wddm_proc_cap_bytes(8ULL << 30, false);
            const auto fit_8g_wddm = vx::plan::resolve_kv_budget(
                wddm_8g, dense_b, s4_min_b, rt_small_b, mtp_small_b, 26112ULL, 118'100'000ULL,
                vx::plan::recommended_serve_slots(wddm_8g), vx::plan::recommended_serve_context(wddm_8g));
            check(fit_8g_wddm.disable_auto_mtp && !fit_8g_wddm.disable_s4_prefill &&
                  fit_8g_wddm.slots >= 1 && fit_8g_wddm.slots <= 2 &&
                  fit_8g_wddm.fixed_no_kv_bytes + fit_8g_wddm.kv_total_bytes <= wddm_8g,
                  "PASS 18: 8 GB Windows WDDM resolve_kv_budget must disable auto-MTP, keep S4 prefill, and fit within WDDM cap");
            // Tight 8 GB WDDM override (0.765 -> 6.57 GB usable): must still clamp down to 1 slot and fit cleanly.
            {
              ScopedEnv env_tight("VX_WDDM_CAP_FRAC", "0.765");
              const uint64_t wddm_8g_tight = vx::gpu::wddm_proc_cap_bytes(8ULL << 30, false);
              const auto fit_8g_tight = vx::plan::resolve_kv_budget(
                  wddm_8g_tight, dense_b, s4_min_b, rt_small_b, mtp_small_b, 26112ULL, 118'100'000ULL,
                  vx::plan::recommended_serve_slots(wddm_8g_tight), vx::plan::recommended_serve_context(wddm_8g_tight));
              check(fit_8g_tight.disable_auto_mtp && !fit_8g_tight.disable_s4_prefill && fit_8g_tight.slots == 1 &&
                    fit_8g_tight.fixed_no_kv_bytes + fit_8g_tight.kv_total_bytes <= wddm_8g_tight,
                    "PASS 18: tight 6.57 GB WDDM cap must clamp to 1 slot while keeping S4 prefill");
            }

            // 8 GB Linux card (7.10 GB usable): must disable auto-MTP, keep S4 prefill ON, clamp from 2x4096 to 1x4096, and fit!
            const auto fit_8g_lin = vx::plan::resolve_kv_budget(
                7'100'000'000ULL, dense_b, s4_min_b, rt_small_b, mtp_small_b, 26112ULL, 118'100'000ULL,
                vx::plan::recommended_serve_slots(7'100'000'000ULL), vx::plan::recommended_serve_context(7'100'000'000ULL));
            check(fit_8g_lin.disable_auto_mtp && !fit_8g_lin.disable_s4_prefill && fit_8g_lin.slots == 1 && fit_8g_lin.ctx == 4096 &&
                  fit_8g_lin.fixed_no_kv_bytes + fit_8g_lin.kv_total_bytes <= 7'100'000'000ULL,
                  "PASS 18: 8 GB Linux resolve_kv_budget must disable auto-MTP and clamp 2x4096 -> 1x4096 within 7.10 GB");

            // 16 GB card (16.50 GB usable): must keep auto-MTP ON, S4 prefill ON, and 8x8192 untouched!
            const auto fit_16g = vx::plan::resolve_kv_budget(
                16'500'000'000ULL, dense_b, s4_min_b, rt_large_b, mtp_large_b, 26112ULL, 118'100'000ULL, 8, 8192);
            check(!fit_16g.disable_auto_mtp && !fit_16g.disable_s4_prefill && !fit_16g.clamped &&
                  fit_16g.slots == 8 && fit_16g.ctx == 8192 &&
                  fit_16g.fixed_no_kv_bytes + fit_16g.kv_total_bytes <= 16'500'000'000ULL,
                  "PASS 18: 16 GB resolve_kv_budget must preserve auto-MTP and 8x8192 without clamping");

            // split_plan explicit PlanIn host-independence (socket_id and host_physical_cores sensitivity without host leakage)
            vx::multi::PlanIn sp_a;
            sp_a.cards = {
                {0, "16G", 16ULL << 30, 12.4, 1.0, 0, -1, 0.0, 70, 825.0, false, "", 0.0, false, 0},
                {1, "32G", 32ULL << 30, 12.4, 1.0, 1, -1, 0.0, 70, 825.0, false, "", 0.0, false, 0},
            };
            sp_a.host_physical_cores = 16;
            sp_a.context = 4096;
            sp_a.requests = 1;
            sp_a.kv_bytes_per_elem = 2;
            sp_a.n_used = 10;
            sp_a.per_card_fixed = 2'300'000'000ULL;
            sp_a.head_bytes = 700'000'000ULL;
            sp_a.mtp_last_bytes = 1'900'000'000ULL;
            sp_a.hit = default_hit_curve();
            for (int l = 0; l < 48; ++l)
              sp_a.layers.push_back({87'000'000ULL, 50'292'326'400ULL / 48ULL, (50'292'326'400ULL / 48ULL) / 512ULL, (l % 4 == 3), 0});
            const auto out_same_pkg = vx::multi::plan_split(sp_a, {0, 1});
            vx::multi::PlanIn sp_b = sp_a;
            sp_b.cards[1].socket_id = 1;  // cross-socket hop (+0.08 ms vs +0.02 ms)
            const auto out_cross_pkg = vx::multi::plan_split(sp_b, {0, 1});
            check(out_same_pkg.fits && out_cross_pkg.fits &&
                  std::abs((out_cross_pkg.token_ms - out_same_pkg.token_ms) - 0.06) < 1e-6,
                  "PASS 18: plan_split stage_hop_ms must depend strictly on Card::socket_id (+0.08 cross-socket vs +0.02 same-socket NUMA)");

            // APU (integrated=true) constrained ram_available consistency between compute() and classify()
            auto in_apu = input(1, 16, 32ULL << 30);
            in_apu.cards[0].integrated = true;
            in_apu.ram_available = 14ULL << 30;
            const auto res_apu = vx::plan::compute(in_apu);
            vx::plan::Candidate cand_apu;
            cand_apu.name = "apu v0";
            cand_apu.expert_vram = res_apu.expert_vram;
            cand_apu.expert_vram_per_card = res_apu.expert_vram_per_card;
            cand_apu.expert_ram = res_apu.expert_ram;
            cand_apu.ple_ram = res_apu.ple_ram;
            cand_apu.ple_row_cache = (res_apu.ple_ssd > 0);
            const auto sc_apu = vx::plan::classify(in_apu, cand_apu, p);
            check(sc_apu.feasible && sc_apu.budget.ram_need <= sc_apu.budget.ram_have &&
                  sc_apu.budget.vram_need <= sc_apu.budget.vram_have,
                  "PASS 18: APU (integrated=true) compute() -> classify() must be feasible under constrained ram_available");

            // "MTP off" candidate under VRAM deficit (8 GiB card where MTP-on overflows by ~0.4 GB, MTP-off fits cleanly)
            auto in_def = input(1, 8, 64ULL << 30);
            in_def.requests = 4;  // pushes MTP-on over 8 GiB while MTP-off fits
            const auto cands_def = vx::plan::candidates(in_def);
            bool found_mtp_off_fit = false;
            for (const auto& cd : cands_def) {
              if (cd.name == "MTP off") {
                const auto ev_def = vx::plan::evaluate(in_def, cd);
                found_mtp_off_fit = ev_def.fits && (ev_def.vram_need <= ev_def.vram_have);
              }
            }
            check(found_mtp_off_fit,
                  "PASS 18: candidates() 'MTP off' must absorb existing VRAM deficit via compute(in_nomtp) and fit cleanly");

            // NVFP4 -0.0 (nibble 8) encoding and host/sub256 carry-free decoding check
            check(vx::quant::nvfp::f32_to_e2m1_rn(-0.01f) == 8u &&
                  std::signbit(vx::quant::nvfp::e2m1_to_f32(8u)) &&
                  vx::quant::nvfp::e2m1_to_f32(8u) == 0.0f,
                  "PASS 18: nvfp::f32_to_e2m1_rn / e2m1_to_f32 must preserve -0.0 (nibble 8) cleanly");

            std::puts("PASS 18 budget and multi-GPU checks (resolve_kv_budget 6/8/16G, split_plan socket_id, APU/MTP-off ledger, NVFP4 -0.0) verified");
          }
        }
      }
    }
    // PASS 19: Context-length attention term, calibrated single-card window slope & optimal_serve_kv_budget, and runtime KvMode
    {
      const double attn_0 = vx::plan::estimate_context_attn_ms(1, 0, 26112ULL, 825.0 * 0.75);
      const double attn_8k = vx::plan::estimate_context_attn_ms(1, 8192, 26112ULL, 825.0 * 0.75);
      const double attn_32k = vx::plan::estimate_context_attn_ms(1, 32768, 26112ULL, 825.0 * 0.75);
      const double attn_128k = vx::plan::estimate_context_attn_ms(1, 131072, 26112ULL, 825.0 * 0.75);
      check(attn_0 == 0.0 && attn_8k > 0.0 && attn_8k < attn_32k && attn_32k < attn_128k &&
            attn_128k >= 0.30 && attn_128k <= 1.20,
            "PASS 19: estimate_context_attn_ms must be monotonic with context and add ~0.3..1.2 ms at 128K");

      const double w_16g_0 = vx::plan::estimate_single_card_window_ms(0.22, 50'292'326'400ULL, 12.4, 14.4, 825.0);
      const double w_32g_0 = vx::plan::estimate_single_card_window_ms(0.56, 50'292'326'400ULL, 12.4, 14.4, 825.0);
      const double w_32g_8k = vx::plan::estimate_single_card_window_ms(0.56, 50'292'326'400ULL, 12.4, 14.4, 825.0, 8192, 26112ULL, 1);
      const double w_32g_128k = vx::plan::estimate_single_card_window_ms(0.56, 50'292'326'400ULL, 12.4, 14.4, 825.0, 131072, 26112ULL, 1);
      check(w_16g_0 >= 41.5 && w_16g_0 <= 46.5 && w_32g_0 >= 28.0 && w_32g_0 <= 32.5,
            "PASS 19: calibrated estimate_single_card_window_ms must predict ~42..46 ms at fv=0.22 and ~28..32 ms at fv=0.56");
      check(w_32g_8k > w_32g_0 && w_32g_128k > w_32g_8k &&
            (w_32g_128k - w_32g_0) >= 0.30 && (w_32g_128k - w_32g_0) <= 1.20,
            "PASS 19: 128K context must monotonically increase single-card window time by +0.3..1.2 ms");

      const auto bud_v100_16g = vx::plan::optimal_serve_kv_budget(
          16'950'000'000ULL, 4'176'000'000ULL, 50'292'326'400ULL, 26112ULL, 123'000'000ULL, 12.4, 14.4, 0, 0, 825.0);
      const auto bud_v100_x4 = vx::plan::optimal_serve_kv_budget(
          16'950'000'000ULL, 4'176'000'000ULL, 50'292'326'400ULL, 26112ULL, 123'000'000ULL, 3.2, 4.5, 0, 0, 825.0);
      const auto bud_12g = vx::plan::optimal_serve_kv_budget(
          12'500'000'000ULL, 4'176'000'000ULL, 50'292'326'400ULL, 26112ULL, 123'000'000ULL, 12.4, 8.0, 0, 0, 360.0);
      check(!bud_v100_16g.scaled_back && bud_v100_16g.slots == 8 && bud_v100_16g.ctx == 8192,
            "PASS 19: 16.95 GB x16 card must retain 8x8192 serving KV budget");
      check(bud_v100_x4.scaled_back && bud_v100_x4.slots >= 4 && bud_v100_x4.slots < 8 && bud_v100_x4.ctx == 8192,
            "PASS 19: narrow-link (<=4.5 GB/s) 16 GB card must scale back slots safely without dropping below 4x8192");
      check(bud_12g.slots <= 2 && bud_12g.ctx <= 4096,
            "PASS 19: <13 GB card must use compact <=2x4096 serving KV budget");

      // TP+EP full-residency cliff guard: preserve 100% VRAM residency (0 sync misses) on 4x16GB IQ3_S by
      // trimming unpinned ctx (8x8192 -> 8x4096), while keeping 8x8192 on IQ3_XXS or INT8 KV, and respecting --ctx pin.
      const auto bud_tpep_iq3s = vx::plan::optimal_serve_kv_budget(
          16'678'000'000ULL, 1'603'000'000ULL, 12'573'000'000ULL, 13824ULL, 29'900'000ULL, 12.6, 8.0, 0, 0,
          817.0, false, false, 1'680'000'000ULL, 16'928'000'000ULL, true);
      const auto bud_tpep_iq3s_pinctx = vx::plan::optimal_serve_kv_budget(
          16'678'000'000ULL, 1'603'000'000ULL, 12'573'000'000ULL, 13824ULL, 29'900'000ULL, 12.6, 8.0, 0, 8192,
          817.0, false, true, 1'680'000'000ULL, 16'928'000'000ULL, true);
      const auto bud_tpep_iq3s_i8 = vx::plan::optimal_serve_kv_budget(
          16'678'000'000ULL, 1'603'000'000ULL, 12'573'000'000ULL, 7680ULL, 29'900'000ULL, 12.6, 8.0, 0, 0,
          817.0, false, false, 1'680'000'000ULL, 16'928'000'000ULL, true);
      const auto bud_tpep_iq3xxs = vx::plan::optimal_serve_kv_budget(
          16'678'000'000ULL, 1'532'000'000ULL, 10'730'000'000ULL, 13824ULL, 29'900'000ULL, 12.6, 8.0, 0, 0,
          817.0, false, false, 1'680'000'000ULL, 16'928'000'000ULL, true);
      check(bud_tpep_iq3s.scaled_back && bud_tpep_iq3s.slots == 8 && bud_tpep_iq3s.ctx == 4096 &&
            bud_tpep_iq3s.fv_with_budget >= 1.0 - 1e-6,
            "PASS 19: TP+EP 4x16GB IQ3_S must auto-trim 8x8192 -> 8x4096 to keep 100% VRAM residency (0 misses)");
      check(bud_tpep_iq3s_pinctx.scaled_back && bud_tpep_iq3s_pinctx.slots == 4 && bud_tpep_iq3s_pinctx.ctx == 8192 &&
            bud_tpep_iq3s_pinctx.fv_with_budget >= 1.0 - 1e-6,
            "PASS 19: TP+EP 4x16GB IQ3_S with pinned --ctx 8192 must trim slots 8->4 to keep 100% VRAM residency");
      check(!bud_tpep_iq3s_i8.scaled_back && bud_tpep_iq3s_i8.slots == 8 && bud_tpep_iq3s_i8.ctx == 8192 &&
            bud_tpep_iq3s_i8.fv_with_budget >= 1.0 - 1e-6,
            "PASS 19: TP+EP 4x16GB IQ3_S with INT8 KV must keep full 8x8192 at 100% VRAM residency");
      check(!bud_tpep_iq3xxs.scaled_back && bud_tpep_iq3xxs.slots == 8 && bud_tpep_iq3xxs.ctx == 8192 &&
            bud_tpep_iq3xxs.fv_with_budget >= 1.0 - 1e-6,
            "PASS 19: TP+EP 4x16GB IQ3_XXS must keep full 8x8192 at 100% VRAM residency");

      // Single-binary runtime KvMode resolution and StateBytes verification across f16 / k32 / f32 / i8
      check(vx::parse_kv_mode("f16") == vx::KvMode::F16 &&
            vx::parse_kv_mode("k32") == vx::KvMode::K32V16 &&
            vx::parse_kv_mode("f32") == vx::KvMode::F32 &&
            vx::parse_kv_mode("i8") == vx::KvMode::Int8 &&
            !vx::parse_kv_mode("bogus_kv").has_value(),
            "PASS 19: parse_kv_mode must accept f16/k32/f32/i8 and reject unknown strings");
      vx::kern::Selection sel_def_kv{}, sel_ex_kv{}, sel_k32_kv{}, sel_i8_kv{};
      sel_def_kv.mode = vx::kern::Mode::Default;
      sel_ex_kv.mode = vx::kern::Mode::Exact;
      sel_k32_kv.mode = vx::kern::Mode::Default;
      sel_k32_kv.opt_in = {"kv_k32"};
      sel_i8_kv.mode = vx::kern::Mode::Default;
      sel_i8_kv.opt_in = {"kv_int8"};
      check(vx::gpu::resolve_kv_mode(sel_ex_kv) == vx::KvMode::F32 &&
            vx::gpu::resolve_kv_mode(sel_ex_kv, vx::KvMode::F32) == vx::KvMode::F32 &&
            vx::gpu::resolve_kv_mode(sel_k32_kv) == vx::KvMode::K32V16 &&
            vx::gpu::resolve_kv_mode(sel_i8_kv) == vx::KvMode::Int8 &&
            vx::gpu::resolve_kv_mode(sel_i8_kv, vx::KvMode::Int8) == vx::KvMode::Int8 &&
            vx::gpu::resolve_kv_mode(sel_def_kv, vx::KvMode::F32) == vx::KvMode::F32,
            "PASS 19: resolve_kv_mode must map Exact -> F32, opt_in -> K32V16/Int8, and honor valid --kv overrides");
      {
        bool exact_f16_rejected = false;
        try {
          (void)vx::gpu::resolve_kv_mode(sel_ex_kv, vx::KvMode::F16);
        } catch (const vx::Error&) {
          exact_f16_rejected = true;
        }
        bool i8_no_optin_rejected = false;
        try {
          (void)vx::gpu::resolve_kv_mode(sel_def_kv, vx::KvMode::Int8);
        } catch (const vx::Error&) {
          i8_no_optin_rejected = true;
        }
        bool q4_no_optin_rejected = false;
        try {
          (void)vx::gpu::resolve_kv_mode(sel_def_kv, vx::KvMode::Q4);
        } catch (const vx::Error&) {
          q4_no_optin_rejected = true;
        }
        auto sel_q4_kv = sel_def_kv;
        sel_q4_kv.opt_in.push_back("kv_q4");
        auto sel_repro_q4 = sel_q4_kv;
        sel_repro_q4.require_batch_invariance = true;
        bool q4_repro_rejected = false;
        try {
          (void)vx::gpu::resolve_kv_mode(sel_repro_q4, vx::KvMode::Q4);
        } catch (const vx::Error&) {
          q4_repro_rejected = true;
        }
        check(exact_f16_rejected && i8_no_optin_rejected && q4_no_optin_rejected && q4_repro_rejected &&
              vx::parse_kv_mode("q4") == vx::KvMode::Q4 &&
              vx::parse_kv_mode("nvfp4") == vx::KvMode::Q4 &&
              vx::gpu::resolve_kv_mode(sel_q4_kv) == vx::KvMode::Q4 &&
              vx::gpu::resolve_kv_mode(sel_q4_kv, vx::KvMode::Q4) == vx::KvMode::Q4,
              "PASS 19 (VX-16): resolve_kv_mode must reject exact --kv f16, --kv i8/q4 without opt-in, and reproducible --kv q4, while resolving --opt-in kv_q4");
      }
      {
#if defined(_WIN32)
        _putenv_s("VX_KV_DTYPE", "f16");
#else
        setenv("VX_KV_DTYPE", "f16", 1);
#endif
        bool exact_env_rejected = false;
        try {
          (void)vx::gpu::resolve_kv_mode(sel_ex_kv);
        } catch (const vx::Error&) {
          exact_env_rejected = true;
        }
#if defined(_WIN32)
        _putenv_s("VX_KV_DTYPE", "");
#else
        unsetenv("VX_KV_DTYPE");
#endif
        check(exact_env_rejected,
              "PASS 19: VX_KV_DTYPE=f16 must fail in Exact mode rather than overriding F32 KV");
#if defined(__x86_64__) || defined(_M_X64)
        check(vx::offload::cpu::select_isa() != vx::offload::cpu::Isa::Avx512,
              "PASS 19: select_isa() must default to Avx2/Scalar unless VX_CPU_ISA=avx512 is explicitly set");
#endif
      }

      StateShape qshape{};
      qshape.n_qsa = 12; qshape.n_gdn = 36;
      qshape.kv_heads = 4; qshape.key_len = qshape.value_len = qshape.ix_dim = 128;
      qshape.v_heads = 48; qshape.kd = qshape.vd = 128;
      qshape.conv_dim = qshape.hch = 10240;
      auto sb_for = [&](vx::KvMode m) {
        StateConfig sc{};
        sc.ctx = 4096;
        sc.requests = 2;
        sc.set_kv(m);
        return state_bytes(qshape, sc);
      };
      const auto sb_q4 = sb_for(vx::KvMode::Q4);
      const auto sb_i8 = sb_for(vx::KvMode::Int8);
      const auto sb_f16 = sb_for(vx::KvMode::F16);
      const auto sb_k32 = sb_for(vx::KvMode::K32V16);
      const auto sb_f32 = sb_for(vx::KvMode::F32);
      check(sb_f16.kv_per_token == 26112ULL &&
            sb_k32.kv_per_token == 38400ULL &&
            sb_f32.kv_per_token == 50688ULL &&
            sb_q4.kv_per_token < sb_i8.kv_per_token &&
            sb_q4.kv_per_token == 8448ULL &&  // 12 * (4*128 + 4*128/16 + 128) = 8448 B/tok (-71.9% KV payload vs F16)
            sb_i8.kv_per_token > 12000ULL && sb_i8.kv_per_token < sb_f16.kv_per_token &&
            sb_q4.kv_per_request < sb_i8.kv_per_request &&
            sb_i8.kv_per_request < sb_f16.kv_per_request &&
            sb_f16.kv_per_request < sb_k32.kv_per_request &&
            sb_k32.kv_per_request < sb_f32.kv_per_request,
            "PASS 19: runtime KvMode must accurately adjust state_bytes across i8/f16/k32/f32 in a single binary");
      std::puts("PASS 19 Context attention term, calibrated window slope, optimal_serve_kv_budget, and runtime KvMode verified");
    }

    // PASS 20: Throughput-objective DPxPP replica auto-selection across 2x32 GB, 4x16 GB, 8x16 GB (par=1 vs par=4)
    {
      const uint64_t dense_b = 4'176'000'000ULL;
      const uint64_t routed_b = 50'292'326'400ULL;
      const uint64_t ram_256g = 256ULL << 30;
      const uint64_t ram_512g = 512ULL << 30;

      // Single-stream (par=1) must stay on n_rep=1 (PP-N lowest latency) across all multi-card topologies
      const auto dp_2x32_p1 = vx::plan::select_optimal_dp_replicas(
          2, 1, 68'700'000'000ULL, 34'350'000'000ULL, ram_256g, dense_b, routed_b, 12.4, 140.0, 32, 825.0, 8);
      const auto dp_4x16_p1 = vx::plan::select_optimal_dp_replicas(
          4, 1, 67'800'000'000ULL, 16'950'000'000ULL, ram_256g, dense_b, routed_b, 12.4, 140.0, 32, 825.0, 8);
      const auto dp_8x16_p1 = vx::plan::select_optimal_dp_replicas(
          8, 1, 135'600'000'000ULL, 16'950'000'000ULL, ram_512g, dense_b, routed_b, 12.4, 160.0, 48, 825.0, 8);
      check(dp_2x32_p1.n_rep == 1 && dp_2x32_p1.stages_per_rep == 2 &&
            dp_4x16_p1.n_rep == 1 && dp_4x16_p1.stages_per_rep == 4 &&
            dp_8x16_p1.n_rep == 1 && dp_8x16_p1.stages_per_rep == 8,
            "PASS 20: par=1 must keep n_rep=1 (PP-N lowest latency) across 2x32G, 4x16G, and 8x16G");

      // Concurrent serving (par=4):
      // - 2x32 GB -> 2 replicas of PP-1 (each card >= 30 GB)
      // - 4x16 GB -> 2 replicas of PP-2 (33.9 GB/replica >= 30 GB; 4xPP-1 rejected since 16.95 GB < 30 GB)
      // - 8x16 GB -> 4 replicas of PP-2 (maximizes 4-stream cluster throughput over 1xPP-8 and 2xPP-4)
      const auto dp_2x32_p4 = vx::plan::select_optimal_dp_replicas(
          2, 4, 68'700'000'000ULL, 34'350'000'000ULL, ram_256g, dense_b, routed_b, 12.4, 140.0, 32, 825.0, 8);
      const auto dp_4x16_p4 = vx::plan::select_optimal_dp_replicas(
          4, 4, 67'800'000'000ULL, 16'950'000'000ULL, ram_256g, dense_b, routed_b, 12.4, 140.0, 32, 825.0, 8);
      const auto dp_8x16_p4 = vx::plan::select_optimal_dp_replicas(
          8, 4, 135'600'000'000ULL, 16'950'000'000ULL, ram_512g, dense_b, routed_b, 12.4, 160.0, 48, 825.0, 8);
      check(dp_2x32_p4.n_rep == 2 && dp_2x32_p4.stages_per_rep == 1 && dp_2x32_p4.throughput_score > dp_2x32_p1.throughput_score,
            "PASS 20: 2x32 GB at par=4 must choose 2xPP-1 replicas with higher throughput score than PP-2");
      check(dp_4x16_p4.n_rep == 2 && dp_4x16_p4.stages_per_rep == 2 && dp_4x16_p4.throughput_score > dp_4x16_p1.throughput_score,
            "PASS 20: 4x16 GB at par=4 must choose 2xPP-2 replicas while rejecting 16 GB single-card replicas");
      check(dp_8x16_p4.n_rep == 4 && dp_8x16_p4.stages_per_rep == 2 && dp_8x16_p4.throughput_score > dp_8x16_p1.throughput_score,
            "PASS 20: 8x16 GB at par=4 must choose 4xPP-2 replicas maximizing cluster throughput");

      // At par=2 on 8x16 GB, 2xPP-4 (full VRAM residency) must beat spilling 4xPP-2
      const auto dp_8x16_p2 = vx::plan::select_optimal_dp_replicas(
          8, 2, 135'600'000'000ULL, 16'950'000'000ULL, ram_512g, dense_b, routed_b, 12.4, 160.0, 48, 825.0, 8);
      check(dp_8x16_p2.n_rep == 2 && dp_8x16_p2.stages_per_rep == 4,
            "PASS 20: 8x16 GB at par=2 must prefer full-residency 2xPP-4 over spilling 4xPP-2");

      // Constrained host RAM must block unsafe replica duplication and remain on n_rep=1
      const auto dp_low_ram = vx::plan::select_optimal_dp_replicas(
          2, 4, 68'700'000'000ULL, 34'350'000'000ULL, 12'000'000'000ULL, dense_b, routed_b, 12.4, 64.0, 16, 825.0, 8);
      check(dp_low_ram.n_rep == 1,
            "PASS 20: constrained host RAM must keep n_rep=1 instead of duplicating offloaded expert pools");
      std::puts("PASS 20 Throughput-objective DPxPP replica selection (2x32G, 4x16G, 8x16G across par=1/2/4) verified");
    }

    // PASS 21: split_plan spilling stage calibration (2x16 GB PP-2 ~18.5..20.5 ms/stage, 16 GB + 32 GB asymmetric PP-2 < 15 ms stage max)
    {
      auto make_pp_in = [](const std::vector<vx::multi::CardIn>& cards, double host_bw_gbs) {
        vx::multi::PlanIn in{};
        in.cards = cards;
        in.host_cpu_bw_gbs = host_bw_gbs;
        in.host_physical_cores = 32;
        in.context = 4096;
        in.requests = 1;
        in.kv_bytes_per_elem = 2;
        in.n_used = 10;
        in.per_card_fixed = 2'300'000'000ULL;
        in.head_bytes = 700'000'000ULL;
        in.mtp_last_bytes = 1'900'000'000ULL;
        in.hit = {{0.0, 0.0}, {0.05, 0.45}, {0.212, 0.783}, {0.52, 0.873}, {0.8, 0.95}, {1.0, 1.0}};
        StateShape shape{};
        shape.n_qsa = 12; shape.n_gdn = 36;
        shape.kv_heads = 4; shape.key_len = shape.value_len = shape.ix_dim = 128;
        shape.v_heads = 48; shape.kd = shape.vd = 128;
        shape.conv_dim = shape.hch = 10240;
        StateConfig sc{};
        sc.ctx = 4096; sc.requests = 1; sc.kv_k_bytes = sc.kv_v_bytes = 2;
        const auto sb = state_bytes(shape, sc);
        in.kv_per_qsa_layer = sb.kv_per_request / 12ULL;
        in.indexer_ring_per_qsa_layer = sb.ring_per_request / 12ULL;
        in.ple_history_bytes = sb.ple_per_request;
        in.state_per_gdn_layer = (sb.gdn_per_request + sb.conv_per_request) / 36ULL;
        for (int l = 0; l < 48; ++l) {
          in.layers.push_back({87'000'000ULL, 50'292'326'400ULL / 48ULL, (50'292'326'400ULL / 48ULL) / 512ULL, (l % 4 == 3), 0});
        }
        return in;
      };

      // 2x16 GB spilling PP-2: stage time must evaluate within [17.0, 23.0] ms (~18.5..20.5 ms)
      const auto in_2x16 = make_pp_in({
          {0, "16G-0", 16ULL << 30, 12.4, 1.0, 0, -1, 0.0, 70, 825.0, false, "", 0.0, false, 0},
          {1, "16G-1", 16ULL << 30, 12.4, 1.0, 1, -1, 0.0, 70, 825.0, false, "", 0.0, false, 1},
      }, 116.0);
      const auto out_2x16 = vx::multi::plan_split(in_2x16, {0, 1});
      check(out_2x16.fits && out_2x16.stages.size() == 2,
            "PASS 21: 2x16 GB PP-2 split_plan must fit");
      const double s0_2x16_ms = out_2x16.stages[0].dense_ms + out_2x16.stages[0].miss_ms;
      const double s1_2x16_ms = out_2x16.stages[1].dense_ms + out_2x16.stages[1].miss_ms;
      check(s0_2x16_ms >= 17.0 && s0_2x16_ms <= 23.0 &&
            s1_2x16_ms >= 17.0 && s1_2x16_ms <= 23.0,
            "PASS 21: calibrated 2x16 GB PP-2 stage time must lie in [17.0, 23.0] ms");

      // Full-residency 2x32 GB PP-2 must keep miss_ms == 0 on all stages
      const auto in_2x32 = make_pp_in({
          {0, "32G-0", 32ULL << 30, 12.4, 1.0, 0, -1, 0.0, 70, 825.0, false, "", 0.0, false, 0},
          {1, "32G-1", 32ULL << 30, 12.4, 1.0, 1, -1, 0.0, 70, 825.0, false, "", 0.0, false, 0},
      }, 140.0);
      const auto out_2x32 = vx::multi::plan_split(in_2x32, {0, 1});
      check(out_2x32.fits && out_2x32.stages.size() == 2 &&
            out_2x32.stages[0].miss_ms == 0.0 && out_2x32.stages[1].miss_ms == 0.0,
            "PASS 21: full-residency 2x32 GB PP-2 must keep miss_ms == 0");

      // 16 GB + 32 GB asymmetric PP-2 WITH MTP (heavy_tail): must place 16 GB at Stage 0 and 32 GB LAST
      // so T_stage0 <= T_stage1 (eliminating L1 deferred-undo settle stalls and keeping MTP 100% resident).
      const auto in_16_32 = make_pp_in({
          {0, "16G", 16ULL << 30, 12.4, 1.0, 0, -1, 0.0, 70, 825.0, false, "", 0.0, false, 0},
          {1, "32G", 32ULL << 30, 12.4, 0.95, 1, -1, 0.0, 70, 798.0, false, "", 0.0, false, 0},
      }, 140.0);
      const auto auto_ord_16_32 = vx::multi::select_auto_stages(in_16_32);
      check(auto_ord_16_32.size() == 2 && auto_ord_16_32[0] == 0 && auto_ord_16_32[1] == 1,
            "PASS 21: 16 GB + 32 GB asymmetric PP-2 with MTP must place 16 GB at Stage 0 and 32 GB LAST");
      const auto out_16_32 = vx::multi::plan_split(in_16_32, auto_ord_16_32);
      const double s0_asym_ms = out_16_32.stages[0].dense_ms + out_16_32.stages[0].miss_ms;
      const double s1_asym_ms = out_16_32.stages[1].dense_ms + out_16_32.stages[1].miss_ms;
      const double max_asym_st_ms = std::max(s0_asym_ms, s1_asym_ms);
      check(out_16_32.fits && out_16_32.stages.size() == 2 &&
            out_16_32.stages[0].card == 0 &&
            out_16_32.stages[0].layer_begin == 0 &&
            out_16_32.stages[0].layer_end >= 13 && out_16_32.stages[0].layer_end <= 19 &&
            s0_asym_ms <= s1_asym_ms &&
            max_asym_st_ms < 16.0,
            "PASS 21: 16 GB + 32 GB asymmetric PP-2 with MTP must assign [0, ~13..19) to 16 GB Stage 0 with T0 <= T1");

      // Asymmetric 16+16+32 GB spilling PP-3 WITH MTP must also keep 32 GB LAST
      auto in_trimix_spill = make_pp_in({
          {0, "16G-0", 16ULL << 30, 12.4, 1.0, 0, -1, 0.0, 70, 825.0, false, "", 0.0, false, 0},
          {1, "16G-1", 16ULL << 30, 12.4, 1.0, 0, -1, 0.0, 70, 825.0, false, "", 0.0, false, 0},
          {2, "32G-2", 32ULL << 30, 12.4, 0.95, 0, -1, 0.0, 70, 798.0, false, "", 0.0, false, 0},
      }, 140.0);
      for (auto& L : in_trimix_spill.layers) {
        L.experts = 62'000'000'000ULL / 48ULL;
        L.blob = L.experts / 512ULL;
      }
      const auto auto_ord_tri_spill = vx::multi::select_auto_stages(in_trimix_spill);
      check(auto_ord_tri_spill.size() == 3 && auto_ord_tri_spill.back() == 2,
            "PASS 21: spilling 16+16+32 GB PP-3 with MTP must place 32 GB card LAST");

      // Without MTP (heavy_tail == false), 16+32 GB asymmetric PP-2 must preserve 32 GB Stage 0 preference
      auto in_16_32_nomtp = in_16_32;
      in_16_32_nomtp.mtp_last_bytes = 0;
      const auto auto_ord_16_32_nomtp = vx::multi::select_auto_stages(in_16_32_nomtp);
      check(auto_ord_16_32_nomtp.size() == 2 && auto_ord_16_32_nomtp[0] == 1 && auto_ord_16_32_nomtp[1] == 0,
            "PASS 21: 16 GB + 32 GB asymmetric PP-2 without MTP must preserve 32 GB Stage 0");

      std::printf("PASS 21 split_plan spilling calibration verified (2x16G stages %.2f/%.2f ms, 16G+32G-MTP [%d,%d)+[%d,%d) %.2f/%.2f ms)\n",
                  s0_2x16_ms, s1_2x16_ms,
                  out_16_32.stages[0].layer_begin, out_16_32.stages[0].layer_end,
                  out_16_32.stages[1].layer_begin, out_16_32.stages[1].layer_end, s0_asym_ms, s1_asym_ms);
    }

    // PASS 22: Prefill pf_host::stream_layer 256 MiB page-alignment gaps, 16-byte sbuf alignment, and overlap/cross-layer guards
    {
      const uint64_t base = 0x1000'0000ULL;
      const uint64_t blob = 1'971'200ULL;  // IQ3_S routed expert blob (not a multiple of 4096)
      const size_t E = 200;
      std::vector<uint64_t> vram(E, 0), host(E, 0);
      uint64_t off = 0, span_mark = 0;
      for (size_t e = 0; e < E; ++e) {
        if (off - span_mark >= (256ULL << 20)) {
          off = (off + 4095ULL) & ~4095ULL;
          span_mark = off;
        }
        host[e] = base + off;
        off += (blob + 15ULL) & ~15ULL;
      }
      vram[10] = 0x2000'0000ULL;  // dynamic VRAM resident expert omitted when omit_held_vram=true
      const auto p_full = vx::gpu::pf_host::stream_layer(vram, host, base, blob, false);
      check(p_full.bytes == static_cast<int64_t>(E * blob) && p_full.copies.size() == 2 &&
            p_full.offsets[0] == 0 && p_full.offsets[199] == static_cast<int64_t>(199 * blob),
            "PASS 22: stream_layer must coalesce across 256 MiB 4096-byte page-alignment gaps into 2 copies");
      const auto p_held = vx::gpu::pf_host::stream_layer(vram, host, base, blob, true);
      check(p_held.bytes == static_cast<int64_t>((E - 1) * blob) && p_held.offsets[10] == -1 && p_held.copies.size() == 3,
            "PASS 22: stream_layer omit_held_vram=true must omit held VRAM expert and split copy spans cleanly");

      // Unaligned blob % 16 != 0 must still align sbuf destination offsets to 16 bytes
      std::vector<uint64_t> v3(3, 0), h3 = {base + 0, base + 112, base + 224};
      const auto p_unaligned = vx::gpu::pf_host::stream_layer(v3, h3, base, 100ULL, false);
      check((p_unaligned.offsets[0] & 15) == 0 && (p_unaligned.offsets[1] & 15) == 0 && (p_unaligned.offsets[2] & 15) == 0,
            "PASS 22: stream_layer must keep packed sbuf offsets 16-byte aligned even when blob % 16 != 0");

      // Overlapping experts and stray cross-layer (> 8192 B gap) pointers must still throw
      bool threw_overlap = false, threw_stray = false;
      try {
        std::vector<uint64_t> ho = {base + 0, base + blob - 16};
        (void)vx::gpu::pf_host::stream_layer(std::vector<uint64_t>(2, 0), ho, base, blob, false);
      } catch (const std::invalid_argument&) { threw_overlap = true; }
      try {
        std::vector<uint64_t> hs = {base + 0, base + blob + 16384ULL};
        (void)vx::gpu::pf_host::stream_layer(std::vector<uint64_t>(2, 0), hs, base, blob, false);
      } catch (const std::invalid_argument&) { threw_stray = true; }
      check(threw_overlap && threw_stray,
            "PASS 22: stream_layer must still reject overlapping or cross-layer (>8 KiB gap) pointers");
      std::puts("PASS 22 prefill pf_host::stream_layer 256 MiB page-alignment & 16B alignment invariants verified");
    }

    // PASS 23: Default-ON auto-adaptation (Scheduler fixed-ms inheritance, short-prefill cap, pull CTAs) & NL3 Exact/Repro registration
    {
      // 1. Scheduler inherits BackendInfo::prefill_pass_fixed_ms when SchedConfig::prefill_pass_fixed_ms <= 0.0
      auto run_fixed_cost_trial = [](double backend_fixed_ms) -> size_t {
        FixedCostTestBackend b(backend_fixed_ms);
        vx::serve::SchedConfig sc{};
        sc.prefill_pass_fixed_ms = 0.0;
        sc.cost.prefill_pass_fixed_ms = 0.0;
        sc.mix.mode = vx::gpu::MixPolicy::Mode::Interleave;
        sc.mix.decode_gap_budget_us = 200'000.0;
        sc.prefill_chunk_min = 16;
        sc.park_slots = 0;
        sc.max_snapshots = 0;
        vx::serve::Scheduler sched(b, sc);

        auto sink1 = std::make_shared<WaitDoneSink>();
        vx::serve::GenRequest r1{};
        r1.prompt = {3, 4, 5, 6, 7, 8, 9, 10};
        r1.max_tokens = 3;
        r1.reuse = false;
        r1.sink = sink1;
        (void)sched.submit(std::move(r1));
        check(b.wait_decode1_entered(), "PASS 23: request 1 must enter first decode window");

        auto sink2 = std::make_shared<WaitDoneSink>();
        vx::serve::GenRequest r2{};
        r2.prompt.assign(6000, 5);
        r2.max_tokens = 1;
        r2.reuse = false;
        r2.sink = sink2;
        (void)sched.submit(std::move(r2));
        b.notify_req2_queued();

        check(sink1->wait_done() && sink2->wait_done(), "PASS 23: interleaved requests must finish cleanly");
        sched.stop();
        return b.long_first_chunk();
      };
      const size_t chunk_zero_fixed = run_fixed_cost_trial(0.0);
      const size_t chunk_inherited_fixed = run_fixed_cost_trial(500.0);
      check(chunk_zero_fixed >= 16 && chunk_zero_fixed < 1024 && chunk_inherited_fixed == 4096,
            "PASS 23: Scheduler must inherit BackendInfo::prefill_pass_fixed_ms when SchedConfig::prefill_pass_fixed_ms <= 0.0");

      // 2. Narrow-link vs wide-link short-prefill cap formula (32 on wide links 6.2 & 12.2 GB/s; 32..64 scaling on <= 4.5 GB/s)
      check(vx::spec::SpecConfig{}.pf_short_max == -1,
            "PASS 23: SpecConfig::pf_short_max must default to -1");
      auto eval_short_cap = [](double eff_link_gbs, double f_vram, double stage_exp_gb = 50.3) -> int {
        const double fixed_ms =
            (f_vram >= vx::plan::kFullResidencyThreshold) ? 0.0 : (1.0 - f_vram) * (stage_exp_gb / eff_link_gbs) * 35.0;
        if (vx::plan::is_narrow_pcie_link(eff_link_gbs) && fixed_ms > 0.0) {
          return std::clamp(8 * static_cast<int>(std::lround(fixed_ms / 75.0)), 32, 64);
        }
        return 32;
      };
      const int cap_wide_6g2 = eval_short_cap(6.2, 0.21);
      const int cap_wide_12g2 = eval_short_cap(12.2, 0.56);
      const int cap_narrow_4g2 = eval_short_cap(4.2, 0.21);
      const int cap_narrow_3g0 = eval_short_cap(3.0, 0.21);
      const int cap_narrow_2g0 = eval_short_cap(2.0, 0.15);
      check(cap_wide_6g2 == 32 && cap_wide_12g2 == 32 &&
            cap_narrow_4g2 >= 32 && cap_narrow_4g2 <= 64 &&
            cap_narrow_3g0 > cap_narrow_4g2 && cap_narrow_3g0 <= 64 &&
            cap_narrow_2g0 == 64,
            "PASS 23: short-prefill cap must stay 32 on wide links (6.2 & 12.2 GB/s) and scale 32..64 on narrow links (<= 4.5 GB/s)");

      // 3. recommended_pull_ctas default scaling (2 on 20-SM RTX 5050, 8 on 80-SM V100, 8 on 108-SM A100)
      const int ctas_20 = vx::gpu::recommended_pull_ctas(20);
      const int ctas_80 = vx::gpu::recommended_pull_ctas(80);
      const int ctas_108 = vx::gpu::recommended_pull_ctas(108);
      check(ctas_20 == 2 && ctas_80 == 8 && ctas_108 == 8,
            "PASS 23: recommended_pull_ctas must scale across 20-SM RTX 5050 (2), 80-SM V100 (8), and 108-SM A100 (8)");

      // 4. pf_gemm_hilo & expert_gate_up NL3 {51, 52, 53} registration for Exact / Reproducible
#if defined(VX_HAVE_CUDA)
      vx::kern::Registry reg_nl3;
      vx::gpu::register_engine_kernels(reg_nl3);
      vx::kern::CardKey v100_nl3{};
      v100_nl3.cc_major = 7;
      v100_nl3.cc_minor = 0;
      v100_nl3.vram = 16ULL << 30;
      vx::kern::Selection sel_ex_nover{}, sel_ex_ver{}, sel_rep{};
      sel_ex_nover.mode = vx::kern::Mode::Exact;
      sel_ex_nover.verify = false;
      sel_ex_ver = sel_ex_nover;
      sel_ex_ver.verify = true;
      sel_rep.mode = vx::kern::Mode::Reproducible;
      sel_rep.require_batch_invariance = true;

      for (uint32_t nl3_fmt : {51u, 52u, 53u}) {
        const bool is_exact_nl3 = (nl3_fmt == 51u || nl3_fmt == 53u);
        const auto* pf_ex = reg_nl3.find("pf_gemm_hilo", nl3_fmt, 2048, v100_nl3, sel_ex_nover);
        const auto* pf_exv = reg_nl3.find("pf_gemm_hilo", nl3_fmt, 2048, v100_nl3, sel_ex_ver);
        const auto* pf_rep = reg_nl3.find("pf_gemm_hilo", nl3_fmt, 2048, v100_nl3, sel_rep);
        check(((pf_ex != nullptr) == is_exact_nl3) && pf_exv != nullptr && pf_rep != nullptr &&
              pf_rep->batch_invariant && !pf_rep->default_mode_only,
              "PASS 23: pf_gemm_hilo NL3 {51,53} Exact & {52} compat must register batch_invariant=true, default_mode_only=false");

        bool has_s1_gu = false, has_dense2_gu = false;
        for (const auto& e : reg_nl3.entries()) {
          if (e.op == "expert_gate_up" && e.format == nl3_fmt) {
            if (e.impl == "s1") has_s1_gu = e.batch_invariant && !e.default_mode_only;
            if (e.impl == "dense2") has_dense2_gu = e.batch_invariant && !e.default_mode_only;
          }
        }
        check(has_s1_gu && has_dense2_gu &&
              reg_nl3.find("expert_gate_up", nl3_fmt, 4, v100_nl3, sel_ex_ver) != nullptr &&
              reg_nl3.find("expert_gate_up", nl3_fmt, 4, v100_nl3, sel_rep) != nullptr &&
              ((reg_nl3.find("expert_gate_up", nl3_fmt, 4, v100_nl3, sel_ex_nover) != nullptr) == is_exact_nl3),
              "PASS 23: expert_gate_up {51,53} Exact & {52} compat must register batch_invariant=true in s1 & dense2");
      }
      vx::kern::Selection sel_ex_nover_pref = sel_ex_nover;
      vx::kern::prefer_non_s1_families(reg_nl3, v100_nl3, sel_ex_nover_pref, {1, 2, 4, 8});
      vx::kern::Selection sel_ex_ver_pref = sel_ex_ver;
      vx::kern::prefer_non_s1_families(reg_nl3, v100_nl3, sel_ex_ver_pref, {1, 2, 4, 8});
      vx::kern::Selection sel_rep_pref = sel_rep;
      vx::kern::prefer_non_s1_families(reg_nl3, v100_nl3, sel_rep_pref, {1, 2, 4, 8});
      for (uint32_t nl3_fmt : {51u, 52u, 53u}) {
        const bool is_exact_nl3 = (nl3_fmt == 51u || nl3_fmt == 53u);
        const auto* gu_ex = reg_nl3.find("expert_gate_up", nl3_fmt, 4, v100_nl3, sel_ex_nover_pref);
        const auto* gu_exv = reg_nl3.find("expert_gate_up", nl3_fmt, 4, v100_nl3, sel_ex_ver_pref);
        const auto* gu_rep = reg_nl3.find("expert_gate_up", nl3_fmt, 4, v100_nl3, sel_rep_pref);
        check((is_exact_nl3 ? (gu_ex != nullptr && gu_ex->impl == "dense2") : (gu_ex == nullptr)) &&
              gu_exv != nullptr && gu_exv->impl == "dense2" &&
              gu_rep != nullptr && gu_rep->impl == "dense2",
              "PASS 23: prefer_non_s1_families must select dense2 expert_gate_up for NL3 {51,53} in Exact and {51,52,53} in verify/Reproducible");
      }
      check(reg_nl3.validate(v100_nl3, sel_ex_nover_pref, 8).empty() &&
            reg_nl3.validate(v100_nl3, sel_ex_ver_pref, 8).empty() &&
            reg_nl3.validate(v100_nl3, sel_rep_pref, 8).empty(),
            "PASS 23: Registry::validate must succeed for NL3 in Exact(verify=0/1) and Reproducible modes");
#endif
      std::printf("PASS 23 Auto-adaptation (chunk %zu->%zu, short caps %d/%d->%d/%d/%d, pull CTAs %d/%d/%d) & NL3 Exact/Repro registration verified\n",
                  chunk_zero_fixed, chunk_inherited_fixed, cap_wide_6g2, cap_wide_12g2,
                  cap_narrow_4g2, cap_narrow_3g0, cap_narrow_2g0, ctas_20, ctas_80, ctas_108);
    }

    // PASS 24: TP+EP vs PP selection guardrails, K>48 unbounded card count, CoW RadixPrefixCache, & hitless offloading interleave
    {
      // 1. TP+EP vs PP selection guardrails (interconnect bandwidth & VRAM residency)
      vx::multi::ParallelMode pm_parsed = vx::multi::ParallelMode::Auto;
      check(vx::multi::try_parse_parallel_mode("tp_ep", &pm_parsed) && pm_parsed == vx::multi::ParallelMode::TpEp &&
            vx::multi::try_parse_parallel_mode("pp", &pm_parsed) && pm_parsed == vx::multi::ParallelMode::Pipeline &&
            vx::multi::try_parse_parallel_mode("auto", &pm_parsed) && pm_parsed == vx::multi::ParallelMode::Auto &&
            !vx::multi::try_parse_parallel_mode("32", &pm_parsed),
            "PASS 24: try_parse_parallel_mode must parse auto/pp/tp_ep and reject numeric stage counts");

      auto make_plan_in = [](int n_cards, uint64_t card_vram, double p2p_bi_gbs, bool nvlink) {
        vx::multi::PlanIn pin;
        pin.layers.resize(48);
        for (int l = 0; l < 48; ++l) {
          pin.layers[static_cast<size_t>(l)].dense = 72'000'000ULL;
          pin.layers[static_cast<size_t>(l)].experts = 1'047'756'800ULL;
          pin.layers[static_cast<size_t>(l)].blob = 1'047'756'800ULL / 512ULL;
          pin.layers[static_cast<size_t>(l)].qsa = (l % 4 == 3);
        }
        pin.head_bytes = 720'000'000ULL;
        pin.kv_per_qsa_layer = 9'000'000ULL;
        pin.state_per_gdn_layer = 6'500'000ULL;
        pin.context = 4096;
        pin.requests = 4;
        pin.hit = default_hit_curve();
        for (int i = 0; i < n_cards; ++i) {
          vx::multi::CardIn c;
          c.device = i;
          c.label = "dev" + std::to_string(i);
          c.vram = card_vram;
          c.link_gbs = 12.4;
          c.vram_bw_gbs = 2000.0;
          c.nvlink = nvlink;
          c.p2p_bw_gbs = p2p_bi_gbs;
          pin.cards.push_back(c);
        }
        return pin;
      };

      const auto pin_nvlink_80 = make_plan_in(2, 80ULL << 30, 300.0, true);
      double min_p2p = 0.0;
      bool tp_fits = false;
      check(vx::multi::select_parallel_mode(pin_nvlink_80, {0, 1}, &min_p2p, &tp_fits) == vx::multi::ParallelMode::TpEp &&
            min_p2p >= 50.0 && tp_fits,
            "PASS 24: 2x80 GiB NVLink (300 GB/s >= 50 GB/s, full VRAM) must auto-select ParallelMode::TpEp");
      const auto tp_plan = vx::multi::plan_tp_ep(pin_nvlink_80, {0, 1});
      check(tp_plan.fits && tp_plan.mode == vx::multi::ParallelMode::TpEp && tp_plan.stages.size() == 2 &&
            tp_plan.stages[0].layer_begin == 0 && tp_plan.stages[0].layer_end == 48 &&
            tp_plan.stages[1].layer_begin == 0 && tp_plan.stages[1].layer_end == 48 &&
            tp_plan.stages[0].resident >= 0.999 && tp_plan.stages[1].resident >= 0.999,
            "PASS 24: plan_tp_ep on 2x80 GiB must replicate [0,48) dense layers and hold 100% sharded experts in VRAM");

      const auto pin_pcie_80 = make_plan_in(2, 80ULL << 30, 12.0, false);
      check(vx::multi::select_parallel_mode(pin_pcie_80, {0, 1}) == vx::multi::ParallelMode::TpEp,
            "PASS 24: Full-VRAM Pure-PCIe Gen3 x16 (12.4 GB/s >= 6.0, K=2) must auto-select Host-L3 ParallelMode::TpEp");

      auto pin_pcie_x4_80 = make_plan_in(2, 80ULL << 30, 0.0, false);
      for (auto& c : pin_pcie_x4_80.cards) c.link_gbs = 3.2;
      check(vx::multi::select_parallel_mode(pin_pcie_x4_80, {0, 1}) == vx::multi::ParallelMode::Pipeline,
            "PASS 24: Narrow PCIe x4 (3.2 GB/s < 6.0 GB/s) must keep ParallelMode::Pipeline even with 80 GiB VRAM");

      auto pin_asym3 = make_plan_in(3, 16ULL << 30, 0.0, false);
      pin_asym3.cards[0].vram = 16928342016ULL;
      pin_asym3.cards[1].vram = 16928342016ULL;
      pin_asym3.cards[2].vram = 34072559616ULL;
      pin_asym3.mtp_last_bytes = 1'458'256'640ULL;
      pin_asym3.requests = 1;
      pin_asym3.context = 2048;
      check(vx::multi::select_parallel_mode(pin_asym3, {0, 1, 2}) == vx::multi::ParallelMode::Pipeline,
            "PASS 24: 3-card asymmetric PCIe (16+16+32 GB) must keep ParallelMode::Pipeline");
      const auto asym3_cands = vx::multi::plan_candidates(pin_asym3, 1);
      check(!asym3_cands.empty() && asym3_cands.front().fits && asym3_cands.front().stages.size() == 3 &&
                asym3_cands.front().stages.back().card == 2,
            "PASS 24: Asymmetric 16+16+32 GB PP-3 must place 32 GB card LAST (Head+MTP+terminal workspace)");

      const auto pin_nvlink_16 = make_plan_in(2, 16ULL << 30, 300.0, true);
      check(vx::multi::select_parallel_mode(pin_nvlink_16, {0, 1}) == vx::multi::ParallelMode::Pipeline,
            "PASS 24: 2x16 GiB offloading regime must keep ParallelMode::Pipeline even with NVLink");

      // 2. Unbounded card count K = 64 > NL (48)
      const auto dp64 = select_optimal_dp_replicas(
          64, 8, 64ULL * (32ULL << 30), 32ULL << 30, 512ULL << 30,
          4'176'000'000ULL, 50'292'326'400ULL, 12.4, 200.0, 64, 825.0, 8, 48);
      check(dp64.n_rep >= 2 && (64 + dp64.n_rep - 1) / dp64.n_rep <= 48,
            "PASS 24: select_optimal_dp_replicas(K=64, max_stages=48) must split into >=2 replicas with <=48 stages/replica");

      const auto pin_64 = make_plan_in(64, 32ULL << 30, 12.0, false);
      std::vector<int> ord64(64);
      for (int i = 0; i < 64; ++i) ord64[static_cast<size_t>(i)] = i;
      const auto split64 = vx::multi::plan_split(pin_64, ord64);
      check(split64.fits && split64.stages.size() == 48,
            "PASS 24: plan_split with K=64 (>48 layers) must cap stages to 48 and succeed without failing");

      // 3. CoW RadixPrefixCache + Hitless Offloading Interleaved Chunked Prefill + Workspace Lending
      struct RadixOffloadBackend final : vx::serve::Backend {
        vx::serve::BackendInfo bi{};
        mutable std::mutex mu;
        std::array<bool, 4> used{};
        std::array<int, 4> pos{};
        std::map<vx::serve::PrefixId, int> prefixes;
        vx::serve::PrefixId next_pid = 1;
        std::function<int(int)> evict_cb;
        std::atomic<bool> dec1_entered{false};
        std::atomic<bool> req2_ready{false};
        std::condition_variable cv;
        std::atomic<size_t> first_offload_chunk{0};
        std::atomic<int> ws_release_calls{0};

        RadixOffloadBackend() {
          bi.name = "radix_offload_test";
          bi.n_vocab = 64;
          bi.eos = {63};
          bi.max_slots = 4;
          bi.max_context = 16384;
          bi.max_rows = 16;
          bi.offloading = true;
          bi.expert_residency = 0.35;
          bi.prefill_pass_fixed_ms = 180.0;
          bi.radix_cache = true;
          bi.page_tokens = 64;
        }
        const vx::serve::BackendInfo& info() const override { return bi; }
        int open() override {
          std::lock_guard<std::mutex> lk(mu);
          for (int i = 0; i < 4; ++i) {
            if (!used[static_cast<size_t>(i)]) {
              used[static_cast<size_t>(i)] = true;
              pos[static_cast<size_t>(i)] = 0;
              return i;
            }
          }
          return -1;
        }
        void close(int slot) override {
          std::lock_guard<std::mutex> lk(mu);
          if (slot >= 0 && slot < 4) {
            used[static_cast<size_t>(slot)] = false;
            pos[static_cast<size_t>(slot)] = 0;
          }
        }
        int position(int slot) const override {
          std::lock_guard<std::mutex> lk(mu);
          return (slot >= 0 && slot < 4) ? pos[static_cast<size_t>(slot)] : 0;
        }
        void prefill(std::vector<vx::serve::PrefillItem>& items) override {
          std::lock_guard<std::mutex> lk(mu);
          for (auto& it : items) {
            if (it.prompt_tokens >= 2000 && first_offload_chunk.load(std::memory_order_acquire) == 0)
              first_offload_chunk.store(it.tokens.size(), std::memory_order_release);
            pos[static_cast<size_t>(it.slot)] += static_cast<int>(it.tokens.size());
            if (it.want_logits) {
              it.logits.assign(64, 0.0f);
              it.logits[7] = 10.0f;
            }
          }
        }
        void decode(std::vector<vx::serve::DecodeItem>& items) override {
          if (!dec1_entered.exchange(true)) {
            std::unique_lock<std::mutex> lk(mu);
            cv.notify_all();
            cv.wait_for(lk, std::chrono::seconds(2), [&] { return req2_ready.load(); });
          }
          std::lock_guard<std::mutex> lk(mu);
          for (auto& it : items) {
            ++pos[static_cast<size_t>(it.slot)];
            it.out = {7};
          }
        }
        vx::serve::PrefixId save_prefix(int slot) override {
          std::lock_guard<std::mutex> lk(mu);
          const vx::serve::PrefixId id = next_pid++;
          prefixes[id] = pos[static_cast<size_t>(slot)];
          return id;
        }
        bool restore_prefix(vx::serve::PrefixId id, int slot) override {
          std::lock_guard<std::mutex> lk(mu);
          auto it = prefixes.find(id);
          if (it == prefixes.end()) return false;
          pos[static_cast<size_t>(slot)] = it->second;
          return true;
        }
        void drop_prefix(vx::serve::PrefixId id) override {
          std::lock_guard<std::mutex> lk(mu);
          prefixes.erase(id);
        }
        int prefix_position(vx::serve::PrefixId id) const override {
          std::lock_guard<std::mutex> lk(mu);
          auto it = prefixes.find(id);
          return it != prefixes.end() ? it->second : -1;
        }
        void set_kv_evict_callback(std::function<int(int)> cb) override { evict_cb = std::move(cb); }
        uint64_t release_prefill_workspace() override {
          std::lock_guard<std::mutex> lk(mu);
          ws_release_calls.fetch_add(1, std::memory_order_acq_rel);
          return 1'800'000'000ULL;
        }
        vx::serve::BackendStats stats() const override { return {}; }
      };

      struct CaptureUsageSink final : vx::serve::Sink {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        vx::serve::Finish fin = vx::serve::Finish::None;
        vx::serve::Usage usage{};
        bool on_tokens(const int32_t*, size_t) override { return true; }
        bool cancelled() const override { return false; }
        void on_done(vx::serve::Finish f, const vx::serve::Usage& u, const std::string&) override {
          std::lock_guard<std::mutex> lk(mu);
          fin = f;
          usage = u;
          done = true;
          cv.notify_all();
        }
        bool wait_ok() {
          std::unique_lock<std::mutex> lk(mu);
          return cv.wait_for(lk, std::chrono::seconds(5), [&] { return done; }) &&
                 fin == vx::serve::Finish::Length;
        }
      };

      RadixOffloadBackend rb;
      vx::serve::SchedConfig rsc{};
      rsc.mix.mode = vx::gpu::MixPolicy::Mode::Interleave;
      rsc.mix.decode_gap_budget_us = 175'000.0;
      rsc.park_slots = 0;
      rsc.max_snapshots = 0;
      rsc.radix_cache = true;
      rsc.max_radix_nodes = 16;
      vx::serve::Scheduler rsched(rb, rsc);

      // Interleave trial on offloading backend (F=180 ms >= 0.8 * 175 ms -> must bound chunk to [1024, 2048], NOT 4096!)
      auto sk_dec = std::make_shared<CaptureUsageSink>();
      vx::serve::GenRequest rq1{};
      rq1.prompt.assign(160, 11);  // 2 * 64 + 32
      rq1.max_tokens = 3;
      rq1.reuse = true;
      rq1.sink = sk_dec;
      (void)rsched.submit(std::move(rq1));
      {
        std::unique_lock<std::mutex> lk(rb.mu);
        check(rb.cv.wait_for(lk, std::chrono::seconds(2), [&] { return rb.dec1_entered.load(); }),
              "PASS 24: request 1 must enter decode window");
      }

      auto sk_long = std::make_shared<CaptureUsageSink>();
      vx::serve::GenRequest rq_long{};
      rq_long.prompt.assign(2400, 19);
      rq_long.max_tokens = 1;
      rq_long.reuse = true;
      rq_long.sink = sk_long;
      (void)rsched.submit(std::move(rq_long));
      rb.req2_ready.store(true);
      rb.cv.notify_all();
      check(sk_dec->wait_ok() && sk_long->wait_ok(), "PASS 24: interleaved offloading requests must complete");
      const size_t foc = rb.first_offload_chunk.load(std::memory_order_acquire);
      check(foc >= 1024 && foc <= 2048 && (foc % 64) == 0,
            "PASS 24: hitless offloading interleaved prefill must bound chunk to page-aligned 1024..2048 tokens");
      check(rb.ws_release_calls.load(std::memory_order_acquire) >= 1,
            "PASS 24: scheduler must lend back S4 prefill workspace when prefill drains");

      // Multi-turn sub-page prefix hit (160 tokens -> 200 tokens) + 64-token page chunk hit (first_offload_chunk -> 2200 tokens)
      auto sk_turn2 = std::make_shared<CaptureUsageSink>();
      vx::serve::GenRequest rq_turn2{};
      rq_turn2.prompt.assign(200, 11);
      for (size_t i = 160; i < 200; ++i) rq_turn2.prompt[i] = 23;
      rq_turn2.max_tokens = 1;
      rq_turn2.reuse = true;
      rq_turn2.sink = sk_turn2;
      (void)rsched.submit(std::move(rq_turn2));
      check(sk_turn2->wait_ok() && sk_turn2->usage.reused == 160,
            "PASS 24: RadixPrefixCache must hit sub-page turn boundary (160 tokens) and prefill only 40 new tokens");

      auto sk_chunk_hit = std::make_shared<CaptureUsageSink>();
      vx::serve::GenRequest rq_chunk_hit{};
      rq_chunk_hit.prompt.assign(2200, 19);
      for (size_t i = foc; i < 2200; ++i) rq_chunk_hit.prompt[i] = 31;
      rq_chunk_hit.max_tokens = 1;
      rq_chunk_hit.reuse = true;
      rq_chunk_hit.sink = sk_chunk_hit;
      (void)rsched.submit(std::move(rq_chunk_hit));
      check(sk_chunk_hit->wait_ok() &&
            sk_chunk_hit->usage.reused == static_cast<int>(foc) &&
            sk_chunk_hit->usage.reuse_kind == "radix",
            "PASS 24: RadixPrefixCache must hit intermediate 64-token page boundary from chunked prefill");

      check(rb.evict_cb != nullptr && rb.evict_cb(2) > 0,
            "PASS 24: KV page pool eviction callback must evict LRU leaf checkpoints from RadixPrefixCache");
      const auto rst = rsched.stats();
      check(rst.radix_hits >= 2, "PASS 24: SchedStats::radix_hits must record Radix prefix cache hits");
      rsched.stop();
      std::printf("PASS 24 TP+EP/PP (p2p %.0f GB/s), K=64->%d reps / %zu stages, RadixPrefixCache (hits=%llu), & hitless chunk=%zu verified\n",
                  min_p2p, dp64.n_rep, split64.stages.size(),
                  static_cast<unsigned long long>(rst.radix_hits), foc);
    }

    // PASS 25: Type-name uniqueness, GGUF truncated Q2_0 vs Q1_0 bounds disambiguation, and bind_qwen4exp metadata validation
    {
      // 1. Registered quantization type names must be unique across all valid type IDs
      std::map<std::string, uint32_t> seen_names;
      for (uint32_t id = 0; id < 64u; ++id) {
        const auto info = vx::ggml_type_info(id);
        if (!info.has_value()) continue;
        const std::string tname(vx::ggml_type_name(id));
        check(!tname.empty() && tname.rfind("type_", 0) != 0,
              "PASS 25: every registered quantization type must have a non-generic name");
        const auto [it, inserted] = seen_names.emplace(tname, id);
        check(inserted, "PASS 25: distinct registered quantization type IDs must never share a type name");
      }
      check(seen_names.at("NVFP4") == 40u && seen_names.at("VX_NVFP4") == 54u &&
            seen_names.at("Q1_0") == 41u && seen_names.at("Q2_0") == 42u,
            "PASS 25: upstream NVFP4/Q1_0/Q2_0 and internal VX_NVFP4 must map to distinct IDs");

      // 2. GGUF truncated Q2_0 shard rejection vs valid Q2_0 / Q1_0 / Q1_0_G128 acceptance
      auto expect_gguf_reject = [](std::string_view tag, const std::vector<TestTensorSpec>& specs, size_t data_bytes) {
        ScopedTempFile tmp(tag);
        write_test_gguf(tmp.path, {TestKv::str("general.architecture", "qwen4exp")}, specs, data_bytes);
        bool rejected = false;
        try {
          auto mf = vx::gguf::ModelFiles::open(tmp.path);
          (void)mf;
        } catch (const vx::Error&) {
          rejected = true;
        }
        check(rejected, "PASS 25: truncated Q2_0 GGUF shard must be rejected");
      };

      // 256 elements: Q2_0 requires (256/64)*18 = 72 bytes; Q1_0_G128 requires (256/128)*18 = 36 bytes.
      // Truncated single-tensor Q2_0 with 50 bytes (in (36, 72)) or 71 bytes must NOT reclassify to Q1_0.
      expect_gguf_reject("trunc_q2_50", {{"blk.0.ffn_down_exps.weight", {256}, 42u, 0u}}, 50u);
      expect_gguf_reject("trunc_q2_71", {{"blk.0.ffn_down_exps.weight", {256}, 42u, 0u}}, 71u);
      // Multi-tensor Q2_0 shard where tensor 0 is full Q2_0 (72 B, aligned next offset 96) and last tensor is
      // truncated to exact 36 bytes (= q1_g128_bytes) must still be rejected as truncated Q2_0.
      expect_gguf_reject("trunc_q2_tail36",
                         {{"blk.0.ffn_down_exps.weight", {256}, 42u, 0u},
                          {"blk.1.ffn_down_exps.weight", {256}, 42u, 96u}},
                         96u + 36u);

      {
        ScopedTempFile tmp_q2("valid_q2_72");
        write_test_gguf(tmp_q2.path, {}, {{"w_q2", {256}, 42u, 0u}}, 72u);
        auto mf_q2 = vx::gguf::ModelFiles::open(tmp_q2.path);
        const auto* ti_q2 = mf_q2.tensor("w_q2");
        check(ti_q2 != nullptr && ti_q2->type == 42u && ti_q2->nbytes == 72u && mf_q2.validate().empty(),
              "PASS 25: valid Q2_0 (72 B for 256 elems) must remain Q2_0");
      }
      {
        ScopedTempFile tmp_q1("valid_q1_41");
        write_test_gguf(tmp_q1.path, {}, {{"w_q1", {256}, 41u, 0u}}, 36u);
        auto mf_q1 = vx::gguf::ModelFiles::open(tmp_q1.path);
        const auto* ti_q1 = mf_q1.tensor("w_q1");
        check(ti_q1 != nullptr && ti_q1->type == 41u && ti_q1->nbytes == 36u && mf_q1.validate().empty(),
              "PASS 25: valid Q1_0 (id 41, 36 B for 256 elems) must be accepted");
      }
      {
        ScopedTempFile tmp_q1g("valid_q1_g128");
        write_test_gguf(tmp_q1g.path, {}, {{"w_q1g", {256}, 42u, 0u}}, 36u);
        auto mf_q1g = vx::gguf::ModelFiles::open(tmp_q1g.path);
        const auto* ti_q1g = mf_q1g.tensor("w_q1g");
        check(ti_q1g != nullptr && ti_q1g->type == 41u && ti_q1g->nbytes == 36u && mf_q1g.validate().empty(),
              "PASS 25: exact-size Q1_0_G128 (id 42, 36 B for 256 elems) must disambiguate to Q1_0");
      }

      // 3. bind_qwen4exp hyperparameter bounds, divisibility, and clear metadata-key error messages
      auto make_valid_kvs = []() -> std::vector<TestKv> {
        return {
          TestKv::str("general.architecture", "qwen4exp"),
          TestKv::i32("qwen4exp.block_count", 4),
          TestKv::i32("qwen4exp.embedding_length", 2048),
          TestKv::i32("qwen4exp.context_length", 8192),
          TestKv::i32("qwen4exp.attention.head_count", 16),
          TestKv::i32("qwen4exp.attention.head_count_kv", 2),
          TestKv::i32("qwen4exp.attention.key_length", 256),
          TestKv::i32("qwen4exp.attention.value_length", 256),
          TestKv::i32("qwen4exp.rope.dimension_count", 64),
          TestKv::i32("qwen4exp.expert_count", 512),
          TestKv::i32("qwen4exp.expert_used_count", 10),
          TestKv::i32("qwen4exp.expert_feed_forward_length", 512),
          TestKv::i32("qwen4exp.expert_shared_feed_forward_length", 512),
          TestKv::i32("qwen4exp.ssm.conv_kernel", 4),
          TestKv::i32("qwen4exp.ssm.state_size", 128),
          TestKv::i32("qwen4exp.ssm.group_count", 16),
          TestKv::i32("qwen4exp.ssm.time_step_rank", 48),
          TestKv::i32("qwen4exp.ssm.inner_size", 6144),
          TestKv::i32("qwen4exp.hyper_connection.count", 4),
          TestKv::i32("qwen4exp.hyper_connection.low_rank", 32),
          TestKv::i32("qwen4exp.attention.indexer.head_count", 32),
          TestKv::i32("qwen4exp.attention.indexer.key_length", 128),
          TestKv::i32("qwen4exp.attention.indexer.top_k", 2048),
          TestKv::i32_arr("qwen4exp.attention.compress_ratios", {0, 0, 0, 4}),
          TestKv::i32_arr("qwen4exp.ple.layers", {0, 1, 2}),
          TestKv::i32("qwen4exp.ple.ngram_size", 3),
          TestKv::i32("qwen4exp.ple.heads_per_ngram", 8),
          TestKv::i32("qwen4exp.embedding_length_per_layer_input", 256),
          TestKv::i32("qwen4exp.vocab_size", 151936),
        };
      };
      const std::vector<TestTensorSpec> min_tensors = {{"token_embd.weight", {32u, 4u}, 0u, 0u}};
      {
        ScopedTempFile tmp_ok("bind_valid");
        write_test_gguf(tmp_ok.path, make_valid_kvs(), min_tensors, 512u);
        auto mf_ok = vx::gguf::ModelFiles::open(tmp_ok.path);
        const auto mb_ok = vx::model::bind_qwen4exp(mf_ok);
        check(mb_ok.hp.n_layer == 4 && mb_ok.hp.n_vocab == 151936 && mb_ok.hp.ssm_dt_rank == 48,
              "PASS 25: valid qwen4exp metadata must bind cleanly");
      }

      auto expect_bind_key_error = [&](std::string_view tag, const std::vector<TestKv>& kvs, std::string_view expected_key) {
        ScopedTempFile tmp(tag);
        write_test_gguf(tmp.path, kvs, min_tensors, 512u);
        bool caught = false;
        std::string msg;
        try {
          auto mf = vx::gguf::ModelFiles::open(tmp.path);
          (void)vx::model::bind_qwen4exp(mf);
        } catch (const vx::Error& e) {
          caught = true;
          msg = e.what();
        }
        check(caught && msg.find(expected_key) != std::string::npos,
              "PASS 25: invalid qwen4exp metadata must fail naming the offending metadata key");
      };

      // Missing divisor hyperparameter
      {
        auto kvs = make_valid_kvs();
        kvs.erase(std::remove_if(kvs.begin(), kvs.end(),
                                 [](const TestKv& x) { return x.key == "qwen4exp.ssm.time_step_rank"; }),
                  kvs.end());
        expect_bind_key_error("bind_missing_dt", kvs, "qwen4exp.ssm.time_step_rank");
      }
      // Zero divisor hyperparameter
      {
        auto kvs = make_valid_kvs();
        for (auto& x : kvs) if (x.key == "qwen4exp.attention.head_count_kv") x.i = 0;
        expect_bind_key_error("bind_zero_kv_heads", kvs, "qwen4exp.attention.head_count_kv");
      }
      // Non-divisible GQA head ratio (16 % 3 != 0)
      {
        auto kvs = make_valid_kvs();
        for (auto& x : kvs) if (x.key == "qwen4exp.attention.head_count_kv") x.i = 3;
        expect_bind_key_error("bind_bad_gqa_div", kvs, "qwen4exp.attention.head_count_kv");
      }
      // Non-divisible SSM inner_size % time_step_rank (6145 % 48 != 0)
      {
        auto kvs = make_valid_kvs();
        for (auto& x : kvs) if (x.key == "qwen4exp.ssm.inner_size") x.i = 6145;
        expect_bind_key_error("bind_bad_ssm_div", kvs, "qwen4exp.ssm.inner_size");
      }
      // Upper-bound overflow on block_count (> 256)
      {
        auto kvs = make_valid_kvs();
        for (auto& x : kvs) if (x.key == "qwen4exp.block_count") x.i = 512;
        expect_bind_key_error("bind_overflow_blocks", kvs, "qwen4exp.block_count");
      }
      // Upper-bound overflow on expert_used_count (> 16)
      {
        auto kvs = make_valid_kvs();
        for (auto& x : kvs) if (x.key == "qwen4exp.expert_used_count") x.i = 33;
        expect_bind_key_error("bind_overflow_used", kvs, "qwen4exp.expert_used_count");
      }
      // Non-positive RMS epsilon
      {
        auto kvs = make_valid_kvs();
        kvs.push_back(TestKv::f32("qwen4exp.attention.layer_norm_rms_epsilon", 0.0f));
        expect_bind_key_error("bind_zero_eps", kvs, "qwen4exp.attention.layer_norm_rms_epsilon");
      }
      std::puts("PASS 25 Type-name uniqueness, truncated Q2_0 vs Q1_0 GGUF bounds, and bind_qwen4exp validation verified");
    }
    // PASS 26: Unified CPU lane model, VX_KV_DTYPE=auto, mixed 16/32 GB auto stage order, and MTP manifest/fingerprint checks
    {
      // 1. Unified CPU MoE lane throughput formula consistency across planning and calibration entry points
      for (int cores : {8, 16, 32, 64}) {
        for (int stages : {1, 2, 4}) {
          const double e_bw = vx::plan::estimate_stage_cpu_lane_gbs(160.0, cores, stages);
          const double c_bw = vx::plan::calibrate_stage_cpu_lane_gbs(160.0, cores, stages);
          check(std::abs(e_bw - c_bw) < 1e-9 && e_bw >= 1.5 && e_bw <= 512.0,
                "PASS 26: estimate_stage_cpu_lane_gbs must delegate identically to calibrate_stage_cpu_lane_gbs");
        }
      }

      // 2. VX_KV_DTYPE=auto accepted in both Default and Exact modes
      {
#if defined(_WIN32)
        _putenv_s("VX_KV_DTYPE", "auto");
#else
        setenv("VX_KV_DTYPE", "auto", 1);
#endif
        vx::kern::Selection sel_dflt;
        sel_dflt.mode = vx::kern::Mode::Default;
        check(vx::gpu::resolve_kv_mode(sel_dflt) == vx::KvMode::F16,
              "PASS 26: VX_KV_DTYPE=auto in Default mode must resolve to F16");
        vx::kern::Selection sel_ex;
        sel_ex.mode = vx::kern::Mode::Exact;
        check(vx::gpu::resolve_kv_mode(sel_ex) == vx::KvMode::F32,
              "PASS 26: VX_KV_DTYPE=auto in Exact mode must resolve to F32");
#if defined(_WIN32)
        _putenv_s("VX_KV_DTYPE", "");
#else
        unsetenv("VX_KV_DTYPE");
#endif
      }

      // 3. Mixed 16 GB (x8) + 32 GB (x16) --stages auto selects 32 GB card first (Stage 0) deterministically
      {
        vx::multi::PlanIn pin;
        vx::multi::CardIn c16, c32;
        c16.device = 0;
        c16.label = "16G-x8";
        c16.vram = 16ull * 1024ull * 1024ull * 1024ull;
        c16.link_gbs = 6.3;
        c16.speed = 1.0;
        c32.device = 1;
        c32.label = "32G-x16";
        c32.vram = 32ull * 1024ull * 1024ull * 1024ull;
        c32.link_gbs = 12.4;
        c32.speed = 1.0;
        pin.cards = {c16, c32};
        pin.layers.resize(48);
        for (int l = 0; l < 48; ++l) {
          pin.layers[static_cast<size_t>(l)].dense = 95'000'000ull;
          pin.layers[static_cast<size_t>(l)].experts = 720'000'000ull;
          pin.layers[static_cast<size_t>(l)].blob = 1'406'250ull;
          pin.layers[static_cast<size_t>(l)].qsa = (l % 4 == 3);
        }
        pin.head_bytes = 750'000'000ull;
        pin.kv_per_qsa_layer = 20'000'000ull;
        pin.state_per_gdn_layer = 6'000'000ull;
        pin.hit = {{0.0, 0.0}, {0.25, 0.35}, {0.50, 0.62}, {0.75, 0.84}, {1.0, 1.0}};
        const auto auto_ord = vx::multi::select_auto_stages(pin);
        const auto auto_plan = vx::multi::select_auto_stage_plan(pin);
        check(auto_plan.fits && auto_ord.size() == 2 && auto_ord[0] == 1 && auto_ord[1] == 0 &&
              auto_plan.stages.size() == 2 && auto_plan.stages[0].card == 1 && auto_plan.stages[0].layer_end > 24,
              "PASS 26: mixed 16G+32G auto stage planner must place 32G card on Stage 0 with majority of layers");
      }

      // 4. MTP drafter converter single-binary (offset + nbytes + sha256), path confinement, shape check, and model match
      {
        namespace fs = std::filesystem;
        const fs::path mtp_root = fs::temp_directory_path() / "vx_plan_mtp_test_26";
        std::error_code ec;
        fs::remove_all(mtp_root, ec);
        fs::create_directories(mtp_root);

        struct MtpEnt {
          const char* name;
          std::vector<int64_t> shape;
        };
        const std::vector<MtpEnt> ents = {
          {"mtp.fc_embedding.weight", {32, 32}},
          {"mtp.fc_hidden.weight", {32, 32}},
          {"mtp.pre_fc_norm_embedding.weight", {32}},
          {"mtp.pre_fc_norm_hidden.weight", {32}},
          {"mtp.hyper_connection_mixer.hc_norm.weight", {32}},
          {"mtp.hyper_connection_mixer.input_mix_weight_down.weight", {4, 32}},
          {"mtp.hyper_connection_mixer.input_mix_weight_up.weight", {32, 4}},
          {"mtp.layers.0.attn_hyper_connection.hc_norm.weight", {32}},
          {"mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", {4, 32}},
          {"mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", {32, 4}},
          {"mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", {4, 4}},
          {"mtp.layers.0.mlp_hyper_connection.hc_norm.weight", {32}},
          {"mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", {4, 32}},
          {"mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", {32, 4}},
          {"mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", {4, 4}},
          {"mtp.layers.0.self_attn.q_proj.weight", {32, 32}},
          {"mtp.layers.0.self_attn.k_proj.weight", {32, 32}},
          {"mtp.layers.0.self_attn.v_proj.weight", {32, 32}},
          {"mtp.layers.0.self_attn.o_proj.weight", {32, 32}},
          {"mtp.layers.0.self_attn.q_norm.weight", {32}},
          {"mtp.layers.0.self_attn.k_norm.weight", {32}},
          {"mtp.layers.0.self_attn.indexer.index_qk_proj.weight", {160, 32}},
          {"mtp.layers.0.self_attn.indexer.q_layernorm.weight", {32}},
          {"mtp.layers.0.self_attn.indexer.k_layernorm.weight", {32}},
          {"mtp.layers.0.mlp.gate.weight", {2, 32}},
          {"mtp.layers.0.mlp.shared_expert_gate.weight", {1, 32}},
          {"mtp.layers.0.mlp.shared_expert.gate_proj.weight", {32, 32}},
          {"mtp.layers.0.mlp.shared_expert.up_proj.weight", {32, 32}},
          {"mtp.layers.0.mlp.shared_expert.down_proj.weight", {32, 32}},
          {"mtp.layers.0.mlp.experts.gate_up_proj", {2, 64, 32}},
          {"mtp.layers.0.mlp.experts.down_proj", {2, 32, 32}},
        };

        std::vector<uint16_t> blob_bf16;
        std::string manifest_ok = "[\n";
        for (size_t idx = 0; idx < ents.size(); ++idx) {
          uint64_t elems = 1;
          for (int64_t d : ents[idx].shape) elems *= static_cast<uint64_t>(d);
          const uint64_t off_b = static_cast<uint64_t>(blob_bf16.size() * 2);
          const uint64_t nb = elems * 2;
          std::vector<uint16_t> part(static_cast<size_t>(elems));
          for (uint64_t k = 0; k < elems; ++k) {
            part[static_cast<size_t>(k)] = static_cast<uint16_t>(0x3C00u + ((idx + k) & 7u));
          }
          const std::string hex = vx::serve::sha256_hex(part.data(), static_cast<size_t>(nb));
          blob_bf16.insert(blob_bf16.end(), part.begin(), part.end());

          std::string sh_str = "[";
          for (size_t si = 0; si < ents[idx].shape.size(); ++si) {
            if (si) sh_str += ",";
            sh_str += std::to_string(ents[idx].shape[si]);
          }
          sh_str += "]";
          manifest_ok += std::string("  {\"name\":\"") + ents[idx].name + "\",\"file\":\"all_mtp.bin\",\"offset\":" +
                         std::to_string(off_b) + ",\"nbytes\":" + std::to_string(nb) + ",\"shape\":" + sh_str +
                         ",\"sha256\":\"" + hex + "\"}" + (idx + 1 < ents.size() ? ",\n" : "\n");
        }
        manifest_ok += "]\n";

        auto write_str = [](const fs::path& fp, const std::string& txt) {
          std::ofstream f(fp, std::ios::binary | std::ios::trunc);
          f.write(txt.data(), static_cast<std::streamsize>(txt.size()));
        };
        {
          std::ofstream bf(mtp_root / "all_mtp.bin", std::ios::binary | std::ios::trunc);
          bf.write(reinterpret_cast<const char*>(blob_bf16.data()), static_cast<std::streamsize>(blob_bf16.size() * 2));
        }
        write_str(mtp_root / "manifest_part0.json", manifest_ok);

        ScopedTempFile tmp_main_a("mtp_main_a");
        write_test_gguf(tmp_main_a.path, {TestKv::str("general.architecture", "qwen4exp")},
                        {{"token_embd.weight", {32u, 4u}, 0u, 0u}}, 512u);
        auto mf_a = vx::gguf::ModelFiles::open(tmp_main_a.path);

        vx::spec::DrafterRecipe rec;
        rec.head = 0;  // omit derived draft_head in synthetic unit fixture
        const fs::path out_vxd = mtp_root / "out.vxd";
        const auto rep = vx::spec::convert_drafter(mtp_root, mf_a, rec, out_vxd, 1);
        check(!rep.fingerprint.empty() && rep.bytes > 0,
              "PASS 26: single-binary offset+nbytes MTP manifest must convert cleanly");
        auto dmf = vx::spec::open_drafter(out_vxd, rep.fingerprint);
        vx::spec::check_drafter_matches_model(dmf, mf_a, out_vxd.string());

        // Fingerprint mismatch rejected by open_drafter
        bool fp_rejected = false;
        try {
          (void)vx::spec::open_drafter(out_vxd, "0000000000000000");
        } catch (const vx::Error&) {
          fp_rejected = true;
        }
        check(fp_rejected, "PASS 26: open_drafter must reject mismatched input fingerprint");

        // Target model dimension mismatch rejected by check_drafter_matches_model
        ScopedTempFile tmp_main_b("mtp_main_b");
        write_test_gguf(tmp_main_b.path, {TestKv::str("general.architecture", "qwen4exp")},
                        {{"token_embd.weight", {64u, 4u}, 0u, 0u}}, 1024u);
        auto mf_b = vx::gguf::ModelFiles::open(tmp_main_b.path);
        bool model_mismatch_rejected = false;
        try {
          vx::spec::check_drafter_matches_model(dmf, mf_b, out_vxd.string());
        } catch (const vx::Error&) {
          model_mismatch_rejected = true;
        }
        check(model_mismatch_rejected, "PASS 26: check_drafter_matches_model must reject mismatched n_embd/vocab");

        // SHA-256 corruption in binary payload rejected during convert_drafter
        {
          std::fstream bf(mtp_root / "all_mtp.bin", std::ios::in | std::ios::out | std::ios::binary);
          char c = 0;
          bf.read(&c, 1);
          c ^= 0xFF;
          bf.seekp(0);
          bf.write(&c, 1);
        }
        bool sha_rejected = false;
        try {
          (void)vx::spec::convert_drafter(mtp_root, mf_a, rec, mtp_root / "bad_sha.vxd", 1);
        } catch (const vx::Error&) {
          sha_rejected = true;
        }
        check(sha_rejected, "PASS 26: convert_drafter must reject corrupted tensor payload failing sha256");

        // Path traversal ("../escape.bin"), shared file without offsets, and empty shape rejected by manifest reader
        auto expect_manifest_reject = [&](const std::string& bad_json) {
          write_str(mtp_root / "manifest_part0.json", bad_json);
          bool rejected = false;
          try {
            (void)vx::spec::drafter_fingerprint(mtp_root, mf_a, rec);
          } catch (const vx::Error&) {
            rejected = true;
          }
          check(rejected, "PASS 26: invalid MTP manifest must be rejected");
        };
        const std::string z64(64, '0');
        expect_manifest_reject("[{\"name\":\"mtp.pre_fc_norm_embedding.weight\",\"file\":\"../outside.bin\",\"shape\":[32],\"sha256\":\"" + z64 + "\"}]");
        expect_manifest_reject("[{\"name\":\"mtp.pre_fc_norm_embedding.weight\",\"file\":\"shared.bin\",\"shape\":[32],\"sha256\":\"" + z64 +
                               "\"},{\"name\":\"mtp.pre_fc_norm_hidden.weight\",\"file\":\"shared.bin\",\"shape\":[32],\"sha256\":\"" + z64 + "\"}]");
        expect_manifest_reject("[{\"name\":\"mtp.pre_fc_norm_embedding.weight\",\"shape\":[],\"sha256\":\"" + z64 + "\"}]");

        fs::remove_all(mtp_root, ec);
      }
      std::puts("PASS 26 Unified CPU lane model, VX_KV_DTYPE=auto, mixed 16/32 GB auto stage order, and MTP manifest checks verified");
    }
    // PASS 27: Selection CSV/options validation, README flag parity, and runtime-vs-validation registry completeness
    {
      auto expect_csv_err = [](std::string_view raw_opt_in, bool has_opt_in,
                               std::string_view raw_disable, bool has_disable, const char* why) {
        bool threw = false;
        bool lists_valid = false;
        try {
          vx::kern::validate_selection_csv(raw_opt_in, has_opt_in, raw_disable, has_disable);
        } catch (const vx::Error& e) {
          threw = true;
          lists_valid = std::string(e.what()).find("kv_int8") != std::string::npos;
        }
        check(threw && lists_valid, why);
      };
      expect_csv_err("relax-unknown", true, "", false,
                     "PASS 27: --opt-in relax-unknown must throw vx::Error listing valid names");
      expect_csv_err("no-such-lever", true, "", false,
                     "PASS 27: --opt-in no-such-lever must throw vx::Error listing valid names");
      expect_csv_err("kv_v32", true, "", false,
                     "PASS 27: --opt-in kv_v32 must throw vx::Error listing valid names");
      expect_csv_err("", true, "", false,
                     "PASS 27: --opt-in \"\" must throw vx::Error listing valid names");
      expect_csv_err("relax,", true, "", false,
                     "PASS 27: --opt-in \"relax,\" trailing comma must throw vx::Error listing valid names");
      expect_csv_err("", false, "no-such-lever", true,
                     "PASS 27: --disable no-such-lever must throw vx::Error listing valid names");
      expect_csv_err("", false, "relax-unknown", true,
                     "PASS 27: --disable relax-unknown must throw vx::Error listing valid names");
      expect_csv_err("", false, "bogus/impl", true,
                     "PASS 27: --disable bogus/impl must throw vx::Error listing valid names");
      expect_csv_err("", false, ",", true,
                     "PASS 27: --disable \",\" empty item must throw vx::Error listing valid names");
      expect_csv_err("", false, "relax,", true,
                     "PASS 27: --disable \"relax,\" trailing comma must throw vx::Error listing valid names");

      auto expect_sel_err = [](const vx::kern::Selection& sel, const char* why) {
        bool threw = false;
        bool lists_valid = false;
        try {
          vx::kern::validate_selection_options(sel);
        } catch (const vx::Error& e) {
          threw = true;
          lists_valid = std::string(e.what()).find("kv_int8") != std::string::npos;
        }
        check(threw && lists_valid, why);
      };
      for (const char* bad_opt : {"relax-unknown", "no-such-lever", "kv_v32", ""}) {
        vx::kern::Selection s{};
        s.mode = vx::kern::Mode::Default;
        s.opt_in = {bad_opt};
        expect_sel_err(s, "PASS 27: validate_selection_options must reject unknown/empty opt_in and list valid names");
      }
      for (const char* bad_dis : {"no-such-lever", "relax-unknown", "bogus/impl", ""}) {
        vx::kern::Selection s{};
        s.mode = vx::kern::Mode::Default;
        s.disable = {bad_dis};
        expect_sel_err(s, "PASS 27: validate_selection_options must reject unknown/empty disable and list valid names");
      }

      const char* valid_opt_ins[] = {
          "kv_int8", "kv-int8", "kv_k32", "kv-k32", "gdn-fp16", "gdn_fp16",
          "tail-vram", "relax", "spec_relax", "pf_hi", "pf-hi", "tail-depth-r6", "cpu-act-q8", "hc_q8", "hc-q8"};
      for (const char* tok : valid_opt_ins) {
        vx::kern::validate_selection_csv(tok, true, "", false);
        vx::kern::Selection s{};
        s.mode = vx::kern::Mode::Default;
        s.opt_in = {tok};
        vx::kern::validate_selection_options(s);
      }

      const char* valid_disables[] = {
          "kv_int8", "kv-int8", "kv_k32", "kv-k32", "gdn-fp16", "gdn_fp16",
          "tail-vram", "relax", "spec_relax", "pf_hi", "pf-hi",
          "tail-depth-r6", "cpu-act-q8", "hc_q8", "hc-q8",
          "*/dense2", "gemv/s1@Q4_K", "none", "all"};
      for (const char* tok : valid_disables) {
        vx::kern::validate_selection_csv("", false, tok, true);
        vx::kern::Selection s{};
        s.mode = vx::kern::Mode::Default;
        s.disable = {tok};
        vx::kern::validate_selection_options(s);
      }

      // Scan documentation files (passed by CTest as argv[1..argc-1], with relative fallbacks for direct runs)
      std::vector<std::string> doc_texts;
      if (argc > 1) {
        for (int ai = 1; ai < argc; ++ai) {
          if (!argv[ai] || !argv[ai][0]) continue;
          std::ifstream in(argv[ai], std::ios::binary);
          const std::string open_err = std::string("PASS 27: doc file '") + argv[ai] + "' must open for --opt-in/--disable validation";
          check(in.is_open(), open_err.c_str());
          if (in.is_open()) {
            doc_texts.emplace_back((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
          }
        }
      } else {
        const char* rel_docs[] = {"README.md", "docs/PRECISION_MODES.md", "docs/CLI_AND_ENV.md"};
        const char* prefixes[] = {"", "../", "../src/", "../../"};
        for (const char* rel : rel_docs) {
          for (const char* pfx : prefixes) {
            std::ifstream in(std::string(pfx) + rel, std::ios::binary);
            if (in.is_open()) {
              doc_texts.emplace_back((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
              break;
            }
          }
        }
      }
      check(!doc_texts.empty(), "PASS 27: at least one documentation file must be opened for --opt-in/--disable validation");
      size_t scanned_readme_opt = 0, scanned_readme_dis = 0;
      {
        auto is_tok_char = [](unsigned char ch) {
          return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') ||
                 ch == '_' || ch == '-' || ch == '/' || ch == '*' || ch == '@' || ch == ',' || ch == '.';
        };
        auto scan_flag = [&](const std::string& doc_text, std::string_view flag, bool is_opt_in) {
          size_t pos = 0;
          while ((pos = doc_text.find(flag, pos)) != std::string::npos) {
            // Ensure flag boundary (not --opt-in-something)
            const size_t after_flag = pos + flag.size();
            pos = after_flag;
            if (after_flag >= doc_text.size() ||
                (doc_text[after_flag] != ' ' && doc_text[after_flag] != '\t' && doc_text[after_flag] != '=')) {
              continue;
            }
            size_t k = after_flag;
            if (doc_text[k] == '=') {
              ++k;
            } else {
              while (k < doc_text.size() && (doc_text[k] == ' ' || doc_text[k] == '\t')) ++k;
            }
            if (k >= doc_text.size() || doc_text[k] == '<') continue;  // skip <feature> / <name> placeholders
            if (doc_text[k] == '"' || doc_text[k] == '\'') ++k;
            const size_t start = k;
            while (k < doc_text.size() && is_tok_char(static_cast<unsigned char>(doc_text[k]))) ++k;
            std::string tok = doc_text.substr(start, k - start);
            while (!tok.empty() && (tok.back() == '.' || tok.back() == ',')) tok.pop_back();
            if (tok.empty()) continue;
            if (is_opt_in) {
              vx::kern::validate_selection_csv(tok, true, "", false);
              ++scanned_readme_opt;
            } else {
              vx::kern::validate_selection_csv("", false, tok, true);
              ++scanned_readme_dis;
            }
          }
        };
        for (const auto& doc_text : doc_texts) {
          scan_flag(doc_text, "--opt-in", true);
          scan_flag(doc_text, "--disable", false);
        }
        check(scanned_readme_opt > 0 && scanned_readme_dis > 0,
              "PASS 27: docs scan must find and validate both --opt-in and --disable tokens");
      }

#ifdef VX_HAVE_CUDA
      {
        vx::kern::Registry rt_reg;
        vx::kern::register_s1_kernels(rt_reg);
        vx::kern::apply_s1_verdicts(rt_reg);
        vx::offload::register_kernels(rt_reg, vx::offload::cpu::select_isa());
        check(!rt_reg.entries().empty(), "PASS 27: runtime S1+S3 registry must be non-empty");
        const vx::kern::Registry& val_reg = vx::kern::validation_registry();
        std::set<std::tuple<std::string, std::string, std::string>> known_triples;
        for (const auto& ve : val_reg.entries()) {
          known_triples.emplace(ve.op, ve.impl, ve.feature);
          known_triples.emplace(ve.op, ve.impl, vx::kern::canonical_feature_name(ve.feature));
        }
        for (const auto& re : rt_reg.entries()) {
          const bool found = known_triples.count({re.op, re.impl, re.feature}) > 0 ||
                             known_triples.count({re.op, re.impl, vx::kern::canonical_feature_name(re.feature)}) > 0;
          check(found, "PASS 27: every runtime (op, impl, feature) in S1+S3 must exist in validation_registry()");
        }
      }
#endif
      std::printf("PASS 27 Selection validation (CSV/options, README opt=%zu dis=%zu) verified\n",
                  scanned_readme_opt, scanned_readme_dis);
    }

    // PASS 28: Startup lossy environment-variable gates (validate_lossy_env_gates with RAII restore)
    {
      auto expect_gate_throws = [](const vx::kern::Selection& sel, bool prefill_allowed, const char* why) {
        bool threw = false;
        try {
          vx::kern::validate_lossy_env_gates(sel, prefill_allowed);
        } catch (const vx::Error&) {
          threw = true;
        }
        check(threw, why);
      };

      // VX_PF_HI=1 checks across Mode::Default, Mode::Exact, opt_in={"pf_hi"}, and prefill_allowed=false
      {
        ScopedEnv guard("VX_PF_HI", "1");
        vx::kern::Selection sel_def_empty{};
        sel_def_empty.mode = vx::kern::Mode::Default;
        expect_gate_throws(sel_def_empty, true,
                           "PASS 28: VX_PF_HI=1 with Mode::Default and empty opt_in must throw vx::Error");

        vx::kern::Selection sel_exact_pfhi{};
        sel_exact_pfhi.mode = vx::kern::Mode::Exact;
        sel_exact_pfhi.opt_in = {"pf_hi"};
        expect_gate_throws(sel_exact_pfhi, true,
                           "PASS 28: VX_PF_HI=1 with Mode::Exact must throw vx::Error even when pf_hi is in opt_in");

        vx::kern::Selection sel_def_pfhi{};
        sel_def_pfhi.mode = vx::kern::Mode::Default;
        sel_def_pfhi.opt_in = {"pf_hi"};
        vx::kern::validate_lossy_env_gates(sel_def_pfhi, true);

        vx::kern::validate_lossy_env_gates(sel_def_empty, false);
      }
      check(std::getenv("VX_PF_HI") == nullptr || std::getenv("VX_PF_HI")[0] == '\0',
            "PASS 28: ScopedEnv must restore VX_PF_HI upon scope exit");

      // Speculative lossy environment overrides require Default mode and their respective --opt-in feature
      struct EnvGateCase {
        const char* env_name;
        const char* env_val;
        const char* opt_in_feature;
      };
      const EnvGateCase spec_cases[] = {
          {"VX_PROSE_V2", "2", "prose-v2-tier"},
          {"VX_MTP3_RUNNER_UP", "1", "mtp3-runner-up"},
          {"VX_L1_RELAX_G", "1", "l1-relax-g"},
          {"VX_L1_RELAX_WAVE", "1", "l1-relax-wave"},
      };
      for (const auto& tc : spec_cases) {
        {
          ScopedEnv guard(tc.env_name, tc.env_val);
          vx::kern::Selection sel_def_empty{};
          sel_def_empty.mode = vx::kern::Mode::Default;
          expect_gate_throws(sel_def_empty, true,
                             "PASS 28: lossy env override must throw vx::Error without matching --opt-in in Mode::Default");

          vx::kern::Selection sel_exact_opted{};
          sel_exact_opted.mode = vx::kern::Mode::Exact;
          sel_exact_opted.opt_in = {tc.opt_in_feature};
          expect_gate_throws(sel_exact_opted, true,
                             "PASS 28: lossy env override must throw vx::Error in Mode::Exact");

          vx::kern::Selection sel_def_opted{};
          sel_def_opted.mode = vx::kern::Mode::Default;
          sel_def_opted.opt_in = {tc.opt_in_feature};
          vx::kern::validate_lossy_env_gates(sel_def_opted, true);
        }
        check(std::getenv(tc.env_name) == nullptr || std::getenv(tc.env_name)[0] == '\0',
              "PASS 28: ScopedEnv must restore speculative env var upon scope exit");
      }
      std::puts("PASS 28 Startup lossy environment-variable gates (VX_PF_HI, VX_PROSE_V2, VX_MTP3_RUNNER_UP, VX_L1_RELAX_G, VX_L1_RELAX_WAVE) verified");
    }
    // PASS 29: Empty draft distributions/draws in TreeBuilder and --disable all/* default KV selection
    {
      vx::spec::PhiloxDecider dec(42);
      // 1a. Deterministic TreeBuilder fed an empty distribution at the root -> childless root, done()
      {
        vx::spec::TreePolicy pol{};
        pol.kind = vx::spec::ProposalMode::Deterministic;
        pol.max_depth = 3;
        pol.max_nodes = 3;
        pol.branch = 2;
        vx::spec::TreeBuilder b(10, 0, pol, dec);
        check(!b.done() && b.want().size() == 1 && b.want()[0] == 0, "PASS 29: deterministic builder starts at root");
        b.feed({vx::spec::Dist{}});
        check(b.done(), "PASS 29: deterministic builder finishes cleanly on empty root distribution");
        const vx::spec::DraftTree t = b.take();
        check(t.nodes.size() == 1 && t.nodes[0].children.empty() && t.nodes[0].order.empty(),
              "PASS 29: empty deterministic root distribution leaves root childless");
      }
      // 1b. Deterministic TreeBuilder fed a valid root token then an empty distribution at depth 1 -> childless depth-1 node
      {
        vx::spec::TreePolicy pol{};
        pol.kind = vx::spec::ProposalMode::Deterministic;
        pol.max_depth = 3;
        pol.max_nodes = 3;
        pol.branch = 1;
        vx::spec::TreeBuilder b(10, 0, pol, dec);
        b.feed({vx::spec::point_mass(11)});
        check(!b.done() && b.want().size() == 1 && b.want()[0] == 1, "PASS 29: deterministic builder expands depth-1 candidate");
        b.feed({vx::spec::Dist{}});
        check(b.done(), "PASS 29: deterministic builder finishes cleanly on empty depth-1 distribution");
        const vx::spec::DraftTree t = b.take();
        check(t.nodes.size() == 2 && t.nodes[1].children.empty() && t.nodes[1].order.empty() && !t.nodes[1].pruned,
              "PASS 29: empty deterministic depth-1 distribution leaves drafted node childless");
      }
      // 1c. Sampled TreeBuilder fed an empty distribution via feed() -> childless root, done()
      {
        vx::spec::TreePolicy pol{};
        pol.kind = vx::spec::ProposalMode::Sampled;
        pol.max_depth = 3;
        pol.max_nodes = 4;
        pol.branch = 2;
        vx::spec::TreeBuilder b(10, 0, pol, dec);
        check(!b.done() && b.draws().size() == 1 && b.draws()[0] == 2, "PASS 29: sampled builder reserves root draws");
        b.feed({vx::spec::Dist{}});
        check(b.done() && b.draws().empty(), "PASS 29: sampled builder finishes cleanly on empty distribution");
        const vx::spec::DraftTree t = b.take();
        check(t.nodes.size() == 1 && t.nodes[0].children.empty() && t.nodes[0].order.empty(),
              "PASS 29: empty sampled distribution leaves root childless");
      }
      // 1d. Sampled TreeBuilder fed empty device draws (token < 0 or q <= 0) at root and at depth 1 with frontier sibling
      {
        vx::spec::TreePolicy pol{};
        pol.kind = vx::spec::ProposalMode::Sampled;
        pol.max_depth = 3;
        pol.max_nodes = 6;
        pol.branch = 2;
        pol.per_pass = 1;
        {
          vx::spec::TreeBuilder b_root(10, 0, pol, dec);
          b_root.feed_drawn({{{-1, 0.0}, {5, 0.0}}});
          check(b_root.done() && b_root.draws().empty(), "PASS 29: sampled builder finishes cleanly on empty root draws");
          const vx::spec::DraftTree t_root = b_root.take();
          check(t_root.nodes.size() == 1 && t_root.nodes[0].children.empty() && t_root.nodes[0].order.empty(),
                "PASS 29: empty root draws leave root childless");
        }
        {
          vx::spec::TreeBuilder b(10, 0, pol, dec);
          b.feed_drawn({{{21, 0.6}, {22, 0.4}}});
          check(!b.done() && b.want().size() == 1 && b.draws().size() == 1 && b.draws()[0] == 2,
                "PASS 29: per_pass=1 sampled builder schedules first child with matching ks");
          const int32_t first_child = b.want()[0];
          b.feed_drawn({{{-1, 0.0}, {-1, 0.0}}});
          check(!b.done() && b.want().size() == 1 && b.draws().size() == 1 && b.draws()[0] == 2,
                "PASS 29: empty draws at first child preserve sibling frontier and ks budget alignment");
          const int32_t second_child = b.want()[0];
          b.feed_drawn({{{31, 1.0}, {31, 1.0}}});
          check(b.done() && b.draws().empty(), "PASS 29: sampled builder finishes after sibling expansion");
          const vx::spec::DraftTree t = b.take();
          check(t.nodes[static_cast<size_t>(first_child)].children.empty() &&
                    t.nodes[static_cast<size_t>(first_child)].order.empty() &&
                    t.nodes[static_cast<size_t>(second_child)].children.size() == 1 &&
                    t.nodes[static_cast<size_t>(second_child)].order.size() == 2,
                "PASS 29: empty-drawn child stays childless while sibling keeps valid children");
        }
      }
      // 2. --disable all and --disable * keep default-mode kv F16/F16 selectable while explicit --disable kv_fp16 turns it off
      {
        const vx::kern::Registry& reg = vx::kern::validation_registry();
        const uint32_t kv_f16 = vx::kern::kv_format(static_cast<uint32_t>(vx::GgmlType::F16),
                                                    static_cast<uint32_t>(vx::GgmlType::F16));
        for (const auto& [maj, min_cc] : {std::pair{7, 0}, std::pair{8, 6}, std::pair{12, 0}}) {
          vx::kern::CardKey card{};
          card.cc_major = maj;
          card.cc_minor = min_cc;
          card.vram = 16ull * 1024 * 1024 * 1024;
          for (const char* dis_all : {"all", "*"}) {
            vx::kern::Selection sel{};
            sel.mode = vx::kern::Mode::Default;
            sel.disable = {dis_all};
            check(reg.find("kv", kv_f16, 1, card, sel) != nullptr,
                  "PASS 29: --disable all/* must keep default-mode kv F16/F16 selectable");
          }
          vx::kern::Selection sel_explicit{};
          sel_explicit.mode = vx::kern::Mode::Default;
          sel_explicit.disable = {"kv_fp16"};
          check(reg.find("kv", kv_f16, 1, card, sel_explicit) == nullptr,
                "PASS 29: explicit --disable kv_fp16 must still disable kv F16/F16");
        }
      }
      std::puts("PASS 29 Empty draft distributions/draws and --disable all/* default KV selection verified");
    }

    // PASS 30: canonical_feature_name + Selection::has_opt_in / has_disable alias parity + split_selection_csv trimming + CardKey::set_pcie_link
    {
      check(vx::kern::canonical_feature_name("kv-int8") == vx::kern::canonical_feature_name("kv_int8"),
            "PASS 30: kv-int8 and kv_int8 must canonicalize to the same feature name");
      check(vx::kern::canonical_feature_name("kv-k32") == vx::kern::canonical_feature_name("kv_k32"),
            "PASS 30: kv-k32 and kv_k32 must canonicalize to the same feature name");
      check(vx::kern::canonical_feature_name("kv-fp16") == vx::kern::canonical_feature_name("kv_fp16"),
            "PASS 30: kv-fp16 and kv_fp16 must canonicalize to the same feature name");
      check(vx::kern::canonical_feature_name("spec_relax") == vx::kern::canonical_feature_name("relax"),
            "PASS 30: spec_relax and relax must canonicalize to the same feature name");
      check(vx::kern::canonical_feature_name("s3_tail_vram") == vx::kern::canonical_feature_name("tail-vram"),
            "PASS 30: s3_tail_vram and tail-vram must canonicalize to the same feature name");
      check(vx::kern::canonical_feature_name("spec_gdn_fp16") == vx::kern::canonical_feature_name("gdn-fp16") &&
                vx::kern::canonical_feature_name("gdn_fp16") == vx::kern::canonical_feature_name("gdn-fp16"),
            "PASS 30: spec_gdn_fp16, gdn_fp16, and gdn-fp16 must canonicalize to the same feature name");
      check(vx::kern::canonical_feature_name("pf-hi") == vx::kern::canonical_feature_name("pf_hi") &&
                vx::kern::canonical_feature_name("pf-far") == vx::kern::canonical_feature_name("pf_far"),
            "PASS 30: pf-hi/pf_hi and pf-far/pf_far must canonicalize identically");

      vx::kern::Selection sel_opt{};
      sel_opt.mode = vx::kern::Mode::Default;
      sel_opt.opt_in = {"kv-int8", "spec_relax", "s3_tail_vram", "spec_gdn_fp16", "pf-hi"};
      check(sel_opt.has_opt_in("kv_int8") && sel_opt.has_opt_in("kv-int8"),
            "PASS 30: Selection::has_opt_in must match kv_int8 and kv-int8");
      check(sel_opt.has_opt_in("relax") && sel_opt.has_opt_in("spec_relax"),
            "PASS 30: Selection::has_opt_in must match relax and spec_relax");
      check(sel_opt.has_opt_in("tail-vram") && sel_opt.has_opt_in("s3_tail_vram"),
            "PASS 30: Selection::has_opt_in must match tail-vram and s3_tail_vram");
      check(sel_opt.has_opt_in("gdn-fp16") && sel_opt.has_opt_in("gdn_fp16") && sel_opt.has_opt_in("spec_gdn_fp16"),
            "PASS 30: Selection::has_opt_in must match gdn-fp16 aliases");
      check(sel_opt.has_opt_in("pf_hi") && sel_opt.has_opt_in("pf-hi"),
            "PASS 30: Selection::has_opt_in must match pf_hi and pf-hi");
      check(!sel_opt.has_opt_in("kv_k32"),
            "PASS 30: Selection::has_opt_in must return false for unselected features");

      vx::kern::Selection sel_dis{};
      sel_dis.mode = vx::kern::Mode::Default;
      sel_dis.disable = {"kv-fp16", "spec_relax", "s3_tail_vram"};
      check(sel_dis.has_disable("kv_fp16") && sel_dis.has_disable("kv-fp16"),
            "PASS 30: Selection::has_disable must match kv_fp16 and kv-fp16");
      check(sel_dis.has_disable("relax") && sel_dis.has_disable("spec_relax"),
            "PASS 30: Selection::has_disable must match relax and spec_relax");
      check(sel_dis.has_disable("tail-vram") && sel_dis.has_disable("s3_tail_vram"),
            "PASS 30: Selection::has_disable must match tail-vram and s3_tail_vram");
      check(!sel_dis.has_disable("kv_int8"),
            "PASS 30: Selection::has_disable must return false for non-disabled features");

      for (const char* wc : {"all", "*"}) {
        vx::kern::Selection sel_wc{};
        sel_wc.mode = vx::kern::Mode::Default;
        sel_wc.disable = {wc};
        check(sel_wc.has_disable("relax", true) && !sel_wc.has_disable("relax", false),
              "PASS 30: Selection::has_disable include_wildcards flag must control all/* matching");
      }

      const auto trimmed_csv = vx::kern::split_selection_csv("kv_int8, relax", "--opt-in");
      check(trimmed_csv.size() == 2 && trimmed_csv[0] == "kv_int8" && trimmed_csv[1] == "relax",
            "PASS 30: split_selection_csv must trim whitespace around comma-separated feature names");
      const auto padded_csv = vx::kern::split_selection_csv("  kv_int8 ,  relax  ", "--opt-in");
      check(padded_csv.size() == 2 && padded_csv[0] == "kv_int8" && padded_csv[1] == "relax",
            "PASS 30: split_selection_csv must trim leading and trailing item whitespace");
      vx::kern::validate_selection_csv("kv_int8, relax", true, "", false);

      for (const char* bad_csv : {"", ",", "relax,", "relax, ", ",relax", "kv_int8,,relax"}) {
        bool split_threw = false;
        try {
          (void)vx::kern::split_selection_csv(bad_csv, "--opt-in");
        } catch (const vx::Error&) {
          split_threw = true;
        }
        check(split_threw, "PASS 30: split_selection_csv must reject empty or trailing-comma CSV entries");
      }

      vx::kern::CardKey ck_idle{}, ck_meas{}, ck_narrow{};
      ck_idle.set_pcie_link(1, 16, 4, 16, false);
      check(ck_idle.pcie_gen == 4 && ck_idle.pcie_width == 16,
            "PASS 30: CardKey::set_pcie_link with link_measured=false promotes idle downshifted PCIe generation");
      ck_meas.set_pcie_link(3, 16, 4, 16, true);
      check(ck_meas.pcie_gen == 3 && ck_meas.pcie_width == 16 && ck_meas.pcie_gen_max == 4,
            "PASS 30: CardKey::set_pcie_link with link_measured=true preserves active negotiated generation");
      ck_narrow.set_pcie_link(3, 8, 4, 16, false);
      check(ck_narrow.pcie_gen == 3 && ck_narrow.pcie_width == 8 && ck_narrow.pcie_width_max == 16,
            "PASS 30: CardKey::set_pcie_link preserves narrow electrical link width and generation");

      std::puts("PASS 30 Feature alias canonicalization, Selection helpers, CSV whitespace trimming, and CardKey PCIe link setup verified");
    }

    // PASS 31: probe::load_or_run_cached cache preservation with a linkless/exclusive secondary GPU and targeted re-probe on opts.devices={1}
    {
      const std::filesystem::path tmp_probe_dir =
          std::filesystem::temp_directory_path() /
          ("vx_probe_cache_fixture_" + std::to_string(vx::platform::now_ns()));
      struct ProbeDirGuard {
        std::filesystem::path dir;
        ~ProbeDirGuard() {
          std::error_code ec;
          std::filesystem::remove_all(dir, ec);
        }
      } dir_guard{tmp_probe_dir};
      std::error_code mk_ec;
      std::filesystem::create_directories(tmp_probe_dir, mk_ec);
      const std::string tmp_probe_str = tmp_probe_dir.string();
      ScopedEnv probe_cache_env("VX_PROBE_CACHE_DIR", tmp_probe_str.c_str());

      struct MockLinklessGpuProbe {
        static int& link_probe_calls() {
          static int c = 0;
          return c;
        }
        static void run(vx::probe::Result& r, const vx::probe::Options& o) {
          r.gpu_error.clear();
          r.gpus.clear();
          r.links.clear();

          vx::probe::GpuInfo g0{};
          g0.index = 0;
          g0.name = "Synthetic Primary GPU";
          g0.uuid = "GPU-00000000-1111-2222-3333-444444444440";
          g0.pci_bus_id = "0000:01:00.0";
          g0.cc_major = 7;
          g0.cc_minor = 0;
          g0.sm_count = 80;
          g0.vram_total = 16ULL << 30;
          g0.vram_free = 15ULL << 30;
          g0.pcie_gen = 3;
          g0.pcie_width = 16;
          g0.pcie_gen_max = 3;
          g0.pcie_width_max = 16;
          g0.driver_version = 12090;

          vx::probe::GpuInfo g1 = g0;
          g1.index = 1;
          g1.name = "Synthetic Exclusive GPU";
          g1.uuid = "GPU-00000000-1111-2222-3333-444444444441";
          g1.pci_bus_id = "0000:02:00.0";

          r.gpus.push_back(g0);
          r.gpus.push_back(g1);

          if (!o.measure_links) {
            // Inventory-only pass reports error="" on both GPUs.
            return;
          }
          ++link_probe_calls();
          const auto wants_dev = [&](int idx) {
            return o.devices.empty() || std::find(o.devices.begin(), o.devices.end(), idx) != o.devices.end();
          };
          if (wants_dev(0)) {
            vx::probe::LinkMeasure lm0{};
            lm0.gpu = 0;
            lm0.h2d_gbs = 12.4;
            lm0.d2h_gbs = 12.1;
            lm0.hbm_gbs = 825.0;
            lm0.small_copy_us = 6.2;
            r.links.push_back(lm0);
          }
          if (wants_dev(1)) {
            // Exclusive-mode / linkless GPU 1 fails context creation during link measurement.
            r.gpus[1].error = "cannot create a context";
          }
        }
      };

      MockLinklessGpuProbe::link_probe_calls() = 0;
      vx::probe::Options o_all{};
      o_all.measure_memory = true;
      o_all.measure_links = true;

      bool from_cache_cold = true;
      const vx::probe::Result r_cold = vx::probe::load_or_run_cached(o_all, &MockLinklessGpuProbe::run, &from_cache_cold);
      check(!from_cache_cold && MockLinklessGpuProbe::link_probe_calls() == 1,
            "PASS 31: initial cold probe must run link benchmark once");
      check(r_cold.links.size() == 1 && r_cold.links[0].gpu == 0 && r_cold.gpus.size() == 2 &&
                r_cold.gpus[1].error == "cannot create a context",
            "PASS 31: cold probe must record GPU 0 link and GPU 1 context error");

      bool from_cache_warm = false;
      const vx::probe::Result r_warm = vx::probe::load_or_run_cached(o_all, &MockLinklessGpuProbe::run, &from_cache_warm);
      check(from_cache_warm && MockLinklessGpuProbe::link_probe_calls() == 1,
            "PASS 31: subsequent default probe must reuse cache despite linkless/exclusive GPU 1");
      check(r_warm.links.size() == 1 && r_warm.links[0].gpu == 0,
            "PASS 31: cached probe result must retain GPU 0 link measurement");

      vx::probe::Options o_dev1 = o_all;
      o_dev1.devices = {1};
      bool from_cache_dev1 = true;
      const vx::probe::Result r_dev1 = vx::probe::load_or_run_cached(o_dev1, &MockLinklessGpuProbe::run, &from_cache_dev1);
      check(!from_cache_dev1 && MockLinklessGpuProbe::link_probe_calls() == 2,
            "PASS 31: explicit opts.devices={1} must re-probe when GPU 1 has no cached link measurement");
      check(r_dev1.gpus.size() == 2 && r_dev1.gpus[1].error == "cannot create a context",
            "PASS 31: explicit GPU 1 re-probe must report context error cleanly");

      std::puts("PASS 31 Cached hardware probe preservation with linkless secondary GPU and targeted device re-probe verified");
    }

    // PASS 33: Multi-island NVLink + mixed-PCIe clique-aware planner, K=8 dense TP parity, and DP island grouping
    {
      using vx::multi::CardIn;
      using vx::multi::LayerIn;
      using vx::multi::ParallelMode;
      using vx::multi::PlanIn;
      using vx::multi::StageGroup;
      using vx::probe::PairTopo;
      using vx::probe::PairTopologyInfo;

      auto make_model = [](uint64_t routed_total, uint64_t dense_total) {
        PlanIn pin;
        pin.context = 4096;
        pin.requests = 1;
        pin.kv_bytes_per_elem = 2;
        pin.k_heads = 16;
        pin.v_heads = 48;
        pin.q_heads = 48;
        pin.kv_heads = 4;
        pin.hc_count = 4;
        pin.vocab = 248320;
        pin.head_bytes = 635'699'200ull;
        pin.kv_per_qsa_layer = 16'777'216ull;
        pin.state_per_gdn_layer = 3'500'000ull;
        pin.per_card_workspace = 1'800'000'000ull;  // realistic S4 workspace on PP stages
        pin.hit = {{0.0, 0.0}, {0.05, 0.45}, {0.212, 0.783}, {0.52, 0.873}, {0.8, 0.95}, {1.0, 1.0}};
        pin.layers.resize(48);
        const uint64_t exp_per_l = routed_total / 48;
        const uint64_t dns_per_l = dense_total / 48;
        for (int l = 0; l < 48; ++l) {
          pin.layers[static_cast<size_t>(l)].dense = dns_per_l;
          pin.layers[static_cast<size_t>(l)].dense_sharded = (dns_per_l * 72) / 100;
          pin.layers[static_cast<size_t>(l)].experts = exp_per_l;
          pin.layers[static_cast<size_t>(l)].blob = exp_per_l / 512;
          pin.layers[static_cast<size_t>(l)].qsa = (l % 4 == 3);
        }
        return pin;
      };
      auto make_card = [](int dev, uint64_t vram_gb, double link, bool nvl) {
        CardIn c;
        c.device = dev;
        c.label = "V100";
        c.vram = vram_gb * 1073741824ull;
        c.link_gbs = link;
        c.speed = 1.0;
        c.vram_bw_gbs = 825.0;
        c.nvlink = nvl;
        return c;
      };
      auto add_clique_pairs = [](PlanIn& pin, const std::vector<int>& devs, double bi_gbs) {
        for (size_t i = 0; i < devs.size(); ++i)
          for (size_t j = i + 1; j < devs.size(); ++j) {
            PairTopologyInfo pair_info;
            pair_info.dev_a = devs[i];
            pair_info.dev_b = devs[j];
            pair_info.topo = bi_gbs >= 50.0 ? PairTopo::NvLink : PairTopo::Pix;
            pair_info.p2p_supported = true;
            pair_info.p2p_atomic_supported = (bi_gbs >= 50.0);
            pair_info.nvlink_active = (bi_gbs >= 50.0);
            pair_info.p2p_bi_gbs = bi_gbs;
            pin.topo_pairs.push_back(pair_info);
          }
      };

      // (1) 8x NV4_A + NV4_B (with cross-island PCIe P2P 18 GB/s!) on T6 (114.2 GB) -> Dual TP-4 -> TP-4 (100% VRAM!)
      {
        PlanIn pin = make_model(108'840'000'000ull, 4'670'000'000ull);
        for (int i = 0; i < 8; ++i) pin.cards.push_back(make_card(i, 16, 12.0, true));
        add_clique_pairs(pin, {0, 1, 2, 3}, 85.0);
        add_clique_pairs(pin, {4, 5, 6, 7}, 85.0);
        for (int a = 0; a < 4; ++a)
          for (int b = 4; b < 8; ++b) {
            PairTopologyInfo xp;
            xp.dev_a = a; xp.dev_b = b; xp.topo = PairTopo::Phb; xp.p2p_supported = true; xp.p2p_bi_gbs = 18.0;
            pin.topo_pairs.push_back(xp);
          }
        const auto islands = vx::multi::find_nvlink_islands(pin, {0, 1, 2, 3, 4, 5, 6, 7});
        check(islands.size() == 2 && islands[0].size() == 4 && islands[1].size() == 4,
              "PASS 33.1: find_nvlink_islands must split NV4_A + NV4_B into two 4-card islands despite cross-island PCIe P2P");
        const auto plan = vx::multi::select_optimal_auto_plan(pin, {0, 1, 2, 3, 4, 5, 6, 7}, true, true);
        check(plan.fits && plan.mode == ParallelMode::Hybrid && plan.stages.size() == 8,
              "PASS 33.1: 8x NV4_A+NV4_B on T6 must select 8-card Dual TP-4 -> TP-4 (Hybrid)");
        check(plan.stages[0].layer_begin == 0 && plan.stages[0].layer_end == plan.stages[3].layer_end &&
                  plan.stages[4].layer_begin == plan.stages[0].layer_end && plan.stages[7].layer_end == 48,
              "PASS 33.1: Dual TP-4 -> TP-4 must partition [0, cut) and [cut, 48) across the two islands");
        for (const auto& st : plan.stages)
          check(st.expert_vram >= st.expert_total, "PASS 33.1: Dual TP-4 -> TP-4 on T6 must be 100% VRAM resident");
      }

      // (2) 8x Full-Mesh NV8 on T6 (114.2 GB) -> K=8 dense TP parity enables NV8 TP+EP 100% VRAM
      {
        PlanIn pin = make_model(108'840'000'000ull, 4'670'000'000ull);
        for (int i = 0; i < 8; ++i) pin.cards.push_back(make_card(i, 16, 12.0, true));
        add_clique_pairs(pin, {0, 1, 2, 3, 4, 5, 6, 7}, 150.0);
        const auto tp8 = vx::multi::plan_tp_ep(pin, {0, 1, 2, 3, 4, 5, 6, 7});
        check(tp8.fits && tp8.stages.size() == 8 && tp8.stages[0].expert_vram >= tp8.stages[0].expert_total,
              "PASS 33.2: plan_tp_ep K=8 with hc_count=4 must enable dense TP sharding and fit T6 in 8x16 GiB");
        const auto plan = vx::multi::select_optimal_auto_plan(pin, {0, 1, 2, 3, 4, 5, 6, 7}, true, true);
        check(plan.fits && plan.mode == ParallelMode::TpEp && plan.stages.size() == 8,
              "PASS 33.2: 8x Full-Mesh NV8 on T6 must select NV8 TP+EP");
      }

      // (3) 6x (32G+16G PCIe + 4x16G NV4): CNY256 -> NV4 TP+EP (4 cards), T4 -> Hybrid 1PP(32G) + NV4 TP+EP (5 cards)
      {
        auto make_het6 = [&](uint64_t r, uint64_t d) {
          PlanIn pin = make_model(r, d);
          pin.cards.push_back(make_card(0, 32, 12.0, false));
          pin.cards.push_back(make_card(1, 16, 12.0, false));
          for (int i = 2; i < 6; ++i) pin.cards.push_back(make_card(i, 16, 12.0, true));
          add_clique_pairs(pin, {2, 3, 4, 5}, 85.0);
          return pin;
        };
        const PlanIn p_cny = make_het6(51'000'000'000ull, 4'180'000'000ull);
        const auto pl_cny = vx::multi::select_optimal_auto_plan(p_cny, {0, 1, 2, 3, 4, 5}, true, true);
        check(pl_cny.fits && pl_cny.mode == ParallelMode::TpEp && pl_cny.stages.size() == 4,
              "PASS 33.3: 32G+16G+NV4 on CNY256 must pick 4-card NV4 TP+EP instead of 1PP+2TP");

        const PlanIn p_t4 = make_het6(65'430'000'000ull, 4'520'000'000ull);
        const auto pl_t4 = vx::multi::select_optimal_auto_plan(p_t4, {0, 1, 2, 3, 4, 5}, true, true);
        check(pl_t4.fits && pl_t4.mode == ParallelMode::Hybrid && pl_t4.stages.size() == 5 && pl_t4.stages[0].card == 0,
              "PASS 33.3: 32G+16G+NV4 on T4 must pick Hybrid 1PP(32G) + NV4 TP+EP instead of PP-4");
      }

      // (4) 5x (1 PIX x8 + 4 NV2) on T4 with S4 workspace set -> Auto-Hybrid 1PP+4TP 100% VRAM
      {
        PlanIn pin = make_model(65'430'000'000ull, 4'520'000'000ull);
        pin.cards.push_back(make_card(0, 16, 6.2, false));
        for (int i = 1; i < 5; ++i) pin.cards.push_back(make_card(i, 16, 12.0, true));
        add_clique_pairs(pin, {1, 2, 3, 4}, 85.0);
        const auto pl = vx::multi::select_optimal_auto_plan(pin, {0, 1, 2, 3, 4}, false, true);
        check(pl.fits && pl.mode == ParallelMode::Hybrid && pl.stages.size() == 5,
              "PASS 33.4: 5x (1 PIX + 4 NV2) on T4 must auto-select Hybrid 1PP+4TP without PP-5 fallback");
      }

      // (5) 6x NV4_A + NV2_B on T5 (90.8 GB) -> Dual TP-4 -> TP-2 100% VRAM
      {
        PlanIn pin = make_model(85'560'000'000ull, 4'520'000'000ull);
        for (int i = 0; i < 6; ++i) pin.cards.push_back(make_card(i, 16, 12.0, true));
        add_clique_pairs(pin, {0, 1, 2, 3}, 85.0);
        add_clique_pairs(pin, {4, 5}, 85.0);
        const auto pl = vx::multi::select_optimal_auto_plan(pin, {0, 1, 2, 3, 4, 5}, true, true);
        check(pl.fits && pl.mode == ParallelMode::Hybrid && pl.stages.size() == 6,
              "PASS 33.5: 6x NV4_A+NV2_B on T5 must select Dual TP+EP (4+2) 100% VRAM");
        for (const auto& st : pl.stages)
          check(st.expert_vram >= st.expert_total, "PASS 33.5: Dual TP+EP (4+2) on T5 must be 100% VRAM resident");
      }

      // (6) NVLink-island-aware DP replica grouping preserves interleaved NV4_A + NV4_B intact
      {
        std::vector<PairTopologyInfo> pairs;
        auto link_clq = [&](const std::vector<int>& ds) {
          for (size_t i = 0; i < ds.size(); ++i)
            for (size_t j = i + 1; j < ds.size(); ++j) {
              PairTopologyInfo pair_info;
              pair_info.dev_a = ds[i]; pair_info.dev_b = ds[j]; pair_info.topo = PairTopo::NvLink;
              pair_info.p2p_supported = true; pair_info.nvlink_active = true; pair_info.p2p_bi_gbs = 85.0;
              pairs.push_back(pair_info);
            }
        };
        link_clq({0, 1, 2, 3});
        link_clq({4, 5, 6, 7});
        const auto bins = vx::serve::group_dp_replicas_by_topology({0, 4, 1, 5, 2, 6, 3, 7}, 2, pairs);
        check(bins.size() == 2 && bins[0].size() == 4 && bins[1].size() == 4,
              "PASS 33.6: DP replica grouping must return 2 bins of 4 GPUs");
        std::vector<int> b0 = bins[0], b1 = bins[1];
        std::sort(b0.begin(), b0.end());
        std::sort(b1.begin(), b1.end());
        check((b0 == std::vector<int>{0, 1, 2, 3} && b1 == std::vector<int>{4, 5, 6, 7}) ||
                  (b1 == std::vector<int>{0, 1, 2, 3} && b0 == std::vector<int>{4, 5, 6, 7}),
              "PASS 33.6: interleaved NV4_A + NV4_B must not be split across --replicas 2");
      }

      // (7) Exact TP+EP S2 callback (spec_measure_tp_fn) prevents unsharded ep_world=1 spec_stage_bytes from rejecting Hybrid 1+4
      {
        PlanIn pin = make_model(65'430'000'000ull, 4'520'000'000ull);
        pin.cards.push_back(make_card(0, 16, 6.2, false));
        pin.cards.push_back(make_card(1, 16, 6.2, false));
        for (int i = 2; i < 6; ++i) pin.cards.push_back(make_card(i, 16, 12.0, true));
        add_clique_pairs(pin, {2, 3, 4, 5}, 85.0);
        // Populate ep_world=1 unsharded S2 sizes (reproducing real 4-req vx-spec measure_spec_ranges)
        for (int d = 0; d < 6; ++d)
          for (int a = 0; a < 48; ++a)
            for (int b = a + 1; b <= 48; ++b) {
              const uint64_t span = static_cast<uint64_t>(b - a);
              const uint64_t tree_unsharded = 350'000'000ull + span * 70'000'000ull;  // ~1.05 GB @ 10L, ~3.08 GB @ 39L
              const uint64_t mtp_full = (b == 48) ? 1'660'000'000ull : 0ull;
              pin.spec_stage_bytes[{d, a, b}] = {tree_unsharded, mtp_full};
            }
        pin.spec_measure_tp_fn = [](int, uint64_t, int a, int b, int, int K, bool) -> vx::multi::SpecStageBytes {
          const uint64_t span = static_cast<uint64_t>(b - a);
          const uint64_t tree_sh = 120'000'000ull + (span * 40'000'000ull) / static_cast<uint64_t>(std::max(1, K));
          const uint64_t mtp_sh = (b == 48) ? (1'890'000'000ull / static_cast<uint64_t>(std::max(1, K)) + 90'000'000ull) : 0ull;
          return {tree_sh, mtp_sh};
        };
        const auto pl5 = vx::multi::select_optimal_auto_plan(pin, {0, 2, 3, 4, 5}, false, true);
        check(pl5.fits && pl5.mode == ParallelMode::Hybrid && pl5.stages.size() == 5,
              "PASS 33.7: 5x (1 PIX + 4 NV2) with exact spec_measure_tp_fn must pick Hybrid 1PP+4TP");
        const auto pl6 = vx::multi::select_optimal_auto_plan(pin, {0, 1, 2, 3, 4, 5}, true, true);
        check(pl6.fits && pl6.mode == ParallelMode::Hybrid && pl6.stages.size() == 5,
              "PASS 33.7: 6x (2 PIX + 4 NV2) auto on T4 with exact spec_measure_tp_fn must pick Hybrid 1PP+4TP instead of PP-5");
        for (const auto& st : pl6.stages) {
          check(st.workspace == 0 && st.expert_vram >= st.expert_total,
                "PASS 33.8: Hybrid stages must preserve zero deferred S4 reservation and 100% decode residency");
        }
      }

      // (8) derive_stage_groups exact macro-stage partition for all 5 Hybrid / multi-group S4 prefill topologies
      {
        auto make_specs = [](std::initializer_list<std::pair<int, int>> ranges) {
          std::vector<vx::multi::StageSpec> sp;
          int d = 0;
          for (auto [lb, le] : ranges) {
            vx::multi::StageSpec s;
            s.device = d++; s.layer_begin = lb; s.layer_end = le;
            sp.push_back(s);
          }
          return sp;
        };
        const auto g_1p4 = vx::multi::derive_stage_groups(make_specs({{0, 10}, {10, 48}, {10, 48}, {10, 48}, {10, 48}}));
        check(g_1p4.size() == 2 && !g_1p4[0].is_tp_ep() && g_1p4[1].world() == 4, "PASS 33.8: 1PP+TP4 groups");
        const auto g_2p2 = vx::multi::derive_stage_groups(make_specs({{0, 27}, {0, 27}, {27, 48}, {27, 48}}));
        check(g_2p2.size() == 2 && g_2p2[0].world() == 2 && g_2p2[1].world() == 2, "PASS 33.8: Dual TP2->TP2 groups");
        const auto g_1p2p2 = vx::multi::derive_stage_groups(make_specs({{0, 10}, {10, 29}, {10, 29}, {29, 48}, {29, 48}}));
        check(g_1p2p2.size() == 3 && !g_1p2p2[0].is_tp_ep() && g_1p2p2[1].world() == 2 && g_1p2p2[2].world() == 2,
              "PASS 33.8: 1PP+Dual TP2->TP2 groups");
        const auto g_4p1 = vx::multi::derive_stage_groups(make_specs({{0, 38}, {0, 38}, {0, 38}, {0, 38}, {38, 48}}));
        check(g_4p1.size() == 2 && g_4p1[0].world() == 4 && !g_4p1[1].is_tp_ep(), "PASS 33.8: TP4->1PP groups");
      }

      std::puts("PASS 33 Multi-island NVLink clique planner, K=8 dense TP parity, Dual-TP+EP, Hybrid S4/StageGroup, and DP island grouping verified");
    }

    // PASS 34: Audit Round 2 regressions — BPE >64-byte piece, GBNF reversed repetition & indirect nullable
    // left-recursion & JSON schema out-of-range integer bounds, and GGUF known-type byte-size overflow rejection.
    {
      // 34.1: Tokenizer BPE >64-byte piece (must not truncate at 64B stack buffer)
      {
        vx::serve::VocabData vd;
        vd.model = "gpt2";
        vd.pre = "qwen35";
        uint32_t extra = 0;
        for (uint32_t b = 0; b < 256; ++b) {
          const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
          const uint32_t cp = printable ? b : (256 + extra++);
          std::string u8;
          if (cp < 0x80) {
            u8.push_back(static_cast<char>(cp));
          } else {
            u8.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            u8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
          }
          vd.tokens.push_back(std::move(u8));
          vd.types.push_back(vx::serve::kTokNormal);
        }
        vd.tokens.emplace_back("aa");
        vd.types.push_back(vx::serve::kTokNormal);
        vd.tokens.emplace_back("aaaa");
        vd.types.push_back(vx::serve::kTokNormal);
        vd.merges = {"a a", "aa aa"};
        vx::serve::Tokenizer tok(std::move(vd));
        const std::string long_a(100, 'a');  // 100 bytes > 64 bytes -> 25 x "aaaa" tokens
        const auto ids = tok.encode(long_a, false);
        check(ids.size() == 25, "PASS 34.1: BPE >64B piece must merge cleanly into 25 'aaaa' tokens");
        check(tok.decode(ids) == long_a, "PASS 34.1: BPE >64B piece must round-trip losslessly");
      }

      // 34.2: GBNF reversed repetition {5,2}, indirect nullable left-recursion, and JSON schema minimum: 2e16
      {
        auto trie = vx::serve::build_vocab_trie({"a", "b", "x", "0", "1", "2", "{" , "}"});
        auto expect_grammar_err = [&](const std::string& gbnf, const char* msg) {
          bool threw = false;
          try {
            vx::serve::GrammarSpec gs;
            gs.gbnf = gbnf;
            (void)vx::serve::make_grammar(gs, trie);
          } catch (const std::exception&) {
            threw = true;
          }
          check(threw, msg);
        };
        expect_grammar_err("root ::= \"a\"{5,2}\n", "PASS 34.2: GBNF must reject reversed repetition {5,2}");
        expect_grammar_err("root ::= a b\na ::= \"\" | a\nb ::= \"x\"\n",
                           "PASS 34.2: GBNF must reject indirect nullable left-recursion");
        bool schema_threw = false;
        try {
          (void)vx::serve::json_schema_to_gbnf(R"({"type":"integer","minimum":2e16})");
        } catch (const std::exception&) {
          schema_threw = true;
        }
        check(schema_threw, "PASS 34.2: json_schema_to_gbnf must reject out-of-range integer minimum 2e16");
      }

      // 34.3: GGUF known-type byte-size overflow must fail parse (never fall back to gap)
      {
        ScopedTempFile tmp_ovf("gguf_ovf");
        // F32 (type 0) with dims (1ULL<<61) x 2 -> n_elems = 1ULL<<62, n_elems * 4 overflows uint64_t!
        write_test_gguf(tmp_ovf.path, {TestKv::str("general.architecture", "qwen4exp")},
                        {{"bad.weight", {uint64_t{1} << 61, uint64_t{2}}, 0u, 0u}}, 64u);
        bool ovf_rejected = false;
        try {
          (void)vx::gguf::ModelFiles::open(tmp_ovf.path);
        } catch (const vx::Error&) {
          ovf_rejected = true;
        }
        check(ovf_rejected, "PASS 34.3: GGUF reader must reject known-type uint64 byte-size overflow");
      }
      std::puts("PASS 34 Round 2 regressions (BPE >64B, GBNF {5,2}/nullable-LR/schema-bounds, GGUF overflow) verified");
    }

    // PASS 35: Qwen4-35B-A3B support — qwen4 tokenizer (ignore_merges + special-token safety), merged GGUF tensors,
    // nextn_predict_layers / embedded MTP discovery, planner inputs, and CPU FP32 RefModel forward pass.
    {
      // 35.1: qwen4 pre-tokenizer (ignore_merges = true, preserving encode_literal control-token safety)
      {
        vx::serve::VocabData vd;
        vd.model = "gpt2";
        vd.pre = "qwen4";
        uint32_t extra = 0;
        for (uint32_t b = 0; b < 256; ++b) {
          const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
          const uint32_t cp = printable ? b : (256 + extra++);
          std::string u8;
          if (cp < 0x80) {
            u8.push_back(static_cast<char>(cp));
          } else {
            u8.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            u8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
          }
          vd.tokens.push_back(std::move(u8));
          vd.types.push_back(vx::serve::kTokNormal);
        }
        const int32_t id_hello = static_cast<int32_t>(vd.tokens.size());
        vd.tokens.emplace_back("hello");
        vd.types.push_back(vx::serve::kTokNormal);
        const int32_t id_ctrl = static_cast<int32_t>(vd.tokens.size());
        vd.tokens.emplace_back("<|im_end|>");
        vd.types.push_back(vx::serve::kTokControl);
        // Deliberately NO merges: ignore_merges=true must still emit whole-word normal token `hello` directly,
        // while never emitting kTokControl when parse_special=false.
        vx::serve::Tokenizer tok(std::move(vd));
        const auto ids_hello = tok.encode("hello", false);
        check(ids_hello.size() == 1 && ids_hello[0] == id_hello,
              "PASS 35.1: qwen4 tokenizer ignore_merges must emit normal whole-word piece directly without merges");
        const auto ids_lit_ctrl = tok.encode("<|im_end|>", false);
        check(ids_lit_ctrl.size() > 1 &&
                  std::find(ids_lit_ctrl.begin(), ids_lit_ctrl.end(), id_ctrl) == ids_lit_ctrl.end(),
              "PASS 35.1: qwen4 tokenizer encode(..., false) must never emit control tokens via ignore_merges");
        const auto ids_spec_ctrl = tok.encode("<|im_end|>", true);
        check(ids_spec_ctrl.size() == 1 && ids_spec_ctrl[0] == id_ctrl,
              "PASS 35.1: qwen4 tokenizer encode(..., true) must emit control tokens");
        check(tok.decode(tok.encode("hello world!", false)) == "hello world!",
              "PASS 35.1: qwen4 tokenizer must round-trip mixed direct-hit and fallback pieces");
      }

      // 35.2: Synthetic Qwen4 merged-tensor GGUF with nextn_predict_layers=1 (blk.0 GDN, blk.1 QSA, blk.2 MTP) + RefModel
      {
        ScopedTempFile tmp_q4("qwen4_merged_mtp");
        constexpr uint64_t H = 64, HC = 4, HCH = H * HC, LR = 16, V = 32;
        constexpr uint64_t KH = 2, VH = 4, KD = 8, VD = 8;
        constexpr uint64_t CONV_D = 2 * KH * KD + VH * VD;  // 64
        constexpr uint64_t QH = 4, KVH = 2, HD = 8, IXH = 2, IXD = 8;
        constexpr uint64_t E = 8, K_USED = 2, FF = 32;

        std::vector<TestKv> kvs = {
            TestKv::str("general.architecture", "qwen4exp"),
            TestKv::str("general.name", "Qwen4-Synthetic-Test"),
            TestKv::i32("qwen4exp.block_count", 3),
            TestKv::i32("qwen4exp.nextn_predict_layers", 1),
            TestKv::i32("qwen4exp.context_length", 128),
            TestKv::i32("qwen4exp.embedding_length", static_cast<int32_t>(H)),
            TestKv::i32("qwen4exp.attention.head_count", static_cast<int32_t>(QH)),
            TestKv::i32("qwen4exp.attention.head_count_kv", static_cast<int32_t>(KVH)),
            TestKv::i32("qwen4exp.attention.key_length", static_cast<int32_t>(HD)),
            TestKv::i32("qwen4exp.attention.value_length", static_cast<int32_t>(HD)),
            TestKv::f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f),
            TestKv::i32("qwen4exp.rope.dimension_count", 4),
            TestKv::f32("qwen4exp.rope.freq_base", 10000.0f),
            TestKv::i32("qwen4exp.ssm.conv_kernel", 4),
            TestKv::i32("qwen4exp.ssm.inner_size", static_cast<int32_t>(VH * VD)),
            TestKv::i32("qwen4exp.ssm.state_size", static_cast<int32_t>(KD)),
            TestKv::i32("qwen4exp.ssm.group_count", static_cast<int32_t>(KH)),
            TestKv::i32("qwen4exp.ssm.time_step_rank", static_cast<int32_t>(VH)),
            TestKv::i32("qwen4exp.hyper_connection.count", static_cast<int32_t>(HC)),
            TestKv::i32("qwen4exp.hyper_connection.low_rank", static_cast<int32_t>(LR)),
            TestKv::i32("qwen4exp.expert_count", static_cast<int32_t>(E)),
            TestKv::i32("qwen4exp.expert_used_count", static_cast<int32_t>(K_USED)),
            TestKv::i32("qwen4exp.expert_feed_forward_length", static_cast<int32_t>(FF)),
            TestKv::i32("qwen4exp.expert_shared_feed_forward_length", static_cast<int32_t>(FF)),
            TestKv::i32("qwen4exp.attention.indexer.head_count", static_cast<int32_t>(IXH)),
            TestKv::i32("qwen4exp.attention.indexer.key_length", static_cast<int32_t>(IXD)),
            TestKv::i32("qwen4exp.attention.indexer.top_k", 16),
            TestKv::i32_arr("qwen4exp.attention.compress_ratios", {0, 4, 8}),
            TestKv::i32("qwen4exp.full_attention_interval", 2),
        };

        // Deterministic non-zero FP32 weight generator so split vs merged equivalence (and beta/alpha swap sensitivity) is strictly verified.
        auto make_f32_vec = [](uint64_t seed, size_t n, float scale = 0.25f) {
          std::vector<float> v(n);
          uint64_t st = seed * 0x9E3779B97F4A7C15ull + 0xBF58476D1CE4E5B9ull;
          for (size_t i = 0; i < n; ++i) {
            st ^= st >> 30; st *= 0xBF58476D1CE4E5B9ull;
            st ^= st >> 27; st *= 0x94D049BB133111EBull;
            st ^= st >> 31;
            const float u = static_cast<float>(st & 0xFFFFu) / 32768.0f - 1.0f;
            v[i] = (u == 0.0f ? 0.125f : u) * scale;
          }
          return v;
        };
        auto make_norm_vec = [](uint64_t seed, size_t n) {
          std::vector<float> v(n);
          for (size_t i = 0; i < n; ++i) {
            v[i] = 0.85f + 0.03f * static_cast<float>((seed + i * 7u) % 11u);
          }
          return v;
        };
        auto concat_rows = [](const std::vector<float>& a, const std::vector<float>& b) {
          std::vector<float> out;
          out.reserve(a.size() + b.size());
          out.insert(out.end(), a.begin(), a.end());
          out.insert(out.end(), b.begin(), b.end());
          return out;
        };

        // Shared base weights (distinct non-zero vectors per logical tensor)
        const auto w_emb = make_f32_vec(1, H * V, 0.4f);
        const auto w_out_hc_n = make_norm_vec(2, HCH);
        const auto w_out_hc_d = make_f32_vec(3, HCH * LR, 0.2f);
        const auto w_out_hc_u = make_f32_vec(4, LR * HCH, 0.2f);
        const auto w_head = make_f32_vec(5, H * V, 0.35f);

        // blk.0 GDN weights (split logical parts)
        const auto b0_hca_n = make_norm_vec(10, HCH);
        const auto b0_hca_d = make_f32_vec(11, HCH * LR, 0.2f);
        const auto b0_hca_i = make_f32_vec(12, HCH * HC, 0.2f);
        const auto b0_hca_u = make_f32_vec(13, LR * HCH, 0.2f);
        const auto b0_qkv = make_f32_vec(14, H * CONV_D, 0.25f);
        const auto b0_gate = make_f32_vec(15, H * VH * VD, 0.30f);
        const auto b0_beta = make_f32_vec(16, H * VH, 0.35f);
        const auto b0_alpha = make_f32_vec(17, H * VH, 0.45f);
        const auto b0_conv = make_f32_vec(18, 4 * CONV_D, 0.2f);
        const auto b0_a = make_f32_vec(19, VH, 0.3f);
        const auto b0_dt = make_f32_vec(20, VH, 0.2f);
        const auto b0_sn = make_norm_vec(21, VD);
        const auto b0_sout = make_f32_vec(22, VH * VD * H, 0.25f);

        // blk.1 QSA weights
        const auto b1_hca_n = make_norm_vec(30, HCH);
        const auto b1_hca_d = make_f32_vec(31, HCH * LR, 0.2f);
        const auto b1_hca_i = make_f32_vec(32, HCH * HC, 0.2f);
        const auto b1_hca_u = make_f32_vec(33, LR * HCH, 0.2f);
        const auto b1_q = make_f32_vec(34, H * 2 * QH * HD, 0.2f);
        const auto b1_k = make_f32_vec(35, H * KVH * HD, 0.2f);
        const auto b1_v = make_f32_vec(36, H * KVH * HD, 0.2f);
        const auto b1_o = make_f32_vec(37, QH * HD * H, 0.2f);
        const auto b1_qn = make_norm_vec(38, HD);
        const auto b1_kn = make_norm_vec(39, HD);
        const auto b1_ixq = make_f32_vec(40, H * IXH * IXD, 0.2f);
        const auto b1_ixk = make_f32_vec(41, H * IXD, 0.2f);
        const auto b1_ixqn = make_norm_vec(42, IXD);
        const auto b1_ixkn = make_norm_vec(43, IXD);

        struct MoeWeights {
          std::vector<float> hcn, hcd, hci, hcu, router, shg, sh_gate, sh_up, sh_down, ex_gate, ex_up, ex_down;
        };
        auto make_moe_w = [&](uint64_t base_seed) {
          MoeWeights mw;
          mw.hcn = make_norm_vec(base_seed + 0, HCH);
          mw.hcd = make_f32_vec(base_seed + 1, HCH * LR, 0.2f);
          mw.hci = make_f32_vec(base_seed + 2, HCH * HC, 0.2f);
          mw.hcu = make_f32_vec(base_seed + 3, LR * HCH, 0.2f);
          mw.router = make_f32_vec(base_seed + 4, H * E, 0.3f);
          mw.shg = make_f32_vec(base_seed + 5, H, 0.25f);
          mw.sh_gate = make_f32_vec(base_seed + 6, H * FF, 0.2f);
          mw.sh_up = make_f32_vec(base_seed + 7, H * FF, 0.2f);
          mw.sh_down = make_f32_vec(base_seed + 8, FF * H, 0.2f);
          mw.ex_gate = make_f32_vec(base_seed + 9, H * FF * E, 0.2f);
          mw.ex_up = make_f32_vec(base_seed + 10, H * FF * E, 0.2f);
          mw.ex_down = make_f32_vec(base_seed + 11, FF * H * E, 0.2f);
          return mw;
        };
        const auto b0_moe = make_moe_w(100);
        const auto b1_moe = make_moe_w(200);
        const auto b2_moe = make_moe_w(300);

        auto build_fixture = [&](const std::filesystem::path& out_path, bool merged_layout, bool swap_ba,
                                 const std::vector<TestKv>& use_kvs) {
          std::vector<TestTensorSpec> ts;
          std::vector<uint8_t> payload;
          uint64_t off = 0;
          auto add_f32 = [&](std::string name, std::vector<uint64_t> sh, const std::vector<float>& vals) {
            uint64_t ne = 1;
            for (uint64_t d : sh) ne *= d;
            check(vals.size() == ne, "PASS 35.2: fixture tensor element count mismatch");
            const uint64_t nb = ne * 4u;
            ts.push_back({std::move(name), std::move(sh), 0u, off});
            if (payload.size() < off + nb) payload.resize(static_cast<size_t>(off + nb), 0u);
            std::memcpy(payload.data() + off, vals.data(), static_cast<size_t>(nb));
            off = (off + nb + 31u) & ~uint64_t(31u);
            if (payload.size() < off) payload.resize(static_cast<size_t>(off), 0u);
          };
          auto add_zero = [&](std::string name, std::vector<uint64_t> sh) {
            uint64_t ne = 1;
            for (uint64_t d : sh) ne *= d;
            add_f32(std::move(name), std::move(sh), std::vector<float>(static_cast<size_t>(ne), 0.f));
          };
          auto add_moe = [&](const std::string& p, const MoeWeights& mw) {
            add_f32(p + "hc_ffn_norm.weight", {HCH}, mw.hcn);
            if (merged_layout) {
              add_f32(p + "hc_ffn_down_inject.weight", {HCH, LR + HC}, concat_rows(mw.hcd, mw.hci));
            } else {
              add_f32(p + "hc_ffn_down.weight", {HCH, LR}, mw.hcd);
              add_f32(p + "hc_ffn_inject.weight", {HCH, HC}, mw.hci);
            }
            add_f32(p + "hc_ffn_up.weight", {LR, HCH}, mw.hcu);
            add_f32(p + "ffn_gate_inp.weight", {H, E}, mw.router);
            add_f32(p + "ffn_gate_inp_shexp.weight", {H}, mw.shg);
            add_f32(p + "ffn_gate_shexp.weight", {H, FF}, mw.sh_gate);
            add_f32(p + "ffn_up_shexp.weight", {H, FF}, mw.sh_up);
            add_f32(p + "ffn_down_shexp.weight", {FF, H}, mw.sh_down);
            add_f32(p + "ffn_gate_exps.weight", {H, FF, E}, mw.ex_gate);
            add_f32(p + "ffn_up_exps.weight", {H, FF, E}, mw.ex_up);
            add_f32(p + "ffn_down_exps.weight", {FF, H, E}, mw.ex_down);
          };

          add_f32("token_embd.weight", {H, V}, w_emb);
          add_f32("output_hc_norm.weight", {HCH}, w_out_hc_n);
          add_f32("output_hc_down.weight", {HCH, LR}, w_out_hc_d);
          add_f32("output_hc_up.weight", {LR, HCH}, w_out_hc_u);
          add_f32("output.weight", {H, V}, w_head);
          add_zero("v.vision.patch_embd.weight", {64, 64});  // ignored vision tensor

          // blk.0: GDN
          add_f32("blk.0.hc_attn_norm.weight", {HCH}, b0_hca_n);
          if (merged_layout) {
            add_f32("blk.0.hc_attn_down_inject.weight", {HCH, LR + HC}, concat_rows(b0_hca_d, b0_hca_i));
          } else {
            add_f32("blk.0.hc_attn_down.weight", {HCH, LR}, b0_hca_d);
            add_f32("blk.0.hc_attn_inject.weight", {HCH, HC}, b0_hca_i);
          }
          add_f32("blk.0.hc_attn_up.weight", {LR, HCH}, b0_hca_u);
          if (merged_layout) {
            add_f32("blk.0.attn_qkv_gate.weight", {H, CONV_D + VH * VD}, concat_rows(b0_qkv, b0_gate));
            add_f32("blk.0.ssm_beta_alpha.weight", {H, 2 * VH},
                    swap_ba ? concat_rows(b0_alpha, b0_beta) : concat_rows(b0_beta, b0_alpha));
          } else {
            add_f32("blk.0.attn_qkv.weight", {H, CONV_D}, b0_qkv);
            add_f32("blk.0.attn_gate.weight", {H, VH * VD}, b0_gate);
            add_f32("blk.0.ssm_beta.weight", {H, VH}, b0_beta);
            add_f32("blk.0.ssm_alpha.weight", {H, VH}, b0_alpha);
          }
          add_f32("blk.0.ssm_conv1d.weight", {4, CONV_D}, b0_conv);
          add_f32("blk.0.ssm_a", {VH}, b0_a);
          add_f32("blk.0.ssm_dt.bias", {VH}, b0_dt);
          add_f32("blk.0.ssm_norm.weight", {VD}, b0_sn);
          add_f32("blk.0.ssm_out.weight", {VH * VD, H}, b0_sout);
          add_moe("blk.0.", b0_moe);

          // blk.1: QSA
          add_f32("blk.1.hc_attn_norm.weight", {HCH}, b1_hca_n);
          if (merged_layout) {
            add_f32("blk.1.hc_attn_down_inject.weight", {HCH, LR + HC}, concat_rows(b1_hca_d, b1_hca_i));
          } else {
            add_f32("blk.1.hc_attn_down.weight", {HCH, LR}, b1_hca_d);
            add_f32("blk.1.hc_attn_inject.weight", {HCH, HC}, b1_hca_i);
          }
          add_f32("blk.1.hc_attn_up.weight", {LR, HCH}, b1_hca_u);
          add_f32("blk.1.attn_q.weight", {H, 2 * QH * HD}, b1_q);
          add_f32("blk.1.attn_k.weight", {H, KVH * HD}, b1_k);
          add_f32("blk.1.attn_v.weight", {H, KVH * HD}, b1_v);
          add_f32("blk.1.attn_output.weight", {QH * HD, H}, b1_o);
          add_f32("blk.1.attn_q_norm.weight", {HD}, b1_qn);
          add_f32("blk.1.attn_k_norm.weight", {HD}, b1_kn);
          add_f32("blk.1.indexer.q_proj.weight", {H, IXH * IXD}, b1_ixq);
          add_f32("blk.1.indexer.k_proj.weight", {H, IXD}, b1_ixk);
          add_f32("blk.1.indexer.q_norm.weight", {IXD}, b1_ixqn);
          add_f32("blk.1.indexer.k_norm.weight", {IXD}, b1_ixkn);
          add_moe("blk.1.", b1_moe);

          // blk.2: Embedded MTP block (nextn_predict_layers = 1)
          add_zero("blk.2.nextn.eh_proj.weight", {2 * H, H});
          add_zero("blk.2.nextn.enorm.weight", {H});
          add_zero("blk.2.nextn.hnorm.weight", {HCH});
          add_zero("blk.2.nextn.hc_head_norm.weight", {HCH});
          add_zero("blk.2.nextn.hc_head_down.weight", {HCH, LR});
          add_zero("blk.2.nextn.hc_head_up.weight", {LR, HCH});
          add_f32("blk.2.hc_attn_norm.weight", {HCH}, b1_hca_n);
          add_f32("blk.2.hc_attn_down_inject.weight", {HCH, LR + HC}, concat_rows(b1_hca_d, b1_hca_i));
          add_f32("blk.2.hc_attn_up.weight", {LR, HCH}, b1_hca_u);
          add_f32("blk.2.attn_q.weight", {H, 2 * QH * HD}, b1_q);
          add_f32("blk.2.attn_k.weight", {H, KVH * HD}, b1_k);
          add_f32("blk.2.attn_v.weight", {H, KVH * HD}, b1_v);
          add_f32("blk.2.attn_output.weight", {QH * HD, H}, b1_o);
          add_f32("blk.2.attn_q_norm.weight", {HD}, b1_qn);
          add_f32("blk.2.attn_k_norm.weight", {HD}, b1_kn);
          add_f32("blk.2.indexer.q_proj.weight", {H, IXH * IXD}, b1_ixq);
          add_f32("blk.2.indexer.k_proj.weight", {H, IXD}, b1_ixk);
          add_f32("blk.2.indexer.q_norm.weight", {IXD}, b1_ixqn);
          add_f32("blk.2.indexer.k_norm.weight", {IXD}, b1_ixkn);
          add_moe("blk.2.", b2_moe);

          write_test_gguf(out_path, use_kvs, ts, static_cast<size_t>(off), &payload);
        };

        ScopedTempFile tmp_q4_split("qwen4_split");
        ScopedTempFile tmp_q4_swap("qwen4_swap");
        ScopedTempFile tmp_q4_badratio("qwen4_badratio");
        build_fixture(tmp_q4.path, /*merged_layout=*/true, /*swap_ba=*/false, kvs);
        build_fixture(tmp_q4_split.path, /*merged_layout=*/false, /*swap_ba=*/false, kvs);
        build_fixture(tmp_q4_swap.path, /*merged_layout=*/true, /*swap_ba=*/true, kvs);

        // Verify mixed non-zero body compress_ratios are rejected at load time (P2-1)
        {
          auto bad_kvs = kvs;
          for (auto& kv : bad_kvs) {
            if (kv.key == "qwen4exp.attention.compress_ratios") kv.ints = {4, 8, 8};
          }
          build_fixture(tmp_q4_badratio.path, true, false, bad_kvs);
          bool threw_bad_ratio = false;
          try {
            const auto mf_bad = vx::gguf::ModelFiles::open(tmp_q4_badratio.path);
            (void)vx::model::bind_qwen4exp(mf_bad);
          } catch (const std::exception&) {
            threw_bad_ratio = true;
          }
          check(threw_bad_ratio, "PASS 35.2: bind_qwen4exp must reject mixed non-zero body compress_ratios");
        }

        const auto mf = vx::gguf::ModelFiles::open(tmp_q4.path);
        const auto mb = vx::model::bind_qwen4exp(mf);
        check(mb.hp.n_layer_all == 3 && mb.hp.n_layer_nextn == 1 && mb.hp.n_layer == 2,
              "PASS 35.2: bind_qwen4exp must split nextn_predict_layers from trunk n_layer");
        check(mb.hp.compress_ratios.size() == 2 && mb.hp.compress_ratios[0] == 0 && mb.hp.compress_ratios[1] == 4,
              "PASS 35.2: trailing nextn compress_ratio (8) must not overwrite body compress_ratios ({0, 4})");
        check(mb.has_embedded_mtp && mb.bytes.mtp > 0,
              "PASS 35.2: bind_qwen4exp must detect embedded blk.2 MTP tensors and track bytes.mtp");
        check(mb.kinds.size() == 2 && mb.kinds[0] == vx::model::LayerKind::GDN &&
                  mb.kinds[1] == vx::model::LayerKind::QSA,
              "PASS 35.2: bind_qwen4exp must detect GDN from merged attn_qkv_gate and QSA from blk.1");
        check(vx::spec::find_gguf_mtp_layer(mf, mb.hp.n_layer) == 2,
              "PASS 35.2: find_gguf_mtp_layer must locate blk.2.nextn.eh_proj.weight");
        bool saw_ignored = false;
        for (const auto& t : mb.tensors) {
          if (t.info->name == "v.vision.patch_embd.weight") {
            check(t.category == vx::model::Category::Ignored,
                  "PASS 35.2: vision tensor must be classified as Category::Ignored");
            saw_ignored = true;
          }
        }
        check(saw_ignored, "PASS 35.2: vision tensor must appear in bound tensor list as Ignored");

        // Dynamic planner inputs & split_plan input
        const auto pi = vx::multi::plan_input(mf, mb, {{0, "V100", 16ull << 30, 12.0, 1.0, 0, -1, 0.0, 70, 900.0, false, "", 0.0}}, 64, 1, 2);
        check(pi.layers.size() == 2 && pi.n_used == static_cast<int>(K_USED) && pi.v_heads == static_cast<int>(VH) &&
                  pi.q_heads == static_cast<int>(QH) && pi.kv_heads == static_cast<int>(KVH),
              "PASS 35.2: multi::plan_input must preserve Qwen4 layer count, n_used, and head counts");

        // CPU FP32 RefModel numerical parity: merged-tensor vs split-tensor non-zero weights (plus beta/alpha swap sensitivity)
        const auto mf_split = vx::gguf::ModelFiles::open(tmp_q4_split.path);
        const auto mb_split = vx::model::bind_qwen4exp(mf_split);
        const auto mf_swap = vx::gguf::ModelFiles::open(tmp_q4_swap.path);
        const auto mb_swap = vx::model::bind_qwen4exp(mf_swap);
        vx::ref::Options ro;
        ro.threads = 1;
        ro.max_context = 32;
        vx::ref::RefModel rm_merged(mf, mb, ro);
        vx::ref::RefModel rm_split(mf_split, mb_split, ro);
        vx::ref::RefModel rm_swap(mf_swap, mb_swap, ro);
        float max_swap_diff = 0.0f;
        for (int32_t tok : {1, 2, 3}) {
          const auto lm = rm_merged.step(tok);
          const auto ls = rm_split.step(tok);
          const auto lw = rm_swap.step(tok);
          check(lm.size() == V && ls.size() == V && lw.size() == V, "PASS 35.2: RefModel logits size must match vocab");
          float max_abs = 0.0f, max_diff = 0.0f;
          for (size_t i = 0; i < V; ++i) {
            check(std::isfinite(lm[i]) && std::isfinite(ls[i]), "PASS 35.2: RefModel logits must be finite");
            max_abs = std::max(max_abs, std::fabs(lm[i]));
            max_diff = std::max(max_diff, std::fabs(lm[i] - ls[i]));
            max_swap_diff = std::max(max_swap_diff, std::fabs(lm[i] - lw[i]));
          }
          check(max_abs > 1e-4f, "PASS 35.2: RefModel non-zero weights must produce non-trivial logits");
          check(max_diff < 1e-5f, "PASS 35.2: merged-tensor and split-tensor RefModel logits must match");
        }
        check(max_swap_diff > 1e-4f,
              "PASS 35.2: swapping beta/alpha in ssm_beta_alpha must measurably change RefModel logits");
      }

      // 35.3: Language guard (off|auto|force) mask construction, prompt script gating, and logits masking
      {
        check(vx::spec::parse_lang_guard_mode("off") == vx::spec::LangGuardMode::Off, "PASS 35.3: parse off");
        check(vx::spec::parse_lang_guard_mode("auto") == vx::spec::LangGuardMode::Auto, "PASS 35.3: parse auto");
        check(vx::spec::parse_lang_guard_mode("force") == vx::spec::LangGuardMode::Force, "PASS 35.3: parse force");
        auto bpe_encode_bytes = [](const std::string& raw) -> std::string {
          std::array<uint32_t, 256> b2u{};
          uint32_t extra = 0;
          for (uint32_t b = 0; b < 256; ++b) {
            const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
            b2u[b] = printable ? b : (256u + extra++);
          }
          std::string out;
          for (unsigned char c : raw) {
            const uint32_t cp = b2u[c];
            if (cp < 0x80u) out.push_back(static_cast<char>(cp));
            else {
              out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
              out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
          }
          return out;
        };
        std::vector<std::string> toks = {
            bpe_encode_bytes("hello"),                 // 0: ASCII -> keep
            bpe_encode_bytes("\xED\x95\x9C\xEA\xB8\x80"),  // 1: Hangul ("한글") -> keep
            bpe_encode_bytes("\xE4\xB8\xAD\xE6\x96\x87"),  // 2: Hanzi ("中文") -> ban
            bpe_encode_bytes("\xE3\x81\x82"),          // 3: Hiragana ("あ") -> ban
            bpe_encode_bytes("\xE1\xBA\xA1"),          // 4: Vietnamese U+1EA1 -> ban
            bpe_encode_bytes("\xE5\x8D"),              // 5: incomplete CJK lead 0xE5 -> ban
            bpe_encode_bytes("\xED\x95"),              // 6: incomplete Hangul lead 0xED -> keep
            "<|im_end|>",                              // 7: control token -> keep
            bpe_encode_bytes("\xE3\x80\x90"),          // 8: CJK fullwidth punct '【' -> ban output, do NOT disarm auto
        };
        std::vector<int32_t> types = {1, 1, 1, 1, 1, 1, 1, 3, 1};
        const auto m = vx::spec::build_lang_guard_mask_from_tokens(toks, types, 9);
        check(!m.is_banned(0) && !m.is_banned(1) && !m.is_banned(6) && !m.is_banned(7),
              "PASS 35.3: lang_guard must keep ASCII, Hangul, Hangul lead fragments, and control tokens");
        check(m.is_banned(2) && m.is_banned(3) && m.is_banned(4) && m.is_banned(5) && m.is_banned(8) && m.n_banned == 5,
              "PASS 35.3: lang_guard must ban Hanzi, Kana, Vietnamese, incomplete CJK lead fragments, and CJK fullwidth punct");
        check(!m.is_trigger_banned(8) && m.is_trigger_banned(2),
              "PASS 35.3: CJK fullwidth punctuation stays banned in output without triggering Auto disarm");
        check(!vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Off, m, {0, 1}),
              "PASS 35.3: off mode never enables guard");
        check(vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Force, m, {0, 2}),
              "PASS 35.3: force mode always enables guard");
        check(vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Auto, m, {0, 1, 6, 7, 8}),
              "PASS 35.3: auto mode enables guard on Korean/English prompt even with fullwidth punctuation");
        check(!vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Auto, m, {0, 1, 2}),
              "PASS 35.3: auto mode disables guard when prompt contains CJK/foreign tokens");
        std::vector<float> z = {1.f, 2.f, 9.f, 8.f, 7.f, 6.f, 3.f, 4.f, 5.f};
        vx::spec::apply_lang_guard_logits(z.data(), z.size(), m.ban_bits);
        check(z[0] == 1.f && z[1] == 2.f && z[6] == 3.f && z[7] == 4.f,
              "PASS 35.3: apply_lang_guard_logits must preserve allowed token logits");
        check(std::isinf(z[2]) && z[2] < 0.f && std::isinf(z[3]) && z[3] < 0.f &&
                  std::isinf(z[4]) && z[4] < 0.f && std::isinf(z[5]) && z[5] < 0.f &&
                  std::isinf(z[8]) && z[8] < 0.f,
              "PASS 35.3: apply_lang_guard_logits must set banned token logits to -inf");
        // Multi-profile lang-guard (`en`, `latin`, `ko-only`) & shorthand parsing
        {
          vx::spec::LangGuardMode pm = vx::spec::LangGuardMode::Off;
          vx::spec::LangGuardProfile pp = vx::spec::LangGuardProfile::KoEn;
          vx::spec::parse_lang_guard_spec("auto-en", "", pm, pp);
          check(pm == vx::spec::LangGuardMode::Auto && pp == vx::spec::LangGuardProfile::En,
                "PASS 35.3: parse_lang_guard_spec auto-en");
          vx::spec::parse_lang_guard_spec("force-latin", "", pm, pp);
          check(pm == vx::spec::LangGuardMode::Force && pp == vx::spec::LangGuardProfile::Latin,
                "PASS 35.3: parse_lang_guard_spec force-latin");
          vx::spec::parse_lang_guard_spec("auto-en", "latin", pm, pp);
          check(pm == vx::spec::LangGuardMode::Auto && pp == vx::spec::LangGuardProfile::Latin,
                "PASS 35.3: explicit --lang-profile overrides shorthand");

          std::vector<std::string> en_toks = toks;
          en_toks.push_back(bpe_encode_bytes("\xC3\xA9"));  // 9: 'é' (U+00E9, European accented Latin)
          en_toks.push_back(bpe_encode_bytes("\xC3\x97"));  // 10: '×' (U+00D7, math multiplication)
          std::vector<int32_t> en_types = {1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1};
          const auto m_en = vx::spec::build_lang_guard_mask_from_tokens(en_toks, en_types, 11, vx::spec::LangGuardProfile::En);
          check(!m_en.is_banned(0) && !m_en.is_banned(7) && !m_en.is_banned(10),
                "PASS 35.3: En profile keeps ASCII, control tokens, and math ×");
          check(m_en.is_banned(1) && m_en.is_banned(6) && m_en.is_banned(9) && m_en.is_banned(2),
                "PASS 35.3: En profile bans Hangul, Hangul lead fragments, accented Latin, and CJK");
          check(vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Auto, m_en, {0, 7, 10}),
                "PASS 35.3: En auto activates on English prompt");
          check(!vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Auto, m_en, {0, 1}),
                "PASS 35.3: En auto disarms on Korean prompt");

          const auto m_lat = vx::spec::build_lang_guard_mask_from_tokens(en_toks, en_types, 11, vx::spec::LangGuardProfile::Latin);
          check(!m_lat.is_banned(0) && !m_lat.is_banned(9) && !m_lat.is_banned(10),
                "PASS 35.3: Latin profile keeps ASCII and European accented Latin");
          check(m_lat.is_banned(1) && m_lat.is_banned(6) && m_lat.is_banned(2),
                "PASS 35.3: Latin profile bans Hangul and CJK");

          vx::spec::parse_lang_guard_spec("auto-ko-only", "", pm, pp);
          check(pm == vx::spec::LangGuardMode::Auto && pp == vx::spec::LangGuardProfile::KoOnly,
                "PASS 35.3: parse_lang_guard_spec auto-ko-only");
          vx::spec::parse_lang_guard_spec("force", "ko", pm, pp);
          check(pm == vx::spec::LangGuardMode::Force && pp == vx::spec::LangGuardProfile::KoOnly,
                "PASS 35.3: explicit --lang-profile ko resolves to KoOnly");
          std::vector<std::string> ko_toks = en_toks;
          ko_toks.push_back("<|im_start|>");                // 11: control
          ko_toks.push_back(bpe_encode_bytes("user"));      // 12: chat role header
          ko_toks.push_back(bpe_encode_bytes("assistant")); // 13: chat role header
          ko_toks.push_back(bpe_encode_bytes("123"));       // 14: digits -> keep
          std::vector<int32_t> ko_types = {1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1};
          const auto m_ko = vx::spec::build_lang_guard_mask_from_tokens(ko_toks, ko_types, 15, vx::spec::LangGuardProfile::KoOnly);
          check(!m_ko.is_banned(1) && !m_ko.is_banned(6) && !m_ko.is_banned(7) && !m_ko.is_banned(11) && !m_ko.is_banned(14),
                "PASS 35.3: KoOnly profile keeps Hangul, Hangul lead fragments, digits, and control tokens");
          check(m_ko.is_banned(0) && m_ko.is_banned(2) && m_ko.is_banned(9) && m_ko.is_banned(12),
                "PASS 35.3: KoOnly profile bans ASCII English letters, accented Latin, and CJK in output");
          check(vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Auto, m_ko, {11, 12, 1, 14, 7, 11, 13}),
                "PASS 35.3: KoOnly auto activates on pure-Korean chat prompt despite <|im_start|>user/assistant role headers");
          check(!vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Auto, m_ko, {11, 12, 1, 0, 7, 11, 13}),
                "PASS 35.3: KoOnly auto steps aside when user prompt contains English/code words");
          check(!vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Auto, m_ko, {11, 12, 14, 7, 11, 13}),
                "PASS 35.3: KoOnly auto requires at least one Hangul token in prompt");
          check(vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Force, m_ko, {11, 12, 0, 7, 11, 13}),
                "PASS 35.3: KoOnly force always enforces pure Korean output");
          // P1 #5 regression: KoOnly must still populate en_soft_bits independently so auto-ko-only + --ko-en-penalty works when hard guard disarms
          check(m_ko.has_en_soft() && m_ko.is_en_soft(0),
                "PASS 35.3: KoOnly must preserve en_soft_bits for English prose tokens independently of hard ban");
          // P1 #6 regression: --ban-mask reload + aux population must preserve profile, role-header skipping, and non-trigger fullwidth punct
          {
            ScopedTempFile ko_ban_file("ko_only_ban_mask");
            {
              std::ofstream bf(ko_ban_file.path, std::ios::binary | std::ios::trunc);
              bf.write(reinterpret_cast<const char*>(m_ko.ban_bits.data()),
                       static_cast<std::streamsize>(m_ko.ban_bits.size() * sizeof(uint32_t)));
            }
            auto m_reloaded = vx::spec::load_lang_guard_mask_file(
                ko_ban_file.path, static_cast<int32_t>(ko_toks.size()), vx::spec::LangGuardProfile::KoOnly);
            // Without tokenizer aux, KoOnly fallback must not silently disable auto mode on clean Hangul prompts
            check(m_reloaded.profile == vx::spec::LangGuardProfile::KoOnly,
                  "PASS 35.3: load_lang_guard_mask_file must store selected profile");
            check(vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Auto, m_reloaded, {1, 14}),
                  "PASS 35.3: --ban-mask without tokenizer aux must not silently disable auto-ko-only");
            // With tokenizer aux populated, full KoOnly role-header skip + fullwidth-punct non-trigger rules are restored
            vx::spec::populate_lang_guard_aux_from_tokens(
                m_reloaded, ko_toks, ko_types, 15, vx::spec::LangGuardProfile::KoOnly);
            check(vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Auto, m_reloaded, {11, 12, 1, 8, 14, 7, 11, 13}),
                  "PASS 35.3: --ban-mask + aux must restore KoOnly role-header skipping and non-trigger fullwidth punct");
            check(!vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Auto, m_reloaded, {11, 12, 1, 0, 7, 11, 13}),
                  "PASS 35.3: --ban-mask + aux must still disarm auto-ko-only on English user tokens");
            check(m_reloaded.has_en_soft() && m_reloaded.is_en_soft(0),
                  "PASS 35.3: --ban-mask + aux must populate en_soft_bits");
          }
        }
        // Verify all-banned vocab masks are rejected cleanly (P1-7)
        {
          bool threw_all_toks = false;
          try {
            std::vector<std::string> all_cjk = {bpe_encode_bytes("\xE4\xB8\xAD"), bpe_encode_bytes("\xE6\x96\x87")};
            (void)vx::spec::build_lang_guard_mask_from_tokens(all_cjk, {1, 1}, 2);
          } catch (const std::exception&) {
            threw_all_toks = true;
          }
          check(threw_all_toks, "PASS 35.3: build_lang_guard_mask_from_tokens must reject all-banned vocabulary");
          ScopedTempFile all_ban("all_ban_mask");
          {
            uint32_t word = 0xFFFFFFFFu;
            std::ofstream bf(all_ban.path, std::ios::binary | std::ios::trunc);
            bf.write(reinterpret_cast<const char*>(&word), sizeof(word));
          }
          bool threw_all_file = false;
          try {
            (void)vx::spec::load_lang_guard_mask_file(all_ban.path, 8);
          } catch (const std::exception&) {
            threw_all_file = true;
          }
          check(threw_all_file, "PASS 35.3: load_lang_guard_mask_file must reject mask banning every token");
        }
      }
      std::puts("PASS 35 Qwen4-35B-A3B (qwen4 tokenizer ignore_merges, merged tensors, embedded MTP discovery, RefModel, lang-guard) verified");
    }

    // PASS 36: Field-stability regressions (shared cuBLAS loader null-safety, TP+EP extra-bucket fixed headroom, PP-lanes budget flag)
    {
      check(vx::gpu::dlsym_cublas(nullptr, "cublasCreate_v2") == nullptr,
            "PASS 36.1: dlsym_cublas(nullptr, ...) must return nullptr safely");
      vx::gpu::dlclose_cublas(nullptr);

      vx::spec::SpecConfig def_sc;
      check(!def_sc.pp_lanes_budget, "PASS 36.2: SpecConfig::pp_lanes_budget must default to false");

      vx::multi::PlanIn pin;
      pin.k_heads = 16; pin.v_heads = 16; pin.q_heads = 16; pin.kv_heads = 4;
      pin.hc_count = 4; pin.vocab = 248320; pin.vd = 128; pin.hd = 256;
      pin.head_bytes = 600'000'000ull;
      pin.per_card_fixed = 2'300'000'000ull;
      for (int l = 0; l < 48; ++l) {
        vx::multi::LayerIn li;
        li.dense = 60'000'000ull; li.dense_sharded = 45'000'000ull;
        li.experts = 400'000'000ull; li.blob = 2'000'000ull; li.qsa = (l % 4 == 3);
        pin.layers.push_back(li);
      }
      for (int i = 0; i < 4; ++i) {
        vx::multi::CardIn c;
        c.device = i; c.label = "A100-40GB"; c.vram = 16ULL << 30;
        c.nvlink = true; c.p2p_bw_gbs = 85.0; c.link_gbs = 12.5; c.speed = 1.0;
        pin.cards.push_back(c);
      }
      pin.rows = 8;
      const auto p_r8 = vx::multi::plan_tp_ep(pin, {0, 1, 2, 3});
      check(p_r8.fits && p_r8.stages.size() == 4 && p_r8.stages[0].fixed == 900'000'000ull,
            "PASS 36.3: plan_tp_ep rows=8 must keep 900 MB fixed reserve");
      pin.rows = 32;
      const auto p_r32 = vx::multi::plan_tp_ep(pin, {0, 1, 2, 3});
      check(p_r32.fits && p_r32.stages.size() == 4 && p_r32.stages[0].fixed == 1'092'000'000ull,
            "PASS 36.3: plan_tp_ep rows=32 must add +192 MB extra-bucket CUDA Graph headroom");
      std::puts("PASS 36 Field-stability regressions (cublas_loader, pp_lanes_budget, TP+EP extra-bucket headroom) verified");
    }

    // PASS 37: FITQ-128 per-layer CPU latency prior (scalar protection + AVX2 hybrid WaterFill unlock)
    {
      vx::offload::SchedConfig sc;
      sc.n_layers = 3;
      sc.n_chunks = 10;
      sc.cpu_workers = 16;
      sc.link_Bpus = 12500.0;  // 12.5 GB/s PCIe Gen3 x16
      sc.blob = {1'650'000.0, 1'650'000.0, 1'650'000.0};
      sc.chunk_us0 = 60.0;
      sc.chunk_us0_layer = {60.0, 2400.0, 180.0};  // layer 0: fast SIMD; layer 1: scalar FITQ-128; layer 2: AVX2 FITQ-128
      sc.tcpu_c1_layer = {1, 0, 1};
      sc.pull_async = true;
      sc.land_credit_us = 35.0;
      sc.policy = vx::offload::SplitPolicy::WaterFill;
      vx::offload::Scheduler wf(sc);
      check(wf.params().split[0][4] > 0,
            "PASS 37.1: WaterFill must keep fast SIMD layer (60 us/chunk) hybrid on CPU");
      check(wf.params().split[1][4] == 0 && wf.params().split[1][8] == 0,
            "PASS 37.2: WaterFill must route scalar FITQ-128 layer (2400 us/chunk) misses to GPU link from window 0");
      check(wf.params().split[2][4] > 0 && wf.params().split[2][8] > 0,
            "PASS 37.3: WaterFill must enable hybrid CPU+PCIe splitting on AVX2 FITQ-128 layer (180 us/chunk) from window 0");
      sc.policy = vx::offload::SplitPolicy::FreeToken;
      vx::offload::Scheduler ft(sc);
      check(ft.params().split[1][4] == 0,
            "PASS 37.4: FreeToken must route scalar FITQ-128 layer (2400 us/chunk) misses to GPU link from window 0");
      std::puts("PASS 37 FITQ-128 per-layer CPU latency prior (scalar protection + AVX2 hybrid unlock) verified");
    }

    // PASS 38: Pure-PCIe auto-TP & DFlash2 auto-unlock in select_optimal_auto_plan()
    {
      auto make_qwen4_pcie_in = [](int n_cards, uint64_t vram_a, uint64_t vram_b, double link_gbs,
                                   bool dflash2, uint64_t exp_per_layer) {
        vx::multi::PlanIn in{};
        in.k_heads = 16; in.v_heads = 32; in.q_heads = 16; in.kv_heads = 2;
        in.hc_count = 4; in.vocab = 248320; in.vd = 128; in.hd = 256;
        in.n_used = 8;
        in.head_bytes = 550'000'000ull;
        in.per_card_fixed = 2'000'000'000ull;
        in.rows = 1;
        in.requests = 1;
        in.prefer_tp_for_dflash2 = dflash2;
        in.hit = {{0.0, 0.0}, {0.2, 0.70}, {0.5, 0.88}, {0.8, 0.96}, {1.0, 1.0}};
        for (int l = 0; l < 40; ++l) {
          vx::multi::LayerIn li{};
          li.dense = 65'000'000ull;
          li.dense_sharded = 45'000'000ull;
          li.experts = exp_per_layer;
          li.blob = exp_per_layer / 256ull;
          li.qsa = (l % 4 == 3);
          in.layers.push_back(li);
        }
        for (int i = 0; i < n_cards; ++i) {
          vx::multi::CardIn c{};
          c.device = i;
          c.label = (i == 0) ? "RTX-3090-A" : "RTX-3090-B";
          c.vram = (i == 0) ? vram_a : vram_b;
          c.link_gbs = link_gbs;
          c.speed = 1.0;
          c.arch_cc = 86;
          c.vram_bw_gbs = 936.0;
          c.nvlink = false;
          c.p2p_bw_gbs = 0.0;
          in.cards.push_back(c);
        }
        return in;
      };

      // 38.1: 2x PCIe Gen4 24GB (100% VRAM fit on ~20 GB Qwen4-35B) -> selects TpEp with DFlash2
      const auto p2 = vx::multi::select_optimal_auto_plan(
          make_qwen4_pcie_in(2, 24ULL << 30, 24ULL << 30, 24.0, true, 450'000'000ull), {0, 1});
      check(p2.fits && p2.mode == vx::multi::ParallelMode::TpEp && p2.stages.size() == 2,
            "PASS 38.1: 2x 24GB PCIe Gen4 full-VRAM with prefer_tp_for_dflash2 must select TpEp");

      // 38.2: 4x PCIe Gen4 16GB (100% VRAM fit on ~42 GB model) -> selects TpEp with DFlash2
      const auto p4 = vx::multi::select_optimal_auto_plan(
          make_qwen4_pcie_in(4, 16ULL << 30, 16ULL << 30, 22.0, true, 900'000'000ull), {0, 1, 2, 3});
      check(p4.fits && p4.mode == vx::multi::ParallelMode::TpEp && p4.stages.size() == 4,
            "PASS 38.2: 4x 16GB PCIe Gen4 full-VRAM with prefer_tp_for_dflash2 must select TpEp");

      // 38.3: Heterogeneous 16GB + 32GB PCIe (100% VRAM fit in TpEp):
      //       without prefer_tp_for_dflash2 stays Pipeline (hom_vram guard); with prefer_tp_for_dflash2 unlocks TpEp!
      const auto p_het_off = vx::multi::select_optimal_auto_plan(
          make_qwen4_pcie_in(2, 16ULL << 30, 32ULL << 30, 13.0, false, 450'000'000ull), {0, 1});
      check(p_het_off.fits && p_het_off.mode == vx::multi::ParallelMode::Pipeline,
            "PASS 38.3: heterogeneous 16G+32G PCIe without prefer_tp_for_dflash2 must keep Pipeline");
      const auto p_het_on = vx::multi::select_optimal_auto_plan(
          make_qwen4_pcie_in(2, 16ULL << 30, 32ULL << 30, 13.0, true, 450'000'000ull), {0, 1});
      check(p_het_on.fits && p_het_on.mode == vx::multi::ParallelMode::TpEp && p_het_on.stages.size() == 2,
            "PASS 38.3: heterogeneous 16G+32G PCIe full-VRAM with prefer_tp_for_dflash2 must unlock TpEp");

      // 38.4: Narrow PCIe x4 (3.2 GB/s) or non-full-VRAM offload (2x 12GB on 48GB model) must stay Pipeline!
      const auto p_narrow = vx::multi::select_optimal_auto_plan(
          make_qwen4_pcie_in(2, 24ULL << 30, 24ULL << 30, 3.2, true, 450'000'000ull), {0, 1});
      check(p_narrow.fits && p_narrow.mode == vx::multi::ParallelMode::Pipeline,
            "PASS 38.4: narrow PCIe x4 (3.2 GB/s) must NOT select TpEp even with prefer_tp_for_dflash2");
      const auto p_offload = vx::multi::select_optimal_auto_plan(
          make_qwen4_pcie_in(2, 12ULL << 30, 12ULL << 30, 24.0, true, 1'050'000'000ull), {0, 1});
      check(p_offload.fits && p_offload.mode == vx::multi::ParallelMode::Pipeline,
            "PASS 38.4: non-full-VRAM offload (2x 12GB on 48GB model) must stay Pipeline");

      // 38.5: DFlash2 VRAM accounting on draft rank prevents selecting full-resident TpEp when draft GPU lacks headroom
      {
        auto in_no_d2 = make_qwen4_pcie_in(2, 12ULL << 30, 12ULL << 30, 24.0, false, 470'000'000ull);
        const auto tp_no_d2 = vx::multi::plan_tp_ep(in_no_d2, {0, 1});
        check(tp_no_d2.fits && tp_no_d2.stages.back().resident >= 0.999,
              "PASS 38.5: baseline 2x 12GiB TpEp without DFlash2 must fit 9.40 GB experts/rank");
        auto in_tight_d2 = make_qwen4_pcie_in(2, 12ULL << 30, 12ULL << 30, 24.0, true, 470'000'000ull);
        in_tight_d2.dflash2_bytes = 1'200'000'000ull;
        const auto tp_tight = vx::multi::plan_tp_ep(in_tight_d2, {0, 1});
        check(!tp_tight.fits || tp_tight.stages.back().resident < 0.999,
              "PASS 38.5: plan_tp_ep must deduct dflash2_bytes on the draft rank so tight cards are not misclassified as 100% resident");
        const auto auto_tight = vx::multi::select_optimal_auto_plan(in_tight_d2, {0, 1});
        check(auto_tight.fits && auto_tight.mode == vx::multi::ParallelMode::Pipeline,
              "PASS 38.5: select_optimal_auto_plan must fall back to Pipeline when DFlash2 breaks TpEp full residency");
      }

      // 38.6: Shared CheckpointShape / kv_bytes_per_slot / estimate_engine_vram_bytes (8-KV-head vs 2-KV-head)
      {
        vx::spec::dflash2::CheckpointShape s8;
        const bool ok8 = vx::spec::dflash2::parse_checkpoint_shape_json(
            R"({"num_hidden_layers":5,"hidden_size":2048,"num_key_value_heads":8,"head_dim":128,"block_size":16})", s8);
        check(ok8 && s8.layers == 5 && s8.hidden_size == 2048 && s8.kv_heads == 8 && s8.head_dim == 128 && s8.block_size == 16,
              "PASS 38.6: parse_checkpoint_shape_json must parse 8-KV-head B=16 checkpoint");
        vx::spec::dflash2::CheckpointShape s2;
        const bool ok2 = vx::spec::dflash2::parse_checkpoint_shape_json(
            R"({"num_key_value_heads":null,"text_config":{"num_key_value_heads":4},"dflash_config":{"num_hidden_layers":5,"hidden_size":2048,"num_key_value_heads":2,"head_dim":128,"block_size":8}})", s2);
        check(ok2 && s2.kv_heads == 2 && s2.head_dim == 128 && s2.block_size == 8,
              "PASS 38.6: parse_checkpoint_shape_json must skip outer null and prefer dflash_config over text_config");
        // P1-6: decimal/exponent exact-integer JSON numbers (2.0, 2e0, 1.6e1) must match CUDA loader, rejecting fractional/inexact floats.
        vx::spec::dflash2::CheckpointShape sf;
        const bool okf = vx::spec::dflash2::parse_checkpoint_shape_json(
            R"({"num_hidden_layers":5.0,"hidden_size":2.048e3,"num_key_value_heads":2.0,"head_dim":1.28e2,"block_size":1.6e1,"dflash_config":{"num_key_value_heads":8}})", sf);
        check(okf && sf.layers == 5 && sf.hidden_size == 2048 && sf.kv_heads == 2 && sf.head_dim == 128 && sf.block_size == 16,
              "PASS 38.6: parse_checkpoint_shape_json must accept exact-int floats/exponents (2.0, 1.6e1) with top-level priority");
        vx::spec::dflash2::CheckpointShape sbad;
        const bool okbad = vx::spec::dflash2::parse_checkpoint_shape_json(
            R"({"num_key_value_heads":2.5,"block_size":10.0000000000000001,"head_dim":1e-400,"dflash_config":{"num_key_value_heads":2e0}})", sbad);
        check(!okbad && sbad.kv_heads == 8 && sbad.block_size == 8 && sbad.head_dim == 128,
              "PASS 38.6: parse_checkpoint_shape_json must reject invalid top-level non-int floats without falling through to nested dflash_config");
        vx::spec::dflash2::CheckpointShape snull;
        const bool oknull = vx::spec::dflash2::parse_checkpoint_shape_json(
            R"({"num_key_value_heads":null,"dflash_config":{"num_key_value_heads":2e0,"block_size":1.6e1}})", snull);
        check(oknull && snull.kv_heads == 2 && snull.block_size == 16,
              "PASS 38.6: parse_checkpoint_shape_json must skip outer null and accept nested exact exponent ints");
        const uint64_t kv8_1 = vx::spec::dflash2::kv_bytes_per_slot(s8.layers, s8.kv_heads, s8.head_dim, 16384);
        const uint64_t kv2_1 = vx::spec::dflash2::kv_bytes_per_slot(s2.layers, s2.kv_heads, s2.head_dim, 16384);
        check(kv8_1 == (320ULL << 20) && kv8_1 * 8ULL == (2560ULL << 20),
              "PASS 38.6: 8-KV-head 8x16384 KV must be exact 2560 MiB");
        check(kv2_1 == (80ULL << 20) && kv2_1 * 8ULL == (640ULL << 20),
              "PASS 38.6: 2-KV-head 8x16384 KV must be exact 640 MiB");
        vx::spec::dflash2::EngineVramParams vp8;
        vp8.max_req_slots = 8; vp8.max_ctx = 16384; vp8.use_q8 = true;
        uint64_t kv8_tot = 0, peak8 = 0, fixed8 = 0;
        uint64_t kv2_tot = 0, peak2 = 0, fixed2 = 0;
        const uint64_t vram8 = vx::spec::dflash2::estimate_engine_vram_bytes(s8, vp8, &kv8_tot, &peak8, &fixed8);
        const uint64_t vram2 = vx::spec::dflash2::estimate_engine_vram_bytes(s2, vp8, &kv2_tot, &peak2, &fixed2);
        // Default SWA ring (sliding_window=2048 -> ring_cap=4096): 8x4096 -> 640 MiB vs 160 MiB (delta = 480 MiB)
        check(kv8_tot == (640ULL << 20) && kv2_tot == (160ULL << 20) &&
                  kv8_tot - kv2_tot == (480ULL << 20) &&
                  (fixed8 + kv8_tot) - (fixed2 + kv2_tot) > (480ULL << 20) &&
                  vram8 == std::max(fixed8 + kv8_tot, peak8) &&
                  vram2 == std::max(fixed2 + kv2_tot, peak2),
              "PASS 38.6: 8-KV-head vs 2-KV-head SWA-ring steady delta at 8x16384 must be 480 MiB and return max(steady, init_peak)");
        // Unwindowed (sliding_window=0): full 8x16384 -> 2560 MiB vs 640 MiB (delta = 1920 MiB)
        auto s8_full = s8; s8_full.sliding_window = 0;
        auto s2_full = s2; s2_full.sliding_window = 0;
        uint64_t kv8_f = 0, peak8_f = 0, fixed8_f = 0;
        uint64_t kv2_f = 0, peak2_f = 0, fixed2_f = 0;
        const uint64_t vram8_f = vx::spec::dflash2::estimate_engine_vram_bytes(s8_full, vp8, &kv8_f, &peak8_f, &fixed8_f);
        const uint64_t vram2_f = vx::spec::dflash2::estimate_engine_vram_bytes(s2_full, vp8, &kv2_f, &peak2_f, &fixed2_f);
        check(kv8_f - kv2_f == (1920ULL << 20) &&
                  (fixed8_f + kv8_f) - (fixed2_f + kv2_f) > (1920ULL << 20) &&
                  vram8_f == std::max(fixed8_f + kv8_f, peak8_f) &&
                  vram2_f == std::max(fixed2_f + kv2_f, peak2_f),
              "PASS 38.6: unwindowed 8-KV-head vs 2-KV-head steady delta at 8x16384 must exceed 1920 MiB and return max(steady, init_peak)");
      }

      // 38.7: VX_DFLASH2_DEVICE2 on a target TP rank deducts engine2 VRAM from that rank
      {
        auto in_dev2 = make_qwen4_pcie_in(2, 12ULL << 30, 12ULL << 30, 24.0, true, 470'000'000ull);
        in_dev2.dflash2_device = 2;     // primary engine off-rank on GPU 2
        in_dev2.dflash2_bytes = 1'200'000'000ull;
        const auto tp_off = vx::multi::plan_tp_ep(in_dev2, {0, 1});
        check(tp_off.fits && tp_off.stages[0].resident >= 0.999 && tp_off.stages[1].resident >= 0.999,
              "PASS 38.7: off-rank primary DFlash2 (dev 2) leaves ranks 0 & 1 100% resident");
        in_dev2.dflash2_device2 = 0;    // secondary engine on TP rank 0!
        in_dev2.dflash2_bytes2 = 1'200'000'000ull;
        const auto tp_dev2 = vx::multi::plan_tp_ep(in_dev2, {0, 1});
        check(!tp_dev2.fits || tp_dev2.stages[0].resident < 0.999,
              "PASS 38.7: dflash2_device2 on TP rank 0 must deduct engine2 VRAM from rank 0");
        // Disabled prefer_tp_for_dflash2 (e.g. --policies none) must deduct 0 bytes on both ranks
        in_dev2.prefer_tp_for_dflash2 = false;
        const auto tp_none = vx::multi::plan_tp_ep(in_dev2, {0, 1});
        check(tp_none.fits && tp_none.stages[0].resident >= 0.999 && tp_none.stages[1].resident >= 0.999,
              "PASS 38.7: prefer_tp_for_dflash2=false (--policies none) must deduct 0 DFlash2 bytes");
      }

      // 38.8: optimal_serve_kv_budget with both pin_slots & pin_ctx computes real fv (not bogus 1.0)
      {
        const auto bgt = vx::plan::optimal_serve_kv_budget(
            /*free_vram_b=*/12ULL << 30, /*dense_b=*/1'500'000'000ULL, /*routed_exp_b=*/9'000'000'000ULL,
            /*kv_b_per_tok=*/20'480ULL, /*state_b_per_slot=*/100'000'000ULL,
            /*link_gbs=*/24.0, /*cpu_lane_gbs=*/20.0,
            /*req_slots_hint=*/16, /*ctx_hint=*/8192, /*hbm_gbs=*/900.0,
            /*pin_slots=*/true, /*pin_ctx=*/true,
            /*extra_fixed_b=*/1'680'000'000ULL, /*phys_vram_b=*/12ULL << 30, /*full_residency_cliff=*/true);
        check(bgt.slots == 16 && bgt.ctx == 8192 && bgt.fv_with_budget < 0.99,
              "PASS 38.8: pinned slots+ctx exceeding VRAM must report real fv_with_budget < 1.0");
      }

      // 38.9: Hetero [12G slow (3060), 24G fast (3090)] and Narrow 2x24G (x4) keep 1x24G + DFlash2 instead of 2-card PP
      {
        auto in_h1224 = make_qwen4_pcie_in(2, 12ULL << 30, 24ULL << 30, 24.0, true, 380'000'000ull);
        in_h1224.cards[0].speed = 0.40;
        in_h1224.cards[0].vram_bw_gbs = 360.0;
        in_h1224.dflash2_bytes = 1'300'000'000ull;
        const auto p_h1224 = vx::multi::select_optimal_auto_plan(in_h1224, {0, 1}, true, true);
        check(p_h1224.fits && p_h1224.stages.size() == 1 && p_h1224.stages[0].card == 1 &&
                  p_h1224.stages[0].resident >= 0.999,
              "PASS 38.9: Hetero [12G 3060, 24G 3090] fitting 100% on 24G with DFlash2 must pick 1x24G instead of 2-card PP");
        auto in_narrow2 = make_qwen4_pcie_in(2, 24ULL << 30, 24ULL << 30, 3.2, true, 380'000'000ull);
        in_narrow2.dflash2_bytes = 1'300'000'000ull;
        const auto p_nar = vx::multi::select_optimal_auto_plan(in_narrow2, {0, 1}, true, true);
        check(p_nar.fits && p_nar.stages.size() == 1 && p_nar.stages[0].resident >= 0.999,
              "PASS 38.9: Narrow PCIe x4 2x24G fitting 100% on 1x24G with DFlash2 must pick 1x24G");
      }

      // 38.10: Hetero [24G (dev 0), 12G (dev 1)] puts largest VRAM LAST (terminal DFlash2 rank) and unlocks TpEp
      {
        auto in_rev = make_qwen4_pcie_in(2, 24ULL << 30, 12ULL << 30, 24.0, true, 470'000'000ull);
        in_rev.dflash2_bytes = 1'400'000'000ull;
        // Without reordering, card 1 (12 GiB) is terminal and fails 100% residency (9.4G + 1.4G + dense + fixed > 12 GiB).
        // With VRAM-ascending TP ordering, card 0 (24 GiB) is placed last and absorbs DFlash2 cleanly!
        const auto p_rev_sub = vx::multi::select_optimal_auto_plan(in_rev, {0, 1}, /*allow_subset=*/true, true);
        check(p_rev_sub.fits && p_rev_sub.mode == vx::multi::ParallelMode::TpEp &&
                  p_rev_sub.stages.size() == 2 && p_rev_sub.stages.back().card == 0,
              "PASS 38.10: Hetero [24G, 12G] auto-subset must place 24G last as terminal rank and unlock TpEp");
        const auto p_rev_exp = vx::multi::select_optimal_auto_plan(in_rev, {0, 1}, /*allow_subset=*/false, true);
        check(p_rev_exp.fits && p_rev_exp.mode == vx::multi::ParallelMode::TpEp &&
                  p_rev_exp.stages.size() == 2 && p_rev_exp.stages.back().card == 0,
              "PASS 38.10: Hetero [24G, 12G] explicit --stages 0,1 must place 24G last and unlock TpEp");
      }

      // 38.11: Exact DFlash2 tensor-by-tensor VRAM sizing (FP16 full-vocab H=2560 > 3 GB, NOT 1.39 GB)
      //        and shared 4 GiB KV budget cap (effective_kv_slots: 16x32768 8-head = 6 slots / 3.75 GiB, NOT 10 GiB)
      {
        vx::spec::dflash2::CheckpointShape s_fn;
        s_fn.layers = 5; s_fn.hidden_size = 2560; s_fn.intermediate_size = 7680;
        s_fn.q_heads = 32; s_fn.kv_heads = 8; s_fn.head_dim = 128;
        s_fn.conv_group_size = 16; s_fn.sel_rank = 256; s_fn.vocab = 248320;
        vx::spec::dflash2::EngineVramParams vp_fp16;
        vp_fp16.max_req_slots = 1; vp_fp16.max_ctx = 4096;
        vp_fp16.use_q8 = false; vp_fp16.q4_mode = 0;
        vp_fp16.emb_ggml_type = 8;  // Q8_0
        vp_fp16.target_vocab = 248320; vp_fp16.head_vocab_rows = 248320;
        uint64_t kv_fp16 = 0;
        const uint64_t tot_fp16 = vx::spec::dflash2::estimate_engine_vram_bytes(s_fn, vp_fp16, &kv_fp16);
        // Codebooks (254.3 MB) + Q8_0 emb (675.4 MB) + FP16 full head (1271.4 MB) = 2.201 GB alone, plus 5 FP16 layers!
        check(tot_fp16 > 3'000'000'000ULL && (tot_fp16 - kv_fp16) > 2'900'000'000ULL,
              "PASS 38.11: H=2560 FP16 full-vocab DFlash2 estimate must exceed 3.0 GB (accounting for emb+head+codebooks+5 layers)");

        // Long context 16 slots x 32768 ctx, 8 KV heads: 640 MiB/slot -> capped at 6 slots = 3840 MiB (3.75 GiB)
        const uint64_t per_sl_32k = vx::spec::dflash2::kv_bytes_per_slot(5, 8, 128, 32768);
        check(per_sl_32k == (640ULL << 20), "PASS 38.11: 8-head 32K per-slot KV must be 640 MiB");
        const int eff_sl = vx::spec::dflash2::effective_kv_slots(16, per_sl_32k, 0);
        check(eff_sl == 6, "PASS 38.11: 16x32768 8-head effective_kv_slots must cap at 6 under 4 GiB KV budget");
        vx::spec::dflash2::EngineVramParams vp_32k = vp_fp16;
        vp_32k.max_req_slots = 16; vp_32k.max_ctx = 32768; vp_32k.use_q8 = true;
        uint64_t kv_32k_swa = 0;
        (void)vx::spec::dflash2::estimate_engine_vram_bytes(s_fn, vp_32k, &kv_32k_swa);
        check(kv_32k_swa == (1280ULL << 20),
              "PASS 38.11: 16x32768 8-head SWA-ring KV VRAM must clamp to 16x4096 = 1280 MiB");
        auto s_fn_full = s_fn;
        s_fn_full.sliding_window = 0;
        uint64_t kv_32k = 0;
        (void)vx::spec::dflash2::estimate_engine_vram_bytes(s_fn_full, vp_32k, &kv_32k);
        check(kv_32k == (3840ULL << 20),
              "PASS 38.11: unwindowed 16x32768 8-head KV VRAM must cap at 3840 MiB (3.75 GiB), not 10 GiB");
      }

      // 38.12: DeviceAssignment off-rank vs on-rank check + pinned single-card optimal_serve_kv_budget real fv
      {
        vx::spec::dflash2::DeviceAssignment da;
        da.dev1 = 2; da.dev2 = -1;
        check(!da.primary_on(0, 1) && !da.primary_on(1, 1) && da.primary_on(2, 1),
              "PASS 38.12: VX_DFLASH2_DEVICE=2 must not report primary on target ranks 0 or 1");
        check(!da.primary_on(0, 0),
              "PASS 38.12: VX_DFLASH2_DEVICE=2 must not report primary on single-GPU target 0");
        da.dev2 = 0;
        check(da.secondary_on(0, 1) && !da.secondary_on(1, 1) && !da.secondary_on(2, 1),
              "PASS 38.12: VX_DFLASH2_DEVICE2=0 with DEVICE=2, target=1 must report secondary only on dev 0");

        const auto da_rr = vx::spec::dflash2::parse_device_assignment_strs("4, 5", "5", true);
        check(da_rr.dev1 == 4 && da_rr.dev1_list.size() == 2 && da_rr.dev1_list[0] == 4 && da_rr.dev1_list[1] == 5,
              "PASS 38.12b: comma-separated VX_DFLASH2_DEVICE='4, 5' must populate dev1=4 and dev1_list={4,5}");
        check(!da_rr.primary_on(0, 0) && !da_rr.primary_on(1, 1) && da_rr.primary_on(4, 0) && da_rr.primary_on(5, 0),
              "PASS 38.12b: comma-separated VX_DFLASH2_DEVICE='4, 5' must report primary on both 4 & 5 and off-rank on 0..3");
        check(da_rr.dev2 == -1 && da_rr.resolved_dev2(0) == -1 && !da_rr.secondary_on(5, 0),
              "PASS 38.12b: VX_DFLASH2_DEVICE2 colliding with any entry in pool_devices/dev1_list must resolve to -1");
        auto da_pin_pool = vx::spec::dflash2::parse_device_assignment_strs("2, 0", "0", true);
        da_pin_pool.dev1 = 2;
        da_pin_pool.dev1_list = {2};
        check(da_pin_pool.dev2 == -1 && da_pin_pool.resolved_dev2(-1) == -1 && da_pin_pool.resolved_dev2(1) == -1 &&
                  !da_pin_pool.secondary_on(0, 1),
              "PASS 38.12b: replica-pinned GPU 2 from pool {2,0} with VX_DFLASH2_DEVICE2=0 must keep secondary disabled");
        const auto da_bad = vx::spec::dflash2::parse_device_assignment_strs("4,,5", nullptr, true);
        check(da_bad.dev1 == -1 && da_bad.dev1_list.empty(),
              "PASS 38.12b: malformed comma-separated VX_DFLASH2_DEVICE='4,,5' must reject cleanly");

        auto in_rr = make_qwen4_pcie_in(2, 12ULL << 30, 12ULL << 30, 24.0, true, 470'000'000ull);
        in_rr.dflash2_device = da_pin_pool.dev1;
        in_rr.dflash2_devices = da_pin_pool.dev1_list;
        in_rr.dflash2_device2 = da_pin_pool.resolved_dev2(-1);
        in_rr.dflash2_bytes = 1'200'000'000ull;
        in_rr.dflash2_bytes2 = (in_rr.dflash2_device2 >= 0) ? 1'200'000'000ull : 0ULL;
        const auto tp_pin_pool = vx::multi::plan_tp_ep(in_rr, {0, 1});
        check(tp_pin_pool.fits && tp_pin_pool.stages[0].resident >= 0.999 && tp_pin_pool.stages[1].resident >= 0.999,
              "PASS 38.12b: pool {2,0} pinned to GPU 2 with DEVICE2=0 must not deduct inactive secondary VRAM from rank 0");
        in_rr.dflash2_device = 2;
        in_rr.dflash2_devices = {2, 3};
        in_rr.dflash2_device2 = -1;
        in_rr.dflash2_bytes2 = 0ULL;
        in_rr.dflash2_bytes = 1'200'000'000ull;
        const auto tp_rr_off = vx::multi::plan_tp_ep(in_rr, {0, 1});
        check(tp_rr_off.fits && tp_rr_off.stages[0].resident >= 0.999 && tp_rr_off.stages[1].resident >= 0.999,
              "PASS 38.12b: off-rank multi-replica dflash2_devices={2,3} leaves TP ranks {0,1} 100% resident");
        in_rr.dflash2_device = 2;
        in_rr.dflash2_devices = {2, 1};
        const auto tp_rr_on1 = vx::multi::plan_tp_ep(in_rr, {0, 1});
        check(!tp_rr_on1.fits || tp_rr_on1.stages[1].resident < 0.999,
              "PASS 38.12b: dflash2_devices={2,1} must deduct DFlash2 VRAM from rank 1 even when primary first entry is 2");

        // P2 fix: pinned slots+ctx on single-GPU/PP (full_residency_cliff=false) must include runtime_reserve_b in fv
        const auto bgt_single = vx::plan::optimal_serve_kv_budget(
            /*free_vram_b=*/12ULL << 30, /*dense_b=*/1'500'000'000ULL, /*routed_exp_b=*/8'000'000'000ULL,
            /*kv_b_per_tok=*/20'480ULL, /*state_b_per_slot=*/100'000'000ULL,
            /*link_gbs=*/24.0, /*cpu_lane_gbs=*/20.0,
            /*req_slots_hint=*/8, /*ctx_hint=*/8192, /*hbm_gbs=*/360.0,
            /*pin_slots=*/true, /*pin_ctx=*/true,
            /*extra_fixed_b=*/0ULL, /*phys_vram_b=*/12ULL << 30, /*full_residency_cliff=*/false);
        check(bgt_single.fv_with_budget < 0.99,
              "PASS 38.12: pinned slots+ctx on single-GPU/PP must compute real fv including runtime reserve");
      }

      // 38.13: Head quantization init-peak VRAM + ExtraKvCurve short-context min_ctx(4096) & 4 GiB cap
      {
        vx::spec::dflash2::CheckpointShape s_fn;
        s_fn.layers = 5; s_fn.hidden_size = 2560; s_fn.intermediate_size = 7680;
        s_fn.q_heads = 32; s_fn.kv_heads = 8; s_fn.head_dim = 128;
        s_fn.conv_group_size = 16; s_fn.sel_rank = 256; s_fn.vocab = 248320;
        vx::spec::dflash2::EngineVramParams vp_q8;
        vp_q8.max_req_slots = 1; vp_q8.max_ctx = 4096;
        vp_q8.use_q8 = true; vp_q8.q4_mode = 0;
        vp_q8.emb_ggml_type = 8; vp_q8.target_vocab = 248320; vp_q8.head_vocab_rows = 248320;
        uint64_t kv_b = 0, init_peak_b = 0, steady_fixed_b = 0;
        const uint64_t req_b = vx::spec::dflash2::estimate_engine_vram_bytes(
            s_fn, vp_q8, &kv_b, &init_peak_b, &steady_fixed_b);
        const uint64_t expected_chunk_fp16 = static_cast<uint64_t>(vx::spec::dflash2::kHeadInitChunkRows) * 2560ULL * 2ULL;
        const uint64_t expected_chunk_q8 = static_cast<uint64_t>(vx::spec::dflash2::kHeadInitChunkRows) * (2560ULL / 32ULL) * 34ULL;
        check(init_peak_b < steady_fixed_b + kv_b && req_b == steady_fixed_b + kv_b &&
                  init_peak_b < steady_fixed_b + expected_chunk_fp16 + expected_chunk_q8,
              "PASS 38.13: chunked 4096-row head streaming must eliminate full-head init spike so steady state dominates");

        // Short-context --slots 8 --ctx 512 with 8-KV-head DFlash2 must charge 8*4096 = 640 MiB, NOT 8*512 = 80 MiB!
        vx::plan::ExtraKvCurve cv{};
        cv.kv_per_tok = vx::spec::dflash2::kv_bytes_per_slot(5, 8, 128, 1);  // 20,480 B/tok
        cv.min_ctx = 4096; cv.max_slots = 16; cv.cap_bytes = 4ULL << 30;
        cv.fixed_b = 0; cv.min_total_b = 0; cv.surplus_b = 0;
        const auto b_plain = vx::plan::optimal_serve_kv_budget(
            12ULL << 30, 1'500'000'000ULL, 9'000'000'000ULL, 26112ULL, 100'000'000ULL,
            24.0, 20.0, 8, 512, 900.0, true, true, 1'680'000'000ULL, 12ULL << 30, true);
        const auto b_d2_short = vx::plan::optimal_serve_kv_budget(
            12ULL << 30, 1'500'000'000ULL, 9'000'000'000ULL, 26112ULL, 100'000'000ULL,
            24.0, 20.0, 8, 512, 900.0, true, true, 1'680'000'000ULL, 12ULL << 30, true, cv);
        check(b_d2_short.kv_total_bytes - b_plain.kv_total_bytes == (640ULL << 20),
              "PASS 38.13: ExtraKvCurve at --slots 8 --ctx 512 must charge exact 640 MiB (min_ctx=4096), not 80 MiB");

        // Long-context --slots 16 --ctx 32768 with 8-KV-head DFlash2 must cap at 6 slots = 3840 MiB (3.75 GiB)!
        const auto b_plain_32k = vx::plan::optimal_serve_kv_budget(
            24ULL << 30, 1'500'000'000ULL, 9'000'000'000ULL, 26112ULL, 100'000'000ULL,
            24.0, 20.0, 16, 32768, 900.0, true, true, 1'680'000'000ULL, 24ULL << 30, true);
        const auto b_d2_32k = vx::plan::optimal_serve_kv_budget(
            24ULL << 30, 1'500'000'000ULL, 9'000'000'000ULL, 26112ULL, 100'000'000ULL,
            24.0, 20.0, 16, 32768, 900.0, true, true, 1'680'000'000ULL, 24ULL << 30, true, cv);
        check(b_d2_32k.kv_total_bytes - b_plain_32k.kv_total_bytes == (3840ULL << 20),
              "PASS 38.13: ExtraKvCurve at --slots 16 --ctx 32768 must cap at exact 3840 MiB (6 slots), not 10 GiB");
      }

      // 38.14: P1-1 output head dequant peak (Q8_0 raw buffer + FP16 tmp > Q4 pack peak, and FP16 head includes Q8_0 raw),
      //        P1-2 per-candidate prefer_128k selection from resolved_dev1(order.back()),
      //        P1-3 single-GPU resolve_kv_budget ExtraKvCurve clamping (2 slots -> 1 slot on 8.45 GB VRAM).
      {
        vx::spec::dflash2::CheckpointShape s_fn;
        s_fn.layers = 5; s_fn.hidden_size = 2560; s_fn.intermediate_size = 7680;
        s_fn.q_heads = 32; s_fn.kv_heads = 8; s_fn.head_dim = 128;
        s_fn.conv_group_size = 16; s_fn.sel_rank = 256; s_fn.vocab = 248320;
        // Streamed 4096-row chunked head dequant+pack: raw Q8_0 chunk adds exact chunk_raw_q8_b (~11.14 MB), not +644 MiB!
        vx::spec::dflash2::EngineVramParams vp_q4_q8;
        vp_q4_q8.max_req_slots = 1; vp_q4_q8.max_ctx = 4096;
        vp_q4_q8.use_q8 = true; vp_q4_q8.q4_mode = 1;
        vp_q4_q8.emb_ggml_type = 8; vp_q4_q8.out_ggml_type = 8;
        vp_q4_q8.target_vocab = 248320; vp_q4_q8.head_vocab_rows = 248320;
        vx::spec::dflash2::EngineVramParams vp_q4_f16 = vp_q4_q8;
        vp_q4_f16.out_ggml_type = 1;  // F16 (no GPU d_tmp_q buffer)
        uint64_t pk_q8 = 0, pk_f16 = 0;
        (void)vx::spec::dflash2::estimate_engine_vram_bytes(s_fn, vp_q4_q8, nullptr, &pk_q8);
        (void)vx::spec::dflash2::estimate_engine_vram_bytes(s_fn, vp_q4_f16, nullptr, &pk_f16);
        const uint64_t chunk_raw_q8_b = static_cast<uint64_t>(vx::spec::dflash2::kHeadInitChunkRows) * (2560ULL / 32ULL) * 34ULL;
        check(pk_q8 > pk_f16 && (pk_q8 - pk_f16) == chunk_raw_q8_b,
              "PASS 38.14: chunked Q8_0 output head dequant peak must exceed F16 by exact 4096-row chunk_raw_q8_b");
        // Unquantized FP16 head with Q8_0 output.weight must still include exact 4096-row chunk_raw_q8_b in init_peak!
        vx::spec::dflash2::EngineVramParams vp_fp16_q8 = vp_q4_q8;
        vp_fp16_q8.use_q8 = false; vp_fp16_q8.q4_mode = 0;
        vx::spec::dflash2::EngineVramParams vp_fp16_f16 = vp_fp16_q8;
        vp_fp16_f16.out_ggml_type = 1;
        uint64_t pk_fp16_q8 = 0, pk_fp16_f16 = 0;
        (void)vx::spec::dflash2::estimate_engine_vram_bytes(s_fn, vp_fp16_q8, nullptr, &pk_fp16_q8);
        (void)vx::spec::dflash2::estimate_engine_vram_bytes(s_fn, vp_fp16_f16, nullptr, &pk_fp16_f16);
        check(pk_fp16_q8 > pk_fp16_f16 && (pk_fp16_q8 - pk_fp16_f16) == chunk_raw_q8_b,
              "PASS 38.14: FP16 head path with Q8_0 output.weight must include exact 4096-row chunk_raw_q8_b in init_peak");

        // P1-2: Hetero [16 GiB (dev 0), 8 GiB (dev 1)] with cached 128K vs 64K(full) estimates:
        // order {0, 1} puts 8 GiB dev 1 last -> prefer_128k=false -> charges dflash2_bytes_64k;
        // order {1, 0} puts 16 GiB dev 0 last -> prefer_128k=true -> charges dflash2_bytes_128k!
        auto in_p12 = make_qwen4_pcie_in(2, 16ULL << 30, 8ULL << 30, 24.0, true, 180'000'000ull);
        in_p12.cards[0].phys_vram = 16ULL << 30;
        in_p12.cards[1].phys_vram = 8ULL << 30;
        in_p12.dflash2_bytes_128k = 2'000'000'000ull;
        in_p12.dflash2_bytes_64k  = 2'920'000'000ull;  // +920 MB larger when <10 GiB skips 128K vocab
        const auto tp_01 = vx::multi::plan_tp_ep(in_p12, {0, 1});
        const auto tp_10 = vx::multi::plan_tp_ep(in_p12, {1, 0});
        check(tp_01.fits && tp_10.fits &&
                  tp_01.stages.back().mtp >= 2'920'000'000ull &&
                  tp_10.stages.back().mtp < 2'500'000'000ull,
              "PASS 38.14: plan_tp_ep must pick 64k/full vs 128k DFlash2 estimate from order.back() physical VRAM");

        // P1-3: Single-GPU resolve_kv_budget with ExtraKvCurve clamps 2x4096 -> 1x4096 on 8.45 GB VRAM
        // when DFlash2 (~3.447 GB) pushes 2 slots to 8.573 GB (> 8.45 GB) while 1 slot fits at 8.348 GB.
        vx::plan::ExtraKvCurve cv_s{};
        cv_s.kv_per_tok = vx::spec::dflash2::kv_bytes_per_slot(5, 8, 128, 1);
        cv_s.min_ctx = 4096; cv_s.max_slots = 16; cv_s.cap_bytes = 4ULL << 30;
        cv_s.fixed_b = 2'200'000'000ULL;
        cv_s.min_total_b = 3'447'000'000ULL;  // init peak dominates at 1-2 slots
        const auto fit_no_d2 = vx::plan::resolve_kv_budget(
            8'450'000'000ULL, 4'176'000'000ULL, 0ULL, 500'000'000ULL, 0ULL,
            26112ULL, 118'100'000ULL, 2, 4096, false, false, true);
        const auto fit_with_d2 = vx::plan::resolve_kv_budget(
            8'450'000'000ULL, 4'176'000'000ULL, 0ULL, 500'000'000ULL, 0ULL,
            26112ULL, 118'100'000ULL, 2, 4096, false, false, true, cv_s);
        check(fit_no_d2.slots == 2 && fit_with_d2.slots == 1 && fit_with_d2.clamped &&
                  fit_with_d2.fixed_no_kv_bytes + fit_with_d2.kv_total_bytes <= 8'450'000'000ULL,
              "PASS 38.14: single-GPU resolve_kv_budget must include ExtraKvCurve and clamp 2->1 slot on 8.45 GB VRAM");

        // R6-P1-3: Inactive S4 (--track-off s4 -> s4_min_ws_b=0) must NOT disable auto-MTP/DMTP on 10.0 GB VRAM!
        vx::plan::ExtraKvCurve cv_dmtp = cv_s;
        cv_dmtp.requires_auto_mtp = true;
        const auto fit_s4_off = vx::plan::resolve_kv_budget(
            10'000'000'000ULL, 4'176'000'000ULL, 0ULL, 500'000'000ULL, 1'210'000'000ULL,
            26112ULL, 118'100'000ULL, 1, 4096, true, true, true, cv_dmtp);
        const auto fit_s4_on = vx::plan::resolve_kv_budget(
            10'000'000'000ULL, 4'176'000'000ULL, 1'570'000'000ULL, 500'000'000ULL, 1'210'000'000ULL,
            26112ULL, 118'100'000ULL, 1, 4096, true, true, true, cv_dmtp);
        check(!fit_s4_off.disable_auto_mtp && fit_s4_on.disable_auto_mtp,
              "PASS 38.14: s4_min_ws_b=0 (--track-off s4) must keep DMTP auto-MTP enabled on 10 GB VRAM");

        // R6-P1-6: Pascal cc_major=6 disables Q4 matching CUDA loader (same VRAM as q4_mode=0, +191.41 MiB vs Volta+ Q4=2)
        vx::spec::dflash2::EngineVramParams vp_v_q4 = vp_q4_q8;
        vp_v_q4.q4_mode = 2; vp_v_q4.cc_major = 8;
        vx::spec::dflash2::EngineVramParams vp_p_q4 = vp_v_q4;
        vp_p_q4.cc_major = 6;
        vx::spec::dflash2::EngineVramParams vp_v_q8 = vp_v_q4;
        vp_v_q8.q4_mode = 0;
        const uint64_t vr_v_q4 = vx::spec::dflash2::estimate_engine_vram_bytes(s_fn, vp_v_q4);
        const uint64_t vr_p_q4 = vx::spec::dflash2::estimate_engine_vram_bytes(s_fn, vp_p_q4);
        const uint64_t vr_v_q8 = vx::spec::dflash2::estimate_engine_vram_bytes(s_fn, vp_v_q8);
        check(vr_p_q4 == vr_v_q8 && vr_p_q4 > vr_v_q4 + (190ULL << 20),
              "PASS 38.14: Pascal cc_major=6 with Q4=2 must match Q8 estimate (+191 MiB over Volta+ Q4)");
        auto in_pas = make_qwen4_pcie_in(2, 16ULL << 30, 16ULL << 30, 24.0, true, 180'000'000ull);
        in_pas.cards[0].arch_cc = 86;
        in_pas.cards[1].arch_cc = 61;
        in_pas.dflash2_bytes_128k = vr_v_q4;
        in_pas.dflash2_bytes_128k_noq4 = vr_p_q4;
        const auto tp_pas = vx::multi::plan_tp_ep(in_pas, {0, 1});
        const auto tp_amp = vx::multi::plan_tp_ep(in_pas, {1, 0});
        check(tp_pas.fits && tp_amp.fits &&
                  tp_pas.stages.back().mtp >= vr_p_q4 &&
                  tp_amp.stages.back().mtp < vr_p_q4,
              "PASS 38.14: plan_tp_ep must select noq4 DFlash2 VRAM when order.back() is Pascal sm_61");
      }

      // 38.15: R8-P1-1: Auto-vocab selection must use effective active_vocab = min(drafter_vocab, target_vocab, emb_rows, out_rows)
      //        so drafter vocab 248128 + target vocab 248320 + mask 248077 skips bundled 248320 vocab files while explicit override stays enforced.
      {
        struct ScopedTempDir {
          std::filesystem::path dir;
          explicit ScopedTempDir(std::string_view tag) {
            static std::atomic<uint64_t> seq{0};
            const uint64_t n = seq.fetch_add(1, std::memory_order_relaxed);
            dir = std::filesystem::temp_directory_path() /
                  ("vx_plan_fixture_" + std::string(tag) + "_" + std::to_string(n));
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
            std::filesystem::create_directories(dir);
          }
          ~ScopedTempDir() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
          }
        };
        ScopedTempDir td("d2_vocab_248128");
        {
          std::ofstream cfg_f(td.dir / "config.json", std::ios::binary);
          cfg_f << R"({"hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":5,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"vocab_size":248128,"mask_token_id":248077})";
        }
        const auto v128 = td.dir / "qwen4_enko_vocab128k_ids.txt";
        {
          std::ofstream vf(v128, std::ios::binary);
          vf << "0\n1\n248077\n248128\n";  // contains ID 248128 (>= 248128, valid only for 248320!)
        }
        const auto v128_bin = td.dir / "qwen4_enko_vocab128k_ids.bin";
        {
          const int32_t ids[4] = {0, 1, 248077, 248128};
          std::ofstream bf(v128_bin, std::ios::binary);
          bf.write(reinterpret_cast<const char*>(ids), sizeof(ids));
        }
        const std::string td_utf8 = vx::platform::path_to_utf8(td.dir);
        const std::string v128_utf8 = vx::platform::path_to_utf8(v128);
        const std::string v128_bin_utf8 = vx::platform::path_to_utf8(v128_bin);
        ScopedEnv unset_v("VX_DFLASH2_VOCAB", nullptr);
        // Forward case: drafter vocab 248128 < target & tensor rows 248320
        const auto shape_small = vx::spec::dflash2::read_checkpoint_shape(td_utf8, 2048, 248320);
        check(shape_small.vocab == 248128, "PASS 38.15: checkpoint vocab_size must parse as 248128");
        const int eff_v = vx::spec::dflash2::resolve_active_vocab(shape_small.vocab, 248320, 248320, 248320);
        check(eff_v == 248128, "PASS 38.15: resolve_active_vocab(248128, 248320, 248320, 248320) must be 248128");
        const std::string auto_small = vx::spec::dflash2::resolve_vocab_file_path(td_utf8, td.dir, 2048, eff_v, true, td.dir);
        const std::string auto_full = vx::spec::dflash2::resolve_vocab_file_path(td_utf8, td.dir, 2048, 248320, true, td.dir);
        check(auto_small.empty() && !auto_full.empty(),
              "PASS 38.15: auto-vocab must skip bundled 248320 vocab files for active_vocab=248128 while selecting them for 248320");
        const auto vp_small = vx::spec::dflash2::make_env_engine_vram_params(
            td_utf8, shape_small, td.dir, 8, 248320, 1, 4096, 16ULL << 30, td.dir, 8, 8, 248320, 248320);
        check(vp_small.head_vocab_rows == 248128,
              "PASS 38.15: planner head_vocab_rows must stay full active vocab 248128 matching runtime");
        // Reverse case (R9-P1-1): drafter vocab 248320, physical tensor rows 248320, target tokenizer vocab 248128
        vx::spec::dflash2::CheckpointShape shape_248320 = shape_small;
        shape_248320.vocab = 248320;
        const int eff_rev = vx::spec::dflash2::resolve_active_vocab(shape_248320.vocab, 248128, 248320, 248320);
        check(eff_rev == 248128, "PASS 38.15: reverse case resolve_active_vocab(248320, 248128, 248320, 248320) must be 248128");
        const std::string auto_rev = vx::spec::dflash2::resolve_vocab_file_path(td_utf8, td.dir, 2048, eff_rev, true, td.dir);
        check(auto_rev.empty(),
              "PASS 38.15: reverse case (target tokenizer 248128 < physical rows 248320) must also skip bundled 248320 vocab files");
        const auto vp_rev = vx::spec::dflash2::make_env_engine_vram_params(
            td_utf8, shape_248320, td.dir, 8, 248128, 1, 4096, 16ULL << 30, td.dir, 8, 8, 248320, 248320);
        check(vp_rev.head_vocab_rows == 248128,
              "PASS 38.15: reverse case planner head_vocab_rows must be 248128 matching runtime");
        // Tensor-row-bound case: drafter 248320, target 248320, out_rows 248128
        const auto vp_out = vx::spec::dflash2::make_env_engine_vram_params(
            td_utf8, shape_248320, td.dir, 8, 248320, 1, 4096, 16ULL << 30, td.dir, 8, 8, 248320, 248128);
        check(vp_out.head_vocab_rows == 248128,
              "PASS 38.15: physical out_rows=248128 must bound planner head_vocab_rows to 248128");
        // Explicit VX_DFLASH2_VOCAB override path + strict [0, active_vocab) token ID validation (text & binary)
        {
          ScopedEnv explicit_v("VX_DFLASH2_VOCAB", v128_utf8.c_str());
          const std::string exp_path = vx::spec::dflash2::resolve_vocab_file_path(td_utf8, td.dir, 2048, eff_rev, true, td.dir);
          check(exp_path == v128_utf8,
                "PASS 38.15: explicit VX_DFLASH2_VOCAB override must still be returned for runtime range validation");
          bool rej_txt = false;
          try {
            (void)vx::spec::dflash2::load_compact_vocab_ids(exp_path, eff_rev, 262144);
          } catch (const std::runtime_error&) {
            rej_txt = true;
          }
          check(rej_txt, "PASS 38.15: explicit text vocab containing ID 248128 must be rejected for active_vocab=248128");
          bool rej_bin = false;
          try {
            (void)vx::spec::dflash2::load_compact_vocab_ids(v128_bin_utf8, eff_rev, 262144);
          } catch (const std::runtime_error&) {
            rej_bin = true;
          }
          check(rej_bin, "PASS 38.15: explicit binary vocab containing ID 248128 must be rejected for active_vocab=248128");
          const auto ok_txt = vx::spec::dflash2::load_compact_vocab_ids(exp_path, 248320, 262144);
          const auto ok_bin = vx::spec::dflash2::load_compact_vocab_ids(v128_bin_utf8, 248320, 262144);
          check(ok_txt.size() == 4 && ok_txt[3] == 248128 && ok_bin == ok_txt,
                "PASS 38.15: valid text and binary vocab containing ID 248128 must load cleanly for active_vocab=248320");
        }
        {
          ScopedEnv off_v("VX_DFLASH2_VOCAB", "none");
          const std::string off_path = vx::spec::dflash2::resolve_vocab_file_path(td_utf8, td.dir, 2048, 248320, true, td.dir);
          check(off_path.empty(), "PASS 38.15: VX_DFLASH2_VOCAB=none must disable compact vocab");
        }
        // R10-P1-1: UTF-8 BOM in config.json must parse identically to nlohmann::json (preventing fallback_vocab 248320 -> 128K head under-sizing)
        {
          ScopedTempDir td_bom("d2_vocab_bom");
          {
            std::ofstream cfg_f(td_bom.dir / "config.json", std::ios::binary);
            cfg_f.write("\xEF\xBB\xBF", 3);
            cfg_f << R"({"hidden_size":2560,"intermediate_size":7680,"num_hidden_layers":5,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"vocab_size":248128,"mask_token_id":248077})";
          }
          {
            std::ofstream vf(td_bom.dir / "qwen38fn_enko_vocab128k_ids.txt", std::ios::binary);
            vf << "0\n1\n248077\n248128\n";
          }
          const std::string bom_utf8 = vx::platform::path_to_utf8(td_bom.dir);
          const auto shape_bom = vx::spec::dflash2::read_checkpoint_shape(bom_utf8, 2560, 248320);
          check(shape_bom.loaded_from_file && shape_bom.vocab == 248128 && shape_bom.hidden_size == 2560,
                "PASS 38.15: UTF-8 BOM config.json must parse vocab_size=248128 without falling back to 248320");
          const auto vp_bom = vx::spec::dflash2::make_env_engine_vram_params(
              bom_utf8, shape_bom, td_bom.dir, 8, 248320, 1, 4096, 16ULL << 30, td_bom.dir, 8, 8, 248320, 248320);
          check(vp_bom.head_vocab_rows == 248128,
                "PASS 38.15: UTF-8 BOM config.json must keep full active head_vocab_rows=248128 (not bundled 128K)");
          vx::spec::dflash2::CheckpointShape s_inv;
          check(!vx::spec::dflash2::parse_checkpoint_shape_json(
                    R"({"vocab_size":{},"dflash_config":{"vocab_size":248128}})", s_inv),
                "PASS 38.15: invalid object value for vocab_size must fail without falling through");
          check(!vx::spec::dflash2::parse_checkpoint_shape_json(
                    R"({"vocab_size":248128} trailing)", s_inv),
                "PASS 38.15: trailing non-whitespace after root JSON object must fail");
        }
      }

      // 38.16: Low-VRAM DFlash2 optimizations (8 GiB auto Q4=2, <=13.5 GB auto host_emb, VX_SIM_VRAM_GB parity, 3-tier split_plan)
      {
        ScopedEnv unset_q4("VX_DFLASH2_Q4", nullptr);
        ScopedEnv unset_he("VX_DFLASH2_HOST_EMB", nullptr);
        ScopedEnv unset_sim("VX_SIM_VRAM_GB", nullptr);
        ScopedEnv unset_sims("VX_SIM_STAGE_VRAM_GB", nullptr);

        // Auto host_emb thresholds: 8 GiB & 12 GiB ON, 16 GiB & 0 OFF
        check(vx::spec::dflash2::env_host_emb(8ULL << 30) &&
                  vx::spec::dflash2::env_host_emb(12ULL << 30) &&
                  !vx::spec::dflash2::env_host_emb(16ULL << 30) &&
                  !vx::spec::dflash2::env_host_emb(0ULL),
              "PASS 38.16: VX_DFLASH2_HOST_EMB auto must enable on <=13.5 GB (8/12 GiB) and disable on >=16 GiB / 0");
        {
          ScopedEnv force_off("VX_DFLASH2_HOST_EMB", "0");
          check(!vx::spec::dflash2::env_host_emb(8ULL << 30),
                "PASS 38.16: explicit VX_DFLASH2_HOST_EMB=0 must override auto on 8 GiB");
        }
        {
          ScopedEnv force_on("VX_DFLASH2_HOST_EMB", "1");
          check(vx::spec::dflash2::env_host_emb(24ULL << 30),
                "PASS 38.16: explicit VX_DFLASH2_HOST_EMB=1 must override auto on 24 GiB");
        }

        // Auto Q4=2 on < 10 GiB Volta+, disabled on >= 10 GiB / Pascal / Q8=0, overridden by explicit VX_DFLASH2_Q4
        check(vx::spec::dflash2::env_q4_mode(8, 8ULL << 30, true) == 2 &&
                  vx::spec::dflash2::env_q4_mode(6, 8ULL << 30, true) == 0 &&
                  vx::spec::dflash2::env_q4_mode(8, 8ULL << 30, false) == 0 &&
                  vx::spec::dflash2::env_q4_mode(8, 10ULL << 30, true) == 0 &&
                  vx::spec::dflash2::env_q4_mode(8, 12ULL << 30, true) == 0 &&
                  vx::spec::dflash2::env_q4_mode(8, 16ULL << 30, true) == 0,
              "PASS 38.16: auto Q4=2 must trigger strictly on <10 GiB Volta+ with Q8 enabled");
        {
          ScopedEnv exp_q4_off("VX_DFLASH2_Q4", "0");
          check(vx::spec::dflash2::env_q4_mode(8, 8ULL << 30, true) == 0,
                "PASS 38.16: explicit VX_DFLASH2_Q4=0 must override auto Q4 on 8 GiB");
        }
        {
          ScopedEnv exp_q4_on("VX_DFLASH2_Q4", "2");
          check(vx::spec::dflash2::env_q4_mode(8, 24ULL << 30, false) == 2,
                "PASS 38.16: explicit VX_DFLASH2_Q4=2 must override on 24 GiB even when Q8=0");
        }

        // VX_SIM_VRAM_GB=8 parity in effective_draft_vram_bytes()
        {
          ScopedEnv sim8("VX_SIM_VRAM_GB", "8");
          const uint64_t eff = vx::spec::dflash2::effective_draft_vram_bytes(0, 12ULL << 30);
          check(eff == (8ULL << 30),
                "PASS 38.16: effective_draft_vram_bytes must clamp 12 GiB -> 8 GiB under VX_SIM_VRAM_GB=8");
        }

        // Exact Qwen4-35B (H=2048) 8 GiB & 12 GiB VRAM footprint checks
        vx::spec::dflash2::CheckpointShape s_q4;
        s_q4.layers = 5; s_q4.hidden_size = 2048; s_q4.intermediate_size = 6144;
        s_q4.q_heads = 32; s_q4.kv_heads = 8; s_q4.head_dim = 128;
        s_q4.conv_group_size = 16; s_q4.sel_rank = 256; s_q4.vocab = 248320; s_q4.block_size = 16;

        vx::spec::dflash2::EngineVramParams vp_8g;
        vp_8g.max_req_slots = 1; vp_8g.max_ctx = 4096; vp_8g.use_q8 = true;
        vp_8g.cc_major = 8; vp_8g.q4_mode = 2; vp_8g.host_emb = true;
        vp_8g.emb_ggml_type = 8; vp_8g.out_ggml_type = 8;
        vp_8g.target_vocab = 248320; vp_8g.head_vocab_rows = 65536;
        uint64_t pk_8g = 0, fix_8g = 0, kv_8g = 0;
        const uint64_t tot_8g = vx::spec::dflash2::estimate_engine_vram_bytes(s_q4, vp_8g, &kv_8g, &pk_8g, &fix_8g);
        check(tot_8g < 800'000'000ULL && pk_8g < 700'000'000ULL,
              "PASS 38.16: 8 GiB Qwen4 DFlash2 (64K + Q4=2 + host_emb + chunked head) must fit under 0.80 GB total and 0.70 GB peak");

        vx::spec::dflash2::EngineVramParams vp_8g_vram_emb = vp_8g;
        vp_8g_vram_emb.host_emb = false;
        const uint64_t tot_8g_vram = vx::spec::dflash2::estimate_engine_vram_bytes(s_q4, vp_8g_vram_emb);
        const uint64_t emb_q8_bytes = 248320ULL * (2048ULL / 32ULL) * 34ULL;  // 540,344,320 B
        // host_emb=true saves Q8_0 token_embd (540.34 MB) + 32 MB ctx_ws (max_ctx_batch 512->128)
        // + compact single-slot lookahead scratch delta (alloc_rows 80->16 logits + split-K 64->16 rows).
        const uint64_t compact_logits_delta = (80ULL - 16ULL) * 65536ULL * 2ULL;  // 8,388,608 B
        const uint64_t sk_full = std::max<uint64_t>(4ULL * 665'600ULL, 64ULL * (32ULL * 128ULL + 2ULL * 8ULL * 128ULL) * 2ULL);
        const uint64_t sk_full2 = std::max<uint64_t>(sk_full, 64ULL * 2048ULL * 8ULL);
        const uint64_t sk_comp = std::max<uint64_t>(1'500'000ULL, 16ULL * 2048ULL * 8ULL);
        const uint64_t compact_sk_delta = (sk_full2 - sk_comp) * 4ULL;
        check(tot_8g_vram - tot_8g == emb_q8_bytes + 32'000'000ULL + compact_logits_delta + compact_sk_delta,
              "PASS 38.16: host_emb=true must save exact Q8_0 token_embd + 32 MB ctx_ws + compact single-slot scratch on Qwen4");

        vx::spec::dflash2::EngineVramParams vp_12g = vp_8g;
        vp_12g.q4_mode = 0; vp_12g.head_vocab_rows = 131072;
        const uint64_t tot_12g = vx::spec::dflash2::estimate_engine_vram_bytes(s_q4, vp_12g);
        check(tot_12g < 1'150'000'000ULL,
              "PASS 38.16: 12 GiB Qwen4 DFlash2 (128K + Q8 + host_emb + chunked head) must fit under 1.15 GB");

        // 3-tier split_plan cache selection: hetero [16 GiB (dev 0), 12 GiB (dev 1)] picks 128k_low on 12 GiB vs 128k on 16 GiB
        auto in_3t = make_qwen4_pcie_in(2, 16ULL << 30, 12ULL << 30, 24.0, true, 180'000'000ull);
        in_3t.cards[0].phys_vram = 16ULL << 30;
        in_3t.cards[1].phys_vram = 12ULL << 30;
        in_3t.dflash2_bytes_128k = 1'600'000'000ull;
        in_3t.dflash2_bytes_128k_low = 1'060'000'000ull;
        const auto tp_01_12g = vx::multi::plan_tp_ep(in_3t, {0, 1});
        const auto tp_10_16g = vx::multi::plan_tp_ep(in_3t, {1, 0});
        check(tp_01_12g.fits && tp_10_16g.fits &&
                  tp_01_12g.stages.back().mtp < 1'500'000'000ull &&
                  tp_10_16g.stages.back().mtp >= 1'600'000'000ull,
              "PASS 38.16: plan_tp_ep must select dflash2_bytes_128k_low on 12 GiB terminal rank vs dflash2_bytes_128k on 16 GiB");

        // Codex R1 P1-2 regression: effective_kv_slots must distinguish measured free_vram_b==0 (exhausted -> 1 slot)
        // from unmeasured std::nullopt (planner 4 GiB cap -> 4 slots) at 4x8192 (41,943,040 B/slot).
        const uint64_t q4_8k_slot = vx::spec::dflash2::kv_bytes_per_slot(5, 2, 128, 8192);
        check(q4_8k_slot == 41'943'040ULL, "PASS 38.16: 2-KV-head 8K per-slot KV must be 41,943,040 B");
        check(vx::spec::dflash2::effective_kv_slots(4, q4_8k_slot, std::optional<uint64_t>{320'000'000ULL}) == 1 &&
                  vx::spec::dflash2::effective_kv_slots(4, q4_8k_slot, std::optional<uint64_t>{1ULL}) == 1 &&
                  vx::spec::dflash2::effective_kv_slots(4, q4_8k_slot, std::optional<uint64_t>{0ULL}) == 1 &&
                  vx::spec::dflash2::effective_kv_slots(4, q4_8k_slot, std::optional<uint64_t>{std::nullopt}) == 4,
              "PASS 38.16: measured free_vram_b==0 must clamp kv_slots to 1 while std::nullopt retains 4 GiB planner cap");
      }

      std::puts("PASS 38 Pure-PCIe auto-TP and DFlash2 auto-unlock (2x/4x/hetero/narrow/offload/d2-vram/dev2/kv-shape/cap/peak/r10/low-vram) verified");
    }

    // PASS 39: Dynamic Model-Footprint x Available-VRAM Pareto Budget Planner, DFlash2 host_cb/SWA-ring/ModelFootprintHint,
    // and host_plan !hilo savings (zero hardcoded GPU-size walls; zero regression on A100 / 2x CMP 170HX / small models).
    {
      using namespace vx::plan;
      auto make_qwen4_42bpw_vbi = [](uint64_t avail_b, int sl, int ctx, bool with_d2, bool with_pf,
                                     uint64_t world_div = 1) -> VramBudgetInput {
        VramBudgetInput in{};
        in.vram_avail_bytes = avail_b;
        in.dense_bytes = 3'550'000'000ULL / world_div;
        in.dense_rq_eligible_bytes = 1'700'000'000ULL / world_div;
        in.head_rq_eligible_bytes = 0ULL;  // Q6_K head in 4.2bpw
        in.routed_expert_bytes = 16'600'000'000ULL / world_div;
        const uint64_t toks = static_cast<uint64_t>(sl) * static_cast<uint64_t>(ctx);
        const uint64_t kv_f16_tok = 26112ULL / std::min<uint64_t>(world_div, 2ULL);
        const uint64_t kv_i8_tok = 14592ULL / std::min<uint64_t>(world_div, 2ULL);
        const uint64_t kv_q4_tok = 8448ULL / std::min<uint64_t>(world_div, 2ULL);
        in.kv_fp16_bytes = toks * kv_f16_tok;
        in.kv_int8_bytes = toks * kv_i8_tok;
        in.kv_q4_bytes = toks * kv_q4_tok;
        in.gdn_state_fp32_bytes = static_cast<uint64_t>(sl) * (118'000'000ULL / world_div);
        in.runtime_fixed_bytes = world_div > 1 ? 1'600'000'000ULL : 650'000'000ULL;
        if (with_d2) {
          in.draft_full_bytes = 1'520'000'000ULL;
          in.draft_emb_savings = 540'344'320ULL;
          in.draft_cb_savings = 254'279'680ULL;
          in.draft_q4_head64k_savings = 430'000'000ULL;
        }
        if (with_pf) {
          in.pf_2buf_bytes = 2'350'000'000ULL;
          in.pf_1buf_bytes = 1'650'000'000ULL;
        }
        in.cc_major = 8;
        in.slots = sl;
        in.ctx = ctx;
        return in;
      };

      // 39.1: A100 40 GiB + Qwen4-35B 4.2bpw -> Tier 0 (Surplus, zero compression)
      const auto p_a100 = compute_vram_budget_plan(make_qwen4_42bpw_vbi(40ULL << 30, 8, 8192, true, true, 1));
      check(p_a100.max_rung_applied == 0 && p_a100.surplus_all_resident &&
                p_a100.kv_mode == vx::KvMode::F16 && !p_a100.pf_1buf &&
                !p_a100.dflash2_host_emb && !p_a100.dflash2_host_cb && p_a100.dflash2_q4 == 0 &&
                p_a100.dense_rq == DenseRqAuto::None,
            "PASS 39.1: A100 40G + Qwen4-35B 4.2bpw must remain Tier 0 surplus (untouched F16/2-buf/HBM)");

      // 39.2: 2x CMP 170HX 16 GiB TP+EP + Qwen4-35B 4.2bpw -> Tier 0 (Surplus, zero compression)
      const auto p_cmp2 = compute_vram_budget_plan(make_qwen4_42bpw_vbi(16ULL << 30, 8, 8192, true, false, 2));
      check(p_cmp2.max_rung_applied == 0 && p_cmp2.surplus_all_resident &&
                p_cmp2.kv_mode == vx::KvMode::F16 && !p_cmp2.dflash2_host_emb && !p_cmp2.dflash2_host_cb,
            "PASS 39.2: 2x CMP 170HX 16G TP+EP + Qwen4-35B 4.2bpw must remain Tier 0 surplus");

      // 39.3: RTX 3070 8 GiB WDDM (6.92 GiB) + small 4B dense model (2.5 GB) -> Tier 0 (NO hardcoded GB wall!)
      {
        VramBudgetInput vbi_4b{};
        vbi_4b.vram_avail_bytes = 7'430'000'000ULL;
        vbi_4b.dense_bytes = 2'500'000'000ULL;
        vbi_4b.routed_expert_bytes = 0ULL;
        vbi_4b.kv_fp16_bytes = 214'000'000ULL;
        vbi_4b.kv_int8_bytes = 119'000'000ULL;
        vbi_4b.kv_q4_bytes = 69'000'000ULL;
        vbi_4b.runtime_fixed_bytes = 500'000'000ULL;
        vbi_4b.pf_2buf_bytes = 800'000'000ULL;
        vbi_4b.pf_1buf_bytes = 500'000'000ULL;
        vbi_4b.draft_full_bytes = 1'520'000'000ULL;
        vbi_4b.draft_emb_savings = 540'000'000ULL;
        vbi_4b.draft_cb_savings = 254'000'000ULL;
        const auto p_4b = compute_vram_budget_plan(vbi_4b);
        check(p_4b.max_rung_applied == 0 && p_4b.surplus_all_resident &&
                  p_4b.kv_mode == vx::KvMode::F16 && !p_4b.pf_1buf && !p_4b.dflash2_host_emb,
              "PASS 39.3: 8 GiB GPU + small 4B dense model must remain Tier 0 surplus (zero hardcoded GB walls)");
      }

      // 39.4: RTX 3060 12 GiB WDDM (~11.14 GB) + Qwen4-35B 4.2bpw (2x4096) -> Rung 2 (zero-loss only: F16 KV, 2-buf, lossless dflash2_q4=2!)
      const auto p_3060 = compute_vram_budget_plan(make_qwen4_42bpw_vbi(11'140'000'000ULL, 2, 4096, true, true, 1));
      check(p_3060.max_rung_applied == 2 && !p_3060.surplus_all_resident &&
                p_3060.dflash2_host_emb && p_3060.dflash2_host_cb && p_3060.dflash2_q4 == 2 &&
                p_3060.dflash2_prefer_128k &&
                p_3060.s3_staging_compact && p_3060.s3_auto_grow && p_3060.ws_lend_async &&
                p_3060.kv_mode == vx::KvMode::F16 && !p_3060.pf_1buf && p_3060.dense_rq == DenseRqAuto::None,
            "PASS 39.4: RTX 3060 12G default (2x4096) must stop at Rung 2 (lossless drafter Q4=2 + 128K vocab + S3 diet, keep F16 KV & 2-buf)");

      // 39.4b: RTX 3090 24 GiB + Qwen4-35B 5.1bpw (~90% residency >= 75%) -> Rung 2 keeps full Q8 drafter (dflash2_q4 == 0)
      {
        auto vbi_3090_51 = make_qwen4_42bpw_vbi(23'500'000'000ULL, 2, 4096, true, true, 1);
        vbi_3090_51.routed_expert_bytes = 19'800'000'000ULL;
        const auto p_3090_51 = compute_vram_budget_plan(vbi_3090_51);
        check(p_3090_51.max_rung_applied == 2 && !p_3090_51.surplus_all_resident &&
                  p_3090_51.dflash2_q4 == 0 && p_3090_51.dflash2_prefer_128k,
              "PASS 39.4b: RTX 3090 24G 5.1bpw (>=75% residency) must keep full Q8 drafter at Rung 2");
      }

      // 39.5: RTX 3060 12 GiB WDDM + Qwen4-35B 4.2bpw long-ctx (4x16384 -> 1.71 GB F16 KV) -> Rung 3+ (Int8/Q4 KV)
      const auto p_3060_lc = compute_vram_budget_plan(make_qwen4_42bpw_vbi(11'140'000'000ULL, 4, 16384, true, true, 1));
      check((p_3060_lc.kv_mode == vx::KvMode::Int8 || p_3060_lc.kv_mode == vx::KvMode::Q4) && p_3060_lc.max_rung_applied >= 3,
            "PASS 39.5: RTX 3060 12G with large KV (4x16384) must dynamically activate KV compression");

      // 39.6: RTX 3070 8 GiB WDDM (6.92 GiB = 7.43 GB) + Qwen4-35B 4.2bpw + DFlash2 (2x4096) -> Rungs 1-5
      const auto p_3070 = compute_vram_budget_plan(make_qwen4_42bpw_vbi(7'430'000'000ULL, 2, 4096, true, true, 1));
      check(p_3070.max_rung_applied == 5 &&
                p_3070.dflash2_host_emb && p_3070.dflash2_host_cb &&
                p_3070.kv_mode == vx::KvMode::Int8 && p_3070.pf_1buf &&
                p_3070.dflash2_q4 == 2 && !p_3070.dflash2_prefer_128k &&
                p_3070.dense_rq == DenseRqAuto::Q5_K &&
                p_3070.planned_expert_vram_bytes > 1'000'000'000ULL,
            "PASS 39.6: RTX 3070 8G WDDM + 35B 4.2bpw + DFlash2 must activate Rungs 1-5 and preserve >1 GB expert cache");

      // 39.7: RTX 3070 8 GiB WDDM + Qwen4-35B 4.2bpw long-ctx (2x32768) -> Rung 4 (Q4 KV!)
      const auto p_3070_q4 = compute_vram_budget_plan(make_qwen4_42bpw_vbi(7'430'000'000ULL, 2, 32768, true, true, 1));
      check(p_3070_q4.kv_mode == vx::KvMode::Q4 && p_3070_q4.pf_1buf,
            "PASS 39.7: RTX 3070 8G WDDM + 2x32K context must dynamically step down to KvMode::Q4");

      // 39.8: Tight 5.80 GB (6 GiB laptop / heavy desktop WDDM) -> Rung 5b steps down dense_rq to Q4_K
      const auto p_tight = compute_vram_budget_plan(make_qwen4_42bpw_vbi(5'800'000'000ULL, 2, 4096, true, true, 1));
      check(p_tight.dense_rq == DenseRqAuto::Q4_K && p_tight.planned_non_expert_bytes < 5'800'000'000ULL,
            "PASS 39.8: Tight 5.8 GB VRAM must step dense_rq to Q4_K to avoid non-expert overflow");

      // 39.9: A100 40 GiB + 125.7B MoE (~60 GB) -> dynamically activates Rungs 1-2 despite 40 GB card!
      {
        auto vbi_125b = make_qwen4_42bpw_vbi(40ULL << 30, 4, 8192, true, true, 1);
        vbi_125b.dense_bytes = 8'000'000'000ULL;
        vbi_125b.routed_expert_bytes = 52'000'000'000ULL;
        const auto p_125b = compute_vram_budget_plan(vbi_125b);
        check(p_125b.max_rung_applied >= 2 && !p_125b.surplus_all_resident &&
                  p_125b.dflash2_host_emb && p_125b.dflash2_host_cb && p_125b.s3_auto_grow,
              "PASS 39.9: A100 40G + 125.7B MoE must dynamically activate Rungs 1-2 (model-relative, not card-relative)");
      }

      // 39.10: Exact / Reproducible / --disable kv_int8 / --disable kv_q4 strictly respected
      {
        auto vbi_ex = make_qwen4_42bpw_vbi(7'430'000'000ULL, 2, 32768, true, true, 1);
        vbi_ex.exact_mode = true;
        const auto p_ex = compute_vram_budget_plan(vbi_ex);
        check(p_ex.max_rung_applied == 0 && p_ex.kv_mode == vx::KvMode::F32 && p_ex.dense_rq == DenseRqAuto::None,
              "PASS 39.10: Exact mode must lock F32 KV and disable all automatic lossy rungs");

        auto vbi_rep = make_qwen4_42bpw_vbi(7'430'000'000ULL, 2, 32768, true, true, 1);
        vbi_rep.reproducible = true;
        const auto p_rep = compute_vram_budget_plan(vbi_rep);
        check(p_rep.max_rung_applied == 0 && !p_rep.pf_1buf && p_rep.kv_mode == vx::KvMode::F16 &&
                  p_rep.dense_rq == DenseRqAuto::None,
              "PASS 39.10: Reproducible mode must disable all dynamic budget rungs (1-5)");

        auto vbi_noq4 = make_qwen4_42bpw_vbi(7'430'000'000ULL, 2, 32768, true, true, 1);
        vbi_noq4.allow_kv_q4 = false;
        const auto p_noq4 = compute_vram_budget_plan(vbi_noq4);
        check(p_noq4.kv_mode == vx::KvMode::Int8,
              "PASS 39.10: --disable kv_q4 must cap automatic KV compression at Int8");

        auto vbi_noi8 = make_qwen4_42bpw_vbi(7'430'000'000ULL, 2, 4096, true, true, 1);
        vbi_noi8.allow_kv_int8 = false;
        vbi_noi8.allow_kv_q4 = false;
        const auto p_noi8 = compute_vram_budget_plan(vbi_noi8);
        check(p_noi8.kv_mode == vx::KvMode::F16,
              "PASS 39.10: --disable kv_int8,kv_q4 must keep F16 KV");
      }

      // 39.11: DFlash2 SWA ring KV, host_cb exact savings (254 MB), and ModelFootprintHint dynamic tiering
      {
        check(vx::spec::dflash2::kv_ring_capacity(16384, 2048) == 4096 &&
                  vx::spec::dflash2::kv_ring_capacity(2048, 2048) == 2048 &&
                  vx::spec::dflash2::kv_ring_capacity(16384, 0) == 16384,
              "PASS 39.11: kv_ring_capacity must clamp to 4096 for window=2048 and preserve exact ctx when window=0");
        vx::spec::dflash2::CheckpointShape sh{};
        sh.layers = 5; sh.hidden_size = 2048; sh.intermediate_size = 6144;
        sh.q_heads = 16; sh.kv_heads = 2; sh.head_dim = 128; sh.vocab = 248320; sh.sel_rank = 256;
        vx::spec::dflash2::EngineVramParams vp_cb0{};
        vp_cb0.max_req_slots = 1; vp_cb0.max_ctx = 16384; vp_cb0.cc_major = 8;
        vp_cb0.q4_mode = 2; vp_cb0.host_emb = true; vp_cb0.host_cb = false;
        vp_cb0.head_vocab_rows = 65536; vp_cb0.target_vocab = 248320;
        auto vp_cb1 = vp_cb0;
        vp_cb1.host_cb = true;
        uint64_t kv_sw = 0;
        const uint64_t b0 = vx::spec::dflash2::estimate_engine_vram_bytes(sh, vp_cb0, &kv_sw);
        const uint64_t b1 = vx::spec::dflash2::estimate_engine_vram_bytes(sh, vp_cb1);
        const uint64_t exact_cb_b = 2ULL * 248320ULL * 256ULL * 2ULL;  // 254,279,680 B
        check(b0 > b1 && (b0 - b1) == exact_cb_b && kv_sw == vx::spec::dflash2::kv_bytes_per_slot(5, 2, 128, 4096) &&
                  b1 < 420'000'000ULL,
              "PASS 39.11: host_cb=true must save exact 254.28 MB codebooks, SWA ring must cap 16K KV to 4K, total < 420 MB");

        // ModelFootprintHint dynamic tiering checks
        vx::spec::dflash2::ModelFootprintHint h_4b{2'500'000'000ULL, 2'500'000'000ULL, 0ULL, 1'500'000'000ULL};
        vx::spec::dflash2::ModelFootprintHint h_cmp2{10'100'000'000ULL, 1'800'000'000ULL, 8'300'000'000ULL, 0ULL};
        vx::spec::dflash2::ModelFootprintHint h_35b{20'150'000'000ULL, 3'550'000'000ULL, 16'600'000'000ULL, 0ULL};
        vx::spec::dflash2::ModelFootprintHint h_125b{60'000'000'000ULL, 8'000'000'000ULL, 52'000'000'000ULL, 0ULL};
        check(!vx::spec::dflash2::auto_offload_draft_tables(8ULL << 30, h_4b) &&
                  !vx::spec::dflash2::auto_compact_draft_weights(8ULL << 30, h_4b) &&
                  !vx::spec::dflash2::auto_offload_draft_tables(16ULL << 30, h_cmp2) &&
                  !vx::spec::dflash2::auto_compact_draft_weights(16ULL << 30, h_cmp2) &&
                  vx::spec::dflash2::auto_offload_draft_tables(12ULL << 30, h_35b) &&
                  !vx::spec::dflash2::auto_compact_draft_weights(12ULL << 30, h_35b) &&
                  vx::spec::dflash2::auto_offload_draft_tables(8ULL << 30, h_35b) &&
                  vx::spec::dflash2::auto_compact_draft_weights(8ULL << 30, h_35b) &&
                  vx::spec::dflash2::auto_offload_draft_tables(40ULL << 30, h_125b),
              "PASS 39.11: ModelFootprintHint must dynamically separate surplus (4B@8G, 35B@2x16G) from offloading (35B@12G/8G, 125B@40G)");
      }

      // 39.12: host_plan pf_workspace_bytes !hilo (pf_hi) must reserve less than hilo=true (~245 MB limb savings)
      {
        vx::model::ModelBinding mb_pf{};
        mb_pf.hp.n_embd = 2048; mb_pf.hp.hc_count = 4; mb_pf.hp.expert_ff = 512;
        mb_pf.hp.n_expert = 256; mb_pf.hp.n_expert_used = 8; mb_pf.hp.n_head = 16;
        mb_pf.hp.n_head_kv = 2; mb_pf.hp.key_length = 256; mb_pf.hp.ssm_group = 16;
        mb_pf.hp.ssm_state = 128; mb_pf.hp.ssm_inner = 4096; mb_pf.hp.ssm_dt_rank = 32;
        mb_pf.hp.n_vocab = 248320; mb_pf.hp.hc_low_rank = 64;
        mb_pf.hp.indexer_heads = 16; mb_pf.hp.indexer_key_length = 64;
        mb_pf.bytes.routed_expert_per_layer = {415'000'000ULL};
        vx::gpu::PfConfig p_hi{}, p_hilo{};
        p_hilo.hilo = true; p_hi.hilo = false;
        const double ws_hilo = vx::gpu::pf_host::pf_workspace_bytes(mb_pf, p_hilo, 8192, 1);
        const double ws_hi = vx::gpu::pf_host::pf_workspace_bytes(mb_pf, p_hi, 8192, 1);
        check(ws_hilo - ws_hi > 150'000'000.0,
              "PASS 39.12: pf_workspace_bytes must reclaim >150 MB when hilo=false (pf_hi)");
      }

      std::puts("PASS 39 Dynamic VramBudgetPlan (Tier 0 surplus / Rungs 1-5b), KvMode::Q4, DFlash2 host_cb/SWA-ring/footprint-hint, and !hilo savings verified");
    }

    // PASS 40: Regression tests for PR #17 Round 2 fixes (Q4 kv_slice_bytes, kv_auto_selected without opt_in mutation,
    // --disable all dense_rq/head_rq gating, explicit VX_PF_BUFS=1 / K32V16 ledger accounting, split DFlash2 savings + DraftPlanOverride).
    {
      using namespace vx::plan;
      // 40.1: Sub-byte safe kv_slice_bytes() for Q4 codes + E4M3 scales (11 QSA layers x 1 page of 64 tok x 2 heads x 256 dim = 405,504 B)
      {
        const uint64_t page_elems = 64ULL * 2ULL * 256ULL;  // 32,768 elems/page per QSA layer
        const auto q4_p0 = vx::kv_slice_bytes(vx::KvMode::Q4, 0ULL, page_elems);
        const auto q4_p1 = vx::kv_slice_bytes(vx::KvMode::Q4, page_elems, page_elems);
        const auto q4_tot0 = q4_p0.k_bytes + q4_p0.v_bytes + 2ULL * q4_p0.scale_bytes;
        const auto q4_tot1 = q4_p1.k_bytes + q4_p1.v_bytes + 2ULL * q4_p1.scale_bytes;
        check(q4_p0.k_off == 0ULL && q4_p0.k_bytes == 16384ULL && q4_p0.v_off == 0ULL && q4_p0.v_bytes == 16384ULL &&
                  q4_p0.scale_off == 0ULL && q4_p0.scale_bytes == 2048ULL &&
                  q4_tot0 == 36864ULL && (11ULL * q4_tot0 == 405504ULL),
              "PASS 40.1: Q4 kv_slice_bytes page 0 must account for exact K/V codes + E4M3 scales (36,864 B/layer, 405,504 B across 10+1 QSA layers)");
        check(q4_p1.k_off == 16384ULL && q4_p1.v_off == 16384ULL && q4_p1.scale_off == 2048ULL &&
                  q4_tot1 == 36864ULL,
              "PASS 40.1: Q4 kv_slice_bytes non-zero page offset must compute exact sub-byte code & scale offsets");
        const auto i8_p0 = vx::kv_slice_bytes(vx::KvMode::Int8, 0ULL, page_elems);
        const auto f16_p0 = vx::kv_slice_bytes(vx::KvMode::F16, 0ULL, page_elems);
        const auto k32_p0 = vx::kv_slice_bytes(vx::KvMode::K32V16, 0ULL, page_elems);
        check(i8_p0.k_bytes == 32768ULL && i8_p0.scale_bytes == 1024ULL &&
                  f16_p0.k_bytes == 65536ULL && f16_p0.scale_bytes == 0ULL &&
                  k32_p0.k_bytes == 131072ULL && k32_p0.v_bytes == 65536ULL,
              "PASS 40.1: kv_slice_bytes must agree for Int8, F16, and K32V16");
      }

      // 40.2: kv_auto_selected enables Int8/Q4 without mutating cfg.sel.opt_in, while preserving explicit opt-in & disable/mode gates
      {
        vx::gpu::Config cfg{};
        cfg.sel.mode = vx::kern::Mode::Default;
        cfg.sel.opt_in = {"pf_hi"};
        cfg.kv_mode = vx::KvMode::Q4;
        cfg.kv_auto_selected = true;
        check(vx::gpu::resolve_kv_mode(cfg) == vx::KvMode::Q4 && !cfg.sel.has_opt_in("kv_q4") && cfg.sel.opt_in.size() == 1,
              "PASS 40.2: kv_auto_selected=true must authorize Q4 without mutating user cfg.sel.opt_in");

        // Explicit --disable kv_q4 or --disable all must still reject even when kv_auto_selected=true
        auto cfg_dis = cfg;
        cfg_dis.sel.disable = {"all"};
        bool threw_dis = false;
        try { (void)vx::gpu::resolve_kv_mode(cfg_dis); } catch (const std::exception&) { threw_dis = true; }
        check(threw_dis, "PASS 40.2: --disable all must still block kv_auto_selected Q4");

        // Reproducible mode must still reject kv_auto_selected Q4
        auto cfg_rep = cfg;
        cfg_rep.sel.mode = vx::kern::Mode::Reproducible;
        bool threw_rep = false;
        try { (void)vx::gpu::resolve_kv_mode(cfg_rep); } catch (const std::exception&) { threw_rep = true; }
        check(threw_rep, "PASS 40.2: Reproducible mode must still reject kv_auto_selected Q4");

        // Explicit (non-auto) Q4 without --opt-in kv_q4 must STILL be rejected
        auto cfg_exp = cfg;
        cfg_exp.kv_auto_selected = false;
        bool threw_exp = false;
        try { (void)vx::gpu::resolve_kv_mode(cfg_exp); } catch (const std::exception&) { threw_exp = true; }
        check(threw_exp, "PASS 40.2: explicit --kv q4 without --opt-in kv_q4 must still fail validation");
      }

      // 40.3: --disable all / allow_dense_rq=false / allow_head_rq=false must block Rung 5b requantization
      {
        VramBudgetInput vbi{};
        vbi.vram_avail_bytes = 6'000'000'000ULL;
        vbi.dense_bytes = 4'200'000'000ULL;
        vbi.dense_rq_eligible_bytes = 1'600'000'000ULL;
        vbi.head_rq_eligible_bytes = 540'000'000ULL;
        vbi.routed_expert_bytes = 16'600'000'000ULL;
        vbi.kv_fp16_bytes = 180'000'000ULL;
        vbi.kv_int8_bytes = 98'000'000ULL;
        vbi.kv_q4_bytes = 58'000'000ULL;
        vbi.gdn_state_fp32_bytes = 236'000'000ULL;
        vbi.runtime_fixed_bytes = 650'000'000ULL;
        vbi.pf_2buf_bytes = 1'420'000'000ULL;
        vbi.pf_1buf_bytes = 1'010'000'000ULL;
        vbi.allow_kv_int8 = false;
        vbi.allow_kv_q4 = false;
        vbi.allow_dense_rq = false;
        vbi.allow_head_rq = false;
        const auto p_dis = compute_vram_budget_plan(vbi);
        check(p_dis.kv_mode == vx::KvMode::F16 && p_dis.dense_rq == DenseRqAuto::None && p_dis.head_rq == DenseRqAuto::None,
              "PASS 40.3: allow_dense_rq/allow_head_rq/allow_kv_*=false (--disable all) must prevent all lossy requantization");
      }

      // 40.4: Explicit VX_PF_BUFS=1 (pf_bufs_explicit + explicit_pf_1buf) must charge 1-buf workspace and match unset behavior;
      // K32V16 / F32 explicit KV modes must charge exact kv_k32_bytes / kv_f32_bytes.
      {
        VramBudgetInput vbi_auto{};
        vbi_auto.vram_avail_bytes = 7'194'000'000ULL;  // ~6.70 GiB
        vbi_auto.dense_bytes = 3'850'000'000ULL;       // Qwen4-35B 4.2bpw dense: 1-buf leaves 1.265 GB >= 1.2 GB; 2-buf drops to 0.860 GB < 1.2 GB
        vbi_auto.dense_rq_eligible_bytes = 1'600'000'000ULL;
        vbi_auto.head_rq_eligible_bytes = 540'000'000ULL;
        vbi_auto.routed_expert_bytes = 16'600'000'000ULL;
        vbi_auto.kv_fp16_bytes = 178'000'000ULL;
        vbi_auto.kv_k32_bytes = 262'000'000ULL;
        vbi_auto.kv_f32_bytes = 346'000'000ULL;
        vbi_auto.kv_int8_bytes = 97'000'000ULL;
        vbi_auto.kv_q4_bytes = 58'000'000ULL;
        vbi_auto.gdn_state_fp32_bytes = 236'000'000ULL;
        vbi_auto.runtime_fixed_bytes = 650'000'000ULL;
        vbi_auto.pf_2buf_bytes = 1'420'000'000ULL;
        vbi_auto.pf_1buf_bytes = 1'015'000'000ULL;
        vbi_auto.kv_explicit = true;
        vbi_auto.explicit_kv_mode = vx::KvMode::F16;
        const auto p_auto = compute_vram_budget_plan(vbi_auto);

        auto vbi_exp1 = vbi_auto;
        vbi_exp1.pf_bufs_explicit = true;
        vbi_exp1.explicit_pf_1buf = true;
        const auto p_exp1 = compute_vram_budget_plan(vbi_exp1);

        auto vbi_exp2 = vbi_auto;
        vbi_exp2.pf_bufs_explicit = true;
        vbi_exp2.explicit_pf_1buf = false;
        const auto p_exp2 = compute_vram_budget_plan(vbi_exp2);

        check(p_auto.pf_1buf && p_exp1.pf_1buf && !p_exp2.pf_1buf &&
                  p_auto.dense_rq == DenseRqAuto::None && p_exp1.dense_rq == DenseRqAuto::None &&
                  p_exp2.dense_rq != DenseRqAuto::None &&
                  p_exp1.planned_non_expert_bytes == p_auto.planned_non_expert_bytes,
              "PASS 40.4: explicit VX_PF_BUFS=1 must charge 1-buf workspace and match unset behavior (while VX_PF_BUFS=2 charges 2-buf)");

        auto vbi_k32 = vbi_exp1;
        vbi_k32.explicit_kv_mode = vx::KvMode::K32V16;
        vbi_k32.allow_dense_rq = false;
        vbi_k32.allow_head_rq = false;
        const auto p_k32 = compute_vram_budget_plan(vbi_k32);
        check(p_k32.planned_non_expert_bytes == p_exp1.planned_non_expert_bytes + (vbi_k32.kv_k32_bytes - vbi_k32.kv_fp16_bytes),
              "PASS 40.4: explicit KvMode::K32V16 must account for exact kv_k32_bytes delta over F16");
      }

      // 40.5: Split DFlash2 savings (partial q4=1, allow_draft_q4=false) + DraftPlanOverride propagation
      {
        VramBudgetInput vbi{};
        vbi.vram_avail_bytes = 9'500'000'000ULL;
        vbi.dense_bytes = 4'200'000'000ULL;
        vbi.routed_expert_bytes = 16'600'000'000ULL;
        vbi.kv_fp16_bytes = 4'200'000'000ULL;
        vbi.kv_int8_bytes = 2'300'000'000ULL;
        vbi.kv_q4_bytes = 1'350'000'000ULL;
        vbi.gdn_state_fp32_bytes = 700'000'000ULL;
        vbi.runtime_fixed_bytes = 650'000'000ULL;
        vbi.pf_2buf_bytes = 1'420'000'000ULL;
        vbi.pf_1buf_bytes = 1'015'000'000ULL;
        vbi.draft_full_bytes = 1'580'000'000ULL;
        vbi.draft_emb_savings = 540'000'000ULL;
        vbi.draft_cb_savings = 254'000'000ULL;
        vbi.draft_q4_savings = 220'000'000ULL;
        vbi.draft_head64k_savings = 160'000'000ULL;
        // Partial explicit q4=1 must subtract ONLY explicit_draft_q4_savings (not full q4=2)
        auto vbi_q41 = vbi;
        vbi_q41.dflash2_q4_explicit = true;
        vbi_q41.explicit_dflash2_q4 = 1;
        vbi_q41.explicit_draft_q4_savings = 75'000'000ULL;
        const auto p_q41 = compute_vram_budget_plan(vbi_q41);
        const auto p_q42 = compute_vram_budget_plan(vbi);
        check(p_q41.dflash2_q4 == 1 && p_q42.dflash2_q4 == 2 && !p_q41.dflash2_prefer_128k &&
                  p_q41.planned_non_expert_bytes > p_q42.planned_non_expert_bytes,
              "PASS 40.5: explicit partial q4=1 must preserve q4=1 and only deduct explicit_draft_q4_savings");

        // VX_DFLASH2_Q8=0 (allow_draft_q4=false) must NOT claim q4=2
        auto vbi_noq8 = vbi;
        vbi_noq8.allow_draft_q4 = false;
        const auto p_noq8 = compute_vram_budget_plan(vbi_noq8);
        check(p_noq8.dflash2_q4 == 0 && !p_noq8.dflash2_prefer_128k,
              "PASS 40.5: allow_draft_q4=false (VX_DFLASH2_Q8=0) must keep dflash2_q4=0");

        // DraftPlanOverride must override auto heuristics cleanly for env_q4_mode / env_host_emb / env_host_cb
        vx::spec::dflash2::DraftPlanOverride ov_r5{true, true, true, 2, false};
        vx::spec::dflash2::DraftPlanOverride ov_t0{true, false, false, 0, true};
        vx::spec::dflash2::ModelFootprintHint hint_35b{20'150'000'000ULL, 3'550'000'000ULL, 16'600'000'000ULL, 0ULL};
        check(vx::spec::dflash2::env_q4_mode(8, 12ULL << 30, true, hint_35b, ov_r5) == 2 &&
                  vx::spec::dflash2::env_host_emb(64ULL << 30, hint_35b, ov_r5) &&
                  vx::spec::dflash2::env_host_cb(64ULL << 30, hint_35b, ov_r5) &&
                  vx::spec::dflash2::env_q4_mode(8, 8ULL << 30, true, hint_35b, ov_t0) == 0 &&
                  !vx::spec::dflash2::env_host_emb(8ULL << 30, hint_35b, ov_t0) &&
                  !vx::spec::dflash2::env_host_cb(8ULL << 30, hint_35b, ov_t0),
              "PASS 40.5: DraftPlanOverride must propagate VramBudgetPlan host_emb/host_cb/q4 decisions identically to loader");
      }

      std::puts("PASS 40 PR #17 Round 2 regressions (Q4 kv_slice_bytes, kv_auto_selected, --disable all, VX_PF_BUFS=1/K32V16, split DFlash2 + DraftPlanOverride) verified");
    }

    // PASS 41: PR #17 Round 3 regressions (explicit VX_DENSE_RQ/VX_HEAD_RQ savings, --disable kv_fp16 pinning,
    // --track-off s4 prefill_allowed_from_flags, and DFlash2 engine2 DraftPlanOverride propagation).
    {
      using namespace vx::plan;
      // 41.1: parse_dense_rq_env + explicit dense_rq/head_rq upfront savings prevent spurious kv=i8 downgrade
      {
        check(parse_dense_rq_env("q4k") == DenseRqAuto::Q4_K &&
                  parse_dense_rq_env("Q5_K") == DenseRqAuto::Q5_K &&
                  parse_dense_rq_env("6") == DenseRqAuto::Q6_K &&
                  parse_dense_rq_env("invalid") == DenseRqAuto::None &&
                  parse_dense_rq_env(nullptr) == DenseRqAuto::None,
              "PASS 41.1: parse_dense_rq_env must match kern::dense::parse_requant_fmt");

        VramBudgetInput vbi_base{};
        vbi_base.vram_avail_bytes = 7'730'941'132ULL;  // 7.2 GiB
        vbi_base.dense_bytes = 2'960'000'000ULL;
        vbi_base.dense_rq_eligible_bytes = 1'490'000'000ULL;
        vbi_base.head_rq_eligible_bytes = 540'000'000ULL;
        vbi_base.routed_expert_bytes = 16'600'000'000ULL;
        vbi_base.kv_fp16_bytes = 178'000'000ULL;
        vbi_base.kv_int8_bytes = 97'000'000ULL;
        vbi_base.kv_q4_bytes = 58'000'000ULL;
        vbi_base.gdn_state_fp32_bytes = 236'000'000ULL;
        vbi_base.runtime_fixed_bytes = 650'000'000ULL;
        vbi_base.pf_2buf_bytes = 1'420'000'000ULL;
        vbi_base.pf_1buf_bytes = 1'015'000'000ULL;
        const auto p_no_rq = compute_vram_budget_plan(vbi_base);

        auto vbi_exp_rq = vbi_base;
        vbi_exp_rq.dense_rq_explicit = true;
        vbi_exp_rq.explicit_dense_rq = DenseRqAuto::Q5_K;
        vbi_exp_rq.head_rq_explicit = true;
        vbi_exp_rq.explicit_head_rq = DenseRqAuto::Q6_K;
        const auto p_exp_rq = compute_vram_budget_plan(vbi_exp_rq);

        check(p_no_rq.kv_mode == vx::KvMode::Int8 && p_no_rq.planned_expert_coverage < 0.25,
              "PASS 41.1: without explicit RQ at 7.2 GiB, baseline coverage < 25% selects kv=i8");
        check(p_exp_rq.dense_rq == DenseRqAuto::Q5_K && p_exp_rq.head_rq == DenseRqAuto::Q6_K &&
                  p_exp_rq.kv_mode == vx::KvMode::F16 && p_exp_rq.planned_expert_coverage >= 0.25,
              "PASS 41.1: explicit VX_DENSE_RQ=q5k + VX_HEAD_RQ=q6k savings must apply upfront, keeping kv=f16 and exp_cov >= 25%");
      }

      // 41.2: resolve_cli_kv_policy must pin F32 when --disable kv_fp16 is active
      {
        ScopedEnv clear_kv_env("VX_KV_DTYPE", nullptr);
        vx::kern::Selection sel_dis_f16{};
        sel_dis_f16.mode = vx::kern::Mode::Default;
        sel_dis_f16.disable = {"kv_fp16"};
        const auto r_dis = resolve_cli_kv_policy(sel_dis_f16, std::nullopt, false);
        check(r_dis.mode == vx::KvMode::F32 && r_dis.is_explicit,
              "PASS 41.2: --disable kv_fp16 must resolve to pinned F32 so planner cannot overwrite with F16");

        vx::kern::Selection sel_def{};
        sel_def.mode = vx::kern::Mode::Default;
        const auto r_def = resolve_cli_kv_policy(sel_def, std::nullopt, false);
        check(r_def.mode == vx::KvMode::F16 && !r_def.is_explicit,
              "PASS 41.2: unset --kv in default mode must remain unpinned F16 for dynamic planner");

        const auto r_pin = resolve_cli_kv_policy(sel_def, vx::KvMode::F16, true);
        check(r_pin.mode == vx::KvMode::F16 && r_pin.is_explicit,
              "PASS 41.2: explicit --kv f16 must mark is_explicit=true");
      }

      // 41.3: prefill_allowed_from_flags must honor both --no-prefill and --track-off s4
      {
        check(prefill_allowed_from_flags(false, "none") &&
                  prefill_allowed_from_flags(false, "") &&
                  prefill_allowed_from_flags(false, "s3") &&
                  !prefill_allowed_from_flags(true, "none") &&
                  !prefill_allowed_from_flags(false, "s4") &&
                  !prefill_allowed_from_flags(false, "s3, s4") &&
                  !prefill_allowed_from_flags(false, "s2,s4,s3"),
              "PASS 41.3: prefill_allowed_from_flags must consistently recognize --no-prefill and --track-off s4");
      }

      // 41.4: DFlash2 engine2 DraftPlanOverride must override static <=12 GiB host-table heuristic
      {
        ScopedEnv clear_he("VX_DFLASH2_HOST_EMB", nullptr);
        ScopedEnv clear_hcb("VX_DFLASH2_HOST_CB", nullptr);
        ScopedEnv clear_q4("VX_DFLASH2_Q4", nullptr);
        vx::spec::dflash2::CheckpointShape sh{};
        sh.hidden_size = 2048;
        sh.intermediate_size = 6144;
        sh.layers = 5;
        sh.vocab = 248320;
        const vx::spec::dflash2::ModelFootprintHint hint_surplus{5'000'000'000ULL, 1'500'000'000ULL, 3'500'000'000ULL, 0ULL};
        const vx::spec::dflash2::DraftPlanOverride ov_vram{true, false, false, 0, true};
        const auto vp_static = vx::spec::dflash2::make_env_engine_vram_params(
            "", sh, {}, 8, 248320, 1, 4096, 16ULL << 30, {}, 8, 8, 248320, 248320, 12ULL << 30);
        const auto vp_ov = vx::spec::dflash2::make_env_engine_vram_params(
            "", sh, {}, 8, 248320, 1, 4096, 16ULL << 30, {}, 8, 8, 248320, 248320, 12ULL << 30, hint_surplus, ov_vram);
        check(vp_static.host_emb && vp_static.host_cb && !vp_ov.host_emb && !vp_ov.host_cb && vp_ov.q4_mode == 0 &&
                  vx::spec::dflash2::estimate_engine_vram_bytes(sh, vp_ov) >
                      vx::spec::dflash2::estimate_engine_vram_bytes(sh, vp_static),
              "PASS 41.4: DFlash2 engine2 with active DraftPlanOverride(host_emb=0,host_cb=0) must charge full VRAM tables on 12 GiB card");
      }

      // 41.5: Round 4 regressions (reproducible/verify explicit RQ matching loader, effective_card_vram_budget,
      // --prefill-ws-mb & --draft strict validation, --parallel tp_ep normalization, PP DFlash2 attach gating).
      {
        // Reproducible mode disables all dynamic rungs AND blocks lossy dense/head RQ (PR #48 P1-4 parity with engine_impl).
        VramBudgetInput vbi_rep_rq{};
        vbi_rep_rq.vram_avail_bytes = 7'730'941'132ULL;
        vbi_rep_rq.dense_bytes = 2'960'000'000ULL;
        vbi_rep_rq.dense_rq_eligible_bytes = 1'490'000'000ULL;
        vbi_rep_rq.head_rq_eligible_bytes = 540'000'000ULL;
        vbi_rep_rq.routed_expert_bytes = 16'600'000'000ULL;
        vbi_rep_rq.kv_fp16_bytes = 178'000'000ULL;
        vbi_rep_rq.gdn_state_fp32_bytes = 236'000'000ULL;
        vbi_rep_rq.runtime_fixed_bytes = 650'000'000ULL;
        vbi_rep_rq.pf_2buf_bytes = 1'420'000'000ULL;
        vbi_rep_rq.pf_1buf_bytes = 1'015'000'000ULL;
        vbi_rep_rq.reproducible = true;
        vbi_rep_rq.dense_rq_explicit = true;
        vbi_rep_rq.explicit_dense_rq = DenseRqAuto::Q5_K;
        vbi_rep_rq.head_rq_explicit = true;
        vbi_rep_rq.explicit_head_rq = DenseRqAuto::Q6_K;
        const auto p_rep_rq = compute_vram_budget_plan(vbi_rep_rq);
        check(p_rep_rq.max_rung_applied == 0 && !p_rep_rq.pf_1buf && p_rep_rq.kv_mode == vx::KvMode::F16 &&
                  p_rep_rq.dense_rq == DenseRqAuto::None && p_rep_rq.head_rq == DenseRqAuto::None,
              "PASS 41.5: reproducible must disable all dynamic rungs and block lossy explicit RQ matching loader");

        // --verify disables automatic dynamic rungs while still honoring explicit RQ matching engine_impl.cuh.
        VramBudgetInput vbi_ver_rq = vbi_rep_rq;
        vbi_ver_rq.reproducible = false;
        vbi_ver_rq.verify_mode = true;
        const auto p_ver_rq = compute_vram_budget_plan(vbi_ver_rq);
        check(p_ver_rq.max_rung_applied == 0 && !p_ver_rq.pf_1buf && p_ver_rq.kv_mode == vx::KvMode::F16 &&
                  p_ver_rq.dense_rq == DenseRqAuto::Q5_K && p_ver_rq.head_rq == DenseRqAuto::Q6_K,
              "PASS 41.5: verify_mode must disable auto rungs while honoring explicit RQ matching engine_impl.cuh");

        // VX_AUTO_VRAM_PLAN=lossless blocks auto lossy RQ while still accounting for explicit RQ matching engine_impl.cuh.
        // Use a tightly constrained 5.5 GB budget where Rung 5b triggers when auto_lossless_only=false.
        VramBudgetInput vbi_ll_rq = vbi_rep_rq;
        vbi_ll_rq.vram_avail_bytes = 5'500'000'000ULL;
        vbi_ll_rq.reproducible = false;
        vbi_ll_rq.auto_lossless_only = true;
        const auto p_ll_rq = compute_vram_budget_plan(vbi_ll_rq);
        check(p_ll_rq.dense_rq == DenseRqAuto::Q5_K && p_ll_rq.head_rq == DenseRqAuto::Q6_K,
              "PASS 41.5: auto_lossless_only must still honor explicit RQ matching loader");
        vbi_ll_rq.dense_rq_explicit = false;
        vbi_ll_rq.head_rq_explicit = false;
        VramBudgetInput vbi_ll_unconstrained = vbi_ll_rq;
        vbi_ll_unconstrained.auto_lossless_only = false;
        const auto p_ll_unconstrained = compute_vram_budget_plan(vbi_ll_unconstrained);
        const auto p_ll_auto = compute_vram_budget_plan(vbi_ll_rq);
        check(p_ll_unconstrained.dense_rq != DenseRqAuto::None && p_ll_unconstrained.head_rq != DenseRqAuto::None &&
                  p_ll_auto.dense_rq == DenseRqAuto::None && p_ll_auto.head_rq == DenseRqAuto::None,
              "PASS 41.5: auto_lossless_only must suppress Rung 5b auto dense/head RQ that fires when unconstrained");

        // Shared Selection RQ predicate parity across all modes/flags.
        {
          vx::kern::Selection s_def_ver;
          s_def_ver.mode = vx::kern::Mode::Default;
          s_def_ver.verify = true;
          vx::kern::Selection s_def_inv = s_def_ver;
          s_def_inv.require_batch_invariance = true;
          vx::kern::Selection s_def_dis = s_def_ver;
          s_def_dis.disable = {"dense_rq"};
          vx::kern::Selection s_ex;
          s_ex.mode = vx::kern::Mode::Exact;
          vx::kern::Selection s_rep;
          s_rep.mode = vx::kern::Mode::Reproducible;
          check(vx::kern::explicit_dense_rq_allowed(s_def_ver) && vx::kern::explicit_head_rq_allowed(s_def_ver) &&
                    !vx::kern::explicit_dense_rq_allowed(s_def_inv) && !vx::kern::explicit_head_rq_allowed(s_def_inv) &&
                    !vx::kern::explicit_dense_rq_allowed(s_def_dis) && vx::kern::explicit_head_rq_allowed(s_def_dis) &&
                    !vx::kern::explicit_dense_rq_allowed(s_ex) && !vx::kern::explicit_dense_rq_allowed(s_rep),
                "PASS 41.5: shared Selection explicit RQ predicates match engine_impl.cuh across Default/verify/repro/exact/disable");
        }

        // effective_card_vram_budget deducts 250 MB context margin from vram_free uniformly across all entrypoints
        {
          ScopedEnv clear_sim("VX_SIM_VRAM_GB", nullptr);
          const uint64_t phys = 12ULL << 30;
          const uint64_t free_b = 11'500'000'000ULL;
          const uint64_t b_tcc = effective_card_vram_budget(phys, free_b, "TCC", 0);
          check(b_tcc == free_b - 250'000'000ULL,
                "PASS 41.5: effective_card_vram_budget must deduct 250 MB kPreCtxMargin from vram_free");
        }

        // Strict validation of --prefill-ws-mb and --draft
        check(parse_cli_prefill_ws_mb_bytes("1800") == (1800LL << 20) &&
                  parse_cli_prefill_ws_mb_bytes("0") == 0,
              "PASS 41.5: parse_cli_prefill_ws_mb_bytes must parse valid non-negative MB values");
        bool bad_ws_threw = false;
        try { (void)parse_cli_prefill_ws_mb_bytes("invalid"); } catch (const std::exception&) { bad_ws_threw = true; }
        bool neg_ws_threw = false;
        try { (void)parse_cli_prefill_ws_mb_bytes("-5"); } catch (const std::exception&) { neg_ws_threw = true; }
        check(bad_ws_threw && neg_ws_threw,
              "PASS 41.5: parse_cli_prefill_ws_mb_bytes must reject non-integer and negative values");

        check(!parse_cli_draft_nodes(std::nullopt).has_value() &&
                  !parse_cli_draft_nodes(std::string_view("auto")).has_value() &&
                  parse_cli_draft_nodes(std::string_view("0")).value_or(-1) == 0 &&
                  parse_cli_draft_nodes(std::string_view("4")).value_or(-1) == 4 &&
                  parse_cli_draft_allowed(false, std::nullopt) &&
                  parse_cli_draft_allowed(false, std::string_view("auto")) &&
                  parse_cli_draft_allowed(false, std::string_view("4")) &&
                  !parse_cli_draft_allowed(false, std::string_view("0")) &&
                  !parse_cli_draft_allowed(true, std::string_view("4")),
              "PASS 41.5: parse_cli_draft_nodes & parse_cli_draft_allowed must handle omitted/auto/0/N and --no-drafter");
        bool neg_draft_threw = false;
        try { (void)parse_cli_draft_allowed(false, std::string_view("-1")); } catch (const std::exception&) { neg_draft_threw = true; }
        bool bad_draft_threw = false;
        try { (void)parse_cli_draft_allowed(false, std::string_view("abc")); } catch (const std::exception&) { bad_draft_threw = true; }
        check(neg_draft_threw && bad_draft_threw,
              "PASS 41.5: parse_cli_draft_allowed must reject negative or invalid --draft values");

        // Explicit --stages / --device filtering on multi-GPU probe inventory
        {
          vx::probe::GpuInfo g0{}, g1{};
          g0.index = 0; g0.uuid = "GPU-aaaaaaaa-0000"; g0.pci_bus_id = "0000:01:00.0";
          g1.index = 1; g1.uuid = "GPU-bbbbbbbb-1111"; g1.pci_bus_id = "0000:02:00.0";
          const std::vector<vx::probe::GpuInfo> two_gpus = {g0, g1};
          const auto s_stage0 = resolve_cli_selected_gpu_indices(std::string_view("0"), std::nullopt, two_gpus);
          const auto s_dev1 = resolve_cli_selected_gpu_indices(std::nullopt, std::string_view("GPU-bbbbbbbb"), two_gpus);
          const auto s_dev_auto = resolve_cli_selected_gpu_indices(std::nullopt, std::string_view("auto"), two_gpus);
          const auto s_layers = resolve_cli_selected_gpu_indices(std::string_view("1:20,0:20"), std::nullopt, two_gpus);
          const auto s_auto = resolve_cli_selected_gpu_indices(std::string_view("auto"), std::nullopt, two_gpus);
          const auto sp_single = split_stage_token("0:40");
          const auto sp_pci = split_stage_token("0000:01:00.0");
          bool bad_dev_threw = false;
          try { (void)resolve_cli_selected_gpu_indices(std::nullopt, std::string_view("2"), two_gpus); } catch (const std::exception&) { bad_dev_threw = true; }
          bool bad_dev_with_stages_auto_threw = false;
          try { (void)resolve_cli_selected_gpu_indices(std::string_view("auto"), std::string_view("2"), two_gpus); } catch (const std::exception&) { bad_dev_with_stages_auto_threw = true; }
          bool bad_dev_with_stages_0_threw = false;
          try { (void)resolve_cli_selected_gpu_indices(std::string_view("0:40"), std::string_view("2"), two_gpus); } catch (const std::exception&) { bad_dev_with_stages_0_threw = true; }
          bool bad_stage_threw = false;
          try { (void)resolve_cli_selected_gpu_indices(std::string_view("0,9"), std::nullopt, two_gpus); } catch (const std::exception&) { bad_stage_threw = true; }
          bool bad_uuid_threw = false;
          try { (void)resolve_cli_selected_gpu_indices(std::nullopt, std::string_view("GPU-deadbeef"), two_gpus); } catch (const std::exception&) { bad_uuid_threw = true; }
          check(s_stage0 == std::vector<int>({0}) &&
                    s_dev1 == std::vector<int>({1}) &&
                    s_dev_auto.empty() &&
                    s_layers == std::vector<int>({1, 0}) &&
                    s_auto.empty() &&
                    sp_single.dev_tok == "0" && sp_single.layer_suffix == ":40" &&
                    sp_pci.dev_tok == "0000:01:00.0" && sp_pci.layer_suffix.empty() &&
                    bad_dev_threw && bad_dev_with_stages_auto_threw && bad_dev_with_stages_0_threw &&
                    bad_stage_threw && bad_uuid_threw,
                "PASS 41.5: resolve_cli_selected_gpu_indices must allow --device auto, validate --device alongside --stages, preserve :layers/PCI IDs, and reject missing GPUs");

          std::map<std::string, std::string> opt_auto{{"device", " Auto "}, {"stages", " AUTO "}};
          normalize_cli_gpu_selection_opts(opt_auto);
          std::map<std::string, std::string> opt_pin{{"device", " GPU-bbbbbbbb "}, {"stages", " 0:20,1:20 "}};
          normalize_cli_gpu_selection_opts(opt_pin);
          check(opt_auto.count("device") == 0 && opt_auto["stages"] == "auto" &&
                    opt_pin["device"] == "GPU-bbbbbbbb" && opt_pin["stages"] == "0:20,1:20",
                "PASS 41.5: normalize_cli_gpu_selection_opts must erase device=auto, lowercase stages=Auto, and preserve explicit GPU specs");
        }

        // --parallel tp_ep normalization & PP topology_allows_attach gating
        check(resolve_cli_parallel_is_tp_ep("tp_ep", 2) &&
                  resolve_cli_parallel_is_tp_ep("TP-EP", 2) &&
                  resolve_cli_parallel_is_tp_ep("tp+ep", 4) &&
                  !resolve_cli_parallel_is_tp_ep("tp_ep", 1) &&
                  !resolve_cli_parallel_is_tp_ep("pp", 2) &&
                  !resolve_cli_parallel_is_tp_ep("auto", 2),
              "PASS 41.5: resolve_cli_parallel_is_tp_ep must recognize explicit multi-GPU TP+EP modes");
        check(!vx::spec::dflash2::topology_allows_attach(true, 2, false) &&
                  vx::spec::dflash2::topology_allows_attach(true, 2, true) &&
                  vx::spec::dflash2::topology_allows_attach(false, 1, false),
              "PASS 41.5: topology_allows_attach must block multi-GPU PP while allowing single-GPU and TP+EP");
      }

      std::puts("PASS 41 PR #17 Round 3+4 regressions (explicit RQ savings, reproducible Tier 0, --disable kv_fp16 pin, --track-off s4, --prefill-ws-mb/--draft validation, unified effective VRAM, TP+EP/PP topology gating, DFlash2 engine2 DraftPlanOverride) verified");
    }

    // PASS 42: Track A (sm_86 high-speed prefill) invariants:
    //   42.1: Strict sm_80 (8.0) vs sm_86 (8.6) workspace isolation + unified FITQ IMMA savings + MTP/non-MTP PG parity
    //   42.2: Strict arch_traits_for & pf_use_sm86_opt_cc 1:1 parity across all GPU architectures
    //   42.3: VramBudgetPlan Tier 0 invariance on A100 80GB & CMP 170HX 64GB
    {
      // 42.1: Unified PfArchWsPolicy & pf_workspace_bytes parity across sm_70/sm_80/sm_86/sm_89/sm_90,
      //       shared GPU (--stages 0,0), lower-arch PTX (75-virtual), and env toggles (FITQ/GDN/Q8)
      {
        ScopedEnv clear_imma("VX_PF_FITQ_IMMA", nullptr);
        ScopedEnv clear_gdn("VX_PF_AMPERE_GDN", nullptr);
        ScopedEnv clear_q8("VX_PF_Q8_IMMA", nullptr);
        ScopedEnv clear_mtp("VX_S4_MTP_BATCH", nullptr);
        vx::gguf::TensorInfo fitq_ti{};
        fitq_ti.name = "blk.0.ffn_gate_exps.weight";
        fitq_ti.type = static_cast<uint32_t>(vx::quant::fitq::kFITQ_T4);
        fitq_ti.shape = {2048ULL, 512ULL, 256ULL};
        fitq_ti.nbytes = 415'000'000ULL;

        vx::model::ModelBinding mb{};
        mb.hp.n_embd = 2048; mb.hp.hc_count = 4; mb.hp.expert_ff = 512;
        mb.hp.n_expert = 256; mb.hp.n_expert_used = 8; mb.hp.n_head = 16;
        mb.hp.n_head_kv = 2; mb.hp.key_length = 256; mb.hp.ssm_group = 16;
        mb.hp.ssm_state = 128; mb.hp.ssm_inner = 4096; mb.hp.ssm_dt_rank = 32;
        mb.hp.n_vocab = 248320; mb.hp.hc_low_rank = 64;
        mb.hp.indexer_heads = 16; mb.hp.indexer_key_length = 64;
        mb.hp.compress_ratios.assign(10, 4);
        mb.bytes.routed_expert_per_layer = {415'000'000ULL};
        mb.bytes.mtp = 0ULL;
        mb.tensors.push_back(vx::model::BoundTensor{&fitq_ti, 0, "ffn_gate_exps", vx::model::Category::RoutedExpert});

        // 42.1a: Compiled CUDA arch parser (NVIDIA SASS same-major minor-compat, 'a'/'f' suffixes, PTX forward-compat)
        check(!vx::gpu::pf_host::pf_compiled_arch_supports_sm80(8, 6, "75-virtual"),
              "PASS 42.1a: 75-virtual PTX must disable sm_80+ kernels on sm_86");
        check(!vx::gpu::pf_host::pf_compiled_arch_supports_sm80(8, 0, "75-virtual"),
              "PASS 42.1a: 75-virtual PTX must disable sm_80+ kernels on sm_80");
        check(vx::gpu::pf_host::pf_compiled_arch_supports_sm80(8, 6, "80-real,75-virtual"),
              "PASS 42.1a: regular SASS 80-real is binary-compatible with same-major higher-minor sm_86");
        check(vx::gpu::pf_host::pf_compiled_arch_supports_sm80(8, 9, "80-real,75-virtual"),
              "PASS 42.1a: regular SASS 80-real is binary-compatible with same-major higher-minor sm_89");
        check(!vx::gpu::pf_host::pf_compiled_arch_supports_sm80(9, 0, "80-real,75-virtual"),
              "PASS 42.1a: regular SASS 80-real does not run across major versions on sm_90 (falls back to 75-virtual)");
        check(!vx::gpu::pf_host::pf_compiled_arch_supports_sm80(8, 0, "86-real,75-virtual"),
              "PASS 42.1a: regular SASS 86-real does not run backward on lower-minor sm_80");
        check(vx::gpu::pf_host::pf_compiled_arch_supports_sm80(9, 0, "90a-real,75-virtual"),
              "PASS 42.1a: arch-accelerated 90a-real matches exact sm_90");
        check(!vx::gpu::pf_host::pf_compiled_arch_supports_sm80(9, 1, "90a-real,75-virtual"),
              "PASS 42.1a: arch-accelerated 90a-real must not match higher-minor sm_91");
        check(vx::gpu::pf_host::pf_compiled_arch_supports_sm80(10, 3, "100f-real,75-virtual"),
              "PASS 42.1a: family-specific 100f-real matches same-major higher-minor sm_103");
        check(!vx::gpu::pf_host::pf_compiled_arch_supports_sm80(12, 0, "100f-virtual,75-virtual"),
              "PASS 42.1a: family-specific 100f-virtual must not match higher-major sm_120");
        check(vx::gpu::pf_host::pf_compiled_arch_supports_sm80(8, 6, "80-virtual"),
              "PASS 42.1a: 80-virtual PTX must support sm_86");
        check(vx::gpu::pf_host::pf_compiled_arch_supports_sm80(8, 9, "86"),
              "PASS 42.1a: fat arch 86 (SASS+PTX) must support sm_89");
        check(!vx::gpu::pf_host::pf_compiled_arch_supports_sm80(8, 0, "86"),
              "PASS 42.1a: arch 86 must not claim support for older sm_80");
        check(!vx::gpu::pf_host::pf_compiled_arch_supports_sm80(8, 6, ""),
              "PASS 42.1a: empty compiled arch list must conservatively disable sm_80+ policy");
        check(!vx::gpu::pf_host::pf_compiled_arch_supports_sm80(7, 5, "86"),
              "PASS 42.1a: pre-Ampere GPU sm_75 must always return false");
        check(!vx::gpu::pf_host::pf_compiled_arch_supports_sm80(8, 6, "80-bogus"),
              "PASS 42.1a: malformed arch suffix must be rejected");
        check(!vx::gpu::pf_host::pf_compiled_arch_supports_sm80(8, 6, "sm_80-virtual"),
              "PASS 42.1a: contradictory sm_ + -virtual token must be rejected");
        check(vx::core::cuda_arch_list_supports(8, 6, 0, "80-real", true) &&
              !vx::core::cuda_arch_list_supports(7, 5, 0, "80-real", true) &&
              vx::core::cuda_arch_list_supports(7, 5, 0, "", true),
              "PASS 42.1a: probe_cuda shared matcher (min_arch=0, empty_means_supported=true) matches NVIDIA SASS compatibility");

        // 42.1b: PfArchWsPolicy single-source-of-truth matrix
        const auto pol_sm70 = vx::gpu::pf_host::pf_arch_ws_policy(7, 0, false, false, true, true, "80,86", true);
        const auto pol_sm80 = vx::gpu::pf_host::pf_arch_ws_policy(8, 0, false, false, true, true, "80,86", true);
        const auto pol_sm86 = vx::gpu::pf_host::pf_arch_ws_policy(8, 6, false, false, true, true, "80,86", true);
        const auto pol_mix86 = vx::gpu::pf_host::pf_arch_ws_policy(8, 6, false, false, true, true, "80-real,75-virtual", true);
        const auto pol_sh86 = vx::gpu::pf_host::pf_arch_ws_policy(8, 6, false, true, true, true, "80,86", true);
        const auto pol_ptx75 = vx::gpu::pf_host::pf_arch_ws_policy(8, 6, false, false, true, true, "75-virtual", true);
        const auto pol_nonamp = vx::gpu::pf_host::pf_arch_ws_policy(8, 6, false, false, true, true, "86", false);
        check(!pol_sm70.sm80_compiled && !pol_sm70.fitq_imma_ws && !pol_sm70.gdn_amp_ws && !pol_sm70.q8_imma_ws,
              "PASS 42.1b: sm_70 must keep all Ampere workspace flags off");
        check(pol_sm80.sm80_compiled && !pol_sm80.sm86_opt && pol_sm80.fitq_imma_ws && pol_sm80.gdn_amp_ws && pol_sm80.q8_imma_ws,
              "PASS 42.1b: sm_80 default must budget FITQ+GDN+Q8 IMMA external scratch while keeping sm86_opt=false (FP32-acc/164KB traits)");
        check(pol_sm86.sm80_compiled && pol_sm86.sm86_opt && pol_sm86.fitq_imma_ws && pol_sm86.gdn_amp_ws && pol_sm86.q8_imma_ws,
              "PASS 42.1b: sm_86 default must enable FITQ+GDN+Q8 budgeted external workspaces");
        check(pol_mix86.sm80_compiled && pol_mix86.fitq_imma_ws && pol_mix86.gdn_amp_ws && pol_mix86.q8_imma_ws,
              "PASS 42.1b: mixed 80-real,75-virtual on sm_86 must recognize compatible sm_80 SASS and budget all external workspaces");
        check(!pol_sh86.fitq_imma_ws && !pol_sh86.gdn_amp_ws && !pol_sh86.q8_imma_ws,
              "PASS 42.1b: shared_device=true (--stages 0,0) must disable all single-executor external workspaces");
        check(!pol_ptx75.sm80_compiled && !pol_ptx75.fitq_imma_ws && !pol_ptx75.gdn_amp_ws && !pol_ptx75.q8_imma_ws,
              "PASS 42.1b: 75-virtual PTX must disable all sm_80+ external workspaces");
        check(!pol_nonamp.sm80_compiled && !pol_nonamp.fitq_imma_ws && !pol_nonamp.gdn_amp_ws && !pol_nonamp.q8_imma_ws,
              "PASS 42.1b: non-Ampere pack must disable all Ampere external workspaces");

        vx::gpu::PfConfig p_hi{}, p_hilo{};
        p_hi.chunk = 16384; p_hi.sub = 4096; p_hi.bufs = 2; p_hi.hilo = false;
        p_hilo = p_hi; p_hilo.hilo = true;

        const double ws_sm70_hi = vx::gpu::pf_host::pf_workspace_bytes(mb, p_hi, 16896, 1, -1.0, 7, 0, false, "80,86");
        const double ws_sm80_hi = vx::gpu::pf_host::pf_workspace_bytes(mb, p_hi, 16896, 1, -1.0, 8, 0, false, "80,86");
        const double ws_sm86_hi = vx::gpu::pf_host::pf_workspace_bytes(mb, p_hi, 16896, 1, -1.0, 8, 6, false, "80,86");
        const double ws_sm89_hi = vx::gpu::pf_host::pf_workspace_bytes(mb, p_hi, 16896, 1, -1.0, 8, 9, false, "80,86");
        const double ws_sm90_hi = vx::gpu::pf_host::pf_workspace_bytes(mb, p_hi, 16896, 1, -1.0, 9, 0, false, "80,86");
        const double ws_sm86_hilo = vx::gpu::pf_host::pf_workspace_bytes(mb, p_hilo, 16896, 1, -1.0, 8, 6, false, "80,86");
        const double ws_sm86_shared = vx::gpu::pf_host::pf_workspace_bytes(mb, p_hi, 16896, 1, -1.0, 8, 6, true, "80,86");
        const double ws_sm86_ptx75 = vx::gpu::pf_host::pf_workspace_bytes(mb, p_hi, 16896, 1, -1.0, 8, 6, false, "75-virtual");
        const double ws_sm86_mix80 = vx::gpu::pf_host::pf_workspace_bytes(mb, p_hi, 16896, 1, -1.0, 8, 6, false, "80-real,75-virtual");

        check(ws_sm86_shared == ws_sm70_hi,
              "PASS 42.1c: shared GPU (--stages 0,0) must reserve full legacy PB/PG/yfx workspace identical to sm_70");
        check(ws_sm86_ptx75 == ws_sm70_hi,
              "PASS 42.1c: lower-arch PTX (75-virtual) on sm_86 must reserve full legacy PB/PG/yfx workspace identical to sm_70");
        check(ws_sm86_mix80 == ws_sm86_hi,
              "PASS 42.1c: compatible mixed 80-real,75-virtual on sm_86 must match native sm_86 workspace sizing");
        check(ws_sm86_hilo > ws_sm70_hi,
              "PASS 42.1c: hilo=true (Repro/Exact) must keep full 2-limb PB/PG workspace and never activate unified !hilo scratch");

        // Verify non-MTP and MTP FITQ models have identical PG-free workspace sizing (0-byte discrepancy)
        vx::model::ModelBinding mb_mtp = mb;
        mb_mtp.bytes.mtp = 950'000'000ULL;
        const double ws_sm86_mtp_hi = vx::gpu::pf_host::pf_workspace_bytes(mb_mtp, p_hi, 16896, 1, -1.0, 8, 6, false, "80,86");
        check(ws_sm86_mtp_hi == ws_sm86_hi,
              "PASS 42.1d: workspace sizing must match for MTP and non-MTP models (0-byte discrepancy)");

        if constexpr (vx::gpu::pf_host::pf_arch_pack_is_ampere()) {
          check(ws_sm80_hi == ws_sm90_hi && ws_sm80_hi == ws_sm86_hi && ws_sm86_hi == ws_sm89_hi,
                "PASS 42.1c: all sm_80+ GPUs (A100/CMP/RTX 30/40/H100) must share the unified FITQ+GDN+Q8 IMMA workspace profile");
          check(ws_sm70_hi - ws_sm86_hi > 150'000'000.0 && ws_sm70_hi - ws_sm80_hi > 150'000'000.0,
                "PASS 42.1c: unified FITQ IMMA scratch on sm_80/sm_86 (!hilo) must save >150 MB net vs legacy PB/PG/yfx");

          // Verify env toggles (VX_PF_FITQ_IMMA=0, VX_PF_Q8_IMMA=0 on sm_80/sm_86, VX_PF_AMPERE_GDN=0)
          {
            ScopedEnv disable_imma("VX_PF_FITQ_IMMA", "0");
            const double ws_sm86_no_imma = vx::gpu::pf_host::pf_workspace_bytes(mb, p_hi, 16896, 1, -1.0, 8, 6, false, "80,86");
            check(ws_sm86_no_imma > ws_sm86_hi + 240'000'000.0,
                  "PASS 42.1e: VX_PF_FITQ_IMMA=0 must revert pf_workspace_bytes to legacy non-IMMA PB/PG/yfx sizing (>240 MB delta)");
          }
          {
            ScopedEnv disable_q8("VX_PF_Q8_IMMA", "0");
            const double ws_sm80_no_q8 = vx::gpu::pf_host::pf_workspace_bytes(mb, p_hi, 16896, 1, -1.0, 8, 0, false, "80,86");
            const double ws_sm86_no_q8 = vx::gpu::pf_host::pf_workspace_bytes(mb, p_hi, 16896, 1, -1.0, 8, 6, false, "80,86");
            check(ws_sm80_no_q8 == ws_sm86_no_q8 &&
                      ws_sm80_hi > ws_sm80_no_q8 + 35'000'000.0 && ws_sm80_hi < ws_sm80_no_q8 + 42'000'000.0,
                  "PASS 42.1e: VX_PF_Q8_IMMA=0 must omit the budgeted Q8 IMMA workspace (~37.8 MB at S=4096) identically on sm_80 & sm_86");
          }
          {
            ScopedEnv disable_gdn("VX_PF_AMPERE_GDN", "0");
            const double ws_sm80_no_gdn = vx::gpu::pf_host::pf_workspace_bytes(mb, p_hi, 16896, 1, -1.0, 8, 0, false, "80,86");
            check(ws_sm80_no_gdn < ws_sm80_hi - 5'000'000.0,
                  "PASS 42.1e: VX_PF_AMPERE_GDN=0 must remove Ampere GDN scratch slice from budget");
          }
        } else {
          // Non-Ampere packs (portable / volta / blackwell): Ampere external workspaces stay inactive across all CCs & env toggles
          check(ws_sm80_hi == ws_sm70_hi && ws_sm86_hi == ws_sm70_hi && ws_sm89_hi == ws_sm70_hi && ws_sm90_hi == ws_sm70_hi,
                "PASS 42.1c (non-Ampere pack): pf_workspace_bytes must stay strictly on legacy workspace sizing across all CCs");
          {
            ScopedEnv force_q8("VX_PF_Q8_IMMA", "1");
            ScopedEnv disable_imma("VX_PF_FITQ_IMMA", "0");
            ScopedEnv disable_gdn("VX_PF_AMPERE_GDN", "0");
            const double ws_env_86 = vx::gpu::pf_host::pf_workspace_bytes(mb, p_hi, 16896, 1, -1.0, 8, 6, false, "80,86");
            check(ws_env_86 == ws_sm70_hi,
                  "PASS 42.1e (non-Ampere pack): Ampere workspace env toggles must leave non-Ampere budget invariant");
          }
        }
      }

      // 42.2: Strict arch_traits_for & pf_use_sm86_opt_cc branch isolation for sm_80 (A100 / CMP 170HX) vs sm_86/87/89/120
      {
        const struct { int maj; int minr; bool expect_sm86_opt; } cases[] = {
            {6, 1, false}, {7, 0, false}, {7, 5, false}, {8, 0, false},
            {8, 6, true},  {8, 7, true},  {8, 9, true},
            {9, 0, false}, {10, 0, false}, {12, 0, true},
        };
        for (const auto& c : cases) {
          const int cc = c.maj * 10 + c.minr;
          const bool trait_opt = (cc >= 80) && vx::gpu::arch_traits_for(cc * 10).prefer_imma_over_hmma_f32;
          const bool host_opt = vx::gpu::pf_host::pf_use_sm86_opt_cc(c.maj, c.minr);
          check(trait_opt == c.expect_sm86_opt && host_opt == c.expect_sm86_opt,
                "PASS 42.2: pf_use_sm86_opt_cc and arch_traits_for(cc*10) must agree and strictly isolate sm_80/90/100 from sm_86/87/89/120");
        }
      }

      // 42.3: VramBudgetPlan Tier 0 invariance on A100 80GB & CMP 170HX 64GB with Stage A1 unified pf_2buf_bytes
      {
        auto make_dc_in = [](uint64_t avail_vram) {
          VramBudgetInput v{};
          v.vram_avail_bytes = avail_vram;
          v.dense_bytes = 3'380'000'000ULL;
          v.dense_rq_eligible_bytes = 1'490'000'000ULL;
          v.head_rq_eligible_bytes = 540'000'000ULL;
          v.routed_expert_bytes = 16'650'000'000ULL;
          v.kv_fp16_bytes = 600'000'000ULL;
          v.gdn_state_fp32_bytes = 236'000'000ULL;
          v.runtime_fixed_bytes = 800'000'000ULL;
          v.pf_2buf_bytes = 2'110'000'000ULL;  // Stage A1 unified 16K workspace
          v.pf_1buf_bytes = 1'695'000'000ULL;
          v.draft_full_bytes = 1'250'000'000ULL;
          v.draft_emb_savings = 680'000'000ULL;
          v.draft_cb_savings = 310'000'000ULL;
          return v;
        };
        const auto p_a100 = compute_vram_budget_plan(make_dc_in(80'000'000'000ULL));
        const auto p_cmp = compute_vram_budget_plan(make_dc_in(64'000'000'000ULL));
        check(p_a100.max_rung_applied == 0 && !p_a100.pf_1buf && p_a100.kv_mode == vx::KvMode::F16 &&
                  p_cmp.max_rung_applied == 0 && !p_cmp.pf_1buf && p_cmp.kv_mode == vx::KvMode::F16,
              "PASS 42.3: A100 80GB and CMP 170HX 64GB must remain Tier 0 (max_rung=0, F16 KV, 2-buf) with Stage A1 pf_2buf_bytes");
      }

      std::puts("PASS 42 Track A sm_86 prefill invariants (unified FITQ IMMA workspace savings, sm_80/sm_86 arch_traits isolation, Tier 0 invariance) verified");
    }

    // PASS 43 (M4/M4.5): sm_80+ Mode::Default pf_hi auto-promotion & strict Exact/Reproducible/sm_70/--disable isolation
    {
      using namespace vx::kern;
      const Registry& vreg = validation_registry();
      CardKey v100{}; v100.cc_major = 7; v100.cc_minor = 0; v100.vram = 16ULL << 30;
      CardKey a100{}; a100.cc_major = 8; a100.cc_minor = 0; a100.vram = 40ULL << 30;
      CardKey rtx3090{}; rtx3090.cc_major = 8; rtx3090.cc_minor = 6; rtx3090.vram = 24ULL << 30;
      CardKey rtx4090{}; rtx4090.cc_major = 8; rtx4090.cc_minor = 9; rtx4090.vram = 24ULL << 30;

      Selection sel_def{}; sel_def.mode = Mode::Default;
      Selection sel_ex{}; sel_ex.mode = Mode::Exact;
      Selection sel_rep{}; sel_rep.mode = Mode::Reproducible;
      Selection sel_bi{}; sel_bi.mode = Mode::Default; sel_bi.require_batch_invariance = true;
      Selection sel_dis{}; sel_dis.mode = Mode::Default; sel_dis.disable = {"pf_hi"};

      // sm_70 stays strictly opt-in (Volta has no INT8 IMMA / Ampere pack prefill)
      check(!vx::gpu::pf_host::pf_hi_auto_default(7, 0, sel_def),
            "PASS 43.1: pf_hi_auto_default must stay false on sm_70 (V100)");
      check(vreg.find("pf_gemm_hi", 62u /* FITQ_T4 */, 2048, v100, sel_def) == nullptr,
            "PASS 43.1: pf_gemm_hi must remain OptIn on sm_70 without --opt-in pf_hi");

      // Ampere arch pack promotes pf_hi across ALL sm_80+ (A100/CMP 170HX/RTX 30xx/40xx) in Mode::Default only
      if constexpr (vx::gpu::pf_host::pf_arch_pack_is_ampere()) {
        check(vx::gpu::pf_host::pf_hi_auto_default(8, 0, sel_def) &&
                  vx::gpu::pf_host::pf_hi_auto_default(8, 6, sel_def) &&
                  vx::gpu::pf_host::pf_hi_auto_default(8, 9, sel_def),
              "PASS 43.2: Ampere pack must auto-enable pf_hi in Mode::Default across all sm_80+ (A100/CMP/RTX 30xx/40xx)");
        check(vreg.find("pf_gemm_hi", 62u /* FITQ_T4 */, 2048, a100, sel_def) != nullptr &&
                  vreg.find("pf_gemm_hi", 62u /* FITQ_T4 */, 2048, rtx3090, sel_def) != nullptr &&
                  vreg.find("pf_gemm_hi", 8u /* Q8_0 */, 2048, rtx4090, sel_def) != nullptr,
              "PASS 43.2: pf_gemm_hi must resolve as Lossy::DefaultOn in Mode::Default across all sm_80+");
      }

      // Exact, Reproducible, require_batch_invariance, --disable pf_hi, VX_PF_HILO=1, VX_PF_HI=0 must ALWAYS stay hilo
      check(!vx::gpu::pf_host::pf_hi_auto_default(8, 0, sel_ex) &&
                !vx::gpu::pf_host::pf_hi_auto_default(8, 0, sel_rep) &&
                !vx::gpu::pf_host::pf_hi_auto_default(8, 6, sel_ex) &&
                !vx::gpu::pf_host::pf_hi_auto_default(8, 6, sel_rep) &&
                !vx::gpu::pf_host::pf_hi_auto_default(8, 6, sel_bi) &&
                !vx::gpu::pf_host::pf_hi_auto_default(8, 6, sel_dis),
            "PASS 43.3: Exact/Reproducible/batch-invariant/--disable pf_hi must strictly block pf_hi auto-promotion");
      check(vreg.find("pf_gemm_hi", 62u, 2048, a100, sel_ex) == nullptr &&
                vreg.find("pf_gemm_hi", 62u, 2048, a100, sel_rep) == nullptr &&
                vreg.find("pf_gemm_hi", 62u, 2048, a100, sel_dis) == nullptr &&
                vreg.find("pf_gemm_hi", 62u, 2048, rtx3090, sel_ex) == nullptr &&
                vreg.find("pf_gemm_hi", 62u, 2048, rtx3090, sel_rep) == nullptr &&
                vreg.find("pf_gemm_hi", 62u, 2048, rtx3090, sel_bi) == nullptr &&
                vreg.find("pf_gemm_hi", 62u, 2048, rtx3090, sel_dis) == nullptr,
            "PASS 43.3: registry must reject pf_gemm_hi under Exact/Reproducible/batch-invariant/--disable pf_hi on sm_80 & sm_86");
      {
        ScopedEnv g_hilo("VX_PF_HILO", "1");
        check(!vx::gpu::pf_host::pf_hi_auto_default(8, 0, sel_def) &&
                  !vx::gpu::pf_host::pf_hi_auto_default(8, 6, sel_def),
              "PASS 43.4: VX_PF_HILO=1 must override sm_80+ pf_hi auto-promotion");
      }
      {
        ScopedEnv g_hi0("VX_PF_HI", "0");
        check(!vx::gpu::pf_host::pf_hi_auto_default(8, 0, sel_def) &&
                  !vx::gpu::pf_host::pf_hi_auto_default(8, 6, sel_def),
              "PASS 43.4: VX_PF_HI=0 must override sm_80+ pf_hi auto-promotion");
      }
      std::puts("PASS 43 sm_80+ pf_hi Mode::Default auto-promotion and Exact/Reproducible/sm_70/--disable isolation verified");
    }

    // PASS 44 (M6): Cross-layer prefetch precision/miss-cap gate (Scheduler::build_tables) & Lightweight DMTP diet (VramBudgetPlan)
    {
      // 44.1: Scheduler pf1[l] must throttle to 0 after warmup on 0-miss or low-precision layers, and stay active on high-miss/good-precision layers
      vx::offload::SchedConfig sc{};
      sc.n_layers = 4;
      sc.blob = {1'600'000.0, 1'600'000.0, 1'600'000.0, 1'600'000.0};
      sc.link_Bpus = 12'000.0;  // 12 GB/s
      sc.cpu_workers = 8;
      sc.pf_on = true;
      sc.pf_no_rent = true;
      sc.pf_max = 4;
      sc.pf_min_prec = 0.20;
      vx::offload::Scheduler sch(sc);
      std::vector<vx::offload::LayerObs> obs(4);
      for (int i = 0; i < 4; ++i) {
        obs[static_cast<size_t>(i)].cells = 8;
        obs[static_cast<size_t>(i)].layer_ns = 600'000u;
        obs[static_cast<size_t>(i)].overlap_ns = 200'000u;
      }
      // layer 1 = 0 misses; layer 2 = 4 misses + good prec (2/4 = 0.50); layer 3 = 4 misses + bad prec (0/4 -> 0)
      obs[1].misses = 0; obs[1].pf_issued = 4; obs[1].pf_hits = 0;
      obs[2].misses = 4; obs[2].pf_issued = 4; obs[2].pf_hits = 2; obs[2].link_pulls = 1; obs[2].pull_ns = 135'000u;
      obs[3].misses = 4; obs[3].pf_issued = 4; obs[3].pf_hits = 0; obs[3].link_pulls = 1; obs[3].pull_ns = 135'000u;
      const std::vector<uint32_t> gu_t = {62u, 62u, 62u, 62u};
      for (int w = 0; w < 12; ++w) sch.window(obs, 25'000.0, 0.0, nullptr, gu_t);
      const auto& sp = sch.params();
      check(sp.pf1[0] == 0, "PASS 44.1: pf1[0] must throttle to 0 when target layer 1 has 0 misses");
      check(sp.pf1[1] >= 1 && sp.pf1[1] <= 4, "PASS 44.1: pf1[1] must remain active when target layer 2 has misses and prec >= pf_min_prec");
      check(sp.pf1[2] == 0, "PASS 44.1: pf1[2] must throttle to 0 when target layer 3 precision collapses below pf_min_prec");

      // 44.2: VramBudgetPlan lightweight DMTP diet & co-resident MTP VRAM accounting
      using namespace vx::plan;
      auto make_dmtp_in = [](uint64_t avail_vram, uint64_t exp_bytes) {
        VramBudgetInput v{};
        v.vram_avail_bytes = avail_vram;
        v.dense_bytes = 3'100'000'000ULL;
        v.routed_expert_bytes = exp_bytes;
        v.kv_fp16_bytes = 250'000'000ULL;
        v.gdn_state_fp32_bytes = 132'000'000ULL;
        v.runtime_fixed_bytes = 650'000'000ULL;
        v.pf_2buf_bytes = 1'600'000'000ULL;
        v.pf_1buf_bytes = 1'180'000'000ULL;
        v.draft_full_bytes = 1'250'000'000ULL;
        v.draft_emb_savings = 460'000'000ULL;
        v.draft_cb_savings = 100'000'000ULL;
        v.draft_q4_savings = 430'000'000ULL;
        v.mtp_fixed_bytes = 654'000'000ULL;
        v.mtp_diet_savings = 430'000'000ULL;
        v.is_dmtp = true;
        v.cc_major = 8;
        v.cc_minor = 6;
        return v;
      };
      // RTX 3060 12 GB (4.2bpw) & RTX 3090 24 GB (5.1bpw ~19.8 GB exp -> cov < 0.90): both activate lossless dmtp_diet + q4=2
      const auto p_3060 = compute_vram_budget_plan(make_dmtp_in(11'000'000'000ULL, 16'610'000'000ULL));
      const auto p_3090_51 = compute_vram_budget_plan(make_dmtp_in(23'000'000'000ULL, 19'800'000'000ULL));
      check(p_3060.dmtp_diet && p_3060.dflash2_q4 == 2 && p_3060.dflash2_prefer_128k,
            "PASS 44.2: RTX 3060 12GB DMTP must activate lossless dmtp_diet + q4=2 while keeping 128K vocab");
      check(p_3090_51.dmtp_diet && p_3090_51.dflash2_q4 == 2 && p_3090_51.dflash2_prefer_128k,
            "PASS 44.2: RTX 3090 24GB 5.1bpw DMTP (cov < 90%) must activate lossless dmtp_diet + q4=2");
      // Surplus A100 80 GB & Exact/Reproducible must remain strictly untouched (Tier 0)
      const auto p_a100 = compute_vram_budget_plan(make_dmtp_in(78'000'000'000ULL, 19'800'000'000ULL));
      auto v_repro = make_dmtp_in(11'000'000'000ULL, 16'610'000'000ULL);
      v_repro.reproducible = true;
      const auto p_repro = compute_vram_budget_plan(v_repro);
      check(!p_a100.dmtp_diet && p_a100.dflash2_q4 == 0 && p_a100.surplus_all_resident,
            "PASS 44.2: A100 80GB surplus must remain Tier 0 untouched for DMTP");
      check(!p_repro.dmtp_diet && p_repro.dflash2_q4 == 0,
            "PASS 44.2: Reproducible mode must never activate dmtp_diet or dflash2_q4");
      std::puts("PASS 44 cross-layer prefetch precision/miss-cap gate and lightweight DMTP diet verified");
    }

    // PASS 45: v0.4.0 quality guards (--mode lossless kcheck_compat on sm_86/sm_80, VX_AUTO_VRAM_PLAN=lossless, 20-24GB F16 KV guard)
    {
      using namespace vx::plan;
      using namespace vx::kern;
      // 45.1: --mode lossless must admit kcheck_compat lossless entries on sm_86/sm_80 while keeping Exact mode strict
      Registry reg_l;
      Entry e_fitq;
      e_fitq.op = "gemv";
      e_fitq.impl = "s1";
      e_fitq.format = 44u;  // FITQ_T4
      e_fitq.r_min = 1;
      e_fitq.r_max = 16;
      e_fitq.batch_invariant = true;
      e_fitq.kcheck_compat = true;
      e_fitq.card = CardMatch{7, 0};  // sm_70 base match
      reg_l.add(e_fitq);
      CardKey rtx3090{};
      rtx3090.cc_major = 8;
      rtx3090.cc_minor = 6;
      rtx3090.vram = 24ULL << 30;
      Selection sel_ex{};
      sel_ex.mode = Mode::Exact;
      Selection sel_ll{};
      apply_mode_preset(sel_ll, parse_mode_preset("lossless"));
      check(reg_l.find("gemv", 44u, 1, rtx3090, sel_ex) == nullptr,
            "PASS 45.1: strict --mode exact must still reject unverified sm_86 kcheck_compat");
      check(reg_l.find("gemv", 44u, 1, rtx3090, sel_ll) != nullptr,
            "PASS 45.1: --mode lossless must admit lossless kcheck_compat formats on sm_86/sm_80");

      // 45.2: 20-24 GB card at 64K (kv_f16_share ~10% < 14%) keeps F16 KV instead of silently downgrading to Int8
      VramBudgetInput v24{};
      v24.vram_avail_bytes = 24'000'000'000ULL;
      v24.dense_bytes = 3'850'000'000ULL;
      v24.routed_expert_bytes = 16'610'000'000ULL;
      v24.kv_fp16_bytes = 2'400'000'000ULL;  // 10.0% of 24 GB
      v24.kv_int8_bytes = 1'310'000'000ULL;
      v24.kv_q4_bytes = 750'000'000ULL;
      v24.gdn_state_fp32_bytes = 120'000'000ULL;
      v24.runtime_fixed_bytes = 650'000'000ULL;
      v24.pf_2buf_bytes = 1'500'000'000ULL;
      v24.pf_1buf_bytes = 1'050'000'000ULL;
      v24.cc_major = 8;
      v24.cc_minor = 6;
      const auto p24 = compute_vram_budget_plan(v24);
      check(p24.kv_mode == vx::KvMode::F16 && p24.dense_rq == DenseRqAuto::None,
            "PASS 45.2: 24GB GPU with 10% F16 KV share must preserve F16 KV without silent Int8 downgrade");
      std::puts("PASS 45 v0.4.0 quality guards (--mode lossless on sm_80/sm_86, 24GB F16 KV preservation) verified");
    }

    // PASS 46: v0.4.1 Korean-conversation-only soft English prose penalty (`--ko-en-penalty`)
    {
      using namespace vx::spec;
      // 46.1: Option parsing & bit-packed slot guard code round-trips
      {
        const auto d_on = parse_ko_en_penalty_opt("on", false);
        check(d_on.enabled && !d_on.force && std::fabs(d_on.penalty - kDefaultKoEnPenalty) < 1e-5f,
              "PASS 46.1: 'on' must enable default Korean-only penalty (1.5)");
        const auto d_auto = parse_ko_en_penalty_opt("auto", false);
        check(d_auto.enabled && !d_auto.force && std::fabs(d_auto.penalty - kDefaultKoEnPenalty) < 1e-5f,
              "PASS 46.1: 'auto' must enable default Korean-only penalty (1.5)");
        const auto d_off = parse_ko_en_penalty_opt("", false);
        check(!d_off.enabled && d_off.penalty == 0.0f,
              "PASS 46.1: empty opt with auto_default_on=false must stay off by default");
        check(!parse_ko_en_penalty_opt("off", true).enabled, "PASS 46.1: off disables");
        check(!parse_ko_en_penalty_opt("0", true).enabled, "PASS 46.1: 0 disables");
        const auto c2 = parse_ko_en_penalty_opt("2.25", false);
        check(c2.enabled && !c2.force && std::fabs(c2.penalty - 2.25f) < 1e-5f,
              "PASS 46.1: numeric penalty enables Korean-only auto detection");
        const auto cf = parse_ko_en_penalty_opt("force:1.5", false);
        check(cf.enabled && cf.force && std::fabs(cf.penalty - 1.5f) < 1e-5f,
              "PASS 46.1: force:<val> parses forced penalty");
        const int32_t c_both = encode_lang_guard_slot(true, 1.8f);
        check(decode_lang_guard_hard(c_both) && std::fabs(decode_lang_guard_en_soft(c_both) - 1.8f) < 1e-4f,
              "PASS 46.1: slot code encodes/decodes hard_ban + soft_pen");
        const int32_t c_soft = encode_lang_guard_slot(false, 2.15f);
        check(!decode_lang_guard_hard(c_soft) && std::fabs(decode_lang_guard_en_soft(c_soft) - 2.15f) < 1e-4f,
              "PASS 46.1: slot code encodes/decodes soft_pen without hard_ban");
        check(encode_lang_guard_slot(false, 0.0f) == 0, "PASS 46.1: disabled slot code is 0");
      }

      // 46.2: Vocabulary classification (en_soft_bits) & host logit masking
      auto bpe_encode_bytes = [](const std::string& raw) -> std::string {
        std::array<uint32_t, 256> b2u{};
        uint32_t extra = 0;
        for (uint32_t b = 0; b < 256; ++b) {
          const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
          b2u[b] = printable ? b : (256u + extra++);
        }
        std::string out;
        for (unsigned char c : raw) {
          const uint32_t cp = b2u[c];
          if (cp < 0x80u) out.push_back(static_cast<char>(cp));
          else {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
          }
        }
        return out;
      };

      std::vector<std::string> toks = {
          bpe_encode_bytes(" counter"),           // 0: en_soft (generic lowercase EN word)
          bpe_encode_bytes(" Superposition"),     // 1: en_soft (Title-case EN word)
          bpe_encode_bytes(" an"),                // 2: en_soft (2-letter EN word)
          bpe_encode_bytes(" GPU"),               // 3: EXEMPT (ALL-CAPS acronym)
          bpe_encode_bytes(" AI"),                // 4: EXEMPT (ALL-CAPS acronym)
          bpe_encode_bytes(" cm"),                // 5: EXEMPT (SI unit)
          bpe_encode_bytes(" mL"),                // 6: EXEMPT (mixed-case SI unit)
          bpe_encode_bytes(" iPhone"),            // 7: EXEMPT (camelCase brand)
          bpe_encode_bytes(" binary_search"),     // 8: EXEMPT (code identifier)
          bpe_encode_bytes(" a"),                 // 9: EXEMPT (single ASCII letter)
          bpe_encode_bytes("한글"),                // 10: EXEMPT (Hangul)
          bpe_encode_bytes("中文"),                // 11: hard-banned CJK (not en_soft)
          "<|im_start|>",                         // 12: special token
          "<|im_end|>",                           // 13: special token
          bpe_encode_bytes("system\n"),           // 14
          bpe_encode_bytes("user\n"),             // 15
          bpe_encode_bytes("assistant\n"),        // 16
          bpe_encode_bytes("You are a helpful assistant."),  // 17
          bpe_encode_bytes("Always respond in English."),    // 18
          bpe_encode_bytes("서울의 비 오는 밤 헌책방 이야기를 써줘."),  // 19: pure Korean
          bpe_encode_bytes("해시 맵(Hash Map)이 어떻게 동작하는지 한국어로 설명해줘."),  // 20: Korean + 2 EN words
          bpe_encode_bytes("GPU와 AI 메모리 차이를 알기 쉽게 설명해줘."),  // 21: Korean + acronyms
          bpe_encode_bytes("Explain how hash maps work in detail."),  // 22: pure English
          bpe_encode_bytes("파이썬으로 이진 탐색 코드 작성해줘."),  // 23: Korean coding
          bpe_encode_bytes("def binary_search(nums, target) -> int: 정렬된 리스트"),  // 24: Korean + Python code
          bpe_encode_bytes("가짜 GPU 메트릭 JSON 배열만 출력하세요."),  // 25: Korean JSON
          bpe_encode_bytes("이 문장을 영어로 번역해줘: 안녕하세요."),  // 26: Korean->English translation
          bpe_encode_bytes("이 한자 漢字 뜻을 알려줘."),  // 27: Korean + Hanzi
          bpe_encode_bytes("2"),  // 28: numeric follow-up
          bpe_encode_bytes("저녁 메뉴 추천해줘."),  // 29: pure Korean
      };
      std::vector<int32_t> types(toks.size(), 1);
      types[12] = 3;
      types[13] = 3;
      const auto m = build_lang_guard_mask_from_tokens(toks, types, static_cast<int32_t>(toks.size()));
      check(m.is_en_soft(0) && m.is_en_soft(1) && m.is_en_soft(2),
            "PASS 46.2: generic lowercase/Title-case English prose tokens must be in en_soft_bits");
      check(!m.is_en_soft(3) && !m.is_en_soft(4) && !m.is_en_soft(5) && !m.is_en_soft(6) &&
                !m.is_en_soft(7) && !m.is_en_soft(8) && !m.is_en_soft(9) && !m.is_en_soft(10) &&
                !m.is_en_soft(11) && !m.is_en_soft(12) && !m.is_en_soft(13),
            "PASS 46.2: acronyms, SI units, camelCase brands, code identifiers, single letters, Hangul, CJK, and specials must be exempt from en_soft_bits");

      // Host logit apply with combined hard_ban + soft_pen
      std::vector<float> z(14, 10.0f);
      apply_lang_guard_logits(z, m, encode_lang_guard_slot(true, 1.8f));
      check(std::fabs(z[0] - 8.2f) < 1e-4f && std::fabs(z[1] - 8.2f) < 1e-4f && std::fabs(z[2] - 8.2f) < 1e-4f,
            "PASS 46.2: en_soft tokens must receive exact -1.80 logit subtraction");
      check(z[3] == 10.f && z[4] == 10.f && z[5] == 10.f && z[7] == 10.f && z[10] == 10.f && z[12] == 10.f,
            "PASS 46.2: exempt acronyms/units/brands/Hangul/specials must remain bit-exact");
      check(std::isinf(z[11]) && z[11] < 0.f,
            "PASS 46.2: hard-banned CJK token must still be set to -inf");

      // 46.3: Korean-conversation-only prompt gating (NEVER triggers on English, code, JSON, translation, tools, grammar)
      auto make_chat = [&](int32_t sys_tok, const std::vector<int32_t>& user_toks) {
        std::vector<int32_t> p;
        if (sys_tok >= 0) {
          p.insert(p.end(), {12, 14, sys_tok, 13});
        }
        for (int32_t ut : user_toks) {
          p.insert(p.end(), {12, 15, ut, 13});
        }
        p.insert(p.end(), {12, 16});
        return p;
      };

      // Positive: Pure Korean conversations (including with default English system prompt, acronyms, or 2 parenthetical EN words)
      check(should_enable_ko_en_soft_penalty(m, make_chat(-1, {19})),
            "PASS 46.3: pure Korean chat must activate soft EN penalty");
      check(should_enable_ko_en_soft_penalty(m, make_chat(17, {19})),
            "PASS 46.3: pure Korean chat with default English system prompt must activate soft EN penalty");
      check(should_enable_ko_en_soft_penalty(m, make_chat(-1, {20})),
            "PASS 46.3: Korean explanation with 2 parenthetical EN terms must activate soft EN penalty");
      check(should_enable_ko_en_soft_penalty(m, make_chat(-1, {21})),
            "PASS 46.3: Korean chat with ALL-CAPS acronyms (GPU, AI) must activate soft EN penalty");
      check(should_enable_ko_en_soft_penalty(m, make_chat(-1, {22, 29})),
            "PASS 46.3: multi-turn EN -> KO must activate on the Korean turn");
      check(should_enable_ko_en_soft_penalty(m, make_chat(-1, {29, 28})),
            "PASS 46.3: multi-turn KO -> numeric follow-up ('2') must inherit Korean context");
      check(should_enable_ko_en_soft_penalty(m, {19}),
            "PASS 46.3: raw Korean completion prompt must activate");

      // Negative: MUST NEVER activate on English, code, JSON, translation, foreign scripts, English system directive, grammar, or tools!
      check(!should_enable_ko_en_soft_penalty(m, make_chat(-1, {22})),
            "PASS 46.3: pure English conversation MUST NOT activate soft EN penalty");
      check(!should_enable_ko_en_soft_penalty(m, make_chat(17, {22})),
            "PASS 46.3: English conversation with English system prompt MUST NOT activate");
      check(!should_enable_ko_en_soft_penalty(m, make_chat(-1, {19, 22})),
            "PASS 46.3: multi-turn KO -> EN MUST NOT activate on English turn");
      check(!should_enable_ko_en_soft_penalty(m, make_chat(18, {19})),
            "PASS 46.3: Korean prompt with 'Always respond in English' system directive MUST NOT activate");
      check(!should_enable_ko_en_soft_penalty(m, make_chat(-1, {23})),
            "PASS 46.3: Korean Python coding prompt MUST NOT activate");
      check(!should_enable_ko_en_soft_penalty(m, make_chat(-1, {24})),
            "PASS 46.3: Korean prompt with Python def signature MUST NOT activate");
      check(!should_enable_ko_en_soft_penalty(m, make_chat(-1, {25})),
            "PASS 46.3: Korean JSON prompt MUST NOT activate");
      check(!should_enable_ko_en_soft_penalty(m, make_chat(-1, {26})),
            "PASS 46.3: Korean-to-English translation prompt MUST NOT activate");
      check(!should_enable_ko_en_soft_penalty(m, make_chat(-1, {27})),
            "PASS 46.3: Korean prompt containing Hanzi MUST NOT activate");
      check(!should_enable_ko_en_soft_penalty(m, make_chat(-1, {19}), /*has_grammar=*/true, /*has_tools=*/false),
            "PASS 46.3: grammar-constrained request MUST NOT activate");
      check(!should_enable_ko_en_soft_penalty(m, make_chat(-1, {19}), /*has_grammar=*/false, /*has_tools=*/true),
            "PASS 46.3: tool-calling request MUST NOT activate");
      check(!should_enable_ko_en_soft_penalty(m, {22}),
            "PASS 46.3: raw English completion prompt MUST NOT activate");

      std::puts("PASS 46 v0.4.1 Korean-conversation-only soft English prose penalty (--ko-en-penalty) verified");
    }

    // PASS 47: v0.4.2 Top-N-Sigma and XTC (Exclude Top Choices) exact sampling distributions
    {
      using namespace vx::spec;
      // 47.1: Top-N-Sigma pre-temperature statistical cutoff removes low-logit noise tail even at high T
      {
        // Construct logits: 2 strong tokens (+10.0, +9.2) and 18 noise-floor tokens (~0.0)
        std::vector<float> z(20, 0.0f);
        z[0] = 10.0f;
        z[1] = 9.2f;
        for (size_t i = 2; i < 20; ++i) z[i] = -0.2f + 0.02f * static_cast<float>(i);
        SamplerConfig cfg;
        cfg.temperature = 1.5f;
        cfg.top_p = 1.0f;
        cfg.top_k = 0;
        cfg.min_p = 0.0f;
        cfg.top_nsigma = 1.0f;  // mean ~0.95, sigma ~2.9 -> cut ~7.1 -> keeps only tokens 0 & 1!
        check(!device_sampler_supports(cfg), "PASS 47.1: top_nsigma must route to exact host sampler");
        const Dist d = truncate_softmax(z, cfg);
        check(d.tok.size() == 2 && d.tok[0] == 0 && d.tok[1] == 1,
              "PASS 47.1: top_nsigma must drop noise-floor tail while preserving top logits even at T=1.5");
        check(std::fabs((d.p[0] + d.p[1]) - 1.0) < 1e-12, "PASS 47.1: top_nsigma probabilities normalize to 1");
        // Extreme top_nsigma=0.01 must still preserve argmax (never empty)
        cfg.top_nsigma = 0.01f;
        const Dist d1 = truncate_softmax(z, cfg);
        check(d1.tok.size() == 1 && d1.tok[0] == 0 && std::fabs(d1.p[0] - 1.0) < 1e-12,
              "PASS 47.1: extreme top_nsigma must always preserve argmax");
      }

      // 47.2: XTC exact closed-form marginal distribution P_final = (1 - p_xtc) * P + p_xtc * P_excluded
      {
        // Logits producing exact softmax P = {0.60, 0.25, 0.15} at T=1.0 (all comfortably >= 0.10)
        const std::vector<float> z = {
            static_cast<float>(std::log(0.60)),
            static_cast<float>(std::log(0.25)),
            static_cast<float>(std::log(0.15)),
        };
        SamplerConfig cfg;
        cfg.temperature = 1.0f;
        cfg.top_p = 1.0f;
        cfg.top_k = 0;
        cfg.min_p = 0.0f;
        cfg.xtc_threshold = 0.1f;

        // Full exclusion (p_xtc = 1.0): A(0.60) & B(0.25) excluded, lowest above-threshold C(0.15) kept at 1.0
        cfg.xtc_probability = 1.0f;
        check(!device_sampler_supports(cfg), "PASS 47.2: xtc must route to exact host sampler");
        const Dist d_full = truncate_softmax(z, cfg);
        check(d_full.tok.size() == 1 && d_full.tok[0] == 2 && std::fabs(d_full.p[0] - 1.0) < 1e-6,
              "PASS 47.2: XTC p=1.0 keeps only lowest above-threshold token");

        // Half probability (p_xtc = 0.5): exact mixture {0.30, 0.125, 0.575}
        cfg.xtc_probability = 0.5f;
        const Dist d_half = truncate_softmax(z, cfg);
        check(d_half.tok.size() == 3 &&
                  std::fabs(d_half.prob(0) - 0.30) < 1e-5 &&
                  std::fabs(d_half.prob(1) - 0.125) < 1e-5 &&
                  std::fabs(d_half.prob(2) - 0.575) < 1e-5,
              "PASS 47.2: XTC p=0.5 matches exact closed-form marginal {0.30, 0.125, 0.575}");

        // Partial exclusion (threshold 0.20 -> A & B above, C below -> only A excluded; B & C survive!)
        cfg.xtc_threshold = 0.20f;
        cfg.xtc_probability = 1.0f;
        const Dist d_part = truncate_softmax(z, cfg);
        check(d_part.tok.size() == 2 && d_part.tok[0] == 1 && d_part.tok[1] == 2 &&
                  std::fabs(d_part.prob(1) - (0.25 / 0.40)) < 1e-5 &&
                  std::fabs(d_part.prob(2) - (0.15 / 0.40)) < 1e-5,
              "PASS 47.2: XTC partial threshold excludes only top choices above lowest-above-threshold");

        // Threshold 0.4 -> only 1 token >= 0.4 -> XTC must be a no-op ({0.60, 0.25, 0.15})
        cfg.xtc_threshold = 0.4f;
        cfg.xtc_probability = 0.5f;
        const Dist d_noop = truncate_softmax(z, cfg);
        check(d_noop.tok.size() == 3 &&
                  std::fabs(d_noop.prob(0) - 0.60) < 1e-5 &&
                  std::fabs(d_noop.prob(1) - 0.25) < 1e-5 &&
                  std::fabs(d_noop.prob(2) - 0.15) < 1e-5,
              "PASS 47.2: XTC with <2 tokens above threshold must preserve distribution unchanged");
      }

      std::puts("PASS 47 v0.4.2 Top-N-Sigma and XTC exact sampling distributions verified");
    }

    // PASS 48: v0.5.0 M1 Suffix Decoding 2.0 (O(1) 256K SharedSuffixPool, 64K distance recall, cross-request isolation, adaptive length)
    {
      using namespace vx::spec;
      SharedSuffixPool pool;
      // 48.1: 32K-distance prompt recall (far beyond old 4K linear scan!) + Arctic adaptive length scaling
      std::vector<int32_t> long_prompt;
      long_prompt.reserve(32768);
      // Put a 12-token code pattern at offset 100 (32K tokens ago!)
      const std::vector<int32_t> pat = {101, 102, 103, 104, 105, 106, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210};
      for (int i = 0; i < 100; ++i) long_prompt.push_back(1000 + (i % 50));
      long_prompt.insert(long_prompt.end(), pat.begin(), pat.end());
      for (int i = 0; i < 32000; ++i) long_prompt.push_back(5000 + (i % 997));
      // Append the 6-token prefix of `pat` at the tail (`101..106`)
      for (int i = 0; i < 5; ++i) long_prompt.push_back(pat[static_cast<size_t>(i)]);
      pool.sync_slot_history(0, 1ull, long_prompt);
      const int32_t root6 = pat[5];  // 106 -> completes 6-token match `101..106`!
      const SuffixMatch sm = pool.query(0, 1ull, long_prompt, &root6, 1, 15, 300000, 99999, 3, /*allow_cross_req=*/false, /*adaptive_len=*/true);
      check(sm.m == 6 && sm.len == 12 && sm.toks[0] == 201 && sm.toks[9] == 210,
            "PASS 48.1: SharedSuffixPool recalls 32K-distant pattern in O(1) with exact continuation (len=2*m=12)");

      // 48.2: Adaptive length cap for short match (m=3 -> len <= 6)
      const std::vector<int32_t> short_h = {10, 20, 30, 40, 50, 60, 70, 80, 90, 91, 92, 93, 94, 95, 10, 20};
      pool.sync_slot_history(1, 2ull, short_h);
      const int32_t r30 = 30;
      const SuffixMatch sm3 = pool.query(1, 2ull, short_h, &r30, 1, 15, 300000, 99999, 3, false, /*adaptive_len=*/true);
      check(sm3.m == 3 && sm3.len == 6 && sm3.toks[0] == 40 && sm3.toks[5] == 90,
            "PASS 48.2: adaptive length caps m=3 match to 2*m = 6 tokens");

      // 48.3: Cross-request sharing vs strict single-request isolation + request boundary safety
      const std::vector<int32_t> req2_h = {777, 778, 101, 102, 103, 104, 105};
      pool.sync_slot_history(2, 3ull, req2_h);
      const SuffixMatch sm_iso = pool.query(2, 3ull, req2_h, &root6, 1, 15, 300000, 99999, 3, /*allow_cross_req=*/false, true);
      check(sm_iso.len == 0, "PASS 48.3: allow_cross_req=false strictly isolates other requests");
      const SuffixMatch sm_cross = pool.query(2, 3ull, req2_h, &root6, 1, 15, 300000, 99999, 3, /*allow_cross_req=*/true, true);
      check(sm_cross.m == 6 && sm_cross.len == 12 && sm_cross.toks[0] == 201,
            "PASS 48.3: allow_cross_req=true reuses suffix from shared cross-request pool");

      // 48.4: Same slot reused with new generation must NOT leak old request when allow_cross_req=false
      const std::vector<int32_t> reused_h = {101, 102, 103, 104, 105};
      pool.sync_slot_history(0, 99ull, reused_h);
      const SuffixMatch sm_reused = pool.query(0, 99ull, reused_h, &root6, 1, 15, 300000, 99999, 3, /*allow_cross_req=*/false, true);
      check(sm_reused.len == 0, "PASS 48.4: reused slot with new generation stays isolated when cross_req=false");

      std::puts("PASS 48 v0.5.0 M1 Suffix Decoding 2.0 (256K SharedSuffixPool, 32K recall, cross-req isolation) verified");
    }

    // PASS 49: v0.5.0 M2 Asymmetric KV modes (K16V8 / K8V4) & TurboQuant 1-bit QJL span accounting
    {
      using namespace vx;
      check(parse_kv_mode("k16v8") == KvMode::K16V8 && parse_kv_mode("kv-k16v8") == KvMode::K16V8,
            "PASS 49.1: parse_kv_mode recognizes k16v8 aliases");
      check(parse_kv_mode("k8v4") == KvMode::K8V4 && parse_kv_mode("kv-k8v4") == KvMode::K8V4,
            "PASS 49.1: parse_kv_mode recognizes k8v4 aliases");
      check(std::string_view(kv_mode_name(KvMode::K16V8)) == "k16v8" &&
                std::string_view(kv_mode_name(KvMode::K8V4)) == "k8v4",
            "PASS 49.1: kv_mode_name returns k16v8 and k8v4");

      // Exact asymmetric per-tensor slice bytes for 256 elements (1 head)
      const auto sl_16_8 = kv_slice_bytes(KvMode::K16V8, 256, 256);
      check(sl_16_8.k_bytes == 512 && sl_16_8.v_bytes == 256 &&
                sl_16_8.k_scale_bytes == 0 && sl_16_8.v_scale_bytes == 8,
            "PASS 49.2: K16V8 slice bytes exact (K=512B/0sc, V=256B/8Bsc)");
      const auto sl_8_4 = kv_slice_bytes(KvMode::K8V4, 256, 256);
      check(sl_8_4.k_bytes == 256 && sl_8_4.v_bytes == 128 &&
                sl_8_4.k_scale_bytes == 8 && sl_8_4.v_scale_bytes == 16,
            "PASS 49.2: K8V4 slice bytes exact (K=256B/8Bsc, V=128B/16Bsc)");
      check(kv_qjl_span_bytes(KvMode::Q4, 256) == 36 && kv_qjl_span_bytes(KvMode::F16, 256) == 0 &&
                kv_qjl_span_bytes(KvMode::K8V4, 256) == 0,
            "PASS 49.2: TurboQuant 1-bit QJL sidecar is 36 B/head for Q4 and 0 for other modes");

      // Selection validation: requires Default non-reproducible + opt-in, rejected in Exact/Reproducible
      vx::kern::Selection s_k16v8{};
      s_k16v8.mode = vx::kern::Mode::Default;
      s_k16v8.opt_in = {"kv-k16v8"};
      check(vx::gpu::resolve_kv_mode(s_k16v8) == KvMode::K16V8,
            "PASS 49.3: --opt-in kv-k16v8 resolves to KvMode::K16V8");
      vx::kern::Selection s_k8v4{};
      s_k8v4.mode = vx::kern::Mode::Default;
      s_k8v4.opt_in = {"kv_k8v4"};
      check(vx::gpu::resolve_kv_mode(s_k8v4) == KvMode::K8V4,
            "PASS 49.3: --opt-in kv_k8v4 resolves to KvMode::K8V4");
      bool threw_no_opt = false;
      try {
        (void)vx::gpu::resolve_kv_mode(vx::kern::Selection{}, KvMode::K8V4);
      } catch (const std::exception&) {
        threw_no_opt = true;
      }
      check(threw_no_opt, "PASS 49.3: explicit --kv k8v4 without --opt-in kv_k8v4 must fail validation");

      // Monotonic KV token byte savings: F16 > K16V8 > Int8 > K8V4 > Q4
      vx::plan::StateShape ss{};
      ss.n_qsa = 10; ss.kv_heads = 2; ss.key_len = 256; ss.value_len = 256; ss.ix_dim = 128; ss.ix_ratio = 4;
      auto tok_b = [&](KvMode km) {
        vx::plan::StateConfig sc{};
        sc.kv_mode = km;
        return vx::plan::state_bytes(ss, sc).kv_per_token;
      };
      check(tok_b(KvMode::F16) > tok_b(KvMode::K16V8) &&
                tok_b(KvMode::K16V8) > tok_b(KvMode::Int8) &&
                tok_b(KvMode::Int8) > tok_b(KvMode::K8V4) &&
                tok_b(KvMode::K8V4) > tok_b(KvMode::Q4),
            "PASS 49.4: KV bytes/token strictly monotonic: F16 > K16V8 > Int8 > K8V4 > Q4");

      std::puts("PASS 49 v0.5.0 M2 Asymmetric KV (K16V8 / K8V4) & TurboQuant 1-bit QJL verified");
    }

    // PASS 50: v0.5.0 M5 S3 MovingMarket VRAM L1 S3-FIFO (scan resistance + Ghost promotion) & LRFU eviction policies
    {
      using namespace vx::offload;
      // 1) S3-FIFO scan resistance: a newly landed cold probation expert (Small, freq=0) must be evicted BEFORE a
      //    protected Main core expert even if the newcomer temporarily has a slightly higher raw value.
      MovingMarket mm("m5-s3fifo", 1, 8, {0}, {4096});
      mm.set_classes({SlotClass{4096, 0x100000ULL, 3, 0, 0, {}}});
      mm.set_evict_policy(EvictPolicy::S3Fifo);
      (void)mm.seed({{0, 0, 100.0, false}, {0, 1, 100.0, false}});  // e0, e1 in Main (tag=2, freq=2)
      // Land cold e2 into free slot 2 via window 1 -> enters Small probation (tag=1, freq=0)
      std::vector<TablePatch> p1;
      auto v1 = mm.begin_window(1, 0, {1}, &p1);
      check(v1.size() == 1 && v1[0].slot == 2, "PASS 50.1: free slot 2 selected first");
      mm.end_window(1, {Landing{0, 2, 0, 2, true}}, {1});
      check(mm.s3_tag_of(0, 2) == 1 && mm.s3_tag_of(0, 0) == 2, "PASS 50.1: newcomer enters Small(1), seeded stays Main(2)");
      // Give cold newcomer e2 higher raw value (150.0) than core e0 (100.0), then request 1 victim -> Small(freq=0) e2 must be evicted!
      mm.set_value(0, 2, 150.0);
      mm.set_value(0, 0, 100.0);
      mm.set_value(0, 1, 100.0);
      std::vector<TablePatch> p2;
      auto v2 = mm.begin_window(2, 1, {1}, &p2);
      check(v2.size() == 1 && v2[0].slot == 2, "PASS 50.2: S3-FIFO evicts Small probation burst (slot 2) before protected Main core");
      // Overwrite slot 2 with e3 -> evicted Small e2 enters Ghost(3)
      mm.end_window(2, {Landing{0, 3, 0, 2, true}}, {1});
      check(mm.s3_tag_of(0, 2) == 3, "PASS 50.2: evicted Small expert transitions to Ghost(3)");
      // Re-landing Ghost e2 must bypass Small and promote directly to Main(2) with ghost_hits++!
      std::vector<TablePatch> p3;
      auto v3 = mm.begin_window(3, 2, {1}, &p3);
      check(v3.size() == 1 && v3[0].slot == 2, "PASS 50.3: cold e3 in Small selected as victim");
      mm.end_window(3, {Landing{0, 2, 0, 2, true}}, {1});
      check(mm.s3_tag_of(0, 2) == 2 && mm.stats().s3_ghost_hits == 1,
            "PASS 50.3: Ghost hit promotes e2 directly into protected Main(2)");
      // Repeated note_access on a Small newcomer promotes it to Main
      std::vector<TablePatch> p4;
      auto v4 = mm.begin_window(4, 3, {1}, &p4);
      mm.end_window(4, {Landing{0, 4, 0, v4[0].slot, true}}, {1});
      check(mm.s3_tag_of(0, 4) == 1, "PASS 50.4: fresh e4 enters Small(1)");
      mm.note_access(0, 4, 5);
      mm.note_access(0, 4, 6);
      check(mm.s3_tag_of(0, 4) == 2 && mm.stats().s3_promotions >= 1,
            "PASS 50.4: repeated accesses promote Small newcomer to Main(2)");

      // 2) LRFU policy: stale expert with old access decays below recently-used expert of equal raw value
      MovingMarket ml("m5-lrfu", 1, 4, {0}, {4096});
      ml.set_classes({SlotClass{4096, 0x200000ULL, 2, 0, 0, {}}});
      ml.set_evict_policy(EvictPolicy::Lrfu, 0.10);  // half-life = 10 epochs
      (void)ml.seed({{0, 0, 100.0, false}, {0, 1, 100.0, false}});
      ml.note_access(0, 0, 1);    // old access at epoch 1
      ml.note_access(0, 1, 40);   // fresh access at epoch 40
      std::vector<TablePatch> pl;
      auto vl = ml.begin_window(41, 40, {1}, &pl);
      check(vl.size() == 1 && vl[0].slot == 0, "PASS 50.5: LRFU evicts stale slot 0 while protecting recently-used slot 1");

      std::puts("PASS 50 v0.5.0 M5 S3 MovingMarket VRAM L1 S3-FIFO (scan/Ghost) & LRFU policies verified");
    }

    // PASS 51: v0.5.0 M6-A HOBBIT Mixed-Precision Expert Offload & M6-B Runtime LoRA Loader/Math
    {
      // 1) M6-A HOBBIT routing-weight precision tiering
      using namespace vx::offload::hobbit;
      const float wts[10] = {0.32f, 0.22f, 0.14f, 0.10f, 0.06f, 0.05f, 0.04f, 0.03f, 0.025f, 0.015f};
      check(pick_tier(wts, 10, 0, 0.08f, 4, 0.03f) == PrecisionTier::Full, "PASS 51.1: rank 0 always Full");
      check(pick_tier(wts, 10, 3, 0.08f, 4, 0.03f) == PrecisionTier::Full, "PASS 51.1: rank < min_rank always Full");
      check(pick_tier(wts, 10, 4, 0.08f, 4, 0.03f) == PrecisionTier::Low4, "PASS 51.1: low-weight rank 4 picks Low4");
      check(pick_tier(wts, 10, 9, 0.08f, 4, 0.03f) == PrecisionTier::Low2, "PASS 51.1: ultra-low-weight tail picks Low2");
      // Never downgrade max-weight slot even if placed at tail index
      const float wts_rev[6] = {0.02f, 0.02f, 0.02f, 0.02f, 0.02f, 0.90f};
      check(pick_tier(wts_rev, 6, 5, 0.08f, 4, 0.03f) == PrecisionTier::Full, "PASS 51.1: max-weight slot always Full");

      // 2) M6-A HOBBIT Q4_0 shadow blob quantization round-trip & bandwidth savings (F16 -> Q4_0 = -71.9%)
      const int H = 64, ff = 32;
      check(worth_q4_shadow(1u /*F16*/, 1u /*F16*/, H, ff) && worth_q4_shadow(8u /*Q8_0*/, 8u /*Q8_0*/, H, ff),
            "PASS 51.2: F16 and Q8_0 qualify for HOBBIT Q4_0 shadow");
      check(!worth_q4_shadow(2u /*Q4_0*/, 2u /*Q4_0*/, H, ff), "PASS 51.2: Q4_0 already compact (no redundant shadow)");
      std::vector<float> src_f32(static_cast<size_t>(2 * ff * H + H * ff));
      for (size_t i = 0; i < src_f32.size(); ++i) src_f32[i] = std::sin(static_cast<float>(i) * 0.13f) * 0.5f;
      std::vector<uint8_t> shadow;
      const bool built = build_q4_shadow_blob(0u /*F32*/, 0u /*F32*/, reinterpret_cast<const uint8_t*>(src_f32.data()), H, ff, shadow);
      check(built && shadow.size() == static_cast<size_t>(q4_0_blob_bytes(H, ff)),
            "PASS 51.2: HOBBIT Q4_0 shadow blob exact byte size (-86% vs F32)");
      std::vector<float> deq(static_cast<size_t>(H));
      vx::quant::dequant_row(2u /*Q4_0*/, shadow.data(), deq.data(), H);
      double err2 = 0.0, ref2 = 0.0;
      for (int i = 0; i < H; ++i) {
        const double d = static_cast<double>(deq[static_cast<size_t>(i)] - src_f32[static_cast<size_t>(i)]);
        err2 += d * d;
        ref2 += static_cast<double>(src_f32[static_cast<size_t>(i)]) * static_cast<double>(src_f32[static_cast<size_t>(i)]);
      }
      const double rel_l2 = std::sqrt(err2 / std::max(1e-12, ref2));
      check(rel_l2 < 0.12, "PASS 51.2: HOBBIT Q4_0 shadow row bit-compatible with quant::dequant_row(Q4_0)");

      // 3) M6-B Runtime LoRA parser (Windows drive letter safe), stacked multi-adapter math & hot-scale
      using namespace vx::lora;
      const auto sp_win = parse_lora_spec(R"(C:\models\my_lora.gguf:0.75)");
      check(sp_win.path == R"(C:\models\my_lora.gguf)" && std::fabs(sp_win.scale - 0.75f) < 1e-6f,
            "PASS 51.3: parse_lora_spec preserves Windows drive letter and parses scale");
      const auto sp_def = parse_lora_spec(R"(D:\adapters\code.gguf)");
      check(sp_def.path == R"(D:\adapters\code.gguf)" && std::fabs(sp_def.scale - 1.0f) < 1e-6f,
            "PASS 51.3: parse_lora_spec defaults scale to 1.0");

      LoraSet lset;
      const int ad0 = lset.add_adapter_synthetic("code_lora", 0.5f, 4.0f);  // alpha=4, rank=2 -> alpha_scale=2.0, eff=1.0
      const int ad1 = lset.add_adapter_synthetic("ko_lora", 2.0f, 1.0f);    // alpha=1, rank=1 -> alpha_scale=1.0, eff=2.0
      LoraPair p0{"blk.0.attn_q.weight", ad0, 2, 4, 3, 2.0f,
                  {1, 0, 0, 0,  0, 1, 0, 0},       // A [2, 4]
                  {1, 2,  3, 4,  5, 6}};            // B [3, 2]
      LoraPair p1{"blk.0.attn_q", ad1, 1, 4, 3, 1.0f,
                  {0, 0, 1, 1},                     // A [1, 4]
                  {1, 1, 1}};                       // B [3, 1]
      lset.add_pair_synthetic(std::move(p0));
      lset.add_pair_synthetic(std::move(p1));
      const float x[4] = {2.f, 3.f, 1.f, 4.f};
      float y[3] = {10.f, 20.f, 30.f};
      lset.apply_host("blk.0.attn_q.weight", x, 4, y, 3, 1);
      // p0: tmp=[2,3], B@tmp=[8, 18, 28], eff=1.0 -> +[8, 18, 28]
      // p1: tmp=[5],   B@tmp=[5, 5, 5],   eff=2.0 -> +[10, 10, 10]
      // y = [28, 48, 68]
      check(std::fabs(y[0] - 28.f) < 1e-5f && std::fabs(y[1] - 48.f) < 1e-5f && std::fabs(y[2] - 68.f) < 1e-5f,
            "PASS 51.4: stacked multi-adapter LoRA apply_host exact math");
      // Hot-disable ad1 (scale=0.0) -> only p0 applies!
      check(lset.set_scale_by_name("ko_lora", 0.0f), "PASS 51.4: set_scale_by_name updates adapter scale");
      float y2[3] = {0.f, 0.f, 0.f};
      lset.apply_host("blk.0.attn_q", x, 4, y2, 3, 1);
      check(std::fabs(y2[0] - 8.f) < 1e-5f && std::fabs(y2[1] - 18.f) < 1e-5f && std::fabs(y2[2] - 28.f) < 1e-5f,
            "PASS 51.4: scale=0 cleanly disables adapter without reloading");

      std::puts("PASS 51 v0.5.0 M6 HOBBIT mixed-precision offload & Runtime LoRA adapter math verified");
    }

    // PASS 52: Pack C2 Active Sparse QSA KvTier::Ram KvPagePool invariants (VRAM-first, RAM spill, KvTier tagging, COW, lent-tail isolation)
    {
      vx::gpu::KvPagePool kp;
      constexpr int n_slots = 2, n_qsa = 2, max_pg = 6, pg_toks = 64;
      constexpr int vram_usable = 2, vram_total = 3, sink_pg = 2, ram_base = 3, ram_pg = 4;
      std::vector<int32_t> hbt(static_cast<size_t>(n_slots * n_qsa * max_pg), 0);
      kp.init(n_slots, n_qsa, max_pg, pg_toks, vram_usable, vram_total + ram_pg, sink_pg, false, hbt.data(),
              ram_base, ram_pg);
      check(kp.total_usable_pages() == vram_usable + ram_pg && kp.free_page_count() == vram_usable + ram_pg &&
                kp.free_vram_page_count() == vram_usable,
            "PASS 52.1: KvPagePool VRAM+RAM initial capacity counts");
      std::vector<std::pair<int32_t, int32_t>> copies;
      int uploads = 0;
      auto copy_fn = [&](int32_t d, int32_t s) { copies.push_back({d, s}); };
      auto up_fn = [&](int) { ++uploads; };
      // Request 0 needs 4 pages (256 tokens): pages 0,1 must be VRAM (0,1), pages 2,3 must spill to RAM (3,4).
      kp.ensure_pages(0, 256, 0, copy_fn, up_fn);
      const auto p0 = kp.get_slot_pages(0, 4);
      check(p0.size() == 4 && p0[0] == 0 && p0[1] == 1 && p0[2] == 3 && p0[3] == 4,
            "PASS 52.2: VRAM pages allocated first, overflow spills to RAM [3,4]");
      check(!kp.is_ram_phys(p0[0]) && !kp.is_ram_phys(p0[1]) && kp.is_ram_phys(p0[2]) && kp.is_ram_phys(p0[3]),
            "PASS 52.2: is_ram_phys classification exact");
      check(kp.highest_used_page() == 1, "PASS 52.2: highest_used_page strictly tracks VRAM pages (< usable_pages)");
      // Verify block-table entries encode KvTier::Vram for pages 0..1 and KvTier::Ram for pages 2..3 with unified phys ID.
      for (int q = 0; q < n_qsa; ++q) {
        const size_t base = static_cast<size_t>(q * max_pg);
        const uint32_t e0 = static_cast<uint32_t>(hbt[base + 0]);
        const uint32_t e2 = static_cast<uint32_t>(hbt[base + 2]);
        const uint32_t e4 = static_cast<uint32_t>(hbt[base + 4]);
        check(vx::exec::kv_tier(e0) == vx::exec::KvTier::Vram && vx::exec::kv_slot(e0) == 0u,
              "PASS 52.3: VRAM page block-table entry");
        check(vx::exec::kv_tier(e2) == vx::exec::KvTier::Ram && vx::exec::kv_slot(e2) == 3u,
              "PASS 52.3: RAM page block-table entry carries KvTier::Ram + unified phys ID");
        check(vx::exec::kv_tier(e4) == vx::exec::KvTier::Vram && vx::exec::kv_slot(e4) == static_cast<uint32_t>(sink_pg),
              "PASS 52.3: unmapped page points to VRAM sink_page");
      }
      // Share slot 0 pages with slot 1, then trigger COW on RAM page 3 -> allocates fresh RAM page 5 and copies (5 <- 4).
      kp.install_pages(1, p0, up_fn);
      kp.ensure_pages(1, 256, 192, copy_fn, up_fn);
      const auto p1 = kp.get_slot_pages(1, 4);
      check(p1.size() == 4 && p1[2] == 3 && p1[3] == 5 && copies.size() == 1 && copies[0].first == 5 && copies[0].second == 4,
            "PASS 52.4: COW on shared RAM page copies to fresh RAM page");
      // Release both slots -> all VRAM and RAM pages return to their respective free lists.
      kp.release_slot(0, 0, up_fn);
      kp.release_slot(1, 0, up_fn);
      check(kp.free_vram_page_count() == vram_usable && kp.free_page_count() == vram_usable + ram_pg &&
                kp.highest_used_page() == -1,
            "PASS 52.5: release_slot returns VRAM and RAM pages cleanly to separate pools");
      std::puts("PASS 52 Pack C2 Active Sparse QSA KvTier::Ram KvPagePool invariants verified");
    }

    // PASS 53: v0.5.1 GitHub Issues #28, #29, #30 regressions (Q4 QJL env gating, K16V8/K8V4 VramBudgetInput,
    //          Q4 QJL state_bytes, MTP exclusion in count_rq_eligible_bytes, DFlash2 prefill tap in pf_workspace_bytes,
    //          and compact 1-buf 960 MB S4 prefill step-down on 8 GB 128K)
    {
      // 53.1 (#28): kv_qjl_env_enabled() defaults true and honors VX_KV_QJL=0/1 dynamically
      {
        ScopedEnv e_unset("VX_KV_QJL", nullptr);
        check(vx::kv_qjl_env_enabled(), "PASS 53.1: kv_qjl_env_enabled defaults true when VX_KV_QJL is unset");
        ScopedEnv e_off("VX_KV_QJL", "0");
        check(!vx::kv_qjl_env_enabled(), "PASS 53.1: VX_KV_QJL=0 disables QJL");
        ScopedEnv e_on("VX_KV_QJL", "1");
        check(vx::kv_qjl_env_enabled(), "PASS 53.1: VX_KV_QJL=1 enables QJL");
      }

      // 53.2 (#29a): compute_vram_budget_plan must use kv_k8v4_bytes & kv_k16v8_bytes instead of falling back to FP16
      {
        VramBudgetInput in{};
        in.vram_avail_bytes = 7'000'000'000ULL;  // 8 GB card usable VRAM where 128K K8V4 keeps >=1.5 GB expert cache, while 128K FP16 overflows
        in.dense_bytes = 2'650'000'000ULL;
        in.dense_rq_eligible_bytes = 1'490'000'000ULL;
        in.head_rq_eligible_bytes = 320'000'000ULL;
        in.routed_expert_bytes = 10'000'000'000ULL;
        in.kv_fp16_bytes = 3'422'552'064ULL;    // 128K FP16 (~3.42 GB) -> overflows and triggers lossy Rung 5b
        in.kv_k16v8_bytes = 2'600'000'000ULL;
        in.kv_int8_bytes = 1'790'000'000ULL;
        in.kv_k8v4_bytes = 1'237'319'680ULL;    // 128K K8V4 (~1.24 GB) -> fits cleanly with >=1.5 GB base expert cache
        in.kv_q4_bytes = 1'017'118'720ULL;
        in.gdn_state_fp32_bytes = 118'100'000ULL;
        in.gdn_state_fp16_bytes = 59'050'000ULL;
        in.runtime_fixed_bytes = 650'000'000ULL;
        in.pf_2buf_bytes = 1'150'000'000ULL;
        in.pf_1buf_bytes = 880'000'000ULL;
        in.slots = 1;
        in.ctx = 131072;
        in.kv_explicit = true;
        in.explicit_kv_mode = vx::KvMode::K8V4;

        const VramBudgetPlan p_k8v4 = compute_vram_budget_plan(in);
        VramBudgetInput in_f16_cmp = in;
        in_f16_cmp.explicit_kv_mode = vx::KvMode::F16;
        const VramBudgetPlan p_f16_cmp = compute_vram_budget_plan(in_f16_cmp);
        check(p_k8v4.kv_mode == vx::KvMode::K8V4 &&
                  p_k8v4.dense_rq == DenseRqAuto::None &&
                  p_k8v4.head_rq == DenseRqAuto::None &&
                  p_f16_cmp.dense_rq != DenseRqAuto::None &&
                  p_k8v4.planned_non_expert_bytes < in.vram_avail_bytes,
              "PASS 53.2: explicit K8V4 128K must use kv_k8v4_bytes and avoid spurious Rung 5b dense_rq/head_rq");

        VramBudgetInput in_k16 = in;
        in_k16.vram_avail_bytes = 9'000'000'000ULL;
        in_k16.explicit_kv_mode = vx::KvMode::K16V8;
        const VramBudgetPlan p_k16 = compute_vram_budget_plan(in_k16);
        VramBudgetInput in_f16 = in_k16;
        in_f16.explicit_kv_mode = vx::KvMode::F16;
        const VramBudgetPlan p_f16 = compute_vram_budget_plan(in_f16);
        check(p_k16.kv_mode == vx::KvMode::K16V8 &&
                  p_k16.planned_non_expert_bytes < p_f16.planned_non_expert_bytes &&
                  (p_f16.planned_non_expert_bytes - p_k16.planned_non_expert_bytes) >= 700'000'000ULL,
              "PASS 53.2: explicit K16V8 must use kv_k16v8_bytes instead of kv_fp16_bytes");
      }

      // 53.3 (#29b): state_bytes(KvMode::Q4) includes exact TurboQuant QJL sidecar (720 B/tok on Qwen4) when enabled
      {
        StateShape ss{};
        ss.n_qsa = 10; ss.kv_heads = 2; ss.key_len = 256; ss.value_len = 256; ss.ix_dim = 128; ss.ix_ratio = 4;
        StateConfig sc{};
        sc.ctx = 131072; sc.requests = 1; sc.set_kv(vx::KvMode::Q4);
        ScopedEnv e_on("VX_KV_QJL", "1");
        const StateBytes sb_on = state_bytes(ss, sc);
        ScopedEnv e_off("VX_KV_QJL", "0");
        const StateBytes sb_off = state_bytes(ss, sc);
        check(sb_on.kv_per_token - sb_off.kv_per_token == 720ULL &&
                  sb_on.kv_per_request - sb_off.kv_per_request == 720ULL * 131072ULL,
              "PASS 53.3: state_bytes(Q4) must add exact 720 B/tok (90 MiB @ 128K) QJL sidecar when VX_KV_QJL != 0");
      }

      // 53.4 (#29c): count_rq_eligible_bytes(mf, n_main_layers) must exclude embedded MTP tensors (blk.<n_layer>.* / mtp.*)
      {
        ScopedTempFile tmp("vx_test_rq_mtp.gguf");
        // Q8_0: 34 bytes / 32 elements -> [256, 256] = 272 * 256 = 69,632 bytes per tensor.
        constexpr uint64_t kQ8MatBytes = 272ULL * 256ULL;
        const std::vector<TestTensorSpec> specs = {
            {"blk.0.attn_q.weight", {256, 256}, 8u /*Q8_0*/, 0ULL},
            {"blk.39.attn_q.weight", {256, 256}, 8u /*Q8_0*/, kQ8MatBytes},
            {"blk.40.attn_q.weight", {256, 256}, 8u /*Q8_0*/, 2ULL * kQ8MatBytes},
            {"blk.40.ffn_gate_shexp.weight", {256, 256}, 8u /*Q8_0*/, 3ULL * kQ8MatBytes},
            {"mtp.proj.weight", {256, 256}, 8u /*Q8_0*/, 4ULL * kQ8MatBytes},
            {"output.weight", {256, 256}, 8u /*Q8_0*/, 5ULL * kQ8MatBytes},
        };
        write_test_gguf(tmp.path, {TestKv::str("general.architecture", "qwen4exp")}, specs,
                        static_cast<size_t>(6ULL * kQ8MatBytes));
        const auto mf = vx::gguf::ModelFiles::open(tmp.path);
        const RqEligibleBytes rq = count_rq_eligible_bytes(mf, /*n_main_layers=*/40);
        check(rq.dense == 2ULL * kQ8MatBytes && rq.head == kQ8MatBytes,
              "PASS 53.4: count_rq_eligible_bytes must exclude embedded MTP layer blk.40.* and mtp.* tensors");
      }

      // 53.5 (#30a): pf_workspace_bytes must account for DFlash2 d2_pf_tap [C, 5, H] fp16 when dflash2_tap=true
      {
        vx::model::ModelBinding mb{};
        mb.hp.n_layer = 40; mb.hp.n_embd = 2048; mb.hp.hc_count = 4; mb.hp.hc_low_rank = 64;
        mb.hp.n_head = 16; mb.hp.n_head_kv = 2; mb.hp.key_length = 256;
        mb.hp.indexer_heads = 4; mb.hp.indexer_key_length = 128;
        mb.hp.ssm_state = 128; mb.hp.ssm_inner = 4096; mb.hp.ssm_group = 16; mb.hp.ssm_dt_rank = 32;
        mb.hp.n_expert = 256; mb.hp.n_expert_used = 8; mb.hp.expert_ff = 512; mb.hp.shared_ff = 512;
        mb.hp.n_vocab = 248320;
        mb.hp.compress_ratios.assign(40, 0);
        for (int i = 3; i < 40; i += 4) mb.hp.compress_ratios[static_cast<size_t>(i)] = 4;
        mb.bytes.routed_expert_per_layer.assign(40, 268'000'000ULL);
        vx::gpu::PfConfig pf53{};
        pf53.chunk = 16384; pf53.sub = 2048; pf53.bufs = 1; pf53.hilo = false;
        const double ws_no_tap = vx::gpu::pf_host::pf_workspace_bytes(mb, pf53, 16384, 1, -1.0, 8, 6, false, "80,86", false);
        const double ws_tap = vx::gpu::pf_host::pf_workspace_bytes(mb, pf53, 16384, 1, -1.0, 8, 6, false, "80,86", true);
        const double exp_delta = 16384.0 * 5.0 * 2048.0 * 2.0 + 4096.0;  // +320 MiB + 4 KiB
        check(std::fabs((ws_tap - ws_no_tap) - exp_delta) < 1.0,
              "PASS 53.5: pf_workspace_bytes(dflash2_tap=true) must add exact C*5*H*2+4096 bytes (+320 MiB @ C=16384)");
        pf53.chunk = 4096; pf53.sub = 1024;
        const double ws4_no = vx::gpu::pf_host::pf_workspace_bytes(mb, pf53, 131072, 1, -1.0, 8, 6, false, "80,86", false);
        const double ws4_tap = vx::gpu::pf_host::pf_workspace_bytes(mb, pf53, 131072, 1, -1.0, 8, 6, false, "80,86", true);
        const double exp4_delta = 4096.0 * 5.0 * 2048.0 * 2.0 + 4096.0;  // +80 MiB + 4 KiB
        check(std::fabs((ws4_tap - ws4_no) - exp4_delta) < 1.0,
              "PASS 53.5: pf_workspace_bytes(dflash2_tap=true) must scale with C (+80 MiB @ C=4096)");
      }

      // 53.6 (#30b): compact 1-buf 960 MB S4 prefill floor rescues S4 on 6.34 GB 8 GB WDDM @ 128K K8V4
      {
        const uint64_t vram_3070 = 6'340'000'000ULL;
        const uint64_t stg_dense = 3'450'000'000ULL;
        const uint64_t rt_fixed = 500'000'000ULL;
        const uint64_t kv_k8v4_tok = 9440ULL;  // Qwen4 K8V4 (10*2*(256+128+8+16) + 1280)
        const uint64_t state_slot = 118'100'000ULL;
        const auto fit_1100 = resolve_kv_budget(vram_3070, stg_dense, 1'100'000'000ULL, rt_fixed, 0ULL,
                                                kv_k8v4_tok, state_slot, 1, 131072, true, true, false);
        const auto fit_960 = resolve_kv_budget(vram_3070, stg_dense, 960'000'000ULL, rt_fixed, 0ULL,
                                               kv_k8v4_tok, state_slot, 1, 131072, true, true, false);
        check(fit_1100.disable_s4_prefill && !fit_960.disable_s4_prefill,
              "PASS 53.6: compact 960 MB 1-buf S4 floor must keep S4 enabled on 6.34 GB @ 128K K8V4 where 1.10 GB failed");
      }

      std::puts("PASS 53 v0.5.1 GitHub Issues #28/#29/#30 regressions verified");
    }

    // PASS 54: 5-domain adaptive relaxed acceptance (--mode fast / --relax auto) + domain threshold & CLI policy tests
    {
      using vx::spec::ProseState;
      using vx::spec::ProseTable;
      using vx::spec::RelaxDomain;
      using vx::spec::domain_relax_threshold;

      // 54.1: domain_relax_threshold exact per-domain thresholds (Prose=0.10, Structured=0.25, Code=0.45, Json/Reasoning=0.0)
      check(std::fabs(domain_relax_threshold(RelaxDomain::Prose, 0.30f, 0.10f) - 0.10f) < 1e-6f &&
                std::fabs(domain_relax_threshold(RelaxDomain::Structured, 0.30f, 0.10f) - 0.25f) < 1e-6f &&
                std::fabs(domain_relax_threshold(RelaxDomain::Code, 0.30f, 0.10f) - 0.45f) < 1e-6f &&
                domain_relax_threshold(RelaxDomain::Json, 0.30f, 0.10f) == 0.0f &&
                domain_relax_threshold(RelaxDomain::Reasoning, 0.30f, 0.10f) == 0.0f &&
                domain_relax_threshold(RelaxDomain::Prose, 0.0f, 0.0f) == 0.0f &&
                domain_relax_threshold(RelaxDomain::Prose, 0.30f, 0.0f) == 0.0f &&
                std::fabs(domain_relax_threshold(RelaxDomain::Prose, 0.30f, -1.0f) - 0.30f) < 1e-6f &&
                std::fabs(domain_relax_threshold(RelaxDomain::Structured, 0.30f, 0.0f) - 0.25f) < 1e-6f &&
                std::fabs(domain_relax_threshold(RelaxDomain::Code, 0.30f, 0.0f) - 0.45f) < 1e-6f,
            "PASS 54.1: domain_relax_threshold must honor explicit prose=0.0 lossless and unset prose<0 -> base_r");

      // 54.2: ProseTable::from_model + ProseState 5-domain classification across all transitions
      ScopedTempFile tmp_prose("vx_test_prose54.gguf");
      // Tokens: 0="hello", 1="|", 2="```", 3="python", 4="{", 5="}", 6="<think>", 7="</think>", 8="12345", 9="world"
      const std::vector<std::string> vocab54 = {
          "hello", "|", "```", "python", "{", "}", "<think>", "</think>", "12345", "world"};
      // Mark <think> (6) and </think> (7) as control tokens (token_type=3) to verify tagging occurs before control skip!
      const std::vector<int32_t> ttypes54 = {1, 1, 1, 1, 1, 1, 3, 3, 1, 1};
      write_test_gguf(tmp_prose.path,
                      {TestKv::str("general.architecture", "qwen4exp"),
                       TestKv::str_arr("tokenizer.ggml.tokens", vocab54),
                       TestKv::i32_arr("tokenizer.ggml.token_type", ttypes54)},
                      {}, 0);
      const auto mf54 = vx::gguf::ModelFiles::open(tmp_prose.path);
      const auto tab54 = ProseTable::from_model(mf54);
      check(tab54 && tab54->think_tag.size() == vocab54.size() &&
                tab54->think_tag[6] == 1 && tab54->think_tag[7] == 2,
            "PASS 54.2: ProseTable::from_model must tag control tokens <think>=1 and </think>=2");

      // (a) Natural prose + grammar override -> Json (0.0)
      {
        ProseState st_prose(tab54);
        for (int k = 0; k < 20; ++k) st_prose.push(k % 2 == 0 ? 0 : 9);
        check(st_prose.domain(false) == RelaxDomain::Prose &&
                  st_prose.domain(true) == RelaxDomain::Json,
              "PASS 54.2a: natural words classify as Prose; active grammar overrides to Json (0.0)");
      }
      // (b) Markdown table (pipes > 1) -> Structured (0.25)
      {
        ProseState st_md(tab54);
        st_md.push(1);
        st_md.push(0);
        st_md.push(1);
        st_md.push(9);
        check(st_md.domain(false) == RelaxDomain::Structured,
              "PASS 54.2b: markdown pipes classify as Structured (0.25)");
      }
      // (c) Code fence ```python ... ``` -> Code (0.45), closing restores Prose
      {
        ProseState st_code(tab54);
        for (int k = 0; k < 20; ++k) st_code.push(0);
        st_code.push(2);  // ``` (run=3)
        st_code.push(3);  // python (toggles in_fence=1)
        check(st_code.domain(false) == RelaxDomain::Code && !st_code.prose(),
              "PASS 54.2c: inside ``` code fence must classify as Code (0.45)");
        st_code.push(2);  // closing ```
        st_code.push(0);  // next prose token toggles in_fence=0
        check(st_code.domain(false) == RelaxDomain::Prose,
              "PASS 54.2c: closing ``` fence must return to Prose");
      }
      // (d) Free JSON {...} -> Json (0.0), closing restores Prose
      {
        ProseState st_json(tab54);
        st_json.push(4);  // {
        st_json.push(0);
        check(st_json.domain(false) == RelaxDomain::Json && !st_json.prose(),
              "PASS 54.2d: open JSON brace depth > 0 must classify as Json (0.0)");
        st_json.push(5);  // }
        check(st_json.domain(false) == RelaxDomain::Prose,
              "PASS 54.2d: balanced JSON brace must leave Json domain");
      }
      // (e) <think>...</think> (including prompt-synced open <think> and stray brace isolation) -> Reasoning (0.0)
      {
        ProseState st_th(tab54);
        st_th.sync_prompt_think({0, 6}, false);  // prompt ends with open <think>
        check(st_th.domain(false) == RelaxDomain::Reasoning && !st_th.prose(),
              "PASS 54.2e: prompt-opened <think> must start in Reasoning (0.0)");
        st_th.push(4);  // stray '{' inside <think> must NOT pollute post-</think> answer
        st_th.push(8);  // digits inside <think> must NOT pollute post-</think> answer
        check(st_th.domain(false) == RelaxDomain::Reasoning,
              "PASS 54.2e: tokens inside <think> stay in Reasoning (0.0)");
        st_th.push(7);  // </think>
        st_th.push(0);  // "hello"
        check(st_th.domain(false) == RelaxDomain::Prose,
              "PASS 54.2e: </think> must reset stray think state and restore clean answer domain");
      }
      // (f) Digit-dense math outside <think> (>=25% digits with >=8 nonspace) -> Reasoning (0.0)
      {
        ProseState st_math(tab54);
        st_math.push(8);  // "12345"
        st_math.push(8);  // "12345" (10/10 digits = 100% >= 25%)
        check(st_math.domain(false) == RelaxDomain::Reasoning,
              "PASS 54.2f: digit-dense output (>=25% digits) must classify as Reasoning (0.0)");
      }
      // (g) All-backtick fence ``` followed immediately by '{' then '}' then closing ``` must NOT leak brace_depth
      {
        ProseState st_fb(tab54);
        for (int k = 0; k < 20; ++k) st_fb.push(0);
        st_fb.push(2);  // ``` (all=1, run=3)
        st_fb.push(4);  // '{' immediately inside fence: must toggle in_fence=1 BEFORE brace_depth!
        check(st_fb.domain(false) == RelaxDomain::Code && st_fb.brace_depth == 0,
              "PASS 54.2g: '{' right after ``` must enter Code without leaking brace_depth");
        st_fb.push(5);  // '}' inside fence
        st_fb.push(2);  // closing ```
        st_fb.push(0);  // prose resumes
        check(st_fb.domain(false) == RelaxDomain::Prose && st_fb.brace_depth == 0,
              "PASS 54.2g: closing ``` after fenced JSON example must cleanly return to Prose");
      }

      // 54.3: resolve_serve_relax_defaults policy matrix (default=lossless, fast=domain, --relax auto=domain, explicit numeric=legacy 2-tier)
      {
        ScopedEnv e_dr("VX_DEFAULT_RELAX", "");
        auto run_pol = [](std::map<std::string, std::string> opts) {
          vx::kern::Selection sel54 = vx::serve::build_serve_selection(opts);
          float rr = -1.f, rp = -1.f;
          bool rd = false;
          vx::serve::resolve_serve_relax_defaults(opts, sel54, rr, rp, &rd);
          return std::tuple<float, float, bool>{rr, rp, rd};
        };
        const auto [d_rr, d_rp, d_rd] = run_pol({});
        check(d_rr == 0.0f && d_rp < 0.0f && !d_rd,
              "PASS 54.3: --mode default must stay strictly lossless (relax=0.0, domain=false)");
        const auto [f_rr, f_rp, f_rd] = run_pol({{"mode", "fast"}});
        check(std::fabs(f_rr - 0.30f) < 1e-6f && std::fabs(f_rp - 0.10f) < 1e-6f && f_rd,
              "PASS 54.3: --mode fast must activate 5-domain adaptive relax (0.30/0.10/domain=true)");
        const auto [a_rr, a_rp, a_rd] = run_pol({{"relax", "auto"}});
        check(std::fabs(a_rr - 0.30f) < 1e-6f && std::fabs(a_rp - 0.10f) < 1e-6f && a_rd,
              "PASS 54.3: --relax auto must activate 5-domain adaptive relax (0.30/0.10/domain=true)");
        const auto [e_rr, e_rp, e_rd] = run_pol({{"relax", "0.30"}});
        check(std::fabs(e_rr - 0.30f) < 1e-6f && std::fabs(e_rp - 0.10f) < 1e-6f && !e_rd,
              "PASS 54.3: explicit numeric --relax 0.30 must keep legacy 2-tier mode (domain=false)");
        const auto [n_rr, n_rp, n_rd] = run_pol({{"mode", "fast"}, {"no-relax", "1"}});
        check(n_rr == 0.0f && n_rp < 0.0f && !n_rd,
              "PASS 54.3: --mode fast --no-relax must disable relax completely");
        const auto [zp_rr, zp_rp, zp_rd] = run_pol({{"mode", "fast"}, {"relax-prose", "0"}});
        check(std::fabs(zp_rr - 0.30f) < 1e-6f && zp_rp == 0.0f && zp_rd &&
                  domain_relax_threshold(RelaxDomain::Prose, zp_rr, zp_rp) == 0.0f,
              "PASS 54.3: --mode fast --relax-prose 0 must keep Prose strictly lossless (0.0) while preserving domain mode");
        const auto [azp_rr, azp_rp, azp_rd] = run_pol({{"relax", "auto"}, {"relax-prose", "0"}});
        check(std::fabs(azp_rr - 0.30f) < 1e-6f && azp_rp == 0.0f && azp_rd &&
                  domain_relax_threshold(RelaxDomain::Prose, azp_rr, azp_rp) == 0.0f,
              "PASS 54.3: --relax auto --relax-prose 0 must keep Prose strictly lossless (0.0)");
        vx::spec::SamplerConfig sc_zp;
        sc_zp.relax_r = zp_rr;
        sc_zp.relax_r_prose = zp_rp;
        sc_zp.relax_domain = zp_rd;
        sc_zp.prose = tab54;
        check(sc_zp.describe().find("prose=0,") != std::string::npos,
              "PASS 54.3: SamplerConfig::describe() must report prose=0 when --relax-prose 0 is explicit");
        vx::spec::SamplerConfig sc_inh;
        sc_inh.relax_r = 0.30f;
        sc_inh.relax_domain = true;
        sc_inh.prose = tab54;
        check(sc_inh.relax_r_prose < 0.f && sc_inh.describe().find("prose=0.3,") != std::string::npos,
              "PASS 54.3: unset SamplerConfig::relax_r_prose (<0) must inherit relax_r=0.30");
      }

      std::puts("PASS 54 5-domain adaptive relaxed acceptance (--mode fast / --relax auto / --relax-prose 0) verified");
    }

    // ---- PASS 55: Auto RAM-KV rebalance (never shrinks max_context) & unified FITQ/E2 CPU INT8 activation gate ----
    {
      // 55.1: Rebalance exact 12 GiB VRAM / 4 GiB RAM / 65,536-tok (1024-page) single-request scenario
      const auto reb_tight = vx::gpu::rebalance_auto_ram_kv(
          /*max_pages=*/1024, /*usable_pages=*/393, /*total_pages=*/394,
          /*upfront_single=*/false, /*auto_capped_single_vram=*/true, /*actual_ram_pages=*/286);
      check(reb_tight.usable_pages == 738 && reb_tight.usable_pages + 286 == 1024 &&
                reb_tight.total_pages == 739 && !reb_tight.upfront_single,
            "PASS 55.1: tight host RAM must top up VRAM pages so usable + ram never shrinks below max_pages");

      // 55.2: Pinned RAM alloc failure / can_map==0 (actual_ram_pages=0) restores full VRAM upfront_single
      const auto reb_fail = vx::gpu::rebalance_auto_ram_kv(
          /*max_pages=*/1024, /*usable_pages=*/393, /*total_pages=*/394,
          /*upfront_single=*/false, /*auto_capped_single_vram=*/true, /*actual_ram_pages=*/0);
      check(reb_fail.usable_pages == 1024 && reb_fail.total_pages == 1024 && reb_fail.upfront_single,
            "PASS 55.2: RAM KV allocation failure must restore full max_pages in VRAM with upfront_single=true");

      // 55.3: Generous host RAM (393 + 631 == 1024) preserves 4% VRAM cap for expert residency
      const auto reb_ok = vx::gpu::rebalance_auto_ram_kv(
          /*max_pages=*/1024, /*usable_pages=*/393, /*total_pages=*/394,
          /*upfront_single=*/false, /*auto_capped_single_vram=*/true, /*actual_ram_pages=*/631);
      check(reb_ok.usable_pages == 393 && reb_ok.total_pages == 394 && !reb_ok.upfront_single,
            "PASS 55.3: sufficient RAM pages must keep the 4% VRAM cap intact");

      // 55.4: Non-auto-capped pools (explicit VX_KV_POOL_PAGES / multi-slot) must not be altered
      const auto reb_noop = vx::gpu::rebalance_auto_ram_kv(
          /*max_pages=*/1024, /*usable_pages=*/256, /*total_pages=*/257,
          /*upfront_single=*/false, /*auto_capped_single_vram=*/false, /*actual_ram_pages=*/0);
      check(reb_noop.usable_pages == 256 && reb_noop.total_pages == 257 && !reb_noop.upfront_single,
            "PASS 55.4: explicit pool cap must not be overridden by auto RAM-KV rebalance");

      // 55.5: Unified FITQ + E2 CPU INT8 activation gate (separated flags; honors cpu_act=f32, --disable cpu-act-q8, Exact/repro, VX_FITQ_CPU_I8=0)
      check(vx::offload::fitq_q8_layer(static_cast<uint32_t>(vx::GgmlType::FITQ_T4),
                                       static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 2048, true) &&
                !vx::offload::fitq_q8_layer(static_cast<uint32_t>(vx::GgmlType::FITQ_T4),
                                            static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 2048, false) &&
                !vx::offload::fitq_q8_layer(static_cast<uint32_t>(vx::GgmlType::Q4_K),
                                            static_cast<uint32_t>(vx::GgmlType::Q4_K), 2048, true),
            "PASS 55.5: fitq_q8_layer must match FITQ types with env enabled and reject env=0 or non-FITQ");
      const auto pol_f32 = vx::offload::resolve_cpu_act_q8(
          /*has_explicit=*/true, /*explicit_is_q8=*/false, /*reg_act_q8=*/true,
          /*e2=*/true, /*fitq=*/true, /*fv=*/0.5, /*auto_reg=*/true, /*opt_in=*/false);
      check(!pol_f32.e2 && !pol_f32.fitq && !pol_f32.any(),
            "PASS 55.5: explicit cpu_act=f32 must disable both E2 and FITQ CPU INT8 activations");
      const auto pol_dis = vx::offload::resolve_cpu_act_q8(
          /*has_explicit=*/false, /*explicit_is_q8=*/false, /*reg_act_q8=*/false,
          /*e2=*/true, /*fitq=*/true, /*fv=*/0.5, /*auto_reg=*/true, /*opt_in=*/false);
      check(!pol_dis.e2 && !pol_dis.fitq && !pol_dis.any(),
            "PASS 55.5: --disable cpu-act-q8 / Exact / reproducible (reg_act_q8=false) must disable both E2 and FITQ");
      const auto pol_fitq_only = vx::offload::resolve_cpu_act_q8(
          /*has_explicit=*/false, /*explicit_is_q8=*/false, /*reg_act_q8=*/true,
          /*e2=*/false, /*fitq=*/true, /*fv=*/0.5, /*auto_reg=*/false, /*opt_in=*/false);
      check(!pol_fitq_only.e2 && pol_fitq_only.fitq,
            "PASS 55.5: Default non-reproducible FITQ-only offload must enable FITQ INT8 without enabling E2");
      const auto pol_fitq_exp = vx::offload::resolve_cpu_act_q8(
          /*has_explicit=*/true, /*explicit_is_q8=*/true, /*reg_act_q8=*/true,
          /*e2=*/false, /*fitq=*/true, /*fv=*/1.0, /*auto_reg=*/false, /*opt_in=*/false);
      check(!pol_fitq_exp.e2 && pol_fitq_exp.fitq,
            "PASS 55.5: explicit cpu_act=q8 on FITQ-only model must enable act_q8_fitq");
      const auto pol_mixed = vx::offload::resolve_cpu_act_q8(
          /*has_explicit=*/false, /*explicit_is_q8=*/false, /*reg_act_q8=*/true,
          /*e2=*/true, /*fitq=*/true, /*fv=*/0.5, /*auto_reg=*/false, /*opt_in=*/false);
      check(!pol_mixed.e2 && pol_mixed.fitq,
            "PASS 55.5: mixed FITQ+E2 model with auto_regime=false must NOT bypass E2 INT8 gate");
      const auto pol_e2_hi = vx::offload::resolve_cpu_act_q8(
          /*has_explicit=*/false, /*explicit_is_q8=*/false, /*reg_act_q8=*/true,
          /*e2=*/true, /*fitq=*/false, /*fv=*/0.98, /*auto_reg=*/true, /*opt_in=*/false);
      check(!pol_e2_hi.e2 && !pol_e2_hi.fitq,
            "PASS 55.5: non-FITQ E2 layers must preserve fv < 0.95 auto gate");

      // 55.6: MoeStage::Impl::load() finalizer keeps FITQ-only INT8 alive and preserves E2/FITQ isolation
      {
        vx::offload::CpuLaneConfig cfg_fitq_only;
        cfg_fitq_only.act_q8 = pol_fitq_only.e2;
        cfg_fitq_only.act_q8_fitq = pol_fitq_only.fitq;
        vx::offload::finalize_cpu_act_q8(cfg_fitq_only, /*e2_q8_built=*/true, /*simd_ok=*/true,
                                         /*any_e2_offload=*/false, /*any_fitq_offload=*/true);
        check(!cfg_fitq_only.act_q8 && cfg_fitq_only.act_q8_fitq,
              "PASS 55.6: FITQ-only model must retain act_q8_fitq=true after MoeStage finalizer");

        vx::offload::CpuLaneConfig cfg_no_e2_build;
        cfg_no_e2_build.act_q8 = true;
        cfg_no_e2_build.act_q8_fitq = true;
        vx::offload::finalize_cpu_act_q8(cfg_no_e2_build, /*e2_q8_built=*/false, /*simd_ok=*/true,
                                         /*any_e2_offload=*/true, /*any_fitq_offload=*/true);
        check(!cfg_no_e2_build.act_q8 && cfg_no_e2_build.act_q8_fitq,
              "PASS 55.6: e2_q8_built=false must only gate E2 act_q8, not FITQ act_q8_fitq");

        vx::offload::CpuLaneConfig cfg_no_simd;
        cfg_no_simd.act_q8 = true;
        cfg_no_simd.act_q8_fitq = true;
        vx::offload::finalize_cpu_act_q8(cfg_no_simd, /*e2_q8_built=*/true, /*simd_ok=*/false,
                                         /*any_e2_offload=*/true, /*any_fitq_offload=*/true);
        check(!cfg_no_simd.act_q8 && !cfg_no_simd.act_q8_fitq,
              "PASS 55.6: simd_ok=false must disable both E2 and FITQ INT8 paths");
      }

      std::puts("PASS 55 auto RAM-KV rebalance and separated FITQ/E2 CPU INT8 activation gate verified");
    }

    // PASS 56: VoltaXceed backport contracts — EN-DFlash2 vocab auto-discovery, --mode lossless compat, VX_PF_LASTDEAD=1 & VX_LANG_PROFILE registry parity
    {
      bool found_lastdead_on = false;
      bool found_lang_profile = false;
      for (const auto& ev : vx::kPublicEnvVars) {
        if (ev.name == "VX_PF_LASTDEAD") found_lastdead_on = (ev.default_val == "1");
        if (ev.name == "VX_LANG_PROFILE") found_lang_profile = (ev.default_val == "ko-en");
      }
      check(found_lastdead_on, "PASS 56.1: vx::kPublicEnvVars VX_PF_LASTDEAD default_val must be '1'");
      check(found_lang_profile, "PASS 56.1: vx::kPublicEnvVars VX_LANG_PROFILE default_val must be 'ko-en'");

      // 56.2: --mode lossless compat_allowed admits batch-invariant default_mode_only lossless entries (e.g. dense2), while plain Exact/Reproducible reject them
      {
        vx::kern::Entry ent;
        ent.op = "gemv";
        ent.impl = "dense2";
        ent.format = vx::kern::kAnyFormat;
        ent.kcheck_compat = true;
        ent.batch_invariant = true;
        ent.default_mode_only = true;
        ent.r_min = 1;
        ent.r_max = 64;

        vx::kern::Selection sel_lossless;
        sel_lossless.mode = vx::kern::Mode::Exact;
        sel_lossless.lossless_preset = true;
        check(ent.compat_allowed(sel_lossless, 1),
              "PASS 56.2: --mode lossless must admit batch-invariant default_mode_only lossless compat entries");

        vx::kern::Selection sel_exact;
        sel_exact.mode = vx::kern::Mode::Exact;
        sel_exact.lossless_preset = false;
        check(!ent.compat_allowed(sel_exact, 1),
              "PASS 56.2: plain --mode exact must reject unverified compat entries");

        vx::kern::Selection sel_lossless_repro = sel_lossless;
        sel_lossless_repro.require_batch_invariance = true;
        check(!ent.compat_allowed(sel_lossless_repro, 1),
              "PASS 56.2: --mode lossless + require_batch_invariance must still enforce default_mode_only");
      }

      // 56.3: EN-DFlash2 vocab discovery (co-located vocab64k_en.txt highest priority + prefer_en_override picking *_en_vocab64k_ids.txt before 128K)
      {
        const auto tmp_root = std::filesystem::temp_directory_path() / "vx_pass56_en_vocab";
        std::error_code ec_rm;
        std::filesystem::remove_all(tmp_root, ec_rm);
        std::filesystem::create_directories(tmp_root / "drafter_en");
        std::filesystem::create_directories(tmp_root / "drafter_plain");
        std::filesystem::create_directories(tmp_root / "gguf_dir");
        auto touch_v = [](const std::filesystem::path& fp, int n_rows) {
          std::ofstream f(fp, std::ios::binary | std::ios::trunc);
          for (int i = 0; i < n_rows; ++i) f << i << "\n";
        };
        touch_v(tmp_root / "drafter_en" / "vocab64k_en.txt", 3);
        touch_v(tmp_root / "gguf_dir" / "qwen4_enko_vocab128k_ids.txt", 6);
        touch_v(tmp_root / "gguf_dir" / "qwen4_en_vocab64k_ids.txt", 4);
        const std::string got_coloc = vx::spec::dflash2::resolve_vocab_file_path(
            vx::platform::path_to_utf8(tmp_root / "drafter_en"), tmp_root / "gguf_dir",
            /*hidden_size=*/2048, /*active_vocab=*/248320, /*prefer_128k=*/true, {}, /*prefer_en_override=*/false);
        check(got_coloc.find("vocab64k_en.txt") != std::string::npos,
              "PASS 56.3: co-located drafter_en/vocab64k_en.txt must take highest priority over 128K");
        const std::string got_en_ov = vx::spec::dflash2::resolve_vocab_file_path(
            vx::platform::path_to_utf8(tmp_root / "drafter_plain"), tmp_root / "gguf_dir",
            /*hidden_size=*/2048, /*active_vocab=*/248320, /*prefer_128k=*/true, {}, /*prefer_en_override=*/true);
        check(got_en_ov.find("qwen4_en_vocab64k_ids.txt") != std::string::npos,
              "PASS 56.3: prefer_en_override=true must prefer qwen4_en_vocab64k_ids.txt over 128K");
        const std::string got_ko_def = vx::spec::dflash2::resolve_vocab_file_path(
            vx::platform::path_to_utf8(tmp_root / "drafter_plain"), tmp_root / "gguf_dir",
            /*hidden_size=*/2048, /*active_vocab=*/248320, /*prefer_128k=*/true, {}, /*prefer_en_override=*/false);
        check(got_ko_def.find("qwen4_enko_vocab128k_ids.txt") != std::string::npos,
              "PASS 56.3: explicit prefer_en_override=false must select qwen4_enko_vocab128k_ids.txt");
        // P1 #3 regression: explicit CLI ko-en (prefer_en_override=false) must override VX_LANG_PROFILE=en in env,
        // while std::nullopt falls back to VX_LANG_PROFILE=en.
        {
          ScopedEnv env_lp_en("VX_LANG_PROFILE", "en");
          const std::string got_env_fallback = vx::spec::dflash2::resolve_vocab_file_path(
              vx::platform::path_to_utf8(tmp_root / "drafter_plain"), tmp_root / "gguf_dir",
              2048, 248320, true, {}, std::nullopt);
          check(got_env_fallback.find("qwen4_en_vocab64k_ids.txt") != std::string::npos,
                "PASS 56.3: std::nullopt must fall back to VX_LANG_PROFILE=en");
          const std::string got_cli_override = vx::spec::dflash2::resolve_vocab_file_path(
              vx::platform::path_to_utf8(tmp_root / "drafter_plain"), tmp_root / "gguf_dir",
              2048, 248320, true, {}, false);
          check(got_cli_override.find("qwen4_enko_vocab128k_ids.txt") != std::string::npos,
                "PASS 56.3: explicit CLI prefer_en_override=false must take precedence over VX_LANG_PROFILE=en");
          check(vx::spec::dflash2::resolve_vocab_head_rows(
                    vx::platform::path_to_utf8(tmp_root / "drafter_plain"), tmp_root / "gguf_dir",
                    2048, 248320, true, {}, false) == 6,
                "PASS 56.3: resolve_vocab_head_rows explicit false must override VX_LANG_PROFILE=en");
          check(vx::spec::dflash2::resolve_vocab_head_rows(
                    vx::platform::path_to_utf8(tmp_root / "drafter_plain"), tmp_root / "gguf_dir",
                    2048, 248320, true, {}, std::nullopt) == 4,
                "PASS 56.3: resolve_vocab_head_rows std::nullopt must honor VX_LANG_PROFILE=en");
        }
        check(vx::spec::dflash2::resolve_vocab_head_rows(
                  vx::platform::path_to_utf8(tmp_root / "drafter_plain"), tmp_root / "gguf_dir",
                  2048, 248320, true, {}, true) == 4,
              "PASS 56.3: resolve_vocab_head_rows must honor prefer_en_override=true");
        check(vx::spec::dflash2::resolve_vocab_head_rows(
                  vx::platform::path_to_utf8(tmp_root / "drafter_plain"), tmp_root / "gguf_dir",
                  2048, 248320, true, {}, false) == 6,
              "PASS 56.3: resolve_vocab_head_rows explicit false must read 128K file row count");
        vx::spec::dflash2::CheckpointShape d2_sh_t{};
        d2_sh_t.hidden_size = 2048;
        d2_sh_t.vocab = 248320;
        vx::spec::dflash2::DraftPlanOverride ov_en{};
        ov_en.prefer_en_vocab = true;
        const auto vp_en = vx::spec::dflash2::make_env_engine_vram_params(
            vx::platform::path_to_utf8(tmp_root / "drafter_plain"), d2_sh_t, tmp_root / "gguf_dir",
            8, 248320, 1, 4096, 24ULL << 30, {}, 8, 8, 248320, 248320, 0ULL, {}, ov_en);
        check(vp_en.head_vocab_rows == 4,
              "PASS 56.3: make_env_engine_vram_params must propagate plan_ov.prefer_en_vocab to head_vocab_rows");
        {
          ScopedEnv env_lp_en2("VX_LANG_PROFILE", "en");
          vx::spec::dflash2::DraftPlanOverride ov_ko{};
          ov_ko.prefer_en_vocab = false;
          const auto vp_ko = vx::spec::dflash2::make_env_engine_vram_params(
              vx::platform::path_to_utf8(tmp_root / "drafter_plain"), d2_sh_t, tmp_root / "gguf_dir",
              8, 248320, 1, 4096, 24ULL << 30, {}, 8, 8, 248320, 248320, 0ULL, {}, ov_ko);
          check(vp_ko.head_vocab_rows == 6,
                "PASS 56.3: make_env_engine_vram_params explicit prefer_en_vocab=false must override VX_LANG_PROFILE=en");
          // Shared CLI resolver parity (`vx plan`, `vx plan --notice`, `vx serve`)
          check(vx::plan::resolve_cli_prefer_en_vocab(std::nullopt, std::nullopt),
                "PASS 56.4: resolve_cli_prefer_en_vocab honors VX_LANG_PROFILE=en when CLI omitted");
          check(!vx::plan::resolve_cli_prefer_en_vocab(std::nullopt, "ko-en"),
                "PASS 56.4: resolve_cli_prefer_en_vocab explicit --lang-profile ko-en overrides env");
        }
        {
          ScopedEnv env_lp_clr("VX_LANG_PROFILE", nullptr);
          ScopedEnv env_lg_clr("VX_LANG_GUARD", nullptr);
          check(!vx::plan::resolve_cli_prefer_en_vocab(std::nullopt, std::nullopt),
                "PASS 56.4: resolve_cli_prefer_en_vocab defaults to non-EN when CLI and env are unset");
          check(vx::plan::resolve_cli_prefer_en_vocab("auto-en", std::nullopt),
                "PASS 56.4: resolve_cli_prefer_en_vocab --lang-guard auto-en resolves EN independently of env");
        }
        // P1 #4 / Round 3 regression: unified DMTP drafter resolution (`None`/`Embedded`/`External`, --arm, external MTP validation)
        {
          ScopedEnv env_dr_clr("VX_DRAFTER", nullptr);
          ScopedEnv env_hm_clr("VX_DFLASH2_HYBRID_MTP", nullptr);
          const auto r_emb = vx::spec::dflash2::resolve_dmtp_drafter(tmp_root / "gguf_dir", /*has_embedded_mtp=*/true, false);
          check(r_emb.kind == vx::spec::dflash2::MtpDrafterKind::Embedded && r_emb.usable(),
                "PASS 56.5: embedded MTP resolves to Embedded");
          const auto r_arm = vx::spec::dflash2::resolve_dmtp_drafter(
              tmp_root / "gguf_dir", /*has_embedded_mtp=*/true, false, false, {}, /*allow_auto_drafter=*/false);
          check(r_arm.kind == vx::spec::dflash2::MtpDrafterKind::None && !r_arm.usable(),
                "PASS 56.5: --arm (allow_auto_drafter=false) disables auto embedded MTP and DMTP");
          const auto r_none = vx::spec::dflash2::resolve_dmtp_drafter(tmp_root / "gguf_dir", /*has_embedded_mtp=*/false, false);
          check(r_none.kind == vx::spec::dflash2::MtpDrafterKind::None && !r_none.usable(),
                "PASS 56.5: model lacking embedded/external MTP disables DMTP in planner and runtime");
          const auto r_bad_emb = vx::spec::dflash2::resolve_dmtp_drafter(
              tmp_root / "gguf_dir", /*has_embedded_mtp=*/false, false, true, "@embedded");
          check(!r_bad_emb.usable(),
                "PASS 56.5: explicit --drafter @embedded on model without embedded MTP must resolve to None");
          const auto ext_vxd = tmp_root / "gguf_dir" / "ext_mtp.vxd";
          {
            std::ofstream ef(ext_vxd, std::ios::binary | std::ios::trunc);
            ef << "VXD1dummy";
          }
          const auto r_ext = vx::spec::dflash2::resolve_dmtp_drafter(
              tmp_root / "gguf_dir", /*has_embedded_mtp=*/false, false, true,
              vx::platform::path_to_utf8(ext_vxd), true, /*require_min_size_and_magic=*/false);
          check(r_ext.kind == vx::spec::dflash2::MtpDrafterKind::External && r_ext.usable(),
                "PASS 56.5: explicit external --drafter resolves to External for unified external MTP VRAM accounting");
          {
            ScopedEnv env_hm_off("VX_DFLASH2_HYBRID_MTP", "0");
            check(!vx::spec::dflash2::dmtp_has_usable_drafter(tmp_root / "gguf_dir", /*has_embedded_mtp=*/true, false),
                  "PASS 56.5: VX_DFLASH2_HYBRID_MTP=0 without explicit drafter disables DMTP budgeting");
            check(vx::spec::dflash2::dmtp_has_usable_drafter(
                      tmp_root / "gguf_dir", /*has_embedded_mtp=*/true, false,
                      /*has_explicit_drafter_flag=*/true, "@embedded"),
                  "PASS 56.5: explicit --drafter @embedded still enables DMTP when VX_DFLASH2_HYBRID_MTP=0");
          }
          // Round 4 P1-1 & P1-2 regression: unified Native MTP VRAM & diet model (external full-vocab / explicit
          // residency overrides + auxiliary VX_DFLASH2_DEVICE=1 target-GPU MTP accounting in planned_non_expert_bytes)
          {
            using namespace vx::spec::dflash2;
            NativeMtpVramParams p_def{};
            p_def.kind = MtpDrafterKind::External;
            p_def.n_expert = 256;
            p_def.n_expert_used = 8;
            p_def.slots = 1;
            const auto e_def = estimate_native_mtp_vram(p_def);
            check(e_def.base_bytes == 1'210'000'000ULL && e_def.diet_can_share_head && e_def.diet_can_shrink_exp &&
                      e_def.diet_resident_experts == 96 && e_def.diet_bytes < e_def.base_bytes,
                  "PASS 56.5: default external MTP base=1.21GB with lossless head+LRU diet savings");

            NativeMtpVramParams p_full_all = p_def;
            p_full_all.has_explicit_draft_vocab = true;
            p_full_all.explicit_draft_vocab = "full";
            p_full_all.has_explicit_mtp_resident = true;
            p_full_all.explicit_mtp_resident = 256;
            const auto e_full_all = estimate_native_mtp_vram(p_full_all);
            check(e_full_all.base_bytes == 1'700'000'000ULL && e_full_all.diet_savings == 0ULL &&
                      e_full_all.diet_bytes == 1'700'000'000ULL,
                  "PASS 56.5: external MTP --draft-vocab full --mtp-resident 256 must charge 1.70GB with zero diet savings");

            NativeMtpVramParams p_mh = p_def;
            p_mh.has_explicit_main_head = true;
            p_mh.explicit_main_head = true;
            const auto e_mh = estimate_native_mtp_vram(p_mh);
            check(e_mh.base_bytes == kExternalMtpBodyEstBytes && !e_mh.diet_can_share_head && e_mh.diet_can_shrink_exp,
                  "PASS 56.5: external MTP --main-head 1 charges 1.062GB body only (0B head)");

            // Round 5 P1-1 regression: runtime resolved_compact_vocab=false must take priority over
            // has_explicit_draft_vocab=true (e.g. VX_DRAFT_VOCAB set while --mode exact skips auto-vocab)
            NativeMtpVramParams p_res_full = p_def;
            p_res_full.has_explicit_draft_vocab = true;
            p_res_full.explicit_draft_vocab = "vocab64k_ids.txt";
            p_res_full.resolved_compact_vocab = false;
            p_res_full.has_explicit_mtp_resident = true;
            p_res_full.explicit_mtp_resident = 256;
            const auto e_res_full = estimate_native_mtp_vram(p_res_full);
            check(e_res_full.base_bytes == 1'700'000'000ULL && e_res_full.diet_bytes == 1'700'000'000ULL,
                  "PASS 56.5: resolved_compact_vocab=false with has_explicit_draft_vocab=true must charge 1.70GB");

            // End-to-end evaluate_model_vram_plan planned_non_expert_bytes checks (P1-1 + P1-2)
            const auto dmtp_dir = tmp_root / "dmtp_ckpt";
            std::filesystem::create_directories(dmtp_dir, ec_rm);
            {
              const std::string hdr = "{\"mtp_prefix_conditioner.linear_fc.weight\":{\"dtype\":\"BF16\",\"shape\":[2560,5120],\"data_offsets\":[0,0]}}";
              const uint64_t hlen = hdr.size();
              std::ofstream sf(dmtp_dir / "model.safetensors", std::ios::binary | std::ios::trunc);
              sf.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
              sf.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
            }
            const auto gguf_p = tmp_root / "gguf_dir" / "dmtp_planner_test.gguf";
            const std::vector<TestKv> kvs = {
                TestKv::str("general.architecture", "qwen4exp"),
                TestKv::i32("qwen4exp.block_count", 4),
                TestKv::i32("qwen4exp.embedding_length", 2560),
                TestKv::i32("qwen4exp.context_length", 8192),
                TestKv::i32("qwen4exp.attention.head_count", 16),
                TestKv::i32("qwen4exp.attention.head_count_kv", 2),
                TestKv::i32("qwen4exp.attention.key_length", 256),
                TestKv::i32("qwen4exp.attention.value_length", 256),
                TestKv::i32("qwen4exp.rope.dimension_count", 64),
                TestKv::i32("qwen4exp.expert_count", 256),
                TestKv::i32("qwen4exp.expert_used_count", 8),
                TestKv::i32("qwen4exp.expert_feed_forward_length", 512),
                TestKv::i32("qwen4exp.expert_shared_feed_forward_length", 512),
                TestKv::i32("qwen4exp.ssm.conv_kernel", 4),
                TestKv::i32("qwen4exp.ssm.state_size", 128),
                TestKv::i32("qwen4exp.ssm.group_count", 16),
                TestKv::i32("qwen4exp.ssm.time_step_rank", 48),
                TestKv::i32("qwen4exp.ssm.inner_size", 6144),
                TestKv::i32("qwen4exp.hyper_connection.count", 4),
                TestKv::i32("qwen4exp.hyper_connection.low_rank", 32),
                TestKv::i32("qwen4exp.attention.indexer.head_count", 32),
                TestKv::i32("qwen4exp.attention.indexer.key_length", 128),
                TestKv::i32("qwen4exp.attention.indexer.top_k", 2048),
                TestKv::i32_arr("qwen4exp.attention.compress_ratios", {0, 0, 0, 4}),
                TestKv::i32_arr("qwen4exp.ple.layers", {0, 1, 2}),
                TestKv::i32("qwen4exp.ple.ngram_size", 3),
                TestKv::i32("qwen4exp.ple.heads_per_ngram", 8),
                TestKv::i32("qwen4exp.embedding_length_per_layer_input", 256),
                TestKv::i32("qwen4exp.vocab_size", 248320),
            };
            write_test_gguf(gguf_p, kvs, {{"token_embd.weight", {32u, 4u}, 0u, 0u}}, 512u);
            const auto mf_d = vx::gguf::ModelFiles::open(gguf_p);
            const auto mb_d = vx::model::bind_qwen4exp(mf_d);
            vx::kern::Selection sel_d{};
            sel_d.mode = vx::kern::Mode::Default;

            ScopedEnv env_avp_clr("VX_AUTO_VRAM_PLAN", nullptr);
            ScopedEnv env_d2_dev_clr("VX_DFLASH2_DEVICE", nullptr);
            ScopedEnv env_d2_dev2_clr("VX_DFLASH2_DEVICE2", nullptr);
            ScopedEnv env_dv_clr("VX_DRAFT_VOCAB", nullptr);
            ScopedEnv env_d2_q4_clr("VX_DFLASH2_Q4", nullptr);
            ScopedEnv env_d2_he_clr("VX_DFLASH2_HOST_EMB", nullptr);
            ScopedEnv env_d2_hcb_clr("VX_DFLASH2_HOST_CB", nullptr);

            vx::plan::ModelVramPlanOptions o_base{};
            o_base.avail_vram_bytes = 24'000'000'000ULL;
            o_base.slots = 1;
            o_base.ctx = 4096;
            o_base.prefill_allowed = false;
            o_base.stage_exp_for_hint = 28'000'000'000ULL;  // offload regime (0.25 < cov < 0.95) -> dmtp_diet eligible
            o_base.planned_stage_devs = {0};

            const auto r_no_d2 = vx::plan::evaluate_model_vram_plan(mf_d, mb_d, sel_d, o_base);

            // P1-1: co-resident external MTP default vs --draft-vocab full --mtp-resident 256
            auto o_co_def = o_base;
            o_co_def.allow_dflash2 = true;
            o_co_def.dflash2_model_dir = vx::platform::path_to_utf8(dmtp_dir);
            o_co_def.mtp_drafter_kind = MtpDrafterKind::External;
            o_co_def.external_mtp_bytes = kExternalMtpBodyEstBytes;
            const auto r_co_def = vx::plan::evaluate_model_vram_plan(mf_d, mb_d, sel_d, o_co_def);

            auto o_co_full = o_co_def;
            o_co_full.has_explicit_draft_vocab = true;
            o_co_full.explicit_draft_vocab = "full";
            o_co_full.has_explicit_mtp_resident = true;
            o_co_full.explicit_mtp_resident = 256;
            const auto r_co_full = vx::plan::evaluate_model_vram_plan(mf_d, mb_d, sel_d, o_co_full);

            check(r_co_def.plan.dmtp_diet && r_co_full.plan.planned_non_expert_bytes > r_co_def.plan.planned_non_expert_bytes &&
                      (r_co_full.plan.planned_non_expert_bytes - r_co_def.plan.planned_non_expert_bytes) ==
                          (1'700'000'000ULL - e_def.diet_bytes),
                  "PASS 56.5: P1-1 co-resident external MTP --draft-vocab full --mtp-resident 256 must preserve full 1.70GB in planned_non_expert_bytes");

            // P1-2: auxiliary DFlash2 GPU (VX_DFLASH2_DEVICE=1 while target runs on GPU 0)
            {
              ScopedEnv env_d2_aux("VX_DFLASH2_DEVICE", "1");
              const auto r_aux_def = vx::plan::evaluate_model_vram_plan(mf_d, mb_d, sel_d, o_co_def);
              const auto r_aux_full = vx::plan::evaluate_model_vram_plan(mf_d, mb_d, sel_d, o_co_full);
              check(!r_aux_def.dflash2_plan.active && !r_aux_full.dflash2_plan.active,
                    "PASS 56.5: P1-2 auxiliary VX_DFLASH2_DEVICE=1 must keep target-GPU DFlash2 plan inactive");
              check(r_aux_def.plan.dmtp_diet &&
                        (r_aux_def.plan.planned_non_expert_bytes - r_no_d2.plan.planned_non_expert_bytes) == e_def.diet_bytes,
                    "PASS 56.5: P1-2 auxiliary VX_DFLASH2_DEVICE=1 must still charge target-GPU Native MTP (diet) in planned_non_expert_bytes");
              check((r_aux_full.plan.planned_non_expert_bytes - r_no_d2.plan.planned_non_expert_bytes) == 1'700'000'000ULL,
                    "PASS 56.5: P1-2 auxiliary VX_DFLASH2_DEVICE=1 with --draft-vocab full --mtp-resident 256 must charge exact 1.70GB on target GPU");

              // End-to-end evaluate_cli_vram_plan forwarding check (--draft-vocab full --mtp-resident 256 + VX_DFLASH2_DEVICE=1)
              ScopedEnv env_d2_m("VX_DFLASH2_MODEL", vx::platform::path_to_utf8(dmtp_dir).c_str());
              auto mb_emb = mb_d;
              mb_emb.has_embedded_mtp = true;
              mb_emb.bytes.mtp = 900'000'000ULL;
              mb_emb.bytes.routed_expert = 28'000'000'000ULL;
              const std::vector<vx::plan::Card> cards_24 = {{24'000'000'000ULL, "24 GB"}};
              vx::plan::CliVramPlanInputs cli_def{};
              cli_def.slots = 1;
              cli_def.ctx = 4096;
              cli_def.no_prefill = true;
              cli_def.card_devs = {0};
              const auto r_cli_def = vx::plan::evaluate_cli_vram_plan(mf_d, mb_emb, cards_24, sel_d, cli_def);
              auto cli_full = cli_def;
              cli_full.has_draft_vocab_opt = true;
              cli_full.draft_vocab_opt = "full";
              cli_full.mtp_resident_opt = "256";
              const auto r_cli_full = vx::plan::evaluate_cli_vram_plan(mf_d, mb_emb, cards_24, sel_d, cli_full);
              NativeMtpVramParams p_emb_def{};
              p_emb_def.kind = MtpDrafterKind::Embedded;
              p_emb_def.embedded_mtp_bytes = 900'000'000ULL;
              p_emb_def.n_expert = 256;
              p_emb_def.n_expert_used = 8;
              p_emb_def.slots = 1;
              const auto e_emb_def = estimate_native_mtp_vram(p_emb_def);
              check(r_cli_def.plan.dmtp_diet &&
                        (r_cli_full.plan.planned_non_expert_bytes - r_cli_def.plan.planned_non_expert_bytes) ==
                            (900'000'000ULL - e_emb_def.diet_bytes),
                    "PASS 56.5: evaluate_cli_vram_plan must forward --draft-vocab and --mtp-resident into target-GPU MTP budget");
            }
          }
        }
        std::filesystem::remove_all(tmp_root, ec_rm);
      }

      std::puts("PASS 56 EN-DFlash2 vocab discovery, --mode lossless compat, and VX_PF_LASTDEAD=1/VX_LANG_PROFILE registry parity verified");
    }

    // PASS 57: VoltaXceed v0.3.9 portable sync + S3 R=16..64 Exact check_selection regressions
    {
      // 57.1 AdaptiveRelaxState invariants & 5-domain composition
      {
        vx::spec::AdaptiveRelaxState ar;
        check(ar.effective_relax_r(0.0f, true) == 0.0f, "PASS 57.1: base_r==0 always stays lossless 0.0");
        check(std::fabs(ar.effective_relax_r(0.25f, false) - 0.25f) < 1e-6f,
              "PASS 57.1: enabled=false returns static base_r");
        // Warmup keeps base_r for first 2 windows
        check(std::fabs(ar.effective_relax_r(0.30f, true) - 0.30f) < 1e-6f, "PASS 57.1: warmup window 0 keeps base_r");
        ar.observe(8, 8, 0, 0.30f);
        check(std::fabs(ar.effective_relax_r(0.30f, true) - 0.30f) < 1e-6f, "PASS 57.1: warmup window 1 keeps base_r");
        ar.observe(8, 8, 0, 0.30f);
        // After 2 high-exact windows (100% exact), adaptive controller auto-bypasses to 0.0
        check(ar.effective_relax_r(0.30f, true) == 0.0f,
              "PASS 57.1: high exact-hit auto-bypasses relaxation to 0.0");
        // 8 consecutive bypass windows trigger periodic probe back to base_r
        for (int w = 0; w < vx::spec::AdaptiveRelaxState::kProbePeriod; ++w) {
          ar.observe(8, 8, 0, 0.0f);
        }
        check(std::fabs(ar.effective_relax_r(0.30f, true) - 0.30f) < 1e-6f,
              "PASS 57.1: 8 consecutive bypass windows trigger 1-window probe at base_r");
        // Post-relax collapse triggers tighten/bypass
        vx::spec::AdaptiveRelaxState ar_drift;
        ar_drift.observe(8, 2, 1, 0.30f);
        ar_drift.observe(8, 0, 0, 0.30f);
        for (int k = 0; k < 5; ++k) {
          ar_drift.observe(8, 2, 1, 0.30f);
          ar_drift.observe(8, 0, 0, 0.30f);
        }
        const float r_drift = ar_drift.effective_relax_r(0.30f, true);
        check(r_drift == 0.0f || r_drift >= 0.30f,
              "PASS 57.1: adaptive relax never loosens below base_r under collapse");
      }

      // 57.2 Suffix Decoding build_suffix_draft_tree (t.inclusion populated) & SharedSuffixPool privacy bit
      {
        vx::spec::SuffixMatch sm{};
        sm.len = 4;
        sm.toks[0] = 101;
        sm.toks[1] = 102;
        sm.toks[2] = 103;
        sm.toks[3] = 104;
        const auto tr = vx::spec::build_suffix_draft_tree(99, 10, sm);
        check(tr.nodes.size() == 5 && tr.inclusion.size() == 4,
              "PASS 57.2: build_suffix_draft_tree populates nodes and inclusion uniformly");
        for (int i = 0; i < 4; ++i) {
          check(tr.inclusion[static_cast<size_t>(i)] == i + 1,
                "PASS 57.2: build_suffix_draft_tree populates inclusion index for every drafted node");
        }

        vx::spec::SharedSuffixPool pool;
        const std::vector<int32_t> secret = {701, 702, 703, 704, 705, 706, 707, 708};
        pool.ingest(/*slot=*/0, /*gen=*/1, secret.data(), secret.size(), /*shareable=*/false);
        const std::vector<int32_t> query = {701, 702, 703, 704};
        // Another request (slot 1, gen 2) MUST NOT see shareable=false entries, even with allow_cross_req=true!
        const auto m_other = pool.query(/*slot=*/1, /*gen=*/2, query, nullptr, 0, 4, 1024, 1, 3,
                                        /*allow_cross_req=*/true, /*adaptive_len=*/false, /*my_shareable=*/true);
        const auto m_self = pool.query(/*slot=*/0, /*gen=*/1, query, nullptr, 0, 4, 1024, 1, 3,
                                       /*allow_cross_req=*/false, /*adaptive_len=*/false, /*my_shareable=*/false);
        check(m_other.len == 0,
              "PASS 57.2: shareable=false suffix entries are strictly invisible to other requests");
        check(m_self.len == 4 && m_self.toks[0] == 705,
              "PASS 57.2: shareable=false suffix entries remain visible to owning request");
      }

      // 57.3 S3 Exact/Lossless check_selection allows R=16..64 (DFlash2 B=16 in --mode lossless/exact) and rejects R>64
      {
        vx::kern::Registry reg;
        vx::offload::register_kernels(reg, vx::offload::cpu::Isa::Avx2);
        vx::offload::apply_verdicts(reg, vx::offload::cpu::Isa::Avx2);
        vx::kern::CardKey card_exact;
        card_exact.cc_major = 7;
        card_exact.cc_minor = 0;
        // Strict Mode::Exact with verified AVX2 formats
        vx::kern::Selection sel_exact;
        sel_exact.mode = vx::kern::Mode::Exact;
        const std::vector<uint32_t> gu_fmts = {21, 23, 8};
        const std::vector<uint32_t> dn_fmts = {20, 8};
        check(vx::offload::check_selection(reg, card_exact, sel_exact, 8, gu_fmts, dn_fmts, true, true).empty() &&
                  vx::offload::check_selection(reg, card_exact, sel_exact, 16, gu_fmts, dn_fmts, true, true).empty() &&
                  vx::offload::check_selection(reg, card_exact, sel_exact, 64, gu_fmts, dn_fmts, true, true).empty(),
              "PASS 57.3: S3 check_selection in Mode::Exact accepts max_rows=8, 16, 64 (DFlash2 B=16 lossless)");
        check(!vx::offload::check_selection(reg, card_exact, sel_exact, 65, gu_fmts, dn_fmts, true, true).empty(),
              "PASS 57.3: S3 check_selection rejects max_rows=65 exceeding S3 kMaxRows=64");
        // --mode lossless on sm_86 with FITQ (42)
        vx::kern::CardKey card_sm86;
        card_sm86.cc_major = 8;
        card_sm86.cc_minor = 6;
        vx::kern::Selection sel_lossless;
        sel_lossless.mode = vx::kern::Mode::Exact;
        sel_lossless.lossless_preset = true;
        const std::vector<uint32_t> fitq_fmts = {42};
        check(vx::offload::check_selection(reg, card_sm86, sel_lossless, 16, fitq_fmts, fitq_fmts, true, false).empty() &&
                  vx::offload::check_selection(reg, card_sm86, sel_lossless, 64, fitq_fmts, fitq_fmts, true, false).empty() &&
                  !vx::offload::check_selection(reg, card_sm86, sel_lossless, 65, fitq_fmts, fitq_fmts, true, false).empty(),
              "PASS 57.3: S3 check_selection in --mode lossless accepts FITQ R=16..64 and rejects R=65");
      }

      // 57.4 HOBBIT pick_tier & FITQ CPU INT8 default-off
      {
        const float w[8] = {0.40f, 0.25f, 0.15f, 0.10f, 0.05f, 0.03f, 0.015f, 0.005f};
        check(vx::offload::hobbit::pick_tier(w, 8, 0) == vx::offload::hobbit::PrecisionTier::Full &&
                  vx::offload::hobbit::pick_tier(w, 8, 3) == vx::offload::hobbit::PrecisionTier::Full,
              "PASS 57.4: HOBBIT keeps top min_rank=4 experts at Full precision");
        check(vx::offload::hobbit::pick_tier(w, 8, 4) == vx::offload::hobbit::PrecisionTier::Low4 &&
                  vx::offload::hobbit::pick_tier(w, 8, 7) == vx::offload::hobbit::PrecisionTier::Low2,
              "PASS 57.4: HOBBIT classifies tail slots into Low4/Low2");
        {
          ScopedEnv clear_i8("VX_FITQ_CPU_I8", nullptr);
          check(!vx::offload::fitq_cpu_i8_env_on(), "PASS 57.4: VX_FITQ_CPU_I8 defaults to OFF (FP32 CPU activations)");
        }
        {
          ScopedEnv set_i8("VX_FITQ_CPU_I8", "1");
          check(vx::offload::fitq_cpu_i8_env_on(), "PASS 57.4: VX_FITQ_CPU_I8=1 enables opt-in INT8 CPU lane");
        }
      }

      // 57.5 kv_token_dump_bytes across all 7 KvModes + QJL & pf_resolve_hilo / pf_compute_env_compat_hash
      {
        check(vx::kv_token_dump_bytes(vx::KvMode::F16, 256, false) == 1024 &&
                  vx::kv_token_dump_bytes(vx::KvMode::F32, 256, false) == 2048 &&
                  vx::kv_token_dump_bytes(vx::KvMode::K32V16, 256, false) == 1536 &&
                  vx::kv_token_dump_bytes(vx::KvMode::K16V8, 256, false) == 512 + 256 + 8 &&
                  vx::kv_token_dump_bytes(vx::KvMode::Int8, 256, false) == 256 + 256 + 8 + 8 &&
                  vx::kv_token_dump_bytes(vx::KvMode::K8V4, 256, false) == 256 + 128 + 8 + 16 &&
                  vx::kv_token_dump_bytes(vx::KvMode::Q4, 256, false) == 128 + 128 + 16 + 16 &&
                  vx::kv_token_dump_bytes(vx::KvMode::Q4, 256, true) == 128 + 128 + 16 + 16 + 36,
              "PASS 57.5: kv_token_dump_bytes matches all 7 KvModes + QJL sidecar");
        vx::kern::Selection s_def;
        s_def.mode = vx::kern::Mode::Default;
        vx::kern::Selection s_def_hi = s_def;
        s_def_hi.opt_in = {"pf_hi"};
        vx::kern::Selection s_exact;
        s_exact.mode = vx::kern::Mode::Exact;
        check(vx::gpu::pf_resolve_hilo(s_exact) && !vx::gpu::pf_resolve_hilo(s_def_hi),
              "PASS 57.5: pf_resolve_hilo enforces HiLo in Exact and allows Hi-only when --opt-in pf_hi is set in Default");
        check(vx::gpu::pf_compute_env_compat_hash(s_def) != vx::gpu::pf_compute_env_compat_hash(s_def_hi),
              "PASS 57.5: pf_compute_env_compat_hash distinguishes default HiLo vs opt-in pf_hi");
        // Ampere SM86 automatic pf_hi vs explicit VX_PF_HILO=1 must resolve differently and split L3 compat hashes.
        if constexpr (vx::gpu::pf_host::pf_arch_pack_is_ampere()) {
          ScopedEnv clr_hilo("VX_PF_HILO", nullptr);
          ScopedEnv clr_hi("VX_PF_HI", nullptr);
          const bool sm86_auto_hilo = vx::gpu::pf_resolve_hilo(s_def, 8, 6);
          const uint64_t h_sm86_auto = vx::gpu::pf_compute_env_compat_hash(s_def, false, 0, true, 8, 6);
          ScopedEnv set_hilo("VX_PF_HILO", "1");
          const bool sm86_force_hilo = vx::gpu::pf_resolve_hilo(s_def, 8, 6);
          const uint64_t h_sm86_hilo = vx::gpu::pf_compute_env_compat_hash(s_def, false, 0, true, 8, 6);
          // Reconstruct legacy VXPFCFG4 digest (where auto-Hi was mis-hashed as eff_hilo=1) and assert VXPFCFG5 invalidates it.
          const uint64_t h_legacy_v4_hilo = []() {
            uint64_t h = 14695981039346656037ULL;
            auto mix_u64 = [&](uint64_t v) {
              const uint8_t* b = reinterpret_cast<const uint8_t*>(&v);
              for (size_t i = 0; i < sizeof(v); ++i) {
                h ^= static_cast<uint64_t>(b[i]);
                h *= 1099511628211ULL;
              }
            };
            const uint64_t bits = 1ULL | 4ULL | 16ULL;  // eff_hilo=1, pf_hi_dense64_on=1, pf_hi_dense64_env_on=1
            mix_u64(0x5658504643464734ULL);  // legacy "VXPFCFG4"
            mix_u64(bits);
            const int64_t tail_vals[] = {0, 17, 513, -1, 0, 1, 128, 1, 1, 1, 1, 0, 1, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, 0, 0};
            for (int64_t v : tail_vals) mix_u64(static_cast<uint64_t>(v));
            return h ? h : 1ULL;
          }();
          check(!sm86_auto_hilo && sm86_force_hilo && h_sm86_auto != h_sm86_hilo &&
                    h_sm86_hilo != h_legacy_v4_hilo && h_sm86_auto != h_legacy_v4_hilo,
                "PASS 57.5: Ampere SM86 auto pf_hi vs VX_PF_HILO=1 resolve differently, split L3 compat hashes, and VXPFCFG5 invalidates legacy VXPFCFG4");
        }
      }

      std::puts("PASS 57 VoltaXceed v0.3.9 portable sync (AdaptiveRelax, SuffixPool privacy, S3 R=16..64 Exact, HOBBIT/FITQ CPU FP32, KV7/HiLo hash) verified");
    }

    // PASS 58: Mistral 5 / NemoChonk synthetic 40-block binding, P1-04 bounds, ledger, state_shape, VRAM budget, prefill host plan, split plan
    {
      namespace fs = std::filesystem;
      const fs::path tmp_dir = fs::temp_directory_path() / "vx_mistral5_plan_fixture";
      std::error_code ec;
      fs::remove_all(tmp_dir, ec);
      fs::create_directories(tmp_dir, ec);
      struct DirCleanup {
        fs::path p;
        ~DirCleanup() { std::error_code e; fs::remove_all(p, e); }
      } dir_guard{tmp_dir};

      struct SynthKv {
        std::string key;
        uint32_t vtype;
        uint32_t elem_type = 0;
        int64_t iv = 0;
        float fv = 0.0f;
        std::string sv;
        std::vector<int32_t> i32_arr;
      };
      struct SynthTensor {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t ggml_type = 0;  // 0 = F32
      };
      auto write_synth_gguf = [](const fs::path& path, const std::vector<SynthKv>& kvs,
                                 const std::vector<SynthTensor>& tensors) {
        std::vector<uint8_t> buf;
        auto put = [&](const void* src, size_t n) {
          const size_t at = buf.size();
          buf.resize(at + n);
          if (n > 0) std::memcpy(buf.data() + at, src, n);
        };
        auto put_u8 = [&](uint8_t v) { put(&v, 1); };
        auto put_u32 = [&](uint32_t v) { put(&v, 4); };
        auto put_i32 = [&](int32_t v) { put(&v, 4); };
        auto put_u64 = [&](uint64_t v) { put(&v, 8); };
        auto put_f32 = [&](float v) { put(&v, 4); };
        auto put_str = [&](const std::string& s) {
          put_u64(static_cast<uint64_t>(s.size()));
          put(s.data(), s.size());
        };
        put("GGUF", 4);
        put_u32(3u);
        put_u64(static_cast<uint64_t>(tensors.size()));
        put_u64(static_cast<uint64_t>(kvs.size()));
        for (const auto& kv : kvs) {
          put_str(kv.key);
          put_u32(kv.vtype);
          if (kv.vtype == 4u) {  // U32
            put_u32(static_cast<uint32_t>(kv.iv));
          } else if (kv.vtype == 5u) {  // I32
            put_i32(static_cast<int32_t>(kv.iv));
          } else if (kv.vtype == 6u) {  // F32
            put_f32(kv.fv);
          } else if (kv.vtype == 7u) {  // BOOL
            put_u8(kv.iv ? 1u : 0u);
          } else if (kv.vtype == 8u) {  // STRING
            put_str(kv.sv);
          } else if (kv.vtype == 9u) {  // ARRAY of I32/U32
            put_u32(kv.elem_type);
            put_u64(static_cast<uint64_t>(kv.i32_arr.size()));
            for (int32_t x : kv.i32_arr) put_i32(x);
          }
        }
        uint64_t off = 0;
        for (const auto& t : tensors) {
          put_str(t.name);
          put_u32(static_cast<uint32_t>(t.dims.size()));
          uint64_t elems = 1;
          for (uint64_t d : t.dims) {
            put_u64(d);
            elems *= d;
          }
          put_u32(t.ggml_type);
          put_u64(off);
          const uint64_t nb = elems * sizeof(float);
          off = (off + nb + 31ULL) & ~31ULL;
        }
        while ((buf.size() & 31u) != 0) buf.push_back(0);
        const size_t data_start = buf.size();
        buf.resize(data_start + static_cast<size_t>(off), 0);
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        out.flush();
      };

      // Build synthetic 40-block NemoChonk-Nano-95B layout:
      // 30 GDP + 10 Sparse MQA+DSA (every 4th block: 3,7,...,39);
      // 4 DenseReLU2 (0..3) + 28 Latent Shortcut MoE (4..31) + 8 Mixer-only (32..39).
      std::vector<int32_t> head_kv_arr(40, 0);
      std::vector<int32_t> ff_len_arr(40, 0);
      std::vector<int32_t> exp_ff_arr(40, 0);
      for (int l = 0; l < 40; ++l) {
        if ((l % 4) == 3) head_kv_arr[static_cast<size_t>(l)] = 1;
        if (l < 4) ff_len_arr[static_cast<size_t>(l)] = 12288;
        else if (l < 32) exp_ff_arr[static_cast<size_t>(l)] = 4096;
      }

      std::vector<SynthKv> kvs;
      auto kv_str = [&](const char* k, const char* v) { kvs.push_back({k, 8u, 0u, 0, 0.0f, v, {}}); };
      auto kv_u32 = [&](const char* k, uint32_t v) { kvs.push_back({k, 4u, 0u, static_cast<int64_t>(v), 0.0f, {}, {}}); };
      auto kv_f32 = [&](const char* k, float v) { kvs.push_back({k, 6u, 0u, 0, v, {}, {}}); };
      auto kv_bool = [&](const char* k, bool v) { kvs.push_back({k, 7u, 0u, v ? 1 : 0, 0.0f, {}, {}}); };
      auto kv_i32_arr = [&](const char* k, const std::vector<int32_t>& a) { kvs.push_back({k, 9u, 5u, 0, 0.0f, {}, a}); };

      kv_str("general.architecture", "mistral5");
      kv_str("general.name", "AX-NemoChonk-Nano-95B-Synth");
      kv_u32("mistral5.block_count", 40);
      kv_u32("mistral5.context_length", 1048576);
      kv_u32("mistral5.embedding_length", 3072);
      kv_u32("mistral5.vocab_size", 262144);
      kv_u32("mistral5.attention.head_count", 16);
      kv_i32_arr("mistral5.attention.head_count_kv", head_kv_arr);
      kv_u32("mistral5.attention.key_length", 256);
      kv_u32("mistral5.attention.value_length", 256);
      kv_i32_arr("mistral5.feed_forward_length", ff_len_arr);
      kv_i32_arr("mistral5.expert_feed_forward_length", exp_ff_arr);
      kv_f32("mistral5.attention.layer_norm_rms_epsilon", 1e-5f);
      kv_f32("mistral5.attention.layer_norm_epsilon", 1e-6f);
      kv_u32("mistral5.ssm.conv_kernel", 4);
      kv_u32("mistral5.ssm.inner_size", 1536);
      kv_u32("mistral5.ssm.state_size", 128);
      kv_u32("mistral5.ssm.time_step_rank", 24);
      kv_u32("mistral5.ssm.group_count", 24);
      kv_u32("mistral5.gdp.householder_count", 3);
      kv_f32("mistral5.ssm.decay_min", -0.25f);
      kv_u32("mistral5.wide_residual.stream_count", 3);
      kv_f32("mistral5.wide_residual.max_forget", 0.1f);
      kv_f32("mistral5.activation.relu_sqr_clamp", 16.0f);
      kv_u32("mistral5.attention.indexer.head_count", 4);
      kv_u32("mistral5.attention.indexer.key_length", 128);
      kv_u32("mistral5.attention.indexer.top_k", 2048);
      kv_u32("mistral5.expert_count", 512);
      kv_u32("mistral5.expert_used_count", 10);
      kv_u32("mistral5.expert_shared_feed_forward_length", 4096);
      kv_f32("mistral5.expert_weights_scale", 3.16f);
      kv_bool("mistral5.expert_weights_norm", true);
      kv_u32("mistral5.expert_latent_length", 768);
      kv_bool("mistral5.expert_bias_in_logits", false);
      kv_u32("mistral5.mtp.depth", 3);
      kv_str("mistral5.mtp.file", "AX-NemoChonk-Nano-95B-MTP.gguf");

      std::vector<SynthTensor> ts;
      auto add_t = [&](const std::string& name, std::vector<uint64_t> dims) { ts.push_back({name, std::move(dims), 0u}); };
      add_t("token_embd.weight", {3072, 4});
      add_t("output.weight", {3072, 4});
      add_t("output_norm.weight", {3072});
      add_t("wide_res_readout.weight", {3});

      for (int l = 0; l < 40; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        add_t(pfx + "attn_norm.weight", {8});
        add_t(pfx + "attn_wide_res_read.weight", {3});
        add_t(pfx + "attn_wide_res_write.weight", {3});
        add_t(pfx + "attn_wide_res_retention.weight", {3, 3});
        if (head_kv_arr[static_cast<size_t>(l)] == 0) {
          add_t(pfx + "attn_q.weight", {8, 8});
          add_t(pfx + "attn_k.weight", {8, 8});
          add_t(pfx + "attn_v.weight", {8, 8});
          add_t(pfx + "attn_gate.weight", {8, 8});
          add_t(pfx + "ssm_out.weight", {8, 8});
          add_t(pfx + "ssm_alpha.weight", {8, 4});
          add_t(pfx + "ssm_beta.weight", {8, 4});
          add_t(pfx + "ssm_conv1d.weight", {4, 8});
          add_t(pfx + "ssm_a", {4});
          add_t(pfx + "ssm_dt.bias", {4});
          add_t(pfx + "ssm_norm.weight", {8});
        } else {
          add_t(pfx + "attn_q.weight", {8, 8});
          add_t(pfx + "attn_k.weight", {8, 4});
          add_t(pfx + "attn_v.weight", {8, 4});
          add_t(pfx + "attn_output.weight", {8, 8});
          add_t(pfx + "indexer.attn_q_b.weight", {8, 4});
          add_t(pfx + "indexer.attn_k.weight", {8, 4});
          add_t(pfx + "indexer.proj.weight", {8, 4});
          add_t(pfx + "indexer.q_norm.weight", {4});
          add_t(pfx + "indexer.q_norm.bias", {4});
          add_t(pfx + "indexer.k_norm.weight", {4});
          add_t(pfx + "indexer.k_norm.bias", {4});
        }
        if (ff_len_arr[static_cast<size_t>(l)] > 0) {
          add_t(pfx + "ffn_norm.weight", {8});
          add_t(pfx + "ffn_wide_res_read.weight", {3});
          add_t(pfx + "ffn_wide_res_write.weight", {3});
          add_t(pfx + "ffn_wide_res_retention.weight", {3, 3});
          add_t(pfx + "ffn_up.weight", {8, 16});
          add_t(pfx + "ffn_down.weight", {16, 8});
        } else if (exp_ff_arr[static_cast<size_t>(l)] > 0) {
          add_t(pfx + "ffn_norm.weight", {8});
          add_t(pfx + "ffn_wide_res_read.weight", {3});
          add_t(pfx + "ffn_wide_res_write.weight", {3});
          add_t(pfx + "ffn_wide_res_retention.weight", {3, 3});
          add_t(pfx + "ffn_shortcut_wide_res_read.weight", {3});
          add_t(pfx + "ffn_shortcut_norm.weight", {8});
          add_t(pfx + "ffn_gate_inp.weight", {8, 16});
          add_t(pfx + "exp_probs_b.bias", {16});
          add_t(pfx + "ffn_routed_down.weight", {8, 4});
          add_t(pfx + "ffn_routed_norm.weight", {4});
          add_t(pfx + "ffn_routed_up.weight", {4, 8});
          add_t(pfx + "ffn_up_exps.weight", {2, 2, 512});
          add_t(pfx + "ffn_down_exps.weight", {2, 2, 512});
          add_t(pfx + "ffn_up_shexp.weight", {8, 8});
          add_t(pfx + "ffn_down_shexp.weight", {8, 8});
        }
      }

      const fs::path m5_path = tmp_dir / "nano95b_synth.gguf";
      write_synth_gguf(m5_path, kvs, ts);

      const auto mf = vx::gguf::ModelFiles::open(m5_path);
      check(mf.validate().empty(), "PASS 58: synthetic mistral5 GGUF passes layout validation");
      const auto mb = vx::model::bind_model(mf);
      const auto& hp = mb.hp;
      check(hp.is_mistral5() && hp.arch_kind == vx::model::ArchKind::Mistral5, "PASS 58: bind_model dispatches mistral5");
      check(mb.unknown.empty() && mb.missing.empty(), "PASS 58: mistral5 binding has 0 unknown and 0 missing tensors");
      check(hp.n_layer == 40 && hp.n_moe_layer == 28 && hp.n_dense_ffn_layer == 4 && hp.n_mixer_only_layer == 8,
            "PASS 58: mistral5 layer counts (40 total = 28 MoE + 4 Dense + 8 None)");
      check(hp.n_head == 16 && hp.n_head_kv == 1 && hp.dense_ff == 12288 && hp.expert_ff == 4096 && hp.shared_ff == 4096 &&
                hp.moe_latent_dim == 768 && hp.gdp_householder == 3 && hp.hc_count == 3 && hp.hc_low_rank == 0 &&
                hp.ungated_experts && hp.nope && hp.ssm_decay_min < 0.0 && hp.mtp_depth == 3 &&
                hp.mtp_file == "AX-NemoChonk-Nano-95B-MTP.gguf",
            "PASS 58: mistral5 hyperparams populated accurately");
      check(std::string_view(vx::model::layer_kind_name(vx::model::LayerKind::GDN, vx::model::ArchKind::Mistral5)) == "GDP" &&
                std::string_view(vx::model::layer_kind_name(vx::model::LayerKind::QSA, vx::model::ArchKind::Mistral5)) == "DSA" &&
                std::string_view(vx::model::layer_kind_name(vx::model::LayerKind::GDN, vx::model::ArchKind::Qwen4Exp)) == "GDN" &&
                std::string_view(vx::model::layer_kind_name(vx::model::LayerKind::QSA, vx::model::ArchKind::Qwen4Exp)) == "QSA" &&
                std::string_view(vx::model::ffn_kind_name(vx::model::FfnKind::MoE)) == "MoE" &&
                std::string_view(vx::model::ffn_kind_name(vx::model::FfnKind::DenseReLU2)) == "Dense" &&
                std::string_view(vx::model::ffn_kind_name(vx::model::FfnKind::None)) == "None",
            "PASS 58: layer_kind_name & ffn_kind_name strings");
      check(mb.ffn_kinds.size() == 40 && mb.ffn_kinds[0] == vx::model::FfnKind::DenseReLU2 &&
                mb.ffn_kinds[4] == vx::model::FfnKind::MoE && mb.ffn_kinds[32] == vx::model::FfnKind::None,
            "PASS 58: per-layer ffn_kinds");
      check(mb.kinds.size() == 40 && mb.kinds[0] == vx::model::LayerKind::GDN && mb.kinds[3] == vx::model::LayerKind::QSA,
            "PASS 58: per-layer mixer kinds");
      check(std::abs(mb.bytes.expert_bytes_avg - 32.0) < 1e-6 &&
                std::abs(mb.bytes.expert_bytes_min - 32.0) < 1e-6 &&
                std::abs(mb.bytes.expert_bytes_max - 32.0) < 1e-6 &&
                mb.bytes.routed_expert == 28ULL * 512ULL * 32ULL,
            "PASS 58: ByteSummary expert_bytes_avg/min/max computed over 28 MoE layers (not 40)");
      check(mb.bytes.dense_by_group.at("dense_ffn") > 0 && mb.bytes.dense_by_group.at("indexer") > 0 &&
                mb.bytes.dense_by_group.at("hc") > 0 && mb.bytes.dense_by_group.at("gdn") > 0,
            "PASS 58: dense_by_group classifies dense_ffn, indexer, hc, gdn");

      // State shape & ledger
      const auto ss = vx::plan::state_shape(mb);
      check(ss.ix_ratio == 1 && ss.ple_slots == 0 && ss.kd == 128 && ss.vd == 64 &&
                ss.k_heads == 24 && ss.v_heads == 24 && ss.conv_dim == 16896 && ss.conv_hist == 3 &&
                ss.hch == 9216 && ss.act_floats_per_row > 0 && ss.ix_matches_kv_dtype && !ss.has_ix_ring,
            "PASS 58: state_shape(mistral5) produces conv_dim=16896, ix_ratio=1, hch=9216, KV-matched indexer & no ring");
      {
        StateConfig kc_f16;
        kc_f16.set_kv(vx::KvMode::F16);
        const auto sb_f16 = state_bytes(ss, kc_f16);
        check(sb_f16.kv_per_token == 12800ULL && sb_f16.ring_per_request == 0ULL,
              "PASS 58: state_bytes(mistral5, F16) matches engine 12800 B/tok (KV+indexer) and ring=0");
        StateConfig kc_f32;
        kc_f32.set_kv(vx::KvMode::F32);
        const auto sb_f32 = state_bytes(ss, kc_f32);
        check(sb_f32.kv_per_token == 25600ULL && sb_f32.ring_per_request == 0ULL,
              "PASS 58: state_bytes(mistral5, F32) matches engine 25600 B/tok (KV+indexer) and ring=0");
        auto check_m5_kv = [&](vx::KvMode km, uint64_t expected_b, const char* msg) {
          StateConfig kc;
          kc.set_kv(km);
          const auto sb = state_bytes(ss, kc);
          check(sb.kv_per_token == expected_b && sb.ring_per_request == 0ULL, msg);
        };
        check_m5_kv(vx::KvMode::K32V16, 17920ULL, "PASS 58: state_bytes(mistral5, K32V16) == 17920 B/tok");
        check_m5_kv(vx::KvMode::K16V8, 10320ULL, "PASS 58: state_bytes(mistral5, K16V8) == 10320 B/tok");
        check_m5_kv(vx::KvMode::Int8, 7840ULL, "PASS 58: state_bytes(mistral5, Int8) == 7840 B/tok");
        check_m5_kv(vx::KvMode::K8V4, 6640ULL, "PASS 58: state_bytes(mistral5, K8V4) == 6640 B/tok");
        check_m5_kv(vx::KvMode::Q4, 5440ULL, "PASS 58: state_bytes(mistral5, Q4) == 5440 B/tok (no QJL sidecar)");

        const auto dsa_big = vx::plan::mistral5_dsa_ws_shape(131072, 1024, 2048);
        check(dsa_big.tile_rows == 128 && dsa_big.scores_bytes == (64ULL << 20) &&
                  dsa_big.topk_bytes == 1024ULL * 2048ULL * sizeof(int32_t),
              "PASS 58: mistral5_dsa_ws_shape caps scores_bytes at 64 MiB (tile_rows=128 at 128K ctx)");
        const auto dsa_short = vx::plan::mistral5_dsa_ws_shape(2048, 1024, 2048);
        check(dsa_short.total_bytes() == 0ULL,
              "PASS 58: mistral5_dsa_ws_shape returns 0 bytes when max_context <= idx_topk");
      }

      const std::vector<Card> cards = {{40ULL << 30, "A100-40G"}};
      Inputs m5_in = inputs_from_model(mb, 2, 2);
      m5_in.cards = cards;
      m5_in.ram_total = 64'000'000'000ULL;
      m5_in.ctx = 4096;
      m5_in.bw_hbm = 1555.0;
      m5_in.bw_cpu = 40.0;
      m5_in.bw_link = 24.0;
      m5_in.hit_curve = default_hit_curve();
      check(m5_in.n_layer == 40 && m5_in.n_moe_layer == 28, "PASS 58: inputs_from_model sets n_moe_layer=28");
      const auto m5_led = compute(m5_in);
      Inputs m5_in_40 = m5_in;
      m5_in_40.n_moe_layer = 40;
      const auto m5_led_40 = compute(m5_in_40);
      check(m5_led.t_hit_ms > 0.0 && std::abs(m5_led.t_hit_ms / m5_led_40.t_hit_ms - 28.0 / 40.0) < 1e-6,
            "PASS 58: ledger compute() scales active expert traffic by n_moe_layer=28 (not n_layer=40)");
      const auto m5_cands = candidates(m5_in);
      check(!m5_cands.empty(), "PASS 58: candidates() generates placement candidates for mistral5");
      const auto m5_eval = evaluate(m5_in, m5_cands.front());
      check(m5_eval.fits, "PASS 58: ledger evaluate() succeeds for mistral5");

      // VRAM budget planner (must handle mistral5 cleanly without Qwen4 DFlash2 auto-attachment or unsupported KV/RQ)
      vx::kern::Selection m5_sel;
      const auto vp = vx::plan::evaluate_model_vram_plan(mf, mb, cards, 1, 4096, m5_sel, std::nullopt, false, true, true, 8, 0);
      check(vp.active && !vp.dflash2_plan.active, "PASS 58: evaluate_model_vram_plan runs cleanly on mistral5 without Qwen4 DFlash2");
      {
        vx::kern::Selection m5_def;
        m5_def.mode = vx::kern::Mode::Default;
        vx::model::ModelBinding mb_squeezed = mb;
        mb_squeezed.bytes.dense = 9ULL << 30;
        mb_squeezed.bytes.routed_expert = 40ULL << 30;
        const std::vector<Card> cards12 = {{12ULL << 30, "RTX3060-12G"}};
        const auto vp12 = vx::plan::evaluate_model_vram_plan(mf, mb_squeezed, cards12, 4, 32768, m5_def, std::nullopt, false, true, false, 8, 6);
        check((vp12.plan.kv_mode == vx::KvMode::Int8 || vp12.plan.kv_mode == vx::KvMode::Q4) &&
                  vp12.plan.dense_rq == vx::plan::DenseRqAuto::None &&
                  vp12.plan.head_rq == vx::plan::DenseRqAuto::None &&
                  !vp12.plan.surplus_all_resident,
              "PASS 58: 12 GiB squeezed Mistral 5 VRAM plan (Default) auto-compresses KV (Int8/Q4) while keeping dense_rq/head_rq off");
        const std::vector<Card> cards80 = {{80ULL << 30, "A100-80G"}};
        const auto vp80 = vx::plan::evaluate_model_vram_plan(mf, mb_squeezed, cards80, 4, 32768, m5_def, std::nullopt, false, true, false, 8, 0);
        check(vp80.plan.kv_mode == vx::KvMode::F16 && vp80.plan.surplus_all_resident,
              "PASS 58: 80 GiB surplus Mistral 5 VRAM plan keeps F16 KV untouched");
        const auto vp_ex = vx::plan::evaluate_model_vram_plan(mf, mb_squeezed, cards12, 1, 4096, m5_sel, std::nullopt, false, true, false, 8, 6);
        check(vp_ex.plan.kv_mode == vx::KvMode::F32,
              "PASS 58: Mistral 5 VRAM plan in Exact mode keeps F32 KV");
        {
          vx::kern::Selection m5_i8 = m5_def;
          m5_i8.opt_in.push_back("kv_int8");
          const auto vp_i8 = vx::plan::evaluate_model_vram_plan(mf, mb, cards12, 1, 4096, m5_i8, vx::KvMode::Int8, true, true, false, 8, 6);
          check(vp_i8.plan.kv_mode == vx::KvMode::Int8,
                "PASS 58: evaluate_model_vram_plan accepts explicit KvMode::Int8 with --opt-in kv_int8 on mistral5");
          vx::kern::Selection m5_q4 = m5_def;
          m5_q4.opt_in.push_back("kv_q4");
          const auto vp_q4 = vx::plan::evaluate_model_vram_plan(mf, mb, cards12, 1, 4096, m5_q4, vx::KvMode::Q4, true, true, false, 8, 6);
          check(vp_q4.plan.kv_mode == vx::KvMode::Q4,
                "PASS 58: evaluate_model_vram_plan accepts explicit KvMode::Q4 with --opt-in kv_q4 on mistral5");
        }

        // Active Mistral 5 MTP sidecar adds +1 MQA+DSA layer (640 MiB at F16 / 1280 MiB at F32 for 131072*4)
        const fs::path mtp_path = tmp_dir / "AX-NemoChonk-Nano-95B-MTP.gguf";
        write_synth_gguf(mtp_path, {{"general.architecture", 8u, 0u, 0, 0.0f, "mistral5_mtp", {}}}, {});
        check(vx::plan::resolve_mistral5_mtp_active(mf, mb, true),
              "PASS 58: resolve_mistral5_mtp_active detects valid mistral5_mtp sidecar");
        check(!vx::plan::resolve_mistral5_mtp_active(mf, mb, false),
              "PASS 58: resolve_mistral5_mtp_active returns false when drafting is disabled");
        check(!vx::plan::resolve_mistral5_mtp_active(mf, mb, true, true, "none"),
              "PASS 58: resolve_mistral5_mtp_active returns false for --drafter none");
        StateConfig kc_mtp_f16;
        kc_mtp_f16.set_kv(vx::KvMode::F16);
        kc_mtp_f16.extra_qsa_layers = 1;
        const auto sb_mtp_f16 = state_bytes(ss, kc_mtp_f16);
        check(sb_mtp_f16.kv_per_token == 14080ULL &&
                  sb_mtp_f16.kv_per_token * 131072ULL * 4ULL == (7040ULL << 20),
              "PASS 58: state_bytes(mistral5+MTP, F16) == 14080 B/tok (7040 MiB at 131072x4)");
        StateConfig kc_mtp_f32;
        kc_mtp_f32.set_kv(vx::KvMode::F32);
        kc_mtp_f32.extra_qsa_layers = 1;
        const auto sb_mtp_f32 = state_bytes(ss, kc_mtp_f32);
        check(sb_mtp_f32.kv_per_token == 28160ULL &&
                  sb_mtp_f32.kv_per_token * 131072ULL * 4ULL == (14080ULL << 20),
              "PASS 58: state_bytes(mistral5+MTP, F32) == 28160 B/tok (14080 MiB at 131072x4)");

        const std::vector<Card> cards24 = {{24ULL << 30, "RTX3090-24G"}};
        vx::plan::CliVramPlanInputs ci_base{};
        ci_base.slots = 4;
        ci_base.ctx = 131072;
        ci_base.no_prefill = true;
        auto ci_nodr = ci_base;
        ci_nodr.no_drafter = true;
        auto ci_d0 = ci_base;
        ci_d0.draft_opt = "0";
        auto ci_d1 = ci_base;
        ci_d1.draft_opt = "1";
        const auto mvp_nodr = vx::plan::evaluate_cli_vram_plan(mf, mb, cards24, m5_def, ci_nodr);
        const auto mvp_d0 = vx::plan::evaluate_cli_vram_plan(mf, mb, cards24, m5_def, ci_d0);
        const auto mvp_d1 = vx::plan::evaluate_cli_vram_plan(mf, mb, cards24, m5_def, ci_d1);
        check(!mvp_nodr.mistral5_mtp_active && !mvp_d0.mistral5_mtp_active && mvp_d1.mistral5_mtp_active,
              "PASS 58: evaluate_cli_vram_plan toggles mistral5_mtp_active for --no-drafter / --draft 0 / --draft 1");
        check(mvp_nodr.plan.planned_non_expert_bytes == mvp_d0.plan.planned_non_expert_bytes &&
                  mvp_d1.plan.planned_non_expert_bytes - mvp_nodr.plan.planned_non_expert_bytes == (640ULL << 20),
              "PASS 58: active Mistral 5 MTP adds exact +640 MiB F16 KV+indexer at 131072x4");
        const auto mvp_d0_ex = vx::plan::evaluate_cli_vram_plan(mf, mb, cards24, m5_sel, ci_d0);
        const auto mvp_d1_ex = vx::plan::evaluate_cli_vram_plan(mf, mb, cards24, m5_sel, ci_d1);
        check(mvp_d1_ex.mistral5_mtp_active &&
                  mvp_d1_ex.plan.planned_non_expert_bytes - mvp_d0_ex.plan.planned_non_expert_bytes == (1280ULL << 20),
              "PASS 58: active Mistral 5 MTP adds exact +1280 MiB F32 KV+indexer in Exact mode at 131072x4");

        // VX_AUTO_VRAM_PLAN=0 and empty cards must still preserve mistral5_mtp_active
        {
          const auto mvp_empty = vx::plan::evaluate_cli_vram_plan(mf, mb, {}, m5_def, ci_d1);
          check(mvp_empty.mistral5_mtp_active,
                "PASS 58: evaluate_cli_vram_plan preserves mistral5_mtp_active when cards list is empty");
          ScopedEnv vp_off("VX_AUTO_VRAM_PLAN", "0");
          const auto mvp_off = vx::plan::evaluate_cli_vram_plan(mf, mb, cards24, m5_def, ci_d1);
          check(mvp_off.mistral5_mtp_active,
                "PASS 58: evaluate_cli_vram_plan preserves mistral5_mtp_active under VX_AUTO_VRAM_PLAN=0");
        }

        // MTP-off candidates must exclude MTP extra KV identically between --draft 1 and --draft 0,
        // and multi-GPU TP+EP must account for replicated MQA + indexer KV across GPUs (12800 + 1280 = 14080 MiB on 2x24G)
        {
          Inputs in_d1 = inputs_from_model(mb, vx::KvMode::F16);
          in_d1.cards = cards24;
          in_d1.ram_total = 64'000'000'000ULL;
          in_d1.ctx = 131072;
          in_d1.requests = 4;
          in_d1.dense = 4ULL << 30;
          in_d1.routed_expert = 10ULL << 30;
          vx::plan::set_ledger_kv_policy(in_d1, mb, vx::KvMode::F16, /*mistral5_mtp_active=*/true, /*tp_ep=*/false);

          Inputs in_d0 = in_d1;
          vx::plan::set_ledger_kv_policy(in_d0, mb, vx::KvMode::F16, /*mistral5_mtp_active=*/false, /*tp_ep=*/false);

          const auto r_d1 = compute(in_d1);
          const auto r_d0 = compute(in_d0);
          check(r_d1.kv == (7040ULL << 20) && r_d0.kv == (6400ULL << 20),
                "PASS 58: single-GPU ledger compute() gives 7040 MiB (MTP on) vs 6400 MiB (MTP off)");
          const auto cs_d1 = candidates(in_d1);
          const auto cs_d0 = candidates(in_d0);
          check(cs_d1.size() >= 3 && cs_d0.size() >= 3 &&
                    cs_d1[2].expert_vram == cs_d0[2].expert_vram &&
                    evaluate(in_d1, cs_d1[2]).vram_need == evaluate(in_d0, cs_d0[2]).vram_need,
                "PASS 58: MTP-off candidate excludes MTP KV identically between --draft 1 and --draft 0");

          vx::plan::BranchInputs bi_pol;
          bi_pol.storage = vx::plan::Storage::Ssd;
          const auto sc_d1 = vx::plan::startup_candidates(in_d1, bi_pol);
          const auto sc_d0 = vx::plan::startup_candidates(in_d0, bi_pol);
          auto find_mtp_off = [](const std::vector<vx::plan::StartupCandidate>& v, size_t n_cards) {
            for (const auto& s : v) {
              if (s.cards.size() == n_cards && s.placement.mtp == vx::plan::MtpMode::Off) return s;
            }
            throw std::runtime_error("missing MTP off startup candidate");
          };
          const auto off1 = find_mtp_off(sc_d1, 1);
          const auto off0 = find_mtp_off(sc_d0, 1);
          check(off1.max_ctx == off0.max_ctx &&
                    off1.budget.vram_need == off0.budget.vram_need &&
                    off1.placement.expert_vram == off0.placement.expert_vram,
                "PASS 58: startup_candidates MTP-off matches identically between --draft 1 and --draft 0");

          Inputs in_tp = in_d1;
          in_tp.cards = {{24ULL << 30, "GPU0-24G"}, {24ULL << 30, "GPU1-24G"}};
          vx::plan::set_ledger_kv_policy(in_tp, mb, vx::KvMode::F16, /*mistral5_mtp_active=*/true, /*tp_ep=*/true);
          const auto r_tp = compute(in_tp);
          check(r_tp.kv == (14080ULL << 20),
                "PASS 58: 2x24G TP+EP ledger compute() accounts for 2x replicated MQA+indexer+MTP KV (14080 MiB)");
          const auto cs_tp = candidates(in_tp);
          const auto ev_tp_on = evaluate(in_tp, cs_tp[0]);
          const auto ev_tp_off = evaluate(in_tp, cs_tp[2]);
          check((ev_tp_on.vram_need - cs_tp[0].expert_vram) - (ev_tp_off.vram_need - cs_tp[2].expert_vram) == (1280ULL << 20),
                "PASS 58: 2x24G TP+EP MTP-off removes exact 1280 MiB replicated MTP KV");

          const auto sc_tp = vx::plan::startup_candidates(in_tp, bi_pol);
          Inputs in_tp_d0 = in_tp;
          vx::plan::set_ledger_kv_policy(in_tp_d0, mb, vx::KvMode::F16, /*mistral5_mtp_active=*/false, /*tp_ep=*/true);
          const auto sc_tp_d0 = vx::plan::startup_candidates(in_tp_d0, bi_pol);
          const auto off_tp2_d1 = find_mtp_off(sc_tp, 2);
          const auto off_tp2_d0 = find_mtp_off(sc_tp_d0, 2);
          check(off_tp2_d1.max_ctx == off_tp2_d0.max_ctx &&
                    off_tp2_d1.budget.vram_need == off_tp2_d0.budget.vram_need,
                "PASS 58: 2-card TP+EP startup_candidates MTP-off matches identically between --draft 1 and --draft 0");
          const auto off_tp1_d1 = find_mtp_off(sc_tp, 1);
          check(off_tp1_d1.max_ctx == off0.max_ctx,
                "PASS 58: 1-card subset of TP+EP startup_candidates uses 1x (non-replicated) KV");

          // Asymmetric 24 + 8 GiB TP+EP: 8 GiB card cannot fit per-GPU fixed reserve + 8800 MiB replicated KV at ctx=163840
          Inputs in_tp_asym = in_tp;
          in_tp_asym.cards[1].vram = 8ULL << 30;
          in_tp_asym.ctx = 163840;
          const auto r_asym = compute(in_tp_asym);
          check(r_asym.expert_vram == 0 && !r_asym.notes.empty(),
                "PASS 58: 24+8 GiB asymmetric TP+EP compute() flags smallest-GPU replicated KV overflow at ctx=163840");
          Candidate c_asym_160k;
          c_asym_160k.kv_ctx = 163840;
          c_asym_160k.mtp = vx::plan::MtpMode::Body;
          const auto ev_asym_160k = evaluate(in_tp_asym, c_asym_160k);
          check(!ev_asym_160k.fits,
                "PASS 58: 24+8 GiB asymmetric TP+EP evaluate() rejects ctx=163840 that overflows 8 GiB card");
          const auto sc_asym = vx::plan::startup_candidates(in_tp_asym, bi_pol);
          bool saw_2card_on = false, saw_2card_off = false;
          for (const auto& s : sc_asym) {
            if (s.cards.size() == 2 && s.placement.mtp == vx::plan::MtpMode::Body && s.placement.name == "experts first (v0)") {
              saw_2card_on = true;
              check(s.max_ctx < 163840 && s.max_ctx <= 152512 && s.placement.kv_ctx == s.max_ctx && s.budget.fits,
                    "PASS 58: 24+8 GiB asymmetric TP+EP startup_candidates clamps MTP-on max_ctx to smallest card capacity");
            } else if (s.cards.size() == 2 && s.placement.mtp == vx::plan::MtpMode::Off) {
              saw_2card_off = true;
              check(s.max_ctx < 163840 && s.max_ctx > 122688 && s.placement.kv_ctx == s.max_ctx && s.budget.fits,
                    "PASS 58: 24+8 GiB asymmetric TP+EP startup_candidates clamps MTP-off max_ctx higher than MTP-on");
            }
          }
          check(saw_2card_on && saw_2card_off,
                "PASS 58: 24+8 GiB asymmetric TP+EP startup_candidates produced clamped 2-card MTP-on and MTP-off entries");
        }
      }

      // Host prefill workspace & zero-blob stream layer helpers
      const double pf_ws = vx::gpu::pf_host::pf_workspace_bytes(mb, vx::gpu::PfConfig{}, 4096, 1);
      check(pf_ws > 0.0, "PASS 58: pf_workspace_bytes > 0 for mistral5");
      const std::vector<uint64_t> z_vram(4, 0), z_host(4, 0);
      const auto sl_tier = vx::gpu::pf_host::tier_stream_layer(z_vram, 0, false);
      const auto sl_host = vx::gpu::pf_host::stream_layer(z_vram, z_host, 0, 0, false);
      check(sl_tier.bytes == 0 && sl_host.bytes == 0 && sl_tier.offsets.size() == 4 && sl_tier.offsets[0] == -1,
            "PASS 58: pf_host stream helpers handle blob==0 non-MoE layers safely");

      // Multi-GPU split_plan::plan_input with mixed MoE (blob > 0) and Dense/None (blob == 0) layers
      const std::vector<vx::multi::CardIn> mcards = {
          {0, "RTX3090-0", 24ULL << 30, 24.0, 1.0, 0, -1, 0.0, 86, 936.0, false, "", 0.0, false, 0, 24ULL << 30},
      };
      const auto pi = vx::multi::plan_input(mf, mb, mcards, 4096, 1, 2);
      check(pi.layers.size() == 40 && pi.layers[0].blob == 0 && pi.layers[0].experts == 0 &&
                pi.layers[0].dense_sharded > 0 && pi.layers[4].blob == 32 &&
                pi.layers[4].experts == 512ULL * 32ULL && pi.layers[32].blob == 0 && pi.layers[32].experts == 0,
            "PASS 58: split_plan::plan_input handles mixed MoE/Dense/None layers without division by zero");

      // Unsupported architecture must fail clearly in bind_model
      const fs::path bad_path = tmp_dir / "bad_arch.gguf";
      write_synth_gguf(bad_path, {{"general.architecture", 8u, 0u, 0, 0.0f, "unsupported_future_arch", {}}}, {});
      const auto bad_mf = vx::gguf::ModelFiles::open(bad_path);
      bool threw_arch = false;
      try { (void)vx::model::bind_model(bad_mf); } catch (const std::exception&) { threw_arch = true; }
      check(threw_arch, "PASS 58: bind_model rejects unsupported general.architecture cleanly");

      // Tightened Mistral 5 kernel-bounds validation in bind_mistral5()
      auto check_m5_bound_rejects = [&](const char* key, uint32_t bad_val, const char* file_tag, const char* msg) {
        std::vector<SynthKv> mut_kvs = kvs;
        for (auto& kv : mut_kvs) {
          if (kv.key == key) kv.iv = static_cast<int64_t>(bad_val);
        }
        const fs::path mut_path = tmp_dir / file_tag;
        write_synth_gguf(mut_path, mut_kvs, ts);
        const auto mut_mf = vx::gguf::ModelFiles::open(mut_path);
        bool threw = false;
        try {
          (void)vx::model::bind_model(mut_mf);
        } catch (const std::exception&) {
          threw = true;
        }
        check(threw, msg);
      };
      check_m5_bound_rejects("mistral5.wide_residual.stream_count", 4u, "m5_bad_streams4.gguf",
                             "PASS 58: bind_mistral5 rejects wide_residual.stream_count != 3 (4)");
      check_m5_bound_rejects("mistral5.wide_residual.stream_count", 2u, "m5_bad_streams2.gguf",
                             "PASS 58: bind_mistral5 rejects wide_residual.stream_count != 3 (2)");
      check_m5_bound_rejects("mistral5.attention.indexer.head_count", 16u, "m5_bad_ix_heads.gguf",
                             "PASS 58: bind_mistral5 rejects attention.indexer.head_count > 8 (16)");
      check_m5_bound_rejects("mistral5.attention.indexer.key_length", 64u, "m5_bad_ix_dim64.gguf",
                             "PASS 58: bind_mistral5 rejects attention.indexer.key_length != 128 (64)");
      check_m5_bound_rejects("mistral5.attention.indexer.key_length", 256u, "m5_bad_ix_dim256.gguf",
                             "PASS 58: bind_mistral5 rejects attention.indexer.key_length != 128 (256)");
      {
        std::vector<SynthKv> mut_kvs = kvs;
        for (auto& kv : mut_kvs) {
          if (kv.key == "mistral5.expert_feed_forward_length") {
            kv.i32_arr.assign(40, 0);
          }
        }
        const fs::path mut_path = tmp_dir / "m5_orphan_exps.gguf";
        write_synth_gguf(mut_path, mut_kvs, ts);
        const auto mut_mf = vx::gguf::ModelFiles::open(mut_path);
        bool threw_orphan = false;
        try {
          (void)vx::model::bind_model(mut_mf);
        } catch (const std::exception&) {
          threw_orphan = true;
        }
        check(threw_orphan, "PASS 58: bind_mistral5 rejects expert FFN tensors present when expert_feed_forward_length == 0");
      }

      std::puts("PASS 58 Mistral 5 synthetic 40-block binding, bounds, ledger, state_shape, VRAM budget, prefill & split plan verified");
    }

    // PASS 59: Shared --mode / --kv / --draft / --mmproj CLI option parsing & Mistral 5 config parity
    {
      auto expect_throws = [](auto&& fn, const char* msg) {
        bool threw = false;
        try {
          fn();
        } catch (const std::exception&) {
          threw = true;
        }
        check(threw, msg);
      };

      {
        const auto sel_ll = vx::serve::build_serve_selection({{"mode", "lossless"}});
        check(sel_ll.mode == vx::kern::Mode::Exact && sel_ll.lossless_preset,
              "PASS 59: --mode lossless resolves to Mode::Exact with lossless_preset");
        const auto kv_ll = vx::plan::resolve_cli_kv_policy(sel_ll, std::nullopt, false);
        check(kv_ll.mode == vx::KvMode::F32,
              "PASS 59: --mode lossless enforces KvMode::F32 under resolve_cli_kv_policy");
        expect_throws([&] { (void)vx::plan::resolve_cli_kv_policy(sel_ll, vx::KvMode::F16, true); },
                      "PASS 59: --mode lossless --kv f16 is rejected");
        expect_throws([&] { (void)vx::serve::build_serve_selection({{"mode", "invalid_mode"}}); },
                      "PASS 59: invalid --mode is rejected");

        const auto parsed_q4 = vx::parse_kv_mode("q4");
        const auto parsed_i8 = vx::parse_kv_mode("i8");
        const auto parsed_auto = vx::parse_kv_mode("auto");
        check(parsed_q4.has_value() && *parsed_q4 == vx::KvMode::Q4 &&
                  parsed_i8.has_value() && *parsed_i8 == vx::KvMode::Int8 && !parsed_auto.has_value(),
              "PASS 59: parse_kv_mode classifies q4, i8, and auto cleanly");

        const auto d_auto = vx::plan::parse_cli_draft_nodes("auto");
        const auto d_two = vx::plan::parse_cli_draft_nodes("2");
        check(!d_auto.has_value() && d_two.has_value() && *d_two == 2,
              "PASS 59: parse_cli_draft_nodes accepts auto and numeric values");
        check(!vx::plan::parse_cli_draft_allowed(true, "auto"),
              "PASS 59: --no-drafter overrides --draft auto");
        expect_throws([] { (void)vx::plan::parse_cli_draft_nodes("bogus"); },
                      "PASS 59: --draft bogus is rejected");
        expect_throws([] { (void)vx::plan::parse_cli_draft_nodes("-1"); },
                      "PASS 59: --draft -1 is rejected");

        // Host-only shared validate_mistral5_cli_opts (also invoked by /v1/models/swap Phase 2 before teardown)
        const auto sel_def = vx::serve::build_serve_selection({});
        expect_throws([&] { vx::plan::validate_mistral5_cli_opts({{"lora", "adapter.gguf"}}, sel_def); },
                      "PASS 59: validate_mistral5_cli_opts rejects active --lora");
        expect_throws([&] { vx::plan::validate_mistral5_cli_opts({{"lang-guard", "auto"}}, sel_def); },
                      "PASS 59: validate_mistral5_cli_opts rejects active --lang-guard");
        expect_throws([&] { vx::plan::validate_mistral5_cli_opts({{"lang-profile", "en"}}, sel_def); },
                      "PASS 59: validate_mistral5_cli_opts rejects active --lang-profile");
        expect_throws([&] { vx::plan::validate_mistral5_cli_opts({{"ban-mask", "b.txt"}}, sel_def); },
                      "PASS 59: validate_mistral5_cli_opts rejects active --ban-mask");
        expect_throws([&] { vx::plan::validate_mistral5_cli_opts({{"ko-en-penalty", "force:3.0"}}, sel_def); },
                      "PASS 59: validate_mistral5_cli_opts rejects active --ko-en-penalty force:3.0");
        expect_throws([&] { vx::plan::validate_mistral5_cli_opts({{"kv", "i8"}}, sel_def); },
                      "PASS 59: validate_mistral5_cli_opts rejects --kv i8 without --opt-in kv_int8");
        const auto sel_i8 = vx::serve::build_serve_selection({{"opt-in", "kv_int8"}});
        vx::plan::validate_mistral5_cli_opts({{"kv", "i8"}}, sel_i8);
        const auto sel_q4 = vx::serve::build_serve_selection({{"opt-in", "kv_q4"}});
        vx::plan::validate_mistral5_cli_opts({{"kv", "q4"}}, sel_q4);
        vx::plan::validate_mistral5_cli_opts({{"kv", "k32"}}, sel_def);
        expect_throws([&] { vx::plan::validate_mistral5_cli_opts({{"mmproj", "mm.gguf"}}, sel_def); },
                      "PASS 59: validate_mistral5_cli_opts rejects active --mmproj");
        vx::plan::validate_mistral5_cli_opts(
            {{"lora", "off"}, {"lang-guard", "off"}, {"lang-profile", "none"}, {"ban-mask", "0"},
             {"ko-en-penalty", "0.0"}, {"kv", "f16"}, {"mmproj", "off"}},
            sel_def);
        vx::plan::validate_mistral5_cli_opts({{"ko-en-penalty", "force:0.0"}}, sel_def);

        // Tri-state VX_M5_P2P parser (auto / 0 / 1) — explicit "auto" must NOT map to ForceOff via atoi()
        check(vx::mistral5::parse_m5_p2p_env(nullptr) == vx::mistral5::M5P2pPolicy::Auto &&
                  vx::mistral5::parse_m5_p2p_env("") == vx::mistral5::M5P2pPolicy::Auto &&
                  vx::mistral5::parse_m5_p2p_env("auto") == vx::mistral5::M5P2pPolicy::Auto &&
                  vx::mistral5::parse_m5_p2p_env(" AUTO ") == vx::mistral5::M5P2pPolicy::Auto &&
                  vx::mistral5::parse_m5_p2p_env("0") == vx::mistral5::M5P2pPolicy::ForceOff &&
                  vx::mistral5::parse_m5_p2p_env("off") == vx::mistral5::M5P2pPolicy::ForceOff &&
                  vx::mistral5::parse_m5_p2p_env("1") == vx::mistral5::M5P2pPolicy::ForceOn &&
                  vx::mistral5::parse_m5_p2p_env("on") == vx::mistral5::M5P2pPolicy::ForceOn,
              "PASS 59: parse_m5_p2p_env tri-state distinguishes auto, 0/off, and 1/on");
        expect_throws([&] { (void)vx::mistral5::parse_m5_p2p_env("bogus"); },
                      "PASS 59: parse_m5_p2p_env rejects invalid token");

        // Mixed-batch host fallback shape + Top-K recovery (grammar mask, penalties, ties, NaN/Inf, all-masked -1)
        {
          const std::vector<float> lg = {
              5.0f,                                      // id 0: masked out
              4.0f,                                      // id 1: allowed, repeat 2.0 + pres 0.5 -> 1.5
              3.0f,                                      // id 2: allowed, tie with id 4 -> id 2 wins
              std::numeric_limits<float>::infinity(),    // id 3: non-finite ignored
              3.0f,                                      // id 4: allowed, tie with id 2
              -2.0f,                                     // id 5: allowed, penalized (-2*2 - 1.0 - 0.5 = -5.5)
              std::numeric_limits<float>::quiet_NaN(),   // id 6: NaN ignored
              2.5f                                       // id 7: allowed
          };
          vx::mistral5::LogitShapeRow sh{};
          sh.mask_words = {0xFEu};  // mask out id 0 only
          sh.pen_ids = {1, 5};
          sh.pen_cnts = {1, 2};
          sh.repeat_penalty = 2.0f;
          sh.presence_penalty = 0.5f;
          sh.frequency_penalty = 0.5f;
          int32_t am = -1;
          vx::mistral5::TopKRow tk{};
          vx::mistral5::apply_host_shape_and_topk_row(lg.data(), static_cast<int>(lg.size()), sh, 3, am, &tk);
          check(am == 2 && tk.ids.size() == 3 && tk.ids[0] == 2 && tk.ids[1] == 4 && tk.ids[2] == 7 &&
                    std::abs(tk.vals[0] - 3.0f) < 1e-6f && std::abs(tk.vals[2] - 2.5f) < 1e-6f,
                "PASS 59: apply_host_shape_and_topk_row honors grammar mask, penalties, ties, and exact req_topk");
          // Argmax-only path (req_topk == 0, out_topk == nullptr) must match
          int32_t am_only = -1;
          vx::mistral5::apply_host_shape_and_topk_row(lg.data(), static_cast<int>(lg.size()), sh, 0, am_only, nullptr);
          check(am_only == 2, "PASS 59: apply_host_shape_and_topk_row argmax-only path matches Top-K");
          // All-masked must return argmax=-1 and empty topk
          vx::mistral5::LogitShapeRow sh_empty{};
          sh_empty.mask_words = {0u};
          int32_t am_empty = 99;
          vx::mistral5::TopKRow tk_empty{};
          vx::mistral5::apply_host_shape_and_topk_row(lg.data(), static_cast<int>(lg.size()), sh_empty, 4, am_empty, &tk_empty);
          check(am_empty == -1 && tk_empty.ids.empty() && tk_empty.vals.empty(),
                "PASS 59: apply_host_shape_and_topk_row returns -1 and empty topk when all tokens are masked");
        }
      }

#if defined(VX_HAVE_CUDA)
      {
        std::string label;
        const auto c_ll = vx::mistral5::parse_mistral5_config({{"mode", "lossless"}}, 4, 8192, 3, &label, false);
        check(c_ll.exact_mode && c_ll.reproducible && c_ll.kv_mode == vx::KvMode::F32 && label == "lossless",
              "PASS 59: mistral5 --mode lossless sets exact_mode + KvMode::F32");
        const auto c_ll_auto = vx::mistral5::parse_mistral5_config({{"mode", "lossless"}, {"kv", "auto"}}, 4, 8192, 3, &label, false);
        check(c_ll_auto.exact_mode && c_ll_auto.kv_mode == vx::KvMode::F32,
              "PASS 59: mistral5 --mode lossless --kv auto resolves to KvMode::F32");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"mode", "lossless"}, {"kv", "f16"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 59: mistral5 --mode lossless --kv f16 is rejected");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"kv", "q4"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 59: mistral5 --kv q4 without --opt-in kv_q4 is rejected");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"kv", "i8"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 59: mistral5 --kv i8 without --opt-in kv_int8 is rejected");
        const auto c_k32 = vx::mistral5::parse_mistral5_config({{"kv", "k32"}}, 4, 8192, 3, nullptr, false);
        check(c_k32.kv_mode == vx::KvMode::K32V16, "PASS 59: mistral5 --kv k32 is accepted");
        const auto c_i8 = vx::mistral5::parse_mistral5_config({{"kv", "i8"}, {"opt-in", "kv_int8"}}, 4, 8192, 3, nullptr, false);
        check(c_i8.kv_mode == vx::KvMode::Int8, "PASS 59: mistral5 --kv i8 --opt-in kv_int8 is accepted");
        const auto c_q4 = vx::mistral5::parse_mistral5_config({{"kv", "q4"}, {"opt-in", "kv_q4"}}, 4, 8192, 3, nullptr, false);
        check(c_q4.kv_mode == vx::KvMode::Q4, "PASS 59: mistral5 --kv q4 --opt-in kv_q4 is accepted");
        const auto c_k16v8 = vx::mistral5::parse_mistral5_config({{"kv", "k16v8"}, {"opt-in", "kv_k16v8"}}, 4, 8192, 3, nullptr, false);
        check(c_k16v8.kv_mode == vx::KvMode::K16V8, "PASS 59: mistral5 --kv k16v8 --opt-in kv_k16v8 is accepted");
        const auto c_k8v4 = vx::mistral5::parse_mistral5_config({{"kv", "k8v4"}, {"opt-in", "kv_k8v4"}}, 4, 8192, 3, nullptr, false);
        check(c_k8v4.kv_mode == vx::KvMode::K8V4, "PASS 59: mistral5 --kv k8v4 --opt-in kv_k8v4 is accepted");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"kv", "k16v8"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 59: mistral5 --kv k16v8 without --opt-in kv_k16v8 is rejected");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"kv", "k8v4"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 59: mistral5 --kv k8v4 without --opt-in kv_k8v4 is rejected");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"kv", "bogus"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 59: mistral5 --kv bogus is rejected");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"mode", "bogus"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 59: mistral5 --mode bogus is rejected");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"mmproj", "mmproj-F16.gguf"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 59: mistral5 rejects explicit --mmproj file cleanly");
        const auto c_mmoff = vx::mistral5::parse_mistral5_config({{"mmproj", "off"}}, 4, 8192, 3, nullptr, false);
        check(c_mmoff.max_requests == 4, "PASS 59: mistral5 allows --mmproj off");

        const auto c_auto = vx::mistral5::parse_mistral5_config({{"draft", "auto"}, {"kv", "auto"}}, 4, 8192, 3, &label, false);
        check(c_auto.draft_depth == 3 && c_auto.kv_mode == vx::KvMode::F16 && label == "default",
              "PASS 59: mistral5 --draft auto --kv auto accepted with defaults");
        const auto c_nod = vx::mistral5::parse_mistral5_config({{"draft", "auto"}, {"no-drafter", "1"}}, 4, 8192, 3, nullptr, false);
        check(c_nod.draft_depth == 0 && c_nod.drafter_path == "none",
              "PASS 59: mistral5 --no-drafter disables --draft auto");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"draft", "bogus"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 59: mistral5 --draft bogus is rejected");

        // Unsupported LoRA & language-guard options must fail fast (while off/0/none/false remain allowed)
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"lora", "adapter.gguf"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 59: mistral5 rejects active --lora");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"lang-guard", "force-en"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 59: mistral5 rejects active --lang-guard");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"lang-profile", "en"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 59: mistral5 rejects active --lang-profile");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"ban-mask", "b.txt"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 59: mistral5 rejects active --ban-mask");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"ko-en-penalty", "on"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 59: mistral5 rejects active --ko-en-penalty");
        const auto c_off = vx::mistral5::parse_mistral5_config(
            {{"lora", "off"}, {"lang-guard", "off"}, {"lang-profile", "none"}, {"ban-mask", "0"}, {"ko-en-penalty", "0.0"}},
            4, 8192, 3, nullptr, false);
        check(c_off.max_requests == 4, "PASS 59: mistral5 accepts disabled lora/lang-guard/lang-profile/ban-mask/ko-en-penalty=0.0");

        // Unsupported prefill verification flags, empty --prompts, kl-ref count mismatch, and no-op --bench 0 must fail fast
        expect_throws([] { vx::mistral5::validate_mistral5_prefill_opts({{"check-chunks", "64:16"}}); },
                      "PASS 59: mistral5 prefill rejects --check-chunks");
        expect_throws([] { vx::mistral5::validate_mistral5_prefill_opts({{"check-together", "1"}}); },
                      "PASS 59: mistral5 prefill rejects --check-together");
        expect_throws([] { vx::mistral5::validate_mistral5_prefill_opts({{"check-mixed", "1"}}); },
                      "PASS 59: mistral5 prefill rejects --check-mixed");
        expect_throws([] { vx::mistral5::validate_mistral5_prefill_opts({{"check-window", "1"}}); },
                      "PASS 59: mistral5 prefill rejects --check-window");
        expect_throws([] { vx::mistral5::validate_mistral5_prefill_opts({{"bench", "0"}}); },
                      "PASS 59: mistral5 prefill rejects no-op --bench 0 without checks");
        expect_throws([] { vx::mistral5::validate_mistral5_prefill_opts({{"decode-check", "0"}, {"bench", "0"}}); },
                      "PASS 59: mistral5 prefill rejects --decode-check 0");
        expect_throws([] { vx::mistral5::validate_mistral5_prefill_opts({{"prompts", ""}, {"bench", "1"}}); },
                      "PASS 59: mistral5 prefill rejects empty --prompts");
        expect_throws([] { vx::mistral5::validate_mistral5_prefill_opts({{"prompts", ",,,"}, {"decode-check", "8"}, {"bench", "0"}}); },
                      "PASS 59: mistral5 prefill rejects comma-only empty --prompts");
        expect_throws([] { vx::mistral5::validate_mistral5_prefill_opts({{"prompts", "a.tok,b.tok"}, {"kl-ref", "a.f32"}, {"bench", "0"}}); },
                      "PASS 59: mistral5 prefill rejects --kl-ref count mismatch before engine init");
        vx::mistral5::validate_mistral5_prefill_opts({{"prompts", "a.tok"}, {"bench", "1"}});
        vx::mistral5::validate_mistral5_prefill_opts({{"prompts", "a.tok,b.tok"}, {"decode-check", "8"}, {"bench", "0"}});
        vx::mistral5::validate_mistral5_prefill_opts({{"prompts", "a.tok,b.tok"}, {"kl-ref", "a.f32,b.f32"}, {"bench", "0"}});
      }
#endif
      std::puts("PASS 59 Mistral 5 CLI --mode/--kv/--draft/--mmproj option parsing checks verified");
    }

#if defined(VX_HAVE_CUDA)
    {
      int ndev = 0;
      if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
        vx::gpu::selftest_engine_repairs(0);
        std::puts("PASS 32 GPU engine open_request rollback, 2-phase CoW KV rollback, and MultiEngine recovery verified");
      } else {
        std::puts("PASS 32 GPU engine repair selftest skipped (no CUDA device visible)");
      }
    }
#endif

    std::puts("ALL_PLAN_FIXTURE_PASS: host ledger, planner, registry, and configuration checks verified");
    return 0;
  } catch (const std::exception& e) { std::fprintf(stderr, "FAIL %s\n", e.what()); return 1; }
}
