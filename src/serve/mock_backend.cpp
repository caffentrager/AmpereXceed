// Deterministic toy backend for the serving layer's host tests (backend.h MockConfig).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <mutex>
#include <new>
#include <thread>

#include "core/error.h"
#include "serve/backend.h"
#include "spec/philox.h"

namespace vx::serve {
namespace {

uint64_t mix64(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdull;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ull;
  x ^= x >> 33;
  return x;
}

// precise to ~0.1 ms (the OS sleep granularity is ~1-16 ms): sleep most of it, spin the rest
void sleep_ms(double ms) {
  if (ms <= 0) return;
  const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(static_cast<int64_t>(ms * 1000.0));
  if (ms > 20) std::this_thread::sleep_for(std::chrono::microseconds(static_cast<int64_t>((ms - 16) * 1000.0)));
  while (std::chrono::steady_clock::now() < until) std::this_thread::yield();
}

class MockBackend final : public Backend {
  struct Slot {
    bool used = false;
    bool has_pending_root = false;
    std::vector<int32_t> ctx;
    std::vector<int> pages;
    int generated = 0;
  };
  struct Prefix {
    std::vector<int32_t> ctx;
    std::vector<int> pages;
    int generated = 0;
    bool on_host = false;
  };

 public:
  explicit MockBackend(const MockConfig& c) : c_(c) {
    if (c_.n_vocab <= 0) fail("mock backend: vocabulary size not set");
    {
      std::vector<int32_t> filtered_eos;
      filtered_eos.reserve(c_.eos.size());
      for (int32_t e : c_.eos) {
        if (e >= 0 && e < c_.n_vocab &&
            std::find(filtered_eos.begin(), filtered_eos.end(), e) == filtered_eos.end())
          filtered_eos.push_back(e);
      }
      c_.eos = std::move(filtered_eos);
    }
    info_.name = "mock";
    info_.n_vocab = c_.n_vocab;
    info_.eos = c_.eos;
    info_.max_slots = c_.max_slots;
    info_.max_context = c_.max_context;
    info_.max_rows = c_.max_rows;
    info_.snapshots = true;
    info_.snapshot_bytes = 0;
    info_.drafter = c_.drafter;
    info_.mode = c_.mode.empty() ? "mock" : c_.mode;
    info_.page_tokens = std::max(1, c_.page_tokens);
    info_.radix_cache = (c_.kv_pool_pages >= 0);
    info_.exact_prompt_reuse_only = c_.exact_prompt_reuse_only;
    slots_.resize(static_cast<size_t>(c_.max_slots));
    if (c_.kv_pool_pages >= 0) {
      page_ref_.assign(static_cast<size_t>(c_.kv_pool_pages), 0);
      free_pages_.reserve(static_cast<size_t>(c_.kv_pool_pages));
      for (int p = c_.kv_pool_pages - 1; p >= 0; --p) free_pages_.push_back(p);
    }
    lora_adapters_ = c_.lora_adapters;
  }
  const BackendInfo& info() const override { return info_; }

  void set_kv_evict_callback(std::function<int(int)> cb) override { evict_cb_ = std::move(cb); }
  int kv_total_pages() const override { return c_.kv_pool_pages >= 0 ? c_.kv_pool_pages : -1; }
  int kv_free_pages() const override {
    if (c_.kv_pool_pages < 0) return -1;
    return static_cast<int>(free_pages_.size());
  }
  int kv_pages_needed(int slot, size_t cur_len, size_t add_len) const override {
    if (add_len == 0) return 0;
    const size_t pt = static_cast<size_t>(std::max(1, info_.page_tokens));
    const int cur_p = pages_for(cur_len);
    const int want_p = pages_for(cur_len + add_len);
    int need = std::max(0, want_p - cur_p);
    if (c_.kv_pool_pages >= 0 && slot >= 0 && static_cast<size_t>(slot) < slots_.size() &&
        slots_[static_cast<size_t>(slot)].used) {
      const auto& sp = slots_[static_cast<size_t>(slot)].pages;
      const int first_w = static_cast<int>(cur_len / pt);
      const int end_cow = std::min(static_cast<int>(sp.size()), want_p);
      for (int pg = first_w; pg < end_cow; ++pg) {
        const int phys = sp[static_cast<size_t>(pg)];
        if (phys >= 0 && page_ref_[static_cast<size_t>(phys)] > 1) ++need;
      }
    }
    return need;
  }

  int open() override {
    for (size_t i = 0; i < slots_.size(); ++i)
      if (!slots_[i].used) {
        slots_[i] = Slot{};
        slots_[i].used = true;
        return static_cast<int>(i);
      }
    return -1;
  }
  void close(int slot) override {
    Slot& s = at(slot);
    release_slot_pages(s);
    s = Slot{};
  }
  int position(int slot) const override { return static_cast<int>(slots_.at(static_cast<size_t>(slot)).ctx.size()); }

  void prefill(std::vector<PrefillItem>& items) override {
    const auto t0 = std::chrono::steady_clock::now();
    size_t n = 0;
    for (auto& it : items) {
      Slot& s = at(it.slot);
      for (size_t ti = 0; ti < it.tokens.size(); ++ti) {
        const int32_t tk = it.tokens[ti];
        if (tk < 0 || tk >= c_.n_vocab)
          fail_request(it.slot, "mock: prefill token {} at index {} outside vocabulary ({})", tk, ti, c_.n_vocab);
      }
      if (s.ctx.size() + it.tokens.size() > static_cast<size_t>(c_.max_context))
        fail_request(it.slot, "mock: context full");
      ensure_kv_capacity(it.slot, s.ctx.size(), s.ctx.size() + it.tokens.size());
      s.ctx.insert(s.ctx.end(), it.tokens.begin(), it.tokens.end());
      n += it.tokens.size();
      if (it.want_logits) {
        logits(s, it.logits);
        s.has_pending_root = true;
      }
    }
    sleep_ms(c_.prefill_ms_per_token * static_cast<double>(n));
    {
      std::lock_guard lk(stat_mu_);
      st_.prefill_tokens += n;
      st_.prefill_ms += ms_since(t0);
    }
  }

  void decode(std::vector<DecodeItem>& items) override {
    const auto t0 = std::chrono::steady_clock::now();
    compute(items);
    simulate(items.size());
    account(items.size(), ms_since(t0));
  }

  int max_lanes() const override { return std::clamp(c_.lanes, 1, static_cast<int>(lanes_.size())); }
  void decode_launch(int lane, std::vector<DecodeItem>& items) override {
    if (lane < 0 || lane >= max_lanes()) fail("mock: lane {} of {}", lane, max_lanes());
    if (lanes_[static_cast<size_t>(lane)].joinable()) fail("mock: lane {} is still in flight", lane);
    const auto t0 = std::chrono::steady_clock::now();
    compute(items);  // the tokens are a pure function of each row's context: computed here, the thread only takes time
    const size_t rows = items.size();
    lanes_[static_cast<size_t>(lane)] = std::thread([this, rows, t0] {
      simulate(rows);
      account(rows, ms_since(t0));
    });
  }
  void decode_wait(int lane) override {
    auto& th = lanes_.at(static_cast<size_t>(lane));
    if (th.joinable()) th.join();
  }
  ~MockBackend() override {
    for (auto& th : lanes_)
      if (th.joinable()) th.join();
  }

  SnapshotId snapshot(int slot) override {
    const SnapshotId id = next_snap_++;
    Slot copy = at(slot);
    copy.pages.clear();
    snaps_[id] = std::move(copy);
    {
      std::lock_guard lk(stat_mu_);
      st_.snapshots++;
    }
    return id;
  }
  bool restore(SnapshotId id, int slot) override {
    auto f = snaps_.find(id);
    if (f == snaps_.end()) return false;
    Slot& s = at(slot);
    if (c_.kv_pool_pages >= 0) {
      const int want_p = pages_for(f->second.ctx.size());
      const int cur_p = static_cast<int>(s.pages.size());
      int need = std::max(0, want_p - cur_p);
      for (int pg = 0; pg < std::min(cur_p, want_p); ++pg)
        if (page_ref_[static_cast<size_t>(s.pages[static_cast<size_t>(pg)])] > 1) ++need;
      std::vector<int> fresh;
      fresh.reserve(static_cast<size_t>(need));
      for (int k = 0; k < need; ++k) {
        const int phys = alloc_page();
        if (phys < 0) {
          for (int fp : fresh) unref_page(fp);
          return false;
        }
        fresh.push_back(phys);
      }
      while (static_cast<int>(s.pages.size()) > want_p) {
        unref_page(s.pages.back());
        s.pages.pop_back();
      }
      size_t idx = 0;
      for (int pg = 0; pg < static_cast<int>(s.pages.size()); ++pg) {
        if (page_ref_[static_cast<size_t>(s.pages[static_cast<size_t>(pg)])] > 1) {
          unref_page(s.pages[static_cast<size_t>(pg)]);
          s.pages[static_cast<size_t>(pg)] = fresh[idx++];
        }
      }
      while (static_cast<int>(s.pages.size()) < want_p) s.pages.push_back(fresh[idx++]);
      while (idx < fresh.size()) unref_page(fresh[idx++]);
    }
    s.ctx = f->second.ctx;
    s.generated = f->second.generated;
    s.has_pending_root = true;
    {
      std::lock_guard lk(stat_mu_);
      st_.restores++;
    }
    return true;
  }
  void drop(SnapshotId id) override { snaps_.erase(id); }
  int snapshot_position(SnapshotId id) const override {
    auto f = snaps_.find(id);
    return f == snaps_.end() ? -1 : static_cast<int>(f->second.ctx.size());
  }

  PrefixId save_prefix(int slot) override {
    if (c_.kv_pool_pages < 0) return -1;
    Slot& s = at(slot);
    if (s.ctx.empty()) return -1;
    const PrefixId id = next_prefix_++;
    Prefix pf;
    pf.ctx = s.ctx;
    pf.generated = s.generated;
    pf.pages = s.pages;
    for (int phys : pf.pages) ++page_ref_[static_cast<size_t>(phys)];
    prefixes_[id] = std::move(pf);
    return id;
  }
  bool restore_prefix(PrefixId id, int slot) override {
    if (c_.kv_pool_pages < 0) return false;
    auto f = prefixes_.find(id);
    if (f == prefixes_.end()) return false;
    Slot& s = at(slot);
    release_slot_pages(s);
    if (f->second.on_host) {
      const int need = pages_for(f->second.ctx.size());
      std::vector<int> fresh;
      fresh.reserve(static_cast<size_t>(need));
      for (int p = 0; p < need; ++p) {
        const int phys = alloc_page();
        if (phys < 0) {
          for (int fp : fresh) unref_page(fp);
          return false;
        }
        fresh.push_back(phys);
      }
      s.pages = std::move(fresh);
    } else {
      s.pages = f->second.pages;
      for (int phys : s.pages) ++page_ref_[static_cast<size_t>(phys)];
    }
    s.ctx = f->second.ctx;
    s.generated = f->second.generated;
    s.has_pending_root = true;
    {
      std::lock_guard lk(stat_mu_);
      st_.restores++;
    }
    return true;
  }
  void drop_prefix(PrefixId id) override {
    auto f = prefixes_.find(id);
    if (f == prefixes_.end()) return;
    if (!f->second.on_host) {
      for (int phys : f->second.pages) unref_page(phys);
    }
    prefixes_.erase(f);
  }
  int prefix_position(PrefixId id) const override {
    auto f = prefixes_.find(id);
    return f == prefixes_.end() ? -1 : static_cast<int>(f->second.ctx.size());
  }
  uint64_t prefix_host_bytes(PrefixId id) const override {
    auto bytes_of = [](const Prefix& pf) -> uint64_t {
      return pf.on_host ? (64ull + static_cast<uint64_t>(pf.ctx.size()) * 16ull) : 64ull;
    };
    if (id < 0) {
      uint64_t sum = 0;
      for (const auto& [k, pf] : prefixes_) sum += bytes_of(pf);
      return sum;
    }
    auto f = prefixes_.find(id);
    return f == prefixes_.end() ? 0ull : bytes_of(f->second);
  }
  uint64_t prefix_demoted_bytes(PrefixId id) const override {
    auto f = prefixes_.find(id);
    return f == prefixes_.end() ? 0ull : (64ull + static_cast<uint64_t>(f->second.ctx.size()) * 16ull);
  }
  bool demote_prefix_to_ram(PrefixId id) override {
    auto f = prefixes_.find(id);
    if (f == prefixes_.end() || f->second.on_host) return false;
    for (int phys : f->second.pages) unref_page(phys);
    f->second.pages.clear();
    f->second.on_host = true;
    return true;
  }
  bool prefix_in_ram(PrefixId id) const override {
    auto f = prefixes_.find(id);
    return f != prefixes_.end() && f->second.on_host;
  }
  uint64_t prefix_compat_hash() const override {
    uint64_t h = 0x4d4f434b50465831ULL ^ mix64(static_cast<uint64_t>(c_.n_vocab)) ^
                 mix64(c_.salt + 0x9e3779b97f4a7c15ULL) ^ mix64(static_cast<uint64_t>(info_.page_tokens));
    return h ? h : 1ULL;
  }
  std::vector<uint8_t> export_prefix_blob(PrefixId id) override {
    auto f = prefixes_.find(id);
    if (f == prefixes_.end()) return {};
    const auto& pf = f->second;
    std::vector<uint8_t> out(8 + pf.ctx.size() * sizeof(int32_t));
    const uint32_t n = static_cast<uint32_t>(pf.ctx.size());
    const int32_t gen = pf.generated;
    std::memcpy(out.data(), &n, 4);
    std::memcpy(out.data() + 4, &gen, 4);
    if (!pf.ctx.empty()) std::memcpy(out.data() + 8, pf.ctx.data(), pf.ctx.size() * sizeof(int32_t));
    return out;
  }
  PrefixId import_prefix_blob(const uint8_t* data, size_t n) override {
    if (!data || n < 8) return -1;
    uint32_t len = 0;
    int32_t gen = 0;
    std::memcpy(&len, data, 4);
    std::memcpy(&gen, data + 4, 4);
    if (8u + static_cast<size_t>(len) * sizeof(int32_t) != n) return -1;
    Prefix pf;
    pf.on_host = true;
    pf.generated = gen;
    pf.ctx.resize(len);
    if (len > 0) std::memcpy(pf.ctx.data(), data + 8, static_cast<size_t>(len) * sizeof(int32_t));
    const PrefixId id = next_prefix_++;
    prefixes_[id] = std::move(pf);
    return id;
  }

  bool sleep() override {
    sleeping_.store(true, std::memory_order_release);
    return true;
  }
  bool wake() override {
    sleeping_.store(false, std::memory_order_release);
    return true;
  }
  bool sleeping() const override { return sleeping_.load(std::memory_order_acquire); }
  std::vector<LoraAdapterState> lora_adapters_state() const override {
    std::lock_guard lk(lora_mu_);
    return lora_adapters_;
  }
  std::string lora_json() const override {
    std::lock_guard lk(lora_mu_);
    std::string out = "{\"adapters\":[";
    for (size_t i = 0; i < lora_adapters_.size(); ++i) {
      if (i > 0) out += ",";
      out += std::format("{{\"index\":{},\"name\":\"{}\",\"scale\":{:.6g},\"alpha\":{:.6g},\"tensors\":{}}}",
                         i, lora_adapters_[i].name, lora_adapters_[i].scale, lora_adapters_[i].alpha,
                         lora_adapters_[i].n_pairs);
    }
    out += "]}";
    return out;
  }
  bool set_lora_scale(const std::string& name_or_idx, float scale) override {
    if (!std::isfinite(scale)) return false;
    if (c_.lora_scale_hook && !c_.lora_scale_hook(name_or_idx, scale)) return false;
    std::lock_guard lk(lora_mu_);
    if (lora_adapters_.empty()) return false;
    char* end = nullptr;
    const long idx = std::strtol(name_or_idx.c_str(), &end, 10);
    if (end && end != name_or_idx.c_str() && *end == '\0' && idx >= 0 &&
        static_cast<size_t>(idx) < lora_adapters_.size()) {
      lora_adapters_[static_cast<size_t>(idx)].scale = scale;
      return true;
    }
    for (auto& ad : lora_adapters_) {
      if (ad.name == name_or_idx || (!ad.path.empty() && ad.path == name_or_idx)) {
        ad.scale = scale;
        return true;
      }
    }
    return false;
  }
  BackendStats stats() const override {
    std::lock_guard lk(stat_mu_);
    return st_;
  }

 private:
  void compute(std::vector<DecodeItem>& items) {
    if (static_cast<int>(items.size()) > c_.max_rows)
      fail_resource(items.empty() ? -1 : items.back().slot, "mock: {} rows > max_rows {}", items.size(), c_.max_rows);
    if (c_.drafter) {
      // Simulate SpecEngine::draft() consuming each participating slot's pending root step before verify/commit.
      for (auto& it : items) {
        Slot& s = at(it.slot);
        if (!s.has_pending_root)
          fail("spec: request {} has no step waiting for its root", it.slot);
        s.has_pending_root = false;
      }
    }
    if (!injected_decode_err_ && c_.inject_decode_err_min_batch > 0 &&
        static_cast<int>(items.size()) >= c_.inject_decode_err_min_batch) {
      injected_decode_err_ = true;
      fail_request(items.back().slot, "mock: injected decode window request error");
    }
    std::vector<float> z;
    for (auto& it : items) {
      it.error_status = 0;
      it.error_msg.clear();
      Slot& s = at(it.slot);
      bool pushed_root = false;
      try {
        if (s.ctx.size() + 1 > static_cast<size_t>(c_.max_context))
          fail_request(it.slot, "mock: context full");
        ensure_kv_capacity(it.slot, s.ctx.size(), s.ctx.size() + 1);
        const spec::SamplerState after = spec::advance(*it.st, *it.cfg, it.root);
        s.ctx.push_back(it.root);  // the root is fed (certain row)
        pushed_root = true;
        logits(s, z);
        spec::Dist p;
        int32_t tok = -1;
        try {
          p = spec::make_dist(z.data(), static_cast<int32_t>(z.size()), *it.cfg, after);
          spec::PhiloxDecider dec(it.seed);
          const int32_t pos = static_cast<int32_t>(s.ctx.size());  // position of the token being drawn
          tok = p.tok[static_cast<size_t>(dec.pick(p, pos, 0, 0, spec::Draw::Plain))];
        } catch (const RequestError&) {
          throw;
        } catch (const std::bad_alloc&) {
          throw;
        } catch (const std::exception& e) {
          fail_request(it.slot, "{}", e.what());
        }
        s.generated++;
        it.out.assign(1, tok);
        it.logprobs.clear();
        if (it.want_top_logprobs >= 0) {
          it.logprobs.push_back(compute_token_logprob(z.data(), z.size(), tok, it.want_top_logprobs));
        }
        it.flags = 0;
        *it.st = after.committed();
      } catch (const ResourceExhaustedError& re) {
        if (pushed_root) s.ctx.pop_back();
        it.error_status = re.http_status;
        it.error_msg = re.what();
        it.out.clear();
      } catch (const RequestError& re) {
        if (pushed_root) s.ctx.pop_back();
        it.error_status = re.http_status;
        it.error_msg = re.what();
        it.out.clear();
      } catch (const std::bad_alloc& ba) {
        if (pushed_root) s.ctx.pop_back();
        it.error_status = 503;
        it.error_msg = ba.what();
        it.out.clear();
      }
    }
    if (c_.drafter) {
      for (auto& it : items) {
        if (it.error_status == 0) at(it.slot).has_pending_root = true;
      }
    }
  }
  int pages_for(size_t tokens) const {
    const size_t pt = static_cast<size_t>(std::max(1, info_.page_tokens));
    return static_cast<int>((tokens + pt - 1) / pt);
  }
  int alloc_page() {
    if (free_pages_.empty() && evict_cb_) evict_cb_(1);
    if (free_pages_.empty()) return -1;
    const int phys = free_pages_.back();
    free_pages_.pop_back();
    if (page_ref_[static_cast<size_t>(phys)] != 0)
      fail("mock: free KV page {} had non-zero ref_count {}", phys, page_ref_[static_cast<size_t>(phys)]);
    page_ref_[static_cast<size_t>(phys)] = 1;
    return phys;
  }
  void unref_page(int phys) {
    if (phys < 0 || static_cast<size_t>(phys) >= page_ref_.size()) return;
    int& rc = page_ref_[static_cast<size_t>(phys)];
    if (rc <= 0) fail("mock: double-unref on KV page {}", phys);
    if (--rc == 0) free_pages_.push_back(phys);
  }
  void release_slot_pages(Slot& s) {
    for (int phys : s.pages) unref_page(phys);
    s.pages.clear();
  }
  void ensure_kv_capacity(int slot, size_t old_len, size_t new_len) {
    if (c_.kv_pool_pages < 0 || new_len <= old_len) return;
    Slot& s = at(slot);
    const size_t pt = static_cast<size_t>(std::max(1, info_.page_tokens));
    const int want_p = pages_for(new_len);
    const int cur_p = static_cast<int>(s.pages.size());
    const int first_w = static_cast<int>(old_len / pt);
    auto count_need = [&]() {
      int n_req = std::max(0, want_p - cur_p);
      for (int pg = first_w; pg < std::min(cur_p, want_p); ++pg)
        if (page_ref_[static_cast<size_t>(s.pages[static_cast<size_t>(pg)])] > 1) ++n_req;
      return n_req;
    };
    int need = count_need();
    if (need > static_cast<int>(free_pages_.size()) && evict_cb_) {
      evict_cb_(need - static_cast<int>(free_pages_.size()));
      need = count_need();
    }
    if (need <= 0) return;
    // Two-phase allocation: secure all fresh pages before unreferencing any CoW pages so eviction during a partial
    // allocation never frees a shared page that rollback would try to resurrect.
    std::vector<int> fresh;
    fresh.reserve(static_cast<size_t>(need));
    for (int k = 0; k < need; ++k) {
      const int phys = alloc_page();
      if (phys < 0) {
        for (int fp : fresh) unref_page(fp);
        fail_resource(slot, "KV page pool exhausted (need {} pages, {} free of {})",
                      need, kv_free_pages(), c_.kv_pool_pages);
      }
      fresh.push_back(phys);
    }
    size_t idx = 0;
    for (int pg = first_w; pg < std::min(cur_p, want_p); ++pg) {
      const int old_phys = s.pages[static_cast<size_t>(pg)];
      if (page_ref_[static_cast<size_t>(old_phys)] > 1) {
        unref_page(old_phys);
        s.pages[static_cast<size_t>(pg)] = fresh[idx++];
      }
    }
    while (static_cast<int>(s.pages.size()) < want_p) s.pages.push_back(fresh[idx++]);
    while (idx < fresh.size()) unref_page(fresh[idx++]);
  }
  // the window's time: GPU work and link work alternating per layer piece, each resource one at a time
  void simulate(size_t rows) {
    const double gpu = c_.window_ms + c_.row_ms * static_cast<double>(rows);
    const double link = c_.miss_ms_per_row * std::pow(static_cast<double>(rows), 0.7);
    if (link <= 0) {  // the GPU runs one window at a time: two lanes gain nothing without misses to hide
      std::lock_guard lk(gpu_mu_);
      sleep_ms(gpu);
      return;
    }
    const int L = std::max(1, c_.layers);
    for (int l = 0; l < L; ++l) {
      {
        std::lock_guard lk(link_mu_);
        sleep_ms(link / L);
      }
      {
        std::lock_guard lk(gpu_mu_);
        sleep_ms(gpu / L);
      }
    }
  }
  void account(size_t rows, double ms) {
    std::lock_guard lk(stat_mu_);
    st_.windows++;
    st_.decode_rows += rows;
    st_.decode_ms += ms;
  }

  Slot& at(int slot) {
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size() || !slots_[static_cast<size_t>(slot)].used)
      fail("mock: slot {} is not open", slot);
    return slots_[static_cast<size_t>(slot)];
  }
  static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  // A function of the last three tokens and the position only: the same context gives the same row in any batch.
  void logits(const Slot& s, std::vector<float>& z) const {
    z.assign(static_cast<size_t>(c_.n_vocab), 0.f);
    const size_t n = s.ctx.size();
    uint64_t h = mix64(c_.salt ^ 0x5DEECE66Dull);
    for (size_t k = 0; k < 3 && k < n; ++k) h = mix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(s.ctx[n - 1 - k])) * (k + 1));
    h = mix64(h ^ n);
    uint64_t x = h | 1;
    for (int32_t t = 0; t < c_.n_vocab; ++t) {  // small noise everywhere
      x ^= x << 13;
      x ^= x >> 7;
      x ^= x << 17;
      z[static_cast<size_t>(t)] = static_cast<float>(x >> 40) * (1.0f / 16777216.0f);
    }
    for (int k = 0; k < 24; ++k) {  // a few likely tokens (ordinary text range), one clearly ahead
      const int32_t t = static_cast<int32_t>(mix64(h + static_cast<uint64_t>(k)) % static_cast<uint64_t>(std::min(c_.n_vocab, 150000)));
      z[static_cast<size_t>(t)] += k == 0 ? 9.f : 6.f - 0.2f * static_cast<float>(k);
    }
    for (int32_t e : c_.eos) z[static_cast<size_t>(e)] = c_.eos_after >= 0 && s.generated >= c_.eos_after ? 40.f : -4.f;
  }

  MockConfig c_;
  BackendInfo info_;
  std::vector<Slot> slots_;
  std::vector<int> page_ref_;
  std::vector<int> free_pages_;
  std::map<SnapshotId, Slot> snaps_;
  SnapshotId next_snap_ = 1;
  std::map<PrefixId, Prefix> prefixes_;
  PrefixId next_prefix_ = 1;
  std::function<int(int)> evict_cb_;
  std::atomic<bool> sleeping_{false};
  bool injected_decode_err_ = false;
  BackendStats st_;
  mutable std::mutex stat_mu_;
  mutable std::mutex lora_mu_;
  std::vector<LoraAdapterState> lora_adapters_;
  std::mutex link_mu_, gpu_mu_;
  std::vector<std::thread> lanes_ = std::vector<std::thread>(8);
};

}  // namespace

std::unique_ptr<Backend> make_mock_backend(const MockConfig& c) { return std::make_unique<MockBackend>(c); }

}  // namespace vx::serve
