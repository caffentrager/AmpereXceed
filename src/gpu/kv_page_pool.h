#pragma once
// Host-side physical KV page allocator, copy-on-write planner, and block-table mirror.
// Pure C++20 header with zero CUDA runtime dependency so page-pool invariants and
// rollback paths can be exercised both inside the GPU engine and in standalone tests.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include "core/error.h"
#include "exec/window.h"

namespace vx::gpu {

struct KvPagePool {
  bool enabled = false;
  bool upfront_single = false;
  int32_t sink_page = 0;
  int32_t usable_pages = 0;         // VRAM usable pages [0, usable_pages)
  int32_t ram_page_base = 0;        // First physical page ID in RAM tier (= n_vram_pages = usable_pages + 1)
  int32_t ram_pages = 0;            // Number of overflow RAM pages [ram_page_base, ram_page_base + ram_pages)
  int32_t max_requests = 0;
  int32_t n_qsa = 0;
  int32_t max_pages = 0;
  int32_t page_tokens = 64;
  std::vector<int32_t> free_pages;               // VRAM LIFO with initial reverse fill -> pops 0, 1, 2, ...
  std::vector<int32_t> free_ram_pages;           // RAM LIFO overflow -> pops ram_page_base, ram_page_base + 1, ...
  std::vector<int32_t> ref_count;                // per physical page reference count (VRAM + sink + RAM)
  std::vector<std::vector<int32_t>> slot_pages;  // [slot][logical_page] -> phys_page (-1 if unmapped)
  int32_t* h_bt = nullptr;                       // host mirror of device P.block_table
  std::function<int(int)> evict_cb;
  int32_t lent_tail_lo = 0;                      // [lent_tail_lo, usable_pages) lent to S3 (== usable_pages when none lent)
  std::function<void(int32_t)> reclaim_lent_cb;  // fired before allocating any VRAM page >= lent_tail_lo

  bool is_ram_phys(int32_t phys) const noexcept {
    return ram_pages > 0 && phys >= ram_page_base && phys < ram_page_base + ram_pages;
  }

  bool valid_phys(int32_t phys) const noexcept {
    if (phys < 0 || static_cast<size_t>(phys) >= ref_count.size()) return false;
    return phys < usable_pages || is_ram_phys(phys);
  }

  int32_t total_usable_pages() const noexcept { return usable_pages + ram_pages; }

  void init(int32_t n_slots, int32_t qsa_layers, int32_t max_pg, int32_t page_sz, int32_t usable_pg,
            int32_t total_pg, int32_t sink_pg, bool upfront_1, int32_t* host_bt,
            int32_t ram_base = 0, int32_t ram_pg = 0) {
    enabled = true;
    upfront_single = upfront_1;
    max_requests = n_slots;
    n_qsa = qsa_layers;
    max_pages = max_pg;
    page_tokens = page_sz > 0 ? page_sz : 1;
    usable_pages = usable_pg;
    lent_tail_lo = usable_pg;
    sink_page = sink_pg;
    ram_page_base = ram_pg > 0 ? ram_base : 0;
    ram_pages = ram_pg > 0 ? ram_pg : 0;
    h_bt = host_bt;
    const int32_t rc_len = std::max<int32_t>({total_pg, usable_pg, ram_page_base + ram_pages});
    ref_count.assign(static_cast<size_t>(std::max<int32_t>(0, rc_len)), 0);
    free_pages.clear();
    free_pages.reserve(static_cast<size_t>(std::max<int32_t>(0, usable_pg)));
    for (int32_t p = usable_pg - 1; p >= 0; --p) free_pages.push_back(p);
    free_ram_pages.clear();
    free_ram_pages.reserve(static_cast<size_t>(std::max<int32_t>(0, ram_pages)));
    for (int32_t p = ram_page_base + ram_pages - 1; p >= ram_page_base; --p) free_ram_pages.push_back(p);
    slot_pages.assign(static_cast<size_t>(std::max<int32_t>(0, n_slots)),
                      std::vector<int32_t>(static_cast<size_t>(std::max<int32_t>(0, max_pg)), -1));
    if (h_bt && n_slots > 0 && n_qsa > 0 && max_pages > 0) {
      const size_t bt_elems =
          static_cast<size_t>(n_slots) * static_cast<size_t>(n_qsa) * static_cast<size_t>(max_pages);
      const int32_t sink_ent =
          static_cast<int32_t>(exec::kv_entry(exec::KvTier::Vram, static_cast<uint32_t>(sink_page)));
      std::fill(h_bt, h_bt + bt_elems, sink_ent);
    }
  }

  int32_t highest_used_page() const noexcept {
    if (!enabled) return -1;
    const int32_t lim = std::min<int32_t>(usable_pages, static_cast<int32_t>(ref_count.size()));
    for (int32_t p = lim - 1; p >= 0; --p) {
      if (ref_count[static_cast<size_t>(p)] > 0) return p;
    }
    return -1;
  }

  // Mark free physical pages [eff, usable_pages) as lent to S3 and partition free_pages so low-index
  // (< eff) pages sit at the LIFO back() and are always popped first. Never overlaps live or prefix-cached pages.
  int32_t set_lent_tail(int32_t desired_lo) {
    if (!enabled || usable_pages <= 0) return usable_pages;
    const int32_t min_safe = highest_used_page() + 1;
    const int32_t eff = std::clamp(std::max(desired_lo, min_safe), 0, usable_pages);
    lent_tail_lo = eff;
    if (eff < usable_pages && !free_pages.empty()) {
      std::stable_partition(free_pages.begin(), free_pages.end(),
                            [eff](int32_t p) { return p >= eff; });
    }
    return lent_tail_lo;
  }

  void clear_lent_tail() noexcept { lent_tail_lo = usable_pages; }

  int32_t lent_page_count() const noexcept {
    if (!enabled || lent_tail_lo >= usable_pages) return 0;
    return usable_pages - lent_tail_lo;
  }

  int32_t alloc_page(int req = -1) {
    if (free_pages.empty() && evict_cb) (void)evict_cb(16);
    if (!free_pages.empty()) {
      if (lent_tail_lo < usable_pages && free_pages.back() >= lent_tail_lo && reclaim_lent_cb) {
        reclaim_lent_cb(free_pages.back());
      }
      const int32_t phys = free_pages.back();
      free_pages.pop_back();
      ref_count[static_cast<size_t>(phys)] = 1;
      return phys;
    }
    if (!free_ram_pages.empty()) {
      const int32_t phys = free_ram_pages.back();
      free_ram_pages.pop_back();
      ref_count[static_cast<size_t>(phys)] = 1;
      return phys;
    }
    fail_resource(
        req,
        "gpu: KV physical page pool exhausted ({} VRAM + {} RAM usable pages across {} slots; reduce concurrency/context or raise VX_KV_POOL_PAGES / VX_KV_RAM_PAGES)",
        usable_pages, ram_pages, max_requests);
  }

  void unref_page(int32_t phys) noexcept {
    if (!valid_phys(phys)) return;
    int32_t& rc = ref_count[static_cast<size_t>(phys)];
    if (rc <= 0) return;
    if (--rc == 0) {
      if (is_ram_phys(phys)) free_ram_pages.push_back(phys);
      else free_pages.push_back(phys);
    }
  }

  void rebuild_host_slot_bt(int req) noexcept {
    if (!enabled || !h_bt || n_qsa <= 0 || max_pages <= 0 || req < 0 ||
        req >= static_cast<int>(slot_pages.size()))
      return;
    const auto& sp = slot_pages[static_cast<size_t>(req)];
    const int32_t sink_ent =
        static_cast<int32_t>(exec::kv_entry(exec::KvTier::Vram, static_cast<uint32_t>(sink_page)));
    for (int p = 0; p < max_pages; ++p) {
      const int32_t phys =
          (static_cast<size_t>(p) < sp.size() && sp[static_cast<size_t>(p)] >= 0)
              ? sp[static_cast<size_t>(p)]
              : -1;
      const exec::KvTier tier = is_ram_phys(phys) ? exec::KvTier::Ram : exec::KvTier::Vram;
      const int32_t ent =
          phys >= 0
              ? static_cast<int32_t>(exec::kv_entry(tier, static_cast<uint32_t>(phys)))
              : sink_ent;
      for (int q = 0; q < n_qsa; ++q) {
        h_bt[(static_cast<size_t>(req) * static_cast<size_t>(n_qsa) + static_cast<size_t>(q)) *
                 static_cast<size_t>(max_pages) +
             static_cast<size_t>(p)] = ent;
      }
    }
  }

  int pages_needed(int req, int end_pos, int write_from_pos = -1) const noexcept {
    if (!enabled || req < 0 || req >= static_cast<int>(slot_pages.size()) || end_pos <= 0 || page_tokens <= 0)
      return 0;
    const int need_pages = std::min<int>(max_pages, (end_pos + page_tokens - 1) / page_tokens);
    const int write_page0 = write_from_pos >= 0 ? (write_from_pos / page_tokens) : need_pages;
    const auto& sp = slot_pages[static_cast<size_t>(req)];
    int fresh_needed = 0;
    for (int p = 0; p < need_pages; ++p) {
      const int32_t cur = static_cast<size_t>(p) < sp.size() ? sp[static_cast<size_t>(p)] : -1;
      if (cur < 0) {
        ++fresh_needed;
      } else if (p >= write_page0 && ref_count[static_cast<size_t>(cur)] > 1) {
        ++fresh_needed;
      }
    }
    return fresh_needed;
  }

  template <class CopyPageFn, class UploadBtFn>
  void ensure_pages(int req, int end_pos, int write_from_pos, CopyPageFn&& copy_page_fn,
                    UploadBtFn&& upload_bt_fn) {
    if (!enabled || req < 0 || req >= static_cast<int>(slot_pages.size()) || end_pos <= 0 || page_tokens <= 0)
      return;
    const int need_pages = std::min<int>(max_pages, (end_pos + page_tokens - 1) / page_tokens);
    const int write_page0 = write_from_pos >= 0 ? (write_from_pos / page_tokens) : need_pages;
    auto& sp = slot_pages[static_cast<size_t>(req)];
    const size_t old_len = sp.size();

    struct PendingPage {
      int page;
      int32_t prev_phys;
      int32_t new_phys;
    };
    // VX-14: reserve rollback/commit storage before acquiring any physical page so push_back/resize cannot throw mid-loop.
    std::vector<PendingPage> plan;
    plan.reserve(static_cast<size_t>(need_pages));
    sp.reserve(static_cast<size_t>(need_pages));

    // Phase 1: allocate all fresh/copy-on-write physical pages and run page copies while
    // slot_pages[req] still retains references to prev_phys so evict_cb can never free prev_phys.
    try {
      for (int p = 0; p < need_pages; ++p) {
        const int32_t cur = static_cast<size_t>(p) < old_len ? sp[static_cast<size_t>(p)] : -1;
        if (cur < 0) {
          const int32_t fresh = alloc_page(req);
          plan.push_back({p, -1, fresh});
        } else if (p >= write_page0 && ref_count[static_cast<size_t>(cur)] > 1) {
          if (free_pages.empty() && evict_cb) (void)evict_cb(16);
          if (ref_count[static_cast<size_t>(cur)] > 1) {
            const int32_t fresh = alloc_page(req);
            try {
              copy_page_fn(fresh, cur);
            } catch (...) {
              unref_page(fresh);
              throw;
            }
            plan.push_back({p, cur, fresh});
          }
        }
      }
    } catch (...) {
      for (auto it = plan.rbegin(); it != plan.rend(); ++it) unref_page(it->new_phys);
      throw;
    }

    if (plan.empty()) return;

    // Phase 2: commit slot_pages[req], rebuild host block-table mirror, and upload to device.
    // On upload failure, restore slot_pages[req] and h_bt so no freed physical page ID remains visible.
    if (sp.size() < static_cast<size_t>(need_pages)) {
      sp.resize(static_cast<size_t>(need_pages), -1);
    }
    for (const auto& it : plan) {
      sp[static_cast<size_t>(it.page)] = it.new_phys;
    }
    rebuild_host_slot_bt(req);
    try {
      upload_bt_fn(req);
    } catch (...) {
      for (const auto& it : plan) {
        if (static_cast<size_t>(it.page) < old_len) {
          sp[static_cast<size_t>(it.page)] = it.prev_phys;
        }
      }
      sp.resize(old_len);
      rebuild_host_slot_bt(req);
      for (auto it = plan.rbegin(); it != plan.rend(); ++it) unref_page(it->new_phys);
      throw;
    }

    for (const auto& it : plan) {
      if (it.prev_phys >= 0) unref_page(it.prev_phys);
    }
  }

  template <class UploadBtFn>
  void release_slot(int req, int from_page, UploadBtFn&& upload_bt_fn) {
    if (!enabled || req < 0 || req >= static_cast<int>(slot_pages.size())) return;
    auto& sp = slot_pages[static_cast<size_t>(req)];
    const int limit = std::min<int>(max_pages, static_cast<int>(sp.size()));
    const int start_p = std::max(0, from_page);
    std::vector<int32_t> to_unref;
    for (int p = start_p; p < limit; ++p) {
      if (sp[static_cast<size_t>(p)] >= 0) to_unref.push_back(sp[static_cast<size_t>(p)]);
    }
    if (to_unref.empty()) return;
    const std::vector<int32_t> prev_sp = sp;
    for (int p = start_p; p < limit; ++p) sp[static_cast<size_t>(p)] = -1;
    rebuild_host_slot_bt(req);
    try {
      upload_bt_fn(req);
    } catch (...) {
      sp = prev_sp;
      rebuild_host_slot_bt(req);
      throw;
    }
    for (int32_t phys : to_unref) unref_page(phys);
  }

  int free_page_count() const noexcept {
    return enabled ? static_cast<int>(free_pages.size() + free_ram_pages.size()) : 0;
  }

  int free_vram_page_count() const noexcept {
    return enabled ? static_cast<int>(free_pages.size()) : 0;
  }

  std::vector<int32_t> get_slot_pages(int req, int num_pages) const {
    std::vector<int32_t> out;
    if (!enabled || req < 0 || req >= static_cast<int>(slot_pages.size()) || num_pages <= 0) return out;
    const auto& sp = slot_pages[static_cast<size_t>(req)];
    const int n = std::min<int>({num_pages, max_pages, static_cast<int>(sp.size())});
    out.reserve(static_cast<size_t>(n));
    for (int p = 0; p < n; ++p) {
      if (sp[static_cast<size_t>(p)] < 0) break;
      out.push_back(sp[static_cast<size_t>(p)]);
    }
    return out;
  }

  void retain_pages(const std::vector<int32_t>& phys_pages) noexcept {
    if (!enabled) return;
    for (int32_t phys : phys_pages) {
      if (valid_phys(phys) && ref_count[static_cast<size_t>(phys)] > 0) {
        ++ref_count[static_cast<size_t>(phys)];
      }
    }
  }

  void release_pages(const std::vector<int32_t>& phys_pages) noexcept {
    if (!enabled) return;
    for (int32_t phys : phys_pages) unref_page(phys);
  }

  template <class UploadBtFn>
  void install_pages(int req, const std::vector<int32_t>& phys_pages, UploadBtFn&& upload_bt_fn) {
    if (!enabled || req < 0 || req >= static_cast<int>(slot_pages.size())) return;
    auto& sp = slot_pages[static_cast<size_t>(req)];
    if (sp.size() < static_cast<size_t>(max_pages)) sp.resize(static_cast<size_t>(max_pages), -1);
    const std::vector<int32_t> prev_sp = sp;
    const int n = std::min<int>(static_cast<int>(phys_pages.size()), max_pages);
    for (int p = 0; p < n; ++p) {
      const int32_t phys = phys_pages[static_cast<size_t>(p)];
      if (!valid_phys(phys) || ref_count[static_cast<size_t>(phys)] <= 0)
        fail("gpu: install_pages received invalid or unreferenced physical page {} at slot index {}", phys, p);
    }
    std::vector<int32_t> retained;
    retained.reserve(static_cast<size_t>(n));
    std::vector<int32_t> next_sp(static_cast<size_t>(max_pages), -1);
    for (int p = 0; p < n; ++p) {
      const int32_t phys = phys_pages[static_cast<size_t>(p)];
      ++ref_count[static_cast<size_t>(phys)];
      retained.push_back(phys);
      next_sp[static_cast<size_t>(p)] = phys;
    }
    sp = std::move(next_sp);
    rebuild_host_slot_bt(req);
    try {
      upload_bt_fn(req);
    } catch (...) {
      sp = prev_sp;
      rebuild_host_slot_bt(req);
      for (int32_t phys : retained) unref_page(phys);
      throw;
    }
    for (int32_t old_phys : prev_sp) {
      if (old_phys >= 0) unref_page(old_phys);
    }
  }
};

struct AutoRamKvRebalance {
  int64_t usable_pages = 0;
  int64_t total_pages = 0;
  bool upfront_single = false;
};

// Rebalance single-request VRAM KV page count after the actual mapped pinned RAM page count is known.
// Guarantees single-slot auto RAM-KV capping never shrinks usable_pages + actual_ram_pages below max_pages
// (e.g. tight host RAM budget, pooled cap, can_map == 0, or cudaHostAllocMapped failure).
inline AutoRamKvRebalance rebalance_auto_ram_kv(int64_t max_pages, int64_t usable_pages,
                                                int64_t total_pages, bool upfront_single,
                                                bool auto_capped_single_vram,
                                                int64_t actual_ram_pages) noexcept {
  AutoRamKvRebalance out{usable_pages, total_pages, upfront_single};
  if (!auto_capped_single_vram) return out;
  const int64_t got_ram = std::max<int64_t>(0, actual_ram_pages);
  if (out.usable_pages + got_ram < max_pages) {
    out.usable_pages = std::max<int64_t>(out.usable_pages, max_pages - got_ram);
  }
  if (got_ram == 0) {
    out.total_pages = out.usable_pages;
    out.upfront_single = true;
  } else {
    out.total_pages = out.usable_pages + 1;
    out.upfront_single = false;
  }
  return out;
}

}  // namespace vx::gpu
