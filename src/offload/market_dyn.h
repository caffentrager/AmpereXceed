#pragma once
// Dynamic VRAM expert market (S3): manages the dynamically resident expert portion of the VRAM tier at runtime.
//
// Currency: value of an expert in VRAM = P(used in a window) x link time saved (blob bytes / link bandwidth)
// x the fraction of that link time exposed on the layer's critical path (exposure ratio rho_l, measured by the
// scheduler). Value per byte = value / blob bytes. The rent of a size class is the lowest admitted value per
// byte (the threshold a newcomer must beat).
//
// Placement lifecycle: Absent -> Reserved (a victim slot set aside) -> Moving (the GPU pull is in flight) -> Ready;
// Ready <-> Leased (host readers); Ready -> Evicting (victim of this window: out of the device table) -> Absent once the
// slot is overwritten, or back to Ready if the window did not use the slot. Every placement of a slot bumps its
// generation; a lease names it.
// Device table: kernels read vram_ptr[layer * E + expert]. Only Ready placements are published, at a window
// boundary, in stream order (the patch list the window's first kernel applies). A victim is removed from the table at
// the start of the window that may overwrite it; the slot is reused only after every window that could read the old
// entry has completed (completed-epoch word, exec::vx_reached).
// Size classes (Infernix-style frame pools): one slot pool per distinct expert blob size, so
// the VRAM stays packed; a landing takes a victim of its own class.
// Zones (S3): items without a RAM copy (the static zone, chosen by value at load when RAM cannot hold every expert) are
// never evicted in S3 - the SSD tier that would make them evictable is S5. Items with a RAM copy (the dynamic zone)
// move freely.
// Threads: owned serially by the scheduler thread.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "mem/market.h"

namespace vx::offload {

struct SlotClass {
  uint64_t bytes = 0;            // blob bytes of the class
  uint64_t base = 0;             // device address of the class arena
  int n_slots = 0;
  // Post-capture growth (s3:grow): slots n_base.. live in a second arena, added once after graph capture (0 = one arena)
  uint64_t base2 = 0;
  int n_base = 0;
  uint64_t addr(int s) const { return base2 && s >= n_base ? base2 + bytes * static_cast<uint64_t>(s - n_base) : base + bytes * static_cast<uint64_t>(s); }
  std::vector<uint64_t> lent{};    // Workspace lending (s3:ws_lend): device addresses of lent slots, slot index n_slots + k
};

struct TablePatch {
  uint32_t index;                // layer * E + expert
  uint32_t reserved;
  uint64_t value;                // device pointer, 0 = absent
};

struct Victim {
  int cls = -1;
  int slot = -1;
  uint64_t ptr = 0;              // device address of the slot
};

// What the GPU landed in a window (prefetch or demand pull into a victim slot).
struct Landing {
  int layer = -1, expert = -1;
  int cls = -1, slot = -1;
  bool ok = false;
  bool untouched = false;  // popped, but dropped before any byte was written: the victim keeps its expert
  bool deferred = false;   // g2 reserved this slot; copy completion arrives after this window
};

class MovingMarket;
// Owned by one market and one placement generation. Only the stage's completed refill event may finish it.
// The ticket never exposes a readable placement; Moving stays absent from the device table.
struct RefillTicket {
  const MovingMarket* owner = nullptr;
  int layer = -1, expert = -1, cls = -1, slot = -1;
  uint32_t generation = 0, epoch = 0;
};

struct MarketStats {
  uint64_t landings = 0, promotions = 0, victims_used = 0, victims_returned = 0, refused = 0;
  uint64_t s3_ghost_hits = 0, s3_promotions = 0;
  double rent_per_byte = 0;
};

enum class EvictPolicy : uint8_t { Value = 0, S3Fifo = 1, Lrfu = 2 };
inline const char* evict_policy_name(EvictPolicy p) {
  switch (p) {
    case EvictPolicy::S3Fifo: return "s3fifo";
    case EvictPolicy::Lrfu: return "lrfu";
    default: return "val";
  }
}

class MovingMarket final : public mem::Market {
 public:
  // n_layers x n_expert items; cls_of_layer gives the size class of each layer; blob_of_layer its bytes.
  MovingMarket(std::string name, int n_layers, int n_expert, std::vector<int> cls_of_layer, std::vector<uint64_t> blob_of_layer);

  // ---- mem::Market ------------------------------------------------------------------------------------------------
  std::string name() const override { return name_; }
  mem::Tier tier() const override { return mem::Tier::Vram; }
  uint64_t capacity() const override { return cap_; }
  uint64_t used() const override { return used_; }
  bool bid(const mem::Bid& b) override;          // Reserved if a slot of its class beats the rent (or is free)
  double rent() const override;
  mem::State state(const mem::Item& it) const override;
  mem::Acquire acquire(const mem::Item& it, uint32_t epoch, mem::Lease* out) override;
  void release(const mem::Lease& l) override;
  void release_epoch(uint32_t epoch) override;
  // P1 owned Ready expert retains only. The caller has already drained GPU/side work.
  // Validate item/gen/full epoch/slot and multiplicity before changing anything; unrelated owners remain held.
  bool release_ready_leases(uint32_t epoch, std::span<const mem::Lease> owned);
  void moving(const mem::Item& it) override;
  void ready(const mem::Item& it, bool ok) override;
  bool evict(const mem::Item& it, mem::Tier to) override;

  // ---- load-time placement --------------------------------------------------------------------------------------
  void set_classes(std::vector<SlotClass> c);
  // Post-capture arena growth: `more` empty slots for class c in fresh arena base2 (once per class, between load and the
  // first window). Empty slots are every window's first victims, so landings fill them before anything is evicted.
  void extend(int c, uint64_t base2, int more);
  // Seed grown slots immediately after extend, outside a window: place items in the given order into free grown slots of
  // their class (slots n_base..), marked Ready immediately with table patches pending; the caller copies the blobs and
  // publishes the table. Already placed or pinned items and classes without free grown slots are skipped.
  std::vector<Landing> seed_extension(const std::vector<std::pair<int, int>>& items);
  // Initial fill: items in value-per-byte order (ties: layer, id), into their class slots. Returns (cls, slot) per item
  // placed (Ready, gen 1). `pinned` marks static-zone items (no RAM copy).
  struct Seed { int layer, expert; double value; bool pinned; };
  std::vector<Landing> seed(const std::vector<Seed>& items);
  // Prefetch ring reservation (pf_slots): before seed, reserve the last n slots of class c for the prefetch ring (never
  // seeded, never victims). Returns their slot indices. After each window the ring left by the GPU is restored via
  // set_pf_slots: a slot exchanged into the cache stops being a pf slot, and the evicted victim takes its place.
  std::vector<int> reserve_pf(int c, int n);
  void set_pf_slots(int c, const std::vector<int>& slots);

  // ---- window protocol (scheduler thread) ----------------------------------------------------------------------------
  // Values per window, from the scheduler: p_use (EWMA of use), link us of a blob, exposure ratio of the layer.
  void set_value(int layer, int expert, double value_us) {
    val_[idx(layer, expert)] = (std::isfinite(value_us) && value_us >= 0.0) ? value_us : 0.0;
  }
  double value(int layer, int expert) const { return val_[idx(layer, expert)]; }
  // Start of window `epoch`: choose up to want[c] victims per class (lowest value per byte among unleased, unpinned
  // Ready items whose value is below `max_value_per_byte` x hysteresis), take them out of the device table. Returns
  // the victims in the order the GPU should pop them (cheapest last = popped first) and appends table patches.
  // eligible (S5 exclusive placement, s3:excl): item-indexed, 0 = not a victim this window (no RAM copy yet and worth
  // one: its write-back is under way or due); nullptr = every item may be one.
  std::vector<Victim> begin_window(uint32_t epoch, uint32_t completed_epoch, const std::vector<int>& want,
                                   std::vector<TablePatch>* patches, const std::vector<uint8_t>* eligible = nullptr);
  // End of window: what the GPU landed. Landed items become Ready in their victim slot (published by the next
  // begin_window's patches); victims that were not overwritten return to Ready.
  void end_window(uint32_t epoch, const std::vector<Landing>& landed, const std::vector<int>& popped_per_class,
                  std::vector<RefillTicket>* refills = nullptr);
  void abort_window(bool victims_untouched = false);
  // Only between windows, after the copy stream is quiescent. ok=false releases a failed/canceled copy's slot.
  // Duplicate/stale/wrong-owner completion is rejected. A demand duplicate keeps the first Moving placement.
  bool finish_refill(const RefillTicket& ticket, bool ok, bool count_promotion = true);
  std::vector<TablePatch> take_pending_patches();
  uint32_t last_epoch() const { return last_epoch_; }

  // v0.5.0 M5: Scan-resistant S3-FIFO and recency-frequency LRFU eviction policies for VRAM L1 dynamic cache.
  void set_evict_policy(EvictPolicy p, double lrfu_lambda = 0.02);
  EvictPolicy evict_policy() const { return evict_policy_; }
  void note_access(int layer, int expert, uint32_t epoch) noexcept;
  uint8_t s3_tag_of(int layer, int expert) const { return s3_tag_[idx(layer, expert)]; }
  float lrfu_crf_of(int layer, int expert) const { return lrfu_crf_[idx(layer, expert)]; }

  bool resident(int layer, int expert) const { return slot_of_[idx(layer, expert)] >= 0 && st_[idx(layer, expert)] == mem::State::Ready; }
  bool pinned(int layer, int expert) const { return pin_[idx(layer, expert)] != 0; }
  uint64_t ptr(int layer, int expert) const {    // device address if placed, else 0
    const int s = slot_of_[idx(layer, expert)];
    return s < 0 ? 0 : slot_addr(static_cast<size_t>(cls_of_layer_[static_cast<size_t>(layer)]), static_cast<size_t>(s));
  }
  int n_classes() const { return static_cast<int>(cls_.size()); }
  const SlotClass& cls(int c) const { return cls_[static_cast<size_t>(c)]; }
  int cls_of_layer(int l) const { return cls_of_layer_[static_cast<size_t>(l)]; }
  int free_slots(int c, uint32_t completed_epoch) const;
  MarketStats stats() const {
    MarketStats s = st_count_;
    s.rent_per_byte = rent();
    return s;
  }
  std::string describe() const;
  // Everything placed (Ready or Leased), for the first device table.
  std::vector<TablePatch> full_table() const;

  // ---- Workspace lending (s3:ws_lend): lent slots (S4 prefill workspace between prefill runs) ---------------------
  // Extra slots of class c at fixed device addresses, slot index n_slots + k; once, before the first lend. Closed until
  // open_lent(): a closed slot is never a victim, never bid for and never priced.
  void add_lent(int c, std::vector<uint64_t> addrs);
  void clear_lent();
  // Between windows: the lent slots open, empty.
  void open_lent();
  // Between windows, with the GPU and the refill stream quiescent and every refill ticket finished: every item in a lent
  // slot leaves VRAM in (class, slot) order - its RAM copy stays authoritative, table patch 0 - and the slots close.
  // False and nothing changed when a lent slot is a victim, refill-owned or prefetch-ring-owned, or holds a leased / pinned / non-Ready item.
  bool close_lent(std::vector<int>* dropped = nullptr);
  // The fill: items in the given order into the free open lent slots of their class, Ready at once (the caller copies
  // the blobs and publishes the table before the next window). Placed or pinned items are skipped; at most max_bytes.
  std::vector<Landing> place_lent(const std::vector<std::pair<int, int>>& items, uint64_t max_bytes);
  std::vector<RefillTicket> place_lent_async(const std::vector<std::pair<int, int>>& items, uint64_t max_bytes,
                                             uint32_t completed_epoch, size_t* cursor = nullptr, uint32_t epoch = 0);
  bool lent_open() const { return lent_open_; }
  uint64_t lent_bytes() const;
  int lent_slots() const;

 private:
  size_t idx(int l, int e) const { return static_cast<size_t>(l) * E_ + e; }
  struct SlotRec {
    int owner = -1;              // item index or -1
    uint32_t gen = 0;
    bool victim = false;
    bool pf = false;            // pf_slots: in the GPU's prefetch ring (no owner, not a victim candidate)
    bool refill = false;        // a cross-window copy owns the slot until its exact ticket completes
    uint32_t refill_epoch = 0;
    uint32_t free_after = 0;     // epoch after which the slot may be overwritten (completed-epoch rule)
  };
  std::string name_;
  int NL_, E_;
  std::vector<int> cls_of_layer_;
  std::vector<uint64_t> blob_;
  std::vector<SlotClass> cls_;
  std::vector<std::vector<SlotRec>> slots_;
  std::vector<int> slot_of_;
  std::vector<mem::State> st_;
  std::vector<uint32_t> gen_, leases_;
  std::vector<uint8_t> pin_;
  std::vector<double> val_;
  EvictPolicy evict_policy_ = EvictPolicy::Value;
  double lrfu_lambda_ = 0.02;
  // v0.5.0 M5: per-expert S3-FIFO (0=Out, 1=Small probation, 2=Main core, 3=Ghost) & LRFU CRF metadata
  std::vector<uint8_t> s3_tag_;
  std::vector<uint8_t> s3_freq_;
  std::vector<float> lrfu_crf_;
  std::vector<uint32_t> lrfu_last_ep_;
  double effective_evict_pb(size_t o, double inv_b, uint32_t epoch) const noexcept;
  struct EpochLease { int item; uint32_t gen, epoch; mem::ItemKind kind; };
  std::vector<std::vector<EpochLease>> epoch_leases_;  // epoch %64 is a bucket, never the full identity
  bool window_open_ = false;
  uint32_t last_epoch_ = 0;
  bool lent_open_ = false;  // ws_lend: lent slots are active in the market (between prefill runs)
  uint32_t lent_gen_floor_ = 0;
  // ws_lend: a lent slot (index >= n_slots) while lent slots are closed
  bool closed(size_t c, size_t s) const { return s >= static_cast<size_t>(cls_[c].n_slots) && !lent_open_; }
  uint64_t slot_addr(size_t c, size_t s) const {
    const SlotClass& k = cls_[c];
    return s < static_cast<size_t>(k.n_slots) ? k.addr(static_cast<int>(s)) : k.lent[s - static_cast<size_t>(k.n_slots)];
  }
  std::vector<Victim> cur_victims_;
  std::vector<TablePatch> pending_;
  uint64_t cap_ = 0, used_ = 0;
  MarketStats st_count_;
};

}  // namespace vx::offload
