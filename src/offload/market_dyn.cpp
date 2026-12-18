// 4c moving VRAM market (S3), see market_dyn.h.
#include "offload/market_dyn.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <numeric>

#include "exec/work.h"
#include "core/error.h"

namespace vx::offload {

using mem::Acquire;
using mem::State;

MovingMarket::MovingMarket(std::string name, int n_layers, int n_expert, std::vector<int> cls_of_layer, std::vector<uint64_t> blob_of_layer)
    : name_(std::move(name)), NL_(n_layers), E_(n_expert), cls_of_layer_(std::move(cls_of_layer)), blob_(std::move(blob_of_layer)) {
  const size_t n = static_cast<size_t>(NL_) * E_;
  slot_of_.assign(n, -1);
  st_.assign(n, State::Absent);
  gen_.assign(n, 0);
  leases_.assign(n, 0);
  pin_.assign(n, 0);
  val_.assign(n, 0.0);
  s3_tag_.assign(n, 0);
  s3_freq_.assign(n, 0);
  lrfu_crf_.assign(n, 0.0f);
  lrfu_last_ep_.assign(n, 0);
  epoch_leases_.resize(64);
}

void MovingMarket::set_evict_policy(EvictPolicy p, double lrfu_lambda) {
  evict_policy_ = p;
  if (std::isfinite(lrfu_lambda) && lrfu_lambda > 0.0 && lrfu_lambda <= 1.0) lrfu_lambda_ = lrfu_lambda;
}

void MovingMarket::note_access(int layer, int expert, uint32_t epoch) noexcept {
  if (layer < 0 || layer >= NL_ || expert < 0 || expert >= E_) return;
  const size_t i = idx(layer, expert);
  // S3-FIFO O(1) hit counter + probation -> Main promotion on repeated access
  const uint8_t tag = s3_tag_[i];
  if (tag == 1) {
    if (s3_freq_[i] < 3) ++s3_freq_[i];
    if (s3_freq_[i] >= 2) {
      s3_tag_[i] = 2;  // promote from Small probation to protected Main core
      s3_freq_[i] = 1;
      ++st_count_.s3_promotions;
    }
  } else if (tag == 2) {
    if (s3_freq_[i] < 3) ++s3_freq_[i];
  }
  // LRFU Combined Recency and Frequency update: CRF(t) = CRF(t_prev) * 2^(-lambda * dt) + 1
  const uint32_t prev = lrfu_last_ep_[i];
  const uint32_t dt = (epoch > prev) ? (epoch - prev) : 0u;
  const float decay = (dt == 0u) ? 1.0f : std::exp2f(-static_cast<float>(lrfu_lambda_ * static_cast<double>(dt)));
  lrfu_crf_[i] = lrfu_crf_[i] * decay + 1.0f;
  lrfu_last_ep_[i] = epoch;
}

double MovingMarket::effective_evict_pb(size_t o, double inv_b, uint32_t epoch) const noexcept {
  const double raw_pb = val_[o] * inv_b;
  const double pb = std::isfinite(raw_pb) ? raw_pb : 0.0;
  if (evict_policy_ == EvictPolicy::S3Fifo) {
    const uint8_t tag = s3_tag_[o];
    const uint8_t freq = s3_freq_[o];
    if (tag == 1) {
      // Small probation queue: one-hit-wonders (freq == 0) are evicted first before touching Main core
      return pb * (freq == 0 ? 0.25 : 0.75);
    }
    if (tag == 2) {
      // Main core: boost protection proportionally to saturating 2-bit hit counter
      return pb * (1.0 + 0.25 * static_cast<double>(freq));
    }
    return pb;
  }
  if (evict_policy_ == EvictPolicy::Lrfu) {
    const uint32_t prev = lrfu_last_ep_[o];
    const uint32_t dt = (epoch > prev) ? (epoch - prev) : 0u;
    const double decay = (dt == 0u) ? 1.0 : std::exp2(-lrfu_lambda_ * static_cast<double>(dt));
    const double crf = static_cast<double>(lrfu_crf_[o]) * decay;
    const double lrfu_w = 0.25 + 0.75 * (crf / (1.0 + crf));
    return pb * lrfu_w;
  }
  return pb;
}

void MovingMarket::set_classes(std::vector<SlotClass> c) {
  cls_ = std::move(c);
  slots_.assign(cls_.size(), {});
  cap_ = 0;
  for (size_t k = 0; k < cls_.size(); ++k) {
    slots_[k].assign(static_cast<size_t>(cls_[k].n_slots), {});
    cap_ += cls_[k].bytes * static_cast<uint64_t>(cls_[k].n_slots);
  }
}



void MovingMarket::extend(int c, uint64_t base2, int more) {
  if (c < 0 || c >= static_cast<int>(cls_.size()) || more <= 0 || !base2 || window_open_ || cls_[static_cast<size_t>(c)].base2 ||
      !cls_[static_cast<size_t>(c)].lent.empty())  // Workspace-lent lent slots sit at n_slots..: growing would move them
    fail("{}: class {} grows once, by a positive count into a fresh arena, outside a window and before lent slots", name_, c);
  SlotClass& k = cls_[static_cast<size_t>(c)];
  k.base2 = base2;
  k.n_base = k.n_slots;
  k.n_slots += more;
  slots_[static_cast<size_t>(c)].resize(static_cast<size_t>(k.n_slots));
  cap_ += k.bytes * static_cast<uint64_t>(more);
}

std::vector<Landing> MovingMarket::seed(const std::vector<Seed>& items) {
  std::vector<size_t> order(items.size());
  std::iota(order.begin(), order.end(), size_t{0});
  auto pb = [&](const Seed& s) {
    const double v = s.value / static_cast<double>(blob_[static_cast<size_t>(s.layer)]);
    return std::isfinite(v) ? v : 0.0;
  };
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    const Seed &x = items[a], &y = items[b];
    if (pb(x) != pb(y)) return pb(x) > pb(y);
    if (x.layer != y.layer) return x.layer < y.layer;
    return x.expert < y.expert;
  });
  std::vector<int> next(cls_.size(), 0);
  std::vector<Landing> out;
  for (size_t i : order) {
    const Seed& s = items[i];
    const int c = cls_of_layer_[static_cast<size_t>(s.layer)];
    auto& sc = slots_[static_cast<size_t>(c)];
    while (next[static_cast<size_t>(c)] < cls_[static_cast<size_t>(c)].n_slots && sc[static_cast<size_t>(next[static_cast<size_t>(c)])].pf)
      ++next[static_cast<size_t>(c)];
    if (next[static_cast<size_t>(c)] >= cls_[static_cast<size_t>(c)].n_slots) {
      if (s.pinned) fail("s3: pf_slots left no VRAM slot for static-zone expert {} of layer {} (no RAM copy)", s.expert, s.layer);
      continue;
    }
    const int slot = next[static_cast<size_t>(c)]++;
    const size_t it = idx(s.layer, s.expert);
    SlotRec& sr = slots_[static_cast<size_t>(c)][static_cast<size_t>(slot)];
    sr.owner = static_cast<int>(it);
    sr.gen++;
    slot_of_[it] = slot;
    st_[it] = State::Ready;
    gen_[it] = sr.gen;
    pin_[it] = s.pinned ? 1 : 0;
    val_[it] = (std::isfinite(s.value) && s.value >= 0.0) ? s.value : 0.0;
    s3_tag_[it] = 2;   // Seeded core experts enter protected Main queue
    s3_freq_[it] = 2;
    lrfu_crf_[it] = 2.0f;
    used_ += blob_[static_cast<size_t>(s.layer)];
    out.push_back({s.layer, s.expert, c, slot, true});
  }
  return out;
}
std::vector<int> MovingMarket::reserve_pf(int c, int n) {
  auto& sl = slots_[static_cast<size_t>(c)];
  std::vector<int> out;
  for (int s = static_cast<int>(sl.size()) - 1; s >= 0 && static_cast<int>(out.size()) < n; --s) {
    SlotRec& r = sl[static_cast<size_t>(s)];
    if (r.owner >= 0 || r.pf) fail("s3: reserve_pf after seed (class {} slot {})", c, s);
    r.pf = true;
    out.push_back(s);
  }
  return out;
}
void MovingMarket::set_pf_slots(int c, const std::vector<int>& slots) {
  auto& sl = slots_[static_cast<size_t>(c)];
  for (SlotRec& r : sl) r.pf = false;
  for (int s : slots) {
    if (s < 0 || static_cast<size_t>(s) >= sl.size()) fail("s3: pf ring slot {} outside class {}", s, c);
    SlotRec& r = sl[static_cast<size_t>(s)];
    if (r.owner >= 0 || r.victim || r.pf) fail("s3: pf ring slot {} of class {} is owned, a victim or listed twice", s, c);
    r.pf = true;
  }
}

std::vector<Landing> MovingMarket::seed_extension(const std::vector<std::pair<int, int>>& items) {
  if (window_open_) fail("{}: grown slots are seeded outside a window", name_);
  std::vector<size_t> next(cls_.size());
  for (size_t c = 0; c < cls_.size(); ++c)
    next[c] = static_cast<size_t>(cls_[c].base2 ? cls_[c].n_base : cls_[c].n_slots);
  std::vector<Landing> out;
  for (const auto& [l, e] : items) {
    if (l < 0 || l >= NL_ || e < 0 || e >= E_) continue;
    const size_t it = idx(l, e);
    if (slot_of_[it] >= 0 || pin_[it]) continue;
    const size_t c = static_cast<size_t>(cls_of_layer_[static_cast<size_t>(l)]);
    auto& sl = slots_[c];
    const size_t end = static_cast<size_t>(cls_[c].n_slots);  // own slots only (anything after them is not grown)
    while (next[c] < end && sl[next[c]].owner >= 0) ++next[c];
    if (next[c] >= end) continue;
    const size_t s = next[c]++;
    SlotRec& r = sl[s];
    r.owner = static_cast<int>(it);
    r.gen++;
    slot_of_[it] = static_cast<int>(s);
    st_[it] = State::Ready;
    gen_[it] = r.gen;
    pin_[it] = 0;
    used_ += blob_[static_cast<size_t>(l)];
    pending_.push_back({static_cast<uint32_t>(it), 0, cls_[c].addr(static_cast<int>(s))});
    out.push_back({l, e, static_cast<int>(c), static_cast<int>(s), true});
  }
  return out;
}



bool MovingMarket::bid(const mem::Bid& b) {
  if (window_open_ || b.item.kind != mem::ItemKind::Expert || b.item.layer < 0 || b.item.layer >= NL_ ||
      b.item.id < 0 || b.item.id >= E_)
    return false;
  if (!std::isfinite(b.value) || b.value < 0.0) {
    ++st_count_.refused;
    return false;
  }
  const size_t it = idx(b.item.layer, b.item.id);
  if (slot_of_[it] >= 0) return true;
  const int c = cls_of_layer_[static_cast<size_t>(b.item.layer)];
  auto& sl = slots_[static_cast<size_t>(c)];
  int best = -1;
  const double raw_bid_pb = b.per_byte();
  double best_pb = std::isfinite(raw_bid_pb) ? raw_bid_pb : 0.0;
  for (size_t s = 0; s < sl.size(); ++s) {
    if (sl[s].pf || sl[s].refill || sl[s].victim || closed(static_cast<size_t>(c), s)) continue;
    if (sl[s].owner < 0) {
      best = static_cast<int>(s);
      break;
    }
    const size_t o = static_cast<size_t>(sl[s].owner);
    if (pin_[o] || leases_[o] || st_[o] != State::Ready) continue;
    const double raw_pb = val_[o] / static_cast<double>(blob_[o / static_cast<size_t>(E_)]);
    const double pb = std::isfinite(raw_pb) ? raw_pb : 0.0;
    if (pb < best_pb) best_pb = pb, best = static_cast<int>(s);
  }
  if (best < 0) {
    ++st_count_.refused;
    return false;
  }
  SlotRec& sr = sl[static_cast<size_t>(best)];
  if (sr.owner >= 0) {
    const size_t o = static_cast<size_t>(sr.owner);
    slot_of_[o] = -1;
    st_[o] = State::Absent;
    used_ -= blob_[o / static_cast<size_t>(E_)];
    pending_.push_back({static_cast<uint32_t>(o), 0, 0});
    if (evict_fn_) evict_fn_({mem::ItemKind::Expert, static_cast<int32_t>(o / static_cast<size_t>(E_)), static_cast<int32_t>(o % static_cast<size_t>(E_))}, mem::Tier::Ram);
  }
  sr.owner = static_cast<int>(it);
  sr.gen++;
  slot_of_[it] = best;
  st_[it] = State::Reserved;
  gen_[it] = sr.gen;
  val_[it] = (std::isfinite(b.value) && b.value >= 0.0) ? b.value : 0.0;
  used_ += blob_[static_cast<size_t>(b.item.layer)];
  return true;
}

double MovingMarket::rent() const {
  bool have = false;
  double r = 0.0;
  for (size_t c = 0; c < slots_.size(); ++c) {
    const double inv_b = cls_[c].bytes > 0 ? (1.0 / static_cast<double>(cls_[c].bytes)) : 0.0;
    const auto& sl = slots_[c];
    for (size_t k = 0; k < sl.size(); ++k) {
      const SlotRec& s = sl[k];
      if (s.pf || s.refill || s.victim || closed(c, k)) continue;  // Skip prefetch/refill/victim/lent slots
      if (s.owner < 0) return 0.0;
      const size_t o = static_cast<size_t>(s.owner);
      if (pin_[o]) continue;
      const double raw_pb = val_[o] * inv_b;
      const double pb = std::isfinite(raw_pb) ? raw_pb : 0.0;
      if (!have || pb < r) {
        r = pb;
        have = true;
      }
    }
  }
  return have ? r : 0.0;
}

int MovingMarket::free_slots(int c, uint32_t completed_epoch) const {
  if (c < 0 || static_cast<size_t>(c) >= slots_.size()) return 0;
  const auto& sl = slots_[static_cast<size_t>(c)];
  int n = 0;
  for (size_t s = 0; s < sl.size(); ++s) {
    const SlotRec& r = sl[s];
    if (r.owner < 0 && !r.victim && !r.pf && !r.refill && !closed(static_cast<size_t>(c), s) &&
        exec::vx_reached(completed_epoch, r.free_after))
      ++n;
  }
  return n;
}

State MovingMarket::state(const mem::Item& it) const {
  if (it.kind != mem::ItemKind::Expert || it.layer < 0 || it.layer >= NL_ || it.id < 0 || it.id >= E_)
    return State::Absent;
  const size_t i = idx(it.layer, it.id);
  return leases_[i] && st_[i] == State::Ready ? State::Leased : st_[i];
}

Acquire MovingMarket::acquire(const mem::Item& it, uint32_t epoch, mem::Lease* out) {
  if (it.kind != mem::ItemKind::Expert || it.layer < 0 || it.layer >= NL_ || it.id < 0 || it.id >= E_)
    return Acquire::Absent;
  const size_t i = idx(it.layer, it.id);
  switch (st_[i]) {
    case State::Absent: return Acquire::Absent;
    case State::Reserved:
    case State::Moving: return Acquire::NotReady;
    case State::Evicting: return Acquire::Evicting;
    default: break;
  }
  ++leases_[i];
  epoch_leases_[epoch % 64].push_back(EpochLease{static_cast<int>(i), gen_[i], epoch, it.kind});
  if (out) *out = {it, mem::Tier::Vram, gen_[i], static_cast<uint64_t>(slot_of_[i]), epoch};
  return Acquire::Ok;
}

void MovingMarket::release(const mem::Lease& l) {
  if (l.item.layer < 0 || l.item.layer >= NL_ || l.item.id < 0 || l.item.id >= E_ || l.tier != mem::Tier::Vram) return;
  const size_t i = idx(l.item.layer, l.item.id);
  if (gen_[i] != l.gen || leases_[i] == 0 || slot_of_[i] < 0 || l.slot != static_cast<uint64_t>(slot_of_[i])) return;
  auto& v = epoch_leases_[l.epoch % 64];
  for (size_t k = 0; k < v.size(); ++k)
    if (v[k].item == static_cast<int>(i) && v[k].gen == l.gen && v[k].epoch == l.epoch && v[k].kind == l.item.kind) {
      --leases_[i];  // only a matching receipt can release a retain
      v.erase(v.begin() + static_cast<std::ptrdiff_t>(k));
      break;
    }
}

bool MovingMarket::release_ready_leases(uint32_t epoch, std::span<const mem::Lease> owned) {
  if (owned.empty()) return true;
  // All allocations and all checks precede mutation. The caller is the one serial market owner.
  std::vector<uint32_t> want(leases_.size(), 0);
  for (const auto& l : owned) {
    if (l.epoch != epoch || l.item.kind != mem::ItemKind::Expert || l.tier != mem::Tier::Vram ||
        l.item.layer < 0 || l.item.layer >= NL_ || l.item.id < 0 || l.item.id >= E_) return false;
    const size_t i = idx(l.item.layer, l.item.id);
    if (gen_[i] != l.gen || st_[i] != mem::State::Ready || slot_of_[i] < 0 ||
        l.slot != static_cast<uint64_t>(slot_of_[i]) || want[i] >= leases_[i]) return false;
    ++want[i];  // duplicate owned retains count individually
  }
  auto remaining = want;
  auto& v = epoch_leases_[epoch % 64];
  for (const auto& r : v) {
    const size_t i = static_cast<size_t>(r.item);
    if (r.epoch == epoch && r.kind == mem::ItemKind::Expert && r.gen == gen_[i] && remaining[i]) --remaining[i];
  }
  for (uint32_t n : remaining) if (n) return false;  // stale/missing receipts: no partial release
  size_t out = 0;
  for (const auto& r : v) {
    const size_t i = static_cast<size_t>(r.item);
    if (r.epoch == epoch && r.kind == mem::ItemKind::Expert && r.gen == gen_[i] && want[i]) {
      --want[i]; --leases_[i];
    } else {
      v[out++] = r;  // preserve every unrelated retain and its order, including epoch+64
    }
  }
  v.resize(out);
  return true;
}

void MovingMarket::release_epoch(uint32_t epoch) {
  auto& v = epoch_leases_[epoch % 64];
  size_t out = 0;
  for (const auto& r : v) {
    if (r.epoch != epoch) { v[out++] = r; continue; }
    const size_t i = static_cast<size_t>(r.item);
    if (gen_[i] == r.gen && leases_[i] > 0) --leases_[i];
  }
  v.resize(out);
}

void MovingMarket::moving(const mem::Item& it) {
  if (it.kind != mem::ItemKind::Expert || it.layer < 0 || it.layer >= NL_ || it.id < 0 || it.id >= E_) return;
  const size_t i = idx(it.layer, it.id);
  if (st_[i] == State::Reserved) st_[i] = State::Moving;
}

void MovingMarket::ready(const mem::Item& it, bool ok) {
  if (it.kind != mem::ItemKind::Expert || it.layer < 0 || it.layer >= NL_ || it.id < 0 || it.id >= E_) return;
  const size_t i = idx(it.layer, it.id);
  if (st_[i] != State::Moving && st_[i] != State::Reserved) return;
  if (slot_of_[i] < 0) return;
  const int cls = cls_of_layer_[static_cast<size_t>(it.layer)];
  if (slots_[static_cast<size_t>(cls)][static_cast<size_t>(slot_of_[i])].refill) return;  // needs its exact event ticket
  if (ok) {
    st_[i] = State::Ready;
    pending_.push_back({static_cast<uint32_t>(i), 0, ptr(it.layer, it.id)});
    return;
  }
  // the move failed: the source copy stays authoritative, the slot is free again
  const int c = cls_of_layer_[static_cast<size_t>(it.layer)];
  slots_[static_cast<size_t>(c)][static_cast<size_t>(slot_of_[i])].owner = -1;
  used_ -= blob_[static_cast<size_t>(it.layer)];
  slot_of_[i] = -1;
  st_[i] = State::Absent;
}

// Contract: evict() is called only outside an active window after the GPU stream has completed last_epoch_.
bool MovingMarket::evict(const mem::Item& it, mem::Tier to) {
  if (window_open_ || it.kind != mem::ItemKind::Expert || it.layer < 0 || it.layer >= NL_ || it.id < 0 || it.id >= E_) return false;
  const size_t i = idx(it.layer, it.id);
  if (pin_[i] || leases_[i] || st_[i] != State::Ready || slot_of_[i] < 0) return false;
  const int c = cls_of_layer_[static_cast<size_t>(it.layer)];
  SlotRec& r = slots_[static_cast<size_t>(c)][static_cast<size_t>(slot_of_[i])];
  if (r.victim || r.refill) return false;
  r.owner = -1;
  r.free_after = last_epoch_;
  used_ -= blob_[static_cast<size_t>(it.layer)];
  slot_of_[i] = -1;
  st_[i] = State::Absent;
  pending_.push_back({static_cast<uint32_t>(i), 0, 0});
  if (evict_fn_) evict_fn_(it, to);
  return true;
}

std::vector<Victim> MovingMarket::begin_window(uint32_t epoch, uint32_t completed_epoch, const std::vector<int>& want,
                                               std::vector<TablePatch>* patches, const std::vector<uint8_t>* eligible) {
  last_epoch_ = epoch;
  window_open_ = true;
  cur_victims_.clear();
  for (size_t c = 0; c < cls_.size(); ++c) {
    const int n = c < want.size() ? want[c] : 0;
    if (n <= 0) continue;
    struct Cand {
      double pb;
      int slot;
    };
    auto& sl = slots_[c];
    const size_t cap_k = static_cast<size_t>(n);
    std::vector<Cand> cand;
    cand.reserve(cap_k);
    const double inv_b = 1.0 / static_cast<double>(cls_[c].bytes);
    auto less_cand = [](const Cand& a, const Cand& b) { return a.pb != b.pb ? a.pb < b.pb : a.slot < b.slot; };
    for (size_t s = sl.size(); s-- > 0;) {
      const SlotRec& r = sl[s];
      if (r.victim || r.pf || closed(c, s) || !exec::vx_reached(completed_epoch, r.free_after)) continue;
      double pb = -1.0;
      if (r.owner >= 0) {
        const size_t o = static_cast<size_t>(r.owner);
        if (pin_[o] || leases_[o] || st_[o] != State::Ready) continue;
        if (eligible && !(*eligible)[o]) continue;
        const double pb_eff = effective_evict_pb(o, inv_b, epoch);
        pb = std::isfinite(pb_eff) ? pb_eff : 0.0;
        if (cand.size() == cap_k && pb > cand.front().pb) continue;
      }
      const Cand item{pb, static_cast<int>(s)};
      if (cand.size() < cap_k) {
        cand.push_back(item);
        if (cand.size() == cap_k) std::make_heap(cand.begin(), cand.end(), less_cand);
      } else if (less_cand(item, cand.front())) {
        std::pop_heap(cand.begin(), cand.end(), less_cand);
        cand.back() = item;
        std::push_heap(cand.begin(), cand.end(), less_cand);
      }
    }
    if (cand.empty()) continue;
    // the GPU pops from the end: the cheapest last
    std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) { return a.pb != b.pb ? a.pb > b.pb : a.slot > b.slot; });
    for (const Cand& v : cand) {
      SlotRec& r = sl[static_cast<size_t>(v.slot)];
      r.victim = true;
      if (r.owner >= 0) {
        st_[static_cast<size_t>(r.owner)] = State::Evicting;
        pending_.push_back({static_cast<uint32_t>(r.owner), 0, 0});
      }
      cur_victims_.push_back({static_cast<int>(c), v.slot, slot_addr(c, static_cast<size_t>(v.slot))});
    }
  }
  if (patches) {
    patches->insert(patches->end(), pending_.begin(), pending_.end());
    pending_.clear();
  }
  return cur_victims_;
}

void MovingMarket::end_window(uint32_t epoch, const std::vector<Landing>& landed, const std::vector<int>& popped_per_class,
                              std::vector<RefillTicket>* refills) {
  for (const Landing& d : landed)
    if (d.ok && d.deferred && !refills) fail("s3: deferred g2 landing requires completion tickets");
  // victims of each class in pop order: the GPU popped the last popped[c] entries of that class's list
  std::vector<std::vector<int>> vic(cls_.size());
  for (const Victim& v : cur_victims_) vic[static_cast<size_t>(v.cls)].push_back(v.slot);
  std::vector<std::vector<uint8_t>> overwritten(cls_.size());
  for (size_t c = 0; c < cls_.size(); ++c) {
    overwritten[c].assign(vic[c].size(), 0);
    const int p = c < popped_per_class.size() ? std::min<int>(popped_per_class[c], static_cast<int>(vic[c].size())) : 0;
    for (int i = 0; i < p; ++i) overwritten[c][vic[c].size() - 1 - static_cast<size_t>(i)] = 1;
  }
  for (const Landing& d : landed)  // popped but never written: still the old expert
    if (d.untouched && d.cls >= 0 && static_cast<size_t>(d.cls) < cls_.size())
      for (size_t i = 0; i < vic[static_cast<size_t>(d.cls)].size(); ++i)
        if (vic[static_cast<size_t>(d.cls)][i] == d.slot) overwritten[static_cast<size_t>(d.cls)][i] = 0;
  // old owners of popped victims leave VRAM (their RAM copy stays the authoritative one)
  for (size_t c = 0; c < cls_.size(); ++c)
    for (size_t i = 0; i < vic[c].size(); ++i) {
      SlotRec& r = slots_[c][static_cast<size_t>(vic[c][i])];
      r.victim = false;
      if (r.owner < 0) {
        if (overwritten[c][i]) ++st_count_.victims_used;
        continue;
      }
      const size_t o = static_cast<size_t>(r.owner);
      if (overwritten[c][i]) {
        slot_of_[o] = -1;
        st_[o] = State::Absent;
        used_ -= blob_[o / static_cast<size_t>(E_)];
        r.owner = -1;
        r.free_after = epoch;  // readers of the old entry ended with the windows before this one (removed at its start)
        // S3-FIFO: Small-queue victims record Ghost tag (3) so rapid re-references promote directly to Main
        s3_tag_[o] = (s3_tag_[o] == 1) ? 3u : 0u;
        s3_freq_[o] = 0;
        ++st_count_.victims_used;
        if (evict_fn_) evict_fn_({mem::ItemKind::Expert, static_cast<int32_t>(o / static_cast<size_t>(E_)), static_cast<int32_t>(o % static_cast<size_t>(E_))}, mem::Tier::Ram);
      } else {
        st_[o] = State::Ready;  // not used this window: back in the table
        pending_.push_back({static_cast<uint32_t>(o), 0, ptr(static_cast<int>(o / static_cast<size_t>(E_)), static_cast<int>(o % static_cast<size_t>(E_)))});
        ++st_count_.victims_returned;
      }
    }
  for (const Landing& d : landed) {
    ++st_count_.landings;
    if (!d.ok || d.cls < 0) continue;
    SlotRec& r = slots_[static_cast<size_t>(d.cls)][static_cast<size_t>(d.slot)];
    const size_t it = idx(d.layer, d.expert);
    if (r.owner >= 0 || slot_of_[it] >= 0) continue;  // a duplicate landing: keep the first placement, the slot stays free
    r.owner = static_cast<int>(it);
    r.gen++;
    slot_of_[it] = d.slot;
    gen_[it] = r.gen;
    st_[it] = d.deferred ? State::Moving : State::Ready;
    pin_[it] = 0;
    // S3-FIFO admission: Ghost hits bypass Small probation directly into Main; cold misses enter Small (probation).
    if (s3_tag_[it] == 3u) {
      s3_tag_[it] = 2u;
      s3_freq_[it] = 1u;
      ++st_count_.s3_ghost_hits;
    } else {
      s3_tag_[it] = 1u;
      s3_freq_[it] = 0u;
    }
    used_ += blob_[static_cast<size_t>(d.layer)];
    if (d.deferred) {
      r.refill = true;
      r.refill_epoch = epoch;
      refills->push_back({this, d.layer, d.expert, d.cls, d.slot, r.gen, epoch});
    } else {
      pending_.push_back({static_cast<uint32_t>(it), 0, ptr(d.layer, d.expert)});
      ++st_count_.promotions;
    }
  }
  cur_victims_.clear();
  window_open_ = false;
}

void MovingMarket::abort_window(bool victims_untouched) {
  if (!window_open_) return;
  if (victims_untouched) {
    const std::vector<int> zero_popped(cls_.size(), 0);
    end_window(last_epoch_, {}, zero_popped, nullptr);
    return;
  }
  std::vector<int> all_popped(cls_.size(), 0);
  for (const Victim& v : cur_victims_) {
    if (v.cls < 0 || static_cast<size_t>(v.cls) >= cls_.size()) continue;
    ++all_popped[static_cast<size_t>(v.cls)];
  }
  end_window(last_epoch_, {}, all_popped, nullptr);
}

bool MovingMarket::finish_refill(const RefillTicket& t, bool ok, bool count_promotion) {
  if (t.owner != this || window_open_ || t.layer < 0 || t.layer >= NL_ || t.expert < 0 || t.expert >= E_ ||
      t.cls < 0 || static_cast<size_t>(t.cls) >= slots_.size() || t.cls != cls_of_layer_[static_cast<size_t>(t.layer)] ||
      t.slot < 0 || static_cast<size_t>(t.slot) >= slots_[static_cast<size_t>(t.cls)].size()) return false;
  const size_t i = idx(t.layer, t.expert);
  SlotRec& r = slots_[static_cast<size_t>(t.cls)][static_cast<size_t>(t.slot)];
  if (!r.refill || r.victim || r.owner != static_cast<int>(i) || r.gen != t.generation || r.refill_epoch != t.epoch ||
      slot_of_[i] != t.slot || gen_[i] != t.generation || st_[i] != State::Moving || leases_[i]) return false;
  r.refill = false;
  ready({mem::ItemKind::Expert, t.layer, t.expert}, ok);
  if (ok && count_promotion) ++st_count_.promotions;
  return true;
}

std::vector<TablePatch> MovingMarket::take_pending_patches() {
  std::vector<TablePatch> p;
  p.swap(pending_);
  return p;
}

std::vector<TablePatch> MovingMarket::full_table() const {
  std::vector<TablePatch> t;
  for (int l = 0; l < NL_; ++l)
    for (int e = 0; e < E_; ++e) {
      const size_t i = idx(l, e);
      if (slot_of_[i] >= 0 && st_[i] == State::Ready) t.push_back({static_cast<uint32_t>(i), 0, ptr(l, e)});
    }
  return t;
}

std::string MovingMarket::describe() const {
  size_t placed = 0, pinned = 0;
  for (size_t i = 0; i < slot_of_.size(); ++i)
    if (slot_of_[i] >= 0) {
      ++placed;
      if (pin_[i]) ++pinned;
    }
  std::string s = std::format("{}: {} classes, {:.2f} GB, {} placed ({} static / {} dynamic)", name_, cls_.size(), cap_ / 1e9, placed, pinned,
                              placed - pinned);
  for (const auto& c : cls_) s += std::format(" [{:.3f} MB x {}]", c.bytes / 1e6, c.n_slots);
  if (lent_slots()) s += std::format("; lent (s3:ws_lend) {} slots {:.2f} GB, {}", lent_slots(), lent_bytes() / 1e9, lent_open_ ? "open" : "closed");
  return s;
}

void MovingMarket::add_lent(int c, std::vector<uint64_t> addrs) {
  if (window_open_ || lent_open_ || c < 0 || static_cast<size_t>(c) >= cls_.size() || !cls_[static_cast<size_t>(c)].lent.empty())
    fail("s3: lent slots of class {} added twice, inside a window or while open", c);
  for (uint64_t a : addrs)
    if (!a) fail("s3: a lent slot of class {} without a device address", c);
  SlotClass& k = cls_[static_cast<size_t>(c)];
  const size_t base_sz = static_cast<size_t>(k.n_slots);
  k.lent = std::move(addrs);
  slots_[static_cast<size_t>(c)].resize(base_sz + k.lent.size());
  for (size_t s = base_sz; s < slots_[static_cast<size_t>(c)].size(); ++s)
    slots_[static_cast<size_t>(c)][s].gen = std::max(slots_[static_cast<size_t>(c)][s].gen, lent_gen_floor_);
}

void MovingMarket::clear_lent() {
  if (window_open_ || lent_open_) fail("s3: lent slots cleared inside a window or while open");
  for (size_t c = 0; c < cls_.size(); ++c) {
    const size_t base_sz = static_cast<size_t>(cls_[c].n_slots);
    for (size_t s = base_sz; s < slots_[c].size(); ++s) {
      const SlotRec& r = slots_[c][s];
      if (r.owner >= 0 || r.victim || r.refill) fail("s3: closed lent slot {}/{} not empty on clear", c, s);
      lent_gen_floor_ = std::max(lent_gen_floor_, r.gen);
    }
    cls_[c].lent.clear();
    slots_[c].resize(base_sz);
  }
}

uint64_t MovingMarket::lent_bytes() const {
  uint64_t b = 0;
  for (const auto& k : cls_) b += k.bytes * static_cast<uint64_t>(k.lent.size());
  return b;
}

int MovingMarket::lent_slots() const {
  size_t n = 0;
  for (const auto& k : cls_) n += k.lent.size();
  return static_cast<int>(n);
}

void MovingMarket::open_lent() {
  if (lent_open_) return;
  if (window_open_) fail("s3: lent slots opened inside a window");
  for (size_t c = 0; c < slots_.size(); ++c)
    for (size_t s = static_cast<size_t>(cls_[c].n_slots); s < slots_[c].size(); ++s) {
      SlotRec& r = slots_[c][s];
      if (r.owner >= 0 || r.victim || r.refill) fail("s3: closed lent slot {}/{} not empty", c, s);
      r.free_after = 0;  // nothing read it since it closed (gen stays: an old ticket cannot match)
    }
  cap_ += lent_bytes();
  lent_open_ = true;
}

bool MovingMarket::close_lent(std::vector<int>* dropped) {
  if (!lent_open_) return true;
  if (window_open_) return false;
  for (size_t c = 0; c < slots_.size(); ++c)  // every check before any change
    for (size_t s = static_cast<size_t>(cls_[c].n_slots); s < slots_[c].size(); ++s) {
      const SlotRec& r = slots_[c][s];
      if (r.victim || r.refill || r.pf) return false;
      if (r.owner < 0) continue;
      const size_t o = static_cast<size_t>(r.owner);
      if (leases_[o] || pin_[o] || st_[o] != State::Ready) return false;
    }
  for (size_t c = 0; c < slots_.size(); ++c)
    for (size_t s = static_cast<size_t>(cls_[c].n_slots); s < slots_[c].size(); ++s) {
      SlotRec& r = slots_[c][s];
      if (r.owner < 0) continue;
      const size_t o = static_cast<size_t>(r.owner);
      slot_of_[o] = -1;
      st_[o] = State::Absent;
      used_ -= blob_[o / static_cast<size_t>(E_)];
      pending_.push_back({static_cast<uint32_t>(o), 0, 0});
      if (evict_fn_) evict_fn_({mem::ItemKind::Expert, static_cast<int32_t>(o / static_cast<size_t>(E_)), static_cast<int32_t>(o % static_cast<size_t>(E_))}, mem::Tier::Ram);
      if (dropped) dropped->push_back(static_cast<int>(o));
      r.owner = -1;
    }
  cap_ -= lent_bytes();
  lent_open_ = false;
  st_count_.rent_per_byte = rent();
  return true;
}

std::vector<Landing> MovingMarket::place_lent(const std::vector<std::pair<int, int>>& items, uint64_t max_bytes) {
  std::vector<Landing> out;
  if (!lent_open_ || window_open_) return out;
  std::vector<size_t> next(cls_.size());
  uint64_t min_lent_blob = UINT64_MAX;
  for (size_t c = 0; c < cls_.size(); ++c) {
    next[c] = static_cast<size_t>(cls_[c].n_slots);
    if (slots_[c].size() > next[c] && cls_[c].bytes < min_lent_blob) min_lent_blob = cls_[c].bytes;
  }
  uint64_t bytes = 0;
  for (const auto& [l, e] : items) {
    if (max_bytes - bytes < min_lent_blob) break;
    if (l < 0 || l >= NL_ || e < 0 || e >= E_) continue;
    const size_t it = idx(l, e);
    if (slot_of_[it] >= 0 || pin_[it]) continue;
    const size_t c = static_cast<size_t>(cls_of_layer_[static_cast<size_t>(l)]);
    auto& sl = slots_[c];
    while (next[c] < sl.size()) {
      const SlotRec& cand = sl[next[c]];
      if (cand.owner < 0 && !cand.victim && !cand.refill && !cand.pf) break;
      ++next[c];
    }
    if (next[c] >= sl.size()) continue;  // this class's lent slots are full; others may still take theirs
    const uint64_t b = blob_[static_cast<size_t>(l)];
    if (b > max_bytes - bytes) continue;  // keep scanning so smaller mixed-quant classes still pack
    const size_t s = next[c]++;
    SlotRec& r = sl[s];
    r.owner = static_cast<int>(it);
    r.gen++;
    slot_of_[it] = static_cast<int>(s);
    st_[it] = State::Ready;
    gen_[it] = r.gen;
    pin_[it] = 0;
    used_ += b;
    bytes += b;
    pending_.push_back({static_cast<uint32_t>(it), 0, slot_addr(c, s)});
    out.push_back({l, e, static_cast<int>(c), static_cast<int>(s), true});
  }
  st_count_.rent_per_byte = rent();
  return out;
}

std::vector<RefillTicket> MovingMarket::place_lent_async(const std::vector<std::pair<int, int>>& items,
                                                         uint64_t max_bytes, uint32_t completed_epoch,
                                                         size_t* cursor, uint32_t epoch) {
  std::vector<RefillTicket> out;
  if (!lent_open_ || window_open_ || !max_bytes) return out;
  std::vector<size_t> next(cls_.size());
  for (size_t c = 0; c < cls_.size(); ++c) next[c] = static_cast<size_t>(cls_[c].n_slots);
  uint64_t bytes = 0;
  const size_t start = cursor ? std::min(*cursor, items.size()) : 0;
  size_t first_deferred = items.size();
  for (size_t k = start; k < items.size(); ++k) {
    const auto [l, e] = items[k];
    if (l < 0 || l >= NL_ || e < 0 || e >= E_) continue;
    const size_t it = idx(l, e);
    if (slot_of_[it] >= 0 || pin_[it]) continue;
    const size_t c = static_cast<size_t>(cls_of_layer_[static_cast<size_t>(l)]);
    auto& sl = slots_[c];
    bool pending_free_after = false;
    while (next[c] < sl.size()) {
      const SlotRec& cand = sl[next[c]];
      if (cand.owner < 0 && !cand.victim && !cand.refill && !cand.pf) {
        if (exec::vx_reached(completed_epoch, cand.free_after)) break;
        pending_free_after = true;
      }
      ++next[c];
    }
    if (next[c] >= sl.size()) {
      if (pending_free_after && first_deferred == items.size()) first_deferred = k;
      continue;
    }
    const uint64_t b = blob_[static_cast<size_t>(l)];
    if (bytes + b > max_bytes) {
      if (first_deferred == items.size()) first_deferred = k;
      continue;  // keep scanning so smaller mixed-quant classes still pack into this wave
    }
    const size_t s = next[c]++;
    SlotRec& r = sl[s];
    r.owner = static_cast<int>(it);
    r.gen++;
    r.refill = true;
    r.refill_epoch = epoch;
    slot_of_[it] = static_cast<int>(s);
    st_[it] = State::Moving;
    gen_[it] = r.gen;
    pin_[it] = 0;
    used_ += b;
    bytes += b;
    out.push_back({this, l, e, static_cast<int>(c), static_cast<int>(s), r.gen, epoch});
  }
  if (cursor) *cursor = first_deferred;
  st_count_.rent_per_byte = rent();
  return out;
}

}  // namespace vx::offload
