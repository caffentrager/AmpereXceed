// Host/SSD memory tier engine track. Included once by
// src/gpu/tracks.cuh, inside the engine's translation unit. The expert tier itself runs under the offload stage
// (tier/s3_bridge.cuh); this track handles non-expert tier duties:
//  - end_window: the PLE rows of every request's next token, read ahead as soon as the token is known (the root
//    row after head + accept). When the engine's PLE reader is PleTier (tier/ple_tier.h), read-ahead is queued;
//    with the default in-memory PleReader the track does nothing.
//  - request state objects between VRAM, RAM and SSD (tier/state_api.h): state_out / state_in.
// Options: --track-opt s5:ple_ahead=0 (no read-ahead: the A/B of the read-ahead itself).
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "tier/pinned.h"
#include "tier/ple_tier.h"
#include "tier/state_api.h"

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace vx::tier {
namespace { struct StatePool; }
int qsa_dump_phase = 0;   // tier/state_api.h: 0 prompt, 1 generated
bool qsa_dump_on = true;
}  // namespace vx::tier

namespace vx::gpu {
namespace s5track {
using tier::qsa_dump_on;
using tier::qsa_dump_phase;

struct State {
  std::shared_ptr<tier::StatePool> pool;
  bool ple_ahead = true;
  uint64_t windows = 0, rows_ahead = 0;
  // QSA selection dump (long-context KV-tier diagnostic): the indexer block
  // scores of every QSA layer and decode row, written as VXQS v1 records (blocks = the top ix_top_blocks by score as
  // qsa_select_kernel takes them; masses are not available on this path and are written as 0)
  std::string qsa_path;
  std::ofstream qsa;
  float* qsa_host = nullptr;   // pinned [n_qsa][max_rows][max_blocks] (decode windows)
  std::vector<int> qsa_layers;
  uint64_t qsa_records = 0;
  ~State() { if (qsa_host) (void)cudaFreeHost(qsa_host); }
};
std::map<Engine::Impl*, std::unique_ptr<State>> g_states;
std::mutex g_states_mu;
// Operations on one engine are serialized by the existing engine contract.
State* state_of(Engine::Impl& e) {
  std::lock_guard<std::mutex> lock(g_states_mu);
  const auto it = g_states.find(&e);
  return it == g_states.end() ? nullptr : it->second.get();
}

template <class R>
constexpr bool kPleTier = std::is_same_v<R, std::unique_ptr<tier::PleTier>>;

void on_load(Engine::Impl& e) {
  auto owned = std::make_unique<State>();
  State& state = *owned;
  const auto it = e.cfg.track_opts.find("s5");
  const std::string opts = it != e.cfg.track_opts.end() ? it->second : std::string();
  if (opts.find("ple_ahead=0") != std::string::npos) state.ple_ahead = false;
  const size_t q = opts.find("qsa_dump=");
  if (q != std::string::npos) {
    state.qsa_path = opts.substr(q + 9, opts.find(';', q) == std::string::npos ? std::string::npos : opts.find(';', q) - q - 9);
    for (size_t l = 0; l < e.L.size(); ++l)
      if (e.L[l].kind == model::LayerKind::QSA) state.qsa_layers.push_back(static_cast<int>(l));
    const size_t n = state.qsa_layers.size() * static_cast<size_t>(e.rows_cap) * static_cast<size_t>(e.D.max_blocks);
    VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&state.qsa_host), n * sizeof(float), cudaHostAllocDefault));
    state.qsa.open(state.qsa_path, std::ios::binary);
    if (!state.qsa) fail("s5: cannot write {}", state.qsa_path);
    const int32_t hdr[4] = {1, static_cast<int32_t>(state.qsa_layers.size()), e.D.ix_ratio, e.D.ix_top_blocks};
    state.qsa.write("VXQS", 4);
    state.qsa.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
    state.qsa.write(reinterpret_cast<const char*>(state.qsa_layers.data()), static_cast<std::streamsize>(state.qsa_layers.size() * 4));
    if (!state.qsa.good()) fail("s5: write failed on QSA dump header {}", state.qsa_path);
  }
  std::lock_guard<std::mutex> lock(g_states_mu);
  if (!g_states.emplace(&e, std::move(owned)).second) fail("s5: engine already loaded");
}

// after the Qsa step of a QSA layer (stream order): its block scores to the pinned dump buffer
bool step(Step s, StepCtx& c) {
  if (s != Step::Inject || c.kind != WindowKind::Decode || c.layer < 0) return false;
  const auto& w = c.e.L[static_cast<size_t>(c.layer)];
  if (w.kind != model::LayerKind::QSA) return false;
  State* state = state_of(c.e);
  if (!state || !state->qsa_host) return false;
  if (c.R < 0 || c.R > c.e.rows_cap) fail("s5: QSA dump R={} exceeds rows_cap={}", c.R, c.e.rows_cap);
  const size_t per = static_cast<size_t>(c.e.rows_cap) * static_cast<size_t>(c.e.D.max_blocks);
  VX_CK(cudaMemcpyAsync(state->qsa_host + static_cast<size_t>(w.ql) * per, c.e.scores,
                        static_cast<size_t>(c.R) * static_cast<size_t>(c.e.D.max_blocks) * sizeof(float), cudaMemcpyDeviceToHost, c.st));
  return false;  // the engine's own Inject step still runs
}

void qsa_records(Engine::Impl& e, const WindowIn& w) {
  State& s = *state_of(e);
  if (!s.qsa_host || !qsa_dump_on) return;
  if (w.rows.size() > static_cast<size_t>(e.rows_cap))
    fail("s5: QSA dump rows={} exceeds rows_cap={}", w.rows.size(), e.rows_cap);
  const int keep = e.D.ix_top_blocks, ratio = e.D.ix_ratio;
  const size_t per = static_cast<size_t>(e.rows_cap) * static_cast<size_t>(e.D.max_blocks);
  std::vector<int32_t> idx;
  const std::vector<float> zero(static_cast<size_t>(keep), 0.f);
  for (size_t r = 0; r < w.rows.size(); ++r) {
    const int pos = w.rows[r].pos, nb = (pos + 1) / ratio;
    if (nb <= keep) continue;
    if (nb > e.D.max_blocks) fail("s5: QSA dump nb={} exceeds max_blocks={}", nb, e.D.max_blocks);
    const int32_t head[4] = {pos, w.rows[r].token, qsa_dump_phase, nb};
    s.qsa.write(reinterpret_cast<const char*>(head), sizeof head);
    for (size_t q = 0; q < s.qsa_layers.size(); ++q) {
      const float* sc = s.qsa_host + q * per + r * static_cast<size_t>(e.D.max_blocks);
      idx.resize(static_cast<size_t>(nb));
      for (int b = 0; b < nb; ++b) idx[static_cast<size_t>(b)] = b;
      // qsa_select_kernel's order: larger score first, ties to the lower block (NaN normalized to -inf)
      std::partial_sort(idx.begin(), idx.begin() + keep, idx.end(), [&](int a, int b) {
        const float sa = std::isnan(sc[a]) ? -std::numeric_limits<float>::infinity() : sc[a];
        const float sb = std::isnan(sc[b]) ? -std::numeric_limits<float>::infinity() : sc[b];
        return sa != sb ? sa > sb : a < b;
      });
      const int32_t k = keep;
      const float tail = 0.f;
      s.qsa.write(reinterpret_cast<const char*>(&k), 4);
      s.qsa.write(reinterpret_cast<const char*>(idx.data()), static_cast<std::streamsize>(keep * 4));
      s.qsa.write(reinterpret_cast<const char*>(zero.data()), static_cast<std::streamsize>(keep * 4));
      s.qsa.write(reinterpret_cast<const char*>(&tail), 4);
      s.qsa.write(reinterpret_cast<const char*>(sc), static_cast<std::streamsize>(static_cast<size_t>(nb) * 4));
    }
    ++s.qsa_records;
  }
  s.qsa.flush();
  if (!s.qsa.good()) fail("s5: write failed on QSA dump {}", s.qsa_path);
}

void end_window(Engine::Impl& e, const WindowIn& w, StepOut& out) {
  State* state = state_of(e);
  if (state && state->qsa_host && w.kind == WindowKind::Decode) qsa_records(e, w);
  if constexpr (kPleTier<decltype(e.ple_reader)>) {
    if (!state || !state->ple_ahead || !e.ple_reader || e.ple_layer < 0 || out.next.size() != w.rows.size()) return;
    // the last committed row of each request names its next token (greedy: out.next; a sampled one comes from S2's
    // verify record and is read ahead there)
    const bool accepted_path_commit = (w.kind == WindowKind::Tree && e.cfg.spec_stage != nullptr);
    const size_t max_tail = static_cast<size_t>(std::max(e.ple_ngram - 1, 0));
    std::map<int, size_t> last;
    for (size_t i = 0; i < w.rows.size(); ++i)
      if (w.rows[i].flags & exec::kRowCommit) last[w.rows[i].req] = i;
    std::vector<int64_t> ids;
    std::vector<int32_t> tail;
    for (const auto& [req, i] : last) {
      const auto& q = e.reqs[static_cast<size_t>(req)];
      if (!q.used) continue;
      int next_pos = q.pos;
      int next_last_eos = q.last_eos;
      const size_t keep = std::min(q.hist.size(), max_tail);
      tail.assign(q.hist.end() - static_cast<std::ptrdiff_t>(keep), q.hist.end());
      if (!accepted_path_commit) {
        for (const auto& r : w.rows) {
          if (r.req != req || !(r.flags & exec::kRowCommit)) continue;
          tail.push_back(r.token);
          if (r.token == e.eos) next_last_eos = next_pos;
          ++next_pos;
        }
        if (tail.size() > max_tail) {
          tail.erase(tail.begin(), tail.end() - static_cast<std::ptrdiff_t>(max_tail));
        }
      }
      if (next_pos >= e.cfg.max_context) continue;
      tail.push_back(out.next[i]);
      const size_t k0 = ids.size();
      ids.resize(k0 + static_cast<size_t>(e.ple_rows));
      e.ple_ids_for(tail, next_pos, next_last_eos, ids.data() + k0);
    }
    if (!ids.empty()) e.ple_reader->prefetch(ids.data(), static_cast<int>(ids.size()));
    ++state->windows;
    state->rows_ahead += ids.size();
  } else {
    (void)e, (void)w, (void)out;
  }
}

exec::DrainState drain(Engine::Impl& e) {
  // This track's QSA D2H uses the decode stream. Expert SSD/CPU readers belong
  // to the S3 owner and its drain; this callback does not certify those readers.
  if (!e.st) return exec::DrainState::Complete;
  const auto result = cudaStreamQuery(e.st);
  return result == cudaSuccess ? exec::DrainState::Complete :
         result == cudaErrorNotReady ? exec::DrainState::Pending : exec::DrainState::Failed;
}

void on_unload(Engine::Impl& e) {
  std::unique_ptr<State> owned;
  {
    std::lock_guard<std::mutex> lock(g_states_mu);
    const auto it = g_states.find(&e);
    if (it == g_states.end()) return;
    owned = std::move(it->second);
    g_states.erase(it);
  }
  // S1 calls this after actual stream/track drain. Live StateImage owners keep
  // their pool; otherwise the arena unregisters when this State is destroyed.
}

const Track kS5Track{
    "s5",
    nullptr,                // add_kernels
    nullptr,                // place
    &on_load,
    &step,
    nullptr,                // begin_window
    &end_window,
    nullptr,                // buckets
    nullptr,                // serves
    nullptr,                // run_window
    &on_unload,
    nullptr,                // begin_close: the engine blocks new submissions
    &drain,
    exec::kReleaseTier,     // Release S5 state/pool references after S3 stage release
};
VX_TRACK(kS5Track);

}  // namespace s5track
}  // namespace vx::gpu

// ---- request state objects (tier/state_api.h) -------------------------------------------------------------------------
namespace vx::tier {
namespace {
struct StatePool {
  PinnedArena arena;
  std::map<uint64_t, uint64_t> free;  // offset -> bytes (first fit, merged on release)
  std::mutex mu;
};
constexpr uint64_t kPoolUnit = 2ull << 20;
uint8_t* pool_take(const std::shared_ptr<StatePool>& pool, uint64_t bytes) {
  if (!pool || bytes == 0 || bytes > std::numeric_limits<uint64_t>::max() - (kPoolUnit - 1)) return nullptr;
  std::lock_guard<std::mutex> g(pool->mu);
  const uint64_t need = (bytes + kPoolUnit - 1) / kPoolUnit * kPoolUnit;
  for (auto it = pool->free.begin(); it != pool->free.end(); ++it)
    if (it->second >= need) {
      const uint64_t off = it->first, left = it->second - need;
      pool->free.erase(it);
      if (left) pool->free[off + need] = left;
      return pool->arena.base() + off;
    }
  return nullptr;
}
void pool_give(StatePool& pool, uint8_t* p, uint64_t bytes) {
  if (!p || bytes == 0 || bytes > std::numeric_limits<uint64_t>::max() - (kPoolUnit - 1)) return;
  std::lock_guard<std::mutex> g(pool.mu);
  const uint8_t* base = pool.arena.base();
  if (!base || p < base) return;
  uint64_t off = static_cast<uint64_t>(p - base);
  uint64_t len = (bytes + kPoolUnit - 1) / kPoolUnit * kPoolUnit;
  if (off > pool.arena.bytes() || len > pool.arena.bytes() - off) return;
  auto nx = pool.free.lower_bound(off);
  if (nx != pool.free.end() && nx->first == off + len) len += nx->second, pool.free.erase(nx);
  auto pv = pool.free.lower_bound(off);
  if (pv != pool.free.begin()) {
    --pv;
    if (pv->first + pv->second == off) {
      off = pv->first, len += pv->second;
      pool.free.erase(pv);
    }
  }
  pool.free[off] = len;
}
// pinned bytes for an image: the pool, else cudaHostAlloc
std::shared_ptr<uint8_t> pinned_image(gpu::Engine::Impl& e, uint64_t bytes) {
  auto* state = gpu::s5track::state_of(e);
  const auto pool = state ? state->pool : std::shared_ptr<StatePool>{};
  if (uint8_t* p = pool_take(pool, bytes))
    return std::shared_ptr<uint8_t>(p, [pool, bytes](uint8_t* q) { pool_give(*pool, q, bytes); });
  uint8_t* h = nullptr;
  VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&h), bytes, cudaHostAllocDefault));
  return std::shared_ptr<uint8_t>(h, [](uint8_t* q) { cudaFreeHost(q); });
}
struct Seg {
  uint8_t* dev;
  uint64_t bytes;
};
struct ScopedTierDev {
  int prev = -1;
  bool switched = false;
  explicit ScopedTierDev(int target) {
    if (cudaGetDevice(&prev) == cudaSuccess) {
      if (prev != target) {
        VX_CK(cudaSetDevice(target));
        switched = true;
      }
    } else {
      (void)cudaGetLastError();
      VX_CK(cudaSetDevice(target));
    }
  }
  ~ScopedTierDev() {
    if (switched && prev >= 0) (void)cudaSetDevice(prev);
  }
};
uint64_t state_bytes_for_pos(const gpu::Engine::Impl& e, int pos) {
  const auto& D = e.D;
  const auto& P = e.P;
  const uint64_t g1 = static_cast<uint64_t>(e.n_gdn) * D.v_heads * D.kd * D.vd;
  const uint64_t g2 = static_cast<uint64_t>(e.n_gdn) * 3 * D.conv_dim;
  const uint64_t ph = static_cast<uint64_t>(9) * D.HCH;
  const uint64_t rk = static_cast<uint64_t>(e.n_qsa) * 4 * D.ix_dim;
  uint64_t total = (g1 + g2 + ph + rk) * 4ull;
  const int64_t np = pos > 0 ? (static_cast<int64_t>(pos) + D.page - 1) / D.page : 0;
  if (np > 0 && e.n_qsa > 0) {
    const uint64_t per_page = static_cast<uint64_t>(D.page) * D.kv_heads * D.hd;
    const uint64_t per_pool = static_cast<uint64_t>(D.page / D.ix_ratio) * D.ix_dim;
    const uint64_t qjl_pg = P.k_qjl ? kv_qjl_span_bytes(P.kv_mode, per_page) : 0ull;
    const uint64_t qsa_page_bytes = kv_k_span_bytes(P.kv_mode, per_page) + kv_v_span_bytes(P.kv_mode, per_page) +
                                    kv_k_scale_span_bytes(P.kv_mode, per_page) + kv_v_scale_span_bytes(P.kv_mode, per_page) +
                                    qjl_pg + per_pool * 4ull;
    total += static_cast<uint64_t>(e.n_qsa) * static_cast<uint64_t>(np) * qsa_page_bytes;
  }
  return total;
}
// the request's state in slot s, positions [0, pos): the order is the image layout
std::vector<Seg> state_segs(gpu::Engine::Impl& e, int s, int pos) {
  const auto& D = e.D;
  const auto& P = e.P;
  const size_t g1 = static_cast<size_t>(e.n_gdn) * D.v_heads * D.kd * D.vd, g2 = static_cast<size_t>(e.n_gdn) * 3 * D.conv_dim;
  const size_t ph = static_cast<size_t>(9) * D.HCH, rk = static_cast<size_t>(e.n_qsa) * 4 * D.ix_dim;
  std::vector<Seg> v;
  auto add = [&](const void* p, uint64_t bytes) { v.push_back({static_cast<uint8_t*>(const_cast<void*>(p)), bytes}); };
  add(P.gdn_state + static_cast<size_t>(s) * g1, g1 * 4);
  add(P.gdn_conv + static_cast<size_t>(s) * g2, g2 * 4);
  add(P.ple_hist + static_cast<size_t>(s) * ph, ph * 4);
  add(P.raw_keys + static_cast<size_t>(s) * rk, rk * 4);
  const int64_t np = pos > 0 ? (static_cast<int64_t>(pos) + D.page - 1) / D.page : 0;
  if (np <= 0) return v;
  const int64_t per_page = static_cast<int64_t>(D.page) * D.kv_heads * D.hd, per_pool = static_cast<int64_t>(D.page / D.ix_ratio) * D.ix_dim;
  const uint64_t k_page_b = kv_k_span_bytes(P.kv_mode, static_cast<uint64_t>(per_page));
  const uint64_t v_page_b = kv_v_span_bytes(P.kv_mode, static_cast<uint64_t>(per_page));
  const uint64_t ksc_page_b = kv_k_scale_span_bytes(P.kv_mode, static_cast<uint64_t>(per_page));
  const uint64_t vsc_page_b = kv_v_scale_span_bytes(P.kv_mode, static_cast<uint64_t>(per_page));
  const uint64_t qjl_page_b = P.k_qjl ? kv_qjl_span_bytes(P.kv_mode, static_cast<uint64_t>(per_page)) : 0ull;
  if (e.kv_pool.enabled) {
    if (s < 0 || static_cast<size_t>(s) >= e.kv_pool.slot_pages.size())
      fail("tier: paged KV slot {} out of range ({})", s, e.kv_pool.slot_pages.size());
    const auto& pages = e.kv_pool.slot_pages[static_cast<size_t>(s)];
    if (static_cast<int64_t>(pages.size()) < np)
      fail("tier: paged KV slot {} has {} pages, need {} for pos={}", s, pages.size(), np, pos);
    for (int64_t p = 0; p < np; ++p) {
      const int32_t phys = pages[static_cast<size_t>(p)];
      if (phys < 0 || phys >= P.n_pages_total)
        fail("tier: paged KV slot {} logical page {} maps to invalid physical page {} (total {})", s, p, phys, P.n_pages_total);
    }
    for (int q = 0; q < e.n_qsa; ++q) {
      const int64_t qbase_pool = static_cast<int64_t>(q) * P.n_pages_total;
      const int64_t qbase_v = static_cast<int64_t>(q) * P.vram_pages_stride();
      const int64_t qbase_r = static_cast<int64_t>(q) * P.n_ram_pages;
      auto tier_pidx = [&](int32_t phys, bool& rm) -> int64_t {
        rm = P.is_ram_page(phys);
        return rm ? (qbase_r + static_cast<int64_t>(phys) - P.vram_pages_stride())
                  : (qbase_v + static_cast<int64_t>(phys));
      };
      for (int64_t p = 0; p < np; ++p) {
        bool rm = false;
        const int64_t pidx = tier_pidx(pages[static_cast<size_t>(p)], rm);
        add(P.k_tier_as<const uint8_t>(rm) + static_cast<size_t>(pidx) * k_page_b, k_page_b);
      }
      for (int64_t p = 0; p < np; ++p) {
        bool rm = false;
        const int64_t pidx = tier_pidx(pages[static_cast<size_t>(p)], rm);
        add(P.v_tier_as<const uint8_t>(rm) + static_cast<size_t>(pidx) * v_page_b, v_page_b);
      }
      if (ksc_page_b > 0) {
        for (int64_t p = 0; p < np; ++p) {
          bool rm = false;
          const int64_t pidx = tier_pidx(pages[static_cast<size_t>(p)], rm);
          add(reinterpret_cast<const uint8_t*>(P.k_scale_tier(rm)) + static_cast<size_t>(pidx) * ksc_page_b, ksc_page_b);
        }
      }
      if (vsc_page_b > 0) {
        for (int64_t p = 0; p < np; ++p) {
          bool rm = false;
          const int64_t pidx = tier_pidx(pages[static_cast<size_t>(p)], rm);
          add(reinterpret_cast<const uint8_t*>(P.v_scale_tier(rm)) + static_cast<size_t>(pidx) * vsc_page_b, vsc_page_b);
        }
      }
      if (qjl_page_b > 0) {
        for (int64_t p = 0; p < np; ++p) {
          bool rm = false;
          const int64_t pidx = tier_pidx(pages[static_cast<size_t>(p)], rm);
          add(reinterpret_cast<const uint8_t*>(P.k_qjl_tier(rm)) + static_cast<size_t>(pidx) * qjl_page_b, qjl_page_b);
        }
      }
      for (int64_t p = 0; p < np; ++p) {
        const int64_t pidx = qbase_pool + static_cast<int64_t>(pages[static_cast<size_t>(p)]);
        add(P.pooled + pidx * per_pool, static_cast<uint64_t>(per_pool) * 4);
      }
    }
    return v;
  }
  for (int q = 0; q < e.n_qsa; ++q) {
    const int64_t first = static_cast<int64_t>(q) * P.n_pages_total + static_cast<int64_t>(s) * D.max_pages;  // static block table
    add(static_cast<const uint8_t*>(P.k) + static_cast<size_t>(first) * k_page_b, static_cast<uint64_t>(np) * k_page_b);
    add(static_cast<const uint8_t*>(P.v) + static_cast<size_t>(first) * v_page_b, static_cast<uint64_t>(np) * v_page_b);
    if (ksc_page_b > 0) {
      add(reinterpret_cast<const uint8_t*>(P.k_scale) + static_cast<size_t>(first) * ksc_page_b, static_cast<uint64_t>(np) * ksc_page_b);
    }
    if (vsc_page_b > 0) {
      add(reinterpret_cast<const uint8_t*>(P.v_scale) + static_cast<size_t>(first) * vsc_page_b, static_cast<uint64_t>(np) * vsc_page_b);
    }
    if (qjl_page_b > 0) {
      add(reinterpret_cast<const uint8_t*>(P.k_qjl) + static_cast<size_t>(first) * qjl_page_b, static_cast<uint64_t>(np) * qjl_page_b);
    }
    add(P.pooled + first * per_pool, static_cast<uint64_t>(np * per_pool) * 4);
  }
  return v;
}
double now_s() { return static_cast<double>(platform::now_ns()) * 1e-9; }
}  // namespace

bool state_pool_reserve(gpu::Engine& eng, uint64_t bytes) {
  auto* state = gpu::s5track::state_of(eng.impl());
  if (!state) return false;  // no S5 owner: state_out retains its unpooled fallback
  if (state->pool) return true;
  ScopedTierDev dev_guard(eng.impl().cfg.device);
  auto p = std::make_shared<StatePool>();
  p->arena = PinnedArena(bytes, {}, 8);
  RegisterOps ops;
  ops.reg = [](void* q, uint64_t n) -> uint64_t {
    if (cudaHostRegister(q, n, cudaHostRegisterPortable) != cudaSuccess) {
      (void)cudaGetLastError();
      return 0;
    }
    return reinterpret_cast<uint64_t>(q);
  };
  ops.unreg = [](void* q) { cudaHostUnregister(q); };
  if (!p->arena.register_with(ops)) {
    return false;
  }
  p->free[0] = p->arena.bytes();
  state->pool = std::move(p);
  return true;
}

uint64_t state_pool_free_bytes(gpu::Engine& eng) {
  auto* state = gpu::s5track::state_of(eng.impl());
  if (!state || !state->pool) return 0;
  const auto pool = state->pool;
  std::lock_guard<std::mutex> g(pool->mu);
  uint64_t n = 0;
  for (const auto& [o, b] : pool->free) n += b;
  return n;
}

uint64_t state_bytes(gpu::Engine& eng, int pos) {
  return state_bytes_for_pos(eng.impl(), pos);
}

StateImage state_image_allocate(gpu::Engine& eng, uint64_t bytes) {
  ScopedTierDev dev_guard(eng.impl().cfg.device);
  StateImage image;
  const uint64_t padded = state_image_storage_bytes(bytes);
  image.ram = pinned_image(eng.impl(), padded);
  image.bytes = bytes;
  return image;
}

StateImage state_out(gpu::Engine& eng, int req, bool to_ssd, const std::filesystem::path& file) {
  gpu::Engine::Impl& e = eng.impl();
  ScopedTierDev dev_guard(e.cfg.device);
  if (req < 0 || req >= static_cast<int>(e.reqs.size()) || !e.reqs[static_cast<size_t>(req)].used) fail("tier: state_out of a closed request {}", req);
  VX_CK(cudaStreamSynchronize(e.st));  // the request's last window has drained
  const auto& q = e.reqs[static_cast<size_t>(req)];
  StateImage img;
  img.pos = q.pos, img.last_eos = q.last_eos, img.hist = q.hist;
  const auto segs = state_segs(e, req, q.pos);
  for (const Seg& s : segs) img.bytes += s.bytes;
  const uint64_t padded = align_up(img.bytes);
  img.ram = pinned_image(e, padded);
  uint8_t* h = img.ram.get();
  const double t0 = now_s();
  struct StreamSyncGuard {
    cudaStream_t st;
    bool armed = false;
    ~StreamSyncGuard() {
      if (armed) (void)cudaStreamSynchronize(st);
    }
  } sync_guard{e.st};
  uint64_t at = 0;
  for (const Seg& s : segs) {
    VX_CK(cudaMemcpyAsync(h + at, s.dev, s.bytes, cudaMemcpyDefault, e.st));
    sync_guard.armed = true;
    at += s.bytes;
  }
  sync_guard.armed = false;
  VX_CK(cudaStreamSynchronize(e.st));
  if (padded > img.bytes) std::memset(h + img.bytes, 0, static_cast<size_t>(padded - img.bytes));
  img.d2h_s = now_s() - t0;
  if (to_ssd) state_image_spill(img, file);
  eng.close_request(req);
  return img;
}

int state_in(gpu::Engine& eng, const StateImage& img, double* in_s) {
  gpu::Engine::Impl& e = eng.impl();
  ScopedTierDev dev_guard(e.cfg.device);
  if (img.pos < 0 || img.pos > e.cfg.max_context)
    fail("tier: state_in pos={} outside [0, {}]", img.pos, e.cfg.max_context);
  if (img.last_eos < -1 || (img.pos == 0 ? img.last_eos != -1 : img.last_eos >= img.pos))
    fail("tier: state_in last_eos={} invalid for pos={}", img.last_eos, img.pos);
  {
    const uint64_t expect_bytes = state_bytes_for_pos(e, img.pos);
    if (expect_bytes != img.bytes)
      fail("tier: state_in image bytes {} != expected {} for pos={}", img.bytes, expect_bytes, img.pos);
  }
  const double t0 = now_s();
  std::shared_ptr<uint8_t> buf = img.ram;
  if (!buf) {  // read the SSD copy into a pinned buffer (O_DIRECT)
    const uint64_t padded = state_image_storage_bytes(img.bytes);
    buf = pinned_image(e, padded);
    state_image_read(img, buf.get(), padded);
  }
  const int s = eng.open_request();  // clears the slot on the engine stream; the copies below are ordered after it
  if (s < 0) return -1;
  struct SlotGuard {
    gpu::Engine& eng;
    int slot;
    bool commit = false;
    ~SlotGuard() {
      if (!commit && slot >= 0) {
        try { eng.close_request(slot); } catch (...) {}
      }
    }
  } slot_guard{eng, s};
  struct StreamSyncGuard {
    cudaStream_t st;
    bool armed = false;
    ~StreamSyncGuard() {
      if (armed) (void)cudaStreamSynchronize(st);
    }
  } sync_guard{e.st};
  if (e.kv_pool.enabled && img.pos > 0) e.ensure_kv_pages(s, img.pos, 0);
  const auto segs = state_segs(e, s, img.pos);
  uint64_t at = 0;
  for (const Seg& g : segs) {
    if (g.bytes > img.bytes - at) fail("tier: state_in segment exceeds image bytes");
    VX_CK(cudaMemcpyAsync(g.dev, buf.get() + at, g.bytes, cudaMemcpyDefault, e.st));
    sync_guard.armed = true;
    at += g.bytes;
  }
  sync_guard.armed = false;
  VX_CK(cudaStreamSynchronize(e.st));
  auto& q = e.reqs[static_cast<size_t>(s)];
  q.pos = img.pos, q.last_eos = img.last_eos, q.hist = img.hist;
  slot_guard.commit = true;
  if (in_s) *in_s = now_s() - t0;
  return s;
}

}  // namespace vx::tier
