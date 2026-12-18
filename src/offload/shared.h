#pragma once
// S3 offload: pinned, device-mapped shared memory region between the GPU stage and CPU lane workers.
//
// Work flow of one MoE layer l in window epoch e (publication P = e * 64 + l + 1, offload::pub_of):
//   GPU plan kernel   : picks the CPU share of the layer's misses, writes into area a = l % kAreas: one WorkDesc per
//                       (item slot j, chunk c) (ExpertCompute, grade 0, lane CpuP, ticket = the slot's use count), the
//                       item records and their exact row lists (WorkRow), the activations x of the rows, resets the
//                       claim word, then __threadfence_system() and the global progress word = P (st.release.sys).
//   CPU workers       : claim units (j, c) of any published area by CAS on its claim word; per unit: read take
//                       (acquire); taken -> skip, else compute the chunk partial; then by_cpu of the chunk = ticket
//                       (release). The last finisher of an item (host counter, acq_rel) sums the partials in chunk order
//                       into the item's row sums if no chunk was skipped, then by_cpu of the item = ticket (release).
//   GPU join kernel   : waits (poll, ld.acquire.sys) until every item word reached its ticket or the layer deadline;
//                       decides once per item / chunk (WorkChoice, device memory): item reached -> CPU row sums; else
//                       per chunk: reached -> CPU partial, not reached -> take = ticket (cancel hint) and the GPU
//                       computes the chunk itself (fallback, zero-copy SM pull of the weights). Decisions are final.
//   GPU assemble      : expert result of every CPU cell = double sum of its chunk partials in chunk order from the chosen
//                       sources, rounded to float once (or the CPU row sum: the same sum, same order) -> dbuf, rank-order
//                       combine as for GPU cells (G15).
// Reuse (drain, rule 5): an item slot is handed out again only after its item word reached its last ticket; an area is
// republished only after every unit of its last publication was finished (computed or skipped; the fin word counts
// them after the worker is done reading the area), so a worker never reads a header that changed under it.
// Tickets count uses per (item slot, CPU lane) (G1), words start at 0 and tickets at 1.
// No atomic crosses PCIe: the GPU only stores (posted writes) and loads; the CPU's atomics stay on the host.
#include <cstddef>
#include <cstdint>

#include "exec/work.h"

namespace vx::offload {

inline constexpr int kAreas = 4;      // rotating publication areas (layer % kAreas)
inline constexpr int kMaxItems = 16;  // CPU expert items per layer
inline constexpr int kMaxChunks = 16; // chunks per expert (ff / 64 = 10 for qwen4exp)

VX_HD inline uint32_t pub_of(uint32_t epoch, int layer) { return epoch * 64u + static_cast<uint32_t>(layer) + 1u; }

// Chunk geometry (s3:nc): chunk c of an expert of layer l covers neurons [b[l][c], b[l][c + 1]), aligned to whole
// blocks of the layer's down format (32 neurons for IQ4_NL / Q8_0, 64 for Q2_0), with larger chunks placed first.
// Default (nc = 0): fixed 64-neuron chunks (ff / 64 chunks per expert). Setting nc = W schedules one wave per item across
// W workers; non-default geometries regroup fp32 intra-chunk partial sums before double cross-chunk accumulation, so
// they are validated under the standard KL/greedy reference tolerance rather than bit-equality.
struct ChunkGeom {
  uint8_t n[64];                       // chunks per expert by layer (<= kMaxChunks)
  uint16_t b[64][kMaxChunks + 1];      // neuron boundaries by layer
  int32_t max_nn;                      // the largest chunk (neurons)
};

// Global words (one cache line each).
struct alignas(64) GlobalWords {
  uint32_t prog;       // GPU -> CPU: last publication (vx_reached order)
  uint32_t pad0[15];
  uint32_t sleep;      // host -> workers: 1 = no windows coming, park (S5 sleep mode hooks here)
  // host -> workers: 1 from before_launch to after_sync of a window: workers that observe it continue spinning
  // instead of sleeping, avoiding a 50 us wake-up stall when a CPU item arrives after an intra-window gap
  uint32_t window_open;
  uint32_t pad1[14];
};

// Area header, written by the GPU before the progress word.
struct alignas(64) AreaHdr {
  uint32_t prog;       // publication P of the current contents (0 = never)
  uint32_t n_units;    // n_items * n_chunks
  uint32_t n_items;
  uint32_t n_chunks;
  int32_t layer;
  uint32_t epoch;
  uint32_t n_rows;     // window rows (x rows valid)
  uint32_t close_request;  // GPU after final choices, or host after GPU stopped: 1 = close CPU claims
  uint8_t slot[kMaxItems];  // item k of this publication -> item slot j
  uint64_t area_generation;  // monotonic per-publication generation, distinct from wrapped pub_of
  uint32_t reserved[2];
};
static_assert(sizeof(AreaHdr) == 64, "AreaHdr is one cache line");

// One CPU item (an expert for its rows), written by the GPU.
inline constexpr uint16_t kItemFlagHobbitLow4 = 1u;  // all routed cells of this item qualify for HOBBIT Q4_0 shadow

struct alignas(32) ItemRec {
  int32_t layer;
  int32_t expert;
  uint32_t ticket;     // use count of this item slot by the CPU lane
  uint16_t n_rows;     // rows (cells) of the item, <= max_rows
  uint16_t flags;      // bitmask of kItemFlag* (0 = full primary precision)
  uint32_t pub;        // publication it belongs to
  uint32_t reserved1[3];
};

// CPU-side aggregation word of an item slot: ticket (32) | finished chunks (16) | skipped chunks (16).
VX_HD inline uint64_t agg_pack(uint32_t ticket, uint32_t done, uint32_t skipped) {
  return (static_cast<uint64_t>(ticket) << 32) | (static_cast<uint64_t>(done & 0xffffu) << 16) | (skipped & 0xffffu);
}

// Rows of one CPU item at most: an expert that more rows of the window use goes to the link (its pull costs the same
// for any row count, the CPU's chunk time grows with the rows), so Tree windows (up to 40 rows) keep the item buffers.
inline constexpr int kItemRows = 8;

// Where every array of the region lives (byte offsets from the region base). H = d_model, NC = chunks per expert,
// MR = rows per window (activation rows), IR = rows per item at most (min(MR, kItemRows)).
struct Layout {
  int H = 0, NC = 0, MR = 0, IR = 0;
  size_t globals = 0, area_stride = 0, total = 0;
  // offsets inside an area
  size_t hdr = 0, claim = 0, fin = 0, items = 0, desc = 0, rows = 0, done_item = 0, done_chunk = 0, agg = 0, x = 0, partial = 0, sum = 0;

  static VX_HD size_t align(size_t v, size_t a) { return (v + a - 1) / a * a; }
  VX_HD void init(int h, int nc, int mr) {
    H = h, NC = nc, MR = mr, IR = mr < kItemRows ? mr : kItemRows;
    globals = 0;
    size_t o = 0;
    hdr = o; o = align(o + sizeof(AreaHdr), 64);
    claim = o; o = align(o + 8, 64);
    fin = o; o = align(o + 8, 64);
    items = o; o = align(o + sizeof(ItemRec) * kMaxItems, 64);
    desc = o; o = align(o + sizeof(exec::WorkDesc) * kMaxItems * kMaxChunks, 64);
    rows = o; o = align(o + sizeof(exec::WorkRow) * kMaxItems * static_cast<size_t>(IR), 64);
    done_item = o; o = align(o + sizeof(exec::WorkDone) * kMaxItems, 64);
    done_chunk = o; o = align(o + sizeof(exec::WorkDone) * kMaxItems * kMaxChunks, 64);
    agg = o; o = align(o + 8 * kMaxItems, 64);
    x = o; o = align(o + sizeof(float) * static_cast<size_t>(MR) * H, 256);
    partial = o; o = align(o + sizeof(double) * kMaxItems * static_cast<size_t>(IR) * NC * H, 256);
    sum = o; o = align(o + sizeof(float) * kMaxItems * static_cast<size_t>(IR) * H, 256);
    area_stride = align(o, 4096);
    total = align(sizeof(GlobalWords), 4096) + area_stride * kAreas;
  }
  VX_HD size_t area(int a) const { return align(sizeof(GlobalWords), 4096) + area_stride * static_cast<size_t>(a); }
};

// Typed views (host or device base pointer of the same region).
struct View {
  uint8_t* base = nullptr;
  Layout L;
  VX_HD GlobalWords* g() const { return reinterpret_cast<GlobalWords*>(base); }
  VX_HD uint8_t* A(int a) const { return base + L.area(a); }
  VX_HD AreaHdr* hdr(int a) const { return reinterpret_cast<AreaHdr*>(A(a) + L.hdr); }
  VX_HD uint64_t* claim(int a) const { return reinterpret_cast<uint64_t*>(A(a) + L.claim); }  // pub (32) | next unit (32), CPU CAS
  VX_HD uint64_t* fin(int a) const { return reinterpret_cast<uint64_t*>(A(a) + L.fin); }      // pub (32) | finished units, CPU CAS
  VX_HD ItemRec* item(int a, int j) const { return reinterpret_cast<ItemRec*>(A(a) + L.items) + j; }
  VX_HD exec::WorkDesc* desc(int a, int j, int c) const { return reinterpret_cast<exec::WorkDesc*>(A(a) + L.desc) + j * kMaxChunks + c; }
  VX_HD exec::WorkRow* rows(int a, int j) const { return reinterpret_cast<exec::WorkRow*>(A(a) + L.rows) + static_cast<size_t>(j) * L.IR; }
  VX_HD exec::WorkDone* done_item(int a, int j) const { return reinterpret_cast<exec::WorkDone*>(A(a) + L.done_item) + j; }
  VX_HD exec::WorkDone* done_chunk(int a, int j, int c) const { return reinterpret_cast<exec::WorkDone*>(A(a) + L.done_chunk) + j * kMaxChunks + c; }
  VX_HD uint64_t* agg(int a, int j) const { return reinterpret_cast<uint64_t*>(A(a) + L.agg) + j; }
  VX_HD float* x(int a, int r) const { return reinterpret_cast<float*>(A(a) + L.x) + static_cast<size_t>(r) * L.H; }
  // partial of chunk c for row k of item slot j, in double (the item result = double sum of the partials in chunk order,
  // rounded to float once, offload/cpu_kernels.h Accum::F64)
  VX_HD double* partial(int a, int j, int k, int c) const {
    return reinterpret_cast<double*>(A(a) + L.partial) + ((static_cast<size_t>(j) * L.IR + k) * L.NC + c) * L.H;
  }
  VX_HD float* sum(int a, int j, int k) const { return reinterpret_cast<float*>(A(a) + L.sum) + (static_cast<size_t>(j) * L.IR + k) * L.H; }
};

// Consumer decision per chunk / item (device memory, written by the join kernel, read by fallback and assemble).
enum class Source : uint8_t { None = 0, CpuSum = 1, CpuPartial = 2, Gpu = 3 };

}  // namespace vx::offload
