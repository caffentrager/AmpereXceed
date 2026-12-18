#pragma once
// S2 tree kernels (rows and state): the window may hold, per request, a certain chain
// (kRowCommit rows: T = 1 root, accepted prefix, prompt chunk) followed by speculative rows (a draft tree). These are
// the kernels whose rows depend on other rows of the same request - GDN conv / recurrence, QSA (KV, indexer ring and
// pooled keys), PLE history - plus the MoE plan (staging overflow, miss-aware pruning) and the commit kernels.
//   reads : committed state for positions < base (the request's committed length when the pass started) and, for
//           positions in [base, pos), the row's own ancestor chain: anc[anc_off + (t - base)] names the row of this
//           pass (>= 0) or the scratch slot of a speculative node drafted in an earlier pass (-1 - slot, MTP passes)
//   writes: certain rows write the committed state (KV pages and pooled keys in place; conv history, raw-key ring and
//           PLE ring in a separate kernel after every row has read them); speculative rows write only their scratch
//           slot - KV, raw / pooled key, PLE gvn, and per GDN layer the conv input x, k, v, a, b for the commit replay.
//   GDN   : one CTA per (head, 32 columns, request) walks the request's rows in order with the state in registers:
//           the chain continues in registers and writes the committed state once at its end; a speculative row starts
//           from its parent's state (registers when the parent was the previous row, else the frontier slot the parent
//           saved, or the committed post-chain state).
// Arithmetic is the S1 kernels' (src/kern/ops.cuh) expression for expression, so a row computes the same bits as the
// T = 1 path; the S2 state-isolation test checks it. Kernel shapes follow S1 (adapted from Strata 8183c6b6 gdn_conv_l2_multi /
// gdn_step_split / resident_plan_par, MIT (c) 2026 Niko1221 and the Strata contributors).
#include "exec/window.h"
#include "exec/work.h"
#include "kern/ops.cuh"
#include "kern/kv_q8.cuh"
#include "kern/dense_ops.cuh"
#include "kern/deq.cuh"

namespace vx::spec::dev {

using exec::RequestSlot;
using exec::Row;
using exec::WindowHeader;
using kern::Dims;
using kern::KvTypes;
using kern::Pools;

// per row of a pass (device table, 16 B)
struct TreeRow {
  int32_t base;     // first position the committed state does not hold (request's committed length at pass start)
  int32_t anc_off;  // anc[anc_off + (t - base)], t in [base, pos] (the last entry is the row itself)
  int32_t slot;     // scratch slot of this row's own writes (speculative rows); -1 for certain rows
  int32_t save;     // GDN frontier slot this row's state is saved to after its step (-1 = none)
};
// per request of a pass (device table, 16 B)
struct TreeReq {
  int32_t first, count, n_certain, req;
};
// pass header (first bytes of the spec input block)
struct TreeHdr {
  int32_t n_req;     // entries of the TreeReq table
  int32_t n_slots;   // scratch slots per layer (stride of the scratch arrays)
  int32_t prune_n;   // rows in the pruning order (0 = no miss-aware pruning)
  float prune_lambda_bytes;  // bytes one expected accepted token is worth
};

// Scratch arrays (device), [layer][slot][...] with `n_slots` slots per layer.
struct Scratch {
  // QSA (per QSA layer)
  void* k = nullptr;          // [ql][slot][kv_heads][hd]
  void* v = nullptr;
  __half* k_scale = nullptr;  // Int8/K8V4: fp16 scale/64; Q4: uint8 E4M3 scale/16
  __half* v_scale = nullptr;  // Int8/K16V8: fp16 scale/64; Q4/K8V4: uint8 E4M3 scale/16
  uint32_t* k_qjl = nullptr;  // KvMode::Q4 TurboQuant 1-bit QJL K residual sidecar (9 uint32_t/head)
  template <class T>
  __host__ __device__ __forceinline__ T* k_as() const { return static_cast<T*>(k); }
  template <class T>
  __host__ __device__ __forceinline__ T* v_as() const { return static_cast<T*>(v); }
  __host__ __device__ __forceinline__ uint8_t* k_scale_u8() const { return reinterpret_cast<uint8_t*>(k_scale); }
  __host__ __device__ __forceinline__ uint8_t* v_scale_u8() const { return reinterpret_cast<uint8_t*>(v_scale); }
  float* rk = nullptr;       // [ql][slot][ix_dim]  raw indexer key
  float* pooled = nullptr;   // [ql][slot][ix_dim]  pooled block key (when the slot's position closes a block)
  // GDN (per GDN layer)
  float* gx = nullptr;       // [gl][slot][conv_dim] conv input x
  float* gkv = nullptr;      // [gl][slot][conv_dim - k_heads * kd] conv output k and v parts (after L2)
  float* gab = nullptr;      // [gl][slot][2 * v_heads] a, b
  float* frontier = nullptr; // [save slot][v_heads][kd][vd] states saved at branch points (one layer at a time)
  // PLE
  float* gvn = nullptr;      // [slot][HCH]
  int32_t n_slots = 0;
  int32_t n_save = 0;
};

__device__ __forceinline__ bool certain(const Row& r) { return (r.flags & exec::kRowCommit) != 0u; }
__device__ __forceinline__ int32_t anc_at(const int32_t* anc, const TreeRow& tr, int t) { return anc[tr.anc_off + (t - tr.base)]; }
__device__ __forceinline__ int64_t sidx(int layer, int n_slots, int slot) { return static_cast<int64_t>(layer) * n_slots + slot; }

// ---- GDN conv ------------------------------------------------------------------------------------------------------
// ops.cuh gdn_conv_kernel with the history taken per position: t < base from the committed history (positions
// base-3 .. base-1), t >= base from the ancestor row's x in this pass. The committed history is not written here
// (tree_gdn_hist_kernel does it for the certain chain after every row has read it).
__global__ void __launch_bounds__(128) tree_gdn_conv_kernel(const WindowHeader* hdr, const Row* rows, const RequestSlot* slots,
                                                            const TreeRow* trows, const int32_t* anc, Pools p, int gl,
                                                            const float* qkv, const float* conv_w, Dims d, float* out, Scratch sc) {
  __shared__ float sh[32];
  const int r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  const int c = blockIdx.x * 128 + threadIdx.x;
  const Row row = rows[r];
  const TreeRow tr = trows[r];
  const RequestSlot rs = slots[row.req];
  const float* hist = p.gdn_conv + (static_cast<int64_t>(rs.state) * p.n_gdn + gl) * 3 * d.conv_dim;
  const float x = qkv[static_cast<int64_t>(r) * d.conv_dim + c];
  float hv[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int t = row.pos - 3 + j;
    if (t >= tr.base) hv[j] = qkv[static_cast<int64_t>(anc_at(anc, tr, t)) * d.conv_dim + c];
    else hv[j] = hist[(t - tr.base + 3) * d.conv_dim + c];
  }
  const float h0 = hv[0], h1 = hv[1], h2 = hv[2];
  float s = 0.f;
  s += conv_w[c * 4 + 0] * h0;
  s += conv_w[c * 4 + 1] * h1;
  s += conv_w[c * 4 + 2] * h2;
  s += conv_w[c * 4 + 3] * x;
  float y = kern::silu_f(s);
  const int nqk = 2 * d.k_heads;  // blocks holding q heads then k heads
  if (static_cast<int>(blockIdx.x) < nqk) {
    const float ss = kern::block_sum(y * y, sh);
    y *= 1.f / sqrtf(ss + 1e-6f);
    if (static_cast<int>(blockIdx.x) < d.k_heads) y /= sqrtf(static_cast<float>(d.kd));
  }
  out[static_cast<int64_t>(r) * d.conv_dim + c] = y;
  if (tr.slot >= 0) {  // speculative: keep what the commit replay needs
    sc.gx[sidx(gl, sc.n_slots, tr.slot) * d.conv_dim + c] = x;
    const int kv0 = d.k_heads * d.kd;
    if (c >= kv0) sc.gkv[sidx(gl, sc.n_slots, tr.slot) * (d.conv_dim - kv0) + (c - kv0)] = y;
  }
}

// The certain chain's end becomes the committed conv history: positions C-3 .. C-1, C = last certain position + 1.
__global__ void tree_gdn_hist_kernel(const TreeHdr* th, const TreeReq* treqs, const Row* rows, const RequestSlot* slots,
                                     const TreeRow* trows, const int32_t* anc, Pools p, int gl, const float* qkv, Dims d) {
  const int q = blockIdx.y;
  if (q >= th->n_req) return;
  const TreeReq tq = treqs[q];
  if (tq.n_certain <= 0) return;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= d.conv_dim) return;
  const int rl = tq.first + tq.n_certain - 1;
  const Row last = rows[rl];
  const TreeRow tr = trows[rl];
  float* hist = p.gdn_conv + (static_cast<int64_t>(slots[last.req].state) * p.n_gdn + gl) * 3 * d.conv_dim;
  const int C = last.pos + 1;
  float v[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int t = C - 3 + j;
    v[j] = t >= tr.base ? qkv[static_cast<int64_t>(anc_at(anc, tr, t)) * d.conv_dim + c] : hist[(t - tr.base + 3) * d.conv_dim + c];
  }
#pragma unroll
  for (int j = 0; j < 3; ++j) hist[j * d.conv_dim + c] = v[j];
}

// tree_gdn_conv_kernel + tree_gdn_hist_kernel in one launch (the separate hist launch cost 1.7-4.5 us per
// GDN layer on the main stream; on a side stream it shared the SMs with the step and saved ~0). Block = one 128-channel
// slice (a q, k or v head) x every row of the window: thread group g = threadIdx.x / 128 is row g and does
// tree_gdn_conv_kernel's math for that row (same expressions; the L2 norm sums in block_sum's order inside the group).
// One block barrier later every row has read the committed history of these channels, and the group holding a request's
// last certain row writes that request's new history = tree_gdn_hist_kernel's values (read before the barrier). A
// channel belongs to one block, so no other block reads or writes it: same bits as the two kernels. R = the bucket (<= 8).
template <int R>
__global__ void __launch_bounds__(128 * R) tree_gdn_conv_hist_kernel(const WindowHeader* hdr, const TreeHdr* th, const TreeReq* treqs,
                                                                     const Row* rows, const RequestSlot* slots, const TreeRow* trows,
                                                                     const int32_t* anc, Pools p, int gl, const float* qkv,
                                                                     const float* conv_w, Dims d, float* out, Scratch sc) {
  __shared__ float sh[R][4];
  const int r = threadIdx.x >> 7, lt = threadIdx.x & 127;
  const bool active = r < hdr->n_rows;
  const int c = blockIdx.x * 128 + lt;
  float x = 0.f, y = 0.f;
  float* hw = nullptr;  // this row's request history when the row is its last certain row
  float v[3] = {0.f, 0.f, 0.f};
  if (active) {
    const Row row = rows[r];
    const TreeRow tr = trows[r];
    const RequestSlot rs = slots[row.req];
    float* hist = p.gdn_conv + (static_cast<int64_t>(rs.state) * p.n_gdn + gl) * 3 * d.conv_dim;
    x = qkv[static_cast<int64_t>(r) * d.conv_dim + c];
    float hv[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int t = row.pos - 3 + j;
      if (t >= tr.base) hv[j] = qkv[static_cast<int64_t>(anc_at(anc, tr, t)) * d.conv_dim + c];
      else hv[j] = hist[(t - tr.base + 3) * d.conv_dim + c];
    }
    const float h0 = hv[0], h1 = hv[1], h2 = hv[2];
    float s = 0.f;
    s += conv_w[c * 4 + 0] * h0;
    s += conv_w[c * 4 + 1] * h1;
    s += conv_w[c * 4 + 2] * h2;
    s += conv_w[c * 4 + 3] * x;
    y = kern::silu_f(s);
    for (int q = 0; q < th->n_req; ++q) {
      const TreeReq tq = treqs[q];
      if (tq.n_certain > 0 && tq.first + tq.n_certain - 1 == r) {
        hw = hist;
        const int C = row.pos + 1;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          const int t = C - 3 + j;
          v[j] = t >= tr.base ? qkv[static_cast<int64_t>(anc_at(anc, tr, t)) * d.conv_dim + c] : hist[(t - tr.base + 3) * d.conv_dim + c];
        }
      }
    }
  }
  const int nqk = 2 * d.k_heads;  // blocks holding q heads then k heads
  if (static_cast<int>(blockIdx.x) < nqk) {  // block_sum(y * y) of the row's 128 threads, its order
    float a = kern::group_sum<32>(y * y);
    const int w = lt >> 5, l = lt & 31;
    __syncthreads();
    if (l == 0) sh[r][w] = a;
    __syncthreads();
    float t = l < 4 ? sh[r][l] : 0.f;
    t = kern::group_sum<32>(t);
    y *= 1.f / sqrtf(t + 1e-6f);
    if (static_cast<int>(blockIdx.x) < d.k_heads) y /= sqrtf(static_cast<float>(d.kd));
  }
  if (active) {
    out[static_cast<int64_t>(r) * d.conv_dim + c] = y;
    const TreeRow tr = trows[r];
    if (tr.slot >= 0) {  // speculative: keep what the commit replay needs
      sc.gx[sidx(gl, sc.n_slots, tr.slot) * d.conv_dim + c] = x;
      const int kv0 = d.k_heads * d.kd;
      if (c >= kv0) sc.gkv[sidx(gl, sc.n_slots, tr.slot) * (d.conv_dim - kv0) + (c - kv0)] = y;
    }
  }
  __syncthreads();  // every row has read the committed history of these channels
  if (hw) {
#pragma unroll
    for (int j = 0; j < 3; ++j) hw[j * d.conv_dim + c] = v[j];
  }
}

// Patch 14A: 100% bit-exact fused conv+hist for R=16 (1024 threads = 8x128, 2 rows/thread: r and r+8)
__global__ void __launch_bounds__(1024, 1) tree_gdn_conv_hist_16_kernel(
    const WindowHeader* hdr, const TreeHdr* th, const TreeReq* treqs,
    const Row* rows, const RequestSlot* slots, const TreeRow* trows,
    const int32_t* anc, Pools p, int gl, const float* qkv,
    const float* conv_w, Dims d, float* out, Scratch sc) {
  __shared__ float sh[8][4];
  const int r0 = threadIdx.x >> 7, lt = threadIdx.x & 127;
  const int c = blockIdx.x * 128 + lt;
  const int n_rows = hdr->n_rows;
  const float cw0 = conv_w[c * 4 + 0], cw1 = conv_w[c * 4 + 1], cw2 = conv_w[c * 4 + 2], cw3 = conv_w[c * 4 + 3];
  float x[2] = {0.f, 0.f}, y[2] = {0.f, 0.f};
  float* hw[2] = {nullptr, nullptr};
  float v[2][3] = {{0.f, 0.f, 0.f}, {0.f, 0.f, 0.f}};
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int r = r0 + k * 8;
    if (r < n_rows) {
      const Row row = rows[r];
      const TreeRow tr = trows[r];
      const RequestSlot rs = slots[row.req];
      float* hist = p.gdn_conv + (static_cast<int64_t>(rs.state) * p.n_gdn + gl) * 3 * d.conv_dim;
      x[k] = qkv[static_cast<int64_t>(r) * d.conv_dim + c];
      float hv[3];
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const int t = row.pos - 3 + j;
        if (t >= tr.base) hv[j] = qkv[static_cast<int64_t>(anc_at(anc, tr, t)) * d.conv_dim + c];
        else hv[j] = hist[(t - tr.base + 3) * d.conv_dim + c];
      }
      float s = 0.f;
      s += cw0 * hv[0];
      s += cw1 * hv[1];
      s += cw2 * hv[2];
      s += cw3 * x[k];
      y[k] = kern::silu_f(s);
      for (int q = 0; q < th->n_req; ++q) {
        const TreeReq tq = treqs[q];
        if (tq.n_certain > 0 && tq.first + tq.n_certain - 1 == r) {
          hw[k] = hist;
          const int C = row.pos + 1;
#pragma unroll
          for (int j = 0; j < 3; ++j) {
            const int t = C - 3 + j;
            v[k][j] = t >= tr.base ? qkv[static_cast<int64_t>(anc_at(anc, tr, t)) * d.conv_dim + c]
                                   : hist[(t - tr.base + 3) * d.conv_dim + c];
          }
        }
      }
    }
  }
  const int nqk = 2 * d.k_heads;
  if (static_cast<int>(blockIdx.x) < nqk) {
    const int w = lt >> 5, l = lt & 31;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      float a = kern::group_sum<32>(y[k] * y[k]);
      __syncthreads();
      if (l == 0) sh[r0][w] = a;
      __syncthreads();
      float t = l < 4 ? sh[r0][l] : 0.f;
      t = kern::group_sum<32>(t);
      y[k] *= 1.f / sqrtf(t + 1e-6f);
      if (static_cast<int>(blockIdx.x) < d.k_heads) y[k] /= sqrtf(static_cast<float>(d.kd));
    }
  }
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int r = r0 + k * 8;
    if (r < n_rows) {
      out[static_cast<int64_t>(r) * d.conv_dim + c] = y[k];
      const TreeRow tr = trows[r];
      if (tr.slot >= 0) {
        sc.gx[sidx(gl, sc.n_slots, tr.slot) * d.conv_dim + c] = x[k];
        const int kv0 = d.k_heads * d.kd;
        if (c >= kv0) sc.gkv[sidx(gl, sc.n_slots, tr.slot) * (d.conv_dim - kv0) + (c - kv0)] = y[k];
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    if (hw[k]) {
#pragma unroll
      for (int j = 0; j < 3; ++j) hw[k][j * d.conv_dim + c] = v[k][j];
    }
  }
}

// ---- GDN recurrence --------------------------------------------------------------------------------------------------
// ops.cuh gdn_step_kernel per row, rows of one request in order inside one CTA (state in registers between rows).
__global__ void __launch_bounds__(128, 3) tree_gdn_step_kernel(const TreeHdr* th, const TreeReq* treqs, const Row* rows,
                                                            const RequestSlot* slots, const TreeRow* trows, Pools p, int gl,
                                                            const float* conv_out, const float* a_in, const float* b_in,
                                                            const float* A, const float* dt_bias, Dims d, float* o_out, Scratch sc) {
  __shared__ float sk[128], sq[128];
  __shared__ float red[4][32];
  const int head = blockIdx.x, c0 = blockIdx.y * 32, q = blockIdx.z;
  if (q >= th->n_req) return;
  const TreeReq tq = treqs[q];
  const int lc = threadIdx.x, rg = threadIdx.y, tid = rg * 32 + lc, col = c0 + lc;
  float* S = p.gdn_state + ((static_cast<int64_t>(slots[tq.req].state) * p.n_gdn + gl) * d.v_heads + head) * d.kd * d.vd;
  const int kh = head % d.k_heads;
  float s[32];
#pragma unroll
  for (int k = 0; k < 32; ++k) s[k] = kern::sld(&S[(rg * 32 + k) * d.vd + col]);
  int cur = -1;  // whose state the registers hold: -1 = the committed state (post-chain once the chain is written)
  for (int i = 0; i < tq.count; ++i) {
    const int r = tq.first + i;
    const Row row = rows[r];
    const bool cert = certain(row);
    if (!cert && row.parent != cur) {
      const int par = row.parent;
      const bool from_committed = par < 0 || certain(rows[par]);
      const float* src = from_committed ? S : sc.frontier + (static_cast<int64_t>(trows[par].save) * d.v_heads + head) * d.kd * d.vd;
#pragma unroll
      for (int k = 0; k < 32; ++k) s[k] = src[(rg * 32 + k) * d.vd + col];
    }
    __syncthreads();
    const float* c = conv_out + static_cast<int64_t>(r) * d.conv_dim;
    sq[tid] = c[kh * d.kd + tid];
    sk[tid] = c[d.k_heads * d.kd + kh * d.kd + tid];
    __syncthreads();
    const float v = c[2 * d.k_heads * d.kd + head * d.vd + col];
    const float beta = kern::sigmoid_f(b_in[r * d.v_heads + head]);
    const float av = a_in[r * d.v_heads + head] + dt_bias[head];
    const float sp = av > 20.f ? av : log1pf(expf(av));
    const float decay = expf(A[head] * sp);
#pragma unroll
    for (int k = 0; k < 32; ++k) s[k] = s[k] * decay;
    float kv = 0.f;
#pragma unroll
    for (int k = 0; k < 32; ++k) kv = fmaf(s[k], sk[rg * 32 + k], kv);
    red[rg][lc] = kv;
    __syncthreads();
    const float kvc = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
    const float delta = (v - kvc) * beta;
    float o = 0.f;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
      s[k] = fmaf(sk[rg * 32 + k], delta, s[k]);
      o = fmaf(s[k], sq[rg * 32 + k], o);
    }
    if (cert && i == tq.n_certain - 1) {
#pragma unroll
      for (int k = 0; k < 32; ++k) kern::sst(&S[(rg * 32 + k) * d.vd + col], s[k]);
    }
    const TreeRow tr = trows[r];
    if (!cert && tr.save >= 0) {
      float* dst = sc.frontier + (static_cast<int64_t>(tr.save) * d.v_heads + head) * d.kd * d.vd;
#pragma unroll
      for (int k = 0; k < 32; ++k) dst[(rg * 32 + k) * d.vd + col] = s[k];
    }
    if (!cert && blockIdx.y == 0 && tid == 0) {
      sc.gab[sidx(gl, sc.n_slots, tr.slot) * 2 * d.v_heads + head] = a_in[r * d.v_heads + head];
      sc.gab[sidx(gl, sc.n_slots, tr.slot) * 2 * d.v_heads + d.v_heads + head] = b_in[r * d.v_heads + head];
    }
    __syncthreads();
    red[rg][lc] = o;
    __syncthreads();
    if (rg == 0) o_out[static_cast<int64_t>(r) * d.v_heads * d.vd + head * d.vd + col] = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
    cur = r;
  }
}

// Patch 9a: 1-warp COL_W=8 bitwise-identical tree_gdn_step_kernel (0 __syncthreads(), 4-lane __shfl_sync; 192 CTAs under TP-4!)
__global__ void __launch_bounds__(32, 8) tree_gdn_step_w8_kernel(
    const TreeHdr* th, const TreeReq* treqs, const Row* rows, const RequestSlot* slots, const TreeRow* trows,
    Pools p, int gl, const float* conv_out, const float* a_in, const float* b_in,
    const float* A, const float* dt_bias, Dims d, float* o_out, Scratch sc) {
  __shared__ float sk[128], sq[128];
  const int head = blockIdx.x, c0 = blockIdx.y * 8, q = blockIdx.z;
  if (q >= th->n_req) return;
  const TreeReq tq = treqs[q];
  const int lane = threadIdx.x, lc = lane & 7, rg = lane >> 3, col = c0 + lc;
  float* S = p.gdn_state + ((static_cast<int64_t>(slots[tq.req].state) * p.n_gdn + gl) * d.v_heads + head) * d.kd * d.vd;
  const int kh = head % d.k_heads;
  float s[32];
#pragma unroll
  for (int k = 0; k < 32; ++k) s[k] = kern::sld(&S[(rg * 32 + k) * d.vd + col]);
  int cur = -1;
  for (int i = 0; i < tq.count; ++i) {
    const int r = tq.first + i;
    const Row row = rows[r];
    const bool cert = certain(row);
    if (!cert && row.parent != cur) {
      const int par = row.parent;
      const bool from_committed = par < 0 || certain(rows[par]);
      const float* src = from_committed ? S : sc.frontier + (static_cast<int64_t>(trows[par].save) * d.v_heads + head) * d.kd * d.vd;
#pragma unroll
      for (int k = 0; k < 32; ++k) s[k] = src[(rg * 32 + k) * d.vd + col];
    }
    __syncwarp();
    const float* c = conv_out + static_cast<int64_t>(r) * d.conv_dim;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      sq[lane + u * 32] = c[kh * d.kd + lane + u * 32];
      sk[lane + u * 32] = c[d.k_heads * d.kd + kh * d.kd + lane + u * 32];
    }
    __syncwarp();
    const float v = c[2 * d.k_heads * d.kd + head * d.vd + col];
    const float beta = kern::sigmoid_f(b_in[r * d.v_heads + head]);
    const float av = a_in[r * d.v_heads + head] + dt_bias[head];
    const float sp = av > 20.f ? av : log1pf(expf(av));
    const float decay = expf(A[head] * sp);
#pragma unroll
    for (int k = 0; k < 32; ++k) s[k] = s[k] * decay;
    float kv = 0.f;
#pragma unroll
    for (int k = 0; k < 32; ++k) kv = fmaf(s[k], sk[rg * 32 + k], kv);
    const float kvc = __shfl_sync(0xffffffffu, kv, lc) + __shfl_sync(0xffffffffu, kv, lc + 8) +
                      __shfl_sync(0xffffffffu, kv, lc + 16) + __shfl_sync(0xffffffffu, kv, lc + 24);
    const float delta = (v - kvc) * beta;
    float o = 0.f;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
      s[k] = fmaf(sk[rg * 32 + k], delta, s[k]);
      o = fmaf(s[k], sq[rg * 32 + k], o);
    }
    if (cert && i == tq.n_certain - 1) {
#pragma unroll
      for (int k = 0; k < 32; ++k) kern::sst(&S[(rg * 32 + k) * d.vd + col], s[k]);
    }
    const TreeRow tr = trows[r];
    if (!cert && tr.save >= 0) {
      float* dst = sc.frontier + (static_cast<int64_t>(tr.save) * d.v_heads + head) * d.kd * d.vd;
#pragma unroll
      for (int k = 0; k < 32; ++k) dst[(rg * 32 + k) * d.vd + col] = s[k];
    }
    if (!cert && blockIdx.y == 0 && lane == 0) {
      sc.gab[sidx(gl, sc.n_slots, tr.slot) * 2 * d.v_heads + head] = a_in[r * d.v_heads + head];
      sc.gab[sidx(gl, sc.n_slots, tr.slot) * 2 * d.v_heads + d.v_heads + head] = b_in[r * d.v_heads + head];
    }
    const float o0 = __shfl_sync(0xffffffffu, o, lc);
    const float o1 = __shfl_sync(0xffffffffu, o, lc + 8);
    const float o2 = __shfl_sync(0xffffffffu, o, lc + 16);
    const float o3 = __shfl_sync(0xffffffffu, o, lc + 24);
    if (rg == 0) o_out[static_cast<int64_t>(r) * d.v_heads * d.vd + head * d.vd + col] = o0 + o1 + o2 + o3;
    cur = r;
  }
}

// 4-row SMEM-staged 1-warp COL_W=8 bitwise-identical tree_gdn_step kernel:
// stages up to 4 independent input rows via 16B float4 loads and parallelizes decay/beta transcendental prep
// across warp lanes while keeping the recurrence bit-for-bit identical to tree_gdn_step_w8_kernel.
__global__ void __launch_bounds__(32, 8) tree_gdn_step_stage4_kernel(
    const TreeHdr* th, const TreeReq* treqs, const Row* rows, const RequestSlot* slots, const TreeRow* trows,
    Pools p, int gl, const float* conv_out, const float* a_in, const float* b_in,
    const float* A, const float* dt_bias, Dims d, float* o_out, Scratch sc) {
  __shared__ __align__(16) float sk4[4][128], sq4[4][128];
  __shared__ float values[4][8], decays[4], betas[4], ain[4], bin[4];
  __shared__ Row meta[4];
  __shared__ TreeRow tmeta[4];
  const int head = blockIdx.x, c0 = blockIdx.y * 8, q = blockIdx.z;
  if (q >= th->n_req) return;
  const TreeReq tq = treqs[q];
  const int lane = threadIdx.x, lc = lane & 7, rg = lane >> 3, col = c0 + lc;
  float* S = p.gdn_state + ((static_cast<int64_t>(slots[tq.req].state) * p.n_gdn + gl) * d.v_heads + head) * d.kd * d.vd;
  const int kh = head % d.k_heads;
  float s[32];
#pragma unroll
  for (int k = 0; k < 32; ++k) s[k] = kern::sld(&S[(rg * 32 + k) * d.vd + col]);
  int cur = -1;
  for (int base = 0; base < tq.count; base += 4) {
    const int num = min(4, tq.count - base);
    __syncwarp();
    if (lane < num) {
      const int idx = tq.first + base + lane;
      meta[lane] = rows[idx];
      tmeta[lane] = trows[idx];
      const float av0 = a_in[idx * d.v_heads + head];
      const float bv0 = b_in[idx * d.v_heads + head];
      ain[lane] = av0;
      bin[lane] = bv0;
      const float av = av0 + dt_bias[head];
      const float sp = av > 20.f ? av : log1pf(expf(av));
      decays[lane] = expf(A[head] * sp);
      betas[lane] = kern::sigmoid_f(bv0);
    }
    if (rg < num) {
      const float* c = conv_out + static_cast<int64_t>(tq.first + base + rg) * d.conv_dim;
      values[rg][lc] = c[2 * d.k_heads * d.kd + head * d.vd + col];
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if (u < num) {
        const float* c = conv_out + static_cast<int64_t>(tq.first + base + u) * d.conv_dim;
        reinterpret_cast<float4*>(sq4[u])[lane] = reinterpret_cast<const float4*>(c + kh * 128)[lane];
        reinterpret_cast<float4*>(sk4[u])[lane] = reinterpret_cast<const float4*>(c + (kh + d.k_heads) * 128)[lane];
      }
    }
    __syncwarp();
#pragma unroll 1
    for (int j = 0; j < num; ++j) {
      const int i = base + j, r = tq.first + i;
      const Row row = meta[j];
      const float* sk = sk4[j];
      const float* sq = sq4[j];
      const float v = values[j][lc], beta = betas[j], decay = decays[j];
      const bool cert = certain(row);
      if (!cert && row.parent != cur) {
        const int par = row.parent;
        const bool from_committed = par < 0 || certain(rows[par]);
        const float* src = from_committed ? S : sc.frontier + (static_cast<int64_t>(trows[par].save) * d.v_heads + head) * d.kd * d.vd;
#pragma unroll
        for (int k = 0; k < 32; ++k) s[k] = src[(rg * 32 + k) * d.vd + col];
      }
#pragma unroll
      for (int k = 0; k < 32; ++k) s[k] = s[k] * decay;
      float kv = 0.f;
#pragma unroll
      for (int k = 0; k < 32; ++k) kv = fmaf(s[k], sk[rg * 32 + k], kv);
      const float kvc = __shfl_sync(0xffffffffu, kv, lc) + __shfl_sync(0xffffffffu, kv, lc + 8) +
                        __shfl_sync(0xffffffffu, kv, lc + 16) + __shfl_sync(0xffffffffu, kv, lc + 24);
      const float delta = (v - kvc) * beta;
      float o = 0.f;
#pragma unroll
      for (int k = 0; k < 32; ++k) {
        s[k] = fmaf(sk[rg * 32 + k], delta, s[k]);
        o = fmaf(s[k], sq[rg * 32 + k], o);
      }
      if (cert && i == tq.n_certain - 1) {
#pragma unroll
        for (int k = 0; k < 32; ++k) kern::sst(&S[(rg * 32 + k) * d.vd + col], s[k]);
      }
      const TreeRow tr = tmeta[j];
      if (!cert && tr.save >= 0) {
        float* dst = sc.frontier + (static_cast<int64_t>(tr.save) * d.v_heads + head) * d.kd * d.vd;
#pragma unroll
        for (int k = 0; k < 32; ++k) dst[(rg * 32 + k) * d.vd + col] = s[k];
      }
      if (!cert && blockIdx.y == 0 && lane == 0) {
        sc.gab[sidx(gl, sc.n_slots, tr.slot) * 2 * d.v_heads + head] = ain[j];
        sc.gab[sidx(gl, sc.n_slots, tr.slot) * 2 * d.v_heads + d.v_heads + head] = bin[j];
      }
      const float o0 = __shfl_sync(0xffffffffu, o, lc);
      const float o1 = __shfl_sync(0xffffffffu, o, lc + 8);
      const float o2 = __shfl_sync(0xffffffffu, o, lc + 16);
      const float o3 = __shfl_sync(0xffffffffu, o, lc + 24);
      if (rg == 0) o_out[static_cast<int64_t>(r) * d.v_heads * d.vd + head * d.vd + col] = o0 + o1 + o2 + o3;
      cur = r;
    }
  }
}

__global__ void __launch_bounds__(64, 6) tree_gdn_step_w16_kernel(
    const TreeHdr* th, const TreeReq* treqs, const Row* rows, const RequestSlot* slots, const TreeRow* trows,
    Pools p, int gl, const float* conv_out, const float* a_in, const float* b_in,
    const float* A, const float* dt_bias, Dims d, float* o_out, Scratch sc) {
  __shared__ float sk[128], sq[128];
  __shared__ float red[4][16];
  const int head = blockIdx.x, c0 = blockIdx.y * 16, q = blockIdx.z;
  if (q >= th->n_req) return;
  const TreeReq tq = treqs[q];
  const int lc = threadIdx.x, rg = threadIdx.y, tid = rg * 16 + lc, col = c0 + lc;
  float* S = p.gdn_state + ((static_cast<int64_t>(slots[tq.req].state) * p.n_gdn + gl) * d.v_heads + head) * d.kd * d.vd;
  const int kh = head % d.k_heads;
  float s[32];
#pragma unroll
  for (int k = 0; k < 32; ++k) s[k] = kern::sld(&S[(rg * 32 + k) * d.vd + col]);
  int cur = -1;
  for (int i = 0; i < tq.count; ++i) {
    const int r = tq.first + i;
    const Row row = rows[r];
    const bool cert = certain(row);
    if (!cert && row.parent != cur) {
      const int par = row.parent;
      const bool from_committed = par < 0 || certain(rows[par]);
      const float* src = from_committed ? S : sc.frontier + (static_cast<int64_t>(trows[par].save) * d.v_heads + head) * d.kd * d.vd;
#pragma unroll
      for (int k = 0; k < 32; ++k) s[k] = src[(rg * 32 + k) * d.vd + col];
    }
    __syncthreads();
    const float* c = conv_out + static_cast<int64_t>(r) * d.conv_dim;
    sq[tid] = c[kh * d.kd + tid];
    sq[tid + 64] = c[kh * d.kd + tid + 64];
    sk[tid] = c[d.k_heads * d.kd + kh * d.kd + tid];
    sk[tid + 64] = c[d.k_heads * d.kd + kh * d.kd + tid + 64];
    __syncthreads();
    const float v = c[2 * d.k_heads * d.kd + head * d.vd + col];
    const float beta = kern::sigmoid_f(b_in[r * d.v_heads + head]);
    const float av = a_in[r * d.v_heads + head] + dt_bias[head];
    const float sp = av > 20.f ? av : log1pf(expf(av));
    const float decay = expf(A[head] * sp);
#pragma unroll
    for (int k = 0; k < 32; ++k) s[k] = s[k] * decay;
    float kv = 0.f;
#pragma unroll
    for (int k = 0; k < 32; ++k) kv = fmaf(s[k], sk[rg * 32 + k], kv);
    red[rg][lc] = kv;
    __syncthreads();
    const float kvc = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
    const float delta = (v - kvc) * beta;
    float o = 0.f;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
      s[k] = fmaf(sk[rg * 32 + k], delta, s[k]);
      o = fmaf(s[k], sq[rg * 32 + k], o);
    }
    if (cert && i == tq.n_certain - 1) {
#pragma unroll
      for (int k = 0; k < 32; ++k) kern::sst(&S[(rg * 32 + k) * d.vd + col], s[k]);
    }
    const TreeRow tr = trows[r];
    if (!cert && tr.save >= 0) {
      float* dst = sc.frontier + (static_cast<int64_t>(tr.save) * d.v_heads + head) * d.kd * d.vd;
#pragma unroll
      for (int k = 0; k < 32; ++k) dst[(rg * 32 + k) * d.vd + col] = s[k];
    }
    if (!cert && blockIdx.y == 0 && tid == 0) {
      sc.gab[sidx(gl, sc.n_slots, tr.slot) * 2 * d.v_heads + head] = a_in[r * d.v_heads + head];
      sc.gab[sidx(gl, sc.n_slots, tr.slot) * 2 * d.v_heads + d.v_heads + head] = b_in[r * d.v_heads + head];
    }
    __syncthreads();
    red[rg][lc] = o;
    __syncthreads();
    if (rg == 0) o_out[static_cast<int64_t>(r) * d.v_heads * d.vd + head * d.vd + col] = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
    cur = r;
  }
}

inline void launch_tree_gdn_step(int nreq, const TreeHdr* th, const TreeReq* treqs, const Row* rows,
                                 const RequestSlot* slots, const TreeRow* trows, Pools p, int gl,
                                 const float* conv_out, const float* a_in, const float* b_in,
                                 const float* A, const float* dt_bias, Dims d, float* o_out, Scratch sc, cudaStream_t st) {
  const int m = (d.kd == 128 && d.vd % 16 == 0) ? kern::gdn_step_mode(d.v_heads, d.vd, nreq) : 0;
  static const bool stage4 = [] {
    if (const char* v = std::getenv("VX_GDN_STAGE4"); v && *v) return std::atoi(v) != 0;
    if (const char* v = std::getenv("VX_VTQ_GDN_STAGE4"); v && *v) return std::atoi(v) != 0;
    return true;
  }();
  if (stage4 && m == 1 && d.kd == 128 && (d.vd % 8 == 0) && (d.conv_dim % 4 == 0) &&
      (reinterpret_cast<uintptr_t>(conv_out) & 15u) == 0u) {
    tree_gdn_step_stage4_kernel<<<dim3(d.v_heads, d.vd / 8, nreq), 32, 0, st>>>(
        th, treqs, rows, slots, trows, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, sc);
  } else if (m == 1) {
    tree_gdn_step_w8_kernel<<<dim3(d.v_heads, d.vd / 8, nreq), 32, 0, st>>>(
        th, treqs, rows, slots, trows, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, sc);
  } else if (m == 2) {
    tree_gdn_step_w16_kernel<<<dim3(d.v_heads, d.vd / 16, nreq), dim3(16, 4), 0, st>>>(
        th, treqs, rows, slots, trows, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, sc);
  } else {
    tree_gdn_step_kernel<<<dim3(d.v_heads, d.vd / 32, nreq), dim3(32, 4), 0, st>>>(
        th, treqs, rows, slots, trows, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, sc);
  }
}

// ---- QSA -----------------------------------------------------------------------------------------------------------
// ops.cuh qsa_prep_kernel; K/V of speculative rows go to their scratch slot, raw keys of certain rows are written to
// the ring by tree_qsa_ring_kernel afterwards (other rows of the pass may still read the old ring here), and the pooled
// block key sums the four raw keys taken per position (ring, this pass's rows, or an earlier pass's scratch).
template <bool KV_ONLY = false, KvMode KM = kDefaultKvMode>
__global__ void __launch_bounds__(256) tree_qsa_prep_kernel(const WindowHeader* hdr, const Row* rows, const RequestSlot* slots,
                                                            const TreeRow* trows, const int32_t* anc, Pools p, int ql,
                                                            const float* qg, const float* kin, const float* vin, const float* iq_in,
                                                            const float* rk_in, const float* q_norm, const float* k_norm,
                                                            const float* iq_norm, const float* ik_norm, const float* inv_freq,
                                                            Dims d, float* q_out, float* iq_out, Scratch sc,
                                                            const TreeHdr* th = nullptr, const TreeReq* treqs = nullptr,
                                                            int fast_fp32 = -1) {
  __shared__ float x[256];
  __shared__ float sh[32];
  const int r = blockIdx.y, b = KV_ONLY ? (blockIdx.x < d.kv_heads ? d.q_heads + blockIdx.x : d.q_heads + d.kv_heads + d.ix_heads) : blockIdx.x,
            i = threadIdx.x;
  if (r >= hdr->n_rows) return;
  const Row row = rows[r];
  const TreeRow tr = trows[r];
  const RequestSlot rs = slots[row.req];
  const int pos = row.pos;
  const bool cert = certain(row);
  if (b < d.q_heads) {
    x[i] = qg[static_cast<int64_t>(r) * d.q_heads * d.hd * 2 + b * 2 * d.hd + i];
    __syncthreads();
    kern::rmsnorm_smem(x, d.hd, q_norm, d.eps, sh);
    kern::rope_smem_mrope(x, d.rot, pos, row.req, p, inv_freq, fast_fp32);
    if constexpr (KvTypes<KM>::k_is_q4) {
      kern::kvq4_hadamard256_inplace(x, i);
    }
    q_out[static_cast<int64_t>(r) * d.q_heads * d.hd + b * d.hd + i] = x[i];
  } else if (b < d.q_heads + d.kv_heads) {
    const int j = b - d.q_heads;
    x[i] = kin[static_cast<int64_t>(r) * d.kv_heads * d.hd + j * d.hd + i];
    __syncthreads();
    kern::rmsnorm_smem(x, d.hd, k_norm, d.eps, sh);
    kern::rope_smem_mrope(x, d.rot, pos, row.req, p, inv_freq, fast_fp32);
    const float vv = vin[static_cast<int64_t>(r) * d.kv_heads * d.hd + j * d.hd + i];
    if (cert) {
      const int page_id = kern::page_of(p.block_table[rs.kv_table + ql * d.max_pages + pos / d.page]);
      bool is_ram = false;
      const int64_t k = kern::kv_index_tier(d, p, ql, page_id, pos % d.page, j, is_ram);
      if constexpr (KvTypes<KM>::k_is_int8) {
        kern::kvq8_store_row(p.k_tier_as<int8_t>(is_ram), p.k_scale_tier(is_ram), k, x[i], sh);
      } else if constexpr (KvTypes<KM>::k_is_q4) {
        kern::kvq4_hadamard256_inplace(x, i);
        const float k_rot = x[i];
        const float k_hat = kern::kvq4_store_row_nohad(p.k_tier_as<uint8_t>(is_ram), p.k_scale_u8_tier(is_ram), k, k_rot);
        if (uint32_t* qjl_p = p.k_qjl_tier(is_ram)) kern::kvq4_store_qjl_256(qjl_p, k >> 8, k_rot, k_hat, x);
      } else {
        using KT = typename KvTypes<KM>::k_t;
        kern::kv_put(p.k_tier_as<KT>(is_ram)[k + i], x[i]);
      }
      if constexpr (KvTypes<KM>::v_is_int8) {
        kern::kvq8_store_row(p.v_tier_as<int8_t>(is_ram), p.v_scale_tier(is_ram), k, vv, sh);
      } else if constexpr (KvTypes<KM>::v_is_q4) {
        (void)kern::kvq4_store_row_nohad(p.v_tier_as<uint8_t>(is_ram), p.v_scale_u8_tier(is_ram), k, vv);
      } else {
        using VT = typename KvTypes<KM>::v_t;
        kern::kv_put(p.v_tier_as<VT>(is_ram)[k + i], vv);
      }
    } else {
      const int64_t k = (sidx(ql, sc.n_slots, tr.slot) * d.kv_heads + j) * d.hd;
      if constexpr (KvTypes<KM>::k_is_int8) {
        kern::kvq8_store_row(sc.k_as<int8_t>(), sc.k_scale, k, x[i], sh);
      } else if constexpr (KvTypes<KM>::k_is_q4) {
        kern::kvq4_hadamard256_inplace(x, i);
        const float k_rot = x[i];
        const float k_hat = kern::kvq4_store_row_nohad(sc.k_as<uint8_t>(), sc.k_scale_u8(), k, k_rot);
        if (sc.k_qjl) kern::kvq4_store_qjl_256(sc.k_qjl, k >> 8, k_rot, k_hat, x);
      } else {
        using KT = typename KvTypes<KM>::k_t;
        kern::kv_put(sc.k_as<KT>()[k + i], x[i]);
      }
      if constexpr (KvTypes<KM>::v_is_int8) {
        kern::kvq8_store_row(sc.v_as<int8_t>(), sc.v_scale, k, vv, sh);
      } else if constexpr (KvTypes<KM>::v_is_q4) {
        (void)kern::kvq4_store_row_nohad(sc.v_as<uint8_t>(), sc.v_scale_u8(), k, vv);
      } else {
        using VT = typename KvTypes<KM>::v_t;
        kern::kv_put(sc.v_as<VT>()[k + i], vv);
      }
    }
  } else if (b < d.q_heads + d.kv_heads + d.ix_heads) {
    const int h = b - d.q_heads - d.kv_heads;
    if (i < d.ix_dim) x[i] = iq_in[static_cast<int64_t>(r) * d.ix_heads * d.ix_dim + h * d.ix_dim + i];
    __syncthreads();
    kern::rmsnorm_smem(x, d.ix_dim, iq_norm, d.eps, sh);
    kern::rope_smem_mrope(x, d.rot, pos, row.req, p, inv_freq, fast_fp32);
    if (i < d.ix_dim) iq_out[static_cast<int64_t>(r) * d.ix_heads * d.ix_dim + h * d.ix_dim + i] = x[i];
  } else {
    if (th) {
      if (r > 0) return;
      for (int rr = 0; rr < hdr->n_rows; ++rr) {
        const Row rrow = rows[rr];
        const TreeRow rtr = trows[rr];
        const RequestSlot rrs = slots[rrow.req];
        const int rpos = rrow.pos;
        const bool rcert = certain(rrow);
        if (!rcert && i < d.ix_dim) sc.rk[sidx(ql, sc.n_slots, rtr.slot) * d.ix_dim + i] = rk_in[static_cast<int64_t>(rr) * d.ix_dim + i];
        if (rpos % d.ix_ratio != d.ix_ratio - 1) continue;
        const float* ring = p.raw_keys + (static_cast<int64_t>(rrs.state) * p.n_qsa + ql) * 4 * d.ix_dim;
        if (i < d.ix_dim) {
          float s = 0.f;
          for (int t = 0; t < d.ix_ratio; ++t) {
            const int tp = rpos - (d.ix_ratio - 1) + t;
            float v;
            if (tp < rtr.base) {
              v = ring[(tp % 4) * d.ix_dim + i];
            } else {
              const int e = anc_at(anc, rtr, tp);
              v = e >= 0 ? rk_in[static_cast<int64_t>(e) * d.ix_dim + i] : sc.rk[sidx(ql, sc.n_slots, -1 - e) * d.ix_dim + i];
            }
            s += v;
          }
          x[i] = s / static_cast<float>(d.ix_ratio);
        }
        __syncthreads();
        kern::rmsnorm_smem(x, d.ix_dim, ik_norm, d.eps, sh);
        const int start = rpos - (d.ix_ratio - 1);
        kern::rope_smem_mrope(x, d.rot, start, rrow.req, p, inv_freq, fast_fp32);
        if (i < d.ix_dim) {
          if (rcert) {
            const int blk = rpos / d.ix_ratio;
            const int page_id = kern::page_of(p.block_table[rrs.kv_table + ql * d.max_pages + start / d.page]);
            const int per_page = d.page / d.ix_ratio;
            p.pooled[((static_cast<int64_t>(ql) * p.n_pages_total + page_id) * per_page + blk % per_page) * d.ix_dim + i] = x[i];
          } else {
            sc.pooled[sidx(ql, sc.n_slots, rtr.slot) * d.ix_dim + i] = x[i];
          }
        }
        __syncthreads();
      }
      for (int q = 0; q < th->n_req; ++q) {
        const TreeReq tq = treqs[q];
        if (tq.n_certain <= 0) continue;
        const int rl = tq.first + tq.n_certain - 1;
        const Row last = rows[rl];
        const TreeRow ltr = trows[rl];
        float* ring = p.raw_keys + (static_cast<int64_t>(slots[last.req].state) * p.n_qsa + ql) * 4 * d.ix_dim;
        const int C = last.pos + 1;
        for (int t = max(ltr.base, C - 4); t < C; ++t) {
          const int e = anc_at(anc, ltr, t);
          if (i < d.ix_dim) ring[(t % 4) * d.ix_dim + i] = rk_in[static_cast<int64_t>(e) * d.ix_dim + i];
        }
      }
      return;
    }
    if (!cert && i < d.ix_dim) sc.rk[sidx(ql, sc.n_slots, tr.slot) * d.ix_dim + i] = rk_in[static_cast<int64_t>(r) * d.ix_dim + i];
    if (pos % d.ix_ratio != d.ix_ratio - 1) return;
    const float* ring = p.raw_keys + (static_cast<int64_t>(rs.state) * p.n_qsa + ql) * 4 * d.ix_dim;
    if (i < d.ix_dim) {
      float s = 0.f;
      for (int t = 0; t < d.ix_ratio; ++t) {  // positions pos-3 .. pos in order
        const int tp = pos - (d.ix_ratio - 1) + t;
        float v;
        if (tp < tr.base) {
          v = ring[(tp % 4) * d.ix_dim + i];
        } else {
          const int e = anc_at(anc, tr, tp);
          v = e >= 0 ? rk_in[static_cast<int64_t>(e) * d.ix_dim + i] : sc.rk[sidx(ql, sc.n_slots, -1 - e) * d.ix_dim + i];
        }
        s += v;
      }
      x[i] = s / static_cast<float>(d.ix_ratio);
    }
    __syncthreads();
    kern::rmsnorm_smem(x, d.ix_dim, ik_norm, d.eps, sh);
    const int start = pos - (d.ix_ratio - 1);
    kern::rope_smem_mrope(x, d.rot, start, row.req, p, inv_freq, fast_fp32);
    if (i < d.ix_dim) {
      if (cert) {
        const int blk = pos / d.ix_ratio;
        const int page_id = kern::page_of(p.block_table[rs.kv_table + ql * d.max_pages + start / d.page]);
        const int per_page = d.page / d.ix_ratio;
        p.pooled[((static_cast<int64_t>(ql) * p.n_pages_total + page_id) * per_page + blk % per_page) * d.ix_dim + i] = x[i];
      } else {
        sc.pooled[sidx(ql, sc.n_slots, tr.slot) * d.ix_dim + i] = x[i];
      }
    }
  }
}

template <bool KV_ONLY = false>
inline void launch_tree_qsa_prep(dim3 grid, cudaStream_t st, const WindowHeader* hdr, const Row* rows,
                                 const RequestSlot* slots, const TreeRow* trows, const int32_t* anc, Pools p, int ql,
                                 const float* qg, const float* kin, const float* vin, const float* iq_in,
                                 const float* rk_in, const float* q_norm, const float* k_norm,
                                 const float* iq_norm, const float* ik_norm, const float* inv_freq,
                                 Dims d, float* q_out, float* iq_out, Scratch sc,
                                 const TreeHdr* th = nullptr, const TreeReq* treqs = nullptr, int fast_fp32 = -1) {
  switch (p.kv_mode) {
    case KvMode::F16:
      tree_qsa_prep_kernel<KV_ONLY, KvMode::F16><<<grid, 256, 0, st>>>(hdr, rows, slots, trows, anc, p, ql, qg, kin, vin, iq_in, rk_in, q_norm, k_norm, iq_norm, ik_norm, inv_freq, d, q_out, iq_out, sc, th, treqs, fast_fp32);
      return;
    case KvMode::K32V16:
      tree_qsa_prep_kernel<KV_ONLY, KvMode::K32V16><<<grid, 256, 0, st>>>(hdr, rows, slots, trows, anc, p, ql, qg, kin, vin, iq_in, rk_in, q_norm, k_norm, iq_norm, ik_norm, inv_freq, d, q_out, iq_out, sc, th, treqs, fast_fp32);
      return;
    case KvMode::F32:
      tree_qsa_prep_kernel<KV_ONLY, KvMode::F32><<<grid, 256, 0, st>>>(hdr, rows, slots, trows, anc, p, ql, qg, kin, vin, iq_in, rk_in, q_norm, k_norm, iq_norm, ik_norm, inv_freq, d, q_out, iq_out, sc, th, treqs, fast_fp32);
      return;
    case KvMode::Int8:
      tree_qsa_prep_kernel<KV_ONLY, KvMode::Int8><<<grid, 256, 0, st>>>(hdr, rows, slots, trows, anc, p, ql, qg, kin, vin, iq_in, rk_in, q_norm, k_norm, iq_norm, ik_norm, inv_freq, d, q_out, iq_out, sc, th, treqs, fast_fp32);
      return;
    case KvMode::Q4:
      tree_qsa_prep_kernel<KV_ONLY, KvMode::Q4><<<grid, 256, 0, st>>>(hdr, rows, slots, trows, anc, p, ql, qg, kin, vin, iq_in, rk_in, q_norm, k_norm, iq_norm, ik_norm, inv_freq, d, q_out, iq_out, sc, th, treqs, fast_fp32);
      return;
    case KvMode::K16V8:
      tree_qsa_prep_kernel<KV_ONLY, KvMode::K16V8><<<grid, 256, 0, st>>>(hdr, rows, slots, trows, anc, p, ql, qg, kin, vin, iq_in, rk_in, q_norm, k_norm, iq_norm, ik_norm, inv_freq, d, q_out, iq_out, sc, th, treqs, fast_fp32);
      return;
    case KvMode::K8V4:
      tree_qsa_prep_kernel<KV_ONLY, KvMode::K8V4><<<grid, 256, 0, st>>>(hdr, rows, slots, trows, anc, p, ql, qg, kin, vin, iq_in, rk_in, q_norm, k_norm, iq_norm, ik_norm, inv_freq, d, q_out, iq_out, sc, th, treqs, fast_fp32);
      return;
  }
}

// The certain chain's last raw keys become the committed ring (positions max(base, C-4) .. C-1).
__global__ void tree_qsa_ring_kernel(const TreeHdr* th, const TreeReq* treqs, const Row* rows, const RequestSlot* slots,
                                     const TreeRow* trows, const int32_t* anc, Pools p, int ql, const float* rk_in, Dims d) {
  const int q = blockIdx.x;
  if (q >= th->n_req) return;
  const TreeReq tq = treqs[q];
  if (tq.n_certain <= 0) return;
  const int rl = tq.first + tq.n_certain - 1;
  const Row last = rows[rl];
  const TreeRow tr = trows[rl];
  float* ring = p.raw_keys + (static_cast<int64_t>(slots[last.req].state) * p.n_qsa + ql) * 4 * d.ix_dim;
  const int C = last.pos + 1;
  for (int t = max(tr.base, C - 4); t < C; ++t) {
    const int e = anc_at(anc, tr, t);
    for (int i = threadIdx.x; i < d.ix_dim; i += blockDim.x) ring[(t % 4) * d.ix_dim + i] = rk_in[static_cast<int64_t>(e) * d.ix_dim + i];
  }
}

// pooled key of block b for row r (block end position e = 4b + 3)
__device__ __forceinline__ const float* pooled_of(const Row* rows, const TreeRow* trows, const int32_t* anc, const TreeRow& tr,
                                                  const Pools& p, const RequestSlot& rs, int ql, int b, const Dims& d, const Scratch& sc) {
  const int e_pos = b * d.ix_ratio + d.ix_ratio - 1;
  int e = -1;
  bool page = e_pos < tr.base;
  if (!page) {
    e = anc_at(anc, tr, e_pos);
    page = e >= 0 && certain(rows[e]);
  }
  if (page) {
    const int per_page = d.page / d.ix_ratio;
    const int page_id = kern::page_of(p.block_table[rs.kv_table + ql * d.max_pages + (b * d.ix_ratio) / d.page]);
    return p.pooled + ((static_cast<int64_t>(ql) * p.n_pages_total + page_id) * per_page + b % per_page) * d.ix_dim;
  }
  const int slot = e >= 0 ? trows[e].slot : -1 - e;
  return sc.pooled + sidx(ql, sc.n_slots, slot) * d.ix_dim;
}

// ops.cuh qsa_scores_kernel with the pooled key per block taken from pages or scratch.
__global__ void __launch_bounds__(256) tree_qsa_scores_kernel(const WindowHeader* hdr, const Row* rows, const RequestSlot* slots,
                                                              const TreeRow* trows, const int32_t* anc, Pools p, int ql,
                                                              const float* iq, Dims d, float* scores, Scratch sc) {
  const int r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int b = blockIdx.x * 8 + w;
  const Row row = rows[r];
  const int n_blocks = (row.pos + 1) / d.ix_ratio;
  if (b >= n_blocks) return;
  const int b_min = (p.window_blocks > 0 && n_blocks > p.window_blocks) ? (n_blocks - p.window_blocks) : 0;
  if (b < b_min) {
    if (lane == 0) scores[static_cast<int64_t>(r) * d.max_blocks + b] = 0.f;
    return;
  }
  const RequestSlot rs = slots[row.req];
  const TreeRow tr = trows[r];
  const float4 k4 = *reinterpret_cast<const float4*>(pooled_of(rows, trows, anc, tr, p, rs, ql, b, d, sc) + 4 * lane);
  float s = 0.f;
  for (int h = 0; h < d.ix_heads; ++h) {
    const float4 q4 = *reinterpret_cast<const float4*>(iq + (static_cast<int64_t>(r) * d.ix_heads + h) * d.ix_dim + 4 * lane);
    float t = q4.x * k4.x;
    t = fmaf(q4.y, k4.y, t);
    t = fmaf(q4.z, k4.z, t);
    t = fmaf(q4.w, k4.w, t);
    t = kern::group_sum<32>(t);
    s += fmaxf(0.f, t);
  }
  if (lane == 0) scores[static_cast<int64_t>(r) * d.max_blocks + b] = s / sqrtf(static_cast<float>(d.ix_dim)) + (b_min > 0 ? 1e-30f : 0.f);
}

// K / V of token ti for row r: element index in the committed pages (tier = 1 VRAM / 2 RAM) or in scratch (tier = 0).
__device__ __forceinline__ int64_t kv_at(uint8_t& tier, const Row* rows, const TreeRow* trows, const int32_t* anc, const TreeRow& tr,
                                         const Pools& p, const RequestSlot& rs, int ql, int ti, int j, const Dims& d, const Scratch& sc,
                                         bool has_ram = true) {
  int e = -1;
  bool page = ti < tr.base;
  if (!page) {
    e = anc_at(anc, tr, ti);
    page = e >= 0 && certain(rows[e]);
  }
  if (page) {
    const int page_id = kern::page_of(p.block_table[rs.kv_table + ql * d.max_pages + ti / d.page]);
    if (!has_ram) {
      tier = 1;
      return kern::kv_index(d, p, ql, page_id, ti % d.page, j);
    }
    bool is_ram = false;
    const int64_t off = kern::kv_index_tier(d, p, ql, page_id, ti % d.page, j, is_ram);
    tier = is_ram ? uint8_t{2} : uint8_t{1};
    return off;
  }
  tier = 0;
  const int slot = e >= 0 ? trows[e].slot : -1 - e;
  return (sidx(ql, sc.n_slots, slot) * d.kv_heads + j) * d.hd;
}

template <class T>
__device__ __forceinline__ const T* tree_k_ptr(const Pools& p, const Scratch& sc, uint8_t tier) {
  return tier == 0 ? sc.k_as<const T>() : p.k_tier_as<const T>(tier == 2);
}
template <class T>
__device__ __forceinline__ const T* tree_v_ptr(const Pools& p, const Scratch& sc, uint8_t tier) {
  return tier == 0 ? sc.v_as<const T>() : p.v_tier_as<const T>(tier == 2);
}
__device__ __forceinline__ const __half* tree_ks_ptr(const Pools& p, const Scratch& sc, uint8_t tier) {
  return tier == 0 ? sc.k_scale : p.k_scale_tier(tier == 2);
}
__device__ __forceinline__ const __half* tree_vs_ptr(const Pools& p, const Scratch& sc, uint8_t tier) {
  return tier == 0 ? sc.v_scale : p.v_scale_tier(tier == 2);
}
__device__ __forceinline__ const uint8_t* tree_ksu8_ptr(const Pools& p, const Scratch& sc, uint8_t tier) {
  return tier == 0 ? sc.k_scale_u8() : p.k_scale_u8_tier(tier == 2);
}
__device__ __forceinline__ const uint8_t* tree_vsu8_ptr(const Pools& p, const Scratch& sc, uint8_t tier) {
  return tier == 0 ? sc.v_scale_u8() : p.v_scale_u8_tier(tier == 2);
}
__device__ __forceinline__ const uint32_t* tree_kqjl_ptr(const Pools& p, const Scratch& sc, uint8_t tier) {
  return tier == 0 ? sc.k_qjl : p.k_qjl_tier(tier == 2);
}

// ops.cuh qsa_attn_kernel with K / V per token from pages or scratch (ancestor-only: the selection only lists the
// row's visible positions, and positions >= base resolve through the row's own ancestor chain).
template <KvMode KM = kDefaultKvMode>
__global__ void __launch_bounds__(256) tree_qsa_attn_kernel(const WindowHeader* hdr, const Row* rows, const RequestSlot* slots,
                                                            const TreeRow* trows, const int32_t* anc, Pools p, int ql,
                                                            const float* q, const float* qg, const int32_t* sel, const int32_t* n_sel,
                                                            int sel_stride, Dims d, float* att, Scratch sc) {
  extern __shared__ float scr[];  // [sel_stride] scores
  __shared__ float qs[256];
  __shared__ float sh[32];
  const int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  if (r >= hdr->n_rows) return;
  const RequestSlot rs = slots[rows[r].req];
  const TreeRow tr = trows[r];
  const int j = h / (d.q_heads / d.kv_heads);
  qs[tid] = q[static_cast<int64_t>(r) * d.q_heads * d.hd + h * d.hd + tid];
  __syncthreads();
  const int n = n_sel[r];
  const int32_t* tok = sel + static_cast<int64_t>(r) * sel_stride;
  const float scale = 1.f / sqrtf(static_cast<float>(d.hd));
  float qv[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) qv[k] = qs[lane * 8 + k];
  float qjl[KvTypes<KM>::k_is_q4 ? 8 : 1];
  (void)qjl;
  if constexpr (KvTypes<KM>::k_is_q4) {
    if (p.k_qjl) kern::kvq4_prep_q_qjl_warp8(qv, qjl, lane);
  }
  const bool has_ram = (p.n_ram_pages > 0);
  for (int t = w; t < n; t += 8) {
    const int ti = tok[t];
    uint8_t pg;
    const int64_t e_base = kv_at(pg, rows, trows, anc, tr, p, rs, ql, ti, j, d, sc, has_ram);
    const int64_t e = e_base + lane * 8;
    float s = 0.f;
    if constexpr (KvTypes<KM>::k_is_int8) {  // int8 store: code * scale (kern/kv_q8.cuh)
      float kf8[8];
      const int8_t* kp = has_ram ? tree_k_ptr<int8_t>(p, sc, pg) : (pg ? p.k_as<const int8_t>() : sc.k_as<const int8_t>());
      const __half* ks = has_ram ? tree_ks_ptr(p, sc, pg) : (pg ? p.k_scale : sc.k_scale);
      kern::kvq8_load8(kp, ks, e, kf8);
#pragma unroll
      for (int k = 0; k < 8; ++k) s = fmaf(qv[k], kf8[k], s);
    } else if constexpr (KvTypes<KM>::k_is_q4) {
      float kf8[8];
      const uint8_t* kp = has_ram ? tree_k_ptr<uint8_t>(p, sc, pg) : (pg ? p.k_as<const uint8_t>() : sc.k_as<const uint8_t>());
      const uint8_t* ks = has_ram ? tree_ksu8_ptr(p, sc, pg) : (pg ? p.k_scale_u8() : sc.k_scale_u8());
      kern::kvq4_load8(kp, ks, e, kf8);
#pragma unroll
      for (int k = 0; k < 8; ++k) s = fmaf(qv[k], kf8[k], s);
      const uint32_t* qjl_ptr = has_ram ? tree_kqjl_ptr(p, sc, pg) : (pg ? p.k_qjl : sc.k_qjl);
      if (qjl_ptr) s += kern::kvq4_dot_qjl_warp8(qjl_ptr, e_base >> 8, qjl, lane);
    } else {
      using KT = typename KvTypes<KM>::k_t;
      const KT* kr = (has_ram ? tree_k_ptr<KT>(p, sc, pg) : (pg ? p.k_as<const KT>() : sc.k_as<const KT>())) + e;
#pragma unroll
      for (int k = 0; k < 8; ++k) s = fmaf(qv[k], kern::kv_get(kr[k]), s);
    }
    s = kern::group_sum<32>(s);
    if (lane == 0) scr[t] = s * scale;
  }
  __syncthreads();
  float mx = -INFINITY;
  for (int t = tid; t < n; t += blockDim.x) mx = fmaxf(mx, scr[t]);
  {
    float m = mx;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __syncthreads();
    if (lane == 0) sh[w] = m;
    __syncthreads();
    m = lane < static_cast<int>(blockDim.x / 32) ? sh[lane] : -INFINITY;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    mx = m;
  }
  float ssum = 0.f;
  for (int t = tid; t < n; t += blockDim.x) {
    const float e = expf(scr[t] - mx);
    scr[t] = e;
    ssum += e;
  }
  ssum = kern::block_sum(ssum, sh);
  __syncthreads();
  float acc = 0.f;
#pragma unroll 4
  for (int t = 0; t < n; ++t) {
    const int ti = tok[t];
    uint8_t pg;
    const int64_t e = kv_at(pg, rows, trows, anc, tr, p, rs, ql, ti, j, d, sc, has_ram) + tid;
    if constexpr (KvTypes<KM>::v_is_int8) {
      const int8_t* vp = has_ram ? tree_v_ptr<int8_t>(p, sc, pg) : (pg ? p.v_as<const int8_t>() : sc.v_as<const int8_t>());
      const __half* vs = has_ram ? tree_vs_ptr(p, sc, pg) : (pg ? p.v_scale : sc.v_scale);
      acc = fmaf(scr[t], kern::kvq8_get(vp, vs, e), acc);
    } else if constexpr (KvTypes<KM>::v_is_q4) {
      const uint8_t* vp = has_ram ? tree_v_ptr<uint8_t>(p, sc, pg) : (pg ? p.v_as<const uint8_t>() : sc.v_as<const uint8_t>());
      const uint8_t* vs = has_ram ? tree_vsu8_ptr(p, sc, pg) : (pg ? p.v_scale_u8() : sc.v_scale_u8());
      acc = fmaf(scr[t], kern::kvq4_get(vp, vs, e), acc);
    } else {
      using VT = typename KvTypes<KM>::v_t;
      const VT* vp = has_ram ? tree_v_ptr<VT>(p, sc, pg) : (pg ? p.v_as<const VT>() : sc.v_as<const VT>());
      acc = fmaf(scr[t], kern::kv_get(vp[e]), acc);
    }
  }
  const float gate = qg[static_cast<int64_t>(r) * d.q_heads * d.hd * 2 + h * 2 * d.hd + d.hd + tid];
  att[static_cast<int64_t>(r) * d.q_heads * d.hd + h * d.hd + tid] = (acc / ssum) * kern::sigmoid_f(gate);
}

inline void launch_tree_qsa_attn(dim3 grid, size_t smem, cudaStream_t st, const WindowHeader* hdr, const Row* rows,
                                 const RequestSlot* slots, const TreeRow* trows, const int32_t* anc, Pools p, int ql,
                                 const float* q, const float* qg, const int32_t* sel, const int32_t* n_sel,
                                 int sel_stride, Dims d, float* att, Scratch sc) {
  switch (p.kv_mode) {
    case KvMode::F16:
      tree_qsa_attn_kernel<KvMode::F16><<<grid, 256, smem, st>>>(hdr, rows, slots, trows, anc, p, ql, q, qg, sel, n_sel, sel_stride, d, att, sc);
      return;
    case KvMode::K32V16:
      tree_qsa_attn_kernel<KvMode::K32V16><<<grid, 256, smem, st>>>(hdr, rows, slots, trows, anc, p, ql, q, qg, sel, n_sel, sel_stride, d, att, sc);
      return;
    case KvMode::F32:
      tree_qsa_attn_kernel<KvMode::F32><<<grid, 256, smem, st>>>(hdr, rows, slots, trows, anc, p, ql, q, qg, sel, n_sel, sel_stride, d, att, sc);
      return;
    case KvMode::Int8:
      tree_qsa_attn_kernel<KvMode::Int8><<<grid, 256, smem, st>>>(hdr, rows, slots, trows, anc, p, ql, q, qg, sel, n_sel, sel_stride, d, att, sc);
      return;
    case KvMode::Q4:
      tree_qsa_attn_kernel<KvMode::Q4><<<grid, 256, smem, st>>>(hdr, rows, slots, trows, anc, p, ql, q, qg, sel, n_sel, sel_stride, d, att, sc);
      return;
    case KvMode::K16V8:
      tree_qsa_attn_kernel<KvMode::K16V8><<<grid, 256, smem, st>>>(hdr, rows, slots, trows, anc, p, ql, q, qg, sel, n_sel, sel_stride, d, att, sc);
      return;
    case KvMode::K8V4:
      tree_qsa_attn_kernel<KvMode::K8V4><<<grid, 256, smem, st>>>(hdr, rows, slots, trows, anc, p, ql, q, qg, sel, n_sel, sel_stride, d, att, sc);
      return;
  }
}

inline cudaError_t set_tree_qsa_attn_max_smem(KvMode m, int bytes) {
  switch (m) {
    case KvMode::F16: return cudaFuncSetAttribute(tree_qsa_attn_kernel<KvMode::F16>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::K32V16: return cudaFuncSetAttribute(tree_qsa_attn_kernel<KvMode::K32V16>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::F32: return cudaFuncSetAttribute(tree_qsa_attn_kernel<KvMode::F32>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::Int8: return cudaFuncSetAttribute(tree_qsa_attn_kernel<KvMode::Int8>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::Q4: return cudaFuncSetAttribute(tree_qsa_attn_kernel<KvMode::Q4>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::K16V8: return cudaFuncSetAttribute(tree_qsa_attn_kernel<KvMode::K16V8>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    case KvMode::K8V4: return cudaFuncSetAttribute(tree_qsa_attn_kernel<KvMode::K8V4>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  }
  return cudaErrorInvalidValue;
}

// kern/dense_ops.cuh qsa_attn2_part_kernel (the dense track's split attention, which S1 decode selects) with K / V
// per token from pages or scratch, so certain rows give S1 dense2 decode's bits and every row reads each selected
// token's K / V once for its 12 query heads; dense::qsa_attn2_combine_kernel merges the chunks.
// SELF (SpecConfig::qsa_fold, S graphs only): token t0 + i and count pos + 1 from the row - qsa_select_kernel's copy
// path, which these graphs skip. MINB (F4): CTAs a SM the registers must allow (2: <= 128 registers).
template <int C, bool SELF = false, int MINB = 1, KvMode KM = kDefaultKvMode, int QG = kern::dense::kQsaGroup>
__global__ void __launch_bounds__(256, MINB) tree_qsa_attn2_part_kernel(const WindowHeader* hdr, const Row* rows, const RequestSlot* slots,
                                                                  const TreeRow* trows, const int32_t* anc, Pools p, int ql,
                                                                  const float* q, const int32_t* sel, const int32_t* n_sel,
                                                                  int sel_stride, Dims d, int max_chunks, float* part_o, float* part_ml,
                                                                  Scratch sc) {
  __shared__ float scs[QG][C];  // scores, then exp(score - max)
  __shared__ int64_t koff[C];   // element offset of token t's K / V row
  __shared__ uint8_t kpg[C];    // 0 = scratch, 1 = VRAM pages, 2 = RAM pages
  __shared__ float mx[QG], sm[QG];
  const int chunk = blockIdx.x, j = blockIdx.y, r = blockIdx.z;
  if (r >= hdr->n_rows) return;
  const int n = SELF ? rows[r].pos + 1 : n_sel[r];
  const int t0 = chunk * C;
  if (t0 >= n) return;
  const int nt = min(C, n - t0);
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const RequestSlot rs = slots[rows[r].req];
  const TreeRow tr = trows[r];
  const int32_t* tok = sel + static_cast<int64_t>(r) * sel_stride + t0;
  const bool has_ram = (p.n_ram_pages > 0);
  if (tid < nt) {
    uint8_t pg;
    koff[tid] = kv_at(pg, rows, trows, anc, tr, p, rs, ql, SELF ? t0 + tid : tok[tid], j, d, sc, has_ram);
    kpg[tid] = pg;
  }
  const float scale = 1.f / sqrtf(static_cast<float>(d.hd));
  float qv[QG][8];
  float qjl[KvTypes<KM>::k_is_q4 ? QG : 1][KvTypes<KM>::k_is_q4 ? 8 : 1];
  (void)qjl;
#pragma unroll
  for (int h = 0; h < QG; ++h) {
    const float4* qp = reinterpret_cast<const float4*>(q + (static_cast<int64_t>(r) * d.q_heads + j * QG + h) * d.hd + 8 * lane);
    const float4 a = __ldg(qp), b = __ldg(qp + 1);
    qv[h][0] = a.x, qv[h][1] = a.y, qv[h][2] = a.z, qv[h][3] = a.w, qv[h][4] = b.x, qv[h][5] = b.y, qv[h][6] = b.z, qv[h][7] = b.w;
    if constexpr (KvTypes<KM>::k_is_q4) {
      if (p.k_qjl) kern::kvq4_prep_q_qjl_warp8(qv[h], qjl[h], lane);
    }
  }
  __syncthreads();
  if (!has_ram) {
    for (int t = w; t < nt; t += 16) {  // fast 2-tier VRAM/scratch path (exact v0.5.0 SASS, 0 RAM pointer regs)
      const int t2 = t + 8 < nt ? t + 8 : t;
      const bool p1 = kpg[t] != 0, p2 = kpg[t2] != 0;
      float kf[8], kg[8];
      if constexpr (KvTypes<KM>::k_is_int8) {
        kern::kvq8_load8(p1 ? p.k_as<const int8_t>() : sc.k_as<const int8_t>(), p1 ? p.k_scale : sc.k_scale, koff[t] + 8 * lane, kf);
        kern::kvq8_load8(p2 ? p.k_as<const int8_t>() : sc.k_as<const int8_t>(), p2 ? p.k_scale : sc.k_scale, koff[t2] + 8 * lane, kg);
      } else if constexpr (KvTypes<KM>::k_is_q4) {
        kern::kvq4_load8(p1 ? p.k_as<const uint8_t>() : sc.k_as<const uint8_t>(), p1 ? p.k_scale_u8() : sc.k_scale_u8(), koff[t] + 8 * lane, kf);
        kern::kvq4_load8(p2 ? p.k_as<const uint8_t>() : sc.k_as<const uint8_t>(), p2 ? p.k_scale_u8() : sc.k_scale_u8(), koff[t2] + 8 * lane, kg);
      } else {
        using KT = typename KvTypes<KM>::k_t;
        kern::dense::kv_load8((p1 ? p.k_as<const KT>() : sc.k_as<const KT>()) + koff[t] + 8 * lane, kf);
        kern::dense::kv_load8((p2 ? p.k_as<const KT>() : sc.k_as<const KT>()) + koff[t2] + 8 * lane, kg);
      }
#pragma unroll
      for (int h = 0; h < QG; ++h) {
        float s = qv[h][0] * kf[0], u = qv[h][0] * kg[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) s = fmaf(qv[h][i], kf[i], s), u = fmaf(qv[h][i], kg[i], u);
        if constexpr (KvTypes<KM>::k_is_q4) {
          const uint32_t* qjl1 = p1 ? p.k_qjl : sc.k_qjl;
          const uint32_t* qjl2 = p2 ? p.k_qjl : sc.k_qjl;
          if (qjl1) s += kern::kvq4_dot_qjl_warp8(qjl1, koff[t] >> 8, qjl[h], lane);
          if (qjl2) u += kern::kvq4_dot_qjl_warp8(qjl2, koff[t2] >> 8, qjl[h], lane);
        }
        s = kern::group_sum<32>(s);
        u = kern::group_sum<32>(u);
        if (lane == h) {
          scs[h][t] = s * scale;
          if (t2 != t) scs[h][t2] = u * scale;
        }
      }
    }
  } else {
    for (int t = w; t < nt; t += 16) {  // 3-tier VRAM/RAM/scratch path
      const int t2 = t + 8 < nt ? t + 8 : t;
      const uint8_t p1 = kpg[t], p2 = kpg[t2];
      float kf[8], kg[8];
      if constexpr (KvTypes<KM>::k_is_int8) {
        kern::kvq8_load8(tree_k_ptr<int8_t>(p, sc, p1), tree_ks_ptr(p, sc, p1), koff[t] + 8 * lane, kf);
        kern::kvq8_load8(tree_k_ptr<int8_t>(p, sc, p2), tree_ks_ptr(p, sc, p2), koff[t2] + 8 * lane, kg);
      } else if constexpr (KvTypes<KM>::k_is_q4) {
        kern::kvq4_load8(tree_k_ptr<uint8_t>(p, sc, p1), tree_ksu8_ptr(p, sc, p1), koff[t] + 8 * lane, kf);
        kern::kvq4_load8(tree_k_ptr<uint8_t>(p, sc, p2), tree_ksu8_ptr(p, sc, p2), koff[t2] + 8 * lane, kg);
      } else {
        using KT = typename KvTypes<KM>::k_t;
        kern::dense::kv_load8(tree_k_ptr<KT>(p, sc, p1) + koff[t] + 8 * lane, kf);
        kern::dense::kv_load8(tree_k_ptr<KT>(p, sc, p2) + koff[t2] + 8 * lane, kg);
      }
#pragma unroll
      for (int h = 0; h < QG; ++h) {
        float s = qv[h][0] * kf[0], u = qv[h][0] * kg[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) s = fmaf(qv[h][i], kf[i], s), u = fmaf(qv[h][i], kg[i], u);
        if constexpr (KvTypes<KM>::k_is_q4) {
          const uint32_t* qjl1 = tree_kqjl_ptr(p, sc, p1);
          const uint32_t* qjl2 = tree_kqjl_ptr(p, sc, p2);
          if (qjl1) s += kern::kvq4_dot_qjl_warp8(qjl1, koff[t] >> 8, qjl[h], lane);
          if (qjl2) u += kern::kvq4_dot_qjl_warp8(qjl2, koff[t2] >> 8, qjl[h], lane);
        }
        s = kern::group_sum<32>(s);
        u = kern::group_sum<32>(u);
        if (lane == h) {
          scs[h][t] = s * scale;
          if (t2 != t) scs[h][t2] = u * scale;
        }
      }
    }
  }
  __syncthreads();
  for (int h = w; h < QG; h += 8) {
    float m = -INFINITY;
    for (int t = lane; t < nt; t += 32) m = fmaxf(m, scs[h][t]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float s = 0.f;
    for (int t = lane; t < nt; t += 32) {
      const float e = expf(scs[h][t] - m);
      scs[h][t] = e;
      s += e;
    }
    s = kern::group_sum<32>(s);
    if (lane == 0) mx[h] = m, sm[h] = s;
  }
  __syncthreads();
  float o[QG];
#pragma unroll
  for (int h = 0; h < QG; ++h) o[h] = 0.f;
  if (!has_ram) {
    for (int u0 = 0; u0 < nt; u0 += 8) {  // fast 2-tier VRAM/scratch path
      float v[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int t = u0 + u;
        if constexpr (KvTypes<KM>::v_is_int8) {
          v[u] = t < nt ? kern::kvq8_get(kpg[t] ? p.v_as<const int8_t>() : sc.v_as<const int8_t>(),
                                         kpg[t] ? p.v_scale : sc.v_scale, koff[t] + tid) : 0.f;
        } else if constexpr (KvTypes<KM>::v_is_q4) {
          v[u] = t < nt ? kern::kvq4_get(kpg[t] ? p.v_as<const uint8_t>() : sc.v_as<const uint8_t>(),
                                         kpg[t] ? p.v_scale_u8() : sc.v_scale_u8(), koff[t] + tid) : 0.f;
        } else {
          using VT = typename KvTypes<KM>::v_t;
          v[u] = t < nt ? kern::kv_get((kpg[t] ? p.v_as<const VT>() : sc.v_as<const VT>())[koff[t] + tid]) : 0.f;
        }
      }
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        if (u0 + u >= nt) break;
#pragma unroll
        for (int h = 0; h < QG; ++h) o[h] = fmaf(scs[h][u0 + u], v[u], o[h]);
      }
    }
  } else {
    for (int u0 = 0; u0 < nt; u0 += 8) {  // 3-tier VRAM/RAM/scratch path
      float v[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int t = u0 + u;
        if constexpr (KvTypes<KM>::v_is_int8) {
          v[u] = t < nt ? kern::kvq8_get(tree_v_ptr<int8_t>(p, sc, kpg[t]), tree_vs_ptr(p, sc, kpg[t]), koff[t] + tid) : 0.f;
        } else if constexpr (KvTypes<KM>::v_is_q4) {
          v[u] = t < nt ? kern::kvq4_get(tree_v_ptr<uint8_t>(p, sc, kpg[t]), tree_vsu8_ptr(p, sc, kpg[t]), koff[t] + tid) : 0.f;
        } else {
          using VT = typename KvTypes<KM>::v_t;
          v[u] = t < nt ? kern::kv_get(tree_v_ptr<VT>(p, sc, kpg[t])[koff[t] + tid]) : 0.f;
        }
      }
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        if (u0 + u >= nt) break;
#pragma unroll
        for (int h = 0; h < QG; ++h) o[h] = fmaf(scs[h][u0 + u], v[u], o[h]);
      }
    }
  }
  const int64_t pb = (static_cast<int64_t>(r) * d.kv_heads + j) * max_chunks + chunk;
#pragma unroll
  for (int h = 0; h < QG; ++h) part_o[(pb * QG + h) * d.hd + tid] = o[h];
  if (tid < QG) part_ml[(pb * QG + tid) * 2] = mx[tid], part_ml[(pb * QG + tid) * 2 + 1] = sm[tid];
}

template <int C, bool SELF, int MINB, int QG>
inline void launch_tree_qsa_attn2_part_qg(dim3 grid, cudaStream_t st, const WindowHeader* hdr, const Row* rows,
                                          const RequestSlot* slots, const TreeRow* trows, const int32_t* anc, Pools p, int ql,
                                          const float* q, const int32_t* sel, const int32_t* n_sel, int sel_stride, Dims d,
                                          int max_chunks, float* part_o, float* part_ml, Scratch sc) {
  switch (p.kv_mode) {
    case KvMode::F16:
      tree_qsa_attn2_part_kernel<C, SELF, MINB, KvMode::F16, QG><<<grid, 256, 0, st>>>(hdr, rows, slots, trows, anc, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml, sc);
      return;
    case KvMode::K32V16:
      tree_qsa_attn2_part_kernel<C, SELF, MINB, KvMode::K32V16, QG><<<grid, 256, 0, st>>>(hdr, rows, slots, trows, anc, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml, sc);
      return;
    case KvMode::F32:
      tree_qsa_attn2_part_kernel<C, SELF, MINB, KvMode::F32, QG><<<grid, 256, 0, st>>>(hdr, rows, slots, trows, anc, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml, sc);
      return;
    case KvMode::Int8:
      tree_qsa_attn2_part_kernel<C, SELF, MINB, KvMode::Int8, QG><<<grid, 256, 0, st>>>(hdr, rows, slots, trows, anc, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml, sc);
      return;
    case KvMode::Q4:
      tree_qsa_attn2_part_kernel<C, SELF, MINB, KvMode::Q4, QG><<<grid, 256, 0, st>>>(hdr, rows, slots, trows, anc, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml, sc);
      return;
    case KvMode::K16V8:
      tree_qsa_attn2_part_kernel<C, SELF, MINB, KvMode::K16V8, QG><<<grid, 256, 0, st>>>(hdr, rows, slots, trows, anc, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml, sc);
      return;
    case KvMode::K8V4:
      tree_qsa_attn2_part_kernel<C, SELF, MINB, KvMode::K8V4, QG><<<grid, 256, 0, st>>>(hdr, rows, slots, trows, anc, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml, sc);
      return;
  }
}

template <int C, bool SELF = false, int MINB = 1>
inline void launch_tree_qsa_attn2_part(dim3 grid, cudaStream_t st, const WindowHeader* hdr, const Row* rows,
                                       const RequestSlot* slots, const TreeRow* trows, const int32_t* anc, Pools p, int ql,
                                       const float* q, const int32_t* sel, const int32_t* n_sel, int sel_stride, Dims d,
                                       int max_chunks, float* part_o, float* part_ml, Scratch sc) {
  const int qg = d.q_heads / d.kv_heads;
  if (qg == 12) {
    launch_tree_qsa_attn2_part_qg<C, SELF, MINB, 12>(grid, st, hdr, rows, slots, trows, anc, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml, sc);
  } else if (qg == 8) {
    launch_tree_qsa_attn2_part_qg<C, SELF, MINB, 8>(grid, st, hdr, rows, slots, trows, anc, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml, sc);
  } else if (qg == 6) {
    launch_tree_qsa_attn2_part_qg<C, SELF, MINB, 6>(grid, st, hdr, rows, slots, trows, anc, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml, sc);
  } else if (qg == 4) {
    launch_tree_qsa_attn2_part_qg<C, SELF, MINB, 4>(grid, st, hdr, rows, slots, trows, anc, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml, sc);
  } else if (qg == 3) {
    launch_tree_qsa_attn2_part_qg<C, SELF, MINB, 3>(grid, st, hdr, rows, slots, trows, anc, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml, sc);
  } else if (qg == 2) {
    launch_tree_qsa_attn2_part_qg<C, SELF, MINB, 2>(grid, st, hdr, rows, slots, trows, anc, p, ql, q, sel, n_sel, sel_stride, d, max_chunks, part_o, part_ml, sc);
  } else {
    fail("spec: tree_qsa_attn2_part unsupported q_heads/kv_heads group {}", qg);
  }
}
// QSA fold (SpecConfig::qsa_fold): dense::qsa_attn2_combine_kernel with the row's token count from its position
// (S graphs, no select; the select's copy path writes n_sel = pos + 1). Same loops and sums: dense's bits.
__global__ void __launch_bounds__(256) tree_qsa_attn2_combine_self_kernel(const WindowHeader* hdr, const Row* rows, const float* qg, Dims d,
                                                                          int max_chunks, const float* part_o, const float* part_ml,
                                                                          float* att) {
  using kern::dense::kQsaChunk;
  const int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
  if (r >= hdr->n_rows) return;
  const int qg_n = d.q_heads / d.kv_heads;
  const int j = h / qg_n, hh = h % qg_n;
  const int nc = (rows[r].pos + 1 + kQsaChunk - 1) / kQsaChunk;
  const int64_t pb = (static_cast<int64_t>(r) * d.kv_heads + j) * max_chunks;
  float M = -INFINITY;
  for (int c = 0; c < nc; ++c) M = fmaxf(M, part_ml[((pb + c) * qg_n + hh) * 2]);
  float L = 0.f, O = 0.f;
  for (int c = 0; c < nc; ++c) {
    const float f = expf(part_ml[((pb + c) * qg_n + hh) * 2] - M);
    L = fmaf(f, part_ml[((pb + c) * qg_n + hh) * 2 + 1], L);
    O = fmaf(f, part_o[((pb + c) * qg_n + hh) * d.hd + tid], O);
  }
  const float gate = qg[static_cast<int64_t>(r) * d.q_heads * d.hd * 2 + h * 2 * d.hd + d.hd + tid];
  att[static_cast<int64_t>(r) * d.q_heads * d.hd + h * d.hd + tid] = (O / L) * kern::sigmoid_f(gate);
}
// dense::qsa_attn2_combine_kernel with the chunk as a parameter (C = 16 for the MTP pass's attention), chunks c ascending
template <int C>
__global__ void __launch_bounds__(256) tree_qsa_attn2_combine_kernel(const WindowHeader* hdr, const float* qg, const int32_t* n_sel, Dims d,
                                                                     int max_chunks, const float* part_o, const float* part_ml, float* att) {
  const int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
  if (r >= hdr->n_rows) return;
  const int qg_n = d.q_heads / d.kv_heads;
  const int j = h / qg_n, hh = h % qg_n;
  const int nc = (n_sel[r] + C - 1) / C;
  const int64_t pb = (static_cast<int64_t>(r) * d.kv_heads + j) * max_chunks;
  float M = -INFINITY;
  for (int c = 0; c < nc; ++c) M = fmaxf(M, part_ml[((pb + c) * qg_n + hh) * 2]);
  float L = 0.f, O = 0.f;
  for (int c = 0; c < nc; ++c) {
    const float f = expf(part_ml[((pb + c) * qg_n + hh) * 2] - M);
    L = fmaf(f, part_ml[((pb + c) * qg_n + hh) * 2 + 1], L);
    O = fmaf(f, part_o[((pb + c) * qg_n + hh) * d.hd + tid], O);
  }
  const float gate = qg[static_cast<int64_t>(r) * d.q_heads * d.hd * 2 + h * 2 * d.hd + d.hd + tid];
  att[static_cast<int64_t>(r) * d.q_heads * d.hd + h * d.hd + tid] = (O / L) * kern::sigmoid_f(gate);
}

// ---- PLE ------------------------------------------------------------------------------------------------------------
// ops.cuh ple_mix_kernel split in two so a row can read its ancestors' gvn of this pass: (1) gate + norm -> gvn, sig
// and rv per (stream, row); (2) the history conv + update. Same expressions as ops.cuh.
__global__ void __launch_bounds__(256) tree_ple_gate_kernel(const WindowHeader* hdr, const Row* rows, const TreeRow* trows,
                                                            const float* key, const float* value, const float* nkey,
                                                            const float* nquery, const float* nconv, Dims d, const float* hyper,
                                                            float* gvn_buf, float* sig_buf, Scratch sc) {
  __shared__ float sh[32];
  const int s = blockIdx.x, r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  const float* kr = key + static_cast<int64_t>(r) * d.HCH + s * d.H;
  const float* hr = hyper + static_cast<int64_t>(r) * d.HCH + s * d.H;
  const float* vr = value + static_cast<int64_t>(r) * d.H;
  float sk = 0.f, sq = 0.f;
  for (int i = threadIdx.x; i < d.H; i += blockDim.x) sk = fmaf(kr[i], kr[i], sk), sq = fmaf(hr[i], hr[i], sq);
  sk = kern::block_sum(sk, sh);
  sq = kern::block_sum(sq, sh);
  const float rk = 1.f / sqrtf(sk / static_cast<float>(d.H) + d.eps), rq = 1.f / sqrtf(sq / static_cast<float>(d.H) + d.eps);
  float dot = 0.f;
  for (int i = threadIdx.x; i < d.H; i += blockDim.x) {
    const float kn = kr[i] * rk * nkey[s * d.H + i], qn = hr[i] * rq * nquery[s * d.H + i];
    dot = fmaf(kn, qn, dot);
  }
  dot = kern::block_sum(dot, sh);
  float g = dot / sqrtf(static_cast<float>(d.H));
  const float sgn = g > 0.f ? 1.f : (g < 0.f ? -1.f : 0.f);
  g = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sgn;
  const float sig = kern::sigmoid_f(g);
  float sv = 0.f;
  for (int i = threadIdx.x; i < d.H; i += blockDim.x) {
    const float gv = sig * vr[i];
    sv = fmaf(gv, gv, sv);
  }
  sv = kern::block_sum(sv, sh);
  const float rv = 1.f / sqrtf(sv / static_cast<float>(d.H) + d.eps);
  const TreeRow tr = trows[r];
  for (int i = threadIdx.x; i < d.H; i += blockDim.x) {
    const int ch = s * d.H + i;
    const float gv = sig * vr[i];
    const float gvn = gv * rv * nconv[ch];
    gvn_buf[static_cast<int64_t>(r) * d.HCH + ch] = gvn;
    if (tr.slot >= 0) sc.gvn[static_cast<int64_t>(tr.slot) * d.HCH + ch] = gvn;
  }
  if (threadIdx.x == 0) {
    sig_buf[r * d.HC + s] = sig;
    sig_buf[(hdr->n_rows + r) * d.HC + s] = rv;  // second half: rv (the conv kernel rebuilds gvn exactly as ops.cuh)
  }
}
// The update loop keeps ops.cuh ple_mix_kernel's data flow (gv -> gvn -> acc -> hyper in one loop) so the compiler makes
// the same multiply-add contractions: with gvn loaded from the buffer instead, `gv + silu(acc)` contracted differently and
// the hyper streams moved by 1 ulp (verified via vx-spec diag S1-kernel substitution).
__global__ void __launch_bounds__(256) tree_ple_conv_kernel(const WindowHeader* hdr, const Row* rows, const RequestSlot* slots,
                                                            const TreeRow* trows, const int32_t* anc, Pools p, const float* value,
                                                            const float* nconv, const float* conv_w, int kernel, int ngram, Dims d,
                                                            const float* gvn_buf, const float* sig_buf, float* hyper) {
  const int s = blockIdx.x, r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  const Row row = rows[r];
  const TreeRow tr = trows[r];
  const RequestSlot rs = slots[row.req];
  float* hr = hyper + static_cast<int64_t>(r) * d.HCH + s * d.H;
  const float* vr = value + static_cast<int64_t>(r) * d.H;
  const float sig = sig_buf[r * d.HC + s];
  const float rv = sig_buf[(hdr->n_rows + r) * d.HC + s];
  const float* ring = p.ple_hist + static_cast<int64_t>(rs.ple_slot) * 9 * d.HCH;
  const int span = (kernel - 1) * ngram;  // 9 history slots
  const int pos = row.pos;
  for (int i = threadIdx.x; i < d.H; i += blockDim.x) {
    const int ch = s * d.H + i;
    const float gv = sig * vr[i];
    const float gvn = gv * rv * nconv[ch];
    float acc = conv_w[ch * kernel + (kernel - 1)] * gvn;
    for (int k = 0; k < kernel - 1; ++k) {
      const int back = (kernel - 1 - k) * ngram;
      const int t = pos - back;
      const float hv = t >= 0 ? (t >= tr.base ? gvn_buf[static_cast<int64_t>(anc_at(anc, tr, t)) * d.HCH + ch]
                                              : ring[static_cast<int64_t>(t % span) * d.HCH + ch])
                              : 0.f;
      acc += conv_w[ch * kernel + k] * hv;
    }
    hr[i] += gv + kern::silu_f(acc);
  }
}
// The certain chain's last gvn values become the committed ring (positions max(base, C-9) .. C-1).
__global__ void tree_ple_ring_kernel(const TreeHdr* th, const TreeReq* treqs, const Row* rows, const RequestSlot* slots,
                                     const TreeRow* trows, const int32_t* anc, Pools p, Dims d, const float* gvn_buf) {
  const int q = blockIdx.y;
  if (q >= th->n_req) return;
  const TreeReq tq = treqs[q];
  if (tq.n_certain <= 0) return;
  const int ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= d.HCH) return;
  const int rl = tq.first + tq.n_certain - 1;
  const Row last = rows[rl];
  const TreeRow tr = trows[rl];
  float* ring = p.ple_hist + static_cast<int64_t>(slots[last.req].ple_slot) * 9 * d.HCH;
  const int C = last.pos + 1;
  for (int t = max(tr.base, C - 9); t < C; ++t) ring[static_cast<int64_t>(t % 9) * d.HCH + ch] = gvn_buf[static_cast<int64_t>(anc_at(anc, tr, t)) * d.HCH + ch];
}

// tree_ple_conv_kernel + tree_ple_ring_kernel in one launch (grid (HCH + 127) / 128 = 80 CTAs, 128 threads):
// each thread owns one channel ch across all rows r = 0 .. n_rows - 1 (reading committed ring) and then updates
// committed ring for each request's last certain row. Same arithmetic and contraction order as tree_ple_conv_kernel.
__global__ void __launch_bounds__(128) tree_ple_conv_ring_kernel(const WindowHeader* hdr, const TreeHdr* th, const TreeReq* treqs,
                                                                 const Row* rows, const RequestSlot* slots, const TreeRow* trows,
                                                                 const int32_t* anc, Pools p, const float* value, const float* nconv,
                                                                 const float* conv_w, int kernel, int ngram, Dims d,
                                                                 const float* gvn_buf, const float* sig_buf, float* hyper) {
  const int ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= d.HCH) return;
  const int s = ch / d.H, i = ch % d.H;
  const float nc = nconv[ch];
  const int span = (kernel - 1) * ngram;  // 9 history slots
  const int n_rows = hdr->n_rows;
  for (int r = 0; r < n_rows; ++r) {
    const Row row = rows[r];
    const TreeRow tr = trows[r];
    const RequestSlot rs = slots[row.req];
    float* hr = hyper + static_cast<int64_t>(r) * d.HCH + ch;
    const float vr_i = value[static_cast<int64_t>(r) * d.H + i];
    const float sig = sig_buf[r * d.HC + s];
    const float rv = sig_buf[(n_rows + r) * d.HC + s];
    const float* ring = p.ple_hist + static_cast<int64_t>(rs.ple_slot) * 9 * d.HCH;
    const int pos = row.pos;
    const float gv = sig * vr_i;
    const float gvn = gv * rv * nc;
    float acc = conv_w[ch * kernel + (kernel - 1)] * gvn;
    for (int k = 0; k < kernel - 1; ++k) {
      const int back = (kernel - 1 - k) * ngram;
      const int t = pos - back;
      const float hv = t >= 0 ? (t >= tr.base ? gvn_buf[static_cast<int64_t>(anc_at(anc, tr, t)) * d.HCH + ch]
                                              : ring[static_cast<int64_t>(t % span) * d.HCH + ch])
                              : 0.f;
      acc += conv_w[ch * kernel + k] * hv;
    }
    *hr += gv + kern::silu_f(acc);
  }
  for (int q = 0; q < th->n_req; ++q) {
    const TreeReq tq = treqs[q];
    if (tq.n_certain <= 0) continue;
    const int rl = tq.first + tq.n_certain - 1;
    const Row last = rows[rl];
    const TreeRow tr = trows[rl];
    float* ring = p.ple_hist + static_cast<int64_t>(slots[last.req].ple_slot) * 9 * d.HCH;
    const int C = last.pos + 1;
    for (int t = max(tr.base, C - 9); t < C; ++t)
      ring[static_cast<int64_t>(t % 9) * d.HCH + ch] = gvn_buf[static_cast<int64_t>(anc_at(anc, tr, t)) * d.HCH + ch];
  }
}

// ---- MoE plan with staging overflow and miss-aware pruning ----------------------------------------------------------
// ops.cuh moe_plan_kernel (adapted from Strata 8183c6b6 resident_plan_par, MIT (c) 2026 Niko1221 and the Strata contributors) for windows larger than S1's: at most `max_slots`
// missing experts get a staging slot and a pull descriptor; any further miss is read in place from pinned RAM through
// its mapped pointer (correct, slow; counted). Miss-aware pruning (deterministic candidates only):
// rows listed in `prune_order` (priority order) are checked one by one; a row whose new misses (experts neither
// resident nor already fetched for an earlier kept row) cost more than lambda x gain[row] bytes is pruned together with
// its subtree (rows [row, row + subtree[row]) in DFS order) for the rest of the window: its cells read a dummy blob and
// its results are ignored.
struct PlanStats {
  unsigned long long cells, misses, miss_bytes, windows, overflow, pruned_rows;
};
__global__ void __launch_bounds__(512) tree_moe_plan_kernel(const WindowHeader* hdr, const exec::RowGroup* groups, const TreeHdr* th,
                                                            const int32_t* prune_order, const float* gain, const int32_t* subtree,
                                                            int32_t* pruned, int layer, const int32_t* chosen,
                                                            const uint64_t* vram_ptr, const uint64_t* host_ptr, uint64_t staging,
                                                            uint64_t slot_bytes, int max_slots, uint32_t expert_bytes, float miss_us,
                                                            Dims d, uint64_t* cell_ptr, exec::WorkDesc* list,
                                                            exec::WorkList* list_hdr, PlanStats* stats) {
  __shared__ unsigned long long mask[512][exec::kMaskWords];
  __shared__ int slot_of[512];
  __shared__ int wsum[16];
  __shared__ unsigned int fetched[16];  // 512-bit set of experts already paid for (pruning pass)
  const int e = threadIdx.x, lane = e & 31, w = e >> 5;
  const int n_rows = hdr->n_rows, n_cells = n_rows * d.n_used;
  // pruning pass (one thread, rows in priority order; the window's rows are few)
  if (e < 16) fetched[e] = 0u;
  __syncthreads();
  if (e == 0 && th->prune_n > 0) {
    unsigned long long n_pruned = 0;
    // rows not in the pruning order (the root, certain rows) pay first
    for (int r = 0; r < n_rows; ++r) {
      bool listed = false;
      for (int k = 0; k < th->prune_n; ++k) listed |= prune_order[k] == r;
      if (listed || pruned[r]) continue;
      for (int k = 0; k < d.n_used; ++k) {
        const int ex = chosen[r * d.n_used + k];
        fetched[ex >> 5] |= 1u << (ex & 31);
      }
    }
    for (int k = 0; k < th->prune_n; ++k) {
      const int r = prune_order[k];
      if (r >= n_rows || pruned[r]) continue;
      float bytes = 0.f;
      for (int j = 0; j < d.n_used; ++j) {
        const int ex = chosen[r * d.n_used + j];
        bool dup = false;
        for (int j2 = 0; j2 < j; ++j2) dup |= chosen[r * d.n_used + j2] == ex;
        if (!dup && !(fetched[ex >> 5] & (1u << (ex & 31))) && vram_ptr[static_cast<int64_t>(layer) * d.n_expert + ex] == 0)
          bytes += static_cast<float>(expert_bytes);
      }
      if (bytes > th->prune_lambda_bytes * gain[r]) {
        for (int k2 = r; k2 < r + subtree[r] && k2 < n_rows; ++k2) {
          n_pruned += pruned[k2] ? 0 : 1;
          pruned[k2] = 1;
        }
      } else {
        for (int j = 0; j < d.n_used; ++j) {
          const int ex = chosen[r * d.n_used + j];
          fetched[ex >> 5] |= 1u << (ex & 31);
        }
      }
    }
    stats[layer].pruned_rows += n_pruned;
  }
  for (int k = 0; k < exec::kMaskWords; ++k) mask[e][k] = 0ull;
  __syncthreads();
  for (int c = e; c < n_cells; c += blockDim.x) {
    const int rr = c / d.n_used;
    if (pruned[rr]) continue;
    const int ex = chosen[c], g = kern::group_of(groups, hdr->n_groups, rr);
    atomicOr(&mask[ex][g >> 6], 1ull << (g & 63));
  }
  __syncthreads();
  bool used = false;
  if (e < d.n_expert)
    for (int k = 0; k < exec::kMaskWords; ++k) used |= mask[e][k] != 0ull;
  const uint64_t res = (e < d.n_expert) ? vram_ptr[static_cast<int64_t>(layer) * d.n_expert + e] : 0ull;
  const bool miss = (e < d.n_expert) && used && res == 0;
  const unsigned ball = __ballot_sync(0xffffffffu, miss);
  if (lane == 0) wsum[w] = __popc(ball);
  __syncthreads();
  int before = __popc(ball & ((1u << lane) - 1u));
  for (int k = 0; k < w; ++k) before += wsum[k];
  const bool staged = miss && before < max_slots;
  slot_of[e] = staged ? before : -1;
  if (staged) {
    exec::WorkDesc wd{};
    wd.kind = exec::WorkKind::ExpertFetch;
    wd.deadline = exec::Deadline::ThisLayer;
    wd.lane = exec::LaneId::LinkPull;
    wd.layer = static_cast<int16_t>(layer);
    wd.item = e;
    wd.chunk = 0;
    wd.n_chunks = 1;
    wd.value_us = miss_us;
    wd.lane_inst = 0;
    wd.epoch = hdr->epoch;
    wd.ticket = hdr->epoch;
    wd.take = hdr->epoch - 1u;
    wd.dst = static_cast<uint32_t>(before);
    wd.result = static_cast<uint32_t>(before);
    wd.rows_off = 0;
    wd.rows_n = 0;
    wd.route = static_cast<uint16_t>(layer);
    wd.ram_node = 0xff;
    for (int k = 0; k < exec::kMaskWords; ++k) wd.groups[k] = mask[e][k];
    list[before] = wd;
  }
  __syncthreads();
  // a valid blob for pruned rows' cells: the first cell of row 0 (the root / a certain row, never pruned)
  for (int c = e; c < n_cells; c += blockDim.x) {
    const int ex = chosen[c];
    const uint64_t rp = vram_ptr[static_cast<int64_t>(layer) * d.n_expert + ex];
    uint64_t ptr = rp;
    if (!rp) ptr = slot_of[ex] >= 0 ? staging + static_cast<uint64_t>(slot_of[ex]) * slot_bytes
                                    : host_ptr[static_cast<int64_t>(layer) * d.n_expert + ex];
    cell_ptr[c] = ptr;
  }
  __syncthreads();
  if (th->prune_n > 0) {
    const uint64_t dummy = cell_ptr[0];
    for (int c = e; c < n_cells; c += blockDim.x)
      if (pruned[c / d.n_used]) cell_ptr[c] = dummy;
  }
  if (e == 0) {
    int n_miss = 0;
    for (int k = 0; k < static_cast<int>(blockDim.x / 32); ++k) n_miss += wsum[k];
    const int n_staged = n_miss < max_slots ? n_miss : max_slots;
    list_hdr->n = static_cast<uint32_t>(n_staged);
    list_hdr->bytes = static_cast<uint32_t>(n_staged) * expert_bytes;
    list_hdr->epoch = hdr->epoch;
    stats[layer].cells += static_cast<unsigned long long>(n_cells);
    stats[layer].misses += static_cast<unsigned long long>(n_miss);
    stats[layer].miss_bytes += static_cast<unsigned long long>(n_miss) * expert_bytes;
    stats[layer].overflow += static_cast<unsigned long long>(n_miss - n_staged);
    stats[layer].windows += 1ull;
  }
}

// ---- commit (after acceptance) -----------------------------------------------------------------------------------------
// Commit table: per request, the accepted speculative path in order (scratch slots and positions).
struct CommitReq {
  int32_t req;      // request slot
  int32_t n;        // accepted speculative rows
  int32_t off;      // first entry in the CommitEntry table
  int32_t reserved;
};
struct CommitEntry {
  int32_t slot;     // scratch slot (= verify row index for the main window)
  int32_t pos;      // its position
};

// GDN replay: the committed state (post-chain) advanced through the accepted path with the stored k, v, a, b - the
// same expressions as the step kernel. grid (v_heads, vd / 32, n_req * n_gdn).
__global__ void __launch_bounds__(128) commit_gdn_kernel(int n_req, const CommitReq* creq, const CommitEntry* ce,
                                                         const RequestSlot* slots, Pools p, const float* const* A_by_layer,
                                                         const float* const* dt_by_layer, Dims d, Scratch sc) {
  __shared__ float sk[128];
  __shared__ float red[4][32];
  const int head = blockIdx.x, c0 = blockIdx.y * 32;
  const int q = blockIdx.z / p.n_gdn, gl = blockIdx.z % p.n_gdn;
  if (q >= n_req) return;
  const CommitReq cr = creq[q];
  if (cr.n <= 0) return;
  const int lc = threadIdx.x, rg = threadIdx.y, tid = rg * 32 + lc, col = c0 + lc;
  float* S = p.gdn_state + ((static_cast<int64_t>(slots[cr.req].state) * p.n_gdn + gl) * d.v_heads + head) * d.kd * d.vd;
  const int kh = head % d.k_heads;
  const int kv0 = d.k_heads * d.kd, nkv = d.conv_dim - kv0;
  const float* A = A_by_layer[gl];
  const float* dt_bias = dt_by_layer[gl];
  float s[32];
#pragma unroll
  for (int k = 0; k < 32; ++k) s[k] = kern::sld(&S[(rg * 32 + k) * d.vd + col]);
  for (int i = 0; i < cr.n; ++i) {
    const int slot = ce[cr.off + i].slot;
    const float* kvs = sc.gkv + sidx(gl, sc.n_slots, slot) * nkv;
    const float* ab = sc.gab + sidx(gl, sc.n_slots, slot) * 2 * d.v_heads;
    __syncthreads();
    sk[tid] = kvs[kh * d.kd + tid];
    __syncthreads();
    const float v = kvs[d.k_heads * d.kd + head * d.vd + col];
    const float beta = kern::sigmoid_f(ab[d.v_heads + head]);
    const float av = ab[head] + dt_bias[head];
    const float sp = av > 20.f ? av : log1pf(expf(av));
    const float decay = expf(A[head] * sp);
#pragma unroll
    for (int k = 0; k < 32; ++k) s[k] = s[k] * decay;
    float kv = 0.f;
#pragma unroll
    for (int k = 0; k < 32; ++k) kv = fmaf(s[k], sk[rg * 32 + k], kv);
    red[rg][lc] = kv;
    __syncthreads();
    const float kvc = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
    const float delta = (v - kvc) * beta;
#pragma unroll
    for (int k = 0; k < 32; ++k) s[k] = fmaf(sk[rg * 32 + k], delta, s[k]);
  }
#pragma unroll
  for (int k = 0; k < 32; ++k) kern::sst(&S[(rg * 32 + k) * d.vd + col], s[k]);
}

// conv history: the last three of (committed history, accepted path x). grid (conv_dim / 128, n_gdn, n_req)
__global__ void commit_conv_kernel(int n_req, const CommitReq* creq, const CommitEntry* ce, const RequestSlot* slots, Pools p, Dims d,
                                   Scratch sc) {
  const int q = blockIdx.z, gl = blockIdx.y;
  if (q >= n_req) return;
  const CommitReq cr = creq[q];
  if (cr.n <= 0) return;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= d.conv_dim) return;
  float* hist = p.gdn_conv + (static_cast<int64_t>(slots[cr.req].state) * p.n_gdn + gl) * 3 * d.conv_dim;
  float v[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int k = cr.n - 3 + j;  // index in the path; < 0 = from the old history
    v[j] = k >= 0 ? sc.gx[sidx(gl, sc.n_slots, ce[cr.off + k].slot) * d.conv_dim + c] : hist[(3 + k) * d.conv_dim + c];
  }
#pragma unroll
  for (int j = 0; j < 3; ++j) hist[j * d.conv_dim + c] = v[j];
}

// KV pages, pooled keys and the raw-key ring of the accepted path. grid (n_qsa, n_req), 256 threads.
template <KvMode KM = kDefaultKvMode>
__global__ void __launch_bounds__(256) commit_qsa_kernel(int n_req, const CommitReq* creq, const CommitEntry* ce,
                                                         const RequestSlot* slots, Pools p, Dims d, Scratch sc) {
  const int ql = blockIdx.x, q = blockIdx.y;
  if (q >= n_req) return;
  const CommitReq cr = creq[q];
  const RequestSlot rs = slots[cr.req];
  const int i = threadIdx.x;
  using KT = typename KvTypes<KM>::k_t;
  using VT = typename KvTypes<KM>::v_t;
  for (int k = 0; k < cr.n; ++k) {
    const CommitEntry en = ce[cr.off + k];
    const int pos = en.pos;
    const int page_id = kern::page_of(p.block_table[rs.kv_table + ql * d.max_pages + pos / d.page]);
    for (int j = 0; j < d.kv_heads; ++j) {
      bool is_ram = false;
      const int64_t dst = kern::kv_index_tier(d, p, ql, page_id, pos % d.page, j, is_ram);
      const int64_t src = (sidx(ql, sc.n_slots, en.slot) * d.kv_heads + j) * d.hd;
      if constexpr (KvTypes<KM>::k_is_q4) {
        for (int e = i; e < (d.hd >> 1); e += blockDim.x) {
          p.k_tier_as<uint8_t>(is_ram)[(dst >> 1) + e] = sc.k_as<const uint8_t>()[(src >> 1) + e];
        }
        for (int e = i; e < (d.hd >> 4); e += blockDim.x) {
          p.k_scale_u8_tier(is_ram)[(dst >> 4) + e] = sc.k_scale_u8()[(src >> 4) + e];
        }
        if (uint32_t* qjl_dst = p.k_qjl_tier(is_ram); qjl_dst && sc.k_qjl) {
          for (int e = i; e < static_cast<int>(kKvQjlWordsPerHead); e += blockDim.x) {
            qjl_dst[(dst >> 8) * static_cast<int64_t>(kKvQjlWordsPerHead) + e] =
                sc.k_qjl[(src >> 8) * static_cast<int64_t>(kKvQjlWordsPerHead) + e];
          }
        }
      } else {
        for (int e = i; e < d.hd; e += blockDim.x) {
          p.k_tier_as<KT>(is_ram)[dst + e] = sc.k_as<const KT>()[src + e];
        }
        if constexpr (KvTypes<KM>::k_is_int8) {
          for (int e = i; e < d.hd / kern::kKvQ8Group; e += blockDim.x) {
            p.k_scale_tier(is_ram)[(dst >> 6) + e] = sc.k_scale[(src >> 6) + e];
          }
        }
      }
      if constexpr (KvTypes<KM>::v_is_q4) {
        for (int e = i; e < (d.hd >> 1); e += blockDim.x) {
          p.v_tier_as<uint8_t>(is_ram)[(dst >> 1) + e] = sc.v_as<const uint8_t>()[(src >> 1) + e];
        }
        for (int e = i; e < (d.hd >> 4); e += blockDim.x) {
          p.v_scale_u8_tier(is_ram)[(dst >> 4) + e] = sc.v_scale_u8()[(src >> 4) + e];
        }
      } else {
        for (int e = i; e < d.hd; e += blockDim.x) {
          p.v_tier_as<VT>(is_ram)[dst + e] = sc.v_as<const VT>()[src + e];
        }
        if constexpr (KvTypes<KM>::v_is_int8) {
          for (int e = i; e < d.hd / kern::kKvQ8Group; e += blockDim.x) {
            p.v_scale_tier(is_ram)[(dst >> 6) + e] = sc.v_scale[(src >> 6) + e];
          }
        }
      }
    }
    if (pos % d.ix_ratio == d.ix_ratio - 1) {
      const int start = pos - (d.ix_ratio - 1);
      const int blk = pos / d.ix_ratio, per_page = d.page / d.ix_ratio;
      const int pid = kern::page_of(p.block_table[rs.kv_table + ql * d.max_pages + start / d.page]);
      for (int e = i; e < d.ix_dim; e += blockDim.x)
        p.pooled[((static_cast<int64_t>(ql) * p.n_pages_total + pid) * per_page + blk % per_page) * d.ix_dim + e] =
            sc.pooled[sidx(ql, sc.n_slots, en.slot) * d.ix_dim + e];
    }
  }
  float* ring = p.raw_keys + (static_cast<int64_t>(rs.state) * p.n_qsa + ql) * 4 * d.ix_dim;
  for (int k = max(0, cr.n - 4); k < cr.n; ++k) {
    const CommitEntry en = ce[cr.off + k];
    for (int e = i; e < d.ix_dim; e += blockDim.x) ring[(en.pos % 4) * d.ix_dim + e] = sc.rk[sidx(ql, sc.n_slots, en.slot) * d.ix_dim + e];
  }
}

inline void launch_commit_qsa(dim3 grid, cudaStream_t st, int n_req, const CommitReq* creq, const CommitEntry* ce,
                              const RequestSlot* slots, Pools p, Dims d, Scratch sc) {
  switch (p.kv_mode) {
    case KvMode::F16:
      commit_qsa_kernel<KvMode::F16><<<grid, 256, 0, st>>>(n_req, creq, ce, slots, p, d, sc);
      return;
    case KvMode::K32V16:
      commit_qsa_kernel<KvMode::K32V16><<<grid, 256, 0, st>>>(n_req, creq, ce, slots, p, d, sc);
      return;
    case KvMode::F32:
      commit_qsa_kernel<KvMode::F32><<<grid, 256, 0, st>>>(n_req, creq, ce, slots, p, d, sc);
      return;
    case KvMode::Int8:
      commit_qsa_kernel<KvMode::Int8><<<grid, 256, 0, st>>>(n_req, creq, ce, slots, p, d, sc);
      return;
    case KvMode::Q4:
      commit_qsa_kernel<KvMode::Q4><<<grid, 256, 0, st>>>(n_req, creq, ce, slots, p, d, sc);
      return;
    case KvMode::K16V8:
      commit_qsa_kernel<KvMode::K16V8><<<grid, 256, 0, st>>>(n_req, creq, ce, slots, p, d, sc);
      return;
    case KvMode::K8V4:
      commit_qsa_kernel<KvMode::K8V4><<<grid, 256, 0, st>>>(n_req, creq, ce, slots, p, d, sc);
      return;
  }
}

// PLE ring: the accepted path's last nine gvn. grid (HCH / 256, n_req)
__global__ void commit_ple_kernel(int n_req, const CommitReq* creq, const CommitEntry* ce, const RequestSlot* slots, Pools p, Dims d,
                                  Scratch sc) {
  const int q = blockIdx.y;
  if (q >= n_req) return;
  const CommitReq cr = creq[q];
  const int ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= d.HCH) return;
  float* ring = p.ple_hist + static_cast<int64_t>(slots[cr.req].ple_slot) * 9 * d.HCH;
  for (int k = max(0, cr.n - 9); k < cr.n; ++k) {
    const CommitEntry en = ce[cr.off + k];
    ring[static_cast<int64_t>(en.pos % 9) * d.HCH + ch] = sc.gvn[static_cast<int64_t>(en.slot) * d.HCH + ch];
  }
}

// [TG-2] Fused single-GPU commit_conv + commit_ple + d_pend HCH copy in one kernel launch (FP32 or FP16 gx scratch).
__global__ void __launch_bounds__(256) commit_conv_ple_pend_kernel(
    int n_req, const CommitReq* creq, const CommitEntry* ce, const RequestSlot* slots, Pools p, Dims d, Scratch sc,
    float* d_pend, const float* hyper, int pend_stride, const __half* __restrict__ gx_f16 = nullptr) {
  const int q = blockIdx.z;
  if (q >= n_req) return;
  const CommitReq cr = creq[q];
  const int by = blockIdx.y;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (by < p.n_gdn) {
    if (cr.n <= 0 || idx >= d.conv_dim) return;
    float* hist = p.gdn_conv + (static_cast<int64_t>(slots[cr.req].state) * p.n_gdn + by) * 3 * d.conv_dim;
    float v[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int k = cr.n - 3 + j;
      if (k >= 0) {
        const int64_t off = sidx(by, sc.n_slots, ce[cr.off + k].slot) * d.conv_dim + idx;
        v[j] = gx_f16 ? __half2float(gx_f16[off]) : sc.gx[off];
      } else {
        v[j] = hist[(3 + k) * d.conv_dim + idx];
      }
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) hist[j * d.conv_dim + idx] = v[j];
  } else if (by == p.n_gdn) {
    if (idx >= d.HCH) return;
    float* ring = p.ple_hist + static_cast<int64_t>(slots[cr.req].ple_slot) * 9 * d.HCH;
    for (int k = max(0, cr.n - 9); k < cr.n; ++k) {
      const CommitEntry en = ce[cr.off + k];
      ring[static_cast<int64_t>(en.pos % 9) * d.HCH + idx] = sc.gvn[static_cast<int64_t>(en.slot) * d.HCH + idx];
    }
  } else if (d_pend && hyper) {
    const int k = by - (p.n_gdn + 1);
    if (k > cr.n || k >= pend_stride || idx >= d.HCH) return;
    const int src_row = (k == 0) ? cr.reserved : ce[cr.off + k - 1].slot;
    if (src_row < 0) return;
    d_pend[(static_cast<int64_t>(cr.req) * pend_stride + k) * d.HCH + idx] =
        hyper[static_cast<int64_t>(src_row) * d.HCH + idx];
  }
}

// ---- small helpers -------------------------------------------------------------------------------------------------
// rows of `src` gathered by a per-row pointer table (HC streams for the MTP input, n floats per row)
__global__ void gather_rows_kernel(const WindowHeader* hdr, const float* const* src, int n, float* dst) {
  const int r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    dst[static_cast<int64_t>(r) * n + i] = src[r][i];
}

// overwrite every global logit before scattering the selected head rows. Separate stream-ordered kernels avoid
// a fill/scatter race; every consumer (top-k, host sampler, device q') sees the same global-vocabulary logits.
__global__ void draft_vocab_clear_kernel(const WindowHeader* hdr, float* logits, int vocab) {
  const int r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab; i += gridDim.x * blockDim.x)
    logits[static_cast<int64_t>(r) * vocab + i] = -INFINITY;
}
__global__ void draft_vocab_scatter_kernel(const WindowHeader* hdr, const float* compact, const int32_t* ids,
                                         int selected, int vocab, float* logits) {
  const int r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < selected; i += gridDim.x * blockDim.x)
    logits[static_cast<int64_t>(r) * vocab + ids[i]] = compact[static_cast<int64_t>(r) * selected + i];
}

// Top-k of softmax(z / T) per row for the deterministic drafting rule (z = drafter logits): one CTA per row, block max
// and sum, then k rounds of block argmax. probs are float (ordering + path q for best-first; correctness never depends
// on them: deterministic candidates are verified exactly).
__global__ void __launch_bounds__(1024) topk_softmax_kernel(const WindowHeader* hdr, const float* logits, int vocab, float inv_t, int k,
                                                            int32_t* out_tok, float* out_p) {
  __shared__ float fsh[32];
  __shared__ int ish[32];
  const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, nw = blockDim.x >> 5;
  if (r >= hdr->n_rows) return;
  const float* z = logits + static_cast<int64_t>(r) * vocab;
  float m = -INFINITY;
  for (int i = tid; i < vocab; i += blockDim.x) {
    const float sc = z[i] * inv_t;
    if (isfinite(sc)) m = fmaxf(m, sc);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if (lane == 0) fsh[w] = m;
  __syncthreads();
  m = lane < nw ? fsh[lane] : -INFINITY;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  __syncthreads();
  const bool m_fin = isfinite(m);
  float s = 0.f;
  if (m_fin) {
    for (int i = tid; i < vocab; i += blockDim.x) {
      const float sc = z[i] * inv_t;
      if (isfinite(sc)) s += expf(sc - m);
    }
  }
  s = kern::block_sum(s, fsh);
  float prev_v = INFINITY;
  int prev_i = -1;
  for (int kk = 0; kk < k; ++kk) {
    // next best (value, id) strictly after (prev_v, prev_i) in (value desc, id asc) order
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = tid; i < vocab; i += blockDim.x) {
      const float v = z[i];
      const bool after = v < prev_v || (v == prev_v && i > prev_i);
      if (after && (v > bv || (v == bv && i < bi))) bv = v, bi = i;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    __syncthreads();
    if (lane == 0) fsh[w] = bv, ish[w] = bi;
    __syncthreads();
    bv = lane < nw ? fsh[lane] : -INFINITY;
    bi = lane < nw ? ish[lane] : 0x7fffffff;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if (tid == 0) {
      const bool valid = (bi >= 0 && bi < vocab);
      out_tok[r * k + kk] = valid ? bi : min(kk, vocab - 1);
      const float bv_s = bv * inv_t;
      const float p_val = (valid && m_fin && isfinite(bv_s) && isfinite(s) && s > 0.f) ? (expf(bv_s - m) / s) : 0.f;
      out_p[r * k + kk] = isfinite(p_val) ? p_val : 0.f;
    }
    prev_v = bv;
    prev_i = bi;
    __syncthreads();
  }
}

// Sliced top-k: the same top-k softmax over P vocabulary slices per row (topk_part_kernel, grid (P, R)) and a merge
// (topk_merge_kernel, grid R), in place of one block per row reading the whole row k + 2 times (~190 us at k = 1 over
// the 248,320 entries). Same order (value desc, id asc), and every top-k entry is in its slice's top-k: the
// same tokens. p = exp(v / T - M) / S with S summed slice by slice: a few ulps from topk_softmax_kernel.
constexpr int kTopkPartK = 16;
struct TopkPart {
  float m, s;
  float v[kTopkPartK];
  int32_t i[kTopkPartK];
};
__device__ __forceinline__ float topk_block_max(float m, float* fsh) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  __syncthreads();
  if (lane == 0) fsh[w] = m;
  __syncthreads();
  m = lane < nw ? fsh[lane] : -INFINITY;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  return m;  // every thread gets the maximum
}
// the block's best (value desc, id asc) into every thread, as topk_softmax_kernel's selection step
__device__ __forceinline__ void topk_block_best(float& bv, int& bi, float* fsh, int* ish) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
  }
  __syncthreads();
  if (lane == 0) fsh[w] = bv, ish[w] = bi;
  __syncthreads();
  bv = lane < nw ? fsh[lane] : -INFINITY;
  bi = lane < nw ? ish[lane] : 0x7fffffff;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
  }
}
__global__ void __launch_bounds__(256) topk_part_kernel(const WindowHeader* hdr, const float* logits, int vocab, float inv_t, int k,
                                                        TopkPart* part) {
  __shared__ float fsh[32];
  __shared__ int ish[32];
  const int r = blockIdx.y, P = gridDim.x, tid = threadIdx.x;
  if (r >= hdr->n_rows) return;
  const int per = (vocab + P - 1) / P, lo = blockIdx.x * per, hi = min(vocab, lo + per);
  const float* z = logits + static_cast<int64_t>(r) * vocab;
  float m = -INFINITY;
  for (int i = lo + tid; i < hi; i += blockDim.x) {
    const float sc = z[i] * inv_t;
    if (isfinite(sc)) m = fmaxf(m, sc);
  }
  m = topk_block_max(m, fsh);
  const bool m_fin = isfinite(m);
  float s = 0.f;
  if (m_fin) {  // a slice of cleared/non-finite entries only (reduced draft vocabulary) adds nothing
    for (int i = lo + tid; i < hi; i += blockDim.x) {
      const float sc = z[i] * inv_t;
      if (isfinite(sc)) s += expf(sc - m);
    }
  }
  s = kern::block_sum(s, fsh);
  TopkPart& o = part[static_cast<int64_t>(r) * P + blockIdx.x];
  if (tid == 0) o.m = m, o.s = s;
  float prev_v = INFINITY;
  int prev_i = -1;
  for (int kk = 0; kk < k; ++kk) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = lo + tid; i < hi; i += blockDim.x) {
      const float v = z[i];
      const bool after = v < prev_v || (v == prev_v && i > prev_i);
      if (after && (v > bv || (v == bv && i < bi))) bv = v, bi = i;
    }
    topk_block_best(bv, bi, fsh, ish);
    if (tid == 0) o.v[kk] = bv, o.i[kk] = bi;
    prev_v = bv;
    prev_i = bi;
    __syncthreads();
  }
}
__global__ void __launch_bounds__(256) topk_merge_kernel(const WindowHeader* hdr, const TopkPart* part, int P, float inv_t, int k,
                                                         int32_t* out_tok, float* out_p) {
  __shared__ float fsh[32];
  __shared__ int ish[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  if (r >= hdr->n_rows) return;
  const TopkPart* q = part + static_cast<int64_t>(r) * P;
  float M = -INFINITY;
  for (int b = tid; b < P; b += blockDim.x) {
    const float qm = q[b].m;
    if (!isnan(qm)) M = fmaxf(M, qm);
  }
  M = topk_block_max(M, fsh);
  float S = 0.f;
  for (int b = tid; b < P; b += blockDim.x)
    if (isfinite(M) && isfinite(q[b].m) && isfinite(q[b].s)) S += q[b].s * expf(q[b].m - M);
  S = kern::block_sum(S, fsh);
  float prev_v = INFINITY;
  int prev_i = -1;
  for (int kk = 0; kk < k; ++kk) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int c = tid; c < P * k; c += blockDim.x) {
      const float v = q[c / k].v[c % k];
      const int i = q[c / k].i[c % k];
      const bool after = v < prev_v || (v == prev_v && i > prev_i);
      if (after && (v > bv || (v == bv && i < bi))) bv = v, bi = i;
    }
    topk_block_best(bv, bi, fsh, ish);
    if (tid == 0) {
      const bool valid = (bi >= 0 && bi < 0x7fffffff);
      out_tok[r * k + kk] = valid ? bi : 0;
      const float bv_s = bv * inv_t;
      const float p_val = (valid && isfinite(M) && isfinite(bv_s) && isfinite(S) && S > 0.f)
                              ? (expf(bv_s - M) / S)
                              : 0.f;
      out_p[r * k + kk] = isfinite(p_val) ? p_val : 0.f;
    }
    prev_v = bv;
    prev_i = bi;
    __syncthreads();
  }
}

// rows' streams kept per drafted node (oslot[r] >= 0): the input of that node's children in the next MTP pass
__global__ void store_multi_kernel(const WindowHeader* hdr, const int32_t* oslot, const float* src, int n, float* dst) {
  const int r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  const int s = oslot[r];
  if (s < 0) return;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    dst[static_cast<int64_t>(s) * n + i] = src[static_cast<int64_t>(r) * n + i];
}

// RMSNorm of n values (x * rr * w) by one CTA with the loop of the original kernels - thread i sums x[i]^2, x[i + bd]^2, ...
// in that order, then block_sum - with the thread's loads issued 8 at a time before the chain (the
// strided loop paid one L2 round trip per element, 23 us for n = 10,240; a 40-wide unroll paid instruction fetch instead).
__device__ __forceinline__ void norm_rows_reg(const float* x, int n, const float* w, float eps, float* y, float* sh) {
  constexpr int V = 8;
  const int tid = threadIdx.x, bd = blockDim.x;
  float ss = 0.f;
  for (int i0 = tid; i0 < n; i0 += V * bd) {
    float xv[V];
#pragma unroll
    for (int u = 0; u < V; ++u) xv[u] = i0 + u * bd < n ? x[i0 + u * bd] : 0.f;
#pragma unroll
    for (int u = 0; u < V; ++u)
      if (i0 + u * bd < n) ss = fmaf(xv[u], xv[u], ss);
  }
  ss = kern::block_sum(ss, sh);
  const float rr = 1.f / sqrtf(ss / static_cast<float>(n) + eps);
  for (int i0 = tid; i0 < n; i0 += V * bd) {
    float xv[V], wv[V];
#pragma unroll
    for (int u = 0; u < V; ++u) {
      const int i = i0 + u * bd;
      xv[u] = i < n ? x[i] : 0.f;
      wv[u] = i < n ? w[i] : 0.f;
    }
#pragma unroll
    for (int u = 0; u < V; ++u)
      if (i0 + u * bd < n) y[i0 + u * bd] = xv[u] * rr * wv[u];
  }
}

// MTP input: the hidden streams normalised (joint over all HC x H, or per stream) - Gemma RMSNorm with 1 + w weights
// already folded, as ops.cuh hc_norm_kernel. grid (HC, R) for per-stream, (1, R) for joint.
__global__ void __launch_bounds__(256) mtp_hnorm_kernel(const WindowHeader* hdr, const float* hidden, const float* w, Dims d, int joint,
                                                        float* out) {
  __shared__ float sh[32];
  const int s = blockIdx.x, r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  const int n = joint ? d.HCH : d.H;
  const float* x = hidden + static_cast<int64_t>(r) * d.HCH + (joint ? 0 : s * d.H);
  float* y = out + static_cast<int64_t>(r) * d.HCH + (joint ? 0 : s * d.H);
  const float* ww = w + (joint ? 0 : s * d.H);
  norm_rows_reg(x, n, ww, d.eps, y, sh);
}
// e = RMSNorm(embedding) (one row of H)
__global__ void __launch_bounds__(256) mtp_enorm_kernel(const WindowHeader* hdr, const float* emb, const float* w, Dims d, float* out) {
  __shared__ float sh[32];
  const int r = blockIdx.x;
  if (r >= hdr->n_rows) return;
  const float* x = emb + static_cast<int64_t>(r) * d.HCH;  // embed_kernel writes HC copies; stream 0 is the embedding
  norm_rows_reg(x, d.H, w, d.eps, out + static_cast<int64_t>(r) * d.H, sh);
}
// (SpecConfig::mtp_in_fuse): embed_kernel + mtp_enorm_kernel in one CTA a row - the row dequantised into shared
// memory as embed_kernel does, then norm_rows_reg over it with mtp_enorm_kernel's 256 threads (same values, same order).
// The HC copies embed_kernel writes are skipped: in the MTP pass only the norm reads them. Needs d.H <= kern::kEmbedSmem.
__global__ void __launch_bounds__(256) mtp_embed_norm_kernel(const WindowHeader* hdr, int type, const uint8_t* raw, int64_t raw_stride,
                                                             const float* w, Dims d, float* out) {
  __shared__ float ys[kern::kEmbedSmem];
  __shared__ float sh[32];
  const int r = blockIdx.x;
  if (r >= hdr->n_rows) return;
  for (int g = threadIdx.x; g < d.H / 32; g += blockDim.x) {
    float y[32];
    kern::deq32_rt(type, raw + r * raw_stride, g, y);
#pragma unroll
    for (int j = 0; j < 32; ++j) ys[32 * g + j] = y[j];
  }
  __syncthreads();
  norm_rows_reg(ys, d.H, w, d.eps, out + static_cast<int64_t>(r) * d.H, sh);
}
// gather_rows_kernel + mtp_hnorm_kernel in one - each (stream, row) CTA norms straight from the row's source table
// entry (the values gather_rows_kernel copies) with mtp_hnorm_kernel's threads and order; m_hidden is not written.
__global__ void __launch_bounds__(256) mtp_gather_hnorm_kernel(const WindowHeader* hdr, const float* const* src, const float* w, Dims d,
                                                               int joint, float* out) {
  __shared__ float sh[32];
  const int s = blockIdx.x, r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  const int n = joint ? d.HCH : d.H;
  const float* x = src[r] + (joint ? 0 : s * d.H);
  float* y = out + static_cast<int64_t>(r) * d.HCH + (joint ? 0 : s * d.H);
  const float* ww = w + (joint ? 0 : s * d.H);
  norm_rows_reg(x, n, ww, d.eps, y, sh);
}
// hyper_s = hf_s + e for every stream (hf = fc_hidden output laid out [R][HC][H], e = fc_embedding output [R][H])
__global__ void mtp_combine_kernel(const WindowHeader* hdr, const float* hf, const float* e, Dims d, float* hyper) {
  const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= hdr->n_rows || i >= d.H) return;
  const float ev = e[static_cast<int64_t>(r) * d.H + i];
  for (int s = 0; s < d.HC; ++s) hyper[static_cast<int64_t>(r) * d.HCH + s * d.H + i] = hf[static_cast<int64_t>(r) * d.HCH + s * d.H + i] + ev;
}
// all experts resident: cell (row, k) -> base + chosen * blob
__global__ void mtp_cells_kernel(const WindowHeader* hdr, const int32_t* chosen, uint64_t base, uint64_t blob, Dims d, uint64_t* cell_ptr) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= hdr->n_rows * d.n_used) return;
  cell_ptr[c] = base + static_cast<uint64_t>(chosen[c]) * blob;
}

__global__ void mtp_cells_ep_kernel(const WindowHeader* hdr, const int32_t* chosen, uint64_t base, uint64_t blob,
                                    int ep_lo, int ep_hi, Dims d, uint64_t* cell_ptr) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= hdr->n_rows * d.n_used) return;
  const int e = chosen[c];
  cell_ptr[c] = (e >= ep_lo && e < ep_hi) ? (base + static_cast<uint64_t>(e - ep_lo) * blob) : 0ull;
}

// SpecConfig::mtp_resident: K of the MTP layer's experts in VRAM slots, all of them in mapped host memory. One CTA per
// pass: the pass's needed experts touch their slots; each missing one (ascending id) takes the least recently used slot no
// row of this pass needs (ties: lowest slot), its old expert leaves; the pull list goes to mtp_pull_kernel; cell_ptr as
// mtp_cells_kernel with the slot in place of the expert. Same bytes in the slot: the expert kernels' bits are unchanged.
struct MtpLru {
  int32_t* slot_of;     // [n_expert] slot or -1
  int32_t* slot_exp;    // [K] expert or -1
  uint32_t* slot_tick;  // [K] the pass that last needed it
  uint32_t* tick;       // [1] passes so far
  int32_t* pull_n;      // [1] this pass's pulls
  int32_t* pull;        // [2 * kMtpMaxPull] (expert, slot)
  uint8_t* host_chunks[8];  // 64 experts per chunk (<= 155 MB each, WDDM-safe)
  int K;
};
inline constexpr int kMtpMaxPull = 512;  // >= n_expert (checked by the caller): every miss of a pass fits

// skip (SpecConfig::mtp_miss_skip): this pass's missing experts read the first slot no pull of this pass refills
// (the pulls run beside the expert kernels) with weight 0, and the row's other
// weights are rescaled to the row's sum (rows without a miss are not touched); the pulls still fill the LRU's choice.
__global__ void __launch_bounds__(512) mtp_lru_plan_kernel(const WindowHeader* hdr, const int32_t* chosen, Dims d, MtpLru s,
                                                           uint64_t slots, uint64_t blob, uint64_t* cell_ptr, float* wts, int skip) {
  __shared__ uint8_t need[kMtpMaxPull];
  __shared__ uint8_t missed[kMtpMaxPull], vict[kMtpMaxPull];
  __shared__ int fb;
  __shared__ int miss[kMtpMaxPull];
  __shared__ int n_miss;
  __shared__ unsigned long long best;
  const int tid = threadIdx.x, n = hdr->n_rows * d.n_used;
  const uint32_t t = *s.tick + 1;
  for (int e = tid; e < d.n_expert; e += blockDim.x) need[e] = 0;
  if (tid == 0) n_miss = 0;
  __syncthreads();
  for (int c = tid; c < n; c += blockDim.x) need[chosen[c]] = 1;
  __syncthreads();
  // one thread per expert (blockDim 512 >= n_expert, checked by the caller): resident ones touch their slot, missing ones
  // are compacted in ascending id order (warp ballots + warp offsets): one order for every run
  __shared__ int wcnt[16];
  const int lane = tid & 31, w = tid >> 5;
  const int slot = tid < d.n_expert ? s.slot_of[tid] : -1;
  const bool m = tid < d.n_expert && need[tid] && slot < 0;
  if (tid < d.n_expert) missed[tid] = m;
  for (int k = tid; k < s.K; k += blockDim.x) vict[k] = 0;
  if (tid < d.n_expert && need[tid] && slot >= 0) s.slot_tick[slot] = t;
  const unsigned b = __ballot_sync(0xffffffffu, m);
  if (lane == 0) wcnt[w] = __popc(b);
  __syncthreads();
  if (m) {
    int off = 0;
    for (int i = 0; i < w; ++i) off += wcnt[i];
    miss[off + __popc(b & ((1u << lane) - 1u))] = tid;
  }
  if (tid == 0) {
    int c = 0;
    for (int i = 0; i < 16; ++i) c += wcnt[i];
    n_miss = c;
  }
  __syncthreads();
  for (int i = 0; i < n_miss; ++i) {
    if (tid == 0) best = ~0ull;
    __syncthreads();
    unsigned long long key = ~0ull;  // (tick, slot): least recently used first, then the lowest slot
    for (int k = tid; k < s.K; k += blockDim.x)
      if (s.slot_tick[k] != t) key = min(key, (static_cast<unsigned long long>(s.slot_tick[k]) << 32) | static_cast<unsigned>(k));
    atomicMin(&best, key);
    __syncthreads();
    if (tid == 0) {
      const int k = static_cast<int>(best & 0xffffffffu), e = miss[i];
      const int old = s.slot_exp[k];
      if (old >= 0) s.slot_of[old] = -1;
      s.slot_exp[k] = e;
      s.slot_of[e] = k;
      s.slot_tick[k] = t;
      vict[k] = 1;
      s.pull[2 * i] = e;
      s.pull[2 * i + 1] = k;
    }
    __syncthreads();
  }
  if (tid == 0) {
    *s.pull_n = n_miss;
    *s.tick = t;
  }
  if (!skip) {
    for (int c = tid; c < n; c += blockDim.x) cell_ptr[c] = slots + static_cast<uint64_t>(s.slot_of[chosen[c]]) * blob;
    return;
  }
  if (tid == 0) {
    int f = 0;
    while (f + 1 < s.K && vict[f]) ++f;
    fb = f;
  }
  __syncthreads();
  for (int c = tid; c < n; c += blockDim.x)
    cell_ptr[c] = slots + static_cast<uint64_t>(missed[chosen[c]] ? fb : s.slot_of[chosen[c]]) * blob;
  if (tid < hdr->n_rows) {  // the row's weights: missing ones 0, the others times (row sum / kept sum)
    float* wr = wts + static_cast<int64_t>(tid) * d.n_used;
    const int32_t* cr = chosen + static_cast<int64_t>(tid) * d.n_used;
    float all = 0.f, kept = 0.f;
    bool any = false;
    for (int k = 0; k < d.n_used; ++k) {
      all += wr[k];
      if (missed[cr[k]]) any = true;
      else kept += wr[k];
    }
    if (any)
      for (int k = 0; k < d.n_used; ++k) wr[k] = missed[cr[k]] ? 0.f : (kept > 0.f ? wr[k] * (all / kept) : wr[k]);
  }
}

// copies the pass's pulled experts (whole blobs) from mapped host memory into their slots, 16 B per thread per step
__global__ void mtp_pull_kernel(MtpLru s, const uint8_t* host, uint8_t* slots, uint64_t blob) {
  const int n = *s.pull_n;
  if (n == 0) return;
  const uint64_t v = blob / 16;
  const uint64_t total = static_cast<uint64_t>(n) * v, stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const uint64_t j = i / v, o = i % v;
    const uint64_t e = static_cast<uint64_t>(s.pull[2 * j]), k = static_cast<uint64_t>(s.pull[2 * j + 1]);
    const uint8_t* src = s.host_chunks[e >> 6] ? (s.host_chunks[e >> 6] + (e & 63ull) * blob) : (host + e * blob);
    reinterpret_cast<int4*>(slots + k * blob)[o] = reinterpret_cast<const int4*>(src)[o];
  }
}

// PPH draft head (SpecConfig::draft_pph): a rank-r preview z~ = A (P h) of the draft-vocabulary logits (A, P from
// the .vxpph file, two plain GEMVs before these kernels), its top kPphM candidates re-scored exactly with the main
// model's Q6_K head rows, and q = exp(z - m) / (sum over the candidates of exp(z - m) + the preview's sum over the rest).
// Deterministic: fixed slices, fixed reduction trees, ties by the lower draft-vocabulary index.
inline constexpr int kPphSlices = 64;    // CTAs a row in the slice pass (each <= 1,024 preview entries: 256 threads x 4)
inline constexpr int kPphSliceTop = 16;  // candidates a slice keeps
inline constexpr int kPphM = 64;         // candidates re-scored exactly
inline constexpr int kPphPool = kPphSlices * kPphSliceTop;  // 1,024

// (value desc, index asc) ordering for the bitonic networks
__device__ __forceinline__ bool pph_before(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

// sorts n = 1,024 (value, index) pairs in shared memory, 256 threads, best first
__device__ __forceinline__ void pph_sort1024(float* v, int* ix) {
  for (int k = 2; k <= 1024; k <<= 1)
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int t = threadIdx.x; t < 512; t += blockDim.x) {
        const int i = 2 * t - (t & (j - 1)), p = i + j;  // pair (i, p) with i's bit j clear
        const bool up = (i & k) == 0;                      // this run sorts best-first
        const bool sw = up ? pph_before(v[p], ix[p], v[i], ix[i]) : pph_before(v[i], ix[i], v[p], ix[p]);
        if (sw) {
          const float tv = v[i]; v[i] = v[p]; v[p] = tv;
          const int ti = ix[i]; ix[i] = ix[p]; ix[p] = ti;
        }
      }
      __syncthreads();
    }
}

// fixed-order block sum of 256 values (warp tree, then warp 0 over the 8 warp sums)
__device__ __forceinline__ float pph_block_sum(float x, float* red) {
  x = kern::group_sum<32>(x);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = x;
  __syncthreads();
  float s = 0.f;
  if (threadIdx.x < 32) {
    s = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
    s = kern::group_sum<32>(s);
  }
  __syncthreads();
  return s;  // valid in thread 0
}

// warp-wide best (value desc, then index asc) of one (value, index) a lane; every lane gets the winner. The order is
// pph_before's, so with distinct indices the winner is unique.
__device__ __forceinline__ void pph_warp_best(float& v, int& i) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, i, o);
    if (pph_before(ov, oi, v, i)) v = ov, i = oi;
  }
}

// v3 (no sort): max and exp-sum as v2; the best kPphSliceTop by warp selection - warp w the best 16 of its 128 entries
// (4 a lane, registers), then warp 0 the best 16 of those 8 x 16 - best first, the order of v2's bitonic sort.
__global__ void __launch_bounds__(256) pph_slice_kernel(const WindowHeader* hdr, const float* zt, int V, float* smax, float* ssum,
                                                        float* cval, int32_t* cidx) {
  __shared__ float red[8], mx;
  __shared__ float wv[8][kPphSliceTop];
  __shared__ int wi[8][kPphSliceTop];
  const int s = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  if (r >= hdr->n_rows) return;
  const int L = (V + kPphSlices - 1) / kPphSlices, b = s * L, e = min(V, b + L);
  const float* z = zt + static_cast<int64_t>(r) * V;
  float a[4];
  int ai[4];
  float m = -INFINITY;
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int gi = b + tid * 4 + u;
    const float raw = gi < e ? z[gi] : -INFINITY;
    const bool ok_u = (gi < e) && isfinite(raw);
    a[u] = ok_u ? raw : -INFINITY;
    ai[u] = ok_u ? gi : 0x7fffffff;
    m = fmaxf(m, a[u]);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if (lane == 0) red[w] = m;
  __syncthreads();
  if (tid == 0) {
    float t = red[0];
    for (int k = 1; k < 8; ++k) t = fmaxf(t, red[k]);
    mx = t;
  }
  __syncthreads();
  const float M0 = mx;
  const bool m0_fin = isfinite(M0);
  float acc = 0.f;
#pragma unroll
  for (int u = 0; u < 4; ++u) acc += (m0_fin && isfinite(a[u])) ? expf(a[u] - M0) : 0.f;
  const float S0 = pph_block_sum(acc, red);
  // stage 1: each warp's best 16 (the taken entry becomes (-inf, max index), which no later round prefers to a real one)
  for (int k = 0; k < kPphSliceTop; ++k) {
    int bu = 0;
#pragma unroll
    for (int u = 1; u < 4; ++u)
      if (pph_before(a[u], ai[u], a[bu], ai[bu])) bu = u;
    float bv = a[bu];
    int bi = ai[bu];
    float tv = bv;
    int ti = bi;
    pph_warp_best(tv, ti);
    if (ti == bi && bi != 0x7fffffff) {
#pragma unroll
      for (int u = 0; u < 4; ++u)
        if (u == bu) a[u] = -INFINITY, ai[u] = 0x7fffffff;
    }
    if (lane == 0) wv[w][k] = tv, wi[w][k] = ti;
  }
  __syncthreads();
  const int64_t o = (static_cast<int64_t>(r) * kPphSlices + s);
  if (w == 0) {  // stage 2: the best 16 of the 8 x 16
#pragma unroll
    for (int u = 0; u < 4; ++u) a[u] = wv[(4 * lane + u) / kPphSliceTop][(4 * lane + u) % kPphSliceTop], ai[u] = wi[(4 * lane + u) / kPphSliceTop][(4 * lane + u) % kPphSliceTop];
    for (int k = 0; k < kPphSliceTop; ++k) {
      int bu = 0;
#pragma unroll
      for (int u = 1; u < 4; ++u)
        if (pph_before(a[u], ai[u], a[bu], ai[bu])) bu = u;
      float bv = a[bu];
      int bi = ai[bu];
      float tv = bv;
      int ti = bi;
      pph_warp_best(tv, ti);
      if (ti == bi && bi != 0x7fffffff) {
#pragma unroll
        for (int u = 0; u < 4; ++u)
          if (u == bu) a[u] = -INFINITY, ai[u] = 0x7fffffff;
      }
      if (lane == 0) cval[o * kPphSliceTop + k] = tv, cidx[o * kPphSliceTop + k] = ti;
    }
    if (lane == 0) smax[o] = M0, ssum[o] = S0;
  }
}

// one CTA (512 threads) a row: the best kPphM of the slices' candidates by a 64-way merge of their best-first lists (warp 0),
// their exact logits from the Q6_K head rows (row = vocab_ids[i]; x skewed in shared memory, 33 floats a 32-group, so the
// lane-per-group reads hit 32 banks), the mixed softmax with the tail correction exp(kappa |h_perp|^2) and the top K.
// Candidates, their order, the re-score sums and the tail sums are v2's (pph_final_ref_kernel): the same bits.
static_assert(kPphM == 64 && kPphSlices == 64, "pph_final_kernel: warp 0 takes two candidates and two slices a lane");
inline constexpr int kPphFinalThreads = 512;
__global__ void __launch_bounds__(kPphFinalThreads) pph_final_kernel(const WindowHeader* hdr, const float* smax, const float* ssum,
                                                                     const float* cval, const int32_t* cidx, const uint8_t* head,
                                                                     int64_t head_row_bytes, const int32_t* vocab_ids, const float* x,
                                                                     const float* g, int H, int rk, float kappa, int K, int32_t* out_tok,
                                                                     float* out_p, int head_type = -1) {
  __shared__ float pv[kPphPool];
  __shared__ int pi[kPphPool];
  __shared__ float xs[80 * 33];
  __shared__ float sv[kPphM], ex[kPphM];
  __shared__ int si[kPphM];
  __shared__ float red[kPphFinalThreads / 32], hperp;
  const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  if (r >= hdr->n_rows) return;
  const int64_t base = static_cast<int64_t>(r) * kPphSlices;
  for (int i = tid; i < kPphPool; i += blockDim.x) pv[i] = cval[base * kPphSliceTop + i], pi[i] = cidx[base * kPphSliceTop + i];
  float q2 = 0.f;
  for (int i = tid; i < H; i += blockDim.x) {
    const float v = x[static_cast<int64_t>(r) * H + i];
    xs[(i >> 5) * 33 + (i & 31)] = v;
    q2 = fmaf(v, v, q2);
  }
  for (int i = tid; i < rk; i += blockDim.x) {
    const float u = g[static_cast<int64_t>(r) * rk + i];
    q2 = fmaf(-u, u, q2);
  }
  q2 = pph_block_sum(q2, red);
  if (tid == 0) hperp = fmaxf(q2, 0.f);
  __syncthreads();
  if (w == 0) {  // 64-way merge: lane l holds the heads of slices l and l + 32
    int h0 = 0, h1 = 0;
    for (int k = 0; k < kPphM; ++k) {
      const float v0 = h0 < kPphSliceTop ? pv[lane * kPphSliceTop + h0] : -INFINITY;
      const int i0 = h0 < kPphSliceTop ? pi[lane * kPphSliceTop + h0] : 0x7fffffff;
      const float v1 = h1 < kPphSliceTop ? pv[(lane + 32) * kPphSliceTop + h1] : -INFINITY;
      const int i1 = h1 < kPphSliceTop ? pi[(lane + 32) * kPphSliceTop + h1] : 0x7fffffff;
      const bool second = pph_before(v1, i1, v0, i0);
      const float bv = second ? v1 : v0;
      const int bi = second ? i1 : i0;
      float tv = bv;
      int ti = bi;
      pph_warp_best(tv, ti);
      if (ti == bi && bi != 0x7fffffff) {
        if (second) ++h1;
        else ++h0;
      }
      if (lane == 0) sv[k] = tv, si[k] = ti;
    }
  }
  __syncthreads();
  // exact logits: warp w takes candidates w, w + 16, ...; lane l the 32-weight groups l, l + 32, l + 64 of the row (v2's sums)
  const int eff_type = head_type >= 0 ? head_type
                                      : (head_row_bytes == static_cast<int64_t>(H / 256) * 176 ? kern::T_Q5_K : kern::T_Q6_K);
  for (int c = w; c < kPphM; c += kPphFinalThreads / 32) {
    const bool valid_c = (si[c] >= 0 && si[c] < 0x7fffffff);
    const int safe_i = valid_c ? si[c] : 0;
    const uint8_t* row = head + static_cast<int64_t>(vocab_ids[safe_i]) * head_row_bytes;
    float acc = 0.f;
    for (int gr = lane; gr < H / 32; gr += 32) {
      float y[32];
      if (eff_type == kern::T_Q5_K)
        kern::deq32<kern::T_Q5_K>(row + static_cast<int64_t>(gr / 8) * 176, gr % 8, y);
      else if (eff_type == kern::T_Q6_K)
        kern::deq32<kern::T_Q6_K>(row + static_cast<int64_t>(gr / 8) * 210, gr % 8, y);
      else
        kern::deq32_rt(eff_type, row, gr, y);
      const float* xg = xs + gr * 33;
#pragma unroll
      for (int k = 0; k < 32; ++k) acc = fmaf(y[k], xg[k], acc);
    }
    acc = kern::group_sum<32>(acc);
    if (lane == 0) ex[c] = (valid_c && !isnan(acc)) ? acc : -INFINITY;
  }
  __syncthreads();
  if (w == 0) {  // warp 0: two candidates and two slices a lane, fixed-order shuffle sums (as v2)
    float m = fmaxf(fmaxf(ex[lane], ex[lane + 32]), fmaxf(smax[base + lane], smax[base + lane + 32]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const bool m_fin = isfinite(m);
    const auto safe_term = [&](float sum_v, float max_v) -> double {
      return (m_fin && isfinite(max_v) && isfinite(sum_v))
                 ? static_cast<double>(sum_v) * exp(static_cast<double>(max_v - m))
                 : 0.0;
    };
    const auto safe_exp = [&](float v) -> double {
      return (m_fin && isfinite(v)) ? exp(static_cast<double>(v - m)) : 0.0;
    };
    double rest = safe_term(ssum[base + lane], smax[base + lane]) +
                  safe_term(ssum[base + lane + 32], smax[base + lane + 32]);
    double cand = safe_exp(ex[lane]) + safe_exp(ex[lane + 32]);
    double pre = safe_exp(sv[lane]) + safe_exp(sv[lane + 32]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      rest += __shfl_xor_sync(0xffffffffu, rest, o);
      cand += __shfl_xor_sync(0xffffffffu, cand, o);
      pre += __shfl_xor_sync(0xffffffffu, pre, o);
    }
    const double fac = exp(static_cast<double>(kappa) * static_cast<double>(hperp));
    const float tot = static_cast<float>(cand + fmax(rest - pre, 0.0) * fac);
    // top K of the exact logits by rank (ties: lower draft-vocabulary index), K <= kPphM
    for (int c = lane; c < kPphM; c += 32) {
      int rank = 0;
      for (int c2 = 0; c2 < kPphM; ++c2) {
        rank += ex[c2] > ex[c] || (ex[c2] == ex[c] && (si[c2] < si[c] || (si[c2] == si[c] && c2 < c)));
      }
      if (rank < K) {
        const int safe_i = (si[c] >= 0 && si[c] < 0x7fffffff) ? si[c] : 0;
        out_tok[static_cast<int64_t>(r) * K + rank] = vocab_ids[safe_i];
        out_p[static_cast<int64_t>(r) * K + rank] =
            (m_fin && isfinite(ex[c]) && isfinite(tot) && tot > 0.f) ? (expf(ex[c] - m) / tot) : 0.f;
      }
    }
  }
}

#if defined(VX_PPH_REF)  // the v2 kernels (bitonic sorts), kernel harness only
__global__ void __launch_bounds__(256) pph_slice_ref_kernel(const WindowHeader* hdr, const float* zt, int V, float* smax, float* ssum,
                                                        float* cval, int32_t* cidx) {
  __shared__ float v[1024];
  __shared__ int ix[1024];
  __shared__ float red[8], mx;
  const int s = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
  if (r >= hdr->n_rows) return;
  const int L = (V + kPphSlices - 1) / kPphSlices, b = s * L, e = min(V, b + L);
  const float* z = zt + static_cast<int64_t>(r) * V;
  float m = -INFINITY;
  for (int u = 0; u < 4; ++u) {
    const int i = tid * 4 + u, gi = b + i;
    const float x = gi < e ? z[gi] : -INFINITY;
    v[i] = x;
    ix[i] = gi < e ? gi : 0x7fffffff;
    m = fmaxf(m, x);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((tid & 31) == 0) red[tid >> 5] = m;
  __syncthreads();
  if (tid == 0) {
    float t = red[0];
    for (int w = 1; w < 8; ++w) t = fmaxf(t, red[w]);
    mx = t;
  }
  __syncthreads();
  const float M0 = mx;
  float acc = 0.f;
  for (int u = 0; u < 4; ++u) acc += v[tid * 4 + u] == -INFINITY ? 0.f : expf(v[tid * 4 + u] - M0);
  const float S0 = pph_block_sum(acc, red);
  pph_sort1024(v, ix);
  const int64_t o = (static_cast<int64_t>(r) * kPphSlices + s);
  if (tid == 0) smax[o] = M0, ssum[o] = S0;
  if (tid < kPphSliceTop) cval[o * kPphSliceTop + tid] = v[tid], cidx[o * kPphSliceTop + tid] = ix[tid];
}

// one CTA a row: the best kPphM of the slices' candidates, their exact logits from the Q6_K head rows (row = vocab_ids[i]),
// the mixed softmax and the top K. The preview misses the row's part outside the basis (|h_perp|^2 = |x|^2 - |P x|^2),
// which spreads the tail logits: the tail mass is scaled by exp(kappa |h_perp|^2) (kappa fitted offline, pph_build.py).
static_assert(kPphM == 64 && kPphSlices == 64, "pph_final_kernel: warp 0 takes two candidates and two slices a lane");
__global__ void __launch_bounds__(256) pph_final_ref_kernel(const WindowHeader* hdr, const float* smax, const float* ssum, const float* cval,
                                                        const int32_t* cidx, const uint8_t* head, int64_t head_row_bytes,
                                                        const int32_t* vocab_ids, const float* x, const float* g, int H, int rk,
                                                        float kappa, int K, int32_t* out_tok, float* out_p) {
  __shared__ float v[1024];
  __shared__ int ix[1024];
  __shared__ float xs[2560];
  __shared__ float ex[kPphM];
  __shared__ float red[8], hperp;
  const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  if (r >= hdr->n_rows) return;
  const int64_t base = static_cast<int64_t>(r) * kPphSlices;
  for (int i = tid; i < kPphPool; i += blockDim.x) v[i] = cval[base * kPphSliceTop + i], ix[i] = cidx[base * kPphSliceTop + i];
  float q2 = 0.f;
  for (int i = tid; i < H; i += blockDim.x) {
    const float a = x[static_cast<int64_t>(r) * H + i];
    xs[i] = a;
    q2 = fmaf(a, a, q2);
  }
  for (int i = tid; i < rk; i += blockDim.x) {
    const float b = g[static_cast<int64_t>(r) * rk + i];
    q2 = fmaf(-b, b, q2);
  }
  q2 = pph_block_sum(q2, red);
  if (tid == 0) hperp = fmaxf(q2, 0.f);
  __syncthreads();
  pph_sort1024(v, ix);
  // exact logits: warp w takes candidates w, w + 8, ...; lane l the 32-weight groups l, l + 32, l + 64 of the row
  for (int c = w; c < kPphM; c += 8) {
    const uint8_t* row = head + static_cast<int64_t>(vocab_ids[ix[c]]) * head_row_bytes;
    float a = 0.f;
    for (int g = lane; g < H / 32; g += 32) {
      float y[32];
      if (head_row_bytes == static_cast<int64_t>(H / 256) * 176)
        kern::deq32<kern::T_Q5_K>(row + static_cast<int64_t>(g / 8) * 176, g % 8, y);
      else
        kern::deq32<kern::T_Q6_K>(row + static_cast<int64_t>(g / 8) * 210, g % 8, y);
#pragma unroll
      for (int k = 0; k < 32; ++k) a = fmaf(y[k], xs[g * 32 + k], a);
    }
    a = kern::group_sum<32>(a);
    if (lane == 0) ex[c] = a;
  }
  __syncthreads();
  if (w == 0) {  // warp 0: two candidates and two slices a lane, fixed-order shuffle sums (was thread 0 alone: 192 double exp)
    float m = fmaxf(fmaxf(ex[lane], ex[lane + 32]), fmaxf(smax[base + lane], smax[base + lane + 32]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    double rest = static_cast<double>(ssum[base + lane]) * exp(static_cast<double>(smax[base + lane] - m)) +
                  static_cast<double>(ssum[base + lane + 32]) * exp(static_cast<double>(smax[base + lane + 32] - m));
    double cand = exp(static_cast<double>(ex[lane] - m)) + exp(static_cast<double>(ex[lane + 32] - m));
    double pre = exp(static_cast<double>(v[lane] - m)) + exp(static_cast<double>(v[lane + 32] - m));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      rest += __shfl_xor_sync(0xffffffffu, rest, o);
      cand += __shfl_xor_sync(0xffffffffu, cand, o);
      pre += __shfl_xor_sync(0xffffffffu, pre, o);
    }
    const double fac = exp(static_cast<double>(kappa) * static_cast<double>(hperp));
    const float tot = static_cast<float>(cand + fmax(rest - pre, 0.0) * fac);
    // top K of the exact logits by rank (ties: lower draft-vocabulary index), K <= kPphM
    for (int c = lane; c < kPphM; c += 32) {
      int rank = 0;
      for (int c2 = 0; c2 < kPphM; ++c2) rank += ex[c2] > ex[c] || (ex[c2] == ex[c] && ix[c2] < ix[c]);
      if (rank < K) {
        out_tok[static_cast<int64_t>(r) * K + rank] = vocab_ids[ix[c]];
        out_p[static_cast<int64_t>(r) * K + rank] = expf(ex[c] - m) / tot;
      }
    }
  }
}

#endif

}  // namespace vx::spec::dev
