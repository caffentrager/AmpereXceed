// =====================================================================================================================
// MODULE MAP & CONTRIBUTOR GUIDE: src/spec/spec_env_config.cuh
// =====================================================================================================================
// Included in-place by `src/spec/engine_track.cuh` inside `namespace vx::spec`.
// Responsibilities:
//   - Standalone helper kernels before `SpecEngine::Impl`:
//       * `l1_pooled_copy_kernel`       : Saves/restores QSA pooled indexer keys during L1 pipeline speculative overlap.
//       * `s7_ple_wait_copy_kernel`     : Device-side acquire spin-wait on mapped host PLE readiness for S7 pipelines.
//       * `l3::relax_tests_*_kernel`: GPU-side rank & logit-gap evaluation for relaxed greedy tree verification.
//   - `SpecEngine::Impl` member state, runtime environment-variable parsers (`VX_S7_OPT`, `VX_S4_MTP_PREFIX`,
//     `VX_S4_MTP_BATCH`, `VX_PF_SHORT_MAX`, `VX_COMMIT_FUSE`, `VX_MTP_FAST_CHAIN`, `VX_L3_GPU_RELAX`, etc.), and
//     timing/profiling accumulators (`GapTs`, `L2Acc`, `StageAcc`).
//   - Engine attachment, close coordinator hooks (`register_close`, `drain_close`, `release_buffers`), buffer sizing
//     and allocation (`alloc_window`, `alloc_activations`, `alloc_scratch`), MTP drafter weight/vocabulary loading
//     (`load_drafter`, `upload_draft_head`, `load_pph`), and GPU device-sampler (`alloc_dsampler`, `ds_*`) helpers.
// =====================================================================================================================
namespace {
int64_t ru(int64_t v, int64_t a) { return (v + a - 1) / a * a; }

// L1 (VX_L1_PW): the pooled indexer keys of blocks [b0, b0 + nb) of one request, every QSA layer of the stage, to (dir 0) or
// from (dir 1) a snapshot [layer][block][ix_dim]. Blocks past the request's pages are skipped.
__global__ void l1_pooled_copy_kernel(kern::Pools p, kern::Dims d, exec::RequestSlot rs, int b0, int nb, float* buf, int dir) {
  const int ql = blockIdx.y, bi = blockIdx.x, b = b0 + bi;
  const int per_page = d.page / d.ix_ratio;
  const int pg = (b * d.ix_ratio) / d.page;
  if (pg >= d.max_pages) return;
  const int pid = kern::page_of(p.block_table[rs.kv_table + ql * d.max_pages + pg]);
  float* live = p.pooled + ((static_cast<int64_t>(ql) * p.n_pages_total + pid) * per_page + b % per_page) * d.ix_dim;
  float* snap = buf + (static_cast<int64_t>(ql) * nb + bi) * d.ix_dim;
  for (int i = threadIdx.x; i < d.ix_dim; i += blockDim.x) {
    if (dir == 0) snap[i] = live[i];
    else live[i] = snap[i];
  }
}

// VX_GDN_STATE_FP16 (IEEE fp16 (__half) ONLY, NEVER bf16!):
// Fast pack/unpack kernels for GDN snapshot/checkpoint states and S2 speculative GDN scratch.
__global__ void pack_f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = __float2half_rn(src[idx]);
}

__global__ void unpack_f16_to_f32_kernel(const __half* __restrict__ src, float* __restrict__ dst, size_t n) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = __half2float(src[idx]);
}

__global__ void __launch_bounds__(256) pack_gdn_scratch_fp16_kernel(
    const exec::WindowHeader* hdr, const dev::TreeRow* trows, int gl, int n_slots, kern::Dims d,
    const float* __restrict__ gx_bounce, const float* __restrict__ gkv_bounce,
    __half* __restrict__ gx_f16, __half* __restrict__ gkv_f16) {
  const int r = blockIdx.y;
  if (r >= hdr->n_rows) return;
  const int slot = trows[r].slot;
  if (slot < 0) return;
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= d.conv_dim) return;
  const int64_t dst_slot = static_cast<int64_t>(gl) * n_slots + slot;
  gx_f16[dst_slot * d.conv_dim + c] = __float2half_rn(gx_bounce[static_cast<int64_t>(slot) * d.conv_dim + c]);
  const int kv0 = d.k_heads * d.kd;
  if (c >= kv0) {
    const int nkv = d.conv_dim - kv0;
    gkv_f16[dst_slot * nkv + (c - kv0)] = __float2half_rn(gkv_bounce[static_cast<int64_t>(slot) * nkv + (c - kv0)]);
  }
}

__global__ void __launch_bounds__(128) commit_gdn_fp16_kernel(
    int n_req, const dev::CommitReq* creq, const dev::CommitEntry* ce,
    const exec::RequestSlot* slots, kern::Pools p, const float* const* A_by_layer,
    const float* const* dt_by_layer, kern::Dims d, const __half* __restrict__ gkv_f16,
    const float* __restrict__ gab, int n_slots) {
  __shared__ float sk[128];
  __shared__ float red[4][32];
  const int head = blockIdx.x, c0 = blockIdx.y * 32;
  const int q = blockIdx.z / p.n_gdn, gl = blockIdx.z % p.n_gdn;
  if (q >= n_req) return;
  const dev::CommitReq cr = creq[q];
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
    const int64_t si = static_cast<int64_t>(gl) * n_slots + slot;
    const __half* kvs = gkv_f16 + si * nkv;
    const float* ab = gab + si * 2 * d.v_heads;
    __syncthreads();
    sk[tid] = __half2float(kvs[kh * d.kd + tid]);
    __syncthreads();
    const float v = __half2float(kvs[d.k_heads * d.kd + head * d.vd + col]);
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

__global__ void commit_conv_fp16_kernel(
    int n_req, const dev::CommitReq* creq, const dev::CommitEntry* ce,
    const exec::RequestSlot* slots, kern::Pools p, kern::Dims d,
    const __half* __restrict__ gx_f16, int n_slots) {
  const int q = blockIdx.z, gl = blockIdx.y;
  if (q >= n_req) return;
  const dev::CommitReq cr = creq[q];
  if (cr.n <= 0) return;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= d.conv_dim) return;
  float* hist = p.gdn_conv + (static_cast<int64_t>(slots[cr.req].state) * p.n_gdn + gl) * 3 * d.conv_dim;
  float v[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int k = cr.n - 3 + j;
    v[j] = k >= 0 ? __half2float(gx_f16[(static_cast<int64_t>(gl) * n_slots + ce[cr.off + k].slot) * d.conv_dim + c])
                  : hist[(3 + k) * d.conv_dim + c];
  }
#pragma unroll
  for (int j = 0; j < 3; ++j) hist[j * d.conv_dim + c] = v[j];
}

static bool resolve_gdn_state_fp16(const gpu::Config& cfg) {
  const bool default_non_repro = (cfg.sel.mode == kern::Mode::Default && !cfg.sel.require_batch_invariance);
  const bool disabled = cfg.sel.has_disable("gdn-fp16");
  const bool opted_in = !disabled && cfg.sel.has_opt_in("gdn-fp16");
  if (opted_in && !default_non_repro) {
    fail("spec: --opt-in gdn-fp16 is lossy and requires Default mode (non-reproducible)");
  }
  const char* s = std::getenv("VX_GDN_STATE_FP16");
  if (s && *s) {
    const std::string_view v(s);
    if (v == "0" || v == "off" || v == "false") return false;
    if (v == "1" || v == "on" || v == "true") {
      if (!default_non_repro || !opted_in) {
        fail("spec: VX_GDN_STATE_FP16=1 requires Default mode (non-reproducible) and --opt-in gdn-fp16");
      }
      return true;
    }
    fail("spec: invalid VX_GDN_STATE_FP16='{}' (expected 0 or 1)", s);
  }
  return default_non_repro && opted_in;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
__device__ __forceinline__ void __nanosleep(unsigned int) {
  asm volatile("" ::: "memory");
}
#endif

__global__ void __launch_bounds__(256) s7_ple_wait_copy_kernel(
    const exec::WindowHeader* hdr, const uint32_t* ready_flag,
    const uint8_t* src_ple, uint8_t* dst_ple, size_t ple_stride,
    uint32_t* timeout_flag = nullptr) {
  const uint32_t ep = hdr->epoch;
  if (threadIdx.x == 0) {
    uint32_t v = 0;
    uint32_t spins = 0;
    unsigned long long t0 = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    const unsigned long long t_end = t0 + 30000000000ull;
    for (;;) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
      asm volatile("ld.global.acquire.sys.u32 %0, [%1];" : "=r"(v) : "l"(ready_flag) : "memory");
#else
      asm volatile("ld.volatile.global.u32 %0, [%1];\n\tmembar.sys;" : "=r"(v) : "l"(ready_flag) : "memory");
#endif
      if (v == ep) break;
      __nanosleep(64);
      if ((++spins & 1023u) == 0) {
        unsigned long long tn = 0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tn));
        if (tn > t_end) {
          if (timeout_flag) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
            asm volatile("st.global.release.sys.u32 [%0], %1;" :: "l"(timeout_flag), "r"(ep ? ep : 1u) : "memory");
#else
            asm volatile("membar.sys;\n\tst.volatile.global.u32 [%0], %1;" :: "l"(timeout_flag), "r"(ep ? ep : 1u) : "memory");
#endif
          }
          break;
        }
      }
    }
  }
  __syncthreads();
  if (timeout_flag && *reinterpret_cast<const volatile uint32_t*>(timeout_flag) != 0u) return;
  const size_t total_u4 = (static_cast<size_t>(hdr->n_rows) * ple_stride) / sizeof(uint4);
  const uint4* s4 = reinterpret_cast<const uint4*>(src_ple);
  uint4* d4 = reinterpret_cast<uint4*>(dst_ple);
  for (size_t i = threadIdx.x; i < total_u4; i += blockDim.x) d4[i] = s4[i];
}

__global__ void __launch_bounds__(256) apply_lang_guard_logits_kernel(
    const exec::WindowHeader* __restrict__ hdr,
    const exec::Row* __restrict__ rows,
    float* __restrict__ logits,
    int ncols,
    int vocab_off,
    const int32_t* __restrict__ vocab_ids,
    const uint32_t* __restrict__ ban_bits,
    int ban_words,
    const uint32_t* __restrict__ soft_bits,
    int soft_words,
    const int32_t* __restrict__ slot_code,
    int max_req) {
  const int r = static_cast<int>(blockIdx.y);
  if (r >= hdr->n_rows) return;
  const int req = rows[r].req;
  if (req < 0 || req >= max_req) return;
  const int32_t code = slot_code[req];
  if (code == 0) return;
  const bool do_ban = ((code & 1) != 0) && (ban_bits != nullptr) && (ban_words > 0);
  const float spen = (code >= 2) ? (static_cast<float>(code >> 1) * 0.01f) : 0.0f;
  const bool do_soft = (spen > 0.0f) && (soft_bits != nullptr) && (soft_words > 0);
  if (!do_ban && !do_soft) return;
  float* row = logits + static_cast<int64_t>(r) * ncols;
  const int stride = static_cast<int>(gridDim.x) * blockDim.x;
  for (int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x; c < ncols; c += stride) {
    const int32_t gid = vocab_ids ? vocab_ids[vocab_off + c] : (vocab_off + c);
    if (gid >= 0) {
      const int w = gid >> 5;
      const uint32_t bit = 1u << (gid & 31);
      if (do_ban && w < ban_words && (ban_bits[w] & bit) != 0u) {
        row[c] = -INFINITY;
      } else if (do_soft && w < soft_words && (soft_bits[w] & bit) != 0u) {
        const float v = row[c];
        if (isfinite(v)) row[c] = v - spen;
      }
    }
  }
}
}  // namespace

// (VX_L3_GPU_RELAX=1): relaxed acceptance of unshaped greedy rows without their logits rows. One block per
// (row, drafted token) pair whose node has no argmax child: z(token), z(argmax) and - only when exp(z - zmax) may reach R -
// the token's rank (tokens above it: a higher logit, or an equal one with a lower id) over the whole row. The host walk
// (Impl::l3_walk) finishes verify_relaxed's rule (spec/tree.cpp) on these values. Pairs come in the kernel's arguments,
// results go to mapped host memory: no copy either way.
namespace l3 {
inline constexpr int kMaxTests = 160;
inline constexpr int kBlock = 512;
struct Test { int32_t row, tok, am, pad; double lnr_lo; };  // lnr_lo = log(R) - 1e-9: below it exp(z - zmax) < R for certain
struct Tests { Test t[kMaxTests]; int32_t n, vocab, want_pmax, pad; };
struct Out { float zt, zm; int32_t above; float pmax; };  // above = -1: rank not counted
__global__ void __launch_bounds__(kBlock) relax_tests_kernel(const float* __restrict__ logits, const Tests a, Out* out) {
  __shared__ uint32_t ws[kBlock / 32];
  __shared__ float ws_se[kBlock / 32];
  const int j = blockIdx.x;
  if (j >= a.n) return;
  const Test t = a.t[j];
  if (t.tok < 0 || t.tok >= a.vocab || t.am < 0 || t.am >= a.vocab) {
    if (threadIdx.x == 0) {
      out[j] = Out{0.f, 0.f, -1, 0.f};
      __threadfence_system();
    }
    return;
  }
  const float* z = logits + static_cast<int64_t>(t.row) * a.vocab;
  const float zt = z[t.tok], zm = z[t.am];
  if (!isfinite(zt) || !isfinite(zm) || static_cast<double>(zt) - static_cast<double>(zm) < t.lnr_lo) {
    if (threadIdx.x == 0) {
      out[j] = Out{zt, zm, -1, 0.f};
      __threadfence_system();
    }
    return;
  }
  const int V = a.vocab, tk = t.tok;
  const bool want_se = (a.want_pmax != 0);
  const float se_cut = zm - 22.0f;
  uint32_t c = 0;
  float se = 0.0f;
  int tail = 0;
  if ((reinterpret_cast<uintptr_t>(z) & 15) == 0) {
    const int V4 = V >> 2;
    const float4* z4 = reinterpret_cast<const float4*>(z);
    if (want_se) {
#pragma unroll 4
      for (int i = threadIdx.x; i < V4; i += kBlock) {
        const float4 v = z4[i];
        const int b = i << 2;
        c += (v.x > zt || (v.x == zt && b < tk)) ? 1u : 0u;
        c += (v.y > zt || (v.y == zt && b + 1 < tk)) ? 1u : 0u;
        c += (v.z > zt || (v.z == zt && b + 2 < tk)) ? 1u : 0u;
        c += (v.w > zt || (v.w == zt && b + 3 < tk)) ? 1u : 0u;
        if (v.x > se_cut) se += __expf(v.x - zm);
        if (v.y > se_cut) se += __expf(v.y - zm);
        if (v.z > se_cut) se += __expf(v.z - zm);
        if (v.w > se_cut) se += __expf(v.w - zm);
      }
    } else {
#pragma unroll 4
      for (int i = threadIdx.x; i < V4; i += kBlock) {
        const float4 v = z4[i];
        const int b = i << 2;
        c += (v.x > zt || (v.x == zt && b < tk)) ? 1u : 0u;
        c += (v.y > zt || (v.y == zt && b + 1 < tk)) ? 1u : 0u;
        c += (v.z > zt || (v.z == zt && b + 2 < tk)) ? 1u : 0u;
        c += (v.w > zt || (v.w == zt && b + 3 < tk)) ? 1u : 0u;
      }
    }
    tail = V4 << 2;
  }
  for (int i = tail + threadIdx.x; i < V; i += kBlock) {
    const float val = z[i];
    c += (val > zt || (val == zt && i < tk)) ? 1u : 0u;
    if (want_se && val > se_cut) se += __expf(val - zm);
  }
  if (want_se) {
    for (int o = 16; o; o >>= 1) {
      c += __shfl_xor_sync(0xffffffffu, c, o);
      se += __shfl_xor_sync(0xffffffffu, se, o);
    }
    if ((threadIdx.x & 31) == 0) {
      ws[threadIdx.x >> 5] = c;
      ws_se[threadIdx.x >> 5] = se;
    }
  } else {
    for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    if ((threadIdx.x & 31) == 0) ws[threadIdx.x >> 5] = c;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t s = 0;
    float se_tot = 0.0f;
    if (want_se) {
      for (int w = 0; w < kBlock / 32; ++w) {
        s += ws[w];
        se_tot += ws_se[w];
      }
    } else {
      for (int w = 0; w < kBlock / 32; ++w) s += ws[w];
    }
    const float pmax = (want_se && isfinite(se_tot) && se_tot > 0.0f) ? fminf(1.0f, 1.0f / se_tot) : 0.0f;
    out[j] = Out{zt, zm, static_cast<int32_t>(s), pmax};
    __threadfence_system();
  }
}
__global__ void __launch_bounds__(kBlock) relax_tests_graph_kernel(const float* __restrict__ logits,
                                                                   const int32_t* __restrict__ d_out,
                                                                   const int32_t* __restrict__ d_pruned,
                                                                   const Tests* __restrict__ a,
                                                                   Out* __restrict__ out) {
  __shared__ uint32_t ws[kBlock / 32];
  __shared__ float ws_se[kBlock / 32];
  __shared__ int s_go, s_V, s_tk, s_row, s_want_se;
  __shared__ float s_zt, s_zm;
  const int j = blockIdx.x;
  if (threadIdx.x == 0) {
    int go = 0;
    const int n = a->n;
    if (j < n) {
      const Test t = a->t[j];
      if (t.pad >= 0 && d_pruned[t.pad] != 0) {
        out[j] = Out{0.f, 0.f, -1, 0.f};
        __threadfence_system();
      } else {
        const int32_t am = t.am >= 0 ? t.am : d_out[t.row];
        const int V = a->vocab;
        if (t.tok < 0 || t.tok >= V || am < 0 || am >= V) {
          out[j] = Out{0.f, 0.f, -1, 0.f};
          __threadfence_system();
        } else if (t.tok == am) {
          out[j] = Out{0.f, 0.f, 0, 1.f};
          __threadfence_system();
        } else {
          const float* z = logits + static_cast<int64_t>(t.row) * V;
          const float zt = z[t.tok], zm = z[am];
          if (!isfinite(zt) || !isfinite(zm) || static_cast<double>(zt) - static_cast<double>(zm) < t.lnr_lo) {
            out[j] = Out{zt, zm, -1, 0.f};
            __threadfence_system();
          } else {
            s_V = V;
            s_tk = t.tok;
            s_row = t.row;
            s_want_se = (a->want_pmax != 0) ? 1 : 0;
            s_zt = zt;
            s_zm = zm;
            go = 1;
          }
        }
      }
    }
    s_go = go;
  }
  __syncthreads();
  if (!s_go) return;
  const int V = s_V, tk = s_tk;
  const bool want_se = (s_want_se != 0);
  const float zt = s_zt, zm = s_zm;
  const float se_cut = zm - 22.0f;
  const float* z = logits + static_cast<int64_t>(s_row) * V;
  uint32_t c = 0;
  float se = 0.0f;
  int tail = 0;
  if ((reinterpret_cast<uintptr_t>(z) & 15) == 0) {
    const int V4 = V >> 2;
    const float4* z4 = reinterpret_cast<const float4*>(z);
    if (want_se) {
#pragma unroll 4
      for (int i = threadIdx.x; i < V4; i += kBlock) {
        const float4 v = z4[i];
        const int b = i << 2;
        c += (v.x > zt || (v.x == zt && b < tk)) ? 1u : 0u;
        c += (v.y > zt || (v.y == zt && b + 1 < tk)) ? 1u : 0u;
        c += (v.z > zt || (v.z == zt && b + 2 < tk)) ? 1u : 0u;
        c += (v.w > zt || (v.w == zt && b + 3 < tk)) ? 1u : 0u;
        if (v.x > se_cut) se += __expf(v.x - zm);
        if (v.y > se_cut) se += __expf(v.y - zm);
        if (v.z > se_cut) se += __expf(v.z - zm);
        if (v.w > se_cut) se += __expf(v.w - zm);
      }
    } else {
#pragma unroll 4
      for (int i = threadIdx.x; i < V4; i += kBlock) {
        const float4 v = z4[i];
        const int b = i << 2;
        c += (v.x > zt || (v.x == zt && b < tk)) ? 1u : 0u;
        c += (v.y > zt || (v.y == zt && b + 1 < tk)) ? 1u : 0u;
        c += (v.z > zt || (v.z == zt && b + 2 < tk)) ? 1u : 0u;
        c += (v.w > zt || (v.w == zt && b + 3 < tk)) ? 1u : 0u;
      }
    }
    tail = V4 << 2;
  }
  for (int i = tail + threadIdx.x; i < V; i += kBlock) {
    const float val = z[i];
    c += (val > zt || (val == zt && i < tk)) ? 1u : 0u;
    if (want_se && val > se_cut) se += __expf(val - zm);
  }
  if (want_se) {
    for (int o = 16; o; o >>= 1) {
      c += __shfl_xor_sync(0xffffffffu, c, o);
      se += __shfl_xor_sync(0xffffffffu, se, o);
    }
    if ((threadIdx.x & 31) == 0) {
      ws[threadIdx.x >> 5] = c;
      ws_se[threadIdx.x >> 5] = se;
    }
  } else {
    for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    if ((threadIdx.x & 31) == 0) ws[threadIdx.x >> 5] = c;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t s = 0;
    float se_tot = 0.0f;
    if (want_se) {
      for (int w = 0; w < kBlock / 32; ++w) {
        s += ws[w];
        se_tot += ws_se[w];
      }
    } else {
      for (int w = 0; w < kBlock / 32; ++w) s += ws[w];
    }
    const float pmax = (want_se && isfinite(se_tot) && se_tot > 0.0f) ? fminf(1.0f, 1.0f / se_tot) : 0.0f;
    out[j] = Out{s_zt, s_zm, static_cast<int32_t>(s), pmax};
    __threadfence_system();
  }
}

struct TpCountItem {
  int32_t row, tok;
  float zt;
};
struct TpCountBatch {
  int32_t n;
  TpCountItem t[kMaxTests];
};
__global__ void __launch_bounds__(kBlock) relax_tp_count_kernel(
    const float* __restrict__ logits_local, int head_off, int head_nrows,
    const TpCountBatch a, uint32_t* __restrict__ out_cnt) {
  __shared__ uint32_t ws[kBlock / 32];
  const int j = static_cast<int>(blockIdx.x);
  if (j >= a.n) return;
  const TpCountItem t = a.t[j];
  const float zt = t.zt;
  const int tk = t.tok;
  const float* z = logits_local + static_cast<int64_t>(t.row) * head_nrows;
  uint32_t c = 0;
  int tail = 0;
  if ((reinterpret_cast<uintptr_t>(z) & 15) == 0) {
    const int V4 = head_nrows >> 2;
    const float4* z4 = reinterpret_cast<const float4*>(z);
#pragma unroll 4
    for (int i = threadIdx.x; i < V4; i += kBlock) {
      const float4 v = z4[i];
      const int b = head_off + (i << 2);
      c += (v.x > zt || (v.x == zt && b < tk)) ? 1u : 0u;
      c += (v.y > zt || (v.y == zt && b + 1 < tk)) ? 1u : 0u;
      c += (v.z > zt || (v.z == zt && b + 2 < tk)) ? 1u : 0u;
      c += (v.w > zt || (v.w == zt && b + 3 < tk)) ? 1u : 0u;
    }
    tail = V4 << 2;
  }
  for (int i = tail + threadIdx.x; i < head_nrows; i += kBlock) {
    const int b = head_off + i;
    c += (z[i] > zt || (z[i] == zt && b < tk)) ? 1u : 0u;
  }
  for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
  if ((threadIdx.x & 31) == 0) ws[threadIdx.x >> 5] = c;
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t s = 0;
    for (int w = 0; w < kBlock / 32; ++w) s += ws[w];
    out_cnt[j] = s;
    __threadfence_system();
  }
}
}  // namespace l3

struct SideDrafterPool;

struct SpecEngine::Impl {
  // ---- configuration and the engine -------------------------------------------------------------------------------
  SpecConfig sc;
  bool prefill_active = false;
  static bool vx_s7_opt_on() {
    static const bool on = [] {
      const char* e = std::getenv("VX_S7_OPT");
      return !e || !*e || std::atoi(e) != 0;
    }();
    return on;
  }
  static bool vx_tp_mtp_on() {
    static const bool on = [] {
      const char* e = std::getenv("VX_TP_MTP");
      return !e || !*e || std::atoi(e) != 0;
    }();
    return on;
  }
  // S4 prefix-cache switch: fixed per engine; only the two known-HCH callback calls may request it.
  const bool mtp_prefix_cache = [] { const char* e = std::getenv("VX_S4_MTP_PREFIX"); return !e || !*e || e[0] != '0'; }();
  const bool mtp_hch_fast = [] { const char* e = std::getenv("VX_S4_HCH_FAST"); return !e || e[0] != '0'; }();
  enum class MtpStepKind { Full, PrefixCacheOnly, NoHead };
  uint64_t request_serial = 0, hch_serial = 0;
  multi::MultiEngine* pipeline = nullptr;  // borrowed from the one SpecEngine controller
  std::vector<Impl*> controller_stages;
  gpu::WindowIn controller_window;
  internal::TreeWindow controller_tree;
  bool sizing_only = false;
  bool attached_steps = false, step_fused = false, step_timed = false;
  bool wddm_driver = false;
  int prepared_device = -1, local_begin = 0, local_end = 0;
  static bool detect_wddm_driver(int dev) {
#if defined(_WIN32)
    int tcc = 0;
    if (dev >= 0 && cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, dev) == cudaSuccess) return tcc == 0;
    return true;
#else
    (void)dev;
    return false;
#endif
  }
  std::vector<exec::Row> attached_rows;
  internal::TreeWindow attached_tree;
  bool attached_window_live = false, attached_window_done = false;

  std::unique_ptr<gpu::Engine> eng;
  gpu::Engine::Impl* E = nullptr;
  uint64_t close_engine_id = 0;
  bool closing = false, close_drained = false, close_failed = false, close_released = false;
  Dims D;
  Dims D_full{};
  bool tp_dense_active = false;
  int tp_head_nrows = 0;
  bool m_tp_active = false;
  int m_tp_rank = 0, m_tp_world = 1;
  bool m_exp_tp = false, m_exp_ep = false, m_sh_sharded = false, m_head_tp = false, m_use_compact_vocab = false;
  bool m_hc_q8_want = false, m_hc_q8_active = false;
  int m_exp_ff = 0, m_ep_lo = 0, m_ep_hi = 0, m_n_local_exp = 0, m_head_off = 0, m_head_full_rows = 0;
  static bool compute_mtp_hc_q8_want(const kern::Selection& sel) {
    if (sel.mode != kern::Mode::Default || sel.require_batch_invariance) return false;
    for (const auto& d : sel.disable)
      if (d == "hc_q8" || d == "hc-q8" || d == "all") return false;
    const char* e = std::getenv("VX_MTP_HC_Q8");
    return !e || !*e || std::atoi(e) != 0;
  }
  int64_t m_slab_gu_full = 0, m_slab_down_full = 0, m_down_row_full = 0;
  float* m_vocab_logits_local = nullptr;
  size_t m_multi_elems = 0, d_pend_elems = 0;
  int pend_cap = 0;
  bool side_mtp_worker = false;
  int pend_stride() const { return pend_cap > 0 ? pend_cap : (Rm + 1); }
  static bool side_draft_env_on() {
    const char* e = std::getenv("VX_SIDE_DRAFT_DEVS");
    return e && *e;
  }
  void* dflash2_tap_buf = nullptr;
  int dflash2_tap_max_rows = 0;
  int dflash2_tap_dev = -1;
  dflash2::Session* dflash2_sess = nullptr;
  dflash2::TapConfig dflash2_tap_cfg;
  bool standalone_dflash2_active() const {
    return !mtp && sc.allow_dflash2 && dflash2_sess && dflash2::live_enabled() && !dflash2::is_dmtp(dflash2_sess) &&
           E && (E->cfg.sel.mode == kern::Mode::Default || E->cfg.sel.lossless_preset) &&
           !E->cfg.sel.require_batch_invariance && !E->cfg.sel.verify;
  }
  uint32_t* d_lang_ban_bits = nullptr;
  uint32_t* d_lang_soft_bits = nullptr;
  int32_t* d_lang_slot_on = nullptr;
  int lang_ban_words = 0;
  int lang_soft_words = 0;
  std::vector<uint32_t> h_lang_ban_bits;
  std::vector<uint32_t> h_lang_soft_bits;
  std::vector<int32_t> h_lang_slot_on;
  bool has_lang_guard_dev() const { return d_lang_ban_bits != nullptr || d_lang_soft_bits != nullptr; }
  bool has_lang_guard_host() const { return !h_lang_ban_bits.empty() || !h_lang_soft_bits.empty(); }
  bool any_lang_guard_slot_active() const {
    for (int32_t v : h_lang_slot_on) {
      if (v != 0) return true;
    }
    return false;
  }
  bool lang_guard_in_pass() const {
    return has_lang_guard_dev() && (!sc.lang_guard_standby || cap_lang_guard || (E && E->cap_lang_guard_pass));
  }
  void set_slot_lang_guard_code_local(int req, int32_t code) {
    if (!has_lang_guard_dev() || !d_lang_slot_on || req < 0 || req >= max_req_slots) return;
    if (static_cast<size_t>(req) >= h_lang_slot_on.size()) h_lang_slot_on.resize(static_cast<size_t>(max_req_slots), 0);
    if (h_lang_slot_on[static_cast<size_t>(req)] == code) return;
    h_lang_slot_on[static_cast<size_t>(req)] = code;
    const int dev = prepared_device >= 0 ? prepared_device : (E ? E->cfg.device : 0);
    VX_CK(cudaSetDevice(dev));
    const int32_t* src_ptr = &h_lang_slot_on[static_cast<size_t>(req)];
    if (st) VX_CK(cudaMemcpyAsync(d_lang_slot_on + req, src_ptr, sizeof(int32_t), cudaMemcpyHostToDevice, st));
    else VX_CK(cudaMemcpy(d_lang_slot_on + req, src_ptr, sizeof(int32_t), cudaMemcpyHostToDevice));
  }
  void set_slot_lang_guard_local(int req, bool on) { set_slot_lang_guard_code_local(req, on ? 1 : 0); }
  bool dflash2_in_prefill = false;
  bool d2_dmtp_bypass_next = false;
  int d2_mtp_next_req = -1;
  int d2_mtp_next_pos = -1;
  int32_t d2_mtp_next_tok = -1;
  float d2_mtp_next_p = 0.0f;
  bool d2_mtp_next_rel = false;
  void dflash2_alloc_tap();
  void dflash2_init_session(const gguf::ModelFiles& mf, int max_ctx_hint = 0);
  void dflash2_release();
  std::unique_ptr<SideDrafterPool> side_pool;
  TreePolicy side_last_pol{};
  bool side_last_pol_valid = false;
  bool side_last_sfx_on = false;
  int side_last_sfx_cap_base = 7;
  int side_last_sfx_cap_burst = 15;
  bool side_cur_from_side = false;
  int side_streak = 0;
  void side_init_pool(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const gpu::Config& cfg,
                      const SpecConfig& base_sc);
  void side_reset_req(int req);
  void side_stop_pool();
  std::string side_stats_report() const;
  void side_reset_stats();
  void side_record_commit(int req, const float* d_hyper_c8, const std::vector<int>& rows,
                          const std::vector<int>& positions, const std::vector<int32_t>& tokens,
                          bool is_prefill_chunk = false);
  void side_wait_d2h();
  exec::DrainState side_query_d2h_drain() noexcept;
  void side_note_window_result(bool from_side, int acc_toks, int n_rows, int streak, bool next_hit);
  void side_sync_prefill(int req);
  void side_start_speculative(int req, const DraftTree& y_tree);
  bool side_try_take(int req, const std::vector<int32_t>& accepted_path, int32_t bonus_tok, DraftTree& out_tree,
                     int cur_streak = 0);
  bool is_mtp_controller() const { return mtp && (!m_tp_active || !non_terminal_stage); }
  int m_vocab_rows() const { return (m_tp_active && m_head_full_rows > 0) ? m_head_full_rows : m_head.nrows; }
  KvMode kv_mode = kDefaultKvMode;
  int Rm = 0, Rmtp = 0, max_rows_all = 0;  // verify / MTP / buffer rows
  int Rw = 0;                              // rows per main window: Rm, or the S3 stage's row limit when S3 runs the MoE
  // QSA attention split over 64-token chunks (tree_qsa_attn2_part + dense::qsa_attn2_combine) where S1 decode uses the
  // dense track's split kernel; partials for max_rows_all rows (allocated before the engine sizes its expert cache)
  bool attn2 = false;
  int a2_chunks = 0;
  bool attn_mtp = false;  // capture time: attention is the MTP layer's
  float *a2_o = nullptr, *a2_ml = nullptr;
  // S3 (offloading core, merged track): when its stage is up it places the experts (S1's tables stay empty) and S2's
  // main windows take their MoE from the stage's hooks - plan / pull / join, window begin / tail / end, the host cog
  offload::MoeStage* s3 = nullptr;
  bool s3_tier = false;  // standalone S5 metadata; placement fixes this for the engine lifetime
  unsigned long long* s3_stats = nullptr;  // [layer][cells, misses, miss bytes, windows] - the stage's S1-style counters
  int max_req_slots = 0;                   // engine request slots
  uint64_t prepared_card_vram = 0;         // stage card VRAM budget (matches measure_stage & prepare_stage)
  std::vector<int> buckets, mbuckets;
  cudaStream_t st = nullptr;
  std::vector<void*> allocs;
  uint64_t bytes = 0;

  template <class T>
  T* dalloc(size_t n) {
    void* p = nullptr;
    const size_t b = static_cast<size_t>(ru(static_cast<int64_t>(n * sizeof(T)) + 64, 256));
    if (sizing_only) { bytes += b; return nullptr; }
    VX_CK_ALLOC(cudaMalloc(&p, b));
    VX_CK(cudaMemset(p, 0, b));
    allocs.push_back(p);
    bytes += b;
    return static_cast<T*>(p);
  }
  // drafter weights through the process weight cache (bench --arms, gpu/weight_cache.h): the block an earlier engine of
  // this process uploaded under the same key comes back (*fresh = false: the caller skips its copy); off, as dalloc
  struct WAllocEntry {
    std::string key;
    void* ptr = nullptr;
    size_t bytes = 0;
    bool valid = false;  // only entries with completed H2D upload (or already-cached entries) may return to weight_cache
  };
  std::vector<WAllocEntry> wallocs;
  size_t stats_layer_cap = 64;
  std::string wkey(const std::string& what) const {
    if (!sc.drafter_fingerprint.empty())
      return "drafter:" + std::string(dmf_embedded ? "@embedded" : sc.drafter) + ":" + sc.drafter_fingerprint + ":" + what;
    return "drafter:" + sc.drafter + ":" + what;
  }
  template <class T>
  T* walloc(const std::string& key, size_t n, bool* fresh) {
    *fresh = true;
    if (sizing_only || !gpu::weight_cache_on()) return dalloc<T>(n);
    const size_t b = static_cast<size_t>(ru(static_cast<int64_t>(n * sizeof(T)) + 64, 256));
    void* p = gpu::weight_cache_take(key, b);
    bool valid = false;
    if (p) {
      *fresh = false;
      valid = true;
    } else {
      VX_CK_ALLOC(cudaMalloc(&p, b));
      VX_CK(cudaMemset(p, 0, b));
    }
    wallocs.push_back({key, p, b, valid});
    bytes += b;
    return static_cast<T*>(p);
  }

  // ---- window input block (pinned host -> one copy node per graph) --------------------------------------------------
  struct Lay {
    size_t hdr, rows, groups, thdr, treq, trow, anc, sub, sub4, porder, gain, subtree, src, oslot, embd, ple, total;
    size_t embd_stride, ple_stride;
    int n_anc, n_sub;
  } lay{};
  uint8_t* h_in = nullptr;
  uint8_t* h_in_dev = nullptr;
  uint32_t* ple_ready_host = nullptr;
  uint32_t* ple_ready_dev = nullptr;
  uint32_t* ple_timeout_host = nullptr;
  uint32_t* ple_timeout_dev = nullptr;
  uint64_t ple_timeout_count = 0;
  uint32_t ple_pend_epoch = 0;
  void check_ple_timeout(const char* where) {
    if (!ple_timeout_host) return;
    const uint32_t tf = std::atomic_ref<uint32_t>(*ple_timeout_host).exchange(0u, std::memory_order_acq_rel);
    if (tf != 0u) {
      ++ple_timeout_count;
      std::fprintf(stderr, "spec: s7_ple_wait_copy_kernel timed out in %s (epoch %u, count %llu)\n",
                   where, tf, static_cast<unsigned long long>(ple_timeout_count));
      fail_device(prepared_device, "spec: s7_ple_wait_copy_kernel timed out in {} waiting for epoch {} (count {})", where, tf, ple_timeout_count);
    }
  }
  uint8_t* d_in = nullptr;
  exec::WindowHeader* d_hdr = nullptr;
  exec::Row* d_rows = nullptr;
  exec::RowGroup* d_groups = nullptr;
  sd::TreeHdr* d_thdr = nullptr;
  sd::TreeReq* d_treq = nullptr;
  sd::TreeRow* d_trow = nullptr;
  int32_t* d_anc = nullptr;
  exec::WindowHeader* d_sub = nullptr;
  exec::WindowHeader* d_sub4 = nullptr;
  int32_t* d_porder = nullptr;
  float* d_gain = nullptr;
  int32_t* d_subtree = nullptr;
  const float** d_src = nullptr;
  int32_t* d_oslot = nullptr;
  int32_t* d_pruned = nullptr;
  int32_t* h_out = nullptr;  // argmax per row (pinned)
  int32_t* d_out = nullptr;
  int32_t* h_pruned = nullptr;

  // ---- activations (max_rows_all rows) ------------------------------------------------------------------------------
  float *hyper = nullptr, *normed = nullptr, *t320 = nullptr, *inj = nullptr, *mw = nullptr, *mixed = nullptr, *ybuf = nullptr;
  float *qkvb = nullptr, *zb = nullptr, *ab_a = nullptr, *ab_b = nullptr, *conv_out = nullptr, *ob = nullptr, *ob2 = nullptr;
  float *qg = nullptr, *kb = nullptr, *vb = nullptr, *iqb = nullptr, *rkb = nullptr, *q_out = nullptr, *iq_out = nullptr;
  float *scores = nullptr, *att = nullptr, *rlog = nullptr, *shl = nullptr, *wts = nullptr, *sg = nullptr, *hbuf = nullptr, *dbuf = nullptr;
  float *gs = nullptr, *us = nullptr, *hs = nullptr, *ds = nullptr, *emb4 = nullptr, *emb = nullptr, *keyb = nullptr, *valb = nullptr;
  float *gvn_buf = nullptr, *sig_buf = nullptr, *logits = nullptr, *logits_local = nullptr, *am_v = nullptr, *rr = nullptr;
  int32_t *sel = nullptr, *n_sel = nullptr, *chosen = nullptr, *am_i = nullptr;
  uint64_t* cell_ptr = nullptr;
  uint64_t* cell_ptr_pull = nullptr;  // S3 pull_async: the demand-pulled cells (their kernels on the stage's pull stream)
  kern::hc3::Scratch hc3_sc[2];       // int8-activation (q8_1) experts: [0] the cell_ptr launch, [1] the pulled cells'
  exec::WorkDesc* wlist = nullptr;
  exec::WorkList* wlist_hdr = nullptr;
  uint8_t* staging = nullptr;
  uint64_t slot_bytes = 0;
  sd::PlanStats* pstats = nullptr;
  sd::Scratch scr{};
  static constexpr int kArgmaxParts = 512;

  // ---- commit inputs -------------------------------------------------------------------------------------------------
  sd::CommitReq* h_creq = nullptr;
  sd::CommitEntry* h_cent = nullptr;
  sd::CommitReq* d_creq = nullptr;
  sd::CommitEntry* d_cent = nullptr;
  sd::CommitReq* h_p0_creq = nullptr;
  sd::CommitEntry* h_p0_cent = nullptr;
  sd::CommitReq* d_p0_creq = nullptr;
  sd::CommitEntry* d_p0_cent = nullptr;
  const float** d_A = nullptr;
  const float** d_dt = nullptr;

  // ---- MTP drafter ---------------------------------------------------------------------------------------------------
  bool mtp = false;
  std::unique_ptr<gguf::ModelFiles> dmf;
  const gguf::ModelFiles* dmf_embedded = nullptr;
  mutable std::mutex pfx_drafter_hash_mu;
  mutable uint64_t pfx_drafter_content_hash = 0;
  const gguf::ModelFiles& dsrc() const { return dmf_embedded ? *dmf_embedded : *dmf; }
  gpu::W m_fc_e, m_fc_h, m_q, m_k, m_v, m_o, m_ixq, m_ixk, m_router, m_shg, m_gate_sh, m_up_sh, m_down_sh, m_head;
  gpu::HcW m_hc_mix, m_hc_attn, m_hc_ffn;
  const float *m_norm_emb = nullptr, *m_norm_hid = nullptr, *m_q_norm = nullptr, *m_k_norm = nullptr, *m_ixq_norm = nullptr,
              *m_ixk_norm = nullptr;
  uint8_t* m_experts = nullptr;  // all experts, or (SpecConfig::mtp_resident) m_K slots of the LRU
  uint8_t* h_mexp = nullptr;     // mtp_resident < n_expert: every expert's blob in mapped host memory (the pulls' source)
  uint8_t* h_mexp_dev = nullptr;
  uint8_t* h_mexp_chunks[8] = {};
  sd::MtpLru m_lru{};
  int m_K = 0;                   // > 0: the LRU slots are on
  // the RAM the engine's expert pool will pin (--expert-ram-gb, else every routed expert): mtp_resident's host copy is
  // counted against the machine's RAM after it (load_drafter)
  uint64_t ram_pool_planned = 0;
  std::string mtp_res_note;
  static uint64_t planned_ram_pool(const model::ModelBinding& mb, const gpu::Config& cfg) {
    const uint64_t all = mb.bytes.routed_expert;
    return cfg.expert_ram_gb >= 0 ? std::min<uint64_t>(all, static_cast<uint64_t>(cfg.expert_ram_gb * 1e9)) : all;
  }
  // MTP expert residency by the registry:
  // SpecConfig::mtp_resident < 0 queries the entry mtp_resident/lru. Its card match is the <= 24 GB VRAM class
  // (VRAM <= 24 GB; off on >= 32 GB cards); its verdict is Exact (the drafter's bits do not change:
  // repro k448 = k512 10/10 with the skips off, exact greedy4 k448 = CPU ref 4/4). On: kMtpResidentAuto slots, and the RAM
  // rule in load_drafter still decides. --mtp-resident N sets K by hand; --disable mtp_resident/lru keeps all resident.
  // Queried before the engine exists (S2 allocates first): a registry of this one entry, the card and
  // selection of the engine's config.
  static constexpr int kMtpResidentAuto = 448;  // must exceed what one MTP pass can touch
  static Entry mtp_resident_entry() {
    return kern::make_mtp_resident_entry(gpu::kMaxWindowRows);
  }
  void resolve_mtp_resident(const gpu::Config& cfg) {
    if (sc.mtp_resident >= 0) return;
    kern::Registry r;
    r.add(mtp_resident_entry());
    const int most = std::min(D.n_expert, Rmtp * D.n_used);  // as load_drafter's check
    const double gb = cfg.card.vram / 1e9;
    const int n_stage_layers = E ? static_cast<int>(E->L.size()) : ((n_gdn + n_qsa > 0) ? (n_gdn + n_qsa) : 48);
    const int eff_auto = (gb > 0.0 && gb <= 11.0 && n_stage_layers > 16)
                             ? std::max(most + 16, 128)
                             : (gb > 0.0 && gb <= 14.0 && n_stage_layers > 16)
                                   ? std::max(most + 16, 256)
                                   : kMtpResidentAuto;
    sc.mtp_resident = D.n_expert;  // off = all resident
    if (cfg.card.vram == 0)
      mtp_res_note = "mtp-resident off by the registry: card VRAM unknown";
    else if (!r.find("mtp_resident", kAnyFormat, 1, cfg.card, cfg.sel))
      mtp_res_note = std::format("mtp-resident off by the registry (mtp_resident/lru: card {:.1f} GB, <= 24 GB class only, or disabled)", gb);
    else if (eff_auto <= most)
      mtp_res_note = std::format("mtp-resident off by the registry: {} slots do not exceed the {} experts one pass of {} rows can need",
                                 eff_auto, most, Rmtp);
    else {
      sc.mtp_resident = std::min(D.n_expert, eff_auto);
      mtp_res_note = std::format("mtp-resident {} by the registry (mtp_resident/lru, card {:.1f} GB)", sc.mtp_resident, gb);
    }
  }
  int64_t m_slab_gu = 0, m_slab_down = 0, m_down_row = 0, m_blob = 0;
  uint32_t m_t_gu = 0, m_t_down = 0;
  bool m_head_own = false;
  bool m_vocab_sorted = false;
  int32_t* m_vocab_ids = nullptr;   // compact row -> global target token ID
  float* m_vocab_logits = nullptr; // [max_rows_all][65536], only for an explicitly selected head
  // PPH (SpecConfig::draft_pph): preview basis P (r x H, BF16) and A (V x r, Q8_0) from the.vxpph file in place
  // of the compact head; the main model's Q6_K head re-scores the top kPphM candidates
  bool m_pph = false;
  gpu::W m_pph_P{}, m_pph_A{};
  int pph_r = 0, pph_V = 0;
  float pph_kappa = 0.f;  // v2: tail correction exp(kappa |h_perp|^2) from a VXPPH002 file
  float *pph_g = nullptr, *pph_z = nullptr, *pph_smax = nullptr, *pph_ssum = nullptr, *pph_cval = nullptr;
  int32_t* pph_cidx = nullptr;
  std::string m_pph_sha256;
  sd::TopkFast m_tf;                // drafter top-k from the compact row (topk_fast.cuh); idx null = topk_softmax_kernel
  sd::LsaDevState lsa_state;        // per-engine/per-stage QSA LSA state (freed in release_buffers / ~Impl)
  kern::lane::CanonBuf s2_canon[2]; // per-engine (main + pull_async) scratch for L4 gate/up fallback (freed via allocs)
  std::string m_vocab_sha256;
  uint64_t m_head_alloc_bytes = 0, m_vocab_map_alloc_bytes = 0, m_vocab_logits_alloc_bytes = 0;
  Pools mp{};                       // MTP KV pools (one QSA layer)
  exec::RequestSlot* d_mslots = nullptr;
  int32_t* d_mslot_rope_delta = nullptr;
  std::vector<int32_t> mslot_rope_delta;
  void set_mtp_rope_delta(int slot, int32_t delta) {
    if (slot < 0 || static_cast<size_t>(slot) >= mslot_rope_delta.size()) return;
    mslot_rope_delta[static_cast<size_t>(slot)] = delta;
    if (!d_mslot_rope_delta) return;
    int prev = 0;
    VX_CK(cudaGetDevice(&prev));
    const int dev = prepared_device >= 0 ? prepared_device : E->cfg.device;
    if (prev != dev) VX_CK(cudaSetDevice(dev));
    VX_CK(cudaMemcpyAsync(d_mslot_rope_delta + slot, &mslot_rope_delta[static_cast<size_t>(slot)],
                          sizeof(int32_t), cudaMemcpyHostToDevice, st));
    VX_CK(cudaStreamSynchronize(st));
    if (prev != dev) VX_CK(cudaSetDevice(prev));
  }
  sd::Scratch mscr{};
  int mslots_per_req = 0;
  float *m_hidden = nullptr, *m_hn = nullptr, *m_hf = nullptr, *m_e = nullptr, *m_enorm = nullptr, *m_hyper = nullptr;
  float* m_multi = nullptr;         // [slot][HCH]
  int32_t *d_topk_tok = nullptr, *h_topk_tok = nullptr;
  // diagnosis (SpecConfig::mtp_route_log): each MTP pass's routed expert ids, read back after the pass, appended per row
  int32_t* h_mroute = nullptr;
  std::FILE* f_mroute = nullptr;
  int mroute_rows = 0;
  long long mroute_pass = 0;
  void flush_mroute() {
    if (!f_mroute || mroute_rows <= 0) return;
    std::fprintf(f_mroute, "P %lld %d\n", mroute_pass++, mroute_rows);
    for (int r = 0; r < mroute_rows; ++r) {
      for (int j = 0; j < D.n_used; ++j) std::fprintf(f_mroute, j ? " %d" : "%d", h_mroute[r * D.n_used + j]);
      std::fputc('\n', f_mroute);
    }
    mroute_rows = 0;
  }
  sd::TopkPart* d_topk_part = nullptr;  // SpecConfig::topk_parts: per row and slice, the slice's max, sum and top-k
  float *d_topk_p = nullptr, *h_topk_p = nullptr;
  float* d_pend = nullptr;          // [engine slot][max_rows + 1][HCH] true-step hidden rows waiting for the drafter
  uint64_t mtp_bytes = 0;

  // ---- device sampler (dsampler_dev.cuh) -----------------------------------------------------------------------------
  bool dsamp = false, ds_on = false;  // buffers allocated / drafting sampled trees on the device
  int ds_qcap = 0, ds_qall = 0, ds_words = 0, ds_ncap = 0, ds_nreq = 0;  // q' slots kept for the walk / + temporary slots / param cap
  static constexpr int kDsPen = kDeviceSamplerPenaltyWindowMax;  // penalty-list entries per row (distinct tokens of the penalty window)
  float* ds_qrows = nullptr;                 // [qcap][V] drafter rows of sampled nodes: q' stays here for the walk
  ds::RowDist *ds_qdist = nullptr, *ds_tdist = nullptr;
  int32_t *ds_qids = nullptr, *ds_tids = nullptr;
  double *ds_qe = nullptr, *ds_te = nullptr;
  uint32_t* ds_masks = nullptr;              // [Rm + qcap][words] grammar bitmasks (H2D per use)
  int32_t *ds_pt = nullptr, *ds_pc = nullptr;  // [(Rm + qcap) * kDsPen]
  ds::BuildJob* ds_jobs = nullptr;
  ds::Params* ds_params = nullptr;
  ds::WNode* ds_nodes = nullptr;
  int32_t* ds_cand = nullptr;
  ds::WalkJob* ds_wjobs = nullptr;
  ds::DeviceWalkOut *ds_vout = nullptr, *h_vout = nullptr;
  ds::DrawJob* ds_djobs = nullptr;
  int32_t *ds_dtok = nullptr, *h_dtok = nullptr;
  double *ds_dq = nullptr, *h_dq = nullptr;
  cudaEvent_t ev2 = nullptr, ev3 = nullptr;
  // (VX_L3_GPU_RELAX): 1 (default) = greedy relax requests walk on l3_walk, 2 = on the device-sampler walk; 1 and 2 keep the
  // device-sampler tables in mapped host memory (no VRAM: the stage ledger, the S7 plan and the expert placement stay those of a run
  // without the device sampler). 0: host walk.
  static int l3_mode() {
    static const int m = [] { const char* s = std::getenv("VX_L3_GPU_RELAX"); return (s && *s) ? std::atoi(s) : 1; }();
    return m;
  }
  // 3 = check: the walk decides, and verify_relaxed on the copied rows (host rule) runs next to it
  static bool l3_pairs() { return l3_mode() == 1 || l3_mode() == 3; }
  std::vector<void*> l3_host;               // mapped host blocks (device-sampler tables, results), freed with the buffers
  l3::Out *l3_hout = nullptr, *l3_dout = nullptr;
  l3::Tests *l3_htests = nullptr, *l3_dtests = nullptr;
  float *h_maxv = nullptr, *d_maxv = nullptr;
  uint32_t *l3_tp_hcnt = nullptr, *l3_tp_dcnt = nullptr;
  bool l3_graph_ready = false;
  std::vector<std::vector<int32_t>> l3_pre_pair_of;
  template <class T>
  T* ds_alloc(size_t n) {
    if (l3_mode() < 1) return dalloc<T>(n);
    if (sizing_only) return nullptr;
    void* p = nullptr;
    const size_t b = std::max<size_t>(n * sizeof(T), 64);
    VX_CK_ALLOC(cudaHostAlloc(&p, b, cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(p, 0, b);
    l3_host.push_back(p);
    void* d = nullptr;
    VX_CK(cudaHostGetDevicePointer(&d, p, 0));
    return static_cast<T*>(d);
  }

  // ---- graphs ----------------------------------------------------------------------------------------------------------
  std::map<int, cudaGraphExec_t> g_main, g_mtp;
  // Merged Q6_K K/V switch: fixed per instance before capture, default on unless VX_H7_Q6_KV=0.
  // Changing the environment after this instance exists cannot change its already captured graphs.
  const bool h7_q6_kv = [] { const char* e = std::getenv("VX_H7_Q6_KV"); return !(e && e[0] == '0'); }();
  // Fused combine switch: enabled unless VX_H6_COMBINE_U=0; in Default non-reproducible mode, R=1..4 is Default-ON and R=5..8 is Opt-In.
  // These are capture-local offers, never a cache of a prior request/graph's device contents.
  const bool h6_u_on = [] { const char* e = std::getenv("VX_H6_COMBINE_U"); return !(e && e[0] == '0'); }();
  const bool h8_all_t_on = [] {
    if (const char* e = std::getenv("VX_H8_ALL_T")) return e[0] != '0';
    if (const char* e = std::getenv("VX_H8_UPM6")) return e[0] == '2';
    return true;
  }();
  const bool h8_m6_on = h8_all_t_on || [] { const char* e = std::getenv("VX_H8_UPM6"); return !(e && e[0] == '0'); }();
  static constexpr int kH6Capacity = 8;
  float* h6_sums = nullptr;  // T2 [10][8][4][32], other T scalar prefix; one serial main graph owns it
  const gpu::HcW* h6_offer = nullptr;
  const float* h6_offer_norm = nullptr;
  int h6_offer_rows = 0;
  uint64_t h6_capture_epoch = 0, h6_offer_epoch = 0;
  // Graph launch metadata from the actual main-graph launch branches, not environment guesses.
  // Only a successfully instantiated graph receives it; capture itself does not update execution statistics.
  struct FloorGraphUse {
    uint64_t g5_late_layers = 0;
    uint64_t h5_norm2s_nodes[5] = {};  // actual kernel T = 1, 2, 3, 4, 8
    uint64_t h7_kv_pairs = 0;  // actual two-segment KS4 nodes emitted into this main graph
    uint64_t h6_u_pairs[4] = {};  // paired producer/consumer nodes, kernel T1/2/3/4; not live rows
    uint64_t h8_t4_nodes = 0, h8_t4_contract_fallback = 0;  // actual branch metadata, applied only after completed main graph
    uint64_t h8_m6_nodes[4] = {};  // actual fused gate/up nodes, kernel T1/2/3/4
  };
  std::map<int, FloorGraphUse> floor_main_use;
  FloorGraphUse* floor_capture = nullptr;
  // SpecConfig::qsa_short: a second graph per bucket at key R + kShortKey for windows / passes whose every row has
  // at most ix_top_blocks complete indexer blocks - qsa_select copies every token there (ops.cuh), so the indexer query
  // GEMV and the scores are not needed; the pooled-key input (ik) stays. Same selection: bits unchanged.
  static constexpr int kShortKey = 1000;
  bool cap_short = false;  // capturing the short-context variant
  bool cur_short = false;  // fill: the window's rows are all short (and the variant exists)
  bool short_graphs = false;
  // SpecConfig::qsa_long: a third graph per bucket at key R + kLongKey for windows / passes whose every row
  // starts at or past the bucket's start-up threshold (tree_qsa_long_calibrate, qsa_tree_fast.cuh): there the scores take
  // the shared-prefix kernel (rows of a request read each committed-prefix key once). Same cells: bits unchanged.
  static constexpr int kLongKey = 2000;
  static constexpr int kLangGuardKey = 10000;
  bool cap_long = false;  // capturing the long-context variant
  bool cap_lang_guard = false;  // capturing the on-demand language-guard variant when sc.lang_guard_standby == true
  bool cur_long = false;  // fill: every row at or past the threshold of the window's bucket (and the variant exists)
  std::map<int, int> long_from;  // bucket -> first position of the long class (buckets with a variant only)
  std::map<int, cudaGraphExec_t> g_mtp_prefix, g_mtp_nohead;  // separate from Full and main/capture metadata
  bool mtp_prefix_supported() const {
    // Called only after E is attached (capture / launch); no-prefill admits no HCH callback.
    // S7 pipelined S4 (VX_PF_PP=1): the terminal stage's MTP takes the S4 HCH through the prefix-cache graphs as one card
    // does (avoiding full MTP true-step cost during long prefills)
    static const bool pp_on = [] { const char* s = std::getenv("VX_PF_PP"); return !s || !*s || std::atoi(s) > 0; }();
    return mtp_prefix_cache && mtp && ((!attached_steps && !pipeline) || (pp_on && attached_steps)) &&
           !sc.mtp_miss_skip && sc.diag_s1 == 0;
  }
  // VX_S4_MTP_BATCH (default 1): S4 runs the prefix-cache rows of its HCH itself (gpu::PfMtpBatch)
  // where the prefix graphs would; 1 = its GEMMs with hi + lo activations (default), 2 = the prefill's split (pf_hi: hi only, opt-in)
  int mtp_batch_mode() const {
    if (E && (E->cfg.sel.mode != kern::Mode::Default || E->cfg.sel.require_batch_invariance)) return 0;
    static const int env = [] { const char* s = std::getenv("VX_S4_MTP_BATCH"); return (s && *s) ? std::atoi(s) : 1; }();
    return env > 0 && mtp_prefix_supported() ? env : 0;
  }
  static int pf_short_max_tokens() {
    static const int v = [] {
      const char* s = std::getenv("VX_PF_SHORT_MAX");
      return (!s || !*s) ? 32 : std::max(0, std::atoi(s));
    }();
    return v;
  }
  static bool pf_short_keep_ws_on() {
    static const bool on = [] {
      const char* s = std::getenv("VX_PF_SHORT_KEEP_WS");
      return !s || !*s || s[0] != '0';
    }();
    return on;
  }
  static bool pf_prewake_cpu_on() {
    static const bool on = [] {
      const char* s = std::getenv("VX_PF_PREWAKE_CPU");
      return s && *s && std::atoi(s) > 0;
    }();
    return on;
  }
  // VX_COMMIT_FUSE: default ON (1) unless VX_COMMIT_FUSE=0 (bypassed when gdn_state_fp16 is active).
  static bool vx_commit_fuse_on() {
    const char* s = std::getenv("VX_COMMIT_FUSE");
    return !s || !*s || std::atoi(s) != 0;
  }
  static bool vx_mtp_fast_chain_on() {
    static const bool on = [] {
      const char* s = std::getenv("VX_MTP_FAST_CHAIN");
      return !s || !*s || std::atoi(s) != 0;
    }();
    return on;
  }
  TokenRecyclingCache token_recycle_{};
  SharedSuffixPool shared_suffix_pool_{};
  static bool mtp_lazy_scatter_on() {
    static const bool on = [] {
      const char* s = std::getenv("VX_MTP_LAZY_SCATTER");
      return s && *s && std::atoi(s) > 0;
    }();
    return on;
  }
  static bool mtp_stream_hide_on() {
    static const bool on = [] {
      const char* s = std::getenv("VX_MTP_STREAM_HIDE");
      return s && *s && std::atoi(s) > 0;
    }();
    return on;
  }
  static bool async_stats_d2h_on() {
    static const bool on = [] {
      const char* s = std::getenv("VX_ASYNC_STATS_D2H");
      return !s || !*s || std::atoi(s) != 0;
    }();
    return on;
  }
  static bool l3_in_graph_on() {
    static const bool on = [] {
      const char* s = std::getenv("VX_L3_IN_GRAPH");
      return s && *s && std::atoi(s) > 0;
    }();
    return on;
  }
  static bool tier_async_after_on() {
    static const bool on = [] {
      const char* s = std::getenv("VX_S3_TIER_ASYNC_AFTER");
      return s && *s && std::atoi(s) > 0;
    }();
    return on;
  }
  // VX_S4_MTP_DUMP=path: the MTP state a prefill left for request `req` - S2's host state as a text line,
  // then K and V of positions [0, n_mtp) (k_t / v_t), the pooled keys of the blocks before n_mtp, the raw-key ring and
  // d_pend row 0 (fp32), and the history (int32). The MTP pools' block table is the identity: a slot's positions are contiguous.
  void mtp_state_dump(int req) {
    static const char* path = std::getenv("VX_S4_MTP_DUMP");
    if (!path || !*path || !mtp) return;
    const SReq& q = rq(req);
    VX_CK(cudaStreamSynchronize(st));
    VX_CK(cudaDeviceSynchronize());
    const Dims& md = m_tp_active ? D : D_full;
    const size_t row = static_cast<size_t>(md.kv_heads) * md.hd, n = static_cast<size_t>(q.n_mtp), nb = n / static_cast<size_t>(D.ix_ratio);
    const size_t first = static_cast<size_t>(req) * D.max_pages * D.page;
    const size_t kb = static_cast<size_t>(kv_k_bytes(mp.kv_mode)), vb = static_cast<size_t>(kv_v_bytes(mp.kv_mode));
    std::vector<uint8_t> k(static_cast<size_t>(kv_k_span_bytes(mp.kv_mode, n * row)));
    std::vector<uint8_t> v(static_cast<size_t>(kv_v_span_bytes(mp.kv_mode, n * row)));
    std::vector<float> pooled(nb * D.ix_dim), ring(4 * static_cast<size_t>(D.ix_dim)), pend0(static_cast<size_t>(D.HCH));
    if (n) {
      VX_CK(cudaMemcpy(k.data(), static_cast<const uint8_t*>(mp.k) + kv_k_span_bytes(mp.kv_mode, first * row), k.size(), cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(v.data(), static_cast<const uint8_t*>(mp.v) + kv_v_span_bytes(mp.kv_mode, first * row), v.size(), cudaMemcpyDeviceToHost));
    }
    if (nb)
      VX_CK(cudaMemcpy(pooled.data(), mp.pooled + static_cast<size_t>(req) * D.max_pages * (D.page / D.ix_ratio) * D.ix_dim,
                       pooled.size() * 4, cudaMemcpyDeviceToHost));
    exec::RequestSlot slot{};
    VX_CK(cudaMemcpy(&slot, d_mslots + req, sizeof(slot), cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(ring.data(), mp.raw_keys + (static_cast<size_t>(slot.state) * mp.n_qsa) * 4 * D.ix_dim, ring.size() * 4,
                     cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(pend0.data(), d_pend + static_cast<size_t>(req) * static_cast<size_t>(pend_stride()) * D.HCH, pend0.size() * 4, cudaMemcpyDeviceToHost));
    std::FILE* f = std::fopen(path, "wb");
    if (!f) fail("spec: cannot write the MTP state dump {}", path);
    std::fprintf(f, "VXMTPDUMP1 n_mtp %d pos %d hist %zu pend %zu", q.n_mtp, q.pos, q.hist.size(), q.pend.size());
    for (const auto& pt : q.pend) std::fprintf(f, " [%d %d %d]", pt.pos, pt.token, pt.row);
    std::fprintf(f, " k_bytes %zu v_bytes %zu row %zu nb %zu ix_dim %d hch %d\n", kb, vb, row, nb, D.ix_dim, D.HCH);
    std::fwrite(k.data(), 1, k.size(), f);
    std::fwrite(v.data(), 1, v.size(), f);
    std::fwrite(pooled.data(), 4, pooled.size(), f);
    std::fwrite(ring.data(), 4, ring.size(), f);
    std::fwrite(pend0.data(), 4, pend0.size(), f);
    std::fwrite(q.hist.data(), 4, q.hist.size(), f);
    std::fclose(f);
    std::fprintf(stderr, "spec: MTP state dump -> %s (n_mtp %d, pend %zu)\n", path, q.n_mtp, q.pend.size());
  }
  // SpecConfig::topk_mapped: the draft top-k kernels write the mapped pinned h_topk_* directly (no D2H copy nodes)
  int32_t* h_topk_tok_dev = nullptr;
  float* h_topk_p_dev = nullptr;
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  // S3 shared_async: the shared expert's gate/up + silu of a main window's MoE on this stream (captured, joined per layer)
  cudaStream_t sh_st = nullptr;
  cudaEvent_t ev_sh0 = nullptr, ev_sh1 = nullptr;
  // SpecConfig::gdn_fork: a GDN layer's a/b and z projections on sh_st (idle between MoE steps) beside qkv + conv
  cudaEvent_t ev_gf0 = nullptr, ev_gf_ab = nullptr, ev_gf_z = nullptr, ev_gq = nullptr;  // ev_gq: VX_GDN_FORK_LATE
  // SpecConfig::qsa_fork: a QSA layer's k / v / indexer projections, then its raw-key ring, on sh_st; shared_fork: the
  // MTP pass's shared expert there
  cudaEvent_t ev_qf0 = nullptr, ev_qf1 = nullptr, ev_qr0 = nullptr, ev_qr1 = nullptr, ev_ms0 = nullptr, ev_ms1 = nullptr;
  cudaEvent_t ev_mp0 = nullptr, ev_mp1 = nullptr;  // the MTP pass's LRU pulls on sh_st
  cudaEvent_t ev_mm0 = nullptr, ev_mm1 = nullptr;  // MTP store_multi_kernel on sh_st
  void make_side_streams() {
    int least_prio = 0, greatest_prio = 0;
    if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess && least_prio != greatest_prio)
      VX_CK(cudaStreamCreateWithPriority(&sh_st, cudaStreamNonBlocking, least_prio));
    else
      VX_CK(cudaStreamCreateWithFlags(&sh_st, cudaStreamNonBlocking));
    VX_CK(cudaEventCreateWithFlags(&ev_sh0, cudaEventDisableTiming));
    VX_CK(cudaEventCreateWithFlags(&ev_sh1, cudaEventDisableTiming));
    for (cudaEvent_t* e : {&ev_gf0, &ev_gf_ab, &ev_gf_z, &ev_gq}) VX_CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
    for (cudaEvent_t* e : {&ev_qf0, &ev_qf1, &ev_qr0, &ev_qr1, &ev_ms0, &ev_ms1}) VX_CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
    for (cudaEvent_t* e : {&ev_mp0, &ev_mp1, &ev_mm0, &ev_mm1}) VX_CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
  }

  // ---- request state (host) ------------------------------------------------------------------------------------------
  struct PendTrue {
    int pos;
    int32_t token;  // -1 = not known yet (the first root fills it)
    int row;        // row in d_pend[slot]
  };
  struct SReq {
    bool used = false;
    uint64_t generation = 0;
    int pos = 0;                       // committed positions
    std::vector<int32_t> hist;         // committed tokens
    int n_mtp = 0;                     // MTP true steps committed
    std::vector<PendTrue> pend;
    bool side_ready_valid = false;
    int32_t side_ready_root = -1;
    int32_t side_ready_pos = -1;
    DraftTree side_ready_tree;
    int base_req = -1;                 // engine slot
    bool allow_cross_req_suffix = false;  // fail-closed until draft() observes request's reuse flag
    std::vector<int32_t> qslot;        // device sampler: q' slot of each node of the last drafted tree (-1 = none)
    std::vector<int32_t> mslot;        // MTP scratch slot of each node of the tree being drafted (-1 = none yet)
    int mnext = 1;
  };
  std::vector<SReq> reqs;              // indexed by engine slot

  // verify window bookkeeping (for commit)
  struct VRow {
    int item = -1, node = -1;
  };
  std::vector<VRow> last_rows;
  std::vector<std::vector<int>> last_row_of;  // [item][node] -> window row
  std::vector<int> last_reqs;                 // the last window's requests in item order (commit checks)
  // (reduced, lossless built-in): commit issues the next window's pass 0 right behind its
  // kernels without waiting. The true steps whose next token is known (the accepted path) are certain rows and count as
  // done at once; the last one embeds the commit's final token (the next root, not yet the request's) and runs as a
  // speculative row into the request's MTP root scratch slot. draft() with that root takes its q and commits the row's
  // MTP KV / pooled key / raw-key ring entry (commit_qsa, the same bits as a certain row); with another root, or after
  // any other S2 window, the step runs again as before (nothing of the speculative row reached the pools).
  struct Pass0Req {
    int req = -1;
    int32_t root = -1;
    int row = -1;   // its row in the issued pass (top-k / logits row)
    int pos = -1;   // the position of the speculative true step
  };
  struct Pass0 {
    bool live = false;
    bool timed = false;
    std::vector<Pass0Req> e;
  } p0;
  void account_pass0_time() {
    if (!p0.live || p0.timed) return;
    if (m_tp_active && pipeline && controller_stages.size() > 1) {
      pipeline->tp_run([&](size_t k) {
        Impl* stg = controller_stages[k];
        VX_CK(cudaSetDevice(stg->prepared_device));
        VX_CK(cudaStreamSynchronize(stg->st));
      });
      VX_CK(cudaSetDevice(prepared_device));
    } else {
      VX_CK(cudaStreamSynchronize(st));
    }
    float elapsed = 0;
    VX_CK(cudaEventElapsedTime(&elapsed, ev0, ev1));
    draft_ms_sum += elapsed;  // accounting: unused pass 0 also consumed real MTP time
    p0.timed = true;
    flush_mroute();
  }
  void drop_pass0() {  // an issued pass 0 still reads h_in through its graph's copy: let it finish, draft() runs the step again
    if (!p0.live) return;
    account_pass0_time();
    p0.live = false;
  }
  sd::PlanStats stats_after{};                // plan counters after the last main window
  bool stats_valid = false;                   // stats_after still current (no other main launch / reset since)

  WindowStats wstats;
  double draft_ms_sum = 0;

  // S3 pre_launch: the epoch of the next main window whose stage before_launch runs on S3's helper
  // since the commit (launch_main joins it in place of before_launch); 0 = none
  uint32_t pre_epoch = 0;
  // (SpecConfig::after_late): a verify window's S3 after_sync waits until commit has issued the commit kernels and
  // pass 0, so the GPU starts them without waiting for the stage's host cog; any other stage call finishes it first, so
  // the stage still sees after_sync(k) before anything of window k + 1
  struct PendAfter {
    bool live = false;
    uint32_t epoch = 0;
    double us = 0;
  } pend_after;
  bool after_late_now = false;  // set by verify() for its main window
  bool s3_async_after_live = false;
  unsigned long long* h_s3_stats = nullptr;
  sd::PlanStats* h_pstats = nullptr;
  bool stats_in_host = false;
  void finish_after() {
    if (s3 && s3_async_after_live) {
      s3_async_after_live = false;
      s3->wait_async_after();
    }
    if (!pend_after.live) return;
    pend_after.live = false;
    s3->after_sync(pend_after.epoch, pend_after.us);
  }
  // gap_ts (SpecConfig::gap_ts): host wall time of the decode cycle by phase, steady_clock reads only (no sync, no event).
  // Each mark closes the phase that ran since the previous one; the phases cover draft() entry .. commit() end and
  // commit() end .. the next draft() entry (the caller's loop), while a decode loop runs (live).
  enum GapPhase { G_LOOP, G_P0_COLLECT, G_TREE_HOST, G_TREE_GPU, G_VERIFY_PREP, G_FILL_MAIN, G_S3_BEFORE, G_MAIN, G_S3_AFTER,
                  G_POST, G_ACCEPT, G_COMMIT_HOST, G_COMMIT_SYNC, G_P0_ISSUE, G_S3_NEXT, G_N };
  struct GapTs {
    bool live = false;
    std::chrono::steady_clock::time_point t{};
    double us[G_N] = {};
    uint64_t cycles = 0, tree_passes = 0;
  } gts;
  // stage_ts (SpecConfig::stage_ts): the main window's stream stamps its own globaltimer at the stage
  // boundaries of every layer (4 per layer: start, after the attention HC mix, after the attention, after inject + FFN HC
  // mix; the MoE runs from the 4th to the next layer's start) and around the head, into mapped words read after the sync.
  unsigned long long *sts_host = nullptr, *sts_dev = nullptr;
  struct StageAcc { double hc_attn = 0, gdn = 0, qsa = 0, hc_ffn = 0, moe = 0, head = 0, total = 0; uint64_t windows = 0, gdn_n = 0, qsa_n = 0; } sacc;
  // L2a (row slope; VX_L2_STS=1 with --stage-ts 1): finer stamps of the main window on its stream, summed per
  // bucket R. Per layer kL2Per stamps (k0 start, k1 after PLE, k2 after the attention HC mix, k3 after the attention's input
  // GEMVs (k13 between them: after the qkv / q GEMV itself, so k2 -> k13 is that GEMV and k13 -> k3 the rest: z + a/b or
  // k / v / indexer when serial, the event / fork join otherwise), k4 GDN conv + hist / QSA prep + ring, k5 GDN step / QSA
  // scores + select + attention, k6 GDN output norm / QSA ring join, k7 after the output projection, k8 after inject + FFN HC mix, k9 after the router GEMV, k10 after route + plan,
  // k11 after the pull issue, k12 after the routed experts; the rest of the layer = shared expert + join + combine); then
  // the head: h0 start, h1 after its HC mix, h2 after the head GEMV, h3 after the argmax, h4 = the window's start. A segment
  // is the time from its stamp to the next stamp written in the window (stamps a window skips are 0 and left out).
  static constexpr int kL2Per = 14, kL2Head = 5, kL2Segs = 2 * kL2Per + kL2Head;
  unsigned long long *l2_host = nullptr, *l2_dev = nullptr;
  int l2_layer = -1;  // the layer enqueue_main is capturing (-1 outside main windows; L.size() = the head)
  struct L2Acc { double seg[kL2Segs] = {}; double total = 0; uint64_t windows = 0; };
  std::map<int, L2Acc> l2acc;
  void l2s(int k) {
    if (!l2_dev || l2_layer < 0) return;
    stage_ts_kernel<<<1, 1, 0, st>>>(l2_dev + kL2Per * l2_layer + k);
    ck();
  }
  void l2_collect(int R) {
    if (!l2_host) return;
    const int nl = static_cast<int>(E->L.size()), hb = kL2Per * nl;
    auto t = [&](int i) { return static_cast<double>(*reinterpret_cast<volatile unsigned long long*>(&l2_host[i])); };
    L2Acc& a = l2acc[R];
    double last = t(hb + 4);
    int last_seg = 2 * kL2Per + 4;  // the input (window start -> layer 0)
    auto step = [&](int i, int seg) {
      const double v = t(i);
      if (v <= 0) return;
      if (last > 0 && v >= last) a.seg[last_seg] += (v - last) * 1e-3;
      last = v, last_seg = seg;
    };
    static const int kOrder[kL2Per] = {0, 1, 2, 13, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};  // stamp order in a layer
    for (int l = 0; l < nl; ++l) {
      const int kind = E->L[static_cast<size_t>(l)].kind == model::LayerKind::GDN ? 0 : 1;
      for (int k : kOrder) step(kL2Per * l + k, kind * kL2Per + k);
    }
    for (int k = 0; k < 4; ++k) step(hb + k, 2 * kL2Per + k);
    if (t(hb + 3) > t(hb + 4) && t(hb + 4) > 0) a.total += (t(hb + 3) - t(hb + 4)) * 1e-3;
    ++a.windows;
    std::memset(l2_host, 0, sizeof(unsigned long long) * static_cast<size_t>(hb + kL2Head));
  }
  std::string l2_report() const {
    if (!l2_host) return {};
    static const char* kSeg[kL2Per] = {"ple", "hc_attn", "in_main", "conv|prep", "step|attn", "norm|join", "out_gemv", "hc_ffn",
                                       "router", "plan", "pull", "experts", "tail", "in_rest"};
    std::string s = " | L2 stamps per main window (us, summed over the layers of a kind):";
    for (const auto& [R, a] : l2acc) {
      const double w = static_cast<double>(std::max<uint64_t>(1, a.windows));
      s += std::format("\n  L2 R{} windows {} total {:.1f} |", R, a.windows, a.total / w);
      for (int kind = 0; kind < 2; ++kind) {
        s += kind ? " QSA:" : " GDN:";
        for (int k = 0; k < kL2Per; ++k) s += std::format(" {} {:.1f}", kSeg[k], a.seg[kind * kL2Per + k] / w);
        s += " |";
      }
      s += std::format(" head: hc {:.1f} gemv {:.1f} argmax {:.1f} | input {:.1f}", a.seg[2 * kL2Per] / w, a.seg[2 * kL2Per + 1] / w,
                       a.seg[2 * kL2Per + 2] / w, a.seg[2 * kL2Per + 4] / w);
    }
    return s;
  }
  void sts(int i) {
    if (!sts_dev) return;
    stage_ts_kernel<<<1, 1, 0, st>>>(sts_dev + i);
    ck();
  }
  void init_stage_ts() {
    if (!sc.stage_ts || !E || sts_host) return;
    const size_t n = 4 * E->L.size() + 2;
    VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&sts_host), sizeof(unsigned long long) * n, cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(sts_host, 0, sizeof(unsigned long long) * n);
    VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&sts_dev), sts_host, 0));
    const char* l2e = std::getenv("VX_L2_STS");
    if (l2e && *l2e && std::atoi(l2e) != 0 && !l2_host) {
      const size_t nl2 = static_cast<size_t>(kL2Per) * E->L.size() + static_cast<size_t>(kL2Head);
      VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&l2_host), sizeof(unsigned long long) * nl2, cudaHostAllocMapped | cudaHostAllocPortable));
      std::memset(l2_host, 0, sizeof(unsigned long long) * nl2);
      VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&l2_dev), l2_host, 0));
    }
  }
  void sts_collect() {
    if (!sts_host) return;
    const int nl = static_cast<int>(E->L.size());
    auto t = [&](int i) { return static_cast<double>(*reinterpret_cast<volatile unsigned long long*>(&sts_host[i])); };
    auto d = [](double a, double b) { return b > a && a > 0 ? (b - a) * 1e-3 : 0.0; };
    for (int l = 0; l < nl; ++l) {
      const int b = 4 * l;
      const double next = l + 1 < nl ? t(b + 4) : t(4 * nl);
      sacc.hc_attn += d(t(b), t(b + 1));
      (E->L[static_cast<size_t>(l)].kind == model::LayerKind::GDN ? sacc.gdn : sacc.qsa) += d(t(b + 1), t(b + 2));
      (E->L[static_cast<size_t>(l)].kind == model::LayerKind::GDN ? sacc.gdn_n : sacc.qsa_n) += 1;
      sacc.hc_ffn += d(t(b + 2), t(b + 3));
      sacc.moe += d(t(b + 3), next);
    }
    sacc.head += d(t(4 * nl), t(4 * nl + 1));
    sacc.total += d(t(0), t(4 * nl + 1));
    ++sacc.windows;
  }
  void gmark(int phase) {
    if (!sc.gap_ts) return;
    const auto now = std::chrono::steady_clock::now();
    if (gts.live) gts.us[phase] += std::chrono::duration<double, std::micro>(now - gts.t).count();
    gts.t = now;
  }
  std::string gap_report() const {
    if (!sc.gap_ts && !sc.stage_ts) return {};
    std::string sr;
    if (sc.stage_ts) {
      const double w = static_cast<double>(std::max<uint64_t>(1, sacc.windows));
      sr = std::format("stage ts per main window ({} windows, GPU stamps): hc_attn {:.1f} gdn {:.1f} ({} layers) qsa {:.1f} ({} layers) "
                       "inject+hc_ffn {:.1f} moe {:.1f} head {:.1f} total {:.1f} us", sacc.windows, sacc.hc_attn / w, sacc.gdn / w,
                       sacc.gdn_n / std::max<uint64_t>(1, sacc.windows), sacc.qsa / w, sacc.qsa_n / std::max<uint64_t>(1, sacc.windows),
                       sacc.hc_ffn / w, sacc.moe / w, sacc.head / w, sacc.total / w);
      if (!sc.gap_ts) return sr + l2_report();
    }
    static const char* kName[G_N] = {"loop", "pass0 collect", "tree host", "tree graph+sync", "verify prep", "fill_main",
                                     "s3 before", "main graph+sync", "s3 after", "post", "accept", "commit host",
                                     "commit sync", "pass0 issue", "s3 next"};
    const double c = static_cast<double>(std::max<uint64_t>(1, gts.cycles));
    double tot = 0;
    std::string s = std::format("gap ts per cycle ({} cycles, {:.2f} tree passes):", gts.cycles, static_cast<double>(gts.tree_passes) / c);
    for (int k = 0; k < G_N; ++k) s += std::format(" {} {:.1f}", kName[k], gts.us[k] / c), tot += gts.us[k];
    s += std::format("; total {:.1f} us, between windows (total - main graph+sync) {:.1f} us", tot / c, (tot - gts.us[G_MAIN]) / c);
    return sr.empty() ? s : s + " | " + sr;
  }

  // ================================================================================================================
  Impl(const gguf::ModelFiles& mf, const model::ModelBinding& mb, gpu::Config cfg, SpecConfig s) : sc(std::move(s)) {
    validate_draft_vocab_config();
    prepared_device = cfg.device;
    wddm_driver = detect_wddm_driver(prepared_device);
    VX_CK(cudaSetDevice(cfg.device));
    try {
      Rm = std::max(1, sc.max_rows);
      Rmtp = std::max(1, sc.mtp_max_rows);
      max_rows_all = std::max(Rm, Rmtp);
      max_req_slots = cfg.max_requests;
      dims_from(mf, mb, cfg);
      // S2 buffers and the drafter take their VRAM before the engine sizes its expert cache (what is left)
      alloc_window();
      alloc_activations(cfg);
      alloc_scratch();
      const uint64_t before_drafter = bytes;
      ram_pool_planned = planned_ram_pool(mb, cfg);
      m_hc_q8_want = compute_mtp_hc_q8_want(cfg.sel);
      resolve_mtp_resident(cfg);
      if (!sc.drafter.empty()) load_drafter(mf, mb.hp.n_layer);
      const uint64_t allocated_mtp_bytes = bytes - before_drafter;
      if (sc.device_sampler) alloc_dsampler();
      cfg.loss_mtp_bytes = allocated_mtp_bytes;
      cfg.loss_workspace_bytes = bytes - allocated_mtp_bytes;
      if (cfg.dflash2_reserve_bytes == 0 && sc.allow_dflash2 && dflash2::live_enabled() &&
          (cfg.sel.mode == kern::Mode::Default || cfg.sel.lossless_preset) &&
          !cfg.sel.require_batch_invariance && !cfg.sel.verify) {
        const auto d2m = platform::env_utf8("VX_DFLASH2_MODEL");
        if (d2m && !d2m->empty() && (!dflash2::checkpoint_is_dmtp(*d2m) || !sc.drafter.empty())) {
          const auto da = dflash2::resolve_env_device_assignment();
          const bool on_primary = da.primary_on(cfg.device, cfg.device);
          const bool on_secondary = !on_primary && da.secondary_on(cfg.device, cfg.device);
          if (on_primary || on_secondary) {
            const auto d2_shape = dflash2::read_checkpoint_shape(*d2m, mb.hp.n_embd, mb.hp.n_vocab);
            const auto* emb_t = mf.tensor("token_embd.weight") ? mf.tensor("token_embd.weight") : mf.tensor("token_embd");
            const int emb_type = emb_t ? static_cast<int>(emb_t->type) : 8;
            const uint64_t emb_rows = (emb_t && emb_t->shape.size() >= 2) ? emb_t->shape[1] : 0ULL;
            const auto* out_t = mf.tensor("output.weight") ? mf.tensor("output.weight")
                              : (mf.tensor("output") ? mf.tensor("output") : emb_t);
            const int out_type = out_t ? static_cast<int>(out_t->type) : emb_type;
            const uint64_t out_rows = (out_t && out_t->shape.size() >= 2) ? out_t->shape[1] : 0ULL;
            const std::filesystem::path gguf_dir =
                mf.shards().empty() ? std::filesystem::path() : mf.shards().front().path.parent_path();
            auto query_dev_vram = [&](int d, uint64_t fallback) -> uint64_t {
              uint64_t out_v = fallback;
              if (d == cfg.device) {
                size_t f_tmp = 0, t_tmp = 0;
                if (cudaMemGetInfo(&f_tmp, &t_tmp) == cudaSuccess && t_tmp > 0) out_v = static_cast<uint64_t>(t_tmp);
                else (void)cudaGetLastError();
              } else if (d >= 0) {
                cudaDeviceProp prop{};
                if (cudaGetDeviceProperties(&prop, d) == cudaSuccess && prop.totalGlobalMem > 0)
                  out_v = static_cast<uint64_t>(prop.totalGlobalMem);
                else (void)cudaGetLastError();
              }
              return out_v;
            };
            const int d1_dev = on_primary ? cfg.device : da.resolved_dev1(cfg.device);
            const uint64_t d1_phys = dflash2::effective_draft_vram_bytes(
                d1_dev, query_dev_vram(d1_dev, d1_dev == cfg.device ? cfg.card.vram : 0ULL));
            const uint64_t exec_phys = on_secondary
                ? dflash2::effective_draft_vram_bytes(cfg.device, query_dev_vram(cfg.device, cfg.card.vram))
                : d1_phys;
            int cc_maj = cfg.card.cc_major > 0 ? cfg.card.cc_major : 8;
            int cc_attr = 0;
            if (cudaDeviceGetAttribute(&cc_attr, cudaDevAttrComputeCapabilityMajor, cfg.device) == cudaSuccess && cc_attr > 0) {
              cc_maj = cc_attr;
            } else {
              (void)cudaGetLastError();
            }
            const int eff_slots = on_secondary ? 1 : std::max(1, max_req_slots);
            const int eff_ctx = cfg.max_context > 0 ? cfg.max_context : 4096;
            dflash2::ModelFootprintHint model_hint = sc.dflash2_model_hint;
            if (model_hint.total_model_vram_bytes == 0) {
              const uint64_t world_div = static_cast<uint64_t>(std::max(1, cfg.ep_world));
              const int n_total_l = std::max(1, mb.hp.n_layer);
              const int lb_i = cfg.layer_begin > 0 ? cfg.layer_begin : 0;
              const int le_i = (cfg.layer_end > lb_i && cfg.layer_end <= n_total_l) ? cfg.layer_end : n_total_l;
              const double layer_frac =
                  std::clamp(static_cast<double>(le_i - lb_i) / static_cast<double>(n_total_l), 0.05, 1.0);
              model_hint.dense_bytes =
                  static_cast<uint64_t>(static_cast<double>(mb.bytes.dense) * layer_frac) / world_div;
              model_hint.routed_expert_bytes =
                  static_cast<uint64_t>(static_cast<double>(mb.bytes.routed_expert) * layer_frac) / world_div;
              model_hint.total_model_vram_bytes = model_hint.dense_bytes + model_hint.routed_expert_bytes;
            }
            const auto vp = dflash2::make_env_engine_vram_params(
                *d2m, d2_shape, gguf_dir, emb_type, mb.hp.n_vocab, eff_slots, eff_ctx,
                d1_phys, {}, out_type, cc_maj, emb_rows, out_rows, exec_phys, model_hint, sc.dflash2_plan);
            cfg.dflash2_reserve_bytes = dflash2::estimate_engine_vram_bytes(d2_shape, vp);
          }
        }
      }
      eng = std::make_unique<gpu::Engine>(mf, mb, cfg);
      E = &eng->impl();
      st = E->st;
      if (!dsamp && !sizing_only && l3_mode() >= 1 && E->link_d2h_gbs > 0.0 && E->link_d2h_gbs < 4.0) {
        alloc_dsampler();
      }
      init_stage_ts();
      if (E->D.vocab != D.vocab || E->D.max_pages != D.max_pages) fail("spec: dimension mismatch with the engine");
      // Who holds the experts: S3's stage (its hooks run the MoE of S2's main windows) or S1's static market (its tables).
      // Neither (a track placed them some other way) would leave the plan kernel a null table.
      s3 = offload::stage_for_engine(E->engine_id);
      s3_tier = s3 && s3->regime().tier;
      if (!s3 && (!E->d_vram_ptr || !E->d_host_ptr))
        fail("spec: the experts were placed by a track that is not S3's stage and S1's placement tables are empty");
      Rw = s3 ? std::min(Rm, E->cfg.max_rows) : Rm;  // the stage's cell tables are sized for the engine's max_rows
      if (s3) s3_stats = dalloc<unsigned long long>(4 * E->L.size());
      // the QSA attention S1 decode selects: the split kernel when the registry picks dense2 (certain rows then give S1
      // dense2 decode's bits), else the serial one; sc.tree_attn_serial forces the serial kernel (diagnosis / A-B)
      {
        const int qg_n = D.q_heads / std::max(1, D.kv_heads);
        attn2 = !sc.tree_attn_serial && D.q_heads == D.kv_heads * qg_n &&
                (qg_n == 12 || qg_n == 8 || qg_n == 6 || qg_n == 4 || qg_n == 3 || qg_n == 2) &&
                E->need("qsa_attn", kAnyFormat, 1)->impl == "dense2";
      }
      if (mtp) {
        if (!m_head_own) m_head = E->head;
        for (int i = 0; i < 3; ++i) mp.mrope_sec[i] = E->P.mrope_sec[i];
      }
      // per-layer GDN parameter pointers for the commit replay
      {
        std::vector<const float*> a, dt;
        for (const auto& w : E->L)
          if (w.kind == model::LayerKind::GDN) a.push_back(w.A), dt.push_back(w.dt);
        d_A = dalloc<const float*>(a.size());
        d_dt = dalloc<const float*>(dt.size());
        VX_CK(cudaMemcpy(d_A, a.data(), a.size() * sizeof(float*), cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(d_dt, dt.data(), dt.size() * sizeof(float*), cudaMemcpyHostToDevice));
      }
      reqs.assign(static_cast<size_t>(max_req_slots), {});
      register_kernels();
      VX_CK(cudaEventCreate(&ev0));
      VX_CK(cudaEventCreate(&ev1));
      make_side_streams();
      if (sh_st) {
        E->pf_r_sh_st = sh_st;
        E->apply_l2_persist_stream(sh_st);
      }
      VX_CK(sd::set_tree_qsa_attn_max_smem(E->P.kv_mode, E->sel_stride * 4));
      for (int r = 1; r <= Rw; r = r < 8 ? r * 2 : r + 8) buckets.push_back(r);
      if (buckets.back() < Rw) buckets.push_back(Rw);
      static const bool b3_on = [] { const char* s = std::getenv("VX_BUCKET3"); return !s || !*s || s[0] != '0'; }();
      if (Rw >= 4 && b3_on && E->cfg.sel.mode == Mode::Default && !E->cfg.sel.require_batch_invariance)
        buckets.insert(std::find(buckets.begin(), buckets.end(), 4), 3);
      static const bool b12_on = [] { const char* s = std::getenv("VX_BUCKET12"); return !s || !*s || s[0] != '0'; }();
      if (Rw >= 16 && b12_on && E->cfg.sel.mode == Mode::Default && !E->cfg.sel.require_batch_invariance)
        buckets.insert(std::find(buckets.begin(), buckets.end(), 16), 12);
      for (int r = 1; r <= Rmtp; r = r < 8 ? r * 2 : r + 8) mbuckets.push_back(r);
      if (mbuckets.back() < Rmtp) mbuckets.push_back(Rmtp);
      if (mtp && E->cfg.sel.mode == Mode::Default && !E->cfg.sel.require_batch_invariance) {
        static const int mtp_win_tok = [] {
          const char* s = std::getenv("VX_PF_MTP_WINDOW");
          return (s && *s) ? std::atoi(s) : 8320;
        }();
        mp.window_blocks = mtp_win_tok > 0 ? (mtp_win_tok / D.ix_ratio) : 0;
      }
      dflash2_alloc_tap();
      dflash2_init_session(mf);
      capture();
      if (s3 && dflash2_sess) s3->note_dflash2_allocated();
      E->after_capture();  // s3:grow: every graph exists now
      upload_graphs();
      // Last potentially throwing initialization: registered callbacks borrow this.
      // No throwing work may follow successful registration in this constructor.
      register_close();
    } catch (...) {
      try { dflash2_release(); } catch (...) {}
      release_buffers();
      throw;
    }
  }

  struct SideMtpOnly {};
  Impl(SideMtpOnly, const gguf::ModelFiles& mf, const model::ModelBinding& mb, gpu::Config cfg, SpecConfig s)
      : sc(std::move(s)) {
    validate_draft_vocab_config();
    side_mtp_worker = true;
    attached_steps = true;  // skips g_main capture; captures g_mtp and g_mtp_prefix only
    prepared_device = cfg.device;
    wddm_driver = detect_wddm_driver(prepared_device);
    VX_CK(cudaSetDevice(prepared_device));
    try {
      cfg.mtp_only_carrier = true;
      eng = std::make_unique<gpu::Engine>(mf, mb, cfg);
      E = &eng->impl();
      st = E->st;
      Rm = std::max(1, sc.max_rows);
      Rw = Rm;
      Rmtp = std::max(1, sc.mtp_max_rows);
      max_rows_all = std::max(Rm, Rmtp);
      max_req_slots = cfg.max_requests;
      D = E->D;
      D_full = E->D_full;
      kv_mode = E->P.kv_mode;
      sel_stride = E->sel_stride;
      embd_row_bytes = E->embd_row_bytes;
      ple_rows = 0;
      ple_row_bytes = 0;
      n_gdn = 0;
      n_qsa = 0;
      local_begin = 0;
      local_end = 0;
      m_hc_q8_want = compute_mtp_hc_q8_want(cfg.sel);
      cfg_default_fast = (cfg.sel.mode == kern::Mode::Default && !cfg.sel.require_batch_invariance);
      cfg_tp_shard_hc = E->tp_shard_hc;
      t320_stride = std::max(640, mb.hp.hc_low_rank);
      m_tp_rank = 0;
      m_tp_world = 1;
      m_tp_active = false;
      sc.mtp_resident = 0;
      sc.draft_topk = std::max(4, sc.draft_topk);
      slot_bytes = 4096;
      alloc_window();
      alloc_activations(cfg);
      a2_chunks = (sel_stride + kern::dense::kQsaChunk - 1) / kern::dense::kQsaChunk;
      {
        const size_t ar = static_cast<size_t>(max_rows_all) * static_cast<size_t>(D_full.q_heads) * static_cast<size_t>(a2_chunks);
        a2_o = dalloc<float>(ar * D.hd);
        a2_ml = dalloc<float>(ar * 2);
      }
      load_drafter(mf);
      {
        const int qg_n = D.q_heads / std::max(1, D.kv_heads);
        attn2 = !sc.tree_attn_serial && D.q_heads == D.kv_heads * qg_n &&
                (qg_n == 12 || qg_n == 8 || qg_n == 6 || qg_n == 4 || qg_n == 3 || qg_n == 2) &&
                E->need("qsa_attn", kAnyFormat, 1)->impl == "dense2";
      }
      reqs.assign(static_cast<size_t>(max_req_slots), {});
      for (int i = 0; i < max_req_slots; ++i) {
        reqs[static_cast<size_t>(i)].used = true;
        reqs[static_cast<size_t>(i)].base_req = i;
      }
      register_kernels();
      VX_CK(cudaEventCreate(&ev0));
      VX_CK(cudaEventCreate(&ev1));
      make_side_streams();
      VX_CK(sd::set_tree_qsa_attn_max_smem(E->P.kv_mode, E->sel_stride * 4));
      for (int r = 1; r <= Rmtp; r = r < 8 ? r * 2 : r + 8) mbuckets.push_back(r);
      if (mbuckets.back() < Rmtp) mbuckets.push_back(Rmtp);
      if (mtp && E->cfg.sel.mode == Mode::Default && !E->cfg.sel.require_batch_invariance) {
        static const int mtp_win_tok = [] {
          const char* env_w = std::getenv("VX_PF_MTP_WINDOW");
          return (env_w && *env_w) ? std::atoi(env_w) : 8320;
        }();
        mp.window_blocks = mtp_win_tok > 0 ? (mtp_win_tok / D.ix_ratio) : 0;
      }
      capture();
      upload_graphs();
    } catch (...) {
      release_buffers();
      throw;
    }
  }

  struct StageOnly {};
  Impl(StageOnly, const gguf::ModelFiles& mf, const model::ModelBinding& mb,
       gpu::Config cfg, SpecConfig s, StageLedger& ledger, bool measure = false) : sc(std::move(s)) {
    validate_draft_vocab_config();
    sizing_only = measure;
    attached_steps = true;
    prepared_device = cfg.device;
    wddm_driver = !sizing_only && detect_wddm_driver(prepared_device);
    if (!sizing_only) VX_CK(cudaSetDevice(prepared_device));
    local_begin = cfg.layer_begin;
    local_end = cfg.layer_end < 0 ? mb.hp.n_layer : cfg.layer_end;
    if (local_begin < 0 || local_begin >= local_end || local_end > mb.hp.n_layer)
      fail("spec: invalid stage layer range");
    const bool has_model_end = (local_end == mb.hp.n_layer);
    const bool terminal = has_model_end && (cfg.ep_world <= 1 || cfg.ep_rank + 1 == cfg.ep_world);
    const char* env_tpd0 = std::getenv("VX_TP_DENSE");
    const bool tpd_want0 = !env_tpd0 || !*env_tpd0 || std::atoi(env_tpd0) != 0;
    const bool tp_mtp_pre = (has_model_end && cfg.ep_world > 1 && tpd_want0 && vx_tp_mtp_on() && !sc.drafter.empty() && sc.draft_pph.empty());
    if (!terminal) {
      if (!tp_mtp_pre) { sc.drafter.clear(); sc.draft_vocab.clear(); }
      sc.device_sampler = false;
    }
    Rm = std::max(1, sc.max_rows);
    Rw = std::min(Rm, cfg.max_rows);
    Rmtp = (terminal || tp_mtp_pre) ? std::max(1, sc.mtp_max_rows) : 1;
    max_rows_all = std::max(Rm, Rmtp);
    max_req_slots = cfg.max_requests;
    prepared_card_vram = cfg.card.vram;
    if (Rw < 1 || (Rw > kGemvRows && Rw % kGemvRows)) fail("spec: invalid Tree row bucket");
    dims_from(mf, mb, cfg);
    m_hc_q8_want = compute_mtp_hc_q8_want(cfg.sel);
    m_tp_rank = cfg.ep_rank;
    m_tp_world = cfg.ep_world;
    m_tp_active = tp_dense_active && tp_mtp_pre;
    if (!m_tp_active && !terminal) { sc.drafter.clear(); sc.draft_vocab.clear(); }
    if (m_tp_active) {
      sc.mtp_resident = 0;  // TP-4 sharded MTP is ~0.38 GB/GPU -> 100% resident in VRAM, 0 PCIe pulls
      const int tp_mtp_cap = std::max(cfg.max_rows, 8);
      if (Rmtp > tp_mtp_cap) {
        Rmtp = tp_mtp_cap;
        max_rows_all = std::max(Rm, Rmtp);
      }
    }
    ledger.device = cfg.device; ledger.layer_begin = local_begin; ledger.layer_end = local_end;
    ledger.gdn_layers = n_gdn; ledger.qsa_layers = n_qsa;
    ledger.verify_rows = Rw; ledger.mtp_rows = (terminal || m_tp_active) ? Rmtp : 0; ledger.last_stage = terminal;
    try {
      uint64_t before = bytes;
      alloc_window(); ledger.window_bytes = bytes - before;
      before = bytes; alloc_activations(cfg); ledger.activation_bytes = bytes - before;
      before = bytes; alloc_scratch();
      d_A = dalloc<const float*>(n_gdn); d_dt = dalloc<const float*>(n_gdn);
      s3_stats = dalloc<unsigned long long>(4 * (local_end - local_begin));
      ledger.local_scratch_bytes = bytes - before;
      ram_pool_planned = planned_ram_pool(mb, cfg);
      resolve_mtp_resident(cfg);
      before = bytes; if (!sc.drafter.empty()) load_drafter(mf, mb.hp.n_layer);
      ledger.mtp_bytes = bytes - before; ledger.has_drafter = mtp;
      before = bytes; if (sc.device_sampler) alloc_dsampler(); ledger.sampler_bytes = bytes - before;
      ledger.total_device_bytes = bytes;
      reqs.assign(static_cast<size_t>(max_req_slots), {});
      if (!sizing_only) { VX_CK(cudaEventCreate(&ev0)); VX_CK(cudaEventCreate(&ev1)); make_side_streams(); }
      for (int r = 1; r <= Rw; r = r < 8 ? r * 2 : r + 8) buckets.push_back(r);
      if (buckets.back() < Rw) buckets.push_back(Rw);
      static const bool b3_on = [] { const char* s = std::getenv("VX_BUCKET3"); return !s || !*s || s[0] != '0'; }();
      if (Rw >= 4 && b3_on && cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance)
        buckets.insert(std::find(buckets.begin(), buckets.end(), 4), 3);
      static const bool b12_on = [] { const char* s = std::getenv("VX_BUCKET12"); return !s || !*s || s[0] != '0'; }();
      if (Rw >= 16 && b12_on && cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance)
        buckets.insert(std::find(buckets.begin(), buckets.end(), 16), 12);
      for (int r = 1; r <= Rmtp; r = r < 8 ? r * 2 : r + 8) mbuckets.push_back(r);
      if (mbuckets.back() < Rmtp) mbuckets.push_back(Rmtp);
    } catch (...) { if (!sizing_only) release_buffers(); throw; }
  }

  void attach(gpu::Engine::Impl& e) {
    if (E) {
      if (E != &e || close_engine_id != e.engine_id) fail("spec: stage attached to another engine");
      return;
    }
    if (close_released || close_engine_id) fail("spec: a released stage attachment cannot be reused");
    if (e.cfg.device != prepared_device || e.lb != local_begin || e.le != local_end ||
        e.n_gdn != n_gdn || e.n_qsa != n_qsa || e.D.HCH != D.HCH || e.D.vocab != D.vocab ||
        e.D.max_pages != D.max_pages || e.P.kv_mode != kv_mode || e.rows_cap < Rw ||
        e.tp_dense_active != tp_dense_active || e.tp_shard_hc != cfg_tp_shard_hc ||
        e.D.k_heads != D.k_heads || e.D.v_heads != D.v_heads ||
        e.D.q_heads != D.q_heads || e.D.kv_heads != D.kv_heads ||
        (m_tp_active && Rmtp > std::max(e.rows_cap, 8)))
      fail("spec: prepared stage does not match engine dimensions");
    E = &e; st = e.st; close_engine_id = e.engine_id;
    s3 = offload::stage_for_engine(e.engine_id);
    s3_tier = s3 && s3->regime().tier;
    if (!s3 && (!e.d_vram_ptr || !e.d_host_ptr)) fail("spec: unsupported expert placement owner");
    {
      const int qg_n = D.q_heads / std::max(1, D.kv_heads);
      attn2 = !sc.tree_attn_serial && D.q_heads == D.kv_heads * qg_n &&
              (qg_n == 12 || qg_n == 8 || qg_n == 6 || qg_n == 4 || qg_n == 3 || qg_n == 2) &&
              e.need("qsa_attn", kAnyFormat, 1)->impl == "dense2";
    }
    if (mtp) {
      for (int i = 0; i < 3; ++i) mp.mrope_sec[i] = e.P.mrope_sec[i];
    }
    if (mtp && m_pph && e.tp_dense_active)
      fail("spec: --draft-pph requires an unsharded main head (incompatible with TP-dense)");
    if (mtp && !m_head_own) {
      m_head = e.head;
      if (m_tp_active && e.tp_dense_active) {
        if (e.head.nrows == D.vocab / m_tp_world && (D.vocab % (m_tp_world * 4)) == 0 && logits_local) {
          m_head_tp = true;
          m_use_compact_vocab = false;
          m_head_full_rows = D.vocab;
          m_head_off = e.tp_head_off;
          m_vocab_logits_local = logits_local;
        } else {
          fail("spec: TP-dense mode cannot share main head (head nrows={}, vocab={}, tp_world={})",
               e.head.nrows, D.vocab, m_tp_world);
        }
      }
    }
    std::vector<const float*> a, dt;
    for (const auto& w : e.L) if (w.kind == model::LayerKind::GDN) { a.push_back(w.A); dt.push_back(w.dt); }
    if (!a.empty()) {
      VX_CK(cudaMemcpy(d_A, a.data(), a.size() * sizeof(float*), cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_dt, dt.data(), dt.size() * sizeof(float*), cudaMemcpyHostToDevice));
    }
    if (e.last_stage) init_stage_ts();
    register_kernels();
    if (sh_st) {
      e.pf_r_sh_st = sh_st;
      e.apply_l2_persist_stream(sh_st);
    }
    VX_CK(sd::set_tree_qsa_attn_max_smem(e.P.kv_mode, e.sel_stride * 4));
    e.before_sync = [](gpu::Engine::Impl& eng) {
      if (eng.cfg.spec_stage && eng.cfg.spec_stage->state) eng.cfg.spec_stage->state->ple_finish();
    };
    e.after_capture_upload = [](gpu::Engine::Impl& eng) {
      if (eng.cfg.spec_stage && eng.cfg.spec_stage->state) eng.cfg.spec_stage->state->upload_graphs();
    };
    if (mtp && E->cfg.sel.mode == Mode::Default && !E->cfg.sel.require_batch_invariance) {
      static const int mtp_win_tok = [] {
        const char* s = std::getenv("VX_PF_MTP_WINDOW");
        return (s && *s) ? std::atoi(s) : 8320;
      }();
      mp.window_blocks = mtp_win_tok > 0 ? (mtp_win_tok / D.ix_ratio) : 0;
    }
    capture();  // attached mode captures MTP (+ short Tree variants when VX_S7_OPT=1); main Tree uses Engine's Step table
    if (!vx_s7_opt_on()) E->after_capture();  // when VX_S7_OPT=1, finish_load() calls after_capture() after capture_graphs()
    e.ledger_extra("s2 preallocated stage (already outside free VRAM)", bytes);
  }

  // S2 is constructed after its owned base Engine, so register this concrete
  // owner directly with the per-engine coordinator, not a process-global Track.
  // This uses the same begin/drain/release protocol and release order as Track.
  void register_close() {
    if (!E || !E->close_ctl.accepts_work()) fail("spec: cannot attach to a closing engine");
    close_engine_id = E->engine_id;
    E->close_ctl.add("s2-session", exec::kReleaseSpec,
                    [this] { begin_close(); }, [this] { return drain_close(); }, [this] { release_close(); });
  }

  void require_open() const {
    if (attached_steps) VX_CK(cudaSetDevice(prepared_device));
    if (!E || E->engine_id != close_engine_id || prefill_active || closing || close_released || !E->close_ctl.accepts_work())
      fail("spec: engine is closing or closed");
  }

  void begin_close() {
    if (E) E->before_sync = nullptr;
    if (pipeline && pp_has_inflight()) {
      pp_abort_lanes();
    }
    if (pipeline && pw_has_inflight()) {
      try { pw_abort_inflight(); } catch (...) {}
    }
    if (!ple_pend_ids.empty()) {
      try { ple_finish(); } catch (...) {}
    }
    // Nonblocking: keep services and all S2 memory alive for already issued work.
    closing = true;
  }

  exec::DrainState drain_close() {
    if (!E || E->engine_id != close_engine_id) return exec::DrainState::Stale;
    if (close_failed) return exec::DrainState::Failed;
    if (!closing || !st) return exec::DrainState::Missing;
    if (close_drained) return exec::DrainState::Complete;
    if (cudaSetDevice(E->cfg.device) != cudaSuccess) {
      close_failed = true;
      return exec::DrainState::Failed;
    }
    // The borrowed stream used by S2, not a possibly substituted E->st. Every
    // main/MTP graph, sampler, commit, pending-HCH and top-k copy uses this st.
    const cudaError_t result = cudaStreamQuery(st);
    if (result == cudaErrorNotReady) return exec::DrainState::Pending;
    if (result != cudaSuccess) {
      close_failed = true;
      return exec::DrainState::Failed;
    }
    if (sh_st) {
      const cudaError_t sh_result = cudaStreamQuery(sh_st);
      if (sh_result == cudaErrorNotReady) return exec::DrainState::Pending;
      if (sh_result != cudaSuccess) {
        close_failed = true;
        return exec::DrainState::Failed;
      }
    }
    if (side_pool) {
      const auto side_state = side_query_d2h_drain();
      if (side_state == exec::DrainState::Pending) return exec::DrainState::Pending;
      if (side_state != exec::DrainState::Complete) {
        close_failed = true;
        return exec::DrainState::Failed;
      }
    }
    p0.live = false;  // discard only after the last pass-0 reader/writer finished
    close_drained = true;
    return exec::DrainState::Complete;
  }

  void release_buffers() noexcept {
    struct DevRestoreGuard {
      int prev = -1;
      DevRestoreGuard() noexcept { (void)cudaGetDevice(&prev); }
      ~DevRestoreGuard() noexcept { if (prev >= 0) (void)cudaSetDevice(prev); }
    } dev_guard;
    const int dev = E ? E->cfg.device : prepared_device;
    if (dev >= 0) (void)cudaSetDevice(dev);
    for (auto& [r, g] : g_main) if (g) { (void)cudaGraphExecDestroy(g); g = nullptr; }
    for (auto& [r, g] : g_mtp) if (g) { (void)cudaGraphExecDestroy(g); g = nullptr; }
    for (auto& [r, g] : g_mtp_prefix) if (g) { (void)cudaGraphExecDestroy(g); g = nullptr; }
    for (auto& [r, g] : g_mtp_nohead) if (g) { (void)cudaGraphExecDestroy(g); g = nullptr; }
    auto event = [](auto& e) { if (e) { (void)cudaEventDestroy(e); e = nullptr; } };
    event(ev0); event(ev1); event(ev2); event(ev3); event(ev_sh0); event(ev_sh1);
    event(ev_gf0); event(ev_gf_ab); event(ev_gf_z); event(ev_gq);
    event(ev_qf0); event(ev_qf1); event(ev_qr0); event(ev_qr1); event(ev_ms0); event(ev_ms1); event(ev_mp0); event(ev_mp1); event(ev_mm0); event(ev_mm1);
    if (sh_st) {
      if (E && E->pf_r_sh_st == sh_st) E->pf_r_sh_st = nullptr;
      try { dense::tc2_release_slot(dev, sh_st); } catch (...) {}
      (void)cudaStreamDestroy(sh_st);
      sh_st = nullptr;
    }
    for (void*& p : allocs) if (p) { (void)cudaFree(p); p = nullptr; }
    allocs.clear();
    pp_pre_snap_pool.clear();
    s2_canon[0] = {};
    s2_canon[1] = {};
    lsa_state.release();
    for (auto& w : wallocs) {
      if (!w.ptr) continue;
      if (w.valid) gpu::weight_cache_give(w.key, w.ptr, w.bytes);
      else (void)cudaFree(w.ptr);
      w.ptr = nullptr;
    }
    wallocs.clear();
    auto pinned = [](auto*& p) { if (p) { (void)cudaFreeHost(p); p = nullptr; } };
    pinned(h_in); pinned(h_out); pinned(h_pruned); pinned(h_creq); pinned(h_cent);
    pinned(h_s3_stats); pinned(h_pstats);
    pinned(h_p0_creq); pinned(h_p0_cent);
    pinned(h_topk_tok); pinned(h_topk_p); pinned(h_vout); pinned(h_dtok); pinned(h_dq);
    pinned(sts_host); sts_dev = nullptr;
    pinned(l2_host); l2_dev = nullptr;
    for (void*& p : l3_host) pinned(p);  // mapped device-sampler tables and results
    l3_host.clear();
    if (f_mroute) {
      try { flush_mroute(); } catch (...) {}
      std::fclose(f_mroute);
      f_mroute = nullptr;
    }
    pinned(h_mroute); pinned(h_mexp);
    for (int c = 0; c < 8; ++c) pinned(h_mexp_chunks[c]);
  }

  void release_close() {
    if (close_released) return;
    if (!E || E->engine_id != close_engine_id || !closing || !close_drained || close_failed ||
        E->close_ctl.state() != exec::CloseState::Drained)
      fail("spec: S2 release without all engine owners drained");
    struct DevRestoreGuard {
      int prev = -1;
      DevRestoreGuard() noexcept { (void)cudaGetDevice(&prev); }
      ~DevRestoreGuard() noexcept { if (prev >= 0) (void)cudaSetDevice(prev); }
    } dev_guard;
    VX_CK(cudaSetDevice(E->cfg.device));
    release_buffers();
    close_released = true;
    // st, E, shared weights/pools, S3 and S5 are borrowed. Their owners release
    // them later; never reset eng or stop a worker/service from this callback.
  }

  void close_engine() { if (eng) eng->close(); }

  ~Impl();

  // dims as the engine computes them (Engine::Impl constructor), before the engine exists
  void dims_from(const gguf::ModelFiles& mf, const model::ModelBinding& mb, gpu::Config& cfg) {
    {
      struct DevRestoreGuard {
        int prev = -1;
        DevRestoreGuard() noexcept { (void)cudaGetDevice(&prev); }
        ~DevRestoreGuard() noexcept { if (prev >= 0) (void)cudaSetDevice(prev); }
      } dev_guard;
      size_t fb = 0, tb = 0;
      if (cfg.card.vram == 0) {
        if (sizing_only) VX_CK(cudaSetDevice(cfg.device));
        (void)cudaMemGetInfo(&fb, &tb);
      }
      if (!cfg.sim_vram_applied && cfg.layer_begin == 0 && cfg.layer_end <= 0) {
        const uint64_t base_vram = cfg.card.vram > 0 ? cfg.card.vram : static_cast<uint64_t>(tb);
        const uint64_t sim_vram = gpu::sim_vram_bytes_for_device(cfg.device, base_vram);
        if (sim_vram > 0 && sim_vram != base_vram) {
          cfg.card.vram = sim_vram;
          cfg.sim_vram_applied = true;
          if (tb == 0 || sim_vram < tb) tb = static_cast<size_t>(sim_vram);
        }
      } else if (cfg.card.vram > 0 && (tb == 0 || cfg.card.vram < tb)) {
        tb = static_cast<size_t>(cfg.card.vram);
      }
      gpu::resolve_max_context(mb, cfg, tb);
    }
    const auto& hp = mb.hp;
    D.H = hp.n_embd;
    D.HC = hp.hc_count;
    if (D.H <= 0 || D.HC <= 0) fail("spec: invalid model dims H={} HC={}", D.H, D.HC);
    D.HCH = D.H * D.HC;
    D.k_heads = hp.ssm_group;
    D.v_heads = hp.ssm_dt_rank;
    D.kd = hp.ssm_state;
    if (D.v_heads <= 0) fail("spec: invalid ssm_dt_rank {}", D.v_heads);
    D.vd = hp.ssm_inner / D.v_heads;
    D.conv_dim = 2 * D.k_heads * D.kd + D.v_heads * D.vd;
    D.q_heads = hp.n_head;
    D.kv_heads = hp.n_head_kv;
    D.hd = hp.key_length;
    D.ix_heads = hp.indexer_heads;
    D.ix_dim = hp.indexer_key_length;
    for (int r : hp.compress_ratios)
      if (r > 0) D.ix_ratio = r;
    if (D.ix_ratio != 4)
      fail("spec: QSA raw-key ring requires indexer ratio 4 (file {})", D.ix_ratio);
    D.ix_top_blocks = hp.indexer_top_k / D.ix_ratio;
    D.n_expert = hp.n_expert;
    if (D.n_expert <= 0) fail("spec: invalid n_expert {}", D.n_expert);
    D.n_used = hp.n_expert_used;
    D.ff = hp.expert_ff;
    D.eps = static_cast<float>(hp.rms_eps > 0 ? hp.rms_eps : 1e-6);
    const auto* rd = mf.kv(hp.arch + ".rope.dimension_count");
    D.rot = rd ? static_cast<int>(rd->as_int()) : D.hd / 4;
    D.page = 64;
    D.max_pages = (cfg.max_context + D.page - 1) / D.page;
    D.max_blocks = D.max_pages * D.page / D.ix_ratio;
    const auto* out = mf.tensor("output.weight");
    if (!out) out = mf.tensor("output");
    if (!out || out->shape.empty() || out->shape[0] == 0) fail("spec: no valid output tensor");
    D.vocab = static_cast<int>(out->n_elems / out->shape.at(0));
    target_valid_vocab = (hp.n_vocab > 0) ? std::min(D.vocab, hp.n_vocab) : D.vocab;
    special_token_floor = sc.special_token_start;
    if (special_token_floor < 0) {
      if (const auto* tt = mf.kv("tokenizer.ggml.token_type");
          tt && tt->type == gguf::ValueType::ARRAY && !tt->ints.empty()) {
        const int n_tok = std::min<int>(D.vocab, static_cast<int>(tt->ints.size()));
        int tail = n_tok;
        while (tail > 0) {
          const int64_t t = tt->ints[static_cast<size_t>(tail - 1)];
          if (t == 3 || t == 4 || t == 5) --tail;
          else break;
        }
        if (tail > 0 && tail < n_tok) special_token_floor = tail;
      }
      if (special_token_floor < 0) special_token_floor = (D.vocab == 248320) ? 248044 : D.vocab;
    }
    // expert blob bytes (staging slot size) as the engine computes them
    const int lb = attached_steps ? local_begin : cfg.layer_begin;
    const int le = attached_steps ? local_end : (cfg.layer_end < 0 ? hp.n_layer : cfg.layer_end);
    for (int l = lb; l < le; ++l) {
      const auto* tg = mf.tensor("blk." + std::to_string(l) + ".ffn_gate_exps.weight");
      const auto* td = mf.tensor("blk." + std::to_string(l) + ".ffn_down_exps.weight");
      if (!tg) tg = mf.tensor("blk." + std::to_string(l) + ".ffn_gate_exps");
      if (!td) td = mf.tensor("blk." + std::to_string(l) + ".ffn_down_exps");
      if (!tg || !td) fail("spec: layer {} experts missing", l);
      slot_bytes = std::max<uint64_t>(slot_bytes, 2 * tg->nbytes / D.n_expert + td->nbytes / D.n_expert);
    }
    slot_bytes = static_cast<uint64_t>(ru(static_cast<int64_t>(slot_bytes), 256));
    n_gdn = n_qsa = 0;
    for (int l = lb; l < le; ++l) (mb.kinds[static_cast<size_t>(l)] == model::LayerKind::GDN ? n_gdn : n_qsa)++;
    const auto* te = mf.tensor("token_embd.weight");
    if (!te) te = mf.tensor("token_embd");
    if (!te || te->shape.empty()) fail("spec: token_embd tensor missing or invalid");
    const auto eb = ggml_tensor_bytes(te->type, te->shape.at(0));
    if (!eb || !kern::deq32_rt_supported(static_cast<int>(te->type)))
      fail("spec: unsupported token_embd format {} (width {})", ggml_type_name(te->type), te->shape.at(0));
    embd_row_bytes = static_cast<int64_t>(*eb);
    ple_row_bytes = 0;
    ple_rows = 16;
    if (!hp.ple_layers.empty()) {
      const auto* tp = mf.tensor("per_layer_token_embd.weight");
      if (!tp) tp = mf.tensor("per_layer_token_embd");
      if (tp) {
        if (tp->shape.empty()) fail("spec: per_layer_token_embd tensor has empty shape");
        const auto pb = ggml_tensor_bytes(tp->type, tp->shape.at(0));
        if (!pb || !kern::deq32_rt_supported(static_cast<int>(tp->type)))
          fail("spec: unsupported per_layer_token_embd format {} (width {})", ggml_type_name(tp->type), tp->shape.at(0));
        ple_row_bytes = static_cast<int64_t>(*pb);
      }
      ple_rows = (hp.ple_ngram - 1) * hp.ple_heads_per_ngram;
    }
    sel_stride = static_cast<int>(ru(D.ix_top_blocks * D.ix_ratio + D.ix_ratio, 4));
    kv_mode = gpu::resolve_kv_mode(cfg);
    mp.kv_mode = kv_mode;
    gdn_state_fp16 = resolve_gdn_state_fp16(cfg);
    if (gdn_state_fp16 && n_gdn > 0 && (D.kd != 128 || D.vd <= 0 || (D.vd % 32) != 0))
      fail("spec: --opt-in gdn-fp16 requires kd=128 and vd divisible by 32 (got kd={}, vd={})", D.kd, D.vd);
    gdn_ckpt_fp16 = gdn_state_fp16;
    non_terminal_stage = attached_steps && (local_end < hp.n_layer || (cfg.ep_world > 1 && cfg.ep_rank + 1 < cfg.ep_world));
    multi_stage = attached_steps && (cfg.ep_world > 1 || local_begin > 0 || local_end < hp.n_layer);
    D_full = D;
    cfg_default_fast = (cfg.sel.mode == kern::Mode::Default && !cfg.sel.require_batch_invariance);
    cfg_tp_shard_hc = false;
    tp_dense_active = false;
    t320_stride = std::max(640, hp.hc_low_rank);
    tp_head_nrows = (le == hp.n_layer) ? D.vocab : 0;
    const char* env_tpd = std::getenv("VX_TP_DENSE");
    const bool tpd_want = !env_tpd || !*env_tpd || std::atoi(env_tpd) != 0;
    const char* env_shc = std::getenv("VX_TP_SHARD_HC");
    const bool shc_want = (lb == 0 && le == hp.n_layer) && env_shc && *env_shc && std::atoi(env_shc) != 0;
    const int tp_w = cfg.ep_world;
    const int tp_r = cfg.ep_rank;
    const bool has_model_head = (le == hp.n_layer);
    if (tpd_want && tp_w > 1 && tp_r >= 0 && tp_r < tp_w &&
        D_full.k_heads % tp_w == 0 && D_full.v_heads % tp_w == 0 &&
        D_full.q_heads % tp_w == 0 &&
        (D_full.kv_heads % tp_w == 0 || tp_w % D_full.kv_heads == 0) &&
        (!shc_want || (D_full.HC % tp_w == 0 && (D_full.HC % 4) == 0 &&
                       (hp.hc_low_rank % 4) == 0 && (hp.hc_low_rank + D_full.HC) <= D_full.H)) &&
        (!has_model_head || (D_full.vocab % tp_w == 0 && (D_full.vocab / tp_w) % 4 == 0)) &&
        ((D_full.k_heads / tp_w) * D_full.vd) % 256 == 0 &&
        ((D_full.q_heads / tp_w) * D_full.hd) % 256 == 0) {
      tp_dense_active = true;
      cfg_tp_shard_hc = shc_want;
      tp_head_nrows = has_model_head ? (D_full.vocab / tp_w) : 0;
      D.k_heads = D_full.k_heads / tp_w;
      D.v_heads = D_full.v_heads / tp_w;
      D.conv_dim = 2 * D.k_heads * D.kd + D.v_heads * D.vd;
      D.q_heads = D_full.q_heads / tp_w;
      D.kv_heads = std::max(1, D_full.kv_heads / tp_w);
    }
  }
  int n_gdn = 0, n_qsa = 0, ple_rows = 16, sel_stride = 0, t320_stride = 640;
  int32_t special_token_floor = 0;
  int target_valid_vocab = 0;
  bool gdn_state_fp16 = false, gdn_ckpt_fp16 = false;
  float* gdn_gx_bounce = nullptr;
  float* gdn_gkv_bounce = nullptr;
  __half* scr_gx_f16 = nullptr;
  __half* scr_gkv_f16 = nullptr;
  __half* gdn_ckpt_tmp = nullptr;
  size_t gdn_ckpt_tmp_elems = 0;
  bool non_terminal_stage = false, multi_stage = false;
  bool cfg_default_fast = false, cfg_tp_shard_hc = false;
  int64_t embd_row_bytes = 0, ple_row_bytes = 0;

  void alloc_window() {
    const int R = max_rows_all;
    lay.n_anc = std::max(R * R, (side_mtp_worker ? 36 : 16) * R);
    lay.n_sub = (4 * R + 7) / 8;
    size_t o = 0;
    auto take = [&](size_t n) {
      const size_t at = o;
      o = static_cast<size_t>(ru(static_cast<int64_t>(o + n), 16));
      return at;
    };
    lay.hdr = take(sizeof(exec::WindowHeader));
    lay.rows = take(sizeof(exec::Row) * R);
    lay.groups = take(sizeof(exec::RowGroup) * R);
    lay.thdr = take(sizeof(sd::TreeHdr));
    lay.treq = take(sizeof(sd::TreeReq) * static_cast<size_t>(std::max(sc.max_req, 1)));
    lay.trow = take(sizeof(sd::TreeRow) * R);
    lay.anc = take(sizeof(int32_t) * lay.n_anc);
    lay.sub = take(sizeof(exec::WindowHeader) * lay.n_sub);
    lay.sub4 = take(sizeof(exec::WindowHeader) * lay.n_sub);
    lay.porder = take(sizeof(int32_t) * R);
    lay.gain = take(sizeof(float) * R);
    lay.subtree = take(sizeof(int32_t) * R);
    lay.src = take(sizeof(float*) * R);
    lay.oslot = take(sizeof(int32_t) * R);
    lay.embd_stride = static_cast<size_t>(ru(embd_row_bytes + 16, 16));
    lay.embd = static_cast<size_t>(ru(static_cast<int64_t>(o), 256));
    o = lay.embd + lay.embd_stride * R;
    lay.ple_stride = static_cast<size_t>(ru(ple_rows * ple_row_bytes + 16, 16));
    lay.ple = o;
    o += lay.ple_stride * R + 64;
    lay.total = o;
    if (!sizing_only) {
      VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&h_in), lay.total, cudaHostAllocMapped | cudaHostAllocPortable));
      std::memset(h_in, 0, lay.total);
      VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&h_in_dev), h_in, 0));
      ple_ready_host = reinterpret_cast<uint32_t*>(h_in + lay.total - 16);
      ple_ready_dev = reinterpret_cast<uint32_t*>(h_in_dev + lay.total - 16);
      ple_timeout_host = reinterpret_cast<uint32_t*>(h_in + lay.total - 12);
      ple_timeout_dev = reinterpret_cast<uint32_t*>(h_in_dev + lay.total - 12);
    }
    d_in = dalloc<uint8_t>(lay.total);
    if (!sizing_only) {
    d_hdr = reinterpret_cast<exec::WindowHeader*>(d_in + lay.hdr);
    d_rows = reinterpret_cast<exec::Row*>(d_in + lay.rows);
    d_groups = reinterpret_cast<exec::RowGroup*>(d_in + lay.groups);
    d_thdr = reinterpret_cast<sd::TreeHdr*>(d_in + lay.thdr);
    d_treq = reinterpret_cast<sd::TreeReq*>(d_in + lay.treq);
    d_trow = reinterpret_cast<sd::TreeRow*>(d_in + lay.trow);
    d_anc = reinterpret_cast<int32_t*>(d_in + lay.anc);
    d_sub = reinterpret_cast<exec::WindowHeader*>(d_in + lay.sub);
    d_sub4 = reinterpret_cast<exec::WindowHeader*>(d_in + lay.sub4);
    d_porder = reinterpret_cast<int32_t*>(d_in + lay.porder);
    d_gain = reinterpret_cast<float*>(d_in + lay.gain);
    d_subtree = reinterpret_cast<int32_t*>(d_in + lay.subtree);
    d_src = reinterpret_cast<const float**>(d_in + lay.src);
    d_oslot = reinterpret_cast<int32_t*>(d_in + lay.oslot);
    }
    d_pruned = dalloc<int32_t>(R);
    d_out = dalloc<int32_t>(R);
    if (!sizing_only) VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&h_out), sizeof(int32_t) * R, cudaHostAllocDefault));
    if (!sizing_only) VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&h_pruned), sizeof(int32_t) * R, cudaHostAllocDefault));
    stats_layer_cap = std::max<size_t>(64, static_cast<size_t>(std::max(1, n_gdn + n_qsa)));
    if (!sizing_only) {
      VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&h_s3_stats), sizeof(unsigned long long) * 4 * stats_layer_cap, cudaHostAllocDefault));
      std::memset(h_s3_stats, 0, sizeof(unsigned long long) * 4 * stats_layer_cap);
      VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&h_pstats), sizeof(sd::PlanStats) * stats_layer_cap, cudaHostAllocDefault));
      std::memset(h_pstats, 0, sizeof(sd::PlanStats) * stats_layer_cap);
    }
    const size_t n_mr = static_cast<size_t>(std::max(sc.max_req, 1));
    const size_t ce = n_mr * (R + 1);
    if (!sizing_only) VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&h_creq), sizeof(sd::CommitReq) * n_mr, cudaHostAllocDefault));
    if (!sizing_only) VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&h_cent), sizeof(sd::CommitEntry) * ce, cudaHostAllocDefault));
    d_creq = dalloc<sd::CommitReq>(n_mr);
    d_cent = dalloc<sd::CommitEntry>(ce);
    if (!sizing_only) {
      VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&h_p0_creq), sizeof(sd::CommitReq) * n_mr, cudaHostAllocDefault));
      VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&h_p0_cent), sizeof(sd::CommitEntry) * n_mr, cudaHostAllocDefault));
      VX_CK_ALLOC(cudaMalloc(reinterpret_cast<void**>(&d_p0_creq), sizeof(sd::CommitReq) * n_mr));
      allocs.push_back(d_p0_creq);
      VX_CK_ALLOC(cudaMalloc(reinterpret_cast<void**>(&d_p0_cent), sizeof(sd::CommitEntry) * n_mr));
      allocs.push_back(d_p0_cent);
    }
    if (!sc.lang_guard_ban_bits.empty() || !sc.lang_guard_en_soft_bits.empty()) {
      const size_t nslots = static_cast<size_t>(std::max(1, max_req_slots));
      d_lang_slot_on = dalloc<int32_t>(nslots);
      if (!sc.lang_guard_ban_bits.empty()) {
        lang_ban_words = static_cast<int>(sc.lang_guard_ban_bits.size());
        d_lang_ban_bits = dalloc<uint32_t>(static_cast<size_t>(lang_ban_words));
      }
      if (!sc.lang_guard_en_soft_bits.empty()) {
        lang_soft_words = static_cast<int>(sc.lang_guard_en_soft_bits.size());
        d_lang_soft_bits = dalloc<uint32_t>(static_cast<size_t>(lang_soft_words));
      }
      if (!sizing_only) {
        h_lang_slot_on.assign(nslots, 0);
        VX_CK(cudaMemset(d_lang_slot_on, 0, sizeof(int32_t) * nslots));
        if (d_lang_ban_bits) {
          h_lang_ban_bits = sc.lang_guard_ban_bits;
          VX_CK(cudaMemcpy(d_lang_ban_bits, sc.lang_guard_ban_bits.data(),
                           sizeof(uint32_t) * static_cast<size_t>(lang_ban_words), cudaMemcpyHostToDevice));
        }
        if (d_lang_soft_bits) {
          h_lang_soft_bits = sc.lang_guard_en_soft_bits;
          VX_CK(cudaMemcpy(d_lang_soft_bits, sc.lang_guard_en_soft_bits.data(),
                           sizeof(uint32_t) * static_cast<size_t>(lang_soft_words), cudaMemcpyHostToDevice));
        }
      }
    }
  }

  void alloc_activations(const gpu::Config& cfg) {
    const size_t r = static_cast<size_t>(max_rows_all), C = r * D.n_used;
    const size_t qq = static_cast<size_t>(!non_terminal_stage ? D_full.q_heads : D.q_heads) * D.hd;
    const size_t kvh_buf = static_cast<size_t>(!non_terminal_stage ? D_full.kv_heads : D.kv_heads);
    hyper = dalloc<float>(r * D.HCH);
    normed = dalloc<float>(4 * r * D.HCH);  // also the MTP hidden norm (4 streams of H)
    t320 = dalloc<float>(r * static_cast<size_t>(t320_stride));
    inj = dalloc<float>(r * D.HC);
    rr = dalloc<float>(r * D.HC);  // the dense track's fused HC mix: per-row stream RMS
    if (h6_u_on && ((!attached_steps && !pipeline) || vx_s7_opt_on()) && dense::h6u::supported(true, D) &&
        cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance)
      h6_sums = dalloc<float>(10 * kH6Capacity * 4 * 32);  // includes padded bytes in existing activation/workspace ledger
    mw = dalloc<float>(r * D.HCH);
    mixed = dalloc<float>(r * D.H);
    ybuf = dalloc<float>(r * D.H);
    qkvb = dalloc<float>(r * D.conv_dim);
    zb = dalloc<float>(r * D.v_heads * D.vd);
    ab_a = dalloc<float>(r * D.v_heads);
    ab_b = dalloc<float>(r * D.v_heads);
    conv_out = dalloc<float>(r * D.conv_dim);
    ob = dalloc<float>(r * D.v_heads * D.vd);
    ob2 = dalloc<float>(r * D.v_heads * D.vd);
    qg = dalloc<float>(r * qq * 2);
    kb = dalloc<float>(r * kvh_buf * D.hd);
    vb = dalloc<float>(r * kvh_buf * D.hd);
    iqb = dalloc<float>(r * D.ix_heads * D.ix_dim);
    rkb = dalloc<float>(r * D.ix_dim);
    q_out = dalloc<float>(r * qq);
    iq_out = dalloc<float>(r * D.ix_heads * D.ix_dim);
    scores = dalloc<float>(r * D.max_blocks);
    sel = dalloc<int32_t>(r * sel_stride);
    n_sel = dalloc<int32_t>(r);
    att = dalloc<float>(r * qq);
    rlog = dalloc<float>(r * D.n_expert);
    shl = dalloc<float>(r);
    chosen = dalloc<int32_t>(C);
    wts = dalloc<float>(C);
    sg = dalloc<float>(r);
    cell_ptr = dalloc<uint64_t>(C);
    cell_ptr_pull = dalloc<uint64_t>(C);
    hbuf = dalloc<float>(C * D.ff);
    // always: S2 allocates before the engine exists (its registry is not initialized yet
    // here); whether hc3 runs is the registry's pick at launch (experts())
    for (auto& h3 : hc3_sc) h3 = kern::hc3::make_scratch([&](size_t n) { return static_cast<void*>(dalloc<uint8_t>(n + 256)); }, r, D);
    dbuf = dalloc<float>(C * D.H);
    const int fs = 640 * 4;  // shared expert width upper bound (checked at capture)
    gs = dalloc<float>(r * fs);
    us = dalloc<float>(r * fs);
    hs = dalloc<float>(r * fs);
    ds = dalloc<float>(r * D.H);
    emb4 = dalloc<float>(r * D.HCH);
    emb = dalloc<float>(r * D.H);
    keyb = dalloc<float>(r * D.HCH);
    valb = dalloc<float>(r * D.H);
    gvn_buf = dalloc<float>(r * D.HCH);
    sig_buf = dalloc<float>(2 * r * D.HC);  // sig, then rv
    logits = dalloc<float>((vx_s7_opt_on() && non_terminal_stage) ? 1 : r * D.vocab);
    logits_local = dalloc<float>((tp_dense_active && tp_head_nrows > 0) ? r * static_cast<size_t>(tp_head_nrows) : 1);
    am_v = dalloc<float>(r * kArgmaxParts);
    am_i = dalloc<int32_t>(r * kArgmaxParts);
    wlist = dalloc<exec::WorkDesc>(C);
    wlist_hdr = dalloc<exec::WorkList>(1);
    const bool s3_active = std::find(cfg.tracks_off.begin(), cfg.tracks_off.end(), "s3") == cfg.tracks_off.end();
    const bool s3_skipped = [&] {
      const std::string s3_str = (cfg.track_opts.count("s3") ? cfg.track_opts.at("s3") + ";" : std::string()) +
                                 (std::getenv("VX_S3") ? std::getenv("VX_S3") : "");
      std::stringstream ss(s3_str);
      std::string kv;
      while (std::getline(ss, kv, ';')) {
        const size_t b = kv.find_first_not_of(" \t\r\n");
        if (b == std::string::npos) continue;
        const size_t e = kv.find_last_not_of(" \t\r\n");
        std::string tok = kv.substr(b, e - b + 1);
        for (char& ch : tok)
          if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        if (tok == "off" || tok == "off=1" || tok == "off=true" || tok == "off=on" || tok == "off=yes") return true;
      }
      return false;
    }();
    staging = dalloc<uint8_t>(((vx_s7_opt_on() && s3_active && !s3_skipped) || cfg.ep_world > 1) ? 256 : slot_bytes * static_cast<size_t>(sc.staging_slots));
    pstats = dalloc<sd::PlanStats>(stats_layer_cap);
  }

  void alloc_scratch() {
    const int S = (pw_deep_alloc() || (pw_alloc_overlap() && tp_dense_active)) ? 8 * Rm : (pw_alloc_overlap() ? 2 * Rm : Rm);  // L1: speculative window overlap slots
    if (pw_alloc_overlap()) pw_alloc();
    scr.n_slots = S;
    scr.n_save = sc.max_save;
    const size_t n_kv = static_cast<size_t>(n_qsa) * S * D.kv_heads * D.hd;
    scr.k = dalloc<uint8_t>(static_cast<size_t>(kv_k_span_bytes(kv_mode, n_kv)));
    scr.v = dalloc<uint8_t>(static_cast<size_t>(kv_v_span_bytes(kv_mode, n_kv)));
    if (const size_t ksb = static_cast<size_t>(kv_k_scale_span_bytes(kv_mode, n_kv)); ksb > 0) {
      scr.k_scale = reinterpret_cast<__half*>(dalloc<uint8_t>(ksb));
    }
    if (const size_t vsb = static_cast<size_t>(kv_v_scale_span_bytes(kv_mode, n_kv)); vsb > 0) {
      scr.v_scale = reinterpret_cast<__half*>(dalloc<uint8_t>(vsb));
    }
    if (kv_qjl_env_enabled() && kv_mode == KvMode::Q4) {
      if (const size_t qjlb = static_cast<size_t>(kv_qjl_span_bytes(kv_mode, n_kv)); qjlb > 0) {
        scr.k_qjl = reinterpret_cast<uint32_t*>(dalloc<uint8_t>(qjlb));
      }
    }
    scr.rk = dalloc<float>(static_cast<size_t>(n_qsa) * S * D.ix_dim);
    a2_chunks = (sel_stride + kern::dense::kQsaChunk - 1) / kern::dense::kQsaChunk;
    {
      const size_t q_a2 = static_cast<size_t>(!non_terminal_stage ? D_full.q_heads : D.q_heads);
      const size_t ar = static_cast<size_t>(max_rows_all) * q_a2 * a2_chunks;
      a2_o = dalloc<float>(ar * D.hd);
      a2_ml = dalloc<float>(ar * 2);
    }
    scr.pooled = dalloc<float>(static_cast<size_t>(n_qsa) * S * D.ix_dim);
    const size_t gkv_dim = static_cast<size_t>(D.conv_dim - D.k_heads * D.kd);
    if (gdn_state_fp16 && n_gdn > 0) {
      gdn_gx_bounce = dalloc<float>(static_cast<size_t>(S) * D.conv_dim);
      gdn_gkv_bounce = dalloc<float>(static_cast<size_t>(S) * gkv_dim);
      scr_gx_f16 = dalloc<__half>(static_cast<size_t>(n_gdn) * S * D.conv_dim);
      scr_gkv_f16 = dalloc<__half>(static_cast<size_t>(n_gdn) * S * gkv_dim);
      scr.gx = gdn_gx_bounce;
      scr.gkv = gdn_gkv_bounce;
    } else {
      scr.gx = dalloc<float>(static_cast<size_t>(n_gdn) * S * D.conv_dim);
      scr.gkv = dalloc<float>(static_cast<size_t>(n_gdn) * S * gkv_dim);
    }
    scr.gab = dalloc<float>(static_cast<size_t>(n_gdn) * S * 2 * D.v_heads);
    scr.frontier = dalloc<float>(static_cast<size_t>(std::max(1, sc.max_save)) * D.v_heads * D.kd * D.vd);
    scr.gvn = dalloc<float>(static_cast<size_t>(S) * D.HCH);
  }

  // ---- drafter --------------------------------------------------------------------------------------------------------
  void validate_draft_vocab_config() const {
    if (!sc.draft_vocab.empty() && (sc.drafter.empty() || sc.draft_with_main_head))
      fail("spec: draft-vocab requires a drafter draft_head tensor and cannot be combined with main-head");
  }
  void check_vocab_upload(const std::vector<int32_t>& ids, const std::vector<uint8_t>& packed) {
    // This fixture is requested only by `check`, never by the benchmark or sizing-only admission pass.
    std::vector<uint8_t> readback(std::min<size_t>(packed.size(), 4 * 1024 * 1024));
    for (size_t off = 0; off < packed.size(); off += readback.size()) {
      const size_t n = std::min(readback.size(), packed.size() - off);
      VX_CK(cudaMemcpy(readback.data(), static_cast<const uint8_t*>(m_head.d) + off, n, cudaMemcpyDeviceToHost));
      if (std::memcmp(readback.data(), packed.data() + off, n)) fail("spec: C2 device head bytes differ at chunk {}", off);
    }
    std::vector<int32_t> device_ids(ids.size());
    VX_CK(cudaMemcpy(device_ids.data(), m_vocab_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (device_ids != ids) fail("spec: C2 device global-ID map differs");
    const int R = std::min(3, max_rows_all), live = std::min(2, R), N = static_cast<int>(ids.size());
    std::vector<float> compact(static_cast<size_t>(R) * N);
    for (int r = 0; r < R; ++r) for (int i = 0; i < N; ++i)
      compact[static_cast<size_t>(r) * N + i] = static_cast<float>(i % 1024 - 512) + 0.25f * r;
    std::vector<float> global(static_cast<size_t>(R) * D.vocab, 12345.f);
    exec::WindowHeader hdr{}; hdr.n_rows = live;
    VX_CK(cudaMemcpy(d_hdr, &hdr, sizeof(hdr), cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(m_vocab_logits, compact.data(), compact.size() * sizeof(float), cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(logits, global.data(), global.size() * sizeof(float), cudaMemcpyHostToDevice));
    sd::draft_vocab_clear_kernel<<<dim3(16, R), 256>>>(d_hdr, logits, D.vocab); ck();
    sd::draft_vocab_scatter_kernel<<<dim3(16, R), 256>>>(d_hdr, m_vocab_logits, m_vocab_ids, N, D.vocab, logits); ck();
    VX_CK(cudaMemcpy(global.data(), logits, global.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int r = 0; r < R; ++r) {
      size_t at = 0;
      for (int id = 0; id < D.vocab; ++id) {
        const bool selected = at < ids.size() && ids[at] == id;
        const float expected = r >= live ? 12345.f : selected ? compact[static_cast<size_t>(r) * N + at] : -INFINITY;
        if (global[static_cast<size_t>(r) * D.vocab + id] != expected)
          fail("spec: C2 scatter differs at row {} global ID {}", r, id);
        if (selected) ++at;
      }
    }
    std::printf("C2 device check: original %s bytes=%zu map=%zu live_rows=%d padded_rows=%d global-ID scatter/-inf OK\n",
                ggml_type_name(m_head.type).data(), packed.size(), ids.size(), live, R - live);
  }
  void load_pph(const std::vector<int32_t>& ids) {
    if (tp_dense_active)
      fail("spec: --draft-pph requires an unsharded main head (incompatible with TP-dense)");
    std::ifstream f(sc.draft_pph, std::ios::binary);
    if (!f) fail("spec: cannot read the PPH file {}", sc.draft_pph);
    std::vector<uint8_t> all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (f.bad()) fail("spec: failed reading the PPH file {}", sc.draft_pph);
    // VXPPH001: header 24 B; VXPPH002: + float kappa (the tail correction) + 4 B pad
    const bool v2 = all.size() >= 32 && std::memcmp(all.data(), "VXPPH002", 8) == 0;
    if (!v2 && (all.size() < 24 || std::memcmp(all.data(), "VXPPH001", 8) != 0)) fail("spec: {} is not a VXPPH001/002 file", sc.draft_pph);
    int32_t hd[4];
    std::memcpy(hd, all.data() + 8, 16);
    const int V = hd[0], H = hd[1], r = hd[2];
    pph_kappa = 0.f;
    if (v2) std::memcpy(&pph_kappa, all.data() + 24, 4);
    if (!std::isfinite(pph_kappa)) fail("spec: PPH file {} has non-finite kappa", sc.draft_pph);
    if (D.H <= 0 || D.H > 2560) fail("spec: --draft-pph requires hidden <= 2560 (got {})", D.H);
    if (V < 64 || V > 65536) fail("spec: --draft-pph requires 64 <= V <= 65536 (got {})", V);
    if (H != D.H || V != static_cast<int>(ids.size()) || r <= 0 || r > 16384 || (r % 32) != 0)
      fail("spec: PPH file shape V {} H {} r {} vs draft vocabulary {} H {}", V, H, r, ids.size(), D.H);
    const size_t o_ids = v2 ? 32 : 24;
    const size_t o_p = o_ids + 4 * static_cast<size_t>(V);
    const size_t o_a = o_p + 2 * static_cast<size_t>(r) * static_cast<size_t>(H);
    const size_t a_row = static_cast<size_t>(r / 32) * 34;
    const size_t expected_bytes = o_a + a_row * static_cast<size_t>(V);
    if (all.size() != expected_bytes) fail("spec: PPH file {} has {} bytes, expected {}", sc.draft_pph, all.size(), expected_bytes);
    if (std::memcmp(all.data() + o_ids, ids.data(), 4 * static_cast<size_t>(V)) != 0) fail("spec: PPH file ids differ from the --draft-vocab ids");
    if (sc.draft_topk > sd::kPphM) fail("spec: --draft-pph serves draft-topk <= {}", sd::kPphM);
    pph_r = r, pph_V = V;
    m_pph_P.type = 30; m_pph_P.ncols = H; m_pph_P.nrows = r; m_pph_P.row_bytes = 2 * static_cast<int64_t>(H);
    m_pph_A.type = 8; m_pph_A.ncols = r; m_pph_A.nrows = V; m_pph_A.row_bytes = static_cast<int64_t>(a_row);
    uint8_t* dp = dalloc<uint8_t>(2 * static_cast<size_t>(r) * H + 16);
    uint8_t* da = dalloc<uint8_t>(a_row * V + 16);
    m_pph_P.d = dp; m_pph_A.d = da;
    m_vocab_ids = dalloc<int32_t>(ids.size());
    const size_t R = static_cast<size_t>(max_rows_all);
    pph_g = dalloc<float>(R * r);
    pph_z = dalloc<float>(R * V);
    pph_smax = dalloc<float>(R * sd::kPphSlices);
    pph_ssum = dalloc<float>(R * sd::kPphSlices);
    pph_cval = dalloc<float>(R * sd::kPphPool);
    pph_cidx = dalloc<int32_t>(R * sd::kPphPool);
    mtp_bytes += 2 * static_cast<uint64_t>(r) * H + a_row * V;
    if (!sizing_only) {
      VX_CK(cudaMemcpy(dp, all.data() + o_p, 2 * static_cast<size_t>(r) * H, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(da, all.data() + o_a, a_row * V, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(m_vocab_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    m_pph = true;
  }
  void upload_draft_head(const gguf::ModelFiles& head_mf, const std::string& head_name) {
    const uint64_t before_head = bytes;
    m_head_tp = false;
    m_use_compact_vocab = false;
    m_head_off = 0;
    m_head_full_rows = 0;
    m_vocab_logits_local = nullptr;
    const auto* t = head_mf.tensor(head_name);
    if (!t) fail("spec: drafter head tensor {} missing", head_name);
    const uint32_t mtp_rq = kern::dense::parse_requant_fmt(std::getenv("VX_MTP_HEAD_RQ"));
    const bool do_rq = (mtp_rq != 0u && t->type == T_Q8_0 && (D.H % 256) == 0);
    if (sc.draft_vocab.empty()) {
      m_head_full_rows = D.vocab;
      const bool shard_head = m_tp_active && (D.vocab % (m_tp_world * 4)) == 0;
      m_head_tp = shard_head;
      const int loc_rows = shard_head ? (D.vocab / m_tp_world) : D.vocab;
      m_head_off = shard_head ? (m_tp_rank * loc_rows) : 0;
      if (do_rq) {
        const size_t src_rb = static_cast<size_t>(D.H / 32) * 34u;
        const size_t dst_rb = kern::dense::requant_k_row_bytes(mtp_rq, D.H);
        const size_t nbytes = dst_rb * static_cast<size_t>(loc_rows);
        bool fresh = true;
        const std::string key = std::format("t:{}:rs{}_{}:rq{}", head_name, m_head_off, loc_rows, mtp_rq);
        uint8_t* d = walloc<uint8_t>(wkey(key), nbytes + 64, &fresh);
        if (!sizing_only && fresh) {
          std::vector<uint8_t> rq_buf(nbytes);
          const uint8_t* src_ptr = head_mf.tensor_data(*t) + static_cast<size_t>(m_head_off) * src_rb;
          kern::dense::requant_q8_0_mat_parallel(src_ptr, loc_rows, D.H, mtp_rq, rq_buf.data());
          VX_CK(cudaMemcpy(d, rq_buf.data(), nbytes, cudaMemcpyHostToDevice));
        }
        m_head.d = d;
        m_head.type = mtp_rq;
        m_head.ncols = D.H;
        m_head.nrows = loc_rows;
        m_head.row_bytes = static_cast<int64_t>(dst_rb);
        mtp_bytes += nbytes;
        if (shard_head) m_vocab_logits_local = logits_local;
      } else if (shard_head) {
        upload_row_slice_from(head_mf, head_name, m_head, m_head_off, loc_rows);
        m_vocab_logits_local = logits_local;
      } else {
        upload_from(head_mf, head_name, m_head);
      }
      m_head_alloc_bytes = bytes - before_head;
      return;
    }
    if (t->shape.size() != 2 || t->shape[0] != static_cast<uint64_t>(D.H) ||
        t->shape[1] != static_cast<uint64_t>(D.vocab))
      fail("spec: C2 draft-vocab expects a [hidden={}, vocab={}] {} tensor, got rank {} (type {})",
           D.H, D.vocab, head_name, t->shape.size(), ggml_type_name(t->type));
    auto selection = internal::read_draft_vocab(sc.draft_vocab, D.vocab);
    m_vocab_sha256 = selection.sha256;
    if (!sc.draft_pph.empty()) {  // the preview basis replaces the compact head (the drafter file is not changed)
      load_pph(selection.ids);
      m_head_alloc_bytes = bytes - before_head;
      return;
    }
    const auto rb_opt = ggml_tensor_bytes(t->type, t->shape[0]);
    if (!rb_opt || !quant::dequant_supported(t->type) || !kern::gemv_supported(static_cast<int>(t->type)))
      fail("spec: --draft-vocab does not support {} format {} (ggml type {}, hidden {}); rebuild drafter with a GEMV-supported head format (e.g. Q4_K, Q5_K, Q6_K, Q8_0)",
           head_name, ggml_type_name(t->type), t->type, D.H);
    const size_t row_bytes = static_cast<size_t>(*rb_opt);
    if (t->nbytes != row_bytes * static_cast<size_t>(D.vocab)) fail("spec: C2 head row-byte layout differs");
    m_use_compact_vocab = true;
    m_vocab_sorted = !selection.ids.empty();
    for (size_t i = 1; i < selection.ids.size() && m_vocab_sorted; ++i)
      if (selection.ids[i] <= selection.ids[i - 1]) m_vocab_sorted = false;
    m_head_full_rows = static_cast<int>(selection.ids.size());
    const bool shard_head = m_tp_active && (m_head_full_rows % (m_tp_world * 4)) == 0;
    m_head_tp = shard_head;
    const int loc_rows = shard_head ? (m_head_full_rows / m_tp_world) : m_head_full_rows;
    m_head_off = shard_head ? (m_tp_rank * loc_rows) : 0;
    const uint32_t dst_type = do_rq ? mtp_rq : t->type;
    const size_t dst_row_bytes = do_rq ? kern::dense::requant_k_row_bytes(mtp_rq, D.H) : row_bytes;
    const size_t head_bytes = dst_row_bytes * static_cast<size_t>(loc_rows);
    bool head_fresh = true, ids_fresh = true;
    const std::string rq_tag = do_rq ? std::format(":rq{}", mtp_rq) : std::string();
    const std::string hkey = shard_head
        ? std::format("head:{}:{}:r{}of{}{}", head_name, m_vocab_sha256, m_tp_rank, m_tp_world, rq_tag)
        : ("head:" + head_name + ":" + m_vocab_sha256 + rq_tag);
    uint8_t* device_head = walloc<uint8_t>(wkey(hkey), head_bytes + 16, &head_fresh);
    m_head_alloc_bytes = bytes - before_head;
    m_head.d = device_head; m_head.type = dst_type; m_head.ncols = D.H;
    m_head.nrows = loc_rows; m_head.row_bytes = static_cast<int64_t>(dst_row_bytes);
    const uint64_t before_map = bytes;
    if (!shard_head || !non_terminal_stage || !sc.lang_guard_ban_bits.empty() || !sc.lang_guard_en_soft_bits.empty())
      m_vocab_ids = walloc<int32_t>(wkey("ids:" + m_vocab_sha256), selection.ids.size(), &ids_fresh);
    m_vocab_map_alloc_bytes = bytes - before_map;
    const uint64_t before_logits = bytes;
    if (shard_head) m_vocab_logits_local = dalloc<float>(static_cast<size_t>(max_rows_all) * static_cast<size_t>(loc_rows));
    if (!shard_head || !non_terminal_stage)
      m_vocab_logits = dalloc<float>(static_cast<size_t>(max_rows_all) * selection.ids.size());
    m_vocab_logits_alloc_bytes = bytes - before_logits;
    const int tk = std::max(1, sc.draft_topk);
    std::vector<int32_t> tf_idx;
    const bool tf_fits = (!shard_head || !non_terminal_stage) &&
                         selection.ids.size() <= static_cast<size_t>(sd::kTopkFastA) * 256 * sd::kTopkFastV &&
                         tk <= sd::kTopkFastKMax;
    if (tf_fits) tf_idx = sd::topk_fast_table(selection.ids, m_tf.J);
    if (m_tf.J > 0) {  // counted with the logits block (map + candidates, ~0.4 MB)
      const size_t r = static_cast<size_t>(max_rows_all);
      int32_t* idx = dalloc<int32_t>(tf_idx.size());
      m_tf.cmax = dalloc<float>(r * sd::kTopkFastA);
      m_tf.cval = dalloc<float>(r * sd::kTopkFastA * tk);
      m_tf.cid = dalloc<int32_t>(r * sd::kTopkFastA * tk);
      m_tf.wsum = dalloc<float>(r * 32);
      m_tf.cnt = dalloc<uint32_t>(r);
      m_tf.idx = idx;
      m_vocab_logits_alloc_bytes = bytes - before_logits;
    }
    mtp_bytes += head_bytes;
    if (!sizing_only) {
      const uint8_t* original = head_mf.tensor_data(*t);
      const size_t raw_head_bytes = row_bytes * static_cast<size_t>(loc_rows);
      std::vector<uint8_t> packed(raw_head_bytes);
      for (int i = 0; i < loc_rows; ++i)
        std::memcpy(packed.data() + static_cast<size_t>(i) * row_bytes,
                    original + static_cast<size_t>(selection.ids[static_cast<size_t>(m_head_off + i)]) * row_bytes, row_bytes);
      std::vector<uint8_t> rq_packed;
      if (do_rq) {
        rq_packed.resize(head_bytes);
        kern::dense::requant_q8_0_mat_parallel(packed.data(), loc_rows, D.H, mtp_rq, rq_packed.data());
      }
      const std::vector<uint8_t>& upload_buf = do_rq ? rq_packed : packed;
      if (head_fresh) VX_CK(cudaMemcpy(device_head, upload_buf.data(), upload_buf.size(), cudaMemcpyHostToDevice));
      if (m_vocab_ids && ids_fresh)
        VX_CK(cudaMemcpy(m_vocab_ids, selection.ids.data(), selection.ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
      if (m_tf.idx)
        VX_CK(cudaMemcpy(const_cast<int32_t*>(m_tf.idx), tf_idx.data(), tf_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
      if (sc.check_draft_vocab && !shard_head && !non_terminal_stage) check_vocab_upload(selection.ids, upload_buf);
    }
  }
  const gguf::TensorInfo* dt(const std::string& n) const {
    const auto* t = dsrc().tensor(n);
    if (!t) fail("spec: drafter tensor {} missing", n);
    return t;
  }
  void upload_from(const gguf::ModelFiles& src_mf, const std::string& n, gpu::W& w) {
    const auto* t = src_mf.tensor(n);
    if (!t) fail("spec: drafter tensor {} missing", n);
    if (t->shape.empty() || t->shape.at(0) == 0 || (t->shape.at(0) % 32) != 0)
      fail("spec: drafter tensor {} has invalid width {} (must be a multiple of 32)", n, t->shape.empty() ? 0 : t->shape.at(0));
    const auto rb_opt = ggml_tensor_bytes(t->type, t->shape.at(0));
    if (!rb_opt || !kern::deq32_rt_supported(static_cast<int>(t->type)))
      fail("spec: drafter tensor {} uses unsupported format {} (ncols {})", n, ggml_type_name(t->type), t->shape.at(0));
    bool fresh = true;
    uint8_t* d = walloc<uint8_t>(wkey("t:" + n), t->nbytes + 64, &fresh);
    if (!sizing_only && fresh) VX_CK(cudaMemcpy(d, src_mf.tensor_data(*t), t->nbytes, cudaMemcpyHostToDevice));
    w.d = d;
    w.type = t->type;
    w.ncols = static_cast<int>(t->shape.at(0));
    w.nrows = static_cast<int>(t->n_elems / t->shape.at(0));
    w.row_bytes = static_cast<int64_t>(*rb_opt);
    mtp_bytes += t->nbytes;
  }
  void upload(const std::string& n, gpu::W& w) { upload_from(dsrc(), n, w); }
  void upload_row_slice_from(const gguf::ModelFiles& src_mf, const std::string& n, gpu::W& w, int row0, int nrows) {
    const auto* t = src_mf.tensor(n);
    if (!t) fail("spec: drafter tensor {} missing", n);
    const auto rb_opt = ggml_tensor_bytes(t->type, t->shape.at(0));
    if (!rb_opt || !kern::deq32_rt_supported(static_cast<int>(t->type)))
      fail("spec: drafter tensor {} uses unsupported format {}", n, ggml_type_name(t->type));
    const size_t rb = static_cast<size_t>(*rb_opt);
    const size_t nbytes = rb * static_cast<size_t>(nrows);
    bool fresh = true;
    const std::string key = std::format("t:{}:rs{}_{}", n, row0, nrows);
    uint8_t* d = walloc<uint8_t>(wkey(key), nbytes + 64, &fresh);
    if (!sizing_only && fresh)
      VX_CK(cudaMemcpy(d, src_mf.tensor_data(*t) + static_cast<size_t>(row0) * rb, nbytes, cudaMemcpyHostToDevice));
    w.d = d;
    w.type = t->type;
    w.ncols = static_cast<int>(t->shape.at(0));
    w.nrows = nrows;
    w.row_bytes = static_cast<int64_t>(rb);
    mtp_bytes += nbytes;
  }
  void upload_row_slice(const std::string& n, gpu::W& w, int row0, int nrows) {
    upload_row_slice_from(dsrc(), n, w, row0, nrows);
  }
  void upload_col_slice(const std::string& n, gpu::W& w, int col0, int ncols) {
    const auto* t = dt(n);
    const int full_cols = static_cast<int>(t->shape.at(0));
    const int nrows = static_cast<int>(t->n_elems / t->shape.at(0));
    const auto rb_full_opt = ggml_tensor_bytes(t->type, static_cast<uint64_t>(full_cols));
    const auto rb_loc_opt = ggml_tensor_bytes(t->type, static_cast<uint64_t>(ncols));
    const auto off_opt = col0 > 0 ? ggml_tensor_bytes(t->type, static_cast<uint64_t>(col0)) : std::optional<uint64_t>(0);
    if (!rb_full_opt || !rb_loc_opt || !off_opt || !kern::deq32_rt_supported(static_cast<int>(t->type)))
      fail("spec: drafter tensor {} cannot col-slice [{}, +{})", n, col0, ncols);
    const size_t rb_full = static_cast<size_t>(*rb_full_opt);
    const size_t rb_loc = static_cast<size_t>(*rb_loc_opt);
    const size_t col_off_b = static_cast<size_t>(*off_opt);
    const size_t nbytes = rb_loc * static_cast<size_t>(nrows);
    bool fresh = true;
    const std::string key = std::format("t:{}:cs{}_{}", n, col0, ncols);
    uint8_t* d = walloc<uint8_t>(wkey(key), nbytes + 64, &fresh);
    if (!sizing_only && fresh) {
      std::vector<uint8_t> tmp(nbytes);
      const uint8_t* src = dsrc().tensor_data(*t);
      for (int r = 0; r < nrows; ++r)
        std::memcpy(tmp.data() + static_cast<size_t>(r) * rb_loc, src + static_cast<size_t>(r) * rb_full + col_off_b, rb_loc);
      VX_CK(cudaMemcpy(d, tmp.data(), nbytes, cudaMemcpyHostToDevice));
    }
    w.d = d;
    w.type = t->type;
    w.ncols = ncols;
    w.nrows = nrows;
    w.row_bytes = static_cast<int64_t>(rb_loc);
    mtp_bytes += nbytes;
  }
  const float* upload_vec(const std::string& n) {
    const auto* t = dt(n);
    if (sizing_only) { mtp_bytes += t->n_elems * sizeof(float); return dalloc<float>(t->n_elems); }
    bool fresh = true;
    float* d = walloc<float>(wkey("v:" + n), t->n_elems, &fresh);
    if (fresh) {
      std::vector<float> v(t->n_elems);
      quant::dequant_row(t->type, dsrc().tensor_data(*t), v.data(), static_cast<int64_t>(t->n_elems));
      VX_CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    }
    mtp_bytes += t->n_elems * 4;
    return d;
  }
  void upload_hc_q8_slice(const std::string& n, int row0, int nrows, bool is_up, gpu::W& w) {
    const auto* t = dt(n);
    const int nc = static_cast<int>(t->shape.at(0));
    const int total_nr = static_cast<int>(t->n_elems / t->shape.at(0));
    const int nr = nrows > 0 ? nrows : total_nr;
    const uint64_t ne = static_cast<uint64_t>(nc) * static_cast<uint64_t>(nr);
    if (!m_hc_q8_want || t->type != T_BF16 || (nc % 32) != 0 || (ne % 32) != 0) {
      if (row0 == 0 && nr == total_nr) upload(n, w);
      else upload_row_slice(n, w, row0, nr);
      return;
    }
    const size_t q8bytes = static_cast<size_t>(ne / 32 * 34);
    const std::string key = wkey(row0 == 0 && nr == total_nr ? ("t:" + n + ":q8")
                                                             : std::format("t:{}:rs{}_{}:q8", n, row0, nr));
    bool fresh = true;
    uint8_t* d = walloc<uint8_t>(key, q8bytes + 64, &fresh);
    static std::mutex pos_mu;
    static std::unordered_map<std::string, uint8_t> pos_cache;
    bool pos_ok = false;
    if (!sizing_only) {
      if (fresh) {
        std::vector<uint8_t> q8buf(q8bytes);
        const uint16_t* src_bf16 = reinterpret_cast<const uint16_t*>(dsrc().tensor_data(*t)) + static_cast<size_t>(row0) * static_cast<size_t>(nc);
        kern::dense::bf16_to_q8_0(src_bf16, static_cast<int64_t>(ne), q8buf.data());
        VX_CK(cudaMemcpy(d, q8buf.data(), q8buf.size(), cudaMemcpyHostToDevice));
        pos_ok = is_up && gpu::Engine::Impl::hc_up_positive_scales(q8buf.data(), q8buf.size());
        std::lock_guard<std::mutex> lk(pos_mu);
        pos_cache[key] = pos_ok ? 1 : 0;
      } else if (is_up) {
        std::lock_guard<std::mutex> lk(pos_mu);
        auto it = pos_cache.find(key);
        pos_ok = (it != pos_cache.end() && it->second != 0);
      }
    }
    w.d = d;
    w.type = T_Q8_0;
    w.ncols = nc;
    w.nrows = nr;
    w.row_bytes = static_cast<int64_t>(nc / 32 * 34);
    w.hc_up_positive = is_up && pos_ok;
    mtp_bytes += q8bytes;
    m_hc_q8_active = true;
  }
  void upload_hc_q8(const std::string& n, bool is_up, gpu::W& w) {
    upload_hc_q8_slice(n, 0, 0, is_up, w);
  }
  void upload_f16(const std::string& n, gpu::W& w) {
    const auto* t = dt(n);
    const int nc = static_cast<int>(t->shape.at(0));
    const int nr = static_cast<int>(t->n_elems / t->shape.at(0));
    const bool use_f16 = cfg_default_fast &&
                         (kern::dense::hc_tc::router_f16_tc_on() || (kern::dense::p15::rtf16_on() && nc == 2560)) &&
                         t->type == T_BF16 && (nc % 32 == 0);
    if (!use_f16) {
      upload(n, w);
      return;
    }
    const size_t nbytes = static_cast<size_t>(t->nbytes);
    bool fresh = true;
    uint8_t* d = walloc<uint8_t>(wkey("t:" + n + ":f16"), nbytes + 64, &fresh);
    if (!sizing_only && fresh) {
      std::vector<uint16_t> f16buf(static_cast<size_t>(t->n_elems));
      kern::dense::bf16_to_f16(reinterpret_cast<const uint16_t*>(dsrc().tensor_data(*t)),
                               static_cast<int64_t>(t->n_elems), f16buf.data());
      VX_CK(cudaMemcpy(d, f16buf.data(), nbytes, cudaMemcpyHostToDevice));
    }
    w.d = d;
    w.type = T_F16;
    w.ncols = nc;
    w.nrows = nr;
    w.row_bytes = static_cast<int64_t>(nc) * 2;
    mtp_bytes += nbytes;
  }

  void upload_hc_q8s(const std::string& n, bool is_up, gpu::W& w) {
    const auto* t = dt(n);
    const int nc = static_cast<int>(t->shape.at(0));
    const int nr = static_cast<int>(t->n_elems / t->shape.at(0));
    const uint64_t ne = static_cast<uint64_t>(nc) * static_cast<uint64_t>(nr);
    const size_t q8bytes = static_cast<size_t>(ne / 32 * 34);
    const int up_rb = kern::dense::p15::q8s_up_row_bytes(nc);
    const size_t out_bytes = is_up ? (static_cast<size_t>(nr) * up_rb) : q8bytes;
    const std::string key = wkey("t:" + n + ":q8s");
    bool fresh = true;
    uint8_t* d = walloc<uint8_t>(key, out_bytes + 64, &fresh);
    if (!sizing_only && fresh) {
      std::vector<uint8_t> q8sbuf(out_bytes);
      if (t->type == T_Q8_0) {
        const uint8_t* raw_q8 = dsrc().tensor_data(*t);
        if (is_up) kern::dense::p15::pack_q8_to_q8s_up(raw_q8, q8sbuf.data(), nr, nc);
        else kern::dense::p15::pack_q8_to_q8s_down(raw_q8, q8sbuf.data(), nr, nc);
      } else {
        std::vector<uint8_t> q8buf(q8bytes);
        kern::dense::bf16_to_q8_0(reinterpret_cast<const uint16_t*>(dsrc().tensor_data(*t)),
                                  static_cast<int64_t>(ne), q8buf.data());
        if (is_up) kern::dense::p15::pack_q8_to_q8s_up(q8buf.data(), q8sbuf.data(), nr, nc);
        else kern::dense::p15::pack_q8_to_q8s_down(q8buf.data(), q8sbuf.data(), nr, nc);
      }
      VX_CK(cudaMemcpy(d, q8sbuf.data(), q8sbuf.size(), cudaMemcpyHostToDevice));
    }
    w.d = d;
    w.type = T_Q8_0;
    w.ncols = nc;
    w.nrows = nr;
    w.row_bytes = is_up ? up_rb : static_cast<int64_t>(nc / 32 * 34);
    w.hc_q8s = true;
    w.hc_up_positive = false;
    mtp_bytes += out_bytes;
    if (t->type == T_BF16) m_hc_q8_active = true;
  }
  void upload_hc_inj_f16(const std::string& n, gpu::W& w) {
    const auto* t = dt(n);
    const int nc = static_cast<int>(t->shape.at(0));
    const int nr = static_cast<int>(t->n_elems / t->shape.at(0));
    const size_t nbytes = static_cast<size_t>(t->nbytes);
    bool fresh = true;
    uint8_t* d = walloc<uint8_t>(wkey("t:" + n + ":f16"), nbytes + 64, &fresh);
    if (!sizing_only && fresh) {
      std::vector<uint16_t> f16buf(static_cast<size_t>(t->n_elems));
      kern::dense::bf16_to_f16(reinterpret_cast<const uint16_t*>(dsrc().tensor_data(*t)),
                               static_cast<int64_t>(t->n_elems), f16buf.data());
      VX_CK(cudaMemcpy(d, f16buf.data(), nbytes, cudaMemcpyHostToDevice));
    }
    w.d = d;
    w.type = T_F16;
    w.ncols = nc;
    w.nrows = nr;
    w.row_bytes = static_cast<int64_t>(nc) * 2;
    mtp_bytes += nbytes;
  }
  void upload_hc(const std::string& p, bool inject, gpu::HcW& h) {
    h.norm = upload_vec(p + ".norm");
    const auto* tdn = dt(p + ".down");
    const auto* tup = dt(p + ".up");
    const auto* tinj = inject ? dt(p + ".inject") : nullptr;
    const int exp_k = 4 * D.H, exp_m = D.H / 8;
    const bool dn_ok = (tdn->type == T_BF16 && m_hc_q8_want) || tdn->type == T_Q8_0;
    const bool up_ok = (tup->type == T_BF16 && m_hc_q8_want) || tup->type == T_Q8_0;
    const bool inj_ok = !inject || ((tinj->type == T_BF16 || tinj->type == T_F16 || tinj->type == T_F32 || tinj->type == T_Q8_0) &&
                                    static_cast<int>(tinj->shape.at(0)) == exp_k &&
                                    static_cast<int>(tinj->n_elems / tinj->shape.at(0)) == 4);
    const bool use_q8s = !cfg_tp_shard_hc && (D.H == 2560 || D.H == 2048) && D.HC == 4 &&
                         cfg_default_fast &&
                         kern::dense::p15::hc_q8s_on() &&
                         dn_ok && up_ok && inj_ok &&
                         static_cast<int>(tdn->shape.at(0)) == exp_k && static_cast<int>(tdn->n_elems / tdn->shape.at(0)) == exp_m &&
                         static_cast<int>(tup->shape.at(0)) == exp_m && static_cast<int>(tup->n_elems / tup->shape.at(0)) == exp_k;
    if (use_q8s) {
      upload_hc_q8s(p + ".down", false, h.down);
      upload_hc_q8s(p + ".up", true, h.up);
      h.has_inject = inject;
      if (inject) {
        if (tinj->type == T_BF16) upload_hc_inj_f16(p + ".inject", h.inject);
        else upload(p + ".inject", h.inject);
      }
      return;
    }
    upload_hc_q8(p + ".down", false, h.down);
    upload_hc_q8(p + ".up", true, h.up);
    h.has_inject = inject;
    if (inject) upload(p + ".inject", h.inject);
  }
  void upload_hc_gguf(const std::string& norm_n, const std::string& down_n, const std::string& up_n,
                      const std::string& inj_n, const std::string& merged_n, bool inject, gpu::HcW& h) {
    h.norm = upload_vec(norm_n);
    h.has_inject = inject;
    if (inject && !merged_n.empty()) {
      const auto* tm = dt(merged_n);
      const int total_rows = static_cast<int>(tm->n_elems / tm->shape.at(0));
      const int lr = total_rows - D.HC;
      upload_hc_q8_slice(merged_n, 0, lr, false, h.down);
      upload_hc_q8(up_n, true, h.up);
      upload_row_slice(merged_n, h.inject, lr, D.HC);
    } else {
      const auto* tdn = dt(down_n);
      const auto* tup = dt(up_n);
      const auto* tinj = inject ? dt(inj_n) : nullptr;
      const int exp_k = 4 * D.H, exp_m = D.H / 8;
      const bool dn_ok = (tdn->type == T_BF16 && m_hc_q8_want) || tdn->type == T_Q8_0;
      const bool up_ok = (tup->type == T_BF16 && m_hc_q8_want) || tup->type == T_Q8_0;
      const bool inj_ok = !inject || ((tinj->type == T_BF16 || tinj->type == T_F16 || tinj->type == T_F32 || tinj->type == T_Q8_0) &&
                                      static_cast<int>(tinj->shape.at(0)) == exp_k &&
                                      static_cast<int>(tinj->n_elems / tinj->shape.at(0)) == 4);
      const bool use_q8s = !cfg_tp_shard_hc && (D.H == 2560 || D.H == 2048) && D.HC == 4 &&
                           cfg_default_fast &&
                           kern::dense::p15::hc_q8s_on() &&
                           dn_ok && up_ok && inj_ok &&
                           static_cast<int>(tdn->shape.at(0)) == exp_k && static_cast<int>(tdn->n_elems / tdn->shape.at(0)) == exp_m &&
                           static_cast<int>(tup->shape.at(0)) == exp_m && static_cast<int>(tup->n_elems / tup->shape.at(0)) == exp_k;
      if (use_q8s) {
        upload_hc_q8s(down_n, false, h.down);
        upload_hc_q8s(up_n, true, h.up);
        if (inject) {
          if (tinj->type == T_BF16) upload_hc_inj_f16(inj_n, h.inject);
          else upload(inj_n, h.inject);
        }
        return;
      }
      upload_hc_q8(down_n, false, h.down);
      upload_hc_q8(up_n, true, h.up);
      if (inject) upload(inj_n, h.inject);
    }
  }
  void load_drafter(const gguf::ModelFiles& main, int preferred_mtp_layer = -1) {
    if (sc.drafter_fingerprint.empty()) {
      if (const char* efp = std::getenv("VX_DRAFTER_FINGERPRINT"); efp && *efp) {
        sc.drafter_fingerprint = efp;
      }
    }
    const bool is_embedded = (sc.drafter == "@embedded" || sc.drafter == "embedded");
    if (is_embedded) {
      dmf.reset();
      dmf_embedded = &main;
    } else {
      dmf_embedded = nullptr;
      dmf = std::make_unique<gguf::ModelFiles>(open_drafter(sc.drafter, sc.drafter_fingerprint));
    }
    const gguf::ModelFiles& src = dsrc();
    const bool is_vxd = !is_embedded && (src.tensor("mtp.fc_e") != nullptr);
    const int mtp_layer = is_vxd ? -1 : find_gguf_mtp_layer(src, preferred_mtp_layer);
    if (!is_vxd && mtp_layer < 0)
      fail("spec: drafter {} contains neither .vxd tensors (mtp.fc_e) nor an embedded GGUF MTP block (blk.<L>.nextn.eh_proj)",
           sc.drafter);
    const std::string gpref = is_vxd ? std::string() : ("blk." + std::to_string(mtp_layer) + ".");
    auto gname = [&](const std::string& base) -> std::string {
      if (src.tensor(base + ".weight")) return base + ".weight";
      if (src.tensor(base)) return base;
      fail("spec: drafter {} missing GGUF MTP tensor {}[.weight]", sc.drafter, base);
    };
    auto gname_opt = [&](const std::string& base) -> std::string {
      if (src.tensor(base + ".weight")) return base + ".weight";
      if (src.tensor(base)) return base;
      return {};
    };
    if (is_embedded) {
      const std::string actual_fp = gguf_drafter_content_fingerprint(src, mtp_layer, true, &main);
      if (!sc.drafter_fingerprint.empty() && sc.drafter_fingerprint != actual_fp)
        fail("spec: @embedded drafter fingerprint {} != expected {}", actual_fp, sc.drafter_fingerprint);
      sc.drafter_fingerprint = actual_fp;
    } else if (sc.drafter_fingerprint.empty()) {
      if (const auto* fp = src.kv("vx.drafter.fingerprint");
          fp && fp->type == gguf::ValueType::STRING && !fp->s.empty()) {
        sc.drafter_fingerprint = fp->s;
      } else if (!is_vxd) {
        sc.drafter_fingerprint = gguf_drafter_content_fingerprint(src, mtp_layer, false, &main);
      }
    }
    const auto* main_embd = main.tensor("token_embd.weight");
    if (!main_embd) main_embd = main.tensor("token_embd");
    const auto* main_out = main.tensor("output.weight");
    if (!main_out) main_out = main.tensor("output");
    if (!main_out) main_out = main_embd;
    const uint64_t main_h = (main_out && !main_out->shape.empty()) ? main_out->shape[0] : static_cast<uint64_t>(D.H);
    const uint64_t main_vocab = (main_out && !main_out->shape.empty() && main_out->shape[0] > 0)
                                    ? (main_out->n_elems / main_out->shape[0])
                                    : static_cast<uint64_t>(D.vocab);
    if (main_h != static_cast<uint64_t>(D.H) || main_vocab != static_cast<uint64_t>(D.vocab))
      fail("spec: main model head shape [{}, {}] disagrees with runtime dims [hidden={}, vocab={}]",
           main_h, main_vocab, D.H, D.vocab);
    check_drafter_matches_model(src, main, sc.drafter);
    const std::string n_eh = is_vxd ? std::string() : gname(gpref + "nextn.eh_proj");
    const std::string n_ne = is_vxd ? "mtp.norm_emb" : gname(gpref + "nextn.enorm");
    const std::string n_nh = is_vxd ? "mtp.norm_hid" : gname(gpref + "nextn.hnorm");
    const std::string n_q = is_vxd ? "mtp.attn_q" : gname(gpref + "attn_q");
    const std::string n_k = is_vxd ? "mtp.attn_k" : gname(gpref + "attn_k");
    const std::string n_v = is_vxd ? "mtp.attn_v" : gname(gpref + "attn_v");
    const std::string n_o = is_vxd ? "mtp.attn_o" : gname(gpref + "attn_output");
    const std::string n_qn = is_vxd ? "mtp.attn_q_norm" : gname(gpref + "attn_q_norm");
    const std::string n_kn = is_vxd ? "mtp.attn_k_norm" : gname(gpref + "attn_k_norm");
    const std::string n_ixq = is_vxd ? "mtp.ix_q" : gname(gpref + "indexer.q_proj");
    const std::string n_ixk = is_vxd ? "mtp.ix_k" : gname(gpref + "indexer.k_proj");
    const std::string n_ixqn = is_vxd ? "mtp.ix_q_norm" : gname(gpref + "indexer.q_norm");
    const std::string n_ixkn = is_vxd ? "mtp.ix_k_norm" : gname(gpref + "indexer.k_norm");
    const std::string n_rt = is_vxd ? "mtp.router" : gname(gpref + "ffn_gate_inp");
    const std::string n_shgi = is_vxd ? "mtp.shexp_gate_inp" : gname(gpref + "ffn_gate_inp_shexp");
    const std::string n_shg = is_vxd ? "mtp.shexp_gate" : gname(gpref + "ffn_gate_shexp");
    const std::string n_shu = is_vxd ? "mtp.shexp_up" : gname(gpref + "ffn_up_shexp");
    const std::string n_shd = is_vxd ? "mtp.shexp_down" : gname(gpref + "ffn_down_shexp");
    const std::string n_eg = is_vxd ? "mtp.exp_gate" : gname(gpref + "ffn_gate_exps");
    const std::string n_eu = is_vxd ? "mtp.exp_up" : gname(gpref + "ffn_up_exps");
    const std::string n_ed = is_vxd ? "mtp.exp_down" : gname(gpref + "ffn_down_exps");
    const std::string n_hcm_n = is_vxd ? std::string() : gname(gpref + "nextn.hc_head_norm");
    const std::string n_hcm_d = is_vxd ? std::string() : gname(gpref + "nextn.hc_head_down");
    const std::string n_hcm_u = is_vxd ? std::string() : gname(gpref + "nextn.hc_head_up");
    const std::string n_hca_n = is_vxd ? std::string() : gname(gpref + "hc_attn_norm");
    const std::string n_hca_u = is_vxd ? std::string() : gname(gpref + "hc_attn_up");
    const std::string n_hca_m = is_vxd ? std::string() : gname_opt(gpref + "hc_attn_down_inject");
    const std::string n_hca_d = (!is_vxd && n_hca_m.empty()) ? gname(gpref + "hc_attn_down") : std::string();
    const std::string n_hca_i = (!is_vxd && n_hca_m.empty()) ? gname(gpref + "hc_attn_inject") : std::string();
    const std::string n_hcf_n = is_vxd ? std::string() : gname(gpref + "hc_ffn_norm");
    const std::string n_hcf_u = is_vxd ? std::string() : gname(gpref + "hc_ffn_up");
    const std::string n_hcf_m = is_vxd ? std::string() : gname_opt(gpref + "hc_ffn_down_inject");
    const std::string n_hcf_d = (!is_vxd && n_hcf_m.empty()) ? gname(gpref + "hc_ffn_down") : std::string();
    const std::string n_hcf_i = (!is_vxd && n_hcf_m.empty()) ? gname(gpref + "hc_ffn_inject") : std::string();
    {
      const auto* d_ne = dt(n_ne);
      const auto* d_nh = dt(n_nh);
      const auto* d_rt = dt(n_rt);
      if (is_vxd) {
        const auto* d_fce = dt("mtp.fc_e");
        const auto* d_fch = dt("mtp.fc_h");
        if (d_fce->shape.size() != 2 || d_fce->shape[0] != main_h || d_fce->shape[1] != main_h ||
            d_fch->shape.size() != 2 || d_fch->shape[0] != main_h || d_fch->shape[1] != main_h ||
            d_ne->n_elems != main_h)
          fail("spec: drafter {} n_embd mismatch (drafter fc_e=[{},{}], norm_emb={}; main n_embd={})",
               sc.drafter, d_fce->shape.empty() ? 0 : d_fce->shape[0],
               d_fce->shape.size() > 1 ? d_fce->shape[1] : 0, d_ne->n_elems, main_h);
      } else {
        const auto* d_eh = dt(n_eh);
        if (d_eh->shape.size() != 2 || d_eh->shape[0] != 2 * main_h || d_eh->shape[1] != main_h ||
            d_ne->n_elems != main_h)
          fail("spec: drafter {} eh_proj shape [{},{}] / enorm {} mismatches main n_embd={}",
               sc.drafter, d_eh->shape.empty() ? 0 : d_eh->shape[0],
               d_eh->shape.size() > 1 ? d_eh->shape[1] : 0, d_ne->n_elems, main_h);
      }
      const uint64_t want_hch = static_cast<uint64_t>(D.HCH);
      const uint64_t d_hc = main_h > 0 ? (d_nh->n_elems / main_h) : 0;
      if (d_nh->n_elems != want_hch)
        fail("spec: drafter {} hc_count mismatch (drafter norm_hid={} -> hc_count={}; main hc_count={}, HCH={})",
             sc.drafter, d_nh->n_elems, d_hc, D.HC, want_hch);
      auto check_hc = [&](const std::string& tn_s, const std::string& td_s, const std::string& tu_s,
                          const std::string& ti_s, const std::string& tm_s, bool has_inj) {
        const auto* tn = dt(tn_s);
        const auto* tu = dt(tu_s);
        if (tn->n_elems != want_hch)
          fail("spec: drafter {} {} has {} elements (expected {})", sc.drafter, tn_s, tn->n_elems, want_hch);
        uint64_t low = 0;
        if (has_inj && !tm_s.empty()) {
          const auto* tm = dt(tm_s);
          const uint64_t tot = (tm->shape.size() == 2 && tm->shape[0] > 0) ? (tm->n_elems / tm->shape[0]) : 0;
          if (tm->shape.size() != 2 || tm->shape[0] != want_hch || tot <= static_cast<uint64_t>(D.HC))
            fail("spec: drafter {} {} shape invalid (expected [{}, lr+{}])", sc.drafter, tm_s, want_hch, D.HC);
          low = tot - static_cast<uint64_t>(D.HC);
        } else {
          const auto* td = dt(td_s);
          low = (td->shape.size() == 2 && td->shape[0] > 0) ? (td->n_elems / td->shape[0]) : 0;
          if (td->shape.size() != 2 || td->shape[0] != want_hch || low == 0 || low > static_cast<uint64_t>(t320_stride))
            fail("spec: drafter {} {} shape invalid (expected [{}, <={}])", sc.drafter, td_s, want_hch, t320_stride);
          if (has_inj) {
            const auto* ti = dt(ti_s);
            if (ti->shape.size() != 2 || ti->shape[0] != want_hch || (ti->n_elems / ti->shape[0]) != static_cast<uint64_t>(D.HC))
              fail("spec: drafter {} {} shape invalid (expected [{}, {}])", sc.drafter, ti_s, want_hch, D.HC);
          }
        }
        if (low == 0 || low > static_cast<uint64_t>(t320_stride))
          fail("spec: drafter {} HC low rank {} out of bounds (1..{})", sc.drafter, low, t320_stride);
        if (tu->shape.size() != 2 || tu->shape[0] != low || (tu->n_elems / tu->shape[0]) != want_hch)
          fail("spec: drafter {} {} shape invalid (expected [{}, {}])", sc.drafter, tu_s, low, want_hch);
      };
      if (is_vxd) {
        check_hc("mtp.hc_mix.norm", "mtp.hc_mix.down", "mtp.hc_mix.up", "", "", false);
        check_hc("mtp.hc_attn.norm", "mtp.hc_attn.down", "mtp.hc_attn.up", "mtp.hc_attn.inject", "", true);
        check_hc("mtp.hc_ffn.norm", "mtp.hc_ffn.down", "mtp.hc_ffn.up", "mtp.hc_ffn.inject", "", true);
      } else {
        check_hc(n_hcm_n, n_hcm_d, n_hcm_u, "", "", false);
        check_hc(n_hca_n, n_hca_d, n_hca_u, n_hca_i, n_hca_m, true);
        check_hc(n_hcf_n, n_hcf_d, n_hcf_u, n_hcf_i, n_hcf_m, true);
      }
      auto check_mat = [&](const std::string& name, uint64_t cols, uint64_t rows) {
        const auto* t = dt(name);
        const uint64_t tc = t->shape.empty() ? 0 : t->shape[0];
        const uint64_t tr = tc > 0 ? (t->n_elems / tc) : 0;
        const bool dim_ok = (rows == 1) ? (t->shape.size() == 1 || t->shape.size() == 2) : (t->shape.size() == 2);
        if (!dim_ok || tc != cols || tr != rows)
          fail("spec: drafter {} {} shape [{}, {}] mismatches expected [{}, {}]",
               sc.drafter, name, tc, tr, cols, rows);
      };
      auto check_vec = [&](const std::string& name, uint64_t elems) {
        const auto* t = dt(name);
        if (t->n_elems != elems)
          fail("spec: drafter {} {} length {} mismatches expected {}", sc.drafter, name, t->n_elems, elems);
      };
      const uint64_t qq = static_cast<uint64_t>(D_full.q_heads) * static_cast<uint64_t>(D_full.hd);
      const uint64_t kv_dim = static_cast<uint64_t>(D_full.kv_heads) * static_cast<uint64_t>(D_full.hd);
      check_mat(n_q, main_h, 2 * qq);
      check_mat(n_k, main_h, kv_dim);
      check_mat(n_v, main_h, kv_dim);
      check_mat(n_o, qq, main_h);
      check_vec(n_qn, static_cast<uint64_t>(D.hd));
      check_vec(n_kn, static_cast<uint64_t>(D.hd));
      check_mat(n_ixq, main_h, static_cast<uint64_t>(D.ix_heads) * static_cast<uint64_t>(D.ix_dim));
      check_mat(n_ixk, main_h, static_cast<uint64_t>(D.ix_dim));
      check_vec(n_ixqn, static_cast<uint64_t>(D.ix_dim));
      check_vec(n_ixkn, static_cast<uint64_t>(D.ix_dim));
      if (d_rt->shape.size() != 2 || d_rt->shape[0] != main_h || d_rt->shape[1] != static_cast<uint64_t>(D.n_expert))
        fail("spec: drafter {} router shape [{},{}] mismatches main [hidden={}, n_expert={}]",
             sc.drafter, d_rt->shape.empty() ? 0 : d_rt->shape[0],
             d_rt->shape.size() > 1 ? d_rt->shape[1] : 0, main_h, D.n_expert);
      check_mat(n_shgi, main_h, 1);
      const auto* d_sg = dt(n_shg);
      const uint64_t sh_ff = (!d_sg->shape.empty() && d_sg->shape[0] > 0) ? (d_sg->n_elems / d_sg->shape[0]) : 0;
      if (d_sg->shape.size() != 2 || d_sg->shape[0] != main_h || sh_ff == 0 || sh_ff > 640 * 4)
        fail("spec: drafter {} {} shape invalid (expected [{}, 1..2560])", sc.drafter, n_shg, main_h);
      check_mat(n_shu, main_h, sh_ff);
      check_mat(n_shd, sh_ff, main_h);
      if (is_vxd) {
        if (const auto* dh = src.tensor("draft_head")) {
          const uint64_t dh_h = dh->shape.empty() ? 0 : dh->shape[0];
          const uint64_t dh_v = (dh_h > 0) ? (dh->n_elems / dh_h) : 0;
          if (dh->shape.size() != 2 || dh_h != main_h || dh_v != main_vocab)
            fail("spec: drafter {} draft_head shape [{}, {}] mismatches main model [n_embd={}, vocab={}]",
                 sc.drafter, dh_h, dh_v, main_h, main_vocab);
        }
      }
    }
    if (is_vxd && !sc.draft_vocab.empty() && !src.tensor("draft_head"))
      fail("spec: draft-vocab needs the VXD draft_head tensor");
    if (is_vxd) {
      upload("mtp.fc_e", m_fc_e);
      upload("mtp.fc_h", m_fc_h);
    } else {
      upload_col_slice(n_eh, m_fc_e, 0, D.H);
      upload_col_slice(n_eh, m_fc_h, D.H, D.H);
    }
    m_norm_emb = upload_vec(n_ne);
    m_norm_hid = upload_vec(n_nh);
    if (is_vxd) {
      upload_hc("mtp.hc_mix", false, m_hc_mix);
      upload_hc("mtp.hc_attn", true, m_hc_attn);
      upload_hc("mtp.hc_ffn", true, m_hc_ffn);
    } else {
      upload_hc_gguf(n_hcm_n, n_hcm_d, n_hcm_u, "", "", false, m_hc_mix);
      upload_hc_gguf(n_hca_n, n_hca_d, n_hca_u, n_hca_i, n_hca_m, true, m_hc_attn);
      upload_hc_gguf(n_hcf_n, n_hcf_d, n_hcf_u, n_hcf_i, n_hcf_m, true, m_hc_ffn);
    }
    if (m_tp_active) {
      const int kv_h0 = (m_tp_rank * D_full.kv_heads) / m_tp_world;
      upload_row_slice(n_q, m_q, m_tp_rank * D.q_heads * 2 * D.hd, D.q_heads * 2 * D.hd);
      upload_row_slice(n_k, m_k, kv_h0 * D.hd, D.kv_heads * D.hd);
      upload_row_slice(n_v, m_v, kv_h0 * D.hd, D.kv_heads * D.hd);
      upload_col_slice(n_o, m_o, m_tp_rank * D.q_heads * D.hd, D.q_heads * D.hd);
    } else {
      upload(n_q, m_q);
      upload(n_k, m_k);
      upload(n_v, m_v);
      upload(n_o, m_o);
    }
    m_q_norm = upload_vec(n_qn);
    m_k_norm = upload_vec(n_kn);
    upload(n_ixq, m_ixq);
    upload(n_ixk, m_ixk);
    m_ixq_norm = upload_vec(n_ixqn);
    m_ixk_norm = upload_vec(n_ixkn);
    upload_f16(n_rt, m_router);
    upload_f16(n_shgi, m_shg);
    m_sh_sharded = false;
    if (m_tp_active) {
      const auto* td_sh = dt(n_shd);
      const int fs_full = static_cast<int>(td_sh->shape.at(0));
      const int fs_loc = (fs_full % m_tp_world == 0) ? (fs_full / m_tp_world) : 0;
      if (fs_loc > 0 && (fs_loc % 32) == 0 &&
          ggml_tensor_bytes(td_sh->type, static_cast<uint64_t>(fs_loc)).has_value() &&
          (m_tp_rank == 0 || ggml_tensor_bytes(td_sh->type, static_cast<uint64_t>(m_tp_rank * fs_loc)).has_value())) {
        m_sh_sharded = true;
        upload_row_slice(n_shg, m_gate_sh, m_tp_rank * fs_loc, fs_loc);
        upload_row_slice(n_shu, m_up_sh, m_tp_rank * fs_loc, fs_loc);
        upload_col_slice(n_shd, m_down_sh, m_tp_rank * fs_loc, fs_loc);
      }
    }
    if (!m_sh_sharded) {
      upload(n_shg, m_gate_sh);
      upload(n_shu, m_up_sh);
      upload(n_shd, m_down_sh);
    }
    const uint32_t mtp_head_rq = kern::dense::parse_requant_fmt(std::getenv("VX_MTP_HEAD_RQ"));
    if (!sc.draft_with_main_head) {
      if (is_vxd && src.tensor("draft_head")) {
        upload_draft_head(src, "draft_head");
        m_head_own = true;
      } else if (!is_vxd && (!sc.draft_vocab.empty() || mtp_head_rq != 0u)) {
        const gguf::ModelFiles* hmf = &src;
        std::string hname = gname_opt("draft_head");
        if (hname.empty()) hname = gname_opt("output");
        if (hname.empty()) {
          hmf = &main;
          if (main.tensor("output.weight")) hname = "output.weight";
          else if (main.tensor("output")) hname = "output";
          else if (main.tensor("token_embd.weight")) hname = "token_embd.weight";
          else if (main.tensor("token_embd")) hname = "token_embd";
        }
        if (hname.empty() && !sc.draft_vocab.empty()) fail("spec: --draft-vocab requires an output head tensor");
        if (!hname.empty()) {
          const auto* ht = hmf->tensor(hname);
          if (!sc.draft_vocab.empty() || (mtp_head_rq != 0u && ht && ht->type == T_Q8_0 && (D.H % 256) == 0)) {
            upload_draft_head(*hmf, hname);
            m_head_own = true;
          }
        }
      }
    }
    // routed experts: one blob per expert [gate | up | down], all resident
    const auto* tg = dt(n_eg);
    const auto* tu = dt(n_eu);
    const auto* td = dt(n_ed);
    if (tg->shape.size() != 3 || tu->shape.size() != 3 || td->shape.size() != 3 ||
        tg->shape[0] != static_cast<uint64_t>(D.H) || tg->shape[1] != static_cast<uint64_t>(D.ff) ||
        tu->shape != tg->shape ||
        td->shape[0] != static_cast<uint64_t>(D.ff) || td->shape[1] != static_cast<uint64_t>(D.H) ||
        td->shape[2] != tg->shape[2])
      fail("spec: drafter {} routed expert shape mismatch against main [hidden={}, ff={}, n_expert={}]",
           sc.drafter, D.H, D.ff, D.n_expert);
    if (tg->type != tu->type || tg->nbytes != tu->nbytes)
      fail("spec: drafter {} routed expert gate and up differ in format/size ({} {}B vs {} {}B)",
           sc.drafter, ggml_type_name(tg->type), tg->nbytes, ggml_type_name(tu->type), tu->nbytes);
    const int E = static_cast<int>(tg->shape.at(2));
    if (E != D.n_expert) fail("spec: drafter has {} experts, the model {}", E, D.n_expert);
    if ((D.H % 32) != 0 || (D.ff % 32) != 0)
      fail("spec: drafter routed expert dimensions [H={}, ff={}] must be multiples of 32", D.H, D.ff);
    m_t_gu = tg->type;
    m_t_down = td->type;
    m_slab_gu_full = static_cast<int64_t>(tg->nbytes / E);
    m_slab_down_full = static_cast<int64_t>(td->nbytes / E);
    m_down_row_full = m_slab_down_full / D.H;
    m_exp_tp = false;
    m_exp_ep = false;
    m_ep_lo = 0;
    m_ep_hi = E;
    m_n_local_exp = E;
    m_exp_ff = D.ff;
    const bool want_mtp_ep = [] {
      const char* e = std::getenv("VX_TP_MTP_EP");
      return !e || !*e || std::atoi(e) != 0;
    }();
    if (m_tp_active && want_mtp_ep && (E % m_tp_world) == 0) {
      m_exp_ep = true;
      m_n_local_exp = E / m_tp_world;
      m_ep_lo = m_tp_rank * m_n_local_exp;
      m_ep_hi = m_ep_lo + m_n_local_exp;
    } else if (m_tp_active && (D.ff % m_tp_world) == 0) {
      const int ff_loc = D.ff / m_tp_world;
      const auto dn_loc = ggml_tensor_bytes(td->type, static_cast<uint64_t>(ff_loc));
      if (ff_loc > 0 && (ff_loc % 32) == 0 && (m_slab_gu_full % m_tp_world) == 0 &&
          dn_loc.has_value() && static_cast<int64_t>(*dn_loc) * m_tp_world == m_down_row_full) {
        m_exp_tp = true;
        m_exp_ff = ff_loc;
      }
    }
    if (m_exp_tp) {
      m_slab_gu = m_slab_gu_full / m_tp_world;
      m_down_row = m_down_row_full / m_tp_world;
      m_slab_down = m_down_row * D.H;
    } else {
      m_slab_gu = m_slab_gu_full;
      m_slab_down = m_slab_down_full;
      m_down_row = m_down_row_full;
    }
    m_blob = (2 * m_slab_gu + m_slab_down + 15) & ~int64_t(15);
    // SpecConfig::mtp_resident: K < E slots in VRAM, every blob in mapped host memory, the LRU tables on the device
    m_K = m_tp_active ? 0 : (sc.mtp_resident < E ? std::max(sc.mtp_resident, 0) : 0);
    if (m_K) {  // RAM headroom (measured at start-up): the expert pool + S3's margin come first, the host copy after
      // the same probe as S3's expert pool (platform/ram_probe.h): MemAvailable and every memory cgroup level - under a
      // cgroup cap (16 GB + 32G) MemAvailable alone let this copy take the page cache the model's mapped pages needed
      const platform::RamProbe rp = platform::ram_probe();
      // and the same margin as S3's pool probe (platform::ram_margin_gb), not the ledger's 7 GB reserve [assumption]: so
      // MTP host copies fit within tight cgroup limits when expert pool headroom permits
      const uint64_t host = static_cast<uint64_t>(m_blob) * E;
      const uint64_t margin = static_cast<uint64_t>(platform::ram_margin_gb(static_cast<double>(rp.avail) / 1e9) * 1e9);
      const uint64_t eff_pool = (rp.avail > margin + host + 2000000000ull && ram_pool_planned > rp.avail)
                                    ? std::min<uint64_t>(ram_pool_planned, rp.avail - margin - host)
                                    : ram_pool_planned;
      const uint64_t need = eff_pool + margin + host;
      mtp_res_note = (mtp_res_note.empty() ? std::string() : mtp_res_note + "; ") +  // the registry's note first (resolve_mtp_resident)
                     std::format("RAM available {:.1f} GB{} {} expert pool {:.1f} + margin {:.1f} + MTP host copy {:.3f} GB", rp.avail / 1e9,
                                 rp.cg_limit ? std::format(" (cgroup limit {:.1f} GB; MemAvailable {:.1f} GB)", rp.cg_limit / 1e9,
                                                           rp.mem_available / 1e9) : std::string(),
                                 rp.avail >= need ? ">=" : "<", ram_pool_planned / 1e9, margin / 1e9, host / 1e9);
      if (rp.avail < need) {
        std::printf("spec: mtp-resident %d off: %s\n", m_K, mtp_res_note.c_str());
        mtp_res_note = std::format("mtp-resident {} asked, off ({})", m_K, mtp_res_note);
        m_K = 0;
      }
    }
    if (m_K) {
      if (E > sd::kMtpMaxPull) fail("spec: mtp-resident needs n_expert <= {} (got {})", sd::kMtpMaxPull, E);
      const int most = std::min(E, Rmtp * D.n_used);  // distinct experts one pass can need
      if (m_K <= most) fail("spec: mtp-resident {} must exceed the {} experts one pass of {} rows can need", m_K, most, Rmtp);
    }
    const int nres = m_K ? m_K : (m_exp_ep ? m_n_local_exp : E);
    bool experts_fresh = true;
    // weight cache (bench --arms): only when every expert is resident; when m_K > 0 the slots change at run time
    // (LRU pulls), so the next engine must not take them over - a fresh block and a full copy every time
    const std::string exp_wkey = m_exp_ep
        ? std::format("experts:ep{}_{}", m_ep_lo, m_ep_hi)
        : (m_exp_tp ? std::format("experts:tp{}of{}", m_tp_rank, m_tp_world) : std::string("experts"));
    if (m_K) m_experts = dalloc<uint8_t>(static_cast<size_t>(m_blob) * nres + 64);
    else m_experts = walloc<uint8_t>(wkey(exp_wkey), static_cast<size_t>(m_blob) * nres + 64, &experts_fresh);
    if (m_K) {
      m_lru.slot_of = dalloc<int32_t>(static_cast<size_t>(E));
      m_lru.slot_exp = dalloc<int32_t>(static_cast<size_t>(m_K));
      m_lru.slot_tick = dalloc<uint32_t>(static_cast<size_t>(m_K));
      m_lru.tick = dalloc<uint32_t>(1);
      m_lru.pull_n = dalloc<int32_t>(1);
      m_lru.pull = dalloc<int32_t>(2 * static_cast<size_t>(sd::kMtpMaxPull));
      m_lru.K = m_K;
    }
    {
      if (!sizing_only && experts_fresh) {
      std::vector<uint8_t> hb(static_cast<size_t>(m_blob), 0);
      if (m_K) {
        for (int c = 0; c < (E + 63) / 64 && c < 8; ++c) {
          const int ec = std::min(64, E - c * 64);
          VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&h_mexp_chunks[c]), static_cast<size_t>(m_blob) * ec + 64, cudaHostAllocMapped));
          std::memset(h_mexp_chunks[c], 0, static_cast<size_t>(m_blob) * ec + 64);
          VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&m_lru.host_chunks[c]), h_mexp_chunks[c], 0));
        }
      }
      const int e_beg = m_exp_ep ? m_ep_lo : 0;
      const int e_end = m_exp_ep ? m_ep_hi : E;
      for (int e = e_beg; e < e_end; ++e) {
        const int loc_e = e - e_beg;
        uint8_t* b = m_K ? (h_mexp_chunks[e >> 6] + static_cast<size_t>(e & 63) * m_blob) : hb.data();
        if (m_exp_tp) {
          const uint8_t* gs_p = src.tensor_data(*tg) + static_cast<size_t>(e) * m_slab_gu_full + static_cast<size_t>(m_tp_rank) * m_slab_gu;
          const uint8_t* us_p = src.tensor_data(*tu) + static_cast<size_t>(e) * m_slab_gu_full + static_cast<size_t>(m_tp_rank) * m_slab_gu;
          const uint8_t* ds_p = src.tensor_data(*td) + static_cast<size_t>(e) * m_slab_down_full + static_cast<size_t>(m_tp_rank) * m_down_row;
          std::memcpy(b, gs_p, static_cast<size_t>(m_slab_gu));
          std::memcpy(b + m_slab_gu, us_p, static_cast<size_t>(m_slab_gu));
          uint8_t* d_dst = b + 2 * m_slab_gu;
          for (int r = 0; r < D.H; ++r)
            std::memcpy(d_dst + static_cast<size_t>(r) * m_down_row,
                        ds_p + static_cast<size_t>(r) * m_down_row_full,
                        static_cast<size_t>(m_down_row));
        } else {
          std::memcpy(b, src.tensor_data(*tg) + static_cast<size_t>(e) * m_slab_gu, static_cast<size_t>(m_slab_gu));
          std::memcpy(b + m_slab_gu, src.tensor_data(*tu) + static_cast<size_t>(e) * m_slab_gu, static_cast<size_t>(m_slab_gu));
          std::memcpy(b + 2 * m_slab_gu, src.tensor_data(*td) + static_cast<size_t>(e) * m_slab_down, static_cast<size_t>(m_slab_down));
        }
        if (loc_e < nres) VX_CK(cudaMemcpy(m_experts + static_cast<size_t>(loc_e) * m_blob, b, static_cast<size_t>(m_blob), cudaMemcpyHostToDevice));
      }
      if (m_K) {  // start: experts 0 .. K-1 in slots 0 .. K-1, the rest out; no pass has run (tick 0)
        std::vector<int32_t> of(static_cast<size_t>(E), -1), ex(static_cast<size_t>(m_K));
        for (int k = 0; k < m_K; ++k) of[static_cast<size_t>(k)] = k, ex[static_cast<size_t>(k)] = k;
        VX_CK(cudaMemcpy(m_lru.slot_of, of.data(), of.size() * 4, cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(m_lru.slot_exp, ex.data(), ex.size() * 4, cudaMemcpyHostToDevice));
      }
      }
      mtp_bytes += static_cast<uint64_t>(m_blob) * nres;
      // the MTP layer's experts stay resident outside S3's market (allocated before the engine, so already outside the
      // bytes S3 places into); S3's load report counts them (accounting only). With mtp_resident the
      // freed slots stay in the free VRAM S3 sizes its cells from.
      if (!attached_steps) offload::note_pinned(static_cast<uint64_t>(m_blob) * nres, "mtp");
      if (!is_embedded && dmf)
        for (const auto& sh : dmf->shards()) sh.map.drop_cache(false);
    }
    // KV pools of the MTP layer
    mp.n_gdn = 0;
    mp.n_qsa = 1;
    mp.kv_mode = kv_mode;
    mp.n_pages_total = static_cast<int64_t>(max_req_slots) * D.max_pages;
    mp.raw_keys = dalloc<float>(static_cast<size_t>(max_req_slots) * 4 * D.ix_dim);
    const Dims& md = m_tp_active ? D : D_full;
    const size_t mp_elems = static_cast<size_t>(mp.n_pages_total) * D.page * md.kv_heads * md.hd;
    mp.k = dalloc<uint8_t>(static_cast<size_t>(kv_k_span_bytes(kv_mode, mp_elems)));
    mp.v = dalloc<uint8_t>(static_cast<size_t>(kv_v_span_bytes(kv_mode, mp_elems)));
    if (const size_t ksb = static_cast<size_t>(kv_k_scale_span_bytes(kv_mode, mp_elems)); ksb > 0) {
      mp.k_scale = reinterpret_cast<__half*>(dalloc<uint8_t>(ksb));
    }
    if (const size_t vsb = static_cast<size_t>(kv_v_scale_span_bytes(kv_mode, mp_elems)); vsb > 0) {
      mp.v_scale = reinterpret_cast<__half*>(dalloc<uint8_t>(vsb));
    }
    if (kv_qjl_env_enabled() && kv_mode == KvMode::Q4) {
      if (const size_t qjlb = static_cast<size_t>(kv_qjl_span_bytes(kv_mode, mp_elems)); qjlb > 0) {
        mp.k_qjl = reinterpret_cast<uint32_t*>(dalloc<uint8_t>(qjlb));
      }
    }
    mp.pooled = dalloc<float>(static_cast<size_t>(mp.n_pages_total) * (D.page / D.ix_ratio) * D.ix_dim);
    std::vector<int32_t> bt(static_cast<size_t>(mp.n_pages_total));
    std::vector<exec::RequestSlot> ms(static_cast<size_t>(max_req_slots));
    for (int i = 0; i < max_req_slots; ++i) {
      ms[static_cast<size_t>(i)] = {0, i, i * D.max_pages, 0};
      for (int p = 0; p < D.max_pages; ++p)
        bt[static_cast<size_t>(i * D.max_pages + p)] = static_cast<int32_t>(exec::kv_entry(exec::KvTier::Vram, static_cast<uint32_t>(i * D.max_pages + p)));
    }
    int32_t* d_bt = dalloc<int32_t>(bt.size());
    if (!sizing_only) VX_CK(cudaMemcpy(d_bt, bt.data(), bt.size() * 4, cudaMemcpyHostToDevice));
    mp.block_table = d_bt;
    d_mslots = dalloc<exec::RequestSlot>(ms.size());
    if (!sizing_only) VX_CK(cudaMemcpy(d_mslots, ms.data(), ms.size() * sizeof(exec::RequestSlot), cudaMemcpyHostToDevice));
    d_mslot_rope_delta = dalloc<int32_t>(ms.size());
    mslot_rope_delta.assign(ms.size(), 0);
    if (!sizing_only) VX_CK(cudaMemset(d_mslot_rope_delta, 0, ms.size() * sizeof(int32_t)));
    mp.slot_rope_delta = d_mslot_rope_delta;
    if (this->E) {
      for (int i = 0; i < 3; ++i) mp.mrope_sec[i] = this->E->P.mrope_sec[i];
    }
    // scratch slots per drafted node (probe nodes included) and the multi-stream outputs
    mslots_per_req = 8 * Rm + 1;
    const int MS = mslots_per_req * max_req_slots;
    mscr.n_slots = MS;
    const size_t ms_elems = static_cast<size_t>(MS) * md.kv_heads * md.hd;
    mscr.k = dalloc<uint8_t>(static_cast<size_t>(kv_k_span_bytes(kv_mode, ms_elems)));
    mscr.v = dalloc<uint8_t>(static_cast<size_t>(kv_v_span_bytes(kv_mode, ms_elems)));
    if (const size_t ksb = static_cast<size_t>(kv_k_scale_span_bytes(kv_mode, ms_elems)); ksb > 0) {
      mscr.k_scale = reinterpret_cast<__half*>(dalloc<uint8_t>(ksb));
    }
    if (const size_t vsb = static_cast<size_t>(kv_v_scale_span_bytes(kv_mode, ms_elems)); vsb > 0) {
      mscr.v_scale = reinterpret_cast<__half*>(dalloc<uint8_t>(vsb));
    }
    if (kv_qjl_env_enabled() && kv_mode == KvMode::Q4) {
      if (const size_t qjlb = static_cast<size_t>(kv_qjl_span_bytes(kv_mode, ms_elems)); qjlb > 0) {
        mscr.k_qjl = reinterpret_cast<uint32_t*>(dalloc<uint8_t>(qjlb));
      }
    }
    mscr.rk = dalloc<float>(static_cast<size_t>(MS) * D.ix_dim);
    mscr.pooled = dalloc<float>(static_cast<size_t>(MS) * D.ix_dim);
    m_multi_elems = static_cast<size_t>(MS) * D.HCH;
    m_multi = dalloc<float>(m_multi_elems);
    const size_t r = static_cast<size_t>(max_rows_all);
    m_hidden = dalloc<float>(r * D.HCH);
    m_hf = dalloc<float>(r * D.HCH);
    m_e = dalloc<float>(r * D.H);
    m_enorm = dalloc<float>(r * D.H);
    m_hyper = dalloc<float>(r * D.HCH);
    const int K = std::max(1, sc.draft_topk);
    d_topk_tok = dalloc<int32_t>(r * K);
    d_topk_p = dalloc<float>(r * K);
    if (sc.topk_parts > 0) {
      if (sc.topk_parts > 1024 || K > sd::kTopkPartK) fail("spec: --topk-parts {} with {} candidates (at most 1024 parts, {} candidates)", sc.topk_parts, K, sd::kTopkPartK);
      d_topk_part = dalloc<sd::TopkPart>(r * static_cast<size_t>(sc.topk_parts));
    }
    const unsigned tkf = sc.topk_mapped ? cudaHostAllocMapped : cudaHostAllocDefault;
    if (!sizing_only) VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&h_topk_tok), sizeof(int32_t) * r * K, tkf));
    if (!sizing_only) VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&h_topk_p), sizeof(float) * r * K, tkf));
    if (!sizing_only && sc.topk_mapped) {
      VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&h_topk_tok_dev), h_topk_tok, 0));
      VX_CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&h_topk_p_dev), h_topk_p, 0));
    }
    if (!sizing_only && !sc.mtp_route_log.empty()) {
      VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&h_mroute), sizeof(int32_t) * r * D.n_used, cudaHostAllocDefault));
      f_mroute = std::fopen(sc.mtp_route_log.c_str(), "w");
      if (!f_mroute) fail("spec: cannot write the MTP route log {}", sc.mtp_route_log);
      std::fprintf(f_mroute, "# MTP pass routed experts: 'P pass rows' then one line of %d ids per row\n", D.n_used);
    }
    pend_cap = (side_mtp_worker || (side_draft_env_on() && m_tp_active)) ? std::max(Rm + 1, 256) : (Rm + 1);
    d_pend_elems = static_cast<size_t>(max_req_slots) * static_cast<size_t>(pend_cap) * D.HCH;
    d_pend = dalloc<float>(d_pend_elems);
    if (pw_alloc_overlap()) {
      pw_mtp_raw = dalloc<float>(4 * static_cast<size_t>(D.ix_dim));
      pw_mtp_pooled = dalloc<float>(static_cast<size_t>(pw_nb_max()) * D.ix_dim);
      pw_mtp_pend = dalloc<float>(static_cast<size_t>(pend_stride()) * D.HCH);
    }
    for (auto& w : wallocs) w.valid = true;
    mtp = true;
  }
  float* pw_mtp_raw = nullptr;
  float* pw_mtp_pooled = nullptr;
  float* pw_mtp_pend = nullptr;

  // device sampler buffers - q' rows of sampled drafts (one window's worth), list storage of target and q' rows,
  // masks, penalty lists, the walk tables and the VerifyOut / draw read-back
  void alloc_dsampler() {
    dsamp = true;
    ds_nreq = std::max({sc.max_req, max_req_slots, 1});
    ds_qcap = pw_alloc_overlap() ? 2 * Rm : Rm;
    ds_qall = ds_qcap + std::max(Rmtp, ds_nreq);
    ds_words = (D.vocab + 31) / 32;
    ds_ncap = 4 * Rm + 1;  // tree nodes per request (the MTP scratch bound)
    const size_t V = static_cast<size_t>(D.vocab), rows = static_cast<size_t>(Rm + ds_qall);
    const size_t nreq = static_cast<size_t>(std::max(sc.max_req, 1)), nparam = static_cast<size_t>(ds_nreq);
    const size_t L = static_cast<size_t>(ds::kMaxList);
    ds_qrows = ds_alloc<float>(static_cast<size_t>(ds_qall) * V);
    ds_qdist = ds_alloc<ds::RowDist>(static_cast<size_t>(ds_qall));
    ds_tdist = ds_alloc<ds::RowDist>(static_cast<size_t>(Rm));
    ds_qids = ds_alloc<int32_t>(static_cast<size_t>(ds_qall) * L);
    ds_tids = ds_alloc<int32_t>(static_cast<size_t>(Rm) * L);
    ds_qe = ds_alloc<double>(static_cast<size_t>(ds_qall) * L);
    ds_te = ds_alloc<double>(static_cast<size_t>(Rm) * L);
    ds_masks = ds_alloc<uint32_t>(rows * static_cast<size_t>(ds_words));
    ds_pt = ds_alloc<int32_t>(rows * kDsPen);
    ds_pc = ds_alloc<int32_t>(rows * kDsPen);
    ds_jobs = ds_alloc<ds::BuildJob>(rows);
    ds_params = ds_alloc<ds::Params>(nparam);
    ds_nodes = ds_alloc<ds::WNode>(nreq * static_cast<size_t>(ds_ncap));
    ds_cand = ds_alloc<int32_t>(nreq * static_cast<size_t>(ds_ncap) * ds::kMaxCand);
    ds_wjobs = ds_alloc<ds::WalkJob>(nreq);
    ds_vout = ds_alloc<ds::DeviceWalkOut>(nreq);
    ds_djobs = ds_alloc<ds::DrawJob>(static_cast<size_t>(ds_qall));
    ds_dtok = ds_alloc<int32_t>(static_cast<size_t>(ds_qall) * ds::kMaxCand);
    ds_dq = ds_alloc<double>(static_cast<size_t>(ds_qall) * ds::kMaxCand);
    if (!sizing_only) VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&h_vout), sizeof(ds::DeviceWalkOut) * nreq, cudaHostAllocDefault));
    if (!sizing_only) VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&h_dtok), sizeof(int32_t) * ds_qall * ds::kMaxCand, cudaHostAllocDefault));
    if (!sizing_only) VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&h_dq), sizeof(double) * ds_qall * ds::kMaxCand, cudaHostAllocDefault));
    if (!sizing_only) VX_CK(cudaEventCreate(&ev2));
    if (!sizing_only) VX_CK(cudaEventCreate(&ev3));
    if (!sizing_only) {
      void* pmv = nullptr;
      VX_CK_ALLOC(cudaHostAlloc(&pmv, sizeof(float) * static_cast<size_t>(std::max(1, max_rows_all)),
                                cudaHostAllocMapped | cudaHostAllocPortable));
      std::memset(pmv, 0, sizeof(float) * static_cast<size_t>(std::max(1, max_rows_all)));
      l3_host.push_back(pmv);
      h_maxv = static_cast<float*>(pmv);
      void* dmv = nullptr;
      VX_CK(cudaHostGetDevicePointer(&dmv, pmv, 0));
      d_maxv = static_cast<float*>(dmv);
      void* pc = nullptr;
      const size_t l3_tp_slots = std::max<size_t>(4, static_cast<size_t>(std::max(1, m_tp_world)));
      VX_CK_ALLOC(cudaHostAlloc(&pc, sizeof(uint32_t) * l3_tp_slots * l3::kMaxTests,
                                cudaHostAllocMapped | cudaHostAllocPortable));
      std::memset(pc, 0, sizeof(uint32_t) * l3_tp_slots * l3::kMaxTests);
      l3_host.push_back(pc);
      l3_tp_hcnt = static_cast<uint32_t*>(pc);
      void* dc = nullptr;
      VX_CK(cudaHostGetDevicePointer(&dc, pc, 0));
      l3_tp_dcnt = static_cast<uint32_t*>(dc);
    }
    if (l3_pairs() && !sizing_only) {  // results written by relax_tests_kernel, read after the stream sync
      void* p = nullptr;
      VX_CK_ALLOC(cudaHostAlloc(&p, sizeof(l3::Out) * l3::kMaxTests, cudaHostAllocMapped | cudaHostAllocPortable));
      std::memset(p, 0, sizeof(l3::Out) * l3::kMaxTests);
      l3_host.push_back(p);
      l3_hout = static_cast<l3::Out*>(p);
      void* d = nullptr;
      VX_CK(cudaHostGetDevicePointer(&d, p, 0));
      l3_dout = static_cast<l3::Out*>(d);
      void* pt = nullptr;
      VX_CK_ALLOC(cudaHostAlloc(&pt, sizeof(l3::Tests), cudaHostAllocMapped | cudaHostAllocPortable));
      std::memset(pt, 0, sizeof(l3::Tests));
      l3_host.push_back(pt);
      l3_htests = static_cast<l3::Tests*>(pt);
      void* dt = nullptr;
      VX_CK(cudaHostGetDevicePointer(&dt, pt, 0));
      l3_dtests = static_cast<l3::Tests*>(dt);
    }
  }
  // what the device sampler covers (the rest is the host path): no DRY/logit_bias; penalties over a window of at most kDsPen tokens
  static bool ds_supported(const SamplerConfig& c) {
    return device_sampler_supports(c);
  }
  // The drafter distribution that ranks deterministic candidates (rule 3: any rule is exact): the request's mask and
  // penalties, but a greedy target's point mass would leave one candidate per node, so its candidates are ranked at
  // temperature 1 without truncation. Sampled drafts always use the request's own transforms (q', rule 1).
  static SamplerConfig cand_cfg(const SamplerConfig& c) {
    if (!c.greedy()) return c;
    SamplerConfig r = c;
    r.temperature = 1.f;
    r.top_k = 0, r.top_p = 1.f, r.min_p = 0.f;
    return r;
  }
  static ds::Params ds_params_of(const SamplerConfig& c, float q_min_p, uint64_t seed) {
    if (!std::isfinite(c.temperature))
      throw RequestError(-1, "sampler: temperature must be finite");
    if (!c.greedy()) {
      if (!std::isfinite(c.top_p) || c.top_p < 0.f || c.top_p > 1.f)
        throw RequestError(-1, "sampler: top_p must be finite and in [0, 1]");
      if (!std::isfinite(c.min_p) || c.min_p < 0.f || c.min_p > 1.f)
        throw RequestError(-1, "sampler: min_p must be finite and in [0, 1]");
    }
    if (!std::isfinite(c.presence_penalty) || !std::isfinite(c.frequency_penalty))
      throw RequestError(-1, "sampler: presence/frequency penalties must be finite");
    ds::Params p;
    p.temperature = c.temperature;
    p.top_k = c.top_k;
    p.top_p = c.top_p;
    p.min_p = c.min_p;
    p.rep = (std::isfinite(c.repeat_penalty) && c.repeat_penalty > 0.f) ? c.repeat_penalty : 1.f;
    p.pres = c.presence_penalty;
    p.freq = c.frequency_penalty;
    p.q_min_p = q_min_p;
    p.seed = seed;
    return p;
  }
  struct DsMaskCacheEntry {
    const Grammar* gram = nullptr;
    uint64_t state = 0;
    int32_t mask_idx = -1;
  };
  // One row's sampler inputs from a node's state (rule 4, as apply_mask_and_penalties): the grammar bitmask (appended
  // to hm) and the (token, count) list of the penalty window (into the row's kDsPen entries of hpt / hpc).
  void ds_row_in(const SamplerConfig& c, const SamplerState& s, int j, std::vector<uint32_t>& hm, std::vector<int32_t>& hpt, std::vector<int32_t>& hpc,
                 ds::BuildJob& job, std::vector<DsMaskCacheEntry>* mask_dedup = nullptr) {
    job.mask = -1;
    if (c.grammar) {
      if (mask_dedup) {
        for (const auto& ent : *mask_dedup) {
          if (ent.gram == c.grammar.get() && ent.state == s.grammar_state) {
            job.mask = ent.mask_idx;
            break;
          }
        }
      }
      if (job.mask < 0) {
        job.mask = static_cast<int32_t>(hm.size() / static_cast<size_t>(ds_words));
        hm.resize(hm.size() + static_cast<size_t>(ds_words), 0u);
        uint32_t* m = hm.data() + static_cast<size_t>(job.mask) * ds_words;
        if (!c.grammar->copy_allowed_u32(s.grammar_state, m, D.vocab)) {
          std::vector<uint8_t> ok;
          c.grammar->allowed(s.grammar_state, ok);
          if (ok.size() < static_cast<size_t>(D.vocab))
            fail("spec: grammar allowed mask size {} < vocab {}", ok.size(), D.vocab);
          for (int32_t t = 0; t < D.vocab; ++t)
            if (ok[static_cast<size_t>(t)]) m[t >> 5] |= 1u << (t & 31);
        }
        if (mask_dedup) mask_dedup->push_back({c.grammar.get(), s.grammar_state, job.mask});
      }
    }
    job.pen_off = j * kDsPen;
    job.pen_n = 0;
    if (c.penalty_last_n != 0 && (c.repeat_penalty != 1.f || c.presence_penalty != 0.f || c.frequency_penalty != 0.f)) {
      const size_t need = static_cast<size_t>(job.pen_off + kDsPen);
      if (hpt.size() < need) {
        hpt.resize(need, 0);
        hpc.resize(need, 0);
      }
      const size_t L = s.size(), W = std::min<size_t>(L, static_cast<size_t>(std::max(0, c.penalty_last_n)));
      int32_t* pt = hpt.data() + job.pen_off;
      int32_t* pc = hpc.data() + job.pen_off;
      for (size_t i = L - W; i < L; ++i) {
        const int32_t t = s.at(i);
        int k = 0;
        while (k < job.pen_n && pt[k] != t) ++k;
        if (k == job.pen_n) {
          if (job.pen_n >= kDsPen) fail("spec: device sampler penalty distinct token count exceeds {}", kDsPen);
          pt[job.pen_n] = t, pc[job.pen_n++] = 0;
        }
        ++pc[k];
      }
    }
  }
  // q' of drafted sampled nodes (rows already in their q slots): build on the device, k Philox draws each (rule 5)
  struct DsDraw {
    size_t i;        // request index of the draft call (Params index)
    int32_t node;
    int slot, k, pos, id;
    SamplerState st; // the node's sampler state (its children's position)
  };
  template <class Fn>
  static decltype(auto) with_req_slot(int req_slot, Fn&& fn) {
    try {
      return std::forward<Fn>(fn)();
    } catch (const ResourceExhaustedError& e) {
      if (e.slot < 0) throw ResourceExhaustedError(req_slot, e.what());
      throw;
    } catch (const RequestError& e) {
      if (e.slot < 0) throw RequestError(req_slot, e.what(), e.http_status);
      throw;
    }
  }
  // build the listed drafter rows in their slots (rule 4 transforms, q-only pruning) and queue the draws of k > 0
  void ds_build_q(const std::vector<DsDraw>& dl, const std::vector<int>& rs, const std::vector<const SamplerConfig*>& cfgs,
                  const std::vector<ds::Params>& params) {
    if (dl.empty()) return;
    if (params.size() > static_cast<size_t>(ds_nreq))
      fail("spec: device sampler params count {} exceeds capacity {}", params.size(), ds_nreq);
    const int n = static_cast<int>(dl.size());
    if (n > ds_qall)
      fail("spec: device sampler build batch {} exceeds capacity {}", n, ds_qall);
    std::vector<uint32_t> hm;
    std::vector<int32_t> hpt, hpc;
    std::vector<ds::BuildJob> jobs(static_cast<size_t>(n));
    std::vector<ds::DrawJob> dj(static_cast<size_t>(n));
    for (int j = 0; j < n; ++j) {
      const DsDraw& d = dl[static_cast<size_t>(j)];
      if (d.i >= cfgs.size() || !cfgs[d.i] || d.i >= params.size())
        fail("spec: device sampler draw item {} has out-of-range request index {}", j, d.i);
      if (d.slot < 0 || d.slot >= ds_qall)
        fail("spec: device sampler draw item {} has out-of-range q slot {} (cap {})", j, d.slot, ds_qall);
      ds::BuildJob& b = jobs[static_cast<size_t>(j)];
      const int req_slot = d.i < rs.size() ? rs[d.i] : -1;
      with_req_slot(req_slot, [&] {
        ds_row_in(*cfgs[d.i], d.st, j, hm, hpt, hpc, b);
      });
      b.row = d.slot;
      b.param = static_cast<int32_t>(d.i);
      b.drafter = 1;
      b.out = d.slot;
      if (d.k < 0 || d.k > ds::kMaxCand) fail("spec: {} draws at a node (device sampler holds 0..{})", d.k, ds::kMaxCand);
      dj[static_cast<size_t>(j)] = ds::DrawJob{d.slot, d.k, d.pos, d.id, static_cast<int32_t>(d.i), j * ds::kMaxCand, {0, 0}};
    }
    const size_t n_copy_params = params.size();
    VX_CK(cudaMemcpyAsync(ds_params, params.data(), sizeof(ds::Params) * n_copy_params, cudaMemcpyHostToDevice, st));
    VX_CK(cudaMemcpyAsync(ds_jobs, jobs.data(), sizeof(ds::BuildJob) * jobs.size(), cudaMemcpyHostToDevice, st));
    VX_CK(cudaMemcpyAsync(ds_djobs, dj.data(), sizeof(ds::DrawJob) * dj.size(), cudaMemcpyHostToDevice, st));
    if (!hpt.empty()) {
      VX_CK(cudaMemcpyAsync(ds_pt, hpt.data(), sizeof(int32_t) * hpt.size(), cudaMemcpyHostToDevice, st));
      VX_CK(cudaMemcpyAsync(ds_pc, hpc.data(), sizeof(int32_t) * hpc.size(), cudaMemcpyHostToDevice, st));
    }
    if (!hm.empty()) VX_CK(cudaMemcpyAsync(ds_masks, hm.data(), sizeof(uint32_t) * hm.size(), cudaMemcpyHostToDevice, st));
    bool sliced_ok = false;
    if (E && E->cfg.sel.mode == kern::Mode::Default && !E->cfg.sel.require_batch_invariance &&
        E->cfg.card.cc_major >= 8) {
      bool any_elig = false;
      for (const auto& jb : jobs) {
        const auto& pp = params[static_cast<size_t>(jb.param)];
        if (jb.mask < 0 && jb.pen_n == 0 && pp.temperature > 0.f &&
            pp.top_k >= 0 && pp.top_k <= ds::kSlicedTopKMaxK) {
          any_elig = true;
          break;
        }
      }
      sliced_ok = ds::try_launch_sliced_ds_build(
          ds_jobs, ds_params, ds_qrows, D.vocab, ds_masks, ds_pt, ds_pc,
          ds_qdist, ds_qids, ds_qe, ds::kMaxList, n, any_elig, st);
    }
    if (!sliced_ok) {
      ds::ds_build<<<n, ds::kBuildBlock, 0, st>>>(ds_jobs, ds_params, ds_qrows, D.vocab, ds_masks, ds_pt, ds_pc, ds_qdist, ds_qids, ds_qe, ds::kMaxList);
    }
    VX_CK(cudaGetLastError());
  }
  std::vector<std::vector<std::pair<int32_t, double>>> ds_draw_nodes(const std::vector<DsDraw>& dl, const std::vector<int>& rs,
                                                                     const std::vector<const SamplerConfig*>& cfgs,
                                                                     const std::vector<ds::Params>& params) {
    if (dl.empty()) return {};
    const int n = static_cast<int>(dl.size());
    ds_build_q(dl, rs, cfgs, params);
    ds::ds_draw<<<n, ds::kBlock, 0, st>>>(ds_djobs, ds_params, ds::RowSet{ds_qdist, ds_qrows, ds_qids, ds_qe, nullptr, ds::kMaxList, D.vocab}, ds_dtok,
                                          ds_dq);
    VX_CK(cudaGetLastError());
    VX_CK(cudaMemcpyAsync(h_dtok, ds_dtok, sizeof(int32_t) * static_cast<size_t>(n) * ds::kMaxCand, cudaMemcpyDeviceToHost, st));
    VX_CK(cudaMemcpyAsync(h_dq, ds_dq, sizeof(double) * static_cast<size_t>(n) * ds::kMaxCand, cudaMemcpyDeviceToHost, st));
    VX_CK(cudaStreamSynchronize(st));
    std::vector<std::vector<std::pair<int32_t, double>>> out(static_cast<size_t>(n));
    for (int j = 0; j < n; ++j)
      for (int d = 0; d < dl[static_cast<size_t>(j)].k; ++d)
        out[static_cast<size_t>(j)].push_back({h_dtok[j * ds::kMaxCand + d], h_dq[j * ds::kMaxCand + d]});
    return out;
  }
  // q of drafted nodes of deterministic trees under a grammar or penalties (rule 4): built on the device and read back
  // as the kept list (ids + e, a few KB) instead of the full row; a flat row (wide form) is read back whole
  std::vector<Dist> ds_q_lists(const std::vector<DsDraw>& dl, const std::vector<int>& rs,
                               const std::vector<const SamplerConfig*>& cfgs, const std::vector<ds::Params>& params) {
    if (dl.empty()) return {};
    const int n = static_cast<int>(dl.size());
    ds_build_q(dl, rs, cfgs, params);
    std::vector<ds::RowDist> dd(static_cast<size_t>(n));
    for (int j = 0; j < n; ++j)
      VX_CK(cudaMemcpyAsync(&dd[static_cast<size_t>(j)], ds_qdist + dl[static_cast<size_t>(j)].slot, sizeof(ds::RowDist), cudaMemcpyDeviceToHost, st));
    VX_CK(cudaStreamSynchronize(st));
    std::vector<Dist> out(static_cast<size_t>(n));
    for (int j = 0; j < n; ++j) {
      const ds::RowDist& d = dd[static_cast<size_t>(j)];
      const size_t slot = static_cast<size_t>(dl[static_cast<size_t>(j)].slot);
      Dist& q = out[static_cast<size_t>(j)];
      if (d.mode == ds::kPoint) {
        q = point_mass(d.tok);
      } else if (d.mode == ds::kList) {
        q.tok.resize(static_cast<size_t>(d.n));
        std::vector<double> e(static_cast<size_t>(d.n));
        VX_CK(cudaMemcpy(q.tok.data(), ds_qids + slot * ds::kMaxList, sizeof(int32_t) * d.n, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(e.data(), ds_qe + slot * ds::kMaxList, sizeof(double) * d.n, cudaMemcpyDeviceToHost));
        for (double v : e) q.p.push_back(v / d.S);
      } else if (d.mode == ds::kWide) {
        std::vector<float> w(static_cast<size_t>(D.vocab));
        VX_CK(cudaMemcpy(w.data(), ds_qrows + slot * D.vocab, sizeof(float) * D.vocab, cudaMemcpyDeviceToHost));
        const ds::View v{d, w.data(), nullptr, nullptr};
        for (int32_t t = 0; t < D.vocab; ++t) {
          const double pt = ds::prob(v, t);
          if (pt > 0) q.tok.push_back(t), q.p.push_back(pt);
        }
      }
      // d.mode == ds::kErr (every token masked at this drafted node): leave q empty so the builder adds no children.
    }
    return out;
  }

