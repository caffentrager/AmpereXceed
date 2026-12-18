// Engine::Impl (included once, at the end of src/gpu/engine.cu: one translation unit with the kernels).
#include "gpu/arch_policy.cuh"
#include "gpu/kv_page_pool.h"
#include "kern/lora_ops.cuh"
#include "plan/vram_budget.h"
#include "platform/ram_probe.h"
#include "spec/dflash2_bridge.h"
#include "vision/vision_cuda.h"
#include "arch_decode_hooks.cuh"
#if defined(CX_ARCH_PACK_AMPERE)
#include "arch/ampere/pf_imma_sm86.h"
#endif

namespace vx::gpu {
using namespace vx::kern;

namespace s7track {
void tp_push_allreduce_hc_down(Engine::Impl& e, const exec::WindowHeader* hdr, int sync_id, int R,
                               float* t320, int hc_rank, float* inj, int has_inject, cudaStream_t st);
void tp_push_allreduce_hc_mix(Engine::Impl& e, const exec::WindowHeader* hdr, int sync_id, int R,
                              const float* mw, const float* normed, int s_local, float* mixed, cudaStream_t st);
void tp_push_allreduce_inject(Engine::Impl& e, const exec::WindowHeader* hdr, int sync_id, int R,
                              const float* ybuf, const float* inj, float* hyper, cudaStream_t st);
void tp_push_allreduce_moe_inject(Engine::Impl& e, const exec::WindowHeader* hdr, int sync_id, int R,
                                  const uint64_t* cell_ptr, const float* dbuf, const float* wts,
                                  const float* sg, const float* shared, int sh_sharded, const float* inj,
                                  float* hyper, cudaStream_t st);
bool tp_push_allreduce_inject_hcnorm(Engine::Impl& e, const exec::WindowHeader* hdr, int sync_id, int R,
                                     const float* ybuf, const float* inj, float* hyper,
                                     const float* next_nw, float* rr_out, float* xn, int ldn, cudaStream_t st,
                                     bool ss4_mode = false);
bool tp_push_allreduce_moe_inject_hcnorm(Engine::Impl& e, const exec::WindowHeader* hdr, int sync_id, int R,
                                         const uint64_t* cell_ptr, const float* dbuf, const float* wts,
                                         const float* sg, const float* shared, int sh_sharded, const float* inj,
                                         float* hyper, const float* next_nw, float* rr_out, float* xn, int ldn,
                                         cudaStream_t st, bool ss4_mode = false);
void tp_push_gather_logits(Engine::Impl& e, const exec::WindowHeader* hdr, int sync_id, int R,
                           const float* logits_local, int head_off, int head_nrows, int vocab,
                           float* dst_logits, int use_s2, cudaStream_t st);
bool tp_mtp_top1_supported(const Engine::Impl& e);
bool tp_main_argmax_supported(const Engine::Impl& e);
void tp_push_mtp_top1(Engine::Impl& e, const exec::WindowHeader* hdr, int sync_id, int R,
                      const float* logits_local, int head_off, int head_nrows, const int32_t* vocab_ids,
                      int32_t* out_tok, float* out_p, cudaStream_t st);
void tp_push_main_argmax(Engine::Impl& e, const exec::WindowHeader* hdr, int sync_id, int R,
                         const float* logits_local, int head_off, int head_nrows,
                         float* am_v, int32_t* am_i, int32_t* d_out, float* d_maxv, cudaStream_t st);
}  // namespace s7track

namespace {

int64_t round_up(int64_t v, int64_t a) { return (v + a - 1) / a * a; }

__global__ void __launch_bounds__(256) s1_lang_guard_logits_kernel(
    const exec::WindowHeader* hdr, const exec::Row* rows, float* logits,
    int n_rows_out, int vocab_off, const uint32_t* ban_bits, int ban_words,
    const uint32_t* soft_bits, int soft_words,
    const int32_t* slot_code, int max_slots) {
  const int r = static_cast<int>(blockIdx.y);
  if (r >= hdr->n_rows) return;
  const int req = rows[r].req;
  if (req < 0 || req >= max_slots) return;
  const int32_t code = slot_code[req];
  if (code == 0) return;
  const bool do_ban = ((code & 1) != 0) && (ban_bits != nullptr) && (ban_words > 0);
  const float spen = (code >= 2) ? (static_cast<float>(code >> 1) * 0.01f) : 0.0f;
  const bool do_soft = (spen > 0.0f) && (soft_bits != nullptr) && (soft_words > 0);
  if (!do_ban && !do_soft) return;
  float* row_z = logits + static_cast<int64_t>(r) * n_rows_out;
  const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
  for (int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
       i < n_rows_out; i += stride) {
    const int gid = vocab_off + i;
    const int w = gid >> 5;
    const uint32_t bit = 1u << (gid & 31);
    if (do_ban && w >= 0 && w < ban_words && (ban_bits[w] & bit)) {
      row_z[i] = -INFINITY;
    } else if (do_soft && w >= 0 && w < soft_words && (soft_bits[w] & bit)) {
      const float v = row_z[i];
      if (isfinite(v)) row_z[i] = v - spen;
    }
  }
}

__global__ void __launch_bounds__(256) apply_gemv_epi_kernel(
    const exec::WindowHeader* hdr, float* y, int nrows, int ldy, int epi) {
  const int r = static_cast<int>(blockIdx.y);
  if (hdr && r >= hdr->n_rows) return;
  const int o = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (o >= nrows) return;
  float* p = y + static_cast<int64_t>(r) * ldy + o;
  const float v = *p;
  if (epi == EPI_SILU_DIV4) *p = silu_f(v * 0.25f);
  else if (epi == EPI_2SIGMOID_DIV4) *p = 2.f * sigmoid_f(v * 0.25f);
}

// A weight matrix as the GPU reads it: rows of ncols inputs, raw GGUF blocks.
struct W {
  const uint8_t* d = nullptr;
  uint32_t type = 0;
  int ncols = 0, nrows = 0;
  int64_t row_bytes = 0;
  bool hc_up_positive = false;  // all actual uploaded Q8 half scales are positive finite; false means original kernel
  bool hc_q8s = false;          // 16B-aligned split-Q8_0 layout (bit-identical to Q8_0, zero-barrier Q8S HC)
  int lora_slot = -1;           // v0.5.0 M6-B: index into Engine::Impl::lora_slots (-1 = no LoRA attached)
};
enum class ShardKind : uint8_t {
  None = 0,
  RowSlice,        // contiguous rows [a, a + b)
  ColSlice,        // contiguous cols [a, a + b) of every row (byte-exact block slice)
  GdnQkvRows,      // 5 tiled Q/K/V row slices (or channel slices * 4 floats for ssm_conv1d vec)
  GdnTiledVRows,   // g_ratio tiled slices of (k_local * a) rows (a = vd for gate, a = 1 for alpha/beta/A/dt)
  GdnTiledVCols,   // g_ratio tiled col slices of (k_local * vd) cols of every row (ssm_out)
};
struct ShardSpec {
  ShardKind kind = ShardKind::None;
  int a = 0;
  int b = 0;
  int base_row = 0;  // optional starting row offset inside a merged GGUF tensor (hc_*_down_inject, attn_qkv_gate, ssm_beta_alpha)
  int sub_rows = 0;  // optional row count override when combining base_row with ColSlice
};
struct HcW {
  const float* norm = nullptr;
  W down, up, inject;
  bool has_inject = false;
};
struct LayerW {
  model::LayerKind kind = model::LayerKind::GDN;
  int gl = -1, ql = -1;  // index among the GDN / QSA layers
  HcW hc_attn, hc_ffn;
  W qkv, z, alpha, beta, out;
  const float *A = nullptr, *dt = nullptr, *conv_w = nullptr, *ssm_norm = nullptr;
  W q, k, v, o, iq, ik;
  const float *q_norm = nullptr, *k_norm = nullptr, *iq_norm = nullptr, *ik_norm = nullptr;
  W router, shg, gate_sh, up_sh, down_sh;
  // routed experts: blob = [gate slab | up slab | down slab] of one expert
  uint32_t t_gu = 0, t_down = 0;
  bool lane_from_canon = false;  // true iff canonical GGUF {18,21,22} is permuted to L4 {48,49,50} at load
  bool exp_tp = false;           // true iff routed experts are TP-sharded along ff across tp_world ranks
  int exp_ff = 0;                // local expert intermediate size (D.ff / tp_world if exp_tp, else D.ff)
  int64_t slab_gu = 0, slab_down = 0, down_row = 0, blob = 0;
  int64_t slab_gu_full = 0, slab_down_full = 0, down_row_full = 0;
  const uint8_t *gate_host = nullptr, *up_host = nullptr, *down_host = nullptr;
};

struct Seg {
  const W* w;
  float* y;
  int ldy;
  int epi;
};

double now_s() { return static_cast<double>(platform::now_ns()) * 1e-9; }
bool s7_opt_env() {
  static const bool on = [] {
    const char* s = std::getenv("VX_S7_OPT");
    return !s || !*s || std::atoi(s) != 0;
  }();
  return on;
}

void* host_pool_alloc(size_t bytes) {
#if defined(__linux__)
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) fail("pinned pool: mmap of {} bytes failed", bytes);
  madvise(p, bytes, MADV_HUGEPAGE);  // THP + cudaHostRegister (cudaHostAlloc is 15x slower to set up)
  return p;
#else
  void* p = _aligned_malloc(bytes, 2 * 1024 * 1024);
  if (!p) fail("pinned pool: allocation of {} bytes failed", bytes);
  return p;
#endif
}
void host_pool_free(void* p, size_t bytes) {
  if (!p || bytes == 0) return;
#if defined(__linux__)
  munmap(p, bytes);
#else
  (void)bytes;
  _aligned_free(p);
#endif
}

}  // namespace

// Optional hook: a track may keep a captured graph (its node handles) to switch nodes of its instance on and off at run
// time (cudaGraphNodeSetEnabled); true = kept, the engine destroys it with its graphs
inline bool (*g_graph_keep_hook)(Engine::Impl&, cudaGraph_t, cudaGraphExec_t) = nullptr;

struct Engine::Impl {
  static uint64_t next_engine_id() {
    static std::atomic<uint64_t> next{1};
    const uint64_t id = next.fetch_add(1, std::memory_order_relaxed);
    if (id == 0) fail("gpu: engine identity exhausted");
    return id;
  }
  const uint64_t engine_id = next_engine_id();
  exec::CloseCoordinator close_ctl;
  bool close_registered = false;
  bool device_valid_ = false;
  const gguf::ModelFiles& mf;
  const model::ModelBinding& mb;
  Config cfg;
  Dims D;
  Pools P;
  Registry reg;
  std::vector<LayerW> L;
  HcW hc_out;
  W head, ple_key, ple_value;
  const float *ple_norm_key = nullptr, *ple_norm_query = nullptr, *ple_norm_conv = nullptr, *ple_conv_w = nullptr;
  int ple_layer = -1, ple_ngram = 3, ple_heads_per = 8, ple_dim = 160, ple_kernel = 4, ple_rows = 16;
  std::vector<int64_t> ple_mult, ple_off, ple_sizes;
  int64_t eos = 0;
  const uint8_t* embd_host = nullptr;
  uint32_t embd_type = 0;
  int64_t embd_row_bytes = 0;
  const uint8_t* ple_tab = nullptr;
  uint8_t* d_ple_tab = nullptr;
  size_t ple_vram_bytes = 0;
  size_t ple_id_stride = 0;
  std::unique_ptr<tier::PleTier> ple_reader;  /* S5: PleReader's gather() + read-ahead */  // PLE rows by direct I/O + row cache (null = from the map)
  const gguf::TensorInfo* ple_tensor = nullptr;
  double ple_us = 0;                           // host time gathering PLE rows, summed over windows
  uint64_t ple_windows = 0;
  std::string ple_note;
  uint32_t ple_type = 0;
  int64_t ple_row_bytes = 0;
  int64_t ple_table_rows = 0;
  std::vector<float> inv_freq;
  float* d_inv_freq = nullptr;
  int n_gdn = 0, n_qsa = 0, sel_stride = 0;
  // S7 pipeline stage (Config::layer_begin / layer_end): this engine's layers are model layers [lb, le); L[j] is model
  // layer lb + j. first_stage = it embeds the input tokens, last_stage = it has the head.
  int lb = 0, le = 0, n_model_layers = 0;
  bool first_stage = true, last_stage = true;

  // device memory
  std::vector<void*> dev_allocs;
  uint64_t dev_bytes = 0, dense_bytes = 0, pool_bytes = 0, buf_bytes = 0, staging_bytes = 0, kv_bytes = 0;
  uint64_t prefill_reserve_bytes = 0;  // deferred, consumed once by the chosen placement owner
  bool loss_parent_required = false, load_ready = false, placement_planned = false;
  bool dense_payload_loaded = false, finalize_started = false;
  bool hot_dense_uploaded = false, cold_dense_uploaded = false;
  kern::lane::CanonBuf canon_buf[2];  // per-engine (main + pull_async) scratch for L4 gate/up fallback (freed via dev_allocs)
  bool s3_tier_ssd = false, s3_ram_capped = false;
  const Track* placement_track = nullptr;
  offload::loss::PlanIdentity loss_identity_seed;
  offload::loss::StagePlanRecord prepared_stage;
  uint8_t* hot_dense_arena = nullptr;
  uint8_t* dense_arena = nullptr;
  uint64_t hot_dense_bytes = 0, cold_dense_bytes = 0;
  std::string hot_cache_key;
  bool l2_persist_on = false;
  void* l2_persist_base = nullptr;
  size_t l2_persist_win_bytes = 0;
  float l2_persist_hit_ratio = 1.0f;
  uint8_t* expert_arena = nullptr;
  uint64_t expert_vram_bytes = 0, expert_ram_bytes = 0;
  int n_resident = 0, n_ram = 0;
  void* ram_pool = nullptr;
  size_t ram_pool_size = 0;
  bool ram_registered = false;
  std::vector<std::pair<uint64_t, size_t>> ram_reg_spans;
  uint8_t* ram_pool_dev = nullptr;
  std::vector<const uint8_t*> ram_expert_host;
  uint64_t* d_vram_ptr = nullptr;
  uint64_t* d_host_ptr = nullptr;
  double link_gbs = 0;
  double link_d2h_gbs = 0;
  double t_load = 0;
  std::string place_note;
  std::string ledger_note;
  mutable std::map<std::tuple<std::string, std::string, uint32_t>, std::map<int, Precision>> used;  // (op, impl, format) -> R -> grade
  std::vector<const Track*> active;  // registered tracks minus Config::tracks_off, in registration order (hook v1)
  std::string track_note;
  std::string prefer_note;  // (op, format) pairs where another exact family replaced S1's (prefer_families)
  std::string hcq8_note;    // hc_q8 load option in use
  std::string dense_rq_note;  // opt-in VX_DENSE_RQ / VX_HEAD_RQ load re-quantization summary
  std::string dense_note;      // bench --arms: the dense arena came from the weight cache
  std::string dense_cache_key;  // its weight cache key ('' = in dev_allocs, freed with the engine)
  std::vector<uint8_t> dense_hc_up_positive;  // proof follows the same arena/key through existing --arms weight cache
  std::vector<platform::LogicalCpu> load_cpus;
  bool hc_q8_active = false;
  bool hc3_active = false;
  bool has_fitq_dense = false;
  mutable std::set<std::pair<std::string, uint32_t>> compat_used;
  std::vector<std::string> active_lossy;
  void record_lossy(std::string s) {
    if (s.empty()) return;
    if (std::find(active_lossy.begin(), active_lossy.end(), s) == active_lossy.end())
      active_lossy.push_back(std::move(s));
  }

  // window input / output
  size_t in_bytes = 0, embd_off = 0, embd_stride = 0, ple_off_b = 0, ple_stride = 0;
  uint8_t* h_in = nullptr;
  uint8_t* d_in = nullptr;
  int32_t* h_out = nullptr;
  exec::WindowHeader* d_hdr = nullptr;
  exec::Row* d_rows = nullptr;
  exec::RowGroup* d_groups = nullptr;
  size_t groups_off = 0;
  size_t chunk_off = 0;                       // 8-row chunk headers of windows above kGemvRows (fill_inputs)
  exec::WindowHeader* d_chunk_hdr = nullptr;
  int rows_cap = 0;                           // largest bucket of any kind: the window buffers' rows
  int graph_key_offset = 0;                   // S7+S2: short/long graph key offset set by begin_window
  void (*before_stage)(Impl&) = nullptr;      // optional pre-staging hook before fill_inputs increments epoch
  void (*before_sync)(Impl&) = nullptr;       // S7+S2: finish deferred host work before stream sync in end_run
  void (*after_capture_upload)(Impl&) = nullptr;
  exec::RequestSlot* d_slots = nullptr;
  int32_t* d_slot_rope_delta = nullptr;
  std::vector<int32_t> slot_rope_delta;
  uint32_t epoch = 0;
  bool s7_wavefront = false;

  // activations (sized for the largest bucket)
  float *hyper = nullptr, *normed = nullptr, *t320 = nullptr, *inj = nullptr, *mw = nullptr, *mixed = nullptr, *ybuf = nullptr;
  float *qkvb = nullptr, *zb = nullptr, *ab_a = nullptr, *ab_b = nullptr, *conv_out = nullptr, *ob = nullptr, *ob2 = nullptr;
  unsigned* gdn_norm_cnt = nullptr;
  float *qg = nullptr, *kb = nullptr, *vb = nullptr, *iqb = nullptr, *rkb = nullptr, *q_out = nullptr, *iq_out = nullptr;
  float *scores = nullptr, *att = nullptr;
  int32_t *sel = nullptr, *n_sel = nullptr;
  float *rlog = nullptr, *shl = nullptr, *wts = nullptr, *sg = nullptr, *hbuf = nullptr, *dbuf = nullptr;
  float *gs = nullptr, *us = nullptr, *hs = nullptr, *ds = nullptr;
  int32_t* chosen = nullptr;
  uint64_t* cell_ptr = nullptr;
  uint64_t* cell_ptr_pull = nullptr;  // S3 pull_async: the demand-pulled cells (their kernels on the stage's pull stream)
  kern::hc3::Scratch hc3_sc[2];       // q8_1 routed experts: [0] the cell_ptr launch, [1] the pulled cells'
  exec::WorkDesc* wlist = nullptr;
  exec::WorkList* wlist_hdr = nullptr;
  uint8_t* staging = nullptr;
  uint64_t slot_bytes = 0;
  MoeStats* stats = nullptr;
  float *emb = nullptr, *keyb = nullptr, *valb = nullptr, *logits = nullptr, *logits_local = nullptr, *am_v = nullptr;
  Dims D_full{};
  bool tp_dense_active = false;
  bool tp_shard_hc = false;  // VX_TP_SHARD_HC=1 to shard HC (saves ~0.5 GB VRAM at cost of 194 extra barriers & losing hc_fused)
  int tp_rank = 0;
  int tp_world = 1;
  int tp_hc_local = 4;
  int tp_hc_s0 = 0;
  int tp_head_off = 0;
  int tp_head_nrows = 0;
  int tp_ep_lo = 0;
  int tp_ep_hi = 0;
  std::vector<uint8_t> tp_sh_sharded;
  int tp_sync_attn_hc(int l) const { return 6 * l; }
  int tp_sync_inject(int l) const { return tp_shard_hc ? (6 * l + 2) : (2 * l); }
  int tp_sync_ffn_hc(int l) const { return 6 * l + 3; }
  int tp_sync_moe(int l) const { return tp_shard_hc ? (6 * l + 5) : (2 * l + 1); }
  int tp_sync_head_hc() const { return 6 * static_cast<int>(L.size()); }
  int tp_sync_logits() const { return tp_shard_hc ? (6 * static_cast<int>(L.size()) + 2) : (2 * static_cast<int>(L.size())); }
  int tp_sync_mtp_attn() const { return tp_sync_logits() + 1; }
  int tp_sync_mtp_moe() const { return tp_sync_logits() + 2; }
  int tp_sync_mtp_logits() const { return tp_sync_logits() + 3; }
  int32_t *am_i = nullptr, *d_out = nullptr;
  uint32_t* d_lang_ban_bits = nullptr;
  int lang_ban_words = 0;
  uint32_t* d_lang_soft_bits = nullptr;
  int lang_soft_words = 0;
  int32_t* d_lang_slot_on = nullptr;
  std::vector<int32_t> h_lang_slot_on;
  static constexpr int kLangGuardKey = 10000;
  bool cap_lang_guard_pass = false;
  int cap_variant_offset = 0;  // 0, kShortKey(1000), or kLongKey(2000) during lazy lang-guard graph capture
  bool has_lang_guard_dev() const { return d_lang_ban_bits != nullptr || d_lang_soft_bits != nullptr; }
  bool any_lang_guard_slot_active() const {
    for (int32_t v : h_lang_slot_on) {
      if (v != 0) return true;
    }
    return false;
  }
  bool lang_guard_in_pass() const {
    return has_lang_guard_dev() && (!cfg.lang_guard_standby || cap_lang_guard_pass);
  }
  uint32_t applied_dense_rq_fmt = 0;
  uint32_t applied_head_rq_fmt = 0;
  unsigned long long* d_stamps = nullptr;
  int n_stamps = 0;
  static constexpr int kStampsPerLayer = 6;
  static constexpr int kArgmaxParts = 64;

  cudaStream_t st = nullptr;
  std::map<std::pair<int, int>, cudaGraphExec_t> graphs, tgraphs;  // (window kind, R) -> graph (timing variants: tgraphs)
  std::map<std::pair<std::string, int>, cudaGraphExec_t> extra_graphs;  // tracks' own graphs (capture / launch)
  std::vector<cudaGraph_t> kept_graphs;  // graphs a track keeps for node switches (g_graph_keep_hook)
  void keep_or_destroy(cudaGraph_t g, cudaGraphExec_t ge) {
    if (g_graph_keep_hook && g_graph_keep_hook(*this, g, ge)) kept_graphs.push_back(g);
    else VX_CK(cudaGraphDestroy(g));
  }
  std::vector<int> buckets;                                         // Decode R buckets (S1: 1, 2, 4, 8)
  std::vector<int> kind_buckets[kWindowKinds];
  // dense-track buffers (attention split, HC norm factors)
  float *part_o = nullptr, *part_ml = nullptr, *rr = nullptr;
  int qsa_chunks = 0;

  struct Req {
    bool used = false;
    int pos = 0;
    int last_eos = -1;
    std::vector<int32_t> hist;
  };
  std::vector<Req> reqs;

  struct PfRPrep {
    __half* h = nullptr;
    __half* l = nullptr;
    float* s = nullptr;
    float* sum = nullptr;
    unsigned int* flags = nullptr;
  };
  PfRPrep pf_r_prep[3]{};
  int pf_r_kmax = 0;
  int pf_r_max_rows = 0;
  bool pf_r_gemm_on = false;
  cudaStream_t pf_r_sh_st = nullptr;
  cudaStream_t tp_sh_st = nullptr;
  cudaEvent_t tp_ev0 = nullptr;
  cudaEvent_t tp_ev1 = nullptr;
  cudaEvent_t tp_ev_ab = nullptr;

  KvPagePool kv_pool;
  // Active KvTier::Ram mapped pinned host storage (freed in ~Impl via cudaFreeHost)
  void* h_kv_k_ram = nullptr;
  void* h_kv_v_ram = nullptr;
  void* h_kv_ks_ram = nullptr;
  void* h_kv_vs_ram = nullptr;
  void* h_kv_qjl_ram = nullptr;
  // v0.5.0 M6-B: Runtime LoRA adapters (uploaded once at load; live GPU scale array allows graph-safe hot-scaling)
  static constexpr int kMaxLoraScratchStreams = 16;
  static constexpr int kLoraTileRows = 512;
  lora::LoraSet lora_set;
  bool lora_host_loaded = false;
  std::vector<std::vector<kern::DeviceLoraBinding>> lora_slots;
  float* d_lora_scales = nullptr;
  float* d_lora_tmp_pool = nullptr;
  size_t lora_tmp_slice_elems = 0;
  cudaStream_t lora_tmp_streams[kMaxLoraScratchStreams] = {};
  int n_lora_tmp_streams = 0;
  int lora_max_rank = 0;
  mutable std::mutex lora_mu;

  float* lora_tmp_for_stream(cudaStream_t s) {
    if (!d_lora_tmp_pool || lora_tmp_slice_elems == 0)
      fail("gpu: LoRA scratch pool not initialized");
    std::lock_guard lk(lora_mu);
    for (int i = 0; i < n_lora_tmp_streams; ++i) {
      if (lora_tmp_streams[i] == s) {
        return d_lora_tmp_pool + static_cast<size_t>(i) * lora_tmp_slice_elems;
      }
    }
    if (n_lora_tmp_streams >= kMaxLoraScratchStreams) {
      fail("gpu: LoRA scratch pool exhausted (> {} distinct CUDA streams)", kMaxLoraScratchStreams);
    }
    const int idx = n_lora_tmp_streams++;
    lora_tmp_streams[idx] = s;
    return d_lora_tmp_pool + static_cast<size_t>(idx) * lora_tmp_slice_elems;
  }

  void apply_lora_on_stream(int slot, const float* x, int ldx, float* y, int ldy, int R, cudaStream_t s) {
    if (slot < 0 || static_cast<size_t>(slot) >= lora_slots.size() || R <= 0 || !d_lora_scales) return;
    const auto& binds = lora_slots[static_cast<size_t>(slot)];
    if (binds.empty()) return;
    float* tmp = lora_tmp_for_stream(s);
    for (int r0 = 0; r0 < R; r0 += kLoraTileRows) {
      const int tile_r = std::min(kLoraTileRows, R - r0);
      const float* xt = x + static_cast<size_t>(r0) * static_cast<size_t>(ldx);
      float* yt = y + static_cast<size_t>(r0) * static_cast<size_t>(ldy);
      for (const auto& b : binds) {
        kern::launch_lora_add(b, xt, ldx, yt, ldy, tile_r, tmp, d_lora_scales, s);
      }
    }
    ck();
  }

  void apply_deferred_epi_on_stream(const exec::WindowHeader* hdr, float* y, int nrows, int ldy, int R, int epi, cudaStream_t s) {
    if (epi == EPI_NONE || nrows <= 0 || R <= 0) return;
    if (hdr) {
      apply_gemv_epi_kernel<<<dim3(static_cast<unsigned>((nrows + 255) / 256), static_cast<unsigned>(R)), 256, 0, s>>>(
          hdr, y, nrows, ldy, epi);
    } else {
      for (int r0 = 0; r0 < R; r0 += 65535) {
        const int rc = std::min(65535, R - r0);
        apply_gemv_epi_kernel<<<dim3(static_cast<unsigned>((nrows + 255) / 256), static_cast<unsigned>(rc)), 256, 0, s>>>(
            nullptr, y + static_cast<int64_t>(r0) * ldy, nrows, ldy, epi);
      }
    }
    ck();
  }

  std::vector<lora::AdapterInfo> lora_adapters() const {
    std::lock_guard lk(lora_mu);
    return lora_set.adapters();
  }

  bool set_lora_scale(const std::string& name_or_idx, float scale) {
    std::lock_guard lk(lora_mu);
    const auto& ads = lora_set.adapters();
    if (ads.empty() || !d_lora_scales || !std::isfinite(scale)) return false;
    int target_idx = -1;
    char* end = nullptr;
    const long idx = std::strtol(name_or_idx.c_str(), &end, 10);
    if (end && end != name_or_idx.c_str() && *end == '\0' && idx >= 0 &&
        static_cast<size_t>(idx) < ads.size()) {
      target_idx = static_cast<int>(idx);
    } else {
      for (size_t i = 0; i < ads.size(); ++i) {
        if (ads[i].name == name_or_idx || ads[i].path == name_or_idx) {
          target_idx = static_cast<int>(i);
          break;
        }
      }
    }
    if (target_idx < 0) return false;
    // Upload to device BEFORE mutating host lora_set so a CUDA failure leaves host and device consistent.
    std::vector<float> h_sc;
    h_sc.reserve(ads.size());
    for (const auto& ad : ads) h_sc.push_back(ad.scale);
    h_sc[static_cast<size_t>(target_idx)] = scale;
    VX_CK(cudaSetDevice(cfg.device));
    VX_CK(cudaMemcpy(d_lora_scales, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
    return lora_set.set_scale(target_idx, scale);
  }
  // Dynamic idle-slot VRAM lending (M3): lends unused request slots (GDN/Conv + idle KV tail) to S3 market.
  std::function<void(const std::vector<std::pair<void*, size_t>>&, bool)> slot_lend_cb;
  std::vector<uint8_t> slot_is_lent;
  uint64_t slot_lent_bytes_cur = 0;
  bool in_slot_lend_sync = false;

  static bool slot_lend_env_on() {
    static const bool on = [] {
      const char* e = std::getenv("VX_S3_SLOT_LEND");
      return !(e && e[0] == '0');
    }();
    return on;
  }

  std::vector<std::pair<void*, size_t>> build_idle_slot_regions(
      int exclude_slot, bool allow_kv_tail, int32_t* out_kv_tail_lo, std::vector<uint8_t>* out_lent_slots) const {
    std::vector<std::pair<void*, size_t>> regions;
    const int R = static_cast<int>(reqs.size());
    if (out_lent_slots) out_lent_slots->assign(static_cast<size_t>(std::max(0, R)), 0);
    if (out_kv_tail_lo) *out_kv_tail_lo = kv_pool.enabled ? kv_pool.usable_pages : 0;
    if (!slot_lend_cb || !slot_lend_env_on() || tp_dense_active || cfg.ep_world > 1 ||
        cfg.sel.mode != Mode::Default || cfg.sel.require_batch_invariance || R <= 1) {
      return regions;
    }
    constexpr size_t kMinRegionBytes = 2ULL * 1024ULL * 1024ULL;
    // Never lend slot 0 so single-request arrival always has 0.0 ms reclaim overhead.
    std::vector<uint8_t> lendable(static_cast<size_t>(R), 0);
    int live_slots = 0;
    for (int s = 0; s < R; ++s) {
      const bool active = reqs[static_cast<size_t>(s)].used || (s == exclude_slot);
      if (active) {
        ++live_slots;
      } else if (s >= 1) {
        lendable[static_cast<size_t>(s)] = 1;
      }
    }
    // Contiguous runs of idle slots in P.gdn_state, P.gdn_state_f16, and P.gdn_conv.
    const size_t gdn_slot_elems = static_cast<size_t>(n_gdn) * D.v_heads * D.kd * D.vd;
    const size_t gdn_slot_bytes = gdn_slot_elems * sizeof(float);
    const size_t gdn16_slot_bytes = gdn_slot_elems * sizeof(__half);
    const size_t conv_slot_elems = static_cast<size_t>(n_gdn) * 3 * D.conv_dim;
    const size_t conv_slot_bytes = conv_slot_elems * sizeof(float);
    int s = 1;
    while (s < R) {
      if (!lendable[static_cast<size_t>(s)]) { ++s; continue; }
      int e = s;
      while (e < R && lendable[static_cast<size_t>(e)]) ++e;
      const size_t cnt = static_cast<size_t>(e - s);
      bool any_added = false;
      if (P.gdn_state && cnt * gdn_slot_bytes >= kMinRegionBytes) {
        regions.push_back({static_cast<void*>(P.gdn_state + static_cast<size_t>(s) * gdn_slot_elems), cnt * gdn_slot_bytes});
        any_added = true;
      }
      if (P.gdn_state_f16 && cnt * gdn16_slot_bytes >= kMinRegionBytes) {
        regions.push_back({static_cast<void*>(P.gdn_state_f16 + static_cast<size_t>(s) * gdn_slot_elems), cnt * gdn16_slot_bytes});
        any_added = true;
      }
      if (P.gdn_conv && cnt * conv_slot_bytes >= kMinRegionBytes) {
        regions.push_back({static_cast<void*>(P.gdn_conv + static_cast<size_t>(s) * conv_slot_elems), cnt * conv_slot_bytes});
        any_added = true;
      }
      if (any_added && out_lent_slots) {
        for (int k = s; k < e; ++k) (*out_lent_slots)[static_cast<size_t>(k)] = 1;
      }
      s = e;
    }
    // Idle high-index KV page tail [tail_lo, usable_pages) per QSA layer (strictly excludes sink_page and all live/cached pages).
    if (allow_kv_tail && kv_pool.enabled && n_qsa > 0 && P.k && P.v && kv_pool.usable_pages > D.max_pages) {
      const int32_t keep_slots = std::max(1, live_slots);
      const int32_t want_lo = std::min<int32_t>(kv_pool.usable_pages, keep_slots * D.max_pages);
      const int32_t safe_lo = std::clamp(std::max(want_lo, kv_pool.highest_used_page() + 1), 0, kv_pool.usable_pages);
      const int32_t tail_pages = kv_pool.usable_pages - safe_lo;
      if (tail_pages > 0) {
        const uint64_t pg_elems = static_cast<uint64_t>(D.page) * D.kv_heads * D.hd;
        const uint64_t layer_elems = static_cast<uint64_t>(P.vram_pages_stride()) * pg_elems;
        const uint64_t tail_elems = static_cast<uint64_t>(tail_pages) * pg_elems;
        const uint64_t off_elems = static_cast<uint64_t>(safe_lo) * pg_elems;
        const size_t k_tail_b = static_cast<size_t>(kv_k_span_bytes(P.kv_mode, tail_elems));
        const size_t v_tail_b = static_cast<size_t>(kv_v_span_bytes(P.kv_mode, tail_elems));
        bool kv_added = false;
        if (k_tail_b >= kMinRegionBytes || v_tail_b >= kMinRegionBytes) {
          for (int ql = 0; ql < n_qsa; ++ql) {
            const uint64_t base_e = static_cast<uint64_t>(ql) * layer_elems + off_elems;
            if (k_tail_b >= kMinRegionBytes) {
              const size_t k_off = static_cast<size_t>(kv_k_span_bytes(P.kv_mode, base_e));
              regions.push_back({static_cast<void*>(static_cast<uint8_t*>(P.k) + k_off), k_tail_b});
              kv_added = true;
            }
            if (v_tail_b >= kMinRegionBytes) {
              const size_t v_off = static_cast<size_t>(kv_v_span_bytes(P.kv_mode, base_e));
              regions.push_back({static_cast<void*>(static_cast<uint8_t*>(P.v) + v_off), v_tail_b});
              kv_added = true;
            }
          }
        }
        if (kv_added && out_kv_tail_lo) *out_kv_tail_lo = safe_lo;
      }
    }
    return regions;
  }

  void sync_idle_slot_lend(int exclude_slot, bool allow_kv_tail, bool allow_open_now, bool force_update) {
    if (!slot_lend_cb || in_slot_lend_sync) return;
    int32_t next_kv_tail = kv_pool.enabled ? kv_pool.usable_pages : 0;
    std::vector<uint8_t> next_lent;
    const auto regions = build_idle_slot_regions(exclude_slot, allow_kv_tail, &next_kv_tail, &next_lent);
    uint64_t next_bytes = 0;
    for (const auto& r : regions) next_bytes += static_cast<uint64_t>(r.second);
    // Detect ANY slot or KV-tail reclaim even if total bytes did not decrease (e.g., reclaiming one lent
    // slot while simultaneously adding another idle slot), so S3 always releases ownership first.
    bool any_slot_reclaimed = false;
    for (size_t s = 0; s < slot_is_lent.size(); ++s) {
      if (slot_is_lent[s] != 0 && (s >= next_lent.size() || next_lent[s] == 0)) {
        any_slot_reclaimed = true;
        break;
      }
    }
    const bool kv_tail_reclaimed = (kv_pool.enabled && next_kv_tail > kv_pool.lent_tail_lo);
    const bool reclaiming = (next_bytes < slot_lent_bytes_cur) || any_slot_reclaimed || kv_tail_reclaimed;
    if (!force_update && !reclaiming) {
      constexpr uint64_t kMinGainBytes = 32ULL * 1024ULL * 1024ULL;
      if (next_bytes == slot_lent_bytes_cur || next_bytes < slot_lent_bytes_cur + kMinGainBytes) return;
    }
    in_slot_lend_sync = true;
    int prev = 0;
    const bool got_dev = (cudaGetDevice(&prev) == cudaSuccess);
    if (got_dev && prev != cfg.device) (void)cudaSetDevice(cfg.device);
    const auto prev_lent = slot_is_lent;
    const uint64_t prev_bytes = slot_lent_bytes_cur;
    const int32_t prev_kv_tail = kv_pool.enabled ? kv_pool.lent_tail_lo : 0;
    try {
      // On any reclaim, drop S3 ownership BEFORE releasing pages/slots back to the engine.
      if (reclaiming) {
        slot_lend_cb(regions, allow_open_now);
        slot_is_lent = std::move(next_lent);
        slot_lent_bytes_cur = next_bytes;
        if (kv_pool.enabled) {
          if (next_kv_tail < kv_pool.usable_pages) (void)kv_pool.set_lent_tail(next_kv_tail);
          else kv_pool.clear_lent_tail();
        }
      } else {
        // On pure expand/lend, partition KV pool FIRST so no live page is ever touched, then publish to S3.
        if (kv_pool.enabled) {
          if (next_kv_tail < kv_pool.usable_pages) (void)kv_pool.set_lent_tail(next_kv_tail);
          else kv_pool.clear_lent_tail();
        }
        slot_is_lent = std::move(next_lent);
        slot_lent_bytes_cur = next_bytes;
        slot_lend_cb(regions, allow_open_now);
      }
    } catch (...) {
      if (!reclaiming) {
        slot_is_lent = prev_lent;
        slot_lent_bytes_cur = prev_bytes;
        if (kv_pool.enabled) {
          if (prev_kv_tail < kv_pool.usable_pages) (void)kv_pool.set_lent_tail(prev_kv_tail);
          else kv_pool.clear_lent_tail();
        }
      }
      if (got_dev && prev != cfg.device) (void)cudaSetDevice(prev);
      in_slot_lend_sync = false;
      throw;
    }
    if (got_dev && prev != cfg.device) (void)cudaSetDevice(prev);
    in_slot_lend_sync = false;
  }

  void reclaim_slot_lend_for(int need_slot, int32_t need_phys_page) {
    if (!slot_lend_cb || in_slot_lend_sync) return;
    const bool slot_hit = (need_slot >= 0 && static_cast<size_t>(need_slot) < slot_is_lent.size() &&
                           slot_is_lent[static_cast<size_t>(need_slot)] != 0);
    const bool kv_hit = (need_phys_page >= 0 && kv_pool.enabled && need_phys_page >= kv_pool.lent_tail_lo);
    if (!slot_hit && !kv_hit) return;
    sync_idle_slot_lend(need_slot, /*allow_kv_tail=*/!kv_hit, /*allow_open_now=*/false, /*force_update=*/true);
  }
  cudaGraphExec_t staged_graph = nullptr;
  size_t staged_begun_n = 0;
  bool run_staged = false;
  void clear_attached_spec_state() noexcept;

  bool (*tp_ep_moe_fn)(Impl&, int layer, int R, bool timed, cudaStream_t s, void* ctx) = nullptr;
  void* tp_ep_ctx = nullptr;

  // timing accumulators
  std::vector<LayerTime> t_sum;
  double head_us = 0;
  int t_steps = 0;
  // GPU idle between windows = this window's start stamp - the previous timed window's
  // head end (host gathering, input copy, graph launch); consecutive timed windows only
  double gap_us = 0;
  int gap_n = 0;
  unsigned long long last_head_end = 0;

  // ---- allocation -----------------------------------------------------------------------------------------------
  template <class T>
  T* dalloc(size_t n, uint64_t* tally) {
    void* p = nullptr;
    const size_t bytes = static_cast<size_t>(round_up(static_cast<int64_t>(n * sizeof(T)) + 16, 256));
    VX_CK_ALLOC(cudaMalloc(&p, bytes));
    try {
      dev_allocs.push_back(p);
    } catch (...) {
      (void)cudaFree(p);
      throw;
    }
    dev_bytes += bytes;
    *tally += bytes;
    VX_CK(cudaMemset(p, 0, bytes));
    return static_cast<T*>(p);
  }

  const gguf::TensorInfo* tensor_opt(const std::string& name) const {
    const auto* t = mf.tensor(name);
    if (!t) t = mf.tensor(name + ".weight");
    return t;
  }
  const gguf::TensorInfo* tensor(const std::string& name) const {
    const auto* t = tensor_opt(name);
    if (!t) fail("gpu: missing tensor {}", name);
    return t;
  }
  std::string blk(int l, const char* role) const { return "blk." + std::to_string(l) + "." + role; }

  // dense matrices and small vectors: names first, then one arena, then the copies (with optional TP sharding)
  std::vector<std::pair<const gguf::TensorInfo*, W*>> dense_list;
  std::vector<ShardSpec> dense_shards;
  std::vector<std::pair<const gguf::TensorInfo*, const float**>> vec_list;
  std::vector<ShardSpec> vec_shards;
  void want(const std::string& name, W& w, ShardSpec sh = ShardSpec{}) {
    dense_list.emplace_back(tensor(name), &w);
    dense_shards.push_back(sh);
  }
  void want_t(const gguf::TensorInfo* t, W& w, ShardSpec sh = ShardSpec{}) {
    dense_list.emplace_back(t, &w);
    dense_shards.push_back(sh);
  }
  void want_vec(const std::string& name, const float*& p, ShardSpec sh = ShardSpec{}) {
    vec_list.emplace_back(tensor(name), &p);
    vec_shards.push_back(sh);
  }

  static bool hc_up_positive_scales(const uint8_t* p, size_t bytes) {
    if (!p || !bytes || bytes % 34) return false;
    for (size_t b = 0; b < bytes; b += 34) {
      const uint16_t h = static_cast<uint16_t>(p[b]) | (static_cast<uint16_t>(p[b + 1]) << 8);
      if (h == 0 || h >= 0x7c00u) return false;  // zero, signed, infinity and NaN use the unchanged decoder
    }
    return true;
  }
  void upload_dense(bool copy_payload = true) {
    if (copy_payload && dense_payload_loaded) return;
    // HC int8 (registry "hc_q8", default-on): BF16 HC down / up re-quantized to Q8_0 (fewer bytes: fits the slot).
    const Entry* hq = reg.find("hc_q8", T_Q8_0, 1, cfg.card, cfg.sel);
    const bool hcq8 = hq && ((hq->lossy == Lossy::DefaultOn && cfg.sel.mode != Mode::Exact) ||
                             cfg.sel.has_opt_in("hc_q8"));
    auto sh_bytes_opt = [](uint32_t type, int n) -> std::optional<uint64_t> {
      return n == 0 ? std::optional<uint64_t>(0ull) : ggml_tensor_bytes(type, static_cast<uint64_t>(n));
    };
    auto mat_shape = [&](const gguf::TensorInfo* t, ShardSpec sh) -> std::tuple<int, int, uint64_t, uint64_t> {
      const int full_nc = static_cast<int>(t->shape.at(0));
      const int full_nr = static_cast<int>(t->n_elems / t->shape.at(0));
      int nc = full_nc, nr = full_nr;
      switch (sh.kind) {
        case ShardKind::None:
          if (sh.sub_rows > 0) nr = sh.sub_rows;
          break;
        case ShardKind::RowSlice: nr = sh.b; break;
        case ShardKind::ColSlice:
          nc = sh.b;
          if (sh.sub_rows > 0) nr = sh.sub_rows;
          break;
        case ShardKind::GdnQkvRows: nr = D.conv_dim; break;
        case ShardKind::GdnTiledVRows: nr = D.v_heads * sh.a; break;
        case ShardKind::GdnTiledVCols: nc = D.v_heads * D.vd; break;
      }
      const auto rb = ggml_tensor_bytes(t->type, static_cast<uint64_t>(nc));
      if (!rb) fail("gpu: {} sharded ncols {} not whole blocks for {}", t->name, nc, ggml_type_name(t->type));
      return {nc, nr, *rb, *rb * static_cast<uint64_t>(nr)};
    };
    auto vec_elems = [&](const gguf::TensorInfo* t, ShardSpec sh) -> uint64_t {
      switch (sh.kind) {
        case ShardKind::None: return t->n_elems;
        case ShardKind::GdnQkvRows: return static_cast<uint64_t>(D.conv_dim) * 4ull;
        case ShardKind::GdnTiledVRows: return static_cast<uint64_t>(D.v_heads) * static_cast<uint64_t>(sh.a);
        default: fail("gpu: unsupported vec shard kind on {}", t->name);
      }
    };
    const bool hcq8s = (!tp_shard_hc && (D_full.H == 2560 || D_full.H == 2048) && D_full.HC == 4 &&
                        cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance &&
                        dense::p15::hc_q8s_on());
    auto to_q8 = [&](const gguf::TensorInfo* t, ShardSpec sh) {
      const std::string& tn = t->name;
      auto [nc, nr, rb, raw_b] = mat_shape(t, sh);
      (void)rb; (void)raw_b;
      const bool merged_down = tn.find("hc_") != std::string::npos &&
                               (tn.ends_with("_down_inject.weight") || tn.ends_with("_down_inject")) &&
                               sh.base_row == 0 && (sh.kind != ShardKind::RowSlice || sh.a == 0) && nr > D_full.HC;
      const bool hc_du = merged_down ||
                         (tn.find("hc_") != std::string::npos &&
                          (tn.ends_with("_down.weight") || tn.ends_with("_up.weight") || tn.ends_with("_down") || tn.ends_with("_up")));
      const uint64_t ne = static_cast<uint64_t>(nc) * static_cast<uint64_t>(nr);
      return hcq8 && hc_du && t->type == T_BF16 && (nc % 32 == 0) && (ne % 32 == 0);
    };
    if (!cfg.lora_specs.empty() && !lora_host_loaded) {
      lora_set.clear();
      bool any_spec = false;
      for (const auto& sp : cfg.lora_specs) {
        if (!sp.empty()) {
          any_spec = true;
          (void)lora_set.load(lora::parse_lora_spec(sp));
        }
      }
      if (any_spec && lora_set.empty()) {
        fail("gpu: LoRA specifications loaded 0 valid adapter tensor pairs");
      }
      lora_host_loaded = true;
    }
    std::set<const W*> q8s_allowed, q8s_inj_allowed;
    if (hcq8s) {
      std::map<const W*, size_t> w_idx;
      for (size_t idx = 0; idx < dense_list.size(); ++idx) w_idx[dense_list[idx].second] = idx;
      const int exp_k = 4 * D_full.H;
      const int exp_m = D_full.H / 8;
      auto check_hc_triple = [&](const HcW& h) {
        auto idn = w_idx.find(&h.down);
        auto iup = w_idx.find(&h.up);
        if (idn == w_idx.end() || iup == w_idx.end()) return;
        const auto* tdn = dense_list[idn->second].first;
        const auto* tup = dense_list[iup->second].first;
        if (!lora_set.empty()) {
          if (!lora_set.find_pairs(tdn->name).empty() || !lora_set.find_pairs(tup->name).empty()) return;
          if (h.has_inject) {
            auto iinj_l = w_idx.find(&h.inject);
            if (iinj_l != w_idx.end() && !lora_set.find_pairs(dense_list[iinj_l->second].first->name).empty()) return;
          }
        }
        const ShardSpec sh_dn = dense_shards[idn->second];
        const ShardSpec sh_up = dense_shards[iup->second];
        if (!(to_q8(tdn, sh_dn) || tdn->type == T_Q8_0) || !(to_q8(tup, sh_up) || tup->type == T_Q8_0)) return;
        auto [dn_nc, dn_nr, dn_rb, dn_raw] = mat_shape(tdn, sh_dn);
        auto [up_nc, up_nr, up_rb, up_raw] = mat_shape(tup, sh_up);
        (void)dn_rb; (void)dn_raw; (void)up_rb; (void)up_raw;
        if (dn_nc != exp_k || dn_nr != exp_m || up_nc != exp_m || up_nr != exp_k) return;
        if (h.has_inject) {
          auto iinj = w_idx.find(&h.inject);
          if (iinj == w_idx.end()) return;
          const auto* tinj = dense_list[iinj->second].first;
          const ShardSpec sh_inj = dense_shards[iinj->second];
          auto [in_nc, in_nr, in_rb, in_raw] = mat_shape(tinj, sh_inj);
          (void)in_rb; (void)in_raw;
          const bool inj_t_ok = (tinj->type == T_BF16 || tinj->type == T_F16 || tinj->type == T_F32 || tinj->type == T_Q8_0);
          if (!inj_t_ok || in_nc != exp_k || in_nr != 4) return;
          if (tinj->type == T_BF16) q8s_inj_allowed.insert(&h.inject);
        }
        q8s_allowed.insert(&h.down);
        q8s_allowed.insert(&h.up);
      };
      for (const auto& lw : L) {
        check_hc_triple(lw.hc_attn);
        check_hc_triple(lw.hc_ffn);
      }
      check_hc_triple(hc_out);
    }
    auto to_q8s = [&](const gguf::TensorInfo* t, ShardSpec sh, const W* w) {
      return hcq8s && w && q8s_allowed.count(w) > 0 && (to_q8(t, sh) || t->type == T_Q8_0);
    };
    const bool rtf16_legacy = (cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance &&
                               dense::hc_tc::router_f16_tc_on());
    const bool rtf16_p15 = (cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance &&
                            dense::p15::rtf16_on());
    auto to_f16 = [&](const gguf::TensorInfo* t, ShardSpec sh, const W* w) {
      if (t->type != T_BF16) return false;
      const std::string& tn = t->name;
      auto [nc, nr, rb, raw_b] = mat_shape(t, sh);
      (void)rb; (void)raw_b;
      if (hcq8s && w && q8s_inj_allowed.count(w) > 0) return true;
      const bool rt_only = rtf16_p15 && tn.find("ffn_gate_inp") != std::string::npos && nc == 2560;
      if (rt_only) return true;
      if (!rtf16_legacy) return false;
      const bool match = tn.find("ffn_gate_inp") != std::string::npos ||
                         tn.find("indexer.q_proj") != std::string::npos ||
                         tn.find("indexer.k_proj") != std::string::npos;
      return match && (nc % 32 == 0);
    };
    const bool rq_allowed = (cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance);
    const bool dense_rq_allowed = rq_allowed && !cfg.sel.has_disable("dense_rq");
    const bool head_rq_allowed = rq_allowed && !cfg.sel.has_disable("head_rq");
    const char* env_dense_rq = std::getenv("VX_DENSE_RQ");
    const char* env_head_rq = std::getenv("VX_HEAD_RQ");
    const char* eff_dense_rq = (env_dense_rq && *env_dense_rq) ? env_dense_rq
                                                               : (cfg.auto_dense_rq.empty() ? nullptr : cfg.auto_dense_rq.c_str());
    const char* eff_head_rq = (env_head_rq && *env_head_rq) ? env_head_rq
                                                            : (cfg.auto_head_rq.empty() ? nullptr : cfg.auto_head_rq.c_str());
    const uint32_t dense_rq_fmt = dense_rq_allowed ? dense::parse_requant_fmt(eff_dense_rq) : 0u;
    const uint32_t head_rq_fmt = head_rq_allowed ? dense::parse_requant_fmt(eff_head_rq) : 0u;
    applied_dense_rq_fmt = dense_rq_fmt;
    applied_head_rq_fmt = head_rq_fmt;
    auto requant_dst = [&](const gguf::TensorInfo* t, ShardSpec sh, const W* w) -> uint32_t {
      if (t->type != T_Q8_0 || to_q8s(t, sh, w)) return 0u;
      auto [nc, nr, rb, raw_b] = mat_shape(t, sh);
      (void)rb; (void)raw_b;
      if ((nc % 256) != 0 || nr < 256) return 0u;
      if (w == &head) return head_rq_fmt;
      if (dense_rq_fmt == 0u) return 0u;
      const std::string& tn = t->name;
      if (tn.find("hc_") != std::string::npos || tn.find("ffn_gate_inp") != std::string::npos ||
          tn.find("indexer") != std::string::npos || tn.find("token_embd") != std::string::npos ||
          tn.find("ple_") != std::string::npos)
        return 0u;
      return dense_rq_fmt;
    };
    auto stored_type = [&](const gguf::TensorInfo* t, ShardSpec sh, const W* w) -> int {
      if (to_q8s(t, sh, w)) return 1000 + static_cast<int>(T_Q8_0);
      if (to_q8(t, sh)) return static_cast<int>(T_Q8_0);
      if (to_f16(t, sh, w)) return static_cast<int>(T_F16);
      if (const uint32_t rq = requant_dst(t, sh, w); rq != 0u) return static_cast<int>(rq);
      return static_cast<int>(t->type);
    };
    auto stored = [&](const gguf::TensorInfo* t, ShardSpec sh, const W* w) {
      auto [nc, nr, rb, raw_b] = mat_shape(t, sh);
      (void)rb;
      const uint64_t ne = static_cast<uint64_t>(nc) * static_cast<uint64_t>(nr);
      int64_t b = static_cast<int64_t>(raw_b);
      if (to_q8s(t, sh, w)) {
        const bool is_up = t->name.ends_with("_up.weight") || t->name.ends_with("_up");
        b = is_up ? (static_cast<int64_t>(nr) * dense::p15::q8s_up_row_bytes(nc)) : static_cast<int64_t>(ne / 32 * 34);
      } else if (to_q8(t, sh)) {
        b = static_cast<int64_t>(ne / 32 * 34);
      } else if (const uint32_t rq = requant_dst(t, sh, w); rq != 0u) {
        b = static_cast<int64_t>(static_cast<uint64_t>(nr) * dense::requant_k_row_bytes(rq, nc));
      }
      return static_cast<uint64_t>(round_up(b + 16, 256));
    };
    // Hot dense class: norms (vec_list) -> HC down/up/inject -> layer gate routers (ffn_gate_inp / ffn_gate_inp_shexp).
    auto hot_tier = [](const gguf::TensorInfo* t) -> int {
      const std::string& tn = t->name;
      if (tn.find("hc_") != std::string::npos) return 1;
      if (tn.find("ffn_gate_inp") != std::string::npos) return 2;
      return 0;
    };
    uint64_t hot_mat_b = 0, cold_mat_b = 0, vtotal = 0;
    for (size_t idx = 0; idx < dense_list.size(); ++idx) {
      const auto* t = dense_list[idx].first;
      const W* w = dense_list[idx].second;
      const ShardSpec sh = dense_shards[idx];
      if (hot_tier(t) > 0) hot_mat_b += stored(t, sh, w);
      else cold_mat_b += stored(t, sh, w);
    }
    for (size_t idx = 0; idx < vec_list.size(); ++idx) {
      const uint64_t ve = vec_elems(vec_list[idx].first, vec_shards[idx]);
      vtotal += static_cast<uint64_t>(round_up(static_cast<int64_t>(ve * 4) + 16, 256));
    }
    const uint64_t hot_need = vtotal + hot_mat_b;
    const uint64_t cold_need = cold_mat_b;
    const uint64_t all_need = hot_need + cold_need;
    // bench --arms (gpu/weight_cache.h): the same layout from the same mapped file comes back from the previous engine
    // of this process instead of a second upload; the key names every tensor, its shard spec, stored type, and source bytes
    bool hot_from_cache = false, cold_from_cache = false;
    if (!hot_dense_arena && !dense_arena && copy_payload && weight_cache_on()) {
      std::string lay_hot = std::format("tp={}:{}:{};", tp_dense_active ? 1 : 0, tp_rank, tp_world);
      std::string lay_cold = lay_hot;
      for (size_t idx = 0; idx < vec_list.size(); ++idx) {
        const auto* t = vec_list[idx].first;
        const ShardSpec sh = vec_shards[idx];
        lay_hot += std::format("{}|v|{}:{}:{}|{};", t->name, static_cast<int>(sh.kind), sh.a, sh.b,
                               static_cast<const void*>(mf.tensor_data(*t)));
      }
      for (int tier : {1, 2})
        for (size_t idx = 0; idx < dense_list.size(); ++idx) {
          const auto* t = dense_list[idx].first;
          const W* w = dense_list[idx].second;
          const ShardSpec sh = dense_shards[idx];
          if (hot_tier(t) == tier)
            lay_hot += std::format("{}|{}|{}:{}:{}:{}:{}|{};", t->name, stored_type(t, sh, w),
                                   static_cast<int>(sh.kind), sh.a, sh.b, sh.base_row, sh.sub_rows, static_cast<const void*>(mf.tensor_data(*t)));
        }
      for (size_t idx = 0; idx < dense_list.size(); ++idx) {
        const auto* t = dense_list[idx].first;
        const W* w = dense_list[idx].second;
        const ShardSpec sh = dense_shards[idx];
        if (hot_tier(t) == 0)
          lay_cold += std::format("{}|{}|{}:{}:{}:{}:{}|{};", t->name, stored_type(t, sh, w),
                                  static_cast<int>(sh.kind), sh.a, sh.b, sh.base_row, sh.sub_rows, static_cast<const void*>(mf.tensor_data(*t)));
      }
      if (hot_need > 0) {
        hot_cache_key = std::format("dense_hot:{:016x}:{}", weight_key_hash(lay_hot), hot_need);
        hot_dense_arena = static_cast<uint8_t*>(weight_cache_take(hot_cache_key, hot_need, &dense_hc_up_positive));
        hot_from_cache = hot_dense_arena != nullptr;
        hot_dense_uploaded = hot_from_cache;
        if (!hot_from_cache) {
          VX_CK_ALLOC(cudaMalloc(reinterpret_cast<void**>(&hot_dense_arena), hot_need));
          VX_CK(cudaMemset(hot_dense_arena, 0, hot_need));
        }
      } else {
        hot_from_cache = true;
      }
      if (cold_need > 0) {
        dense_cache_key = std::format("dense_cold:{:016x}:{}", weight_key_hash(lay_cold), cold_need);
        dense_arena = static_cast<uint8_t*>(weight_cache_take(dense_cache_key, cold_need, nullptr));
        cold_from_cache = dense_arena != nullptr;
        cold_dense_uploaded = cold_from_cache;
        if (!cold_from_cache) {
          VX_CK_ALLOC(cudaMalloc(reinterpret_cast<void**>(&dense_arena), cold_need));
          VX_CK(cudaMemset(dense_arena, 0, cold_need));
        }
      } else {
        cold_from_cache = true;
      }
      dev_bytes += all_need;
      hot_dense_bytes = hot_need;
      cold_dense_bytes = cold_need;
      dense_bytes = all_need;
    } else if (!hot_dense_arena && !dense_arena) {
      if (hot_need > 0) {
        VX_CK_ALLOC(cudaMalloc(reinterpret_cast<void**>(&hot_dense_arena), hot_need));
        dev_allocs.push_back(hot_dense_arena);
        VX_CK(cudaMemset(hot_dense_arena, 0, hot_need));
      }
      if (cold_need > 0) {
        VX_CK_ALLOC(cudaMalloc(reinterpret_cast<void**>(&dense_arena), cold_need));
        dev_allocs.push_back(dense_arena);
        VX_CK(cudaMemset(dense_arena, 0, cold_need));
      }
      dev_bytes += all_need;
      hot_dense_bytes = hot_need;
      cold_dense_bytes = cold_need;
      dense_bytes = all_need;
    } else if (dense_bytes != all_need || hot_dense_bytes != hot_need || cold_dense_bytes != cold_need) {
      fail("gpu: prepared dense layout changed before load");
    }
    const bool from_cache = hot_from_cache && cold_from_cache;
    const bool copy_hot = copy_payload && !hot_from_cache;
    const bool copy_cold = copy_payload && !cold_from_cache;
    if (from_cache) dense_note = std::format("dense {:.3f} GB taken over from the previous engine of this process (no upload)", dense_bytes / 1e9);
    uint64_t hot_off = 0, cold_off = 0;
    std::vector<float> tmp, tmp_sh;
    const int g_ratio = D_full.k_heads > 0 ? (D_full.v_heads / D_full.k_heads) : 1;
    for (size_t idx = 0; idx < vec_list.size(); ++idx) {
      const auto* t = vec_list[idx].first;
      const float** p = vec_list[idx].second;
      const ShardSpec sh = vec_shards[idx];
      const uint64_t ve = vec_elems(t, sh);
      // VX-03: validate source tensor length and every shard slice before any host dequant/memcpy.
      if (sh.kind == ShardKind::GdnQkvRows) {
        if (D_full.k_heads <= 0 || D.k_heads <= 0 || D.kd <= 0 || D.vd <= 0 || g_ratio <= 0 ||
            tp_rank < 0 || tp_rank >= tp_world)
          fail("gpu: invalid GDN QKV shard geometry for {}", t->name);
        const uint64_t total_ch =
            2ULL * static_cast<uint64_t>(D_full.k_heads) * static_cast<uint64_t>(D.kd) +
            static_cast<uint64_t>(g_ratio) * static_cast<uint64_t>(D_full.k_heads) * static_cast<uint64_t>(D.vd);
        const uint64_t need_full = total_ch * 4ULL;
        if (t->n_elems < need_full)
          fail("gpu: tensor {} has {} elems, need >= {} for TP GdnQkvRows split", t->name, t->n_elems, need_full);
      } else if (sh.kind == ShardKind::GdnTiledVRows) {
        if (sh.a <= 0 || D_full.k_heads <= 0 || D.k_heads <= 0 || g_ratio <= 0 ||
            tp_rank < 0 || tp_rank >= tp_world)
          fail("gpu: invalid GDN tiled-V shard geometry for {}", t->name);
        const uint64_t need_full =
            static_cast<uint64_t>(g_ratio) * static_cast<uint64_t>(D_full.k_heads) * static_cast<uint64_t>(sh.a);
        if (t->n_elems < need_full)
          fail("gpu: tensor {} has {} elems, need >= {} for TP GdnTiledVRows split", t->name, t->n_elems, need_full);
      } else if (t->n_elems < ve) {
        fail("gpu: tensor {} has {} elems, need >= {}", t->name, t->n_elems, ve);
      }
      if (copy_hot) {
        tmp.resize(t->n_elems);
        quant::dequant_row(t->type, mf.tensor_data(*t), tmp.data(), static_cast<int64_t>(t->n_elems));
        if (sh.kind == ShardKind::None) {
          VX_CK(cudaMemcpy(hot_dense_arena + hot_off, tmp.data(), tmp.size() * 4, cudaMemcpyHostToDevice));
        } else if (sh.kind == ShardKind::GdnQkvRows) {
          tmp_sh.resize(ve);
          size_t dst_off = 0;
          auto cp = [&](int ch0, int chn) {
            if (ch0 < 0 || chn < 0) fail("gpu: negative GDN QKV slice [{}, +{}) for {}", ch0, chn, t->name);
            const size_t src_o = static_cast<size_t>(ch0) * 4;
            const size_t cnt = static_cast<size_t>(chn) * 4;
            if (src_o > tmp.size() || cnt > tmp.size() - src_o || dst_off > tmp_sh.size() || cnt > tmp_sh.size() - dst_off)
              fail("gpu: GDN QKV slice [{}, +{}) out of bounds (src={}, dst={}) for {}",
                   src_o, cnt, tmp.size(), tmp_sh.size(), t->name);
            std::memcpy(tmp_sh.data() + dst_off, tmp.data() + src_o, cnt * sizeof(float));
            dst_off += cnt;
          };
          const int q_off = tp_rank * D.k_heads * D.kd;
          const int k_off = D_full.k_heads * D.kd + tp_rank * D.k_heads * D.kd;
          cp(q_off, D.k_heads * D.kd);
          cp(k_off, D.k_heads * D.kd);
          for (int m = 0; m < g_ratio; ++m)
            cp(2 * D_full.k_heads * D.kd + (m * D_full.k_heads + tp_rank * D.k_heads) * D.vd, D.k_heads * D.vd);
          if (dst_off != tmp_sh.size())
            fail("gpu: GDN QKV packed size {} != expected {} for {}", dst_off, tmp_sh.size(), t->name);
          VX_CK(cudaMemcpy(hot_dense_arena + hot_off, tmp_sh.data(), tmp_sh.size() * 4, cudaMemcpyHostToDevice));
        } else if (sh.kind == ShardKind::GdnTiledVRows) {
          tmp_sh.resize(ve);
          size_t dst_off = 0;
          for (int m = 0; m < g_ratio; ++m) {
            const size_t src_o = static_cast<size_t>(m * D_full.k_heads + tp_rank * D.k_heads) * static_cast<size_t>(sh.a);
            const size_t cnt = static_cast<size_t>(D.k_heads) * static_cast<size_t>(sh.a);
            if (src_o > tmp.size() || cnt > tmp.size() - src_o || dst_off > tmp_sh.size() || cnt > tmp_sh.size() - dst_off)
              fail("gpu: GDN tiled-V slice [{}, +{}) out of bounds (src={}, dst={}) for {}",
                   src_o, cnt, tmp.size(), tmp_sh.size(), t->name);
            std::memcpy(tmp_sh.data() + dst_off, tmp.data() + src_o, cnt * sizeof(float));
            dst_off += cnt;
          }
          if (dst_off != tmp_sh.size())
            fail("gpu: GDN tiled-V packed size {} != expected {} for {}", dst_off, tmp_sh.size(), t->name);
          VX_CK(cudaMemcpy(hot_dense_arena + hot_off, tmp_sh.data(), tmp_sh.size() * 4, cudaMemcpyHostToDevice));
        }
      }
      *p = reinterpret_cast<const float*>(hot_dense_arena + hot_off);
      hot_off += static_cast<uint64_t>(round_up(static_cast<int64_t>(ve * 4) + 16, 256));
    }
    int hcq8_n = 0;
    uint64_t hcq8_saved = 0;
    int rq_dense_n = 0, rq_head_n = 0;
    uint64_t rq_saved = 0;
    std::vector<uint8_t> q8buf, shbuf;
    auto gather_mat = [&](const gguf::TensorInfo* t, ShardSpec sh, int nc, int nr, uint64_t rb, uint64_t raw_b) -> const uint8_t* {
      const uint8_t* raw_src = mf.tensor_data(*t);
      auto ck_src_span = [&](uint64_t byte_off, uint64_t byte_len, const char* what) {
        if (byte_off > t->nbytes || byte_len > t->nbytes - byte_off)
          fail("gpu: {} {} byte span [{}, +{}) exceeds tensor size {}", t->name, what, byte_off, byte_len, t->nbytes);
      };
      if (sh.kind == ShardKind::None && sh.base_row == 0) {
        ck_src_span(0, raw_b, "None");
        return raw_src;
      }
      if (sh.base_row < 0) fail("gpu: {} negative base_row {}", t->name, sh.base_row);
      const auto full_rb_opt = ggml_tensor_bytes(t->type, t->shape.at(0));
      if (!full_rb_opt) fail("gpu: {} rows are not whole blocks", t->name);
      const uint64_t full_rb = *full_rb_opt;
      const uint64_t base_off = static_cast<uint64_t>(sh.base_row) * full_rb;
      ck_src_span(base_off, 0, "base_row");
      const uint8_t* src = raw_src + base_off;
      if (sh.kind == ShardKind::None) {
        ck_src_span(base_off, raw_b, "None");
        return src;
      }
      if (sh.kind == ShardKind::RowSlice) {
        if (sh.a < 0) fail("gpu: {} negative RowSlice start {}", t->name, sh.a);
        const uint64_t off = base_off + static_cast<uint64_t>(sh.a) * full_rb;
        ck_src_span(off, raw_b, "RowSlice");
        return raw_src + off;
      }
      shbuf.resize(static_cast<size_t>(raw_b));
      uint8_t* dst = shbuf.data();
      if (sh.kind == ShardKind::ColSlice) {
        const auto off_opt = sh_bytes_opt(t->type, sh.a);
        const auto len_opt = sh_bytes_opt(t->type, sh.b);
        if (!off_opt || !len_opt || *len_opt != rb || *off_opt + rb > full_rb)
          fail("gpu: {} ColSlice [{}, +{}) unaligned for {}", t->name, sh.a, sh.b, ggml_type_name(t->type));
        if (nr > 0) ck_src_span(base_off, static_cast<uint64_t>(nr) * full_rb, "ColSlice");
        for (int r = 0; r < nr; ++r)
          std::memcpy(dst + static_cast<uint64_t>(r) * rb, src + static_cast<uint64_t>(r) * full_rb + *off_opt, static_cast<size_t>(rb));
      } else if (sh.kind == ShardKind::GdnQkvRows) {
        uint8_t* cur = dst;
        auto cp_rows = [&](int r0, int rn) {
          if (r0 < 0 || rn < 0) fail("gpu: {} invalid GdnQkvRows span [{}, +{})", t->name, r0, rn);
          const uint64_t roff = base_off + static_cast<uint64_t>(r0) * full_rb;
          const uint64_t nb = static_cast<uint64_t>(rn) * full_rb;
          ck_src_span(roff, nb, "GdnQkvRows");
          if (static_cast<uint64_t>(cur - dst) + nb > raw_b)
            fail("gpu: {} GdnQkvRows dst overflow", t->name);
          std::memcpy(cur, raw_src + roff, static_cast<size_t>(nb));
          cur += nb;
        };
        cp_rows(tp_rank * D.k_heads * D.kd, D.k_heads * D.kd);
        cp_rows(D_full.k_heads * D.kd + tp_rank * D.k_heads * D.kd, D.k_heads * D.kd);
        for (int m = 0; m < g_ratio; ++m)
          cp_rows(2 * D_full.k_heads * D.kd + (m * D_full.k_heads + tp_rank * D.k_heads) * D.vd, D.k_heads * D.vd);
      } else if (sh.kind == ShardKind::GdnTiledVRows) {
        uint8_t* cur = dst;
        for (int m = 0; m < g_ratio; ++m) {
          const uint64_t r0 = static_cast<uint64_t>(m * D_full.k_heads + tp_rank * D.k_heads) * static_cast<uint64_t>(sh.a);
          const uint64_t roff = base_off + r0 * full_rb;
          const uint64_t nb = static_cast<uint64_t>(D.k_heads * sh.a) * full_rb;
          ck_src_span(roff, nb, "GdnTiledVRows");
          if (static_cast<uint64_t>(cur - dst) + nb > raw_b)
            fail("gpu: {} GdnTiledVRows dst overflow", t->name);
          std::memcpy(cur, raw_src + roff, static_cast<size_t>(nb));
          cur += nb;
        }
      } else if (sh.kind == ShardKind::GdnTiledVCols) {
        const int chunk_cols = D.k_heads * D.vd;
        const auto chunk_b_opt = sh_bytes_opt(t->type, chunk_cols);
        if (!chunk_b_opt) fail("gpu: {} GdnTiledVCols chunk {} unaligned for {}", t->name, chunk_cols, ggml_type_name(t->type));
        const uint64_t cb = *chunk_b_opt;
        std::vector<uint64_t> offs(static_cast<size_t>(g_ratio), 0ull);
        for (int m = 0; m < g_ratio; ++m) {
          const int c0 = (m * D_full.k_heads + tp_rank * D.k_heads) * D.vd;
          const auto o = sh_bytes_opt(t->type, c0);
          if (!o || *o + cb > full_rb) fail("gpu: {} GdnTiledVCols col {} unaligned for {}", t->name, c0, ggml_type_name(t->type));
          offs[static_cast<size_t>(m)] = *o;
        }
        if (nr > 0) ck_src_span(base_off, static_cast<uint64_t>(nr) * full_rb, "GdnTiledVCols");
        for (int r = 0; r < nr; ++r) {
          const uint8_t* srow = src + static_cast<uint64_t>(r) * full_rb;
          uint8_t* drow = dst + static_cast<uint64_t>(r) * rb;
          for (int m = 0; m < g_ratio; ++m)
            std::memcpy(drow + static_cast<uint64_t>(m) * cb, srow + offs[static_cast<size_t>(m)], static_cast<size_t>(cb));
        }
      }
      (void)nc;
      return shbuf.data();
    };
    // Fresh uploads inspect exactly the bytes copied. Cache hits inherit only this arena's proof, never a pointer map.
    if (!hot_from_cache || dense_hc_up_positive.size() != dense_list.size()) dense_hc_up_positive.assign(dense_list.size(), 0);
    std::vector<uint64_t> mat_off(dense_list.size(), 0);
    for (int tier : {1, 2}) {
      for (size_t idx = 0; idx < dense_list.size(); ++idx) {
        const auto* t = dense_list[idx].first;
        if (hot_tier(t) == tier) {
          mat_off[idx] = hot_off;
          hot_off += stored(t, dense_shards[idx], dense_list[idx].second);
        }
      }
    }
    for (size_t idx = 0; idx < dense_list.size(); ++idx) {
      const auto* t = dense_list[idx].first;
      if (hot_tier(t) == 0) {
        mat_off[idx] = cold_off;
        cold_off += stored(t, dense_shards[idx], dense_list[idx].second);
      }
    }
    size_t dense_index = 0;
    for (auto& [t, w] : dense_list) {
      const size_t proof_index = dense_index++;
      const ShardSpec sh = dense_shards[proof_index];
      auto [nc, nr, rb, raw_b] = mat_shape(t, sh);
      const bool is_hot = hot_tier(t) > 0;
      uint8_t* base_arena = is_hot ? hot_dense_arena : dense_arena;
      const uint64_t off = mat_off[proof_index];
      const bool copy = is_hot ? copy_hot : copy_cold;
      const bool hc_up = t->name.find("hc_") != std::string::npos &&
                         (t->name.ends_with("_up.weight") || t->name.ends_with("_up"));
      w->hc_up_positive = false;
      w->hc_q8s = false;
      if (to_q8(t, sh)) {
        const bool q8s_flag = to_q8s(t, sh, w);
        const uint64_t ne = static_cast<uint64_t>(nc) * static_cast<uint64_t>(nr);
        const size_t q8bytes = static_cast<size_t>(ne / 32 * 34);
        const int up_rb = dense::p15::q8s_up_row_bytes(nc);
        const size_t out_bytes = (q8s_flag && hc_up) ? (static_cast<size_t>(nr) * up_rb) : q8bytes;
        if (copy) {
          const uint8_t* src_ptr = gather_mat(t, sh, nc, nr, rb, raw_b);
          q8buf.resize(q8bytes);
          dense::bf16_to_q8_0(reinterpret_cast<const uint16_t*>(src_ptr), static_cast<int64_t>(ne), q8buf.data());
          dense_hc_up_positive[proof_index] = hc_up && hc_up_positive_scales(q8buf.data(), q8buf.size());
          if (q8s_flag) {
            std::vector<uint8_t> q8sbuf(out_bytes);
            if (hc_up) dense::p15::pack_q8_to_q8s_up(q8buf.data(), q8sbuf.data(), nr, nc);
            else dense::p15::pack_q8_to_q8s_down(q8buf.data(), q8sbuf.data(), nr, nc);
            VX_CK(cudaMemcpy(base_arena + off, q8sbuf.data(), q8sbuf.size(), cudaMemcpyHostToDevice));
          } else {
            VX_CK(cudaMemcpy(base_arena + off, q8buf.data(), q8buf.size(), cudaMemcpyHostToDevice));
          }
        }
        w->d = base_arena + off;
        w->type = T_Q8_0;
        w->hc_q8s = q8s_flag;
        w->hc_up_positive = copy_payload && hc_up && dense_hc_up_positive[proof_index] != 0;
        w->ncols = nc;
        w->nrows = nr;
        w->row_bytes = (q8s_flag && hc_up) ? up_rb : static_cast<int64_t>(w->ncols / 32 * 34);
        ++hcq8_n;
        hcq8_saved += static_cast<int64_t>(raw_b) - static_cast<int64_t>(out_bytes);
        continue;
      }
      if (to_q8s(t, sh, w)) {
        const int up_rb = dense::p15::q8s_up_row_bytes(nc);
        const size_t out_bytes = hc_up ? (static_cast<size_t>(nr) * up_rb) : static_cast<size_t>(raw_b);
        if (copy) {
          const uint8_t* src_ptr = gather_mat(t, sh, nc, nr, rb, raw_b);
          std::vector<uint8_t> q8sbuf(out_bytes);
          if (hc_up) dense::p15::pack_q8_to_q8s_up(src_ptr, q8sbuf.data(), nr, nc);
          else dense::p15::pack_q8_to_q8s_down(src_ptr, q8sbuf.data(), nr, nc);
          VX_CK(cudaMemcpy(base_arena + off, q8sbuf.data(), q8sbuf.size(), cudaMemcpyHostToDevice));
        }
        w->d = base_arena + off;
        w->type = T_Q8_0;
        w->hc_q8s = true;
        w->hc_up_positive = false;
        w->ncols = nc;
        w->nrows = nr;
        w->row_bytes = hc_up ? up_rb : static_cast<int64_t>(rb);
        continue;
      }
      if (to_f16(t, sh, w)) {
        const uint64_t ne = static_cast<uint64_t>(nc) * static_cast<uint64_t>(nr);
        if (copy) {
          const uint8_t* src_ptr = gather_mat(t, sh, nc, nr, rb, raw_b);
          q8buf.resize(static_cast<size_t>(raw_b));
          dense::bf16_to_f16(reinterpret_cast<const uint16_t*>(src_ptr), static_cast<int64_t>(ne),
                             reinterpret_cast<uint16_t*>(q8buf.data()));
          VX_CK(cudaMemcpy(base_arena + off, q8buf.data(), static_cast<size_t>(raw_b), cudaMemcpyHostToDevice));
        }
        w->d = base_arena + off;
        w->type = T_F16;
        w->ncols = nc;
        w->nrows = nr;
        w->row_bytes = static_cast<int64_t>(rb);
        continue;
      }
      if (const uint32_t rq = requant_dst(t, sh, w); rq != 0u) {
        const size_t rq_rb = dense::requant_k_row_bytes(rq, nc);
        const size_t rq_bytes = static_cast<size_t>(nr) * rq_rb;
        if (copy) {
          const uint8_t* src_ptr = gather_mat(t, sh, nc, nr, rb, raw_b);
          q8buf.resize(rq_bytes);
          dense::requant_q8_0_mat_parallel(src_ptr, nr, nc, rq, q8buf.data());
          VX_CK(cudaMemcpy(base_arena + off, q8buf.data(), rq_bytes, cudaMemcpyHostToDevice));
        }
        w->d = base_arena + off;
        w->type = rq;
        w->ncols = nc;
        w->nrows = nr;
        w->row_bytes = static_cast<int64_t>(rq_rb);
        if (w == &head) ++rq_head_n;
        else ++rq_dense_n;
        if (raw_b > rq_bytes) rq_saved += raw_b - static_cast<uint64_t>(rq_bytes);
        continue;
      }
      if (copy) {
        const uint8_t* src_ptr = gather_mat(t, sh, nc, nr, rb, raw_b);
        VX_CK(cudaMemcpy(base_arena + off, src_ptr, static_cast<size_t>(raw_b), cudaMemcpyHostToDevice));
        if (is_hot)
          dense_hc_up_positive[proof_index] = hc_up && t->type == T_Q8_0 &&
              hc_up_positive_scales(src_ptr, static_cast<size_t>(raw_b));
      }
      w->hc_up_positive = copy_payload && hc_up && t->type == T_Q8_0 && dense_hc_up_positive[proof_index] != 0;
      w->d = base_arena + off;
      w->type = t->type;
      w->ncols = nc;
      w->nrows = nr;
      w->row_bytes = static_cast<int64_t>(rb);
      if (!gemv_supported(static_cast<int>(t->type))) fail("gpu: {} has format {} (no GEMV)", t->name, ggml_type_name(t->type));
      if (w->ncols % 32) fail("gpu: {} has {} columns (not a multiple of 32)", t->name, w->ncols);
      if (static_cast<int>(t->type) >= T_FITQ_T2 && static_cast<int>(t->type) <= T_FITQ_T5) {
        if (w->ncols % 128) fail("gpu: {} has {} columns (FITQ requires a multiple of 128)", t->name, w->ncols);
        has_fitq_dense = true;
      }
    }
    hc_q8_active = hcq8 && hq && hq->grade(1) == Precision::Lossy && hcq8_n > 0;
    if (hcq8)
      hcq8_note = std::format("HC int8 (hc_q8, lossy, default-on): {} HC down / up matrices re-quantized BF16 -> Q8_0, {:.3f} GB less dense",
                              hcq8_n, hcq8_saved / 1e9);
    if (rq_dense_n > 0 || rq_head_n > 0) {
      std::string parts;
      if (rq_dense_n > 0)
        parts += std::format("{} dense -> {}", rq_dense_n, ggml_type_name(dense_rq_fmt));
      if (rq_head_n > 0) {
        if (!parts.empty()) parts += ", ";
        parts += std::format("{} head -> {}", rq_head_n, ggml_type_name(head_rq_fmt));
      }
      dense_rq_note = std::format("dense_rq (opt-in lossy): {} (from Q8_0), {:.3f} GB less VRAM", parts, rq_saved / 1e9);
      record_lossy("dense_rq:" + parts);
    }
    if (copy_payload) {
      if (hot_dense_arena) hot_dense_uploaded = true;
      if (dense_arena) cold_dense_uploaded = true;
      dense_payload_loaded = true;
      for (const auto& sh : mf.shards()) sh.map.drop_cache(false);
    }
    // Load --lora adapters and bind matching dense W matrices on GPU (including all TP ShardKinds)
    if (copy_payload && !lora_set.empty() && lora_slots.empty()) {
      std::vector<float> h_sc;
      h_sc.reserve(lora_set.adapters().size());
      for (const auto& ad : lora_set.adapters()) h_sc.push_back(ad.scale);
      d_lora_scales = dalloc<float>(h_sc.size(), &dense_bytes);
      VX_CK(cudaMemcpy(d_lora_scales, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
      std::vector<uint8_t> pair_matched(lora_set.pairs().size(), 0);
      std::vector<float> loc_a, loc_b;
      for (size_t idx = 0; idx < dense_list.size(); ++idx) {
        const auto* t = dense_list[idx].first;
        W* w = dense_list[idx].second;
        const ShardSpec sh = dense_shards[idx];
        const auto pids = lora_set.find_pairs(t->name);
        if (pids.empty()) continue;
        const int full_nc = static_cast<int>(t->shape.at(0));
        const int full_nr = static_cast<int>(t->n_elems / t->shape.at(0));
        std::vector<kern::DeviceLoraBinding> binds;
        for (int pid : pids) {
          const auto& pr = lora_set.pairs()[static_cast<size_t>(pid)];
          const std::string& ad_name = lora_set.adapters()[static_cast<size_t>(pr.adapter_idx)].name;
          if (pr.in_dim != full_nc || pr.out_dim != full_nr) {
            fail("gpu: LoRA adapter '{}' tensor '{}' shape mismatch: adapter is [out={}, in={}], model tensor is [out={}, in={}]",
                 ad_name, t->name, pr.out_dim, pr.in_dim, full_nr, full_nc);
          }
          loc_a.clear();
          loc_b.clear();
          auto append_b_rows = [&](int r0, int rn, const char* what) {
            if (r0 < 0 || rn < 0 || r0 + rn > full_nr) {
              fail("gpu: LoRA adapter '{}' tensor '{}' {} row span [{}, +{}) exceeds full_nr={}",
                   ad_name, t->name, what, r0, rn, full_nr);
            }
            const size_t off = static_cast<size_t>(r0) * static_cast<size_t>(pr.rank);
            const size_t cnt = static_cast<size_t>(rn) * static_cast<size_t>(pr.rank);
            loc_b.insert(loc_b.end(), pr.b.begin() + static_cast<std::ptrdiff_t>(off),
                         pr.b.begin() + static_cast<std::ptrdiff_t>(off + cnt));
          };
          if (sh.kind == ShardKind::None) {
            if (w->ncols != full_nc)
              fail("gpu: LoRA '{}' '{}' None ncols mismatch ({} != {})", ad_name, t->name, w->ncols, full_nc);
            loc_a = pr.a;
            append_b_rows(sh.base_row, w->nrows, "None");
          } else if (sh.kind == ShardKind::RowSlice) {
            if (w->ncols != full_nc || w->nrows != sh.b)
              fail("gpu: LoRA '{}' '{}' RowSlice shape mismatch (w=[{},{}], sh.b={})", ad_name, t->name, w->nrows, w->ncols, sh.b);
            loc_a = pr.a;
            append_b_rows(sh.base_row + sh.a, sh.b, "RowSlice");
          } else if (sh.kind == ShardKind::ColSlice) {
            if (sh.a < 0 || sh.b != w->ncols || sh.a + sh.b > full_nc)
              fail("gpu: LoRA '{}' '{}' ColSlice [{}, +{}) invalid for full_nc={}, w->ncols={}",
                   ad_name, t->name, sh.a, sh.b, full_nc, w->ncols);
            loc_a.resize(static_cast<size_t>(pr.rank) * static_cast<size_t>(sh.b));
            for (int k = 0; k < pr.rank; ++k) {
              std::memcpy(loc_a.data() + static_cast<size_t>(k) * static_cast<size_t>(sh.b),
                          pr.a.data() + static_cast<size_t>(k) * static_cast<size_t>(full_nc) + static_cast<size_t>(sh.a),
                          static_cast<size_t>(sh.b) * sizeof(float));
            }
            append_b_rows(sh.base_row, w->nrows, "ColSlice");
          } else if (sh.kind == ShardKind::GdnQkvRows) {
            if (w->ncols != full_nc)
              fail("gpu: LoRA '{}' '{}' GdnQkvRows ncols mismatch ({} != {})", ad_name, t->name, w->ncols, full_nc);
            loc_a = pr.a;
            loc_b.reserve(static_cast<size_t>(w->nrows) * static_cast<size_t>(pr.rank));
            append_b_rows(sh.base_row + tp_rank * D.k_heads * D.kd, D.k_heads * D.kd, "GdnQkvRows:Q");
            append_b_rows(sh.base_row + D_full.k_heads * D.kd + tp_rank * D.k_heads * D.kd, D.k_heads * D.kd, "GdnQkvRows:K");
            for (int m = 0; m < g_ratio; ++m) {
              append_b_rows(sh.base_row + 2 * D_full.k_heads * D.kd + (m * D_full.k_heads + tp_rank * D.k_heads) * D.vd,
                            D.k_heads * D.vd, "GdnQkvRows:V");
            }
          } else if (sh.kind == ShardKind::GdnTiledVRows) {
            if (w->ncols != full_nc || sh.a <= 0)
              fail("gpu: LoRA '{}' '{}' GdnTiledVRows invalid (ncols={}, full_nc={}, sh.a={})",
                   ad_name, t->name, w->ncols, full_nc, sh.a);
            loc_a = pr.a;
            loc_b.reserve(static_cast<size_t>(w->nrows) * static_cast<size_t>(pr.rank));
            for (int m = 0; m < g_ratio; ++m) {
              append_b_rows(sh.base_row + (m * D_full.k_heads + tp_rank * D.k_heads) * sh.a,
                            D.k_heads * sh.a, "GdnTiledVRows");
            }
          } else if (sh.kind == ShardKind::GdnTiledVCols) {
            const int chunk_cols = D.k_heads * D.vd;
            if (w->ncols != g_ratio * chunk_cols)
              fail("gpu: LoRA '{}' '{}' GdnTiledVCols ncols mismatch ({} != {})",
                   ad_name, t->name, w->ncols, g_ratio * chunk_cols);
            loc_a.resize(static_cast<size_t>(pr.rank) * static_cast<size_t>(w->ncols));
            for (int k = 0; k < pr.rank; ++k) {
              const float* srow = pr.a.data() + static_cast<size_t>(k) * static_cast<size_t>(full_nc);
              float* drow = loc_a.data() + static_cast<size_t>(k) * static_cast<size_t>(w->ncols);
              for (int m = 0; m < g_ratio; ++m) {
                const int c0 = (m * D_full.k_heads + tp_rank * D.k_heads) * D.vd;
                if (c0 < 0 || c0 + chunk_cols > full_nc)
                  fail("gpu: LoRA '{}' '{}' GdnTiledVCols span [{}, +{}) exceeds full_nc={}",
                       ad_name, t->name, c0, chunk_cols, full_nc);
                std::memcpy(drow + static_cast<size_t>(m) * static_cast<size_t>(chunk_cols),
                            srow + static_cast<size_t>(c0),
                            static_cast<size_t>(chunk_cols) * sizeof(float));
              }
            }
            append_b_rows(sh.base_row, w->nrows, "GdnTiledVCols");
          } else {
            fail("gpu: LoRA '{}' '{}' unsupported ShardKind {}", ad_name, t->name, static_cast<int>(sh.kind));
          }
          if (loc_a.size() != static_cast<size_t>(pr.rank) * static_cast<size_t>(w->ncols) ||
              loc_b.size() != static_cast<size_t>(w->nrows) * static_cast<size_t>(pr.rank)) {
            fail("gpu: LoRA '{}' '{}' sliced A/B size mismatch (got A={}, B={}, expected A={}, B={})",
                 ad_name, t->name, loc_a.size(), loc_b.size(),
                 static_cast<size_t>(pr.rank) * static_cast<size_t>(w->ncols),
                 static_cast<size_t>(w->nrows) * static_cast<size_t>(pr.rank));
          }
          float* da = dalloc<float>(loc_a.size(), &dense_bytes);
          float* db = dalloc<float>(loc_b.size(), &dense_bytes);
          VX_CK(cudaMemcpy(da, loc_a.data(), loc_a.size() * sizeof(float), cudaMemcpyHostToDevice));
          VX_CK(cudaMemcpy(db, loc_b.data(), loc_b.size() * sizeof(float), cudaMemcpyHostToDevice));
          binds.push_back(kern::DeviceLoraBinding{da, db, pr.rank, w->ncols, w->nrows, pr.adapter_idx, pr.alpha_scale});
          if (pr.rank > lora_max_rank) lora_max_rank = pr.rank;
          pair_matched[static_cast<size_t>(pid)] = 1;
        }
        if (!binds.empty()) {
          w->lora_slot = static_cast<int>(lora_slots.size());
          lora_slots.push_back(std::move(binds));
        }
      }
      // Explicitly reject unsupported LoRA targets (e.g. routed MoE experts, embeddings, norms, unknown tensors)
      for (size_t pid = 0; pid < lora_set.pairs().size(); ++pid) {
        if (pair_matched[pid]) continue;
        const auto& pr = lora_set.pairs()[pid];
        const std::string& ad_name = lora_set.adapters()[static_cast<size_t>(pr.adapter_idx)].name;
        const std::string_view base(pr.base_tensor);
        auto ends_with = [](std::string_view s, std::string_view sfx) {
          return s.size() >= sfx.size() && s.substr(s.size() - sfx.size()) == sfx;
        };
        if (ends_with(base, "ffn_gate_exps") || ends_with(base, "ffn_up_exps") || ends_with(base, "ffn_down_exps")) {
          fail("gpu: LoRA adapter '{}' targets routed MoE expert tensor '{}' which is unsupported (only dense linear layers are supported)",
               ad_name, pr.base_tensor);
        }
        if (base == "token_embd" || base == "per_layer_token_embd" || ends_with(base, "_norm") ||
            ends_with(base, ".ssm_a") || ends_with(base, ".ssm_dt.bias") || ends_with(base, ".ssm_conv1d")) {
          fail("gpu: LoRA adapter '{}' targets non-linear tensor '{}' which is unsupported (only dense linear layers are supported)",
               ad_name, pr.base_tensor);
        }
        const bool exists_in_model = (mf.tensor(base) != nullptr) || (mf.tensor(pr.base_tensor + ".weight") != nullptr);
        if (!exists_in_model) {
          fail("gpu: LoRA adapter '{}' targets unknown tensor '{}' not present in model", ad_name, pr.base_tensor);
        }
        if (base.size() > 4 && base.substr(0, 4) == "blk.") {
          const size_t dot2 = base.find('.', 4);
          if (dot2 != std::string_view::npos && dot2 > 4) {
            int blk_l = -1;
            const std::string lstr(base.substr(4, dot2 - 4));
            char* end = nullptr;
            const long lv = std::strtol(lstr.c_str(), &end, 10);
            if (end && end != lstr.c_str() && *end == '\0' && lv >= 0 && lv < n_model_layers) {
              blk_l = static_cast<int>(lv);
            }
            if (blk_l >= lb && blk_l < le) {
              fail("gpu: LoRA adapter '{}' targets layer-{} tensor '{}' which is unsupported on this stage",
                   ad_name, blk_l, pr.base_tensor);
            }
            if (blk_l < 0) {
              fail("gpu: LoRA adapter '{}' targets out-of-range layer tensor '{}'", ad_name, pr.base_tensor);
            }
          }
        } else if (last_stage || (tp_dense_active && le == n_model_layers)) {
          fail("gpu: LoRA adapter '{}' targets unsupported tensor '{}'", ad_name, pr.base_tensor);
        }
      }
      if (lora_max_rank > 0) {
        const size_t slice_elems = static_cast<size_t>(kLoraTileRows) * static_cast<size_t>(lora_max_rank);
        d_lora_tmp_pool = dalloc<float>(static_cast<size_t>(kMaxLoraScratchStreams) * slice_elems, &buf_bytes);
        lora_tmp_slice_elems = slice_elems;
      }
    }
  }

  // Family preference policy: when another family is Exact for an (op, format) in every R bucket of the graphs, the mode
  // uses it and leaves S1's entries of that (op, format) out (format-qualified disable "op/s1@FMT"), so the registry
  // never holds two exact bit classes for one (op, format). `--disable '*/dense2'` makes the other family unusable and
  // with it this preference: S1's kernels come back.
  void prefer_families() {
    prefer_note = kern::prefer_non_s1_families(reg, cfg.card, cfg.sel, buckets, kGemvRows);
  }

  // PLE table by direct I/O through a row cache of Config::ple_cache_gb; checked against the mapped file
  // on 64 rows spread over the table (the only reads of the map's PLE pages)
  void open_ple_reader() {
    const auto& sh = mf.shards().at(static_cast<size_t>(ple_tensor->shard));
    const char* allow_hdd = std::getenv("VX_ALLOW_HDD");
    const bool hdd_ok = cfg.allow_hdd || (allow_hdd && *allow_hdd && std::atoi(allow_hdd) != 0);
    const auto st_info = platform::storage_for(sh.path);
    if (!hdd_ok && st_info.kind == platform::StorageKind::Hdd) {
      fail("gpu: rotational HDD detected on {} ({}) — refusing live direct PLE reads (random 4 KB seeks stall decode). "
           "Move the model to an SSD, keep PLE mapped in RAM (--ple-map / VX_PLE_DIRECT=0), or pass --allow-hdd (VX_ALLOW_HDD=1) to override.",
           st_info.device.empty() ? "hdd" : st_info.device, sh.path.string());
    }
    const uint64_t n_rows = ple_tensor->nbytes / static_cast<uint64_t>(ple_row_bytes);
    ple_reader = std::make_unique<tier::PleTier>(sh.path, ple_tensor->abs_offset, static_cast<uint64_t>(ple_row_bytes), n_rows,
                                                  static_cast<uint64_t>(cfg.ple_cache_gb * 1e9),
                                                  s7_opt_env() ? std::max(64, cfg.ple_io_threads) : cfg.ple_io_threads);
    std::vector<int64_t> ids;
    for (int k = 0; k < 64; ++k) ids.push_back(static_cast<int64_t>((n_rows - 1) * static_cast<uint64_t>(k) / 63));
    std::vector<uint8_t> got(ids.size() * static_cast<size_t>(ple_row_bytes));
    std::vector<uint8_t*> dst;
    for (size_t k = 0; k < ids.size(); ++k) dst.push_back(got.data() + k * static_cast<size_t>(ple_row_bytes));
    ple_reader->gather(ids.data(), dst.data(), static_cast<int>(ids.size()));
    int same = 0;
    for (size_t k = 0; k < ids.size(); ++k)
      same += std::memcmp(dst[k], ple_tab + static_cast<uint64_t>(ids[k]) * ple_row_bytes, static_cast<size_t>(ple_row_bytes)) == 0;
    if (same != static_cast<int>(ids.size())) fail("gpu: PLE direct reads differ from the mapped file ({} of {} rows equal)", same, ids.size());
    ple_note = std::format("PLE rows by direct I/O: row cache {:.0f} MB ({} rows), SSD queue depth {}, self-check {}/{} rows equal to the map",
                           ple_reader->cache_bytes() / 1e6, ple_reader->cache_rows(), std::max(16, cfg.ple_io_threads), same, ids.size());
  }
  std::string io_report() const {
    if (!ple_reader) return ple_layer >= 0 ? "PLE rows from the mapped file (page cache)" : "";
    const auto& s = ple_reader->stats();
    return std::format("PLE rows: {} windows, {} rows, cache hits {:.1f} %, {} direct reads, {:.1f} us per window gathering ({:.1f} us of "
                       "reads per read call); direct bytes {}, prefetched rows {}, prefetch hits {}, waited rows {}, cold rows {}",
                       ple_windows, s.rows, s.rows ? 100.0 * static_cast<double>(s.hits) / static_cast<double>(s.rows) : 0.0, s.reads,
                       ple_windows ? ple_us / static_cast<double>(ple_windows) : 0.0,
                       s.calls ? s.read_us / static_cast<double>(s.calls) : 0.0,
                       s.bytes_read, s.prefetched, s.prefetch_hits, s.waited, s.cold);
  }

  // fills `w` in place: want() keeps pointers into it until upload_dense() runs
  void hc(const std::string& p, bool inject, HcW& w) {
    want_vec(p + "_norm", w.norm);
    const gguf::TensorInfo* merged = inject ? tensor_opt(p + "_down_inject") : nullptr;
    const int hc_lr = mb.hp.hc_low_rank;
    const int hc_n = D_full.HC > 0 ? D_full.HC : mb.hp.hc_count;
    if (merged) {
      const int64_t merged_rows = static_cast<int64_t>(merged->n_elems / merged->shape.at(0));
      if (merged_rows != static_cast<int64_t>(hc_lr + hc_n))
        fail("gpu: {}_down_inject rows {} != hc_low_rank ({}) + hc ({})", p, merged_rows, hc_lr, hc_n);
    }
    if (tp_dense_active && tp_shard_hc) {
      const int c0 = tp_hc_s0 * D.H, cn = tp_hc_local * D.H;
      if (merged) want_t(merged, w.down, {ShardKind::ColSlice, c0, cn, 0, hc_lr});
      else want(p + "_down", w.down, {ShardKind::ColSlice, c0, cn});
      want(p + "_up", w.up, {ShardKind::RowSlice, c0, cn});
      w.has_inject = inject;
      if (inject) {
        if (merged) want_t(merged, w.inject, {ShardKind::ColSlice, c0, cn, hc_lr, hc_n});
        else want(p + "_inject", w.inject, {ShardKind::ColSlice, c0, cn});
      }
    } else {
      if (merged) want_t(merged, w.down, {ShardKind::RowSlice, 0, hc_lr});
      else want(p + "_down", w.down);
      want(p + "_up", w.up);
      w.has_inject = inject;
      if (inject) {
        if (merged) want_t(merged, w.inject, {ShardKind::RowSlice, hc_lr, hc_n});
        else want(p + "_inject", w.inject);
      }
    }
  }

  std::map<std::string, std::string> parse_s3_opts() const {
    std::map<std::string, std::string> m;
    const auto it = cfg.track_opts.find("s3");
    const char* env = std::getenv("VX_S3");
    std::string src;
    if (it != cfg.track_opts.end()) {
      if (!it->second.empty() && it->second[0] == '+')
        src = (env && *env ? std::string(env) + ";" : std::string()) + it->second.substr(1);
      else
        src = it->second;
    } else if (env) {
      src = std::string(env);
    }
    if (src.empty()) return m;
    std::stringstream ss(src);
    std::string kv;
    while (std::getline(ss, kv, ';')) {
      if (kv.empty()) continue;
      const size_t q = kv.find('=');
      if (q == std::string::npos) m[kv] = "1";
      else m[kv.substr(0, q)] = kv.substr(q + 1);
    }
    return m;
  }

  // ---- load -------------------------------------------------------------------------------------------------------
  Impl(const gguf::ModelFiles& f, const model::ModelBinding& b, const Config& c, std::vector<platform::LogicalCpu> cpus,
       bool defer_load = false)
      : mf(f), mb(b), cfg(c), load_cpus(std::move(cpus)) {
    // A constructor-body throw does not call ~Impl. This guard runs while all
    // members and published owner contexts are still alive, before member unwind.
    struct ConstructionGuard {
      Impl* engine;
      ~ConstructionGuard() { if (engine) engine->destroy_runtime(); }
    } construction{this};
    const double t0 = now_s();
    const auto& hp = mb.hp;
    VX_CK(cudaSetDevice(cfg.device));
    device_valid_ = true;
    {
      cudaDeviceProp dev_prop{};
      VX_CK(cudaGetDeviceProperties(&dev_prop, cfg.device));
      if (cfg.card.cc_major <= 0) {
        cfg.card.cc_major = dev_prop.major;
        cfg.card.cc_minor = dev_prop.minor;
      }
      if (cfg.card.name.empty()) cfg.card.name = dev_prop.name;
      if (cfg.card.app_clock_mhz <= 0) {
        int clk_khz = 0;
        if (cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, cfg.device) == cudaSuccess && clk_khz > 0)
          cfg.card.app_clock_mhz = clk_khz / 1000;
      }
      if (cfg.pull_ctas <= 0) {
        const char* env_auto_pull = std::getenv("VX_AUTO_PULL_CTAS");
        const bool auto_pull_on = !(env_auto_pull && env_auto_pull[0] == '0');
        cfg.pull_ctas = auto_pull_on ? recommended_pull_ctas(dev_prop.multiProcessorCount) : 8;
      }
      if (cfg.pull_ctas < 1) cfg.pull_ctas = 1;
      size_t fb = 0, phys_tb = 0;
      (void)cudaMemGetInfo(&fb, &phys_tb);
      size_t tb = cfg.card.vram ? static_cast<size_t>(cfg.card.vram) : phys_tb;
      if (!cfg.sim_vram_applied && cfg.layer_begin == 0 && cfg.layer_end <= 0) {
        const uint64_t sim_tb = sim_vram_bytes_for_device(cfg.device, tb);
        if (sim_tb > 0 && sim_tb != tb) {
          cfg.card.vram = sim_tb;
          cfg.sim_vram_applied = true;
          tb = static_cast<size_t>(sim_tb);
        }
      }
      if (cfg.card.vram == 0 && tb > 0) cfg.card.vram = tb;
      if (cfg.sim_vram_applied && cfg.card.vram > 0)
        place_note += std::format("[SIM_VRAM {:.2f} GiB] ", static_cast<double>(cfg.card.vram) / 1073741824.0);
    }
    // Match S3's existing parse_opts precedence and last-key-wins syntax. This changes only the batch-invariance requirement;
    // Mode stays Default, so the existing lossy selection policy is not silently changed.
    s3_tier_ssd = false;
    s3_ram_capped = false;
    bool allow_lane_stage = false;
    {
      const int n_lay = mb.hp.n_layer > 0 ? mb.hp.n_layer : 48;
      const int st_b = cfg.layer_begin > 0 ? cfg.layer_begin : 0;
      const int st_e = (cfg.layer_end > 0 && cfg.layer_end <= n_lay) ? cfg.layer_end : n_lay;
      const double stage_frac = std::max(1, st_e - st_b) / static_cast<double>(n_lay);
      const auto options = parse_s3_opts();
      const auto r = options.find("repro");
      if (r != options.end() && r->second == "1") cfg.sel.require_batch_invariance = true;
      double ram_gb = cfg.expert_ram_gb;
      if (const auto rg = options.find("ram_gb"); rg != options.end()) ram_gb = std::stod(rg->second);
      double vram_cap_gb = cfg.expert_vram_gb;
      if (const auto vg = options.find("vram_gb"); vg != options.end()) vram_cap_gb = std::stod(vg->second);
      const double stage_exp_gb = (static_cast<double>(mb.bytes.routed_expert) * stage_frac) / 1e9;
      const double stage_dense_gb = (static_cast<double>(mb.bytes.dense) * stage_frac) / 1e9;
      const double card_vram_gb = static_cast<double>(cfg.card.vram) / 1e9;
      double est_vram_exp_gb = std::max(0.0, card_vram_gb - stage_dense_gb - 2.0);
      if (vram_cap_gb >= 0.0) est_vram_exp_gb = std::min(est_vram_exp_gb, vram_cap_gb);
      const double non_vram_exp_gb = std::max(0.0, stage_exp_gb - est_vram_exp_gb);
      const double ple_gb = static_cast<double>(mb.bytes.ple_table) / 1e9;
      if (ram_gb >= 0.0 && stage_exp_gb > 0.5 && ram_gb < stage_exp_gb + ple_gb) s3_ram_capped = true;
      const auto tr = options.find("tier");
      const std::string tier_opt = tr != options.end() ? tr->second : "auto";
      if (tier_opt == "1") {
        s3_tier_ssd = true;
      } else if (tier_opt != "0" && non_vram_exp_gb > 0.5) {
        if (ram_gb >= 0.0 && ram_gb + 1.0 < non_vram_exp_gb) s3_tier_ssd = true;
        else {
          const auto rp = platform::ram_probe();
          const double avail_gb = static_cast<double>(rp.avail) / 1e9;
          const double usable_gb = std::max(0.0, avail_gb - platform::ram_margin_gb(avail_gb));
          if (rp.avail > 0 && usable_gb * stage_frac < non_vram_exp_gb) s3_tier_ssd = true;
        }
      }
      const double fv_est_init = stage_exp_gb > 0.5 ? std::clamp(est_vram_exp_gb / stage_exp_gb, 0.0, 1.0) : 1.0;
      const int lane_mode = kern::lane::lane_layout_mode();
      const bool mode_ok = (cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance);
      if (lane_mode == 0) {
        allow_lane_stage = false;
      } else if (lane_mode < 0) {
        // Auto: enable on VRAM-dominant stages (fv >= 0.45, +1.75% on 32 GB VRAM);
        // keep canonical on 16 GB MissServer/MissDesktop (-0.45%) and S5 Tier (-24.4%).
        allow_lane_stage = mode_ok && !s3_tier_ssd && fv_est_init >= 0.45;
      } else if (lane_mode == 1) {
        allow_lane_stage = mode_ok && !s3_tier_ssd;
      } else {
        allow_lane_stage = mode_ok;
      }
    }
    VX_CK(::vx_fd::create_prio_stream(&st, ::vx_fd::main_prio_level() > 0));
    init_device_tables();
    register_kernels(reg);
    apply_s1_verdicts(reg);
    // Equal cost estimates must prefer the candidate dispatcher in --verify, without inventing a zero cost.
    // Unverified/Default-only checks exclude it in normal, exact and reproducible selections.
    Registry dense_candidates;
    dense::register_dense_kernels(dense_candidates);
    dense::register_tc2_dispatch(dense_candidates);
    for (const Entry& e : dense_candidates.entries()) if (e.impl == dense::kTc2Impl) reg.add(e);
    for (const Entry& e : dense_candidates.entries()) if (e.impl != dense::kTc2Impl) reg.add(e);
    dense::register_dense_expert_kernels(reg);  // routed experts are unchanged
    for (const Track& t : tracks()) {
      if (std::find(cfg.tracks_off.begin(), cfg.tracks_off.end(), t.name) != cfg.tracks_off.end()) {
        track_note += std::format(" {} (off)", t.name);
        continue;
      }
      active.push_back(&t);
      track_note += std::format(" {}", t.name);
      if (t.add_kernels) t.add_kernels(reg);
    }
    for (const std::string& n : cfg.tracks_off)
      if (std::none_of(tracks().begin(), tracks().end(), [&](const Track& t) { return n == t.name; }))
        track_note += std::format(" {} (not in this build)", n);
    D.H = hp.n_embd;
    D.HC = hp.hc_count;
    D.HCH = D.H * D.HC;
    D.k_heads = hp.ssm_group;
    D.v_heads = hp.ssm_dt_rank;
    D.kd = hp.ssm_state;
    if (D.v_heads <= 0) fail("gpu: invalid ssm_dt_rank {}", D.v_heads);
    D.vd = hp.ssm_inner / D.v_heads;
    D.conv_dim = 2 * D.k_heads * D.kd + D.v_heads * D.vd;
    D.q_heads = hp.n_head;
    D.kv_heads = hp.n_head_kv;
    D.hd = hp.key_length;
    D.ix_heads = hp.indexer_heads;
    D.ix_dim = hp.indexer_key_length;
    const int body_cr_n = std::min(hp.n_layer, static_cast<int>(hp.compress_ratios.size()));
    int body_ix_ratio = 0;
    for (int i = 0; i < body_cr_n; ++i) {
      const int r = hp.compress_ratios[static_cast<size_t>(i)];
      if (r > 0) {
        if (body_ix_ratio > 0 && r != body_ix_ratio)
          fail("gpu: mixed body indexer compress ratios ({} vs {})", body_ix_ratio, r);
        body_ix_ratio = r;
      }
    }
    if (body_ix_ratio > 0) D.ix_ratio = body_ix_ratio;
    if (D.ix_ratio <= 0) fail("gpu: invalid indexer compress ratio {}", D.ix_ratio);
    D.ix_top_blocks = hp.indexer_top_k / D.ix_ratio;
    D.n_expert = hp.n_expert;
    D.n_used = hp.n_expert_used;
    D.ff = hp.expert_ff;
    D.eps = static_cast<float>(hp.rms_eps > 0 ? hp.rms_eps : 1e-6);
    const auto* rd = mf.kv(hp.arch + ".rope.dimension_count");
    D.rot = rd ? static_cast<int>(rd->as_int()) : D.hd / 4;
    D.page = 64;
    const KvMode km = resolve_kv_mode(cfg);
    P.kv_mode = km;
    for (auto& f : cfg.sel.opt_in) {
      if (f == "kv-k32") f = "kv_k32";
      else if (f == "kv-int8") f = "kv_int8";
      else if (f == "kv-q4" || f == "kv_nvfp4" || f == "kv-nvfp4" || f == "kv_fp4" || f == "kv-fp4") f = "kv_q4";
      else if (f == "kv-k16v8" || f == "k16v8") f = "kv_k16v8";
      else if (f == "kv-k8v4" || f == "k8v4") f = "kv_k8v4";
    }
    if (cfg.sel.mode != Mode::Exact && cfg.kv_mode.has_value() && *cfg.kv_mode == KvMode::K32V16) {
      if (!cfg.sel.has_opt_in("kv_k32"))
        cfg.sel.opt_in.emplace_back("kv_k32");
    }
    {
      const Selection kv_sel_chk = effective_selection_for_kv(cfg);
      if (P.kv_mode == KvMode::Int8) {
        const bool has_i8_opt = kv_sel_chk.has_opt_in("kv_int8") && !kv_sel_chk.has_disable("kv_int8");
        if (kv_sel_chk.mode != Mode::Default || kv_sel_chk.require_batch_invariance || !has_i8_opt)
          fail("gpu: int8 KV cache (kv_int8) is an opt-in lossy option (644-item task check -2.46 pp): requires --mode default (non-reproducible) and explicit --opt-in kv_int8");
      } else if (P.kv_mode == KvMode::Q4) {
        const bool has_q4_opt = kv_sel_chk.has_opt_in("kv_q4") && !kv_sel_chk.has_disable("kv_q4");
        if (kv_sel_chk.mode != Mode::Default || kv_sel_chk.require_batch_invariance || !has_q4_opt)
          fail("gpu: 4-bit NVFP4 KV cache (kv_q4) requires --mode default (non-reproducible) and explicit --opt-in kv_q4");
      } else if (P.kv_mode == KvMode::K16V8) {
        const bool has_opt = kv_sel_chk.has_opt_in("kv_k16v8") && !kv_sel_chk.has_disable("kv_k16v8");
        if (kv_sel_chk.mode != Mode::Default || kv_sel_chk.require_batch_invariance || !has_opt)
          fail("gpu: asymmetric K16+V8 KV cache (kv_k16v8) requires --mode default (non-reproducible) and explicit --opt-in kv_k16v8");
      } else if (P.kv_mode == KvMode::K8V4) {
        const bool has_opt = kv_sel_chk.has_opt_in("kv_k8v4") && !kv_sel_chk.has_disable("kv_k8v4");
        if (kv_sel_chk.mode != Mode::Default || kv_sel_chk.require_batch_invariance || !has_opt)
          fail("gpu: asymmetric K8+V4 KV cache (kv_k8v4) requires --mode default (non-reproducible) and explicit --opt-in kv_k8v4");
      }
    }
    resolve_max_context(mb, cfg, cfg.card.vram);
    D.max_pages = (cfg.max_context + D.page - 1) / D.page;
    D.max_blocks = D.max_pages * D.page / D.ix_ratio;
    sel_stride = static_cast<int>(round_up(D.ix_top_blocks * D.ix_ratio + D.ix_ratio, 4));
    if (D.H <= 0 || (D.H % 32) != 0 || D.ff <= 0 || (D.ff % 32) != 0)
      fail("gpu: hidden size {} and expert_ff {} must be positive multiples of 32", D.H, D.ff);
    if (D.HC != 4) fail("gpu: the HC epilogues assume 4 streams (file has {})", D.HC);
    if (D.kd != 128 || D.vd != 128) fail("gpu: the GDN kernels assume 128 x 128 heads (file {} x {})", D.kd, D.vd);
    if (D.hd != 256 || D.ix_dim != 128) fail("gpu: the QSA kernels assume head 256 / indexer 128 (file {} / {})", D.hd, D.ix_dim);
    if (D.n_expert <= 0 || D.n_expert > 512 || (D.n_expert % 32) != 0)
      fail("gpu: expert count {} must be a positive multiple of 32 <= 512", D.n_expert);
    if (D.page % D.ix_ratio) fail("gpu: KV page {} not a multiple of the indexer block {}", D.page, D.ix_ratio);
    if (D.ix_ratio != 4) fail("gpu: QSA raw-key ring requires indexer ratio 4 (file {})", D.ix_ratio);
    // Decode R buckets: 1, 2, 4, 8 (or max_rows below 8), then multiples of 8 up to max_rows (R1); the tracks add the
    // buckets of the kinds they serve. The window buffers take the largest bucket of any kind (rows_cap).
    if (cfg.max_rows < 1 || cfg.max_rows > kMaxWindowRows) fail("gpu: window buckets go up to {} rows", kMaxWindowRows);
    const int low_cap = std::min(cfg.max_rows, kGemvRows);
    for (int r = 1; r <= low_cap; r *= 2) buckets.push_back(r);
    if (buckets.back() < low_cap) buckets.push_back(low_cap);
    for (int r = 2 * kGemvRows; r < cfg.max_rows + kGemvRows; r += kGemvRows) buckets.push_back(r);
    kind_buckets[static_cast<int>(WindowKind::Decode)] = buckets;
    for (int k = 1; k < kWindowKinds; ++k) {
      std::vector<int> b;
      for (const Track* t : active)
        if (t->buckets) t->buckets(cfg, static_cast<WindowKind>(k), b);
      std::sort(b.begin(), b.end());
      b.erase(std::unique(b.begin(), b.end()), b.end());
      kind_buckets[k] = b;
    }
    rows_cap = 0;
    for (int k = 0; k < kWindowKinds; ++k)
      for (int R : kind_buckets[k]) {
        if (R < 1 || R > kMaxWindowRows || (R > kGemvRows && R != 12 && R % kGemvRows))
          fail("gpu: window kind {} asks for R {} (buckets: 1..{}, 12, or multiples of {} up to {})", k, R, kGemvRows, kGemvRows, kMaxWindowRows);
        rows_cap = std::max(rows_cap, R);
      }
    prefer_families();
    const uint32_t kv_fmt = kv_format_of(P.kv_mode);
    // Bit-class validation over the buckets the registry is asked for (above kGemvRows a window asks for the 8-row chunk's entries)
    if (const std::string v = reg.validate(cfg.card, cfg.sel, std::min(rows_cap, kGemvRows)); !v.empty()) fail("gpu: registry: {}", v);
    {
      Selection kv_sel = effective_selection_for_kv(cfg);
      if (kv_sel.mode == Mode::Exact) kv_sel.verify = false;
      if (!reg.find("kv", kv_fmt, 1, cfg.card, kv_sel)) {
        const bool cross_arch_exact = cfg.sel.mode == Mode::Exact && !kern::CardMatch{}.matches_exact(cfg.card);
        fail("gpu: registry: kv {} is not allowed in {} mode{}",
             format_name(kv_fmt),
             cfg.sel.mode == Mode::Exact ? "exact" : cfg.sel.mode == Mode::Reproducible ? "reproducible" : "default",
             cross_arch_exact
                 ? " (exact mode starts only on Exact-verified architectures, currently sm_70; on other GPUs use --mode reproducible or set VX_ALLOW_CROSS_ARCH_EXACT=1 [unverified])"
                 : "");
      }
    }
    if (D.rot <= 0 || (D.rot % 2) != 0) fail("gpu: invalid RoPE dimension {}", D.rot);
    inv_freq.resize(static_cast<size_t>(D.rot / 2));
    const double theta = hp.rope_base > 0 ? hp.rope_base : 1e7;
    for (int i = 0; i < D.rot / 2; ++i) inv_freq[i] = static_cast<float>(1.0 / std::pow(theta, (2.0 * i) / D.rot));

    n_model_layers = hp.n_layer;
    if (cfg.mtp_only_carrier) {
      lb = 0;
      le = 0;
      first_stage = false;
      last_stage = false;
      ple_layer = -1;
      D_full = D;
      const auto* te = tensor("token_embd");
      const int full_vocab = static_cast<int>(te->shape.at(1));
      D.vocab = full_vocab;
      D_full.vocab = full_vocab;
      embd_host = mf.tensor_data(*te);
      embd_type = te->type;
      const auto eb = ggml_tensor_bytes(te->type, te->shape.at(0));
      if (!eb || (te->shape.at(0) % 32) != 0 || !kern::deq32_rt_supported(static_cast<int>(te->type)))
        fail("gpu: unsupported token_embd format {} (width {})", ggml_type_name(te->type), te->shape.at(0));
      embd_row_bytes = static_cast<int64_t>(*eb);
      if (const auto* v = mf.kv(hp.arch + ".ple.eos_token_id")) eos = v->as_int();
      d_inv_freq = dalloc<float>(inv_freq.size(), &buf_bytes);
      VX_CK(cudaMemcpy(d_inv_freq, inv_freq.data(), inv_freq.size() * sizeof(float), cudaMemcpyHostToDevice));
      kern::set_fast_fp32_math_device(fast_fp32_math_flag() != 0);
      if (cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance) {
        if (dense::tc2x::tx_on() || dense::tc2x::l2_txq_on()) dense::tc2x::tx_init_device();
        dense::p15::init_device();
        dense::hc_tc::init_device();
      }
      load_ready = true;
      t_load = now_s() - t0;
      construction.engine = nullptr;
      return;
    }
    lb = cfg.layer_begin;
    le = cfg.layer_end < 0 ? hp.n_layer : cfg.layer_end;
    if (lb < 0 || lb >= le || le > hp.n_layer) fail("gpu: stage layers [{}, {}) outside the model's {} layers", lb, le, hp.n_layer);
    first_stage = (lb == 0);
    last_stage = (le == hp.n_layer) && (cfg.ep_world <= 1 || cfg.ep_rank + 1 == cfg.ep_world);
    D_full = D;
    tp_rank = cfg.ep_rank;
    tp_world = cfg.ep_world;
    const auto* te_probe = tensor("token_embd");
    const int full_vocab = static_cast<int>(te_probe->shape.at(1));
    D_full.vocab = full_vocab;
    {
      const char* env_tpd = std::getenv("VX_TP_DENSE");
      const bool tpd_want = !env_tpd || !*env_tpd || std::atoi(env_tpd) != 0;
      const bool has_model_head = (le == hp.n_layer);
      const char* env_shc = std::getenv("VX_TP_SHARD_HC");
      const bool shc_want = (lb == 0 && has_model_head) && env_shc && *env_shc && std::atoi(env_shc) != 0;
      if (tpd_want && tp_world > 1 && tp_rank >= 0 && tp_rank < tp_world &&
          D_full.k_heads % tp_world == 0 && D_full.v_heads % tp_world == 0 &&
          D_full.q_heads % tp_world == 0 &&
          (D_full.kv_heads % tp_world == 0 || tp_world % D_full.kv_heads == 0) &&
          (!shc_want || (D_full.HC % tp_world == 0 && (D_full.HC % 4) == 0 &&
                         (hp.hc_low_rank % 4) == 0 && (hp.hc_low_rank + D_full.HC) <= D_full.H)) &&
          (!has_model_head || (full_vocab % tp_world == 0 && (full_vocab / tp_world) % 4 == 0)) &&
          ((D_full.k_heads / tp_world) * D_full.vd) % 256 == 0 &&
          ((D_full.q_heads / tp_world) * D_full.hd) % 256 == 0) {
        tp_dense_active = true;
        tp_shard_hc = shc_want;
        tp_hc_local = tp_shard_hc ? (D_full.HC / tp_world) : D_full.HC;
        tp_hc_s0 = tp_shard_hc ? (tp_rank * tp_hc_local) : 0;
        tp_head_nrows = has_model_head ? (full_vocab / tp_world) : 0;
        tp_head_off = has_model_head ? (tp_rank * tp_head_nrows) : 0;
        D.k_heads = D_full.k_heads / tp_world;
        D.v_heads = D_full.v_heads / tp_world;
        D.conv_dim = 2 * D.k_heads * D.kd + D.v_heads * D.vd;
        D.q_heads = D_full.q_heads / tp_world;
        D.kv_heads = std::max(1, D_full.kv_heads / tp_world);
        const char* env_ovl = std::getenv("VX_TP_STREAM_OVL");
        if (!env_ovl || !*env_ovl || std::atoi(env_ovl) != 0) {
          int lp = 0, gp = 0;
          if (cudaDeviceGetStreamPriorityRange(&lp, &gp) == cudaSuccess && lp != gp)
            VX_CK(cudaStreamCreateWithPriority(&tp_sh_st, cudaStreamNonBlocking, lp));
          else
            VX_CK(cudaStreamCreateWithFlags(&tp_sh_st, cudaStreamNonBlocking));
          VX_CK(cudaEventCreateWithFlags(&tp_ev0, cudaEventDisableTiming));
          VX_CK(cudaEventCreateWithFlags(&tp_ev1, cudaEventDisableTiming));
          VX_CK(cudaEventCreateWithFlags(&tp_ev_ab, cudaEventDisableTiming));
        }
      }
    }
#if defined(CX_ARCH_PACK_AMPERE)
    if (!tp_sh_st) {
      const char* env_par = std::getenv("VX_MOE_SHARED_PAR");
      if (!env_par || !*env_par || std::atoi(env_par) != 0) {
        VX_CK(cudaStreamCreateWithFlags(&tp_sh_st, cudaStreamNonBlocking));
        VX_CK(cudaEventCreateWithFlags(&tp_ev0, cudaEventDisableTiming));
        VX_CK(cudaEventCreateWithFlags(&tp_ev1, cudaEventDisableTiming));
        VX_CK(cudaEventCreateWithFlags(&tp_ev_ab, cudaEventDisableTiming));
        (void)dense::tc2_slot(tp_sh_st);
      }
    }
    (void)dense::p15::hc_q8s_ffn_ss4_ptr(dense::tc2_slot(st));
#endif
    L.resize(static_cast<size_t>(le - lb));
    tp_sh_sharded.assign(L.size(), 0);
    int sh_sharded_cnt = 0;
    int exp_tp_cnt = 0;
    const bool tp_exp_env = [&] {
      const char* e = std::getenv("VX_TP_EXPERT_TP");
      if (e && *e) return std::atoi(e) != 0;
      return cfg.sel.mode == Mode::Exact;
    }();
    const int kv_h0 = tp_dense_active ? (tp_rank * D_full.kv_heads) / tp_world : 0;
    for (int j = 0; j < le - lb; ++j) {
      const int l = lb + j;  // model layer; L, the pools and the tracks use the local index j
      LayerW& w = L[static_cast<size_t>(j)];
      w.kind = mb.kinds[l];
      hc(blk(l, "hc_attn"), true, w.hc_attn);
      hc(blk(l, "hc_ffn"), true, w.hc_ffn);
      want(blk(l, "ffn_gate_inp"), w.router);
      want(blk(l, "ffn_gate_inp_shexp"), w.shg);
      bool sh_ok = false;
      int fs_local = 0;
      if (tp_dense_active) {
        const auto* td_sh = tensor(blk(l, "ffn_down_shexp"));
        const int fs_full = static_cast<int>(td_sh->shape.at(0));
        if (fs_full % tp_world == 0) {
          fs_local = fs_full / tp_world;
          if (fs_local % 32 == 0 && ggml_tensor_bytes(td_sh->type, static_cast<uint64_t>(fs_local)).has_value() &&
              (tp_rank == 0 || ggml_tensor_bytes(td_sh->type, static_cast<uint64_t>(tp_rank * fs_local)).has_value())) {
            sh_ok = true;
          }
        }
      }
      if (sh_ok) {
        tp_sh_sharded[static_cast<size_t>(j)] = 1;
        ++sh_sharded_cnt;
        want(blk(l, "ffn_gate_shexp"), w.gate_sh, {ShardKind::RowSlice, tp_rank * fs_local, fs_local});
        want(blk(l, "ffn_up_shexp"), w.up_sh, {ShardKind::RowSlice, tp_rank * fs_local, fs_local});
        want(blk(l, "ffn_down_shexp"), w.down_sh, {ShardKind::ColSlice, tp_rank * fs_local, fs_local});
      } else {
        want(blk(l, "ffn_gate_shexp"), w.gate_sh);
        want(blk(l, "ffn_up_shexp"), w.up_sh);
        want(blk(l, "ffn_down_shexp"), w.down_sh);
      }
      if (w.kind == model::LayerKind::GDN) {
        w.gl = n_gdn++;
        const auto* qkv_gate = tensor_opt(blk(l, "attn_qkv_gate"));
        const auto* beta_alpha = tensor_opt(blk(l, "ssm_beta_alpha"));
        if (qkv_gate) {
          const uint64_t want_rows = static_cast<uint64_t>(D_full.conv_dim) + static_cast<uint64_t>(D_full.v_heads) * D.vd;
          if (qkv_gate->shape.size() != 2 || qkv_gate->shape[0] != static_cast<uint64_t>(D_full.H) ||
              qkv_gate->shape[1] != want_rows)
            fail("gpu: {} expected 2D shape [{}, {}], got rank {}", qkv_gate->name, D_full.H, want_rows, qkv_gate->shape.size());
        }
        if (beta_alpha) {
          const uint64_t want_rows = static_cast<uint64_t>(2) * D_full.v_heads;
          if (beta_alpha->shape.size() != 2 || beta_alpha->shape[0] != static_cast<uint64_t>(D_full.H) ||
              beta_alpha->shape[1] != want_rows)
            fail("gpu: {} expected 2D shape [{}, {}], got rank {}", beta_alpha->name, D_full.H, want_rows, beta_alpha->shape.size());
        }
        if (tp_dense_active) {
          if (qkv_gate) {
            want_t(qkv_gate, w.qkv, {ShardKind::GdnQkvRows, 0, 0, 0});
            want_t(qkv_gate, w.z, {ShardKind::GdnTiledVRows, D.vd, 0, D_full.conv_dim});
          } else {
            want(blk(l, "attn_qkv"), w.qkv, {ShardKind::GdnQkvRows, 0, 0});
            want(blk(l, "attn_gate"), w.z, {ShardKind::GdnTiledVRows, D.vd, 0});
          }
          if (beta_alpha) {
            want_t(beta_alpha, w.beta, {ShardKind::GdnTiledVRows, 1, 0, 0});
            want_t(beta_alpha, w.alpha, {ShardKind::GdnTiledVRows, 1, 0, D_full.v_heads});
          } else {
            want(blk(l, "ssm_alpha"), w.alpha, {ShardKind::GdnTiledVRows, 1, 0});
            want(blk(l, "ssm_beta"), w.beta, {ShardKind::GdnTiledVRows, 1, 0});
          }
          want(blk(l, "ssm_out"), w.out, {ShardKind::GdnTiledVCols, 0, 0});
          want_vec(blk(l, "ssm_a"), w.A, {ShardKind::GdnTiledVRows, 1, 0});
          want_vec(blk(l, "ssm_dt.bias"), w.dt, {ShardKind::GdnTiledVRows, 1, 0});
          want_vec(blk(l, "ssm_conv1d"), w.conv_w, {ShardKind::GdnQkvRows, 0, 0});
          want_vec(blk(l, "ssm_norm"), w.ssm_norm);
        } else {
          if (qkv_gate) {
            want_t(qkv_gate, w.qkv, {ShardKind::RowSlice, 0, D_full.conv_dim});
            want_t(qkv_gate, w.z, {ShardKind::RowSlice, D_full.conv_dim, D_full.v_heads * D.vd});
          } else {
            want(blk(l, "attn_qkv"), w.qkv);
            want(blk(l, "attn_gate"), w.z);
          }
          if (beta_alpha) {
            want_t(beta_alpha, w.beta, {ShardKind::RowSlice, 0, D_full.v_heads});
            want_t(beta_alpha, w.alpha, {ShardKind::RowSlice, D_full.v_heads, D_full.v_heads});
          } else {
            want(blk(l, "ssm_alpha"), w.alpha);
            want(blk(l, "ssm_beta"), w.beta);
          }
          want(blk(l, "ssm_out"), w.out);
          want_vec(blk(l, "ssm_a"), w.A);
          want_vec(blk(l, "ssm_dt.bias"), w.dt);
          want_vec(blk(l, "ssm_conv1d"), w.conv_w);
          want_vec(blk(l, "ssm_norm"), w.ssm_norm);
        }
      } else {
        w.ql = n_qsa++;
        if (tp_dense_active) {
          want(blk(l, "attn_q"), w.q, {ShardKind::RowSlice, tp_rank * D.q_heads * 2 * D.hd, D.q_heads * 2 * D.hd});
          want(blk(l, "attn_k"), w.k, {ShardKind::RowSlice, kv_h0 * D.hd, D.kv_heads * D.hd});
          want(blk(l, "attn_v"), w.v, {ShardKind::RowSlice, kv_h0 * D.hd, D.kv_heads * D.hd});
          want(blk(l, "attn_output"), w.o, {ShardKind::ColSlice, tp_rank * D.q_heads * D.hd, D.q_heads * D.hd});
        } else {
          want(blk(l, "attn_q"), w.q);
          want(blk(l, "attn_k"), w.k);
          want(blk(l, "attn_v"), w.v);
          want(blk(l, "attn_output"), w.o);
        }
        want(blk(l, "indexer.q_proj"), w.iq);
        want(blk(l, "indexer.k_proj"), w.ik);
        want_vec(blk(l, "attn_q_norm"), w.q_norm);
        want_vec(blk(l, "attn_k_norm"), w.k_norm);
        want_vec(blk(l, "indexer.q_norm"), w.iq_norm);
        want_vec(blk(l, "indexer.k_norm"), w.ik_norm);
      }
      const auto* tg = tensor(blk(l, "ffn_gate_exps"));
      const auto* tu = tensor(blk(l, "ffn_up_exps"));
      const auto* td = tensor(blk(l, "ffn_down_exps"));
      if (tg->type != tu->type || tg->nbytes != tu->nbytes) fail("gpu: layer {} gate and up experts differ in format", l);
      const bool do_lane_conv =
          kern::lane::convert_at_load(allow_lane_stage) && D.ff == 640 && D.H == 2560 && kern::lane::served(static_cast<int>(tg->type));
      w.lane_from_canon = do_lane_conv;
      w.t_gu = do_lane_conv ? static_cast<uint32_t>(kern::lane::lane_type(static_cast<int>(tg->type))) : tg->type;
      w.t_down = td->type;
      w.slab_gu_full = static_cast<int64_t>(tg->nbytes / D.n_expert);
      w.slab_down_full = static_cast<int64_t>(td->nbytes / D.n_expert);
      w.down_row_full = w.slab_down_full / D.H;
      bool exp_tp_ok = false;
      if (tp_dense_active && tp_exp_env && (D.ff % tp_world) == 0) {
        const int ff_loc = D.ff / tp_world;
        const auto dn_loc = ggml_tensor_bytes(td->type, static_cast<uint64_t>(ff_loc));
        if (ff_loc > 0 && (ff_loc % 32) == 0 && (w.slab_gu_full % tp_world) == 0 &&
            dn_loc.has_value() && static_cast<int64_t>(*dn_loc) * tp_world == w.down_row_full) {
          exp_tp_ok = true;
        }
      }
      w.exp_tp = exp_tp_ok;
      w.exp_ff = exp_tp_ok ? (D.ff / tp_world) : D.ff;
      if (exp_tp_ok) {
        ++exp_tp_cnt;
        w.slab_gu = w.slab_gu_full / tp_world;
        w.down_row = w.down_row_full / tp_world;
        w.slab_down = w.down_row * D.H;
      } else {
        w.slab_gu = w.slab_gu_full;
        w.slab_down = w.slab_down_full;
        w.down_row = w.down_row_full;
      }
      w.blob = 2 * w.slab_gu + w.slab_down;
      w.gate_host = mf.tensor_data(*tg);
      w.up_host = mf.tensor_data(*tu);
      w.down_host = mf.tensor_data(*td);
    }
    if (last_stage || (tp_dense_active && le == hp.n_layer)) {
      hc("output_hc", false, hc_out);
      if (tp_dense_active) want("output", head, {ShardKind::RowSlice, tp_head_off, tp_head_nrows});
      else want("output", head);
    }
    if (tp_dense_active) {
      place_note += std::format("TP-dense rank {}/{}: gdn(k={},v={}) qsa(q={},kv={}) hc({}/{}) head({}) sh({}/{}) exp_tp({}/{}); ",
                                tp_rank, tp_world, D.k_heads, D.v_heads, D.q_heads, D.kv_heads,
                                tp_hc_local, D_full.HC, tp_head_nrows, sh_sharded_cnt, L.size(), exp_tp_cnt, L.size());
    }
    const auto* te = tensor("token_embd");
    embd_host = mf.tensor_data(*te);
    embd_type = te->type;
    const auto eb = ggml_tensor_bytes(te->type, te->shape.at(0));
    if (!eb || (te->shape.at(0) % 32) != 0 || !kern::deq32_rt_supported(static_cast<int>(te->type)))
      fail("gpu: unsupported token_embd format {} (width {})", ggml_type_name(te->type), te->shape.at(0));
    embd_row_bytes = static_cast<int64_t>(*eb);
    // the EOS id: every stage tracks a request's last EOS the same way (S7), whether or not it holds the PLE layer
    if (const auto* v = mf.kv(hp.arch + ".ple.eos_token_id")) eos = v->as_int();
    if (!hp.ple_layers.empty() && hp.ple_layers[0] >= lb && hp.ple_layers[0] < le) {
      const int gp = hp.ple_layers[0];  // model layer of the PLE step; ple_layer is local
      ple_layer = gp - lb;
      want(blk(gp, "ple_key"), ple_key);
      want(blk(gp, "ple_value"), ple_value);
      want_vec(blk(gp, "ple_norm_key"), ple_norm_key);
      want_vec(blk(gp, "ple_norm_query"), ple_norm_query);
      want_vec(blk(gp, "ple_norm_conv"), ple_norm_conv);
      want_vec(blk(gp, "ple_conv1d"), ple_conv_w);
      const auto* tp = tensor("per_layer_token_embd");
      if (tp->shape.size() < 2 || tp->shape.at(0) == 0 || tp->shape.at(1) == 0)
        fail("gpu: per_layer_token_embd must be a non-empty 2D tensor");
      ple_tab = mf.tensor_data(*tp);
      ple_tensor = tp;
      ple_type = tp->type;
      ple_dim = static_cast<int>(tp->shape.at(0));
      ple_table_rows = static_cast<int64_t>(tp->shape.at(1));
      const auto pb = ggml_tensor_bytes(tp->type, tp->shape.at(0));
      if (!pb || (tp->shape.at(0) % 32) != 0 || !kern::deq32_rt_supported(static_cast<int>(tp->type)))
        fail("gpu: unsupported per_layer_token_embd format {} (width {})", ggml_type_name(tp->type), tp->shape.at(0));
      ple_row_bytes = static_cast<int64_t>(*pb);
      if (ple_table_rows <= 0 || static_cast<uint64_t>(ple_table_rows) > tp->nbytes / static_cast<uint64_t>(ple_row_bytes))
        fail("gpu: per_layer_token_embd byte size {} too small for {} rows x {} B", tp->nbytes, ple_table_rows, ple_row_bytes);
      const std::string a = hp.arch + ".ple.";
      auto ints = [&](const std::string& k) {
        const auto* v = mf.kv(a + k);
        if (!v) fail("gpu: missing metadata {}{}", a, k);
        return v->ints;
      };
      ple_mult = ints("layer_multipliers");
      ple_off = ints("head_offsets");
      ple_sizes = ints("head_vocab_sizes");
      ple_ngram = hp.ple_ngram;
      ple_heads_per = hp.ple_heads_per_ngram;
      if (const auto* v = mf.kv(a + "conv_kernel")) ple_kernel = static_cast<int>(v->as_int());
      if (const auto* v = mf.kv(a + "eos_token_id")) eos = v->as_int();
      if (ple_ngram < 2 || ple_heads_per < 1)
        fail("gpu: invalid PLE ngram={} heads_per={}", ple_ngram, ple_heads_per);
      ple_rows = (ple_ngram - 1) * ple_heads_per;
      if (static_cast<int>(ple_mult.size()) < ple_ngram || static_cast<int>(ple_off.size()) < ple_rows ||
          static_cast<int>(ple_sizes.size()) < ple_rows)
        fail("gpu: PLE metadata arrays too small (mult={}, off={}, sizes={}, need ngram={} rows={})",
             ple_mult.size(), ple_off.size(), ple_sizes.size(), ple_ngram, ple_rows);
      for (int i = 0; i < ple_rows; ++i) {
        const int64_t off = ple_off[static_cast<size_t>(i)];
        const int64_t sz = ple_sizes[static_cast<size_t>(i)];
        if (sz <= 0 || off < 0 || sz > ple_table_rows || off > ple_table_rows - sz)
          fail("gpu: PLE head {} range [{}, +{}) exceeds per_layer_token_embd rows {}", i, off, sz, ple_table_rows);
      }
      if (ple_rows * ple_dim != D.H) fail("gpu: PLE {} rows x {} != n_embd", ple_rows, ple_dim);
      if ((ple_kernel - 1) * ple_ngram != 9) fail("gpu: the PLE ring assumes 9 history slots");
    }
    upload_dense(!defer_load);  // prepare reserves/binds the exact arena without reading dense payload pages
    D.vocab = tp_dense_active ? full_vocab : (last_stage ? head.nrows : static_cast<int>(te->shape.at(1)));
    D_full.vocab = D.vocab;
    if (ple_layer >= 0 && (ple_ngram - 1) * ple_heads_per != ple_rows)
      fail("gpu: PLE {} n-gram orders x {} heads != {} rows per token", ple_ngram - 1, ple_heads_per, ple_rows);
    alloc_state();
    alloc_buffers();
    {  // state/buffer ledger for this configuration next to what was allocated
      plan::StateConfig sc;
      sc.ctx = D.max_pages * D.page;
      sc.requests = cfg.max_requests;
      sc.kv_page = D.page;
      sc.indexer = plan::IndexerStore::PooledF32;
      sc.set_kv(P.kv_mode);
      sc.max_rows = rows_cap;
      sc.n_used = D.n_used;
      sc.n_expert = D.n_expert;
      sc.max_blob = slot_bytes;
      sc.graph_reserve = 0;
      const auto sb = plan::state_bytes(plan::state_shape(mb), sc);
      ledger_note = plan::describe(sb, sc);
      ledger_note += std::format(" | allocated: request pools {:.3f} GB + staging {:.3f} GB + buffers {:.3f} GB", pool_bytes / 1e9,
                                 staging_bytes / 1e9, buf_bytes / 1e9);
    }
    {
      const char* env_fp = std::getenv("VX_FORCE_ENGINE_PROBE");
      const bool force_probe = env_fp && env_fp[0] == '1';
      if (!force_probe && cfg.cached_h2d_gbs > 0.0 && cfg.cached_hbm_gbs > 0.0) {
        link_gbs = cfg.cached_h2d_gbs;
        link_d2h_gbs = cfg.cached_d2h_gbs > 0.0 ? cfg.cached_d2h_gbs : cfg.cached_h2d_gbs;
        if (const char* sl = std::getenv("VX_SIM_LINK_GBS");
            sl && *sl && std::strchr(sl, ',') == nullptr && std::strchr(sl, '/') == nullptr) {
          const double lgb = std::atof(sl);
          if (lgb > 0.0) {
            link_gbs = lgb;
            link_d2h_gbs = lgb;
          }
        }
        hbm_gbs = cfg.cached_hbm_gbs;
        cfg.card.hbm_gbs = hbm_gbs;
        VX_CK(cudaDriverGetVersion(&cfg.card.driver));
      } else {
        if (!force_probe && cfg.cached_h2d_gbs > 0.0) {
          link_gbs = cfg.cached_h2d_gbs;
          link_d2h_gbs = cfg.cached_d2h_gbs > 0.0 ? cfg.cached_d2h_gbs : cfg.cached_h2d_gbs;
          if (const char* sl = std::getenv("VX_SIM_LINK_GBS");
              sl && *sl && std::strchr(sl, ',') == nullptr && std::strchr(sl, '/') == nullptr) {
            const double lgb = std::atof(sl);
            if (lgb > 0.0) {
              link_gbs = lgb;
              link_d2h_gbs = lgb;
            }
          }
        } else {
          measure_link();
        }
        if (!force_probe && cfg.cached_hbm_gbs > 0.0) {
          hbm_gbs = cfg.cached_hbm_gbs;
          cfg.card.hbm_gbs = hbm_gbs;
          VX_CK(cudaDriverGetVersion(&cfg.card.driver));
        } else {
          measure_hbm();
        }
      }
    }
    plan_prefill_workspace();
    for (const Track* t : active)
      if (t->prepare) t->prepare(*this);
    if (defer_load) prepare_placement();
    else finish_load();
    t_load = now_s() - t0;
    construction.engine = nullptr;
  }

  void prepare_placement() {
    if (pool_bytes < kv_bytes || dev_bytes < dense_bytes || dev_bytes - dense_bytes < kv_bytes)
      fail("gpu: invalid actual prepared allocation ledger");
    prepared_stage.device = cfg.device;
    prepared_stage.layer_begin = lb;
    prepared_stage.layer_end = le;
    prepared_stage.dense_bytes = dense_bytes;
    prepared_stage.state_bytes = pool_bytes - kv_bytes;
    prepared_stage.kv_bytes = kv_bytes;
    prepared_stage.mtp_bytes = cfg.loss_mtp_bytes;
    prepared_stage.workspace_bytes = dev_bytes - dense_bytes - kv_bytes;
    auto add_workspace = [&](uint64_t bytes) {
      if (bytes > std::numeric_limits<uint64_t>::max() - prepared_stage.workspace_bytes)
        fail("gpu: prepared workspace tally overflow");
      prepared_stage.workspace_bytes += bytes;
    };
    add_workspace(cfg.loss_workspace_bytes);  // external S2 non-MTP allocations, not already in dev_bytes
    add_workspace(prefill_reserve_bytes);
    prepared_stage.prefill_reserve_bytes = prefill_reserve_bytes;
    for (const Track* t : active)
      if (!placement_track && t->plan_placement && t->plan_placement(*this, prepared_stage)) {
        if (!t->place || !t->seal_placement) fail("gpu: track {} has an incomplete prepared-load interface", t->name);
        placement_track = t;
      }
    placement_planned = true;
  }

  void resolve_ple_residency() {
    if (!cfg.drop_file_cache && first_stage) {
      const auto* te_t = tensor("token_embd");
      mf.shards().at(static_cast<size_t>(te_t->shard)).map.advise_willneed(te_t->abs_offset, te_t->nbytes);
    }
    if (ple_layer < 0 || !ple_tensor) return;
    if (const char* env_ple = std::getenv("VX_PLE_DIRECT"); env_ple && *env_ple) {
      if (env_ple[0] == '0') {
        cfg.ple_direct = false;
        cfg.ple_direct_mode = 0;
      } else if (env_ple[0] == '1') {
        cfg.ple_direct = true;
        cfg.ple_direct_mode = 1;
      }
    }
    const platform::RamProbe rp = platform::ram_probe();
    const double avail_gb = static_cast<double>(rp.avail) / 1e9;
    const double margin_gb = platform::ram_margin_gb(avail_gb);
    const uint64_t margin_b = static_cast<uint64_t>(margin_gb * 1e9);
    if (cfg.drop_file_cache || cfg.ple_direct_mode == 1) {
      cfg.ple_direct = true;
    } else if (!cfg.ple_direct || cfg.ple_direct_mode == 0) {
      cfg.ple_direct = false;
    } else if (!s3_tier_ssd && !s3_ram_capped && rp.avail >= margin_b + ple_tensor->nbytes) {
      cfg.ple_direct = false;
    }
    if (cfg.ple_direct) {
      if (!cfg.ple_cache_explicit && !s3_tier_ssd && !s3_ram_capped && avail_gb > margin_gb + 2.0)
        cfg.ple_cache_gb = std::clamp((avail_gb - margin_gb) * 0.5, cfg.ple_cache_gb, 16.0);
      open_ple_reader();
      return;
    }
    // Lossless VRAM residency for PLE table on high-VRAM GPUs (e.g., 80GB A100/H100):
    // Runs strictly AFTER expert placement so it never steals VRAM from experts or KV cache.
    // Controlled by VX_PLE_VRAM (-1/unset = auto if free VRAM >= ple_bytes + prefill_reserve + 8 GiB, 0 = off, 1 = force).
    {
      const char* env_pv = std::getenv("VX_PLE_VRAM");
      const int pv_mode = (env_pv && *env_pv) ? std::atoi(env_pv) : -1;
      const bool want_vram = (pv_mode > 0) || (pv_mode < 0 && !s3_tier_ssd && !s3_ram_capped && n_ram == 0);
      if (want_vram && ple_tab && ple_tensor->nbytes > 0) {
        size_t free_b = 0, tot_b = 0;
        const size_t need_margin = static_cast<size_t>(prefill_reserve_bytes) + (pv_mode > 0 ? (2ULL << 30) : (8ULL << 30));
        if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess &&
            free_b >= static_cast<size_t>(ple_tensor->nbytes) + need_margin) {
          uint8_t* dp = nullptr;
          if (cudaMalloc(&dp, static_cast<size_t>(ple_tensor->nbytes)) == cudaSuccess && dp != nullptr) {
            const cudaError_t ce = cudaMemcpy(dp, ple_tab, static_cast<size_t>(ple_tensor->nbytes), cudaMemcpyHostToDevice);
            if (ce == cudaSuccess) {
              d_ple_tab = dp;
              ple_vram_bytes = static_cast<size_t>(ple_tensor->nbytes);
              dev_allocs.push_back(dp);
              dev_bytes += ple_vram_bytes;
              ple_note = std::format("PLE rows in VRAM (lossless HBM-resident: {:.2f} GB, free {:.1f} GB left)",
                                     ple_tensor->nbytes / 1e9, (free_b - ple_vram_bytes) / 1e9);
              return;
            }
            (void)cudaGetLastError();
            (void)cudaFree(dp);
          } else {
            (void)cudaGetLastError();
          }
        }
      }
    }
    const auto& sh = mf.shards().at(static_cast<size_t>(ple_tensor->shard));
    sh.map.advise_willneed(ple_tensor->abs_offset, ple_tensor->nbytes);
    static std::atomic<const uint8_t*> s_warm_ple_tab{nullptr};
    if (s_warm_ple_tab.exchange(ple_tab, std::memory_order_acq_rel) != ple_tab) {
      const uint64_t nbytes = ple_tensor->nbytes;
      const int nth = std::max(1, std::min(cfg.load_threads, 16));
      std::vector<std::thread> ths;
      ths.reserve(static_cast<size_t>(nth));
      std::atomic<uint64_t> sink{0};
      for (int t = 0; t < nth; ++t) {
        ths.emplace_back([&, t] {
          const uint64_t b = (nbytes * static_cast<uint64_t>(t)) / static_cast<uint64_t>(nth);
          const uint64_t e = (nbytes * static_cast<uint64_t>(t + 1)) / static_cast<uint64_t>(nth);
          uint64_t acc = 0;
          for (uint64_t off = b; off < e; off += 65536) acc += ple_tab[off];
          sink.fetch_add(acc, std::memory_order_relaxed);
        });
      }
      for (auto& th : ths) th.join();
    }
    ple_note = std::format("PLE rows from the mapped file (auto RAM-resident: {:.2f} GB table in page cache, {:.1f} GB available RAM)",
                           ple_tensor->nbytes / 1e9, avail_gb);
  }

  // Only called after the stage's common plan is sealed (or on the complete legacy constructor path).
  void finish_load() {
    VX_CK(cudaSetDevice(cfg.device));
    kern::set_fast_fp32_math_device(fast_fp32_math_flag() != 0);
    upload_dense();
    if (P.kv_mode == KvMode::F16) record_lossy("kv_fp16");
    else if (P.kv_mode == KvMode::K32V16) record_lossy("kv_k32");
    else if (P.kv_mode == KvMode::Int8) record_lossy("kv_int8");
    else if (P.kv_mode == KvMode::Q4) record_lossy("kv_q4");
    else if (P.kv_mode == KvMode::K16V8) record_lossy("kv_k16v8");
    else if (P.kv_mode == KvMode::K8V4) record_lossy("kv_k8v4");
    if (cfg.sel.mode != Mode::Exact && hc_q8_active) record_lossy("hc-q8");
    if (cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance && has_fitq_dense &&
        kern::fitq_k::dense_dp4a_enabled())
      record_lossy("fitq-dense-dp4a");
    prepare_tc2_dispatch();  // before tracks may capture graphs on this engine
    bool placed = false;
    if (placement_track) placed = placement_track->place(*this);
    else
      for (const Track* t : active)
        if (!placed && t->place) placed = t->place(*this);
    if (placement_track && !placed) fail("gpu: prepared placement owner did not load its sealed plan");
    if (!placed) place_experts();
    resolve_ple_residency();
    for (const Track* t : active)
      if (t->on_load) t->on_load(*this);
    // What load read through the file mappings (dense upload, pool fill) is not kept resident by this process;
    // with Config::drop_file_cache the file's page cache is dropped too (whole RAM cap, run alone).
    // Shards holding ranges advised WILLNEED (such as auto RAM-resident PLE) keep those ranges mapped.
    for (const auto& sh : mf.shards()) sh.map.drop_cache(cfg.drop_file_cache);
    capture_graphs();
    if (cfg.sel.mode != Mode::Exact && hc3_active) {
      const Entry* hc3e = reg.find("hc3_expert", kAnyFormat, 1, cfg.card, cfg.sel);
      if (hc3e && hc3e->grade(1) == Precision::Lossy) record_lossy("hc3-int8");
    }
    if (cfg.spec_stage && s7_opt_env()) after_capture();
    else if (!cfg.spec_stage && !cfg.loss_workspace_bytes && !cfg.loss_mtp_bytes) after_capture();
    load_ready = true;
  }

  void finalize_load(const offload::loss::ProtectedMask* parent) {
    if (!placement_planned || load_ready || finalize_started || !close_ctl.accepts_work())
      fail("gpu: finalize_load requires one live prepared engine");
    finalize_started = true;
    const double t0 = now_s();
    try {
      // Preparing another stage leaves that other CUDA device current.
      VX_CK(cudaSetDevice(cfg.device));
      if (parent) {
        plan::require_stage_plan(parent->identity(), prepared_stage);
        const auto& id = parent->identity();
        if ((!loss_identity_seed.model_shard_sha256.empty() || !loss_identity_seed.format_table_sha256.empty()) &&
            (id.model_shard_sha256 != loss_identity_seed.model_shard_sha256 ||
             id.format_table_sha256 != loss_identity_seed.format_table_sha256 ||
             id.model_layers != loss_identity_seed.model_layers || id.experts != loss_identity_seed.experts))
          fail("gpu: common parent differs from the verified prepared model");
        if (placement_track) placement_track->seal_placement(*this, *parent);
      } else if (loss_parent_required) fail("gpu: prepared fixed policy requires the common parent before load");
      finish_load();
      t_load += now_s() - t0;  // actual work of this stage; excludes waiting for other stages / load gaps
    } catch (...) {
      close_runtime();  // existing owner drain/release; this failed engine can never accept submissions or replay load
      throw;
    }
  }

  void require_ready() const {
    if (!load_ready) fail("gpu: engine {} is prepared but load has not completed", engine_id);
  }

  void alloc_state() {
    const int R = cfg.max_requests;
    P.n_gdn = n_gdn;
    P.n_qsa = n_qsa;
    const char* env_pkv = std::getenv("VX_PAGED_KV");
    const bool paged_on = (!env_pkv || !*env_pkv || std::atoi(env_pkv) != 0) && n_qsa > 0;
    const bool qjl_on = kv_qjl_env_enabled();
    const size_t kv_elems_per_page = static_cast<size_t>(n_qsa) * D.page * D.kv_heads * D.hd;
    const size_t kv_only_page_bytes = static_cast<size_t>(kv_k_span_bytes(P.kv_mode, kv_elems_per_page) +
                                                          kv_v_span_bytes(P.kv_mode, kv_elems_per_page) +
                                                          kv_k_scale_span_bytes(P.kv_mode, kv_elems_per_page) +
                                                          kv_v_scale_span_bytes(P.kv_mode, kv_elems_per_page) +
                                                          (qjl_on ? kv_qjl_span_bytes(P.kv_mode, kv_elems_per_page) : 0ULL));
    const size_t pooled_page_bytes = static_cast<size_t>(n_qsa) * (D.page / D.ix_ratio) * D.ix_dim * sizeof(float);
    const size_t page_bytes = kv_only_page_bytes + pooled_page_bytes;

    const int64_t full_static = static_cast<int64_t>(R) * D.max_pages;
    int64_t usable_pages = full_static;
    int64_t total_pages = full_static;
    int64_t ram_pages = 0;
    bool upfront_single = false;
    static const bool kv_ram_env_on = [] {
      const char* e = std::getenv("VX_KV_RAM");
      return !e || !*e || std::atoi(e) != 0;
    }();
    int64_t env_ram_pages = 0;
    if (const char* erp = std::getenv("VX_KV_RAM_PAGES"); erp && *erp) env_ram_pages = std::max<int64_t>(0, std::atoll(erp));
    bool auto_capped_single_vram = false;
    if (paged_on) {
      int env_pool_pages = cfg.kv_pool_pages;
      if (env_pool_pages <= 0) {
        if (const char* ep = std::getenv("VX_KV_POOL_PAGES"); ep && *ep) env_pool_pages = std::atoi(ep);
      }
      uint64_t env_budget_b = cfg.kv_budget_bytes;
      if (env_budget_b == 0) {
        if (const char* eb = std::getenv("VX_KV_BUDGET_MB"); eb && *eb && std::atof(eb) > 0.0)
          env_budget_b = static_cast<uint64_t>(std::atof(eb) * 1048576.0);
      }
      if (env_pool_pages > 0) {
        usable_pages = std::max<int64_t>(R, env_pool_pages);
        total_pages = usable_pages + 1;
      } else if (env_budget_b > 0 && page_bytes > 0) {
        usable_pages = std::max<int64_t>(std::max(R * 2, 8), static_cast<int64_t>(env_budget_b / page_bytes));
        total_pages = usable_pages + 1;
      } else if (R == 1) {
        usable_pages = D.max_pages;
        total_pages = D.max_pages;
        upfront_single = true;
        // Auto-cap VRAM KV on offload cards (model > 85% of VRAM) when long context KV would steal > 6% of VRAM
        // from expert residency (e.g., --ctx 32K..128K on 8-12GB GPUs), keeping >= 64 hot/sink pages (~4% VRAM)
        // in VRAM and spilling overflow pages losslessly to pinned mapped KvTier::Ram. Never touches full-VRAM cards!
        if (kv_ram_env_on && env_ram_pages == 0 && cfg.card.vram > 0 && kv_only_page_bytes > 0 && D.max_pages > 64) {
          const uint64_t model_tot_b = mb.bytes.dense + mb.bytes.routed_expert;
          const uint64_t full_kv_b = static_cast<uint64_t>(D.max_pages) * kv_only_page_bytes;
          if (model_tot_b > static_cast<uint64_t>(0.85 * static_cast<double>(cfg.card.vram)) &&
              full_kv_b > static_cast<uint64_t>(0.06 * static_cast<double>(cfg.card.vram))) {
            const int64_t vram_cap_p =
                static_cast<int64_t>((0.04 * static_cast<double>(cfg.card.vram)) / static_cast<double>(kv_only_page_bytes));
            usable_pages = std::clamp<int64_t>(vram_cap_p, 64, D.max_pages - 1);
            total_pages = usable_pages + 1;
            upfront_single = false;
            auto_capped_single_vram = true;
          }
        }
      } else {
        int64_t target = full_static;
        if (D.max_pages > 256) {
          target = std::min<int64_t>(
              full_static,
              std::max<int64_t>(D.max_pages + static_cast<int64_t>(R - 1) * 128, static_cast<int64_t>(R) * 256));
        }
        if (cfg.card.vram > 0 && cfg.card.vram <= (18ULL << 30) && R >= 4 && page_bytes > 0 &&
            static_cast<double>(target) * static_cast<double>(page_bytes) > 2.0e9) {
          const int64_t cap_p = static_cast<int64_t>((0.22 * static_cast<double>(cfg.card.vram)) / static_cast<double>(page_bytes));
          target = std::clamp<int64_t>(cap_p, std::max<int64_t>(R * 16, 256), target);
        }
        usable_pages = std::max<int64_t>(R, target);
        total_pages = usable_pages + 1;
      }

      // Compute active KvTier::Ram overflow pages when requested explicitly (VX_KV_RAM_PAGES),
      // when serve/backend pinned long-ctx overflow (cfg.kv_ram_overflow), or when auto-sizing capped VRAM < D.max_pages.
      // Never override an explicit caller cap (cfg.kv_pool_pages / VX_KV_POOL_PAGES / VX_KV_BUDGET_MB) unless opted in.
      const bool auto_ram_allowed = (env_pool_pages <= 0 && env_budget_b == 0) || cfg.kv_ram_overflow;
      if (kv_ram_env_on && kv_only_page_bytes > 0) {
        int64_t want_ram = 0;
        if (env_ram_pages > 0) {
          want_ram = env_ram_pages;
          if (upfront_single) {
            total_pages = usable_pages + 1;
            upfront_single = false;
          }
        } else if (auto_ram_allowed && usable_pages < D.max_pages) {
          const int64_t target_tot =
              (R == 1) ? D.max_pages
                       : std::min<int64_t>(full_static, D.max_pages + static_cast<int64_t>(R - 1) * 64);
          want_ram = std::max<int64_t>(0, target_tot - usable_pages);
        }
        if (want_ram > 0) {
          int can_map = 0;
          if (cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, cfg.device) != cudaSuccess) {
            (void)cudaGetLastError();
            can_map = 0;
          }
          if (can_map) {
            const uint64_t host_avail = platform::ram_probe().avail;
            const uint64_t reserve = std::max<uint64_t>(3ULL << 30, host_avail / 4ULL);
            const uint64_t kv_host_budget =
                (host_avail > reserve) ? static_cast<uint64_t>(0.35 * static_cast<double>(host_avail - reserve)) : 0ULL;
            int64_t max_by_ram = (kv_host_budget > 0) ? static_cast<int64_t>(kv_host_budget / kv_only_page_bytes) : 0;
            if (env_ram_pages > 0 && max_by_ram == 0 && host_avail > static_cast<uint64_t>(want_ram) * kv_only_page_bytes) {
              max_by_ram = want_ram;
            }
            int64_t max_by_pooled = want_ram;
            if (cfg.card.vram > 0 && pooled_page_bytes > 0 && env_ram_pages == 0) {
              max_by_pooled = std::max<int64_t>(
                  0, static_cast<int64_t>((0.12 * static_cast<double>(cfg.card.vram)) / static_cast<double>(pooled_page_bytes)));
            }
            ram_pages = std::min<int64_t>({want_ram, max_by_ram, max_by_pooled});
            if (ram_pages > 0 && total_pages <= usable_pages) total_pages = usable_pages + 1;
          }
        }
      }
    }
    if (P.kv_mode == KvMode::Int8 || P.kv_mode == KvMode::K16V8 || P.kv_mode == KvMode::K8V4) {
      if (D.hd % kKvQ8Group) fail("gpu: quantized KV store needs a head dim multiple of {} (model: {})", kKvQ8Group, D.hd);
    }
    if (P.kv_mode == KvMode::Q4 || P.kv_mode == KvMode::K8V4) {
      if (D.hd != 256) fail("gpu: q4/k8v4 KV store requires head dim 256 (model: {})", D.hd);
    }
    P.n_ram_pages = 0;
    size_t ram_alloc_bytes = 0;
    if (ram_pages > 0 && n_qsa > 0) {
      const size_t n_ram_elems = static_cast<size_t>(n_qsa) * static_cast<size_t>(ram_pages) * D.page * D.kv_heads * D.hd;
      auto free_ram_partial = [&]() {
        if (h_kv_k_ram) { (void)cudaFreeHost(h_kv_k_ram); h_kv_k_ram = nullptr; }
        if (h_kv_v_ram) { (void)cudaFreeHost(h_kv_v_ram); h_kv_v_ram = nullptr; }
        if (h_kv_ks_ram) { (void)cudaFreeHost(h_kv_ks_ram); h_kv_ks_ram = nullptr; }
        if (h_kv_vs_ram) { (void)cudaFreeHost(h_kv_vs_ram); h_kv_vs_ram = nullptr; }
        if (h_kv_qjl_ram) { (void)cudaFreeHost(h_kv_qjl_ram); h_kv_qjl_ram = nullptr; }
        P.k_ram = P.v_ram = nullptr;
        P.k_scale_ram = P.v_scale_ram = nullptr;
        P.k_qjl_ram = nullptr;
        P.n_ram_pages = 0;
      };
      auto alloc_mapped = [&](void*& h_ptr, void*& d_ptr, size_t bytes) -> bool {
        if (bytes == 0) return true;
        if (cudaHostAlloc(&h_ptr, bytes, cudaHostAllocMapped) != cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
        if (cudaHostGetDevicePointer(&d_ptr, h_ptr, 0) != cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
        return true;
      };
      const size_t rkb = static_cast<size_t>(kv_k_span_bytes(P.kv_mode, n_ram_elems));
      const size_t rvb = static_cast<size_t>(kv_v_span_bytes(P.kv_mode, n_ram_elems));
      const size_t rksb = static_cast<size_t>(kv_k_scale_span_bytes(P.kv_mode, n_ram_elems));
      const size_t rvsb = static_cast<size_t>(kv_v_scale_span_bytes(P.kv_mode, n_ram_elems));
      const size_t rqjlb = (qjl_on && P.kv_mode == KvMode::Q4)
                               ? static_cast<size_t>(kv_qjl_span_bytes(P.kv_mode, n_ram_elems))
                               : 0ULL;
      void* d_ks_ram = nullptr;
      void* d_vs_ram = nullptr;
      void* d_qjl_ram = nullptr;
      const bool ok_ram = alloc_mapped(h_kv_k_ram, P.k_ram, rkb) &&
                          alloc_mapped(h_kv_v_ram, P.v_ram, rvb) &&
                          alloc_mapped(h_kv_ks_ram, d_ks_ram, rksb) &&
                          alloc_mapped(h_kv_vs_ram, d_vs_ram, rvsb) &&
                          alloc_mapped(h_kv_qjl_ram, d_qjl_ram, rqjlb);
      if (ok_ram) {
        P.k_scale_ram = reinterpret_cast<__half*>(d_ks_ram);
        P.v_scale_ram = reinterpret_cast<__half*>(d_vs_ram);
        P.k_qjl_ram = reinterpret_cast<uint32_t*>(d_qjl_ram);
        P.n_ram_pages = ram_pages;
        ram_alloc_bytes = rkb + rvb + rksb + rvsb + rqjlb;
      } else {
        free_ram_partial();
        std::fprintf(stderr, "gpu: [KV-RAM] pinned mapped host allocation for %lld RAM pages failed; continuing VRAM-only\n",
                     static_cast<long long>(ram_pages));
      }
    }
    if (auto_capped_single_vram) {
      const AutoRamKvRebalance reb = rebalance_auto_ram_kv(
          D.max_pages, usable_pages, total_pages, upfront_single, auto_capped_single_vram, P.n_ram_pages);
      usable_pages = reb.usable_pages;
      total_pages = reb.total_pages;
      upfront_single = reb.upfront_single;
    }
    P.n_vram_pages = std::max<int64_t>(1, total_pages);
    P.n_pages_total = P.n_vram_pages + P.n_ram_pages;
    if (P.n_ram_pages > 0) {
      std::fprintf(stderr,
                   "gpu: [KV-RAM] active sparse QSA KvTier::Ram enabled: vram_pages=%lld (%.1f MB) + ram_pages=%lld (%.1f MB pinned mapped), pooled_vram=%.1f MB -> max_active=%lld toks\n",
                   static_cast<long long>(usable_pages),
                   static_cast<double>(usable_pages) * static_cast<double>(kv_only_page_bytes) / 1048576.0,
                   static_cast<long long>(P.n_ram_pages),
                   static_cast<double>(ram_alloc_bytes) / 1048576.0,
                   static_cast<double>(P.n_pages_total) * static_cast<double>(pooled_page_bytes) / 1048576.0,
                   static_cast<long long>((usable_pages + P.n_ram_pages) * D.page));
    }
    P.gdn_state = dalloc<float>(static_cast<size_t>(R) * n_gdn * D.v_heads * D.kd * D.vd, &pool_bytes);
    {
      const bool default_non_repro = (cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance);
      const bool opt_gdn_fp16 = !cfg.sel.has_disable("gdn-fp16") && cfg.sel.has_opt_in("gdn-fp16");
      const char* env_gf16 = std::getenv("VX_GDN_STATE_FP16");
      const bool env_off = env_gf16 && *env_gf16 &&
                           (std::string_view(env_gf16) == "0" || std::string_view(env_gf16) == "off" ||
                            std::string_view(env_gf16) == "false");
      if (default_non_repro && opt_gdn_fp16 && !env_off && n_gdn > 0 && D.kd == 128 && D.vd == 128 &&
          !cfg.track_opts.count("s2")) {
        P.gdn_state_f16 = dalloc<__half>(static_cast<size_t>(R) * n_gdn * D.v_heads * D.kd * D.vd, &pool_bytes);
      }
    }
    P.gdn_conv = dalloc<float>(static_cast<size_t>(R) * n_gdn * 3 * D.conv_dim, &pool_bytes);
    P.ple_hist = dalloc<float>(static_cast<size_t>(R) * 9 * D.HCH, &pool_bytes);
    const uint64_t kv_begin = pool_bytes;
    P.raw_keys = dalloc<float>(static_cast<size_t>(R) * n_qsa * 4 * D.ix_dim, &pool_bytes);
    const size_t n_kv_elems = static_cast<size_t>(n_qsa) * P.n_vram_pages * D.page * D.kv_heads * D.hd;
    P.k = dalloc<uint8_t>(static_cast<size_t>(kv_k_span_bytes(P.kv_mode, n_kv_elems)), &pool_bytes);
    P.v = dalloc<uint8_t>(static_cast<size_t>(kv_v_span_bytes(P.kv_mode, n_kv_elems)), &pool_bytes);
    if (const size_t ksb = static_cast<size_t>(kv_k_scale_span_bytes(P.kv_mode, n_kv_elems)); ksb > 0) {
      P.k_scale = reinterpret_cast<__half*>(dalloc<uint8_t>(ksb, &pool_bytes));
    }
    if (const size_t vsb = static_cast<size_t>(kv_v_scale_span_bytes(P.kv_mode, n_kv_elems)); vsb > 0) {
      P.v_scale = reinterpret_cast<__half*>(dalloc<uint8_t>(vsb, &pool_bytes));
    }
    if (qjl_on && P.kv_mode == KvMode::Q4) {
      if (const size_t qjlb = static_cast<size_t>(kv_qjl_span_bytes(P.kv_mode, n_kv_elems)); qjlb > 0) {
        P.k_qjl = reinterpret_cast<uint32_t*>(dalloc<uint8_t>(qjlb, &pool_bytes));
      }
    }
    P.pooled = dalloc<float>(static_cast<size_t>(n_qsa) * P.n_pages_total * (D.page / D.ix_ratio) * D.ix_dim, &pool_bytes);
    // K/V, optional scales and indexer keys: count their actual padded allocations.
    // GDN/PLE history and page-table/request metadata remain workspace.
    kv_bytes = pool_bytes - kv_begin;

    const size_t bt_elems = std::max<size_t>(1, static_cast<size_t>(R) * n_qsa * D.max_pages);
    std::vector<exec::RequestSlot> slots(R);
    for (int i = 0; i < R; ++i) slots[i] = {0, i, i * n_qsa * D.max_pages, i};
    int32_t* d_bt = dalloc<int32_t>(bt_elems, &pool_bytes);
    P.block_table = d_bt;
    if (paged_on) {
      int32_t* host_bt = nullptr;
      VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&host_bt), bt_elems * sizeof(int32_t), cudaHostAllocDefault));
      kv_pool.init(R, n_qsa, D.max_pages, D.page, static_cast<int32_t>(usable_pages),
                   static_cast<int32_t>(P.n_pages_total), static_cast<int32_t>(P.n_vram_pages - 1),
                   upfront_single, host_bt,
                   static_cast<int32_t>(P.n_vram_pages), static_cast<int32_t>(P.n_ram_pages));
      const int32_t sink_ent = static_cast<int32_t>(exec::kv_entry(exec::KvTier::Vram, static_cast<uint32_t>(kv_pool.sink_page)));
      std::fill(kv_pool.h_bt, kv_pool.h_bt + bt_elems, sink_ent);
      VX_CK(cudaMemcpy(d_bt, kv_pool.h_bt, bt_elems * sizeof(int32_t), cudaMemcpyHostToDevice));
    } else {
      kv_pool.enabled = false;
      std::vector<int32_t> bt(bt_elems, 0);
      for (int i = 0; i < R; ++i)
        for (int q = 0; q < n_qsa; ++q)
          for (int p = 0; p < D.max_pages; ++p)
            bt[(static_cast<size_t>(i) * n_qsa + q) * D.max_pages + p] =
                static_cast<int32_t>(exec::kv_entry(exec::KvTier::Vram, static_cast<uint32_t>(i * D.max_pages + p)));
      VX_CK(cudaMemcpy(d_bt, bt.data(), bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    d_slots = dalloc<exec::RequestSlot>(R, &pool_bytes);
    VX_CK(cudaMemcpy(d_slots, slots.data(), slots.size() * sizeof(exec::RequestSlot), cudaMemcpyHostToDevice));
    d_slot_rope_delta = dalloc<int32_t>(R, &pool_bytes);
    VX_CK(cudaMemset(d_slot_rope_delta, 0, static_cast<size_t>(R) * sizeof(int32_t)));
    slot_rope_delta.assign(static_cast<size_t>(R), 0);
    P.slot_rope_delta = d_slot_rope_delta;
    for (int i = 0; i < 3; ++i) P.mrope_sec[i] = mb.hp.mrope_section[static_cast<size_t>(i)];
    vx::vision::init_cuda_vision_backend();
    reqs.assign(R, {});
  }

  int32_t slot_rope_delta_of(int req) const {
    if (req < 0 || static_cast<size_t>(req) >= slot_rope_delta.size()) return 0;
    return slot_rope_delta[static_cast<size_t>(req)];
  }

  void set_slot_rope_delta(int req, int32_t delta, cudaStream_t stream = nullptr) {
    if (req < 0 || static_cast<size_t>(req) >= slot_rope_delta.size()) return;
    slot_rope_delta[static_cast<size_t>(req)] = delta;
    if (!d_slot_rope_delta) return;
    int prev = 0;
    VX_CK(cudaGetDevice(&prev));
    if (prev != cfg.device) VX_CK(cudaSetDevice(cfg.device));
    cudaStream_t use_st = stream ? stream : st;
    VX_CK(cudaMemcpyAsync(d_slot_rope_delta + req, &slot_rope_delta[static_cast<size_t>(req)],
                          sizeof(int32_t), cudaMemcpyHostToDevice, use_st));
    if (!stream) VX_CK(cudaStreamSynchronize(use_st));
    if (prev != cfg.device) VX_CK(cudaSetDevice(prev));
  }

  int32_t kv_alloc_page(int req = -1) { return kv_pool.alloc_page(req); }

  void kv_unref_page(int32_t phys) { kv_pool.unref_page(phys); }

  void kv_copy_page_async(int32_t dst_phys, int32_t src_phys) {
    if (dst_phys == src_phys || n_qsa <= 0) return;
    int prev = 0;
    VX_CK(cudaGetDevice(&prev));
    struct ScopedCudaDevice {
      int prev_dev;
      int target_dev;
      ~ScopedCudaDevice() {
        if (prev_dev != target_dev) (void)cudaSetDevice(prev_dev);
      }
    } dev_guard{prev, cfg.device};
    if (prev != cfg.device) VX_CK(cudaSetDevice(cfg.device));
    const size_t elems = static_cast<size_t>(D.page) * D.kv_heads * D.hd;
    const size_t kb = static_cast<size_t>(kv_k_span_bytes(P.kv_mode, elems));
    const size_t vb = static_cast<size_t>(kv_v_span_bytes(P.kv_mode, elems));
    const bool dst_ram = P.is_ram_page(dst_phys);
    const bool src_ram = P.is_ram_page(src_phys);
    const size_t dst_idx = static_cast<size_t>(dst_ram ? (dst_phys - P.vram_pages_stride()) : dst_phys);
    const size_t src_idx = static_cast<size_t>(src_ram ? (src_phys - P.vram_pages_stride()) : src_phys);
    const size_t dst_np = static_cast<size_t>(dst_ram ? P.n_ram_pages : P.vram_pages_stride());
    const size_t src_np = static_cast<size_t>(src_ram ? P.n_ram_pages : P.vram_pages_stride());
    const cudaMemcpyKind ckind = (dst_ram || src_ram) ? cudaMemcpyDefault : cudaMemcpyDeviceToDevice;
    VX_CK(cudaMemcpy2DAsync(P.k_tier_as<uint8_t>(dst_ram) + dst_idx * kb, dst_np * kb,
                            P.k_tier_as<const uint8_t>(src_ram) + src_idx * kb, src_np * kb,
                            kb, static_cast<size_t>(n_qsa), ckind, st));
    VX_CK(cudaMemcpy2DAsync(P.v_tier_as<uint8_t>(dst_ram) + dst_idx * vb, dst_np * vb,
                            P.v_tier_as<const uint8_t>(src_ram) + src_idx * vb, src_np * vb,
                            vb, static_cast<size_t>(n_qsa), ckind, st));
    const size_t ksb = static_cast<size_t>(kv_k_scale_span_bytes(P.kv_mode, elems));
    if (ksb > 0 && P.k_scale) {
      VX_CK(cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(P.k_scale_tier(dst_ram)) + dst_idx * ksb, dst_np * ksb,
                              reinterpret_cast<const uint8_t*>(P.k_scale_tier(src_ram)) + src_idx * ksb, src_np * ksb,
                              ksb, static_cast<size_t>(n_qsa), ckind, st));
    }
    const size_t vsb = static_cast<size_t>(kv_v_scale_span_bytes(P.kv_mode, elems));
    if (vsb > 0 && P.v_scale) {
      VX_CK(cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(P.v_scale_tier(dst_ram)) + dst_idx * vsb, dst_np * vsb,
                              reinterpret_cast<const uint8_t*>(P.v_scale_tier(src_ram)) + src_idx * vsb, src_np * vsb,
                              vsb, static_cast<size_t>(n_qsa), ckind, st));
    }
    if (P.k_qjl) {
      const size_t qjlb = static_cast<size_t>(kv_qjl_span_bytes(P.kv_mode, elems));
      VX_CK(cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(P.k_qjl_tier(dst_ram)) + dst_idx * qjlb, dst_np * qjlb,
                              reinterpret_cast<const uint8_t*>(P.k_qjl_tier(src_ram)) + src_idx * qjlb, src_np * qjlb,
                              qjlb, static_cast<size_t>(n_qsa), ckind, st));
    }
    const size_t pb = static_cast<size_t>(D.page / D.ix_ratio) * D.ix_dim * sizeof(float);
    VX_CK(cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(P.pooled) + static_cast<size_t>(dst_phys) * pb,
                            static_cast<size_t>(P.n_pages_total) * pb,
                            reinterpret_cast<uint8_t*>(P.pooled) + static_cast<size_t>(src_phys) * pb,
                            static_cast<size_t>(P.n_pages_total) * pb, pb, static_cast<size_t>(n_qsa),
                            cudaMemcpyDeviceToDevice, st));
  }

  void kv_upload_slot_bt(int req) {
    if (!kv_pool.enabled || n_qsa <= 0 || req < 0 || req >= static_cast<int>(kv_pool.slot_pages.size())) return;
    int prev = 0;
    VX_CK(cudaGetDevice(&prev));
    struct ScopedCudaDevice {
      int prev_dev;
      int target_dev;
      ~ScopedCudaDevice() {
        if (prev_dev != target_dev) (void)cudaSetDevice(prev_dev);
      }
    } dev_guard{prev, cfg.device};
    if (prev != cfg.device) VX_CK(cudaSetDevice(cfg.device));
    const size_t off = static_cast<size_t>(req) * static_cast<size_t>(n_qsa) * static_cast<size_t>(D.max_pages);
    const size_t cnt = static_cast<size_t>(n_qsa) * static_cast<size_t>(D.max_pages);
    const cudaError_t ce = cudaMemcpyAsync(const_cast<int32_t*>(P.block_table) + off, kv_pool.h_bt + off,
                                           cnt * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    if (ce != cudaSuccess) {
      close_ctl.fail(std::format("KV block-table upload failed on slot {}: {}", req, cudaGetErrorString(ce)));
      fail_device(cfg.device, "CUDA cudaMemcpyAsync(P.block_table) at {}:{}: {}",
                  vx_file_basename(__FILE__), __LINE__, cudaGetErrorString(ce));
    }
  }

  void kv_sync_slot_bt(int req) {
    if (!kv_pool.enabled || n_qsa <= 0 || req < 0 || req >= static_cast<int>(kv_pool.slot_pages.size())) return;
    kv_pool.rebuild_host_slot_bt(req);
    kv_upload_slot_bt(req);
  }

  void kv_release_slot(int req, int from_page = 0) {
    kv_pool.release_slot(req, from_page, [this](int r) {
      if (n_qsa > 0) kv_upload_slot_bt(r);
    });
  }

  int kv_pages_needed(int req, int end_pos, int write_from_pos = -1) const {
    return kv_pool.pages_needed(req, end_pos, write_from_pos);
  }

  void ensure_kv_pages(int req, int end_pos, int write_from_pos = -1) {
    kv_pool.ensure_pages(
        req, end_pos, write_from_pos,
        [this](int32_t dst_phys, int32_t src_phys) { kv_copy_page_async(dst_phys, src_phys); },
        [this](int r) { kv_upload_slot_bt(r); });
  }

  int kv_free_pages() const { return kv_pool.free_page_count(); }

  int kv_total_pages() const {
    return kv_pool.enabled ? kv_pool.total_usable_pages() : static_cast<int>(P.n_pages_total);
  }

  std::vector<int32_t> get_request_kv_pages(int req, int num_pages) const {
    return kv_pool.get_slot_pages(req, num_pages);
  }

  void retain_kv_pages(const std::vector<int32_t>& phys_pages) { kv_pool.retain_pages(phys_pages); }

  void release_kv_pages(const std::vector<int32_t>& phys_pages) { kv_pool.release_pages(phys_pages); }

  void install_request_kv_pages(int req, const std::vector<int32_t>& phys_pages, int pos) {
    if (req < 0 || req >= static_cast<int>(reqs.size()) || !reqs[static_cast<size_t>(req)].used) return;
    if (kv_pool.enabled) {
      const int n = std::min<int>(static_cast<int>(phys_pages.size()), D.max_pages);
      kv_pool.install_pages(req, phys_pages, [this](int r) {
        if (n_qsa > 0) kv_upload_slot_bt(r);
      });
      if (pos >= n * D.page) ensure_kv_pages(req, pos + 1, pos);
    }
  }

  // Exact contiguous host byte size of 1 physical KV page across all `n_qsa` layers (M3 HiCache L2/L3).
  size_t kv_page_host_bytes() const {
    if (n_qsa <= 0) return 0;
    const size_t elems = static_cast<size_t>(D.page) * D.kv_heads * D.hd;
    const size_t kb = static_cast<size_t>(kv_k_span_bytes(P.kv_mode, elems));
    const size_t vb = static_cast<size_t>(kv_v_span_bytes(P.kv_mode, elems));
    const size_t ksb = P.k_scale ? static_cast<size_t>(kv_k_scale_span_bytes(P.kv_mode, elems)) : 0;
    const size_t vsb = P.v_scale ? static_cast<size_t>(kv_v_scale_span_bytes(P.kv_mode, elems)) : 0;
    const size_t qjlb = P.k_qjl ? static_cast<size_t>(kv_qjl_span_bytes(P.kv_mode, elems)) : 0;
    const size_t pb = static_cast<size_t>(D.page / D.ix_ratio) * D.ix_dim * sizeof(float);
    return static_cast<size_t>(n_qsa) * (kb + vb + ksb + vsb + qjlb + pb);
  }

  // Download `phys_pages` KV pages from VRAM to `host_dst` (must hold `phys_pages.size() * kv_page_host_bytes()`).
  void kv_download_pages(const std::vector<int32_t>& phys_pages, uint8_t* host_dst) {
    if (n_qsa <= 0 || phys_pages.empty() || !host_dst) return;
    VX_CK(cudaSetDevice(cfg.device));
    const size_t elems = static_cast<size_t>(D.page) * D.kv_heads * D.hd;
    const size_t kb = static_cast<size_t>(kv_k_span_bytes(P.kv_mode, elems));
    const size_t vb = static_cast<size_t>(kv_v_span_bytes(P.kv_mode, elems));
    const size_t ksb = P.k_scale ? static_cast<size_t>(kv_k_scale_span_bytes(P.kv_mode, elems)) : 0;
    const size_t vsb = P.v_scale ? static_cast<size_t>(kv_v_scale_span_bytes(P.kv_mode, elems)) : 0;
    const size_t qjlb = P.k_qjl ? static_cast<size_t>(kv_qjl_span_bytes(P.kv_mode, elems)) : 0;
    const size_t pb = static_cast<size_t>(D.page / D.ix_ratio) * D.ix_dim * sizeof(float);
    const size_t nq = static_cast<size_t>(n_qsa);
    const size_t np_tot = static_cast<size_t>(P.n_pages_total);
    uint8_t* dst = host_dst;
    for (int32_t phys : phys_pages) {
      if (phys < 0 || phys >= P.n_pages_total) fail("gpu: kv_download_pages invalid physical page {}", phys);
      const size_t pi = static_cast<size_t>(phys);
      const bool rm = P.is_ram_page(phys);
      const size_t ti = static_cast<size_t>(rm ? (phys - P.vram_pages_stride()) : phys);
      const size_t tnp = static_cast<size_t>(rm ? P.n_ram_pages : P.vram_pages_stride());
      const cudaMemcpyKind ckind = rm ? cudaMemcpyDefault : cudaMemcpyDeviceToHost;
      VX_CK(cudaMemcpy2DAsync(dst, kb, P.k_tier_as<const uint8_t>(rm) + ti * kb, tnp * kb, kb, nq, ckind, st));
      dst += nq * kb;
      VX_CK(cudaMemcpy2DAsync(dst, vb, P.v_tier_as<const uint8_t>(rm) + ti * vb, tnp * vb, vb, nq, ckind, st));
      dst += nq * vb;
      if (ksb > 0) {
        VX_CK(cudaMemcpy2DAsync(dst, ksb, reinterpret_cast<const uint8_t*>(P.k_scale_tier(rm)) + ti * ksb, tnp * ksb, ksb, nq, ckind, st));
        dst += nq * ksb;
      }
      if (vsb > 0) {
        VX_CK(cudaMemcpy2DAsync(dst, vsb, reinterpret_cast<const uint8_t*>(P.v_scale_tier(rm)) + ti * vsb, tnp * vsb, vsb, nq, ckind, st));
        dst += nq * vsb;
      }
      if (qjlb > 0) {
        VX_CK(cudaMemcpy2DAsync(dst, qjlb, reinterpret_cast<const uint8_t*>(P.k_qjl_tier(rm)) + ti * qjlb, tnp * qjlb, qjlb, nq, ckind, st));
        dst += nq * qjlb;
      }
      VX_CK(cudaMemcpy2DAsync(dst, pb, reinterpret_cast<const uint8_t*>(P.pooled) + pi * pb, np_tot * pb, pb, nq, cudaMemcpyDeviceToHost, st));
      dst += nq * pb;
    }
    VX_CK(cudaStreamSynchronize(st));
  }

  // Allocate fresh VRAM KV pages for `req` and upload `num_pages` serialized pages from Host RAM (M3 HiCache restore).
  void kv_upload_pages_into_slot(int req, const uint8_t* host_src, int num_pages, int pos) {
    if (req < 0 || req >= static_cast<int>(reqs.size()) || !reqs[static_cast<size_t>(req)].used) return;
    if (n_qsa <= 0 || num_pages <= 0 || !host_src) return;
    VX_CK(cudaSetDevice(cfg.device));
    std::vector<int32_t> dst_pages;
    if (kv_pool.enabled) {
      kv_release_slot(req, 0);
      const int end_p = std::max(pos + 1, num_pages * D.page);
      ensure_kv_pages(req, end_p, 0);
      dst_pages = kv_pool.get_slot_pages(req, num_pages);
      if (static_cast<int>(dst_pages.size()) != num_pages)
        fail("gpu: kv_upload_pages_into_slot got {} pages (wanted {})", dst_pages.size(), num_pages);
    } else {
      dst_pages.resize(static_cast<size_t>(num_pages));
      for (int p = 0; p < num_pages; ++p) dst_pages[static_cast<size_t>(p)] = req * D.max_pages + p;
    }
    const size_t elems = static_cast<size_t>(D.page) * D.kv_heads * D.hd;
    const size_t kb = static_cast<size_t>(kv_k_span_bytes(P.kv_mode, elems));
    const size_t vb = static_cast<size_t>(kv_v_span_bytes(P.kv_mode, elems));
    const size_t ksb = P.k_scale ? static_cast<size_t>(kv_k_scale_span_bytes(P.kv_mode, elems)) : 0;
    const size_t vsb = P.v_scale ? static_cast<size_t>(kv_v_scale_span_bytes(P.kv_mode, elems)) : 0;
    const size_t qjlb = P.k_qjl ? static_cast<size_t>(kv_qjl_span_bytes(P.kv_mode, elems)) : 0;
    const size_t pb = static_cast<size_t>(D.page / D.ix_ratio) * D.ix_dim * sizeof(float);
    const size_t nq = static_cast<size_t>(n_qsa);
    const size_t np_tot = static_cast<size_t>(P.n_pages_total);
    const uint8_t* src = host_src;
    for (int32_t phys : dst_pages) {
      const size_t pi = static_cast<size_t>(phys);
      const bool rm = P.is_ram_page(phys);
      const size_t ti = static_cast<size_t>(rm ? (phys - P.vram_pages_stride()) : phys);
      const size_t tnp = static_cast<size_t>(rm ? P.n_ram_pages : P.vram_pages_stride());
      const cudaMemcpyKind ckind = rm ? cudaMemcpyDefault : cudaMemcpyHostToDevice;
      VX_CK(cudaMemcpy2DAsync(P.k_tier_as<uint8_t>(rm) + ti * kb, tnp * kb, src, kb, kb, nq, ckind, st));
      src += nq * kb;
      VX_CK(cudaMemcpy2DAsync(P.v_tier_as<uint8_t>(rm) + ti * vb, tnp * vb, src, vb, vb, nq, ckind, st));
      src += nq * vb;
      if (ksb > 0) {
        VX_CK(cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(P.k_scale_tier(rm)) + ti * ksb, tnp * ksb, src, ksb, ksb, nq, ckind, st));
        src += nq * ksb;
      }
      if (vsb > 0) {
        VX_CK(cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(P.v_scale_tier(rm)) + ti * vsb, tnp * vsb, src, vsb, vsb, nq, ckind, st));
        src += nq * vsb;
      }
      if (qjlb > 0) {
        VX_CK(cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(P.k_qjl_tier(rm)) + ti * qjlb, tnp * qjlb, src, qjlb, qjlb, nq, ckind, st));
        src += nq * qjlb;
      }
      VX_CK(cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(P.pooled) + pi * pb, np_tot * pb, src, pb, pb, nq, cudaMemcpyHostToDevice, st));
      src += nq * pb;
    }
    VX_CK(cudaStreamSynchronize(st));
  }

  void apply_l2_persist_stream(cudaStream_t target_st) {
    if (!target_st || !l2_persist_on || !l2_persist_base || l2_persist_win_bytes == 0) return;
    static const bool streaming_miss = [] {
      const char* e = std::getenv("VX_L2_PERSIST_STREAMING");
      return e && *e && std::atoi(e) != 0;
    }();
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = l2_persist_base;
    attr.accessPolicyWindow.num_bytes = l2_persist_win_bytes;
    attr.accessPolicyWindow.hitRatio = l2_persist_hit_ratio;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = streaming_miss ? cudaAccessPropertyStreaming : cudaAccessPropertyNormal;
    (void)cudaStreamSetAttribute(target_st, cudaStreamAttributeAccessPolicyWindow, &attr);
  }

  void alloc_buffers() {
    const int R = rows_cap, C = R * D.n_used;
    const int qq = D.q_heads * D.hd;
    // window input: header + rows, groups, the 8-row chunk headers (R1), raw embedding rows, raw PLE rows (padded for
    // the over-reading loaders)
    groups_off = sizeof(exec::WindowHeader) + static_cast<size_t>(R) * sizeof(exec::Row);
    chunk_off = static_cast<size_t>(round_up(static_cast<int64_t>(groups_off + R * sizeof(exec::RowGroup)), 16));
    const size_t n_chunks = static_cast<size_t>((R + kGemvRows - 1) / kGemvRows);
    embd_off = static_cast<size_t>(round_up(static_cast<int64_t>(chunk_off + n_chunks * sizeof(exec::WindowHeader)), 256));
    embd_stride = static_cast<size_t>(round_up(embd_row_bytes + 16, 16));
    ple_off_b = embd_off + embd_stride * R;
    ple_stride = static_cast<size_t>(round_up(ple_rows * ple_row_bytes + 16, 16));
    ple_id_stride = static_cast<size_t>(round_up(static_cast<int64_t>(ple_rows) * static_cast<int64_t>(sizeof(int64_t)), 16));
    in_bytes = ple_off_b + ple_stride * R + 64;
    VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&h_in), in_bytes, cudaHostAllocDefault));
    std::memset(h_in, 0, in_bytes);
    d_in = dalloc<uint8_t>(in_bytes, &buf_bytes);
    d_hdr = reinterpret_cast<exec::WindowHeader*>(d_in);
    d_rows = reinterpret_cast<exec::Row*>(d_in + sizeof(exec::WindowHeader));
    d_groups = reinterpret_cast<exec::RowGroup*>(d_in + groups_off);
    d_chunk_hdr = reinterpret_cast<exec::WindowHeader*>(d_in + chunk_off);
    VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&h_out), std::max<size_t>(64, static_cast<size_t>(R)) * sizeof(int32_t), cudaHostAllocDefault));
    const int low = L[0].hc_attn.down.nrows;
    const size_t r = static_cast<size_t>(R);
    hyper = dalloc<float>(r * D.HCH, &buf_bytes);
    normed = dalloc<float>(r * D.HCH, &buf_bytes);
    t320 = dalloc<float>(r * low, &buf_bytes);
    inj = dalloc<float>(r * D.HC, &buf_bytes);
    mw = dalloc<float>(r * D.HCH, &buf_bytes);
    mixed = dalloc<float>(r * D.H, &buf_bytes);
    ybuf = dalloc<float>(r * D.H, &buf_bytes);
    qkvb = dalloc<float>(r * D.conv_dim, &buf_bytes);
    zb = dalloc<float>(r * D.v_heads * D.vd, &buf_bytes);
    ab_a = dalloc<float>(r * D.v_heads, &buf_bytes);
    ab_b = dalloc<float>(r * D.v_heads, &buf_bytes);
    conv_out = dalloc<float>(r * D.conv_dim, &buf_bytes);
    ob = dalloc<float>(r * D.v_heads * D.vd, &buf_bytes);
    ob2 = dalloc<float>(r * D.v_heads * D.vd, &buf_bytes);
    gdn_norm_cnt = dalloc<unsigned>(r * static_cast<size_t>(std::max(1, D.v_heads)), &buf_bytes);
    VX_CK(cudaMemset(gdn_norm_cnt, 0, r * static_cast<size_t>(std::max(1, D.v_heads)) * sizeof(unsigned)));
    qg = dalloc<float>(r * qq * 2, &buf_bytes);
    kb = dalloc<float>(r * D.kv_heads * D.hd, &buf_bytes);
    vb = dalloc<float>(r * D.kv_heads * D.hd, &buf_bytes);
    iqb = dalloc<float>(r * D.ix_heads * D.ix_dim, &buf_bytes);
    rkb = dalloc<float>(r * D.ix_dim, &buf_bytes);
    q_out = dalloc<float>(r * qq, &buf_bytes);
    iq_out = dalloc<float>(r * D.ix_heads * D.ix_dim, &buf_bytes);
    scores = dalloc<float>(r * D.max_blocks, &buf_bytes);
    sel = dalloc<int32_t>(r * sel_stride, &buf_bytes);
    n_sel = dalloc<int32_t>(r, &buf_bytes);
    att = dalloc<float>(r * qq, &buf_bytes);
    rlog = dalloc<float>(r * D.n_expert, &buf_bytes);
    shl = dalloc<float>(r, &buf_bytes);
    chosen = dalloc<int32_t>(C, &buf_bytes);
    wts = dalloc<float>(C, &buf_bytes);
    sg = dalloc<float>(r, &buf_bytes);
    cell_ptr = dalloc<uint64_t>(C, &buf_bytes);
    cell_ptr_pull = dalloc<uint64_t>(C, &buf_bytes);
    hbuf = dalloc<float>(static_cast<size_t>(C) * D.ff, &buf_bytes);
    // only where the registry allows hc3 (default mode, not reproducible, not --disable hc3_expert/hc3): otherwise the
    // scratch would shrink the expert cache of runs that never use it
    if (kern::hc3::env_on() && reg.find("hc3_expert", kAnyFormat, 1, cfg.card, cfg.sel))
      for (auto& h3 : hc3_sc) h3 = kern::hc3::make_scratch([&](size_t n) { return static_cast<void*>(dalloc<uint8_t>(n + 256, &buf_bytes)); }, r, D);
    // VX_EXP_LANE_LAYOUT=1: owner-local canon_buf only when a layer holds L4 gate/up and may bypass dense2 gu4
    // (0 B in default / repro / exact modes so the expert VRAM market and workspace stay identical).
    {
      int64_t max_lane_slab = 0;
      bool need_lane_canon = false;
      for (size_t l = 0; l < L.size(); ++l) {
        if (kern::lane::is_lane(static_cast<int>(L[l].t_gu))) {
          max_lane_slab = std::max(max_lane_slab, L[l].slab_gu);
          const int bt = kern::lane::base(static_cast<int>(L[l].t_gu));
          Dims de = D;
          de.ff = L[l].exp_ff;
          bool use_gu4_all = dense::g_expert_gu4 && dense::expert4_gate_up_supported(bt, de.H, L[l].slab_gu, de.ff);
          if (use_gu4_all) {
            for (int rb : buckets) {
              const int rb_q = std::min(rb, kGemvRows);
              const Entry* ge = reg.find("expert_gate_up", static_cast<uint32_t>(bt), rb_q, cfg.card, cfg.sel);
              if (!ge || ge->impl != "dense2") {
                use_gu4_all = false;
                break;
              }
            }
          }
          if (!use_gu4_all) need_lane_canon = true;
        }
      }
      if (need_lane_canon && max_lane_slab > 0 && C > 0) {
        for (auto& cb : canon_buf) {
          cb.buf = dalloc<uint8_t>(static_cast<size_t>(C) * 2 * static_cast<size_t>(max_lane_slab), &buf_bytes);
          cb.cells = dalloc<uint64_t>(static_cast<size_t>(C), &buf_bytes);
          cb.max_cells = C;
          cb.max_slab = max_lane_slab;
        }
      }
    }
    dbuf = dalloc<float>(static_cast<size_t>(C) * D.H, &buf_bytes);
    int fs = 0;
    for (const auto& lw : L) fs = std::max(fs, lw.gate_sh.nrows);
    gs = dalloc<float>(r * fs, &buf_bytes);
    us = dalloc<float>(r * fs, &buf_bytes);
    {
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, cfg.device) == cudaSuccess && prop.major >= 8 &&
          prop.persistingL2CacheMaxSize > 0) {
        // VX_L2_PERSIST:
        //   0 (default): leave full hardware L2 (e.g., 40 MiB on A100) unpartitioned for activations, dense weights,
        //     KV cache, and cuBLAS prefill tiles. (Previously mode 2 locked 28 MiB for 62.9-503 MiB P.gdn_state AND
        //     marked all other stream accesses as Streaming/evict-first, severely hurting L2 hit rate across the model.)
        //   2 (opt-in): pin P.gdn_state only when it actually fits inside persist_bytes.
        //   1 (opt-in): legacy hot_dense_arena pinning.
        const char* e_l2p = std::getenv("VX_L2_PERSIST");
        const int l2p_mode = (e_l2p && *e_l2p) ? std::atoi(e_l2p) : 0;
        void* pin_base = nullptr;
        size_t pin_total = 0;
        if (l2p_mode == 2 && P.gdn_state && n_gdn > 0 && D.v_heads > 0 && D.kd > 0 && D.vd > 0) {
          pin_base = static_cast<void*>(P.gdn_state);
          pin_total = static_cast<size_t>(std::max<size_t>(1, reqs.size())) *
                      static_cast<size_t>(n_gdn) * static_cast<size_t>(D.v_heads) *
                      static_cast<size_t>(D.kd) * static_cast<size_t>(D.vd) * sizeof(float);
        } else if (l2p_mode == 1 && hot_dense_arena && hot_dense_bytes > 0) {
          pin_base = static_cast<void*>(hot_dense_arena);
          pin_total = static_cast<size_t>(hot_dense_bytes);
        }
        if (pin_base && pin_total > 0) {
          size_t persist_bytes = std::min<size_t>(
              static_cast<size_t>(prop.persistingL2CacheMaxSize),
              static_cast<size_t>(prop.l2CacheSize) * 7 / 10);
          if (const char* e_mb = std::getenv("VX_L2_PERSIST_MB"); e_mb && *e_mb) {
            const int cap_mb = std::atoi(e_mb);
            if (cap_mb > 0) {
              persist_bytes = std::min<size_t>(persist_bytes, static_cast<size_t>(cap_mb) << 20);
            }
          }
          if (l2p_mode == 2 && pin_total > persist_bytes) {
            persist_bytes = 0;  // never partition L2 for a GDN buffer that overflows persist_bytes
          }
          if (persist_bytes > 0 && cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_bytes) == cudaSuccess) {
            size_t win_bytes = pin_total;
            if (prop.accessPolicyMaxWindowSize > 0)
              win_bytes = std::min<size_t>(win_bytes, static_cast<size_t>(prop.accessPolicyMaxWindowSize));
            if (l2p_mode == 2) win_bytes = std::min<size_t>(win_bytes, persist_bytes);
            if (win_bytes > 0) {
              l2_persist_on = true;
              l2_persist_base = pin_base;
              l2_persist_win_bytes = win_bytes;
              l2_persist_hit_ratio =
                  win_bytes <= persist_bytes
                      ? 1.0f
                      : std::clamp(static_cast<float>(persist_bytes) / static_cast<float>(win_bytes), 0.1f, 1.0f);
              apply_l2_persist_stream(st);
            }
          }
        }
      }
    }
    {
      const char* env_drg = std::getenv("VX_DENSE_R_GEMM");
      const bool drg_allow = (env_drg && *env_drg)
          ? (std::atoi(env_drg) != 0)
          : (cfg.card.cc_major >= 8 && cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance);
      const bool has_s2 = cfg.spec_stage != nullptr || cfg.loss_mtp_bytes > 0 || cfg.loss_workspace_bytes > 0;
      pf_r_max_rows = std::max(R, has_s2 ? kMaxWindowRows : R);
      size_t drg_free_b = 0, drg_tot_b = 0;
      const bool drg_vram_ok = (env_drg && *env_drg) ||
                               (cudaMemGetInfo(&drg_free_b, &drg_tot_b) == cudaSuccess && drg_free_b >= (512ULL << 20));
      if (drg_allow && drg_vram_ok && cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance &&
          cfg.card.cc_major >= 7 && pf_r_max_rows > kGemvRows) {
        int kmax = std::max({D.HCH, qq, D.v_heads * D.vd, D.H, fs});
        for (const auto& [ti, wp] : dense_list)
          if (wp && wp->ncols > kmax) kmax = wp->ncols;
        pf_r_kmax = static_cast<int>(round_up(kmax, 32));
        const size_t xrows = static_cast<size_t>(pf_x_rows(pf_r_max_rows));
        for (auto& pb : pf_r_prep) {
          pb.h = dalloc<__half>(xrows * static_cast<size_t>(pf_r_kmax), &buf_bytes);
          pb.l = dalloc<__half>(xrows * static_cast<size_t>(pf_r_kmax), &buf_bytes);
          pb.s = dalloc<float>(static_cast<size_t>(pf_r_max_rows), &buf_bytes);
          pb.sum = dalloc<float>(static_cast<size_t>(pf_r_max_rows) * static_cast<size_t>(pf_r_kmax / 32), &buf_bytes);
          pb.flags = dalloc<unsigned int>(1, &buf_bytes);
        }
        if (!reg.find("pf_gemm_hilo", T_Q6_K, 2048, cfg.card, cfg.sel))
          kern::register_s4_prefill_entries(reg, 1 << 24, false, false);
        pf_prepare_smem_for_capture();
        pf_r_gemm_on = true;
      }
    }
    hs = dalloc<float>(r * fs, &buf_bytes);
    ds = dalloc<float>(r * D.H, &buf_bytes);
    wlist = dalloc<exec::WorkDesc>(C, &buf_bytes);
    wlist_hdr = dalloc<exec::WorkList>(1, &buf_bytes);
    stats = dalloc<MoeStats>(L.size(), &buf_bytes);
    emb = dalloc<float>(r * D.H, &buf_bytes);
    keyb = dalloc<float>(r * D.HCH, &buf_bytes);
    valb = dalloc<float>(r * D.H, &buf_bytes);
    logits = dalloc<float>(last_stage ? r * D.vocab : 1, &buf_bytes);  // S7: terminal stage holds full logits
    logits_local = dalloc<float>((tp_dense_active && le == n_model_layers) ? r * static_cast<size_t>(head.nrows) : 1, &buf_bytes);
    am_v = dalloc<float>(r * kArgmaxParts, &buf_bytes);
    am_i = dalloc<int32_t>(r * kArgmaxParts, &buf_bytes);
    d_out = dalloc<int32_t>(std::max<size_t>(64, r), &buf_bytes);
    if ((!cfg.lang_guard_ban_bits.empty() || !cfg.lang_guard_en_soft_bits.empty()) &&
        (last_stage || (tp_dense_active && le == n_model_layers))) {
      if (!cfg.lang_guard_ban_bits.empty()) {
        lang_ban_words = static_cast<int>(cfg.lang_guard_ban_bits.size());
        d_lang_ban_bits = dalloc<uint32_t>(cfg.lang_guard_ban_bits.size(), &buf_bytes);
        VX_CK(cudaMemcpy(d_lang_ban_bits, cfg.lang_guard_ban_bits.data(),
                         cfg.lang_guard_ban_bits.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
      }
      if (!cfg.lang_guard_en_soft_bits.empty()) {
        lang_soft_words = static_cast<int>(cfg.lang_guard_en_soft_bits.size());
        d_lang_soft_bits = dalloc<uint32_t>(cfg.lang_guard_en_soft_bits.size(), &buf_bytes);
        VX_CK(cudaMemcpy(d_lang_soft_bits, cfg.lang_guard_en_soft_bits.data(),
                         cfg.lang_guard_en_soft_bits.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
      }
      h_lang_slot_on.assign(static_cast<size_t>(std::max(1, cfg.max_requests)), 0);
      d_lang_slot_on = dalloc<int32_t>(h_lang_slot_on.size(), &buf_bytes);
      VX_CK(cudaMemset(d_lang_slot_on, 0, h_lang_slot_on.size() * sizeof(int32_t)));
    }
    qsa_chunks = (sel_stride + dense::kQsaChunk - 1) / dense::kQsaChunk;
    const int qg_alloc = std::max(1, D.q_heads / std::max(1, D.kv_heads));
    part_o = dalloc<float>(r * D.kv_heads * qsa_chunks * qg_alloc * D.hd, &buf_bytes);
    part_ml = dalloc<float>(r * D.kv_heads * qsa_chunks * qg_alloc * 2, &buf_bytes);
    rr = dalloc<float>(r * D.HC, &buf_bytes);
    n_stamps = static_cast<int>(L.size()) * kStampsPerLayer + 3;  // + head start, head end, window start
    d_stamps = dalloc<unsigned long long>(n_stamps, &buf_bytes);
    d_inv_freq = dalloc<float>(inv_freq.size(), &buf_bytes);
    VX_CK(cudaMemcpy(d_inv_freq, inv_freq.data(), inv_freq.size() * 4, cudaMemcpyHostToDevice));
    // staging slots for pulled experts: one per routed cell of the largest bucket
    for (const auto& w : L) slot_bytes = std::max<uint64_t>(slot_bytes, static_cast<uint64_t>(w.blob));
    slot_bytes = static_cast<uint64_t>(round_up(static_cast<int64_t>(slot_bytes), 256));
    const char* no_s1_stg = std::getenv("VX_NO_S1_STAGING");
    const bool s3_active = std::find(cfg.tracks_off.begin(), cfg.tracks_off.end(), "s3") == cfg.tracks_off.end();
    const auto s3_opts = parse_s3_opts();
    const auto s3_flag_on = [&](const char* k) {
      const auto it = s3_opts.find(k);
      return it != s3_opts.end() && it->second != "0" && it->second != "false";
    };
    const bool s3_skipped = s3_flag_on("off") || s3_flag_on("builtin_moe");
    if (((!no_s1_stg || no_s1_stg[0] != '0') && s3_active && !s3_skipped) || cfg.ep_world > 1) {
      staging = nullptr;
      staging_bytes = 0;
    } else {
      staging = dalloc<uint8_t>(slot_bytes * C, &staging_bytes);
    }
    t_sum.assign(L.size(), {});
  }

  void measure_link() {
    // Pinned <-> device copies (1 warm-up + 3-sample median): link capacity estimate for placement value.
    const size_t m = std::min<size_t>(64ull << 20, slot_bytes * rows_cap * D.n_used);
    struct LinkGuard {
      void* h = nullptr;
      void* d_owned = nullptr;
      cudaEvent_t a = nullptr;
      cudaEvent_t b = nullptr;
      ~LinkGuard() {
        if (b) (void)cudaEventDestroy(b);
        if (a) (void)cudaEventDestroy(a);
        if (d_owned) (void)cudaFree(d_owned);
        if (h) (void)cudaFreeHost(h);
      }
    } g;
    VX_CK_ALLOC(cudaHostAlloc(&g.h, m, cudaHostAllocDefault));
    std::memset(g.h, 1, m);
    void* d_dst = staging;
    if (!d_dst) {
      VX_CK_ALLOC(cudaMalloc(&g.d_owned, m));
      d_dst = g.d_owned;
    }
    VX_CK(cudaEventCreate(&g.a));
    VX_CK(cudaEventCreate(&g.b));
    auto bench_median_gbs = [&](cudaMemcpyKind kind, void* dst, const void* src) -> double {
      VX_CK(cudaMemcpyAsync(dst, src, m, kind, st));
      float samples[3] = {0.f, 0.f, 0.f};
      for (int i = 0; i < 3; ++i) {
        VX_CK(cudaEventRecord(g.a, st));
        VX_CK(cudaMemcpyAsync(dst, src, m, kind, st));
        VX_CK(cudaEventRecord(g.b, st));
        VX_CK(cudaEventSynchronize(g.b));
        VX_CK(cudaEventElapsedTime(&samples[i], g.a, g.b));
      }
      std::sort(samples, samples + 3);
      const float med_ms = samples[1];
      return med_ms > 0.f ? static_cast<double>(m) / (med_ms * 1e-3) / 1e9 : 0.0;
    };
    link_gbs = bench_median_gbs(cudaMemcpyHostToDevice, d_dst, g.h);
    link_d2h_gbs = bench_median_gbs(cudaMemcpyDeviceToHost, g.h, d_dst);
    if (const char* sl = std::getenv("VX_SIM_LINK_GBS"); sl && *sl && std::strchr(sl, ',') == nullptr && std::strchr(sl, '/') == nullptr) {
      const double lgb = std::atof(sl);
      if (lgb > 0.0) {
        link_gbs = lgb;
        link_d2h_gbs = lgb;
      }
    }
  }

  void measure_hbm() {
    // device-to-device copies of 256 MiB (or 64 MiB on <= 10 GB cards to avoid WDDM eviction): the HBM class of the card
    size_t free_b = 0, total_b = 0;
    (void)cudaMemGetInfo(&free_b, &total_b);
    const bool small_vram = (total_b > 0 && total_b <= (11ULL << 30)) || (free_b > 0 && free_b < (1ULL << 30));
    const size_t m = small_vram ? (64ull << 20) : (256ull << 20);
    const int n_iter = small_vram ? 16 : 4;
    struct HbmGuard {
      void* a = nullptr;
      void* b = nullptr;
      cudaEvent_t e0 = nullptr;
      cudaEvent_t e1 = nullptr;
      ~HbmGuard() {
        if (e1) (void)cudaEventDestroy(e1);
        if (e0) (void)cudaEventDestroy(e0);
        if (b) (void)cudaFree(b);
        if (a) (void)cudaFree(a);
      }
    } g;
    VX_CK_ALLOC(cudaMalloc(&g.a, m));
    VX_CK_ALLOC(cudaMalloc(&g.b, m));
    VX_CK(cudaEventCreate(&g.e0));
    VX_CK(cudaEventCreate(&g.e1));
    // >= 60 ms P-state wakeup loop (up to 32 x 256 MiB D2D copies) so an idle P8 card ramps to P0 before timed events.
    {
      const int max_warm = small_vram ? 128 : 32;
      float warm_ms = 0.0f;
      for (int w = 0; w < max_warm && warm_ms < 60.0f;) {
        const int batch = std::min(2, max_warm - w);
        VX_CK(cudaEventRecord(g.e0, st));
        for (int k = 0; k < batch; ++k) VX_CK(cudaMemcpyAsync(g.b, g.a, m, cudaMemcpyDeviceToDevice, st));
        VX_CK(cudaEventRecord(g.e1, st));
        VX_CK(cudaEventSynchronize(g.e1));
        float dt = 0.0f;
        VX_CK(cudaEventElapsedTime(&dt, g.e0, g.e1));
        warm_ms += dt;
        w += batch;
      }
    }
    VX_CK(cudaEventRecord(g.e0, st));
    for (int i = 0; i < n_iter; ++i) VX_CK(cudaMemcpyAsync(g.b, g.a, m, cudaMemcpyDeviceToDevice, st));
    VX_CK(cudaEventRecord(g.e1, st));
    VX_CK(cudaEventSynchronize(g.e1));
    float ms = 0;
    VX_CK(cudaEventElapsedTime(&ms, g.e0, g.e1));
    hbm_gbs = ms > 0 ? 2.0 * static_cast<double>(n_iter) * static_cast<double>(m) / (ms * 1e-3) / 1e9 : 0;
    cfg.card.hbm_gbs = hbm_gbs;
    VX_CK(cudaDriverGetVersion(&cfg.card.driver));
  }
  double hbm_gbs = 0;

  // ---- expert placement: the static VRAM market ---------------------------------------------------------------------
  void plan_prefill_workspace() {
    if (cfg.prefill_workspace_bytes < -1)
      fail("gpu: invalid prefill workspace reservation {} bytes", cfg.prefill_workspace_bytes);
    if (!cfg.prefill_allowed) {
      if (cfg.prefill_workspace_bytes > 0)
        fail("gpu: a caller without prefill capability cannot reserve a prefill workspace");
      place_note += "Caller uses Decode only: no deferred S4 workspace. ";
      return;
    }
    if (cfg.prefill_workspace_bytes >= 0) {
      prefill_reserve_bytes = static_cast<uint64_t>(cfg.prefill_workspace_bytes);
    } else if (tp_dense_active || cfg.ep_world > 1) {
      place_note += "TP+EP: zero deferred S4 reservation (full decode expert VRAM preserved). ";
      return;
    } else {
      for (const Track* t : active) {
        if (std::string(t->name) != "s4") continue;
        PfConfig pc{};
        const char* env_hi = std::getenv("VX_PF_HI");
        const char* env_hilo = std::getenv("VX_PF_HILO");
        const bool opt_pf_hi = (cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance &&
                                !cfg.sel.has_disable("pf_hi") &&
                                (cfg.sel.has_opt_in("pf_hi") || (env_hi && std::atoi(env_hi) != 0)));
        const bool auto_pf_hi = pf_host::pf_hi_auto_default(cfg.card.cc_major, cfg.card.cc_minor, cfg.sel);
        if (env_hilo && *env_hilo) pc.hilo = (std::atoi(env_hilo) != 0);
        else if (env_hi && *env_hi) pc.hilo = (std::atoi(env_hi) == 0);
        else if (opt_pf_hi || auto_pf_hi) pc.hilo = false;
        const char* env_bufs = std::getenv("VX_PF_BUFS");
        const bool explicit_bufs = env_bufs && (std::atoi(env_bufs) == 1 || std::atoi(env_bufs) == 2);
        if (explicit_bufs) pc.bufs = std::atoi(env_bufs);
        if (const char* env_chunk = std::getenv("VX_PF_CHUNK"); env_chunk && std::atoi(env_chunk) > 0)
          pc.chunk = std::atoi(env_chunk);
        else if (cfg.track_opts.count("s7") && cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance)
          pc.chunk = 8192;
        double stage_layer_max = -1;
        for (const auto& w : L) stage_layer_max = std::max(stage_layer_max, static_cast<double>(w.blob) * D.n_expert);
        const bool d2_tap = last_stage && ::vx::spec::dflash2::enabled() && !::vx::spec::dflash2::tap_dump_enabled();
        double bytes = pf_host::pf_workspace_bytes(mb, pc, cfg.max_context, cfg.max_requests, stage_layer_max, cfg.card.cc_major, cfg.card.cc_minor, cfg.shared_device, pf_host::kPfCompiledCudaArchs, d2_tap);
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
          bool wddm_low_vram = false;
#if defined(_WIN32)
          if (!cfg.sim_vram_applied && total_b > 0) {
            int tcc = 0;
            (void)cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, cfg.device);
            if (!tcc) {
              const uint64_t used_b = dev_bytes + cfg.loss_mtp_bytes + cfg.loss_workspace_bytes;
              const size_t wddm_cap = wddm_proc_cap_bytes(total_b, false);
              free_b = std::min(free_b, wddm_cap > used_b ? static_cast<size_t>(wddm_cap - used_b) : 0);
              char pci_bus[32] = {};
              if (cudaDeviceGetPCIBusId(pci_bus, sizeof(pci_bus), cfg.device) == cudaSuccess) {
                const uint64_t nvml_free = plan::nvml_phys_free_bytes_for_pci(pci_bus);
                if (nvml_free > 0) free_b = std::min<size_t>(free_b, static_cast<size_t>(nvml_free));
              }
              wddm_low_vram = (total_b <= 9'000'000'000ULL);  // 8 GiB WDDM cards only (excludes 10/12 GB cards)
            }
          }
#endif
          if (cfg.card.vram > 0 && cfg.card.vram < total_b) {
            const uint64_t used_b = dev_bytes + cfg.loss_mtp_bytes + cfg.loss_workspace_bytes;
            total_b = cfg.card.vram;
            free_b = std::min(free_b, cfg.card.vram > used_b ? static_cast<size_t>(cfg.card.vram - used_b) : 0);
          }
          if (!explicit_bufs && (cfg.auto_prefill_bufs == 1 || pf_host::pf_should_auto_1buf(stage_layer_max, total_b))) {
            pc.bufs = 1;
            bytes = pf_host::pf_workspace_bytes(mb, pc, cfg.max_context, cfg.max_requests, stage_layer_max, cfg.card.cc_major, cfg.card.cc_minor, cfg.shared_device, pf_host::kPfCompiledCudaArchs, d2_tap);
          }
          const double d2_res_b = static_cast<double>(
              std::min<uint64_t>(cfg.dflash2_reserve_bytes, total_b > 0 ? static_cast<uint64_t>(total_b) : (uint64_t{1} << 52)));
          const double overhead = (cfg.spec_stage ? 0.0 : static_cast<double>(cfg.loss_mtp_bytes)) + d2_res_b + 600e6;
          double stage_exp_b = 0;
          for (const auto& w : L) stage_exp_b += static_cast<double>(w.blob) * D.n_expert;
          const bool has_explicit_chunk = (std::getenv("VX_PF_CHUNK") && std::atoi(std::getenv("VX_PF_CHUNK")) > 0);
          if (wddm_low_vram && !has_explicit_chunk && stage_layer_max > 0) {
            // Optional opt-in cap (VX_WDDM_S4_SUB=1024) on 8 GiB Windows WDDM cards: shrinks deferred S4 sub-chunk
            // scratch while preserving chunk >= 8192 + 2-buf H2D (default 0 = disabled to preserve 5.5K prefill speed).
            const char* env_wsub = std::getenv("VX_WDDM_S4_SUB");
            const int raw_wsub = (env_wsub && *env_wsub) ? std::atoi(env_wsub) : 0;
            const int wsub = raw_wsub > 0 ? std::clamp(raw_wsub, 256, 4096) : 0;
            if (wsub > 0 && pc.sub > wsub) {
              pc.sub = wsub;
              bytes = pf_host::pf_workspace_bytes(mb, pc, cfg.max_context, cfg.max_requests, stage_layer_max, cfg.card.cc_major, cfg.card.cc_minor, cfg.shared_device, pf_host::kPfCompiledCudaArchs, d2_tap);
            }
          }
          if (!has_explicit_chunk && stage_exp_b > 0 && stage_exp_b + d2_res_b + 0.35e9 < static_cast<double>(free_b)) {
            const bool is_s7_stage = cfg.track_opts.count("s7") != 0;
            const int min_avs_c = (is_s7_stage && cfg.max_context >= 16384) ? 1024 : 256;
            const double avs_guard = (is_s7_stage || cfg.max_requests > 1) ? 0.35e9 : 0.20e9;
            PfConfig pc_avs = pc;
            double ws_avs = pf_host::pf_workspace_bytes(mb, pc_avs, cfg.max_context, cfg.max_requests, 0.0, cfg.card.cc_major, cfg.card.cc_minor, cfg.shared_device, pf_host::kPfCompiledCudaArchs, d2_tap);
            while (ws_avs + stage_exp_b + d2_res_b + 0.40e9 > static_cast<double>(free_b)) {
              const int eff = std::min(pc_avs.chunk, cfg.max_context);
              if (eff > min_avs_c) {
                pc_avs.chunk = std::max(min_avs_c, eff / 2);
                pc_avs.sub = std::min(pc_avs.sub, pc_avs.chunk);
              } else {
                break;
              }
              ws_avs = pf_host::pf_workspace_bytes(mb, pc_avs, cfg.max_context, cfg.max_requests, 0.0, cfg.card.cc_major, cfg.card.cc_minor, cfg.shared_device, pf_host::kPfCompiledCudaArchs, d2_tap);
            }
            if (ws_avs + stage_exp_b + d2_res_b + avs_guard <= static_cast<double>(free_b)) {
              pc = pc_avs;
              stage_layer_max = 0.0;
              bytes = ws_avs;
            }
          }
          const char* env_clamp_2048 = std::getenv("VX_PF_CLAMP_2048");
          const bool clamp_2048_on = env_clamp_2048 && *env_clamp_2048 && std::atoi(env_clamp_2048) > 0;
          if (clamp_2048_on && total_b <= (18ULL << 30) && pc.chunk > 2048 && stage_layer_max > 0 && !has_explicit_chunk &&
              free_b < static_cast<size_t>(bytes + overhead + 2.0e9)) {
            pc.chunk = 2048;
            pc.sub = std::min(pc.sub, pc.chunk);
            pc.bufs = 1;
            bytes = pf_host::pf_workspace_bytes(mb, pc, cfg.max_context, cfg.max_requests, stage_layer_max, cfg.card.cc_major, cfg.card.cc_minor, cfg.shared_device, pf_host::kPfCompiledCudaArchs, d2_tap);
          }
          while (stage_layer_max != 0.0 && (bytes + overhead) > static_cast<double>(free_b)) {
            const int eff = std::min(pc.chunk, cfg.max_context);
            if (eff > 2048) { pc.chunk = std::max(2048, eff / 2); pc.sub = std::min(pc.sub, pc.chunk); }
            else if (pc.bufs > 1) pc.bufs = 1;
            else if (eff > 512) { pc.chunk = std::max(512, eff / 2); pc.sub = std::min(pc.sub, pc.chunk); }
            else break;
            bytes = pf_host::pf_workspace_bytes(mb, pc, cfg.max_context, cfg.max_requests, stage_layer_max, cfg.card.cc_major, cfg.card.cc_minor, cfg.shared_device, pf_host::kPfCompiledCudaArchs, d2_tap);
          }
        }
        if (!std::isfinite(bytes) || bytes < 0 || bytes >= static_cast<double>(std::numeric_limits<uint64_t>::max()))
          fail("gpu: invalid default prefill workspace bound");
        prefill_reserve_bytes = static_cast<uint64_t>(bytes);
        break;
      }
    }
    place_note += std::format("Deferred S4 workspace {} bytes (context {}, slots {}). ",
                             prefill_reserve_bytes, cfg.max_context, cfg.max_requests);
  }

  void place_experts() {
    const int NL = static_cast<int>(L.size()), E = D.n_expert;
    std::vector<double> cnt(static_cast<size_t>(NL) * E, 0.0);
    double windows = 0;
    if (!cfg.popularity.empty()) {
      std::ifstream f(cfg.popularity);
      if (!f) fail("gpu: cannot read popularity file {}", cfg.popularity);
      std::string line;
      std::vector<double> per_layer(NL, 0.0);
      while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        int l, e;
        double c;
        if (!(is >> l >> e >> c)) fail("gpu: {}: bad line '{}'", cfg.popularity, line);
        if (l < 0 || l >= NL || e < 0 || e >= E) fail("gpu: {}: layer/expert out of range in '{}'", cfg.popularity, line);
        cnt[static_cast<size_t>(l) * E + e] += c;
        per_layer[l] += c;
      }
      for (double v : per_layer) windows = std::max(windows, v / D.n_used);
      place_note += std::format("popularity {} ({:.0f} windows); ", cfg.popularity, windows);
    } else {
      std::fill(cnt.begin(), cnt.end(), 1.0);
      windows = static_cast<double>(E) / D.n_used;
      place_note += "no popularity file: every expert bids the same (placement by layer, id); ";
    }
    size_t free_b = 0, total_b = 0;
    VX_CK(cudaMemGetInfo(&free_b, &total_b));
#if defined(_WIN32)
    if (!cfg.sim_vram_applied && total_b > 0) {
      int tcc = 0;
      (void)cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, cfg.device);
      if (!tcc) {
        const uint64_t used_b = dev_bytes + cfg.loss_mtp_bytes + cfg.loss_workspace_bytes;
        const size_t wddm_cap = wddm_proc_cap_bytes(total_b, false);
        free_b = std::min(free_b, wddm_cap > used_b ? static_cast<size_t>(wddm_cap - used_b) : 0);
        char pci_bus[32] = {};
        if (cudaDeviceGetPCIBusId(pci_bus, sizeof(pci_bus), cfg.device) == cudaSuccess) {
          const uint64_t nvml_free = plan::nvml_phys_free_bytes_for_pci(pci_bus);
          if (nvml_free > 0) free_b = std::min<size_t>(free_b, static_cast<size_t>(nvml_free));
        }
      }
    }
#endif
    if (cfg.card.vram > 0 && cfg.card.vram < total_b) {
      const uint64_t used_b = dev_bytes + cfg.loss_mtp_bytes + cfg.loss_workspace_bytes;
      free_b = std::min(free_b, cfg.card.vram > used_b ? static_cast<size_t>(cfg.card.vram - used_b) : 0);
      total_b = static_cast<size_t>(cfg.card.vram);
    }
    const double graph_reserve = (total_b > 0 && total_b <= (18ULL << 30))
                                     ? 96e6
                                     : ((cfg.loss_mtp_bytes > 0 || cfg.loss_workspace_bytes > 0 || cfg.spec_stage) ? 350e6 : 96e6);  // graph instantiation, lazily created module data
    const uint64_t d2_reserve_b =
        std::min<uint64_t>(cfg.dflash2_reserve_bytes, total_b > 0 ? static_cast<uint64_t>(total_b) : (uint64_t{1} << 52));
    const uint64_t total_reserve_b = prefill_reserve_bytes + d2_reserve_b;
    uint64_t budget = 0;
    if (cfg.expert_vram_gb >= 0) {
      budget = static_cast<uint64_t>(cfg.expert_vram_gb * 1e9);
      if (d2_reserve_b > 0) {
        const uint64_t max_bgt = (free_b > total_reserve_b + 256) ? (free_b - total_reserve_b - 256) : 0ULL;
        if (budget > max_bgt) budget = max_bgt;
      }
    } else {
      const double bgt = static_cast<double>(free_b) - cfg.vram_margin_gb * 1e9 - graph_reserve -
                         static_cast<double>(total_reserve_b);
      budget = bgt > 0 ? static_cast<uint64_t>(bgt) : 0;
    }
    if (prefill_reserve_bytes > free_b || free_b - prefill_reserve_bytes < 256 ||
        budget > free_b - prefill_reserve_bytes - 256)
      fail("gpu: expert budget {:.2f} GB plus deferred prefill {} bytes exceeds free VRAM {:.2f} GB",
           budget / 1e9, prefill_reserve_bytes, free_b / 1e9);
    const int ep_lo = (cfg.ep_world > 1 && cfg.ep_rank >= 0 && cfg.ep_rank < cfg.ep_world)
                          ? (cfg.ep_rank * E) / cfg.ep_world
                          : 0;
    const int ep_hi = (cfg.ep_world > 1 && cfg.ep_rank >= 0 && cfg.ep_rank < cfg.ep_world)
                          ? ((cfg.ep_rank + 1) * E) / cfg.ep_world
                          : E;
    tp_ep_lo = ep_lo; tp_ep_hi = ep_hi;
    if (cfg.ep_world > 1)
      place_note += std::format("EP slice rank {}/{} experts [{}, {}); ", cfg.ep_rank, cfg.ep_world, ep_lo, ep_hi);
    mem::StaticMarket vram("vram-experts", mem::Tier::Vram, budget);
    const double link_Bpus = (link_gbs > 0 ? link_gbs : 6.4) * 1e3;  // bytes per microsecond
    for (int l = 0; l < NL; ++l) {
      const int e_lo = L[l].exp_tp ? 0 : ep_lo;
      const int e_hi = L[l].exp_tp ? E : ep_hi;
      for (int e = e_lo; e < e_hi; ++e) {
        const double p = windows > 0 ? cnt[static_cast<size_t>(l) * E + e] / windows : 0.0;  // P(used in a window)
        const uint64_t b16 = static_cast<uint64_t>(round_up(L[l].blob, 16));
        vram.bid({{mem::ItemKind::Expert, l, e}, b16, p * static_cast<double>(L[l].blob) / link_Bpus, 1.0});
      }
    }
    vram.seal();
    expert_vram_bytes = vram.used();
    n_resident = static_cast<int>(vram.admitted().size());
    std::vector<uint64_t> vptr(static_cast<size_t>(NL) * E, 0), hptr(static_cast<size_t>(NL) * E, 0);
    struct Job {
      int l, e;
      uint64_t off;
    };
    std::vector<Job> jobs;
    uint64_t ram = 0, span_mark = 0;
    for (int l = 0; l < NL; ++l) {
      const int e_lo = L[l].exp_tp ? 0 : ep_lo;
      const int e_hi = L[l].exp_tp ? E : ep_hi;
      for (int e = e_lo; e < e_hi; ++e)
        if (!vram.resident({mem::ItemKind::Expert, l, e})) {
          if (ram - span_mark >= (256ULL << 20)) {
            ram = (ram + 4095ULL) & ~4095ULL;
            span_mark = ram;
          }
          jobs.push_back({l, e, ram});
          ram += static_cast<uint64_t>(round_up(L[l].blob, 16));
        }
    }
    n_ram = static_cast<int>(jobs.size());
    expert_ram_bytes = ram;
    if (cfg.expert_ram_gb >= 0 && static_cast<double>(ram) > cfg.expert_ram_gb * 1e9)
      fail("gpu: {:.2f} GB of experts do not fit the VRAM cache and exceed the RAM share {:.2f} GB (the SSD tier is S5)", ram / 1e9,
           cfg.expert_ram_gb);
    if (cfg.expert_ram_gb < 0 && ram > 0) {
      const auto rp = platform::ram_probe();
      const double avail_gb = static_cast<double>(rp.avail) / 1e9;
      const uint64_t margin_b = static_cast<uint64_t>(platform::ram_margin_gb(avail_gb) * 1e9);
      const uint64_t usable_b = rp.avail > margin_b ? rp.avail - margin_b : 0;
      if (ram > usable_b)
        fail("gpu: S1 static placement needs {:.2f} GB of host RAM for non-resident experts, exceeding available RAM {:.2f} GB "
             "(pass --track-off none to enable the S3/S5 SSD tier, or --expert-ram-gb to override)",
             ram / 1e9, usable_b / 1e9);
    }
    if (expert_vram_bytes) {
      VX_CK_ALLOC(cudaMalloc(reinterpret_cast<void**>(&expert_arena), expert_vram_bytes + 256));
      dev_allocs.push_back(expert_arena);
      dev_bytes += expert_vram_bytes + 256;
    }
    // resident blobs -> VRAM through two pinned bounce buffers
    {
      const size_t bounce = 64ull << 20;
      struct BounceGuard {
        cudaStream_t st = nullptr;
        uint8_t* hb[2] = {nullptr, nullptr};
        cudaEvent_t ev[2] = {nullptr, nullptr};
        ~BounceGuard() {
          if (st) (void)cudaStreamSynchronize(st);
          for (int i = 0; i < 2; ++i) {
            if (ev[i]) (void)cudaEventDestroy(ev[i]);
            if (hb[i]) (void)cudaFreeHost(hb[i]);
          }
        }
      } bg{st};
      for (int i = 0; i < 2; ++i) {
        VX_CK_ALLOC(cudaHostAlloc(reinterpret_cast<void**>(&bg.hb[i]), bounce, cudaHostAllocDefault));
        VX_CK(cudaEventCreate(&bg.ev[i]));
        VX_CK(cudaEventRecord(bg.ev[i], st));
      }
      int cur = 0;
      size_t fill = 0;
      uint64_t dst0 = 0, off = 0;
      auto flush = [&]() {
        if (!fill) return;
        VX_CK(cudaMemcpyAsync(expert_arena + dst0, bg.hb[cur], fill, cudaMemcpyHostToDevice, st));
        VX_CK(cudaEventRecord(bg.ev[cur], st));
        cur ^= 1;
        VX_CK(cudaEventSynchronize(bg.ev[cur]));  // the other buffer is free again
        fill = 0;
      };
      auto pack_expert = [&](const LayerW& w, int e, uint8_t* dst) {
        const uint8_t* g_src = w.exp_tp
            ? (w.gate_host + static_cast<size_t>(e) * w.slab_gu_full + static_cast<size_t>(tp_rank) * w.slab_gu)
            : (w.gate_host + static_cast<size_t>(e) * w.slab_gu);
        const uint8_t* u_src = w.exp_tp
            ? (w.up_host + static_cast<size_t>(e) * w.slab_gu_full + static_cast<size_t>(tp_rank) * w.slab_gu)
            : (w.up_host + static_cast<size_t>(e) * w.slab_gu);
        if (w.lane_from_canon) {
          const int bt = kern::lane::base(static_cast<int>(w.t_gu));
          kern::lane::to_lane_matrix(bt, g_src, dst, w.exp_ff, w.slab_gu / w.exp_ff);
          kern::lane::to_lane_matrix(bt, u_src, dst + w.slab_gu, w.exp_ff, w.slab_gu / w.exp_ff);
        } else {
          std::memcpy(dst, g_src, static_cast<size_t>(w.slab_gu));
          std::memcpy(dst + w.slab_gu, u_src, static_cast<size_t>(w.slab_gu));
        }
        if (w.exp_tp) {
          const uint8_t* d_src = w.down_host + static_cast<size_t>(e) * w.slab_down_full + static_cast<size_t>(tp_rank) * w.down_row;
          uint8_t* d_dst = dst + 2 * w.slab_gu;
          for (int r = 0; r < D.H; ++r)
            std::memcpy(d_dst + static_cast<size_t>(r) * w.down_row,
                        d_src + static_cast<size_t>(r) * w.down_row_full,
                        static_cast<size_t>(w.down_row));
        } else {
          std::memcpy(dst + 2 * w.slab_gu, w.down_host + static_cast<size_t>(e) * w.slab_down, static_cast<size_t>(w.slab_down));
        }
      };
      for (const auto& bd : vram.admitted()) {
        const LayerW& w = L[bd.item.layer];
        const int e = bd.item.id;
        const size_t b16 = static_cast<size_t>(round_up(w.blob, 16));
        if (fill + b16 > bounce) flush();
        if (!fill) dst0 = off;
        pack_expert(w, e, bg.hb[cur] + fill);
        if (b16 > static_cast<size_t>(w.blob))
          std::memset(bg.hb[cur] + fill + w.blob, 0, b16 - static_cast<size_t>(w.blob));
        vptr[static_cast<size_t>(bd.item.layer) * E + e] = reinterpret_cast<uint64_t>(expert_arena + off);
        fill += b16;
        off += static_cast<uint64_t>(b16);
      }
      flush();
      VX_CK(cudaStreamSynchronize(st));
    }
    // pinned RAM pool of the other experts (mapped: the GPU pulls from it directly)
    if (ram) {
      ram_pool_size = static_cast<size_t>(round_up(static_cast<int64_t>(ram) + 4096, 2 << 20));
      ram_pool = host_pool_alloc(ram_pool_size);
      std::atomic<size_t> next{0};
      const int nt = std::max(1, cfg.load_threads);
      std::vector<std::thread> th;
      for (int t = 0; t < nt; ++t)
        th.emplace_back([&, t] {
          if (!load_cpus.empty()) platform::pin_current_thread(load_cpus[static_cast<size_t>(t) % load_cpus.size()]);
          for (;;) {
            const size_t j = next.fetch_add(1);
            if (j >= jobs.size()) break;
            const Job& jb = jobs[j];
            const LayerW& w = L[jb.l];
            uint8_t* d = static_cast<uint8_t*>(ram_pool) + jb.off;
            const uint8_t* g_src = w.exp_tp
                ? (w.gate_host + static_cast<size_t>(jb.e) * w.slab_gu_full + static_cast<size_t>(tp_rank) * w.slab_gu)
                : (w.gate_host + static_cast<size_t>(jb.e) * w.slab_gu);
            const uint8_t* u_src = w.exp_tp
                ? (w.up_host + static_cast<size_t>(jb.e) * w.slab_gu_full + static_cast<size_t>(tp_rank) * w.slab_gu)
                : (w.up_host + static_cast<size_t>(jb.e) * w.slab_gu);
            if (w.lane_from_canon) {
              const int bt = kern::lane::base(static_cast<int>(w.t_gu));
              kern::lane::to_lane_matrix(bt, g_src, d, w.exp_ff, w.slab_gu / w.exp_ff);
              kern::lane::to_lane_matrix(bt, u_src, d + w.slab_gu, w.exp_ff, w.slab_gu / w.exp_ff);
            } else {
              std::memcpy(d, g_src, static_cast<size_t>(w.slab_gu));
              std::memcpy(d + w.slab_gu, u_src, static_cast<size_t>(w.slab_gu));
            }
            if (w.exp_tp) {
              const uint8_t* d_src = w.down_host + static_cast<size_t>(jb.e) * w.slab_down_full + static_cast<size_t>(tp_rank) * w.down_row;
              uint8_t* d_dst = d + 2 * w.slab_gu;
              for (int r = 0; r < D.H; ++r)
                std::memcpy(d_dst + static_cast<size_t>(r) * w.down_row,
                            d_src + static_cast<size_t>(r) * w.down_row_full,
                            static_cast<size_t>(w.down_row));
            } else {
              std::memcpy(d + 2 * w.slab_gu, w.down_host + static_cast<size_t>(jb.e) * w.slab_down, static_cast<size_t>(w.slab_down));
            }
          }
        });
      for (auto& t : th) t.join();
#if defined(VX_ENABLE_TEST_HOOKS)
      const int test_fail_reg = std::getenv("VX_TEST_FAIL_HOST_REG") ? std::atoi(std::getenv("VX_TEST_FAIL_HOST_REG")) : 0;
#else
      constexpr int test_fail_reg = 0;
#endif
      cudaError_t reg_err = test_fail_reg > 0
                                ? cudaErrorMemoryAllocation
                                : cudaHostRegister(ram_pool, ram_pool_size, cudaHostRegisterMapped | cudaHostRegisterPortable);
      if (reg_err == cudaSuccess) {
        reg_err = cudaHostGetDevicePointer(reinterpret_cast<void**>(&ram_pool_dev), ram_pool, 0);
        if (reg_err == cudaSuccess) {
          ram_registered = true;
          for (const auto& jb : jobs)
            hptr[static_cast<size_t>(jb.l) * E + jb.e] = reinterpret_cast<uint64_t>(ram_pool_dev + jb.off);
        } else {
          (void)cudaGetLastError();
          (void)cudaHostUnregister(ram_pool);
        }
      }
      if (reg_err != cudaSuccess) {
        (void)cudaGetLastError();
        size_t q0 = 0;
        uint64_t span_off = 0;
        cudaError_t span_err = cudaSuccess;
        while (q0 < jobs.size()) {
          size_t q1 = q0 + 1;
          while (q1 < jobs.size() && ((jobs[q1].off & 4095ULL) != 0 || (jobs[q1].off - span_off) < (256ULL << 20))) ++q1;
          const uint64_t next_off = q1 < jobs.size() ? jobs[q1].off : static_cast<uint64_t>(ram_pool_size);
          const size_t span_len = static_cast<size_t>(next_off - span_off);
          span_err = test_fail_reg >= 2
                         ? cudaErrorMemoryAllocation
                         : cudaHostRegister(static_cast<uint8_t*>(ram_pool) + span_off, span_len,
                                            cudaHostRegisterMapped | cudaHostRegisterPortable);
          if (span_err != cudaSuccess) {
            (void)cudaGetLastError();
            break;
          }
          ram_reg_spans.push_back({span_off, span_len});
          uint8_t* span_dev = nullptr;
          span_err = cudaHostGetDevicePointer(reinterpret_cast<void**>(&span_dev), static_cast<uint8_t*>(ram_pool) + span_off, 0);
          if (span_err != cudaSuccess) {
            (void)cudaGetLastError();
            break;
          }
          if (!ram_pool_dev) ram_pool_dev = span_dev;
          for (size_t q = q0; q < q1; ++q) {
            const Job& jb = jobs[q];
            hptr[static_cast<size_t>(jb.l) * E + jb.e] = reinterpret_cast<uint64_t>(span_dev + (jb.off - span_off));
          }
          span_off = next_off;
          q0 = q1;
        }
        if (span_err != cudaSuccess) {
          for (const auto& [off_s, _] : ram_reg_spans) cudaHostUnregister(static_cast<uint8_t*>(ram_pool) + off_s);
          ram_reg_spans.clear();
          fail("gpu: cudaHostRegister of S1 RAM expert pool failed (full {:.2f} GB and 256 MB spans, {}): check OS locked-memory limit (ulimit -l / RLIMIT_MEMLOCK) or reduce --expert-ram-gb",
               static_cast<double>(ram_pool_size) / 1e9, cudaGetErrorString(span_err));
        }
        place_note += std::format("registered in {} spans (~256 MB); ", ram_reg_spans.size());
      }
    }
    d_vram_ptr = dalloc<uint64_t>(vptr.size(), &buf_bytes);
    d_host_ptr = dalloc<uint64_t>(hptr.size(), &buf_bytes);
    VX_CK(cudaMemcpy(d_vram_ptr, vptr.data(), vptr.size() * 8, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_host_ptr, hptr.data(), hptr.size() * 8, cudaMemcpyHostToDevice));
    place_note += std::format("static market: {} bids, {} admitted, rent {:.3g} us/B", vram.bids(), n_resident, vram.rent());
  }

  // ---- registry choice ----------------------------------------------------------------------------------------------
  // need(): the op must have an entry the mode allows (the engine refuses to capture otherwise). pick(): an optional
  // fused form (the dense track's gemv_inject / gemv_combine / hc_down_norm + hc_up_mix), used when the mode allows it.
  // Both record what a graph runs for the load report's "registry use" line.
  // A window above kGemvRows rows runs the GEMV family per 8-row chunk and every other kernel per row or cell, so
  // a row's arithmetic is that of the 8-row bucket: the registry is asked for that bucket's entry (the grade of R > 8
  // buckets is the 8-row bucket's, carried by the bitwise invariance test over R 16 / 24 / 32 / 40).
  static int sel_rows(int R) { return R > kGemvRows ? kGemvRows : R; }
  const Entry* need(const char* op, uint32_t fmt, int R0) const {
    const int R = sel_rows(R0);
    const Selection eff_sel = (cfg.kv_auto_selected && (fmt & kKvTag) == kKvTag)
                                  ? effective_selection_for_kv(cfg)
                                  : cfg.sel;
    const Entry* e = reg.find(op, fmt, R, cfg.card, eff_sel);
    if (!e) {
      const Entry* any = reg.find(op, fmt, R, cfg.card, Selection{Mode::Default, {}, true, {}});
      fail("gpu: no registry entry for {} {} R={} on {} in this mode{}", op, format_name(fmt), R,
           cfg.card.label(),
           !any ? "" : any->grade(R) == Precision::Unverified ? " (the entry is Unverified: run the reference check with --verify)"
                                                              : " (the entry is Lossy; see --mode / --opt-in)");
    }
    used[{op, e->impl, fmt}][R0] = e->grade(R);
    if (e->kcheck_compat && e->grade(R) == Precision::Unverified) compat_used.emplace(op, fmt);
    return e;
  }
  const Entry* pick(const char* op, uint32_t fmt, int R0) const {
    const int R = sel_rows(R0);
    const Selection eff_sel = (cfg.kv_auto_selected && (fmt & kKvTag) == kKvTag)
                                  ? effective_selection_for_kv(cfg)
                                  : cfg.sel;
    const Entry* e = reg.find(op, fmt, R, cfg.card, eff_sel);
    if (e) {
      used[{op, e->impl, fmt}][R0] = e->grade(R);
      if (e->kcheck_compat && e->grade(R) == Precision::Unverified) compat_used.emplace(op, fmt);
    }
    return e;
  }
  // Batch invariance on fused paths: a fused form changes the arithmetic of a row (the HC norm folded into the down GEMV), so it is
  // used only when the mode allows it in every R bucket of the graphs - otherwise a row's bits would depend on the
  // bucket (e.g. offering hc_down_norm / hc_up_mix for R 1-2 only would break N=1 vs N>=3 invariance).
  const Entry* pick_all(const char* op, uint32_t fmt, int R) const {
    const Selection eff_sel = (cfg.kv_auto_selected && (fmt & kKvTag) == kKvTag)
                                  ? effective_selection_for_kv(cfg)
                                  : cfg.sel;
    for (int b : buckets)
      if (!reg.find(op, fmt, sel_rows(b), cfg.card, eff_sel)) return nullptr;
    return pick(op, fmt, R);
  }
  void ck() { VX_CK(cudaGetLastError()); }
  dim3 grid_h(int R) const { return dim3(static_cast<unsigned>((D.H + 255) / 256), static_cast<unsigned>(R)); }

  // ---- GEMV and HC through the registry --------------------------------------------------------------------------
  // Segments of one launch: consecutive segments with the same format and input width (at most kMaxGemvSeg).
  GemvArgs gemv_args(const std::vector<Seg>& segs, size_t& i, const float* x, int ldx, int R) const {
    GemvArgs a{};
    a.nseg = 0;
    a.ncols = segs[i].w->ncols;
    const uint32_t t = segs[i].w->type;
    while (i < segs.size() && a.nseg < kern::kMaxGemvSeg && segs[i].w->type == t && segs[i].w->ncols == a.ncols) {
      GemvSeg& g = a.seg[a.nseg++];
      g.w = segs[i].w->d;
      g.row_bytes = segs[i].w->row_bytes;
      g.rows = segs[i].w->nrows;
      g.y = segs[i].y;
      g.ldy = segs[i].ldy;
      g.epi = segs[i].epi;
      a.total_rows += g.rows;
      ++i;
    }
    a.x = x;
    a.ldx = ldx;
    a.hdr = d_hdr;
    a.rows = R;
    return a;
  }
  // Fused output stages of the dense track (the caller checked fusable()): Inject = hyper += y * inj (S1 inject_kernel
  // arithmetic), Combine = the routed + shared sum into hyper (S1 moe_combine_kernel arithmetic).
  enum class Fuse { None, Inject, Combine };
  using GemvLaunch = void (*)(int, const GemvArgs&, int, cudaStream_t);
  // The GEMV family keeps at most kGemvRows row accumulators, so a window above 8 rows launches it once per 8-row
  // chunk: the chunk's header (n_rows clamped to the chunk, written by fill_inputs) and its rows' pointers. The lane
  // partition depends only on (format, width), so each row gets identical bits across all R <= 8 buckets. f(r0, rows, hdr).
  template <class F>
  void per_chunk(int R, F&& f) {
    if (R <= kGemvRows) return f(0, R, static_cast<const exec::WindowHeader*>(d_hdr));
    for (int c = 0; c * kGemvRows < R; ++c)
      f(c * kGemvRows, std::min(kGemvRows, R - c * kGemvRows), static_cast<const exec::WindowHeader*>(d_chunk_hdr + c));
  }
  int fast_fp32_math_flag() const noexcept {
    return (cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance && kern::fast_fp32_math_env_on()) ? 1 : 0;
  }
  void prepare_tc2_dispatch() {
    VX_CK(cudaSetDevice(cfg.device));
    kern::set_fast_fp32_math_device(fast_fp32_math_flag() != 0);
    if (cfg.sel.mode != Mode::Default || cfg.sel.require_batch_invariance) return;
    uint32_t fmt_mask = 0;
    for (const auto& item : dense_list) {
      const int fi = dense::tc2_fmt_idx(static_cast<int>(item.second->type));
      if (fi >= 0) fmt_mask |= (1u << static_cast<unsigned>(fi));
    }
    dense::tc2_maybe_autotune(st, &reg, &cfg.card, fmt_mask ? fmt_mask : 1u);
    if (cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance) {
      if (dense::tc2x::tx_on() || dense::tc2x::l2_txq_on()) dense::tc2x::tx_init_device();
      dense::p15::init_device();
      dense::hc_tc::init_device();
    }
    for (const auto& item : dense_list) {
      const W& w = *item.second;
      if (dense::tc2_fmt_idx(static_cast<int>(w.type)) < 0) continue;
      for (int b : {2, 4, 8, 16}) {
        const int R = b;
        GemvArgs a{};
        a.ncols = w.ncols; a.total_rows = w.nrows; a.rows = R; a.nseg = 1;
        a.seg[0].rows = w.nrows; a.seg[0].row_bytes = w.row_bytes;
        if (b == 16) {
          dense::tc2_16816::prepare_ep<dense::EpStore>(static_cast<int>(w.type), a, 16, st);
          dense::tc2_16816::prepare_ep<dense::EpInject>(static_cast<int>(w.type), a, 16, st);
#if defined(CX_ARCH_PACK_AMPERE)
          if (w.ncols <= 1024 && w.nrows == D.H)
            dense::tc2_16816::prepare_ep<dense::EpCombine>(static_cast<int>(w.type), a, 16, st);
#endif
          continue;
        }
#if defined(CX_ARCH_PACK_AMPERE)
        if (w.ncols <= 1024 && w.nrows == D.H)
          dense::tc2_16816::prepare_ep<dense::EpCombine>(static_cast<int>(w.type), a, R, st);
#endif
        if (const Entry* e = pick("gemv", w.type, b); e && e->impl == dense::kTc2Impl)
          dense::prepare_tc2_dispatch<dense::EpStore>(static_cast<int>(w.type), a, R, st);
        if (const Entry* e = pick("gemv_inject", w.type, b); e && e->impl == dense::kTc2Impl)
          dense::prepare_tc2_dispatch<dense::EpInject>(static_cast<int>(w.type), a, R, st);
      }
    }
  }
  static size_t pf_dense_smem_bytes(uint32_t type, int M) {
    auto smem_t = [M]<int T>() -> size_t {
      if constexpr (!kern::PfFmt<T>::has_min) {
        if (M <= kern::kPfSkMaxM) return std::max(kern::PfStage<T>::SMEM, kern::kPfSkRedBytes);
      }
      return kern::PfStage<T>::SMEM;
    };
    switch (type) {
#define VX_PF_SMEM_CASE(T) case T: return smem_t.template operator()<T>();
      VX_PF_SMEM_CASE(T_F32) VX_PF_SMEM_CASE(T_F16) VX_PF_SMEM_CASE(T_BF16) VX_PF_SMEM_CASE(T_Q4_0) VX_PF_SMEM_CASE(T_Q4_1)
      VX_PF_SMEM_CASE(T_Q5_0) VX_PF_SMEM_CASE(T_Q5_1) VX_PF_SMEM_CASE(T_Q8_0) VX_PF_SMEM_CASE(T_Q8_1)
      VX_PF_SMEM_CASE(T_IQ4_NL) VX_PF_SMEM_CASE(T_Q2_0) VX_PF_SMEM_CASE(T_GGML_NVFP4) VX_PF_SMEM_CASE(T_Q1_0)
      VX_PF_SMEM_CASE(T_Q2_K) VX_PF_SMEM_CASE(T_Q3_K) VX_PF_SMEM_CASE(T_Q4_K) VX_PF_SMEM_CASE(T_Q5_K)
      VX_PF_SMEM_CASE(T_Q6_K) VX_PF_SMEM_CASE(T_Q8_K)
      VX_PF_SMEM_CASE(T_IQ1_S) VX_PF_SMEM_CASE(T_IQ1_M) VX_PF_SMEM_CASE(T_IQ2_XXS) VX_PF_SMEM_CASE(T_IQ2_XS)
      VX_PF_SMEM_CASE(T_IQ2_S) VX_PF_SMEM_CASE(T_IQ3_XXS) VX_PF_SMEM_CASE(T_IQ3_S) VX_PF_SMEM_CASE(T_IQ4_XS)
      VX_PF_SMEM_CASE(T_TQ1_0) VX_PF_SMEM_CASE(T_TQ2_0) VX_PF_SMEM_CASE(T_MXFP4) VX_PF_SMEM_CASE(T_NVFP4)
      VX_PF_SMEM_CASE(T_NVFP3)
#undef VX_PF_SMEM_CASE
      case T_FITQ_T2: case T_FITQ_T2P5: case T_FITQ_T3: case T_FITQ_T3P5: case T_FITQ_T4: case T_FITQ_T5:
        return 0;
      default: return std::numeric_limits<size_t>::max();
    }
  }

  PfRPrep& pf_r_prep_for(cudaStream_t s) {
    if (tp_sh_st && s == tp_sh_st) return pf_r_prep[2];
    if (pf_r_sh_st && s == pf_r_sh_st) return pf_r_prep[1];
    return pf_r_prep[0];
  }

  static int pf_r_min_rows() {
    static const int v = [] {
      const char* e = std::getenv("VX_PF_R_MIN");
      // Keep fast tc2_16816 for R=9..16; switch to single-read HMMA Tensor Core GEMM for R>=17 (C4..C16 DFlash2 verify).
      return (e && *e) ? std::max(1, std::atoi(e)) : 17;
    }();
    return v;
  }

  bool can_pf_dense_r_gemm(uint32_t t, int ncols, int nrows, int R, cudaStream_t /*s*/) const {
    if (!pf_r_gemm_on || R < pf_r_min_rows() || R > pf_r_max_rows) return false;
    if ((t == T_F32 && (cfg.sel.mode != Mode::Default || cfg.sel.require_batch_invariance)) ||
        ncols <= 0 || ncols > pf_r_kmax || (ncols % 32) != 0 || nrows < 32)
      return false;
    if (!reg.find("pf_gemm_hilo", t, 2048, cfg.card, cfg.sel)) return false;
    const auto info = ggml_type_info(t);
    if (!info || info->block_elems <= 0 || (ncols % static_cast<int>(info->block_elems)) != 0) return false;
    const size_t smem = pf_dense_smem_bytes(t, nrows);
    if (smem == std::numeric_limits<size_t>::max()) return false;
    return true;
  }

  bool try_gemv_pf_r_seg(const W& w, const float* x, int ldx, int R, float* y, int ldy, int epi, cudaStream_t s,
                         PfRPrep& pb, int& prepared_k) const {
    if (!can_pf_dense_r_gemm(w.type, w.ncols, w.nrows, R, s) || !pb.h) return false;
    const bool auto_pf_hi = pf_host::pf_hi_auto_default(cfg.card.cc_major, cfg.card.cc_minor, cfg.sel);
    const int use_hilo = (cfg.sel.has_opt_in("pf_hi") || auto_pf_hi) ? 0 : 1;
#if defined(CX_ARCH_PACK_AMPERE)
    // Device-global ampere_pf_imma_dense scratch/cache belongs exclusively to the primary engine stream `st`.
    // Side streams (tp_sh_st / pf_r_sh_st running parallel shared-expert GEMMs) stay on their own isolated `pb` (`pf_r_prep[1..2]`).
    const bool primary_stream = (s == st) && (!tp_sh_st || s != tp_sh_st) && (!pf_r_sh_st || s != pf_r_sh_st);
    if (primary_stream && use_hilo == 0 && (w.type == T_Q8_0 || w.type == T_BF16 || w.type == T_F16)) {
      if (prepared_k != -2 - w.ncols) {
        vx::arch::ampere_pf_imma_dense::invalidate_x_cache(cfg.device);
      }
      kern::PfGemmArgs da{};
      da.w = w.d;
      da.row_bytes = w.row_bytes;
      da.M = w.nrows;
      da.K = w.ncols;
      da.raw_x = x;
      da.raw_ldx = ldx;
      da.n_tok = R;
      da.mode = kern::PF_OUT_STORE;
      da.y = y;
      da.ldy = ldy;
      da.epi = epi;
      da.flags = pb.flags;
      da.hilo = 0;
      const int cc_num = cfg.card.cc_major * 10 + cfg.card.cc_minor;
      if (vx::arch::ampere_pf_imma_dense::try_launch_dense(w.type, da, s, cc_num, false)) {
        prepared_k = -2 - w.ncols;
        if (const Entry* pe = reg.find("pf_gemm_hilo", w.type, 2048, cfg.card, cfg.sel)) {
          used[{"pf_gemm_hilo", pe->impl, w.type}][R] = pe->grade(2048);
        }
        return true;
      }
    }
#endif
    if (prepared_k != w.ncols) {
      kern::pf_prep_x_kernel<<<static_cast<unsigned>(R), 256, 0, s>>>(
          x, static_cast<int64_t>(ldx), w.ncols, R, pb.h, pb.l, pb.s, pb.sum);
      VX_CK(cudaGetLastError());
      prepared_k = w.ncols;
    }
    kern::PfGemmArgs a{};
    a.w = w.d;
    a.row_bytes = w.row_bytes;
    a.M = w.nrows;
    a.K = w.ncols;
    a.raw_x = (w.type == T_F32) ? x : nullptr;
    a.raw_ldx = ldx;
    a.xh = pb.h;
    a.xl = pb.l;
    a.xs = pb.s;
    a.xsum = pb.sum;
    a.n_tok = R;
    a.mode = kern::PF_OUT_STORE;
    a.y = y;
    a.ldy = ldy;
    a.epi = epi;
    a.flags = pb.flags;
    a.hilo = use_hilo;
    bool f32_tc_ok = false;
    if (w.type == T_F32) {
      const char* s_tc = std::getenv("VX_PF_F32_TC");
      const bool env_tc = s_tc && *s_tc && std::atoi(s_tc) != 0;
      const bool dis_tc = cfg.sel.has_disable("pf_f32_tc");
      const Entry* pe_f32 = reg.find("pf_gemm_hilo", T_F32, 2048, cfg.card, cfg.sel);
      f32_tc_ok = env_tc && !dis_tc && cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance &&
                  pe_f32 && pe_f32->impl == "tc22";
      a.exact_f32 = f32_tc_ok ? 0 : 1;
    }
    const dim3 grid(static_cast<unsigned>((w.nrows + kern::kPfRows - 1) / kern::kPfRows),
                    static_cast<unsigned>((R + kern::kPfTok - 1) / kern::kPfTok));
    pf_launch(w.type, a, grid, s);
    if (w.type == T_F32) {
      const char* impl_used = f32_tc_ok ? "tc22" : "s1";
      Precision gr = f32_tc_ok ? Precision::Unverified : Precision::Exact;
      for (const Entry& e_it : reg.entries()) {
        if (e_it.op == "pf_gemm_hilo" && e_it.impl == impl_used && e_it.format == T_F32) {
          gr = e_it.grade(2048);
          break;
        }
      }
      used[{"pf_gemm_hilo", impl_used, T_F32}][R] = gr;
    } else if (const Entry* pe = reg.find("pf_gemm_hilo", w.type, 2048, cfg.card, cfg.sel)) {
      used[{"pf_gemm_hilo", pe->impl, w.type}][R] = pe->grade(2048);
    }
    return true;
  }

  void gemv(const std::vector<Seg>& segs_in, const float* x, int ldx, int R, Fuse fuse = Fuse::None) {
    bool defer_epi = false;
    if (!lora_slots.empty() && fuse == Fuse::None) {
      for (const auto& sg : segs_in) {
        if (sg.w && sg.w->lora_slot >= 0 && sg.epi != EPI_NONE) { defer_epi = true; break; }
      }
    }
    std::vector<Seg> segs_buf;
    const std::vector<Seg>& segs = [&]() -> const std::vector<Seg>& {
      if (!defer_epi) return segs_in;
      segs_buf = segs_in;
      for (auto& sg : segs_buf) {
        if (sg.w && sg.w->lora_slot >= 0 && sg.epi != EPI_NONE) sg.epi = EPI_NONE;
      }
      return segs_buf;
    }();
    PfRPrep& pb = pf_r_prep_for(st);
    int prepared_k = -1;
    size_t i = 0;
    while (i < segs.size()) {
      if (fuse == Fuse::None && R > kGemvRows &&
          try_gemv_pf_r_seg(*segs[i].w, x, ldx, R, segs[i].y, segs[i].ldy, segs[i].epi, st, pb, prepared_k)) {
        ++i;
        continue;
      }
      const int t = static_cast<int>(segs[i].w->type);
      const GemvArgs a0 = gemv_args(segs, i, x, ldx, R);
      const bool disable_dp4a = cfg.sel.mode != Mode::Default || cfg.sel.require_batch_invariance;
      dense::ScopedSm61Dp4aDisable sm61_guard(disable_dp4a);
      kern::fitq_k::ScopedDenseDp4aDisable fitq_dp4a_guard(disable_dp4a);
      const Entry* e = fuse == Fuse::None ? need("gemv", static_cast<uint32_t>(t), R)
                           : fuse == Fuse::Inject ? pick("gemv_inject", static_cast<uint32_t>(t), R) : nullptr;
      if (R >= 9 && R <= 16 && cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance) {
        GemvArgs a = a0;
        a.hdr = static_cast<const exec::WindowHeader*>(d_hdr);
        a.rows = R;
        if (fuse == Fuse::None) {
          if (dense::hc_tc::try_launch_f16_or_q8_tc(t, a, R, st) ||
              dense::tc2_16816::try_launch_r16(t, a, R, dense::EpStore{}, st) ||
              (R == 16 && dense::tc2x::tx_dispatch(t, a, 16, dense::EpStore{}, st))) {
            ck();
            continue;
          }
        } else if (fuse == Fuse::Inject) {
          if (dense::tc2_16816::try_launch_r16(t, a, R, dense::EpInject{hyper, inj, D.H, D.HCH, D.HC}, st)) {
            ck();
            continue;
          }
        }
      }
      static const bool gemv_t16_on = [] {
        const char* env = std::getenv("VX_GEMV_T16");
        return env && *env && std::atoi(env) != 0;
      }();
      const bool sm61_dp4a_active = (cfg.card.cc_major == 6) && (dense::gemv2_sm61_dp4a_flag() != 0);
      if (gemv_t16_on && !sm61_dp4a_active && R == 16 && dense::gemv2_t16_supported(t, a0.ncols) &&
          (fuse != Fuse::None || (e && e->impl == "dense2"))) {
        GemvArgs a = a0;
        a.hdr = static_cast<const exec::WindowHeader*>(d_hdr);
        a.rows = 16;
        if (fuse == Fuse::Inject) {
          dense::launch_gemv2_t16_ep(t, a, dense::EpInject{hyper, inj, D.H, D.HCH, D.HC}, st);
        } else if (fuse == Fuse::Combine) {
          dense::launch_gemv2_t16_ep(
              t, a, dense::EpCombine{hyper, inj, dbuf, wts, sg, D.H, D.HCH, D.HC, D.n_used}, st);
        } else {
          dense::launch_gemv2_t16(t, a, st);
        }
        ck();
        continue;
      }
      per_chunk(R, [&](int r0, int rc, const exec::WindowHeader* h) {
        GemvArgs a = a0;
        a.x = a0.x + static_cast<int64_t>(r0) * a0.ldx;
        for (int s = 0; s < a.nseg; ++s) a.seg[s].y = a0.seg[s].y + static_cast<int64_t>(r0) * a0.seg[s].ldy;
        a.hdr = h;
        a.rows = rc;
        const int64_t q = r0;
        if (fuse == Fuse::Inject) {
          const dense::EpInject ep{hyper + q * D.HCH, inj + q * D.HC, D.H, D.HCH, D.HC};
          if (e && e->impl == dense::kTc2Impl) dense::launch_tc2_dispatch_ep(t, a, rc, ep, st);
          else dense::launch_gemv2_ep(t, a, rc, ep, st);
        } else if (fuse == Fuse::Combine) {
          dense::launch_gemv2_ep(t, a, rc,
                                 dense::EpCombine{hyper + q * D.HCH, inj + q * D.HC, dbuf + q * D.n_used * D.H, wts + q * D.n_used, sg + q, D.H,
                                                  D.HCH, D.HC, D.n_used},
                                 st);
        } else {
          if (cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance &&
              (dense::hc_tc::try_launch_f16_or_q8_tc(t, a, rc, st) ||
               dense::p15::l1x_try_launch(t, a, rc, st))) {
            ck();
            return;
          }
          // a family's launcher serves the shapes it supports; the dense track's gemv2 has none for some (format, width)
          // pairs, which keep S1's kernel (the same shape always takes the same kernel, so a row's bits do not depend on R)
          const bool own = e->launcher && !(e->impl == "dense2" && !dense::gemv2_supported(t, a.ncols));
          if (own) reinterpret_cast<GemvLaunch>(e->launcher)(t, a, rc, st);
          else launch_gemv(t, a, st);
        }
        ck();
      });
    }
    if (!lora_slots.empty() && fuse == Fuse::None) {
      for (const auto& sg : segs_in) {
        if (sg.w && sg.w->lora_slot >= 0) {
          apply_lora_on_stream(sg.w->lora_slot, x, ldx, sg.y, sg.ldy, R, st);
          if (sg.epi != EPI_NONE) {
            apply_deferred_epi_on_stream(d_hdr, sg.y, sg.w->nrows, sg.ldy, R, sg.epi, st);
          }
        }
      }
    }
  }
  bool fusable(Fuse f, const W& w, int R) const {
    if (w.lora_slot >= 0) return false;
    if (R > kGemvRows && can_pf_dense_r_gemm(w.type, w.ncols, w.nrows, R, nullptr)) return false;
    if (D.HC != dense::kEpHC || !dense::gemv2_supported(static_cast<int>(w.type), w.ncols)) return false;
    if (f == Fuse::Combine && D.n_used > dense::kEpMaxUsed) return false;
    return pick_all(f == Fuse::Inject ? "gemv_inject" : "gemv_combine", w.type, R) != nullptr;
  }

  // Whether hc_mix() takes the dense track's fused path for these weights (then mw is not written). Tracks that read mw
  // ask this (S3's online mean gates). Down / up of one format (BF16; Q8_0 under hc_q8 or in the UD file), the inject's may
  // differ (Q8_0 + BF16 / F32): the dense track's format-dispatched forms. A format
  // the registry has no graded fused entry for takes the S1 chain (norm + gemv + mix) in every bucket (pick_all).
  bool s1_hc_prenormed = false;
  int s1_hc_ss4_bank = 0;
  bool s1_ffn_ss4_cleared = false;
  bool r5_hc_done = false;          // previous R5 MoE mega-kernel already executed next HcAttn (or HcOut)
  bool r5_hc_rv_ready = false;      // previous R5 GDN/QSA mega-kernel already wrote normed + g_r5_rv + g_r5_hc_xq/xd
  bool r5_hc_ffn_deferred = false;  // Step::HcFfn deferred into Step::Moe R5 mega-kernel
  void r5_reset_hc_state() {
    r5_hc_done = false;
    r5_hc_rv_ready = false;
    r5_hc_ffn_deferred = false;
  }
#if defined(CX_ARCH_PACK_AMPERE)
  vx::arch::ampere::r5::R5HcDesc r5_make_hc_desc(const HcW& h) const {
    vx::arch::ampere::r5::R5HcDesc d{};
    d.wdn_q8s = h.down.d;
    d.wup_q8s = h.up.d;
    d.winj = h.has_inject ? h.inject.d : nullptr;
    d.norm = h.norm;
    d.inj_rb = h.has_inject ? h.inject.row_bytes : 0;
    d.inj_type = h.has_inject ? static_cast<int>(h.inject.type) : T_F16;
    d.has_inject = h.has_inject ? 1 : 0;
    return d;
  }
  bool r5_moe_mega_eligible(int l, int R, const uint64_t* vram_ptr) const {
    using namespace vx::arch::ampere::r5;
    if (R != 1 || !lora_slots.empty() || tp_dense_active || tp_ep_moe_fn || !vram_ptr || !r5_moe_mega_on() ||
        cfg.sel.mode != Mode::Default || cfg.sel.require_batch_invariance ||
        !device_coop_supported() || !hc3_sc[0].groups || !hc3_sc[0].xq || !hc3_sc[0].hq || !hc3_sc[0].gate ||
        !pick("hc3_expert", kAnyFormat, 1))
      return false;
    const LayerW& w = L[static_cast<size_t>(l)];
    if (w.exp_tp || !hc_q8s_will_run(w.hc_ffn)) return false;
    const int ff = (w.exp_ff > 0) ? w.exp_ff : D.ff;
    const int fs = w.gate_sh.nrows;
    if ((D.H != 2048 && D.H != 2560) || D.HC != 4 || (D.n_used != 8 && D.n_used != 10) ||
        D.n_expert <= 0 || D.n_expert > 512 || (D.n_expert % 4) != 0 ||
        ff <= 0 || (ff % 128) != 0 || ff > 640 || fs <= 0 || (fs % 32) != 0)
      return false;
    if (w.router.type != T_BF16 || w.router.ncols != D.H || w.router.nrows != D.n_expert ||
        w.shg.type != T_F32 || w.shg.ncols != D.H || w.shg.nrows != 1 ||
        (reinterpret_cast<uintptr_t>(w.shg.d) & 15u) != 0u ||
        w.gate_sh.type != T_Q8_0 || w.up_sh.type != T_Q8_0 || w.down_sh.type != T_Q8_0 ||
        w.gate_sh.ncols != D.H || w.up_sh.ncols != D.H || w.up_sh.nrows != fs ||
        w.gate_sh.row_bytes != w.up_sh.row_bytes || w.down_sh.nrows != D.H || w.down_sh.ncols != fs)
      return false;
    return is_fitq_type_r5(static_cast<int>(w.t_gu)) && is_fitq_type_r5(static_cast<int>(w.t_down));
  }
  bool try_launch_r5_moe_mega(int l, int R, bool timed, const uint64_t* vram_ptr, cudaStream_t s) {
    using namespace vx::arch::ampere::r5;
    if (!r5_hc_ffn_deferred) return false;
    r5_hc_ffn_deferred = false;
    const LayerW& w = L[static_cast<size_t>(l)];
    if (!r5_moe_mega_eligible(l, R, vram_ptr)) {
      hc_mix(w.hc_ffn, R, tp_sync_ffn_hc(l));
      return false;
    }
    Dims de = D;
    if (w.exp_ff > 0) de.ff = w.exp_ff;
    const HcW* nh = next_hc_after_moe(l);
    const bool can_next = (nh != nullptr) && hc_q8s_will_run(*nh) && nh->norm != nullptr;
    R5MoeMegaParams mp{};
    mp.hdr = d_hdr;
    mp.D = de;
    mp.layer = l;
    mp.slot = dense::tc2_slot(s);
    mp.pre_ss = r5_hc_rv_ready ? 1 : 0;
    mp.run_next_hc = can_next ? 1 : 0;
    mp.has_next_nw = can_next ? 1 : 0;
    mp.bump_windows = 1;
    mp.legacy_ss4 = (!r5_hc_rv_ready && s1_hc_prenormed)
                        ? (s1_hc_ss4_bank == 1 ? dense::p15::hc_q8s_ffn_ss4_ptr(mp.slot)
                                               : dense::p15::hc_q8s_ss4_ptr(mp.slot))
                        : nullptr;
    if (mp.legacy_ss4) mp.pre_ss = 1;
    mp.hc_ffn = r5_make_hc_desc(w.hc_ffn);
    if (can_next) mp.hc_next = r5_make_hc_desc(*nh);
    mp.w_router = w.router.d;
    mp.rb_router = w.router.row_bytes;
    mp.w_shg = reinterpret_cast<const float*>(w.shg.d);
    mp.w_gate_sh = w.gate_sh.d;
    mp.w_up_sh = w.up_sh.d;
    mp.rb_sh_gu = w.gate_sh.row_bytes;
    mp.w_down_sh = w.down_sh.d;
    mp.rb_sh_dn = w.down_sh.row_bytes;
    mp.fs = w.gate_sh.nrows;
    mp.d_vram_ptr = vram_ptr;
    mp.up_off = w.slab_gu;
    mp.down_off = 2 * w.slab_gu;
    mp.gu_row = w.slab_gu / de.ff;
    mp.down_row = w.down_row;
    mp.hyper = hyper;
    mp.hyp4s = normed;
    mp.t320 = t320;
    mp.inj = inj;
    mp.mixed = mixed;
    mp.rlog = rlog;
    mp.shl = shl;
    mp.chosen = chosen;
    mp.wts = wts;
    mp.sg = sg;
    mp.cell_ptr = cell_ptr;
    mp.stats = stats;
    mp.xq = reinterpret_cast<kern::fitq_k::FitqAct128*>(hc3_sc[0].xq);
    mp.hbuf_entries = hc3_sc[0].gate;
    mp.hq = reinterpret_cast<kern::fitq_k::FitqAct128*>(hc3_sc[0].hq);
    mp.dbuf = dbuf;
    mp.hs = hs;
    mp.ds = ds;

    const int s0 = stamp_base(l);
    stamp(timed, s0 + 2);
    stamp(timed, s0 + 3);
    if (try_launch_moe_nexthc_r1_mega(static_cast<int>(w.t_gu), static_cast<int>(w.t_down), mp, s, n_ram == 0,
                                      n_ram == 0 ? 75 : -1)) {
      ck();
      hc3_active = true;
      r5_hc_rv_ready = false;
      s1_hc_prenormed = false;
      s1_hc_ss4_bank = 0;
      s1_ffn_ss4_cleared = false;
      r5_hc_done = can_next;
      stamp(timed, s0 + 4);
      return true;
    }
    // Fail-safe fallback: run deferred HcFfn before falling back to standard MoE.
    hc_mix(w.hc_ffn, R, tp_sync_ffn_hc(l));
    return false;
  }
#endif
  static bool hc_ss4_fuse_on() {
    static const bool on = [] {
      const char* e = std::getenv("VX_HC_SS4_FUSE");
#if defined(CX_ARCH_PACK_AMPERE)
      return !(e && e[0] == '0');
#else
      return e && *e && std::atoi(e) != 0;
#endif
    }();
    return on;
  }
  static bool hc_out_ss4_on() {
    static const bool on = [] {
      const char* e = std::getenv("VX_HC_OUT_SS4");
      // Opt-in only: A100 SXM4 ablation showed atomicAdd serialization in EpInjectSs4
      // costs more than the separate hc_ss4_hyp4s launch (+6.4 tok/s at R=1 with default OFF).
      return e && *e && std::atoi(e) != 0;
    }();
    return on;
  }
  static bool moe_shared_par_on() {
    static const bool on = [] {
      const char* e = std::getenv("VX_MOE_SHARED_PAR");
#if defined(CX_ARCH_PACK_AMPERE)
      return !(e && e[0] == '0');
#else
      return e && *e && std::atoi(e) != 0;
#endif
    }();
    return on;
  }
  bool can_par_shared(int R) const {
    return tp_sh_st != nullptr && !tp_dense_active && moe_shared_par_on() && R >= 1 && R <= 128;
  }
  bool hc_q8s_will_run(const HcW& h) const {
    if (tp_dense_active && tp_shard_hc) return false;
    if (h.down.lora_slot >= 0 || h.up.lora_slot >= 0 || (h.has_inject && h.inject.lora_slot >= 0)) return false;
    return h.down.hc_q8s && h.up.hc_q8s && h.norm &&
           dense::p15::hc_q8s_supported(h.down.ncols, h.down.nrows, h.up.ncols, h.up.nrows, D.H, D.HC,
                                        h.has_inject, static_cast<int>(h.inject.type), h.inject.ncols, h.inject.nrows);
  }
  bool hc_tc_will_run(const HcW& h, int R) const {
    if (tp_dense_active && tp_shard_hc) return false;
    if (cfg.sel.mode != Mode::Default || cfg.sel.require_batch_invariance) return false;
    if (!dense::hc_tc::hc_tc_fp16_on() || !hc_fused(h, R) || !h.norm) return false;
    const uint32_t ht = h.down.type, it = h.has_inject ? h.inject.type : ht;
    return dense::hc_tc::hc_tc_supported(static_cast<int>(ht), static_cast<int>(h.up.type),
                                         static_cast<int>(it), h.has_inject, h.down.ncols, h.down.nrows, D.H, D.HC, R);
  }
  bool hc_fused(const HcW& h, int R) const {
    if (h.down.lora_slot >= 0 || h.up.lora_slot >= 0 || (h.has_inject && h.inject.lora_slot >= 0)) return false;
    const uint32_t ht = h.down.type, it = h.has_inject ? h.inject.type : ht;
    const bool ok = dense::hc2_supported(static_cast<int>(ht), static_cast<int>(it), h.down.nrows) && h.up.type == ht && D.HC == 4 &&
                    D.H % 256 == 0 && h.up.ncols % 8 == 0;
    return ok && pick_all("hc_down_norm", ht, R) && pick_all("hc_up_mix", ht, R);
  }
  void hc_mix(const HcW& h, int R, int sync_base = -1, bool clear_ffn_ss4 = false) {
#if defined(CX_ARCH_PACK_AMPERE)
    if (r5_hc_done) {
      r5_hc_done = false;
      r5_hc_rv_ready = false;
      s1_hc_prenormed = false;
      s1_hc_ss4_bank = 0;
      s1_ffn_ss4_cleared = false;
      return;
    }
#endif
    const bool pre_normed = s1_hc_prenormed;
    const int bank = s1_hc_ss4_bank;
    const bool r5_pre = r5_hc_rv_ready;
    r5_hc_rv_ready = false;
    s1_hc_prenormed = false;
    s1_hc_ss4_bank = 0;
    s1_ffn_ss4_cleared = false;
    if (hc_q8s_will_run(h)) {
#if defined(CX_ARCH_PACK_AMPERE)
      if (R == 1 && !tp_dense_active && cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance) {
        const int slot = dense::tc2_slot(st);
        const float* leg_ss4 = (!r5_pre && pre_normed)
                                   ? (bank == 1 ? dense::p15::hc_q8s_ffn_ss4_ptr(slot)
                                                : dense::p15::hc_q8s_ss4_ptr(slot))
                                   : nullptr;
        if (vx::arch::ampere::r5::try_launch_hc_q8s_r1_mega(
                d_hdr, D.H, slot, D.eps, r5_pre || (leg_ss4 != nullptr), leg_ss4,
                r5_make_hc_desc(h), hyper, normed, t320, inj, mixed, st, n_ram == 0, n_ram == 0 ? 75 : -1)) {
          ck();
          return;
        }
      }
      if (R > 16 && !tp_dense_active && cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance) {
        const int cc_num = cfg.card.cc_major * 10 + cfg.card.cc_minor;
        if (vx::arch::ampere_pf_imma_dense::is_active(cfg.device, cc_num, false)) {
          hc_norm_kernel<<<dim3(D.HC, R), 256, 0, st>>>(d_hdr, hyper, h.norm, D, normed);
          ck();
          vx::arch::ampere_pf_imma_dense::invalidate_x_cache(cfg.device);
          kern::PfGemmArgs ad{};
          ad.w = h.down.d;
          ad.row_bytes = h.down.row_bytes;
          ad.M = h.down.nrows;
          ad.K = h.down.ncols;
          ad.raw_x = normed;
          ad.raw_ldx = D.HCH;
          ad.n_tok = R;
          ad.mode = kern::PF_OUT_STORE;
          ad.y = t320;
          ad.ldy = h.down.nrows;
          ad.epi = EPI_SILU_DIV4;
          ad.hilo = 0;
          if (vx::arch::ampere_pf_imma_dense::try_launch_hc_q8s(ad, false, nullptr, st, cc_num, false)) {
            if (h.has_inject) {
              gemv({{&h.inject, inj, D.HC, EPI_2SIGMOID_DIV4}}, normed, D.HCH, R);
            }
            vx::arch::ampere_pf_imma_dense::invalidate_x_cache(cfg.device);
            kern::PfGemmArgs au{};
            au.w = h.up.d;
            au.row_bytes = h.up.row_bytes;
            au.M = h.up.nrows;
            au.K = h.up.ncols;
            au.raw_x = t320;
            au.raw_ldx = h.down.nrows;
            au.n_tok = R;
            au.mode = kern::PF_OUT_STORE;
            au.y = mw;
            au.ldy = D.HCH;
            au.epi = EPI_NONE;
            au.hilo = 0;
            if (vx::arch::ampere_pf_imma_dense::try_launch_hc_q8s(au, true, nullptr, st, cc_num, false)) {
              hc_mix_kernel<<<grid_h(R), 256, 0, st>>>(d_hdr, normed, mw, D, mixed);
              ck();
              return;
            }
          }
        }
      }
      const bool do_clr = clear_ffn_ss4 && (R == 1) && !dense::p15::hc_q8s_r1_dp4a_on();
      const bool allow_r1_fuse = (cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance);
      dense::p15::launch_hc_q8s(
          d_hdr, R, h.down.d, h.up.d,
          h.has_inject ? h.inject.d : nullptr, h.has_inject ? static_cast<int>(h.inject.type) : T_F16,
          h.has_inject ? h.inject.row_bytes : 0, h.has_inject,
          h.norm, D.eps, hyper, D.HCH, normed, t320, h.down.nrows, inj, mixed, pre_normed, st, D.H,
          bank == 1, do_clr, allow_r1_fuse);
      if (do_clr) s1_ffn_ss4_cleared = true;
#else
      (void)bank; (void)clear_ffn_ss4;
      dense::p15::launch_hc_q8s(
          d_hdr, R, h.down.d, h.up.d,
          h.has_inject ? h.inject.d : nullptr, h.has_inject ? static_cast<int>(h.inject.type) : T_F16,
          h.has_inject ? h.inject.row_bytes : 0, h.has_inject,
          h.norm, D.eps, hyper, D.HCH, normed, t320, h.down.nrows, inj, mixed, pre_normed, st, D.H);
#endif
      ck();
      return;
    }
    if (tp_dense_active && tp_shard_hc && sync_base >= 0) {
      hc_norm_shard_kernel<<<dim3(tp_hc_local, R), 256, 0, st>>>(d_hdr, hyper, h.norm, D, tp_hc_s0, tp_hc_local, normed);
      ck();
      const int in_cols = tp_hc_local * D.H;
      std::vector<Seg> s{{&h.down, t320, h.down.nrows, EPI_NONE}};
      if (h.has_inject) s.push_back({&h.inject, inj, D.HC, EPI_NONE});
      gemv(s, normed, in_cols, R);
      s7track::tp_push_allreduce_hc_down(*this, d_hdr, sync_base, R, t320, h.down.nrows,
                                         h.has_inject ? inj : nullptr, h.has_inject ? 1 : 0, st);
      gemv({{&h.up, mw, in_cols, EPI_NONE}}, t320, h.down.nrows, R);
      s7track::tp_push_allreduce_hc_mix(*this, d_hdr, sync_base + 1, R, mw, normed, tp_hc_local, mixed, st);
      return;
    }
    const uint32_t ht = h.down.type, it = h.has_inject ? h.inject.type : ht;
    if (hc_fused(h, R)) {  // dense track: the norm folded into the down GEMV, the mix as the up GEMV's output stage
      const bool hc_tc_mode = cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance;
      if (R > kGemvRows && hc_tc_mode &&
          dense::hc_tc::hc_tc_supported(static_cast<int>(ht), static_cast<int>(h.up.type),
                                        static_cast<int>(it), h.has_inject, h.down.ncols, h.down.nrows, D.H, D.HC, R)) {
        GemvArgs a{};
        a.nseg = 0;
        a.ncols = h.down.ncols;
        a.seg[a.nseg++] = {h.down.d, h.down.row_bytes, h.down.nrows, t320, h.down.nrows, EPI_SILU_DIV4};
        if (h.has_inject) a.seg[a.nseg++] = {h.inject.d, h.inject.row_bytes, h.inject.nrows, inj, D.HC, EPI_2SIGMOID_DIV4};
        a.total_rows = h.down.nrows + (h.has_inject ? h.inject.nrows : 0);
        a.x = hyper, a.ldx = D.HCH, a.hdr = d_hdr, a.rows = R;
        dense::hc_tc::launch_hc_tc(a, h.up.d, h.up.row_bytes, h.norm, D.eps, D.H,
                                   rr, normed, D.HCH, t320, h.down.nrows, mixed, R, st, false);
        ck();
        return;
      }
      per_chunk(R, [&](int r0, int rc, const exec::WindowHeader* hh) {  // per 8-row chunk above kGemvRows
        const int64_t q = r0;
        GemvArgs a{};
        a.nseg = 0;
        a.ncols = h.down.ncols;
        a.seg[a.nseg++] = {h.down.d, h.down.row_bytes, h.down.nrows, t320 + q * h.down.nrows, h.down.nrows, EPI_SILU_DIV4};
        if (h.has_inject) a.seg[a.nseg++] = {h.inject.d, h.inject.row_bytes, h.inject.nrows, inj + q * D.HC, D.HC, EPI_2SIGMOID_DIV4};
        a.total_rows = h.down.nrows + (h.has_inject ? h.inject.nrows : 0);
        a.x = hyper + q * D.HCH, a.ldx = D.HCH, a.hdr = hh, a.rows = rc;
        if (hc_tc_mode && dense::hc_tc::hc_tc_supported(static_cast<int>(ht), static_cast<int>(h.up.type),
                static_cast<int>(it), h.has_inject, h.down.ncols, h.down.nrows, D.H, D.HC, rc)) {
          dense::hc_tc::launch_hc_tc(a, h.up.d, h.up.row_bytes, h.norm, D.eps, D.H,
                                     rr + q * D.HC, normed + q * D.HCH, D.HCH,
                                     t320 + q * h.down.nrows, h.down.nrows, mixed + q * D.H, rc, st,
                                     pre_normed && r0 == 0 && R <= kGemvRows);
          ck();
          return;
        }
        dense::launch_hc_down2_t(static_cast<int>(ht), static_cast<int>(it), a, h.norm, D.eps, D.H, rr + q * D.HC, rc, st, normed + q * D.HCH,
                                 D.HCH);
        ck();
        dense::launch_hc_up_mix2_t(static_cast<int>(ht), hh, rc, h.up.d, h.up.row_bytes, h.up.ncols, t320 + q * h.down.nrows, h.down.nrows,
                                   hyper + q * D.HCH, rr + q * D.HC, h.norm, D.H, mixed + q * D.H, rc, st);
        ck();
      });
      return;
    }
    hc_norm_kernel<<<dim3(D.HC, R), 256, 0, st>>>(d_hdr, hyper, h.norm, D, normed);
    ck();
    std::vector<Seg> s{{&h.down, t320, h.down.nrows, EPI_SILU_DIV4}};
    if (h.has_inject) s.push_back({&h.inject, inj, D.HC, EPI_2SIGMOID_DIV4});
    gemv(s, normed, D.HCH, R);
#if defined(CX_ARCH_PACK_AMPERE)
    static const bool hc_q4k_up_mix = [] {
      const char* e = std::getenv("VX_HC_Q4K_UP_MIX");
      return !(e && e[0] == '0');
    }();
    if (hc_q4k_up_mix && cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance &&
        h.up.type == T_Q4_K && h.up.ncols == 256 && h.up.nrows == D.HCH && D.HC == 4 &&
        h.up.row_bytes == 144 && (reinterpret_cast<uintptr_t>(h.up.d) & 15u) == 0u) {
      dense::p15::launch_hc_up_mix_q4k(d_hdr, R, h.up.d, t320, h.down.nrows, normed, D.H, mixed, st);
      ck();
      return;
    }
#endif
    gemv({{&h.up, mw, D.HCH, EPI_NONE}}, t320, h.down.nrows, R);
    hc_mix_kernel<<<grid_h(R), 256, 0, st>>>(d_hdr, mw, normed, D, mixed);
    ck();
  }
  void stamp(bool timed, int i) {
    if (!timed) return;
    stamp_kernel<<<1, 1, 0, st>>>(d_stamps, i);
    ck();
  }
  int stamp_base(int layer) const { return (layer < 0 ? static_cast<int>(L.size()) : layer) * kStampsPerLayer; }

  // ---- built-in steps (hook v1 step table; a track may take any of them over) --------------------------------------
  bool fused_inject = false;  // the attention step's output projection already did the inject (dense gemv_inject)

  void step_input(int R) {
    s1_hc_prenormed = false;
    s1_hc_ss4_bank = 0;
    s1_ffn_ss4_cleared = false;
    r5_reset_hc_state();
    const size_t copy_b = (ple_layer >= 0 && d_ple_tab != nullptr)
        ? std::min(in_bytes, ple_off_b + ple_id_stride * static_cast<size_t>(R))
        : in_bytes;
    VX_CK(cudaMemcpyAsync(d_in, h_in, copy_b, cudaMemcpyHostToDevice, st));
    if (!first_stage) return;  // S7: a later stage's HC streams come from the previous stage (the S7 track's Input step)
    embed_kernel<<<R, 128, 0, st>>>(d_hdr, static_cast<int>(embd_type), d_in + embd_off, static_cast<int64_t>(embd_stride), D, hyper);
    ck();
  }
  void step_ple(int R) {
    s1_hc_prenormed = false;
    s1_hc_ss4_bank = 0;
    s1_ffn_ss4_cleared = false;
    r5_reset_hc_state();
    if (d_ple_tab != nullptr) {
      ple_embed_vram_kernel<<<R, 128, 0, st>>>(d_hdr, static_cast<int>(ple_type), d_ple_tab, d_in + ple_off_b,
                                               static_cast<int64_t>(ple_id_stride), ple_rows, ple_row_bytes, ple_dim, emb);
    } else {
      ple_embed_kernel<<<R, 128, 0, st>>>(d_hdr, static_cast<int>(ple_type), d_in + ple_off_b, static_cast<int64_t>(ple_stride), ple_rows,
                                          ple_row_bytes, ple_dim, emb);
    }
    ck();
    gemv({{&ple_key, keyb, D.HCH, EPI_NONE}, {&ple_value, valb, D.H, EPI_NONE}}, emb, D.H, R);
    ple_mix_kernel<<<dim3(D.HC, R), 256, 0, st>>>(d_hdr, d_rows, d_slots, P, keyb, valb, ple_norm_key, ple_norm_query, ple_norm_conv,
                                                  ple_conv_w, ple_kernel, ple_ngram, D, hyper);
    ck();
  }
  bool try_gdn_inputs(const LayerW& w, int R) {
    // The candidate kernel accepts one existing <=8-row chunk. Larger windows retain the original per_chunk path.
    if (w.qkv.lora_slot >= 0 || w.z.lora_slot >= 0 || w.alpha.lora_slot >= 0 || w.beta.lora_slot >= 0) return false;
    if (R < 1 || R > kGemvRows || w.alpha.type != w.beta.type || w.alpha.ncols != w.beta.ncols) return false;
#if defined(CX_ARCH_PACK_AMPERE)
    // On Ampere Default non-invariant mode, R >= 2 uses Tensor Core tc2_16816 for dense projections; keep fused
    // scalar GDN qkv+z+ab only for R == 1 (or reproducible/exact modes where tc2_16816 is off).
    if (cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance && R >= 2) return false;
#endif
    // On sm_61 when the dp4a Q4_K/Q6_K opt-in is active in Default non-invariant mode, fall back to the per-tensor gemv()
    // path so Q4_K/Q6_K weights actually execute the sm_61 dp4a GEMV instead of the scalar fused GDN kernel.
    if (cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance &&
        cfg.card.cc_major == 6 && dense::gemv2_sm61_dp4a_flag() != 0 &&
        (w.qkv.type == T_Q4_K || w.qkv.type == T_Q6_K || w.z.type == T_Q4_K || w.z.type == T_Q6_K))
      return false;
    const Entry* q = pick_all("gemv", w.qkv.type, R);
    const Entry* z = pick_all("gemv", w.z.type, R);
    const Entry* ab = pick_all("gemv", w.alpha.type, R);
    if (!q || !z || !ab || q->impl != "dense2" || z->impl != "dense2" || ab->impl != "dense2" ||
        !q->launcher || !z->launcher || !ab->launcher) return false;
    size_t qi = 0, zi = 0, ai = 0;
    const auto qa = gemv_args({{&w.qkv, qkvb, D.conv_dim, EPI_NONE}}, qi, mixed, D.H, R);
    const auto za = gemv_args({{&w.z, zb, D.v_heads * D.vd, EPI_NONE}}, zi, mixed, D.H, R);
    const auto aa = gemv_args({{&w.alpha, ab_a, D.v_heads, EPI_NONE}, {&w.beta, ab_b, D.v_heads, EPI_NONE}}, ai, mixed, D.H, R);
    const int fast_q8 = (cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance) ? 1 : 0;
    const bool launched = dense::try_launch_gdn_inputs(static_cast<int>(w.qkv.type), static_cast<int>(w.z.type),
                                                     static_cast<int>(w.alpha.type), qa, za, aa, R, st, fast_q8);
    if (launched) ck();
    return launched;
  }
  bool try_launch_out_inject_ss4(const W& w_out, const HcW& next_hc, const float* x_in, int ncols, int R) {
    const bool cleared = s1_ffn_ss4_cleared;
    s1_ffn_ss4_cleared = false;
#if defined(CX_ARCH_PACK_AMPERE)
    if (!cleared || R != 1 || tp_dense_active || !hc_out_ss4_on() ||
        cfg.sel.mode != Mode::Default || cfg.sel.require_batch_invariance ||
        w_out.type != T_Q8_0 || w_out.nrows != D.H || w_out.ncols != ncols ||
        (D.H != 2048 && D.H != 2560) || D.HC != dense::kEpHC ||
        !hc_q8s_will_run(next_hc) || !next_hc.norm || dense::p15::hc_q8s_r1_dp4a_on() ||
        !fusable(Fuse::Inject, w_out, 1))
      return false;
    float* ss4_ptr = dense::p15::hc_q8s_ffn_ss4_ptr(dense::tc2_slot(st));
    if (!ss4_ptr) return false;
    GemvArgs a{};
    a.nseg = 1;
    a.ncols = ncols;
    a.total_rows = D.H;
    a.seg[0] = {w_out.d, w_out.row_bytes, w_out.nrows, ybuf, D.H, EPI_NONE};
    a.x = x_in;
    a.ldx = ncols;
    a.hdr = d_hdr;
    a.rows = 1;
    const dense::EpInjectSs4 ep{hyper, inj, next_hc.norm, normed, ss4_ptr, D.H, D.HCH, D.HC};
    if (dense::launch_gemv2_q8_r1_inject_ss4(a, ep, st)) {
      ck();
      (void)pick("gemv_inject", w_out.type, 1);
      fused_inject = true;
      s1_hc_prenormed = true;
      s1_hc_ss4_bank = 1;
      return true;
    }
#else
    (void)w_out; (void)next_hc; (void)x_in; (void)ncols; (void)R; (void)cleared;
#endif
    return false;
  }
  template <class Fn>
  void on_tp_side(Fn&& fn) {
    cudaStream_t prev = st;
    st = tp_sh_st;
    try { fn(); } catch (...) { st = prev; throw; }
    st = prev;
  }
  void step_gdn(const LayerW& w, int R) {
#if defined(CX_ARCH_PACK_AMPERE)
    if (R == 1 && !tp_dense_active && P.gdn_state_f16 == nullptr && cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance &&
        lora_slots.empty() && vx::arch::ampere::r5::r5_gdn_mega_on_for(n_ram == 0) &&
        w.qkv.type == T_Q8_0 && w.z.type == T_Q8_0 && w.out.type == T_Q8_0 &&
        w.alpha.type == w.beta.type &&
        w.qkv.ncols == D.H && w.z.ncols == D.H && w.alpha.ncols == D.H && w.beta.ncols == D.H &&
        w.out.nrows == D.H && w.out.ncols == D.v_heads * D.vd) {
      vx::arch::ampere::r5::R5GdnParams gp{};
      gp.hdr = d_hdr;
      gp.rows = d_rows;
      gp.slots = d_slots;
      gp.P = P;
      gp.D = D;
      gp.gl = w.gl;
      gp.slot = dense::tc2_slot(st);
      gp.mixed = mixed;
      gp.w_qkv = w.qkv.d;     gp.rb_qkv = w.qkv.row_bytes;
      gp.w_z = w.z.d;         gp.rb_z = w.z.row_bytes;
      gp.w_alpha = w.alpha.d; gp.rb_alpha = w.alpha.row_bytes;
      gp.w_beta = w.beta.d;   gp.rb_beta = w.beta.row_bytes;
      gp.conv_w = w.conv_w;
      gp.A = w.A;
      gp.dt_bias = w.dt;
      gp.ssm_norm = w.ssm_norm;
      gp.w_out = w.out.d;     gp.rb_out = w.out.row_bytes;
      gp.qkvb = qkvb;         gp.zb = zb;
      gp.ab_a = ab_a;         gp.ab_b = ab_b;
      gp.conv_out = conv_out; gp.ob = ob; gp.ob2 = ob2;
      gp.inj = inj;           gp.hyper = hyper;
      const bool all_v = (n_ram == 0);
      const bool next_r5_hc = vx::arch::ampere::r5::r5_hc_mega_on_for(all_v) ||
                              (all_v && vx::arch::ampere::r5::r5_moe_mega_on_for(all_v));
      const bool pre_ffn = next_r5_hc && hc_q8s_will_run(w.hc_ffn) && w.hc_ffn.norm != nullptr;
      gp.ffn_nw = pre_ffn ? w.hc_ffn.norm : nullptr;
      gp.hyp4s = pre_ffn ? normed : nullptr;
      if (vx::arch::ampere::r5::try_launch_gdn_r1_mega(static_cast<int>(w.alpha.type), gp, st, all_v, all_v ? 75 : -1)) {
        ck();
        fused_inject = true;
        r5_hc_rv_ready = pre_ffn;
        return;
      }
    }
#endif
    bool ab_async = false;
    if (!try_gdn_inputs(w, R)) {
      if (tp_dense_active && tp_sh_st) {
        // Overlap alpha+beta and z on tp_sh_st alongside qkv + gdn_conv + gdn_step on st (zero data race, bit-exact)
        VX_CK(cudaEventRecord(tp_ev0, st));
        VX_CK(cudaStreamWaitEvent(tp_sh_st, tp_ev0, 0));
        on_tp_side([&] {
          gemv({{&w.alpha, ab_a, D.v_heads, EPI_NONE}, {&w.beta, ab_b, D.v_heads, EPI_NONE}}, mixed, D.H, R);
          VX_CK(cudaEventRecord(tp_ev_ab, tp_sh_st));
          gemv({{&w.z, zb, D.v_heads * D.vd, EPI_NONE}}, mixed, D.H, R);
          VX_CK(cudaEventRecord(tp_ev1, tp_sh_st));
        });
        gemv({{&w.qkv, qkvb, D.conv_dim, EPI_NONE}}, mixed, D.H, R);
        gdn_conv_kernel<<<dim3(D.conv_dim / 128, R), 128, 0, st>>>(d_hdr, d_rows, d_slots, P, w.gl, qkvb, w.conv_w, D, conv_out);
        ck();
        VX_CK(cudaStreamWaitEvent(st, tp_ev_ab, 0));
        launch_gdn_step(R, d_hdr, d_rows, d_slots, P, w.gl, conv_out, ab_a, ab_b, w.A, w.dt, D, ob, st);
        ck();
        VX_CK(cudaStreamWaitEvent(st, tp_ev1, 0));
        gdn_out_norm_kernel<<<dim3(D.v_heads, R), 128, 0, st>>>(d_hdr, ob, zb, w.ssm_norm, D, ob2);
        ck();
        fused_inject = false;
        gemv({{&w.out, ybuf, D.H, EPI_NONE}}, ob2, D.v_heads * D.vd, R, Fuse::None);
        return;
      }
      if (cfg.sel.mode != Mode::Exact && w.qkv.type == w.z.type && w.qkv.ncols == D.H && w.z.ncols == D.H) {
        if (w.alpha.type == w.qkv.type && w.beta.type == w.qkv.type && w.alpha.ncols == D.H && w.beta.ncols == D.H) {
          gemv({{&w.qkv, qkvb, D.conv_dim, EPI_NONE},
                {&w.z, zb, D.v_heads * D.vd, EPI_NONE},
                {&w.alpha, ab_a, D.v_heads, EPI_NONE},
                {&w.beta, ab_b, D.v_heads, EPI_NONE}},
               mixed, D.H, R);
        } else if (can_par_shared(R)) {
          VX_CK(cudaEventRecord(tp_ev0, st));
          VX_CK(cudaStreamWaitEvent(tp_sh_st, tp_ev0, 0));
          on_tp_side([&] {
            gemv({{&w.alpha, ab_a, D.v_heads, EPI_NONE}, {&w.beta, ab_b, D.v_heads, EPI_NONE}}, mixed, D.H, R);
            VX_CK(cudaEventRecord(tp_ev_ab, tp_sh_st));
          });
          ab_async = true;
          gemv({{&w.qkv, qkvb, D.conv_dim, EPI_NONE}, {&w.z, zb, D.v_heads * D.vd, EPI_NONE}}, mixed, D.H, R);
        } else {
          gemv({{&w.qkv, qkvb, D.conv_dim, EPI_NONE}, {&w.z, zb, D.v_heads * D.vd, EPI_NONE}}, mixed, D.H, R);
          gemv({{&w.alpha, ab_a, D.v_heads, EPI_NONE}, {&w.beta, ab_b, D.v_heads, EPI_NONE}}, mixed, D.H, R);
        }
      } else {
        gemv({{&w.qkv, qkvb, D.conv_dim, EPI_NONE}}, mixed, D.H, R);
        gemv({{&w.z, zb, D.v_heads * D.vd, EPI_NONE}}, mixed, D.H, R);
        gemv({{&w.alpha, ab_a, D.v_heads, EPI_NONE}, {&w.beta, ab_b, D.v_heads, EPI_NONE}}, mixed, D.H, R);
      }
    }
    gdn_conv_kernel<<<dim3(D.conv_dim / 128, R), 128, 0, st>>>(d_hdr, d_rows, d_slots, P, w.gl, qkvb, w.conv_w, D, conv_out);
    ck();
    if (ab_async) VX_CK(cudaStreamWaitEvent(st, tp_ev_ab, 0));
    if (!try_launch_gdn_step_norm(R, d_hdr, d_rows, d_slots, P, w.gl, conv_out, ab_a, ab_b, w.A, w.dt, zb, w.ssm_norm, D, ob2, st, ob, cfg.sel.require_batch_invariance, gdn_norm_cnt)) {
      launch_gdn_step(R, d_hdr, d_rows, d_slots, P, w.gl, conv_out, ab_a, ab_b, w.A, w.dt, D, ob, st);
      ck();
      gdn_out_norm_kernel<<<dim3(D.v_heads, R), 128, 0, st>>>(d_hdr, ob, zb, w.ssm_norm, D, ob2);
    }
    ck();
    if (!try_launch_out_inject_ss4(w.out, w.hc_ffn, ob2, D.v_heads * D.vd, R)) {
      fused_inject = !tp_dense_active && fusable(Fuse::Inject, w.out, R);
      gemv({{&w.out, ybuf, D.H, EPI_NONE}}, ob2, D.v_heads * D.vd, R, fused_inject ? Fuse::Inject : Fuse::None);
    }
  }
  void step_qsa(const LayerW& w, int R) {
    const int qq = D.q_heads * D.hd;
#if defined(CX_ARCH_PACK_AMPERE)
    if (R == 1 && !tp_dense_active && P.gdn_state_f16 == nullptr && cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance &&
        lora_slots.empty() && vx::arch::ampere::r5::r5_qsa_mega_on_for(n_ram == 0) &&
        w.q.type == T_Q8_0 && w.k.type == T_Q8_0 && w.v.type == T_Q8_0 && w.o.type == T_Q8_0 &&
        w.q.ncols == D.H && w.k.ncols == D.H && w.v.ncols == D.H &&
        w.iq.ncols == D.H && w.ik.ncols == D.H && w.o.nrows == D.H && w.o.ncols == qq &&
        part_o != nullptr && part_ml != nullptr && qsa_chunks > 0) {
      vx::arch::ampere::r5::R5QsaParams qp{};
      qp.hdr = d_hdr;
      qp.rows = d_rows;
      qp.slots = d_slots;
      qp.P = P;
      qp.D = D;
      qp.ql = w.ql;
      qp.slot = dense::tc2_slot(st);
      qp.fast_fp32 = fast_fp32_math_flag();
      qp.sel_stride = sel_stride;
      qp.max_chunks = qsa_chunks;
      qp.iq_type = static_cast<int>(w.iq.type);
      qp.ik_type = static_cast<int>(w.ik.type);
      qp.mixed = mixed;
      qp.w_q = w.q.d;   qp.rb_q = w.q.row_bytes;
      qp.w_k = w.k.d;   qp.rb_k = w.k.row_bytes;
      qp.w_v = w.v.d;   qp.rb_v = w.v.row_bytes;
      qp.w_iq = w.iq.d; qp.rb_iq = w.iq.row_bytes;
      qp.w_ik = w.ik.d; qp.rb_ik = w.ik.row_bytes;
      qp.q_norm = w.q_norm;
      qp.k_norm = w.k_norm;
      qp.iq_norm = w.iq_norm;
      qp.ik_norm = w.ik_norm;
      qp.inv_freq = d_inv_freq;
      qp.w_o = w.o.d;   qp.rb_o = w.o.row_bytes;
      qp.qg = qg;       qp.kb = kb;     qp.vb = vb;
      qp.iqb = iqb;     qp.rkb = rkb;
      qp.q_out = q_out; qp.iq_out = iq_out;
      qp.scores = scores;
      qp.sel = sel;     qp.n_sel = n_sel;
      qp.part_o = part_o; qp.part_ml = part_ml;
      qp.att = att;
      qp.inj = inj;     qp.hyper = hyper;
      const bool all_v = (n_ram == 0);
      const bool next_r5_hc = vx::arch::ampere::r5::r5_hc_mega_on_for(all_v) ||
                              (all_v && vx::arch::ampere::r5::r5_moe_mega_on_for(all_v));
      const bool pre_ffn = next_r5_hc && hc_q8s_will_run(w.hc_ffn) && w.hc_ffn.norm != nullptr;
      qp.ffn_nw = pre_ffn ? w.hc_ffn.norm : nullptr;
      qp.hyp4s = pre_ffn ? normed : nullptr;
      if (vx::arch::ampere::r5::try_launch_qsa_r1_mega(qp, st, all_v, all_v ? 75 : -1)) {
        ck();
        fused_inject = true;
        r5_hc_rv_ready = pre_ffn;
        return;
      }
    }
#endif
    static const bool kv_fuse = [] { const char* e = std::getenv("VX_QSA_KV_FUSE"); return !(e && *e && e[0] == '0'); }();
    static const bool qsa_all_fuse = [] {
      const char* e = std::getenv("VX_QSA_ALL_FUSE");
#if defined(CX_ARCH_PACK_AMPERE)
      return !(e && e[0] == '0');
#else
      return e && *e && std::atoi(e) != 0;
#endif
    }();
    if (kv_fuse && qsa_all_fuse && cfg.sel.mode != Mode::Exact) {
      gemv({{&w.q, qg, 2 * qq, EPI_NONE},
            {&w.k, kb, D.kv_heads * D.hd, EPI_NONE},
            {&w.v, vb, D.kv_heads * D.hd, EPI_NONE},
            {&w.iq, iqb, D.ix_heads * D.ix_dim, EPI_NONE},
            {&w.ik, rkb, D.ix_dim, EPI_NONE}},
           mixed, D.H, R);
    } else if (tp_dense_active && tp_sh_st) {
      VX_CK(cudaEventRecord(tp_ev0, st));
      VX_CK(cudaStreamWaitEvent(tp_sh_st, tp_ev0, 0));
      on_tp_side([&] {
        if (kv_fuse) {
          gemv({{&w.k, kb, D.kv_heads * D.hd, EPI_NONE}, {&w.v, vb, D.kv_heads * D.hd, EPI_NONE}}, mixed, D.H, R);
        } else {
          gemv({{&w.k, kb, D.kv_heads * D.hd, EPI_NONE}}, mixed, D.H, R);
          gemv({{&w.v, vb, D.kv_heads * D.hd, EPI_NONE}}, mixed, D.H, R);
        }
        gemv({{&w.iq, iqb, D.ix_heads * D.ix_dim, EPI_NONE}, {&w.ik, rkb, D.ix_dim, EPI_NONE}}, mixed, D.H, R);
        VX_CK(cudaEventRecord(tp_ev1, tp_sh_st));
      });
      gemv({{&w.q, qg, 2 * qq, EPI_NONE}}, mixed, D.H, R);
      VX_CK(cudaStreamWaitEvent(st, tp_ev1, 0));
    } else {
      gemv({{&w.q, qg, 2 * qq, EPI_NONE}}, mixed, D.H, R);
      if (kv_fuse) {
        gemv({{&w.k, kb, D.kv_heads * D.hd, EPI_NONE}, {&w.v, vb, D.kv_heads * D.hd, EPI_NONE}}, mixed, D.H, R);
      } else {
        gemv({{&w.k, kb, D.kv_heads * D.hd, EPI_NONE}}, mixed, D.H, R);
        gemv({{&w.v, vb, D.kv_heads * D.hd, EPI_NONE}}, mixed, D.H, R);
      }
      gemv({{&w.iq, iqb, D.ix_heads * D.ix_dim, EPI_NONE}, {&w.ik, rkb, D.ix_dim, EPI_NONE}}, mixed, D.H, R);
    }
    launch_qsa_prep(dim3(D.q_heads + D.kv_heads + D.ix_heads + 1, R), st, d_hdr, d_rows, d_slots, P, w.ql, qg, kb, vb, iqb, rkb,
                    w.q_norm, w.k_norm, w.iq_norm, w.ik_norm, d_inv_freq, D, q_out, iq_out, fast_fp32_math_flag());
    ck();
    qsa_scores_kernel<<<dim3((D.max_blocks + 7) / 8, R), 256, 0, st>>>(d_hdr, d_rows, d_slots, P, w.ql, iq_out, D, scores);
    ck();
    qsa_select_kernel<<<R, 1024, 0, st>>>(d_hdr, d_rows, scores, D, sel, n_sel, sel_stride);
    ck();
    if (need("qsa_attn", kAnyFormat, R)->impl == "dense2") {  // dense track: split over 64-token chunks + merge
      const int qg_n = D.q_heads / std::max(1, D.kv_heads);
      if (D.q_heads != D.kv_heads * qg_n || (qg_n != 12 && qg_n != 8 && qg_n != 6 && qg_n != 4 && qg_n != 3 && qg_n != 2))
        fail("gpu: dense2 qsa_attn unsupported q_heads {} / kv_heads {}", D.q_heads, D.kv_heads);
      dense::launch_qsa_attn2_part(dim3(qsa_chunks, D.kv_heads, R), st, d_hdr, d_rows, d_slots, P, w.ql, q_out, sel, n_sel,
                                   sel_stride, D, qsa_chunks, part_o, part_ml);
      ck();
      dense::qsa_attn2_combine_kernel<<<dim3(D.q_heads, R), 256, 0, st>>>(d_hdr, qg, n_sel, D, qsa_chunks, part_o, part_ml, att);
    } else {
      launch_qsa_attn(dim3(D.q_heads, R), static_cast<size_t>(sel_stride) * 4, st, d_hdr, d_rows, d_slots, P, w.ql, q_out, qg, sel,
                      n_sel, sel_stride, D, att);
    }
    ck();
    if (!try_launch_out_inject_ss4(w.o, w.hc_ffn, att, qq, R)) {
      fused_inject = !tp_dense_active && fusable(Fuse::Inject, w.o, R);
      gemv({{&w.o, ybuf, D.H, EPI_NONE}}, att, qq, R, fused_inject ? Fuse::Inject : Fuse::None);
    }
  }
  void step_inject(int layer, int R) {
    if (tp_dense_active) {
      const HcW& next_h = L[static_cast<size_t>(layer)].hc_ffn;
      if (hc_q8s_will_run(next_h)) {
        s1_hc_prenormed = s7track::tp_push_allreduce_inject_hcnorm(
            *this, d_hdr, tp_sync_inject(layer), R, ybuf, inj, hyper, next_h.norm, rr, normed, D.HCH, st, true);
        return;
      }
      if (hc_tc_will_run(next_h, R)) {
        s1_hc_prenormed = s7track::tp_push_allreduce_inject_hcnorm(
            *this, d_hdr, tp_sync_inject(layer), R, ybuf, inj, hyper, next_h.norm, rr, normed, D.HCH, st, false);
        return;
      }
      s7track::tp_push_allreduce_inject(*this, d_hdr, tp_sync_inject(layer), R, ybuf, inj, hyper, st);
      return;
    }
    if (fused_inject) return;
    inject_kernel<<<grid_h(R), 256, 0, st>>>(d_hdr, ybuf, inj, D, hyper);
    ck();
  }
  int fused_route_prep_gum(const LayerW& w, int l, int R, const uint64_t* vram_ptr) {
    if (!vram_ptr || !kern::dense::p15::fused_rp_on() || cfg.sel.mode != Mode::Default || cfg.sel.require_batch_invariance ||
        w.exp_tp || n_ram != 0 || D.n_expert <= 0 || D.n_expert > 512 || R < 1 || R > 16 || !hc3_sc[0].groups ||
        !pick("hc3_expert", kAnyFormat, sel_rows(R)))
      return 0;
    const int C_s1 = R * D.n_used;
    const bool gu_ok = kern::lane::is_nl3(static_cast<int>(w.t_gu)) || kern::lane::is_nl4(static_cast<int>(w.t_gu)) ||
                       need("expert_gate_up", static_cast<uint32_t>(kern::lane::base(static_cast<int>(w.t_gu))), sel_rows(R))->impl == "dense2";
    const bool dn_ok = need("expert_down", w.t_down, sel_rows(R))->impl == "dense2" &&
                       kern::dense::expert_down2_supported(static_cast<int>(w.t_down), D, w.down_row);
    if (!gu_ok || !dn_ok) return 0;
    return kern::hc3::fused_rp_gum(static_cast<int>(w.t_gu), static_cast<int>(w.t_down), D, C_s1, l, true);
  }
  bool step_moe_shared_combine(const LayerW& w, int fs, int R, cudaStream_t s) {
    bool combined_done = false;
#if defined(CX_ARCH_PACK_AMPERE)
    // VX_FUSE_COMBINE: 1 (default) = fuse shared down + moe_combine for R<=4 (at R>=8 separate tc2_16816 +
    // coalesced moe_combine_kernel beats strided EpCombine epilogue by 79..298 us); 3 = force up to R=16; 0 = off.
    static const int fuse_comb_mode = [] {
      const char* e = std::getenv("VX_FUSE_COMBINE");
      return (e && *e) ? std::atoi(e) : 1;
    }();
    const int max_comb_r = (fuse_comb_mode >= 3) ? 16 : 4;
    if (fuse_comb_mode > 0 && cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance &&
        D.HC == dense::kEpHC && D.n_used <= dense::kEpMaxUsed && R >= 1 && R <= max_comb_r &&
        w.down_sh.nrows == D.H && w.down_sh.ncols == fs) {
      GemvArgs ac{};
      ac.nseg = 1;
      ac.ncols = w.down_sh.ncols;
      ac.total_rows = w.down_sh.nrows;
      ac.seg[0] = {w.down_sh.d, w.down_sh.row_bytes, w.down_sh.nrows, ds, D.H, EPI_NONE};
      ac.x = hs;
      ac.ldx = fs;
      ac.hdr = d_hdr;
      ac.rows = R;
      const dense::EpCombine epc{hyper, inj, dbuf, wts, sg, D.H, D.HCH, D.HC, D.n_used};
      const int tc_min_r = (fuse_comb_mode >= 2) ? 4 : 2;
      if (R >= tc_min_r && dense::tc2_16816::supported(static_cast<int>(w.down_sh.type), ac, R)) {
        dense::tc2_16816::launch_ep(static_cast<int>(w.down_sh.type), ac, R, epc, s);
        ck();
        combined_done = true;
      } else if (R <= kGemvRows && dense::gemv2_supported(static_cast<int>(w.down_sh.type), w.down_sh.ncols)) {
        dense::launch_gemv2_ep(static_cast<int>(w.down_sh.type), ac, R, epc, s);
        ck();
        combined_done = true;
      }
    }
#else
    (void)w; (void)fs; (void)R; (void)s;
#endif
    return combined_done;
  }
  bool try_fused_route_prep(const LayerW& w, int l, int R, const uint64_t* vram_ptr, cudaStream_t s,
                            const uint8_t* shg_w = nullptr, int shg_type = T_F32) {
    const int rp_gum = fused_route_prep_gum(w, l, R, vram_ptr);
    if (rp_gum <= 0) return false;
    kern::hc3::launch_fused_route_prep(
        R, d_hdr, rlog, shl, l, vram_ptr, 0, D.n_expert,
        chosen, wts, sg, cell_ptr, stats, hc3_sc[0], mixed, D, s,
        vx::quant::fitq::is_fitq(static_cast<int>(w.t_gu)), true, rp_gum == 2, shg_w, shg_type);
    ck();
    return true;
  }
  void launch_moe_shared_work(const LayerW& w, int fs, int R, bool run_down) {
    bool gu_fused = false;
#if defined(CX_ARCH_PACK_AMPERE)
    if (R == 1 && cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance &&
        w.gate_sh.lora_slot < 0 && w.up_sh.lora_slot < 0) {
      gu_fused = dense::try_launch_shared_gu_silu_q8_r1(
          d_hdr, static_cast<int>(w.gate_sh.type), static_cast<int>(w.up_sh.type),
          w.gate_sh.d, w.up_sh.d, w.gate_sh.row_bytes, w.up_sh.row_bytes,
          D.H, fs, R, mixed, hs, st);
      if (gu_fused) {
        (void)need("gemv", w.gate_sh.type, R);
        ck();
      }
    }
#endif
    if (!gu_fused) {
      gemv({{&w.gate_sh, gs, fs, EPI_NONE}, {&w.up_sh, us, fs, EPI_NONE}}, mixed, D.H, R);
      silu_mul_kernel<<<dim3((fs + 255) / 256, R), 256, 0, st>>>(d_hdr, gs, us, fs, hs);
      ck();
    }
    if (run_down) {
      gemv({{&w.down_sh, ds, D.H, EPI_NONE}}, hs, fs, R);
    }
  }
  const HcW* next_hc_after_moe(int l) const {
    if (tp_dense_active) return nullptr;
    if (l + 1 < static_cast<int>(L.size())) {
      if (l + 1 == ple_layer) return nullptr;
      return &L[static_cast<size_t>(l + 1)].hc_attn;
    }
    if (last_stage) return &hc_out;
    return nullptr;
  }
  const HcW* ss4_combine_target(int l, int R) const {
#if defined(CX_ARCH_PACK_AMPERE)
    if (!hc_ss4_fuse_on() || R < 1 || R > 16 || D.HC != 4 || (D.H != 2048 && D.H != 2560) ||
        D.n_used > 16 || cfg.sel.mode == Mode::Exact || cfg.sel.require_batch_invariance ||
        dense::p15::hc_q8s_r1_dp4a_on())
      return nullptr;
    const HcW* nh = next_hc_after_moe(l);
    return (nh && hc_q8s_will_run(*nh) && nh->norm) ? nh : nullptr;
#else
    (void)l; (void)R;
    return nullptr;
#endif
  }
  void launch_moe_combine_or_ss4(int l, int R, cudaStream_t s) {
#if defined(CX_ARCH_PACK_AMPERE)
    if (const HcW* nh = ss4_combine_target(l, R)) {
      dense::p15::launch_moe_combine_ss4(
          d_hdr, R, D.H, dbuf, wts, sg, ds, inj, D.n_used, hyper, nh->norm, normed, s);
      ck();
      s1_hc_prenormed = true;
      s1_hc_ss4_bank = 0;
      return;
    }
#endif
    (void)l;
    moe_combine_kernel<<<grid_h(R), 256, 0, s>>>(d_hdr, dbuf, wts, sg, ds, inj, D, hyper);
    ck();
  }
  void step_moe(int l, int R, bool timed) {
    if (tp_ep_moe_fn && tp_ep_moe_fn(*this, l, R, timed, st, tp_ep_ctx)) return;
#if defined(CX_ARCH_PACK_AMPERE)
    if (n_ram == 0 && try_launch_r5_moe_mega(l, R, timed, d_vram_ptr, st)) {
      stamp(timed, stamp_base(l) + 5);
      return;
    }
#endif
    const LayerW& w = L[static_cast<size_t>(l)];
    const int s0 = stamp_base(l);
    const int fs = w.gate_sh.nrows;
    const bool par_shared = can_par_shared(R);
    if (par_shared) {
      VX_CK(cudaEventRecord(tp_ev0, st));
      VX_CK(cudaStreamWaitEvent(tp_sh_st, tp_ev0, 0));
      on_tp_side([&] {
        launch_moe_shared_work(w, fs, R, true);
        VX_CK(cudaEventRecord(tp_ev1, tp_sh_st));
      });
    }
    const double link_Bpus = (link_gbs > 0 ? link_gbs : 6.4) * 1e3;
    const int rp_gum = fused_route_prep_gum(w, l, R, d_vram_ptr);
    const bool fuse_shg = (rp_gum > 0) && w.shg.lora_slot < 0 && w.shg.ncols == D.H && w.shg.nrows == 1 &&
                          kern::hc3::can_inline_shg(w.shg.d, static_cast<int>(w.shg.type), D.H);
    if (fuse_shg) {
      gemv({{&w.router, rlog, D.n_expert, EPI_NONE}}, mixed, D.H, R);
    } else {
      gemv({{&w.router, rlog, D.n_expert, EPI_NONE}, {&w.shg, shl, 1, EPI_NONE}}, mixed, D.H, R);
    }
    bool fused_rp = false;
    if (rp_gum > 0) {
      kern::hc3::launch_fused_route_prep(
          R, d_hdr, rlog, shl, l, d_vram_ptr, 0, D.n_expert,
          chosen, wts, sg, cell_ptr, stats, hc3_sc[0], mixed, D, st,
          vx::quant::fitq::is_fitq(static_cast<int>(w.t_gu)), true, rp_gum == 2,
          fuse_shg ? w.shg.d : nullptr, fuse_shg ? static_cast<int>(w.shg.type) : T_F32);
      ck();
      fused_rp = true;
    }
    if (!fused_rp) {
      moe_route_kernel<<<R, 512, 0, st>>>(d_hdr, rlog, shl, D, chosen, wts, sg, fast_fp32_math_flag());
      ck();
      if (!staging && n_ram > 0)
        fail("gpu: S1 step_moe requires staging buffer when experts are in host RAM (s3 off or builtin_moe)");
      moe_plan_kernel<<<1, 512, 0, st>>>(d_hdr, d_groups, l, chosen, d_vram_ptr, reinterpret_cast<uint64_t>(staging), slot_bytes,
                                         static_cast<uint32_t>(w.blob), static_cast<float>(w.blob / link_Bpus), D, cell_ptr, wlist, wlist_hdr,
                                         stats);
      ck();
    }
    stamp(timed, s0 + 2);
    if (!fused_rp) {
      moe_pull_kernel<<<cfg.pull_ctas, 256, 0, st>>>(l, d_host_ptr, reinterpret_cast<uint64_t>(staging), slot_bytes,
                                                     static_cast<uint32_t>(w.blob), D, wlist, wlist_hdr);
      ck();
    }
    stamp(timed, s0 + 3);
    launch_experts(w, R, st, nullptr, fused_rp);
    stamp(timed, s0 + 4);
    if (par_shared) {
      VX_CK(cudaStreamWaitEvent(st, tp_ev1, 0));
      launch_moe_combine_or_ss4(l, R, st);
    } else {
      launch_moe_shared_work(w, fs, R, false);
      const bool use_ss4 = ss4_combine_target(l, R) != nullptr;
      const bool combined_done = !use_ss4 && step_moe_shared_combine(w, fs, R, st);
      if (!combined_done) {
        if (!use_ss4 && fusable(Fuse::Combine, w.down_sh, R)) {
          gemv({{&w.down_sh, ds, D.H, EPI_NONE}}, hs, fs, R, Fuse::Combine);
        } else {
          gemv({{&w.down_sh, ds, D.H, EPI_NONE}}, hs, fs, R);
          launch_moe_combine_or_ss4(l, R, st);
        }
      }
    }
    stamp(timed, s0 + 5);
  }
  static bool launch_hc3_gu_to_hbuf(int gu_type, const exec::WindowHeader* hdr, const uint64_t* cp, int64_t slab, int64_t down_row,
                                    const float* x, const Dims& d, float* hbuf, int cells, const kern::hc3::Scratch& sc,
                                    cudaStream_t s, int layer, bool all_vram) {
    return kern::hc3::launch_gu_to_hbuf(gu_type, hdr, cp, slab, down_row, x, d, hbuf, cells, sc, s, layer, all_vram);
  }

  // The routed experts of a window's GPU cells (cell_ptr; 0 = a cell another lane computes): the registry's pick - S1's
  // or the dense track's kernels. Shared with tracks that take the Moe step (S3).
  void launch_experts(const LayerW& w, int R, cudaStream_t s, const uint64_t* cells = nullptr, bool skip_prep = false,
                      bool xq_ready = false) {
    const int C = R * D.n_used;
    const uint64_t* cp = cells ? cells : cell_ptr;  // cells: S3 pull_async's pulled cells (cell_ptr_pull)
    Dims de = D;
    if (w.exp_ff > 0) de.ff = w.exp_ff;
    // q8_1 routed experts where they serve and the registry allows them (hc3_expert: default mode only,
    // not reproducible / exact modes; --disable hc3_expert/hc3)
    const int layer = &w >= L.data() && &w < L.data() + L.size() ? (lb + static_cast<int>(&w - L.data())) : -1;
    // NL3 gate / up (types 51-53): hc3's gulop_g3 is its default-mode GPU kernel; runs without hc3 fall back below
    // when hc3_expert is disabled or excluded by mode.
    const bool nl3 = kern::lane::is_nl3(static_cast<int>(w.t_gu)) || kern::lane::is_nl4(static_cast<int>(w.t_gu));
    if (hc3_sc[0].groups && pick("hc3_expert", kAnyFormat, R) &&
        (nl3 || need("expert_gate_up", static_cast<uint32_t>(kern::lane::base(static_cast<int>(w.t_gu))), R)->impl == "dense2") &&
        kern::hc3::serves(static_cast<int>(w.t_gu), de, C, layer)) {
      const Entry* dn_e = need("expert_down", w.t_down, R);
      if (dense::expert_down2_supported(static_cast<int>(w.t_down), de, w.down_row) && dn_e->impl == "dense2") {
        hc3_active = true;
        const void* xq_ov = (xq_ready && cells != nullptr) ? static_cast<const void*>(hc3_sc[0].xq) : nullptr;
        kern::hc3::launch(static_cast<int>(w.t_gu), static_cast<int>(w.t_down), d_hdr, cp, w.slab_gu, w.down_row, mixed, de, hbuf, dbuf, C,
                          hc3_sc[cells ? 1 : 0], s, layer, n_ram == 0, skip_prep, &canon_buf[cells ? 1 : 0], xq_ready, xq_ov);
        ck();
        return;
      }
      if (launch_hc3_gu_to_hbuf(static_cast<int>(w.t_gu), d_hdr, cp, w.slab_gu, w.down_row, mixed, de, hbuf, C,
                                hc3_sc[cells ? 1 : 0], s, layer, n_ram == 0)) {
        hc3_active = true;
        ck();
        launch_expert_down(static_cast<int>(w.t_down), d_hdr, cp, w.slab_gu, w.down_row, hbuf, de, dbuf, C, s);
        ck();
        return;
      }
    }
    if (dense::expert_gate_up2_supported(static_cast<int>(w.t_gu), de, w.slab_gu) &&
        need("expert_gate_up", static_cast<uint32_t>(kern::lane::base(static_cast<int>(w.t_gu))), R)->impl == "dense2")
      dense::launch_expert_gate_up2(static_cast<int>(w.t_gu), d_hdr, cp, w.slab_gu, mixed, de, hbuf, C, s, &canon_buf[cells ? 1 : 0]);
    else {
      (void)need("expert_gate_up", static_cast<uint32_t>(kern::lane::base(static_cast<int>(w.t_gu))), R);
      launch_expert_gate_up(static_cast<int>(w.t_gu), d_hdr, cp, w.slab_gu, mixed, de, hbuf, C, s, &canon_buf[cells ? 1 : 0]);
    }
    ck();
    if (dense::expert_down2_supported(static_cast<int>(w.t_down), de, w.down_row) &&
        need("expert_down", w.t_down, R)->impl == "dense2")
      dense::launch_expert_down2(static_cast<int>(w.t_down), d_hdr, cp, w.slab_gu, w.down_row, hbuf, de, dbuf, C, s);
    else {
      (void)need("expert_down", w.t_down, R);
      launch_expert_down(static_cast<int>(w.t_down), d_hdr, cp, w.slab_gu, w.down_row, hbuf, de, dbuf, C, s);
    }
    ck();
  }
  bool s1_dist_argmax_on(int R) const {
    return tp_dense_active && le == n_model_layers && cfg.sel.mode != Mode::Exact && !cfg.sel.require_batch_invariance &&
           R <= 128 && s7track::tp_main_argmax_supported(*this);
  }
  void step_head(int R) {
    if (tp_dense_active && le == n_model_layers) {
      hc_mix(hc_out, R, tp_sync_head_hc());
      gemv({{&head, logits_local, head.nrows, EPI_NONE}}, mixed, D.H, R);
      if (lang_guard_in_pass()) {
        s1_lang_guard_logits_kernel<<<dim3(64, R), 256, 0, st>>>(
            d_hdr, d_rows, logits_local, head.nrows, tp_head_off,
            d_lang_ban_bits, lang_ban_words, d_lang_soft_bits, lang_soft_words,
            d_lang_slot_on, static_cast<int>(h_lang_slot_on.size()));
        ck();
      }
      if (s1_dist_argmax_on(R)) {
        s7track::tp_push_main_argmax(*this, d_hdr, tp_sync_logits(), R, logits_local, tp_head_off, head.nrows,
                                     am_v, am_i, last_stage ? d_out : nullptr, nullptr, st);
        return;
      }
      s7track::tp_push_gather_logits(*this, d_hdr, tp_sync_logits(), R, logits_local, tp_head_off, head.nrows,
                                     D.vocab, logits, false, st);
      if (!last_stage) return;
      argmax_partial_kernel<<<dim3(kArgmaxParts, R), 256, 0, st>>>(d_hdr, logits, D.vocab, am_v, am_i);
      ck();
      argmax_final_kernel<<<R, 32, 0, st>>>(d_hdr, am_v, am_i, kArgmaxParts, d_out);
      ck();
      return;
    }
    if (!last_stage) return;  // S7: no head on this stage (the S7 track's Head step sends the HC streams on)
    hc_mix(hc_out, R);
    gemv({{&head, logits, D.vocab, EPI_NONE}}, mixed, D.H, R);
    if (lang_guard_in_pass()) {
      s1_lang_guard_logits_kernel<<<dim3(64, R), 256, 0, st>>>(
          d_hdr, d_rows, logits, D.vocab, 0,
          d_lang_ban_bits, lang_ban_words, d_lang_soft_bits, lang_soft_words,
          d_lang_slot_on, static_cast<int>(h_lang_slot_on.size()));
      ck();
    }
    argmax_partial_kernel<<<dim3(kArgmaxParts, R), 256, 0, st>>>(d_hdr, logits, D.vocab, am_v, am_i);
    ck();
    argmax_final_kernel<<<R, 32, 0, st>>>(d_hdr, am_v, am_i, kArgmaxParts, d_out);
    ck();
  }
  void step_output(int R) {
    if (!last_stage) return;
    VX_CK(cudaMemcpyAsync(h_out, d_out, static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
  }

  void builtin(Step s, StepCtx& c) {
    switch (s) {
      case Step::Input: step_input(c.R); break;
      case Step::Ple: step_ple(c.R); break;
      case Step::HcAttn: {
        const LayerW& wl = L[static_cast<size_t>(c.layer)];
        bool clr_ffn = false;
#if defined(CX_ARCH_PACK_AMPERE)
        clr_ffn = (c.R == 1 && !tp_dense_active && hc_out_ss4_on() &&
                   cfg.sel.mode == Mode::Default && !cfg.sel.require_batch_invariance &&
                   hc_q8s_will_run(wl.hc_attn) && hc_q8s_will_run(wl.hc_ffn) &&
                   !dense::p15::hc_q8s_r1_dp4a_on());
#endif
        hc_mix(wl.hc_attn, c.R, tp_sync_attn_hc(c.layer), clr_ffn);
        break;
      }
      case Step::Gdn: step_gdn(L[static_cast<size_t>(c.layer)], c.R); break;
      case Step::Qsa: step_qsa(L[static_cast<size_t>(c.layer)], c.R); break;
      case Step::Inject: step_inject(c.layer, c.R); break;
      case Step::HcFfn:
#if defined(CX_ARCH_PACK_AMPERE)
        if (c.kind == WindowKind::Decode && n_ram == 0 && r5_moe_mega_eligible(c.layer, c.R, d_vram_ptr)) {
          r5_hc_ffn_deferred = true;
          break;
        }
#endif
        hc_mix(L[static_cast<size_t>(c.layer)].hc_ffn, c.R, tp_sync_ffn_hc(c.layer));
        break;
      case Step::Moe: step_moe(c.layer, c.R, c.timed); break;
      case Step::Head: step_head(c.R); break;
      case Step::Output: step_output(c.R); break;
      case Step::Count: break;
    }
  }
  void run_step(Step s, StepCtx& c) {
    for (const Track* t : active)
      if (t->step && t->step(s, c)) return;
    builtin(s, c);
  }

  // One window of `kind` with R graph rows: Input, then per layer [Ple] HcAttn Gdn|Qsa Inject HcFfn Moe, then Head
  // Output. Timestamps (timing graphs): s0 at a layer's start, s0+1 after Inject, the Moe step s0+2..s0+5, then the
  // head's two.
  void enqueue_window(WindowKind kind, int R, bool timed) {
    need("kv", kv_format_of(P.kv_mode), R);
    for (const char* op : {"gdn_conv", "gdn_step", "gdn_out_norm", "hc_norm", "hc_mix", "qsa_prep", "qsa_scores", "qsa_select", "qsa_attn",
                           "moe_route", "moe_plan", "moe_pull", "moe_combine", "ple_mix", "argmax"})
      need(op, kAnyFormat, R);
    StepCtx c{*this, kind, R, -1, timed, st};
    stamp(timed, stamp_base(-1) + 2);  // window start
    s1_hc_prenormed = false;
    s1_hc_ss4_bank = 0;
    s1_ffn_ss4_cleared = false;
    r5_reset_hc_state();
    run_step(Step::Input, c);
    for (size_t l = 0; l < L.size(); ++l) {
      c.layer = static_cast<int>(l);
      const int s0 = stamp_base(c.layer);
      stamp(timed, s0);
      if (c.layer == ple_layer) {
        s1_hc_prenormed = false;
        s1_hc_ss4_bank = 0;
        s1_ffn_ss4_cleared = false;
        r5_reset_hc_state();
        run_step(Step::Ple, c);
      }
      run_step(Step::HcAttn, c);
      fused_inject = false;
      run_step(L[l].kind == model::LayerKind::GDN ? Step::Gdn : Step::Qsa, c);
      run_step(Step::Inject, c);
      fused_inject = false;
      stamp(timed, s0 + 1);
      run_step(Step::HcFfn, c);
      run_step(Step::Moe, c);
    }
    c.layer = -1;
    const int sh = stamp_base(-1);
    stamp(timed, sh);
    run_step(Step::Head, c);
    stamp(timed, sh + 1);
    run_step(Step::Output, c);
  }

  int max_capture_rows_ceiling(int R) const {
    int cap_r = std::max(R, pf_r_gemm_on ? pf_r_max_rows : 0);
    for (int k = 0; k < kWindowKinds; ++k) {
      if (!kind_buckets[k].empty()) cap_r = std::max(cap_r, kind_buckets[k].back());
    }
    return cap_r;
  }

  void prewarm_pf_r_for_capture(int R) {
#if defined(CX_ARCH_PACK_AMPERE)
    const int target_r = max_capture_rows_ceiling(R);
    if (target_r >= pf_r_min_rows() || target_r > 16) {
      const int k_max = std::max(pf_r_kmax, D.HCH);
      if (k_max > 0 && (k_max & 31) == 0) {
        vx::arch::ampere_pf_imma_dense::prewarm_capture_ws(cfg.device, target_r, k_max);
      }
    }
#else
    (void)R;
#endif
  }

  // A load-time dispatch failure must end the capture before ConstructionGuard
  // drains the stream. Keep the original exception visible even if cleanup fails.
  template <class F>
  cudaGraphExec_t capture_exec(F&& fn) {
    VX_CK(cudaSetDevice(cfg.device));
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    VX_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    try {
      fn();
      VX_CK(cudaStreamEndCapture(st, &g));
      VX_CK(cudaGraphInstantiateWithFlags(&ge, g, ::vx_fd::graph_inst_flags()));
      keep_or_destroy(g, ge);
      g = nullptr;
      return ge;
    } catch (...) {
      try { throw; }
      catch (const std::exception& e) { std::fprintf(stderr, "gpu: graph capture failed: %s\n", e.what()); }
      catch (...) { std::fprintf(stderr, "gpu: graph capture failed: unknown exception\n"); }
      cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
      const cudaError_t query = cudaStreamIsCapturing(st, &status);
      if (query == cudaSuccess && status != cudaStreamCaptureStatusNone) {
        cudaGraph_t abandoned = nullptr;
        const cudaError_t ended = cudaStreamEndCapture(st, &abandoned);
        if (abandoned) cudaGraphDestroy(abandoned);
        if (ended != cudaSuccess && ended != cudaErrorStreamCaptureInvalidated)
          std::fprintf(stderr, "gpu: failed-capture cleanup: %s\n", cudaGetErrorString(ended));
      } else if (query != cudaSuccess) {
        std::fprintf(stderr, "gpu: failed-capture status unavailable: %s\n", cudaGetErrorString(query));
      }
      if (g) cudaGraphDestroy(g);
      if (ge) cudaGraphExecDestroy(ge);
      throw;  // Existing close still requires real stream completion and track drain.
    }
  }

  void autotune_tc2() {
    if (cfg.sel.mode != Mode::Default || cfg.sel.require_batch_invariance) return;
    kern::dense::tc2_maybe_autotune(st);
    const char* env_gemv = std::getenv("VX_AUTOTUNE_GEMV");
    if (!(env_gemv && *env_gemv && std::atoi(env_gemv) != 0)) return;
    if (!dense_payload_loaded || !normed || !mw || !d_hdr) return;
    int l2_cache_bytes = 0;
    (void)cudaDeviceGetAttribute(&l2_cache_bytes, cudaDevAttrL2CacheSize, cfg.device);
    const size_t l2_flush_bytes = std::max<size_t>(8ULL << 20, static_cast<size_t>(l2_cache_bytes) * 2);
    struct AutotuneGuard {
      void* d_l2_flush = nullptr;
      cudaEvent_t ev0 = nullptr;
      cudaEvent_t ev1 = nullptr;
      ~AutotuneGuard() {
        if (ev1) (void)cudaEventDestroy(ev1);
        if (ev0) (void)cudaEventDestroy(ev0);
        if (d_l2_flush) (void)cudaFree(d_l2_flush);
      }
    } ag;
    if (cudaMalloc(&ag.d_l2_flush, l2_flush_bytes) != cudaSuccess) {
      (void)cudaGetLastError();
      ag.d_l2_flush = nullptr;
    }
    const std::string card_profile_ = cfg.card.profile();
    Registry& reg_ = reg;
    VX_CK(cudaEventCreate(&ag.ev0));
    VX_CK(cudaEventCreate(&ag.ev1));
    exec::WindowHeader hdr_one{1, 1, 1, 0};
    VX_CK(cudaMemcpyAsync(d_hdr, &hdr_one, sizeof(hdr_one), cudaMemcpyHostToDevice, st));
    std::set<uint32_t> timed_formats;
    for (const auto& item : dense_list) {
      const W& w = *item.second;
      if (!w.d || w.ncols <= 0 || w.nrows <= 0 || w.ncols > D.HCH || w.nrows > D.HCH) continue;
      if (!timed_formats.insert(w.type).second) continue;
      const Entry* e = reg_.find("gemv", w.type, 1, cfg.card, cfg.sel);
      if (!e) continue;
      GemvArgs a{};
      a.nseg = 1;
      a.ncols = w.ncols;
      a.total_rows = w.nrows;
      a.seg[0] = {w.d, w.row_bytes, w.nrows, mw, w.nrows, EPI_NONE};
      a.x = normed;
      a.ldx = w.ncols;
      a.hdr = d_hdr;
      a.rows = 1;
      const int t = static_cast<int>(w.type);
      const bool own = e->launcher && !(e->impl == "dense2" && !dense::gemv2_supported(t, a.ncols));
      auto run_one = [&]() {
        if (own) reinterpret_cast<GemvLaunch>(e->launcher)(t, a, 1, st);
        else launch_gemv(t, a, st);
      };
      run_one();
      if (ag.d_l2_flush) VX_CK(cudaMemsetAsync(ag.d_l2_flush, 0, l2_flush_bytes, st));
      VX_CK(cudaEventRecord(ag.ev0, st));
      run_one();
      VX_CK(cudaEventRecord(ag.ev1, st));
      VX_CK(cudaEventSynchronize(ag.ev1));
      float ms = 0.0f;
      VX_CK(cudaEventElapsedTime(&ms, ag.ev0, ag.ev1));
      const double kb = (static_cast<double>(w.nrows) * static_cast<double>(w.row_bytes)) / 1024.0;
      if (ms > 0.0f && kb > 0.0) {
        const double ns_per_kb = (static_cast<double>(ms) * 1e6) / kb;
        CostRecord rec{};
        rec.profile = card_profile_;
        rec.r_lo = 1;
        rec.r_hi = kGemvRows;
        rec.ctx_lo = 0;
        rec.ctx_hi = 0;
        rec.cost = Cost{1.5, ns_per_kb, 0.0, true, "measured: startup gemv micro-timing (L2-flushed)"};
        rec.source = "startup autotune_tc2 / gemv timing";
        (void)reg_.set_measured("gemv", e->impl, w.type, cfg.card, std::move(rec));
      }
    }
    VX_CK(cudaMemsetAsync(d_hdr, 0, sizeof(exec::WindowHeader), st));
    VX_CK(cudaMemsetAsync(mw, 0, static_cast<size_t>(D.HCH) * sizeof(float), st));
    VX_CK(cudaStreamSynchronize(st));
  }

  void capture_graphs() {
    VX_CK(cudaSetDevice(cfg.device));
    autotune_tc2();
    VX_CK(set_qsa_attn_max_smem(P.kv_mode, sel_stride * 4));
    const char* no_s1_gr = std::getenv("VX_NO_S1_GRAPHS");
    const bool external_spec = !cfg.spec_stage && (cfg.loss_mtp_bytes > 0 || cfg.loss_workspace_bytes > 0);
    if ((no_s1_gr && no_s1_gr[0] == '1') || (external_spec && first_stage && last_stage && (!no_s1_gr || no_s1_gr[0] != '0'))) {
      if (first_stage && last_stage) return;
      std::fprintf(stderr, "[vx] note: VX_NO_S1_GRAPHS=1 ignored on pipeline stage [%d..%d)\n", cfg.layer_begin, cfg.layer_end);
    }
    prewarm_pf_r_for_capture(0);
    for (int k = 0; k < kWindowKinds; ++k) {  // kind_buckets: set at load, before the buffers (rows_cap)
      if (external_spec && k == static_cast<int>(WindowKind::Tree)) continue;
      // Attached S2 stages execute exclusively via WindowKind::Tree; skip eager Decode graph capture
      // to save ~180-300 MB/GPU of CUDA Graph exec metadata (window_graph() still captures lazily on demand).
      if (cfg.spec_stage && k == static_cast<int>(WindowKind::Decode)) continue;
      for (int R : kind_buckets[k]) {
        for (int timed = 0; timed < (cfg.timing ? 2 : 1); ++timed) {
          (timed ? tgraphs : graphs)[{k, R}] = capture_exec([&] {
            enqueue_window(static_cast<WindowKind>(k), R, timed != 0);
          });
        }
      }
    }
  }

  static bool prewarm_graphs_on() {
    static const bool on = [] {
      const char* s = std::getenv("VX_PREWARM");
      return s && *s && std::atoi(s) > 0;
    }();
    return on;
  }

  void upload_graphs() {
    if (!prewarm_graphs_on() || !st) return;
    for (const auto& [k, ge] : graphs)
      if (ge) VX_CK(cudaGraphUpload(ge, st));
    for (const auto& [k, ge] : tgraphs)
      if (ge) VX_CK(cudaGraphUpload(ge, st));
    for (const auto& [k, ge] : extra_graphs)
      if (ge) VX_CK(cudaGraphUpload(ge, st));
    VX_CK(cudaStreamSynchronize(st));
  }

  // The engine's owner (S2) calls this once its own graphs are captured as well, before the first window.
  void after_capture() {
    for (const Track* t : active)
      if (t->after_capture) t->after_capture(*this);
    upload_graphs();
    if (after_capture_upload) after_capture_upload(*this);
  }

  // ---- track helpers (hook v1) -------------------------------------------------------------------------------------
  // a track's own graph (S2 commit graph, ...): captured on the engine stream at load, launched by name
  template <class F>
  void capture(const std::string& name, int R, F&& fn) {
    prewarm_pf_r_for_capture(R);
    extra_graphs[{name, R}] = capture_exec([&] { fn(); });
  }
  void launch(const std::string& name, int R, bool sync = true) {
    const auto it = extra_graphs.find({name, R});
    if (it == extra_graphs.end()) fail("gpu: no graph {} for R {}", name, R);
    VX_CK(cudaGraphLaunch(it->second, st));
    if (sync) VX_CK(cudaStreamSynchronize(st));
  }
  // device memory a track holds, in the load report's ledger line
  void ledger_extra(const std::string& name, uint64_t bytes) { ledger_note += std::format(" + {} {:.1f} MB", name, bytes / 1e6); }

  // ---- PLE n-gram rows (ref: ple) -----------------------------------------------------------------------------------
  // tail = the last min(ple_ngram, pos + 1) tokens of the row's history, ending with its own token at `pos`;
  // last_eos = the last EOS position before pos
  void ple_ids_for(const std::vector<int32_t>& tail, int pos, int last_eos, int64_t* ids) const {
    if (ple_ngram < 2 || static_cast<int>(ple_mult.size()) < ple_ngram ||
        static_cast<int>(ple_sizes.size()) < ple_rows || static_cast<int>(ple_off.size()) < ple_rows)
      fail("gpu: invalid PLE metadata (ngram={}, rows={})", ple_ngram, ple_rows);
    const int seg = last_eos + 1;  // after the last EOS strictly before pos (virtual EOS before position 0)
    std::vector<int64_t> shifted(static_cast<size_t>(ple_ngram));
    for (int s = 0; s < ple_ngram; ++s)
      shifted[static_cast<size_t>(s)] =
          (pos - seg >= s && static_cast<size_t>(s) < tail.size()) ? tail[tail.size() - 1 - static_cast<size_t>(s)] : eos;
    int head_i = 0;
    for (int n = 2; n <= ple_ngram; ++n) {
      uint64_t m = static_cast<uint64_t>(shifted[0]) * static_cast<uint64_t>(ple_mult[0]);
      for (int k = 1; k < n; ++k) m ^= static_cast<uint64_t>(shifted[k]) * static_cast<uint64_t>(ple_mult[k]);
      for (int h = 0; h < ple_heads_per; ++h, ++head_i) {
        const int64_t mod = ple_sizes[head_i];
        int64_t r = static_cast<int64_t>(m) % mod;
        if (r < 0) r += mod;
        ids[head_i] = r + ple_off[head_i];
      }
    }
  }
  // the PLE rows of a window: direct I/O through the row cache, or the mapped file (Config::ple_direct = false)
  void ple_gather(const std::vector<int64_t>& ids, const std::vector<uint8_t*>& dst) {
    for (size_t k = 0; k < ids.size(); ++k) {
      if (ids[k] < 0 || ids[k] >= ple_table_rows)
        fail("gpu: PLE row id {} out of range [0, {})", ids[k], ple_table_rows);
    }
    if (ple_reader) {
      ple_reader->gather(ids.data(), dst.data(), static_cast<int>(ids.size()));
      return;
    }
    for (size_t k = 0; k < ids.size(); ++k)
      std::memcpy(dst[k], ple_tab + static_cast<uint64_t>(ids[k]) * ple_row_bytes, static_cast<size_t>(ple_row_bytes));
  }

  // ---- one window (hook v1) ----------------------------------------------------------------------------------------
  // Rows with kRowCommit advance their request (history, position, last EOS) after the window, in row order, whoever
  // executed it; the rows of one request that commit must sit at its next positions. Other rows (speculative) leave the
  // request alone: the track that serves them commits through its own path.
  void check_rows(const WindowIn& w) const {
    std::map<int, int> commits;  // request -> commit rows so far in this window
    for (size_t i = 0; i < w.rows.size(); ++i) {
      const exec::Row& r = w.rows[i];
      if (r.req < 0 || r.req >= static_cast<int>(reqs.size()) || !reqs[r.req].used) fail_request(r.req, "gpu: row {} names a closed request", i);
      if (r.token < 0 || r.token >= D.vocab) fail_request(r.req, "gpu: token {} outside the vocabulary", r.token);
      if (r.pos < 0) fail_request(r.req, "gpu: row {} has negative position {}", i, r.pos);
      if (r.parent < -1 || r.parent >= static_cast<int>(i)) fail_request(r.req, "gpu: row {} has parent {} (must be -1 or < {})", i, r.parent, i);
      const Req& q = reqs[r.req];
      if (w.kind == WindowKind::Decode) {
        for (size_t j = 0; j < i; ++j)
          if (w.rows[j].req == r.req) fail_request(r.req, "gpu: request {} twice in one T = 1 window", r.req);
        if (r.parent != -1 || !(r.flags & exec::kRowCommit)) fail_request(r.req, "gpu: decode row {} must be a committed chain head", i);
      }
      if (r.flags & exec::kRowCommit) {
        const int c = commits[r.req]++;
        if (r.pos != q.pos + c) fail_request(r.req, "gpu: commit row {} of request {} at position {}, expected {}", i, r.req, r.pos, q.pos + c);
      }
      if (r.pos >= cfg.max_context) fail_request(r.req, "gpu: request {} reached the context {}", r.req, cfg.max_context);
    }
  }

  // The host side of a window's inputs (hook v1, S4 request): header, rows, groups, each row's embedding row and PLE
  // rows into the pinned input that the graphs' Input step copies. PLE rows follow the row's history = the committed
  // history + the tokens on its parent chain inside the window. A track that executes a window itself (Prefill, Mixed)
  // calls this for the rows it runs through the decode steps (at most max_rows).
  void fill_inputs(const WindowIn& w) {
    const int n = static_cast<int>(w.rows.size());
    const int ng = w.groups.empty() ? n : static_cast<int>(w.groups.size());
    if (n > rows_cap) fail("gpu: {} rows to fill, the window input holds {}", n, rows_cap);
    if (ng > rows_cap) fail("gpu: {} row groups, the window holds {}", ng, rows_cap);
    auto* hdr = reinterpret_cast<exec::WindowHeader*>(h_in);
    auto* hr = reinterpret_cast<exec::Row*>(h_in + sizeof(exec::WindowHeader));
    auto* hg = reinterpret_cast<exec::RowGroup*>(h_in + groups_off);
    *hdr = {n, ng, ++epoch, 0};
    auto* hc = reinterpret_cast<exec::WindowHeader*>(h_in + chunk_off);  // the window's 8-row chunks (per_chunk)
    for (int c = 0; c * kGemvRows < rows_cap; ++c) hc[c] = {std::clamp(n - c * kGemvRows, 0, kGemvRows), ng, epoch, 0};
    const bool tree_stage_fast = s7_opt_env() && w.kind == WindowKind::Tree && cfg.spec_stage != nullptr;
    if (tree_stage_fast) {
      for (int i = 0; i < n; ++i) {
        const exec::Row& r = w.rows[static_cast<size_t>(i)];
        hr[i] = r;
        hg[i] = w.groups.empty() ? exec::RowGroup{i, 1, r.req, exec::GroupKind::Decode} : exec::RowGroup{};
      }
      for (int g = 0; g < static_cast<int>(w.groups.size()); ++g) hg[g] = w.groups[static_cast<size_t>(g)];
      return;
    }
    std::vector<std::vector<int32_t>> tail(static_cast<size_t>(n));  // last ple_ngram tokens of each row's history
    std::vector<int> last_eos(static_cast<size_t>(n));
    std::vector<int64_t> pids;  // PLE rows of the whole window, read in one batch
    std::vector<uint8_t*> pdst;
    for (int i = 0; i < n; ++i) {
      const exec::Row& r = w.rows[static_cast<size_t>(i)];
      const Req& q = reqs[r.req];
      const size_t pi = static_cast<size_t>(r.parent), ui = static_cast<size_t>(i);
      if (r.parent < 0) {
        const size_t keep = std::min(q.hist.size(), static_cast<size_t>(std::max(ple_ngram - 1, 0)));
        tail[ui].assign(q.hist.end() - static_cast<std::ptrdiff_t>(keep), q.hist.end());
      } else {
        tail[ui] = tail[pi];
      }
      last_eos[ui] = r.parent < 0 ? q.last_eos : last_eos[pi];
      if (r.parent >= 0 && w.rows[pi].token == eos) last_eos[ui] = w.rows[pi].pos;
      tail[ui].push_back(r.token);
      if (static_cast<int>(tail[ui].size()) > ple_ngram) tail[ui].erase(tail[ui].begin());
      hr[i] = r;
      hg[i] = w.groups.empty() ? exec::RowGroup{i, 1, r.req, exec::GroupKind::Decode} : exec::RowGroup{};
      if (first_stage || !s7_opt_env())
        std::memcpy(h_in + embd_off + embd_stride * i, embd_host + static_cast<uint64_t>(r.token) * embd_row_bytes,
                    static_cast<size_t>(embd_row_bytes));
      if (ple_layer >= 0) {
        if (d_ple_tab != nullptr) {
          auto* id_dst = reinterpret_cast<int64_t*>(h_in + ple_off_b + ple_id_stride * i);
          ple_ids_for(tail[ui], r.pos, last_eos[ui], id_dst);
          for (int h = 0; h < ple_rows; ++h) {
            if (id_dst[h] < 0 || id_dst[h] >= ple_table_rows)
              fail("gpu: PLE row id {} out of range [0, {})", id_dst[h], ple_table_rows);
          }
        } else {
          const size_t k0 = pids.size();
          pids.resize(k0 + static_cast<size_t>(ple_rows));
          ple_ids_for(tail[ui], r.pos, last_eos[ui], pids.data() + k0);
          for (int h = 0; h < ple_rows; ++h) pdst.push_back(h_in + ple_off_b + ple_stride * i + static_cast<size_t>(h) * ple_row_bytes);
        }
      }
    }
    if (!pids.empty()) {
      const uint64_t t0 = platform::now_ns();
      ple_gather(pids, pdst);
      ple_us += static_cast<double>(platform::now_ns() - t0) * 1e-3;
      ++ple_windows;
    }
    for (int g = 0; g < static_cast<int>(w.groups.size()); ++g) hg[g] = w.groups[static_cast<size_t>(g)];
  }

  // The graph of a window's kind and size (the smallest bucket that holds its rows).
  cudaGraphExec_t window_graph(const WindowIn& w, bool timed) {
    const int n = static_cast<int>(w.rows.size());
    const int k = static_cast<int>(w.kind);
    const std::vector<int>& bl = kind_buckets[k];
    if (bl.empty()) fail("gpu: no graphs for window kind {} (no track in this build serves it)", k);
    if (n > bl.back()) fail_resource(w.rows.empty() ? -1 : w.rows.back().req, "gpu: window of {} rows, the largest bucket of kind {} is {}", n, k, bl.back());
    if (timed && !cfg.timing) fail("gpu: timing graphs were not captured (Config::timing)");
    int R = bl.back();
    for (int b : bl)
      if (b >= n) {
        R = b;
        break;
      }
    auto& gm = timed ? tgraphs : graphs;
    const bool want_lg = (graph_key_offset >= kLangGuardKey);
    const int var_off = want_lg ? (graph_key_offset - kLangGuardKey) : graph_key_offset;
    if (want_lg) {
      const int eff_var = (var_off != 0 && gm.find({k, R + var_off}) != gm.end()) ? var_off : 0;
      const int target_key = R + eff_var + kLangGuardKey;
      auto it = gm.find({k, target_key});
      if (it == gm.end()) {
        VX_CK(cudaStreamSynchronize(st));
        prewarm_pf_r_for_capture(R);
        struct CapGuard {
          bool& lg;
          int& vo;
          bool old_lg;
          int old_vo;
          ~CapGuard() { lg = old_lg; vo = old_vo; }
        } cg{cap_lang_guard_pass, cap_variant_offset, cap_lang_guard_pass, cap_variant_offset};
        cap_lang_guard_pass = true;
        cap_variant_offset = eff_var;
        it = gm.emplace(std::pair{k, target_key}, capture_exec([&] {
          enqueue_window(static_cast<WindowKind>(k), R, timed);
        })).first;
      }
      return it->second;
    }
    if (var_off != 0) {
      if (const auto it = gm.find({k, R + var_off}); it != gm.end()) return it->second;
    }
    auto it = gm.find({k, R});
    if (it == gm.end()) {
      prewarm_pf_r_for_capture(R);
      it = gm.emplace(std::pair{k, R}, capture_exec([&] {
        enqueue_window(static_cast<WindowKind>(k), R, timed);
      })).first;
    }
    return it->second;
  }
  const Track* executing_track(WindowKind kind) const {
    for (const Track* t : active)
      if (t->run_window && t->serves && t->serves(kind)) return t;
    return nullptr;
  }

  void ensure_window_kv_pages(const WindowIn& w) {
    if (!kv_pool.enabled || w.rows.empty()) return;
    struct Span { int min_pos = INT_MAX, max_end = 0; };
    std::map<int, Span> spans;
    for (const auto& r : w.rows) {
      if (r.req < 0 || r.req >= static_cast<int>(reqs.size())) continue;
      auto& sp = spans[r.req];
      sp.min_pos = std::min(sp.min_pos, r.pos);
      sp.max_end = std::max(sp.max_end, r.pos + 1);
    }
    for (const auto& [rq, sp] : spans)
      ensure_kv_pages(rq, sp.max_end, sp.min_pos == INT_MAX ? -1 : sp.min_pos);
  }

  void prepare_window(const WindowIn& w, bool timed) {
    require_ready();
    if (!close_ctl.accepts_work()) fail("gpu: engine {} is closing", engine_id);
    if (!cfg.prefill_allowed && (w.kind == WindowKind::Prefill || w.kind == WindowKind::Mixed))
      fail("gpu: caller did not declare prefill capability before placement");
    if (w.rows.empty()) return;
    if (!executing_track(w.kind)) {
      const int n = static_cast<int>(w.rows.size());
      const int k = static_cast<int>(w.kind);
      const std::vector<int>& bl = kind_buckets[k];
      if (bl.empty()) fail("gpu: no graphs for window kind {} (no track in this build serves it)", k);
      if (n > bl.back()) fail_request(-1, "gpu: window of {} rows, the largest bucket of kind {} is {}", n, k, bl.back());
      if (timed && !cfg.timing) fail("gpu: timing graphs were not captured (Config::timing)");
    }
    check_rows(w);
    ensure_window_kv_pages(w);
  }

  void run_window(const WindowIn& w, StepOut& out, bool timed) {
    require_ready();
    VX_CK(cudaSetDevice(cfg.device));
    if (!close_ctl.accepts_work()) fail("gpu: engine {} is closing", engine_id);
    if (!cfg.prefill_allowed && (w.kind == WindowKind::Prefill || w.kind == WindowKind::Mixed))
      fail("gpu: caller did not declare prefill capability before placement");
    const int n = static_cast<int>(w.rows.size());
    out.next.clear();
    out.verify.clear();  // filled by the track whose sampler ran in this window (end_window)
    out.logits.clear();
    out.hyper.clear();
    if (n <= 0) return;
    // a track that executes this kind of window itself (S4: Prefill / Mixed) - it fills `out` and the inputs it needs
    if (const Track* exec_by = executing_track(w.kind)) {
      check_rows(w);
      ensure_window_kv_pages(w);
      size_t begun_n = 0;
      bool finished_tracks = false;
      try {
        for (const Track* t : active) {
          if (t->begin_window) t->begin_window(*this, w);
          ++begun_n;
        }
        if (!exec_by->run_window(*this, w, out)) fail("gpu: track {} did not run a window of kind {}", exec_by->name, static_cast<int>(w.kind));
        finished_tracks = true;
        finish_window(w, out, false);
        return;
      } catch (...) {
        if (!finished_tracks) {
          for (size_t ti = begun_n; ti-- > 0;)
            if (active[ti]->abort_window) active[ti]->abort_window(*this, false);
        }
        clear_attached_spec_state();
        throw;
      }
    }
    begin_run(w, timed);
    end_run(w, out, timed);
  }

  void stage_run(const WindowIn& w, bool timed) {
    require_ready();
    VX_CK(cudaSetDevice(cfg.device));
    if (!close_ctl.accepts_work()) fail("gpu: engine {} is closing", engine_id);
    if (run_staged) fail("gpu: engine {} already has a staged window awaiting launch or abort", engine_id);
    if (w.rows.empty()) return;
    if (executing_track(w.kind))
      fail("gpu: stage_run: windows of kind {} are executed by a track (use run_window)", static_cast<int>(w.kind));
    check_rows(w);
    ensure_window_kv_pages(w);
    graph_key_offset = (w.kind == WindowKind::Decode && cfg.lang_guard_standby && has_lang_guard_dev() &&
                        any_lang_guard_slot_active())
                           ? kLangGuardKey
                           : 0;
    cudaGraphExec_t g = window_graph(w, timed);
    if (before_stage) before_stage(*this);
    fill_inputs(w);
    size_t begun_n = 0;
    try {
      const int pre_off = graph_key_offset;
      for (const Track* t : active) {
        if (t->begin_window) t->begin_window(*this, w);
        ++begun_n;
      }
      if (graph_key_offset != pre_off) g = window_graph(w, timed);
    } catch (...) {
      for (size_t ti = begun_n; ti-- > 0;)
        if (active[ti]->abort_window) active[ti]->abort_window(*this, true);
      clear_attached_spec_state();
      throw;
    }
    staged_graph = g;
    staged_begun_n = begun_n;
    run_staged = true;
  }

  void launch_staged_run() {
    require_ready();
    if (!run_staged) return;
    VX_CK(cudaSetDevice(cfg.device));
    const cudaGraphExec_t g = staged_graph;
    const size_t begun_n = staged_begun_n;
    staged_graph = nullptr;
    staged_begun_n = 0;
    run_staged = false;
    try {
      VX_CK(cudaGraphLaunch(g, st));
      (void)cudaStreamQuery(st);
    } catch (...) {
      for (size_t ti = begun_n; ti-- > 0;)
        if (active[ti]->abort_window) active[ti]->abort_window(*this, true);
      clear_attached_spec_state();
      throw;
    }
  }

  void abort_staged_run() noexcept {
    if (!run_staged) return;
    const size_t begun_n = staged_begun_n;
    staged_graph = nullptr;
    staged_begun_n = 0;
    run_staged = false;
    int prev = -1;
    const bool restore = (cudaGetDevice(&prev) == cudaSuccess && prev != cfg.device);
    if (restore) (void)cudaSetDevice(cfg.device);
    for (size_t ti = begun_n; ti-- > 0;) {
      if (active[ti]->abort_window) {
        try {
          active[ti]->abort_window(*this, true);
        } catch (...) {
        }
      }
    }
    clear_attached_spec_state();
    if (restore) (void)cudaSetDevice(prev);
  }

  void abort_unstaged_window() noexcept {
    int prev = -1;
    const bool restore = (cudaGetDevice(&prev) == cudaSuccess && prev != cfg.device);
    if (restore) (void)cudaSetDevice(cfg.device);
    for (size_t ti = active.size(); ti-- > 0;) {
      if (active[ti]->abort_window) {
        try {
          active[ti]->abort_window(*this, true);
        } catch (...) {
        }
      }
    }
    clear_attached_spec_state();
    if (restore) (void)cudaSetDevice(prev);
  }

  void advance_epoch_to(uint32_t target_ep) noexcept {
    if (epoch < target_ep) epoch = target_ep;
  }

  std::vector<Engine::ReqStateSnap> snapshot_window_requests(const WindowIn& w) const {
    std::vector<Engine::ReqStateSnap> snaps;
    std::vector<int> seen;
    for (const auto& r : w.rows) {
      if (r.req < 0 || r.req >= static_cast<int>(reqs.size()) || !reqs[static_cast<size_t>(r.req)].used) continue;
      if (std::find(seen.begin(), seen.end(), r.req) != seen.end()) continue;
      seen.push_back(r.req);
      const Req& q = reqs[static_cast<size_t>(r.req)];
      snaps.push_back({r.req, q.pos, q.last_eos, q.hist});
    }
    return snaps;
  }

  void restore_window_requests(const std::vector<Engine::ReqStateSnap>& snaps) noexcept {
    for (const auto& s : snaps) {
      if (s.req < 0 || s.req >= static_cast<int>(reqs.size()) || !reqs[static_cast<size_t>(s.req)].used) continue;
      Req& q = reqs[static_cast<size_t>(s.req)];
      q.pos = s.pos;
      q.last_eos = s.last_eos;
      q.hist = s.hist;
    }
  }

  // S7: the first half of a graph window - stage inputs/begin_window, then launch graph (no wait)
  void begin_run(const WindowIn& w, bool timed) {
    stage_run(w, timed);
    launch_staged_run();
  }

  // S7: the second half - wait for the stream, outputs, end_window, commit, timing
  void end_run(const WindowIn& w, StepOut& out, bool timed) {
    require_ready();
    VX_CK(cudaSetDevice(cfg.device));
    const int n = static_cast<int>(w.rows.size());
    out.next.clear();
    out.verify.clear();
    out.logits.clear();
    out.hyper.clear();
    if (n <= 0) return;
    bool sync_attempted = false;
    bool sync_ok = false;
    try {
      if (before_sync) before_sync(*this);
      sync_attempted = true;
      VX_CK(cudaStreamSynchronize(st));
      sync_ok = true;
      out.next.assign(h_out, h_out + n);
      out.logits.assign(static_cast<size_t>(n), {});
      out.hyper.assign(static_cast<size_t>(n), {});
      for (int i = 0; i < n; ++i) {
        const uint32_t f = w.rows[static_cast<size_t>(i)].flags;
        if ((f & exec::kRowLogits) && last_stage) {
          out.logits[static_cast<size_t>(i)].resize(static_cast<size_t>(D.vocab));
          VX_CK(cudaMemcpy(out.logits[static_cast<size_t>(i)].data(), logits + static_cast<size_t>(i) * D.vocab,
                           static_cast<size_t>(D.vocab) * 4, cudaMemcpyDeviceToHost));
        }
        if (f & exec::kRowHyper) {
          out.hyper[static_cast<size_t>(i)].resize(static_cast<size_t>(D.HCH));
          VX_CK(cudaMemcpy(out.hyper[static_cast<size_t>(i)].data(), hyper + static_cast<size_t>(i) * D.HCH, static_cast<size_t>(D.HCH) * 4,
                           cudaMemcpyDeviceToHost));
        }
      }
      finish_window(w, out, timed);
    } catch (...) {
      const auto primary_err = std::current_exception();
      std::exception_ptr sync_err;
      if (!sync_attempted) {
        const cudaError_t se = cudaStreamSynchronize(st);
        if (se == cudaSuccess) {
          sync_ok = true;
        } else {
          int dev = cfg.device;
          if (cudaGetDevice(&dev) != cudaSuccess) {
            (void)cudaGetLastError();
            dev = cfg.device;
          }
          try {
            fail_device(dev, "CUDA cudaStreamSynchronize(st) at {}:{}: {}",
                        vx_file_basename(__FILE__), __LINE__, cudaGetErrorString(se));
          } catch (...) {
            sync_err = std::current_exception();
          }
        }
      }
      if (sync_ok) {
        for (size_t ti = active.size(); ti-- > 0;)
          if (active[ti]->abort_window) active[ti]->abort_window(*this, false);
      }
      clear_attached_spec_state();
      if (sync_err) std::rethrow_exception(sync_err);
      std::rethrow_exception(primary_err);
    }
  }

  // end_window runs before advancing committed request history/position so track failures leave request state untouched
  void finish_window(const WindowIn& w, StepOut& out, bool timed) {
    const int n = static_cast<int>(w.rows.size());
    const bool exec_by = executing_track(w.kind) != nullptr;
    for (const Track* t : active)
      if (t->end_window) t->end_window(*this, w, out);
    // Attached Tree windows commit only after S2 accepts a path on every PP
    // stage. The root is part of that path; advancing it here would commit twice.
    const bool accepted_path_commit = w.kind == WindowKind::Tree && cfg.spec_stage;
    for (int i = 0; !accepted_path_commit && i < n; ++i) {
      const exec::Row& r = w.rows[static_cast<size_t>(i)];
      if (!(r.flags & exec::kRowCommit)) continue;
      Req& q = reqs[r.req];
      q.hist.push_back(r.token);
      if (r.token == eos) q.last_eos = q.pos;
      ++q.pos;
    }
    if (timed && !exec_by) {
      std::vector<unsigned long long> ts(n_stamps);
      VX_CK(cudaMemcpy(ts.data(), d_stamps, ts.size() * 8, cudaMemcpyDeviceToHost));
      const size_t hs0 = L.size() * kStampsPerLayer;
      for (size_t l = 0; l < L.size(); ++l) {
        const unsigned long long* t = &ts[l * kStampsPerLayer];
        t_sum[l].attn += static_cast<double>(t[1] - t[0]) * 1e-3;
        t_sum[l].route += static_cast<double>(t[2] - t[1]) * 1e-3;
        t_sum[l].pull += static_cast<double>(t[3] - t[2]) * 1e-3;
        t_sum[l].experts += static_cast<double>(t[4] - t[3]) * 1e-3;
        const unsigned long long t_end = l + 1 < L.size() ? ts[(l + 1) * kStampsPerLayer] : ts[hs0];
        t_sum[l].shared += static_cast<double>(t_end - t[4]) * 1e-3;
      }
      head_us += static_cast<double>(ts[hs0 + 1] - ts[hs0]) * 1e-3;
      ++t_steps;
      if (last_head_end && ts[hs0 + 2] > last_head_end) gap_us += static_cast<double>(ts[hs0 + 2] - last_head_end) * 1e-3, ++gap_n;
      last_head_end = ts[hs0 + 1];
    } else {
      last_head_end = 0;  // an untimed window in between: the next gap would include it
    }
  }

  // S1's decode API: one T = 1 row per request, as a Decode window
  void step(const std::vector<StepRow>& rows, std::vector<int32_t>& next, std::vector<std::vector<float>>* lg, bool timed) {
    require_ready();
    VX_CK(cudaSetDevice(cfg.device));
    const int n = static_cast<int>(rows.size());
    if (n <= 0) return;
    if (n > buckets.back()) fail_request(-1, "gpu: window of {} rows, the largest Decode bucket is {}", n, buckets.back());
    WindowIn w;
    for (int i = 0; i < n; ++i) {
      const StepRow& s = rows[static_cast<size_t>(i)];
      if (s.req < 0 || s.req >= static_cast<int>(reqs.size()) || !reqs[s.req].used)
        fail_request(s.req, "gpu: row {} names a closed request", i);
      w.rows.push_back({s.req, reqs[s.req].pos, 0, -1, s.token, exec::kRowCommit | (s.want_logits ? exec::kRowLogits : 0u)});
    }
    StepOut out;
    run_window(w, out, timed);
    next = std::move(out.next);
    if (lg) *lg = std::move(out.logits);
  }

  int open_request() {
    require_ready();
    if (!close_ctl.accepts_work()) fail("gpu: engine {} is closing", engine_id);
    for (size_t i = 0; i < reqs.size(); ++i)
      if (!reqs[i].used) {
        int prev = 0;
        VX_CK(cudaGetDevice(&prev));
        if (prev != cfg.device) VX_CK(cudaSetDevice(cfg.device));
        reclaim_slot_lend_for(static_cast<int>(i), -1);
        reqs[i] = {};
        reqs[i].used = true;
        try {
          if (kv_pool.enabled) {
            kv_release_slot(static_cast<int>(i));
            if (kv_pool.upfront_single && !kv_pool.evict_cb)
              ensure_kv_pages(static_cast<int>(i), D.max_pages * D.page);
            else
              ensure_kv_pages(static_cast<int>(i), 1, 0);
          }
          // the slot's state is cleared on the engine stream, ordered with its windows (S4 note: a default-stream memset is
          // not ordered with the non-blocking stream)
          const size_t s = i;
          VX_CK(cudaMemsetAsync(P.gdn_state + s * n_gdn * D.v_heads * D.kd * D.vd, 0, static_cast<size_t>(n_gdn) * D.v_heads * D.kd * D.vd * 4, st));
          if (P.gdn_state_f16 != nullptr) {
            VX_CK(cudaMemsetAsync(P.gdn_state_f16 + s * n_gdn * D.v_heads * D.kd * D.vd, 0,
                                  static_cast<size_t>(n_gdn) * D.v_heads * D.kd * D.vd * sizeof(__half), st));
          }
          VX_CK(cudaMemsetAsync(P.gdn_conv + s * n_gdn * 3 * D.conv_dim, 0, static_cast<size_t>(n_gdn) * 3 * D.conv_dim * 4, st));
          VX_CK(cudaMemsetAsync(P.ple_hist + s * 9 * D.HCH, 0, static_cast<size_t>(9) * D.HCH * 4, st));
          VX_CK(cudaMemsetAsync(P.raw_keys + s * n_qsa * 4 * D.ix_dim, 0, static_cast<size_t>(n_qsa) * 4 * D.ix_dim * 4, st));
          if (s < slot_rope_delta.size()) {
            slot_rope_delta[s] = 0;
            if (d_slot_rope_delta) VX_CK(cudaMemsetAsync(d_slot_rope_delta + s, 0, sizeof(int32_t), st));
          }
          set_slot_lang_guard(static_cast<int>(i), false);
        } catch (...) {
          try {
            if (kv_pool.enabled) kv_release_slot(static_cast<int>(i));
          } catch (...) {
          }
          reqs[i] = {};
          if (prev != cfg.device) (void)cudaSetDevice(prev);
          throw;
        }
        if (prev != cfg.device) VX_CK(cudaSetDevice(prev));
        return static_cast<int>(i);
      }
    return -1;
  }

  void set_slot_lang_guard_code(int req, int32_t code) {
    if (!d_lang_slot_on || req < 0 || static_cast<size_t>(req) >= h_lang_slot_on.size()) return;
    if (h_lang_slot_on[static_cast<size_t>(req)] == code) return;
    h_lang_slot_on[static_cast<size_t>(req)] = code;
    int prev = 0;
    VX_CK(cudaGetDevice(&prev));
    if (prev != cfg.device) VX_CK(cudaSetDevice(cfg.device));
    VX_CK(cudaMemcpyAsync(d_lang_slot_on + req, &h_lang_slot_on[static_cast<size_t>(req)], sizeof(int32_t), cudaMemcpyHostToDevice, st));
    if (prev != cfg.device) VX_CK(cudaSetDevice(prev));
  }
  void set_slot_lang_guard(int req, bool on) { set_slot_lang_guard_code(req, on ? 1 : 0); }

  void close_request_slot(int req) {
    if (req >= 0 && req < static_cast<int>(reqs.size())) {
      set_slot_lang_guard(req, false);
      reqs[static_cast<size_t>(req)].used = false;
      reqs[static_cast<size_t>(req)].hist.clear();
      if (static_cast<size_t>(req) < slot_rope_delta.size()) slot_rope_delta[static_cast<size_t>(req)] = 0;
      if (kv_pool.enabled) kv_release_slot(req);
      if (slot_lend_cb && close_ctl.accepts_work()) {
        try {
          sync_idle_slot_lend(-1, /*allow_kv_tail=*/true, /*allow_open_now=*/false, /*force_update=*/false);
        } catch (...) {
        }
      }
    }
  }

  void set_request_position(int req, int pos, int last_eos, const std::vector<int32_t>& hist) {
    if (req < 0 || req >= static_cast<int>(reqs.size()) || !reqs[static_cast<size_t>(req)].used)
      fail("gpu: set_position on closed request {}", req);
    if (pos < 0 || pos > cfg.max_context)
      fail("gpu: set_position pos={} outside [0, {}]", pos, cfg.max_context);
    if (last_eos < -1 || (pos == 0 ? last_eos != -1 : last_eos >= pos))
      fail("gpu: set_position last_eos={} invalid for pos={}", last_eos, pos);
    if (kv_pool.enabled) {
      const int keep_pages = pos > 0 ? std::min(D.max_pages, (pos + D.page - 1) / D.page) : 0;
      kv_release_slot(req, std::max(1, keep_pages));
      ensure_kv_pages(req, std::max(1, std::min(cfg.max_context, pos + 1)), std::min(pos, cfg.max_context));
    }
    Req& q = reqs[static_cast<size_t>(req)];
    q.pos = pos;
    q.last_eos = last_eos;
    q.hist = hist;
  }

  std::string report() const {
    int prev = 0;
    const bool got_dev = (cudaGetDevice(&prev) == cudaSuccess);
    if (!got_dev) (void)cudaGetLastError();
    const bool switched = got_dev && prev != cfg.device && (cudaSetDevice(cfg.device) == cudaSuccess);
    struct DevRestore {
      int prev;
      bool switched;
      ~DevRestore() {
        if (switched) (void)cudaSetDevice(prev);
      }
    } dev_restore{prev, switched};
    size_t free_b = 0, total_b = 0;
    (void)cudaMemGetInfo(&free_b, &total_b);
    cudaDeviceProp pr{};
    cudaGetDeviceProperties(&pr, cfg.device);
    std::string s;
    s += std::format("device {} ({}, {:.1f} GB, {} SMs, build {}), VRAM held by vx {:.2f} GB, free {:.2f} GB\n", cfg.device, pr.name, total_b / 1e9,
                     pr.multiProcessorCount, platform::build_id(), dev_bytes / 1e9, free_b / 1e9);
    if (prefill_reserve_bytes)  // what is left for S4's deferred prefill workspace once everything is allocated
      s += std::format("  deferred S4 workspace {:.3f} GB: free at load end {:.3f} GB ({:+.3f} GB beside it)\n",
                       prefill_reserve_bytes / 1e9, free_b / 1e9, (static_cast<double>(free_b) - prefill_reserve_bytes) / 1e9);
    s += std::format("  dense {:.3f} GB, request pools {:.3f} GB ({} slots x {} ctx), buffers {:.3f} GB, miss staging {:.3f} GB\n",
                     dense_bytes / 1e9, pool_bytes / 1e9, cfg.max_requests, cfg.max_context, buf_bytes / 1e9, staging_bytes / 1e9);
    s += std::format("  experts: VRAM {} ({:.2f} GB), pinned RAM {} ({:.2f} GB); link H2D {:.2f} GB/s, D2H {:.2f} GB/s, HBM copy {:.0f} GB/s (at load)\n",
                     n_resident, expert_vram_bytes / 1e9, n_ram, expert_ram_bytes / 1e9, link_gbs, link_d2h_gbs, hbm_gbs);
    if (!first_stage || !last_stage)
      s += std::format("  pipeline stage: model layers [{}, {}) of {}{}{}\n", lb, le, n_model_layers, first_stage ? ", embeds the input" : "",
                       last_stage ? ", holds the head" : "");
    s += std::format("  card {} class {} cost profile {}, mode {}\n", cfg.card.label(), cfg.card.cls(), cfg.card.profile(),
                     cfg.sel.mode == Mode::Exact ? "exact" : cfg.sel.mode == Mode::Reproducible ? "reproducible" : "default");
    s += "  " + ledger_note + (ple_reader ? std::format(" + PLE row cache {:.3f} GB (host)", ple_reader->cache_bytes() / 1e9) : std::string()) + "\n";
    if (!ple_note.empty()) s += "  " + ple_note + "\n";
    if (!hcq8_note.empty()) s += "  " + hcq8_note + "\n";
    if (!dense_rq_note.empty()) s += "  " + dense_rq_note + "\n";
    if (!dense_note.empty()) s += "  " + dense_note + "\n";
    s += "  " + use_note() + "\n";
    if (!compat_used.empty()) {
      std::string clist;
      for (const auto& [cop, cfmt] : compat_used) {
        if (!clist.empty()) clist += ", ";
        clist += cop + " " + (cfmt == kAnyFormat ? std::string("any") : std::string(ggml_type_name(cfmt)));
      }
      s += "  compat kernels: " + clist + " [kcheck-verified, model-level KL unmeasured]\n";
    }
    s += "  " + place_note + "\n  graphs: R buckets";
    for (int b : buckets) s += std::format(" {}", b);
    for (int k = 1; k < kWindowKinds; ++k)
      if (!kind_buckets[k].empty()) {
        s += std::format(", kind {}:", k);
        for (int b : kind_buckets[k]) s += std::format(" {}", b);
      }
    s += cfg.timing ? " (+ timing variants)\n" : "\n";
    s += "  tracks:" + (track_note.empty() ? std::string(" none") : track_note) + "\n";
    if (prefer_note.empty()) {
      s += "  families (non-S1 preference): S1 everywhere\n";
    } else if (prefer_note.size() <= 256) {
      s += "  families (non-S1 preference):" + prefer_note + "\n";
    } else {
      std::map<std::string, int> by_impl;
      size_t total = 0;
      size_t p = 0;
      while (p < prefer_note.size()) {
        while (p < prefer_note.size() && prefer_note[p] == ' ') ++p;
        const size_t op_end = prefer_note.find(' ', p);
        if (op_end == std::string::npos) break;
        p = op_end + 1;
        while (p < prefer_note.size() && prefer_note[p] == ' ') ++p;
        const size_t tok_end = prefer_note.find(' ', p);
        const std::string_view tok(prefer_note.data() + p, (tok_end == std::string::npos ? prefer_note.size() : tok_end) - p);
        if (const size_t arr = tok.find("->"); arr != std::string_view::npos) {
          ++by_impl[std::string(tok.substr(arr + 2))];
          ++total;
        }
        if (tok_end == std::string::npos) break;
        p = tok_end + 1;
      }
      s += std::format("  families (non-S1 preference): {} overrides (", total);
      bool first = true;
      for (const auto& [impl, cnt] : by_impl) {
        if (!first) s += ", ";
        first = false;
        s += std::format("{}={}", impl, cnt);
      }
      s += ")\n";
    }
    return s;
  }

  // What the graphs run and its precision grade, e.g. "gemv Q6_K R1,2,4,8 exact"
  std::string use_note() const {
    std::string s = "registry use (precision grades):";
    for (const auto& [key, rs] : used) {
      const auto& [op, impl, fmt] = key;
      std::map<Precision, std::string> by;
      for (const auto& [r, g] : rs) by[g] += (by[g].empty() ? "" : ",") + std::to_string(r);
      for (const auto& [g, list] : by)
        s += std::format(" {}/{} {} R{} {};", op, impl, format_name(fmt), list,
                         g == Precision::Exact ? "exact" : g == Precision::Lossy ? "LOSSY" : "UNVERIFIED");
    }
    return s;
  }

  void begin_close_runtime() {
    if (!device_valid_ || close_ctl.state() == exec::CloseState::Released) return;
    struct DevRestoreGuard {
      int prev = -1;
      DevRestoreGuard() noexcept { (void)cudaGetDevice(&prev); }
      ~DevRestoreGuard() noexcept { if (prev >= 0) (void)cudaSetDevice(prev); }
    } dev_guard;
    VX_CK(cudaSetDevice(cfg.device));
    if (!close_registered) {
      for (const Track* t : active) {
        if (!t->on_unload && !t->begin_close && !t->drain) continue;
        close_ctl.add(t->name, t->release_order,
          [this, t] { if (t->begin_close) t->begin_close(*this); },
          [this, t] { return t->drain ? t->drain(*this) : exec::DrainState::Missing; },
          [this, t] { if (t->on_unload) t->on_unload(*this); });
      }
      close_registered = true;
    }
    if (!close_ctl.begin()) fail("gpu: close: {}", close_ctl.error());
  }

  void close_runtime() {
    if (!device_valid_ || close_ctl.state() == exec::CloseState::Released) return;
    struct DevRestoreGuard {
      int prev = -1;
      DevRestoreGuard() noexcept { (void)cudaGetDevice(&prev); }
      ~DevRestoreGuard() noexcept { if (prev >= 0) (void)cudaSetDevice(prev); }
    } dev_guard;
    begin_close_runtime();
    VX_CK(cudaSetDevice(cfg.device));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    bool gpu_done = st == nullptr;
    bool tp_sh_done = tp_sh_st == nullptr;
    if (st != nullptr) {
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        cudaGraph_t g = nullptr;
        (void)cudaStreamEndCapture(st, &g);
        if (g) (void)cudaGraphDestroy(g);
      }
    }
    while (true) {
      if (!gpu_done) {
        const cudaError_t result = cudaStreamQuery(st);
        if (result == cudaSuccess) gpu_done = true;
        else if (result != cudaErrorNotReady) {
          close_ctl.fail(cudaGetErrorString(result));
          fail("gpu: close stream completion not proven: {}", close_ctl.error());
        }
      }
      if (!tp_sh_done) {
        const cudaError_t result = cudaStreamQuery(tp_sh_st);
        if (result == cudaSuccess) tp_sh_done = true;
        else if (result != cudaErrorNotReady) {
          close_ctl.fail(cudaGetErrorString(result));
          fail("gpu: close shared-stream completion not proven: {}", close_ctl.error());
        }
      }
      const auto state = close_ctl.poll(gpu_done && tp_sh_done);
      if (state == exec::CloseState::Drained) break;
      if (state == exec::CloseState::Failed) fail("gpu: close: {}", close_ctl.error());
      if (std::chrono::steady_clock::now() >= deadline) {
        close_ctl.fail("30 s timeout: resources retained; no completion inferred");
        fail("gpu: close: {}", close_ctl.error());
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    if (!close_ctl.release()) fail("gpu: close release: {}", close_ctl.error());
  }

  ~Impl() { destroy_runtime(); }

  void destroy_runtime() noexcept {
    if (!device_valid_) {
      ram_reg_spans.clear();
      host_pool_free(ram_pool, ram_pool_size);
      ram_pool = nullptr;
      ram_pool_size = 0;
      return;
    }
    int prev_dev = -1;
    const bool got_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (!got_prev) (void)cudaGetLastError();
    struct DevRestoreGuard {
      int dev;
      bool restore;
      ~DevRestoreGuard() {
        if (restore) (void)cudaSetDevice(dev);
      }
    } dev_guard{prev_dev, got_prev};
    try { close_runtime(); }
    catch (const std::exception& e) {
      // A destructor cannot report recoverable failure or free memory whose
      // users may still be running: retain allocations rather than crashing the process.
      std::fprintf(stderr, "gpu: close completion not proven during destruction (%s); retaining allocations\n", e.what());
      (void)ple_reader.release();
      return;
    } catch (...) {
      std::fprintf(stderr, "gpu: close completion not proven during destruction (unknown error); retaining allocations\n");
      (void)ple_reader.release();
      return;
    }
    const bool dev_ok = (cudaSetDevice(cfg.device) == cudaSuccess);
    if (!dev_ok) (void)cudaGetLastError();
    if (dev_ok) {
      for (auto& [r, g] : graphs) (void)cudaGraphExecDestroy(g);
      for (auto& [r, g] : tgraphs) (void)cudaGraphExecDestroy(g);
      for (auto& [r, g] : extra_graphs) (void)cudaGraphExecDestroy(g);
      for (cudaGraph_t g : kept_graphs) (void)cudaGraphDestroy(g);
      if (ram_registered) (void)cudaHostUnregister(ram_pool);
      for (const auto& [off_s, _] : ram_reg_spans)
        if (ram_pool) (void)cudaHostUnregister(static_cast<uint8_t*>(ram_pool) + off_s);
    }
    ram_reg_spans.clear();
    host_pool_free(ram_pool, ram_pool_size);
    ram_pool = nullptr;
    ram_pool_size = 0;
    ram_expert_host.clear();
    canon_buf[0] = {};
    canon_buf[1] = {};
    if (dev_ok) {
      for (void* p : dev_allocs) (void)cudaFree(p);
      if (!hot_cache_key.empty() && hot_dense_arena) {
        if (hot_dense_uploaded) weight_cache_give(hot_cache_key, hot_dense_arena, hot_dense_bytes, &dense_hc_up_positive);
        else (void)cudaFree(hot_dense_arena);
      }
      if (!dense_cache_key.empty() && dense_arena) {
        if (cold_dense_uploaded) weight_cache_give(dense_cache_key, dense_arena, cold_dense_bytes, nullptr);  // kept for the next engine
        else (void)cudaFree(dense_arena);
      }
      if (kv_pool.h_bt) (void)cudaFreeHost(kv_pool.h_bt);
      if (h_kv_k_ram) (void)cudaFreeHost(h_kv_k_ram);
      if (h_kv_v_ram) (void)cudaFreeHost(h_kv_v_ram);
      if (h_kv_ks_ram) (void)cudaFreeHost(h_kv_ks_ram);
      if (h_kv_vs_ram) (void)cudaFreeHost(h_kv_vs_ram);
      if (h_kv_qjl_ram) (void)cudaFreeHost(h_kv_qjl_ram);
      if (h_in) (void)cudaFreeHost(h_in);
      if (h_out) (void)cudaFreeHost(h_out);
      if (tp_ev0) (void)cudaEventDestroy(tp_ev0);
      if (tp_ev1) (void)cudaEventDestroy(tp_ev1);
      if (tp_ev_ab) (void)cudaEventDestroy(tp_ev_ab);
      if (tp_sh_st) {
        dense::tc2_release_slot(cfg.device, tp_sh_st);
        (void)cudaStreamDestroy(tp_sh_st);
      }
      if (st) {
        // close_runtime above proved completion before any split scratch slot can be reused.
        dense::tc2_release_slot(cfg.device, st);
        kern::release_qsa_select_scratch(cfg.device, st);
        (void)cudaStreamDestroy(st);
      }
    }
  }
};

}  // namespace vx::gpu
