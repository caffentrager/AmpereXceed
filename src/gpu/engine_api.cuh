// Engine's public methods and the kernel check (included once, at the end of src/gpu/engine.cu).
namespace vx::gpu {

namespace {
std::vector<platform::LogicalCpu> cpus_of(const std::vector<int>& ids) {
  std::vector<platform::LogicalCpu> out;
  if (ids.empty()) return out;
  const auto ci = platform::cpu_info();
  for (int id : ids) {
    bool found = false;
    for (const auto& c : ci.cpus)
      if (c.id == id) out.push_back(c), found = true;
    if (!found) fail("gpu: no logical CPU {}", id);
  }
  return out;
}
}  // namespace

Engine::Engine(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Config& c)
    : impl_(std::make_unique<Impl>(mf, mb, c, cpus_of(c.load_cpus))) {}
Engine::Engine(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Config& c, PrepareTag)
    : impl_(std::make_unique<Impl>(mf, mb, c, cpus_of(c.load_cpus), true)) {}
std::unique_ptr<Engine> Engine::prepare(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Config& c) {
  return std::unique_ptr<Engine>(new Engine(mf, mb, c, PrepareTag{}));
}
const offload::loss::StagePlanRecord& Engine::prepared_stage_plan() const {
  if (!impl_->placement_planned) fail("gpu: engine was not created through prepare");
  return impl_->prepared_stage;
}
const offload::loss::PlanIdentity& Engine::prepared_identity_seed() const {
  if (!impl_->placement_planned) fail("gpu: engine was not created through prepare");
  return impl_->loss_identity_seed;
}
bool Engine::prepared_requires_parent() const {
  if (!impl_->placement_planned) fail("gpu: engine was not created through prepare");
  return impl_->loss_parent_required;
}
void Engine::finalize_load(const offload::loss::ProtectedMask& parent) { impl_->finalize_load(&parent); }
void Engine::finalize_load() { impl_->finalize_load(nullptr); }
Engine::~Engine() = default;
void Engine::close() { impl_->close_runtime(); }
void Engine::begin_close() { impl_->begin_close_runtime(); }
int Engine::open_request() { return impl_->open_request(); }
void Engine::close_request(int req) { impl_->close_request_slot(req); }
void Engine::set_slot_lang_guard(int req, bool on) { impl_->set_slot_lang_guard_code(req, on ? 1 : 0); }
void Engine::set_slot_lang_guard_code(int req, int32_t code) { impl_->set_slot_lang_guard_code(req, code); }
int Engine::position(int req) const { return impl_->reqs.at(req).pos; }
void Engine::set_position(int req, int pos, int last_eos, const std::vector<int32_t>& hist) {
  impl_->set_request_position(req, pos, last_eos, hist);
}
bool Engine::paged_kv_enabled() const { return impl_->kv_pool.enabled; }
int Engine::kv_free_pages() const {
  return impl_->kv_free_pages();
}
int Engine::kv_total_pages() const {
  return impl_->kv_total_pages();
}
int Engine::kv_pages_needed(int req, int end_pos, int write_from_pos) const {
  return impl_->kv_pages_needed(req, end_pos, write_from_pos);
}
void Engine::ensure_kv_pages(int req, int end_pos, int write_from_pos) {
  impl_->ensure_kv_pages(req, end_pos, write_from_pos);
}
std::vector<int32_t> Engine::get_request_kv_pages(int req, int num_pages) const {
  return impl_->get_request_kv_pages(req, num_pages);
}
void Engine::retain_kv_pages(const std::vector<int32_t>& phys_pages) { impl_->retain_kv_pages(phys_pages); }
void Engine::release_kv_pages(const std::vector<int32_t>& phys_pages) { impl_->release_kv_pages(phys_pages); }
void Engine::install_request_kv_pages(int req, const std::vector<int32_t>& phys_pages, int pos) {
  impl_->install_request_kv_pages(req, phys_pages, pos);
}
void Engine::set_kv_evict_callback(std::function<int(int)> cb) { impl_->kv_pool.evict_cb = std::move(cb); }
void Engine::step(const std::vector<StepRow>& rows, std::vector<int32_t>& next, std::vector<std::vector<float>>* logits, bool timed) {
  impl_->step(rows, next, logits, timed);
}
void Engine::run_window(const WindowIn& w, StepOut& out, bool timed) { impl_->run_window(w, out, timed); }
void Engine::prepare_window(const WindowIn& w, bool timed) { impl_->prepare_window(w, timed); }
void Engine::begin_run(const WindowIn& w, bool timed) { impl_->begin_run(w, timed); }
void Engine::end_run(const WindowIn& w, StepOut& out, bool timed) { impl_->end_run(w, out, timed); }
int Engine::device() const { return impl_->cfg.device; }
Engine::Impl& Engine::impl() { return *impl_; }
std::string Engine::load_report() const { return impl_->report(); }
std::string Engine::io_report() const { return impl_->io_report(); }
std::vector<std::string> Engine::active_lossy_levers() const { return impl_->active_lossy; }
std::vector<LayerTime> Engine::layer_times() const {
  std::vector<LayerTime> v = impl_->t_sum;
  if (impl_->t_steps > 0) {
    const double k = 1.0 / impl_->t_steps;
    for (auto& t : v) t.attn *= k, t.route *= k, t.pull *= k, t.experts *= k, t.shared *= k;
  }
  return v;
}
double Engine::head_us() const { return impl_->t_steps > 0 ? impl_->head_us / impl_->t_steps : 0.0; }
double Engine::window_gap_us() const { return impl_->gap_n > 0 ? impl_->gap_us / impl_->gap_n : 0.0; }
std::vector<Counters> Engine::counters() const {
  int prev = 0;
  VX_CK(cudaGetDevice(&prev));
  struct DevRestore {
    int prev;
    bool changed;
    ~DevRestore() {
      if (changed) cudaSetDevice(prev);
    }
  } restore{prev, prev != impl_->cfg.device};
  if (restore.changed) VX_CK(cudaSetDevice(impl_->cfg.device));
  VX_CK(cudaStreamSynchronize(impl_->st));
  std::vector<kern::MoeStats> s(impl_->L.size());
  VX_CK(cudaMemcpy(s.data(), impl_->stats, s.size() * sizeof(kern::MoeStats), cudaMemcpyDeviceToHost));
  std::vector<Counters> c(s.size());
  for (size_t i = 0; i < s.size(); ++i) c[i] = {s[i].cells, s[i].misses, s[i].miss_bytes, s[i].windows};
  return c;
}
void Engine::reset_counters() {
  int prev = 0;
  VX_CK(cudaGetDevice(&prev));
  struct DevRestore {
    int prev;
    bool changed;
    ~DevRestore() {
      if (changed) cudaSetDevice(prev);
    }
  } restore{prev, prev != impl_->cfg.device};
  if (restore.changed) VX_CK(cudaSetDevice(impl_->cfg.device));
  VX_CK(cudaMemsetAsync(impl_->stats, 0, impl_->L.size() * sizeof(kern::MoeStats), impl_->st));
  for (auto& t : impl_->t_sum) t = {};
  impl_->t_steps = 0;
  impl_->gap_us = 0;
  impl_->gap_n = 0;
  impl_->last_head_end = 0;
  impl_->head_us = 0;
}
const kern::Registry& Engine::registry() const { return impl_->reg; }
double Engine::load_seconds() const { return impl_->t_load; }
uint64_t Engine::resident_expert_bytes() const { return impl_->expert_vram_bytes; }
uint64_t Engine::ram_expert_bytes() const { return impl_->expert_ram_bytes; }
int Engine::timed_steps() const { return impl_->t_steps; }
double Engine::link_gbs() const { return impl_->link_gbs; }
const kern::CardKey& Engine::card() const { return impl_->cfg.card; }
std::vector<float> Engine::dump_kv(int req, int n) const {
  const auto& I = *impl_;
  if (req < 0 || req >= I.cfg.max_requests)
    fail("gpu: dump_kv request {} out of range [0, {})", req, I.cfg.max_requests);
  if (n < 0 || n > I.cfg.max_context)
    fail("gpu: dump_kv n={} out of range [0, {}]", n, I.cfg.max_context);
  if (n == 0 || I.n_qsa == 0) return {};
  int prev = 0;
  VX_CK(cudaGetDevice(&prev));
  struct DevRestore {
    int prev;
    bool changed;
    ~DevRestore() {
      if (changed) cudaSetDevice(prev);
    }
  } restore{prev, prev != I.cfg.device};
  if (restore.changed) VX_CK(cudaSetDevice(I.cfg.device));
  VX_CK(cudaStreamSynchronize(I.st));  // I.st is cudaStreamNonBlocking; sync before synchronous D2H reads
  const KvMode km = I.P.kv_mode;
  const int64_t np_vram = I.P.vram_pages_stride();
  const int64_t np_ram = I.P.n_ram_pages;
  const size_t per_v = static_cast<size_t>(I.n_qsa) * static_cast<size_t>(np_vram) * I.D.page * I.D.kv_heads * I.D.hd;
  const size_t per_r = static_cast<size_t>(I.n_qsa) * static_cast<size_t>(np_ram) * I.D.page * I.D.kv_heads * I.D.hd;
  const size_t kb_elem = static_cast<size_t>(kv_k_bytes(km));
  const size_t vb_elem = static_cast<size_t>(kv_v_bytes(km));
  std::vector<uint8_t> hk(static_cast<size_t>(kv_k_span_bytes(km, per_v)));
  std::vector<uint8_t> hv(static_cast<size_t>(kv_v_span_bytes(km, per_v)));
  VX_CK(cudaMemcpy(hk.data(), I.P.k, hk.size(), cudaMemcpyDeviceToHost));
  VX_CK(cudaMemcpy(hv.data(), I.P.v, hv.size(), cudaMemcpyDeviceToHost));
  std::vector<uint8_t> hk_r, hv_r;
  if (per_r > 0 && I.P.k_ram && I.P.v_ram) {
    hk_r.resize(static_cast<size_t>(kv_k_span_bytes(km, per_r)));
    hv_r.resize(static_cast<size_t>(kv_v_span_bytes(km, per_r)));
    VX_CK(cudaMemcpy(hk_r.data(), I.P.k_ram, hk_r.size(), cudaMemcpyDefault));
    VX_CK(cudaMemcpy(hv_r.data(), I.P.v_ram, hv_r.size(), cudaMemcpyDefault));
  }
  std::vector<__half> hks, hvs, hks_r, hvs_r;
  std::vector<uint8_t> hks_q4, hvs_q4, hks_q4_r, hvs_q4_r;
  const bool k_is_i8 = (km == KvMode::Int8 || km == KvMode::K8V4);
  const bool v_is_i8 = (km == KvMode::Int8 || km == KvMode::K16V8);
  const bool k_is_q4 = (km == KvMode::Q4);
  const bool v_is_q4 = (km == KvMode::Q4 || km == KvMode::K8V4);
  if (k_is_i8) {
    hks.resize(per_v / kern::kKvQ8Group);
    VX_CK(cudaMemcpy(hks.data(), I.P.k_scale, hks.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    if (per_r > 0 && I.P.k_scale_ram) {
      hks_r.resize(per_r / kern::kKvQ8Group);
      VX_CK(cudaMemcpy(hks_r.data(), I.P.k_scale_ram, hks_r.size() * sizeof(__half), cudaMemcpyDefault));
    }
  } else if (k_is_q4) {
    hks_q4.resize(static_cast<size_t>(kv_k_scale_span_bytes(km, per_v)));
    VX_CK(cudaMemcpy(hks_q4.data(), I.P.k_scale, hks_q4.size(), cudaMemcpyDeviceToHost));
    if (per_r > 0 && I.P.k_scale_ram) {
      hks_q4_r.resize(static_cast<size_t>(kv_k_scale_span_bytes(km, per_r)));
      VX_CK(cudaMemcpy(hks_q4_r.data(), I.P.k_scale_ram, hks_q4_r.size(), cudaMemcpyDefault));
    }
  }
  if (v_is_i8) {
    hvs.resize(per_v / kern::kKvQ8Group);
    VX_CK(cudaMemcpy(hvs.data(), I.P.v_scale, hvs.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    if (per_r > 0 && I.P.v_scale_ram) {
      hvs_r.resize(per_r / kern::kKvQ8Group);
      VX_CK(cudaMemcpy(hvs_r.data(), I.P.v_scale_ram, hvs_r.size() * sizeof(__half), cudaMemcpyDefault));
    }
  } else if (v_is_q4) {
    hvs_q4.resize(static_cast<size_t>(kv_v_scale_span_bytes(km, per_v)));
    VX_CK(cudaMemcpy(hvs_q4.data(), I.P.v_scale, hvs_q4.size(), cudaMemcpyDeviceToHost));
    if (per_r > 0 && I.P.v_scale_ram) {
      hvs_q4_r.resize(static_cast<size_t>(kv_v_scale_span_bytes(km, per_r)));
      VX_CK(cudaMemcpy(hvs_q4_r.data(), I.P.v_scale_ram, hvs_q4_r.size(), cudaMemcpyDefault));
    }
  }
  const auto read_f32 = [](const uint8_t* p, size_t idx) {
    float v = 0.f;
    std::memcpy(&v, p + idx * sizeof(float), sizeof(float));
    return v;
  };
  const auto read_f16 = [](const uint8_t* p, size_t idx) {
    __half h{};
    std::memcpy(&h, p + idx * sizeof(__half), sizeof(__half));
    return __half2float(h);
  };
  const size_t bt_len = std::max<size_t>(1, static_cast<size_t>(I.cfg.max_requests) * I.n_qsa * I.D.max_pages);
  std::vector<int32_t> hbt(bt_len, 0);
  if (I.n_qsa > 0 && I.P.block_table) {
    VX_CK(cudaMemcpy(hbt.data(), I.P.block_table, bt_len * sizeof(int32_t), cudaMemcpyDeviceToHost));
  }
  const size_t row = static_cast<size_t>(I.D.kv_heads) * I.D.hd;
  std::vector<float> out(2 * static_cast<size_t>(I.n_qsa) * n * row);
  for (int part = 0; part < 2; ++part)
    for (int q = 0; q < I.n_qsa; ++q)
      for (int t = 0; t < n; ++t) {
        const size_t bt_idx = (static_cast<size_t>(req) * I.n_qsa + q) * I.D.max_pages + static_cast<size_t>(t / I.D.page);
        const int64_t page_id = bt_idx < hbt.size()
                                    ? static_cast<int64_t>(exec::kv_slot(static_cast<uint32_t>(hbt[bt_idx])))
                                    : static_cast<int64_t>(req) * I.D.max_pages + t / I.D.page;
        if (page_id < 0 || page_id >= I.P.n_pages_total)
          fail("gpu: dump_kv page_id={} out of range [0, {})", page_id, I.P.n_pages_total);
        const bool rm = I.P.is_ram_page(static_cast<int>(page_id));
        const int64_t t_np = rm ? np_ram : np_vram;
        const int64_t t_pid = rm ? (page_id - np_vram) : page_id;
        const size_t src = static_cast<size_t>(((static_cast<int64_t>(q) * t_np + t_pid) * I.D.page + t % I.D.page)) * row;
        float* dst = &out[((static_cast<size_t>(part) * I.n_qsa + q) * n + t) * row];
        const bool part_i8 = (part == 0) ? k_is_i8 : v_is_i8;
        const bool part_q4 = (part == 0) ? k_is_q4 : v_is_q4;
        const auto& cur_buf = (part == 0) ? (rm ? hk_r : hk) : (rm ? hv_r : hv);
        if (part_i8) {
          const auto* codes = reinterpret_cast<const int8_t*>(cur_buf.data());
          const auto& scales = (part == 0) ? (rm ? hks_r : hks) : (rm ? hvs_r : hvs);
          for (size_t i = 0; i < row; ++i)
            dst[i] = static_cast<float>(codes[src + i]) * __half2float(scales[(src + i) >> 6]);
        } else if (part_q4) {
          const uint8_t* codes = cur_buf.data();
          const uint8_t* scales = ((part == 0) ? (rm ? hks_q4_r : hks_q4) : (rm ? hvs_q4_r : hvs_q4)).data();
          for (size_t i = 0; i < row; ++i)
            dst[i] = kern::kvq4_dequant_elem_host(codes, scales, src + i);
          if (part == 0 && I.D.hd == 256) {
            for (int j = 0; j < I.D.kv_heads; ++j)
              kern::kvq4_hadamard256_host(dst + static_cast<size_t>(j) * 256);
          }
        } else {
          const uint8_t* buf = cur_buf.data();
          const size_t eb = part == 0 ? kb_elem : vb_elem;
          for (size_t i = 0; i < row; ++i)
            dst[i] = eb == 4 ? read_f32(buf, src + i) : read_f16(buf, src + i);
        }
      }
  return out;
}

bool Engine::set_lora_scale(const std::string& name_or_idx, float scale) {
  return impl_->set_lora_scale(name_or_idx, scale);
}

std::vector<lora::AdapterInfo> Engine::lora_adapters() const {
  return impl_->lora_adapters();
}

}  // namespace vx::gpu
