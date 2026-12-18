// S7 multi-card pipeline (see multi_engine.h).
#include "multi/multi_engine.h"
#include "multi/layer_topk.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <cmath>
#include <limits>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <sstream>
#include <thread>
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include "core/error.h"
#include "kern/kcommon.cuh"
#include "multi/peer_lifetime.h"
#include "plan/ledger.h"
#include "plan/loss_identity.h"
#include "serve/sha256.h"
#include "platform/platform.h"
#include "platform/ram_probe.h"
#include "probe/probe.h"
#include "spec/stage_attachment.h"

#define VX_S7CK(x)                                                                                                      \
  do {                                                                                                                  \
    const cudaError_t e_ = (x);                                                                                         \
    if (e_ != cudaSuccess) {                                                                                            \
      int dev_ = -1;                                                                                                    \
      if (cudaGetDevice(&dev_) != cudaSuccess) {                                                                        \
        (void)cudaGetLastError();                                                                                       \
        dev_ = -1;                                                                                                      \
      }                                                                                                                 \
      ::vx::fail_device(dev_, "s7: CUDA {} at {}:{}: {}", #x, ::vx::vx_file_basename(__FILE__), __LINE__,               \
                        cudaGetErrorString(e_));                                                                        \
    }                                                                                                                   \
  } while (0)

namespace vx::multi {

struct MultiEngine::TpLaunchPool {
  std::vector<std::thread> workers;
  std::atomic<uint64_t> gen{0};
  std::atomic<size_t> remaining{0};
  std::atomic<bool> stop{false};
  size_t base_k = 0;
  const std::function<void(size_t)>* cur_fn = nullptr;
  std::vector<std::exception_ptr> errs;

  explicit TpLaunchPool(const std::vector<int>& devs, size_t base = 0) : base_k(base), errs(devs.size()) {
    const size_t n = devs.size();
    workers.reserve(n > 1 ? n - 1 : 0);
    try {
      for (size_t k = 1; k < n; ++k) {
        const int dev = devs[k];
        workers.emplace_back([this, k, dev]() {
          (void)cudaSetDevice(dev);
          uint64_t seen = 0;
          for (;;) {
            uint64_t g = gen.load(std::memory_order_acquire);
            int spins = 0;
            while (g == seen) {
              if (++spins < 2000) {
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
                _mm_pause();
#else
                std::this_thread::yield();
#endif
              } else {
                gen.wait(seen, std::memory_order_acquire);
              }
              g = gen.load(std::memory_order_acquire);
            }
            seen = g;
            if (stop.load(std::memory_order_acquire)) break;
            errs[k] = nullptr;
            try {
              (*cur_fn)(base_k + k);
            } catch (...) {
              errs[k] = std::current_exception();
            }
            remaining.fetch_sub(1, std::memory_order_release);
          }
        });
      }
    } catch (...) {
      stop.store(true, std::memory_order_release);
      gen.fetch_add(1, std::memory_order_release);
      gen.notify_all();
      for (auto& t : workers)
        if (t.joinable()) t.join();
      throw;
    }
  }
  ~TpLaunchPool() {
    stop.store(true, std::memory_order_release);
    gen.fetch_add(1, std::memory_order_release);
    gen.notify_all();
    for (auto& t : workers)
      if (t.joinable()) t.join();
  }
  void run_collect(const std::function<void(size_t)>& fn) {
    const size_t nw = workers.size();
    cur_fn = &fn;
    for (auto& e : errs) e = nullptr;
    remaining.store(nw, std::memory_order_release);
    gen.fetch_add(1, std::memory_order_release);
    gen.notify_all();
    {
      struct ScopedDevRestore {
        int prev = -1;
        ScopedDevRestore() noexcept { (void)cudaGetDevice(&prev); }
        ~ScopedDevRestore() noexcept { if (prev >= 0) (void)cudaSetDevice(prev); }
      } dev_guard;
      try {
        fn(base_k);
      } catch (...) {
        errs[0] = std::current_exception();
      }
    }
    while (remaining.load(std::memory_order_acquire) != 0) {
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
      _mm_pause();
#else
      std::this_thread::yield();
#endif
    }
    cur_fn = nullptr;
  }
  void run(const std::function<void(size_t)>& fn) {
    run_collect(fn);
    std::exception_ptr first_err;
    for (auto& e : errs) {
      if (e && !first_err) first_err = e;
      e = nullptr;
    }
    if (first_err) std::rethrow_exception(first_err);
  }
};

namespace {

struct DevRestoreGuard {
  int prev = -1;
  DevRestoreGuard() noexcept { (void)cudaGetDevice(&prev); }
  ~DevRestoreGuard() noexcept { if (prev >= 0) (void)cudaSetDevice(prev); }
};

double now_s() { return static_cast<double>(platform::now_ns()) * 1e-9; }

std::string read_file(const std::string& p) {
  std::ifstream f(p);
  if (!f) fail("s7: cannot read {}", p);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// "layer expert ..." lines of model layers [lb, le) renumbered to local layers; comments and blank lines dropped
std::string slice_layers(const std::string& text, int lb, int le) {
  std::istringstream in(text);
  std::string out, line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ls(line);
    int l = 0;
    if (!(ls >> l)) continue;
    if (l < lb || l >= le) continue;
    std::string rest;
    std::getline(ls, rest);
    out += std::to_string(l - lb) + rest + "\n";
  }
  return out;
}

std::map<std::string, std::string> parse_opts(const std::string& src) {
  std::map<std::string, std::string> m;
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
std::string join_opts(const std::map<std::string, std::string>& m) {
  std::string s;
  for (const auto& [k, v] : m) s += (s.empty() ? "" : ";") + k + "=" + v;
  return s;
}

void sleep_s(double s) {
  if (!std::isfinite(s) || s <= 0.0) return;
  const double clamped = std::min(s, 86400.0);
  std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<int64_t>(clamped * 1000.0)));
}

bool is_recoverable_request_error(const std::exception_ptr& ep) noexcept {
  if (!ep) return false;
  try {
    std::rethrow_exception(ep);
  } catch (const RequestError&) {
    return true;
  } catch (...) {
    return false;
  }
}

bool is_device_fault_error(const std::exception_ptr& ep) noexcept {
  if (!ep) return false;
  try {
    std::rethrow_exception(ep);
  } catch (const DeviceFaultError&) {
    return true;
  } catch (...) {
    return false;
  }
}

}  // namespace

MultiEngine::MultiEngine(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const PipelineConfig& c) : cfg_(c) {
  DevRestoreGuard dev_guard;
  try {
  const double t0 = now_s();
  const int n = static_cast<int>(cfg_.stages.size());
  groups_ = derive_stage_groups(cfg_.stages);
  std::vector<size_t> group_of_stage(static_cast<size_t>(n), 0);
  bool any_tp_ep = false;
  bool all_tp_ep = !groups_.empty();
  for (size_t gi = 0; gi < groups_.size(); ++gi) {
    const auto& grp = groups_[gi];
    if (grp.is_tp_ep()) any_tp_ep = true;
    else all_tp_ep = false;
    for (size_t k = grp.stage_begin; k < grp.stage_end; ++k) group_of_stage[k] = gi;
  }
  const bool tp_ep_mode = (groups_.size() == 1 && groups_[0].is_tp_ep());
  const bool hybrid_mode = (groups_.size() > 1 && any_tp_ep);
  if (cfg_.mode == ParallelMode::TpEp && n > 1 && !tp_ep_mode)
    fail("s7: tp_ep mode requires all {} ranks to share full model layers [0, {})", n, mb.hp.n_layer);
  if (hybrid_mode) {
    cfg_.mode = ParallelMode::Hybrid;
    cfg_.tp_stage_begin = groups_.back().is_tp_ep() ? static_cast<int>(groups_.back().stage_begin) : -1;
  }
  std::vector<LayerRange> layer_ranges;
  layer_ranges.reserve(groups_.size());
  if (!std::isfinite(cfg_.base.expert_vram_gb) ||
      (cfg_.base.expert_vram_gb >= 0.0 && cfg_.base.expert_vram_gb >= static_cast<double>(std::numeric_limits<uint64_t>::max()) / 1e9))
    fail("s7: invalid base expert VRAM cap");
  for (int k = 0; k < n; ++k) {
    const auto& stage = cfg_.stages[static_cast<size_t>(k)];
    if (!std::isfinite(stage.expert_ram_gb) ||
        (stage.expert_ram_gb >= 0 && stage.expert_ram_gb >= static_cast<double>(std::numeric_limits<uint64_t>::max()) / 1e9))
      fail("s7: invalid explicit stage expert RAM cap");
    if (!std::isfinite(stage.expert_vram_gb) ||
        (stage.expert_vram_gb >= 0.0 && stage.expert_vram_gb >= static_cast<double>(std::numeric_limits<uint64_t>::max()) / 1e9))
      fail("s7: invalid explicit stage expert VRAM cap");
    if (tp_ep_mode && (stage.layer_begin != 0 || stage.layer_end != mb.hp.n_layer))
      fail("s7: tp_ep rank {} must span full model layers [0, {}), got [{}, {})",
           k, mb.hp.n_layer, stage.layer_begin, stage.layer_end);
  }
  for (const auto& grp : groups_) layer_ranges.push_back({grp.layer_begin, grp.layer_end});
  validate_layer_partition(layer_ranges, mb.hp.n_layer);
  if (n > 1) {
    if (cfg_.base.spec_stage) fail("s7: supply one S2 attachment per stage, not a shared base attachment");
    const bool tree = static_cast<bool>(cfg_.stages.front().spec_stage);
    for (int k = 0; k < n; ++k) {
      if (static_cast<bool>(cfg_.stages[k].spec_stage) != tree) fail("s7: S2 Tree state is required on every stage");
      for (int j = 0; tree && j < k; ++j)
        if (cfg_.stages[k].spec_stage == cfg_.stages[j].spec_stage) fail("s7: stages {} and {} share S2 scratch", j, k);
    }
  }
  const auto s3o = cfg_.base.track_opts.count("s3") ? parse_opts(cfg_.base.track_opts.at("s3")) : std::map<std::string, std::string>{};
  // Reject invalid global per-layer top-k rows/stage partitions before any GPU probe or engine allocation.
  const auto topk_it = s3o.find("topk");
  const auto stage_topk = (all_tp_ep || topk_it == s3o.end())
                              ? std::vector<std::string>{}
                              : remap_layer_topk(read_file(topk_it->second), mb.hp.n_layer, mb.hp.n_expert_used, layer_ranges);
  // the cards as the cached probe sees them (name, VRAM, PCIe link, HBM, clock: the registry's card key per stage)
  probe::Options po;
  for (const auto& st : cfg_.stages) {
    if (std::find(po.devices.begin(), po.devices.end(), st.device) == po.devices.end())
      po.devices.push_back(st.device);
  }
  const probe::Result pr = probe::load_or_run_cached(po, &probe::probe_gpus);
  double host_cpu_bw_gbs = cfg_.base.cached_cpu_bw_gbs;
  for (const auto& mbw : pr.membw) {
    if (mbw.node < 0 && mbw.read_gbs > host_cpu_bw_gbs) host_cpu_bw_gbs = mbw.read_gbs;
  }
  const auto tmp = std::filesystem::temp_directory_path() / std::format("vx-s7-{}", platform::now_ns());
  std::filesystem::create_directories(tmp);
  tmp_dir_ = tmp.string();
  const std::string pop_text = cfg_.base.popularity.empty() ? std::string() : read_file(cfg_.base.popularity);
  // Preserve the pre-load error for an unreadable q2_mask input, but keep its full-model contents and path.
  if (s3o.count("q2_mask")) (void)read_file(s3o.at("q2_mask"));
  // Prepare every stage input before constructing the first Engine. The future common-parent load boundary
  // needs all stage inputs together; this does not produce a parent or bypass S1/S3 placement admission.
  const auto ci_s7 = platform::cpu_info();
  auto node_of_dev = [&](int dev) {
#if defined(__linux__)
    char bus[32] = {};
    if (cudaDeviceGetPCIBusId(bus, sizeof bus, dev) != cudaSuccess) return -1;
    std::string id(bus);
    for (auto& ch : id) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    std::ifstream f("/sys/bus/pci/devices/" + id + "/numa_node");
    int node = -1;
    if (f >> node && node >= 0) return node;
#else
    (void)dev;
#endif
    return -1;
  };
  auto pkg_of_dev = [&](int dev) {
    const int node = node_of_dev(dev);
    if (node < 0) return -1;
    for (const auto& lc : ci_s7.cpus)
      if (lc.numa_node == node) return lc.package;
    return -1;
  };
  std::vector<int> stage_node(static_cast<size_t>(n), -1);
  std::vector<int> stage_pkg(static_cast<size_t>(n), -1);
  std::vector<bool> stage_needs_cpu(static_cast<size_t>(n), true);
  std::vector<uint64_t> layer_exp_b(static_cast<size_t>(mb.hp.n_layer), 0);
  std::vector<uint64_t> layer_dense_b(static_cast<size_t>(mb.hp.n_layer), 0);
  uint64_t head_dense_b = 0;
  for (const auto& t : mb.tensors) {
    if (t.category == model::Category::RoutedExpert && t.layer >= 0 && t.layer < mb.hp.n_layer)
      layer_exp_b[static_cast<size_t>(t.layer)] += t.info->nbytes;
    else if (t.category == model::Category::Dense) {
      if (t.layer >= 0 && t.layer < mb.hp.n_layer) layer_dense_b[static_cast<size_t>(t.layer)] += t.info->nbytes;
      else head_dense_b += t.info->nbytes;
    }
  }
  std::vector<double> auto_stage_ram_gb(static_cast<size_t>(n), -1.0);
  double sum_auto_exp_gb = 0.0, sum_auto_nonres_gb = 0.0, sum_auto_vram_gb = 0.0, explicit_ram_sum_gb = 0.0;
  std::vector<double> stage_nonres_gb(static_cast<size_t>(n), 0.0), stage_vram_gb(static_cast<size_t>(n), 0.0);
  plan::StateConfig st_cfg{};
  st_cfg.ctx = std::max(1, cfg_.base.max_context);
  st_cfg.requests = std::max(1, cfg_.base.max_requests);
  st_cfg.n_used = mb.hp.n_expert_used;
  st_cfg.n_expert = mb.hp.n_expert;
  {
    const KvMode km = gpu::resolve_kv_mode(cfg_.base);
    st_cfg.set_kv(km);
  }
  const plan::StateShape st_shape = plan::state_shape(mb);
  const plan::StateBytes st_all = plan::state_bytes(st_shape, st_cfg);
  const uint64_t kv_per_qsa =
      st_shape.n_qsa > 0
          ? (st_all.kv_per_request + st_all.ring_per_request) * static_cast<uint64_t>(st_cfg.requests) /
                static_cast<uint64_t>(st_shape.n_qsa)
          : 0;
  const uint64_t gdn_per_layer =
      st_shape.n_gdn > 0
          ? (st_all.gdn_per_request + st_all.conv_per_request) * static_cast<uint64_t>(st_cfg.requests) /
                static_cast<uint64_t>(st_shape.n_gdn)
          : 0;
  const uint64_t ple_hist_b = st_all.ple_per_request * static_cast<uint64_t>(st_cfg.requests);
  double s3_vram_cap_gb = -1.0;
  if (s3o.count("vram_gb")) {
    const std::string& sv = s3o.at("vram_gb");
    size_t pos = 0;
    try {
      const double v = std::stod(sv, &pos);
      if (pos == sv.size() && std::isfinite(v) && v >= 0.0) s3_vram_cap_gb = v;
    } catch (const std::exception&) {
    }
  }
  const uint64_t margin_b =
      static_cast<uint64_t>(std::max(0.0, cfg_.base.vram_margin_gb) * 1e9) + 450000000ull;

  uint64_t integrated_vram_b = 0;
  for (int k = 0; k < n; ++k) {
    stage_node[static_cast<size_t>(k)] = node_of_dev(cfg_.stages[k].device);
    stage_pkg[static_cast<size_t>(k)] = pkg_of_dev(cfg_.stages[k].device);
    uint64_t vram_b = cfg_.stages[k].card_vram;
    bool dev_integrated = false;
    for (const auto& g : pr.gpus) {
      if (g.index == cfg_.stages[k].device) {
        if (!vram_b) vram_b = g.vram_total;
        dev_integrated = g.integrated;
        break;
      }
    }
    if (dev_integrated) integrated_vram_b += vram_b;
    const auto& grp_k = groups_[group_of_stage[static_cast<size_t>(k)]];
    const bool is_tp_rank_k = grp_k.is_tp_ep();
    const uint64_t gw_k = static_cast<uint64_t>(grp_k.world());
    uint64_t exp_b = 0;
    uint64_t dense_b = (grp_k.layer_end == mb.hp.n_layer)
                           ? (is_tp_rank_k ? (head_dense_b + gw_k - 1) / gw_k : head_dense_b)
                           : 0;
    uint64_t state_b = (cfg_.stages[k].layer_begin == 0) ? ple_hist_b : 0;
    for (int l = cfg_.stages[k].layer_begin; l < cfg_.stages[k].layer_end; ++l) {
      exp_b += layer_exp_b[static_cast<size_t>(l)];
      dense_b += layer_dense_b[static_cast<size_t>(l)];
      if (static_cast<size_t>(l) < mb.kinds.size()) {
        state_b += (mb.kinds[static_cast<size_t>(l)] == model::LayerKind::QSA) ? kv_per_qsa : gdn_per_layer;
      }
    }
    if (is_tp_rank_k) {
      exp_b = (exp_b + gw_k - 1) / gw_k;
      state_b = (state_b + gw_k - 1) / gw_k;
    }
    const uint64_t mtp_b = cfg_.stages[k].spec_stage
                               ? cfg_.stages[k].spec_stage->ledger.total_device_bytes
                               : ((k + 1 == n) ? (cfg_.base.loss_mtp_bytes + cfg_.base.loss_workspace_bytes) : 0);
    const uint64_t fixed_b = dense_b + state_b + mtp_b + margin_b;
    uint64_t vram_cap_b = vram_b > fixed_b ? vram_b - fixed_b : 0;
    if (cfg_.stages[k].expert_vram_gb >= 0)
      vram_cap_b = std::min<uint64_t>(vram_cap_b, static_cast<uint64_t>(cfg_.stages[k].expert_vram_gb * 1e9));
    else if (cfg_.base.expert_vram_gb >= 0)
      vram_cap_b = std::min<uint64_t>(vram_cap_b, static_cast<uint64_t>(cfg_.base.expert_vram_gb * 1e9));
    if (s3_vram_cap_gb >= 0.0)
      vram_cap_b = std::min<uint64_t>(vram_cap_b, static_cast<uint64_t>(s3_vram_cap_gb * 1e9));
    vram_cap_b = std::min<uint64_t>(vram_cap_b, exp_b);
    const uint64_t nonres_b = exp_b - vram_cap_b;
    stage_needs_cpu[static_cast<size_t>(k)] = !is_tp_rank_k && (nonres_b > 0);
    stage_nonres_gb[static_cast<size_t>(k)] = static_cast<double>(nonres_b) / 1e9;
    stage_vram_gb[static_cast<size_t>(k)] = static_cast<double>(vram_cap_b) / 1e9;
    if (cfg_.stages[k].expert_ram_gb >= 0) {
      explicit_ram_sum_gb += cfg_.stages[k].expert_ram_gb;
    } else {
      sum_auto_exp_gb += static_cast<double>(exp_b) / 1e9;
      sum_auto_nonres_gb += stage_nonres_gb[static_cast<size_t>(k)];
      sum_auto_vram_gb += stage_vram_gb[static_cast<size_t>(k)];
    }
  }
  const auto rp_s7 = platform::ram_probe();
  const double raw_avail_s7_gb = static_cast<double>(rp_s7.avail) / 1e9;
  const double avail_s7_gb = std::max(0.0, raw_avail_s7_gb - static_cast<double>(integrated_vram_b) / 1e9);
  double raw_margin_s7_gb = platform::ram_margin_gb(avail_s7_gb);
  if (s3o.count("ram_margin_gb")) {
    const std::string& sv = s3o.at("ram_margin_gb");
    size_t pos = 0;
    try {
      raw_margin_s7_gb = std::stod(sv, &pos);
    } catch (const std::exception&) {
      fail("s7: invalid s3:ram_margin_gb={}", sv);
    }
    if (pos != sv.size() || !std::isfinite(raw_margin_s7_gb) || raw_margin_s7_gb < 0.0 || raw_margin_s7_gb > 1e6)
      fail("s7: invalid s3:ram_margin_gb={} (finite value in [0, 1e6] GB required)", sv);
  }
  const double margin_s7_gb = raw_margin_s7_gb;
  const uint64_t fixed_host_b = mb.bytes.token_embd + 1500000000ULL;
  const uint64_t usable_host_b =
      avail_s7_gb > margin_s7_gb ? static_cast<uint64_t>((avail_s7_gb - margin_s7_gb) * 1e9) : 0;
  if (n > 1 && cfg_.base.expert_ram_gb < 0 && !s3o.count("ram_gb")) {
    const double fixed_host_gb = static_cast<double>(fixed_host_b) / 1e9;
    const double usable_gb = std::max(0.0, avail_s7_gb - margin_s7_gb - fixed_host_gb - explicit_ram_sum_gb);
    if (usable_gb > 0.0 && sum_auto_exp_gb > usable_gb) {
      for (int k = 0; k < n; ++k) {
        if (cfg_.stages[k].expert_ram_gb >= 0) continue;
        if (sum_auto_nonres_gb <= usable_gb) {
          const double extra_gb = usable_gb - sum_auto_nonres_gb;
          const double w = sum_auto_nonres_gb > 0.0 ? stage_nonres_gb[static_cast<size_t>(k)] / sum_auto_nonres_gb
                         : (sum_auto_vram_gb > 0.0 ? stage_vram_gb[static_cast<size_t>(k)] / sum_auto_vram_gb : (1.0 / n));
          auto_stage_ram_gb[static_cast<size_t>(k)] = stage_nonres_gb[static_cast<size_t>(k)] + extra_gb * w;
        } else {
          const double w = sum_auto_nonres_gb > 0.0 ? stage_nonres_gb[static_cast<size_t>(k)] / sum_auto_nonres_gb : (1.0 / n);
          auto_stage_ram_gb[static_cast<size_t>(k)] = usable_gb * w;
        }
      }
    }
  }
  std::map<int, int> dev_stage_counts;
  for (const auto& st : cfg_.stages) ++dev_stage_counts[st.device];
  std::vector<gpu::Config> stage_configs;
  stage_configs.reserve(cfg_.stages.size());
  for (int k = 0; k < n; ++k) {
    const StageSpec& s = cfg_.stages[k];
    const size_t gi = group_of_stage[static_cast<size_t>(k)];
    const StageGroup& grp = groups_[gi];
    const bool is_tp_rank = grp.is_tp_ep();
    const bool in_terminal_group = (gi + 1 == groups_.size());
    gpu::Config sc = cfg_.base;
    sc.device = s.device;
    sc.shared_device = sc.shared_device || (dev_stage_counts[s.device] >= 2);
    sc.layer_begin = s.layer_begin;
    sc.layer_end = s.layer_end;
    if (is_tp_rank) {
      sc.ep_rank = static_cast<int>(static_cast<size_t>(k) - grp.stage_begin);
      sc.ep_world = static_cast<int>(grp.world());
      if (std::find(sc.tracks_off.begin(), sc.tracks_off.end(), "s3") == sc.tracks_off.end())
        sc.tracks_off.push_back("s3");
    } else if (hybrid_mode) {
      // Hybrid PP prefix stages use zero deferred S4 reservation when 100% ALL-VRAM (0 misses);
      // if a prefix stage intentionally offloads excess experts to RAM (stage_needs_cpu[k]), preserve S4
      // reservation and enable ws_lend below so S3 lends it during decode and reclaims cleanly for S4 prefill.
      if (!stage_needs_cpu[static_cast<size_t>(k)] && sc.prefill_workspace_bytes < 0) sc.prefill_workspace_bytes = 0;
    }
    // Selection happens before Engine sizes its expert cache. S2 owns allocation and S1's on_load performs
    // the actual pool/stream/header/hyper binding; attaching to an already constructed Decode engine is too late.
    if (s.spec_stage) sc.spec_stage = s.spec_stage;
    if (sc.spec_stage) {
      const auto& ledger = sc.spec_stage->ledger;
      if (ledger.mtp_bytes > ledger.total_device_bytes) fail("s7: S2 MTP bytes exceed total allocation on stage {}", k);
      sc.loss_mtp_bytes = ledger.mtp_bytes;
      sc.loss_workspace_bytes = ledger.total_device_bytes - ledger.mtp_bytes;
      if (ledger.device != sc.device || ledger.layer_begin != sc.layer_begin || ledger.layer_end != sc.layer_end ||
          ledger.last_stage != (k + 1 == n)) fail("s7: S2 allocation does not match stage {}", k);
      if (!(in_terminal_group && is_tp_rank) && k + 1 < n && (ledger.has_drafter || ledger.mtp_bytes))
        fail("s7: only the terminal stage/group may own the MTP drafter");
    }
    if (s.expert_vram_gb >= 0) sc.expert_vram_gb = s.expert_vram_gb;
    if (s.expert_ram_gb >= 0) sc.expert_ram_gb = s.expert_ram_gb;
    if (!s.load_cpus.empty()) sc.load_cpus = s.load_cpus;
    if (host_cpu_bw_gbs > 0.0 && sc.cached_cpu_bw_gbs <= 0.0) sc.cached_cpu_bw_gbs = host_cpu_bw_gbs;
    bool stage_link_measured = sc.cached_h2d_gbs > 0.0;
    for (const auto& lm : pr.links)
      if (lm.gpu == s.device) {
        if (lm.h2d_gbs > 0.0) {
          sc.cached_h2d_gbs = lm.h2d_gbs;
          stage_link_measured = true;
        }
        if (lm.d2h_gbs > 0.0) sc.cached_d2h_gbs = lm.d2h_gbs;
        if (lm.hbm_gbs > 0.0) {
          sc.cached_hbm_gbs = lm.hbm_gbs;
          sc.card.hbm_gbs = lm.hbm_gbs;
        }
      }
    for (const auto& g : pr.gpus)
      if (g.index == s.device) {
        sc.card.name = g.name;
        sc.card.vram = s.card_vram ? s.card_vram : g.vram_total;
        sc.sim_vram_applied = s.sim_vram_applied;
        sc.card.cc_major = g.cc_major;
        sc.card.cc_minor = g.cc_minor;
        sc.card.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max, stage_link_measured);
        sc.card.app_clock_mhz = g.sm_clock_cur_mhz > 0 ? g.sm_clock_cur_mhz : g.sm_clock_max_mhz;
        sc.card_integrated = g.integrated;
      }
    if (is_tp_rank) {
      sc.popularity.clear();
    } else if (!pop_text.empty()) {
      const auto p = (tmp / std::format("popularity_stage{}.txt", k)).string();
      std::ofstream pf(p, std::ios::trunc);
      pf << slice_layers(pop_text, s.layer_begin, s.layer_end);
      pf.flush();
      if (!pf.good()) fail("s7: failed to write {}", p);
      sc.popularity = p;
      tmp_files_.push_back(p);
    }
    if (is_tp_rank) {
      if (grp.world() > 1) {
        bool tp_host = (cfg_.link == "host");
        if (!tp_host && cfg_.link == "auto") {
          for (size_t a = grp.stage_begin; a < grp.stage_end && !tp_host; ++a)
            for (size_t b = grp.stage_begin; b < grp.stage_end && !tp_host; ++b) {
              const int da = cfg_.stages[a].device;
              const int db = cfg_.stages[b].device;
              if (da == db) continue;
              int ok = 0, native_atomic = 0;
              if (cudaDeviceCanAccessPeer(&ok, da, db) != cudaSuccess || !ok ||
                  cudaDeviceGetP2PAttribute(&native_atomic, cudaDevP2PAttrNativeAtomicSupported, da, db) != cudaSuccess ||
                  !native_atomic) {
                (void)cudaGetLastError();
                tp_host = true;
              }
            }
        }
        bool tp_nvlink = false;
        if (!tp_host) {
          std::vector<int> grp_devs;
          grp_devs.reserve(grp.stage_end - grp.stage_begin);
          for (size_t a = grp.stage_begin; a < grp.stage_end; ++a) grp_devs.push_back(cfg_.stages[a].device);
          tp_nvlink = probe::all_pairs_nvlink(grp_devs);
        }
        const bool pp_in = (gi > 0);
        const bool pp_out = (gi + 1 < groups_.size());
        sc.track_opts["s7"] = std::format("mode=tp_ep;stage={};stages={}{}{}{}{}",
                                          static_cast<size_t>(k) - grp.stage_begin, grp.world(),
                                          pp_in ? ";pp_in=1" : "", pp_out ? ";pp_out=1" : "",
                                          tp_host ? ";host=1" : "", tp_nvlink ? ";nvlink=1" : "");
      }
    } else {
      auto so = s3o;
      // q2_mask is model-global: S3 checks the full canonical SHA before taking its own stage slice.
      // Unlike popularity and topk, neither q2_mask nor q2_sha256 is rewritten per stage.
      if (topk_it != s3o.end()) {
        const auto p = (tmp / std::format("topk_stage{}.txt", k)).string();
        std::ofstream f(p);
        f << stage_topk[gi];
        f.close();
        if (!f) fail("s7: cannot write stage topk table {}", p);
        so["topk"] = p;
        tmp_files_.push_back(p);
      }
      if (!s.s3_cpus.empty()) so["cpus"] = s.s3_cpus;
      if (auto ts_it = so.find("tier_stats"); ts_it != so.end() && !ts_it->second.empty()) {
        if (tier_stats_path_.empty()) tier_stats_path_ = ts_it->second;
        const std::string st_ts = ts_it->second + ".stage" + std::to_string(k);
        std::error_code ec;
        std::filesystem::remove(st_ts, ec);
        ts_it->second = st_ts;
        stage_tier_stats_files_.push_back(st_ts);
      }
      if (n > 1) {
        for (const char* log_key : {"tier_log", "win_log", "sched_log"}) {
          if (auto lg_it = so.find(log_key); lg_it != so.end() && !lg_it->second.empty())
            lg_it->second += ".stage" + std::to_string(k);
        }
      }
      if (n > 1) {
        int p_idx = 0, p_cnt = 0;
        int n_idx = 0, n_cnt = 0;
        int proc_cpu_stages = 0;
        const bool my_need = stage_needs_cpu[static_cast<size_t>(k)];
        const int my_node = stage_node[static_cast<size_t>(k)];
        for (int j = 0; j < n; ++j) {
          if (stage_needs_cpu[static_cast<size_t>(j)]) ++proc_cpu_stages;
          if (my_need && !stage_needs_cpu[static_cast<size_t>(j)]) continue;
          if (stage_pkg[static_cast<size_t>(k)] < 0 ||
              stage_pkg[static_cast<size_t>(j)] == stage_pkg[static_cast<size_t>(k)]) {
            const int j_node = stage_node[static_cast<size_t>(j)];
            const bool before_pkg = (my_node >= 0 && j_node >= 0 && j_node != my_node)
                                        ? (j_node < my_node)
                                        : (j < k);
            if (before_pkg) ++p_idx;
            ++p_cnt;
          }
          if (my_node < 0 || stage_node[static_cast<size_t>(j)] == my_node) {
            if (j < k) ++n_idx;
            ++n_cnt;
          }
        }
        so["pkg_idx"] = std::to_string(p_idx);
        so["pkg_cnt"] = std::to_string(std::max(1, p_cnt));
        so["node_idx"] = std::to_string(n_idx);
        so["node_cnt"] = std::to_string(std::max(1, n_cnt));
        so["proc_stages"] = std::to_string(std::max(1, proc_cpu_stages));
      }
      if (s.expert_ram_gb >= 0) so["ram_gb"] = std::format("{:.17g}", s.expert_ram_gb);  // stage override wins over a global S3 cap
      else if (auto_stage_ram_gb[static_cast<size_t>(k)] >= 0) {
        const double floored_gb = std::floor(auto_stage_ram_gb[static_cast<size_t>(k)] * 1e6) / 1e6;
        so["ram_gb"] = std::format("{:.6f}", floored_gb);
      }
      const char* env_ws_lend = std::getenv("VX_WS_LEND");
      const bool ws_lend_default_on = !env_ws_lend || !*env_ws_lend || std::atoi(env_ws_lend) != 0;
      if (ws_lend_default_on && !hybrid_mode && sc.prefill_allowed && !so.count("ws_lend") &&
          sc.sel.mode == kern::Mode::Default && !sc.sel.require_batch_invariance) {
        so["ws_lend"] = "1";
      }
      if (!so.empty() || cfg_.base.track_opts.count("s3")) sc.track_opts["s3"] = join_opts(so);
      if (groups_.size() > 1) sc.track_opts["s7"] = std::format("stage={};stages={}", gi, groups_.size());
    }
    stage_configs.push_back(std::move(sc));
  }
  // S3 owns the effective policy/grade decision. Every multi-stage PP/mixed load prepares actual records first;
  // pure TP+EP (single or chained groups with no S3 stages) loads each rank's disjoint [ep_lo, ep_hi) slice directly.
  const bool prepare_pipeline = (n > 1 && !all_tp_ep);
  bool requires_parent = false, has_identity = false;
  std::vector<offload::loss::StagePlanRecord> stage_plans;
  if (prepare_pipeline) stage_plans.reserve(cfg_.stages.size());
  for (int k = 0; k < n; ++k) {
    if (!prepare_pipeline && k > 0 && cfg_.load_gap_s > 0) {
      std::printf("s7: %.0f s pause before loading %s %d\n", cfg_.load_gap_s, tp_ep_mode ? "tp_ep rank" : "stage", k);
      std::fflush(stdout);
      sleep_s(cfg_.load_gap_s);
    }
    const StageSpec& s = cfg_.stages[k];
    const gpu::Config& sc = stage_configs[static_cast<size_t>(k)];
    const double ts = now_s();
    st_.push_back(prepare_pipeline ? gpu::Engine::prepare(mf, mb, sc) : std::make_unique<gpu::Engine>(mf, mb, sc));
    if (prepare_pipeline) {
      const auto& record = st_.back()->prepared_stage_plan();
      if (record.device != sc.device || record.layer_begin != sc.layer_begin || record.layer_end != sc.layer_end ||
          record.mtp_bytes != sc.loss_mtp_bytes)
        fail("s7: prepared allocation record does not match stage {}", k);
      stage_plans.push_back(record);
      requires_parent = requires_parent || st_.back()->prepared_requires_parent();
      const auto& seed = st_.back()->prepared_identity_seed();
      has_identity = has_identity || !seed.model_shard_sha256.empty() || !seed.format_table_sha256.empty() ||
                     !seed.plan_sha256.empty();
    }
    std::printf("s7: %s %d (device %d, layers [%d, %d)) %s in %.1f s\n",
                tp_ep_mode ? "tp_ep rank" : "stage", k, s.device, s.layer_begin, s.layer_end,
                prepare_pipeline ? "prepared" : "loaded", now_s() - ts);
    std::fflush(stdout);
  }
  if (prepare_pipeline) {
    std::shared_ptr<const offload::loss::ProtectedMask> parent;
    if (requires_parent || has_identity) {
      const auto& seed = st_.front()->prepared_identity_seed();
      for (const auto& stage : st_) {
        const auto& other = stage->prepared_identity_seed();
        if (other.model_layers != seed.model_layers || other.experts != seed.experts ||
            other.model_shard_sha256 != seed.model_shard_sha256 || other.format_table_sha256 != seed.format_table_sha256 ||
            !other.plan_sha256.empty())
          fail("s7: prepared stages do not share an unfinished full-model identity");
      }
      const auto identity = plan::finalize_pipeline_loss_identity(seed, stage_plans, &serve::sha256_hex);
      std::vector<size_t> planned;
      for (const auto& record : stage_plans)
        planned.insert(planned.end(), record.planned_global_ids.begin(), record.planned_global_ids.end());
      parent = std::make_shared<const offload::loss::ProtectedMask>(
          offload::loss::ProtectedMask::from_indices(identity, planned, &serve::sha256_hex));
      std::printf("s7: common plan %s, protected parent %s, %zu stages\n",
                  identity.plan_sha256.c_str(), parent->sha256().c_str(), stage_plans.size());
    }
    uint64_t total_ram_budget_b = 0;
    for (size_t k = 0; k < stage_plans.size(); ++k) {
      const auto& record = stage_plans[k];
      if (record.ram_budget_bytes > std::numeric_limits<uint64_t>::max() - total_ram_budget_b)
        fail("s7: prepared stage RAM budget sum overflow");
      total_ram_budget_b += record.ram_budget_bytes;
      std::printf("s7: plan stage %zu device %d layers [%d,%d) KV %llu MTP %llu workspace %llu prefill-in-workspace %llu VRAM-budget %llu RAM-budget %llu planned %zu\n",
                  k, record.device, record.layer_begin, record.layer_end,
                  static_cast<unsigned long long>(record.kv_bytes), static_cast<unsigned long long>(record.mtp_bytes),
                  static_cast<unsigned long long>(record.workspace_bytes), static_cast<unsigned long long>(record.prefill_reserve_bytes),
                  static_cast<unsigned long long>(record.placement_budget_bytes), static_cast<unsigned long long>(record.ram_budget_bytes),
                  record.planned_global_ids.size());
    }
    if (rp_s7.avail > 0) {
      const uint64_t required_b =
          total_ram_budget_b > std::numeric_limits<uint64_t>::max() - fixed_host_b
              ? std::numeric_limits<uint64_t>::max()
              : total_ram_budget_b + fixed_host_b;
      const uint64_t tol_b = 16ULL << 20;  // 16 MiB rounding tolerance across stage budgets
      if (required_b > usable_host_b + tol_b) {
        fail("s7: combined prepared stage RAM pools ({:.2f} GB across {} stages + {:.2f} GB fixed host overhead) exceed usable host RAM ({:.2f} GB of {:.2f} GB available, {:.2f} GB margin)",
             static_cast<double>(total_ram_budget_b) / 1e9, stage_plans.size(),
             static_cast<double>(fixed_host_b) / 1e9,
             static_cast<double>(usable_host_b) / 1e9, avail_s7_gb, margin_s7_gb);
      }
    }
    std::fflush(stdout);
    // All records and, when required, the one common parent precede every large load and graph publication.
    for (int k = 0; k < n; ++k) {
      if (k > 0 && cfg_.load_gap_s > 0) {
        std::printf("s7: %.0f s pause before loading stage %d (big loads on several cards are staggered)\n", cfg_.load_gap_s, k);
        std::fflush(stdout);
        sleep_s(cfg_.load_gap_s);
      }
      const double ts = now_s();
      if (parent) st_[static_cast<size_t>(k)]->finalize_load(*parent);
      else st_[static_cast<size_t>(k)]->finalize_load();
      std::printf("s7: stage %d sealed/loaded in %.1f s\n", k, now_s() - ts);
      std::fflush(stdout);
    }
    const char* env_lend_load = std::getenv("VX_PF_LEND_AT_LOAD");
    if (!env_lend_load || !*env_lend_load || std::atoi(env_lend_load) != 0) {
      (void)release_prefill_workspace();
    }
  }
  // the links: the receiver's VRAM through peer access from the sender's card (or the same card), else the host mailbox
  // (pinned host memory both cards map: boards without P2P between them; PipelineConfig::link = "host" forces it)
  if (cfg_.link != "auto" && cfg_.link != "p2p" && cfg_.link != "host") fail("s7: link mode {}: auto, p2p or host", cfg_.link);
  group_tp_ep_host_link_.assign(groups_.size(), false);
  auto enable_tp_group_links = [&](size_t gi, int begin_idx, int end_idx) {
    std::vector<gpu::Engine*> tp_ptrs;
    tp_ptrs.reserve(static_cast<size_t>(end_idx - begin_idx));
    for (int k = begin_idx; k < end_idx; ++k) tp_ptrs.push_back(st_[static_cast<size_t>(k)].get());
    bool host = (cfg_.link == "host");
    if (!host) {
      for (int a = begin_idx; a < end_idx && !host; ++a)
        for (int b = begin_idx; b < end_idx && !host; ++b) {
          const int da = cfg_.stages[static_cast<size_t>(a)].device;
          const int db = cfg_.stages[static_cast<size_t>(b)].device;
          if (da == db) continue;
          int ok = 0;
          VX_S7CK(cudaDeviceCanAccessPeer(&ok, da, db));
          if (!ok) {
            if (cfg_.link == "p2p") fail("s7: tp_ep device {} cannot access device {} directly (P2P)", da, db);
            host = true;
            break;
          }
          if (cfg_.link == "auto") {
            int native_atomic = 0;
            if (cudaDeviceGetP2PAttribute(&native_atomic, cudaDevP2PAttrNativeAtomicSupported, da, db) != cudaSuccess ||
                !native_atomic) {
              (void)cudaGetLastError();
              host = true;
              break;
            }
          }
          VX_S7CK(cudaSetDevice(da));
          const cudaError_t e = cudaDeviceEnablePeerAccess(db, 0);
          if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
            (void)cudaGetLastError();
            if (cfg_.link == "p2p") fail("s7: tp_ep peer access {} -> {}: {}", da, db, cudaGetErrorString(e));
            host = true;
            break;
          }
          if (e == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
        }
    }
    link_tp_ep_stages(tp_ptrs, host);
    std::string err = check_tp_ep_links(tp_ptrs);
    if (!err.empty() && !host && cfg_.link == "auto") {
      host = true;
      link_tp_ep_stages(tp_ptrs, host);
      err = check_tp_ep_links(tp_ptrs);
    }
    if (!err.empty()) fail("s7: tp_ep link check failed: {}", err);
    if (gi < group_tp_ep_host_link_.size()) group_tp_ep_host_link_[gi] = host;
    tp_ep_host_link_ = tp_ep_host_link_ || host;
  };
  auto link_pp_pair_idx = [&](size_t src_idx, size_t dst_idx) {
    const int a = cfg_.stages[src_idx].device, b = cfg_.stages[dst_idx].device;
    bool host = false;
    if (a != b) {
      int ok = 0;
      VX_S7CK(cudaDeviceCanAccessPeer(&ok, a, b));
      if (cfg_.link == "p2p" && !ok) fail("s7: device {} cannot access device {} directly (P2P), and the link mode is p2p", a, b);
      host = cfg_.link == "host" || !ok;
      if (!host && cfg_.link == "auto") {
        int native_atomic = 0;
        if (cudaDeviceGetP2PAttribute(&native_atomic, cudaDevP2PAttrNativeAtomicSupported, a, b) != cudaSuccess ||
            !native_atomic) {
          (void)cudaGetLastError();
          host = true;
        }
      }
      if (!host) {
        VX_S7CK(cudaSetDevice(a));
        const cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
          (void)cudaGetLastError();
          if (cfg_.link == "p2p") fail("s7: peer access {} -> {}: {}", a, b, cudaGetErrorString(e));
          host = true;
        }
        if (e == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
      }
    }
    link_stages(*st_[src_idx], *st_[dst_idx], host);
    std::string err = check_link(*st_[src_idx], *st_[dst_idx]);
    if (!err.empty() && !host && cfg_.link == "auto") {
      host = true;
      link_stages(*st_[src_idx], *st_[dst_idx], host);
      err = check_link(*st_[src_idx], *st_[dst_idx]);
    }
    if (!err.empty()) fail("s7: link check failed: {}", err);
  };
  for (size_t gi = 0; gi < groups_.size(); ++gi) {
    const auto& grp = groups_[gi];
    if (grp.is_tp_ep()) {
      enable_tp_group_links(gi, static_cast<int>(grp.stage_begin), static_cast<int>(grp.stage_end));
    }
  }
  for (size_t gi = 0; gi + 1 < groups_.size(); ++gi) {
    const size_t src_idx = groups_[gi].stage_end - 1;
    const auto& next_g = groups_[gi + 1];
    if (next_g.is_tp_ep()) {
      std::vector<gpu::Engine*> dsts;
      dsts.reserve(next_g.world());
      for (size_t k = next_g.stage_begin; k < next_g.stage_end; ++k) dsts.push_back(st_[k].get());
      link_pp_to_tpep(*st_[src_idx], dsts);
      std::string err = check_pp_to_tpep(*st_[src_idx], dsts);
      if (!err.empty()) fail("s7: inter-group {}->{} link check failed: {}", gi, gi + 1, err);
    } else {
      link_pp_pair_idx(src_idx, next_g.stage_begin);
    }
  }
  group_pools_.resize(groups_.size());
  for (size_t gi = 0; gi < groups_.size(); ++gi) {
    const auto& grp = groups_[gi];
    if (grp.world() > 1) {
      std::vector<int> devs;
      devs.reserve(grp.world());
      for (size_t k = grp.stage_begin; k < grp.stage_end; ++k) devs.push_back(st_[k]->device());
      group_pools_[gi] = std::make_unique<TpLaunchPool>(devs, grp.stage_begin);
    }
  }
  t_load_ = now_s() - t0;
  } catch (...) {
    group_pools_.clear();
    const auto original = std::current_exception();
    // Body catch (not a constructor function-try-block): members still exist.
    // Finish/retain every linked peer before automatic unique_ptr destruction.
    bool cleanup_ok = true;
    try { close(); }
    catch (const std::exception& e) {
      std::fprintf(stderr, "s7: partial-construction close completion not proven (%s); retaining stages\n", e.what());
      cleanup_ok = false;
    }
    if (!cleanup_ok) {
      for (auto& stg : st_) (void)stg.release();
      st_.clear();
    }
    for (int k = static_cast<int>(st_.size()) - 1; k >= 0; --k) {
      cudaSetDevice(st_[k]->device());
      st_[k].reset();
    }
    for (const auto& sf : stage_tier_stats_files_) {
      std::error_code ec;
      std::filesystem::remove(sf, ec);
    }
    for (const auto& f : tmp_files_) {
      std::error_code ec;
      std::filesystem::remove(f, ec);
    }
    if (!tmp_dir_.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(tmp_dir_, ec);
      tmp_dir_.clear();
    }
    std::rethrow_exception(original);
  }
}

void MultiEngine::begin_close() {
  if (closed_) return;
  closing_ = true;
  begin_all_peers(st_, [](auto& stage) { stage->begin_close(); });
}

void MultiEngine::close() {
  if (closed_) return;
  group_pools_.clear();
  begin_close();  // no stage close()/wait until every stage was sealed
  for (auto& stage : st_) stage->close();
  closed_ = true;
}

MultiEngine::~MultiEngine() {
  try { close(); }
  catch (const std::exception& e) {
    std::fprintf(stderr, "s7: pipeline close completion not proven during destruction (%s); retaining stages\n", e.what());
    for (auto& stg : st_) (void)stg.release();
    st_.clear();
    return;
  } catch (...) {
    std::fprintf(stderr, "s7: pipeline close completion not proven during destruction (unknown error); retaining stages\n");
    for (auto& stg : st_) (void)stg.release();
    st_.clear();
    return;
  }
  for (int k = static_cast<int>(st_.size()) - 1; k >= 0; --k) {
    DevRestoreGuard dev_guard;
    if (k + 1 < static_cast<int>(st_.size()) && cfg_.stop_gap_s > 0) sleep_s(cfg_.stop_gap_s);
    cudaSetDevice(st_[k]->device());
    st_[k].reset();
  }
  if (!tier_stats_path_.empty() && !stage_tier_stats_files_.empty()) {
    bool any_stage_file = false;
    for (const auto& sf : stage_tier_stats_files_) {
      std::error_code ec;
      if (std::filesystem::exists(sf, ec)) {
        any_stage_file = true;
        break;
      }
    }
    if (any_stage_file) {
      std::ofstream out(tier_stats_path_, std::ios::trunc);
      if (out) {
        out << "# vx popularity: layer expert count\n";
        for (const auto& sf : stage_tier_stats_files_) {
          std::ifstream in(sf);
          if (!in) continue;
          std::string line;
          while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            out << line << '\n';
          }
        }
      }
    }
    for (const auto& sf : stage_tier_stats_files_) {
      std::error_code ec;
      std::filesystem::remove(sf, ec);
    }
  }
  for (const auto& f : tmp_files_) {
    std::error_code ec;
    std::filesystem::remove(f, ec);
  }
  if (!tmp_dir_.empty()) {
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir_, ec);
    tmp_dir_.clear();
  }
}

int MultiEngine::open_request() {
  DevRestoreGuard dev_guard;
  if (closing_) fail("s7: pipeline is closing");
  for (auto& e : st_) validate_stage_submission(*e);
  int r = -1;
  size_t opened = 0;
  try {
    for (size_t k = 0; k < st_.size(); ++k) {
      VX_S7CK(cudaSetDevice(st_[k]->device()));
      const int q = st_[k]->open_request();
      if (q < 0) {
        for (size_t j = 0; j < opened; ++j) {
          cudaSetDevice(st_[j]->device());
          st_[j]->close_request(r);
        }
        return -1;
      }
      if (k == 0) {
        r = q;
      } else if (q != r) {
        cudaSetDevice(st_[k]->device());
        st_[k]->close_request(q);
        fail("s7: stages disagree on the request slot ({} vs {})", r, q);
      }
      ++opened;
    }
  } catch (...) {
    for (size_t j = 0; j < opened; ++j) {
      try {
        cudaSetDevice(st_[j]->device());
        st_[j]->close_request(r);
      } catch (...) {
      }
    }
    throw;
  }
  return r;
}
void MultiEngine::close_request(int req) {
  for (auto& e : st_) e->close_request(req);
}
void MultiEngine::set_slot_lang_guard(int req, bool on) {
  for (auto& e : st_) e->set_slot_lang_guard(req, on);
}
void MultiEngine::set_slot_lang_guard_code(int req, int32_t code) {
  for (auto& e : st_) e->set_slot_lang_guard_code(req, code);
}
int MultiEngine::position(int req) const { return st_.back()->position(req); }
void MultiEngine::group_run(size_t g, const std::function<void(size_t)>& fn) const {
  const auto& grp = groups_.at(g);
  if (g < group_pools_.size() && group_pools_[g] && grp.world() > 1) {
    group_pools_[g]->run(fn);
    return;
  }
  DevRestoreGuard dev_guard;
  for (size_t k = grp.stage_begin; k < grp.stage_end; ++k) fn(k);
}
void MultiEngine::tp_run(const std::function<void(size_t)>& fn) const {
  if (has_terminal_tp_ep()) {
    group_run(groups_.size() - 1, fn);
    return;
  }
  DevRestoreGuard dev_guard;
  for (size_t k = 0; k < st_.size(); ++k) fn(k);
}

bool MultiEngine::paged_kv_enabled() const {
  bool any_qsa = false;
  for (const auto& e : st_) {
    if (e->paged_kv_enabled()) any_qsa = true;
  }
  return any_qsa;
}
int MultiEngine::kv_pages_needed(int req, int end_pos, int write_from_pos) const {
  if (!paged_kv_enabled()) return 0;
  int max_need = 0;
  for (const auto& e : st_) {
    if (!e->paged_kv_enabled()) continue;
    max_need = std::max(max_need, e->kv_pages_needed(req, end_pos, write_from_pos));
  }
  return max_need;
}
int MultiEngine::kv_free_pages() const {
  if (!paged_kv_enabled()) return -1;
  int min_free = -1;
  for (const auto& e : st_) {
    if (!e->paged_kv_enabled()) continue;
    const int f = e->kv_free_pages();
    if (min_free < 0 || f < min_free) min_free = f;
  }
  return min_free;
}
int MultiEngine::kv_total_pages() const {
  if (!paged_kv_enabled()) return -1;
  int min_total = -1;
  for (const auto& e : st_) {
    if (!e->paged_kv_enabled()) continue;
    const int t = e->kv_total_pages();
    if (min_total < 0 || t < min_total) min_total = t;
  }
  return min_total;
}

void MultiEngine::step(const std::vector<gpu::StepRow>& rows, std::vector<int32_t>& next, std::vector<std::vector<float>>* logits, bool timed) {
  const int n = static_cast<int>(rows.size());
  if (n <= 0) return;
  int max_r = st_.empty() ? 8 : stage_max_decode_rows(*st_[0]);
  for (size_t k = 1; k < st_.size(); ++k) max_r = std::min(max_r, stage_max_decode_rows(*st_[k]));
  if (max_r <= 0) max_r = 8;
  int mb_cap = max_r;
  if (const char* env_mb = std::getenv("VX_S7_MB"); env_mb && *env_mb) {
    const int v = std::atoi(env_mb);
    if (v > 0) mb_cap = std::min(max_r, v);
  }
  if (n <= mb_cap) {
    gpu::WindowIn w;
    std::map<int, int> req_commits;
    for (int i = 0; i < n; ++i) {
      const gpu::StepRow& s = rows[static_cast<size_t>(i)];
      const int pos = st_.back()->position(s.req) + req_commits[s.req]++;
      w.rows.push_back({s.req, pos, 0, -1, s.token, exec::kRowCommit | (s.want_logits ? exec::kRowLogits : 0u)});
    }
    gpu::StepOut out;
    run_window(w, out, timed);
    next = std::move(out.next);
    if (logits) *logits = std::move(out.logits);
    return;
  }
  const int M = (n + mb_cap - 1) / mb_cap;
  std::vector<gpu::WindowIn> ws(static_cast<size_t>(M));
  std::map<int, int> req_commits;
  int off = 0;
  for (int m = 0; m < M; ++m) {
    const int rem = n - off;
    const int rem_m = M - m;
    const int sz = std::min(mb_cap, (rem + rem_m - 1) / rem_m);
    for (int i = 0; i < sz; ++i) {
      const gpu::StepRow& s = rows[static_cast<size_t>(off + i)];
      const int pos = st_.back()->position(s.req) + req_commits[s.req]++;
      ws[static_cast<size_t>(m)].rows.push_back({s.req, pos, 0, -1, s.token, exec::kRowCommit | (s.want_logits ? exec::kRowLogits : 0u)});
    }
    off += sz;
  }
  std::vector<gpu::StepOut> outs;
  run_windows(ws, outs, timed);
  next.clear();
  next.reserve(static_cast<size_t>(n));
  if (logits) {
    logits->clear();
    logits->reserve(static_cast<size_t>(n));
  }
  for (auto& out : outs) {
    for (int32_t t : out.next) next.push_back(t);
    if (logits) {
      for (auto& lg : out.logits) logits->push_back(std::move(lg));
    }
  }
}

void MultiEngine::run_windows(const std::vector<gpu::WindowIn>& ws, std::vector<gpu::StepOut>& outs, bool timed) {
  if (closing_) fail("s7: pipeline is closing");
  const size_t M = ws.size();
  outs.clear();
  if (M == 0) return;
  outs.resize(M);
  if (M == 1) {
    run_window(ws[0], outs[0], timed);
    return;
  }
  const char* env_wf = std::getenv("VX_S7_WAVEFRONT");
  const bool wf_on = !env_wf || !*env_wf || std::atoi(env_wf) != 0;
  const size_t n = st_.size();
  if (n <= 1 || !wf_on) {
    for (size_t m = 0; m < M; ++m) run_window(ws[m], outs[m], timed);
    return;
  }
  for (size_t m = 0; m < M; ++m) {
    const gpu::WindowIn& w = ws[m];
    if (w.kind == gpu::WindowKind::Tree) {
      const auto* tree = static_cast<const spec::internal::TreeWindow*>(w.track_data);
      if (!tree || tree->identity != spec::internal::TreeWindow::tag) fail("s7: Tree window requires S2 metadata");
      if (tree->allow_pruning) fail("s7: runtime Tree pruning is not supported by the HC/epoch link");
    }
  }
  for (auto& e : st_) validate_stage_submission(*e);
  std::vector<gpu::WindowIn> ws_strip(M);
  std::vector<uint8_t> has_strip(M, 0);
  for (size_t m = 0; m < M; ++m) {
    bool strip = false;
    for (const auto& r : ws[m].rows) strip |= (r.flags & (exec::kRowLogits | exec::kRowHyper)) != 0;
    if (strip) {
      has_strip[m] = 1;
      ws_strip[m] = ws[m];
      for (auto& r : ws_strip[m].rows) r.flags &= ~(exec::kRowLogits | exec::kRowHyper);
    }
  }
  auto w_for = [&](size_t m, size_t k) -> const gpu::WindowIn& {
    return (k + 1 < n && has_strip[m]) ? ws_strip[m] : ws[m];
  };
  struct KvSpan {
    int min_pos = std::numeric_limits<int>::max();
    int max_end = 0;
  };
  std::map<int, KvSpan> kv_spans;
  for (size_t m = 0; m < M; ++m) {
    for (const auto& r : ws[m].rows) {
      if (r.req < 0) continue;
      auto& sp = kv_spans[r.req];
      sp.min_pos = std::min(sp.min_pos, r.pos);
      sp.max_end = std::max(sp.max_end, r.pos + 1);
    }
  }
  auto align_stage_epochs = [&]() noexcept {
    uint32_t target_ep = 0;
    for (size_t j = 0; j < n; ++j) target_ep = std::max(target_ep, stage_epoch(*st_[j]));
    for (size_t j = 0; j < n; ++j) st_[j]->advance_epoch_to(target_ep);
  };
  auto seal_quietly = [&]() noexcept {
    try {
      begin_close();
    } catch (const std::exception& e) {
      std::fprintf(stderr, "s7: pipeline seal failed: %s\n", e.what());
    } catch (...) {
    }
  };
  struct WavefrontGuard {
    std::vector<std::unique_ptr<gpu::Engine>>& stages;
    ~WavefrontGuard() {
      for (auto& e : stages) set_stage_wavefront(*e, false);
    }
  };

  // Phase 1: prepare_window and KV reservation across all stages before any stage staging or graph launch.
  DevRestoreGuard dev_guard;
  try {
    for (size_t k = 0; k < n; ++k) {
      VX_S7CK(cudaSetDevice(st_[k]->device()));
      st_[k]->prepare_window(w_for(0, k), timed);
      if (st_[k]->paged_kv_enabled()) {
        for (const auto& [rq, sp] : kv_spans) {
          st_[k]->ensure_kv_pages(rq, sp.max_end, sp.min_pos == std::numeric_limits<int>::max() ? -1 : sp.min_pos);
        }
      }
    }
  } catch (...) {
    const auto err = std::current_exception();
    for (size_t j = 0; j < n; ++j) {
      st_[j]->abort_unstaged_window();
      st_[j]->clear_attached_spec_window();
    }
    align_stage_epochs();
    if (is_device_fault_error(err)) seal_quietly();
    std::rethrow_exception(err);
  }

  for (auto& e : st_) set_stage_wavefront(*e, true);
  WavefrontGuard wf_guard{st_};

  const double t0 = now_s();
  gpu::StepOut tmp;
  for (size_t m = 0; m < M; ++m) {
    // Phase 1 (subsequent microbatches): validate rows and KV pages before staging.
    if (m > 0) {
      try {
        for (size_t k = 0; k < n; ++k) {
          VX_S7CK(cudaSetDevice(st_[k]->device()));
          st_[k]->prepare_window(w_for(m, k), timed);
        }
      } catch (...) {
        const auto err = std::current_exception();
        for (size_t j = 0; j < n; ++j) {
          st_[j]->abort_unstaged_window();
          st_[j]->clear_attached_spec_window();
        }
        align_stage_epochs();
        if (is_device_fault_error(err)) seal_quietly();
        std::rethrow_exception(err);
      }
    }

    // Phase 2: stage_run across macro-stage groups (parallel within each TP+EP group).
    std::vector<uint8_t> staged_flags(n, 0);
    std::exception_ptr stage_err;
    for (size_t gi = 0; gi < groups_.size() && !stage_err; ++gi) {
      const auto& grp = groups_[gi];
      if (gi < group_pools_.size() && group_pools_[gi] && grp.world() > 1) {
        group_pools_[gi]->run_collect([&](size_t k) {
          VX_S7CK(cudaSetDevice(st_[k]->device()));
          st_[k]->stage_run(w_for(m, k), timed);
          staged_flags[k] = 1;
        });
        for (size_t r = 0; r < group_pools_[gi]->errs.size(); ++r) {
          if (group_pools_[gi]->errs[r] && !stage_err) stage_err = group_pools_[gi]->errs[r];
          group_pools_[gi]->errs[r] = nullptr;
        }
      } else {
        for (size_t k = grp.stage_begin; k < grp.stage_end && !stage_err; ++k) {
          try {
            VX_S7CK(cudaSetDevice(st_[k]->device()));
            st_[k]->stage_run(w_for(m, k), timed);
            staged_flags[k] = 1;
          } catch (...) {
            stage_err = std::current_exception();
          }
        }
      }
    }
    if (stage_err) {
      for (size_t j = 0; j < n; ++j) {
        if (staged_flags[j]) st_[j]->abort_staged_run();
        else st_[j]->abort_unstaged_window();
        st_[j]->clear_attached_spec_window();
      }
      align_stage_epochs();
      if (is_device_fault_error(stage_err)) seal_quietly();
      std::rethrow_exception(stage_err);
    }

    std::vector<std::vector<gpu::Engine::ReqStateSnap>> req_snaps(n);
    for (size_t k = 0; k < n; ++k) req_snaps[k] = st_[k]->snapshot_window_requests(w_for(m, k));

    // Phase 3: launch_staged_run across macro-stage groups in order (simultaneous launch inside each TP+EP group).
    bool need_s1_logits = false;
    if (has_terminal_tp_ep() && ws[m].kind != gpu::WindowKind::Tree) {
      for (const auto& r : ws[m].rows)
        if (r.flags & exec::kRowLogits) { need_s1_logits = true; break; }
    }
    const int s1_R = static_cast<int>(ws[m].rows.size());
    const bool mat_s1_logits = need_s1_logits && has_terminal_tp_ep() && st_[tp_begin()]->s1_logits_deferred(s1_R);

    std::vector<uint8_t> launched_flags(n, 0);
    std::exception_ptr launch_err;
    for (size_t gi = 0; gi < groups_.size() && !launch_err; ++gi) {
      const auto& grp = groups_[gi];
      const bool do_mat = mat_s1_logits && (gi + 1 == groups_.size());
      if (gi < group_pools_.size() && group_pools_[gi] && grp.world() > 1) {
        group_pools_[gi]->run_collect([&](size_t k) {
          VX_S7CK(cudaSetDevice(st_[k]->device()));
          st_[k]->launch_staged_run();
          launched_flags[k] = 1;
          if (do_mat) st_[k]->materialize_s1_logits(s1_R);
        });
        for (size_t r = 0; r < group_pools_[gi]->errs.size(); ++r) {
          if (group_pools_[gi]->errs[r] && !launch_err) launch_err = group_pools_[gi]->errs[r];
          group_pools_[gi]->errs[r] = nullptr;
        }
      } else {
        for (size_t k = grp.stage_begin; k < grp.stage_end && !launch_err; ++k) {
          try {
            VX_S7CK(cudaSetDevice(st_[k]->device()));
            st_[k]->launch_staged_run();
            launched_flags[k] = 1;
          } catch (...) {
            launch_err = std::current_exception();
          }
        }
      }
    }
    if (launch_err) {
      for (size_t j = 0; j < n; ++j) {
        if (launched_flags[j]) st_[j]->clear_attached_spec_window();
        else {
          st_[j]->abort_staged_run();
          st_[j]->clear_attached_spec_window();
        }
      }
      align_stage_epochs();
      seal_quietly();
      std::rethrow_exception(launch_err);
    }

    // Phase 4: drain end_run across ALL launched groups without breaking early on RequestError.
    std::exception_ptr first_err;
    std::exception_ptr fatal_err;
    for (size_t gi = 0; gi < groups_.size(); ++gi) {
      const auto& grp = groups_[gi];
      if (gi < group_pools_.size() && group_pools_[gi] && grp.world() > 1) {
        std::vector<gpu::StepOut> tmps(grp.world());
        group_pools_[gi]->run_collect([&](size_t k) {
          VX_S7CK(cudaSetDevice(st_[k]->device()));
          st_[k]->end_run(w_for(m, k), k + 1 < n ? tmps[k - grp.stage_begin] : outs[m], timed);
        });
        for (size_t r = 0; r < group_pools_[gi]->errs.size(); ++r) {
          if (const auto& cur = group_pools_[gi]->errs[r]) {
            if (!first_err) first_err = cur;
            if (!is_recoverable_request_error(cur) && !fatal_err) fatal_err = cur;
          }
          group_pools_[gi]->errs[r] = nullptr;
        }
      } else {
        for (size_t k = grp.stage_begin; k < grp.stage_end; ++k) {
          try {
            VX_S7CK(cudaSetDevice(st_[k]->device()));
            st_[k]->end_run(w_for(m, k), k + 1 < n ? tmp : outs[m], timed);
          } catch (...) {
            const auto cur = std::current_exception();
            if (!first_err) first_err = cur;
            if (!is_recoverable_request_error(cur) && !fatal_err) fatal_err = cur;
          }
        }
      }
    }
    if (first_err || fatal_err) {
      for (size_t j = 0; j < n; ++j) {
        st_[j]->restore_window_requests(req_snaps[j]);
        st_[j]->clear_attached_spec_window();
      }
      align_stage_epochs();
      if (fatal_err) {
        seal_quietly();
        std::rethrow_exception(fatal_err);
      }
      std::rethrow_exception(first_err);
    }
  }
  host_window_us_ += (now_s() - t0) * 1e6;
  host_windows_ += M;
  const uint32_t ep = stage_epoch(*st_[0]);
  for (size_t k = 1; k < n; ++k)
    if (stage_epoch(*st_[k]) != ep) fail("s7: stage {} is at window {}, stage 0 at {}", k, stage_epoch(*st_[k]), ep);
}

void MultiEngine::run_window(const gpu::WindowIn& w, gpu::StepOut& out, bool timed) {
  DevRestoreGuard dev_guard;
  if (closing_) fail("s7: pipeline is closing");
  if (w.kind == gpu::WindowKind::Tree) {
    const auto* tree = static_cast<const spec::internal::TreeWindow*>(w.track_data);
    if (!tree || tree->identity != spec::internal::TreeWindow::tag) fail("s7: Tree window requires S2 metadata");
    if (tree->allow_pruning) fail("s7: runtime Tree pruning is not supported by the HC/epoch link");
  }
  for (auto& e : st_) validate_stage_submission(*e);  // reject a closed peer before any launch
  const size_t n = st_.size();
  auto seal_quietly = [&]() noexcept {
    try {
      begin_close();
    } catch (const std::exception& e) {
      std::fprintf(stderr, "s7: pipeline seal failed: %s\n", e.what());
    } catch (...) {
    }
  };
  if (n == 1) {
    VX_S7CK(cudaSetDevice(st_[0]->device()));
    try {
      st_[0]->prepare_window(w, timed);
    } catch (...) {
      const auto err = std::current_exception();
      st_[0]->abort_unstaged_window();
      st_[0]->clear_attached_spec_window();
      if (is_device_fault_error(err)) seal_quietly();
      std::rethrow_exception(err);
    }
    const auto snap0 = st_[0]->snapshot_window_requests(w);
    gpu::StepOut complete;
    try {
      st_[0]->run_window(w, complete, timed);
    } catch (...) {
      const auto err = std::current_exception();
      st_[0]->restore_window_requests(snap0);
      st_[0]->clear_attached_spec_window();
      if (is_device_fault_error(err)) seal_quietly();
      std::rethrow_exception(err);
    }
    out = std::move(complete);
    return;
  }

  // Earlier stages copy nothing out (logits and final HC streams belong to the last stage).
  bool strip = false;
  for (const auto& r : w.rows) strip |= (r.flags & (exec::kRowLogits | exec::kRowHyper)) != 0;
  gpu::WindowIn ws;
  if (strip) {
    ws = w;  // retain kind, groups, parent/row order and the borrowed S2 track_data through every end_run
    for (auto& r : ws.rows) r.flags &= ~(exec::kRowLogits | exec::kRowHyper);
  }
  auto w_stage = [&](size_t k) -> const gpu::WindowIn& {
    return (k + 1 < n && strip) ? ws : w;
  };
  auto align_stage_epochs = [&]() noexcept {
    uint32_t target_ep = 0;
    for (size_t j = 0; j < n; ++j) target_ep = std::max(target_ep, stage_epoch(*st_[j]));
    for (size_t j = 0; j < n; ++j) st_[j]->advance_epoch_to(target_ep);
  };

  // Phase 1: prepare_window on all stages.
  try {
    for (size_t k = 0; k < n; ++k) {
      VX_S7CK(cudaSetDevice(st_[k]->device()));
      st_[k]->prepare_window(w_stage(k), timed);
    }
  } catch (...) {
    const auto err = std::current_exception();
    for (size_t j = 0; j < n; ++j) {
      st_[j]->abort_unstaged_window();
      st_[j]->clear_attached_spec_window();
    }
    align_stage_epochs();
    if (is_device_fault_error(err)) seal_quietly();
    std::rethrow_exception(err);
  }

  // Phase 2: stage_run across macro-stage groups (parallel within each TP+EP group).
  std::vector<uint8_t> staged_flags(n, 0);
  std::exception_ptr stage_err;
  for (size_t gi = 0; gi < groups_.size() && !stage_err; ++gi) {
    const auto& grp = groups_[gi];
    if (gi < group_pools_.size() && group_pools_[gi] && grp.world() > 1) {
      group_pools_[gi]->run_collect([&](size_t k) {
        VX_S7CK(cudaSetDevice(st_[k]->device()));
        st_[k]->stage_run(w_stage(k), timed);
        staged_flags[k] = 1;
      });
      for (size_t r = 0; r < group_pools_[gi]->errs.size(); ++r) {
        if (group_pools_[gi]->errs[r] && !stage_err) stage_err = group_pools_[gi]->errs[r];
        group_pools_[gi]->errs[r] = nullptr;
      }
    } else {
      for (size_t k = grp.stage_begin; k < grp.stage_end && !stage_err; ++k) {
        try {
          VX_S7CK(cudaSetDevice(st_[k]->device()));
          st_[k]->stage_run(w_stage(k), timed);
          staged_flags[k] = 1;
        } catch (...) {
          stage_err = std::current_exception();
        }
      }
    }
  }
  if (stage_err) {
    for (size_t j = 0; j < n; ++j) {
      if (staged_flags[j]) st_[j]->abort_staged_run();
      else st_[j]->abort_unstaged_window();
      st_[j]->clear_attached_spec_window();
    }
    align_stage_epochs();
    if (is_device_fault_error(stage_err)) seal_quietly();
    std::rethrow_exception(stage_err);
  }

  std::vector<std::vector<gpu::Engine::ReqStateSnap>> req_snaps(n);
  for (size_t k = 0; k < n; ++k) req_snaps[k] = st_[k]->snapshot_window_requests(w_stage(k));

  // Phase 3 + 4: launch_staged_run + drain end_run.
  bool need_s1_logits = false;
  if (has_terminal_tp_ep() && w.kind != gpu::WindowKind::Tree) {
    for (const auto& r : w.rows)
      if (r.flags & exec::kRowLogits) { need_s1_logits = true; break; }
  }
  const int s1_R = static_cast<int>(w.rows.size());
  const bool mat_s1_logits = need_s1_logits && has_terminal_tp_ep() && st_[tp_begin()]->s1_logits_deferred(s1_R);

  const double t0 = now_s();
  std::vector<uint8_t> launched_flags(n, 0);
  std::exception_ptr launch_err;
  gpu::StepOut tmp, complete;
  std::exception_ptr first_err;
  std::exception_ptr fatal_err;
  if (groups_.size() == 1 && !group_pools_.empty() && group_pools_[0] && !mat_s1_logits) {
    std::vector<gpu::StepOut> tmps(n > 0 ? n - 1 : 0);
    group_pools_[0]->run_collect([&](size_t k) {
      VX_S7CK(cudaSetDevice(st_[k]->device()));
      st_[k]->launch_staged_run();
      launched_flags[k] = 1;
      st_[k]->end_run(w_stage(k), k + 1 < n ? tmps[k] : complete, timed);
    });
    for (size_t r = 0; r < group_pools_[0]->errs.size(); ++r) {
      if (const auto& cur = group_pools_[0]->errs[r]) {
        if (!launched_flags[group_pools_[0]->base_k + r] && !launch_err) launch_err = cur;
        if (!first_err) first_err = cur;
        if (!is_recoverable_request_error(cur) && !fatal_err) fatal_err = cur;
      }
      group_pools_[0]->errs[r] = nullptr;
    }
    if (launch_err) {
      for (size_t j = 0; j < n; ++j) {
        if (launched_flags[j]) st_[j]->clear_attached_spec_window();
        else {
          st_[j]->abort_staged_run();
          st_[j]->clear_attached_spec_window();
        }
      }
      align_stage_epochs();
      seal_quietly();
      std::rethrow_exception(launch_err);
    }
  } else {
    for (size_t gi = 0; gi < groups_.size() && !launch_err; ++gi) {
      const auto& grp = groups_[gi];
      const bool do_mat = mat_s1_logits && (gi + 1 == groups_.size());
      if (gi < group_pools_.size() && group_pools_[gi] && grp.world() > 1) {
        group_pools_[gi]->run_collect([&](size_t k) {
          VX_S7CK(cudaSetDevice(st_[k]->device()));
          st_[k]->launch_staged_run();
          launched_flags[k] = 1;
          if (do_mat) st_[k]->materialize_s1_logits(s1_R);
        });
        for (size_t r = 0; r < group_pools_[gi]->errs.size(); ++r) {
          if (group_pools_[gi]->errs[r] && !launch_err) launch_err = group_pools_[gi]->errs[r];
          group_pools_[gi]->errs[r] = nullptr;
        }
      } else {
        for (size_t k = grp.stage_begin; k < grp.stage_end && !launch_err; ++k) {
          try {
            VX_S7CK(cudaSetDevice(st_[k]->device()));
            st_[k]->launch_staged_run();
            launched_flags[k] = 1;
          } catch (...) {
            launch_err = std::current_exception();
          }
        }
      }
    }
    if (launch_err) {
      for (size_t j = 0; j < n; ++j) {
        if (launched_flags[j]) st_[j]->clear_attached_spec_window();
        else {
          st_[j]->abort_staged_run();
          st_[j]->clear_attached_spec_window();
        }
      }
      align_stage_epochs();
      seal_quietly();
      std::rethrow_exception(launch_err);
    }
    for (size_t gi = 0; gi < groups_.size(); ++gi) {
      const auto& grp = groups_[gi];
      if (gi < group_pools_.size() && group_pools_[gi] && grp.world() > 1) {
        std::vector<gpu::StepOut> tmps(grp.world());
        group_pools_[gi]->run_collect([&](size_t k) {
          VX_S7CK(cudaSetDevice(st_[k]->device()));
          st_[k]->end_run(w_stage(k), k + 1 < n ? tmps[k - grp.stage_begin] : complete, timed);
        });
        for (size_t r = 0; r < group_pools_[gi]->errs.size(); ++r) {
          if (const auto& cur = group_pools_[gi]->errs[r]) {
            if (!first_err) first_err = cur;
            if (!is_recoverable_request_error(cur) && !fatal_err) fatal_err = cur;
          }
          group_pools_[gi]->errs[r] = nullptr;
        }
      } else {
        for (size_t k = grp.stage_begin; k < grp.stage_end; ++k) {
          try {
            VX_S7CK(cudaSetDevice(st_[k]->device()));
            st_[k]->end_run(w_stage(k), k + 1 < n ? tmp : complete, timed);
          } catch (...) {
            const auto cur = std::current_exception();
            if (!first_err) first_err = cur;
            if (!is_recoverable_request_error(cur) && !fatal_err) fatal_err = cur;
          }
        }
      }
    }
  }
  if (first_err || fatal_err) {
    for (size_t j = 0; j < n; ++j) {
      st_[j]->restore_window_requests(req_snaps[j]);
      st_[j]->clear_attached_spec_window();
    }
    align_stage_epochs();
    if (fatal_err) {
      seal_quietly();
      std::rethrow_exception(fatal_err);
    }
    std::rethrow_exception(first_err);
  }

  host_window_us_ += (now_s() - t0) * 1e6;
  ++host_windows_;
  const uint32_t ep = stage_epoch(*st_[0]);
  for (size_t k = 1; k < n; ++k)
    if (stage_epoch(*st_[k]) != ep) fail("s7: stage {} is at window {}, stage 0 at {}", k, stage_epoch(*st_[k]), ep);
  // Publish the final stage's next/logits/hyper/verify together only after all peers completed this epoch.
  // Accepted-path commit stays with S2; this caller neither advances Tree history nor repeats the root.
  out = std::move(complete);
}

std::string MultiEngine::load_report() const {
  DevRestoreGuard dev_guard;
  std::string s;
  for (size_t gi = 0; gi < groups_.size(); ++gi) {
    const auto& grp = groups_[gi];
    for (size_t k = grp.stage_begin; k < grp.stage_end; ++k) {
      const StageSpec& sp = cfg_.stages[k];
      char bus[32] = {};
      if (cudaDeviceGetPCIBusId(bus, sizeof bus, sp.device) != cudaSuccess) bus[0] = 0;
      if (grp.is_tp_ep()) {
        s += std::format("== {}tp_ep group {}/{} rank {}/{}: device {} (PCI {}), model layers [{}, {}){}, MoE all-reduce over {}\n",
                         is_hybrid() ? "hybrid " : "", gi, groups_.size(), k - grp.stage_begin, grp.world(),
                         sp.device, bus, sp.layer_begin, sp.layer_end,
                         sp.s3_cpus.empty() ? "" : std::format(", S3 CPU lane {}", sp.s3_cpus),
                         host_link(*st_[k]) ? "host mailbox" : "P2P");
      } else {
        const char* in = gi == 0 ? "" : host_link(*st_[k]) ? ", input over the host mailbox" : sp.device == cfg_.stages[k - 1].device ? ", input on the same card" : ", input over P2P";
        s += std::format("== stage {} of {}: device {} (PCI {}), model layers [{}, {}){}{}\n", k, st_.size(), sp.device, bus, sp.layer_begin,
                         sp.layer_end, sp.s3_cpus.empty() ? "" : std::format(", S3 CPU lane {}", sp.s3_cpus), in);
      }
      VX_S7CK(cudaSetDevice(sp.device));
      s += st_[k]->load_report();
      const auto& attached = sp.spec_stage ? sp.spec_stage : cfg_.base.spec_stage;
      if (attached) {
        const auto& a = attached->ledger;
        s += std::format("s7 S2 allocation before expert placement: {} bytes (window {}, activations {}, local scratch {}, MTP {}, sampler {})\n",
                         a.total_device_bytes, a.window_bytes, a.activation_bytes, a.local_scratch_bytes, a.mtp_bytes, a.sampler_bytes);
      }
    }
  }
  if (is_tp_ep()) {
    s += std::format("tp_ep: {} rank(s), links checked (all-to-all MoE all-reduce), load {:.1f} s\n",
                     st_.size(), t_load_);
  } else if (is_hybrid()) {
    std::string chain;
    for (size_t gi = 0; gi < groups_.size(); ++gi) {
      if (gi > 0) chain += " -> ";
      const auto& g = groups_[gi];
      chain += g.is_tp_ep()
                   ? std::format("TP-EP-{}[{},{})", g.world(), g.layer_begin, g.layer_end)
                   : std::format("PP[{},{})", g.layer_begin, g.layer_end);
    }
    s += std::format("hybrid: {} ({} cards total), links checked, load {:.1f} s\n",
                     chain, st_.size(), t_load_);
  } else {
    s += std::format("pipeline: {} stage(s), links checked (pattern through every inbox slot), load {:.1f} s\n",
                     st_.size(), t_load_);
  }
  return s;
}
std::string MultiEngine::io_report() const {
  for (const auto& e : st_)
    if (std::string r = e->io_report(); !r.empty()) return r;
  return "";
}
std::vector<gpu::LayerTime> MultiEngine::layer_times() const {
  std::vector<gpu::LayerTime> v;
  for (const auto& grp : groups_) {
    const auto t = st_[grp.stage_end - 1]->layer_times();
    v.insert(v.end(), t.begin(), t.end());
  }
  return v;
}
std::vector<gpu::Counters> MultiEngine::counters() const {
  DevRestoreGuard dev_guard;
  std::vector<gpu::Counters> v;
  for (const auto& grp : groups_) {
    if (!grp.is_tp_ep()) {
      VX_S7CK(cudaSetDevice(st_[grp.stage_begin]->device()));
      const auto c = st_[grp.stage_begin]->counters();
      v.insert(v.end(), c.begin(), c.end());
    } else {
      std::vector<gpu::Counters> agg;
      for (size_t k = grp.stage_begin; k < grp.stage_end; ++k) {
        VX_S7CK(cudaSetDevice(st_[k]->device()));
        const auto c = st_[k]->counters();
        if (agg.empty()) {
          agg = c;
        } else {
          const size_t m = std::min(agg.size(), c.size());
          for (size_t i = 0; i < m; ++i) {
            agg[i].cells += c[i].cells;
            agg[i].misses += c[i].misses;
            agg[i].miss_bytes += c[i].miss_bytes;
            agg[i].windows = std::max(agg[i].windows, c[i].windows);
          }
        }
      }
      v.insert(v.end(), agg.begin(), agg.end());
    }
  }
  return v;
}
void MultiEngine::reset_counters() {
  DevRestoreGuard dev_guard;
  for (auto& e : st_) {
    VX_S7CK(cudaSetDevice(e->device()));
    e->reset_counters();
    take_stage_times(*e);
  }
  host_window_us_ = 0;
  host_windows_ = 0;
}
const kern::Registry& MultiEngine::registry() const { return st_.front()->registry(); }
double MultiEngine::load_seconds() const { return t_load_; }
int MultiEngine::timed_steps() const { return st_.back()->timed_steps(); }
double MultiEngine::head_us() const { return st_.back()->head_us(); }
double MultiEngine::window_gap_us() const { return 0.0; }
const kern::CardKey& MultiEngine::card() const { return st_.front()->card(); }
std::vector<float> MultiEngine::dump_kv(int, int) const { fail("s7: --dump-kv is not offered for pipelines (each stage holds its own layers' KV)"); }
uint64_t MultiEngine::resident_expert_bytes() const {
  uint64_t b = 0;
  for (const auto& e : st_) b += e->resident_expert_bytes();
  return b;
}
uint64_t MultiEngine::ram_expert_bytes() const {
  uint64_t b = 0;
  for (const auto& e : st_) b += e->ram_expert_bytes();
  return b;
}

uint64_t MultiEngine::release_prefill_workspace() {
  DevRestoreGuard dev_guard;
  uint64_t freed = 0;
  for (auto& e : st_) {
    VX_S7CK(cudaSetDevice(e->device()));
    freed += e->release_prefill_workspace();
  }
  return freed;
}

void MultiEngine::acquire_prefill_workspace() {
  DevRestoreGuard dev_guard;
  for (auto& e : st_) {
    VX_S7CK(cudaSetDevice(e->device()));
    e->acquire_prefill_workspace();
  }
}

std::string MultiEngine::stage_report(bool reset) {
  DevRestoreGuard dev_guard;
  std::string s = std::format("pipeline per window (host: stage 0 launch -> last stage done): {:.1f} us over {} windows\n",
                              host_windows_ ? host_window_us_ / static_cast<double>(host_windows_) : 0.0, host_windows_);
  s += "stage device layers      wait_us  recv_us  busy_us  send_us  miss/win  miss_MB/win  miss_GB/s  (device clocks of each card; wait = idle "
       "inside the stage's graph; misses = CPU items + link pulls, GB/s over the host window time)\n";
  const double win_us = host_windows_ ? host_window_us_ / static_cast<double>(host_windows_) : 0.0;
  for (size_t k = 0; k < st_.size(); ++k) {
    StageTimes t = reset ? take_stage_times(*st_[k]) : StageTimes{};
    const double w = static_cast<double>(std::max<uint64_t>(1, t.windows));
    VX_S7CK(cudaSetDevice(st_[k]->device()));
    uint64_t miss = 0, mbytes = 0, wins = 0;
    for (const auto& c : st_[k]->counters()) miss += c.misses, mbytes += c.miss_bytes, wins = std::max<uint64_t>(wins, c.windows);
    const double cw = static_cast<double>(std::max<uint64_t>(1, wins));
    s += std::format("{:5} {:6} [{:2},{:2})  {:9.1f} {:8.1f} {:8.1f} {:8.1f}  {:8.1f}  {:11.2f}  {:9.2f}  ({} windows{})\n", k, cfg_.stages[k].device,
                     cfg_.stages[k].layer_begin, cfg_.stages[k].layer_end, t.wait_us / w, t.recv_us / w, t.busy_us / w, t.send_us / w,
                     static_cast<double>(miss) / cw, static_cast<double>(mbytes) / 1e6 / cw,
                     win_us > 0 ? static_cast<double>(mbytes) / cw / (win_us * 1e3) : 0.0, t.windows,
                     t.errors ? std::format(", {} receive timeouts", t.errors) : std::string());
  }
  if (reset) host_window_us_ = 0, host_windows_ = 0;
  return s;
}

}  // namespace vx::multi
