// vx-tier: host/SSD memory-tier diagnostic and benchmark tool.
//   vx-tier ssd <file> [--qd 32] [--seconds 20] [--bs 712704] [--every 1]
//       random direct reads of expert-slab size over the file through the tier's SSD queue: the measured service rate
//       (short / long average, the market's and the SSD lane's input) once per interval. Reads only (O_DIRECT: the
//       page cache is neither filled nor pushed out).
//   vx-tier pinned <GB> [--cpus LIST]
//       THP arena + first touch + cudaHostRegister: touch and register time, plus driver registration limit probe
//   vx-tier cache <file>...
//       how much of each file the OS page cache holds (mincore; cold-start page-cache reuse)
//   vx-tier swap <model.gguf> --prompt F [--gen K] [--more M] [--ssd FILE] [engine options]
//       request state between tiers: K greedy tokens, the request's state out to RAM (or the SSD file), a filler request
//       takes its slot, the state comes back into another slot, M more tokens; against the same request never moved -
//       tokens and logits must be equal bit for bit (use --mode reproducible: fixed CPU / GPU split)
//   vx-tier first <model.gguf> --prompt F [--gen 512] [--block 64] [engine options]
//       process start -> load -> first token -> tok/s per block of tokens: cold-start latency and warm-up curve
//   engine options: --device N --max-context N --expert-ram-gb X --expert-vram-gb X --popularity F --load-cpus LIST
//                   --load-threads N --mode default|exact|reproducible --track-off NAME,... --track-opt NAME:OPTS
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.h"
#include "gguf/gguf.h"
#include "gpu/engine.h"
#include "kern/kcommon.cuh"
#include "kern/registry.h"
#include "model/qwen4exp.h"
#include "platform/platform.h"
#include "probe/probe.h"
#include "prefill/prefill.h"
#include "tier/page_cache.h"
#include "tier/pinned.h"
#include "tier/ssd_io.h"
#include "tier/state_api.h"

using namespace vx;



namespace {
using Opt = std::map<std::string, std::string>;
std::string get(const Opt& o, const std::string& k, const std::string& d = "") {
  const auto it = o.find(k);
  return it == o.end() ? d : it->second;
}
std::vector<std::string> split(const std::string& s, char c) {
  std::vector<std::string> v;
  std::stringstream ss(s);
  std::string x;
  while (std::getline(ss, x, c)) v.push_back(x);
  return v;
}
int parse_int_strict(const std::string& s, const char* what) {
  size_t pos = 0;
  int v = 0;
  try {
    v = std::stoi(s, &pos);
  } catch (const std::exception&) {
    fail("vx-tier: invalid integer '{}' for {}", s, what);
  }
  if (pos != s.size()) fail("vx-tier: invalid integer '{}' for {}", s, what);
  return v;
}
uint64_t parse_u64_strict(const std::string& s, const char* what) {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  const std::string t = s.substr(b, e - b);
  if (t.empty() || t[0] == '-') fail("vx-tier: invalid unsigned integer '{}' for {}", s, what);
  size_t pos = 0;
  unsigned long long v = 0;
  try {
    v = std::stoull(t, &pos);
  } catch (const std::exception&) {
    fail("vx-tier: invalid unsigned integer '{}' for {}", s, what);
  }
  if (pos != t.size()) fail("vx-tier: invalid unsigned integer '{}' for {}", s, what);
  return static_cast<uint64_t>(v);
}
double parse_double_strict(const std::string& s, const char* what) {
  size_t pos = 0;
  double v = 0.0;
  try {
    v = std::stod(s, &pos);
  } catch (const std::exception&) {
    fail("vx-tier: invalid number '{}' for {}", s, what);
  }
  if (pos != s.size() || !std::isfinite(v)) fail("vx-tier: invalid number '{}' for {}", s, what);
  return v;
}
int checked_ctx_sum(size_t prompt_len, int a, int b, const char* cmd) {
  const int64_t tot = static_cast<int64_t>(prompt_len) + static_cast<int64_t>(a) + static_cast<int64_t>(b) + 16;
  if (prompt_len > static_cast<size_t>(std::numeric_limits<int>::max()) ||
      tot < 2 || tot > std::numeric_limits<int>::max())
    fail("{}: prompt + gen length exceeds max context limit", cmd);
  return static_cast<int>(tot);
}
std::vector<int> int_list(const std::string& s) {
  constexpr int kMaxListId = 65535;
  constexpr size_t kMaxListCount = 4096;
  std::vector<int> out;
  for (const auto& part : split(s, ',')) {
    if (part.empty()) continue;
    const size_t d = part.find('-');
    if (d == std::string::npos) {
      const int id = parse_int_strict(part, "cpu list");
      if (id < 0 || id > kMaxListId) fail("vx-tier: invalid cpu id '{}'", part);
      if (out.size() >= kMaxListCount) fail("vx-tier: cpu list exceeds maximum size ({})", kMaxListCount);
      out.push_back(id);
    } else {
      if (part.find('-', d + 1) != std::string::npos) fail("vx-tier: invalid cpu range '{}'", part);
      const int lo = parse_int_strict(part.substr(0, d), "range start");
      const int hi = parse_int_strict(part.substr(d + 1), "range end");
      if (lo < 0 || hi < lo || hi > kMaxListId) fail("vx-tier: invalid cpu range '{}'", part);
      const size_t span = static_cast<size_t>(hi - lo) + 1u;
      if (span > kMaxListCount || out.size() > kMaxListCount - span)
        fail("vx-tier: cpu list exceeds maximum size ({})", kMaxListCount);
      for (int i = lo; i <= hi; ++i) out.push_back(i);
    }
  }
  return out;
}
std::vector<int32_t> read_ids(const std::string& path) {
  std::ifstream f(platform::utf8_path(path));
  if (!f) fail("cannot read {}", path);
  std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()), cur;
  std::vector<int32_t> ids;
  for (char ch : s) {
    if ((ch >= '0' && ch <= '9') || (ch == '-' && cur.empty())) {
      cur += ch;
    } else if (!cur.empty()) {
      ids.push_back(parse_int_strict(cur, "token id"));
      cur.clear();
      if (ch == '-') cur += ch;
    }
  }
  if (!cur.empty()) ids.push_back(parse_int_strict(cur, "token id"));
  return ids;
}
double now_s() { return static_cast<double>(platform::now_ns()) * 1e-9; }

// ---- ssd ----------------------------------------------------------------------------------------------------------
int cmd_ssd(const std::vector<std::string>& pos, const Opt& o) {
  if (pos.empty()) fail("usage: vx-tier ssd <file> [--qd N] [--seconds S] [--bs B]");
  const int qd = parse_int_strict(get(o, "qd", "32"), "--qd");
  const double secs = parse_double_strict(get(o, "seconds", "20"), "--seconds");
  const double every = parse_double_strict(get(o, "every", "1"), "--every");
  const uint64_t raw_bs = parse_u64_strict(get(o, "bs", "712704"), "--bs");
  if (qd <= 0 || qd > 4096) fail("--qd must be in 1..4096, got {}", qd);
  if (secs <= 0.0 || secs > 86400.0) fail("--seconds must be in (0, 86400]");
  if (every <= 0.0 || every > 86400.0) fail("--every must be in (0, 86400]");
  if (raw_bs == 0 || raw_bs > std::numeric_limits<uint32_t>::max() - tier::kAlign)
    fail("--bs must be in 1..{}", std::numeric_limits<uint32_t>::max() - tier::kAlign);
  const uint64_t bs = tier::align_up(raw_bs);
  constexpr uint64_t kMaxSsdBufBytes = 4ull * 1024ull * 1024ull * 1024ull;
  if (static_cast<uint64_t>(qd) > kMaxSsdBufBytes / bs)
    fail("ssd: --qd * --bs exceeds maximum buffer budget (4 GiB)");
  tier::SsdQueue q(qd);
  const auto file_path = platform::utf8_path(pos[0]);
  const int f = q.open(file_path);
  const uint64_t size = q.file_size(f);
  if (size <= bs) fail("ssd: file {} ({} bytes) must be larger than block size {} bytes", pos[0], size, bs);
  std::printf("%s, %s, file %.2f GB, block %llu B\n", q.describe().c_str(), platform::storage_kind_name(platform::storage_for(file_path).kind),
              static_cast<double>(size) / 1e9, static_cast<unsigned long long>(bs));
  std::vector<uint8_t*> buf;
  struct BufGuard {
    std::vector<uint8_t*>& bufs;
    tier::SsdQueue& q;
    ~BufGuard() {
      std::vector<tier::SsdDone> drain;
      try {
        while (q.in_flight() > 0) { drain.clear(); q.poll(drain, true); }
      } catch (...) {}
      for (auto* b : bufs) platform::free_aligned_bytes(b);
    }
  } buf_guard{buf, q};
  for (int i = 0; i < q.depth(); ++i) buf.push_back(static_cast<uint8_t*>(platform::aligned_bytes(bs, tier::kAlign)));
  std::mt19937_64 rng(1);
  auto submit = [&](int b) {
    tier::SsdRead r;
    r.file = f, r.off = tier::align_down(rng() % (size - bs)), r.len = static_cast<uint32_t>(bs), r.dst = buf[static_cast<size_t>(b)];
    r.tag = static_cast<uint64_t>(b);
    q.submit(r);
  };
  for (int b = 0; b < q.depth(); ++b) submit(b);
  const double t0 = now_s();
  double next = t0 + every;
  uint64_t last_bytes = 0;
  std::vector<tier::SsdDone> d;
  double lat = 0;
  uint64_t nl = 0;
  while (now_s() - t0 < secs) {
    d.clear();
    q.poll(d, true);
    for (const auto& x : d) {
      if (x.res < 0) fail("ssd: read error {}", x.res);
      lat += x.lat_us, ++nl;
      submit(static_cast<int>(x.tag));
    }
    const double t = now_s();
    if (t >= next) {
      const uint64_t b = q.meter().bytes();
      const double dt_int = std::max(1e-9, t - (next - every));
      std::printf("t %6.1f s  interval %.3f GB/s  meter short %.3f long %.3f service %.3f GB/s  mean latency %.0f us  util %.2f\n", t - t0,
                  static_cast<double>(b - last_bytes) / dt_int / 1e9, q.meter().short_gbs(), q.meter().long_gbs(), q.meter().service_gbs(),
                  nl ? lat / static_cast<double>(nl) : 0.0, q.meter().utilisation(platform::now_ns()));
      std::fflush(stdout);
      last_bytes = b, next += every, lat = 0, nl = 0;
    }
  }
  while (q.in_flight() > 0) d.clear(), q.poll(d, true);
  const double total_dt = std::max(1e-9, now_s() - t0);
  std::printf("total %.2f GB in %.1f s = %.3f GB/s; %s\n", static_cast<double>(q.meter().bytes()) / 1e9, total_dt,
              static_cast<double>(q.meter().bytes()) / total_dt / 1e9, q.describe().c_str());
  return 0;
}

tier::RegisterOps cuda_reg() {
  tier::RegisterOps o;
  o.reg = [](void* p, uint64_t n) -> uint64_t {
    if (cudaHostRegister(p, n, cudaHostRegisterMapped | cudaHostRegisterPortable) != cudaSuccess) {
      (void)cudaGetLastError();
      return 0;
    }
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess) {
      (void)cudaGetLastError();
      cudaHostUnregister(p);
      return 0;
    }
    return reinterpret_cast<uint64_t>(d);
  };
  o.unreg = [](void* p) { cudaHostUnregister(p); };
  return o;
}

std::vector<platform::LogicalCpu> cpus_of(const std::string& list) {
  std::vector<platform::LogicalCpu> out;
  if (list.empty()) return out;
  const auto ci = platform::cpu_info();
  for (int id : int_list(list))
    for (const auto& c : ci.cpus)
      if (c.id == id) out.push_back(c);
  return out;
}

// ---- pinned -----------------------------------------------------------------------------------------------------------
int cmd_pinned(const std::vector<std::string>& pos, const Opt& o) {
  if (pos.empty()) fail("usage: vx-tier pinned <GB> [--cpus LIST]");
  const double gb = parse_double_strict(pos[0], "pinned GB");
  if (gb <= 0.0 || gb > 1e6)
    fail("pinned: GB must be finite and in (0, 1000000]");
  const uint64_t bytes = static_cast<uint64_t>(gb * 1e9);
  const int dev = parse_int_strict(get(o, "device", "0"), "--device");
  if (dev < 0) fail("pinned: --device must be >= 0, got {}", dev);
  VX_CK(cudaSetDevice(dev));
  VX_CK(cudaFree(nullptr));
  const double t0 = now_s();
  tier::PinnedArena a(bytes, cpus_of(get(o, "cpus")));
  const double t1 = now_s();
  const auto lim = tier::probe_register_limit(a, cuda_reg());
  const double gb_actual = std::max(1e-9, static_cast<double>(a.bytes()) / 1e9);
  std::printf("arena %.2f GB: mmap + THP touch %.3f s (%.3f s/GB, %zu threads)\n%s\n", static_cast<double>(a.bytes()) / 1e9, t1 - t0,
              (t1 - t0) / gb_actual, std::max<size_t>(1, cpus_of(get(o, "cpus")).size()), lim.note.c_str());
  const double t2 = now_s();
  const bool ok = a.register_with(cuda_reg());
  const double t3 = now_s();
  std::printf("register %s: %.3f s (%.3f s/GB); touch + register %.3f s/GB\n", ok ? "ok" : "refused", t3 - t2, (t3 - t2) / gb_actual,
              (t1 - t0 + t3 - t2) / gb_actual);
  const double t4 = now_s();
  a.release();
  std::printf("unregister + unmap %.3f s\n", now_s() - t4);
  return 0;
}

// ---- cache ------------------------------------------------------------------------------------------------------------
int cmd_cache(const std::vector<std::string>& pos, const Opt&) {
  if (pos.empty()) fail("usage: vx-tier cache <file> [file2 ...]");
  for (const auto& p : pos) {
    const auto fp = platform::utf8_path(p);
    const uint64_t sz = std::filesystem::file_size(fp);
    const double t0 = now_s();
    const auto r = tier::residency(fp, 0, sz, 64ull << 20);
    uint64_t grains = 0;
    for (auto c : r.cached) grains += c;
    std::printf("%s: %.2f GB, cached %.2f GB (%.1f %%), whole 64 MiB grains %llu / %zu, %.2f s%s\n", p.c_str(), static_cast<double>(sz) / 1e9,
                static_cast<double>(r.cached_bytes) / 1e9, sz ? 100.0 * static_cast<double>(r.cached_bytes) / static_cast<double>(sz) : 0.0,
                static_cast<unsigned long long>(grains), r.cached.size(), now_s() - t0, r.known ? "" : " (unknown on this OS)");
  }
  return 0;
}

// ---- swap -------------------------------------------------------------------------------------------------------------
gpu::Config engine_config(const Opt& o, int max_ctx) {
  gpu::Config c;
  c.device = parse_int_strict(get(o, "device", "0"), "--device");
  c.max_requests = parse_int_strict(get(o, "max-requests", "3"), "--max-requests");
  c.max_context = parse_int_strict(get(o, "max-context", std::to_string(max_ctx)), "--max-context");
  c.max_rows = 8;
  c.expert_vram_gb = parse_double_strict(get(o, "expert-vram-gb", "-1"), "--expert-vram-gb");
  c.expert_ram_gb = parse_double_strict(get(o, "expert-ram-gb", "-1"), "--expert-ram-gb");
  c.popularity = get(o, "popularity");
  c.load_threads_explicit = o.count("load-threads") > 0;
  c.load_threads = parse_int_strict(get(o, "load-threads", "8"), "--load-threads");
  if (c.device < 0) fail("--device must be >= 0, got {}", c.device);
  if (c.max_requests < 1 || c.max_requests > 4096) fail("--max-requests must be in 1..4096, got {}", c.max_requests);
  if (c.max_context < 2) fail("--max-context must be >= 2, got {}", c.max_context);
  if ((c.expert_vram_gb < 0.0 && c.expert_vram_gb != -1.0) || c.expert_vram_gb > 1e6)
    fail("--expert-vram-gb must be -1 or in [0, 1e6]");
  if ((c.expert_ram_gb < 0.0 && c.expert_ram_gb != -1.0) || c.expert_ram_gb > 1e6)
    fail("--expert-ram-gb must be -1 or in [0, 1e6]");
  if (c.load_threads < 1 || c.load_threads > 1024) fail("--load-threads must be in 1..1024, got {}", c.load_threads);
  if (o.count("load-cpus")) c.load_cpus = int_list(get(o, "load-cpus"));
  const std::string m = kern::resolve_mode_string(
      o.count("mode") ? std::optional<std::string>(get(o, "mode")) : std::nullopt, "reproducible");
  const kern::ModePreset mp = kern::parse_mode_preset(m, "--mode");
  c.sel.mode = mp.mode;
  c.sel.fast_preset = mp.fast_preset;
  c.sel.lossless_preset = mp.lossless_alias;
  c.sel.verify = o.count("verify") && get(o, "verify", "1") != "0";
  kern::validate_selection_csv(get(o, "opt-in"), o.count("opt-in") != 0, get(o, "disable"), o.count("disable") != 0);
  if (o.count("opt-in")) c.sel.opt_in = kern::split_selection_csv(get(o, "opt-in"), "--opt-in");
  const std::string dis = get(o, "disable", "");
  if (o.count("disable") && dis != "none") c.sel.disable = kern::split_selection_csv(dis, "--disable");
  if (c.sel.mode != kern::Mode::Default && dis != "none" &&
      std::find(c.sel.disable.begin(), c.sel.disable.end(), "*/dense2") == c.sel.disable.end()) {
    c.sel.disable.push_back("*/dense2");
  }
  kern::apply_mode_preset(c.sel, mp);
  kern::validate_selection_options(c.sel);
  c.allow_hdd = o.count("allow-hdd") && get(o, "allow-hdd", "1") != "0";
  if (o.count("track-off")) c.tracks_off = split(get(o, "track-off"), ',');
  if (o.count("track-opt"))
    for (const auto& t : split(get(o, "track-opt"), '|')) {
      const size_t colon = t.find(':');
      if (colon != std::string::npos) c.track_opts[t.substr(0, colon)] = t.substr(colon + 1);
    }
  probe::Result pr;
  probe::Options po;
  po.measure_memory = false;
  po.measure_links = false;
  probe::probe_gpus(pr, po);
  for (const auto& g : pr.gpus)
    if (g.index == c.device) {
      c.card.name = g.name, c.card.vram = g.vram_total, c.card.cc_major = g.cc_major, c.card.cc_minor = g.cc_minor;
      c.card.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max, false);

    }
  const uint64_t sim_v = gpu::sim_vram_bytes_for_device(c.device, c.card.vram);
  if (sim_v > 0 && sim_v != c.card.vram) {
    c.card.vram = sim_v;
    c.sim_vram_applied = true;
  }
  return c;
}

// one request through its prompt and `gen` greedy tokens; returns the generated tokens, logits of every generated step
void drive(gpu::Engine& eng, int req, const std::vector<int32_t>& feed, int gen, std::vector<int32_t>& out, std::vector<std::vector<float>>* lg) {
  std::vector<int32_t> next;
  std::vector<std::vector<float>> l;
  int32_t tok = 0;
  for (size_t i = 0; i < feed.size(); ++i) {
    eng.step({{req, feed[i], false}}, next, nullptr);
    tok = next[0];
  }
  for (int g = 0; g < gen; ++g) {
    out.push_back(tok);
    eng.step({{req, tok, lg != nullptr}}, next, lg ? &l : nullptr);
    if (lg) lg->push_back(l[0]);
    tok = next[0];
  }
  out.push_back(tok);
}

int cmd_swap(const std::vector<std::string>& pos, const Opt& o) {
  if (pos.empty() || !o.count("prompt")) fail("usage: vx-tier swap <model.gguf> --prompt F [--gen K] [--more M] [--ssd FILE]");
  const auto mf = gguf::ModelFiles::open(platform::utf8_path(pos[0]));
  const auto mb = model::bind_qwen4exp(mf);
  const auto prompt = read_ids(get(o, "prompt"));
  if (prompt.empty()) fail("swap: empty prompt");
  const int K = parse_int_strict(get(o, "gen", "16"), "--gen");
  const int M = parse_int_strict(get(o, "more", "16"), "--more");
  if (K < 0 || M < 0) fail("swap: --gen and --more must be >= 0");
  gpu::Engine eng(mf, mb, engine_config(o, checked_ctx_sum(prompt.size(), K, M, "swap")));
  std::printf("load %.1f s\n%s", eng.load_seconds(), eng.load_report().c_str());
  // reference: never moved
  std::vector<int32_t> ref_a, ref_b;
  std::vector<std::vector<float>> ref_l;
  {
    const int r = eng.open_request();
    if (r < 0) fail("swap: no free request slot");
    drive(eng, r, prompt, K, ref_a, nullptr);
    // the continuation: feed the last token, M steps with logits
    std::vector<int32_t> next;
    std::vector<std::vector<float>> l;
    int32_t tok = ref_a.back();
    for (int g = 0; g < M; ++g) {
      eng.step({{r, tok, true}}, next, &l);
      ref_l.push_back(l[0]);
      ref_b.push_back(tok);
      tok = next[0];
    }
    ref_b.push_back(tok);
    eng.close_request(r);
  }
  // moved: same prompt and K tokens, state out, a filler takes the slot, state back into another slot, M more
  std::vector<int32_t> mov_a, mov_b;
  std::vector<std::vector<float>> mov_l;
  const int r = eng.open_request();
  if (r < 0) fail("swap: no free request slot");
  drive(eng, r, prompt, K, mov_a, nullptr);
  const bool ssd = o.count("ssd") != 0;
  if (o.count("pool-gb")) {  // conversation parking pool (pinned once)
    const double gb = parse_double_strict(get(o, "pool-gb"), "--pool-gb");
    if (gb <= 0.0 || gb > 1e6)
      fail("swap: --pool-gb must be a finite value in (0, 1e6], got '{}'", get(o, "pool-gb"));
    const double t = now_s();
    const bool ok = tier::state_pool_reserve(eng, static_cast<uint64_t>(gb * 1e9));
    std::printf("state pool %s GB: %s in %.2f s\n", get(o, "pool-gb").c_str(), ok ? "registered" : "REFUSED", now_s() - t);
  }
  const double t0 = now_s();
  auto img = tier::state_out(eng, r, ssd, platform::utf8_path(get(o, "ssd")));
  const double t_out = now_s() - t0;
  const int filler = eng.open_request();  // takes slot r (the lowest free one)
  if (filler < 0) fail("swap: no free request slot for filler");
  double t_in = 0;
  const int r2 = tier::state_in(eng, img, &t_in);
  std::printf("state: %.1f MB at position %d (%s): out %.3f s (D2H %.3f, write %.3f), in %.3f s; slots %d -> %d (filler in %d)\n",
              static_cast<double>(img.bytes) / 1e6, img.pos, ssd ? "SSD" : "RAM", t_out, img.d2h_s, img.write_s, t_in, r, r2, filler);
  {
    std::vector<int32_t> next;
    std::vector<std::vector<float>> l;
    int32_t tok = mov_a.back();
    for (int g = 0; g < M; ++g) {
      eng.step({{r2, tok, true}}, next, &l);
      mov_l.push_back(l[0]);
      mov_b.push_back(tok);
      tok = next[0];
    }
    mov_b.push_back(tok);
  }
  int same_l = 0;
  for (int g = 0; g < M; ++g) same_l += ref_l[static_cast<size_t>(g)].size() == mov_l[static_cast<size_t>(g)].size() &&
                                        std::memcmp(ref_l[static_cast<size_t>(g)].data(), mov_l[static_cast<size_t>(g)].data(), ref_l[static_cast<size_t>(g)].size() * 4) == 0;
  const bool same_a = ref_a == mov_a, same_b = ref_b == mov_b;
  std::printf("before the move: tokens %s; after: tokens %s, logits bit-equal %d / %d\n", same_a ? "equal" : "DIFFER", same_b ? "equal" : "DIFFER", same_l, M);
  std::printf("%s\n", same_a && same_b && same_l == M ? "swap: ok" : "swap: FAIL");
  if (ssd) std::filesystem::remove(platform::utf8_path(get(o, "ssd")));
  return same_a && same_b && same_l == M ? 0 : 1;
}

// ---- first: load -> first token -> the warm-up curve (cold start) -------------------------------------------------------
//   vx-tier first <model.gguf> --prompt F [--gen 512] [--block 64] [engine options]
int cmd_first(const std::vector<std::string>& pos, const Opt& o) {
  if (pos.empty() || !o.count("prompt")) fail("usage: vx-tier first <model.gguf> --prompt F [--gen N] [--block B]");
  const double t0 = now_s();
  const auto mf = gguf::ModelFiles::open(platform::utf8_path(pos[0]));
  const auto mb = model::bind_qwen4exp(mf);
  const auto prompt = read_ids(get(o, "prompt"));
  if (prompt.empty()) fail("first: empty prompt");
  const int G = parse_int_strict(get(o, "gen", "512"), "--gen");
  const int blk = parse_int_strict(get(o, "block", "64"), "--block");
  if (G < 0) fail("first: --gen must be >= 0, got {}", G);
  if (blk <= 0) fail("first: --block must be > 0, got {}", blk);
  auto cfg = engine_config(o, checked_ctx_sum(prompt.size(), G, 0, "first"));
  if (!o.count("mode")) cfg.sel.mode = kern::Mode::Default;
  gpu::Engine eng(mf, mb, cfg);
  const double t_load = now_s() - t0;
  std::printf("load %.2f s (engine %.2f s)\n%s", t_load, eng.load_seconds(), eng.load_report().c_str());
  const int r = eng.open_request();
  if (r < 0) fail("first: no free request slot");
  std::vector<int32_t> next;
  int32_t tok = 0;
  const double t1 = now_s();
  for (int32_t id : prompt) {
    eng.step({{r, id, false}}, next, nullptr);
    tok = next[0];
  }
  const double t_first = std::max(1e-9, now_s() - t1);
  std::printf("first token %.2f s after load (prompt %zu tokens = %.1f tok/s), %.2f s after process start\n", t_first, prompt.size(),
              static_cast<double>(prompt.size()) / t_first, now_s() - t0);
  double tb = now_s();
  for (int g = 1; g <= G; ++g) {
    eng.step({{r, tok, false}}, next, nullptr);
    tok = next[0];
    if (g % blk == 0) {
      const double t = now_s();
      std::printf("tokens %4d..%4d: %.2f tok/s (t = %.1f s after start)\n", g - blk + 1, g, blk / std::max(1e-9, t - tb), t - t0);
      std::fflush(stdout);
      tb = t;
    }
  }
  return 0;
}

// ---- qsa: long-context KV-tier QSA block-selection diagnostic ----------------------------------------------------------
//   vx-tier qsa <model.gguf> --prompt F [--gen 128] [--warm 256] [--prefill-prefix]
//       [engine options incl. --track-opt s5:qsa_dump=OUT]
//   The last `warm` prompt positions and generated tokens stay on T = 1 windows.
//   --prefill-prefix uses S4's existing API for the preceding, undumped prefix. Leave room for its workspace with
//   the existing --expert-vram-gb option; the first full-RAM trace uses --expert-vram-gb 0.
int cmd_qsa(const std::vector<std::string>& pos, const Opt& o) {
  if (pos.empty() || !o.count("prompt")) fail("usage: vx-tier qsa <model.gguf> --prompt F [--gen N] [--warm N] [--prefill-prefix] --track-opt s5:qsa_dump=OUT");
  const auto mf = gguf::ModelFiles::open(platform::utf8_path(pos[0]));
  const auto mb = model::bind_qwen4exp(mf);
  const auto prompt = read_ids(get(o, "prompt"));
  const int G = parse_int_strict(get(o, "gen", "128"), "--gen");
  const int warm = parse_int_strict(get(o, "warm", "256"), "--warm");
  if (prompt.empty() || G < 0 || warm < 0) fail("qsa: a nonempty prompt and nonnegative --gen/--warm are required");
  const size_t prefix = o.count("prefill-prefix") ? prompt.size() - std::min(prompt.size(), static_cast<size_t>(warm)) : 0;
  auto cfg = engine_config(o, checked_ctx_sum(prompt.size(), G, 0, "qsa"));
  cfg.max_requests = 1;
  if (!o.count("mode")) cfg.sel.mode = kern::Mode::Default;
  gpu::Engine eng(mf, mb, cfg);
  std::printf("load %.1f s\n", eng.load_seconds());
  const int r = eng.open_request();
  if (r < 0) fail("qsa: no free request slot");
  std::vector<int32_t> next;
  int32_t tok = 0;
  const double t0 = now_s();
  tier::qsa_dump_phase = 0;
  if (prefix) {
    tier::qsa_dump_on = false;
    gpu::Prefiller pf(eng, gpu::PfConfig{});
    std::vector<gpu::PfRequest> reqs(1);
    reqs[0].req = r;
    reqs[0].tokens.assign(prompt.begin(), prompt.begin() + static_cast<std::vector<int32_t>::difference_type>(prefix));
    reqs[0].all_logits = false;
    const gpu::PfTimes t = pf.run(reqs);
    tok = reqs[0].next;
    const unsigned flags = pf.flags();
    // run() committed the same request and synchronized S4's compute/copy readers.
    // Close just the Prefiller before decoding, and let a close failure reach main().
    pf.close();
    std::printf("qsa prefix: %zu tokens, S4 prefill %.3f s, flags %u; T=1 prompt tail %zu, generated %d\n",
                prefix, t.total_s, flags, prompt.size() - prefix, G);
    std::fflush(stdout);
  }
  for (size_t i = prefix; i < prompt.size(); ++i) {
    tier::qsa_dump_on = i + static_cast<size_t>(warm) >= prompt.size();
    eng.step({{r, prompt[i], false}}, next, nullptr);
    tok = next[0];
    if (i % 2048 == 2047) std::printf("prompt %zu / %zu, %.1f s\n", i + 1, prompt.size(), now_s() - t0), std::fflush(stdout);
  }
  tier::qsa_dump_phase = 1;
  tier::qsa_dump_on = true;
  for (int g = 0; g < G; ++g) {
    eng.step({{r, tok, false}}, next, nullptr);
    tok = next[0];
  }
  std::printf("prompt %zu + generated %d tokens in %.1f s\n", prompt.size(), G, now_s() - t0);
  eng.close_request(r);
  eng.close();
  std::printf("qsa close: ok\n");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    auto print_usage = [] {
      std::printf(
          "vx-tier — " CX_BRAND_NAME " host/SSD tier tools\n"
          "  vx-tier ssd <file> [--qd N] [--seconds S] [--bs B]\n"
          "  vx-tier pinned <GB> [--cpus LIST] [--device D]\n"
          "  vx-tier cache <file> [file...]\n"
          "  vx-tier swap <model.gguf> --prompt F [--gen K] [--more M] [--ssd FILE]\n"
          "  vx-tier first <model.gguf> --prompt F [--gen N] [--block B]\n"
          "  vx-tier qsa <model.gguf> --prompt F [--gen N] [--warm N] [--prefill-prefix]\n"
          "  vx-tier --version\n");
    };
    if (argc < 2) {
      print_usage();
      return 2;
    }
    const std::string cmd = argv[1];
    if (cmd == "-h" || cmd == "--help" || cmd == "help") {
      print_usage();
      return 0;
    }
    if (cmd == "-V" || cmd == "--version" || cmd == "version") {
      std::printf("%s %s (%s)\n", CX_BRAND_NAME, VX_VERSION_STR, vx::platform::build_id());
      return 0;
    }
    static const std::set<std::string> kBoolFlags = {"prefill-prefix", "help"};
    static const std::set<std::string> kBool01Flags = {"verify", "allow-hdd"};
    auto norm_bool01 = [](std::string_view sv) -> std::optional<std::string> {
      std::string lv(sv);
      for (char& ch : lv) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      if (lv == "1" || lv == "true" || lv == "on") return std::string("1");
      if (lv == "0" || lv == "false" || lv == "off") return std::string("0");
      return std::nullopt;
    };
    std::vector<std::string> pos;
    Opt o;
    for (int i = 2; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "-h" || a == "--help") {
        print_usage();
        return 0;
      }
      if (a.rfind("--", 0) == 0) {
        const std::string rest = a.substr(2);
        const size_t eq = rest.find('=');
        const std::string k = eq != std::string::npos ? rest.substr(0, eq) : rest;
        if (kBool01Flags.count(k)) {
          if (eq != std::string::npos) {
            const std::string val = rest.substr(eq + 1);
            if (auto nb = norm_bool01(val)) o[k] = *nb;
            else fail("vx-tier: --{}: invalid boolean value '{}' (expected 1|0|true|false|on|off)", k, val);
          } else if (i + 1 < argc) {
            if (auto nb = norm_bool01(argv[i + 1])) {
              o[k] = *nb;
              ++i;
            } else {
              o[k] = "1";
            }
          } else {
            o[k] = "1";
          }
        } else if (kBoolFlags.count(k)) {
          if (eq == std::string::npos) {
            o[k] = "1";
          } else {
            const std::string val = rest.substr(eq + 1);
            if (auto nb = norm_bool01(val)) {
              if (*nb == "1") o[k] = "1";
              else o.erase(k);
            } else {
              fail("vx-tier: --{}: invalid boolean value '{}' (expected 1|0|true|false|on|off)", k, val);
            }
          }
        } else if (eq != std::string::npos) o[k] = rest.substr(eq + 1);
        else if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) o[k] = argv[++i];
        else fail("vx-tier: --{} needs a value", k);
      } else {
        pos.push_back(a);
      }
    }
    if (o.count("opt-in") || o.count("disable")) {
      kern::validate_selection_csv(get(o, "opt-in"), o.count("opt-in") != 0, get(o, "disable"), o.count("disable") != 0);
    }
    if (cmd == "ssd") return cmd_ssd(pos, o);
    if (cmd == "pinned") return cmd_pinned(pos, o);
    if (cmd == "cache") return cmd_cache(pos, o);
    if (cmd == "swap") return cmd_swap(pos, o);
    if (cmd == "first") return cmd_first(pos, o);
    if (cmd == "qsa") return cmd_qsa(pos, o);
    fail("vx-tier: unknown command {}", cmd);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "vx-tier: %s\n", e.what());
    return 1;
  }
}
