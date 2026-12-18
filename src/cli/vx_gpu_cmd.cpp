// vx run / vx gpu-kcheck: GPU decode and pipeline CLI commands.
//   vx gpu-kcheck <model.gguf> [--device D] [--rows N]
//   vx run <model.gguf> --prompts FILE[,FILE..] [--gen N] [--batch] [--logits-out PREFIX] [--kl-ref R1[,R2..]]
//          [--check-invariance] [--bench N] [--timing] [--popularity F] [--expert-vram-gb X] [--expert-ram-gb Y]
//          [--max-context N] [--max-requests N] [--max-rows R] [--pull-ctas K] [--load-cpus LIST] [--tokens-out PREFIX]
//          [--mode exact|reproducible|default] [--kv f16|k32|f32|i8] [--opt-in FEAT[,FEAT..]] [--verify] [--disable op/impl[,..]]
//          [--kl-dump F] [--track-off NAME[,..]] [--ple-map] [--ple-cache-gb X] [--ple-io-threads N] [--drop-file-cache]
//          [--prompts-list FILE] [--stop-ids T1[,T2..]] [--max-active R] [--track-opt NAME:k=v;..[|NAME:..]]
//          [--stages D0,D1[,..] [--split auto|B1[,B2..]] [--stage-cpus L0/L1/..] [--stage-load-cpus L0/L1/..]
//           [--stage-expert-vram-gb X0/X1/..] [--stage-load-gap S] [--stage-stop-gap S] [--stage-link auto|p2p|host]]
// --stages (S7, src/multi): a pipeline of engines, one per listed CUDA device, each over a contiguous range of model
// layers (--split: the layers where stages 1.. start; auto = the start-up planner's time-based split, src/multi/split_plan).
// Every check and bench below runs the same way on a pipeline; the bench adds the per-stage wait / work / send table.
// --stop-ids ends a request at its first stop token (kept as its last generated token); --max-active R runs the prompts
// as a queue through R request slots (needs --batch; --max-requests >= R). Both apply to the main run only.
// --max-rows R: the largest Decode window (default 8; above 8 the buckets are 16, 24, .. up to 40, run per 8-row chunk).
// --mode / --opt-in select kernel registry entries (default mode: Exact-grade kernels plus default-on lossy features
// such as fp16 KV cache). --verify enables reference-check mode: Unverified entries may run too (Lossy ones follow --mode / --opt-in), and the "registry use"
// line of the load report shows each (op, format, R) with its grade. --disable leaves kernel families out (to test a
// new family next to the one it replaces, with at most one bit class per (op, format) in a mode).
// Prompt files hold comma/space separated token ids (as `vx ref --tokens-file`). Every prompt is fed token by token
// through the decode graph (teacher forcing; chunked prefill uses `vx prefill`), then --gen greedy tokens are generated.
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "core/error.h"
#include "gguf/gguf.h"
#include "gpu/engine.h"
#include "kern/registry.h"
#include "model/qwen4exp.h"
#include "nemochonk/nemochonk_engine.h"
#include "platform/platform.h"
#include "probe/probe.h"
#include "serve/selection_opts.h"
#include "multi/multi_engine.h"
#include "multi/split_plan.h"

namespace vx {
namespace {

using Opt = std::map<std::string, std::string>;
std::string get(const Opt& o, const std::string& k, const std::string& d = "") {
  auto it = o.find(k);
  return it == o.end() ? d : it->second;
}
bool has(const Opt& o, const std::string& k) { return o.count(k) > 0; }

std::vector<std::string> split(const std::string& s, char c) {
  std::vector<std::string> out;
  size_t p = 0;
  while (p <= s.size()) {
    size_t q = s.find(c, p);
    if (q == std::string::npos) q = s.size();
    if (q > p) out.push_back(s.substr(p, q - p));
    p = q + 1;
  }
  return out;
}
int parse_strict_int(const std::string& raw, const char* label) {
  size_t b = 0, e = raw.size();
  while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  const std::string s = raw.substr(b, e - b);
  if (s.empty()) fail("{}: expected integer, got '{}'", label, raw);
  size_t end_pos = 0;
  int v = 0;
  try {
    v = std::stoi(s, &end_pos);
  } catch (const std::exception&) {
    fail("{}: expected integer, got '{}'", label, raw);
  }
  if (end_pos != s.size()) fail("{}: trailing characters in integer '{}'", label, raw);
  return v;
}

int64_t parse_strict_i64(const std::string& raw, const char* label) {
  size_t b = 0, e = raw.size();
  while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  const std::string s = raw.substr(b, e - b);
  if (s.empty()) fail("{}: expected 64-bit integer, got '{}'", label, raw);
  size_t end_pos = 0;
  long long v = 0;
  try {
    v = std::stoll(s, &end_pos);
  } catch (const std::exception&) {
    fail("{}: expected 64-bit integer, got '{}'", label, raw);
  }
  if (end_pos != s.size()) fail("{}: trailing characters in integer '{}'", label, raw);
  return static_cast<int64_t>(v);
}

double parse_strict_double(const std::string& raw, const char* label) {
  size_t b = 0, e = raw.size();
  while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  const std::string s = raw.substr(b, e - b);
  if (s.empty()) fail("{}: expected finite number, got '{}'", label, raw);
  size_t end_pos = 0;
  double v = 0.0;
  try {
    v = std::stod(s, &end_pos);
  } catch (const std::exception&) {
    fail("{}: expected finite number, got '{}'", label, raw);
  }
  if (end_pos != s.size() || !std::isfinite(v)) fail("{}: expected finite number, got '{}'", label, raw);
  return v;
}

std::vector<int> int_list(const std::string& s, const char* flag = "list") {
  constexpr int kMaxId = 65535;
  constexpr size_t kMaxExpanded = 4096;
  std::vector<int> out;
  for (const auto& part : split(s, ',')) {
    const size_t d = part.find('-');
    if (d == std::string::npos) {
      const int id = parse_strict_int(part, flag);
      if (id < 0 || id > kMaxId) fail("{} {}: index out of range [0, {}]", flag, id, kMaxId);
      if (out.size() >= kMaxExpanded) fail("{}: exceeds maximum of {} entries", flag, kMaxExpanded);
      out.push_back(id);
    } else {
      if (part.find('-', d + 1) != std::string::npos) fail("{}: invalid range '{}'", flag, part);
      const int lo = parse_strict_int(part.substr(0, d), flag);
      const int hi = parse_strict_int(part.substr(d + 1), flag);
      if (lo < 0 || hi < lo || hi > kMaxId) {
        fail("{}: invalid range '{}' (expected 0 <= lo <= hi <= {})", flag, part, kMaxId);
      }
      const size_t span = static_cast<size_t>(hi - lo) + 1;
      if (span > kMaxExpanded || out.size() + span > kMaxExpanded) {
        fail("{}: range '{}' exceeds maximum of {} entries", flag, part, kMaxExpanded);
      }
      for (int i = lo; i <= hi; ++i) out.push_back(i);
    }
  }
  return out;
}
std::vector<int32_t> read_ids(const std::string& path) {
  std::ifstream f(platform::utf8_path(path));
  if (!f) fail("cannot read {}", path);
  std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::vector<int32_t> ids;
  auto push_id = [&](const std::string& tok) {
    const int64_t v = parse_strict_i64(tok, path.c_str());
    if (v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max()) {
      fail("{}: token id {} out of int32 range", path, v);
    }
    ids.push_back(static_cast<int32_t>(v));
  };
  std::string cur;
  for (char ch : s) {
    if ((ch >= '0' && ch <= '9') || ch == '-') cur += ch;
    else if (!cur.empty()) push_id(cur), cur.clear();
  }
  if (!cur.empty()) push_id(cur);
  return ids;
}

// KL(ref || this) over the whole vocabulary in double (the same formula as vx ref --kl-ref) + both argmaxes.
struct Kl {
  double kl = 0;
  size_t am = 0, ar = 0;
  double lse_ref = 0, lse = 0;  // log-sum-exp of the reference and of the GPU logits (NLL = lse - logit[token])
};
Kl kl_ref(const float* ref, const float* lg, size_t V) {
  if (V == 0) return {};
  auto lse = [&](const float* v, size_t& am) {
    double m = v[0];
    am = 0;
    for (size_t j = 1; j < V; ++j)
      if (v[j] > m) m = v[j], am = j;
    double s = 0;
    for (size_t j = 0; j < V; ++j) s += std::exp(static_cast<double>(v[j]) - m);
    return m + std::log(s);
  };
  Kl k;
  const double lr = lse(ref, k.ar), lt = lse(lg, k.am);
  k.lse_ref = lr;
  k.lse = lt;
  for (size_t j = 0; j < V; ++j) {
    const double a = static_cast<double>(ref[j]) - lr;
    k.kl += std::exp(a) * (a - (static_cast<double>(lg[j]) - lt));
  }
  return k;
}

struct Seq {
  std::string name;
  std::vector<int32_t> prompt, gen;
  std::vector<std::vector<float>> logits;  // per position (prompt + gen), when kept
  int req = -1;
  size_t fed = 0;
  int32_t next = -1;
  bool done = false;  // generated a stop token (RunLimits::stops)
};

// Task evaluation runs: stop a request at its first stop token, and keep at most max_active requests in
// flight with a queue of prompts (a finished request's slot takes the next prompt). Accuracy checks (KL, invariance) run
// without limits: every prompt runs to its full length.
struct RunLimits {
  std::vector<int32_t> stops;
  size_t max_active = SIZE_MAX;
};

// Run sequences through the engine: `together` = all as concurrent requests (rows of the same windows), else one by
// one. Positions: prompt tokens then gen greedy tokens. keep_logits keeps every position's logits.
template <class E>
double run_seqs(E& eng, std::vector<Seq>& seqs, int gen, bool together, bool keep_logits, bool timed, double* gen_s,
                size_t* gen_tokens, const RunLimits* lim = nullptr, bool keep_last_open = false) {
  const double t0 = static_cast<double>(platform::now_ns()) * 1e-9;
  double tg = 0;
  size_t ng = 0;
  // the prompts in order through at most `max_active` request slots; one by one = max_active 1
  auto run_queue = [&](std::vector<Seq*> all, size_t max_active) {
    auto finished = [&](const Seq* s) { return s->done || s->fed >= s->prompt.size() + static_cast<size_t>(gen); };
    std::vector<Seq*> grp;
    size_t next_i = 0;
    for (;;) {
      while (grp.size() < max_active && next_i < all.size()) {
        Seq* s = all[next_i++];
        s->req = eng.open_request();
        if (s->req < 0) fail("run: no free request slot (--max-requests)");
        s->fed = 0;
        s->done = false;
        s->gen.clear();
        s->logits.clear();
        grp.push_back(s);
      }
      if (grp.empty()) break;
      std::vector<gpu::StepRow> rows;
      std::vector<Seq*> who;
      bool all_gen = true;
      for (Seq* s : grp) {
        if (finished(s)) continue;
        const int32_t tok = s->fed < s->prompt.size() ? s->prompt[s->fed] : s->next;
        if (s->fed < s->prompt.size()) all_gen = false;
        rows.push_back({s->req, tok, keep_logits});
        who.push_back(s);
      }
      if (rows.empty()) break;
      std::vector<int32_t> next;
      std::vector<std::vector<float>> lg;
      const double ts = static_cast<double>(platform::now_ns()) * 1e-9;
      eng.step(rows, next, keep_logits ? &lg : nullptr, timed);
      const double te = static_cast<double>(platform::now_ns()) * 1e-9;
      if (all_gen) tg += te - ts, ng += rows.size();
      for (size_t i = 0; i < who.size(); ++i) {
        Seq* s = who[i];
        if (s->fed >= s->prompt.size()) s->gen.push_back(rows[i].token);
        s->next = next[i];
        if (keep_logits) s->logits.push_back(std::move(lg[i]));
        ++s->fed;
        if (lim && s->fed >= s->prompt.size() && s->gen.size() < static_cast<size_t>(gen) &&
            std::find(lim->stops.begin(), lim->stops.end(), s->next) != lim->stops.end()) {
          s->gen.push_back(s->next);  // the stop token ends the request
          s->done = true;
        }
      }
      for (size_t k = 0; k < grp.size();)  // finished requests give their slot to the next prompt
        if (finished(grp[k])) {
          const bool leave_open = keep_last_open && (grp[k] == &seqs.back());
          if (!leave_open) eng.close_request(grp[k]->req);
          grp.erase(grp.begin() + static_cast<std::ptrdiff_t>(k));
        } else {
          ++k;
        }
    }
  };
  std::vector<Seq*> all;
  for (auto& s : seqs) all.push_back(&s);
  run_queue(all, !together ? 1 : lim ? lim->max_active : SIZE_MAX);
  if (gen_s) *gen_s = tg;
  if (gen_tokens) *gen_tokens = ng;
  return static_cast<double>(platform::now_ns()) * 1e-9 - t0;
}

// Multi-GPU pipeline planning: `vx stage-plan <model> --cards D0,D1,..` prints candidate stage plans (card subsets and
// time-balanced layer splits); `vx stage-trial <model> --cards .. --prompts F --bench N [--keep K]
// [--choice-out FILE]` loads each of the top K candidates in turn, runs N greedy tokens after each prompt using the
// production decode graph, and selects the fastest; the chosen plan (devices, split, tok/s of every candidate) is written
// to FILE for `vx run --stages D.. --split B..`.
gpu::Config run_config(const Opt& o, size_t slots, size_t ctx_default);

std::vector<multi::CardIn> cards_of(const std::string& list, std::vector<probe::PairTopologyInfo>* out_pairs = nullptr) {
  probe::Result pr;
  probe::Options po;
  po.measure_memory = false;
  po.measure_links = false;
  probe::probe_gpus(pr, po);
  const auto ci = platform::cpu_info();
  auto pkg_of_node = [&](int node) {
    if (node < 0) return -1;
    for (const auto& lc : ci.cpus)
      if (lc.numa_node == node) return lc.package;
    return -1;
  };
  const std::vector<int> devs = int_list(list);
  std::vector<multi::CardIn> cards;
  std::vector<double> solo_h2d;
  for (size_t idx = 0; idx < devs.size(); ++idx) {
    const int d = devs[idx];
    multi::CardIn c;
    c.device = d;
    for (const auto& g : pr.gpus)
      if (g.index == d) {
        c.label = g.name + " " + g.pci_bus_id;
        c.vram = g.vram_total;
        c.numa_node = g.numa_node;
        c.socket_id = pkg_of_node(g.numa_node);
        c.arch_cc = g.cc_major * 10 + g.cc_minor;
        c.integrated = g.integrated;
        double h2d = 0.0, d2h = 0.0, hbm = 0.0;
        probe::measure_device_bandwidth(d, h2d, d2h, hbm);
        kern::CardKey ck;
        ck.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max, h2d > 0.0);
        const int eff_gen = ck.pcie_gen;
        const int eff_width = ck.pcie_width;
        const double lane = eff_gen >= 4 ? 1.97 : eff_gen == 3 ? 0.985 : 0.5;
        const double nom_link = eff_width > 0 ? 0.81 * lane * eff_width : 6.4;
        const double h2d_q = std::round(h2d * 5.0) * 0.2;
        const double hbm_q = std::round(hbm / 25.0) * 25.0;
        c.link_gbs = h2d_q > 0.0 ? h2d_q : nom_link;
        if (const char* sl = std::getenv("VX_SIM_LINK_GBS"); sl && *sl) {
          const double v = std::atof(sl);
          if (v > 0.0) c.link_gbs = v;
        }
        const uint64_t sim_v = gpu::sim_vram_bytes_for_device(static_cast<int>(idx), c.vram);
        if (sim_v > 0 && sim_v != c.vram) {
          c.vram = sim_v;
        } else {
#if defined(_WIN32)
          if (g.driver_model != "TCC") c.vram = std::min<uint64_t>(c.vram, gpu::wddm_proc_cap_bytes(c.vram, false));
#endif
        }
        c.vram_bw_gbs = hbm_q > 0.0 ? hbm_q : (c.arch_cc == 70 ? 825.0 : 360.0);
        const double bw_ratio = hbm_q > 0.0 ? (hbm_q / 825.0) : 1.0;
        const double clk_ratio = g.sm_clock_max_mhz > 0 ? (static_cast<double>(g.sm_clock_max_mhz) / 1530.0) : bw_ratio;
        c.speed = (hbm_q > 0.0 && g.sm_clock_max_mhz > 0) ? (0.65 * bw_ratio + 0.35 * clk_ratio)
                                                          : (hbm_q > 0.0 ? bw_ratio : clk_ratio);
      }
    if (!c.vram) fail("--cards: no CUDA device {}", d);
    solo_h2d.push_back(c.link_gbs);
    cards.push_back(c);
  }
  if (devs.size() >= 2) {
    const auto mtopo = probe::probe_multi_topology(devs, pr.gpus, solo_h2d);
    if (out_pairs) *out_pairs = mtopo.pairs;
    for (size_t i = 0; i < cards.size(); ++i) {
      cards[i].upstream_group = mtopo.upstream_group[i];
      cards[i].upstream_cap_gbs = mtopo.upstream_cap_gbs[i];
      cards[i].nvlink = mtopo.has_nvlink[i];
      cards[i].topo_note = mtopo.topo_notes[i];
    }
  }
  return cards;
}

// --what-if 16x8,32x8,16x4[@1380][/plx8][#gddr6]: cards that are not there
//   base: <GB>x<Gen3_lanes>[@<MHz>]
//   optional /plx<lanes> or /plx<grp>:<lanes>: shared PLX upstream cap in Gen3 lanes
//   optional #gddr6[:<bw_gbs>] | #v100 | #nvlink: architecture & VRAM bandwidth simulation
std::vector<multi::CardIn> what_if_cards(const std::string& list) {
  std::vector<multi::CardIn> cards;
  int i = 0;
  for (const auto& raw_t : split(list, ',')) {
    std::string t = raw_t;
    std::string arch_tag, plx_tag;
    // Extract #arch and /plx suffixes in either order
    for (int pass = 0; pass < 2; ++pass) {
      const size_t hash_pos = t.find('#');
      const size_t slash_pos = t.find('/');
      if (hash_pos != std::string::npos && (slash_pos == std::string::npos || hash_pos > slash_pos)) {
        arch_tag = t.substr(hash_pos + 1);
        t = t.substr(0, hash_pos);
      } else if (slash_pos != std::string::npos) {
        plx_tag = t.substr(slash_pos + 1);
        t = t.substr(0, slash_pos);
      }
    }
    multi::CardIn c;
    c.device = i++;
    const size_t x = t.find('x'), at = t.find('@');
    if (at != std::string::npos && x != std::string::npos && at <= x)
      fail("--what-if: invalid card spec '{}'", raw_t);
    const double gb = parse_strict_double(t.substr(0, x), "--what-if");
    if (!std::isfinite(gb) || gb <= 0.0 || gb > 1e6)
      fail("--what-if: invalid VRAM GB in '{}'", raw_t);
    const int lanes = x == std::string::npos ? 8 : parse_strict_int(t.substr(x + 1, at == std::string::npos ? std::string::npos : at - x - 1), "--what-if");
    if (lanes <= 0 || lanes > 1024) fail("--what-if: invalid PCIe lanes in '{}'", raw_t);
    c.vram = static_cast<uint64_t>(gb * 1.0737e9 * 0.983);  // GiB card, the driver's usable total (16 GB card: 16.9e9 [measured])
    c.link_gbs = 0.81 * 0.985 * lanes;
    const double mhz = at == std::string::npos ? 1530.0 : parse_strict_double(t.substr(at + 1), "--what-if");
    if (!std::isfinite(mhz) || mhz <= 0.0 || mhz > 1e6) fail("--what-if: invalid clock MHz in '{}'", raw_t);
    c.speed = at == std::string::npos ? 1.0 : mhz / 1530.0;
    c.vram_bw_gbs = 825.0 * std::min(1.2, std::max(0.35, c.speed));
    if (!arch_tag.empty()) {
      if (arch_tag.rfind("gddr6", 0) == 0) {
        c.arch_cc = 86;
        const size_t colon = arch_tag.find(':');
        c.vram_bw_gbs = colon != std::string::npos ? parse_strict_double(arch_tag.substr(colon + 1), "--what-if") : 360.0;
        if (!std::isfinite(c.vram_bw_gbs) || c.vram_bw_gbs <= 0.0 || c.vram_bw_gbs > 1e6)
          fail("--what-if: invalid VRAM bandwidth in '{}'", raw_t);
        const double bw_speed = c.vram_bw_gbs / 600.0;
        c.speed = at == std::string::npos ? bw_speed : std::min(mhz / 1530.0, bw_speed * (mhz / 1350.0));
      } else if (arch_tag == "nvlink") {
        c.nvlink = true;
        c.topo_note = "NVLINK";
      } else if (arch_tag.rfind("v100", 0) == 0) {
        c.arch_cc = 70;
        c.vram_bw_gbs = 825.0;
      }
    }
    if (!plx_tag.empty() && plx_tag.rfind("plx", 0) == 0) {
      const std::string sub = plx_tag.substr(3);
      const size_t colon = sub.find(':');
      const int grp = colon != std::string::npos ? parse_strict_int(sub.substr(0, colon), "--what-if") : 0;
      const int plx_lanes = parse_strict_int(colon != std::string::npos ? sub.substr(colon + 1) : sub, "--what-if");
      if (grp < 0 || plx_lanes <= 0 || plx_lanes > 1024) fail("--what-if: invalid PLX spec in '{}'", raw_t);
      c.upstream_group = grp;
      c.upstream_cap_gbs = 0.81 * 0.985 * plx_lanes;
      c.topo_note = std::format("PIX(plx{} cap {:.2f} GB/s)", grp, c.upstream_cap_gbs);
    }
    std::string sfx;
    if (at != std::string::npos) sfx += " @" + t.substr(at + 1);
    if (!plx_tag.empty()) sfx += " /" + plx_tag;
    if (!arch_tag.empty()) sfx += " #" + arch_tag;
    c.label = std::format("what-if {} GB x{}{}", gb, lanes, sfx);
    cards.push_back(c);
  }
  return cards;
}

int cmd_stage_plan(const std::vector<std::string>& pos, const Opt& o) {
  if (pos.empty() || (!has(o, "cards") && !has(o, "what-if")))
    fail("usage: vx stage-plan <model.gguf> --cards D0,D1,.. | --what-if 16x8,32x8,.. [--max-context N] [--max-requests N] [--keep K]");
  const auto mf = gguf::ModelFiles::open(platform::utf8_path(pos[0]));
  const auto mb = model::bind_qwen4exp(mf);
  std::vector<probe::PairTopologyInfo> pairs;
  const bool is_what_if = has(o, "what-if");
  const auto cards = is_what_if ? what_if_cards(get(o, "what-if")) : cards_of(get(o, "cards"), &pairs);
  kern::Selection plan_sel;
  const std::string pm = kern::resolve_mode_string(
      has(o, "mode") ? std::optional<std::string>(get(o, "mode")) : std::nullopt, "default");
  const kern::ModePreset pmp = kern::parse_mode_preset(pm, "--mode");
  plan_sel.mode = pmp.mode;
  plan_sel.fast_preset = pmp.fast_preset;
  plan_sel.lossless_preset = pmp.lossless_alias;
  kern::validate_selection_csv(get(o, "opt-in"), has(o, "opt-in"), get(o, "disable"), has(o, "disable"));
  if (has(o, "opt-in")) plan_sel.opt_in = kern::split_selection_csv(get(o, "opt-in"), "--opt-in");
  if (has(o, "disable")) {
    const std::string pdis = get(o, "disable", "");
    if (pdis != "none") plan_sel.disable = kern::split_selection_csv(pdis, "--disable");
  }
  serve::apply_cli_selection_overrides(o, plan_sel);
  kern::apply_mode_preset(plan_sel, pmp);
  kern::validate_selection_options(plan_sel);
  std::optional<KvMode> plan_kv;
  if (has(o, "kv")) {
    const std::string kv = get(o, "kv");
    plan_kv = parse_kv_mode(kv);
    if (!plan_kv && kv != "auto") fail("unknown --kv mode '{}': expected f16, k32, f32, i8, or q4", kv);
  }
  const KvMode plan_km = gpu::resolve_kv_mode(plan_sel, plan_kv);
  const int kvb = (kv_k_bytes(plan_km) + kv_v_bytes(plan_km)) / 2;
  const int sp_ctx = parse_strict_int(get(o, "max-context", "4096"), "--max-context");
  const int sp_req = parse_strict_int(get(o, "max-requests", "4"), "--max-requests");
  if (sp_ctx < 2) fail("--max-context {}: expected >= 2", sp_ctx);
  if (sp_req < 1 || sp_req > 4096) fail("--max-requests {}: expected in [1, 4096]", sp_req);
  multi::PlanIn in = multi::plan_input(mf, mb, cards, sp_ctx, sp_req, kvb, plan_km);
  in.topo_pairs = std::move(pairs);
  if (has(o, "bw-cpu")) {
    in.host_cpu_bw_gbs = std::max(0.0, parse_strict_double(get(o, "bw-cpu"), "--bw-cpu"));
  } else if (!is_what_if) {
    in.host_physical_cores = platform::cpu_info().physical_cores;
    if (const char* shbw = std::getenv("VX_SIM_HOST_BW_GBS"); shbw && *shbw) {
      in.host_cpu_bw_gbs = std::max(0.0, std::atof(shbw));
    } else {
      probe::Options hpo;
      hpo.measure_memory = true;
      hpo.measure_links = false;
      const probe::Result hpr = probe::probe_host(hpo);
      for (const auto& mbw : hpr.membw)
        if (mbw.node < 0) in.host_cpu_bw_gbs = std::max(in.host_cpu_bw_gbs, mbw.read_gbs);
    }
  }
  multi::configure_startup_budget(in, mf, mb, o);
  for (size_t i = 0; i < cards.size(); ++i)
    std::printf("card %zu: device %d %s, %.1f GB, link %.2f GB/s [%s], speed %.2f, VRAM BW %.0f GB/s%s, NUMA %d\n",
                i, cards[i].device, cards[i].label.c_str(), cards[i].vram / 1e9, cards[i].link_gbs,
                is_what_if ? "nominal" : "probed", cards[i].speed,
                cards[i].vram_bw_gbs,
                cards[i].topo_note.empty() ? "" : (" [" + cards[i].topo_note + "]").c_str(), cards[i].numa_node);
  const int keep_n = parse_strict_int(get(o, "keep", "6"), "--keep");
  if (keep_n < 1) fail("--keep {}: expected >= 1", keep_n);
  const auto cs = multi::plan_candidates(in, keep_n);
  for (size_t i = 0; i < cs.size(); ++i) std::printf("candidate %zu: %s\n", i, cs[i].describe(in).c_str());
  return cs.empty() ? 2 : 0;
}

int cmd_stage_trial(const std::vector<std::string>& pos, const Opt& o) {
  if (pos.empty() || !has(o, "cards") || !has(o, "prompts"))
    fail("usage: vx stage-trial <model.gguf> --cards D0,D1,.. --prompts FILE[,..] [--bench N] [--keep K] [--choice-out FILE] [run options]");
  const auto mf = gguf::ModelFiles::open(platform::utf8_path(pos[0]));
  const auto mb = model::bind_qwen4exp(mf);
  std::vector<Seq> seqs;
  size_t longest = 0;
  for (const auto& f : split(get(o, "prompts"), ',')) {
    Seq q;
    q.name = f;
    q.prompt = read_ids(f);
    longest = std::max(longest, q.prompt.size());
    seqs.push_back(std::move(q));
  }
  const int nb = parse_strict_int(get(o, "bench", "32"), "--bench");
  if (nb < 0) fail("--bench must be >= 0, got {}", nb);
  if (seqs.empty()) fail("--prompts must contain at least one prompt file");
  const gpu::Config c = run_config(o, std::max<size_t>(2, seqs.size()), longest + static_cast<size_t>(nb) + 8);
  kern::validate_lossy_env_gates(c.sel, c.prefill_allowed);
  std::vector<probe::PairTopologyInfo> pairs;
  const auto cards = cards_of(get(o, "cards"), &pairs);
  const KvMode trial_km = gpu::resolve_kv_mode(c);
  const int kvb = (kv_k_bytes(trial_km) + kv_v_bytes(trial_km)) / 2;
  multi::PlanIn in = multi::plan_input(mf, mb, cards, c.max_context, c.max_requests, kvb, trial_km);
  in.topo_pairs = std::move(pairs);
  in.host_physical_cores = platform::cpu_info().physical_cores;
  if (has(o, "bw-cpu")) {
    in.host_cpu_bw_gbs = std::max(0.0, parse_strict_double(get(o, "bw-cpu"), "--bw-cpu"));
  } else if (const char* shbw = std::getenv("VX_SIM_HOST_BW_GBS"); shbw && *shbw) {
    in.host_cpu_bw_gbs = std::max(0.0, std::atof(shbw));
  } else {
    probe::Options hpo;
    hpo.measure_memory = true;
    hpo.measure_links = false;
    const probe::Result hpr = probe::probe_host(hpo);
    for (const auto& mbw : hpr.membw)
      if (mbw.node < 0) in.host_cpu_bw_gbs = std::max(in.host_cpu_bw_gbs, mbw.read_gbs);
  }
  multi::configure_startup_budget(in, mf, mb, o, &c);
  const int keep_n = parse_strict_int(get(o, "keep", "3"), "--keep");
  if (keep_n < 1) fail("--keep {}: expected >= 1", keep_n);
  const auto cs = multi::plan_candidates(in, keep_n);
  if (cs.empty()) fail("stage-trial: no candidate fits");
  const auto stage_cpus = split(get(o, "stage-cpus", ""), '/');
  struct Res { std::string devs, split; double model_ms, tok_s; };
  std::vector<Res> res;
  for (size_t ci = 0; ci < cs.size(); ++ci) {
    const auto& cand = cs[ci];
    std::string devs, sp;
    multi::PipelineConfig pc;
    pc.base = c;
    for (size_t k = 0; k < cand.stages.size(); ++k) {
      const auto& st = cand.stages[k];
      multi::StageSpec s;
      s.device = cards[static_cast<size_t>(st.card)].device;
      s.card_vram = cards[static_cast<size_t>(st.card)].vram;
      s.sim_vram_applied = (std::getenv("VX_SIM_VRAM_GB") != nullptr || std::getenv("VX_SIM_STAGE_VRAM_GB") != nullptr);
      s.layer_begin = st.layer_begin;
      s.layer_end = st.layer_end;
      if (has(o, "stage-expert-ram-gb")) s.expert_ram_gb = in.expert_ram_caps_gb.at(static_cast<size_t>(st.card));
      if (static_cast<size_t>(st.card) < stage_cpus.size()) s.s3_cpus = stage_cpus[static_cast<size_t>(st.card)];
      else if (k < stage_cpus.size()) s.s3_cpus = stage_cpus[k];
      pc.stages.push_back(s);
      devs += (k ? "," : "") + std::to_string(s.device);
      if (k) sp += (k > 1 ? "," : "") + std::to_string(st.layer_begin);
    }
    pc.load_gap_s = parse_strict_double(get(o, "stage-load-gap", "0"), "--stage-load-gap");
    pc.stop_gap_s = parse_strict_double(get(o, "stage-stop-gap", "0"), "--stage-stop-gap");
    if (pc.load_gap_s < 0.0 || pc.load_gap_s > 86400.0) fail("--stage-load-gap {}: expected in [0, 86400]", pc.load_gap_s);
    if (pc.stop_gap_s < 0.0 || pc.stop_gap_s > 86400.0) fail("--stage-stop-gap {}: expected in [0, 86400]", pc.stop_gap_s);
    std::printf("trial %zu: devices %s split %s (model %.2f ms/token)\n", ci, devs.c_str(), sp.empty() ? "-" : sp.c_str(), cand.token_ms);
    std::fflush(stdout);
    double tok_s = 0;
    {
      multi::MultiEngine me(mf, mb, pc);
      std::vector<Seq> b = seqs;
      me.reset_counters();
      double bs = 0;
      size_t bt = 0;
      run_seqs(me, b, nb, false, false, false, &bs, &bt);
      tok_s = bs > 0 ? static_cast<double>(bt) / bs : 0.0;
      std::printf("trial %zu: %zu tokens in %.3f s = %.2f tok/s (1 request)\n%s", ci, bt, bs, tok_s, me.stage_report(true).c_str());
      std::fflush(stdout);
    }
    res.push_back({devs, sp, cand.token_ms, tok_s});
    if (ci + 1 < cs.size() && pc.load_gap_s > 0) std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<int64_t>(pc.load_gap_s * 1000)));
  }
  size_t best = 0;
  for (size_t i = 1; i < res.size(); ++i)
    if (res[i].tok_s > res[best].tok_s) best = i;
  std::printf("stage-trial choice: devices %s split %s (%.2f tok/s; model %.2f ms/token)\n", res[best].devs.c_str(),
              res[best].split.empty() ? "-" : res[best].split.c_str(), res[best].tok_s, res[best].model_ms);
  if (has(o, "choice-out")) {
    std::ofstream f(platform::utf8_path(get(o, "choice-out")));
    if (!f) fail("cannot write --choice-out '{}'", get(o, "choice-out"));
    f << std::format("choice devices={} split={} tok_s={:.3f}\n", res[best].devs, res[best].split.empty() ? "-" : res[best].split, res[best].tok_s);
    for (const auto& r : res) f << std::format("trial devices={} split={} model_ms={:.3f} tok_s={:.3f}\n", r.devs, r.split.empty() ? "-" : r.split, r.model_ms, r.tok_s);
    if (!f) fail("write failed for --choice-out '{}'", get(o, "choice-out"));
  }
  return 0;
}

int cmd_kcheck(const std::vector<std::string>& pos, const Opt& o) {
  const bool synthetic = has(o, "synthetic");
  if (pos.empty() && !synthetic) fail("usage: vx gpu-kcheck <model.gguf>|--synthetic [--device D] [--rows N]");
  const int dev = parse_strict_int(get(o, "device", "0"), "--device");
  const int rows = parse_strict_int(get(o, "rows", "64"), "--rows");
  if (dev < 0) fail("--device {}: expected >= 0", dev);
  if (rows < 1 || rows > 65536) fail("--rows {}: expected in [1, 65536]", rows);
  if (synthetic && pos.empty()) {
    gguf::ModelFiles mf{};
    model::ModelBinding mb{};
    mb.hp.n_layer = 0;
    mb.hp.indexer_top_k = 2048;
    return gpu::kernel_check(mf, mb, dev, rows, has(o, "timing")) == 0 ? 0 : 2;
  }
  const auto mf = gguf::ModelFiles::open(platform::utf8_path(pos[0]));
  const auto mb = model::bind_qwen4exp(mf);
  return gpu::kernel_check(mf, mb, dev, rows, has(o, "timing")) == 0 ? 0 : 2;
}

bool s3_repro_requested(const gpu::Config& c) {
  if (std::find(c.tracks_off.begin(), c.tracks_off.end(), "s3") != c.tracks_off.end()) return false;
  const auto it = c.track_opts.find("s3");
  const char* env = std::getenv("VX_S3");
  std::string src;
  if (it != c.track_opts.end()) {
    if (!it->second.empty() && it->second[0] == '+')
      src = (env && *env ? std::string(env) + ";" : std::string()) + it->second.substr(1);
    else
      src = it->second;
  } else if (env) {
    src = env;
  }
  if (src.empty()) return false;
  std::string repro_val, off_val;
  size_t p = 0;
  while (p <= src.size()) {
    size_t q = src.find(';', p);
    if (q == std::string::npos) q = src.size();
    const std::string kv = src.substr(p, q - p);
    if (!kv.empty()) {
      const size_t eq = kv.find('=');
      const std::string k = eq == std::string::npos ? kv : kv.substr(0, eq);
      const std::string v = eq == std::string::npos ? "1" : kv.substr(eq + 1);
      if (k == "repro") repro_val = v;
      else if (k == "off") off_val = v;
    }
    p = q + 1;
  }
  return off_val != "1" && repro_val == "1";
}

// The engine configuration of the run options (vx run, vx stage-trial): slots / ctx_default = what the prompts need.
gpu::Config run_config(const Opt& o, size_t slots, size_t ctx_default) {
  gpu::Config c;
  c.device = parse_strict_int(get(o, "device", "0"), "--device");
  if (c.device < 0) fail("--device {}: expected >= 0", c.device);
  c.max_requests = parse_strict_int(get(o, "max-requests", std::to_string(slots)), "--max-requests");
  if (c.max_requests < 1 || c.max_requests > 4096) fail("--max-requests {}: expected in [1, 4096]", c.max_requests);
  c.max_context = parse_strict_int(get(o, "max-context", std::to_string(ctx_default)), "--max-context");
  if (c.max_context < 2) fail("--max-context {}: expected >= 2", c.max_context);
  c.max_rows = parse_strict_int(get(o, "max-rows", "8"), "--max-rows");
  if (c.max_rows < 1 || c.max_rows > 65536) fail("--max-rows {}: expected in [1, 65536]", c.max_rows);
  c.expert_vram_gb = parse_strict_double(get(o, "expert-vram-gb", "-1"), "--expert-vram-gb");
  if (c.expert_vram_gb > 1e6) fail("--expert-vram-gb {}: expected <= 1000000", c.expert_vram_gb);
  c.expert_ram_gb = parse_strict_double(get(o, "expert-ram-gb", "-1"), "--expert-ram-gb");
  if (c.expert_ram_gb > 1e6) fail("--expert-ram-gb {}: expected <= 1000000", c.expert_ram_gb);
  c.vram_margin_gb = parse_strict_double(get(o, "vram-margin-gb", "0.5"), "--vram-margin-gb");
  if (c.vram_margin_gb < 0.0 || c.vram_margin_gb > 1e6)
    fail("--vram-margin-gb {}: expected in [0, 1000000]", c.vram_margin_gb);
  c.popularity = get(o, "popularity");
  c.pull_ctas = has(o, "pull-ctas") ? parse_strict_int(get(o, "pull-ctas", "8"), "--pull-ctas") : 0;
  if (c.pull_ctas < 0) fail("--pull-ctas {}: expected >= 0", c.pull_ctas);
  c.timing = has(o, "timing");
  c.load_threads_explicit = has(o, "load-threads");
  c.load_threads = parse_strict_int(get(o, "load-threads", "16"), "--load-threads");
  if (c.load_threads < 1) fail("--load-threads {}: expected >= 1", c.load_threads);
  if (has(o, "load-cpus")) c.load_cpus = int_list(get(o, "load-cpus"), "--load-cpus");
  {  // kernel precision and mode selection
    const std::string m = kern::resolve_mode_string(
        has(o, "mode") ? std::optional<std::string>(get(o, "mode")) : std::nullopt, "default");
    const kern::ModePreset mp = kern::parse_mode_preset(m, "--mode");
    c.sel.mode = mp.mode;
    c.sel.fast_preset = mp.fast_preset;
    c.sel.lossless_preset = mp.lossless_alias;
    kern::validate_selection_csv(get(o, "opt-in"), has(o, "opt-in"), get(o, "disable"), has(o, "disable"));
    if (has(o, "opt-in")) c.sel.opt_in = kern::split_selection_csv(get(o, "opt-in"), "--opt-in");
    if (has(o, "kv")) {
      const std::string kv = get(o, "kv");
      const auto km = parse_kv_mode(kv);
      if (!km && kv != "auto") fail("unknown --kv mode '{}': expected f16, k32, f32, or i8", kv);
      c.kv_mode = km;
    }
    const std::string dis = get(o, "disable", "");
    if (has(o, "disable") && dis != "none") c.sel.disable = kern::split_selection_csv(dis, "--disable");
    if (c.sel.mode != kern::Mode::Default && dis != "none" && !c.sel.has_disable("*/dense2", false)) {
      c.sel.disable.emplace_back("*/dense2");
    }
    if (has(o, "track-off")) c.tracks_off = split(get(o, "track-off"), ',');
    if (has(o, "track-opt"))  // "s3:off=1;cpus=0-7|s2:..." - name, colon, the track's own option string
      for (const auto& t : split(get(o, "track-opt"), '|')) {
        const size_t colon = t.find(':');
        if (colon == std::string::npos || colon == 0) fail("--track-opt {}: name:key=value;...", t);
        c.track_opts[t.substr(0, colon)] = t.substr(colon + 1);
      }
    if (s3_repro_requested(c) || has(o, "check-invariance")) c.sel.require_batch_invariance = true;
    serve::apply_cli_selection_overrides(o, c.sel);
    kern::apply_mode_preset(c.sel, mp);
    kern::validate_selection_options(c.sel);
    const bool ple_map_on = has(o, "ple-map") && get(o, "ple-map", "1") != "0";
    c.ple_direct = !ple_map_on;
    if (ple_map_on) c.ple_direct_mode = 0;
    else if (has(o, "ple-direct")) {
      c.ple_direct_mode = get(o, "ple-direct", "1") != "0" ? 1 : 0;
      c.ple_direct = c.ple_direct_mode != 0;
    }
    c.ple_cache_explicit = has(o, "ple-cache-gb");
    c.ple_cache_gb = parse_strict_double(get(o, "ple-cache-gb", "0.5"), "--ple-cache-gb");
    if (c.ple_cache_gb < 0.0 || c.ple_cache_gb > 1e6)
      fail("--ple-cache-gb {}: expected in [0, 1000000]", c.ple_cache_gb);
    c.ple_io_threads = parse_strict_int(get(o, "ple-io-threads", "16"), "--ple-io-threads");
    if (c.ple_io_threads < 1) fail("--ple-io-threads {}: expected >= 1", c.ple_io_threads);
    c.drop_file_cache = has(o, "drop-file-cache");
    c.allow_hdd = has(o, "allow-hdd") && get(o, "allow-hdd", "1") != "0";
    c.sel.verify = has(o, "verify") && get(o, "verify", "1") != "0";
  }
  {  // card key + cached probe bandwidths (H2D/D2H/HBM/CPU/UMA/clock)
    probe::Result inv_pr;
    probe::Options inv_po;
    inv_po.measure_memory = false;
    inv_po.measure_links = false;
    probe::probe_gpus(inv_pr, inv_po);
    std::string card_uuid, card_pci_bus_id;
    for (const auto& g : inv_pr.gpus)
      if (g.index == c.device) {
        c.card.name = g.name;
        c.card.vram = g.vram_total;
        c.card.cc_major = g.cc_major;
        c.card.cc_minor = g.cc_minor;
        c.card.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max);
        c.card.app_clock_mhz = g.sm_clock_cur_mhz > 0 ? g.sm_clock_cur_mhz : g.sm_clock_max_mhz;
        c.card_integrated = g.integrated;
        card_uuid = g.uuid;
        card_pci_bus_id = g.pci_bus_id;
      }
    probe::Options po;
    po.measure_memory = true;
    po.measure_links = true;
    po.devices = {c.device};
    const probe::Result pr = probe::load_or_run_cached(po, &probe::probe_gpus);
    for (const auto& mbw : pr.membw) {
      if (mbw.node < 0 && mbw.read_gbs > c.cached_cpu_bw_gbs) c.cached_cpu_bw_gbs = mbw.read_gbs;
    }
    if (c.cached_cpu_bw_gbs <= 0.0) {
      for (const auto& mbw : pr.membw) c.cached_cpu_bw_gbs = std::max(c.cached_cpu_bw_gbs, mbw.read_gbs);
    }
    int matched_gpu_idx = -1;
    for (const auto& g : pr.gpus) {
      if ((!card_uuid.empty() && g.uuid == card_uuid) ||
          (card_uuid.empty() && !card_pci_bus_id.empty() && g.pci_bus_id == card_pci_bus_id) ||
          (card_uuid.empty() && card_pci_bus_id.empty() && g.index == c.device)) {
        matched_gpu_idx = g.index;
        c.card.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max, !pr.links.empty());
        if (c.card.app_clock_mhz <= 0)
          c.card.app_clock_mhz = g.sm_clock_cur_mhz > 0 ? g.sm_clock_cur_mhz : g.sm_clock_max_mhz;
        if (!c.card_integrated && g.integrated) c.card_integrated = true;
        break;
      }
    }
    if (matched_gpu_idx >= 0) {
      for (const auto& l : pr.links) {
        if (l.gpu == matched_gpu_idx) {
          if (l.h2d_gbs > 0.0) c.cached_h2d_gbs = l.h2d_gbs;
          if (l.d2h_gbs > 0.0) c.cached_d2h_gbs = l.d2h_gbs;
          if (l.hbm_gbs > 0.0) {
            c.cached_hbm_gbs = l.hbm_gbs;
            c.card.hbm_gbs = l.hbm_gbs;
          }
          break;
        }
      }
    }
    const uint64_t sim_v = gpu::sim_vram_bytes_for_device(c.device, c.card.vram);
    if (sim_v > 0 && sim_v != c.card.vram) {
      c.card.vram = sim_v;
      c.sim_vram_applied = true;
    }
  }
  return c;
}

int cmd_run(const std::vector<std::string>& pos, const Opt& o) {
  if (pos.empty() || (!has(o, "prompts") && !has(o, "prompts-list")))
    fail("usage: vx run <model.gguf> --prompts FILE[,FILE..] | --prompts-list FILE [options] (see src/cli/vx_gpu_cmd.cpp)");
  const auto mf = gguf::ModelFiles::open(platform::utf8_path(pos[0]));
  const auto mb = model::bind_qwen4exp(mf);
  std::vector<Seq> seqs;
  std::vector<std::string> files = has(o, "prompts") ? split(get(o, "prompts"), ',') : std::vector<std::string>{};
  if (has(o, "prompts-list")) {  // one prompt file per line (blank lines and # comments skipped)
    std::ifstream lf(platform::utf8_path(get(o, "prompts-list")));
    if (!lf) fail("cannot read {}", get(o, "prompts-list"));
    for (std::string line; std::getline(lf, line);) {
      while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
      if (!line.empty() && line[0] != '#') files.push_back(line);
    }
  }
  RunLimits lim;
  if (has(o, "stop-ids"))
    for (const auto& t : split(get(o, "stop-ids"), ',')) {
      const int64_t sid = parse_strict_i64(t, "--stop-ids");
      if (sid < std::numeric_limits<int32_t>::min() || sid > std::numeric_limits<int32_t>::max())
        fail("--stop-ids {}: out of int32 range", sid);
      lim.stops.push_back(static_cast<int32_t>(sid));
    }
  if (has(o, "max-active")) {
    const int64_t ma = parse_strict_i64(get(o, "max-active"), "--max-active");
    if (ma < 1 || ma > 4096) fail("--max-active must be in [1, 4096], got {}", ma);
    lim.max_active = static_cast<size_t>(ma);
  }
  const bool limited = !lim.stops.empty() || lim.max_active != SIZE_MAX;
  for (const auto& f : files) {
    Seq s;
    s.name = f;
    s.prompt = read_ids(f);
    if (s.prompt.empty()) fail("{}: no token ids", f);
    seqs.push_back(std::move(s));
  }
  if (seqs.empty()) fail("run: no prompt files provided");
  const int gen = parse_strict_int(get(o, "gen", "32"), "--gen");
  if (gen < 0) fail("--gen must be >= 0, got {}", gen);
  if (mb.hp.is_nemochonk()) {
    if (has(o, "verify") || has(o, "kl-ref") || has(o, "check-invariance") || has(o, "bench")) {
      fail("vx run: --verify, --kl-ref, --check-invariance, and --bench are not yet wired for nemochonk (use vx-nemochonk-fixture or vx ref for parity)");
    }
    nemochonk::EngineConfig nc;
    if (has(o, "mode")) {
      const std::string md = get(o, "mode");
      if (md == "exact") {
        nc.trunk_q8 = 0;
        nc.kv_fp32 = true;
        nc.mtp_draft_k = 0;
      } else if (md != "default") {
        fail("vx run: unsupported --mode '{}' for nemochonk (supported: default, exact)", md);
      }
    }
    nc.device = parse_strict_int(get(o, "device", "0"), "--device");
    size_t longest_p = 0;
    for (const auto& s : seqs) longest_p = std::max(longest_p, s.prompt.size());
    const int def_ctx = static_cast<int>(longest_p + static_cast<size_t>(gen) + 64);
    nc.max_context = parse_strict_int(get(o, "max-context", std::to_string(def_ctx)), "--max-context");
    nc.max_slots = 1;
    if (has(o, "kv") && get(o, "kv") == "f32") nc.kv_fp32 = true;
    if (has(o, "expert-vram-gb")) {
      nc.expert_vram_bytes = static_cast<int64_t>(std::stod(get(o, "expert-vram-gb")) * 1024.0 * 1024.0 * 1024.0);
    }
    if (has(o, "vram-margin-gb")) {
      nc.vram_margin_bytes = static_cast<uint64_t>(std::stod(get(o, "vram-margin-gb")) * 1024.0 * 1024.0 * 1024.0);
    }
    if (has(o, "no-drafter")) nc.mtp_draft_k = 0;
    else if (has(o, "draft")) nc.mtp_draft_k = std::clamp(parse_strict_int(get(o, "draft"), "--draft"), 0, 4);
    if (has(o, "draft-conf")) nc.mtp_p_min = static_cast<float>(std::clamp(std::stod(get(o, "draft-conf")), 0.0, 1.0));
    const auto t_load0 = std::chrono::steady_clock::now();
    nemochonk::Engine eng(mf, mb, nc);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    const auto es0 = eng.stats();
    const std::string mtp_desc =
        es0.mtp_active ? std::format("blk.{}(k={},p>={:.2f})", mb.hp.n_layer, eng.config().mtp_draft_k, eng.config().mtp_p_min)
                       : std::string("off");
    std::printf("NemoChonk load %.2f s  trunk=%s (%.2f GiB)  state=%.2f GiB  exp_cache=%d slots (%.2f GiB)  mtp=%s (%.2f GiB)  output=%s\n",
                load_s, es0.trunk_quantized_q8 ? "Q8_0-dp4a" : "native",
                static_cast<double>(es0.dense_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(es0.state_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
                es0.expert_cache_slots,
                static_cast<double>(es0.expert_cache_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
                mtp_desc.c_str(),
                static_cast<double>(es0.mtp_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
                es0.output_on_host ? "host" : "vram");
    const int slot = eng.open_slot();
    auto argmax = [](const std::vector<float>& z) -> int32_t {
      int32_t best = 0;
      float bv = -std::numeric_limits<float>::infinity();
      for (int32_t i = 0; i < static_cast<int32_t>(z.size()); ++i) {
        if (z[static_cast<size_t>(i)] > bv) {
          bv = z[static_cast<size_t>(i)];
          best = i;
        }
      }
      return best;
    };
    const bool want_logits_dump = has(o, "logits-out");
    for (size_t si = 0; si < seqs.size(); ++si) {
      eng.reset_slot(slot);
      const auto& sq = seqs[si];
      const auto es_before = eng.stats();
      const auto tp0 = std::chrono::steady_clock::now();
      std::vector<float> logits = eng.prefill(slot, sq.prompt, true);
      const double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
      std::vector<int32_t> out_toks;
      out_toks.reserve(static_cast<size_t>(gen));
      const auto td0 = std::chrono::steady_clock::now();
      int32_t tok = argmax(logits);
      while (static_cast<int>(out_toks.size()) < gen) {
        out_toks.push_back(tok);
        if (!lim.stops.empty() && std::find(lim.stops.begin(), lim.stops.end(), tok) != lim.stops.end()) break;
        const int rem = gen - static_cast<int>(out_toks.size());
        if (rem <= 0) break;
        if (!want_logits_dump && eng.has_mtp() && rem > 1) {
          const int max_d = std::min(eng.config().mtp_draft_k, rem - 1);
          const auto step_toks = eng.decode_spec_greedy(slot, tok, max_d);
          bool hit_stop = false;
          for (size_t j = 0; j + 1 < step_toks.size(); ++j) {
            out_toks.push_back(step_toks[j]);
            if (!lim.stops.empty() && std::find(lim.stops.begin(), lim.stops.end(), step_toks[j]) != lim.stops.end()) {
              hit_stop = true;
              break;
            }
          }
          if (hit_stop) break;
          tok = step_toks.back();
        } else if (!want_logits_dump) {
          tok = eng.decode_one_argmax(slot, tok);
        } else {
          logits = eng.decode_one(slot, tok);
          tok = argmax(logits);
        }
      }
      const double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
      const int dec_steps = std::max(0, static_cast<int>(out_toks.size()) - 1);
      const auto es = eng.stats();
      const uint64_t exp_tot = es.expert_hits + es.expert_misses;
      const double hit_pct = exp_tot > 0 ? (100.0 * static_cast<double>(es.expert_hits) / static_cast<double>(exp_tot)) : 0.0;
      const uint64_t md = es.mtp_drafted - es_before.mtp_drafted;
      const uint64_t ma = es.mtp_accepted - es_before.mtp_accepted;
      const uint64_t ms = es.mtp_steps - es_before.mtp_steps;
      std::string mtp_str;
      if (ms > 0) {
        mtp_str = std::format("  mtp_acc={:.1f}% ({}/{}, {:.2f} tok/step)",
                              md > 0 ? (100.0 * static_cast<double>(ma) / static_cast<double>(md)) : 0.0,
                              ma, md, static_cast<double>(ma + ms) / static_cast<double>(ms));
      }
      std::printf("seq %zu (%s): prompt=%zu (%.1f tok/s, %.3fs)  gen=%zu (%.2f tok/s, %.3fs)  exp_hit=%.1f%% (%llu/%llu)%s\n  tokens:",
                  si, sq.name.c_str(), sq.prompt.size(),
                  pf_s > 0 ? static_cast<double>(sq.prompt.size()) / pf_s : 0.0, pf_s,
                  out_toks.size(),
                  (dec_s > 0 && dec_steps > 0) ? static_cast<double>(dec_steps) / dec_s : 0.0, dec_s,
                  hit_pct, static_cast<unsigned long long>(es.expert_hits), static_cast<unsigned long long>(exp_tot),
                  mtp_str.c_str());
      for (int32_t t : out_toks) std::printf(" %d", t);
      std::printf("\n");
      if (has(o, "logits-out")) {
        const std::string pfx = get(o, "logits-out");
        const std::string lpath = seqs.size() == 1 ? pfx : std::format("{}_{}.f32", pfx, si);
        std::ofstream lf(platform::utf8_path(lpath), std::ios::binary);
        lf.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
      }
    }
    eng.close_slot(slot);
    return 0;
  }
  size_t longest = 0;
  for (const auto& s : seqs) longest = std::max(longest, s.prompt.size());
  const size_t slots = lim.max_active != SIZE_MAX ? lim.max_active : std::max<size_t>(2, seqs.size());  // a queue needs max_active slots
  gpu::Config c = run_config(o, slots, longest + static_cast<size_t>(gen) + 8);
  // run_seqs feeds both prompts and generation through Engine::step (Decode).
  // Keeping the S4 track registered does not make this caller use its executor.
  c.prefill_allowed = false;
  kern::validate_lossy_env_gates(c.sel, c.prefill_allowed);
  // S7: --stages runs a pipeline of engines (multi::MultiEngine); everything after construction is the same code
  auto body = [&](auto& eng) -> int {
  std::printf("load %.1f s\n%s", eng.load_seconds(), eng.load_report().c_str());
  if (has(o, "registry")) std::printf("kernel registry:\n%s", eng.registry().to_table(eng.card()).c_str());
  if (has(o, "registry-json")) {
    std::ofstream f(platform::utf8_path(get(o, "registry-json")));
    f << eng.registry().to_json(eng.card());
  }
  const bool batch = has(o, "batch");
  const bool keep = has(o, "logits-out") || has(o, "kl-ref") || has(o, "check-invariance") || has(o, "kl-dump");
  // --kl-dump F: one line per teacher-forced position that has a next token (the last position of a prompt is left
  // out): prompt index, position, NLL of the next token, argmax, and with --kl-ref also KL(ref || gpu), the reference
  // argmax and NLL (used to compute perplexity ratio, first-token KL, and per-category metrics)
  std::ofstream dump;
  if (has(o, "kl-dump")) {
    dump.open(platform::utf8_path(get(o, "kl-dump")));
    if (!dump) fail("cannot write {}", get(o, "kl-dump"));
    dump << (has(o, "kl-ref") ? "seg\tpos\tnll\targmax\tkl\tref_argmax\tref_nll\n" : "seg\tpos\tnll\targmax\n");
  }
  int fails = 0;

  // 1. the run (one by one, or all prompts as concurrent requests with --batch); a pure bench (--gen 0, nothing to
  // compare) skips it
  double gs = 0, t = 0;
  size_t gt = 0;
  const bool want_dump_kv = has(o, "dump-kv");
  if (!(has(o, "bench") && gen == 0 && !keep && !want_dump_kv))
    t = run_seqs(eng, seqs, gen, batch, keep, false, &gs, &gt, limited ? &lim : nullptr, want_dump_kv);
  std::printf("run: %zu prompt(s) %s, %.2f s; generation part %zu tokens in %.3f s = %.2f tok/s (all rows)\n", seqs.size(),
              batch ? "as concurrent requests" : "one by one", t, gt, gs, gs > 0 ? gt / gs : 0.0);
  for (const auto& s : seqs) {
    std::string g;
    for (auto id : s.gen) g += std::format("{},", id);
    std::printf("  %s: prompt %zu, gen [%s]\n", s.name.c_str(), s.prompt.size(), g.c_str());
  }
  if (has(o, "tokens-out"))
    for (size_t i = 0; i < seqs.size(); ++i) {
      std::ofstream f(platform::utf8_path(std::format("{}.{}.tok", get(o, "tokens-out"), i)));
      for (size_t k = 0; k < seqs[i].prompt.size(); ++k) f << (k ? "," : "") << seqs[i].prompt[k];
      for (auto id : seqs[i].gen) f << "," << id;
      f << "\n";
    }
  if (want_dump_kv) {  // keep_last_open retained the final sequence's live paged KV block table
    const Seq& last = seqs.back();
    const int dump_req = last.req >= 0 ? last.req : 0;
    const int n = static_cast<int>(last.fed);
    const auto kv = eng.dump_kv(dump_req, n);
    if (last.req >= 0) eng.close_request(last.req);
    std::ofstream f(platform::utf8_path(get(o, "dump-kv")), std::ios::binary);
    f.write(reinterpret_cast<const char*>(kv.data()), static_cast<std::streamsize>(kv.size() * 4));
    std::printf("dump-kv: %s, K then V, %d QSA layers x %d positions x %d floats\n", get(o, "dump-kv").c_str(), mb.hp.n_head_kv > 0 ? 12 : 0, n,
                mb.hp.n_head_kv * mb.hp.key_length);
  }
  if (has(o, "logits-out"))
    for (size_t i = 0; i < seqs.size(); ++i) {
      std::ofstream f(platform::utf8_path(std::format("{}.{}.f32", get(o, "logits-out"), i)), std::ios::binary);
      for (const auto& r : seqs[i].logits) f.write(reinterpret_cast<const char*>(r.data()), static_cast<std::streamsize>(r.size() * 4));
    }

  // 2. reference comparison: KL(ref || gpu) per position + argmax agreement (= greedy agreement on generated positions)
  if (has(o, "kl-ref")) {
    const auto refs = split(get(o, "kl-ref"), ',');
    if (refs.size() != seqs.size()) fail("--kl-ref needs one file per prompt");
    for (size_t i = 0; i < seqs.size(); ++i) {
      std::ifstream f(platform::utf8_path(refs[i]), std::ios::binary);
      if (!f) fail("cannot read {}", refs[i]);
      const size_t V = seqs[i].logits.empty() ? 0 : seqs[i].logits[0].size();
      std::vector<float> rb(V);
      double sum = 0, mx = 0;
      size_t n = 0, agree = 0, first_dis = SIZE_MAX;
      std::vector<double> kls;
      for (size_t p = 0; p < seqs[i].logits.size(); ++p) {
        if (V == 0 || !f.read(reinterpret_cast<char*>(rb.data()), static_cast<std::streamsize>(V * 4))) break;
        const Kl k = kl_ref(rb.data(), seqs[i].logits[p].data(), V);
        if (dump.is_open() && p + 1 < seqs[i].prompt.size()) {
          const int32_t raw_nt = seqs[i].prompt[p + 1];
          if (raw_nt < 0 || static_cast<size_t>(raw_nt) >= V)
            fail("kl-ref: prompt token {} at pos {} out of vocabulary bounds (0..{})", raw_nt, p + 1, V);
          const auto nt = static_cast<size_t>(raw_nt);
          dump << std::format("{}\t{}\t{:.9g}\t{}\t{:.9g}\t{}\t{:.9g}\n", i, p, k.lse - seqs[i].logits[p][nt], k.am, k.kl, k.ar,
                              k.lse_ref - rb[nt]);
        }
        sum += k.kl, mx = std::max(mx, k.kl), ++n;
        kls.push_back(k.kl);
        if (k.am == k.ar) ++agree;
        else if (first_dis == SIZE_MAX) first_dis = p;
      }
      {  // KL by position, 32-position bins (drift along the context shows here)
        std::string b;
        for (size_t p0 = 0; p0 < kls.size(); p0 += 32) {
          double sb = 0;
          size_t nb = 0;
          for (size_t p = p0; p < std::min(kls.size(), p0 + 32); ++p) sb += kls[p], ++nb;
          b += std::format(" [{}-{}] {:.2e}", p0, p0 + nb - 1, sb / static_cast<double>(nb));
        }
        std::printf("     KL by position:%s\n", b.c_str());
      }
      std::sort(kls.begin(), kls.end());
      const double p99 = kls.empty() ? 0 : kls[std::min(kls.size() - 1, static_cast<size_t>(0.99 * kls.size()))];
      const bool ok = n > 0 && sum / n <= 1e-3;
      fails += !ok;
      std::printf("%s kl-ref %s vs %s: %zu positions, KL mean %.3g p99 %.3g max %.3g, argmax agree %zu/%zu%s\n", ok ? "ok  " : "FAIL",
                  refs[i].c_str(), seqs[i].name.c_str(), n, n ? sum / n : 0.0, p99, mx, agree, n,
                  first_dis == SIZE_MAX ? "" : std::format(" (first disagreement at position {})", first_dis).c_str());
    }
  }

  if (dump.is_open() && !has(o, "kl-ref"))  // the reference run itself: NLL and argmax only
    for (size_t i = 0; i < seqs.size(); ++i)
      for (size_t p = 0; p + 1 < seqs[i].prompt.size() && p < seqs[i].logits.size(); ++p) {
        const auto& lg = seqs[i].logits[p];
        const int32_t raw_nt = seqs[i].prompt[p + 1];
        if (raw_nt < 0 || static_cast<size_t>(raw_nt) >= lg.size())
          fail("kl-dump: prompt token {} at pos {} out of vocabulary bounds (0..{})", raw_nt, p + 1, lg.size());
        const Kl k = kl_ref(lg.data(), lg.data(), lg.size());
        dump << std::format("{}\t{}\t{:.9g}\t{}\n", i, p, k.lse - lg[static_cast<size_t>(raw_nt)], k.am);
      }
  if (dump.is_open()) dump.close();

  // 3. batch invariance: every prompt alone (N = 1) against (a) all together, (b) all together in reverse row
  // order, (c) the first three together (R bucket 4 with one padding row), (d) the first two (bucket 2), (e) 8 rows =
  // the prompts repeated (bucket 8), (f) the first 6 of those (bucket 8 with padding). Logits must match bit-for-bit;
  // with 4 prompts this covers every standard decode row bucket up to 8.
  if (has(o, "check-invariance")) {
    std::vector<Seq> solo = seqs;
    run_seqs(eng, solo, gen, false, true, false, nullptr, nullptr);
    auto compare = [&](const char* what, const std::vector<Seq>& multi, const std::vector<size_t>& idx) {
      for (size_t j = 0; j < idx.size(); ++j) {
        const Seq& a = solo[idx[j]];
        const Seq& b = multi[j];
        size_t diff_pos = 0, first = SIZE_MAX;
        const size_t np = std::min(a.logits.size(), b.logits.size());
        for (size_t p = 0; p < np; ++p)
          if (a.logits[p].size() != b.logits[p].size() || std::memcmp(a.logits[p].data(), b.logits[p].data(), a.logits[p].size() * 4) != 0) {
            ++diff_pos;
            if (first == SIZE_MAX) first = p;
          }
        const bool same_tokens = a.gen == b.gen;
        const bool ok = diff_pos == 0 && same_tokens && np == a.logits.size();
        fails += !ok;
        std::printf("%s invariance %s: N=1 vs %s (N=%zu), %zu positions, %zu with any bit difference%s, generated tokens %s\n",
                    ok ? "ok  " : "FAIL", a.name.c_str(), what, multi.size(), np, diff_pos,
                    first == SIZE_MAX ? "" : std::format(" (first {})", first).c_str(), same_tokens ? "equal" : "differ");
      }
    };
    std::vector<size_t> all(seqs.size());
    for (size_t i = 0; i < all.size(); ++i) all[i] = i;
    {
      std::vector<Seq> m = seqs;
      run_seqs(eng, m, gen, true, true, false, nullptr, nullptr);
      compare("all together", m, all);
    }
    {
      std::vector<size_t> rev(all.rbegin(), all.rend());
      std::vector<Seq> m;
      for (size_t i : rev) m.push_back(seqs[i]);
      run_seqs(eng, m, gen, true, true, false, nullptr, nullptr);
      compare("reverse row order", m, rev);
    }
    if (seqs.size() >= 3 && c.max_rows >= 4) {
      std::vector<size_t> three = {0, 1, 2};
      std::vector<Seq> m(seqs.begin(), seqs.begin() + 3);
      run_seqs(eng, m, gen, true, true, false, nullptr, nullptr);
      compare("3 rows in bucket 4 (padding)", m, three);
    }
    if (seqs.size() >= 2 && c.max_rows >= 2) {
      std::vector<size_t> two = {0, 1};
      std::vector<Seq> m(seqs.begin(), seqs.begin() + 2);
      run_seqs(eng, m, gen, true, true, false, nullptr, nullptr);
      compare("2 rows (bucket 2)", m, two);
    }
    if (c.max_rows >= 8 && c.max_requests >= 8) {
      for (size_t n : {size_t{8}, size_t{6}}) {
        std::vector<size_t> idx;
        std::vector<Seq> m;
        for (size_t k = 0; k < n; ++k) idx.push_back(k % seqs.size()), m.push_back(seqs[k % seqs.size()]);
        run_seqs(eng, m, gen, true, true, false, nullptr, nullptr);
        compare(n == 8 ? "8 rows, prompts repeated (bucket 8)" : "6 rows in bucket 8 (padding)", m, idx);
      }
    }
    // Buckets above 8 rows (multiples of 8, per 8-row chunk) - b rows and b - 2 rows (padding) of the prompts
    // repeated, with --max-rows / --max-requests >= b
    for (int b = 16; b <= std::min(c.max_rows, c.max_requests); b += 8)
      for (size_t n : {static_cast<size_t>(b), static_cast<size_t>(b - 2)}) {
        std::vector<size_t> idx;
        std::vector<Seq> m;
        for (size_t k = 0; k < n; ++k) idx.push_back(k % seqs.size()), m.push_back(seqs[k % seqs.size()]);
        run_seqs(eng, m, gen, true, true, false, nullptr, nullptr);
        const std::string what = n == static_cast<size_t>(b) ? std::format("{} rows, prompts repeated (bucket {})", n, b)
                                                              : std::format("{} rows in bucket {} (padding)", n, b);
        compare(what.c_str(), m, idx);
      }
  }

  // 4. decode benchmark: --bench N greedy tokens after each prompt, production graphs; then a timed pass for the
  // per-layer, per-lane breakdown (GPU timestamps; the stamps cost ~6 x 48 small kernels per token)
  if (has(o, "bench")) {
    const int nb = parse_strict_int(get(o, "bench"), "--bench");
    if (nb < 0) fail("--bench must be >= 0, got {}", nb);
    std::vector<Seq> b = seqs;
    eng.reset_counters();
    double bs = 0;
    size_t bt = 0;
    run_seqs(eng, b, nb, batch, false, false, &bs, &bt);
    const auto cn = eng.counters();
    uint64_t cells = 0, miss = 0, mbytes = 0;
    for (const auto& x : cn) cells += x.cells, miss += x.misses, mbytes += x.miss_bytes;
    std::printf("bench: %zu generated tokens in %.3f s = %.2f tok/s (%s); expert hit rate %.4f, misses %.1f per token, %.1f MB "
                "per token pulled\n",
                bt, bs, bs > 0 ? bt / bs : 0.0, batch ? std::format("{} concurrent requests", seqs.size()).c_str() : "1 request",
                cells ? 1.0 - static_cast<double>(miss) / cells : 0.0, bt ? static_cast<double>(miss) / bt : 0.0,
                bt ? mbytes / 1e6 / bt : 0.0);
    if constexpr (requires { eng.stage_report(true); }) std::printf("%s", eng.stage_report(true).c_str());
    if (c.timing) {
      std::vector<Seq> tb = seqs;
      eng.reset_counters();
      double ts = 0;
      size_t tt = 0;
      run_seqs(eng, tb, nb, batch, false, true, &ts, &tt);
      const auto lt = eng.layer_times();
      const auto cn2 = eng.counters();
      double sa = 0, sr = 0, sp = 0, se = 0, ss = 0;
      std::printf("timed pass: %zu tokens in %.3f s = %.2f tok/s (with stamps)\n", tt, ts, ts > 0 ? tt / ts : 0.0);
      std::printf("layer kind  attn_us route_us pull_us expert_us shared_us  miss/win\n");
      for (size_t l = 0; l < lt.size(); ++l) {
        const auto& x = lt[l];
        sa += x.attn, sr += x.route, sp += x.pull, se += x.experts, ss += x.shared;
        std::printf("%5zu %4s %8.1f %8.1f %7.1f %9.1f %9.1f  %8.2f\n", l, mb.kinds[l] == model::LayerKind::GDN ? "GDN" : "QSA", x.attn,
                    x.route, x.pull, x.experts, x.shared,
                    cn2[l].windows ? static_cast<double>(cn2[l].misses) / cn2[l].windows : 0.0);
      }
      const double tot = sa + sr + sp + se + ss + eng.head_us();
      std::printf("sum per window: attn %.1f + route %.1f + pull %.1f + experts %.1f + shared %.1f + head %.1f = %.1f us\n", sa, sr,
                  sp, se, ss, eng.head_us(), tot);
      std::printf("between windows: head end -> next window start %.1f us (GPU idle: host gather + input copy + launch)\n",
                  eng.window_gap_us());
      std::printf("lanes: GPU dense %.1f us (%.1f %%), resident+pulled expert compute %.1f us (%.1f %%), miss wait (pull) %.1f us (%.1f %%)\n",
                  sa + sr + ss + eng.head_us(), 100 * (sa + sr + ss + eng.head_us()) / tot, se, 100 * se / tot, sp, 100 * sp / tot);
      if constexpr (requires { eng.stage_report(true); }) std::printf("timed pass stages:\n%s", eng.stage_report(true).c_str());
    }
  }
  if (const std::string io = eng.io_report(); !io.empty()) std::printf("host I/O: %s\n", io.c_str());
  {  // process memory usage (pinned pool and row cache are anonymous; RssFile = mapped model pages in use)
    const auto pm = platform::process_memory();
    std::printf("process memory: RSS %.2f GB = anon %.2f GB + file %.2f GB (locked %.2f GB)\n", pm.rss / 1e9, pm.rss_anon / 1e9,
                pm.rss_file / 1e9, pm.locked / 1e9);
  }
  return fails ? 2 : 0;
  };
  if (has(o, "stages")) {
    const multi::PipelineConfig pc = multi::pipeline_from_options(o, c, mf, mb);
    multi::MultiEngine me(mf, mb, pc);
    return body(me);
  }
  gpu::Engine eng(mf, mb, c);
  return body(eng);
}

int cmd_split(const std::vector<std::string>& pos, const Opt& o) {
  if (pos.empty())
    fail("usage: vx split <model.gguf> [--stages auto|0,1,..] [--split auto|B1,B2,..] [--parallel auto|pp|tp_ep|hybrid] [--kv f16|k32|f32|i8]");
  const auto mf = gguf::ModelFiles::open(platform::utf8_path(pos[0]));
  const auto mb = model::bind_qwen4exp(mf);
  Opt eff = o;
  if (!has(eff, "stages")) eff["stages"] = has(eff, "cards") ? get(eff, "cards") : "auto";
  const gpu::Config c = run_config(eff, 4, 4096);
  const multi::PipelineConfig pc = multi::pipeline_from_options(eff, c, mf, mb);
  const char* mode_s = pc.mode == multi::ParallelMode::TpEp ? "tp_ep"
                     : pc.mode == multi::ParallelMode::Hybrid ? "hybrid"
                     : "pp";
  std::printf("split: mode=%s link=%s stages=%zu\n", mode_s, pc.link.c_str(), pc.stages.size());
  for (size_t k = 0; k < pc.stages.size(); ++k) {
    const auto& s = pc.stages[k];
    std::printf("  stage %zu: device %d, layers [%d, %d), ep %d/%d, card_vram %.2f GB\n",
                k, s.device, s.layer_begin, s.layer_end, s.ep_rank, s.ep_world,
                static_cast<double>(s.card_vram) / 1e9);
  }
  return 0;
}

}  // namespace

int gpu_command(const std::string& cmd, const std::vector<std::string>& pos, const std::map<std::string, std::string>& opt) {
  if (cmd == "gpu-kcheck") return cmd_kcheck(pos, opt);
  if (cmd == "run") return cmd_run(pos, opt);
  if (cmd == "split") return cmd_split(pos, opt);
  if (cmd == "stage-plan") return cmd_stage_plan(pos, opt);
  if (cmd == "stage-trial") return cmd_stage_trial(pos, opt);
  return -1;
}

}  // namespace vx
