#pragma once
// Hardware startup probe: (1) system and device inventory, (2) short bandwidth and latency microbenchmarks.
// Every number the planner uses about the hardware comes from here, never from constants.
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "platform/platform.h"

namespace vx::probe {

struct GpuInfo {
  int index = -1;                 // CUDA runtime index (after CUDA_VISIBLE_DEVICES)
  std::string name, uuid, pci_bus_id;
  int cc_major = 0, cc_minor = 0, sm_count = 0;
  uint64_t vram_total = 0, vram_free = 0;
  int sm_clock_max_mhz = 0, mem_clock_max_mhz = 0;
  int sm_clock_cur_mhz = 0;
  int pcie_gen = 0, pcie_width = 0, pcie_gen_max = 0, pcie_width_max = 0;
  int numa_node = -1;
  double power_limit_w = 0;
  int driver_version = 0;
  bool integrated = false;
  std::string driver_model;       // Windows: "TCC" / "WDDM"; Linux: ""
  std::string error;              // non-empty if the card could not be used
};

struct LinkMeasure {
  int gpu = -1;
  double h2d_gbs = 0, d2h_gbs = 0;  // pinned buffer on the card's own NUMA node
  double hbm_gbs = 0;               // device-to-device HBM copy bandwidth (GB/s)
  double small_copy_us = 0;         // 4 KiB synchronous H2D copy, including host API overhead
  // CPU -> mapped GPU poll/release -> CPU word RTT; startup only, not expert service or bulk-copy time.
  int handshake_cpu = -1, handshake_samples = 0;
  double handshake_min_us = 0, handshake_p50_us = 0, handshake_p99_us = 0, handshake_max_us = 0;
  std::string handshake_error{};
};

struct MemBwMeasure {
  int node = -1;                    // -1 = all nodes together
  int threads = 0;
  double read_gbs = 0;
};

enum class PairTopo {
  Self = 0,
  NvLink,   // Active NVLink connection between the pair
  Pix,      // Single PCIe switch / shared PLX upstream port
  Phb,      // Same PCIe host bridge / root complex
  Node,     // Same NUMA node / CPU socket
  Sys       // Across sockets / SMP interconnect
};

struct PairTopologyInfo {
  int dev_a = -1;
  int dev_b = -1;
  PairTopo topo = PairTopo::Sys;
  bool p2p_supported = false;
  bool p2p_atomic_supported = false;
  bool nvlink_active = false;
  int nvlink_lanes = 0;
  double p2p_uni_gbs = 0.0;
  double p2p_bi_gbs = 0.0;
  bool acs_warning = false;  // PIX/PHB shared switch without P2P (ACS/IOMMU redirect)
  std::string switch_id;
};

struct MultiGpuProbe {
  std::vector<double> conc_h2d_gbs;      // per-entry in devs: concurrent H2D GB/s when all devs transfer together
  std::vector<int> upstream_group;       // per-entry in devs: -1 if independent, >=0 if sharing PLX / upstream cap
  std::vector<double> upstream_cap_gbs;  // per-entry in devs: shared group H2D cap (GB/s) when upstream_group >= 0
  std::vector<bool> has_nvlink;          // per-entry in devs: true if active NVLink to any other dev in devs
  std::vector<double> max_p2p_bi_gbs;    // per-entry in devs: max bidirectional P2P bandwidth (GB/s) to a peer in devs
  std::vector<std::string> topo_notes;   // per-entry in devs: human-readable summary ("PIX(plx0)", "NVLINK", "+ACS-warn", etc.)
  std::vector<PairTopologyInfo> pairs;
};

struct Options {
  bool measure_memory = true;
  // False: inventory only; no cudaSetDevice/cudaMemGetInfo or link allocations.
  // Free VRAM is queried through NVML; unavailable is reported, never guessed.
  bool measure_links = true;
  std::vector<int> cpus;            // restrict CPU measurements to these logical CPUs (empty = all)
  std::vector<int> devices;         // restrict CUDA context / link measurements to these device ordinals (empty = all)
  std::filesystem::path model_path; // to classify the storage the model is on
};

struct Result {
  int schema_version = 0;
  std::string build_id;
  uint64_t created_unix_sec = 0;
  std::string engine_version, os, host, fingerprint;
  platform::CpuInfo cpu;
  platform::MemoryInfo mem;
  platform::StorageInfo model_storage;
  std::vector<GpuInfo> gpus;
  std::vector<LinkMeasure> links;
  std::vector<MemBwMeasure> membw;
  std::vector<MemBwMeasure> worker_bw_curve;  // B_cpu(w) worker-count sweep (w in {1, 2, 4, N_numa, N_phys})
  std::string gpu_error;            // set when the GPU side could not run
  double seconds = 0;
};

Result probe_host(const Options& o);                 // CPU, memory, storage; memory bandwidth
void probe_gpus(Result& r, const Options& o);        // GPU inventory and links (probe_cuda.cu)
void probe_gpus_driver_fallback(Result& r, const Options& o);  // Dynamic Driver API + NVML fallback when built without CUDA toolkit
void measure_device_bandwidth(int dev, double& h2d_gbs, double& d2h_gbs, double& hbm_gbs);
void measure_concurrent_bandwidth(const std::vector<int>& devs, std::vector<double>& conc_h2d_gbs);
MultiGpuProbe probe_multi_topology(const std::vector<int>& devs, const std::vector<GpuInfo>& inventory,
                                   const std::vector<double>& solo_h2d_gbs);
// True iff devs.size() >= 2 and every unordered pair has active direct NVLink + bidirectional native atomic P2P.
bool all_pairs_nvlink(const std::vector<int>& devs);
std::string fingerprint(const Result& r);
std::string to_json(const Result& r);
bool from_json(std::string_view json, Result& out);
std::filesystem::path default_cache_path(const std::string& fp);
using GpuProbeFn = void (*)(Result&, const Options&);
Result load_or_run_cached(const Options& o, GpuProbeFn gpu_fn = nullptr, bool* from_cache = nullptr);
double interpolate_worker_bw_gbs(const std::vector<MemBwMeasure>& curve, int workers, int numa_node = -1);
void print(const Result& r);

}  // namespace vx::probe
