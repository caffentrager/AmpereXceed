// GPU side of the start-up probe: inventory through the CUDA runtime and NVML (loaded at run time,
// so the engine has no link-time dependency on it), and per-card link measurements.
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <thread>

#include "probe/probe.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#include <sched.h>
#include <unistd.h>
#endif

namespace vx::probe {
namespace {

// ---- NVML, resolved at run time ------------------------------------------------------------------
using nvmlDevice_t = struct nvmlDevice_st*;
// nvmlDeviceGetMemoryInfo v1 ABI: three unsigned long long fields.
struct NvmlMemory { unsigned long long total, free, used; };
struct NvmlProcInfoV1 {
  unsigned int pid;
  unsigned long long used_gpu_memory;
};
struct NvmlProcInfoV2 {
  unsigned int pid;
  unsigned long long used_gpu_memory;
  unsigned int gpu_instance_id;
  unsigned int compute_instance_id;
};
struct NvmlPciInfo {
  char bus_id_legacy[16];
  unsigned int domain;
  unsigned int bus;
  unsigned int device;
  unsigned int pci_device_id;
  unsigned int pci_subsystem_id;
  char bus_id[32];
  char reserved[64];
};
struct Nvml {
  void* lib = nullptr;
  bool initialized = false;
  int (*init)() = nullptr;
  int (*shutdown)() = nullptr;
  int (*by_pci)(const char*, nvmlDevice_t*) = nullptr;
  int (*memory_info)(nvmlDevice_t, NvmlMemory*) = nullptr;
  int (*cur_gen)(nvmlDevice_t, unsigned*) = nullptr;
  int (*cur_width)(nvmlDevice_t, unsigned*) = nullptr;
  int (*max_gen)(nvmlDevice_t, unsigned*) = nullptr;
  int (*max_width)(nvmlDevice_t, unsigned*) = nullptr;
  int (*power_limit)(nvmlDevice_t, unsigned*) = nullptr;
  int (*clock_info)(nvmlDevice_t, int, unsigned*) = nullptr;
  int (*max_clock)(nvmlDevice_t, int, unsigned*) = nullptr;
  int (*driver_model)(nvmlDevice_t, int*, int*) = nullptr;
  int (*common_ancestor)(nvmlDevice_t, nvmlDevice_t, int*) = nullptr;
  int (*nvlink_state)(nvmlDevice_t, unsigned, int*) = nullptr;
  int (*nvlink_remote_pci)(nvmlDevice_t, unsigned, NvmlPciInfo*) = nullptr;
  int (*compute_mode)(nvmlDevice_t, int*) = nullptr;
  int (*compute_procs_v2)(nvmlDevice_t, unsigned int*, NvmlProcInfoV2*) = nullptr;
  int (*compute_procs_v1)(nvmlDevice_t, unsigned int*, NvmlProcInfoV1*) = nullptr;

  void* sym(const char* n) {
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), n));
#else
    return dlsym(lib, n);
#endif
  }
  bool load() {
#if defined(_WIN32)
    lib = LoadLibraryA("nvml.dll");
#else
    lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
    if (!lib) return false;
    init = reinterpret_cast<int (*)()>(sym("nvmlInit_v2"));
    shutdown = reinterpret_cast<int (*)()>(sym("nvmlShutdown"));
    by_pci = reinterpret_cast<int (*)(const char*, nvmlDevice_t*)>(sym("nvmlDeviceGetHandleByPciBusId_v2"));
    memory_info = reinterpret_cast<int (*)(nvmlDevice_t, NvmlMemory*)>(sym("nvmlDeviceGetMemoryInfo"));
    cur_gen = reinterpret_cast<int (*)(nvmlDevice_t, unsigned*)>(sym("nvmlDeviceGetCurrPcieLinkGeneration"));
    cur_width = reinterpret_cast<int (*)(nvmlDevice_t, unsigned*)>(sym("nvmlDeviceGetCurrPcieLinkWidth"));
    max_gen = reinterpret_cast<int (*)(nvmlDevice_t, unsigned*)>(sym("nvmlDeviceGetMaxPcieLinkGeneration"));
    max_width = reinterpret_cast<int (*)(nvmlDevice_t, unsigned*)>(sym("nvmlDeviceGetMaxPcieLinkWidth"));
    power_limit = reinterpret_cast<int (*)(nvmlDevice_t, unsigned*)>(sym("nvmlDeviceGetPowerManagementLimit"));
    clock_info = reinterpret_cast<int (*)(nvmlDevice_t, int, unsigned*)>(sym("nvmlDeviceGetClockInfo"));
    max_clock = reinterpret_cast<int (*)(nvmlDevice_t, int, unsigned*)>(sym("nvmlDeviceGetMaxClockInfo"));
    driver_model = reinterpret_cast<int (*)(nvmlDevice_t, int*, int*)>(sym("nvmlDeviceGetDriverModel"));
    common_ancestor = reinterpret_cast<int (*)(nvmlDevice_t, nvmlDevice_t, int*)>(sym("nvmlDeviceGetTopologyCommonAncestor"));
    nvlink_state = reinterpret_cast<int (*)(nvmlDevice_t, unsigned, int*)>(sym("nvmlDeviceGetNvLinkState"));
    nvlink_remote_pci = reinterpret_cast<int (*)(nvmlDevice_t, unsigned, NvmlPciInfo*)>(
        sym("nvmlDeviceGetNvLinkRemotePciInfo_v2"));
    if (!nvlink_remote_pci) {
      nvlink_remote_pci = reinterpret_cast<int (*)(nvmlDevice_t, unsigned, NvmlPciInfo*)>(
          sym("nvmlDeviceGetNvLinkRemotePciInfo"));
    }
    compute_mode = reinterpret_cast<int (*)(nvmlDevice_t, int*)>(sym("nvmlDeviceGetComputeMode"));
    compute_procs_v2 = reinterpret_cast<int (*)(nvmlDevice_t, unsigned int*, NvmlProcInfoV2*)>(
        sym("nvmlDeviceGetComputeRunningProcesses_v3"));
    if (!compute_procs_v2) {
      compute_procs_v2 = reinterpret_cast<int (*)(nvmlDevice_t, unsigned int*, NvmlProcInfoV2*)>(
          sym("nvmlDeviceGetComputeRunningProcesses_v2"));
    }
    if (!compute_procs_v2) {
      compute_procs_v1 = reinterpret_cast<int (*)(nvmlDevice_t, unsigned int*, NvmlProcInfoV1*)>(
          sym("nvmlDeviceGetComputeRunningProcesses"));
    }
    if (!init || !by_pci || init() != 0) {
      close();
      return false;
    }
    initialized = true;
    return true;
  }
  void close() noexcept {
    if (initialized && shutdown) shutdown();
    initialized = false;
    if (lib) {
#if defined(_WIN32)
      FreeLibrary(static_cast<HMODULE>(lib));
#else
      dlclose(lib);
#endif
      lib = nullptr;
    }
  }
  ~Nvml() { close(); }
  Nvml() = default;
  Nvml(const Nvml&) = delete;
  Nvml& operator=(const Nvml&) = delete;
  bool busy_by_other_proc(nvmlDevice_t h, unsigned int self_pid) const {
    if (compute_procs_v2) {
      std::vector<NvmlProcInfoV2> infos(32);
      unsigned int cnt = static_cast<unsigned int>(infos.size());
      int rc = compute_procs_v2(h, &cnt, infos.data());
      if (rc == 7 && cnt > infos.size()) {
        infos.resize(std::min<size_t>(static_cast<size_t>(cnt) + 16, 4096));
        cnt = static_cast<unsigned int>(infos.size());
        rc = compute_procs_v2(h, &cnt, infos.data());
      }
      if (rc != 0 || cnt == 0) return false;
      cnt = std::min<unsigned int>(cnt, static_cast<unsigned int>(infos.size()));
      for (unsigned int i = 0; i < cnt; ++i) {
        if (infos[i].pid == self_pid) return false;
      }
      return true;
    }
    if (compute_procs_v1) {
      std::vector<NvmlProcInfoV1> infos(32);
      unsigned int cnt = static_cast<unsigned int>(infos.size());
      int rc = compute_procs_v1(h, &cnt, infos.data());
      if (rc == 7 && cnt > infos.size()) {
        infos.resize(std::min<size_t>(static_cast<size_t>(cnt) + 16, 4096));
        cnt = static_cast<unsigned int>(infos.size());
        rc = compute_procs_v1(h, &cnt, infos.data());
      }
      if (rc != 0 || cnt == 0) return false;
      cnt = std::min<unsigned int>(cnt, static_cast<unsigned int>(infos.size()));
      for (unsigned int i = 0; i < cnt; ++i) {
        if (infos[i].pid == self_pid) return false;
      }
      return true;
    }
    return false;
  }
};

std::string uuid_string(const cudaUUID_t& u) {
  const auto* b = reinterpret_cast<const unsigned char*>(u.bytes);
  char s[64];
  std::snprintf(s, sizeof s, "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", b[0], b[1], b[2],
                b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
  return s;
}

std::string normalize_pci_bus_id(std::string id) {
  // Some drivers / CUDA runtimes format 8-digit PCI domains ("00000000:bb:00.0") while
  // Linux sysfs ("/sys/bus/pci/devices/0000:bb:00.0") and NVML expect canonical 4-digit domains
  // whenever the upper 16 bits of the domain are zero.
  if (id.size() >= 16 && id[8] == ':' && id.compare(0, 4, "0000") == 0) id.erase(0, 4);
  return id;
}

std::string arch_mismatch_message(int cc_major, int cc_minor) {
  std::string msg = "no compiled CUDA kernel image for this GPU architecture in current binary (found sm_" +
                    std::to_string(cc_major) + std::to_string(cc_minor);
#if defined(VX_COMPILED_CUDA_ARCHS)
  msg += ", compiled: ";
  msg += VX_COMPILED_CUDA_ARCHS;
#endif
#ifndef CX_BRAND_NAME
#define CX_BRAND_NAME "CUDAXceed"
#endif
  msg += "; rebuild " CX_BRAND_NAME " with -DCX_NATIVE_ARCH=ON for this GPU)";
  return msg;
}

bool compiled_arch_list_supports(int cc_major, int cc_minor) {
#if defined(VX_COMPILED_CUDA_ARCHS)
  const std::string csv(VX_COMPILED_CUDA_ARCHS);
  if (csv.empty()) return true;
  const int cc = cc_major * 10 + cc_minor;
  size_t pos = 0;
  bool parsed_any = false;
  while (pos <= csv.size()) {
    const size_t nxt = csv.find_first_of(",;", pos);
    const std::string item = csv.substr(pos, nxt == std::string::npos ? std::string::npos : (nxt - pos));
    pos = nxt == std::string::npos ? (csv.size() + 1) : (nxt + 1);
    if (item.empty()) continue;
    size_t dg = 0;
    while (dg < item.size() && item[dg] >= '0' && item[dg] <= '9') ++dg;
    if (dg == 0) continue;
    parsed_any = true;
    const int num = std::stoi(item.substr(0, dg));
    const std::string rest = item.substr(dg);
    if (rest.find("virtual") != std::string::npos) {
      if (cc >= num) return true;  // PTX virtual target JITs forward to >= num
    } else if (rest.find("real") != std::string::npos) {
      if (cc == num) return true;
    } else {
      // Bare arch token includes both sm_XX and compute_XX PTX
      if (cc >= num) return true;
    }
  }
  return !parsed_any;
#else
  (void)cc_major;
  (void)cc_minor;
  return true;
#endif
}

int pci_numa_node(const std::string& bus_id) {
#if defined(__linux__)
  std::string id = normalize_pci_bus_id(bus_id);
  for (auto& c : id) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  std::ifstream f("/sys/bus/pci/devices/" + id + "/numa_node");
  int n = -1;
  if (f >> n) return n;
#endif
  return -1;
}

// Mapped-memory CPU-GPU acquire/release word round-trip calibration, timed entirely on the host:
// isolates raw PCIe signaling round-trip latency without bulk-copy or compute overhead.
struct alignas(64) HandshakeWords {
  uint32_t request = 0;
  uint32_t pad0[15] = {};
  uint32_t reply = 0;
  uint32_t pad1[15] = {};
};
__device__ __forceinline__ unsigned long long handshake_time() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__global__ void handshake_echo(HandshakeWords* words, int n) {
  for (int i = 1; i <= n; ++i) {
    const unsigned long long start = handshake_time();
    uint32_t value;
    do {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(&words->request) : "memory");
#else
      asm volatile("ld.volatile.global.u32 %0, [%1];\n\tmembar.sys;" : "=r"(value) : "l"(&words->request) : "memory");
#endif
      if (handshake_time() - start > 1000000000ull) return;
    } while (value != static_cast<uint32_t>(i));
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&words->reply), "r"(static_cast<uint32_t>(i)) : "memory");
#else
    asm volatile("membar.sys;\n\tst.volatile.global.u32 [%0], %1;" :: "l"(&words->reply), "r"(static_cast<uint32_t>(i)) : "memory");
#endif
  }
}

void measure_mapped_handshake(LinkMeasure& lm, cudaStream_t st) {
  constexpr int warm = 16, samples = 128;
  HandshakeWords* host = nullptr;
  HandshakeWords* dev = nullptr;
  cudaError_t error = cudaHostAlloc(reinterpret_cast<void**>(&host), sizeof(HandshakeWords), cudaHostAllocMapped);
  if (error != cudaSuccess) {
    lm.handshake_error = std::string("mapped allocation: ") + cudaGetErrorString(error);
    return;
  }
  *host = HandshakeWords{};
  error = cudaHostGetDevicePointer(reinterpret_cast<void**>(&dev), host, 0);
  std::vector<double> times;
  times.reserve(samples);
  if (error == cudaSuccess) {
    handshake_echo<<<1, 1, 0, st>>>(dev, warm + samples);
    error = cudaGetLastError();
    (void)cudaStreamQuery(st);  // flush WDDM user-mode command queue immediately
    if (error == cudaSuccess) {
      for (int i = 1; i <= warm + samples; ++i) {
        const uint64_t t0 = platform::now_ns();
        std::atomic_ref<uint32_t>(host->request).store(static_cast<uint32_t>(i), std::memory_order_release);
        bool timeout = false;
        while (std::atomic_ref<uint32_t>(host->reply).load(std::memory_order_acquire) != static_cast<uint32_t>(i)) {
          if (platform::now_ns() - t0 > 1000000000ull) { timeout = true; break; }
#if defined(__x86_64__) || defined(_M_X64)
          _mm_pause();
#endif
        }
        const uint64_t t1 = platform::now_ns();
        if (timeout) { lm.handshake_error = "mapped word RTT timeout"; break; }
        if (i > warm) times.push_back(static_cast<double>(t1 - t0) * 1e-3);
      }
      const cudaError_t sync = cudaStreamSynchronize(st);
      if (sync != cudaSuccess) error = sync;
    }
  }
  if (error != cudaSuccess) lm.handshake_error = std::string("mapped word RTT CUDA: ") + cudaGetErrorString(error);
  if (lm.handshake_error.empty() && times.size() == samples) {
    std::sort(times.begin(), times.end());
    lm.handshake_samples = samples;
    lm.handshake_min_us = times.front();
    lm.handshake_p50_us = (times[63] + times[64]) * 0.5;
    lm.handshake_p99_us = times[126];  // nearest rank: ceil(0.99 * 128) - 1
    lm.handshake_max_us = times.back();
  }
  cudaFreeHost(host);
}

int probe_hbm_wake_ms_cuda() {
  const char* env = std::getenv("VX_PROBE_HBM_WAKE_MS");
  if (env && *env) return std::clamp(std::atoi(env), 0, 2000);
  return 60;
}

void wakeup_hbm_d2d(void* d1, const void* d0, size_t copy_bytes, cudaStream_t st, cudaEvent_t e0, cudaEvent_t e1) {
  const int wake_ms = probe_hbm_wake_ms_cuda();
  if (wake_ms <= 0 || copy_bytes == 0) return;
  const int sub_burst = std::max<int>(4, static_cast<int>((1ull << 30) / std::max<size_t>(copy_bytes, 1ull << 20)));
  if (cudaEventRecord(e0, st) != cudaSuccess) return;
  for (int rep = 0; rep < 32; ++rep) {
    for (int b = 0; b < sub_burst; ++b) {
      cudaMemcpyAsync(d1, d0, copy_bytes, cudaMemcpyDeviceToDevice, st);
    }
    if (cudaEventRecord(e1, st) != cudaSuccess || cudaEventSynchronize(e1) != cudaSuccess) break;
    float wms = 0.0f;
    if (cudaEventElapsedTime(&wms, e0, e1) == cudaSuccess && wms >= static_cast<float>(wake_ms)) break;
  }
}

struct ScopedCudaDevice {
  int saved = -1;
  bool have = false;
  ScopedCudaDevice() { have = (cudaGetDevice(&saved) == cudaSuccess); if (!have) (void)cudaGetLastError(); }
  ~ScopedCudaDevice() {
    if (have && cudaSetDevice(saved) != cudaSuccess) (void)cudaGetLastError();
  }
};

struct AffinityGuard {
#if defined(_WIN32)
  GROUP_AFFINITY saved{};
  bool have = false;
  AffinityGuard() { have = GetThreadGroupAffinity(GetCurrentThread(), &saved) != 0; }
  ~AffinityGuard() { if (have) SetThreadGroupAffinity(GetCurrentThread(), &saved, nullptr); }
#elif defined(__linux__)
  cpu_set_t saved{};
  bool have = false;
  AffinityGuard() { CPU_ZERO(&saved); have = sched_getaffinity(0, sizeof(saved), &saved) == 0; }
  ~AffinityGuard() { if (have) (void)sched_setaffinity(0, sizeof(saved), &saved); }
#else
  AffinityGuard() = default;
  ~AffinityGuard() = default;
#endif
};

LinkMeasure measure_link(const GpuInfo& g, const platform::CpuInfo& ci, const Options& o) {
  AffinityGuard aff_guard;
  LinkMeasure lm;
  lm.gpu = g.index;
  // Respect the caller CPU set or process affinity mask; prefer the card node for first-touch placement.
  const char* aff_env = std::getenv("VX_PROBE_RESPECT_AFFINITY");
  const bool respect_aff = !aff_env || !*aff_env || std::atoi(aff_env) != 0;
  const std::vector<int> eff_cpus = !o.cpus.empty() ? o.cpus : (respect_aff ? platform::allowed_cpu_ids() : std::vector<int>{});
  const std::set<int> eff_set(eff_cpus.begin(), eff_cpus.end());
  const platform::LogicalCpu* chosen = nullptr;
  for (const auto& c : ci.cpus) {
    if (!eff_set.empty() && !eff_set.count(c.id)) continue;
    if (!chosen) chosen = &c;
    if (g.numa_node < 0 || c.numa_node == g.numa_node) { chosen = &c; break; }
  }
  if (!chosen || !platform::pin_current_thread(*chosen)) {
    lm.handshake_error = "no permitted CPU or CPU pin failed";
    return lm;
  }
  lm.handshake_cpu = chosen->id;
  if (g.vram_free < (32ull << 20)) return lm;
  if (cudaSetDevice(g.index) != cudaSuccess) return lm;
  constexpr size_t kAlign1M = (1ull << 20) - 1;
  size_t link_bytes = std::min<size_t>(128ull << 20, (g.vram_free / 4) & ~kAlign1M);
  size_t hbm_bytes = std::min<size_t>(256ull << 20, (g.vram_free / 3) & ~kAlign1M);
  size_t dev_bytes = std::max(link_bytes, hbm_bytes);
  if (link_bytes == 0 || dev_bytes == 0) return lm;
  void* host = nullptr;
  void* dev = nullptr;
  cudaStream_t st = nullptr;
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  if (cudaHostAlloc(&host, link_bytes, cudaHostAllocDefault) != cudaSuccess) return lm;
  std::memset(host, 1, link_bytes);
  bool dev_ok = (cudaMalloc(&dev, dev_bytes) == cudaSuccess);
  while (!dev_ok && dev_bytes >= (16ull << 20)) {
    (void)cudaGetLastError();
    dev_bytes >>= 1;
    dev_ok = (cudaMalloc(&dev, dev_bytes) == cudaSuccess);
  }
  if (dev_ok) {
    link_bytes = std::min(link_bytes, dev_bytes);
    hbm_bytes = std::min(hbm_bytes, dev_bytes);
  }
  if (dev_ok && cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
      cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess) {
    // PCIe ASPM L0s/L1 wakeup transfer before timing
    cudaMemcpyAsync(dev, host, std::min<size_t>(link_bytes, 16ull << 20), cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);
    auto timed = [&](bool h2d) {
      const int reps = 4;
      cudaMemcpyAsync(h2d ? dev : host, h2d ? host : dev, link_bytes,
                      h2d ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, st);
      cudaEventRecord(e0, st);
      for (int k = 0; k < reps; ++k)
        cudaMemcpyAsync(h2d ? dev : host, h2d ? host : dev, link_bytes,
                        h2d ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, st);
      cudaEventRecord(e1, st);
      cudaEventSynchronize(e1);
      float ms = 0;
      cudaEventElapsedTime(&ms, e0, e1);
      return ms > 0 ? static_cast<double>(link_bytes) * reps / (ms * 1e-3) / 1e9 : 0.0;
    };
    lm.h2d_gbs = timed(true);
    lm.d2h_gbs = timed(false);
    const size_t half = hbm_bytes / 2;
    if (half > 0) {
      void* d0 = dev;
      void* d1 = static_cast<char*>(dev) + half;
      // Explicit >= 60 ms HBM wakeup loop so an idle P8 GPU (e.g. V100 405 MHz HBM) ramps to P0 (877 MHz) before timing.
      wakeup_hbm_d2d(d1, d0, half, st, e0, e1);
      constexpr int hbm_reps = 2;
      cudaMemcpyAsync(d1, d0, half, cudaMemcpyDeviceToDevice, st);
      cudaEventRecord(e0, st);
      for (int k = 0; k < hbm_reps; ++k)
        cudaMemcpyAsync(d1, d0, half, cudaMemcpyDeviceToDevice, st);
      cudaEventRecord(e1, st);
      cudaEventSynchronize(e1);
      float ms_hbm = 0.0f;
      cudaEventElapsedTime(&ms_hbm, e0, e1);
      if (ms_hbm > 0.0f)
        lm.hbm_gbs = 2.0 * static_cast<double>(half) * hbm_reps / (ms_hbm * 1e-3) / 1e9;
    }
    const int n_small = 200;
    cudaMemcpy(dev, host, 4096, cudaMemcpyHostToDevice);
    const uint64_t t0 = platform::now_ns();
    for (int k = 0; k < n_small; ++k) cudaMemcpy(dev, host, 4096, cudaMemcpyHostToDevice);
    lm.small_copy_us = static_cast<double>(platform::now_ns() - t0) * 1e-3 / n_small;
    measure_mapped_handshake(lm, st);
  }
  if (e0) cudaEventDestroy(e0);
  if (e1) cudaEventDestroy(e1);
  if (st) cudaStreamDestroy(st);
  if (dev) cudaFree(dev);
  cudaFreeHost(host);
  return lm;
}

}  // namespace

void probe_gpus(Result& r, const Options& o) {
  int n = 0;
  const cudaError_t err = cudaGetDeviceCount(&n);
  if (err != cudaSuccess) {
    r.gpu_error = std::string("CUDA cannot enumerate GPUs: ") + cudaGetErrorString(err);
    return;
  }
  Nvml nvml;
  const bool have_nvml = nvml.load();
#if defined(_WIN32)
  const unsigned int self_pid = static_cast<unsigned int>(::GetCurrentProcessId());
#else
  const unsigned int self_pid = static_cast<unsigned int>(::getpid());
#endif
  int saved_dev = -1;
  const bool have_saved_dev = (cudaGetDevice(&saved_dev) == cudaSuccess);
  if (!have_saved_dev) (void)cudaGetLastError();
  bool any_dev_set = false;
  int drv_ver = 0;
  (void)cudaDriverGetVersion(&drv_ver);
  for (int d = 0; d < n; ++d) {
    GpuInfo g;
    g.index = d;
    g.driver_version = drv_ver;
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, d) != cudaSuccess) {
      g.error = "cudaGetDeviceProperties failed";
      r.gpus.push_back(g);
      continue;
    }
    g.name = p.name;
    g.uuid = uuid_string(p.uuid);
    g.cc_major = p.major;
    g.cc_minor = p.minor;
    g.sm_count = p.multiProcessorCount;
    g.vram_total = p.totalGlobalMem;
    g.integrated = (p.integrated != 0);
    int attr_clk_khz = 0;
    if (cudaDeviceGetAttribute(&attr_clk_khz, cudaDevAttrClockRate, d) == cudaSuccess && attr_clk_khz > 0) {
      g.sm_clock_max_mhz = attr_clk_khz / 1000;
      g.sm_clock_cur_mhz = g.sm_clock_max_mhz;
    }
    int attr_mclk_khz = 0;
    if (cudaDeviceGetAttribute(&attr_mclk_khz, cudaDevAttrMemoryClockRate, d) == cudaSuccess && attr_mclk_khz > 0) {
      g.mem_clock_max_mhz = attr_mclk_khz / 1000;
    }
    char bus[32] = {};
    cudaDeviceGetPCIBusId(bus, sizeof bus, d);
    g.pci_bus_id = normalize_pci_bus_id(bus);
    g.numa_node = pci_numa_node(g.pci_bus_id);
    // CUDA 12 cudaSetDevice initializes the primary context. Inventory reads NVML compute mode
    // and free VRAM first before touching cudaSetDevice(d), and active link probes only touch selected devices.
    nvmlDevice_t nvml_h = nullptr;
    if (have_nvml && nvml.by_pci(g.pci_bus_id.c_str(), &nvml_h) != 0) nvml_h = nullptr;
    if (nvml_h && nvml.compute_mode) {
      int cm = 0;
      if (nvml.compute_mode(nvml_h, &cm) == 0) {
        if (cm == 2) {
          g.error = "compute mode PROHIBITED";
        } else if ((cm == 1 || cm == 3) && nvml.busy_by_other_proc(nvml_h, self_pid)) {
          g.error = "compute mode EXCLUSIVE (busy)";
        }
      }
    }
    const bool dev_selected =
        o.devices.empty() || std::find(o.devices.begin(), o.devices.end(), d) != o.devices.end();
    bool have_free = false;
    bool dev_set = false;
    bool kernel_checked = false;
    if (o.measure_links && dev_selected && g.error.empty()) {
      const cudaError_t se = cudaSetDevice(d);
      if (se == cudaSuccess) {
        dev_set = true;
        any_dev_set = true;
        size_t fr = 0, tot = 0;
        const cudaError_t me = cudaMemGetInfo(&fr, &tot);
        if (me == cudaSuccess) {
          g.vram_free = fr;
          if (tot > 0 && static_cast<uint64_t>(tot) > g.vram_total) {
            g.vram_total = static_cast<uint64_t>(tot);
          }
          have_free = true;
        } else {
          (void)cudaGetLastError();
          g.vram_free = 0;
          g.error = std::string("cudaMemGetInfo failed: ") + cudaGetErrorString(me);
        }
      } else {
        (void)cudaGetLastError();
        g.vram_free = 0;
        g.error = std::string("cannot create a context: ") + cudaGetErrorString(se);
      }
    }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    const bool cc_supported = (g.cc_major > 7) || (g.cc_major == 7 && g.cc_minor >= 5);
    if (!cc_supported)
      g.error += (g.error.empty() ? "" : "; ") +
                 std::string("unsupported compute capability for CUDA 13+ build (requires sm_75+; build with CUDA 12.9 for sm_61/sm_70)");
#else
    const bool cc_supported = (g.cc_major > 6) || (g.cc_major == 6 && g.cc_minor >= 1);
    if (!cc_supported)
      g.error += (g.error.empty() ? "" : "; ") + std::string("unsupported compute capability (requires sm_61+)");
#endif
    if (g.error.empty() && dev_set) {
      cudaFuncAttributes fa{};
      const cudaError_t fa_err = cudaFuncGetAttributes(&fa, handshake_echo);
      kernel_checked = true;
      if (fa_err != cudaSuccess) {
        (void)cudaGetLastError();
        g.error += (g.error.empty() ? "" : "; ") +
                   arch_mismatch_message(g.cc_major, g.cc_minor);
      }
    }
    bool nvml_mem_failed = false;
    if (nvml_h) {
      if (!dev_set && nvml.memory_info) {
        NvmlMemory mem{};
        if (nvml.memory_info(nvml_h, &mem) == 0) {
          g.vram_free = mem.free;
          if (mem.total > 0 && static_cast<uint64_t>(mem.total) > g.vram_total) {
            g.vram_total = static_cast<uint64_t>(mem.total);
          }
          have_free = true;
        } else {
          nvml_mem_failed = true;
        }
      }
      unsigned v = 0;
      if (nvml.cur_gen && nvml.cur_gen(nvml_h, &v) == 0 && v > 0) g.pcie_gen = static_cast<int>(v);
      if (nvml.cur_width && nvml.cur_width(nvml_h, &v) == 0 && v > 0) g.pcie_width = static_cast<int>(v);
      if (nvml.max_gen && nvml.max_gen(nvml_h, &v) == 0 && v > 0) g.pcie_gen_max = static_cast<int>(v);
      if (nvml.max_width && nvml.max_width(nvml_h, &v) == 0 && v > 0) g.pcie_width_max = static_cast<int>(v);
      if (o.measure_links && dev_selected && dev_set && g.error.empty() && g.vram_free >= (16ull << 20) &&
          g.pcie_gen > 0 && g.pcie_gen_max > 0 && g.pcie_gen < g.pcie_gen_max) {
        void *wh = nullptr, *wd = nullptr;
        if (cudaHostAlloc(&wh, 4ull << 20, cudaHostAllocDefault) == cudaSuccess) {
          if (cudaMalloc(&wd, 4ull << 20) == cudaSuccess) {
            cudaMemcpy(wd, wh, 4ull << 20, cudaMemcpyHostToDevice);
            cudaFree(wd);
          }
          cudaFreeHost(wh);
        }
        if (nvml.cur_gen && nvml.cur_gen(nvml_h, &v) == 0 && v > 0) g.pcie_gen = static_cast<int>(v);
        if (nvml.cur_width && nvml.cur_width(nvml_h, &v) == 0 && v > 0) g.pcie_width = static_cast<int>(v);
      }
      if (nvml.power_limit && nvml.power_limit(nvml_h, &v) == 0 && v > 0) g.power_limit_w = v / 1000.0;
      if (nvml.max_clock && nvml.max_clock(nvml_h, 1, &v) == 0 && v > 0) g.sm_clock_max_mhz = static_cast<int>(v);
      if (nvml.max_clock && nvml.max_clock(nvml_h, 2, &v) == 0 && v > 0) g.mem_clock_max_mhz = static_cast<int>(v);
      if (nvml.clock_info && nvml.clock_info(nvml_h, 1, &v) == 0 && v > 0) g.sm_clock_cur_mhz = static_cast<int>(v);
      int cur = -1, pend = -1;
      if (nvml.driver_model && nvml.driver_model(nvml_h, &cur, &pend) == 0)
        g.driver_model = cur == 0 ? "WDDM" : cur == 1 ? "TCC" : cur == 2 ? "MCDM" : "?";
    }
#if defined(_WIN32)
    if (g.driver_model.empty()) {
      g.driver_model = p.tccDriver ? "TCC" : "WDDM";
    }
#endif
    if (!have_free && !o.measure_links && (!have_nvml || !nvml_h || nvml_mem_failed) && dev_selected && g.error.empty()) {
      // Fallback ONLY when NVML itself or per-device NVML memory telemetry is unavailable (e.g. WSL2 / Jetson iGPU /
      // unlocked CMP 170HX patched drivers) AND d is in the requested device set: never create CUDA contexts on
      // unselected GPUs or when NVML works normally on multi-GPU hosts.
      const cudaError_t se = cudaSetDevice(d);
      if (se == cudaSuccess) {
        dev_set = true;
        any_dev_set = true;
        size_t fr = 0, tot = 0;
        const cudaError_t me = cudaMemGetInfo(&fr, &tot);
        if (me == cudaSuccess) {
          g.vram_free = fr;
          if (tot > 0 && static_cast<uint64_t>(tot) > g.vram_total) {
            g.vram_total = static_cast<uint64_t>(tot);
          }
          have_free = true;
        } else {
          (void)cudaGetLastError();
          g.vram_free = 0;
          g.error += (g.error.empty() ? "" : "; ") + std::string("cudaMemGetInfo failed: ") + cudaGetErrorString(me);
        }
      } else {
        (void)cudaGetLastError();
        g.vram_free = 0;
        g.error += (g.error.empty() ? "" : "; ") + std::string("cudaMemGetInfo failed: ") + cudaGetErrorString(se);
      }
    }
    if (g.error.empty() && !compiled_arch_list_supports(g.cc_major, g.cc_minor)) {
      g.error = arch_mismatch_message(g.cc_major, g.cc_minor);
    } else if (g.error.empty() && !kernel_checked && o.measure_links && dev_selected) {
      // Only create a CUDA context for runtime kernel-image verification when actively probing links on a selected GPU.
      const cudaError_t se = dev_set ? cudaSuccess : cudaSetDevice(d);
      if (se == cudaSuccess) {
        any_dev_set = true;
        cudaFuncAttributes fa{};
        const cudaError_t fa_err = cudaFuncGetAttributes(&fa, handshake_echo);
        if (fa_err != cudaSuccess) {
          (void)cudaGetLastError();
          g.error += (g.error.empty() ? "" : "; ") +
                     arch_mismatch_message(g.cc_major, g.cc_minor);
        }
      } else {
        (void)cudaGetLastError();
        g.error += (g.error.empty() ? "" : "; ") + std::string("cannot create a context: ") + cudaGetErrorString(se);
      }
    }
    r.gpus.push_back(g);
  }

  if (o.measure_links) {
    for (auto& g : r.gpus) {
      if (!o.devices.empty() && std::find(o.devices.begin(), o.devices.end(), g.index) == o.devices.end()) continue;
      if (!g.error.empty() || g.vram_free < (32ull << 20)) continue;
      LinkMeasure lm;
      std::thread t([&] { lm = measure_link(g, r.cpu, o); });  // own thread: its CPU pinning ends with it
      t.join();
      if (have_nvml && nvml.clock_info) {
        nvmlDevice_t h = nullptr;
        unsigned v = 0;
        if (nvml.by_pci(g.pci_bus_id.c_str(), &h) == 0 && h && nvml.clock_info(h, 1, &v) == 0 && v > 0)
          g.sm_clock_cur_mhz = static_cast<int>(v);
      }
      r.links.push_back(lm);
    }
  }
  nvml.close();
  if (any_dev_set && have_saved_dev &&
      (o.devices.empty() || std::find(o.devices.begin(), o.devices.end(), saved_dev) != o.devices.end())) {
    if (cudaSetDevice(saved_dev) != cudaSuccess) (void)cudaGetLastError();
  }
}

void measure_device_bandwidth(int dev, double& h2d_gbs, double& d2h_gbs, double& hbm_gbs) {
  ScopedCudaDevice dev_guard;
  h2d_gbs = 0.0;
  d2h_gbs = 0.0;
  hbm_gbs = 0.0;
  if (cudaSetDevice(dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return;
  }
  size_t vram_free = 0, vram_tot = 0;
  if (cudaMemGetInfo(&vram_free, &vram_tot) != cudaSuccess || vram_free < (32ull << 20)) {
    (void)cudaGetLastError();
    return;
  }
  constexpr size_t kAlign1M = (1ull << 20) - 1;
  size_t link_bytes = std::min<size_t>(128ull << 20, (vram_free / 4) & ~kAlign1M);
  size_t total_hbm_bytes = std::min<size_t>(256ull << 20, (vram_free / 3) & ~kAlign1M);
  size_t dev_bytes = std::max(link_bytes, total_hbm_bytes);
  if (link_bytes == 0 || dev_bytes == 0) return;
  void* host = nullptr;
  void* dev_buf = nullptr;
  cudaStream_t st = nullptr;
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  if (cudaHostAlloc(&host, link_bytes, cudaHostAllocDefault) != cudaSuccess) {
    (void)cudaGetLastError();
    return;
  }
  std::memset(host, 1, link_bytes);
  bool dev_ok = (cudaMalloc(&dev_buf, dev_bytes) == cudaSuccess);
  while (!dev_ok && dev_bytes >= (16ull << 20)) {
    (void)cudaGetLastError();
    dev_bytes >>= 1;
    dev_ok = (cudaMalloc(&dev_buf, dev_bytes) == cudaSuccess);
  }
  if (dev_ok) {
    link_bytes = std::min(link_bytes, dev_bytes);
    total_hbm_bytes = std::min(total_hbm_bytes, dev_bytes);
  }
  const size_t hbm_bytes = total_hbm_bytes / 2;
  if (dev_ok && hbm_bytes > 0 &&
      cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
      cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess) {
    void* d0 = dev_buf;
    void* d1 = static_cast<char*>(dev_buf) + hbm_bytes;
    cudaMemcpyAsync(d0, host, link_bytes, cudaMemcpyHostToDevice, st);
    cudaEventRecord(e0, st);
    cudaMemcpyAsync(d0, host, link_bytes, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d0, host, link_bytes, cudaMemcpyHostToDevice, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    float ms_h2d = 0.0f;
    cudaEventElapsedTime(&ms_h2d, e0, e1);
    if (ms_h2d > 0.0f) h2d_gbs = static_cast<double>(link_bytes) * 2.0 / (ms_h2d * 1e-3) / 1e9;

    cudaMemcpyAsync(host, d0, link_bytes, cudaMemcpyDeviceToHost, st);
    cudaEventRecord(e0, st);
    cudaMemcpyAsync(host, d0, link_bytes, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(host, d0, link_bytes, cudaMemcpyDeviceToHost, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    float ms_d2h = 0.0f;
    cudaEventElapsedTime(&ms_d2h, e0, e1);
    if (ms_d2h > 0.0f) d2h_gbs = static_cast<double>(link_bytes) * 2.0 / (ms_d2h * 1e-3) / 1e9;

    cudaMemsetAsync(d0, 1, hbm_bytes, st);
    wakeup_hbm_d2d(d1, d0, hbm_bytes, st, e0, e1);
    cudaMemcpyAsync(d1, d0, hbm_bytes, cudaMemcpyDeviceToDevice, st);
    cudaEventRecord(e0, st);
    for (int i = 0; i < 4; ++i)
      cudaMemcpyAsync(d1, d0, hbm_bytes, cudaMemcpyDeviceToDevice, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    float ms_hbm = 0.0f;
    cudaEventElapsedTime(&ms_hbm, e0, e1);
    if (ms_hbm > 0.0f) hbm_gbs = 2.0 * static_cast<double>(hbm_bytes) * 4.0 / (ms_hbm * 1e-3) / 1e9;
  }
  if (e0) cudaEventDestroy(e0);
  if (e1) cudaEventDestroy(e1);
  if (st) cudaStreamDestroy(st);
  if (dev_buf) cudaFree(dev_buf);
  cudaFreeHost(host);
}

void measure_concurrent_bandwidth(const std::vector<int>& devs, std::vector<double>& conc_h2d_gbs) {
  ScopedCudaDevice dev_guard;
  conc_h2d_gbs.assign(devs.size(), 0.0);
  if (devs.size() < 2) return;
  std::vector<int> udevs;
  for (int d : devs) {
    if (std::find(udevs.begin(), udevs.end(), d) == udevs.end()) udevs.push_back(d);
  }
  if (udevs.size() < 2) return;
  const size_t n = udevs.size();
  const size_t link_bytes = 32ull << 20;
  std::vector<void*> hosts(n, nullptr);
  std::vector<void*> d_bufs(n, nullptr);
  std::vector<cudaStream_t> streams(n, nullptr);
  std::vector<cudaEvent_t> e0(n, nullptr), e1(n, nullptr);
  bool ok = true;
  for (size_t i = 0; i < n; ++i) {
    if (cudaSetDevice(udevs[i]) != cudaSuccess) { ok = false; break; }
    if (cudaHostAlloc(&hosts[i], link_bytes, cudaHostAllocDefault) != cudaSuccess) { ok = false; break; }
    std::memset(hosts[i], 1, link_bytes);
    if (cudaMalloc(&d_bufs[i], link_bytes) != cudaSuccess ||
        cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&e0[i]) != cudaSuccess ||
        cudaEventCreate(&e1[i]) != cudaSuccess) {
      ok = false;
      break;
    }
  }
  std::vector<double> u_gbs(n, 0.0);
  if (ok) {
    for (size_t i = 0; i < n; ++i) {
      cudaSetDevice(udevs[i]);
      cudaMemcpyAsync(d_bufs[i], hosts[i], link_bytes, cudaMemcpyHostToDevice, streams[i]);
    }
    for (size_t i = 0; i < n; ++i) {
      cudaSetDevice(udevs[i]);
      cudaStreamSynchronize(streams[i]);
    }
    for (size_t i = 0; i < n; ++i) {
      cudaSetDevice(udevs[i]);
      cudaEventRecord(e0[i], streams[i]);
      cudaMemcpyAsync(d_bufs[i], hosts[i], link_bytes, cudaMemcpyHostToDevice, streams[i]);
      cudaMemcpyAsync(d_bufs[i], hosts[i], link_bytes, cudaMemcpyHostToDevice, streams[i]);
      cudaEventRecord(e1[i], streams[i]);
    }
    for (size_t i = 0; i < n; ++i) {
      cudaSetDevice(udevs[i]);
      cudaEventSynchronize(e1[i]);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, e0[i], e1[i]);
      if (ms > 0.0f) u_gbs[i] = static_cast<double>(link_bytes) * 2.0 / (ms * 1e-3) / 1e9;
    }
  }
  for (size_t i = 0; i < n; ++i) {
    cudaSetDevice(udevs[i]);
    if (e0[i]) cudaEventDestroy(e0[i]);
    if (e1[i]) cudaEventDestroy(e1[i]);
    if (streams[i]) cudaStreamDestroy(streams[i]);
    if (d_bufs[i]) cudaFree(d_bufs[i]);
    if (hosts[i]) cudaFreeHost(hosts[i]);
  }
  for (size_t k = 0; k < devs.size(); ++k) {
    auto it = std::find(udevs.begin(), udevs.end(), devs[k]);
    if (it != udevs.end()) conc_h2d_gbs[k] = u_gbs[static_cast<size_t>(std::distance(udevs.begin(), it))];
  }
}

namespace {

void sysfs_pci_ancestors(const std::string& bus_id, std::string& root_complex, std::string& switch_port) {
  root_complex.clear();
  switch_port.clear();
#if defined(__linux__)
  std::string id = bus_id;
  for (auto& c : id) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  std::error_code ec;
  auto p = std::filesystem::canonical("/sys/bus/pci/devices/" + id, ec);
  if (ec && id.size() > 12 && id.rfind("00000000:", 0) == 0)
    p = std::filesystem::canonical("/sys/bus/pci/devices/" + id.substr(4), ec);
  if (ec) return;
  std::vector<std::string> parts;
  for (const auto& comp : p) parts.push_back(comp.string());
  // Example: /sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:01.0/0000:03:00.0
  int rc_idx = -1;
  for (int i = 0; i < static_cast<int>(parts.size()); ++i)
    if (parts[static_cast<size_t>(i)].rfind("pci", 0) == 0 && parts[static_cast<size_t>(i)].find(':') != std::string::npos) {
      rc_idx = i;
      root_complex = parts[static_cast<size_t>(i)];
      break;
    }
  if (rc_idx >= 0 && static_cast<int>(parts.size()) - rc_idx >= 4) {
    // At least one PCIe switch / bridge sits between the root port and the endpoint GPU.
    switch_port = parts[static_cast<size_t>(rc_idx + 1)];
  }
#else
  (void)bus_id;
#endif
}

void measure_p2p_pair_bandwidth(int dev_a, int dev_b, bool p2p_ok, double& uni_gbs, double& bi_gbs) {
  ScopedCudaDevice dev_guard;
  uni_gbs = 0.0;
  bi_gbs = 0.0;
  if (!p2p_ok) return;
  const size_t bytes = 16ull << 20;
  void *da = nullptr, *db = nullptr;
  cudaStream_t sa = nullptr, sb = nullptr;
  cudaEvent_t ea0 = nullptr, ea1 = nullptr, eb0 = nullptr, eb1 = nullptr;
  bool enabled_ab = false, enabled_ba = false;
  if (cudaSetDevice(dev_a) != cudaSuccess) return;
  {
    const cudaError_t pe = cudaDeviceEnablePeerAccess(dev_b, 0);
    if (pe == cudaSuccess) {
      enabled_ab = true;
    } else if (pe == cudaErrorPeerAccessAlreadyEnabled) {
      (void)cudaGetLastError();
    } else {
      (void)cudaGetLastError();
      return;
    }
  }
  if (cudaSetDevice(dev_b) != cudaSuccess) {
    if (enabled_ab) {
      cudaSetDevice(dev_a);
      (void)cudaDeviceDisablePeerAccess(dev_b);
      (void)cudaGetLastError();
    }
    return;
  }
  {
    const cudaError_t pe = cudaDeviceEnablePeerAccess(dev_a, 0);
    if (pe == cudaSuccess) {
      enabled_ba = true;
    } else if (pe == cudaErrorPeerAccessAlreadyEnabled) {
      (void)cudaGetLastError();
    } else {
      (void)cudaGetLastError();
      if (enabled_ab) {
        cudaSetDevice(dev_a);
        (void)cudaDeviceDisablePeerAccess(dev_b);
        (void)cudaGetLastError();
      }
      return;
    }
  }
  bool ok = true;
  if (cudaSetDevice(dev_a) != cudaSuccess || cudaMalloc(&da, bytes) != cudaSuccess ||
      cudaStreamCreateWithFlags(&sa, cudaStreamNonBlocking) != cudaSuccess ||
      cudaEventCreate(&ea0) != cudaSuccess || cudaEventCreate(&ea1) != cudaSuccess)
    ok = false;
  if (ok && (cudaSetDevice(dev_b) != cudaSuccess || cudaMalloc(&db, bytes) != cudaSuccess ||
             cudaStreamCreateWithFlags(&sb, cudaStreamNonBlocking) != cudaSuccess ||
             cudaEventCreate(&eb0) != cudaSuccess || cudaEventCreate(&eb1) != cudaSuccess))
    ok = false;
  if (ok) {
    cudaSetDevice(dev_a);
    cudaMemsetAsync(da, 1, bytes, sa);
    cudaMemcpyPeerAsync(db, dev_b, da, dev_a, bytes, sa);
    cudaEventRecord(ea0, sa);
    cudaMemcpyPeerAsync(db, dev_b, da, dev_a, bytes, sa);
    cudaMemcpyPeerAsync(db, dev_b, da, dev_a, bytes, sa);
    cudaEventRecord(ea1, sa);
    cudaEventSynchronize(ea1);
    float ms_uni = 0.0f;
    cudaEventElapsedTime(&ms_uni, ea0, ea1);
    if (ms_uni > 0.0f) uni_gbs = static_cast<double>(bytes) * 2.0 / (ms_uni * 1e-3) / 1e9;

    cudaSetDevice(dev_b);
    cudaMemsetAsync(db, 2, bytes, sb);
    cudaStreamSynchronize(sb);

    cudaSetDevice(dev_a);
    cudaEventRecord(ea0, sa);
    cudaMemcpyPeerAsync(db, dev_b, da, dev_a, bytes, sa);
    cudaMemcpyPeerAsync(db, dev_b, da, dev_a, bytes, sa);
    cudaEventRecord(ea1, sa);

    cudaSetDevice(dev_b);
    cudaEventRecord(eb0, sb);
    cudaMemcpyPeerAsync(da, dev_a, db, dev_b, bytes, sb);
    cudaMemcpyPeerAsync(da, dev_a, db, dev_b, bytes, sb);
    cudaEventRecord(eb1, sb);

    cudaSetDevice(dev_a);
    cudaEventSynchronize(ea1);
    float ms_a = 0.0f;
    cudaEventElapsedTime(&ms_a, ea0, ea1);
    cudaSetDevice(dev_b);
    cudaEventSynchronize(eb1);
    float ms_b = 0.0f;
    cudaEventElapsedTime(&ms_b, eb0, eb1);
    const float ms_bi = std::max(ms_a, ms_b);
    // Simultaneous 2*bytes A->B plus 2*bytes B->A = 4*bytes total bidirectional payload.
    if (ms_bi > 0.0f) bi_gbs = static_cast<double>(bytes) * 4.0 / (ms_bi * 1e-3) / 1e9;
  }
  cudaSetDevice(dev_a);
  if (ea0) cudaEventDestroy(ea0);
  if (ea1) cudaEventDestroy(ea1);
  if (sa) cudaStreamDestroy(sa);
  if (da) cudaFree(da);
  if (enabled_ab) {
    (void)cudaDeviceDisablePeerAccess(dev_b);
    (void)cudaGetLastError();
  }
  cudaSetDevice(dev_b);
  if (eb0) cudaEventDestroy(eb0);
  if (eb1) cudaEventDestroy(eb1);
  if (sb) cudaStreamDestroy(sb);
  if (db) cudaFree(db);
  if (enabled_ba) {
    (void)cudaDeviceDisablePeerAccess(dev_a);
    (void)cudaGetLastError();
  }
}

}  // namespace

MultiGpuProbe probe_multi_topology(const std::vector<int>& devs, const std::vector<GpuInfo>& inventory,
                                   const std::vector<double>& solo_h2d_gbs) {
  MultiGpuProbe out;
  const size_t n = devs.size();
  out.conc_h2d_gbs.assign(n, 0.0);
  out.upstream_group.assign(n, -1);
  out.upstream_cap_gbs.assign(n, 0.0);
  out.has_nvlink.assign(n, false);
  out.max_p2p_bi_gbs.assign(n, 0.0);
  out.topo_notes.assign(n, "");
  if (n < 2) return out;

  measure_concurrent_bandwidth(devs, out.conc_h2d_gbs);

  auto find_gpu = [&](int d) -> const GpuInfo* {
    for (const auto& g : inventory)
      if (g.index == d) return &g;
    return nullptr;
  };

  Nvml nvml;
  const bool have_nvml = nvml.load();
  std::vector<nvmlDevice_t> handles(n, nullptr);
  std::vector<int> nvlink_lanes(n, 0);
  std::vector<std::string> self_pci(n);
  std::vector<std::set<std::string>> nvlink_peers(n);
  std::vector<std::string> rc_ids(n), sw_ids(n);
  auto canon_pci = [](std::string id) {
    id = normalize_pci_bus_id(std::move(id));
    for (char& ch : id) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return id;
  };
  for (size_t i = 0; i < n; ++i) {
    const GpuInfo* g = find_gpu(devs[i]);
    if (!g) continue;
    self_pci[i] = canon_pci(g->pci_bus_id);
    sysfs_pci_ancestors(g->pci_bus_id, rc_ids[i], sw_ids[i]);
    if (have_nvml && nvml.by_pci && !g->pci_bus_id.empty()) {
      nvmlDevice_t h = nullptr;
      if (nvml.by_pci(g->pci_bus_id.c_str(), &h) == 0) handles[i] = h;
      if (handles[i] && nvml.nvlink_state) {
        int lanes = 0;
        for (unsigned link = 0; link < 18; ++link) {
          int active = 0;
          if (nvml.nvlink_state(handles[i], link, &active) == 0 && active != 0) {
            ++lanes;
            if (nvml.nvlink_remote_pci) {
              NvmlPciInfo rinfo{};
              if (nvml.nvlink_remote_pci(handles[i], link, &rinfo) == 0) {
                rinfo.bus_id[sizeof(rinfo.bus_id) - 1] = '\0';
                rinfo.bus_id_legacy[sizeof(rinfo.bus_id_legacy) - 1] = '\0';
                std::string rbus = rinfo.bus_id[0] ? std::string(rinfo.bus_id)
                                                   : std::string(rinfo.bus_id_legacy);
                if (rbus.empty() && (rinfo.domain || rinfo.bus || rinfo.device)) {
                  char buf[32];
                  std::snprintf(buf, sizeof buf, "%04x:%02x:%02x.0", rinfo.domain, rinfo.bus, rinfo.device);
                  rbus = buf;
                }
                rbus = canon_pci(std::move(rbus));
                if (!rbus.empty()) nvlink_peers[i].insert(std::move(rbus));
              }
            }
          }
        }
        nvlink_lanes[i] = lanes;
        if (lanes > 0) out.has_nvlink[i] = true;
      }
    }
  }

  auto direct_nvlink_pair = [&](size_t i, size_t j) {
    if (!self_pci[j].empty() && nvlink_peers[i].count(self_pci[j])) return true;
    if (!self_pci[i].empty() && nvlink_peers[j].count(self_pci[i])) return true;
    return false;
  };

  // Pairwise topology among requested devs only (deduplicate physical GPU pairs)
  std::vector<std::vector<bool>> same_switch(n, std::vector<bool>(n, false));
  std::vector<bool> acs_warn(n, false);
  std::vector<PairTopologyInfo> unique_pairs;
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = i + 1; j < n; ++j) {
      PairTopologyInfo p;
      p.dev_a = devs[i];
      p.dev_b = devs[j];
      if (devs[i] == devs[j]) {
        p.topo = PairTopo::Self;
        p.p2p_supported = true;
        p.p2p_atomic_supported = true;
        out.pairs.push_back(p);
        continue;
      }
      bool cached = false;
      for (const auto& up : unique_pairs) {
        if ((up.dev_a == devs[i] && up.dev_b == devs[j]) || (up.dev_a == devs[j] && up.dev_b == devs[i])) {
          p = up;
          p.dev_a = devs[i];
          p.dev_b = devs[j];
          cached = true;
          break;
        }
      }
      if (!cached) {
        int can_ab = 0, can_ba = 0;
        if (cudaDeviceCanAccessPeer(&can_ab, devs[i], devs[j]) == cudaSuccess &&
            cudaDeviceCanAccessPeer(&can_ba, devs[j], devs[i]) == cudaSuccess) {
          p.p2p_supported = (can_ab != 0 && can_ba != 0);
        }
        int atom_ab = 0, atom_ba = 0;
        if (cudaDeviceGetP2PAttribute(&atom_ab, cudaDevP2PAttrNativeAtomicSupported, devs[i], devs[j]) == cudaSuccess &&
            cudaDeviceGetP2PAttribute(&atom_ba, cudaDevP2PAttrNativeAtomicSupported, devs[j], devs[i]) == cudaSuccess) {
          p.p2p_atomic_supported = (atom_ab != 0 && atom_ba != 0);
        }
        measure_p2p_pair_bandwidth(devs[i], devs[j], p.p2p_supported && p.p2p_atomic_supported, p.p2p_uni_gbs, p.p2p_bi_gbs);
        // Require either a direct NVML NVLink peer PCI match or measured NVLink-class P2P bandwidth
        // (>= 40 GB/s bi or >= 28 GB/s uni) so cross-island PCIe P2P between two distinct NVLink
        // islands is never misclassified as an active NVLink pair.
        const bool bw_proves_nvlink = (p.p2p_bi_gbs >= 40.0 || p.p2p_uni_gbs >= 28.0);
        const bool direct_nvl = direct_nvlink_pair(i, j);
        // When NVML cannot open one of the devices (e.g. restricted container), strictly super-PCIe-Gen4-x16 P2P
        // bandwidth (>= 60 GB/s bi or >= 35 GB/s uni) still proves active NVLink (e.g. A100 SXM4 NVLink 3.0).
        const bool nvml_missing_nvl = (!handles[i] || !handles[j]) && (p.p2p_bi_gbs >= 60.0 || p.p2p_uni_gbs >= 35.0);
        p.nvlink_active = p.p2p_supported &&
                          ((out.has_nvlink[i] && out.has_nvlink[j] && (direct_nvl || bw_proves_nvlink)) || nvml_missing_nvl);
        if (nvml_missing_nvl) {
          out.has_nvlink[i] = true;
          out.has_nvlink[j] = true;
        }
        p.nvlink_lanes = p.nvlink_active ? std::min(nvlink_lanes[i], nvlink_lanes[j]) : 0;
        if (p.nvlink_active) {
          p.topo = PairTopo::NvLink;
        } else {
          int anc = -1;
          if (have_nvml && nvml.common_ancestor && handles[i] && handles[j] &&
              nvml.common_ancestor(handles[i], handles[j], &anc) == 0) {
            // NVML topology levels: 0=INTERNAL, 10=SINGLE(PIX), 20=MULTIPLE(PXB), 30=HOSTBRIDGE(PHB), 40=NODE, 50=SYSTEM
            if (anc <= 10) p.topo = PairTopo::Pix;
            else if (anc <= 30) p.topo = PairTopo::Phb;
            else if (anc <= 40) p.topo = PairTopo::Node;
            else p.topo = PairTopo::Sys;
          } else {
            const GpuInfo* ga = find_gpu(devs[i]);
            const GpuInfo* gb = find_gpu(devs[j]);
            if (!sw_ids[i].empty() && sw_ids[i] == sw_ids[j]) p.topo = PairTopo::Pix;
            else if (!rc_ids[i].empty() && rc_ids[i] == rc_ids[j]) p.topo = PairTopo::Phb;
            else if (ga && gb && ga->numa_node >= 0 && ga->numa_node == gb->numa_node) p.topo = PairTopo::Node;
            else p.topo = PairTopo::Sys;
          }
          if (!sw_ids[i].empty() && sw_ids[i] == sw_ids[j]) {
            p.topo = PairTopo::Pix;
            p.switch_id = sw_ids[i];
          }
        }
        unique_pairs.push_back(p);
      }
      out.max_p2p_bi_gbs[i] = std::max(out.max_p2p_bi_gbs[i], p.p2p_bi_gbs);
      out.max_p2p_bi_gbs[j] = std::max(out.max_p2p_bi_gbs[j], p.p2p_bi_gbs);
      if (p.topo == PairTopo::Pix) {
        same_switch[i][j] = same_switch[j][i] = true;
        if (!p.p2p_supported) {
          p.acs_warning = true;
          acs_warn[i] = acs_warn[j] = true;
        }
      }
      out.pairs.push_back(p);
    }
  }
  nvml.close();

  // Also detect shared upstream bottleneck when concurrent H2D sum is significantly lower than solo sum on same NUMA/PHB
  double sum_solo = 0.0, sum_conc = 0.0;
  for (size_t i = 0; i < n; ++i) {
    sum_solo += (i < solo_h2d_gbs.size() ? solo_h2d_gbs[i] : 0.0);
    sum_conc += out.conc_h2d_gbs[i];
  }
  const char* ug = std::getenv("VX_PROBE_UPSTREAM_GROUP");
  const bool global_bottleneck = (ug && *ug && std::atoi(ug) > 0) &&
                                 (sum_solo > 0.0 && sum_conc > 0.0 && sum_conc < 0.82 * sum_solo);
  if (global_bottleneck) {
    for (size_t i = 0; i < n; ++i)
      for (size_t j = i + 1; j < n; ++j) {
        const GpuInfo* ga = find_gpu(devs[i]);
        const GpuInfo* gb = find_gpu(devs[j]);
        if (!ga || !gb || ga->numa_node == gb->numa_node) same_switch[i][j] = same_switch[j][i] = true;
      }
  }

  int next_grp = 0;
  std::vector<bool> visited(n, false);
  for (size_t i = 0; i < n; ++i) {
    if (visited[i]) continue;
    std::vector<size_t> comp{i};
    visited[i] = true;
    for (size_t q = 0; q < comp.size(); ++q) {
      const size_t u = comp[q];
      for (size_t v = 0; v < n; ++v)
        if (!visited[v] && same_switch[u][v]) {
          visited[v] = true;
          comp.push_back(v);
        }
    }
    if (comp.size() >= 2) {
      double grp_conc = 0.0, grp_max_solo = 0.0;
      for (size_t idx : comp) {
        const double s = idx < solo_h2d_gbs.size() ? solo_h2d_gbs[idx] : 0.0;
        grp_max_solo = std::max(grp_max_solo, s);
        grp_conc += out.conc_h2d_gbs[idx] > 0.0 ? out.conc_h2d_gbs[idx] : s;
      }
      const double cap = std::max(grp_max_solo, grp_conc);
      const int grp = next_grp++;
      for (size_t idx : comp) {
        out.upstream_group[idx] = grp;
        out.upstream_cap_gbs[idx] = std::round(cap * 5.0) * 0.2;
      }
    }
  }

  for (size_t i = 0; i < n; ++i) {
    std::string note;
    if (out.has_nvlink[i]) note = "NVLINK";
    else if (out.upstream_group[i] >= 0)
      note = "PIX(plx" + std::to_string(out.upstream_group[i]) + " cap " +
             std::to_string(static_cast<int>(std::round(out.upstream_cap_gbs[i] * 10.0)) / 10) + "." +
             std::to_string(static_cast<int>(std::round(out.upstream_cap_gbs[i] * 10.0)) % 10) + " GB/s)";
    else
      note = "PHB/NODE";
    if (acs_warn[i]) note += "+ACS-warn";
    out.topo_notes[i] = note;
  }
  return out;
}

bool all_pairs_nvlink(const std::vector<int>& devs) {
  const size_t n = devs.size();
  if (n < 2) return false;
  Nvml nvml;
  if (!nvml.load() || !nvml.by_pci || !nvml.nvlink_state || !nvml.nvlink_remote_pci) return false;
  auto canon_pci = [](std::string id) {
    id = normalize_pci_bus_id(std::move(id));
    for (char& ch : id) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return id;
  };
  std::vector<std::string> self_pci(n);
  std::vector<std::set<std::string>> nvlink_peers(n);
  for (size_t i = 0; i < n; ++i) {
    char bus_buf[64] = {};
    if (cudaDeviceGetPCIBusId(bus_buf, sizeof(bus_buf), devs[i]) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    self_pci[i] = canon_pci(bus_buf);
    nvmlDevice_t h = nullptr;
    if (self_pci[i].empty() || nvml.by_pci(bus_buf, &h) != 0 || !h) return false;
    int lanes = 0;
    for (unsigned link = 0; link < 18; ++link) {
      int active = 0;
      if (nvml.nvlink_state(h, link, &active) == 0 && active != 0) {
        ++lanes;
        NvmlPciInfo rinfo{};
        if (nvml.nvlink_remote_pci(h, link, &rinfo) == 0) {
          rinfo.bus_id[sizeof(rinfo.bus_id) - 1] = '\0';
          rinfo.bus_id_legacy[sizeof(rinfo.bus_id_legacy) - 1] = '\0';
          std::string rbus = rinfo.bus_id[0] ? std::string(rinfo.bus_id)
                                             : std::string(rinfo.bus_id_legacy);
          if (rbus.empty() && (rinfo.domain || rinfo.bus || rinfo.device)) {
            char buf[32];
            std::snprintf(buf, sizeof buf, "%04x:%02x:%02x.0", rinfo.domain, rinfo.bus, rinfo.device);
            rbus = buf;
          }
          rbus = canon_pci(std::move(rbus));
          if (!rbus.empty()) nvlink_peers[i].insert(std::move(rbus));
        }
      }
    }
    if (lanes == 0) return false;
  }
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = i + 1; j < n; ++j) {
      const int da = devs[i], db = devs[j];
      if (da == db) continue;
      int ok_ab = 0, ok_ba = 0, nat_ab = 0, nat_ba = 0;
      if (cudaDeviceCanAccessPeer(&ok_ab, da, db) != cudaSuccess || !ok_ab ||
          cudaDeviceCanAccessPeer(&ok_ba, db, da) != cudaSuccess || !ok_ba ||
          cudaDeviceGetP2PAttribute(&nat_ab, cudaDevP2PAttrNativeAtomicSupported, da, db) != cudaSuccess || !nat_ab ||
          cudaDeviceGetP2PAttribute(&nat_ba, cudaDevP2PAttrNativeAtomicSupported, db, da) != cudaSuccess || !nat_ba) {
        (void)cudaGetLastError();
        return false;
      }
      const bool direct_nvl =
          nvlink_peers[i].count(self_pci[j]) != 0 || nvlink_peers[j].count(self_pci[i]) != 0;
      if (!direct_nvl) return false;
    }
  }
  return true;
}

}  // namespace vx::probe
