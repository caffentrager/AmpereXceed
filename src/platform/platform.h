#pragma once
// The platform layer: everything that differs between Linux and Windows lives behind this header
// (file mapping, topology, memory limits, thread placement, storage kind). The rest of the engine
// never calls an OS API directly. Every value here is read from the running machine; nothing is
// assumed about the box it was developed on.
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vx::platform {

inline std::filesystem::path utf8_path(std::string_view s) {
  return std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}
inline std::string path_to_utf8(const std::filesystem::path& p) {
  const auto u8 = p.u8string();
  return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}
// Reads an environment variable as UTF-8 (via GetEnvironmentVariableW on Windows). Returns std::nullopt when unset.
std::optional<std::string> env_utf8(const char* name);
// Sets an environment variable from UTF-8 key/value (via _wputenv_s on Windows, setenv on POSIX).
bool set_env_utf8(std::string_view name, std::string_view value);

// ---- file mapping ------------------------------------------------------------------------------
class MappedFile {
 public:
  MappedFile() = default;
  explicit MappedFile(const std::filesystem::path& p);  // read-only; throws vx::Error
  ~MappedFile();
  MappedFile(MappedFile&& o) noexcept;
  MappedFile& operator=(MappedFile&& o) noexcept;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  const uint8_t* data() const { return data_; }
  uint64_t size() const { return size_; }
  // Releases the pages this mapping holds (what was read through it at load; pages read again come back).
  // Linux: madvise(DONTNEED) on the mapping; with `whole_file` also posix_fadvise(DONTNEED), which drops the file's
  // clean pages from the page cache for every process (other engines reading the same file then read the SSD again).
  // Windows: no-op.
  void drop_cache(bool whole_file) const;
  void advise_willneed(uint64_t offset, uint64_t length) const;

 private:
  void close();
  std::filesystem::path path_;
  const uint8_t* data_ = nullptr;
  uint64_t size_ = 0;
  uint64_t prefetch_claimed_ = 0;
  mutable std::mutex keep_mu_;
  mutable std::vector<std::pair<uint64_t, uint64_t>> keep_ranges_;
  void* handle_ = nullptr;      // Windows: file mapping handle
  void* file_handle_ = nullptr; // Windows: file handle
};

// ---- direct (unbuffered) reads -----------------------------------------------------------------
// Reads that bypass the OS page cache (Linux O_DIRECT, Windows FILE_FLAG_NO_BUFFERING): what is read this way lives
// where the engine keeps it, inside its RAM budget, not in an unbounded OS page cache. Offsets, lengths and
// buffers must be multiples of align(). Positional reads: several threads may read at once on Linux (Windows serialises
// synchronous reads on a single handle).
class DirectFile {
 public:
  DirectFile() = default;
  explicit DirectFile(const std::filesystem::path& p);  // throws vx::Error
  ~DirectFile();
  DirectFile(DirectFile&& o) noexcept;
  DirectFile& operator=(DirectFile&& o) noexcept;
  DirectFile(const DirectFile&) = delete;
  DirectFile& operator=(const DirectFile&) = delete;

  static constexpr uint64_t align() { return 4096; }  // the largest logical sector size accepted
  uint64_t size() const { return size_; }
  bool is_open() const { return fd_ != -1; }
  // reads up to `len` bytes at `off` into `buf` (all multiples of align()); returns the bytes read (less at the end of
  // the file); throws vx::Error on an I/O error
  uint64_t read(uint64_t off, uint64_t len, void* buf) const;

 private:
  void close();
  intptr_t fd_ = -1;  // Linux file descriptor / Windows HANDLE
  uint64_t size_ = 0;
};
void* aligned_bytes(uint64_t bytes, uint64_t alignment);  // zeroed; freed with free_aligned_bytes; throws on failure
void free_aligned_bytes(void* p);

// ---- CPU ---------------------------------------------------------------------------------------
enum class CoreKind { Unknown, Performance, Efficiency };

struct LogicalCpu {
  int id = -1;          // the OS's logical processor number (Linux cpu N; Windows group*64+bit)
  int core = -1;        // physical core id, unique across packages
  int package = -1;
  int numa_node = -1;
  CoreKind kind = CoreKind::Unknown;  // Performance / Efficiency on hybrid CPUs, Unknown elsewhere
  int windows_group = 0;
};

struct IsaFlags {
  bool sse42 = false, avx = false, avx2 = false, fma = false, f16c = false, avxvnni = false;
  bool avx512f = false, avx512bw = false, avx512vl = false, avx512dq = false, avx512vnni = false, avx512bf16 = false;
  bool neon = false, arm_dotprod = false;
};

struct CpuInfo {
  std::string vendor, model;
  std::vector<LogicalCpu> cpus;
  int physical_cores = 0;
  int packages = 0;
  bool hybrid = false;
  IsaFlags isa;
};

CpuInfo cpu_info();
IsaFlags isa_flags();  // cpuid of the calling thread's CPU

// ---- memory ------------------------------------------------------------------------------------
struct NumaNode {
  int id = 0;
  std::vector<int> cpus;  // logical cpu ids
  uint64_t mem_total = 0, mem_free = 0;
};

struct MemoryInfo {
  uint64_t total = 0;          // physical RAM
  uint64_t available = 0;      // what the OS says can be used now without swapping
  uint64_t commit_limit = 0;   // Windows: commit limit (pinned memory counts against it); Linux: 0
  uint64_t commit_avail = 0;   // Windows: remaining commit headroom (ullAvailPageFile); Linux: 0
  uint64_t page_size = 0;
  std::vector<NumaNode> nodes; // at least one node, even on a machine without NUMA
};

MemoryInfo memory_info();

// This process's resident memory (used to monitor RSS against configured RAM budgets). Linux: /proc/self/status; Windows:
// working set (anon / file split not available: rss_anon = rss, rss_file = 0).
struct ProcessMemory {
  uint64_t rss = 0, rss_anon = 0, rss_file = 0, locked = 0;
};
ProcessMemory process_memory();

// ---- storage -----------------------------------------------------------------------------------
enum class StorageKind { Unknown, NVMe, SataSsd, Hdd, Network, Other };

struct StorageInfo {
  std::string device;  // e.g. "nvme0n1", "sdb", "PhysicalDrive1"
  StorageKind kind = StorageKind::Unknown;
};

StorageInfo storage_for(const std::filesystem::path& p);
const char* storage_kind_name(StorageKind k);

// ---- threads / time / OS -----------------------------------------------------------------------
bool pin_current_thread(const LogicalCpu& cpu);  // false if the OS refused
std::vector<int> allowed_cpu_ids();              // logical CPU IDs permitted by the current process affinity mask
uint64_t now_ns();
std::string os_name();      // "Linux 6.8.0-147-generic", "Windows 10.0.19045"
std::string hostname();
std::filesystem::path cache_dir();  // per-user cache folder for probe results
std::filesystem::path executable_dir();  // directory containing the running executable (empty on failure)
// When VX_CUDA_EAGER_LOAD=1 is set (and CUDA_MODULE_LOADING is unset), sets CUDA_MODULE_LOADING=EAGER before any CUDA
// context is created (so lazy module loading cannot fail with OOM after the expert cache fills VRAM; adapted from Strata
// generate.cpp, MIT); always warns if CUDA_LAUNCH_BLOCKING=1 is set.
void ensure_cuda_runtime_env();
const char* build_id() noexcept;

}  // namespace vx::platform
