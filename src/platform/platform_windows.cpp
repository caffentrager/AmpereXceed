// Windows back end of the platform layer: processor groups, EfficiencyClass for hybrid CPUs,
// commit limit (pinned memory counts against it), storage bus type via IOCTL.
#if defined(_WIN32)

#include <windows.h>
#include <winioctl.h>
#include <psapi.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <vector>

#include "core/error.h"
#include "platform/platform_internal.h"

namespace fs = std::filesystem;

namespace vx::platform {
namespace {

std::vector<uint8_t> processor_info(LOGICAL_PROCESSOR_RELATIONSHIP rel) {
  DWORD len = 0;
  GetLogicalProcessorInformationEx(rel, nullptr, &len);
  std::vector<uint8_t> buf(len);
  if (!GetLogicalProcessorInformationEx(rel, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len))
    buf.clear();
  return buf;
}

template <class F>
void for_each_info(const std::vector<uint8_t>& buf, F&& f) {
  size_t off = 0;
  while (off < buf.size()) {
    auto* p = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
    f(*p);
    off += p->Size;
  }
}

template <class F>
void for_each_bit(const GROUP_AFFINITY& g, F&& f) {
  for (int b = 0; b < 64; ++b)
    if (g.Mask & (KAFFINITY(1) << b)) f(static_cast<int>(g.Group) * 64 + b, static_cast<int>(g.Group));
}

}  // namespace

// ---- MappedFile --------------------------------------------------------------------------------
MappedFile::MappedFile(const fs::path& p) : path_(p) {
  HANDLE f = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         (!std::getenv("VX_MMAP_PREFETCH") || !*std::getenv("VX_MMAP_PREFETCH") ||
                          std::atoi(std::getenv("VX_MMAP_PREFETCH")) != 0)
                             ? FILE_FLAG_SEQUENTIAL_SCAN
                             : FILE_ATTRIBUTE_NORMAL,
                         nullptr);
  if (f == INVALID_HANDLE_VALUE) fail("cannot open {}", p.string());
  LARGE_INTEGER sz{};
  if (!GetFileSizeEx(f, &sz)) {
    CloseHandle(f);
    fail("cannot stat {}", p.string());
  }
  size_ = static_cast<uint64_t>(sz.QuadPart);
  file_handle_ = f;
  if (size_ > 0) {
    HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) {
      close();
      fail("cannot map {}", p.string());
    }
    handle_ = m;
    data_ = static_cast<const uint8_t*>(MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0));
    if (!data_) {
      close();
      fail("cannot map a view of {}", p.string());
    }
  }
}

void MappedFile::close() {
  if (data_) UnmapViewOfFile(data_);
  if (handle_) CloseHandle(static_cast<HANDLE>(handle_));
  if (file_handle_) CloseHandle(static_cast<HANDLE>(file_handle_));
  data_ = nullptr;
  handle_ = file_handle_ = nullptr;
  size_ = 0;
}

MappedFile::~MappedFile() { close(); }
MappedFile::MappedFile(MappedFile&& o) noexcept { *this = std::move(o); }
MappedFile& MappedFile::operator=(MappedFile&& o) noexcept {
  if (this != &o) {
    std::scoped_lock lk(keep_mu_, o.keep_mu_);
    close();
    data_ = o.data_;
    size_ = o.size_;
    prefetch_claimed_ = o.prefetch_claimed_;
    handle_ = o.handle_;
    file_handle_ = o.file_handle_;
    path_ = std::move(o.path_);
    keep_ranges_ = std::move(o.keep_ranges_);
    o.data_ = nullptr;
    o.size_ = 0;
    o.prefetch_claimed_ = 0;
    o.handle_ = o.file_handle_ = nullptr;
  }
  return *this;
}

void MappedFile::drop_cache(bool whole_file) const {
  if (!data_ || size_ == 0) return;
  // Calling VirtualUnlock on an unlocked MapViewOfFile range removes ONLY those mapped file pages
  // from this process's working set (moving clean GGUF pages to the Windows Standby List and immediately
  // restoring GlobalMemoryStatusEx().ullAvailPhys) without touching VirtualAlloc/PinnedArena pools.
  auto unlock_span = [&](uint64_t beg, uint64_t end) {
    constexpr uint64_t kChunk = 64ull << 20;
    uint64_t off = beg;
    while (off < end) {
      const uint64_t ln = std::min<uint64_t>(kChunk, end - off);
      (void)VirtualUnlock(const_cast<uint8_t*>(data_ + off), static_cast<SIZE_T>(ln));
      off += ln;
    }
  };
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  if (!whole_file) {
    std::lock_guard<std::mutex> lk(keep_mu_);
    ranges = keep_ranges_;
  }
  if (whole_file || ranges.empty()) {
    unlock_span(0, size_);
    return;
  }
  std::sort(ranges.begin(), ranges.end());
  uint64_t cur = 0;
  for (const auto& [b, e] : ranges) {
    if (b > cur) unlock_span(cur, b);
    cur = std::max(cur, e);
  }
  if (cur < size_) unlock_span(cur, size_);
}
void MappedFile::advise_willneed(uint64_t offset, uint64_t length) const {
  if (!data_ || offset >= size_ || length == 0) return;
  constexpr uint64_t kPage = 4096;
  const uint64_t clamped_len = std::min(length, size_ - offset);
  const uint64_t end_raw = offset + clamped_len;
  const uint64_t b = offset & ~(kPage - 1);
  const uint64_t e = (end_raw > size_ - (kPage - 1)) ? size_ : std::min(size_, (end_raw + kPage - 1) & ~(kPage - 1));
  if (e > b) {
    std::lock_guard<std::mutex> lk(keep_mu_);
    keep_ranges_.emplace_back(b, e);
  }
}

ProcessMemory process_memory() {
  ProcessMemory m;
  PROCESS_MEMORY_COUNTERS pmc{};
  if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) m.rss = m.rss_anon = pmc.WorkingSetSize;
  return m;
}

// ---- direct reads --------------------------------------------------------------------------------
DirectFile::DirectFile(const fs::path& p) {
  HANDLE f = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
  if (f == INVALID_HANDLE_VALUE) fail("cannot open {} for direct I/O", p.string());
  LARGE_INTEGER sz{};
  if (!GetFileSizeEx(f, &sz)) {
    CloseHandle(f);
    fail("cannot stat {}", p.string());
  }
  fd_ = reinterpret_cast<intptr_t>(f);
  size_ = static_cast<uint64_t>(sz.QuadPart);
}
void DirectFile::close() {
  if (fd_ != -1) CloseHandle(reinterpret_cast<HANDLE>(fd_));
  fd_ = -1;
  size_ = 0;
}
DirectFile::~DirectFile() { close(); }
DirectFile::DirectFile(DirectFile&& o) noexcept { *this = std::move(o); }
DirectFile& DirectFile::operator=(DirectFile&& o) noexcept {
  if (this != &o) {
    close();
    fd_ = o.fd_;
    size_ = o.size_;
    o.fd_ = -1;
    o.size_ = 0;
  }
  return *this;
}
uint64_t DirectFile::read(uint64_t off, uint64_t len, void* buf) const {
  uint64_t done = 0;
  while (done < len) {
    OVERLAPPED ov{};
    const uint64_t at = off + done;
    ov.Offset = static_cast<DWORD>(at & 0xffffffffu);
    ov.OffsetHigh = static_cast<DWORD>(at >> 32);
    DWORD got = 0;
    const DWORD want = static_cast<DWORD>(std::min<uint64_t>(len - done, 1u << 30));
    if (!ReadFile(reinterpret_cast<HANDLE>(fd_), static_cast<uint8_t*>(buf) + done, want, &got, &ov)) {
      if (GetLastError() == ERROR_HANDLE_EOF) break;
      fail("direct read of {} bytes at {} failed (error {})", len, off, GetLastError());
    }
    done += got;
    if (got < want) break;  // short read = end of file (the next offset would be unaligned)
  }
  return done;
}
void* aligned_bytes(uint64_t bytes, uint64_t alignment) {
  void* p = _aligned_malloc(static_cast<size_t>(bytes), static_cast<size_t>(alignment));
  if (!p) fail("cannot allocate {} aligned bytes", bytes);
  std::memset(p, 0, static_cast<size_t>(bytes));
  return p;
}
void free_aligned_bytes(void* p) { _aligned_free(p); }

// ---- CPU ---------------------------------------------------------------------------------------
CpuInfo cpu_info() {
  CpuInfo ci;
  cpu_vendor_model(ci.vendor, ci.model);
  ci.isa = isa_flags();

  std::map<int, int> node_of;
  for_each_info(processor_info(RelationNumaNode), [&](const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX& e) {
    const WORD n_grp = e.NumaNode.GroupCount > 0 ? e.NumaNode.GroupCount : 1;
    for (WORD g = 0; g < n_grp; ++g) {
      const GROUP_AFFINITY& gm = (e.NumaNode.GroupCount > 1) ? e.NumaNode.GroupMasks[g] : e.NumaNode.GroupMask;
      for_each_bit(gm, [&](int id, int) { node_of[id] = static_cast<int>(e.NumaNode.NodeNumber); });
    }
  });
  std::map<int, int> package_of;
  int pkg = 0;
  for_each_info(processor_info(RelationProcessorPackage), [&](const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX& e) {
    for (WORD g = 0; g < e.Processor.GroupCount; ++g)
      for_each_bit(e.Processor.GroupMask[g], [&](int id, int) { package_of[id] = pkg; });
    ++pkg;
  });
  ci.packages = pkg;

  std::set<BYTE> classes;
  int core = 0;
  std::vector<std::pair<LogicalCpu, BYTE>> tmp;
  for_each_info(processor_info(RelationProcessorCore), [&](const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX& e) {
    classes.insert(e.Processor.EfficiencyClass);
    for (WORD g = 0; g < e.Processor.GroupCount; ++g)
      for_each_bit(e.Processor.GroupMask[g], [&](int id, int group) {
        LogicalCpu c;
        c.id = id;
        c.core = core;
        c.package = package_of.count(id) ? package_of[id] : 0;
        int n_node = -1;
        if (node_of.count(id)) {
          n_node = node_of[id];
        } else {
          PROCESSOR_NUMBER pn{};
          pn.Group = static_cast<WORD>(group);
          pn.Number = static_cast<BYTE>(id % 64);
          USHORT node_num = 0;
          if (GetNumaProcessorNodeEx(&pn, &node_num)) n_node = static_cast<int>(node_num);
        }
        c.numa_node = n_node >= 0 ? n_node : 0;
        c.windows_group = group;
        tmp.push_back({c, e.Processor.EfficiencyClass});
      });
    ++core;
  });
  ci.physical_cores = core;
  // On AuthenticAMD (Zen4c/Zen5c Strix Halo / Bergamo / Turin dense or dual-CCD X3D), EfficiencyClass > 0
  // marks dense or frequency-tier Zen cores that still have full AVX2/AVX-512 ISA, NOT slow Atom E-cores.
  const char* drop_amd_env = std::getenv("VX_DROP_AMD_DENSE_CORES");
  const bool drop_amd_dense = drop_amd_env && *drop_amd_env && std::atoi(drop_amd_env) != 0;
  const bool allow_hybrid_split = (ci.vendor != "AuthenticAMD") || drop_amd_dense;
  ci.hybrid = allow_hybrid_split && (classes.size() > 1);
  const BYTE top = classes.empty() ? 0 : *classes.rbegin();  // higher EfficiencyClass = faster core
  for (auto& [c, cls] : tmp) {
    if (ci.hybrid) c.kind = (cls == top) ? CoreKind::Performance : CoreKind::Efficiency;
    else if (ci.vendor == "AuthenticAMD" && !classes.empty()) c.kind = CoreKind::Performance;
    ci.cpus.push_back(c);
  }
  return ci;
}

// ---- memory ------------------------------------------------------------------------------------
MemoryInfo memory_info() {
  MemoryInfo mi;
  MEMORYSTATUSEX ms{};
  ms.dwLength = sizeof ms;
  GlobalMemoryStatusEx(&ms);
  mi.total = ms.ullTotalPhys;
  mi.available = ms.ullAvailPhys;
  mi.commit_limit = ms.ullTotalPageFile;  // the commit limit: RAM + page file
  mi.commit_avail = ms.ullAvailPageFile;  // remaining commit headroom (pinned/VirtualAlloc count against this)
  SYSTEM_INFO si{};
  GetSystemInfo(&si);
  mi.page_size = si.dwPageSize;

  ULONG highest = 0;
  GetNumaHighestNodeNumber(&highest);
  const CpuInfo ci = cpu_info();
  for (ULONG n = 0; n <= highest; ++n) {
    NumaNode node;
    node.id = static_cast<int>(n);
    for (const auto& c : ci.cpus)
      if (c.numa_node == node.id) node.cpus.push_back(c.id);
    ULONGLONG avail = 0;
    if (GetNumaAvailableMemoryNodeEx(static_cast<USHORT>(n), &avail)) node.mem_free = avail;
    if (highest == 0) node.mem_total = mi.total;  // per-node totals are not exposed; known only for one node
    if (!node.cpus.empty() || node.mem_free) mi.nodes.push_back(node);
  }
  if (mi.nodes.empty()) {
    NumaNode node;
    for (const auto& c : ci.cpus) node.cpus.push_back(c.id);
    node.mem_total = mi.total;
    node.mem_free = mi.available;
    mi.nodes.push_back(node);
  }
  return mi;
}

// ---- storage -----------------------------------------------------------------------------------
StorageInfo storage_for(const fs::path& p) {
  StorageInfo si;
  std::error_code ec;
  const fs::path abs_p = fs::absolute(p, ec);
  if (ec) return si;
  wchar_t vol[MAX_PATH] = {};
  if (!GetVolumePathNameW(abs_p.c_str(), vol, MAX_PATH)) return si;
  std::wstring v = vol;  // "D:\"
  if (v.size() < 2 || v[1] != L':') {
    si.kind = StorageKind::Network;
    return si;
  }
  const std::wstring dev = L"\\\\.\\" + v.substr(0, 2);
  HANDLE h = CreateFileW(dev.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
  if (h == INVALID_HANDLE_VALUE) return si;

  STORAGE_DEVICE_NUMBER num{};
  DWORD got = 0;
  if (DeviceIoControl(h, IOCTL_STORAGE_GET_DEVICE_NUMBER, nullptr, 0, &num, sizeof num, &got, nullptr) &&
      got >= sizeof(STORAGE_DEVICE_NUMBER))
    si.device = "PhysicalDrive" + std::to_string(num.DeviceNumber);

  STORAGE_PROPERTY_QUERY q{};
  q.PropertyId = StorageDeviceProperty;
  q.QueryType = PropertyStandardQuery;
  alignas(8) uint8_t buf[1024] = {};
  STORAGE_BUS_TYPE bus = BusTypeUnknown;
  if (DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof q, buf, sizeof buf, &got, nullptr) &&
      got >= sizeof(STORAGE_DEVICE_DESCRIPTOR))
    bus = reinterpret_cast<STORAGE_DEVICE_DESCRIPTOR*>(buf)->BusType;

  q.PropertyId = StorageDeviceSeekPenaltyProperty;
  DEVICE_SEEK_PENALTY_DESCRIPTOR seek{};
  const bool have_seek =
      DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof q, &seek, sizeof seek, &got, nullptr) &&
      got >= sizeof(DEVICE_SEEK_PENALTY_DESCRIPTOR);
  CloseHandle(h);

  if (bus == BusTypeNvme) si.kind = StorageKind::NVMe;
  else if (have_seek && seek.IncursSeekPenalty) si.kind = StorageKind::Hdd;
  else if (bus == BusTypeSata || bus == BusTypeSas || bus == BusTypeAta || (have_seek && !seek.IncursSeekPenalty))
    si.kind = StorageKind::SataSsd;
  else if (have_seek) si.kind = StorageKind::Other;
  return si;
}

// ---- threads / OS ------------------------------------------------------------------------------
bool pin_current_thread(const LogicalCpu& cpu) {
  static const bool init_power = [] {
    if (const char* ps = std::getenv("VX_WIN_PREVENT_SLEEP"); ps && *ps && std::atoi(ps) != 0) {
      SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED);
    }
    if (const char* hp = std::getenv("VX_WIN_HIGH_PRIORITY"); hp && *hp && std::atoi(hp) != 0) {
      SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    }
    PROCESS_POWER_THROTTLING_STATE ppts{};
    ppts.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    ppts.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    ppts.StateMask = 0;
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &ppts, sizeof(ppts));
    return true;
  }();
  (void)init_power;
  THREAD_POWER_THROTTLING_STATE tpts{};
  tpts.Version = THREAD_POWER_THROTTLING_CURRENT_VERSION;
  tpts.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
  tpts.StateMask = 0;
  SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &tpts, sizeof(tpts));
  constexpr int kBits = static_cast<int>(sizeof(KAFFINITY) * 8);
  if (cpu.id < 0 || cpu.id / kBits > 0xFFFF) return false;
  GROUP_AFFINITY ga{};
  ga.Group = static_cast<WORD>(cpu.id / kBits);
  ga.Mask = KAFFINITY(1) << (cpu.id % kBits);
  return SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr) != 0;
}

std::vector<int> allowed_cpu_ids() {
  std::vector<int> out;
  const CpuInfo ci = cpu_info();
  USHORT grp_cnt = 16;
  USHORT grps[16] = {};
  const BOOL have_grps = GetProcessGroupAffinity(GetCurrentProcess(), &grp_cnt, grps);
  DWORD_PTR proc_mask = 0, sys_mask = 0;
  const BOOL have_mask = GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask);
  if ((!have_grps || grp_cnt == 1) && have_mask && proc_mask != 0) {
    const int grp = (have_grps && grp_cnt == 1) ? static_cast<int>(grps[0]) : 0;
    for (const auto& c : ci.cpus) {
      if (c.windows_group != grp) continue;
      const int bit = c.id % 64;
      if (bit >= 0 && bit < 64 && (proc_mask & (DWORD_PTR(1) << bit))) out.push_back(c.id);
    }
    if (!out.empty()) return out;
  } else if (have_grps && grp_cnt > 1) {
    std::set<int> gset;
    for (USHORT i = 0; i < grp_cnt; ++i) gset.insert(static_cast<int>(grps[i]));
    for (const auto& c : ci.cpus) {
      if (gset.count(c.windows_group)) out.push_back(c.id);
    }
    if (!out.empty()) return out;
  }
  for (const auto& c : ci.cpus) out.push_back(c.id);
  return out;
}

std::string os_name() {
  using RtlGetVersionFn = LONG(WINAPI*)(PRTL_OSVERSIONINFOW);
  RTL_OSVERSIONINFOW v{};
  v.dwOSVersionInfoSize = sizeof v;
  if (HMODULE nt = GetModuleHandleW(L"ntdll.dll"))
    if (auto fn = reinterpret_cast<RtlGetVersionFn>(GetProcAddress(nt, "RtlGetVersion"))) fn(&v);
  return "Windows " + std::to_string(v.dwMajorVersion) + "." + std::to_string(v.dwMinorVersion) + "." +
         std::to_string(v.dwBuildNumber);
}

std::string hostname() {
  char b[MAX_COMPUTERNAME_LENGTH + 1] = {};
  DWORD n = sizeof b;
  GetComputerNameA(b, &n);
  return b;
}

fs::path cache_dir() {
  if (const char* a = std::getenv("LOCALAPPDATA"); a && *a) return fs::path(a) / "voltaxceed";
  if (const char* u = std::getenv("USERPROFILE"); u && *u) return fs::path(u) / ".cache" / "voltaxceed";
  return fs::temp_directory_path() / "voltaxceed";
}

fs::path executable_dir() {
  std::wstring buf(MAX_PATH, L'\0');
  for (;;) {
    const DWORD n = ::GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n == 0) return {};
    if (n < buf.size() - 1) {
      buf.resize(n);
      return fs::path(buf).parent_path();
    }
    if (buf.size() >= 32768) return {};
    buf.resize(buf.size() * 2);
  }
}

}  // namespace vx::platform

#endif  // _WIN32
