// Linux back end of the platform layer: sysfs / procfs for topology, mmap for files.
#if defined(__linux__)

#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/utsname.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <thread>

#include "core/error.h"
#include "platform/platform_internal.h"

namespace fs = std::filesystem;

namespace vx::platform {
namespace {

std::string read_text(const fs::path& p) {
  std::ifstream f(p);
  if (!f) return {};
  std::stringstream ss;
  ss << f.rdbuf();
  std::string s = ss.str();
  while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
  return s;
}

int read_int(const fs::path& p, int dflt = -1) {
  const std::string s = read_text(p);
  if (s.empty()) return dflt;
  return std::atoi(s.c_str());
}

// "0-7,64-71" -> {0..7, 64..71}
std::vector<int> parse_cpulist(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string part;
  while (std::getline(ss, part, ',')) {
    if (part.empty()) continue;
    const auto dash = part.find('-');
    if (dash == std::string::npos) {
      out.push_back(std::atoi(part.c_str()));
    } else {
      const int a = std::atoi(part.substr(0, dash).c_str()), b = std::atoi(part.substr(dash + 1).c_str());
      for (int i = a; i <= b; ++i) out.push_back(i);
    }
  }
  return out;
}

uint64_t meminfo_kb(const std::string& text, const std::string& key) {
  const auto pos = text.find(key);
  if (pos == std::string::npos) return 0;
  return std::strtoull(text.c_str() + pos + key.size(), nullptr, 10);
}

std::atomic<uint64_t> g_prefetch_claimed{0};

}  // namespace

// ---- MappedFile --------------------------------------------------------------------------------
MappedFile::MappedFile(const fs::path& p) : path_(p) {
  struct FdGuard {
    int fd = -1;
    ~FdGuard() { if (fd >= 0) ::close(fd); }
    int release() { int r = fd; fd = -1; return r; }
  };
  FdGuard fd_guard{::open(p.c_str(), O_RDONLY | O_CLOEXEC)};
  const int fd = fd_guard.fd;
  if (fd < 0) fail("cannot open {}", p.string());
  struct stat st {};
  if (::fstat(fd, &st) != 0) fail("cannot stat {}", p.string());
  size_ = static_cast<uint64_t>(st.st_size);
  if (size_ > 0) {
    void* m = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) fail("cannot map {}", p.string());
    data_ = static_cast<const uint8_t*>(m);
    struct MapRollback {
      MappedFile* self;
      bool armed = true;
      ~MapRollback() { if (armed) self->close(); }
    } rollback{this};
    const char* pf_env = std::getenv("VX_MMAP_PREFETCH");
    const int pf_mode = (pf_env && *pf_env) ? std::atoi(pf_env) : 1;
    if (pf_mode != 0 && size_ >= (64ull << 20)) {
      ::madvise(m, size_, MADV_SEQUENTIAL);
      (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
      uint64_t avail = 0;
      try { avail = memory_info().available; } catch (...) { avail = 0; }
      constexpr uint64_t kHeadroom = 8ull << 30;
      uint64_t pf_len = 0;
      if (pf_mode >= 2) {
        pf_len = size_;
      } else if (avail > kHeadroom) {
        const uint64_t budget = avail - kHeadroom;
        uint64_t prev = g_prefetch_claimed.load(std::memory_order_relaxed);
        while (prev < budget) {
          const uint64_t take = std::min(size_, budget - prev);
          if (g_prefetch_claimed.compare_exchange_weak(prev, prev + take, std::memory_order_relaxed)) {
            pf_len = take;
            prefetch_claimed_ = take;
            break;
          }
        }
      }
      if (pf_len > 0) {
        constexpr uint64_t kInlineBytes = 256ull << 20;
        const uint64_t first = std::min(pf_len, kInlineBytes);
        (void)::posix_fadvise(fd, 0, static_cast<off_t>(first), POSIX_FADV_WILLNEED);
        if (pf_len > first) {
          FdGuard dfd_guard{::dup(fd)};
          if (dfd_guard.fd >= 0) {
            (void)::fcntl(dfd_guard.fd, F_SETFD, FD_CLOEXEC);
            const uint64_t total_pf = pf_len;
            try {
              const int dfd = dfd_guard.fd;
              std::thread t([dfd, first, total_pf]() {
                constexpr uint64_t kChunk = 256ull << 20;
                for (uint64_t off = first; off < total_pf; off += kChunk) {
                  const uint64_t n = std::min(kChunk, total_pf - off);
                  (void)::posix_fadvise(dfd, static_cast<off_t>(off), static_cast<off_t>(n), POSIX_FADV_WILLNEED);
                }
                ::close(dfd);
              });
              dfd_guard.release();
              t.detach();
            } catch (...) {
              // Best-effort prefetch: dfd_guard closes dfd cleanly; fall back to inline advise.
              (void)::posix_fadvise(fd, static_cast<off_t>(first), static_cast<off_t>(pf_len - first), POSIX_FADV_WILLNEED);
            }
          } else {
            (void)::posix_fadvise(fd, static_cast<off_t>(first), static_cast<off_t>(pf_len - first), POSIX_FADV_WILLNEED);
          }
        }
      }
    }
    rollback.armed = false;
  }
}

void MappedFile::close() {
  if (prefetch_claimed_ > 0) {
    const uint64_t drop = prefetch_claimed_;
    prefetch_claimed_ = 0;
    uint64_t prev = g_prefetch_claimed.load(std::memory_order_relaxed);
    while (prev > 0) {
      const uint64_t next = (prev > drop) ? (prev - drop) : 0;
      if (g_prefetch_claimed.compare_exchange_weak(prev, next, std::memory_order_relaxed)) break;
    }
  }
  if (data_) {
    ::munmap(const_cast<uint8_t*>(data_), size_);
  }
  data_ = nullptr;
  size_ = 0;
}

MappedFile::~MappedFile() { close(); }
void MappedFile::drop_cache(bool whole_file) const {
  if (!data_ || size_ == 0) return;
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  if (!whole_file) {
    std::lock_guard<std::mutex> lk(keep_mu_);
    ranges = keep_ranges_;
  }
  if (whole_file || ranges.empty()) {
    ::madvise(const_cast<uint8_t*>(data_), size_, MADV_DONTNEED);
    if (!whole_file) return;
    const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
    return;
  }
  std::sort(ranges.begin(), ranges.end());
  uint64_t cur = 0;
  for (const auto& [b, e] : ranges) {
    if (b > cur) ::madvise(const_cast<uint8_t*>(data_ + cur), b - cur, MADV_DONTNEED);
    cur = std::max(cur, e);
  }
  if (cur < size_) ::madvise(const_cast<uint8_t*>(data_ + cur), size_ - cur, MADV_DONTNEED);
}
void MappedFile::advise_willneed(uint64_t offset, uint64_t length) const {
  if (!data_ || offset >= size_ || length == 0) return;
  constexpr uint64_t kPage = 4096;
  const uint64_t clamped_len = std::min(length, size_ - offset);
  const uint64_t end_raw = offset + clamped_len;
  const uint64_t b = offset & ~(kPage - 1);
  const uint64_t e = (end_raw > size_ - (kPage - 1)) ? size_ : std::min(size_, (end_raw + kPage - 1) & ~(kPage - 1));
  if (e > b) {
    {
      std::lock_guard<std::mutex> lk(keep_mu_);
      keep_ranges_.emplace_back(b, e);
    }
    ::madvise(const_cast<uint8_t*>(data_ + b), e - b, MADV_WILLNEED);
  }
}
MappedFile::MappedFile(MappedFile&& o) noexcept { *this = std::move(o); }
MappedFile& MappedFile::operator=(MappedFile&& o) noexcept {
  if (this != &o) {
    std::scoped_lock lk(keep_mu_, o.keep_mu_);
    close();
    data_ = o.data_;
    size_ = o.size_;
    prefetch_claimed_ = o.prefetch_claimed_;
    path_ = std::move(o.path_);
    keep_ranges_ = std::move(o.keep_ranges_);
    o.data_ = nullptr;
    o.size_ = 0;
    o.prefetch_claimed_ = 0;
  }
  return *this;
}

// ---- direct reads --------------------------------------------------------------------------------
DirectFile::DirectFile(const fs::path& p) {
  int fd = ::open(p.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
  if (fd < 0 && (errno == EINVAL || errno == EOPNOTSUPP)) {
    // Fallback for filesystems that do not support O_DIRECT (e.g., tmpfs, ZFS with default recordsize, overlayfs)
    fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
  }
  if (fd < 0) fail("cannot open {} for direct I/O", p.string());
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    ::close(fd);
    fail("cannot stat {}", p.string());
  }
  fd_ = fd;
  size_ = static_cast<uint64_t>(st.st_size);
}
void DirectFile::close() {
  if (fd_ != -1) ::close(static_cast<int>(fd_));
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
    const uint64_t want = std::min<uint64_t>(len - done, 1ull << 30);
    const ssize_t r = ::pread(static_cast<int>(fd_), static_cast<uint8_t*>(buf) + done, want, static_cast<off_t>(off + done));
    if (r < 0) {
      if (errno == EINTR) continue;
      fail("direct read of {} bytes at {} failed (errno {})", len, off, errno);
    }
    if (r == 0) break;  // EOF
    done += static_cast<uint64_t>(r);
    if ((done % align()) != 0) break;  // short read at EOF (next offset would be unaligned for O_DIRECT)
  }
  return done;
}
void* aligned_bytes(uint64_t bytes, uint64_t alignment) {
  void* p = nullptr;
  if (::posix_memalign(&p, alignment, bytes) != 0 || !p) fail("cannot allocate {} aligned bytes", bytes);
  std::memset(p, 0, bytes);
  return p;
}
void free_aligned_bytes(void* p) { std::free(p); }

ProcessMemory process_memory() {
  ProcessMemory m;
  std::ifstream f("/proc/self/status");
  std::string line;
  auto kb = [](const std::string& l) { return std::strtoull(l.c_str() + l.find(':') + 1, nullptr, 10) * 1024ull; };
  while (std::getline(f, line)) {
    if (line.rfind("VmRSS:", 0) == 0) m.rss = kb(line);
    else if (line.rfind("RssAnon:", 0) == 0) m.rss_anon = kb(line);
    else if (line.rfind("RssFile:", 0) == 0) m.rss_file = kb(line);
    else if (line.rfind("VmLck:", 0) == 0) m.locked = kb(line);
  }
  return m;
}

// ---- CPU ---------------------------------------------------------------------------------------
namespace {

CpuInfo probe_cpu_info_once() {
  CpuInfo ci;
  cpu_vendor_model(ci.vendor, ci.model);
  ci.isa = isa_flags();

  const fs::path base = "/sys/devices/system/cpu";
  const std::vector<int> online = parse_cpulist(read_text(base / "online"));
#if defined(__x86_64__) || defined(__i386__)
  // On x86_64, ONLY GenuineIntel hybrid parts have Efficiency (Intel Atom) cores.
  // Never use cpufreq/cpuinfo_max_freq spread on x86_64: AMD Zen amd-pstate CPPC preferred-core
  // max-frequency differences (>10%) are homogeneous Zen cores, NOT Efficiency cores.
  if (ci.vendor == "GenuineIntel") {
    const std::vector<int> pcores = parse_cpulist(read_text("/sys/devices/cpu_core/cpus"));
    const std::vector<int> ecores = parse_cpulist(read_text("/sys/devices/cpu_atom/cpus"));
    const std::set<int> pset(pcores.begin(), pcores.end()), eset(ecores.begin(), ecores.end());
    ci.hybrid = !pset.empty() && !eset.empty();
    std::map<int, int> node_of;
    std::error_code node_ec;
    for (const auto& e : fs::directory_iterator("/sys/devices/system/node", fs::directory_options::skip_permission_denied, node_ec)) {
      const std::string n = e.path().filename().string();
      if (n.rfind("node", 0) != 0 || n.size() < 5 || !std::isdigit(static_cast<unsigned char>(n[4]))) continue;
      const int node = std::atoi(n.c_str() + 4);
      for (int c : parse_cpulist(read_text(e.path() / "cpulist"))) node_of[c] = node;
    }
    std::set<std::pair<int, int>> cores;
    std::set<int> packages;
    for (int id : online) {
      const fs::path t = base / ("cpu" + std::to_string(id)) / "topology";
      LogicalCpu c;
      c.id = id;
      c.package = read_int(t / "physical_package_id", 0);
      const int core_id = read_int(t / "core_id", id);
      c.core = c.package * 100000 + core_id;
      c.numa_node = node_of.count(id) ? node_of[id] : 0;
      if (ci.hybrid) c.kind = pset.count(id) ? CoreKind::Performance : (eset.count(id) ? CoreKind::Efficiency : CoreKind::Unknown);
      cores.insert({c.package, core_id});
      packages.insert(c.package);
      ci.cpus.push_back(c);
    }
    if (!ci.hybrid && !ci.cpus.empty()) {
      cpu_set_t orig_mask;
      CPU_ZERO(&orig_mask);
      if (::sched_getaffinity(0, sizeof(orig_mask), &orig_mask) == 0) {
        bool saw_p = false, saw_e = false;
        for (auto& lc : ci.cpus) {
          if (lc.id < 0 || lc.id >= CPU_SETSIZE || !CPU_ISSET(lc.id, &orig_mask)) continue;
          cpu_set_t set;
          CPU_ZERO(&set);
          CPU_SET(lc.id, &set);
          if (::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set) != 0) continue;
          const CoreKind k = intel_core_kind_here();
          lc.kind = k;
          if (k == CoreKind::Performance) saw_p = true;
          if (k == CoreKind::Efficiency) saw_e = true;
        }
        (void)::sched_setaffinity(0, sizeof(orig_mask), &orig_mask);
        ci.hybrid = saw_p && saw_e;
        if (!ci.hybrid) {
          for (auto& lc : ci.cpus) lc.kind = CoreKind::Unknown;
        }
      }
    }
    ci.physical_cores = static_cast<int>(cores.size());
    ci.packages = static_cast<int>(packages.size());
    return ci;
  }
#endif

  std::map<int, int> node_of;
  std::error_code node_ec;
  for (const auto& e : fs::directory_iterator("/sys/devices/system/node", fs::directory_options::skip_permission_denied, node_ec)) {
    const std::string n = e.path().filename().string();
    if (n.rfind("node", 0) != 0 || n.size() < 5 || !std::isdigit(static_cast<unsigned char>(n[4]))) continue;
    const int node = std::atoi(n.c_str() + 4);
    for (int c : parse_cpulist(read_text(e.path() / "cpulist"))) node_of[c] = node;
  }

  std::set<std::pair<int, int>> cores;
  std::set<int> packages;
  for (int id : online) {
    const fs::path t = base / ("cpu" + std::to_string(id)) / "topology";
    LogicalCpu c;
    c.id = id;
    c.package = read_int(t / "physical_package_id", 0);
    const int core_id = read_int(t / "core_id", id);
    c.core = c.package * 100000 + core_id;
    c.numa_node = node_of.count(id) ? node_of[id] : 0;
    cores.insert({c.package, core_id});
    packages.insert(c.package);
    ci.cpus.push_back(c);
  }
#if defined(__aarch64__)
  if (!ci.cpus.empty()) {
    std::vector<int> caps(ci.cpus.size(), -1);
    int min_cap = std::numeric_limits<int>::max(), max_cap = -1;
    std::set<std::string> midrs;
    for (size_t i = 0; i < ci.cpus.size(); ++i) {
      const fs::path cpu_dir = base / ("cpu" + std::to_string(ci.cpus[i].id));
      const int cap = read_int(cpu_dir / "cpu_capacity", -1);
      caps[i] = cap;
      if (cap > 0) {
        min_cap = std::min(min_cap, cap);
        max_cap = std::max(max_cap, cap);
      }
      const std::string midr = read_text(cpu_dir / "regs" / "identification" / "midr_el1");
      if (!midr.empty()) midrs.insert(midr);
    }
    if (max_cap <= 0 && midrs.size() > 1) {
      for (size_t i = 0; i < ci.cpus.size(); ++i) {
        const fs::path cpu_dir = base / ("cpu" + std::to_string(ci.cpus[i].id));
        const int freq = read_int(cpu_dir / "cpufreq" / "cpuinfo_max_freq", -1);
        caps[i] = freq;
        if (freq > 0) {
          min_cap = std::min(min_cap, freq);
          max_cap = std::max(max_cap, freq);
        }
      }
    }
    if (max_cap > 0 && min_cap > 0 && max_cap > min_cap) {
      ci.hybrid = true;
      for (size_t i = 0; i < ci.cpus.size(); ++i) {
        if (caps[i] <= 0) continue;
        ci.cpus[i].kind = (caps[i] * 100 >= max_cap * 90) ? CoreKind::Performance : CoreKind::Efficiency;
      }
    }
  }
#endif
  ci.physical_cores = static_cast<int>(cores.size());
  ci.packages = static_cast<int>(packages.size());
  return ci;
}

}  // namespace

CpuInfo cpu_info() {
  static const CpuInfo cached = probe_cpu_info_once();
  return cached;
}

// ---- memory ------------------------------------------------------------------------------------
MemoryInfo memory_info() {
  MemoryInfo mi;
  const std::string m = read_text("/proc/meminfo");
  mi.total = meminfo_kb(m, "MemTotal:") * 1024;
  mi.available = meminfo_kb(m, "MemAvailable:") * 1024;
  mi.page_size = static_cast<uint64_t>(::sysconf(_SC_PAGESIZE));
  std::error_code node_ec;
  for (const auto& e : fs::directory_iterator("/sys/devices/system/node", fs::directory_options::skip_permission_denied, node_ec)) {
    const std::string n = e.path().filename().string();
    if (n.rfind("node", 0) != 0 || n.size() < 5 || !std::isdigit(static_cast<unsigned char>(n[4]))) continue;
    NumaNode node;
    node.id = std::atoi(n.c_str() + 4);
    node.cpus = parse_cpulist(read_text(e.path() / "cpulist"));
    const std::string nm = read_text(e.path() / "meminfo");
    node.mem_total = meminfo_kb(nm, "MemTotal:") * 1024;
    node.mem_free = meminfo_kb(nm, "MemFree:") * 1024;
    if (!node.cpus.empty() || node.mem_total) mi.nodes.push_back(node);
  }
  std::sort(mi.nodes.begin(), mi.nodes.end(), [](const NumaNode& a, const NumaNode& b) { return a.id < b.id; });
  if (mi.nodes.empty()) {  // kernels without NUMA support: one node with everything
    NumaNode node;
    for (const auto& c : cpu_info().cpus) node.cpus.push_back(c.id);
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
  const fs::path real = fs::canonical(p, ec);
  const fs::path target = ec ? fs::absolute(p, ec) : real;
  const std::string target_s = target.string();

  // Check /proc/self/mountinfo for network / RAM / virtual filesystems matching longest mount point prefix
  std::string best_mp, best_fstype, best_src;
  {
    std::ifstream mf("/proc/self/mountinfo");
    std::string line;
    while (std::getline(mf, line)) {
      const size_t sep = line.find(" - ");
      if (sep == std::string::npos) continue;
      std::istringstream lhs(line.substr(0, sep));
      std::string id, parent, majmin, root, mp;
      if (!(lhs >> id >> parent >> majmin >> root >> mp)) continue;
      std::istringstream rhs(line.substr(sep + 3));
      std::string fstype, src;
      if (!(rhs >> fstype >> src)) continue;
      if (target_s == mp || (mp == "/" && best_mp.empty()) ||
          (target_s.size() > mp.size() && target_s.rfind(mp, 0) == 0 && target_s[mp.size()] == '/')) {
        if (mp.size() >= best_mp.size()) {
          best_mp = mp;
          best_fstype = fstype;
          best_src = src;
        }
      }
    }
  }
  if (best_fstype == "tmpfs" || best_fstype == "ramfs" || best_fstype == "hugetlbfs") {
    si.device = best_fstype;
    si.kind = StorageKind::NVMe;
    return si;
  }
  if (best_fstype == "nfs" || best_fstype == "nfs4" || best_fstype == "cifs" || best_fstype == "smb3" ||
      best_fstype == "fuse.sshfs" || best_fstype == "fuse.rclone" || best_fstype == "fuse.s3fs" ||
      best_fstype == "fuse.gcsfuse" || best_fstype == "9p" || best_fstype == "virtiofs" || best_fstype == "ceph" ||
      best_fstype == "lustre" || best_fstype == "glusterfs") {
    si.device = best_fstype;
    si.kind = StorageKind::Network;
    return si;
  }

  struct stat st {};
  if (::stat(target.c_str(), &st) != 0) return si;
  const fs::path devlink = "/sys/dev/block/" + std::to_string(major(st.st_dev)) + ":" + std::to_string(minor(st.st_dev));
  fs::path dev = fs::canonical(devlink, ec);
  if (ec && !best_src.empty() && best_src.rfind("/dev/", 0) == 0) {
    struct stat b_st {};
    if (::stat(best_src.c_str(), &b_st) == 0 && S_ISBLK(b_st.st_mode)) {
      const fs::path b_link = "/sys/dev/block/" + std::to_string(major(b_st.st_rdev)) + ":" + std::to_string(minor(b_st.st_rdev));
      dev = fs::canonical(b_link, ec);
    }
  }
  if (!ec && !dev.empty()) {
    // Peel partitions and traverse virtual block device slaves (dm-*, md*, bcache*) to physical disks.
    // For multi-disk RAID/LVM/md devices, inspect all slave disks so mixed SSD+HDD arrays are not misclassified.
    for (int depth = 0; depth < 8; ++depth) {
      std::error_code pec;
      if (fs::exists(dev / "partition", pec)) dev = dev.parent_path();
      std::error_code sec;
      std::vector<fs::path> slaves;
      for (const auto& se : fs::directory_iterator(dev / "slaves", fs::directory_options::skip_permission_denied, sec)) {
        std::error_code cec;
        const fs::path sp = fs::canonical(se.path(), cec);
        if (!cec && !sp.empty()) slaves.push_back(sp);
      }
      if (slaves.empty()) break;
      if (slaves.size() > 1) {
        bool s_nvme = false, s_ssd = false, s_hdd = false;
        for (fs::path sp : slaves) {
          std::error_code p2;
          if (fs::exists(sp / "partition", p2)) sp = sp.parent_path();
          const std::string sn = sp.filename().string();
          const int srot = read_int(sp / "queue" / "rotational", -1);
          if (sn.rfind("nvme", 0) == 0 || sn.rfind("pmem", 0) == 0) s_nvme = true;
          else if (srot == 1) s_hdd = true;
          else if (srot == 0) s_ssd = true;
        }
        si.device = dev.filename().string();
        if (!s_hdd && s_nvme) si.kind = StorageKind::NVMe;
        else if (!s_hdd && s_ssd) si.kind = StorageKind::SataSsd;
        else if (s_hdd && !s_nvme && !s_ssd) si.kind = StorageKind::Hdd;
        else si.kind = StorageKind::Other;
        return si;
      }
      dev = slaves.front();
    }
    std::error_code pec;
    if (fs::exists(dev / "partition", pec)) dev = dev.parent_path();
    si.device = dev.filename().string();
    const int rot = read_int(dev / "queue" / "rotational", -1);
    if (si.device.rfind("nvme", 0) == 0 || si.device.rfind("pmem", 0) == 0) si.kind = StorageKind::NVMe;
    else if (rot == 1) si.kind = StorageKind::Hdd;
    else if (rot == 0) si.kind = StorageKind::SataSsd;
    else si.kind = StorageKind::Other;
    return si;
  }

  // Fallback for virtual filesystems (overlayfs, zfs, btrfs, local fuse) where st_dev is an anonymous major:
  // inspect /sys/block physical disks if unanimous; otherwise classify as Other (never false-positive Hdd).
  if (!best_fstype.empty()) {
    si.device = best_fstype;
    const bool is_fuse = (best_fstype == "fuse" || best_fstype.rfind("fuse.", 0) == 0 || best_fstype == "fuseblk");
    bool any_nvme = false, any_ssd = false, any_hdd = false;
    std::error_code bec;
    for (const auto& be : fs::directory_iterator("/sys/block", fs::directory_options::skip_permission_denied, bec)) {
      const std::string bn = be.path().filename().string();
      if (bn.rfind("loop", 0) == 0 || bn.rfind("ram", 0) == 0 || bn.rfind("zram", 0) == 0 || bn.rfind("dm-", 0) == 0 ||
          bn.rfind("zd", 0) == 0)
        continue;
      const int rot = read_int(be.path() / "queue" / "rotational", -1);
      if (bn.rfind("nvme", 0) == 0) any_nvme = true;
      else if (rot == 1) any_hdd = true;
      else if (rot == 0) any_ssd = true;
    }
    if (!is_fuse && !any_hdd && any_nvme) si.kind = StorageKind::NVMe;
    else if (!is_fuse && !any_hdd && any_ssd) si.kind = StorageKind::SataSsd;
    else if (!is_fuse && any_hdd && !any_nvme && !any_ssd) si.kind = StorageKind::Hdd;
    else si.kind = StorageKind::Other;
  }
  return si;
}

// ---- threads / OS ------------------------------------------------------------------------------
bool pin_current_thread(const LogicalCpu& cpu) {
  if (cpu.id < 0 || cpu.id >= CPU_SETSIZE) return false;
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu.id, &set);
  return pthread_setaffinity_np(pthread_self(), sizeof set, &set) == 0;
}

std::vector<int> allowed_cpu_ids() {
  std::vector<int> out;
  cpu_set_t mask;
  CPU_ZERO(&mask);
  if (::sched_getaffinity(0, sizeof(mask), &mask) == 0) {
    const CpuInfo ci = cpu_info();
    for (const auto& c : ci.cpus) {
      if (c.id >= 0 && c.id < CPU_SETSIZE && CPU_ISSET(c.id, &mask)) out.push_back(c.id);
    }
    if (!out.empty()) return out;
    for (int i = 0; i < CPU_SETSIZE; ++i) {
      if (CPU_ISSET(i, &mask)) out.push_back(i);
    }
    if (!out.empty()) return out;
  }
  for (const auto& c : cpu_info().cpus) out.push_back(c.id);
  return out;
}

std::string os_name() {
  struct utsname u {};
  if (::uname(&u) != 0) return "Linux";
  return std::string(u.sysname) + " " + u.release;
}

std::string hostname() {
  char b[256] = {};
  ::gethostname(b, sizeof b - 1);
  return b;
}

fs::path cache_dir() {
  if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x) return fs::path(x) / "voltaxceed";
  if (const char* h = std::getenv("HOME"); h && *h) return fs::path(h) / ".cache" / "voltaxceed";
  std::error_code ec;
  fs::path base = fs::temp_directory_path(ec);
  if (ec || base.empty()) base = "/tmp";
  const uid_t uid = ::geteuid();
  const fs::path p = base / ("voltaxceed-" + std::to_string(static_cast<unsigned long>(uid)));
  (void)::mkdir(p.c_str(), 0700);
  struct stat st {};
  if (::lstat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode) && !S_ISLNK(st.st_mode) && st.st_uid == uid) {
    (void)::chmod(p.c_str(), 0700);
    return p;
  }
  static std::mutex fallback_mu;
  static fs::path fallback_dir;
  std::lock_guard<std::mutex> lk(fallback_mu);
  if (fallback_dir.empty()) {
    std::string tmpl = (base / ("voltaxceed-" + std::to_string(static_cast<unsigned long>(uid)) + "-XXXXXX")).string();
    if (char* created = ::mkdtemp(tmpl.data())) fallback_dir = fs::path(created);
    else fail("cannot create private cache directory under {}", base.string());
  }
  return fallback_dir;
}

fs::path executable_dir() {
  char buf[4096];
  const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0) return {};
  buf[n] = '\0';
  return utf8_path(std::string_view(buf, static_cast<size_t>(n))).parent_path();
}

}  // namespace vx::platform

#endif  // __linux__
