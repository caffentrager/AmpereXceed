#pragma once
// L3 NVMe Persistent Prefix Cache (v0.5.0 M3 HiCache) for the serving Radix Tree.
// Stores serialized Backend PrefixCheckpoints (KV pages + compact GDN/conv/PLE/raw_keys + MTP + optional logits)
// as self-describing, FNV1a-64-checksummed binary files (`vx_pfx_<key64>.vxp`) under `--prefix-cache-dir`.
// Writes are atomic (temp file + rename) and bounded by `--prefix-cache-max-gb` via LRU eviction.
// On server startup, `scan()` reads only the lightweight headers/tokens/logits (0 MB VRAM, 0 MB KV RAM)
// and silently ignores files whose `compat_hash` does not match the currently loaded model/KV configuration.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <vector>

#include "serve/backend.h"

namespace vx::serve {

class PrefixDiskCache {
 public:
  static constexpr char kMagic[8] = {'V', 'X', 'P', 'X', '0', '0', '0', '1'};

  struct Header {
    char magic[8] = {'V', 'X', 'P', 'X', '0', '0', '0', '1'};
    uint64_t compat_hash = 0;
    uint64_t token_hash = 0;
    uint64_t payload_crc64 = 0;
    uint32_t n_tokens = 0;
    uint32_t prefill_path = 0;
    uint32_t n_logits = 0;
    uint32_t flags = 0;  // bit 0 = shared
    uint64_t blob_bytes = 0;
    uint64_t timestamp_us = 0;
  };
  static_assert(sizeof(Header) == 64, "PrefixDiskCache::Header must be 64 bytes");

  struct EntryMeta {
    std::string path;
    uint64_t token_hash = 0;
    uint64_t blob_bytes = 0;
    uint64_t file_bytes = 0;
    uint64_t timestamp_us = 0;
    PrefillPath prefill_path = PrefillPath::Auto;
    bool shared = false;
    std::vector<int32_t> tokens;
    std::vector<float> logits;
  };

  PrefixDiskCache() = default;
  PrefixDiskCache(std::string dir, uint64_t max_bytes) : dir_(std::move(dir)), max_bytes_(max_bytes) {}

  bool enabled() const { return !dir_.empty() && max_bytes_ > 0; }
  const std::string& dir() const { return dir_; }

  static uint64_t fnv1a64(const void* data, size_t n, uint64_t seed = 14695981039346656037ULL) {
    uint64_t h = seed;
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
      h ^= static_cast<uint64_t>(p[i]);
      h *= 1099511628211ULL;
    }
    return h;
  }

  static uint64_t hash_tokens(const std::vector<int32_t>& tokens, PrefillPath path) {
    uint64_t h = fnv1a64(tokens.data(), tokens.size() * sizeof(int32_t));
    const uint8_t p = static_cast<uint8_t>(path);
    return fnv1a64(&p, 1, h);
  }

  static uint64_t now_us() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
  }

  std::string path_for(uint64_t token_hash) const {
    if (dir_.empty()) return {};
    return (std::filesystem::path(dir_) / std::format("vx_pfx_{:016x}.vxp", token_hash)).string();
  }

  // Atomic save to disk. Returns final file path on success, empty string on failure.
  std::string save(uint64_t compat_hash, const std::vector<int32_t>& tokens, PrefillPath path,
                   const std::vector<float>& logits, bool shared, const std::vector<uint8_t>& blob) {
    if (!enabled() || compat_hash == 0 || tokens.empty() || blob.empty()) return {};
    try {
      std::error_code ec;
      std::filesystem::create_directories(dir_, ec);
      if (ec) return {};

      const uint64_t th = hash_tokens(tokens, path);
      const std::filesystem::path final_p = std::filesystem::path(dir_) / std::format("vx_pfx_{:016x}.vxp", th);
      const std::filesystem::path tmp_p =
          std::filesystem::path(dir_) / std::format(".tmp_{:016x}_{}.vxp", th, now_us());

      Header hdr{};
      std::memcpy(hdr.magic, kMagic, 8);
      hdr.compat_hash = compat_hash;
      hdr.token_hash = th;
      hdr.n_tokens = static_cast<uint32_t>(tokens.size());
      hdr.prefill_path = static_cast<uint32_t>(path);
      hdr.n_logits = static_cast<uint32_t>(logits.size());
      hdr.flags = shared ? 1u : 0u;
      hdr.blob_bytes = static_cast<uint64_t>(blob.size());
      hdr.timestamp_us = now_us();

      uint64_t crc = fnv1a64(tokens.data(), tokens.size() * sizeof(int32_t));
      if (!logits.empty()) crc = fnv1a64(logits.data(), logits.size() * sizeof(float), crc);
      crc = fnv1a64(blob.data(), blob.size(), crc);
      hdr.payload_crc64 = crc;

      {
        std::ofstream out(tmp_p, std::ios::binary | std::ios::trunc);
        if (!out) return {};
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char*>(tokens.data()), static_cast<std::streamsize>(tokens.size() * sizeof(int32_t)));
        if (!logits.empty()) {
          out.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
        }
        out.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
        out.flush();
        if (!out.good()) {
          std::filesystem::remove(tmp_p, ec);
          return {};
        }
      }
      // Replace existing file atomically (on Windows rename fails if target exists unless removed first).
      std::filesystem::remove(final_p, ec);
      ec.clear();
      std::filesystem::rename(tmp_p, final_p, ec);
      if (ec) {
        std::filesystem::remove(tmp_p, ec);
        return {};
      }
      prune_lru(final_p);
      return final_p.string();
    } catch (...) {
      return {};
    }
  }

  // Startup lightweight scan: reads headers + token arrays + optional logits (never loads KV blobs).
  std::vector<EntryMeta> scan(uint64_t compat_hash) const {
    std::vector<EntryMeta> out;
    if (!enabled() || compat_hash == 0) return out;
    try {
      std::error_code ec;
      if (!std::filesystem::exists(dir_, ec) || !std::filesystem::is_directory(dir_, ec)) return out;
      for (const auto& de : std::filesystem::directory_iterator(dir_, ec)) {
        if (!de.is_regular_file(ec)) continue;
        const auto p = de.path();
        if (p.extension() != ".vxp") continue;
        const std::string fname = p.filename().string();
        if (fname.empty() || fname[0] == '.') continue;
        std::ifstream in(p, std::ios::binary);
        if (!in) continue;
        Header hdr{};
        in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!in.good()) continue;
        if (std::memcmp(hdr.magic, kMagic, 8) != 0) continue;
        if (hdr.compat_hash != compat_hash) continue;
        if (hdr.n_tokens == 0 || hdr.n_tokens > (1u << 22) || hdr.n_logits > (1u << 22) || hdr.blob_bytes == 0) continue;
        const uint64_t fsz = de.file_size(ec);
        const uint64_t want_sz = sizeof(Header) + static_cast<uint64_t>(hdr.n_tokens) * sizeof(int32_t) +
                                 static_cast<uint64_t>(hdr.n_logits) * sizeof(float) + hdr.blob_bytes;
        if (ec || fsz != want_sz) continue;

        EntryMeta em;
        em.path = p.string();
        em.token_hash = hdr.token_hash;
        em.blob_bytes = hdr.blob_bytes;
        em.file_bytes = fsz;
        em.timestamp_us = hdr.timestamp_us;
        em.prefill_path = static_cast<PrefillPath>(hdr.prefill_path);
        em.shared = (hdr.flags & 1u) != 0;
        em.tokens.resize(hdr.n_tokens);
        in.read(reinterpret_cast<char*>(em.tokens.data()), static_cast<std::streamsize>(hdr.n_tokens * sizeof(int32_t)));
        if (hdr.n_logits > 0) {
          em.logits.resize(hdr.n_logits);
          in.read(reinterpret_cast<char*>(em.logits.data()), static_cast<std::streamsize>(hdr.n_logits * sizeof(float)));
        }
        if (!in.good()) continue;
        if (hash_tokens(em.tokens, em.prefill_path) != hdr.token_hash) continue;
        out.push_back(std::move(em));
      }
      std::sort(out.begin(), out.end(), [](const EntryMeta& a, const EntryMeta& b) {
        return a.timestamp_us < b.timestamp_us;
      });
    } catch (...) {}
    return out;
  }

  // On-demand L3 hit load: reads & checksum-verifies the backend blob from disk.
  bool load_blob(const std::string& file_path, uint64_t compat_hash, uint64_t expected_token_hash,
                 std::vector<uint8_t>& blob_out) const {
    blob_out.clear();
    if (file_path.empty() || compat_hash == 0) return false;
    try {
      std::ifstream in(file_path, std::ios::binary);
      if (!in) return false;
      Header hdr{};
      in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
      if (!in.good() || std::memcmp(hdr.magic, kMagic, 8) != 0) return false;
      if (hdr.compat_hash != compat_hash || hdr.token_hash != expected_token_hash) return false;
      if (hdr.n_tokens == 0 || hdr.blob_bytes == 0 || hdr.blob_bytes > (4ULL << 30)) return false;

      std::vector<int32_t> toks(hdr.n_tokens);
      in.read(reinterpret_cast<char*>(toks.data()), static_cast<std::streamsize>(toks.size() * sizeof(int32_t)));
      std::vector<float> logits(hdr.n_logits);
      if (hdr.n_logits > 0) {
        in.read(reinterpret_cast<char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
      }
      blob_out.resize(static_cast<size_t>(hdr.blob_bytes));
      in.read(reinterpret_cast<char*>(blob_out.data()), static_cast<std::streamsize>(hdr.blob_bytes));
      if (!in.good()) {
        blob_out.clear();
        return false;
      }
      uint64_t crc = fnv1a64(toks.data(), toks.size() * sizeof(int32_t));
      if (!logits.empty()) crc = fnv1a64(logits.data(), logits.size() * sizeof(float), crc);
      crc = fnv1a64(blob_out.data(), blob_out.size(), crc);
      if (crc != hdr.payload_crc64) {
        blob_out.clear();
        return false;
      }
      return true;
    } catch (...) {
      blob_out.clear();
      return false;
    }
  }

 private:
  void prune_lru(const std::filesystem::path& keep_path) {
    if (max_bytes_ == 0 || dir_.empty()) return;
    struct Rec {
      std::filesystem::path p;
      uint64_t sz = 0;
      uint64_t ts = 0;
    };
    std::vector<Rec> files;
    uint64_t total = 0;
    std::error_code ec;
    for (const auto& de : std::filesystem::directory_iterator(dir_, ec)) {
      if (!de.is_regular_file(ec)) continue;
      if (de.path().extension() != ".vxp") continue;
      const std::string fn = de.path().filename().string();
      if (fn.empty() || fn[0] == '.') continue;
      const uint64_t sz = de.file_size(ec);
      if (ec) continue;
      uint64_t ts = 0;
      std::ifstream in(de.path(), std::ios::binary);
      Header hdr{};
      if (in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr)) && std::memcmp(hdr.magic, kMagic, 8) == 0) {
        ts = hdr.timestamp_us;
      }
      files.push_back({de.path(), sz, ts});
      total += sz;
    }
    if (total <= max_bytes_) return;
    std::sort(files.begin(), files.end(), [](const Rec& a, const Rec& b) { return a.ts < b.ts; });
    for (const auto& f : files) {
      if (total <= max_bytes_) break;
      if (f.p == keep_path) continue;
      std::filesystem::remove(f.p, ec);
      if (!ec) total = total > f.sz ? (total - f.sz) : 0;
    }
  }

  std::string dir_;
  uint64_t max_bytes_ = 0;
};

}  // namespace vx::serve
