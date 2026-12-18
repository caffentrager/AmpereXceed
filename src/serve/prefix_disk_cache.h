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
#include <string_view>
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

  static bool is_owned_cache_filename(std::string_view fname, uint64_t* hex_out = nullptr) {
    constexpr std::string_view kPrefix = "vx_pfx_";
    constexpr std::string_view kSuffix = ".vxp";
    if (fname.size() != 27) return false;
    if (fname.substr(0, kPrefix.size()) != kPrefix) return false;
    if (fname.substr(23, kSuffix.size()) != kSuffix) return false;
    uint64_t val = 0;
    for (size_t i = kPrefix.size(); i < kPrefix.size() + 16; ++i) {
      const char ch = fname[i];
      uint64_t d = 0;
      if (ch >= '0' && ch <= '9') d = static_cast<uint64_t>(ch - '0');
      else if (ch >= 'a' && ch <= 'f') d = static_cast<uint64_t>(10 + (ch - 'a'));
      else return false;
      val = (val << 4) | d;
    }
    if (hex_out) *hex_out = val;
    return true;
  }

  bool verify_owned_cache_file(const std::filesystem::path& p, uint64_t* file_bytes_out = nullptr,
                               uint64_t* ts_out = nullptr, uint64_t* token_hash_out = nullptr) const {
    try {
      std::error_code ec;
      const auto st = std::filesystem::symlink_status(p, ec);
      if (ec || st.type() != std::filesystem::file_type::regular) return false;
      const auto u8fn = p.filename().u8string();
      const std::string fname(reinterpret_cast<const char*>(u8fn.data()), u8fn.size());
      uint64_t fname_hash = 0;
      if (!is_owned_cache_filename(fname, &fname_hash)) return false;

      ec.clear();
      const uint64_t file_size = std::filesystem::file_size(p, ec);
      if (ec || file_size < sizeof(Header)) return false;

      std::ifstream in(p, std::ios::binary);
      if (!in) return false;
      Header hdr{};
      in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
      if (!in.good()) return false;
      if (std::memcmp(hdr.magic, kMagic, 8) != 0) return false;
      if (hdr.token_hash != fname_hash) return false;
      if (hdr.compat_hash == 0) return false;
      if (hdr.n_tokens == 0 || hdr.n_tokens > (1u << 22)) return false;
      if (hdr.n_logits > (1u << 22)) return false;
      if (hdr.blob_bytes == 0 || hdr.blob_bytes > (4ULL << 30)) return false;

      const uint64_t expected_size = sizeof(Header) + static_cast<uint64_t>(hdr.n_tokens) * 4ULL +
                                     static_cast<uint64_t>(hdr.n_logits) * 4ULL + hdr.blob_bytes;
      if (file_size != expected_size) return false;

      std::vector<int32_t> toks(hdr.n_tokens);
      in.read(reinterpret_cast<char*>(toks.data()), static_cast<std::streamsize>(toks.size() * sizeof(int32_t)));
      if (!in.good()) return false;
      if (hash_tokens(toks, static_cast<PrefillPath>(hdr.prefill_path)) != hdr.token_hash) return false;

      if (file_bytes_out) *file_bytes_out = file_size;
      if (ts_out) *ts_out = hdr.timestamp_us;
      if (token_hash_out) *token_hash_out = hdr.token_hash;
      return true;
    } catch (...) {
      return false;
    }
  }

  std::string path_for(uint64_t token_hash) const {
    if (dir_.empty()) return {};
    return (std::filesystem::path(dir_) / std::format("vx_pfx_{:016x}.vxp", token_hash)).string();
  }

  // Atomic save to disk. Returns final file path on success, empty string on failure.
  std::string save(uint64_t compat_hash, const std::vector<int32_t>& tokens, PrefillPath path,
                   const std::vector<float>& logits, bool shared, const std::vector<uint8_t>& blob) {
    if (!enabled() || compat_hash == 0 || tokens.empty() || blob.empty()) return {};
    if (tokens.size() > (1u << 22) || logits.size() > (1u << 22) || blob.size() > (4ULL << 30)) return {};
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
      // Refuse to delete or overwrite any existing file/symlink that is not a verified owned cache file.
      std::error_code st_ec;
      const auto st = std::filesystem::symlink_status(final_p, st_ec);
      if (st.type() != std::filesystem::file_type::not_found) {
        if (st_ec || st.type() != std::filesystem::file_type::regular || !verify_owned_cache_file(final_p)) {
          std::error_code rm_ec;
          std::filesystem::remove(tmp_p, rm_ec);
          return {};
        }
        ec.clear();
        std::filesystem::remove(final_p, ec);
        if (ec) {
          std::error_code rm_ec;
          std::filesystem::remove(tmp_p, rm_ec);
          return {};
        }
      }
      ec.clear();
      std::filesystem::rename(tmp_p, final_p, ec);
      if (ec) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_p, rm_ec);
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
        std::error_code fec;
        const auto st = de.symlink_status(fec);
        if (fec || st.type() != std::filesystem::file_type::regular) continue;
        const auto p = de.path();
        const auto u8fn = p.filename().u8string();
        const std::string fname(reinterpret_cast<const char*>(u8fn.data()), u8fn.size());
        uint64_t fname_hash = 0;
        if (!is_owned_cache_filename(fname, &fname_hash)) continue;
        std::ifstream in(p, std::ios::binary);
        if (!in) continue;
        Header hdr{};
        in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!in.good()) continue;
        if (std::memcmp(hdr.magic, kMagic, 8) != 0) continue;
        if (hdr.token_hash != fname_hash) continue;
        if (hdr.compat_hash != compat_hash) continue;
        if (hdr.n_tokens == 0 || hdr.n_tokens > (1u << 22) || hdr.n_logits > (1u << 22) ||
            hdr.blob_bytes == 0 || hdr.blob_bytes > (4ULL << 30)) continue;
        fec.clear();
        const uint64_t fsz = de.file_size(fec);
        const uint64_t want_sz = sizeof(Header) + static_cast<uint64_t>(hdr.n_tokens) * sizeof(int32_t) +
                                 static_cast<uint64_t>(hdr.n_logits) * sizeof(float) + hdr.blob_bytes;
        if (fec || fsz != want_sz) continue;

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
      if (hdr.n_tokens == 0 || hdr.n_tokens > (1u << 22) || hdr.n_logits > (1u << 22) ||
          hdr.blob_bytes == 0 || hdr.blob_bytes > (4ULL << 30)) return false;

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
      uint64_t sz = 0;
      uint64_t ts = 0;
      if (!verify_owned_cache_file(de.path(), &sz, &ts)) continue;
      files.push_back({de.path(), sz, ts});
      total += sz;
    }
    if (total <= max_bytes_) return;
    std::sort(files.begin(), files.end(), [](const Rec& a, const Rec& b) { return a.ts < b.ts; });
    for (const auto& f : files) {
      if (total <= max_bytes_) break;
      if (f.p == keep_path) continue;
      ec.clear();
      std::filesystem::remove(f.p, ec);
      if (!ec) total = total > f.sz ? (total - f.sz) : 0;
    }
  }

  std::string dir_;
  uint64_t max_bytes_ = 0;
};

}  // namespace vx::serve
