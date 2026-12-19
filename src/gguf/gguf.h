#pragma once
// GGUF reader (format v3): metadata key/values and tensor table of a model split over shards.
// Our own implementation (no gguf-py / ggml). Files are memory-mapped read-only; parsing touches
// only the headers, tensor data is reached through the mapping when it is loaded.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "platform/platform.h"

namespace vx::fitq {
class FitqFile;
}

namespace vx::gguf {

enum class ValueType : uint32_t {
  U8 = 0, I8 = 1, U16 = 2, I16 = 3, U32 = 4, I32 = 5, F32 = 6, BOOL = 7, STRING = 8, ARRAY = 9, U64 = 10, I64 = 11, F64 = 12,
};

struct Value {
  ValueType type = ValueType::U8;
  ValueType elem = ValueType::U8;   // element type when type == ARRAY
  int64_t i = 0;                    // integer and bool scalars
  double f = 0;                     // float scalars
  std::string s;                    // string scalar
  std::vector<int64_t> ints;        // integer / bool arrays
  std::vector<double> floats;       // float arrays
  std::vector<std::string> strings; // string arrays
  uint64_t count = 0;               // array length

  bool is_int() const;
  int64_t as_int() const;           // integer / bool scalar; throws otherwise
  double as_float() const;          // any numeric scalar
  const std::string& as_string() const;
};

struct TensorInfo {
  std::string name;
  uint32_t type = 0;                // ggml type id
  std::vector<uint64_t> shape;      // ne[0] is the fastest-moving dimension, as GGUF stores it
  uint64_t n_elems = 0;
  uint64_t offset = 0;              // relative to the shard's data start
  uint64_t abs_offset = 0;          // in the shard file
  uint64_t nbytes = 0;
  bool size_from_gap = false;       // type unknown to our table: size taken from the offsets
  int shard = 0;
};

struct Shard {
  std::filesystem::path path;
  uint64_t file_size = 0;
  uint32_t version = 0;
  uint64_t alignment = 32;
  uint64_t data_start = 0;
  std::vector<std::pair<std::string, Value>> kv;
  std::vector<TensorInfo> tensors;
  platform::MappedFile map;
};

class ModelFiles {
 public:
  // `path` is any shard of a split GGUF model ("…-00001-of-00003.gguf"), a single-file GGUF,
  // a FITQ 1.0 container (".fitq"), or a model folder holding a single ".fitq" file.
  static ModelFiles open(const std::filesystem::path& path);

  bool is_fitq() const { return fitq_ != nullptr; }
  const fitq::FitqFile* fitq() const { return fitq_.get(); }

  const std::vector<Shard>& shards() const { return shards_; }
  const Value* kv(std::string_view key) const;      // first shard that has it
  const TensorInfo* tensor(std::string_view name) const;
  std::vector<const TensorInfo*> tensors() const;   // all, shard by shard, in file order
  const uint8_t* tensor_data(const TensorInfo& t) const;

  // Checks that every shard's tensor bytes plus header add up to the file size and that the
  // table size of every known-type tensor fits its slot. Returns a list of problems (empty = OK).
  std::vector<std::string> validate() const;

 private:
  std::shared_ptr<fitq::FitqFile> fitq_;
  std::vector<Shard> shards_;
  std::unordered_map<std::string, std::pair<int, size_t>> by_name_;  // name -> (shard, index)
};

Shard read_shard(const std::filesystem::path& p, int shard_index);

// Full-content 64-bit hash over 100% of every byte in all shards of `mf` (4-way unrolled 64-bit mixing),
// used lazily by HiCache L3 compatibility guards for both main models and external drafter files.
inline uint64_t hash_model_files_content(const ModelFiles& mf) {
  auto av64 = [](uint64_t x) -> uint64_t {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
  };
  if (mf.is_fitq()) {
    if (const auto* sig = mf.kv("fitq.signature")) {
      const std::string& s = sig->as_string();
      uint64_t h0 = 0x5658464954513130ULL;
      for (unsigned char c : s) h0 = av64(h0 ^ static_cast<uint64_t>(c));
      return h0 ? h0 : 1ULL;
    }
  }
  uint64_t s0 = 0x56584D4643483031ULL;
  uint64_t s1 = 0x9E3779B97F4A7C15ULL;
  uint64_t s2 = 0xBF58476D1CE4E5B9ULL;
  uint64_t s3 = 0x94D049BB133111EBULL;
  auto feed_u64 = [&](uint64_t v) {
    s0 = (s0 ^ (v + 0x9E3779B97F4A7C15ULL)) * 0xBF58476D1CE4E5B9ULL;
    s0 ^= s0 >> 29;
  };
  auto feed_bytes = [&](const uint8_t* p, size_t n) {
    size_t i = 0;
    while (i + 32u <= n) {
      uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
      std::memcpy(&w0, p + i, 8);
      std::memcpy(&w1, p + i + 8, 8);
      std::memcpy(&w2, p + i + 16, 8);
      std::memcpy(&w3, p + i + 24, 8);
      s0 = (s0 ^ w0) * 0x9E3779B97F4A7C15ULL;
      s1 = (s1 ^ w1) * 0xBF58476D1CE4E5B9ULL;
      s2 = (s2 ^ w2) * 0x94D049BB133111EBULL;
      s3 = (s3 ^ w3) * 0xD6E8FEB86659FD93ULL;
      i += 32u;
    }
    while (i + 8u <= n) {
      uint64_t w = 0;
      std::memcpy(&w, p + i, 8);
      s0 = (s0 ^ w) * 0x9E3779B97F4A7C15ULL;
      i += 8u;
    }
    if (i < n) {
      uint64_t tail = 0;
      std::memcpy(&tail, p + i, n - i);
      s1 = (s1 ^ tail ^ (static_cast<uint64_t>(n - i) << 56)) * 0xBF58476D1CE4E5B9ULL;
    }
  };
  feed_u64(static_cast<uint64_t>(mf.shards().size()));
  for (const auto& sh : mf.shards()) {
    feed_u64(sh.file_size);
    feed_u64(sh.data_start);
    feed_u64(static_cast<uint64_t>(sh.tensors.size()));
    const uint8_t* ptr = sh.map.data();
    const uint64_t msz = sh.map.size();
    if (ptr && msz > 0) {
      feed_bytes(ptr, static_cast<size_t>(msz));
    } else if (sh.file_size > 0 && !sh.path.empty()) {
      std::ifstream in(sh.path, std::ios::binary);
      std::vector<uint8_t> buf(1u << 20);
      while (in) {
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        const std::streamsize got = in.gcount();
        if (got > 0) feed_bytes(buf.data(), static_cast<size_t>(got));
      }
    }
  }
  const uint64_t h = av64(s0 ^ av64(s1 + 0x9E3779B97F4A7C15ULL) ^
                          av64(s2 + 0xBF58476D1CE4E5B9ULL) ^ av64(s3 + 0x94D049BB133111EBULL));
  return h ? h : 1ULL;
}

}  // namespace vx::gguf
