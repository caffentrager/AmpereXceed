#include "gguf/gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <regex>
#include <utility>

#include "core/error.h"
#include "core/ggml_types.h"
#include "fitq/fitq_file.h"

#include <nlohmann/json.hpp>

namespace fs = std::filesystem;

namespace vx::gguf {
namespace {

constexpr uint32_t kMagic = 0x46554747;  // "GGUF" little-endian

class Cursor {
 public:
  Cursor(const uint8_t* p, uint64_t n, const fs::path& path) : p_(p), n_(n), path_(path) {}
  template <class T>
  T get() {
    need(sizeof(T));
    T v;
    std::memcpy(&v, p_ + off_, sizeof(T));
    off_ += sizeof(T);
    return v;
  }
  std::string str() {
    const uint64_t len = get<uint64_t>();
    need(len);
    std::string s(reinterpret_cast<const char*>(p_ + off_), len);
    off_ += len;
    return s;
  }
  uint64_t offset() const { return off_; }
  uint64_t remaining() const { return off_ <= n_ ? n_ - off_ : 0; }

 private:
  void need(uint64_t k) {
    if (k > n_ || off_ > n_ - k) fail("{}: header runs past the end of the file (offset {}, need {})", path_.string(), off_, k);
  }
  const uint8_t* p_;
  uint64_t n_, off_ = 0;
  const fs::path& path_;
};

uint64_t elem_min_bytes(ValueType t) {
  switch (t) {
    case ValueType::U8:
    case ValueType::I8:
    case ValueType::BOOL: return 1;
    case ValueType::U16:
    case ValueType::I16: return 2;
    case ValueType::U32:
    case ValueType::I32:
    case ValueType::F32: return 4;
    case ValueType::U64:
    case ValueType::I64:
    case ValueType::F64:
    case ValueType::STRING: return 8;
    default: return 1;
  }
}

int64_t read_int_of(Cursor& c, ValueType t) {
  switch (t) {
    case ValueType::U8: return c.get<uint8_t>();
    case ValueType::I8: return c.get<int8_t>();
    case ValueType::U16: return c.get<uint16_t>();
    case ValueType::I16: return c.get<int16_t>();
    case ValueType::U32: return c.get<uint32_t>();
    case ValueType::I32: return c.get<int32_t>();
    case ValueType::U64: return static_cast<int64_t>(c.get<uint64_t>());
    case ValueType::I64: return c.get<int64_t>();
    case ValueType::BOOL: return c.get<uint8_t>() != 0;
    default: return 0;
  }
}

bool is_int_type(ValueType t) {
  return t == ValueType::U8 || t == ValueType::I8 || t == ValueType::U16 || t == ValueType::I16 || t == ValueType::U32 ||
         t == ValueType::I32 || t == ValueType::U64 || t == ValueType::I64 || t == ValueType::BOOL;
}

Value read_value(Cursor& c, ValueType t, const fs::path& path) {
  Value v;
  v.type = t;
  if (is_int_type(t)) {
    v.i = read_int_of(c, t);
  } else if (t == ValueType::F32) {
    v.f = c.get<float>();
  } else if (t == ValueType::F64) {
    v.f = c.get<double>();
  } else if (t == ValueType::STRING) {
    v.s = c.str();
  } else if (t == ValueType::ARRAY) {
    v.elem = static_cast<ValueType>(c.get<uint32_t>());
    v.count = c.get<uint64_t>();
    // Untrusted GGUF hardening: verify the array element count fits within remaining file bytes
    // before reserving host memory.
    const uint64_t min_b = elem_min_bytes(v.elem);
    if (v.count > c.remaining() / min_b || v.count > (1ull << 26))
      fail("{}: array count {} exceeds remaining file bytes ({})", path.string(), v.count, c.remaining());
    const size_t cap = static_cast<size_t>(std::min<uint64_t>(v.count, 1ull << 20));
    if (is_int_type(v.elem)) {
      v.ints.reserve(cap);
      for (uint64_t k = 0; k < v.count; ++k) v.ints.push_back(read_int_of(c, v.elem));
    } else if (v.elem == ValueType::F32) {
      v.floats.reserve(cap);
      for (uint64_t k = 0; k < v.count; ++k) v.floats.push_back(c.get<float>());
    } else if (v.elem == ValueType::F64) {
      v.floats.reserve(cap);
      for (uint64_t k = 0; k < v.count; ++k) v.floats.push_back(c.get<double>());
    } else if (v.elem == ValueType::STRING) {
      v.strings.reserve(cap);
      for (uint64_t k = 0; k < v.count; ++k) v.strings.push_back(c.str());
    } else {
      fail("{}: unsupported array element type {}", path.string(), static_cast<uint32_t>(v.elem));
    }
  } else {
    fail("{}: unknown metadata value type {}", path.string(), static_cast<uint32_t>(t));
  }
  return v;
}

uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

}  // namespace

bool Value::is_int() const { return is_int_type(type); }

int64_t Value::as_int() const {
  if (!is_int()) fail("metadata value is not an integer");
  return i;
}

double Value::as_float() const {
  if (is_int()) return static_cast<double>(i);
  if (type == ValueType::F32 || type == ValueType::F64) return f;
  fail("metadata value is not a number");
}

const std::string& Value::as_string() const {
  if (type != ValueType::STRING) fail("metadata value is not a string");
  return s;
}

Shard read_shard(const fs::path& p, int shard_index) {
  Shard sh;
  sh.path = p;
  sh.map = platform::MappedFile(p);
  sh.file_size = sh.map.size();
  Cursor c(sh.map.data(), sh.map.size(), p);
  if (c.get<uint32_t>() != kMagic) fail("{}: not a GGUF file", p.string());
  sh.version = c.get<uint32_t>();
  if (sh.version < 2 || sh.version > 3) fail("{}: GGUF version {} not supported", p.string(), sh.version);
  const uint64_t n_tensors = c.get<uint64_t>();
  const uint64_t n_kv = c.get<uint64_t>();
  // Untrusted GGUF header bounds: each KV entry needs >= 12 bytes (8B key len + 4B type)
  // and each tensor entry needs >= 24 bytes.
  if (n_kv > (1ull << 22) || n_kv > c.remaining() / 12)
    fail("{}: corrupt GGUF n_kv {} (remaining bytes {})", p.string(), n_kv, c.remaining());
  if (n_tensors > (1ull << 24) || n_tensors > c.remaining() / 24)
    fail("{}: corrupt GGUF n_tensors {} (remaining bytes {})", p.string(), n_tensors, c.remaining());
  sh.kv.reserve(static_cast<size_t>(std::min<uint64_t>(n_kv, 1ull << 16)));
  for (uint64_t k = 0; k < n_kv; ++k) {
    std::string key = c.str();
    const auto t = static_cast<ValueType>(c.get<uint32_t>());
    sh.kv.emplace_back(std::move(key), read_value(c, t, p));
  }
  for (const auto& [k, v] : sh.kv)
    if (k == "general.alignment") {
      const int64_t al = v.as_int();
      if (al <= 0 || al > 65536 || (static_cast<uint64_t>(al) & (static_cast<uint64_t>(al) - 1)) != 0)
        fail("{}: invalid general.alignment {} (must be a power of two in 1..65536)", p.string(), al);
      sh.alignment = static_cast<uint64_t>(al);
    }

  // Re-check n_tensors against remaining bytes after parsing KV metadata, and grow incrementally
  // so crafted huge counts hit EOF before allocating gigabytes.
  if (n_tensors > c.remaining() / 24)
    fail("{}: corrupt GGUF n_tensors {} (remaining bytes {})", p.string(), n_tensors, c.remaining());
  sh.tensors.reserve(static_cast<size_t>(std::min<uint64_t>(n_tensors, 1ull << 16)));
  for (uint64_t ti = 0; ti < n_tensors; ++ti) {
    TensorInfo t;
    t.name = c.str();
    const uint32_t n_dims = c.get<uint32_t>();
    if (n_dims == 0 || n_dims > 8) fail("{}: tensor {} has invalid n_dims {}", p.string(), t.name, n_dims);
    t.n_elems = 1;
    for (uint32_t d = 0; d < n_dims; ++d) {
      const uint64_t dim = c.get<uint64_t>();
      if (dim == 0 || t.n_elems > (1ull << 62) / dim)
        fail("{}: tensor {} shape dimension {} = {} overflows element count", p.string(), t.name, d, dim);
      t.shape.push_back(dim);
      t.n_elems *= dim;
    }
    t.type = c.get<uint32_t>();
    t.offset = c.get<uint64_t>();
    t.shard = shard_index;
    sh.tensors.push_back(std::move(t));
  }
  sh.data_start = n_tensors > 0 ? align_up(c.offset(), sh.alignment) : c.offset();
  if (sh.data_start > sh.file_size)
    fail("{}: data section start ({}) exceeds file size ({})", p.string(), sh.data_start, sh.file_size);
  const uint64_t data_bytes = sh.file_size - sh.data_start;

  // Sizes: from our type table when the type is known; otherwise the gap to the next tensor.
  std::vector<size_t> order(sh.tensors.size());
  for (size_t k = 0; k < order.size(); ++k) order[k] = k;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return sh.tensors[a].offset < sh.tensors[b].offset; });
  bool has_q2_0_span = false;
  for (size_t r = 0; r < order.size(); ++r) {
    const TensorInfo& ti = sh.tensors[order[r]];
    if (ti.type != static_cast<uint32_t>(GgmlType::Q2_0) || (ti.n_elems % 64) != 0) continue;
    const uint64_t next_off = (r + 1 < order.size()) ? sh.tensors[order[r + 1]].offset : data_bytes;
    const uint64_t span = (next_off >= ti.offset && ti.offset <= data_bytes) ? (next_off - ti.offset) : 0;
    if (span >= (ti.n_elems / 64) * 18) {
      has_q2_0_span = true;
      break;
    }
  }
  for (size_t r = 0; r < order.size(); ++r) {
    TensorInfo& t = sh.tensors[order[r]];
    if (t.offset > data_bytes)
      fail("{}: tensor {} offset {} exceeds shard data section ({} bytes)", p.string(), t.name, t.offset, data_bytes);
    if (sh.alignment > 1 && (t.offset % sh.alignment) != 0)
      fail("{}: tensor {} offset {} is not aligned to general.alignment {}", p.string(), t.name, t.offset, sh.alignment);
    t.abs_offset = sh.data_start + t.offset;
    const uint64_t next = (r + 1 < order.size()) ? sh.tensors[order[r + 1]].offset : data_bytes;
    const uint64_t gap = next >= t.offset ? next - t.offset : 0;
    // Upstream llama.cpp vs ISTA GSQ-RCO disambiguation on ids 41 (Q1_0) and 42 (Q2_0 vs Q1_0_G128):
    // - Upstream llama.cpp id 41 is Q1_0 (QK1_0=128, 18 B), while some forks had a 32-elem 6 B Q1_0 or id 42 = Q1_0_G128 (128 elems, 18 B).
    // - ISTA GSQ-RCO id 42 is Q2_0 (64 elems, 18 B). Require an exact Q1_0_G128 byte span (never a wildcard on the last
    //   tensor) and no Q2_0-sized id-42 tensor in the shard so truncated Q2_0 shards always fail the bounds check below.
    if (t.type == static_cast<uint32_t>(GgmlType::Q2_0) && !has_q2_0_span && (t.n_elems % 128 == 0)) {
      const uint64_t q2_bytes = (t.n_elems / 64) * 18;
      const uint64_t q1_g128_bytes = (t.n_elems / 128) * 18;
      const uint64_t q1_aligned = sh.alignment > 1 ? align_up(q1_g128_bytes, sh.alignment) : q1_g128_bytes;
      const bool exact_q1_span =
          (r + 1 < order.size()) ? (gap == q1_aligned) : (gap == q1_g128_bytes || gap == q1_aligned);
      if (q2_bytes > gap && exact_q1_span) {
        t.type = static_cast<uint32_t>(GgmlType::Q1_0);
      }
    } else if (t.type == static_cast<uint32_t>(GgmlType::Q1_0) && (t.n_elems % 32 == 0)) {
      const uint64_t q1_32_bytes = (t.n_elems / 32) * 6;
      const uint64_t q1_32_aligned = sh.alignment > 1 ? align_up(q1_32_bytes, sh.alignment) : q1_32_bytes;
      const auto q1_128 = ggml_tensor_bytes(t.type, t.n_elems);
      if ((!q1_128 || *q1_128 != q1_32_bytes) && q1_32_bytes <= gap &&
          ((r + 1 < order.size() && q1_32_aligned == gap && (!q1_128 || align_up(*q1_128, sh.alignment) != gap)) ||
           !q1_128)) {
        fail("{}: tensor {} uses unsupported 32-element Q1_0 layout ({} bytes for {} elems); expected 128-element Q1_0 (QK1_0=128)",
             p.string(), t.name, q1_32_bytes, t.n_elems);
      }
    }
    if (const auto info = ggml_type_info(t.type)) {
      if (t.shape.empty() || (t.shape[0] % info->block_elems) != 0)
        fail("{}: tensor {} ({}) innermost dim {} is not a multiple of block_elems {}", p.string(), t.name, info->name,
             t.shape.empty() ? uint64_t{0} : t.shape[0], info->block_elems);
      const auto b = ggml_tensor_bytes(t.type, t.n_elems);
      if (!b)
        fail("{}: tensor {} ({}) byte size overflow or misaligned element count {}", p.string(), t.name, info->name, t.n_elems);
      if (*b > data_bytes - t.offset)
        fail("{}: tensor {} byte size {} at offset {} exceeds shard data section ({} bytes)", p.string(), t.name, *b, t.offset, data_bytes);
      if (r + 1 < order.size() && *b > gap)
        fail("{}: tensor {} byte size {} overlaps next tensor at offset {} (gap {} bytes)", p.string(), t.name, *b, next, gap);
      t.nbytes = *b;
    } else {
      t.nbytes = gap;
      t.size_from_gap = true;
    }
  }
  return sh;
}

ModelFiles ModelFiles::open(const fs::path& path) {
  ModelFiles mf;
  if (fitq::FitqFile::is_fitq_path(path)) {
    auto ff = std::make_shared<fitq::FitqFile>(fitq::FitqFile::open(path));
    Shard sh;
    sh.path = ff->path();
    sh.file_size = ff->file_size();
    sh.version = 1;
    sh.alignment = 64;
    sh.data_start = ff->payload_offset();

    auto put_str = [&](const char* k, std::string val) {
      Value v;
      v.type = ValueType::STRING;
      v.s = std::move(val);
      sh.kv.emplace_back(k, std::move(v));
    };

    std::string model_type = ff->model_type();
    if (model_type.empty()) {
      const fs::path cfg_p = ff->folder() / "config.json";
      std::error_code ec;
      if (fs::is_regular_file(cfg_p, ec)) {
        ff->verify_used_source_file("config.json");
        std::ifstream cf(cfg_p, std::ios::binary);
        if (cf) {
          try {
            const auto j = nlohmann::json::parse(cf);
            if (j.is_object() && j.contains("model_type") && j["model_type"].is_string()) {
              model_type = j["model_type"].get<std::string>();
            }
          } catch (...) {}
        }
      }
    }
    if (model_type == "nemochonk" || model_type == "nemochonk_text") {
      put_str("general.architecture", "mistral5");
    } else if (!model_type.empty()) {
      put_str("general.architecture", model_type);
    }
    put_str("fitq.signature", ff->signature());
    put_str("fitq.weights_sha256", ff->weights_sha256());
    put_str("fitq.snapshot", ff->snapshot());

    sh.tensors.reserve(ff->records().size());
    for (const auto& rec : ff->records()) {
      TensorInfo ti;
      ti.name = rec.name;
      ti.shard = 0;
      ti.nbytes = rec.total_part_bytes;
      ti.n_elems = 1;
      // GGUF stores shape innermost-first; reverse from FITQ row-major [N, K] -> [K, N].
      for (auto it = rec.shape.rbegin(); it != rec.shape.rend(); ++it) {
        ti.shape.push_back(static_cast<uint64_t>(*it));
        ti.n_elems *= static_cast<uint64_t>(*it);
      }
      if (!rec.parts.empty()) {
        ti.offset = rec.parts.begin()->second.offset;
        ti.abs_offset = ff->payload_offset() + ti.offset;
      }
      if (rec.kind == fitq::StorageKind::Exact) {
        switch (rec.dtype) {
          case fitq::ExactDtype::F32: ti.type = static_cast<uint32_t>(GgmlType::F32); break;
          case fitq::ExactDtype::F16: ti.type = static_cast<uint32_t>(GgmlType::F16); break;
          case fitq::ExactDtype::BF16: ti.type = static_cast<uint32_t>(GgmlType::BF16); break;
          default: ti.type = static_cast<uint32_t>(GgmlType::F32); break;
        }
      } else if (rec.kind == fitq::StorageKind::Packed) {
        switch (rec.code) {
          case fitq::CodeType::T2: ti.type = static_cast<uint32_t>(GgmlType::FITQ_T2); break;
          case fitq::CodeType::T2P5: ti.type = static_cast<uint32_t>(GgmlType::FITQ_T2P5); break;
          case fitq::CodeType::T3: ti.type = static_cast<uint32_t>(GgmlType::FITQ_T3); break;
          case fitq::CodeType::T3P5: ti.type = static_cast<uint32_t>(GgmlType::FITQ_T3P5); break;
          case fitq::CodeType::T4: ti.type = static_cast<uint32_t>(GgmlType::FITQ_T4); break;
          case fitq::CodeType::T5: ti.type = static_cast<uint32_t>(GgmlType::FITQ_T5); break;
          default: ti.type = static_cast<uint32_t>(GgmlType::FITQ_T5); break;
        }
      } else {
        ti.type = static_cast<uint32_t>(GgmlType::Q8_0);
      }
      sh.tensors.push_back(std::move(ti));
    }
    mf.fitq_ = std::move(ff);
    mf.shards_.push_back(std::move(sh));
    for (size_t k = 0; k < mf.shards_[0].tensors.size(); ++k) {
      mf.by_name_.emplace(mf.shards_[0].tensors[k].name, std::make_pair(0, k));
    }
    return mf;
  }

  static const std::regex split(R"((.*)-(\d{5})-of-(\d{5})\.gguf)");
  std::smatch m;
  const auto u8name = path.filename().u8string();
  const std::string name(reinterpret_cast<const char*>(u8name.data()), u8name.size());
  std::vector<fs::path> files;
  if (std::regex_match(name, m, split)) {
    const int count = std::stoi(m[3].str());
    if (count <= 0) fail("invalid GGUF shard count {} in {}", count, name);
    for (int k = 1; k <= count; ++k) {
      char tail[32];
      std::snprintf(tail, sizeof tail, "-%05d-of-%05d.gguf", k, count);
      const std::string shard_u8 = m[1].str() + tail;
      files.push_back(path.parent_path() / fs::path(std::u8string(reinterpret_cast<const char8_t*>(shard_u8.data()), shard_u8.size())));
    }
  } else {
    files.push_back(path);
  }
  for (size_t k = 0; k < files.size(); ++k) {
    if (!fs::exists(files[k])) fail("missing shard {}", files[k].string());
    mf.shards_.push_back(read_shard(files[k], static_cast<int>(k)));
  }
  for (size_t s = 0; s < mf.shards_.size(); ++s)
    for (size_t k = 0; k < mf.shards_[s].tensors.size(); ++k) {
      const auto& t = mf.shards_[s].tensors[k];
      if (!mf.by_name_.emplace(t.name, std::make_pair(static_cast<int>(s), k)).second)
        fail("tensor {} appears in more than one shard", t.name);
    }
  return mf;
}

const Value* ModelFiles::kv(std::string_view key) const {
  for (const auto& sh : shards_)
    for (const auto& [k, v] : sh.kv)
      if (k == key) return &v;
  return nullptr;
}

const TensorInfo* ModelFiles::tensor(std::string_view name) const {
  auto it = by_name_.find(std::string(name));
  if (it == by_name_.end()) return nullptr;
  return &shards_[it->second.first].tensors[it->second.second];
}

std::vector<const TensorInfo*> ModelFiles::tensors() const {
  std::vector<const TensorInfo*> out;
  for (const auto& sh : shards_)
    for (const auto& t : sh.tensors) out.push_back(&t);
  return out;
}

const uint8_t* ModelFiles::tensor_data(const TensorInfo& t) const {
  if (fitq_) {
    fail("tensor_data: FITQ 1.0 tensor '{}' uses multi-part storage and cannot be read as a flat GGUF blob", t.name);
  }
  if (t.shard < 0 || static_cast<size_t>(t.shard) >= shards_.size() || !shards_[t.shard].map.data()) {
    fail("tensor_data: tensor '{}' references invalid shard {} or unmapped payload", t.name, t.shard);
  }
  return shards_[t.shard].map.data() + t.abs_offset;
}

std::vector<std::string> ModelFiles::validate() const {
  if (fitq_) {
    return fitq_->validate_all(false);
  }
  std::vector<std::string> problems;
  for (const auto& sh : shards_) {
    std::vector<const TensorInfo*> ts;
    for (const auto& t : sh.tensors) ts.push_back(&t);
    std::sort(ts.begin(), ts.end(), [](auto a, auto b) { return a->offset < b->offset; });
    uint64_t end = 0;
    for (size_t r = 0; r < ts.size(); ++r) {
      const auto* t = ts[r];
      if (t->offset < end) problems.push_back(std::format("{}: {} overlaps the tensor before it", sh.path.filename().string(), t->name));
      const uint64_t slot_end = (r + 1 < ts.size()) ? ts[r + 1]->offset : sh.file_size - sh.data_start;
      if (t->offset + t->nbytes > slot_end)
        problems.push_back(std::format("{}: {} ({} bytes) does not fit its slot", sh.path.filename().string(), t->name, t->nbytes));
      else if (!t->size_from_gap && slot_end - (t->offset + t->nbytes) >= sh.alignment)
        problems.push_back(std::format("{}: {} leaves {} unexplained bytes", sh.path.filename().string(), t->name,
                                       slot_end - (t->offset + t->nbytes)));
      end = t->offset + t->nbytes;
    }
    const uint64_t expect_end = sh.data_start + (ts.empty() ? 0 : align_up(end, 1));
    if (!ts.empty() && expect_end > sh.file_size)
      problems.push_back(std::format("{}: tensors run past the end of the file", sh.path.filename().string()));
    if (!ts.empty() && sh.file_size - expect_end >= sh.alignment)
      problems.push_back(std::format("{}: {} trailing bytes after the last tensor", sh.path.filename().string(),
                                     sh.file_size - expect_end));
  }
  return problems;
}

}  // namespace vx::gguf
