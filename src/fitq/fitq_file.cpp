#include "fitq/fitq_file.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <set>
#include <utility>

#include <nlohmann/json.hpp>

#include "core/error.h"
#include "core/sha256.h"

namespace fs = std::filesystem;

namespace vx::fitq {
namespace {

using json = nlohmann::json;

constexpr uint64_t align64(uint64_t x) { return (x + 63ULL) & ~63ULL; }

constexpr bool is_pow2_i64(int64_t x) { return x >= 1 && (x & (x - 1)) == 0; }

bool is_hex64_lower(std::string_view s) {
  if (s.size() != 64) return false;
  for (char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

bool is_valid_source_filename(std::string_view fn) {
  if (fn.empty() || fn == "." || fn == "..") return false;
  if (fn.size() >= 5 && fn.substr(fn.size() - 5) == ".fitq") return false;
  for (char c : fn) {
    const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                    c == '_' || c == '.' || c == '-';
    if (!ok) return false;
  }
  return true;
}

bool validate_utf8(std::string_view s) {
  const auto* p = reinterpret_cast<const uint8_t*>(s.data());
  const size_t n = s.size();
  for (size_t i = 0; i < n;) {
    const uint8_t b = p[i];
    if (b < 0x80u) {
      ++i;
      continue;
    }
    size_t need = 0;
    uint8_t lo = 0x80u, hi = 0xBFu;
    if (b >= 0xC2u && b <= 0xDFu) {
      need = 2;
    } else if (b >= 0xE0u && b <= 0xEFu) {
      need = 3;
      if (b == 0xE0u) lo = 0xA0u;
      if (b == 0xEDu) hi = 0x9Fu;
    } else if (b >= 0xF0u && b <= 0xF4u) {
      need = 4;
      if (b == 0xF0u) lo = 0x90u;
      if (b == 0xF4u) hi = 0x8Fu;
    } else {
      return false;
    }
    if (i + need > n) return false;
    for (size_t k = 1; k < need; ++k) {
      const uint8_t c = p[i + k];
      if (c < lo || c > hi) return false;
      lo = 0x80u;
      hi = 0xBFu;
    }
    i += need;
  }
  return true;
}

// Strict RFC 8259 JSON scanner that:
//   1) Rejects duplicate keys at EVERY object nesting depth (§11.1)
//   2) Rejects non-JSON constants (NaN/Infinity) and trailing garbage
//   3) Records exact stored-byte spans [start, end) of top-level keys and `meta` keys for §4.2.1 SHA-256 verification.
struct JsonSpan {
  size_t start = 0;
  size_t end = 0;
};

struct StrictJsonScanner {
  std::string_view s;
  size_t i = 0;
  std::map<std::string, JsonSpan> top_spans;
  std::map<std::string, JsonSpan> meta_spans;
  std::string error;

  void skip_ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
  }

  bool parse_string(std::string* decoded_out) {
    if (i >= s.size() || s[i] != '"') {
      error = "expected '\"'";
      return false;
    }
    ++i;
    if (decoded_out) decoded_out->clear();
    while (i < s.size()) {
      const unsigned char c = static_cast<unsigned char>(s[i++]);
      if (c == '"') return true;
      if (c < 0x20u) {
        error = "unescaped control character in JSON string";
        return false;
      }
      if (c == '\\') {
        if (i >= s.size()) {
          error = "unterminated escape in JSON string";
          return false;
        }
        const char e = s[i++];
        switch (e) {
          case '"': if (decoded_out) decoded_out->push_back('"'); break;
          case '\\': if (decoded_out) decoded_out->push_back('\\'); break;
          case '/': if (decoded_out) decoded_out->push_back('/'); break;
          case 'b': if (decoded_out) decoded_out->push_back('\b'); break;
          case 'f': if (decoded_out) decoded_out->push_back('\f'); break;
          case 'n': if (decoded_out) decoded_out->push_back('\n'); break;
          case 'r': if (decoded_out) decoded_out->push_back('\r'); break;
          case 't': if (decoded_out) decoded_out->push_back('\t'); break;
          case 'u': {
            if (i + 4 > s.size()) {
              error = "short \\u escape in JSON string";
              return false;
            }
            uint32_t cp = 0;
            for (int k = 0; k < 4; ++k) {
              const char h = s[i++];
              cp <<= 4;
              if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
              else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
              else {
                error = "invalid hex digit in \\u escape";
                return false;
              }
            }
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
              if (i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                i += 2;
                uint32_t lo = 0;
                for (int k = 0; k < 4; ++k) {
                  const char h = s[i++];
                  lo <<= 4;
                  if (h >= '0' && h <= '9') lo |= static_cast<uint32_t>(h - '0');
                  else if (h >= 'a' && h <= 'f') lo |= static_cast<uint32_t>(h - 'a' + 10);
                  else if (h >= 'A' && h <= 'F') lo |= static_cast<uint32_t>(h - 'A' + 10);
                  else {
                    error = "invalid hex digit in surrogate \\u escape";
                    return false;
                  }
                }
                if (lo < 0xDC00u || lo > 0xDFFFu) {
                  error = "invalid low surrogate in JSON string";
                  return false;
                }
                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
              } else {
                error = "unpaired high surrogate in JSON string";
                return false;
              }
            } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
              error = "unpaired low surrogate in JSON string";
              return false;
            }
            if (decoded_out) {
              if (cp < 0x80u) {
                decoded_out->push_back(static_cast<char>(cp));
              } else if (cp < 0x800u) {
                decoded_out->push_back(static_cast<char>(0xC0u | (cp >> 6)));
                decoded_out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
              } else if (cp < 0x10000u) {
                decoded_out->push_back(static_cast<char>(0xE0u | (cp >> 12)));
                decoded_out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                decoded_out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
              } else {
                decoded_out->push_back(static_cast<char>(0xF0u | (cp >> 18)));
                decoded_out->push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
                decoded_out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                decoded_out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
              }
            }
            break;
          }
          default:
            error = "invalid escape sequence in JSON string";
            return false;
        }
      } else {
        if (decoded_out) decoded_out->push_back(static_cast<char>(c));
      }
    }
    error = "unterminated JSON string";
    return false;
  }

  bool parse_number() {
    if (i < s.size() && s[i] == '-') ++i;
    if (i >= s.size()) {
      error = "unexpected EOF in number";
      return false;
    }
    if (s[i] == '0') {
      ++i;
    } else if (s[i] >= '1' && s[i] <= '9') {
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    } else {
      error = "invalid number";
      return false;
    }
    if (i < s.size() && s[i] == '.') {
      ++i;
      if (i >= s.size() || s[i] < '0' || s[i] > '9') {
        error = "invalid fractional number";
        return false;
      }
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
      ++i;
      if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
      if (i >= s.size() || s[i] < '0' || s[i] > '9') {
        error = "invalid exponent in number";
        return false;
      }
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    return true;
  }

  bool parse_object(int depth, bool is_meta) {
    if (depth > 64) {
      error = "JSON nesting too deep";
      return false;
    }
    ++i;  // skip '{'
    skip_ws();
    if (i < s.size() && s[i] == '}') {
      ++i;
      return true;
    }
    std::set<std::string> seen;
    std::string key;
    for (;;) {
      skip_ws();
      if (!parse_string(&key)) return false;
      if (!seen.insert(key).second) {
        error = std::format("duplicate key '{}'", key);
        return false;
      }
      skip_ws();
      if (i >= s.size() || s[i] != ':') {
        error = "expected ':' after object key";
        return false;
      }
      ++i;
      skip_ws();
      const size_t val_start = i;
      const bool child_is_meta = (depth == 0 && key == "meta");
      if (!parse_value(depth + 1, child_is_meta)) return false;
      const size_t val_end = i;
      if (depth == 0) {
        top_spans.emplace(key, JsonSpan{val_start, val_end});
      } else if (is_meta) {
        meta_spans.emplace(key, JsonSpan{val_start, val_end});
      }
      skip_ws();
      if (i >= s.size()) {
        error = "unterminated JSON object";
        return false;
      }
      if (s[i] == '}') {
        ++i;
        return true;
      }
      if (s[i] != ',') {
        error = "expected ',' or '}' in JSON object";
        return false;
      }
      ++i;
    }
  }

  bool parse_array(int depth) {
    if (depth > 64) {
      error = "JSON nesting too deep";
      return false;
    }
    ++i;  // skip '['
    skip_ws();
    if (i < s.size() && s[i] == ']') {
      ++i;
      return true;
    }
    for (;;) {
      skip_ws();
      if (!parse_value(depth + 1, false)) return false;
      skip_ws();
      if (i >= s.size()) {
        error = "unterminated JSON array";
        return false;
      }
      if (s[i] == ']') {
        ++i;
        return true;
      }
      if (s[i] != ',') {
        error = "expected ',' or ']' in JSON array";
        return false;
      }
      ++i;
    }
  }

  bool parse_value(int depth, bool is_meta) {
    skip_ws();
    if (i >= s.size()) {
      error = "unexpected EOF in JSON value";
      return false;
    }
    const char c = s[i];
    if (c == '{') return parse_object(depth, is_meta);
    if (c == '[') return parse_array(depth);
    if (c == '"') return parse_string(nullptr);
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
    if (s.substr(i, 4) == "true") {
      i += 4;
      return true;
    }
    if (s.substr(i, 5) == "false") {
      i += 5;
      return true;
    }
    if (s.substr(i, 4) == "null") {
      i += 4;
      return true;
    }
    error = std::format("unexpected JSON token starting at byte {}", i);
    return false;
  }

  bool scan_root_object() {
    skip_ws();
    if (i >= s.size() || s[i] != '{') {
      error = "header is not a JSON object";
      return false;
    }
    if (!parse_object(0, false)) return false;
    skip_ws();
    if (i != s.size()) {
      error = "trailing bytes after JSON header object";
      return false;
    }
    return true;
  }
};

bool is_json_int(const json& v) {
  return !v.is_boolean() && (v.is_number_integer() || v.is_number_unsigned());
}

int64_t get_json_int(const json& v, const std::string& field) {
  if (!is_json_int(v)) fail("fitq: {}: not an integer", field);
  if (v.is_number_unsigned()) {
    const uint64_t u = v.get<uint64_t>();
    if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      fail("fitq: {}: integer {} overflows int64", field, u);
    }
    return static_cast<int64_t>(u);
  }
  return v.get<int64_t>();
}

double get_json_real(const json& v, const std::string& field) {
  if (!v.is_number_float()) fail("fitq: {}: not a real", field);
  return v.get<double>();
}

constexpr std::array<CodeSpec, 7> kCodeSpecs = {{
    // §6.2: unified low-bit SyAv family
    {"t2", CodeType::T2, 4, 32, 8, 16, 32347, 126.35546875f, false, 0, 0, false, 0, 0},
    {"t2p5", CodeType::T2P5, 4, 32, 10, 20, 32347, 126.35546875f, false, 0, 0, false, 0, 0},
    {"t3", CodeType::T3, 4, 32, 12, 24, 32347, 126.35546875f, false, 0, 0, false, 0, 0},
    // §6.3: unified V=4 split-trellis family
    {"t3p5", CodeType::T3P5, 4, 24, 14, 28, 5376, 21.0f, true, 6, 2, true, 1, 4},
    {"t4", CodeType::T4, 4, 32, 16, 32, 7296, 28.5f, true, 8, 2, false, 1, 4},
    {"t5", CodeType::T5, 4, 32, 20, 40, 29312, 114.5f, true, 8, 3, false, 4, 7},
    {"t6", CodeType::T6, 4, 32, 24, 48, 28800, 112.5f, true, 8, 4, false, 4, 3},
}};

constexpr uint32_t kSyAvK[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
constexpr uint32_t kFitqK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constexpr uint32_t kFitqK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

inline uint32_t read_u32_le(const uint8_t* p) {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline uint16_t read_u16_le(const uint8_t* p) {
  uint16_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline uint64_t read_u64_le(const uint8_t* p) {
  uint64_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

// Extract L-bit MSB-first tail-biting window at step t of an ns-step ring (B = ns * kS_step bits).
inline uint32_t extract_window_ring(const uint32_t* words, int nw, int ns, int kS_step, int L, int t) {
  const int B = ns * kS_step;
  int s0 = (t + 1) * kS_step - L;
  s0 %= B;
  if (s0 < 0) s0 += B;
  if (B == 32 * nw) {
    const int j = s0 >> 5;
    const int off = s0 & 31;
    const uint64_t hi = words[j];
    const uint64_t lo = words[(j + 1 == nw) ? 0 : (j + 1)];
    const uint64_t comb = (hi << 32) | lo;
    const uint64_t mask = (L == 32) ? 0xFFFFFFFFULL : ((1ULL << L) - 1ULL);
    return static_cast<uint32_t>((comb >> (64 - off - L)) & mask);
  }
  uint32_t acc = 0;
  for (int k = 0; k < L; ++k) {
    int pos = s0 + k;
    if (pos >= B) pos -= B;
    const uint32_t bit = (words[pos >> 5] >> (31 - (pos & 31))) & 1u;
    acc = (acc << 1) | bit;
  }
  return acc;
}

inline uint32_t extract_fine_word(const uint32_t* wf, int t, int f_bits) {
  if (f_bits == 2) {
    return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
  }
  if (f_bits == 4) {
    return (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
  }
  // f_bits == 3 (§6.3: 8 steps packed across 3 u32 words per lane)
  const int g = t >> 3;
  const int s = t & 7;
  const uint32_t w0 = wf[3 * g];
  const uint32_t w1 = wf[3 * g + 1];
  const uint32_t w2 = wf[3 * g + 2];
  switch (s) {
    case 0: return w0 & 0x07070707u;
    case 1: return (w0 >> 3) & 0x07070707u;
    case 2: return w1 & 0x07070707u;
    case 3: return (w1 >> 3) & 0x07070707u;
    case 4: return w2 & 0x07070707u;
    case 5: return (w2 >> 3) & 0x07070707u;
    case 6: return ((w0 >> 6) & 0x03030303u) | ((w1 >> 4) & 0x04040404u);
    default: return ((w1 >> 7) & 0x01010101u) | ((w2 >> 5) & 0x06060606u);
  }
}

std::map<std::string, uint64_t> expected_part_sizes(const TensorRecord& rec) {
  std::map<std::string, uint64_t> out;
  switch (rec.kind) {
    case StorageKind::Packed: {
      const auto* cs = code_spec(rec.code);
      const auto checked_mul = [&](uint64_t a, uint64_t b, const char* what) -> uint64_t {
        if (b != 0 && a > (std::numeric_limits<uint64_t>::max() / b)) {
          fail("fitq: tensors['{}'].shape overflows {} size", rec.name, what);
        }
        return a * b;
      };
      const uint64_t N = static_cast<uint64_t>(rec.shape[0]);
      const uint64_t K = static_cast<uint64_t>(rec.shape[1]);
      out["s_row"] = checked_mul(2ULL, N, "s_row");
      out["streams"] = checked_mul(checked_mul(N / 16ULL, K / 16ULL, "streams"),
                                   checked_mul(static_cast<uint64_t>(cs->W), 4ULL, "streams"),
                                   "streams");
      if (rec.rot_out > 1) out["out_signs"] = checked_mul(4ULL, (N + 31ULL) / 32ULL, "out_signs");
      return out;
    }
    case StorageKind::Plain8: {
      const uint64_t N = static_cast<uint64_t>(rec.shape[0]);
      const uint64_t K = static_cast<uint64_t>(rec.shape[1]);
      if (N > (std::numeric_limits<uint64_t>::max() / 2ULL) || (K != 0 && N > (std::numeric_limits<uint64_t>::max() / K))) {
        fail("fitq: tensors['{}'].shape overflows plain8 part size", rec.name);
      }
      out["s_row"] = 2ULL * N;
      out["u8"] = N * K;
      if (rec.rot_out > 1) out["out_signs"] = 4ULL * ((N + 31ULL) / 32ULL);
      return out;
    }
    case StorageKind::Int8Row: {
      const uint64_t R = static_cast<uint64_t>(rec.shape[0]);
      const uint64_t d = static_cast<uint64_t>(rec.shape[1]);
      if (R > (std::numeric_limits<uint64_t>::max() / 2ULL) || (d != 0 && R > (std::numeric_limits<uint64_t>::max() / d))) {
        fail("fitq: tensors['{}'].shape overflows int8row part size", rec.name);
      }
      out["scale"] = 2ULL * R;
      out["u8"] = R * d;
      return out;
    }
    case StorageKind::PackedRow: {
      const auto* cs = code_spec(rec.code);
      const uint64_t R = static_cast<uint64_t>(rec.shape[0]);
      const int d = static_cast<int>(rec.shape[1]);
      const uint64_t rw = static_cast<uint64_t>(row_words_for_width(d, *cs));
      if (R > (std::numeric_limits<uint64_t>::max() / 4ULL) || (rw != 0 && (4ULL * R) > (std::numeric_limits<uint64_t>::max() / rw))) {
        fail("fitq: tensors['{}'].shape overflows packedrow part size", rec.name);
      }
      out["scale"] = 2ULL * R;
      out["streams"] = 4ULL * R * rw;
      return out;
    }
    case StorageKind::Exact: {
      const uint64_t eb = exact_dtype_bytes(rec.dtype);
      const uint64_t max_elems = (eb > 0) ? (std::numeric_limits<uint64_t>::max() / eb) : 0ULL;
      uint64_t elems = 1;
      for (int64_t dim : rec.shape) {
        if (dim < 1) fail("fitq: tensors['{}'].shape has non-positive dimension", rec.name);
        const uint64_t ud = static_cast<uint64_t>(dim);
        if (elems > max_elems / ud) {
          fail("fitq: tensors['{}'].shape overflows element count", rec.name);
        }
        elems *= ud;
      }
      out["data"] = elems * eb;
      return out;
    }
    case StorageKind::Signs: {
      const uint64_t n = static_cast<uint64_t>(rec.n);
      out["bits"] = 4ULL * ((n + 31ULL) / 32ULL);
      return out;
    }
    default:
      return out;
  }
}

void bind_fast_spans(TensorRecord& rec) {
  auto grab = [&](const char* key, bool& has, PartSpan& dst) {
    auto it = rec.parts.find(key);
    if (it != rec.parts.end()) {
      has = true;
      dst = it->second;
    }
  };
  grab("streams", rec.has_streams, rec.streams);
  grab("u8", rec.has_u8, rec.u8);
  grab("s_row", rec.has_s_row, rec.s_row);
  grab("scale", rec.has_scale, rec.scale);
  grab("out_signs", rec.has_out_signs, rec.out_signs);
  grab("data", rec.has_data, rec.data);
  grab("bits", rec.has_bits, rec.bits);
}

}  // namespace

const CodeSpec* code_spec(CodeType code) {
  const auto idx = static_cast<size_t>(code);
  if (idx == 0 || idx > kCodeSpecs.size()) return nullptr;
  return &kCodeSpecs[idx - 1];
}

const CodeSpec* code_spec_by_name(std::string_view name) {
  for (const auto& cs : kCodeSpecs) {
    if (name == cs.name) return &cs;
  }
  return nullptr;
}

int row_words_for_width(int d, const CodeSpec& cs) {
  const int nfull = d / 256;
  const int r = d % 256;
  const int tail_bits = (r / cs.V) * cs.kS;
  return nfull * cs.W + (tail_bits + 31) / 32;
}

const char* storage_kind_name(StorageKind k) {
  switch (k) {
    case StorageKind::Packed: return "packed";
    case StorageKind::Plain8: return "plain8";
    case StorageKind::Int8Row: return "int8row";
    case StorageKind::PackedRow: return "packedrow";
    case StorageKind::Exact: return "exact";
    case StorageKind::Signs: return "signs";
    default: return "unknown";
  }
}

const char* exact_dtype_name(ExactDtype d) {
  switch (d) {
    case ExactDtype::BOOL: return "BOOL";
    case ExactDtype::U8: return "U8";
    case ExactDtype::I8: return "I8";
    case ExactDtype::U16: return "U16";
    case ExactDtype::I16: return "I16";
    case ExactDtype::U32: return "U32";
    case ExactDtype::I32: return "I32";
    case ExactDtype::U64: return "U64";
    case ExactDtype::I64: return "I64";
    case ExactDtype::F16: return "F16";
    case ExactDtype::BF16: return "BF16";
    case ExactDtype::F32: return "F32";
    case ExactDtype::F64: return "F64";
    case ExactDtype::F8_E4M3: return "F8_E4M3";
    case ExactDtype::F8_E5M2: return "F8_E5M2";
    default: return "UNKNOWN";
  }
}

ExactDtype parse_exact_dtype(std::string_view name) {
  if (name == "BOOL") return ExactDtype::BOOL;
  if (name == "U8") return ExactDtype::U8;
  if (name == "I8") return ExactDtype::I8;
  if (name == "U16") return ExactDtype::U16;
  if (name == "I16") return ExactDtype::I16;
  if (name == "U32") return ExactDtype::U32;
  if (name == "I32") return ExactDtype::I32;
  if (name == "U64") return ExactDtype::U64;
  if (name == "I64") return ExactDtype::I64;
  if (name == "F16") return ExactDtype::F16;
  if (name == "BF16") return ExactDtype::BF16;
  if (name == "F32") return ExactDtype::F32;
  if (name == "F64") return ExactDtype::F64;
  if (name == "F8_E4M3") return ExactDtype::F8_E4M3;
  if (name == "F8_E5M2") return ExactDtype::F8_E5M2;
  return ExactDtype::Unknown;
}

size_t exact_dtype_bytes(ExactDtype d) {
  switch (d) {
    case ExactDtype::BOOL:
    case ExactDtype::U8:
    case ExactDtype::I8:
    case ExactDtype::F8_E4M3:
    case ExactDtype::F8_E5M2: return 1;
    case ExactDtype::U16:
    case ExactDtype::I16:
    case ExactDtype::F16:
    case ExactDtype::BF16: return 2;
    case ExactDtype::U32:
    case ExactDtype::I32:
    case ExactDtype::F32: return 4;
    case ExactDtype::U64:
    case ExactDtype::I64:
    case ExactDtype::F64: return 8;
    default: return 0;
  }
}

bool FitqFile::is_fitq_path(const fs::path& path) {
  std::error_code ec;
  if (fs::is_directory(path, ec)) {
    for (const auto& ent : fs::directory_iterator(path, ec)) {
      if (ent.is_regular_file(ec) && ent.path().extension() == ".fitq") return true;
    }
    return false;
  }
  if (path.extension() == ".fitq") return true;
  if (fs::is_regular_file(path, ec)) {
    std::ifstream in(path, std::ios::binary);
    char magic[4] = {};
    if (in.read(magic, 4) && std::memcmp(magic, "FITQ", 4) == 0) return true;
  }
  return false;
}

FitqFile FitqFile::open(const fs::path& input_path, const OpenOptions& opt) {
  FitqFile ff;
  std::error_code ec;
  if (fs::is_directory(input_path, ec)) {
    ff.is_folder_ = true;
    ff.folder_ = fs::absolute(input_path, ec);
    if (ec) ff.folder_ = input_path;
    std::vector<fs::path> fitqs;
    for (const auto& ent : fs::directory_iterator(input_path, ec)) {
      if (ent.is_regular_file(ec) && ent.path().extension() == ".fitq") {
        fitqs.push_back(ent.path());
      }
    }
    std::sort(fitqs.begin(), fitqs.end());
    if (fitqs.empty()) {
      fail("fitq: folder: no .fitq file in '{}'", platform::path_to_utf8(input_path));
    }
    if (fitqs.size() >= 2) {
      fail("fitq: folder: ambiguous FITQ folder with {} .fitq files in '{}'",
           fitqs.size(), platform::path_to_utf8(input_path));
    }
    ff.path_ = fitqs[0];
  } else {
    ff.is_folder_ = false;
    ff.path_ = input_path;
    const fs::path abs_p = fs::absolute(input_path, ec);
    ff.folder_ = ec ? input_path.parent_path() : abs_p.parent_path();
  }

  ff.map_ = platform::MappedFile(ff.path_);
  ff.file_size_ = ff.map_.size();
  const uint8_t* raw = ff.map_.data();
  if (ff.file_size_ < 16) {
    fail("fitq: prefix: file shorter than 16 bytes ({})", platform::path_to_utf8(ff.path_));
  }
  if (std::memcmp(raw, "FITQ", 4) != 0) {
    fail("fitq: magic: not a FITQ container ('{}')", platform::path_to_utf8(ff.path_));
  }
  const uint32_t cver = read_u32_le(raw + 4);
  if (cver != 1u) {
    fail("fitq: container version: {} != 1", cver);
  }
  const uint64_t H = read_u64_le(raw + 8);
  if (H > ff.file_size_ - 16ULL) {
    fail("fitq: header length: 16 + {} runs past end of file ({})", H, ff.file_size_);
  }
  if (((16ULL + H) & 63ULL) != 0ULL) {
    fail("fitq: header length: 16 + {} is not a multiple of 64", H);
  }
  ff.header_bytes_ = H;
  ff.payload_offset_ = 16ULL + H;

  // Strip trailing ASCII space (0x20) padding and verify minimal padding (§3.1 / §3.2).
  size_t text_len = static_cast<size_t>(H);
  while (text_len > 0 && raw[16 + text_len - 1] == 0x20u) --text_len;
  if (align64(16ULL + static_cast<uint64_t>(text_len)) - 16ULL != H) {
    fail("fitq: header padding: H = {} is not minimal for {}-byte JSON text", H, text_len);
  }
  ff.header_text_.assign(reinterpret_cast<const char*>(raw + 16), text_len);
  if (!validate_utf8(ff.header_text_)) {
    fail("fitq: header JSON: invalid UTF-8");
  }

  // Strict RFC 8259 duplicate-key check + stored-byte span extraction.
  StrictJsonScanner sc;
  sc.s = ff.header_text_;
  if (!sc.scan_root_object()) {
    fail("fitq: header JSON: {}", sc.error);
  }

  json hdr;
  try {
    hdr = json::parse(ff.header_text_);
  } catch (const std::exception& e) {
    fail("fitq: header JSON: {}", e.what());
  }
  if (!hdr.is_object()) fail("fitq: header: not a JSON object");

  // Top-level keys must be exactly {"format", "meta", "tensors", "version"} (§11.1).
  if (hdr.size() != 4 || !hdr.contains("format") || !hdr.contains("meta") ||
      !hdr.contains("tensors") || !hdr.contains("version")) {
    fail("fitq: header keys: must be exactly ['format', 'meta', 'tensors', 'version']");
  }
  if (!hdr["format"].is_string() || hdr["format"].get<std::string>() != "FITQ") {
    fail("fitq: format: must be 'FITQ'");
  }
  if (!is_json_int(hdr["version"]) || get_json_int(hdr["version"], "version") != 1) {
    fail("fitq: version: must be integer 1");
  }
  const json& meta = hdr["meta"];
  const json& tensors = hdr["tensors"];
  if (!meta.is_object()) fail("fitq: meta: not an object");
  if (!tensors.is_object() || tensors.empty()) fail("fitq: tensors: missing, not an object, or empty");

  // Forbidden 1.0 keys & required integrity keys (§4.2.1 / §11.1).
  if (meta.contains("sizes")) fail("fitq: meta.sizes: not allowed in a FITQ 1.0 header");
  if (meta.contains("stats")) fail("fitq: meta.stats: not allowed in a FITQ 1.0 header");
  for (const char* ik : {"tensor_sha256", "weights_sha256", "signature"}) {
    if (!meta.contains(ik)) fail("fitq: meta.{}: missing integrity key", ik);
  }
  if (meta.contains("snapshot") && meta["snapshot"].is_string()) {
    ff.snapshot_ = meta["snapshot"].get<std::string>();
  } else {
    ff.snapshot_ = "1.0";
  }
  if (meta.contains("activation_route") && meta["activation_route"].is_string()) {
    ff.activation_route_ = meta["activation_route"].get<std::string>();
  }
  if (meta.contains("model") && meta["model"].is_object()) {
    ff.meta_model_json_ = meta["model"].dump();
    if (meta["model"].contains("model_type") && meta["model"]["model_type"].is_string()) {
      ff.model_type_ = meta["model"]["model_type"].get<std::string>();
    } else if (meta["model"].contains("arch") && meta["model"]["arch"].is_string()) {
      ff.model_type_ = meta["model"]["arch"].get<std::string>();
    }
  }

  // meta.names (§4.2.3)
  if (!meta.contains("names") || !meta["names"].is_object()) {
    fail("fitq: meta.names: missing or not an object");
  }
  const json& mn = meta["names"];
  if (mn.size() != 4 || !mn.contains("embedding") || !mn.contains("experts") ||
      !mn.contains("head") || !mn.contains("layers")) {
    fail("fitq: meta.names: must have exactly keys embedding, experts, head, layers");
  }
  auto req_nonempty_str = [&](const json& obj, const char* k) -> std::string {
    if (!obj[k].is_string() || obj[k].get<std::string>().empty()) {
      fail("fitq: meta.names.{}: non-empty string required", k);
    }
    return obj[k].get<std::string>();
  };
  ff.names_.embedding = req_nonempty_str(mn, "embedding");
  ff.names_.experts = req_nonempty_str(mn, "experts");
  ff.names_.head = req_nonempty_str(mn, "head");
  ff.names_.layers = req_nonempty_str(mn, "layers");

  // Verify meta.signature and meta.weights_sha256 over exact stored header bytes (§4.2.1).
  if (!meta["signature"].is_string() || !is_hex64_lower(meta["signature"].get<std::string>())) {
    fail("fitq: meta.signature: not 64 lowercase hex digits");
  }
  if (!meta["weights_sha256"].is_string() || !is_hex64_lower(meta["weights_sha256"].get<std::string>())) {
    fail("fitq: meta.weights_sha256: not 64 lowercase hex digits");
  }
  ff.signature_ = meta["signature"].get<std::string>();
  ff.weights_sha256_ = meta["weights_sha256"].get<std::string>();

  const json& tsha = meta["tensor_sha256"];
  if (!tsha.is_object() || tsha.size() != tensors.size()) {
    fail("fitq: meta.tensor_sha256: must be an object with exactly the names of tensors");
  }
  for (auto it = tensors.begin(); it != tensors.end(); ++it) {
    auto tit = tsha.find(it.key());
    if (tit == tsha.end() || !tit.value().is_string() || !is_hex64_lower(tit.value().get<std::string>())) {
      fail("fitq: meta.tensor_sha256['{}']: missing or not 64 lowercase hex digits", it.key());
    }
  }

  // weights_sha256 = sha256('{"tensor_sha256":' + raw(meta.tensor_sha256) + ',"tensors":' + raw(tensors) + '}')
  {
    const auto it_ts = sc.meta_spans.find("tensor_sha256");
    const auto it_tr = sc.top_spans.find("tensors");
    const auto it_sg = sc.meta_spans.find("signature");
    if (it_ts == sc.meta_spans.end() || it_tr == sc.top_spans.end() || it_sg == sc.meta_spans.end()) {
      fail("fitq: header JSON: internal span lookup failed");
    }
    const JsonSpan sp_ts = it_ts->second;
    const JsonSpan sp_tr = it_tr->second;
    const JsonSpan sp_sg = it_sg->second;

    core::Sha256 ws;
    constexpr std::string_view kPfx1 = "{\"tensor_sha256\":";
    constexpr std::string_view kPfx2 = ",\"tensors\":";
    constexpr std::string_view kSfx = "}";
    ws.update(kPfx1.data(), kPfx1.size());
    ws.update(ff.header_text_.data() + sp_ts.start, sp_ts.end - sp_ts.start);
    ws.update(kPfx2.data(), kPfx2.size());
    ws.update(ff.header_text_.data() + sp_tr.start, sp_tr.end - sp_tr.start);
    ws.update(kSfx.data(), kSfx.size());
    const std::string got_w = ws.hex();
    if (got_w != ff.weights_sha256_) {
      fail("fitq: meta.weights_sha256: mismatch (header '{}', computed '{}')", ff.weights_sha256_, got_w);
    }

    // signature = sha256(header_text[:sg.start+1] + "0"*64 + header_text[sg.end-1:])
    if (sp_sg.end - sp_sg.start != 66 || ff.header_text_[sp_sg.start] != '"' ||
        ff.header_text_[sp_sg.end - 1] != '"') {
      fail("fitq: meta.signature: stored span is not a 64-char quoted hex string");
    }
    core::Sha256 ss;
    static constexpr char kZeros64[65] =
        "0000000000000000000000000000000000000000000000000000000000000000";
    ss.update(ff.header_text_.data(), sp_sg.start + 1);
    ss.update(kZeros64, 64);
    ss.update(ff.header_text_.data() + (sp_sg.end - 1), ff.header_text_.size() - (sp_sg.end - 1));
    const std::string got_sig = ss.hex();
    if (got_sig != ff.signature_) {
      fail("fitq: meta.signature: mismatch (header '{}', computed '{}')", ff.signature_, got_sig);
    }
  }

  // Parse all tensor records in sorted name order (§3.3).
  std::vector<std::string> sorted_names;
  sorted_names.reserve(tensors.size());
  for (auto it = tensors.begin(); it != tensors.end(); ++it) sorted_names.push_back(it.key());
  std::sort(sorted_names.begin(), sorted_names.end());

  ff.records_.reserve(sorted_names.size());
  ff.by_name_.reserve(sorted_names.size());

  // First pass: parse common keys, kind, parts, and per-kind fields (before cross-referencing sign_in).
  static const std::set<std::string> kCommon = {"kind", "layer", "role", "shape", "parts"};
  static const std::map<StorageKind, std::set<std::string>> kKindExtra = {
      {StorageKind::Packed, {"code", "effort", "unit", "centre", "L", "kS", "V", "rot_in", "rot_out", "sign_in"}},
      {StorageKind::Plain8, {"rot_in", "rot_out", "sign_in"}},
      {StorageKind::Int8Row, {}},
      {StorageKind::PackedRow, {"code", "effort", "unit", "centre", "L", "kS", "V"}},
      {StorageKind::Exact, {"dtype"}},
      {StorageKind::Signs, {"n", "block"}},
  };

  for (const std::string& name : sorted_names) {
    const json& rj = tensors.at(name);
    const std::string f = std::format("tensors['{}']", name);
    if (!rj.is_object()) fail("fitq: {}: record is not an object", f);
    if (!rj.contains("kind") || !rj["kind"].is_string()) fail("fitq: {}.kind: not a string", f);
    for (const std::string& ck : kCommon) {
      if (!rj.contains(ck)) fail("fitq: {}: common key '{}' missing", f, ck);
    }

    TensorRecord rec;
    rec.name = name;
    const int64_t lyr = get_json_int(rj["layer"], f + ".layer");
    if (lyr < std::numeric_limits<int>::min() || lyr > std::numeric_limits<int>::max()) {
      fail("fitq: {}.layer: out of int range", f);
    }
    rec.layer = static_cast<int>(lyr);
    if (!rj["role"].is_string()) fail("fitq: {}.role: not a string", f);
    rec.role = rj["role"].get<std::string>();

    if (!rj["shape"].is_array()) fail("fitq: {}.shape: not a list", f);
    rec.shape.reserve(rj["shape"].size());
    for (const auto& s_el : rj["shape"]) {
      const int64_t d = get_json_int(s_el, f + ".shape");
      if (d < 0) fail("fitq: {}.shape: negative entry {}", f, d);
      rec.shape.push_back(d);
    }

    if (!rj["parts"].is_object()) fail("fitq: {}.parts: not an object", f);
    for (auto pit = rj["parts"].begin(); pit != rj["parts"].end(); ++pit) {
      const json& pv = pit.value();
      if (!pv.is_array() || pv.size() != 2) {
        fail("fitq: {}.parts['{}']: not [integer, integer]", f, pit.key());
      }
      const int64_t off = get_json_int(pv[0], f + ".parts['" + pit.key() + "'][0]");
      const int64_t nb = get_json_int(pv[1], f + ".parts['" + pit.key() + "'][1]");
      if (off < 0 || nb < 0) {
        fail("fitq: {}.parts['{}']: negative offset/nbytes", f, pit.key());
      }
      rec.parts.emplace(pit.key(), PartSpan{static_cast<uint64_t>(off), static_cast<uint64_t>(nb)});
      rec.total_part_bytes += static_cast<uint64_t>(nb);
    }

    const std::string kind_s = rj["kind"].get<std::string>();
    if (kind_s == "packed") rec.kind = StorageKind::Packed;
    else if (kind_s == "plain8") rec.kind = StorageKind::Plain8;
    else if (kind_s == "int8row") rec.kind = StorageKind::Int8Row;
    else if (kind_s == "packedrow") rec.kind = StorageKind::PackedRow;
    else if (kind_s == "exact") rec.kind = StorageKind::Exact;
    else if (kind_s == "signs") rec.kind = StorageKind::Signs;
    else {
      rec.kind = StorageKind::Unknown;
      rec.unknown_reason = std::format("kind: unknown kind '{}'", kind_s);
    }

    if (!rec.is_unknown()) {
      const auto& extra = kKindExtra.at(rec.kind);
      for (const std::string& req_k : extra) {
        if (!rj.contains(req_k)) fail("fitq: {}: missing required key '{}'", f, req_k);
      }
      for (auto kit = rj.begin(); kit != rj.end(); ++kit) {
        if (!kCommon.count(kit.key()) && !extra.count(kit.key())) {
          rec.unknown_reason = std::format("{}: key not defined for kind {}", kit.key(), kind_s);
          break;
        }
      }
    }

    if (!rec.is_unknown() && (rec.kind == StorageKind::Packed || rec.kind == StorageKind::PackedRow)) {
      if (!rj["code"].is_string()) fail("fitq: {}.code: not a string", f);
      const std::string cs_name = rj["code"].get<std::string>();
      const CodeSpec* cs = code_spec_by_name(cs_name);
      if (!cs) {
        rec.unknown_reason = std::format("code: unknown code type '{}'", cs_name);
      } else {
        rec.code = cs->code;
        if (!rj["effort"].is_string()) fail("fitq: {}.effort: not a string", f);
        rec.effort = rj["effort"].get<std::string>();
        const int64_t jL = get_json_int(rj["L"], f + ".L");
        const int64_t jkS = get_json_int(rj["kS"], f + ".kS");
        const int64_t jV = get_json_int(rj["V"], f + ".V");
        if (jL != cs->L) fail("fitq: {}.L: {} != {} constant {}", f, jL, cs_name, cs->L);
        if (jkS != cs->kS) fail("fitq: {}.kS: {} != {} constant {}", f, jkS, cs_name, cs->kS);
        if (jV != cs->V) fail("fitq: {}.V: {} != {} constant {}", f, jV, cs_name, cs->V);
        rec.L = static_cast<int>(jL);
        rec.kS = static_cast<int>(jkS);
        rec.V = static_cast<int>(jV);

        const double jc = get_json_real(rj["centre"], f + ".centre");
        if (jc != static_cast<double>(cs->c256) / 256.0) {
          fail("fitq: {}.centre: {} != {} constant {}", f, jc, cs_name, static_cast<double>(cs->c256) / 256.0);
        }
        rec.centre = jc;

        const double ju = get_json_real(rj["unit"], f + ".unit");
        if (!std::isfinite(ju) || ju <= 0.0) {
          fail("fitq: {}.unit: {} is not finite and positive", f, ju);
        }
        const float uf = static_cast<float>(ju);
        if (static_cast<double>(uf) != ju) {
          fail("fitq: {}.unit: {:.17g} is not exactly an fp32 value", f, ju);
        }
        rec.unit = uf;
      }
    }

    if (!rec.is_unknown() && rec.kind == StorageKind::Exact) {
      if (!rj["dtype"].is_string()) fail("fitq: {}.dtype: not a string", f);
      const std::string dt = rj["dtype"].get<std::string>();
      rec.dtype = parse_exact_dtype(dt);
      if (rec.dtype == ExactDtype::Unknown) {
        rec.unknown_reason = std::format("dtype: unknown dtype '{}'", dt);
      } else {
        uint64_t prod = 1;
        const uint64_t eb = exact_dtype_bytes(rec.dtype);
        const uint64_t max_elems = (eb > 0) ? (std::numeric_limits<uint64_t>::max() / eb) : 0ULL;
        for (int64_t dim : rec.shape) {
          if (dim < 1) fail("fitq: {}.shape: exact tensor has non-positive dimension", f);
          const uint64_t ud = static_cast<uint64_t>(dim);
          if (prod > max_elems / ud) fail("fitq: {}.shape: exact tensor size overflows uint64", f);
          prod *= ud;
        }
      }
    }

    if (!rec.is_unknown() && (rec.kind == StorageKind::Packed || rec.kind == StorageKind::Plain8)) {
      if (rec.shape.size() != 2 || rec.shape[0] < 16 || rec.shape[1] < 16 ||
          (rec.shape[0] % 16) != 0 || (rec.shape[1] % 16) != 0) {
        fail("fitq: {}.shape: must be [N, K] with N, K positive multiples of 16", f);
      }
      const int64_t N = rec.shape[0];
      const int64_t K = rec.shape[1];
      const int64_t ri = get_json_int(rj["rot_in"], f + ".rot_in");
      const int64_t ro = get_json_int(rj["rot_out"], f + ".rot_out");
      if (!is_pow2_i64(ri) || (K % ri) != 0) {
        fail("fitq: {}.rot_in: {} is not a power of two dividing K={}", f, ri, K);
      }
      if (!is_pow2_i64(ro) || (N % ro) != 0) {
        fail("fitq: {}.rot_out: {} is not a power of two dividing N={}", f, ro, N);
      }
      rec.rot_in = static_cast<int>(ri);
      rec.rot_out = static_cast<int>(ro);
      const json& si = rj["sign_in"];
      if (!si.is_null() && !si.is_string()) fail("fitq: {}.sign_in: not a string or null", f);
      if (si.is_null() != (rec.rot_in == 1)) {
        fail("fitq: {}.sign_in: mismatch with rot_in={}", f, rec.rot_in);
      }
      if (si.is_string()) rec.sign_in = si.get<std::string>();
    }

    if (!rec.is_unknown() && (rec.kind == StorageKind::Int8Row || rec.kind == StorageKind::PackedRow)) {
      if (rec.shape.size() != 2 || rec.shape[0] < 1 || rec.shape[1] < 1) {
        fail("fitq: {}.shape: must be [R, d] with R, d >= 1", f);
      }
      if (rec.kind == StorageKind::PackedRow && (rec.shape[1] % 32) != 0) {
        fail("fitq: {}.shape: packedrow width d={} is not a multiple of 32", f, rec.shape[1]);
      }
    }

    if (!rec.is_unknown() && rec.kind == StorageKind::Signs) {
      const int64_t n = get_json_int(rj["n"], f + ".n");
      const int64_t b = get_json_int(rj["block"], f + ".block");
      if (n < 1 || rec.shape.size() != 1 || rec.shape[0] != n) {
        fail("fitq: {}.n: n={} does not match 1D shape", f, n);
      }
      if (!is_pow2_i64(b) || (n % b) != 0) {
        fail("fitq: {}.block: {} is not a power of two dividing n={}", f, b, n);
      }
      rec.n = n;
      rec.block = static_cast<int>(b);
    }

    if (!rec.is_unknown()) {
      const auto want_parts = expected_part_sizes(rec);
      for (const auto& [pn, nb] : want_parts) {
        auto pit = rec.parts.find(pn);
        if (pit == rec.parts.end()) {
          fail("fitq: {}.parts: missing required part '{}'", f, pn);
        }
        if (pit->second.nbytes != nb) {
          fail("fitq: {}.parts['{}']: nbytes {} != expected {}", f, pn, pit->second.nbytes, nb);
        }
      }
      if (rec.parts.size() != want_parts.size()) {
        for (const auto& [pn, _] : rec.parts) {
          if (!want_parts.count(pn)) {
            rec.unknown_reason = std::format("parts['{}']: part not defined for kind {}", pn, kind_s);
            break;
          }
        }
      }
    }

    if (rec.is_unknown()) {
      ff.skipped_.emplace(name, rec.unknown_reason);
    } else {
      bind_fast_spans(rec);
    }
    ff.by_name_.emplace(name, ff.records_.size());
    ff.records_.push_back(std::move(rec));
  }

  // Cross-reference sign_in -> signs record (§11.1).
  for (const auto& rec : ff.records_) {
    if (rec.is_unknown()) continue;
    if ((rec.kind == StorageKind::Packed || rec.kind == StorageKind::Plain8) && rec.rot_in > 1) {
      const TensorRecord* sr = ff.find(rec.sign_in);
      if (!sr || sr->kind != StorageKind::Signs || sr->is_unknown()) {
        fail("fitq: tensors['{}'].sign_in: '{}' names no signs record", rec.name, rec.sign_in);
      }
      if (sr->n != rec.shape[1] || sr->block != rec.rot_in) {
        fail("fitq: tensors['{}'].sign_in: '{}' has n={}, block={}, expected n={}, block={}",
             rec.name, rec.sign_in, sr->n, sr->block, rec.shape[1], rec.rot_in);
      }
    }
  }

  // §3.3 Layout check: every part in sorted (tensor_name, part_name) order, 64B-aligned, zero gaps, no tail bytes.
  const uint64_t plen = ff.file_size_ - ff.payload_offset_;
  const uint8_t* pbase = raw + ff.payload_offset_;
  uint64_t end = 0;
  bool first = true;
  for (const auto& rec : ff.records_) {
    for (const auto& [pn, sp] : rec.parts) {
      const uint64_t want = first ? 0ULL : align64(end);
      first = false;
      if (sp.offset != want) {
        fail("fitq: tensors['{}'].parts['{}']: offset {} != expected {} (misaligned, overlapping, or out of order)",
             rec.name, pn, sp.offset, want);
      }
      if (sp.nbytes > plen || sp.offset > plen - sp.nbytes) {
        fail("fitq: tensors['{}'].parts['{}']: [{}, {}] runs past end of payload ({})",
             rec.name, pn, sp.offset, sp.nbytes, plen);
      }
      for (uint64_t g = end; g < sp.offset; ++g) {
        if (pbase[g] != 0u) {
          fail("fitq: tensors['{}'].parts['{}']: non-zero gap byte before part at payload offset {}",
               rec.name, pn, g);
        }
      }
      end = sp.offset + sp.nbytes;
    }
  }
  if (plen != end) {
    fail("fitq: file size: {} trailing bytes after the last part", plen - end);
  }

  // §4.2.1 / §11.1 meta.source_files schema & companion file checks.
  if (meta.contains("source_files") && !meta["source_files"].is_null()) {
    const json& sf = meta["source_files"];
    if (!sf.is_object()) fail("fitq: meta.source_files: not an object");
    for (auto it = sf.begin(); it != sf.end(); ++it) {
      const std::string& fn = it.key();
      const std::string f = std::format("meta.source_files['{}']", fn);
      if (!is_valid_source_filename(fn)) {
        fail("fitq: {}: not a plain non-.fitq file name", f);
      }
      const json& ent = it.value();
      if (!ent.is_object() || ent.size() != 2 || !ent.contains("bytes") || !ent.contains("sha256")) {
        fail("fitq: {}: must be {{'bytes': integer, 'sha256': 64 lowercase hex}}", f);
      }
      const int64_t nb = get_json_int(ent["bytes"], f + ".bytes");
      if (nb < 0) fail("fitq: {}.bytes: negative", f);
      if (!ent["sha256"].is_string() || !is_hex64_lower(ent["sha256"].get<std::string>())) {
        fail("fitq: {}.sha256: not 64 lowercase hex digits", f);
      }
      SourceFileEntry sfe{static_cast<uint64_t>(nb), ent["sha256"].get<std::string>()};
      if (opt.verify_source_file_hashes) {
        const fs::path fp = ff.folder_ / platform::utf8_path(fn);
        std::error_code fec;
        if (!fs::is_regular_file(fp, fec)) {
          fail("fitq: {}: file missing in '{}'", f, platform::path_to_utf8(ff.folder_));
        }
        const uint64_t actual_sz = fs::file_size(fp, fec);
        if (fec || actual_sz != sfe.bytes) {
          fail("fitq: {}: {} bytes != expected {}", f, actual_sz, sfe.bytes);
        }
        const std::string actual_sha = core::sha256_file(fp);
        if (actual_sha != sfe.sha256) {
          fail("fitq: {}: sha256 mismatch", f);
        }
      }
      ff.source_files_.emplace(fn, std::move(sfe));
    }
  }

  // Optional full payload SHA-256 verification (§4.2.1).
  if (opt.verify_payload_hashes) {
    for (const auto& rec : ff.records_) {
      core::Sha256 h;
      for (const auto& [pn, sp] : rec.parts) {
        (void)pn;
        h.update(pbase + sp.offset, static_cast<size_t>(sp.nbytes));
      }
      const std::string got = h.hex();
      const std::string want = tsha.at(rec.name).get<std::string>();
      if (got != want) {
        fail("fitq: meta.tensor_sha256['{}']: '{}' != '{}'", rec.name, want, got);
      }
    }
  }

  // Optional full value checks (§11.1).
  if (opt.verify_values) {
    for (const auto& rec : ff.records_) {
      if (!rec.is_unknown()) ff.check_record_values(rec);
    }
  }

  return ff;
}

const TensorRecord* FitqFile::find(std::string_view name) const {
  auto it = by_name_.find(std::string(name));
  if (it == by_name_.end()) return nullptr;
  return &records_[it->second];
}

const TensorRecord& FitqFile::require(std::string_view name) const {
  const TensorRecord* r = find(name);
  if (!r) fail("fitq: missing required tensor '{}'", name);
  if (r->is_unknown()) {
    fail("fitq: tensors['{}']: needed record is unknown ({})", r->name, r->unknown_reason);
  }
  return *r;
}

const uint8_t* FitqFile::part_data(const TensorRecord& rec, std::string_view part_name) const {
  auto it = rec.parts.find(std::string(part_name));
  if (it == rec.parts.end()) fail("fitq: tensors['{}']: missing part '{}'", rec.name, part_name);
  return part_data(it->second);
}

void FitqFile::verify_used_source_file(std::string_view filename) const {
  auto it = source_files_.find(std::string(filename));
  if (it == source_files_.end()) return;
  const fs::path fp = folder_ / platform::utf8_path(std::string(filename));
  std::error_code ec;
  if (!fs::is_regular_file(fp, ec)) {
    fail("fitq: meta.source_files['{}']: file missing in '{}'", filename, platform::path_to_utf8(folder_));
  }
  const uint64_t actual_sz = fs::file_size(fp, ec);
  if (ec || actual_sz != it->second.bytes) {
    fail("fitq: meta.source_files['{}']: {} bytes != expected {}", filename, actual_sz, it->second.bytes);
  }
  const std::string actual_sha = core::sha256_file(fp);
  if (actual_sha != it->second.sha256) {
    fail("fitq: meta.source_files['{}']: sha256 mismatch (expected '{}', got '{}')",
         filename, it->second.sha256, actual_sha);
  }
}

bool FitqFile::verify_used_source_path(const std::filesystem::path& p,
                                       std::set<std::string>* verified_keys) const {
  if (source_files_.empty() || p.empty()) return false;
  std::error_code ec;
  const fs::path fitq_dir_c = fs::weakly_canonical(folder_, ec);
  const fs::path base_dir = ec ? folder_ : fitq_dir_c;

  auto try_rel = [&](const fs::path& cand) -> std::string {
    const fs::path rel = cand.lexically_relative(base_dir);
    if (rel.empty() || rel.is_absolute() || rel.begin()->string() == "..") return {};
    std::string u8 = platform::path_to_utf8(rel);
    std::replace(u8.begin(), u8.end(), '\\', '/');
    return u8;
  };

  // Canonicalize the original parent directory BEFORE combining with p.filename() (never lexically_normal
  // first, so POSIX symlink_dir/../file resolves through the symlink rather than collapsing lexically).
  std::string rel_logical;
  const fs::path fname = p.filename();
  if (!fname.empty() && fname != "." && fname != "..") {
    std::error_code pec;
    const fs::path parent_raw = p.has_parent_path() ? p.parent_path() : fs::path(".");
    const fs::path parent_c = fs::weakly_canonical(parent_raw, pec);
    rel_logical = try_rel((pec ? parent_raw : parent_c) / fname);
  }

  std::error_code cec;
  const fs::path target_c = fs::weakly_canonical(p, cec);
  const std::string rel_target = cec ? std::string{} : try_rel(target_c);

  auto verify_key = [&](const std::string& key) -> bool {
    if (key.empty() || !source_files_.count(key)) return false;
    if (verified_keys && verified_keys->count(key)) return true;
    verify_used_source_file(key);
    if (verified_keys) verified_keys->insert(key);
    return true;
  };

  bool verified_any = verify_key(rel_logical);
  if (rel_target != rel_logical && verify_key(rel_target)) verified_any = true;
  return verified_any;
}

int64_t FitqFile::effective_vocab() const {
  int64_t eff_v = 0;
  auto clamp_min_pos = [&](int64_t n) {
    if (n > 0) eff_v = (eff_v > 0) ? std::min(eff_v, n) : n;
  };
  json root_cfg;
  const fs::path cfg_p = folder_ / "config.json";
  std::error_code ec;
  if (fs::is_regular_file(cfg_p, ec)) {
    verify_used_source_file("config.json");
    std::ifstream in(cfg_p, std::ios::binary);
    if (!in) fail("fitq: cannot open config.json in '{}'", platform::path_to_utf8(folder_));
    root_cfg = json::parse(in);
  } else if (!meta_model_json_.empty()) {
    const json mm = json::parse(meta_model_json_);
    if (mm.is_object() && mm.contains("config") && mm["config"].is_object()) {
      root_cfg = mm["config"];
    } else if (mm.is_object()) {
      root_cfg = mm;
    }
  }
  if (root_cfg.is_object()) {
    const json& tc = (root_cfg.contains("text_config") && root_cfg["text_config"].is_object())
                         ? root_cfg["text_config"]
                         : root_cfg;
    if (tc.contains("vocab_size") && tc["vocab_size"].is_number_integer()) {
      clamp_min_pos(tc["vocab_size"].get<int64_t>());
    } else if (&tc != &root_cfg && root_cfg.contains("vocab_size") && root_cfg["vocab_size"].is_number_integer()) {
      clamp_min_pos(root_cfg["vocab_size"].get<int64_t>());
    }
  }
  if (const auto* er = find(names_.embedding); er && er->shape.size() == 2) clamp_min_pos(er->shape[0]);
  if (const auto* hr = find(names_.head); hr && hr->shape.size() == 2) clamp_min_pos(hr->shape[0]);
  return eff_v;
}

void FitqFile::check_record_values(const TensorRecord& rec) const {
  if (rec.is_unknown()) return;
  auto check_f16_scales = [&](const PartSpan& sp, const char* pname) {
    const uint8_t* p = part_data(sp);
    const size_t n = static_cast<size_t>(sp.nbytes / 2ULL);
    for (size_t i = 0; i < n; ++i) {
      const uint16_t b = read_u16_le(p + 2 * i);
      if ((b & 0x7C00u) == 0x7C00u) {
        fail("fitq: tensors['{}'].parts['{}']: non-finite row scale at index {}", rec.name, pname, i);
      }
      if ((b & 0x7FFFu) == 0u) {
        fail("fitq: tensors['{}'].parts['{}']: zero row scale at index {}", rec.name, pname, i);
      }
    }
  };
  if (rec.has_s_row) check_f16_scales(rec.s_row, "s_row");
  if (rec.has_scale) check_f16_scales(rec.scale, "scale");

  auto check_unused_sign_bits = [&](const PartSpan& sp, int64_t nbits, const char* pname) {
    const int rem = static_cast<int>(nbits & 31);
    if (rem == 0) return;
    const uint32_t last = read_u32_le(part_data(sp) + sp.nbytes - 4ULL);
    if ((last >> rem) != 0u) {
      fail("fitq: tensors['{}'].parts['{}']: non-zero unused sign bits", rec.name, pname);
    }
  };
  if (rec.has_out_signs) check_unused_sign_bits(rec.out_signs, rec.shape[0], "out_signs");
  if (rec.has_bits) check_unused_sign_bits(rec.bits, rec.n, "bits");

  if (rec.kind == StorageKind::PackedRow) {
    const CodeSpec* cs = code_spec(rec.code);
    const int64_t R = rec.shape[0];
    const int d = static_cast<int>(rec.shape[1]);
    const int nfull = d / 256;
    const int rem = d % 256;
    if (rem > 0) {
      const int rw = row_words_for_width(d, *cs);
      const int tail_off = nfull * cs->W;
      const uint32_t* words = reinterpret_cast<const uint32_t*>(part_data(rec.streams));
      for (int64_t r = 0; r < R; ++r) {
        if (!check_ring_pad_bits(words + r * rw + tail_off, 1, rem, rec.code)) {
          fail("fitq: tensors['{}'].parts['streams']: non-zero pad bits in tail piece (row {}, r={}, code={})",
               rec.name, r, rem, cs->name);
        }
      }
    }
  }

  if (rec.kind == StorageKind::Exact && rec.dtype == ExactDtype::BOOL) {
    const uint8_t* p = part_data(rec.data);
    for (uint64_t i = 0; i < rec.data.nbytes; ++i) {
      if (p[i] > 1u) {
        fail("fitq: tensors['{}'].parts['data']: BOOL byte {} > 1 at offset {}", rec.name, p[i], i);
      }
    }
  }
}

std::vector<std::string> FitqFile::validate_all(bool check_hashes) const {
  std::vector<std::string> problems;
  for (const auto& rec : records_) {
    if (rec.is_unknown()) continue;
    try {
      check_record_values(rec);
    } catch (const std::exception& e) {
      problems.push_back(e.what());
    }
  }
  if (check_hashes) {
    json hdr = json::parse(header_text_);
    const json& tsha = hdr.at("meta").at("tensor_sha256");
    const uint8_t* pbase = payload_base();
    for (const auto& rec : records_) {
      core::Sha256 h;
      for (const auto& [pn, sp] : rec.parts) {
        (void)pn;
        h.update(pbase + sp.offset, static_cast<size_t>(sp.nbytes));
      }
      const std::string got = h.hex();
      const std::string want = tsha.at(rec.name).get<std::string>();
      if (got != want) {
        problems.push_back(std::format("tensor_sha256['{}'] mismatch", rec.name));
      }
    }
    for (const auto& [fn, ent] : source_files_) {
      const fs::path fp = folder_ / platform::utf8_path(fn);
      std::error_code ec;
      if (!fs::is_regular_file(fp, ec)) {
        problems.push_back(std::format("source_files['{}']: missing", fn));
        continue;
      }
      if (fs::file_size(fp, ec) != ent.bytes) {
        problems.push_back(std::format("source_files['{}']: byte size mismatch", fn));
        continue;
      }
      if (core::sha256_file(fp) != ent.sha256) {
        problems.push_back(std::format("source_files['{}']: sha256 mismatch", fn));
      }
    }
  }
  return problems;
}

// ---- Exact FITQ 1.0 Reference Codec Functions ----

float f16_bits_to_f32(uint16_t bits) {
  const uint32_t sign = (static_cast<uint32_t>(bits & 0x8000u)) << 16;
  const uint32_t exp = (bits >> 10) & 0x1Fu;
  const uint32_t mant = bits & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

float bf16_bits_to_f32(uint16_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

float f8_e4m3_to_f32(uint8_t v) {
  const float sign = (v & 0x80u) ? -1.0f : 1.0f;
  const int e = (v >> 3) & 0x0F;
  const int m = v & 0x07;
  if (e == 15 && m == 7) return std::numeric_limits<float>::quiet_NaN();
  if (e == 0) return sign * static_cast<float>(m) * std::ldexp(1.0f, 1 - 7 - 3);
  return sign * (1.0f + static_cast<float>(m) / 8.0f) * std::ldexp(1.0f, e - 7);
}

float f8_e5m2_to_f32(uint8_t v) {
  const float sign = (v & 0x80u) ? -1.0f : 1.0f;
  const int e = (v >> 2) & 0x1F;
  const int m = v & 0x03;
  if (e == 31) return m == 0 ? (sign * std::numeric_limits<float>::infinity()) : std::numeric_limits<float>::quiet_NaN();
  if (e == 0) return sign * static_cast<float>(m) * std::ldexp(1.0f, 1 - 15 - 2);
  return sign * (1.0f + static_cast<float>(m) / 4.0f) * std::ldexp(1.0f, e - 15);
}

bool check_ring_pad_bits(const uint32_t* words, size_t n_rings, int nvals, CodeType code) {
  const CodeSpec* cs = code_spec(code);
  if (!cs || nvals <= 0 || (nvals & 31) != 0) return false;
  const int ns = nvals / cs->V;
  const int nw = (ns * cs->kS + 31) / 32;
  if (cs->is_split) {
    const int B_c = ns * cs->kS_c;
    const int W_c = (B_c + 31) / 32;
    const int cpad = 32 * W_c - B_c;
    if (cpad == 0) return true;
    const uint32_t mask = (1u << cpad) - 1u;
    for (size_t r = 0; r < n_rings; ++r) {
      if ((words[r * static_cast<size_t>(nw) + static_cast<size_t>(W_c - 1)] & mask) != 0u) return false;
    }
    return true;
  }
  const int B = ns * cs->kS;
  const int pad = 32 * nw - B;
  if (pad == 0) return true;
  const uint32_t mask = (1u << pad) - 1u;
  for (size_t r = 0; r < n_rings; ++r) {
    if ((words[r * static_cast<size_t>(nw) + static_cast<size_t>(nw - 1)] & mask) != 0u) return false;
  }
  return true;
}

void decode_rings(const uint32_t* words, size_t n_rings, int nvals, CodeType code, uint8_t* q_out) {
  const CodeSpec* cs = code_spec(code);
  if (!cs) fail("fitq: decode_rings: unknown code type");
  if (nvals <= 0 || (nvals & 31) != 0) {
    fail("fitq: decode_rings: nvals={} must be a positive multiple of 32", nvals);
  }
  const int ns = nvals / cs->V;
  const int nw = (ns * cs->kS + 31) / 32;

  if (cs->is_split) {
    const int B_c = ns * cs->kS_c;
    const int W_c = (B_c + 31) / 32;
    for (size_t ri = 0; ri < n_rings; ++ri) {
      const uint32_t* wc = words + ri * static_cast<size_t>(nw);
      const uint32_t* wf = wc + W_c;
      uint8_t* dst = q_out + ri * static_cast<size_t>(nvals);
      for (int t = 0; t < ns; ++t) {
        const uint32_t state = extract_window_ring(wc, W_c, ns, cs->kS_c, cs->L, t);
        const uint32_t f = extract_fine_word(wf, t, cs->f_bits);
        const uint32_t A = state * kFitqK0[t & 3];
        uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
        if (!cs->is_q2) {
          const uint32_t B_ = state * kFitqK1[t & 3];
          c += (B_ & 0x0F0F0F0Fu);
        }
        const uint32_t r = static_cast<uint32_t>(cs->sc) * c + static_cast<uint32_t>(cs->delta) * f;
        dst[4 * t + 0] = static_cast<uint8_t>(r & 0xFFu);
        dst[4 * t + 1] = static_cast<uint8_t>((r >> 8) & 0xFFu);
        dst[4 * t + 2] = static_cast<uint8_t>((r >> 16) & 0xFFu);
        dst[4 * t + 3] = static_cast<uint8_t>((r >> 24) & 0xFFu);
      }
    }
  } else {
    for (size_t ri = 0; ri < n_rings; ++ri) {
      const uint32_t* w = words + ri * static_cast<size_t>(nw);
      uint8_t* dst = q_out + ri * static_cast<size_t>(nvals);
      for (int t = 0; t < ns; ++t) {
        const uint32_t state = extract_window_ring(w, nw, ns, cs->kS, cs->L, t);
        const uint32_t r1 = state * kSyAvK[t & 3];
        const uint32_t r = (r1 & 0x87878787u) * 0x11u + r1;
        dst[4 * t + 0] = static_cast<uint8_t>(r & 0xFFu);
        dst[4 * t + 1] = static_cast<uint8_t>((r >> 8) & 0xFFu);
        dst[4 * t + 2] = static_cast<uint8_t>((r >> 16) & 0xFFu);
        dst[4 * t + 3] = static_cast<uint8_t>((r >> 24) & 0xFFu);
      }
    }
  }
}

void decode_packed_rotated_f32(const FitqFile& ff, const TensorRecord& rec, float* out_f32) {
  if (rec.kind != StorageKind::Packed) fail("fitq: '{}' is not packed", rec.name);
  const CodeSpec* cs = code_spec(rec.code);
  const int64_t N = rec.shape[0];
  const int64_t K = rec.shape[1];
  const int64_t tr_n = N / 16;
  const int64_t tc_n = K / 16;
  const uint32_t* streams = reinterpret_cast<const uint32_t*>(ff.part_data(rec.streams));
  const uint8_t* srow_raw = ff.part_data(rec.s_row);
  std::vector<float> srow(static_cast<size_t>(N));
  for (int64_t r = 0; r < N; ++r) srow[static_cast<size_t>(r)] = f16_bits_to_f32(read_u16_le(srow_raw + 2 * r));

  uint8_t q[256];
  for (int64_t tr = 0; tr < tr_n; ++tr) {
    for (int64_t tc = 0; tc < tc_n; ++tc) {
      const uint32_t* tile_w = streams + (tr * tc_n + tc) * cs->W;
      decode_rings(tile_w, 1, 256, rec.code, q);
      for (int lr = 0; lr < 16; ++lr) {
        const int64_t r = tr * 16 + lr;
        const float sr = srow[static_cast<size_t>(r)];
        float* dst = out_f32 + r * K + tc * 16;
        for (int lc = 0; lc < 16; ++lc) {
          // Exact §6.7 rounding order: fl32(fl32((float(q) - float(centre)) * unit) * s_row[r])
          const float v = (static_cast<float>(q[lr * 16 + lc]) - cs->centre) * rec.unit;
          dst[lc] = v * sr;
        }
      }
    }
  }
}

void decode_plain8_rotated_f32(const FitqFile& ff, const TensorRecord& rec, float* out_f32) {
  if (rec.kind != StorageKind::Plain8) fail("fitq: '{}' is not plain8", rec.name);
  const int64_t N = rec.shape[0];
  const int64_t K = rec.shape[1];
  const uint8_t* u8 = ff.part_data(rec.u8);
  const uint8_t* srow_raw = ff.part_data(rec.s_row);
  for (int64_t r = 0; r < N; ++r) {
    const float sr = f16_bits_to_f32(read_u16_le(srow_raw + 2 * r));
    const uint8_t* src = u8 + r * K;
    float* dst = out_f32 + r * K;
    for (int64_t c = 0; c < K; ++c) {
      dst[c] = sr * (static_cast<float>(src[c]) - 128.0f);
    }
  }
}

void decode_int8row_row_f32(const FitqFile& ff, const TensorRecord& rec, int64_t row_idx, float* out_f32) {
  if (rec.kind != StorageKind::Int8Row) fail("fitq: '{}' is not int8row", rec.name);
  if (row_idx < 0 || row_idx >= rec.shape[0]) {
    fail("fitq: '{}': row {} out of range [0..{})", rec.name, row_idx, rec.shape[0]);
  }
  const int64_t d = rec.shape[1];
  const float sc = f16_bits_to_f32(read_u16_le(ff.part_data(rec.scale) + 2 * row_idx));
  const uint8_t* src = ff.part_data(rec.u8) + row_idx * d;
  for (int64_t c = 0; c < d; ++c) {
    out_f32[c] = sc * (static_cast<float>(src[c]) - 128.0f);
  }
}

void decode_packedrow_row_f32(const FitqFile& ff, const TensorRecord& rec, int64_t row_idx, float* out_f32) {
  if (rec.kind != StorageKind::PackedRow) fail("fitq: '{}' is not packedrow", rec.name);
  if (row_idx < 0 || row_idx >= rec.shape[0]) {
    fail("fitq: '{}': row {} out of range [0..{})", rec.name, row_idx, rec.shape[0]);
  }
  const CodeSpec* cs = code_spec(rec.code);
  const int d = static_cast<int>(rec.shape[1]);
  const int rw = row_words_for_width(d, *cs);
  const float sc = f16_bits_to_f32(read_u16_le(ff.part_data(rec.scale) + 2 * row_idx));
  const uint32_t* w = reinterpret_cast<const uint32_t*>(ff.part_data(rec.streams)) + row_idx * rw;
  const int nfull = d / 256;
  const int rem = d % 256;
  std::vector<uint8_t> q(static_cast<size_t>(d));
  if (nfull > 0) {
    decode_rings(w, static_cast<size_t>(nfull), 256, rec.code, q.data());
  }
  if (rem > 0) {
    decode_rings(w + nfull * cs->W, 1, rem, rec.code, q.data() + nfull * 256);
  }
  for (int c = 0; c < d; ++c) {
    out_f32[c] = ((static_cast<float>(q[static_cast<size_t>(c)]) - cs->centre) * rec.unit) * sc;
  }
}

void decode_exact_f32(const FitqFile& ff, const TensorRecord& rec, std::vector<float>& out_f32) {
  if (rec.kind != StorageKind::Exact) fail("fitq: '{}' is not exact", rec.name);
  size_t elems = 1;
  for (int64_t dim : rec.shape) elems *= static_cast<size_t>(dim);
  out_f32.resize(elems);
  const uint8_t* p = ff.part_data(rec.data);
  switch (rec.dtype) {
    case ExactDtype::BOOL:
    case ExactDtype::U8:
      for (size_t i = 0; i < elems; ++i) out_f32[i] = static_cast<float>(p[i]);
      return;
    case ExactDtype::I8:
      for (size_t i = 0; i < elems; ++i) out_f32[i] = static_cast<float>(static_cast<int8_t>(p[i]));
      return;
    case ExactDtype::U16:
      for (size_t i = 0; i < elems; ++i) out_f32[i] = static_cast<float>(read_u16_le(p + 2 * i));
      return;
    case ExactDtype::I16:
      for (size_t i = 0; i < elems; ++i) out_f32[i] = static_cast<float>(static_cast<int16_t>(read_u16_le(p + 2 * i)));
      return;
    case ExactDtype::U32:
      for (size_t i = 0; i < elems; ++i) out_f32[i] = static_cast<float>(read_u32_le(p + 4 * i));
      return;
    case ExactDtype::I32:
      for (size_t i = 0; i < elems; ++i) out_f32[i] = static_cast<float>(static_cast<int32_t>(read_u32_le(p + 4 * i)));
      return;
    case ExactDtype::U64:
      for (size_t i = 0; i < elems; ++i) out_f32[i] = static_cast<float>(read_u64_le(p + 8 * i));
      return;
    case ExactDtype::I64:
      for (size_t i = 0; i < elems; ++i) out_f32[i] = static_cast<float>(static_cast<int64_t>(read_u64_le(p + 8 * i)));
      return;
    case ExactDtype::F16:
      for (size_t i = 0; i < elems; ++i) out_f32[i] = f16_bits_to_f32(read_u16_le(p + 2 * i));
      return;
    case ExactDtype::BF16:
      for (size_t i = 0; i < elems; ++i) out_f32[i] = bf16_bits_to_f32(read_u16_le(p + 2 * i));
      return;
    case ExactDtype::F32:
      std::memcpy(out_f32.data(), p, elems * sizeof(float));
      return;
    case ExactDtype::F64:
      for (size_t i = 0; i < elems; ++i) {
        double v = 0.0;
        std::memcpy(&v, p + 8 * i, sizeof(v));
        out_f32[i] = static_cast<float>(v);
      }
      return;
    case ExactDtype::F8_E4M3:
      for (size_t i = 0; i < elems; ++i) out_f32[i] = f8_e4m3_to_f32(p[i]);
      return;
    case ExactDtype::F8_E5M2:
      for (size_t i = 0; i < elems; ++i) out_f32[i] = f8_e5m2_to_f32(p[i]);
      return;
    default:
      fail("fitq: '{}': unsupported exact dtype", rec.name);
  }
}

void fwht_rows_f64(double* data, int64_t m, int64_t n, int b) {
  if (b <= 1) return;
  const double inv_sqrt = 1.0 / std::sqrt(static_cast<double>(b));
  for (int64_t r = 0; r < m; ++r) {
    double* row = data + r * n;
    for (int64_t blk = 0; blk < n; blk += b) {
      double* p = row + blk;
      for (int h = 1; h < b; h <<= 1) {
        const int step = h << 1;
        for (int i = 0; i < b; i += step) {
          for (int j = 0; j < h; ++j) {
            const double a = p[i + j];
            const double c = p[i + j + h];
            p[i + j] = a + c;
            p[i + j + h] = a - c;
          }
        }
      }
      for (int j = 0; j < b; ++j) p[j] *= inv_sqrt;
    }
  }
}

void unrotate_matrix_f32(const float* w_rot, int64_t N, int64_t K,
                         const uint32_t* sig_in_bits, int rot_in,
                         const uint32_t* sig_out_bits, int rot_out,
                         float* w_orig_out) {
  std::vector<double> x(static_cast<size_t>(N * K));
  for (int64_t i = 0; i < N * K; ++i) x[static_cast<size_t>(i)] = static_cast<double>(w_rot[i]);

  if (rot_in > 1) {
    fwht_rows_f64(x.data(), N, K, rot_in);
    for (int64_t r = 0; r < N; ++r) {
      double* row = x.data() + r * K;
      for (int64_t c = 0; c < K; ++c) {
        if ((sig_in_bits[c >> 5] >> (c & 31)) & 1u) row[c] = -row[c];
      }
    }
  }
  if (rot_out > 1) {
    std::vector<double> xt(static_cast<size_t>(K * N));
    for (int64_t r = 0; r < N; ++r) {
      for (int64_t c = 0; c < K; ++c) {
        xt[static_cast<size_t>(c * N + r)] = x[static_cast<size_t>(r * K + c)];
      }
    }
    fwht_rows_f64(xt.data(), K, N, rot_out);
    for (int64_t r = 0; r < N; ++r) {
      const double s = ((sig_out_bits[r >> 5] >> (r & 31)) & 1u) ? -1.0 : 1.0;
      for (int64_t c = 0; c < K; ++c) {
        w_orig_out[r * K + c] = static_cast<float>(xt[static_cast<size_t>(c * N + r)] * s);
      }
    }
    return;
  }
  for (int64_t i = 0; i < N * K; ++i) {
    w_orig_out[i] = static_cast<float>(x[static_cast<size_t>(i)]);
  }
}

}  // namespace vx::fitq
