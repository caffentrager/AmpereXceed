#pragma once
// Native Morrowmake FITQ 1.0 (.fitq) container reader, validator, and reference codec.
// Implements FORMAT.md §§1-12:
//   - 16-byte binary prefix ("FITQ", version=1, u64 header length H, (16+H)%64==0, minimal 0x20 padding)
//   - Strict duplicate-key-rejecting UTF-8 JSON header parser
//   - Integrity verification: meta.signature, meta.weights_sha256, optional full meta.tensor_sha256 & meta.source_files
//   - All 6 storage kinds: packed, plain8, int8row, packedrow, exact, signs (plus unknown record skipping per §11.1)
//   - All 7 code types: t2, t2p5, t3 (SyAv), t3p5, t4, t5, t6 (split-trellis) with exact pad-bit checks
//   - Exact rotated-basis fp32 and original-basis fp64->fp32 decoders (§6.1-§7.4)
// Host-only (zero CUDA dependencies); compiles cleanly on Linux (GCC 13+) and Windows (MSVC 2022+).
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "platform/platform.h"

namespace vx::fitq {

enum class CodeType : uint8_t {
  None = 0,
  T2 = 1,
  T2P5 = 2,
  T3 = 3,
  T3P5 = 4,
  T4 = 5,
  T5 = 6,
  T6 = 7,
};

struct CodeSpec {
  const char* name = "";
  CodeType code = CodeType::None;
  int V = 4;
  int L = 32;
  int kS = 8;
  int W = 16;          // u32 words per 256-value ring
  int c256 = 32347;    // exact integer numerator of centre = c256 / 256.0
  float centre = 126.35546875f;
  bool is_split = false;
  int kS_c = 0;        // coarse bits/step (split-trellis only)
  int f_bits = 0;      // fine bits/weight (2, 3, or 4; split-trellis only)
  bool is_q2 = false;  // true for t3p5 (Q2), false for t4/t5/t6 (Q3)
  int sc = 0;          // coarse scale multiplier
  int delta = 0;       // fine step multiplier
};

const CodeSpec* code_spec(CodeType code);
const CodeSpec* code_spec_by_name(std::string_view name);
int row_words_for_width(int d, const CodeSpec& cs);

enum class StorageKind : uint8_t {
  Packed = 0,
  Plain8 = 1,
  Int8Row = 2,
  PackedRow = 3,
  Exact = 4,
  Signs = 5,
  Unknown = 6,
};

enum class ExactDtype : uint8_t {
  BOOL = 0,
  U8,
  I8,
  U16,
  I16,
  U32,
  I32,
  U64,
  I64,
  F16,
  BF16,
  F32,
  F64,
  F8_E4M3,
  F8_E5M2,
  Unknown,
};

const char* storage_kind_name(StorageKind k);
const char* exact_dtype_name(ExactDtype d);
ExactDtype parse_exact_dtype(std::string_view name);
size_t exact_dtype_bytes(ExactDtype d);

struct PartSpan {
  uint64_t offset = 0;  // relative to payload_offset (= 16 + H)
  uint64_t nbytes = 0;
};

struct TensorRecord {
  std::string name;
  StorageKind kind = StorageKind::Unknown;
  int layer = -1;
  std::string role;
  std::vector<int64_t> shape;
  std::map<std::string, PartSpan> parts;  // sorted part names as stored in payload
  uint64_t total_part_bytes = 0;

  // Code fields (packed / packedrow)
  CodeType code = CodeType::None;
  std::string effort;
  float unit = 0.0f;
  double centre = 0.0;
  int L = 0;
  int kS = 0;
  int V = 0;

  // Rotation fields (packed / plain8)
  int rot_in = 1;
  int rot_out = 1;
  std::string sign_in;  // empty when rot_in == 1

  // Exact dtype (exact)
  ExactDtype dtype = ExactDtype::Unknown;

  // Signs fields (signs)
  int64_t n = 0;
  int block = 1;

  // Fast typed spans (offset == UINT64_MAX if absent)
  bool has_streams = false;
  PartSpan streams{};
  bool has_u8 = false;
  PartSpan u8{};
  bool has_s_row = false;
  PartSpan s_row{};
  bool has_scale = false;
  PartSpan scale{};
  bool has_out_signs = false;
  PartSpan out_signs{};
  bool has_data = false;
  PartSpan data{};
  bool has_bits = false;
  PartSpan bits{};

  // Set when record uses an unknown kind/code/dtype/key/part (§11.1 skip-unless-needed rule).
  std::string unknown_reason;
  bool is_unknown() const { return !unknown_reason.empty(); }
};

struct ModelNames {
  std::string embedding;
  std::string experts;
  std::string head;
  std::string layers;
};

struct SourceFileEntry {
  uint64_t bytes = 0;
  std::string sha256;
};

struct OpenOptions {
  // Fast open (default) checks container prefix, header UTF-8 + duplicate keys, record schemas,
  // 64B alignment/contiguity/non-zero gaps, meta.signature, meta.weights_sha256, rotation invariants,
  // and meta.source_files existence & byte length.
  // Full verify additionally hashes every tensor payload against meta.tensor_sha256, hashes every
  // listed source_file, and checks every s_row/scale/unused sign bit/pad bit/BOOL value (§11.1).
  bool verify_payload_hashes = false;
  bool verify_source_file_hashes = false;
  bool verify_values = false;
};

class FitqFile {
 public:
  // Returns true if `path` is a `*.fitq` regular file, or a directory containing at least one `*.fitq` file.
  static bool is_fitq_path(const std::filesystem::path& path);

  // Opens a `.fitq` file or a model folder holding a single `*.fitq` file. Throws on any §11.1 violation.
  static FitqFile open(const std::filesystem::path& path, const OpenOptions& opt = {});

  const std::filesystem::path& path() const { return path_; }
  const std::filesystem::path& folder() const { return folder_; }
  bool opened_via_folder() const { return is_folder_; }
  uint64_t file_size() const { return file_size_; }
  uint64_t header_bytes() const { return header_bytes_; }
  uint64_t payload_offset() const { return payload_offset_; }

  const std::string& snapshot() const { return snapshot_; }
  const std::string& activation_route() const { return activation_route_; }
  const std::string& signature() const { return signature_; }
  const std::string& weights_sha256() const { return weights_sha256_; }
  const std::string& model_type() const { return model_type_; }
  const ModelNames& names() const { return names_; }
  const std::map<std::string, SourceFileEntry>& source_files() const { return source_files_; }
  const std::map<std::string, std::string>& skipped_records() const { return skipped_; }

  // Raw UTF-8 JSON strings extracted from meta.model / companion config.json / params.json if present.
  const std::string& meta_model_json() const { return meta_model_json_; }
  const std::string& header_text() const { return header_text_; }

  const TensorRecord* find(std::string_view name) const;
  const TensorRecord& require(std::string_view name) const;
  const std::vector<TensorRecord>& records() const { return records_; }

  const uint8_t* payload_base() const { return map_.data() + payload_offset_; }
  const uint8_t* part_data(const PartSpan& sp) const { return map_.data() + payload_offset_ + sp.offset; }
  const uint8_t* part_data(const TensorRecord& rec, std::string_view part_name) const;

  // Validate one companion file listed in meta.source_files when actually used by the reader (§11.1).
  void verify_used_source_file(std::string_view filename) const;
  // Validate a filesystem path if its logical (symlink-preserving) or canonical location lies inside folder_
  // and is registered in meta.source_files. Optional verified_keys deduplicates repeated manifest key hashes.
  // Returns true if at least one manifest entry was verified (or already present in verified_keys).
  bool verify_used_source_path(const std::filesystem::path& p,
                               std::set<std::string>* verified_keys = nullptr) const;
  // Resolve effective active vocabulary size from config.json / meta.model(.config) and embedding/head shapes.
  int64_t effective_vocab() const;
  // Validate one record's value rules (§11.1: finite non-zero scales, zero unused sign bits, pad bits, BOOL).
  void check_record_values(const TensorRecord& rec) const;
  // Validate all non-skipped records' value rules and optionally payload SHA-256 + source_files SHA-256.
  std::vector<std::string> validate_all(bool check_hashes = false) const;

 private:
  std::filesystem::path path_;
  std::filesystem::path folder_;
  bool is_folder_ = false;
  platform::MappedFile map_;
  uint64_t file_size_ = 0;
  uint64_t header_bytes_ = 0;
  uint64_t payload_offset_ = 0;

  std::string header_text_;
  std::string snapshot_;
  std::string activation_route_;
  std::string signature_;
  std::string weights_sha256_;
  std::string model_type_;
  std::string meta_model_json_;
  ModelNames names_;
  std::map<std::string, SourceFileEntry> source_files_;
  std::map<std::string, std::string> skipped_;

  std::vector<TensorRecord> records_;  // sorted by tensor name
  std::unordered_map<std::string, size_t> by_name_;
};

// ---- Exact FITQ 1.0 Reference Codec Functions (§5–§7) ----

// Converts IEEE-754 binary16 bit pattern to float32.
float f16_bits_to_f32(uint16_t bits);
// Converts bfloat16 bit pattern to float32.
float bf16_bits_to_f32(uint16_t bits);
// Converts OCP FP8 E4M3 / E5M2 byte to float32.
float f8_e4m3_to_f32(uint8_t v);
float f8_e5m2_to_f32(uint8_t v);

// §5.6 / §6.3: Returns true iff nvals is a positive multiple of 32 and all trailing pad bits are zero.
bool check_ring_pad_bits(const uint32_t* words, size_t n_rings, int nvals, CodeType code);

// §6.1–§6.3: Decodes `n_rings` rings of `nvals` values (e.g. 256 for packed tiles, or tail multiples of 32).
// `words` has `n_rings * ring_words` u32s; `q_out` has `n_rings * nvals` u8s.
void decode_rings(const uint32_t* words, size_t n_rings, int nvals, CodeType code, uint8_t* q_out);

// §5.1 + §6.7: Decodes a packed matrix [N, K] (row-major 16x16 tiles) into rotated-basis float32 [N, K].
void decode_packed_rotated_f32(const FitqFile& ff, const TensorRecord& rec, float* out_f32);

// §5.2: Decodes a plain8 matrix [N, K] into rotated-basis float32 [N, K].
void decode_plain8_rotated_f32(const FitqFile& ff, const TensorRecord& rec, float* out_f32);

// §5.3: Decodes one row `row_idx` of an int8row table [R, d] into float32 [d].
void decode_int8row_row_f32(const FitqFile& ff, const TensorRecord& rec, int64_t row_idx, float* out_f32);

// §5.6: Decodes one row `row_idx` of a packedrow table [R, d] into float32 [d].
void decode_packedrow_row_f32(const FitqFile& ff, const TensorRecord& rec, int64_t row_idx, float* out_f32);

// §5.4: Decodes an exact tensor of any supported dtype into float32 [n_elems].
void decode_exact_f32(const FitqFile& ff, const TensorRecord& rec, std::vector<float>& out_f32);

// §7.1: Normalized Sylvester FWHT in FP64 on `m` rows of width `n` with block size `b` (power of 2 dividing `n`).
void fwht_rows_f64(double* data, int64_t m, int64_t n, int b);

// §7.2 / §7.4: Unrotates W~ [N, K] -> W = diag(s_out) * had_out * W~ * had_in * diag(s_in) in FP64,
// rounded once to FP32. `sig_in_bits` / `sig_out_bits` are packed u32 sign bitsets (bit 1 => -1).
void unrotate_matrix_f32(const float* w_rot, int64_t N, int64_t K,
                         const uint32_t* sig_in_bits, int rot_in,
                         const uint32_t* sig_out_bits, int rot_out,
                         float* w_orig_out);

}  // namespace vx::fitq
