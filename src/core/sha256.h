#pragma once
// FIPS 180-4 SHA-256 (incremental + one-shot buffer/file helpers), shared by vxhost (FITQ 1.0 integrity)
// and vxserve (manifest verification).
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace vx::core {

class Sha256 {
 public:
  Sha256();
  void update(const void* data, size_t n);
  std::string hex();  // finalizes and returns 64 lowercase hex characters

 private:
  void block(const uint8_t* p);
  std::array<uint32_t, 8> h_;
  uint8_t buf_[64] = {};
  size_t len_ = 0;
  uint64_t total_ = 0;
};

std::string sha256_hex(const void* data, size_t n);
std::string sha256_file(const std::filesystem::path& f);  // "" if the file cannot be read
std::string sha256_file_range(const std::filesystem::path& f, uint64_t offset, uint64_t nbytes);  // "" on read/bounds error

}  // namespace vx::core
