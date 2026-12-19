#include "serve/sha256.h"

#include "core/sha256.h"

namespace vx::serve {

std::string sha256_hex(const void* data, size_t n) { return vx::core::sha256_hex(data, n); }
std::string sha256_file(const std::filesystem::path& f) { return vx::core::sha256_file(f); }
std::string sha256_file_range(const std::filesystem::path& f, uint64_t offset, uint64_t nbytes) {
  return vx::core::sha256_file_range(f, offset, nbytes);
}

}  // namespace vx::serve
