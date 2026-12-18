#pragma once
// Persistent low-latency CPU thread pool and AVX2+FMA kernels for NemoChonk:
//   - 2-matrix Clamped ReLU^2 latent MoE experts (768 -> 4096 -> 768) in MXFP4, Q8_0, BF16, F32, or any GGML type
//   - Single-token decode async execution (overlapped with GPU GDP/MQA + shared expert via shortcut_moe_pos1)
//   - Grouped batched prefill execution (each unique RAM expert read once per chunk across all routed tokens)
//   - Multi-threaded on-load quantization (any GGML matrix -> Q8_0) for 8GB VRAM auto-fit
//   - Multi-threaded host GEMV fallback (for output head if VRAM is severely constrained)
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace vx::nemochonk {

struct HostExpertMatrix {
  const uint8_t* up_data = nullptr;
  const uint8_t* down_data = nullptr;
  uint32_t up_type = 0;
  uint32_t down_type = 0;
  int latent_dim = 0;   // D (e.g. 768)
  int ff_dim = 0;       // FF (e.g. 4096)
  size_t up_row_bytes = 0;
  size_t down_row_bytes = 0;
  size_t up_slice_bytes = 0;
  size_t down_slice_bytes = 0;
};

struct CpuExpertJob {
  int32_t expert_id = -1;
  float weight = 0.0f;
};

struct CpuBatchExpertEntry {
  int32_t expert_id = -1;
  int32_t token_idx = 0;
  float weight = 0.0f;
};

class CpuMoePool {
 public:
  explicit CpuMoePool(int n_threads = 0);
  ~CpuMoePool();
  CpuMoePool(const CpuMoePool&) = delete;
  CpuMoePool& operator=(const CpuMoePool&) = delete;

  int num_threads() const;
  bool has_avx2_fma() const;
  // Enable fast Q8/U8 quantized-activation AVX2 VPMADDUBSW path for MXFP4 experts (default: false = exact FP32).
  void set_fast_int8_act(bool enable);
  bool fast_int8_act() const;

  // Generic parallel-for over [0, count).
  void parallel_for(int64_t count, const std::function<void(int64_t, int64_t, int)>& fn);

  // Launches single-token CPU expert computation asynchronously (returns immediately).
  // Accumulates weighted expert outputs into `out_latent[D]` (caller must zero or let pool overwrite:
  // pool overwrites `out_latent[0..D-1]` with the sum over `jobs`).
  void launch_decode(const HostExpertMatrix& mat,
                     const float* latent_in,
                     const CpuExpertJob* jobs,
                     int n_jobs,
                     float relu_clamp,
                     float* out_latent);

  // Waits for the in-flight `launch_decode` (or `launch_prefill`) job to complete.
  void wait();

  // Launches batched prefill CPU expert computation asynchronously.
  // `latent_in`: [T, D], `out_latent`: [T, D] (overwritten with sum over `entries`).
  void launch_prefill(const HostExpertMatrix& mat,
                      const float* latent_in,
                      int T,
                      const CpuBatchExpertEntry* entries,
                      int n_entries,
                      float relu_clamp,
                      float* out_latent);

  // Parallel host GEMV y[rows] = W[rows, cols] @ x[cols] (used if output head stays on host).
  void gemv(const uint8_t* data, uint32_t type, int rows, int cols, size_t row_bytes,
            const float* x, float* y);

  // Parallel on-load conversion of a 2D GGML matrix [rows, cols] (cols % 32 == 0) to Q8_0 blocks.
  void convert_matrix_to_q8_0(const uint8_t* src, uint32_t src_type, int rows, int cols,
                              size_t src_row_bytes, uint8_t* dst_q8_0);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vx::nemochonk
