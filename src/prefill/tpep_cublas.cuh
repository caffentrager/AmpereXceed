#pragma once
// Dynamic dlopen("libcublas.so.12") V100 FP16 Tensor-Core dense GEMM helper for TP+EP S4 prefill.
// Included ONLY by tpep_pf_ops.cu and engine_pf_gemm.cu (never by engine.cu -> fast ~30s compiles).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

#include "gpu/cublas_loader.h"
#include "kern/kcommon.cuh"
#include "kern/pf_gemm.cuh"

namespace vx::gpu {

struct TpCublasApi {
  using Handle = void*;
  using Status = int;
  static constexpr int OP_N = 0;
  static constexpr int OP_T = 1;
  static constexpr int R_16F = 2;
  static constexpr int R_32F = 0;
  static constexpr int COMPUTE_32F = 68;           // CUBLAS_COMPUTE_32F
  static constexpr int COMPUTE_32F_FAST_TF32 = 77; // CUBLAS_COMPUTE_32F_FAST_TF32
  static constexpr int GEMM_DEFAULT = -1;          // CUBLAS_GEMM_DEFAULT
  static constexpr int GEMM_DEFAULT_TC = 99;       // CUBLAS_GEMM_DEFAULT_TENSOR_OP
  static constexpr int MATH_TC = 1;          // CUBLAS_TENSOR_OP_MATH

  void* lib = nullptr;
  Status (*create_fn)(Handle*) = nullptr;
  Status (*destroy_fn)(Handle) = nullptr;
  Status (*set_stream_fn)(Handle, cudaStream_t) = nullptr;
  Status (*set_math_fn)(Handle, int) = nullptr;
  Status (*set_ws_fn)(Handle, void*, size_t) = nullptr;
  Status (*gemm_ex_fn)(Handle, int, int, int, int, int, const void*,
                       const void*, int, int, const void*, int, int,
                       const void*, void*, int, int, int, int) = nullptr;
  Status (*gemm_grouped_batched_ex_fn)(Handle, const int*, const int*, const int*, const int*, const int*,
                                       const void*, const void* const*, int, const int*,
                                       const void* const*, int, const int*,
                                       const void*, void* const*, int, const int*,
                                       int, const int*, int) = nullptr;
  bool tried = false;
  bool ok = false;

  bool load() {
    if (tried) return ok;
    tried = true;
    lib = dlopen_cublas(reinterpret_cast<const void*>(&cudaGetDevice));
    if (!lib) {
#if defined(_WIN32)
      std::fprintf(stderr, "vx: note: cublas64_12/13.dll not found; using built-in CUDA Tensor Core prefill kernels (install CUDA Toolkit or set VX_CUBLAS_LIB for faster TP+EP prefill)\n");
#else
      std::fprintf(stderr, "vx: note: libcublas.so.12/13 not found; using built-in CUDA Tensor Core prefill kernels (install CUDA runtime libcublas or set VX_CUBLAS_LIB=/path/to/libcublas.so.12 for faster TP+EP prefill)\n");
#endif
      return false;
    }
    auto sym = [&](const char* name) -> void* { return dlsym_cublas(lib, name); };
    create_fn = reinterpret_cast<decltype(create_fn)>(sym("cublasCreate_v2"));
    destroy_fn = reinterpret_cast<decltype(destroy_fn)>(sym("cublasDestroy_v2"));
    set_stream_fn = reinterpret_cast<decltype(set_stream_fn)>(sym("cublasSetStream_v2"));
    set_math_fn = reinterpret_cast<decltype(set_math_fn)>(sym("cublasSetMathMode"));
    set_ws_fn = reinterpret_cast<decltype(set_ws_fn)>(sym("cublasSetWorkspace_v2"));
    gemm_ex_fn = reinterpret_cast<decltype(gemm_ex_fn)>(sym("cublasGemmEx"));
    gemm_grouped_batched_ex_fn = reinterpret_cast<decltype(gemm_grouped_batched_ex_fn)>(sym("cublasGemmGroupedBatchedEx"));
    ok = (create_fn && destroy_fn && set_stream_fn && gemm_ex_fn);
    if (!ok && lib) {
#if defined(_WIN32)
      FreeLibrary(static_cast<HMODULE>(lib));
#else
      dlclose(lib);
#endif
      lib = nullptr;
    }
    return ok;
  }
};

struct TpCublasDev {
  std::mutex init_mu;
  std::mutex op_mu;
  std::atomic<bool> init_done{false};
  bool usable = false;
  void* handle = nullptr;
  void* ws = nullptr;
  size_t ws_bytes = 0;
  cudaStream_t ws_stream = nullptr;
  bool ws_bound = false;
  __half* w_f16 = nullptr;
  size_t w_cap = 0;  // elements of __half
  __half* x_hi = nullptr;
  __half* x_lo = nullptr;
  size_t x_cap = 0;  // elements of __half
  size_t xlo_cap = 0;
  // Single-stream X conversion cache (invalidated on any barrier / plan / tile / shape / ptr change)
  const float* last_raw_x = nullptr;
  __half* x_hi_ext = nullptr;  // optional external FP16 X pointer (e.g. normed_f16) avoiding duplicate x_hi buffer writes
  int64_t last_ldx = 0;
  int last_K = 0;
  int last_n = 0;
  bool last_hilo = false;
  cudaStream_t last_stream = nullptr;
};

// Exported from tpep_pf_ops.cu (single shared instance across both TUs)
TpCublasApi& pf_tpep_cublas_api();
TpCublasDev& pf_tpep_cublas_dev(int dev);
bool pf_tpep_cublas_enabled(bool hilo);
void pf_tpep_cublas_invalidate_x(int dev);
void pf_tpep_cublas_mark_tpep_active(int dev);
void pf_tpep_cublas_set_active(int dev, bool active);
bool pf_tpep_cublas_is_tpep_active(int dev);
void pf_tpep_clear_moe_ntiles(int dev);
void pf_tpep_shared_device_enter(int dev);
void pf_tpep_shared_device_leave(int dev);
bool pf_tpep_device_shared(int dev);
bool pf_tpep_cublas_ensure_ready(int dev, size_t w_elems, size_t x_elems, bool need_lo, cudaStream_t s);
bool pf_tpep_cublas_ensure_ready_locked(int dev, size_t w_elems, size_t x_elems, bool need_lo, cudaStream_t s);
void pf_tpep_cublas_prepare_x_and_gemm(TpCublasDev& D, const kern::PfGemmArgs& a, const __half* w_f16,
                                       bool hilo, cudaStream_t s, float alpha = 1.0f, bool out_f16 = false);
void pf_tpep_cublas_prepare_x_and_gemm_locked(TpCublasDev& D, const kern::PfGemmArgs& a, const __half* w_f16,
                                              bool hilo, cudaStream_t s, float alpha = 1.0f, bool out_f16 = false);
bool pf_tpep_cublas_try_f32_dense(const kern::PfGemmArgs& a, cudaStream_t s);

}  // namespace vx::gpu
