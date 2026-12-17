#pragma once
// src/gpu/arch_policy.cuh
// Compile-time per-architecture hardware traits, architecture family classification, and PTX intrinsic wrappers.
//
// Supported Architecture Tiers:
//   - sm_61  (Pascal: Tesla P40 24GB, GTX 1080 Ti)
//       * No Tensor Cores; GP102/GP104 have 1:64 FP16 throughput (`avoid_fp16_alu = true`).
//       * Uses 4-way INT8 dot-product (`__dp4a` / `dp4a.s32.s32`) + FP32 accumulation and a 48 KB per-CTA shared memory cap.
//   - sm_70  (Volta: Tesla V100 16GB / 32GB — Primary SASS Optimization Target)
//       * 1st-gen Tensor Cores (`mma.sync.aligned.m8n8k4.f32.f16.f16.f32` / SASS `HMMA.884.F32.F32`) + DP4A.
//       * 96 KB shared memory per SM enables shared-memory LUT staging for 2~4 bpw i-quant/K-quant tables.
//       * Sub-partition scheduling & register budgets (<= 168 regs/thread for 3 CTAs = 12 warps/SM, >= 2 MMA warps
//         per SM sub-partition) and SASS-guided C++/PTX patterns (LOP3, PRMT, evict-first `LDG.E.EF`) are tuned here first.
//   - sm_75  (Turing: Tesla T4 16GB, RTX 2080 Ti)
//       * 2nd-gen Tensor Cores (`mma.sync.aligned.m16n8k8` FP16 and `m8n8k16` INT8) + `ldmatrix.sync.aligned.m8n8.x4.shared.b16` (`LDSM`).
//       * 64 KB max shared memory per SM -> <= 32 KB per CTA recommended to maintain >= 2 CTAs/SM occupancy.
//   - sm_80  (Ampere Datacenter GA100: A100 40GB/80GB, CMP 170HX 64GB)
//       * 3rd-gen Tensor Cores (`mma.sync.aligned.m16n8k16` FP16/BF16 and `m16n8k32` INT8) at full datacenter rate.
//       * Hardware asynchronous global-to-shared copy (`cp.async.ca` / `cp.async.cg`, 3-stage pipeline) + 164 KB smem/SM + 40 MB L2.
//   - sm_86  (Ampere GeForce / Workstation GA10x: RTX 3060 ~ 3090, RTX A6000)
//       * Same `m16n8k16` / `m16n8k32` ISA and `cp.async` (2-stage pipeline, 100 KB smem/SM).
//       * Full-rate INT8 Tensor Core (`prefer_imma_over_hmma_f32 = true`) avoids GeForce FP16-with-FP32-accumulate halving.
//   - sm_89  (Ada Lovelace: RTX 4060 ~ 4090, L40S, RTX 6000 Ada)
//       * 4th-gen Tensor Cores adding native FP8 (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`) + 32~72 MB L2 persistence.
//   - sm_90  (Hopper: H100 / H200 / GH200 — PTX Forward-Compatible + Native `sm_90` Support)
//       * 228 KB smem/SM, 3-stage async pipeline, full-rate FP16/BF16/FP8 Tensor Cores, and TMA (`cp.async.bulk`).
//   - sm_120 / sm_120a (Blackwell: RTX 5050 ~ 5090, RTX PRO 6000 Blackwell)
//       * 5th-gen Tensor Cores with native FP4 (`e2m1`) and hardware block-scaled MXFP4 (`ue8m0`) / NVFP4 (`ue4m3`)
//         (`mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale...` enabled under `sm_120a` / `__CUDA_ARCH_FEAT_SM120_ALL`),
//         TMA bulk async copies, 128 KB smem/SM, and PCIe Gen5 streaming.
//
// Note on Current Usage vs Extension Hooks:
//   - Active in production today: `recommended_pull_ctas(sm_count)`, `mma_m16n8k16_f32_f16` (`dense_tc2_16816.cuh`
//     native `sm_80+` decode GEMV), `mma_m16n8k64_mxfp4_ue8m0`, `mma_m16n8k64_nvfp4_ue4m3`, and direct
//     `#if defined(__CUDA_ARCH__)` guards inside `src/kern/*.cuh`.
//   - Extension scaffolding for future per-SM kernel specializations: `ArchTraits` and `ArchFamily` provide compile-time
//     reference traits for contributors adding Turing/Ampere/Ada/Hopper/Blackwell specialized kernels.
// Contributor Guide: Adding or Tuning an Architecture-Specific Kernel Specialization:
//   1. Compile-Time Device Dispatch (`ArchFamily` & `ArchTraits`):
//      Inside a `__device__` or `__global__` kernel, query `constexpr auto traits = vx::gpu::device_arch_traits();`
//      or `constexpr auto fam = vx::gpu::device_arch_family();` (or branch on `__CUDA_ARCH__`) to select the optimal
//      MMA instruction wrapper below (`cp_async_*`, `ldmatrix_*`, `mma_m16n8k16_f32_f16`, `mma_m16n8k64_nvfp4_ue4m3`, etc.)
//      and adjust shared-memory staging size (`traits.recommended_cta_smem_bytes`).
//   2. Host-Side Registry & Compatibility Matching (`kern::CardMatch`):
//      In `src/kern/registry.h`, each kernel `Entry` declares a `kern::CardMatch{cc_major, cc_minor, vram_min, vram_max, min_cc}`.
//      - Generic fallback or cross-arch entries set `cc_major = 7, cc_minor = 0` (matches all `cc_major >= 6`).
//      - Capability-floor entries set `cc_major = -1, cc_minor = -1, min_cc = 80` (matches all `sm_80+` GPUs).
//      - Architecture-specialized entries set exact `cc_major` / `cc_minor` (e.g., `{8, 9}` for Ada FP8 or `{12, 0}`
//        for Blackwell NVFP4) and register their measured `kern::Cost` and `kern::Verdict` reference check result.
//   3. Verification (`--kcheck` & Reference Gate):
//      Every new or tuned specialization must pass `--kcheck` on the target GPU and meet the 28-segment evaluation reference gate
//      (`mean TF KL <= 0.001` + greedy match on the 4 check prompts for `Precision::Exact`, or be explicitly graded
//      under `Precision::Lossy`).

#include <cstdint>
#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace vx::gpu {

// High-level GPU architecture family identifier for compile-time and host-side dispatch.
enum class ArchFamily : int {
  Pascal = 610,              // sm_61 (GP102/GP104: Tesla P40, GTX 1080 Ti)
  Volta = 700,               // sm_70 (GV100: Tesla V100 16GB/32GB)
  Turing = 750,              // sm_75 (TU102/TU104: Tesla T4, RTX 2080 Ti)
  AmpereDatacenter = 800,    // sm_80 (GA100: A100, CMP 170HX)
  AmpereConsumer = 860,      // sm_86 (GA102/GA104/GA106: RTX 3060 ~ 3090, RTX A6000)
  Ada = 890,                 // sm_89 (AD102/AD103/AD104: RTX 4060 ~ 4090, L40S)
  Hopper = 900,              // sm_90 / sm_90a (GH100: H100, H200)
  BlackwellDatacenter = 1000,// sm_100 (GB100/GB200: B100, B200)
  BlackwellConsumer = 1200   // sm_120 / sm_120a (GB202/GB203/GB205/GB206/GB207: RTX 5050 ~ 5090, PRO 6000)
};

__host__ __device__ constexpr ArchFamily arch_family_for(int cc_code) {
  if (cc_code >= 1200) return ArchFamily::BlackwellConsumer;
  if (cc_code >= 1000) return ArchFamily::BlackwellDatacenter;
  if (cc_code >= 900) return ArchFamily::Hopper;
  if (cc_code >= 890) return ArchFamily::Ada;
  if (cc_code >= 860) return ArchFamily::AmpereConsumer;
  if (cc_code >= 800) return ArchFamily::AmpereDatacenter;
  if (cc_code >= 750) return ArchFamily::Turing;
  if (cc_code >= 700) return ArchFamily::Volta;
  return ArchFamily::Pascal;
}

__device__ __forceinline__ constexpr ArchFamily device_arch_family() {
#if defined(__CUDA_ARCH__)
  return arch_family_for(__CUDA_ARCH__);
#else
  return ArchFamily::Volta;
#endif
}

struct ArchTraits {
  int arch;                        // __CUDA_ARCH__ (e.g. 610, 700, 750, 800, 860, 890, 1200)
  int sm_max_smem_bytes;           // Total shared memory per SM
  int recommended_cta_smem_bytes;  // Recommended max smem per CTA for >= 2 CTAs/SM occupancy
  int cp_async_stages;             // 0 = LDG->STS, 2 = 2-stage cp.async, 3 = 3-stage cp.async (GA100/Blackwell)
  bool avoid_fp16_alu;             // true on sm_61 (P40 1:64 FP16 rate)
  bool has_dp4a;                   // __dp4a (sm_61+)
  bool has_cp_async;               // cp.async.ca / cg.shared.global (sm_80+)
  bool has_ldmatrix;               // ldmatrix.sync.aligned (sm_75+)
  bool has_hmma_884;               // Volta mma.sync.aligned.m8n8k4.f32.f16.f16.f32 (sm_70)
  bool has_hmma_16816;             // Ampere+ mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (sm_80+)
  bool has_imma_8816;              // Turing mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 (sm_75)
  bool has_imma_16832;             // Ampere+ mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (sm_80+)
  bool prefer_imma_over_hmma_f32;  // true on GeForce sm_86/sm_89/sm_120 where INT8 TC runs at full rate without FP16-FP32 nerf
  bool has_fp8_e4m3;               // Ada sm_89+ / Blackwell sm_120+ hardware e4m3 conversion & mma.m16n8k32.f32.e4m3.e4m3.f32
  bool has_tma_bulk;               // Blackwell sm_120+ cp.async.bulk
  bool has_block_scale_fp4;        // Blackwell sm_120+ 5th-gen block-scaled FP4/FP8 Tensor Core
  int cc;                          // Compute capability major*10 + minor (e.g. 61, 70, 75, 80, 86, 89, 90, 100, 120)
  int mma_k_fp16;                  // Native FP16 Tensor Core MMA K dimension (0 on sm_61, 4 on sm_70, 8 on sm_75, 16 on sm_80+)
};

__host__ __device__ constexpr ArchTraits arch_traits_for(int cc_code) {
  const int cc = cc_code / 10;
  if (cc_code >= 1200) {
    // Blackwell GeForce / Workstation (sm_120 / sm_120a: RTX 5050 ~ 5090, RTX PRO 6000 Blackwell): 128KB smem/SM
    return {cc_code, 131072, 65536, 3, false, true, true, true, false, true, false, true, true, true, true, true, cc, 16};
  } else if (cc_code >= 1000) {
    // Blackwell Datacenter (sm_100: B100 / B200 / GB200): 228KB smem/SM, full datacenter FP16/BF16/FP8/FP4 TC + TMA
    return {cc_code, 233472, 114688, 3, false, true, true, true, false, true, false, true, false, true, true, true, cc, 16};
  } else if (cc_code >= 900) {
    // Hopper Datacenter (sm_90 / sm_90a: H100 / H200 / GH200): 228KB smem/SM, full datacenter FP16/BF16/FP8 TC + TMA
    return {cc_code, 233472, 114688, 3, false, true, true, true, false, true, false, true, false, true, true, false, cc, 16};
  } else if (cc_code >= 890) {
    // Ada Lovelace (sm_89: RTX 4060 ~ 4090, L40S, RTX 6000 Ada): 100KB smem/SM, 2-stage cp.async, FP8 e4m3 + INT8/FP16 TC
    return {cc_code, 102400, 49152, 2, false, true, true, true, false, true, false, true, true, true, false, false, cc, 16};
  } else if (cc_code == 870) {
    // Ampere Jetson Orin (sm_87: GA10B AGX Orin): 164KB smem/SM, 3-stage cp.async, full-rate INT8/FP16 TC
    return {cc_code, 167936, 81920, 3, false, true, true, true, false, true, false, true, true, false, false, false, cc, 16};
  } else if (cc_code >= 860) {
    // Ampere Consumer / Workstation (sm_86: RTX 3060 ~ 3090, RTX A6000): 100KB smem/SM, 2-stage cp.async, full-rate INT8 TC
    return {cc_code, 102400, 49152, 2, false, true, true, true, false, true, false, true, true, false, false, false, cc, 16};
  } else if (cc_code >= 800) {
    // Ampere Datacenter (sm_80: A100 40GB/80GB, CMP 170HX 64GB): 164KB smem/SM, 3-stage cp.async, full-rate FP16/BF16/INT8 TC
    return {cc_code, 167936, 81920, 3, false, true, true, true, false, true, false, true, false, false, false, false, cc, 16};
  } else if (cc_code >= 750) {
    // Turing (sm_75: Tesla T4 16GB, RTX 2080 Ti): 64KB smem/SM (<=32KB CTA for >=2 CTAs/SM), ldmatrix (LDSM) + m16n8k8/m8n8k16 TC
    return {cc_code, 65536, 32768, 0, false, true, false, true, false, false, true, false, true, false, false, false, cc, 8};
  } else if (cc_code >= 700) {
    // Volta (sm_70: Tesla V100 16GB/32GB): 96KB smem/SM, m8n8k4 FP16 Tensor Core (HMMA.884) + DP4A
    return {cc_code, 98304, 49152, 0, false, true, false, false, true, false, false, false, false, false, false, false, cc, 4};
  } else {
    // Pascal (sm_61: Tesla P40 24GB, GTX 1080 Ti): 96KB smem/SM (48KB/CTA cap), DP4A + FP32 (avoid 1:64 FP16 ALU)
    return {cc_code, 98304, 32768, 0, true, true, false, false, false, false, false, false, false, false, false, false, cc, 0};
  }
}

__device__ __forceinline__ constexpr ArchTraits device_arch_traits() {
#if defined(__CUDA_ARCH__)
  return arch_traits_for(__CUDA_ARCH__);
#else
  return arch_traits_for(700);
#endif
}

// Recommended CTA count for asynchronous PCIe DMA pull kernel (k_pull), scaled to device SM count
// so small GPUs do not starve main-stream HBM kernels on non-tier RAM-only S3.
inline constexpr int recommended_pull_ctas(int sm_count) {
  return sm_count <= 0 ? 8 : (sm_count / 8 < 2 ? 2 : (sm_count / 8 > 8 ? 8 : sm_count / 8));
}

#if defined(__CUDACC__)

inline ArchTraits device_arch_traits(int dev) {
  if (dev < 0) {
    dev = 0;
    (void)cudaGetDevice(&dev);
  }
  int maj = 7, minr = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj <= 0) maj = 7;
  if (cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess || minr < 0) minr = 0;
  return arch_traits_for(maj * 100 + minr * 10);
}

// Asynchronous 16-byte global -> shared copy bypassing L1 (sm_80+)
__device__ __forceinline__ void cp_async_cg_16B(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_addr), "l"(gmem_src));
#else
  *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

// Predicated 16-byte global -> shared copy bypassing L1, zero-filling smem when !pred (sm_80+)
__device__ __forceinline__ void cp_async_cg_16B_pred(void* smem_dst, const void* gmem_src, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  const int src_sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst_addr), "l"(gmem_src), "r"(src_sz));
#else
  *reinterpret_cast<uint4*>(smem_dst) = pred ? *reinterpret_cast<const uint4*>(gmem_src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

// Asynchronous 4-byte global -> shared copy cached in L1 (sm_80+)
__device__ __forceinline__ void cp_async_ca_4B(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst_addr), "l"(gmem_src));
#else
  *reinterpret_cast<uint32_t*>(smem_dst) = *reinterpret_cast<const uint32_t*>(gmem_src);
#endif
}

// Predicated 4-byte global -> shared copy cached in L1, zero-filling smem when !pred (sm_80+)
__device__ __forceinline__ void cp_async_ca_4B_pred(void* smem_dst, const void* gmem_src, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  const int src_sz = pred ? 4 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst_addr), "l"(gmem_src), "r"(src_sz));
#else
  *reinterpret_cast<uint32_t*>(smem_dst) = pred ? *reinterpret_cast<const uint32_t*>(gmem_src) : 0u;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int KeepStages>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(KeepStages) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
#endif
}

// Native shared-memory matrix loads ldmatrix.sync.aligned.m8n8.{x2,x4}[.trans].shared.b16 (sm_75+)
__device__ __forceinline__ void ldmatrix_m8n8_x2_b16(uint32_t (&r)[2], const void* smem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_src));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(addr));
#else
  (void)r;
  (void)smem_src;
#endif
}

__device__ __forceinline__ void ldmatrix_m8n8_x2_trans_b16(uint32_t (&r)[2], const void* smem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_src));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(addr));
#else
  (void)r;
  (void)smem_src;
#endif
}

__device__ __forceinline__ void ldmatrix_m8n8_x4_b16(uint32_t (&r)[4], const void* smem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_src));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
#else
  (void)r;
  (void)smem_src;
#endif
}

__device__ __forceinline__ void ldmatrix_m8n8_x4_trans_b16(uint32_t (&r)[4], const void* smem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_src));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
#else
  (void)r;
  (void)smem_src;
#endif
}

// Full-rate Ampere / Ada / Blackwell INT8 Tensor Core mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (sm_80+)
__device__ __forceinline__ void mma_m16n8k32_s32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    int32_t a0, int32_t a1, int32_t a2, int32_t a3,
    int32_t b0, int32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

// Full-rate Ampere / Ada / Blackwell mixed-sign UINT8 x INT8 Tensor Core (ideal for FITQ-128 unsigned codes x s8 acts)
__device__ __forceinline__ void mma_m16n8k32_s32_u8_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    int32_t b0, int32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

// Native Ampere / Ada / Hopper / Blackwell BF16 Tensor Core mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (sm_80+)
__device__ __forceinline__ void mma_m16n8k16_f32_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

// Native Ampere / Ada / Hopper / Blackwell FP16 Tensor Core mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (sm_80+),
// plus Turing sm_75 native 2x mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 (identical lane/fragment layout).
// PTX ISA 9.7.13.4.8 lane mapping (lane = 0..31, groupID = lane >> 2, t4 = lane & 3):
//   A (16x16 row-major f16): a0 = (row groupID, cols 2*t4..+1), a1 = (row groupID+8, cols 2*t4..+1),
//                            a2 = (row groupID, cols 2*t4+8..+9), a3 = (row groupID+8, cols 2*t4+8..+9)
//   B (16x8 col-major f16):  b0 = (col groupID, rows 2*t4..+1), b1 = (col groupID, rows 2*t4+8..+9)
//   D (16x8 row-major f32):  d0 = (groupID, 2*t4), d1 = (groupID, 2*t4+1),
//                            d2 = (groupID+8, 2*t4), d3 = (groupID+8, 2*t4+1)
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%7, %8}, {%9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(b0), "r"(a2), "r"(a3), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

// Native Ampere / Ada / Hopper / Blackwell FP16-accumulate Tensor Core
// mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 (sm_80+, 2x throughput vs f32-acc on sm_86/89/120).
// d0 holds {(groupID, 2*t4), (groupID, 2*t4+1)}, d1 holds {(groupID+8, 2*t4), (groupID+8, 2*t4+1)}.
__device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

// Native Ada / Blackwell FP8 (e4m3) Tensor Core mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (sm_89+)
__device__ __forceinline__ void mma_m16n8k32_f32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

// Blackwell architecture-accelerated FP4 feature guards (sm_100a, sm_120a, sm_121a):
// - VX_ARCH_HAS_HW_FP4_CVT: hardware cvt.rn.f16x2.e2m1x2 & cvt.rn.satfinite.e2m1x2.f32 on sm_100a, sm_120a, sm_121a.
// - VX_ARCH_HAS_MMA_SM120_FP4: warp-level mma.sync...kind::f8f6f4 / kind::mxf4nvf4.block_scale on sm_120a & sm_121a.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && ( \
    defined(__CUDA_ARCH_FEAT_SM100_ALL) || \
    defined(__CUDA_ARCH_FEAT_SM120_ALL) || \
    defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && ( \
      (__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1000 && __CUDA_ARCH_FAMILY_SPECIFIC__ < 1100) || \
      (__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200 && __CUDA_ARCH_FAMILY_SPECIFIC__ < 1300))))
#define VX_ARCH_HAS_HW_FP4_CVT 1
#else
#define VX_ARCH_HAS_HW_FP4_CVT 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && ( \
    defined(__CUDA_ARCH_FEAT_SM120_ALL) || \
    defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200 && __CUDA_ARCH_FAMILY_SPECIFIC__ < 1300))
#define VX_ARCH_HAS_MMA_SM120_FP4 1
#else
#define VX_ARCH_HAS_MMA_SM120_FP4 0
#endif

// Exact 2x FP4 (e2m1x2) -> packed __half2 (uint32_t: low half = nibble 0, high half = nibble 1).
// Uses native PTX cvt.rn.f16x2.e2m1x2 on sm_100a / sm_120a / sm_121a, exact IEEE-754 bit math otherwise.
__device__ __forceinline__ uint32_t cvt_e2m1x2_to_f16x2_u32(uint8_t packed_e2m1x2) {
#if VX_ARCH_HAS_HW_FP4_CVT
  uint32_t out;
  const uint16_t tmp = static_cast<uint16_t>(packed_e2m1x2);
  asm("{ .reg .b8 __vx_fp4, __vx_z;\n"
      "  mov.b16 {__vx_fp4, __vx_z}, %1;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, __vx_fp4; }\n"
      : "=r"(out)
      : "h"(tmp));
  return out;
#else
  const uint32_t n0 = packed_e2m1x2 & 0xfu;
  const uint32_t n1 = (packed_e2m1x2 >> 4) & 0xfu;
  const uint32_t m0 = n0 & 7u, m1 = n1 & 7u;
  const uint32_t h0 = ((n0 & 8u) << 12) | (m0 == 0u ? 0u : (m0 == 1u ? 0x3800u : (0x3800u + (m0 << 9))));
  const uint32_t h1 = ((n1 & 8u) << 12) | (m1 == 0u ? 0u : (m1 == 1u ? 0x3800u : (0x3800u + (m1 << 9))));
  return h0 | (h1 << 16);
#endif
}

// Native Blackwell 5th-gen FP4 (e2m1 x e2m1) Tensor Core mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e2m1.e2m1.f32 (sm_120a/121a)
__device__ __forceinline__ void mma_m16n8k32_f32_e2m1(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e2m1.e2m1.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

// Native Blackwell 5th-gen Block-Scaled MXFP4 Tensor Core mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 (sm_120a/121a)
__device__ __forceinline__ void mma_m16n8k64_mxfp4_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "{%10}, {0, 0}, {%11}, {0, 0};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

// Native Blackwell 5th-gen Block-Scaled NVFP4 Tensor Core mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 (sm_120a/121a)
__device__ __forceinline__ void mma_m16n8k64_nvfp4_ue4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "{%10}, {0, 0}, {%11}, {0, 0};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

#endif  // defined(__CUDACC__)

}  // namespace vx::gpu
