#pragma once
// Central registry of supported public VX_* environment variables for AmpereXceed.
// Cross-checked against docs/CLI_AND_ENV.md by vx-plan-fixture and exposed via `vx env [--json]`.
#include <array>
#include <string_view>

namespace vx {

struct PublicEnvVar {
  std::string_view name;
  std::string_view default_val;
  std::string_view category;
  std::string_view summary;
  bool secret = false;
};

inline constexpr auto kPublicEnvVars = std::to_array<PublicEnvVar>({
    {"VX_DEFAULT_RELAX", "1", "precision", "Enable default-on greedy relaxed acceptance (0 disables, equivalent to --no-relax)."},
    {"VX_LANG_GUARD", "off", "generation", "Prompt-aware script guard mode (off|auto|force) applied across target and drafter heads."},
    {"VX_BAN_MASK", "", "generation", "Path to custom token ban-mask file applied across target and drafter heads."},
    {"VX_KV_DTYPE", "f16", "memory", "Runtime KV cache precision (f16|k32|f32|i8|auto; exact mode enforces f32)."},
    {"VX_API_KEY", "", "serve", "Bearer/x-api-key authentication token for vx serve HTTP endpoints.", true},
    {"VX_MMPROJ", "", "vision", "Path to standalone mmproj-*.gguf multimodal vision projector (auto-discovered beside model when unset)."},
    {"VX_VISION_MAX_PIXELS", "1003520", "vision", "Maximum smart-resized image pixel budget for Qwen4 vision encoding (up to 16777216)."},
    {"VX_VISION_CACHE_ENTRIES", "16", "vision", "Maximum SHA-256 LRU cached image embedding entries in VisionEncoder (0 disables, max 256)."},
    {"VX_AUTO_TP_EP", "1", "parallel", "Enable automatic TP+EP, Dual TP+EP, and Hybrid selection under --stages auto."},
    {"VX_PARALLEL_MODE", "auto", "parallel", "Default multi-GPU parallel mode override (auto|pp|tp_ep|hybrid)."},
    {"VX_PP_LANES", "1", "parallel", "Async 2-lane pipeline-parallel concurrent serving (0 disables; OFF in exact/reproducible)."},
    {"VX_L1_PW", "auto", "parallel", "Multi-GPU L1 pipeline wavefront overlap (0 serialized, 1 overlapped)."},
    {"VX_TP_HOST_FP16", "0", "parallel", "Pure-PCIe Host-L3 AllReduce wire precision (0=FP32, 2=FP16 D2H/FP32 H2D, 1=FP16)."},
    {"VX_TP_LL16", "0", "parallel", "Opt-in release/acquire NVLink LL16 AllReduce packing 3 FP32 values + seq tag (1 enables on verified NVLink cliques; 0 disables)."},
    {"VX_TP_LL16_EAGER", "1", "parallel", "Concurrent peer prefetch in NVLink WORLD=4 LL16 SS4 AllReduce (0 disables)."},
    {"VX_L2_PERSIST", "0", "ampere", "Opt-in L2 cache persistence window on sm_80+ GPUs (0 disables)."},
    {"VX_L2_PERSIST_MB", "", "ampere", "Optional cap in MiB on sm_80+ L2 cache persistence window."},
    {"VX_FITQ_IMMA", "1", "ampere", "FITQ-128 HC3 INT8 Tensor Core (mma.m16n8k32) dispatch on sm_80+ (0=dp4a, 1=auto, 2=force)."},
    {"VX_FITQ_AMPERE_R1", "1", "ampere", "Native Ampere R=1..16 cp.async fused gate+up+SwiGLU and FWHT128 down pair for FITQ-128."},
    {"VX_ROUTER_BF16_TC", "1", "ampere", "Native Ampere BF16 Tensor Core 2-limb router+shg GEMM with dynamic SM-count Split-K."},
    {"VX_P15_FUSED_RP", "1", "ampere", "1-launch fused route+plan+Groups prep+quantization for EP-4 and single-GPU all-VRAM."},
    {"VX_P15_HC_Q8S", "1", "ampere", "Native Ampere 16B-aligned Split-Q8_0 (Q8S) Fused Hyper-Connections."},
    {"VX_P15_SS4", "1", "ampere", "Multi-GPU SS4 fusion for Ampere decode windows."},
    {"VX_TC2_16816_R16", "1", "ampere", "Native Ampere 1-pass R=9..16 mma.m16n8k16 dense decode GEMV across quantized/FP16/BF16/FP4."},
    {"VX_PF_AMPERE_T64", "1", "ampere", "Zero-shuffle Ampere mma.m16n8k16 T64/Dynamic-NB S4 Dense+MoE prefill."},
    {"VX_GDN_STAGE4", "1", "ampere", "4-stage pipelined Tree-verify GDN step kernel for m==1 chains (0 disables)."},
    {"VX_GDN_STEP_NORM_FUSE", "1", "ampere", "Fused 1-warp COL_W=8 GDN step+norm for low-v_heads TP-2/TP-4 decode (0 disables)."},
    {"VX_CUBLAS_LIB", "", "runtime", "Explicit path to libcublas.so.12/13 or cublas64_12/13.dll for prefill, DFlash2, and vision GEMM."},
    {"VX_DRAFTER", "", "spec", "Override path to .vxd or @embedded MTP drafter."},
    {"VX_POPULARITY", "", "offload", "Override path to expert popularity profile file."},
    {"VX_ASSETS_DIR", "", "runtime", "Override path to relocated assets/ directory."},
    {"VX_DFLASH2_MODEL", "", "dmtp", "Auxiliary DFlash2/DMTP model directory or .safetensors path."},
    {"VX_DFLASH2_VOCAB", "", "dmtp", "64K-128K compact vocab token-ID list for auxiliary DFlash2/DMTP drafter."},
    {"VX_DFLASH2_DEVICE", "", "dmtp", "GPU device index for auxiliary or same-GPU co-resident DFlash2/DMTP drafting."},
    {"VX_DFLASH2_DEVICE2", "", "dmtp", "Optional second auxiliary GPU index for dual-device async DFlash2/DMTP drafting."},
    {"VX_DFLASH2_Q4", "auto", "dmtp", "Runtime Q4_1 compression for DFlash2/DMTP drafter (auto=2 on <10 GiB Volta+ when VX_DFLASH2_Q8!=0, 0=off, 1=head, 2=all, 3=head+mlp, 4=mlp, 5=mlp+attn+fc)."},
    {"VX_DFLASH2_Q8", "1", "dmtp", "Runtime Q8_0 quantization for DFlash2/DMTP drafter weights (1=on, 0=BF16/FP16)."},
    {"VX_DFLASH2_HOST_EMB", "auto", "dmtp", "Keep DFlash2/DMTP token_embd table in zero-copy mapped host RAM (auto=1 on <=13.5 GB GPUs, 0=VRAM, 1=host)."},
    {"VX_DFLASH2_BLOCK", "auto", "dmtp", "Override DFlash2/DMTP block horizon up to checkpoint block_size (e.g. 8 or 16)."},
    {"VX_DFLASH2_HYBRID_MTP", "auto", "dmtp", "Hybrid Native-MTP + DFlash2 handoff override (auto|0|1)."},
    {"VX_DFLASH2_WORKER", "1", "dmtp", "Dedicated async worker thread for auxiliary-GPU DFlash2/DMTP drafting (0 disables)."},
    {"VX_DFLASH2_ASYNC", "1", "dmtp", "Overlap auxiliary-GPU DFlash2/DMTP context ingestion with target verify (0 disables)."},
    {"VX_DFLASH2_S4_PREFILL", "1", "dmtp", "Capture 5-layer DFlash2/DMTP hidden taps directly inside S4 chunked prefill."},
    {"VX_DFLASH2_TAP_MODE", "auto", "dmtp", "Override 5-layer tap extraction mode (attn_mix|mixed|1 vs hc4_mean|hc4|0)."},
    {"VX_DFLASH2_TAP_LAYERS", "auto", "dmtp", "Override 5 strictly ascending 0-based target body tap layer indices."},
    {"VX_DFLASH2_ZFULL", "0", "dmtp", "Opt-in exact partition logsumexp normalization in DFlash2/DMTP top-k."},
    {"VX_DFLASH2_TREE", "0", "dmtp", "Opt-in Free-Slot Top-2 sibling branching for standalone DFlash2 verify buckets (0=off, 1=all, 2=strict)."},
    {"VX_DFLASH2_SOLO_LOOKAHEAD", "0", "dmtp", "Opt-in async speculative lookahead draft for solo DFlash2 (0 disables, 1 enables)."},
    {"VX_DFLASH2_AUX_ALT", "0", "dmtp", "Opt-in top-2 alternate candidate token preservation on auxiliary DFlash2 stream (0 disables, 1 enables)."},
    {"VX_DMTP_BATCH_MIN_CAP", "4", "dmtp", "Per-request draft budget below which batched DMTP falls back to Native MTP."},
    {"VX_DMTP_MIN_T1_P", "0.55", "dmtp", "Strict-mode Native MTP T1 confidence gate for DMTP (0.45 on Qwen4)."},
    {"VX_DMTP_MIN_T1_P_RELAX", "0.40", "dmtp", "Relaxed-mode Native MTP T1 confidence gate for DMTP."},
    {"VX_DMTP_TREE", "1", "dmtp", "Free-Slot Top-2 sibling branching inside unused verify-bucket slots (0=off, 1=all, 2=strict)."},
    {"VX_DMTP_EWMA", "1", "dmtp", "Online spike-winsorized verify-bucket latency EWMA tracker."},
    {"VX_DMTP_D2D", "1", "dmtp", "Direct VRAM D2D tap staging for co-resident DMTP (0 forces pinned host staging)."},
    {"VX_PLE_VRAM", "auto", "memory", "Place per-layer token embedding (PLE) table in VRAM when headroom permits (0|1|auto)."},
    {"VX_ALLOW_CROSS_ARCH_EXACT", "0", "precision", "Unverified: allow --mode exact on architectures without dedicated KL certification."},
    {"VX_CPU_ISA", "auto", "offload", "Host CPU expert kernel ISA (auto|avx2|scalar|avxvnni|avx512vnni|avx512)."},
    {"VX_S3", "", "offload", "3-tier offloading track options string (e.g. policy, worker CPUs)."},
    {"VX_S3_CROSS_NUMA", "0", "offload", "Allow cross-NUMA CPU offload workers (0 pins to primary local NUMA node)."},
    {"VX_PF_SHORT_MAX", "auto", "prefill", "Prompt length threshold switching CertainChain decode-graph prefill to S4 chunked prefill."},
    {"VX_PAGED_KV", "1", "memory", "Enable 64-token physical KV cache paging (0 disables)."},
    {"VX_RADIX_CACHE", "1", "memory", "Enable Copy-on-Write radix prefix caching across requests (0 disables)."},
    {"VX_PREFILL_INTERLEAVE", "1", "serve", "Interleave long-prompt prefill chunks with active decode requests (0 disables)."},
    {"VX_AUTO_KV_BUDGET", "1", "memory", "Automatically size default serving slots and context from live VRAM budget."},
    {"VX_STARTUP_TRIAL", "auto", "offload", "Cached startup micro-trials for offload tuning (OFF in reproducible/exact)."},
    {"VX_ONLINE_REPLAN", "1", "offload", "Online 20% EWMA drift replanning during serving (OFF in reproducible/exact)."},
    {"VX_WS_LEND_ASYNC", "0", "offload", "Opt-in progressive async multi-wave H2D fill for post-prefill lent S4 workspace (1 cuts post-prefill TTFT; 0 = full sync)."},
    {"VX_WS_LEND_WAVE_MB", "128", "offload", "Per-wave H2D budget (MiB, [64, 4096]) when VX_WS_LEND_ASYNC=1."},
    {"VX_FAST_LOAD", "1", "runtime", "Parallel NUMA shard prefetching and weight upload on startup (0 disables)."},
    {"VX_MMAP_PREFETCH", "1", "runtime", "Asynchronous mmap page prefetching during model load (0 disables)."},
    {"VX_PROBE_CACHE_DIR", "~/.cache/voltaxceed", "runtime", "Directory storing hardware probe and autotune caches."},
    {"VX_SIM_VRAM_GB", "", "sim", "Simulated per-card VRAM override in GB for planner testing."},
    {"VX_SIM_LINK_GBS", "", "sim", "Simulated PCIe link speed override in GB/s for planner testing."},
    {"VX_WDDM_CAP_FRAC", "0.865", "windows", "Windows WDDM process VRAM cap fraction ([0.50, 0.95], default 0.865)."},
    {"VX_WIN_DIRECT_PIN", "1", "windows", "Windows direct <=256 MB cudaHostAllocMapped chunk pinning (1 avoids 2x RAM spike)."},
    {"VX_WDDM_S4_SUB", "0", "windows", "Opt-in max deferred S4 prefill sub-chunk rows on 8 GiB Windows WDDM cards (e.g. 1024; 0 disables)."},
    {"VX_WDDM_GROW_FLOOR_MB", "1050", "windows", "Minimum WDDM margin (MB) kept beside deferred S4 reserve during s3:grow on <=13.5 GB GPUs."},
    {"VX_WDDM_POST_MARGIN_MB", "", "windows", "Override post-allocation Windows WDDM safety headroom floor in MB."},
    {"VX_HDD_SEQ_LOAD", "1", "runtime", "Sequential gate/up/down tensor-pass copy during single-threaded (--load-threads 1) HDD load (0 disables)."},
});

}  // namespace vx
