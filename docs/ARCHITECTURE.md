# CUDAXceed Architecture Guide / 아키텍처 가이드

[English](#english) · [한국어](#한국어)

---

<a id="english"></a>

## English

CUDAXceed (the portable CUDA upstream base for per-architecture forks such as VoltaXceed) is a standalone, ground-up 3-tier (`VRAM <-> RAM <-> SSD`) offloading inference engine built for **Qwen3.8-Flash-Next** (`general.architecture == "qwen4exp"`: 48 layers of gated delta-net + quantized sparse attention + 512 routed / 10 active + 1 shared experts per layer, plus a 1-layer Multi-Token Prediction (MTP) drafter).

Instead of relying on external runtime frameworks or fixed memory layouts, CUDAXceed measures hardware capabilities at startup, computes an explicit capacity and bandwidth plan, and executes unified speculative verification windows across single or multiple GPUs (measured on `sm_70` Volta, executed on `sm_120a` Blackwell, and compiled across 11 SASS targets from `sm_61` Pascal through `sm_100a`/`sm_120a`/`sm_121a` Blackwell), host NUMA/UMA RAM, and NVMe/SATA SSD storage.

---

### 1. End-to-End Execution Pipeline

Every run in CUDAXceed progresses through six decoupled architectural stages, from startup hardware discovery to online multi-request serving:

```mermaid
flowchart LR
  P["1. Hardware Probe (src/probe)"] --> PL["2. Split & Budget Planner (src/plan, src/multi)"]
  PL --> MM["3. 3-Tier Moving Market (VRAM / RAM / SSD)"]
  MM --> EX["4. Speculative MTP Tree + Chunked Prefill (src/spec, src/prefill)"]
  EX --> MG["5. Multi-GPU Pipeline Runtime (src/multi)"]
  MG --> SV["6. Serving Scheduler & HTTP API (src/serve)"]
```

1. **Hardware Probe (`src/probe/`, `src/platform/`)**:
   - Measures available GPUs (compute capability, SM count, VRAM capacity, `>= 60 ms` P8-wakeup boosted HBM/GDDR device-to-device bandwidth, integrated UMA flag, driver mode TCC vs. WDDM, NVLink / P2P access matrix with NVML `nvmlDeviceGetNvLinkRemotePciInfo_v2` + calibrated bidirectional P2P bandwidth island disambiguation so cross-island PCIe P2P between disjoint NVLink nodes is never misclassified as NVLink), PCIe H2D/D2H bandwidth per card (from x16 Gen4/Gen5 down to x4/x1 risers), process-affinity-aware NUMA topology (`allowed_cpu_ids()`, AMD Zen4c/Zen5c/X3D and Intel hybrid P/E classification), physical CPU cores (filtering out interrupt-heavy cores), multi-worker host RAM streaming bandwidth curve $B_{\text{cpu}}(w)$, and storage device class (NVMe/SATA SSD vs. rotational HDD), persisting results in a hardware- and CPU-mask-fingerprinted disk probe cache (`--remeasure` to refresh) injected across engine, offload, speculative, and CLI startup paths.
2. **Split & Budget Planner (`src/plan/`, `src/multi/split_plan.cpp`)**:
   - Applies the canonical capacity and bandwidth predicates in `src/plan/hw_profile.h` (`kUltraLowVramBytes` `< 7 GB`, `kSmallVramBytes` `< 13 GB`, `kTightStageVramBytes` `<= 18 GiB`, `kHighVramBytes` `>= 23 GB`, `kFullResidencyThreshold` `>= 0.98`, and `is_narrow_pcie_link` `< 5.0 GB/s`), single-binary runtime KV cache modes (`--kv f16|k32|f32|i8|q4|auto` / `VX_KV_DTYPE`, where explicit `i8`/`q4` require `--mode default` and `--opt-in kv_int8`/`kv_q4`, while `VX_AUTO_VRAM_PLAN=1` may dynamically step down `f16 -> i8 -> q4` under VRAM pressure unless KV is pinned via `--kv`, lossy compression is disabled via `--disable`, or the planner is turned off via `VX_AUTO_VRAM_PLAN=0`), throughput-aware `DP×PP` replica selection (`--replicas auto`, up to 48 pipeline stages per replica across the 48 layers and scaling beyond `K > 48` GPUs via multi-replica `DP×PP`), and clique-aware `PP` / `TP+EP` / `Hybrid` parallel mode selection (`--parallel auto|pp|tp_ep|hybrid`; extracting maximal NVLink cliques before subset truncation and comparing Single-Clique `TP+EP`, Multi-Island `Dual TP+EP`, Clique-Aware `Hybrid` `StageGroup` chains with explicit `--split CUTS@G0+G1+...` override, `PP + Dual TP+EP`, and headroom-aware asymmetric `PP`, with exact CPU `spec_measure_tp_fn` S2 sizing and NVLink-island-preserving `--replicas N` DP grouping).
   - Sizes the always-resident VRAM footprint (attention, GDN recurrent state, shared experts, routers, embeddings/head, MTP drafter, KV cache, and chunked prefill workspace) and partitions layers across stages (`--stages auto`) via Dynamic Programming using measured compute/HBM speed, PCIe/P2P bandwidth, and disjoint per-stage host CPU lane throughput.
3. **3-Tier Moving Market (`src/mem/`, `src/offload/`, `src/tier/`)**:
   - Prices every remaining VRAM byte, pinned host RAM slot, and SSD page using a single currency: **critical-path link time saved per verification window**, with clean zero-writeback eviction (`VX_S3_ZERO_WRITEBACK=1`), popularity-sorted low-RAM static exclusive placement (`VX_S3_STATIC_EXCL`, default `auto`, `=1` forces on), and zero-copy mapped host memory on integrated UMA APUs (`VX_UMA_ZEROCOPY`).
   - Dynamically promotes, evicts, and prefetches cold experts across VRAM, NUMA-pinned RAM, and SSD (`ARC` RAM market by default, with `S3-FIFO` available via `VX_S3_FIFO=1`, protected by window-lease contracts; lock-free parallel slab unpacking, adjacent slab coalescing, Linux `io_uring`, runtime `libcufile.so` GDS, multi-NVMe striping, and Windows 10/11 buffered Standby-List I/O with dynamic Windows 11 `IoRing` lookup) while splitting cache misses between on-demand PCIe pulls and NUMA-local host CPU worker queues (`AVX2` default on x86-64, portable scalar, opt-in `AVX-VNNI` / `AVX-512` via `VX_CPU_ISA`, and `ARM64 NEON+SDOT+I8MM` on `aarch64`) with continuous window cost modeling (`AutoWinModel`), startup micro-trials (`VX_STARTUP_TRIAL`, default `auto` loads cached trial winners; `=1` runs live micro-trial), and online drift replanning (`VX_ONLINE_REPLAN`).
4. **Speculative MTP Tree Decoding, Optional `4+1` DFlash2/DMTP & Chunked Prefill (`src/spec/`, `src/prefill/`)**:
   - **Chunked Prefill**: Processes long prompts in cache-friendly chunks using 2-stage `cp.async` Tensor Core / 3-limb `__dp4a` GEMMs across all 32 supported GGUF formats, chunked Tensor Core GDN recurrent prefill (`pf_gdn_gch6` on `sm_70+` and `< 44 KB` `pf_gdn_gch_compact` on `sm_61`/`sm_75`), 128K split-select QSA indexing, single-pass `R > 8` dense prefill, and optional 5-layer (`L5/15/25/35/45`) HC-mean tap capture during S4 prefill (`VX_DFLASH2_S4_PREFILL=1`), lending idle prefill workspace back to the VRAM market across both single-GPU and `PP` stages (`ws_lend`).
   - **Speculative MTP Tree & Optional Auxiliary/Co-Resident Drafter (`DFlash2` / `DMTP`)**: Generates a multi-token candidate tree using the 1-layer MTP drafter, token recycling, and prose N-gram caches, then verifies all tree nodes in a single batched forward window (`R` rows) so every weight read is amortized across multiple candidate tokens. Built by default on **both Linux and Windows** (`CX_ENABLE_DFLASH2=ON`), when `VX_DFLASH2_MODEL` is set AmpereXceed supports **both dedicated auxiliary GPUs and Same-GPU Zero-Copy co-location** (including Pure-PCIe Auto-TP + DFlash2 auto-unlock), auto-detecting either a 5-layer `B=16` DFlash2 hybrid drafter (`4+1` Layer-45 Early-Tap Streaming) or a `T1`-conditioned **DMTP** parallel continuation drafter with automatic 128K EN+KO / 64K KO compact head discovery, optional `VX_DFLASH2_Q4` runtime quantization, multi-slot GPU-batched drafting, automatic Native MTP fallback at high concurrency via `VX_DMTP_BATCH_MIN_CAP`, and per-slot KV contiguity tracking across Radix Prefix Cache / snapshot restores.
5. **Multi-GPU Pipeline & TP/EP Runtime (`src/multi/`)**:
   - Executes stage-local CUDA graphs (`vx::multi::Stage` + `vx::gpu::Engine`) connected by native-atomic P2P or True-NUMA (`mmap + mbind + cudaHostRegister`) double-buffered host staging when non-NVLink / strict IOMMU applies: pipelining concurrent micro-batches across heterogeneous GPUs (`PP`, including zero-flag async 2-lane concurrent serving via `VX_PP_LANES` and variable-bpw tightest-stage prefill/OOM guards), executing full-VRAM `TP+EP` over NVLink LL8/PUSH P2P or Pure-PCIe Multi-SM Zero-Bounce AllReduce + 4-thread NUMA-local `HostL3Reducer` + Full-Duplex Skip-Own DMA S4 prefill (with MTP and multi-slot serving), or chaining arbitrary ordered `StageGroup`s via generalized `Hybrid` (`1PP + TP-4`, `Dual TP-2 -> TP-2`, `Dual TP-4 -> TP-4`, `1PP + Dual TP-2 -> TP-2`, `TP-4 -> 1PP`) with per-group `TpLaunchPool`s, group-level L1 wavefront overlap, and full Tensor Core S4 chunked prefill (`run_hch_prefill_hybrid`) using double-buffered NUMA-pinned inter-group broadcast and zero deferred S4 workspace reservation.
6. **Serving Scheduler & HTTP API (`src/serve/`)**:
   - Schedules concurrent decoding slots and hitless interleaved prefill chunks (`VX_PREFILL_INTERLEAVE=1`) under explicit KV/GDN state budgets, manages a dynamic reference-counted 64-token **Physical KV Page Pool (`VX_PAGED_KV=1`)** and Copy-on-Write **Radix Prefix Cache (`VX_RADIX_CACHE=1`)** across single-GPU, `PP`, `TP+EP`, and `Hybrid` modes (saving attention KV pages, recurrent GDN states, and synchronized multi-rank terminal MTP snapshots, with opt-in IEEE `fp16` GDN state compression enabled via `--opt-in gdn-fp16` in non-reproducible `default` mode; `VX_GDN_STATE_FP16=1` requires `--opt-in gdn-fp16` and `VX_GDN_STATE_FP16=0` forces it off), enables default-on quality-gated relaxed greedy acceptance (`relax`, `R=0.30, prose=0.10`) in unshaped `default` greedy decoding (automatically disabled when `temperature > 0`, structured output / grammar is active, or in `exact` / `reproducible` modes; opt out via `--no-relax`, `VX_DEFAULT_RELAX=0`, or per-request `"vx_relax": 0`), and exposes OpenAI/control (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/status`, `/health`, `/v1/cancel`, `/v1/sleep`, `/v1/wake`, `/tokenize`, `/detokenize`) and Ollama (`/api/chat`, `/api/generate`, `/api/tags`, `/api/version`, `/api/ps`, `/api/show`) endpoints with streaming SSE and tool calling.

---

### 2. Window Execution & Track Hook Architecture

CUDAXceed keeps its base single-GPU execution engine (`src/gpu/engine.cu`) clean and extensible by compiling specialized subsystems ("Tracks") into a unified CUDA translation unit via `src/gpu/tracks.cuh`. During each forward verification window of `R` rows, the base engine invokes track hooks at well-defined layer boundaries:

```mermaid
flowchart TD
  WB["window_begin: Patch device tables, lease slots & scheduler plan"] --> L0["Layer l: Input & Attention / GDN State Update"]
  L0 --> P0["attn_begin: Early Router Predictor 0 -> Grade-1 Link Prefetch (Layer l)"]
  P0 --> HC["Attention / GDN Mix & Hyper-Connection"]
  HC --> P1["ffn_mixed: Lookahead Predictor 1/2 -> Side-Stream Prefetch (Layer l+1, l+2)"]
  P1 --> RT["MoE Router Top-K & Offload/Tier Window Plan"]
  RT --> HIT["VRAM Hits + Shared Expert (GPU Main/Side Stream)"]
  RT --> PULL["Grade-0 On-Demand PCIe Pulls (GPU Pull Stream)"]
  RT --> CPU["CPU Lane Doorbell -> AVX2 Quantized Expert Compute"]
  RT --> SSD["Tier SSD Gate & Async NVMe Read (When Tier Active)"]
  HIT --> JOIN["join: Exactly-Once Atomic Cell Claim + GPU Fallback for Late CPU Chunks"]
  PULL --> JOIN
  CPU --> JOIN
  SSD --> JOIN
  JOIN --> CMB["Rank-Order Combine & Layer Drain Ownership Release"]
  CMB --> TAIL["window_tail / window_end: Grade-2 Background Market Refills & Host Sync"]
```

#### Key Architectural Invariants
- **Unified Verification Window (`src/exec/window.h`)**: Every forward pass operates on a `Window` of `R` rows containing a certain prefix chain followed by speculative tree branches across one or more requests. State writes (KV cache, GDN recurrent state) land in scratch slots and commit only for accepted tokens.
- **Three-Grade Link Scheduler (`src/offload/sched.h`)**:
  - **Grade 0 (Urgent Demand Pull)**: Routed expert is missing from VRAM and not assigned to the CPU lane; pulled immediately into a victim slot.
  - **Grade 1 (Lookahead Prefetch)**: Predicted by early attention/FFN router lookahead (`predictor 0/1/2`) for layers `l`, `l+1`, `l+2`; copied asynchronously on a dedicated 1-SM side stream while the main stream computes attention and hit experts.
  - **Grade 2 (Market Refill)**: High-value experts promoted into the VRAM moving market during idle link intervals or the window tail (`Head` overlap).
- **Exactly-Once Hybrid CPU/GPU Join (`src/exec/lane.h`, `src/offload/moe_stage_gpu.cuh`)**:
  - Each expert chunk assigned to the host AVX2 CPU lane carries an atomic state word (`UNCLAIMED -> CLAIMED_CPU` or `CLAIMED_GPU`).
  - If the GPU finishes its VRAM hits and demand pulls before the CPU lane completes all assigned chunks, the GPU steals remaining `UNCLAIMED` chunks over PCIe ("GPU fallback") so slow host threads or OS jitter never stall the critical path.
- **Window Lease & Layer Drain Safety (`src/offload/p1_window_lease.h`, `src/offload/layer_drain_owner.h`)**:
  - Moving-market VRAM slots and pinned RAM pages are protected by epoch-based window leases and per-layer drain counters, guaranteeing that no background refill or SSD eviction overwrites an expert weight while a GPU stream or CPU worker is still reading it.

---

### 3. Hardware Adaptation & Kernel Registry

#### Architecture-Aware Policies (`src/gpu/arch_policy.cuh` & `src/plan/hw_profile.h`)
- **Per-SM Microarchitecture Helpers (`src/gpu/arch_policy.cuh`)**: Provides active device-adaptive helpers such as `recommended_pull_ctas(sm_count)`, opt-in L2 persistence window configuration (`VX_L2_PERSIST=1` on `sm_80+` GPUs supporting `persistingL2CacheMaxSize > 0`), and `ArchTraits` (`arch_traits_for(cc_code)`) alongside PTX MMA (`m8n8k4`, `m16n8k8`, `m16n8k16`, `m16n8k32.s32.s8`, `m16n8k64.block_scale`) and `cp.async`/`ldmatrix` wrappers across 11 SASS targets from Pascal (`sm_61`) through Blackwell (`sm_100a`/`sm_120a`/`sm_121a`).
- **Unified Capacity & Bandwidth Predicates (`src/plan/hw_profile.h`)**: Scales default serving slots/contexts, prefill workspaces, expert staging buffers, and link scheduler concurrency (`g2_async`, `defer_after`, `pull_async`) across `< 7 GB` / `< 13 GB` entry GPUs (including narrow-riser mining cards such as `CMP 170HX 8 GB` on PCIe x4/x1), 16 GB–24 GB consumer/workstation cards, 32 GB–80 GB datacenter cards, and multi-GPU servers.

#### Self-Selecting Kernel Registry (`src/kern/registry.h`)
- Every quantized GEMV/GEMM, attention, GDN, expert, and offloading policy entry registers a `vx::kern::Entry` in `vx::kern::Registry` specifying its `op`, `impl`, quantization `format` (covering all 32 supported GGUF weight formats: `F32`, `F16`, `BF16`, `Q1_0`, `Q2_0`, `Q4_0..Q8_1`, `Q2_K..Q8_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS..IQ4_XS`, `TQ1_0`, `TQ2_0`, `MXFP4`, `NVFP4`, `VX_NVFP4`, `VX_NVFP3`), row-bucket range (`r_min`, `r_max`), `CardMatch{cc_major, cc_minor}`, and `Precision` grade (`Exact`, `Lossy`, or `Unverified`).
- In `--mode exact` (or `VX_STRICT_VERIFIED=1`), only `(op, format)` entries certified `Precision::Exact` under end-to-end reference teacher-forced $\text{KL} \le 0.001$ gates on `sm_70` (`gemv`: 10 formats, `pf_gemm_hilo`: 14 GGUF formats + `NL3_32`/`NL3_8` and 3 `_L4` packed formats, `expert_gate_up`: 9 formats, `expert_down`: 3 [`IQ4_NL`, `Q2_0`, `Q8_0`], `AVX2`-only CPU `gu`: 9 formats / `down`: 3) are selected unless `--verify` is passed. In `--mode default` and `--mode reproducible`, a 2-pass selector picks `Precision::Exact` / approved `Lossy` kernels first and falls back to `vx gpu-kcheck`-verified compatibility kernels (`kcheck_compat = true`) when an op/format pair has no end-to-end model KL certification yet.

---

### 4. Complete Directory & Source File Map

```text
CUDAXceed/
├── CMakeLists.txt                     # Master build configuration (CUDA architectures, warnings, targets, ctest)
├── cmake/
│   └── arch_pack.cmake                # Architecture pack selection and dispatch wiring
├── CHANGELOG.md                       # Release history for CUDAXceed and architecture forks
├── LICENSE                            # MIT License text
├── README.md                          # Bilingual user guide, quickstart, CLI & tuning reference
├── CONTRIBUTING.md                    # Bilingual contributor guide (hardware profiles, kernel registry, PR checklist)
├── THIRD_PARTY_NOTICES.md             # Open-source attributions and license notices
├── docs/
│   ├── ARCHITECTURE.md                # This bilingual architecture & source tree reference
│   └── ARCH_FORK_GUIDE.md             # Zero-conflict per-architecture fork pack guide (`src/arch/<pack>/`)
├── profiles/
│   └── README.md                      # Hardware profile directory guide for architecture forks
├── assets/                            # Bundled runtime data files (Qwen3.8-Flash-Next & Qwen4-35B-A3B)
│   ├── qwen38fn_popularity.txt        # Empirical per-layer MoE expert routing popularity profile (Qwen3.8-Flash-Next)
│   ├── qwen4_popularity.txt           # Empirical per-layer MoE expert routing popularity profile (Qwen4-35B-A3B)
│   └── qwen38fn_vocab64k_ids.txt      # Reduced 64K draft vocabulary token-ID mapping
├── scripts/                           # Standalone helper scripts
│   ├── cx_verify.sh                   # Build & verification gate helper
│   └── vx_mtp_fetch.py                # Resumable Hugging Face BF16 MTP drafter tensor downloader (`vx fetch-mtp`)
├── third_party/                       # Vendored header/source dependencies (cpp-httplib, nlohmann/json, minja, llama GBNF)
├── src/
│   ├── arch/                          # Architecture-specific kernel hook packs (`portable` default base)
│   │   ├── arch_hooks.h               # Common architecture hook declarations
│   │   └── portable/                  # Portable multi-architecture default hook implementations
│   │       ├── arch_pack.cmake        # Portable pack CMake wiring
│   │       ├── arch_decode_hooks.cuh  # Default decode hook stubs
│   │       ├── arch_pf_gemm_hook.cuh  # Default prefill GEMM hook stubs
│   │       ├── arch_registry_hook.cpp # Default registry hook stubs
│   │       └── arch_tc2_table.cuh     # Default TC2 winner table stubs
│   ├── platform/                      # OS abstraction (Linux & Windows), NUMA/CPU affinity, file I/O, RAM probing
│   │   ├── platform.h                 # Cross-platform memory, threading, high-res timer, and file APIs
│   │   ├── platform_internal.h        # Internal platform helpers
│   │   ├── platform_common.cpp        # Shared OS utilities
│   │   ├── platform_linux.cpp         # Linux syscalls (numa, pthread affinity, direct I/O, /proc/interrupts)
│   │   ├── platform_windows.cpp       # Windows Win32/VirtualAlloc/ProcessorGroup/IOCP implementations
│   │   └── ram_probe.h                # Live available host RAM & safety margin probing
│   ├── core/                          # Fundamental data types, error handling, JSON parser, thread pools
│   │   ├── error.h                    # Status codes, VX_CK macros, exception-safe error propagation
│   │   ├── ggml_types.h / .cpp        # Block quantization descriptors, tensor type traits, byte size calculators
│   │   ├── kv_mode.h                  # Runtime KV cache precision modes (`f16`, `k32`, `f32`, `i8`)
│   │   ├── json.h / .cpp              # Zero-dependency JSON parser and serializer
│   │   └── parallel.h                 # Lightweight parallel-for and barrier primitives
│   ├── quant/                         # Quantization formats, lookup tables, CPU reference dequantization
│   │   ├── dequant.h / .cpp           # Reference block dequantizers (IQ3_S, IQ3_XXS, IQ4_XS, Q2_K..Q8_0, FP16/BF16)
│   │   ├── ggml_tables.h              # Importance-quantization (IQ) grids, signs, and non-linear lookup tables
│   │   ├── nl3.h                      # Non-linear 3-bit codebook helpers
│   │   ├── nl4.h                      # Non-linear 4-bit codebook helpers (`NL4`)
│   │   └── nvfp4.h                    # 4-bit floating-point format helpers
│   ├── gguf/                          # GGUF v2/v3 container parser and multi-shard memory mapper
│   │   └── gguf.h / .cpp              # Zero-copy GGUF header reader, metadata extractor, and tensor index
│   ├── model/                         # Model hyper-parameters, layer topology, and tensor name resolution
│   │   └── qwen4exp.h / .cpp          # Qwen3.8-Flash-Next hybrid GDN + QSA + 512-expert MoE + MTP architecture spec
│   ├── ref/                           # Golden CPU FP32 reference forward pass for bit-accuracy verification
│   │   └── ref_model.h / .cpp         # Layer-by-layer CPU FP32 reference engine & teacher-forcing evaluator
│   ├── probe/                         # Startup hardware & bandwidth discovery (`vx probe`)
│   │   ├── probe.h                    # `GpuInfo`, `LinkMeasure`, `MemBwMeasure`, `PairTopo`, `MultiGpuProbe`, `Options`, `Result` structs
│   │   ├── probe_host.cpp             # CPU topology, IRQ storm core detection, host RAM bandwidth & disk class discovery
│   │   └── probe_cuda.cu              # CUDA device enumeration, TCC/WDDM detection, PCIe H2D/D2H & P2P bandwidth probes
│   ├── plan/                          # Capacity ledger, hardware tier classification, and lossy provenance
│   │   ├── hw_profile.h               # Canonical VRAM/PCIe tier thresholds and adaptive budget predicates
│   │   ├── ledger.h / .cpp            # Unified VRAM/RAM/SSD byte accounting (`vx plan`, `vx sim`)
│   │   ├── loss_identity.h / .cpp     # Cryptographic identity & verification for lossy opt-in masks/policies
│   │   └── loss_provenance.h / .cpp   # Runtime audit trail of active lossy/exact execution switches
│   ├── mem/                           # Static & unified memory market pricing
│   │   └── market.h / .cpp            # Unified VRAM value-per-byte solver (KV vs. experts vs. PLE vs. drafter)
│   ├── exec/                          # Cross-module execution contracts (windows, lanes, state ledgers, sampling)
│   │   ├── window.h                   # Verification Window descriptor (`R` rows, parent tree links, state slots)
│   │   ├── work.h                     # MoE cell work descriptors (`(row, rank) -> (layer, expert, scale)`)
│   │   ├── lane.h                     # Compute/Link/CPU/Disk lane abstractions and atomic cell claim protocol
│   │   ├── layer_drain.h              # Per-layer asynchronous reader drain tracking contract
│   │   ├── close_coordinator.h        # Coordinated engine/stream shutdown and resource release
│   │   └── sampling.h                 # Deterministic Philox-4x32-10 RNG and token sampling contract
│   ├── kern/                          # Hand-tuned CUDA kernels (`sm_61` through `sm_121a`) and kernel registry
│   │   ├── registry.h / .cpp          # `vx::kern::Entry` & `Registry`, `CardMatch` dispatch, Exact/Lossy grading
│   │   ├── kcommon.cuh                # Warp reductions, `dp4a`, Tensor Core MMA helpers, shared memory layouts
│   │   ├── deq.cuh                    # In-register tile dequantization primitives
│   │   ├── gemv.cuh                   # Multi-row quantized GEMV kernels (IQ3_S, IQ4_XS, Q4_K..Q8_0)
│   │   ├── ops.cuh                    # RMSNorm, RoPE, SiLU-gate, GDN recurrent step, and Hyper-Connection ops
│   │   ├── dense_register.h           # Registration of dense & attention kernels into the global registry
│   │   ├── dense_gemv.cuh             # Dense projection GEMVs (Q/K/V/O, router, shared expert, LM head)
│   │   ├── dense_ops.cuh              # Fused normalization, residual, and activation kernels
│   │   ├── dense_expert.cuh           # Routed & shared MoE expert GEMV/GEMM kernels
│   │   ├── dense_gdn_input.cuh        # Gated Delta-Net (GDN) input projection and convolution kernels
│   │   ├── dense_hcq8.h               # Hyper-Connection int8 quantized state mixing helpers
│   │   ├── dense_tc2.cuh / dense_tc2x.cuh / dense_tc2_v3.cuh / dense_tc2_16816.cuh / dense_tc2_dispatch.cuh # Tensor Core (`mma.m8n8k4` & `sm_80+` `mma.m16n8k16`) multi-row kernels
│   │   ├── hc3_expert.cuh / hc3_expert_g3.cuh / hc3_expert_g4.cuh # High-throughput multi-warp quantized MoE expert kernels
│   │   ├── expert_lane_layout.h       # Warp/lane partition geometry for batch-invariant expert kernels
│   │   ├── qsa_fast.cuh               # Quantized Sparse Attention (QSA) & lightning indexer kernels
│   │   ├── kv_q8.cuh                  # Quantized KV cache read/write kernels
│   │   ├── nl3_shfl_lut.cuh           # Warp-shuffle LUT dequantization (`__shfl_sync` codebook lookup)
│   │   ├── pf_gemm.cuh / pf_idx.cuh / pf_ops.cuh # Chunked prefill GEMM, token-grouping, and attention kernels
│   │   ├── h6_combine_u.cuh           # Fused MoE expert output rank-order combine kernel
│   │   ├── h7_q6_kv_ks4.cuh           # Optimized Q6_K / KV projection kernel
│   │   └── h8_upm6_t4.cuh             # Optimized multi-row gate/up projection kernel
│   ├── gpu/                           # Single-GPU execution engine, CUDA graph runner, and track host
│   │   ├── arch_policy.cuh            # Per-SM architecture policy (`sm_61`..`sm_121a` L1 carveout & warp tuning)
│   │   ├── engine.h / .cu             # Public GPU engine interface and compilation root
│   │   ├── engine_impl.cuh            # Engine state allocation, weight loading, and CUDA graph capture
│   │   ├── engine_api.cuh             # Internal device/host API exposed to Track modules
│   │   ├── engine_kcheck.cu           # On-device kernel accuracy & microbenchmark harness (`vx gpu-kcheck`)
│   │   ├── engine_pf_gemm.cu          # Prefill GEMM dispatch translation unit
│   │   ├── kv_page_pool.h             # 64-token CoW reference-counted physical KV page pool
│   │   ├── track.h / tracks.cuh       # Track hook interface and single-TU inclusion hub for spec/offload/prefill/tier/serve/multi
│   │   └── weight_cache.h             # In-process weight retention across benchmark arms
│   ├── offload/                       # VRAM <-> RAM Moving Market, Link Scheduler, and Hybrid CPU Lane
│   │   ├── offload.cmake              # CMake source list for VRAM-RAM offloading
│   │   ├── engine_track.cuh           # Offload track integration (options parser, NUMA pool setup, window hooks)
│   │   ├── moe_stage.h                # `MoeStage` coordinator interface across 6 per-layer hooks
│   │   ├── moe_stage_gpu.cuh          # Device-side offload kernels (plan, demand pull, prefetch, atomic join, fallback)
│   │   ├── moe_stage_host.cuh         # Host-side window lifecycle (`before_launch`, `after_sync`, market updates)
│   │   ├── moe_stage_numa.cuh         # NUMA node pool binding, THP accounting, and worker core assignment
│   │   ├── moe_stage_window.cuh       # Per-window offload stage execution helpers and telemetry
│   │   ├── market_dyn.h / .cpp        # Dynamic moving market (EMA frequency/value tracking, victim selection)
│   │   ├── sched.h / .cpp             # Water-filling & critical-path timetable scheduler (Grades 0, 1, 2)
│   │   ├── cpu_lane.h / .cpp          # Persistent NUMA-pinned host worker threads and futex/spin doorbell
│   │   ├── cpu_kernels.h / .cpp       # Host CPU MoE expert execution entry points (AVX-512 / AVX2 / NEON / scalar dispatch)
│   │   ├── e2cpu/                     # Vectorized AVX2 / FMA / F16C host quantization kernels
│   │   │   ├── vx_act.hpp             # Host activation quantization (FP32 / Q8 block quant)
│   │   │   ├── vx_formats.hpp         # Host block layout definitions
│   │   │   ├── vx_iq_tables.hpp       # Host SIMD lookup tables for IQ3_S / IQ4_XS
│   │   │   ├── vx_kernels_avx2.hpp    # AVX2 gate/up/SiLU/down expert kernels
│   │   │   └── vx_r4_avx2.hpp         # Repacked 4-row cache-line-aligned AVX2 expert kernels
│   │   ├── s3_registry.h / .cpp       # Expert residence table (VRAM static, VRAM moving, RAM, SSD)
│   │   ├── s3_fifo.h                  # S3-FIFO admission and eviction queue
│   │   ├── p1_window_lease.h          # Epoch-based window lease safety for moving VRAM/RAM slots
│   │   ├── p1_leased_policy.h         # Leased routing reuse policy (`P1` opt-in)
│   │   ├── layer_drain_owner.h / layer_drain_shared.h # Asynchronous stream/worker reader drain barriers
│   │   ├── read_lifetime.h            # Expert buffer read-lifetime tracking
│   │   ├── defer_queue.h              # Deferred post-window market maintenance queue
│   │   ├── expert_accept.h            # Expert promotion admission filter
│   │   ├── fixed_loss_policy.h        # Cold-expert tail-skip and static mask policy (`Q2`)
│   │   ├── loss_policy.h              # Dynamic rank/mass pruning policies (`tail_depth`, `union_cap`, `mass_k`)
│   │   ├── ssd_regime.h               # SSD regime detection and link-vs-SSD scheduler handoff
│   │   └── shared.h                   # Shared host/device structs for offload plans and telemetry
│   ├── tier/                          # 3rd-Tier SSD <-> RAM Offloading & State Persistence
│   │   ├── tier.cmake                 # CMake source list for SSD tier
│   │   ├── engine_track.cuh           # SSD tier track hooks for SSD expert staging and PLE paging
│   │   ├── expert_tier.h / .cpp       # SSD expert store, async I/O queue, and RAM staging promotion
│   │   ├── ple_tier.h / .cpp          # Per-Layer Embedding (PLE) RAM/SSD paging manager
│   │   ├── ram_market.h / .cpp        # Host RAM expert cache market (2nd tier between VRAM and SSD)
│   │   ├── ssd_io.h / .cpp            # Cross-platform direct/unbuffered async NVMe/SATA reader
│   │   ├── ssd_gate.cuh               # Device-side gate masking for unlanded SSD experts (`conservative_gate`)
│   │   ├── conservative_gate_contract.h # Contract for safe SSD miss elision vs. synchronous wait
│   │   ├── s3_bridge.cuh              # Bridge connecting SSD/RAM tier state into offload device tables
│   │   ├── pinned.h / .cpp            # Sharded `cudaHostAlloc` pinned memory pool manager
│   │   ├── page_cache.h / .cpp        # User-space page cache for SSD expert shards
│   │   ├── slot_state_store.h / .cpp  # Disk-backed KV + GDN state persistence for paused/preempted requests
│   │   ├── state_image_io.cpp / state_api.h # Serialization of prefix state snapshots
│   │   └── vx_tier_main.cpp           # Standalone tier benchmark & verification driver
│   ├── spec/                          # Speculative Decoding (MTP Drafter, Tree Attention, Token Recycling)
│   │   ├── spec.cmake                 # CMake source list for speculative decoding
│   │   ├── engine_track.cuh           # Speculative track hooks (tree verify windows, MTP drafter passes, commit/rollback)
│   │   ├── spec_drafter_kernels.cuh   # Device kernels for MTP drafter forward pass and expert dispatch
│   │   ├── spec_env_config.cuh        # Speculative runtime environment parsing and drafter fingerprint checks
│   │   ├── spec_step_runtime.cuh      # Multi-step tree verification, L1 wavefront, and acceptance commit runtime
│   │   ├── spec_engine.h              # Public speculative engine configuration and telemetry structs
│   │   ├── tree.h / .cpp              # Candidate token tree topology, dynamic pruning, and budget allocation
│   │   ├── tree_ops.cuh               # Device kernels for tree KV gather, tree mask construction, and state commit
│   │   ├── qsa_tree_fast.cuh          # Tree-aware Quantized Sparse Attention verification kernel
│   │   ├── topk_fast.cuh              # Fast GPU top-k / softmax draft branching kernels
│   │   ├── sampler.h / .cpp           # Speculative verification acceptance sampler (greedy & stochastic)
│   │   ├── dsampler.h / dsampler_dev.cuh / dsampler_gpu.h / .cuh # Device-resident draft & verify samplers
│   │   ├── drafter_file.h / .cpp      # MTP drafter GGUF weight loader and validator
│   │   ├── draft_vocab.h              # Reduced draft vocabulary mapping tables
│   │   ├── dflash2_bridge.h / dflash2_engine.cuh / dflash2_cuda.cu / dflash2_stub.cpp # Optional 4+1 DFlash2 & T1-conditioned DMTP drafters
│   │   ├── side_drafter.cuh           # Auxiliary side-GPU drafter streaming coordination
│   │   ├── suffix_drafter.h           # Online suffix-tree exact continuation drafter
│   │   ├── token_recycling.h          # Adjacency matrix token recycling (zero-overhead draft branch backup)
│   │   ├── prose.h / .cpp             # Online N-gram suffix match drafter for repetitive/structured text
│   │   ├── philox.h                   # Counter-based Philox RNG for reproducible stochastic tree verification
│   │   ├── enumerate.h                # Tree path enumeration helpers
│   │   ├── gold_verify_input.h        # Golden verification input builder for tree invariants
│   │   ├── pipeline_caller.h          # Multi-stage pipeline tree step dispatcher
│   │   ├── prefill_bridge.h           # Handoff bridge from chunked prefill into speculative decoding
│   │   ├── stage_attachment.h         # Per-stage speculative state attachment for multi-GPU pipelines
│   │   ├── snapshot_validation.h      # Prefix snapshot hash & state compatibility validator
│   │   ├── selftest.h / .cpp          # Built-in speculative tree & sampler self-tests
│   │   └── vx_spec_main.cpp / vx_spec_gpu.cpp # Standalone speculative benchmark drivers
│   ├── prefill/                       # Chunked Prefill & Host-Guided Expert Prefetch (single, PP, TP+EP & Hybrid StageGroup)
│   │   ├── prefill.cmake              # CMake source list for chunked prefill
│   │   ├── engine_track.cuh           # Chunked prefill track integration, workspace lending, PP / TP+EP / Hybrid S4 drivers
│   │   ├── prefill.h                  # Chunked prefill configuration and metrics
│   │   ├── pf_engine.cuh              # Device-side grouped expert GEMM, multi-rank PfPipe, and chunked attention execution
│   │   ├── tpep_cublas.cuh / tpep_pf_ops.h / tpep_pf_ops.cu # Runtime dlopen cuBLAS dense prefill GEMM & TP+EP prefill ops
│   │   ├── host_plan.h                # Host-side chunk routing histogram & bulk expert staging planner
│   │   └── vx_pf_main.cpp             # Standalone prefill benchmark driver
│   ├── multi/                         # Multi-GPU Layer-Split Pipeline Parallelism
│   │   ├── multi.cmake                # CMake source list for multi-GPU
│   │   ├── engine_track.cuh           # Inter-stage activation/tree handoff hooks
│   │   ├── split_plan.h / .cpp        # Automatic capacity- and PCIe-weighted layer partitioner (`--stages auto`)
│   │   ├── stage.h                    # Single pipeline stage descriptor (`[l_begin, l_end)`, device UUID, streams)
│   │   ├── multi_engine.h / .cpp      # Multi-GPU runtime coordinator, P2P / pinned mailbox transfer, micro-batching
│   │   ├── peer_lifetime.h            # Cross-GPU P2P buffer lifetime and event synchronization guard
│   │   └── layer_topk.h               # Per-layer dynamic top-k routing configuration across stages
│   ├── serve/                         # Multi-Request Scheduler, Prefix Cache, and OpenAI/Ollama HTTP Server
│   │   ├── serve.cmake / serve_sources.cmake # CMake source lists for serving
│   │   ├── engine_track.cuh / engine_hooks.h # multi-slot batching hooks into the GPU engine
│   │   ├── backend.h                  # Abstract inference backend interface
│   │   ├── gpu_backend.cpp            # Production GPU backend (connects server/CLI to unified GPU/offload/speculative engine)
│   │   ├── mock_backend.cpp           # Deterministic mock backend for protocol & scheduler unit tests
│   │   ├── sched.h / .cpp             # Multi-request slot scheduler, chunked prefill interleaving, prefix cache
│   │   ├── http_server.h / .cpp       # Cross-platform multithreaded HTTP/1.1 & SSE streaming server
│   │   ├── openai.h / .cpp            # OpenAI `/v1/chat/completions` & `/v1/models` handler + tool-call parser
│   │   ├── ollama.h / .cpp            # Ollama `/api/generate`, `/api/chat`, & `/api/tags` handler
│   │   ├── tokenizer.h / .cpp         # GGUF BPE tokenizer (UTF-8 byte fallback, special tokens, vocabulary lookup)
│   │   ├── chat_template.h / .cpp     # ChatML / Qwen3 tool-use & thinking prompt formatter
│   │   ├── grammar.h / .cpp           # JSON schema & structured output constraint state machine
│   │   ├── sha256.h / .cpp            # SHA-256 implementation for prefix cache keys and shard receipts
│   │   ├── notice.h / .cpp            # Startup hardware & configuration diagnostic banner printer
│   │   ├── cli.h / .cpp               # Command-line parser and interactive `vx chat` REPL
│   │   └── vx_serve_main.cpp          # Standalone server test entrypoint
│   └── cli/                           # Unified `vx` binary entrypoint
│       ├── vx_main.cpp                # Top-level subcommand router (`probe`, `plan`, `sim`, `chat`, `run`, `serve`, `bench`, `gpu-kcheck`)
│       ├── vx_gpu_cmd.cpp             # GPU execution & kernel verification subcommand handlers
│       └── vx_pf_cmd.cpp              # Prefill subcommand handler
└── tests/                             # CTest automated unit & contract verification suite
    ├── plan_fixture.cpp               # Hardware profile, VRAM/RAM ledger, and multi-GPU split planner tests
    ├── close_fixture.cpp              # Asynchronous engine shutdown and drain coordinator tests
    ├── gold_verify_input_fixture.cpp  # Speculative tree verification input invariant tests
    ├── loss_policy_fixture.cpp        # Dynamic expert pruning policy tests
    ├── p1_lease_bulk_fixture.cpp      # Window lease safety and bulk eviction/promotion tests
    ├── quant_30fmt_fixture.cpp        # 32-format GGUF dequantization, reference dot-product & SIMD invariance tests
    └── test_mtp_fetch_offline.py      # Offline loopback Range-fetch & SHA-256 verification test suite
```

---

<a id="한국어"></a>

## 한국어

CUDAXceed(및 VoltaXceed 등 아키텍처별 포크의 포터블 CUDA 업스트림 기반)는 **Qwen3.8-Flash-Next**(`general.architecture == "qwen4exp"`: 48개 레이어의 Gated Delta-Net + 양자화 희소 어텐션 + 레이어당 라우팅 전문가 512개 중 활성 10개 + 공유 전문가 1개, 그리고 1레이어 다중 토큰 예측(MTP) 드래프터)를 위해 다른 프레임워크 위에 얹지 않고 처음부터 설계한 **3계층(`VRAM <-> RAM <-> SSD`) 오프로딩 추론 엔진**입니다.

고정된 메모리 배치나 외부 런타임에 의존하는 대신, 기동 시 하드웨어 성능을 실측하고 용량·대역폭 계획을 수립한 뒤, 단일 또는 다중 GPU(`sm_70` Volta 실측, `sm_120a` Blackwell 실기 구동, `sm_61` Pascal부터 `sm_100a`/`sm_120a`/`sm_121a` Blackwell까지 11개 네이티브 SASS 타깃 컴파일), 호스트 NUMA/UMA RAM, NVMe/SATA SSD 전반에서 통합 투기 검증 창(Verification Window)을 실행합니다.

---

### 1. 전체 실행 파이프라인 (End-to-End Execution Pipeline)

CUDAXceed의 모든 실행은 기동 시 하드웨어 탐색부터 온라인 다중 요청 서빙까지 6개의 모듈화된 아키텍처 단계를 거칩니다:

```mermaid
flowchart LR
  P["1. 하드웨어 탐색 Probe (src/probe)"] --> PL["2. 분할 및 예산 계획기 (src/plan, src/multi)"]
  PL --> MM["3. 3계층 이동 시장 (VRAM / RAM / SSD)"]
  MM --> EX["4. 투기적 MTP 트리 + 청크 프리필 (src/spec, src/prefill)"]
  EX --> MG["5. 다중 GPU 파이프라인 런타임 (src/multi)"]
  MG --> SV["6. 서빙 스케줄러 및 HTTP API (src/serve)"]
```

1. **하드웨어 탐색 (`src/probe/`, `src/platform/`)**:
   - 장착된 모든 GPU(연산 능력, SM 수, VRAM 용량, `>= 60 ms` P8 클럭 승압 예열 후 실측한 HBM/GDDR 대역폭, 통합 UMA 여부, TCC/WDDM 드라이버 모드, NVML `nvmlDeviceGetNvLinkRemotePciInfo_v2` 및 보정된 양방향 P2P 대역폭 아일랜드 판별을 결합해 서로 다른 NVLink 노드 간 PCIe P2P 오분류를 차단하는 NVLink·P2P 접근 행렬), 카드별 PCIe H2D/D2H 실효 대역폭(Gen4/Gen5 x16부터 x4/x1 마이닝 라이저까지), 프로세스 친화도 인지형 NUMA 토폴로지(`allowed_cpu_ids()`, AMD Zen4c/Zen5c/X3D 및 Intel 하이브리드 P/E 분류), 물리 CPU 코어(인터럽트 집중 코어 자동 제외), 다중 워커 호스트 RAM 읽기 대역폭 곡선 $B_{\text{cpu}}(w)$, 저장장치 종류(NVMe/SATA SSD 대 회전식 HDD)를 기동 시 탐색하고 하드웨어·CPU 마스크 지문 기반 디스크 캐시에 저장하여 엔진, 오프로딩, 투기, CLI의 모든 기동 경로에 일관되게 주입합니다(`--remeasure`로 재측정 가능).
2. **분할 및 예산 계획기 (`src/plan/`, `src/multi/split_plan.cpp`)**:
   - `src/plan/hw_profile.h`의 표준 용량·대역폭 상수 및 판정 함수(`kUltraLowVramBytes` `< 7 GB`, `kSmallVramBytes` `< 13 GB`, `kTightStageVramBytes` `<= 18 GiB`, `kHighVramBytes` `>= 23 GB`, `kFullResidencyThreshold` `>= 0.98`, `is_narrow_pcie_link` `< 5.0 GB/s`), 단일 바이너리 런타임 KV 캐시 정밀도(`--kv f16|k32|f32|i8|q4|auto` / `VX_KV_DTYPE`, 명시적 `i8`/`q4`는 `--mode default` 및 `--opt-in kv_int8`/`kv_q4` 필요, 미지정 시 `VX_AUTO_VRAM_PLAN=1`이 VRAM 압박 조건에서 `f16 -> i8 -> q4` 동적 전환하며 `--kv f16`은 KV만 고정, `--disable`은 손실 압축 차단, `VX_AUTO_VRAM_PLAN=0`은 동적 플래너 전체 비활성화), 처리량 기반 `DP×PP` 복제본 자동 선택(`--replicas auto`, 복제본당 최대 48스테이지 및 `K > 48`장 다중 복제 확장), 클리크 인지형 `PP` / `TP+EP` / `Hybrid` 병렬 모드 선택(`--parallel auto|pp|tp_ep|hybrid`; 부분집합 절단 전에 최대 NVLink 클리크를 추출하여 단일 클리크 `TP+EP`, 다중 아일랜드 `Dual TP+EP`, `--split CUTS@G0+G1+...` 명시 지정을 지원하는 일반화 `Hybrid` `StageGroup` 체인, `PP + Dual TP+EP`, 비대칭 VRAM 여유공간 인식 `PP`를 비교하며 정확한 CPU `spec_measure_tp_fn` S2 실측 및 NVLink 아일랜드 보존 `--replicas N` DP 분할 적용)을 수행합니다.
   - 상주 필수 VRAM 영역(어텐션, GDN 순환 상태, 공유 전문가, 라우터, 임베딩/헤드, MTP 드래프터, KV 캐시, 청크 프리필 작업 공간)을 먼저 확보한 뒤, 실측 연산/HBM 속도·PCIe/P2P 대역폭·스테이지별 비중복 CPU 차선 처리량을 반영한 동적 계획법(DP)으로 다중 GPU 레이어 분할(`--stages auto`)을 계산합니다.
3. **3계층 이동 시장 (`src/mem/`, `src/offload/`, `src/tier/`)**:
   - 남은 모든 VRAM 바이트, 고정(Pinned) 호스트 RAM 슬롯, SSD 페이지의 가치를 **검증 창(Window)당 아끼는 임계 경로 링크 시간**이라는 단일 통화로 매기며, 무역기록 클린 퇴거(`VX_S3_ZERO_WRITEBACK=1`), 인기도 정렬 기반 저RAM 정적 배타 배치(`VX_S3_STATIC_EXCL`, 기본값 `auto`, `=1`은 강제 활성), 통합 UMA APU 제로카피(`VX_UMA_ZEROCOPY`)를 지원합니다.
   - 기본 `ARC` RAM 캐시 시장(`VX_S3_FIFO=1` 설정 시 `S3-FIFO` 옵트인)과 창 임대(Window Lease) 계약을 통해 VRAM, NUMA 고정 RAM, SSD 사이에서 전문가를 동적으로 승격·교체·사전 인출(Prefetch)하며(무잠금 병렬 슬랩 언패킹, 인접 읽기 병합, Linux `io_uring`, 런타임 `libcufile.so` GDS, 다중 NVMe 스트라이핑, Windows 10/11 버퍼드 Standby-List I/O 및 Windows 11 동적 `IoRing` 조회), 캐시 미스를 온디맨드 PCIe 전송과 NUMA 노드 로컬 CPU 작업 큐(x86-64 기본 `AVX2`, 스칼라, `VX_CPU_ISA` 옵트인 `AVX-VNNI` / `AVX-512`, `aarch64` `ARM64 NEON+SDOT+I8MM`)로 연속 창 비용 모델(`AutoWinModel`), 기동 마이크로 트라이얼(`VX_STARTUP_TRIAL`, 기본값 `auto`는 캐시된 승자 적재, `=1`은 라이브 마이크로 트라이얼 실행), 온라인 드리프트 재계획(`VX_ONLINE_REPLAN`)에 따라 분담합니다.
4. **투기적 MTP 트리 디코딩, 선택형 `4+1` DFlash2/DMTP 및 청크 프리필 (`src/spec/`, `src/prefill/`)**:
   - **청크 프리필**: 32종 GGUF 가중치 형식 전체에 대한 2단 `cp.async` 네이티브 텐서 코어 / 3-limb `__dp4a` GEMM, GDN 청크 텐서 코어 순환 프리필(`sm_70+` `pf_gdn_gch6`, `sm_61`/`sm_75` `< 44 KB` `pf_gdn_gch_compact`), 128K 분할 선택 QSA 인덱싱, 단일 패스 `R > 8` 밀집 프리필, 그리고 S4 프리필 중 5-레이어(`L5/15/25/35/45`) HC-평균 탭 추출(`VX_DFLASH2_S4_PREFILL=1`)로 긴 프롬프트를 처리하며, 프리필이 쉬는 동안에는 단일 GPU 및 `PP` 다중 스테이지 전반에서 프리필 작업 공간을 VRAM 이동 시장에 대여(`ws_lend`)합니다.
   - **투기적 MTP 트리 및 선택형 보조/동일-GPU 드래프터 (`DFlash2` / `DMTP`)**: 1레이어 MTP 드래프터, 토큰 재활용(Token Recycling), 산문 N-gram 캐시를 결합해 후보 토큰 트리를 생성하고, 단일 배치 검증 창(`R`개 행)으로 한 번에 검증하여 가중치 읽기 비용을 여러 후보 토큰에 걸쳐 상각합니다. **Linux 및 Windows 모두에서 기본 빌드**(`CX_ENABLE_DFLASH2=ON`)되며 `VX_DFLASH2_MODEL` 지정 시 **전용 보조 GPU뿐 아니라 단일 GPU 코로케이션(Same-GPU Zero-Copy)** 및 **Pure-PCIe Auto-TP + DFlash2 자동 언락**을 지원하고, 5-레이어 `B=16` DFlash2 하이브리드 드래프터(`4+1` Layer-45 Early-Tap Streaming) 또는 `T1` 조건부 **DMTP** 병렬 연속 드래프터를 자동 감지합니다(128K EN+KO / 64K KO 콤팩트 어휘 헤드 자동 탐색, `VX_DFLASH2_Q4` 런타임 양자화, 멀티슬롯 GPU 배치 드래프팅, 고동시성 구간 `VX_DMTP_BATCH_MIN_CAP` 기반 Native MTP 자동 폴백, Radix Prefix Cache·스냅샷 복원 시 슬롯별 KV 연속성 무결성 추적 포함).
5. **다중 GPU 파이프라인 및 TP/EP 런타임 (`src/multi/`)**:
   - 각 스테이지의 로컬 CUDA 그래프(`vx::multi::Stage` + `vx::gpu::Engine`)를 네이티브 아토믹 P2P 또는 비-NVLink·엄격 IOMMU 보호용 True-NUMA(`mmap + mbind + cudaHostRegister`) 더블버퍼 호스트 스테이징으로 연결하여, 이기종 다중 GPU 파이프라인(`PP`, 무플래그 비동기 2-레인 동시 서빙 `VX_PP_LANES` 및 가변 비트폭 최밀 스테이지 프리필·OOM 가드 포함), NVLink LL8/PUSH P2P 또는 순수 PCIe Multi-SM Zero-Bounce AllReduce + 4스레드 NUMA-로컬 `HostL3Reducer` + Full-Duplex Skip-Own DMA S4 프리필 기반 전량 VRAM `TP+EP`(MTP 및 다중 슬롯 서빙 포함), 또는 임의 순서의 `StageGroup`을 체이닝하는 일반화 `Hybrid`(`1PP + TP-4`, `Dual TP-2 -> TP-2`, `Dual TP-4 -> TP-4`, `1PP + Dual TP-2 -> TP-2`, `TP-4 -> 1PP`)를 그룹별 `TpLaunchPool`, 그룹 단위 L1 웨이브프론트 중첩, 이중 버퍼 NUMA 고정 호스트 브로드캐스트 및 지연 S4 예약 0바이트 기반 풀 텐서 코어 S4 청크드 프리필(`run_hch_prefill_hybrid`)과 함께 실행합니다.
6. **서빙 스케줄러 및 HTTP API (`src/serve/`)**:
   - 명시적인 KV/GDN 상태 예산 아래 다중 디코딩 슬롯과 무중단 인터리빙 프리필 청크(`VX_PREFILL_INTERLEAVE=1`)를 스케줄링하며, 단일 GPU·`PP`·`TP+EP`·`Hybrid` 전 모드에서 동적 참조 카운팅 64토큰 **물리 KV 페이지 풀(`VX_PAGED_KV=1`)** 및 Copy-on-Write **기수 프리픽스 캐시(`VX_RADIX_CACHE=1`)**(어텐션 KV 페이지, 순환 GDN 상태, 다중 랭크 종단 MTP 스냅샷 동기 복원, 비-재현 `default` 모드에서 `--opt-in gdn-fp16`으로 IEEE `fp16` 상태 압축 활성화, `VX_GDN_STATE_FP16=1` 단독 지정은 거부되며 `VX_GDN_STATE_FP16=0`으로 강제 해제 가능)를 제공하고, 비제약 그리디 `default` 디코딩 시 품질 검증을 통과한 완화 그리디 수락(`relax`, `R=0.30, prose=0.10`)을 기본 활성화하며(`temperature > 0`, 구조화 출력·문법 활성 시, 또는 `exact` / `reproducible` 모드에서는 자동 OFF; `--no-relax`, `VX_DEFAULT_RELAX=0`, 또는 요청별 `"vx_relax": 0`으로 해제), OpenAI·제어(`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/status`, `/health`, `/v1/cancel`, `/v1/sleep`, `/v1/wake`, `/tokenize`, `/detokenize`) 및 Ollama(`/api/chat`, `/api/generate`, `/api/tags`, `/api/version`, `/api/ps`, `/api/show`) 호환 API를 노출합니다.

---

### 2. 검증 창 실행 및 트랙 훅(Track Hook) 아키텍처

CUDAXceed는 단일 GPU 기본 실행 엔진(`src/gpu/engine.cu`)을 깔끔하게 유지하면서, `src/gpu/tracks.cuh`를 통해 특화 서브시스템("트랙")들을 단일 CUDA 번역 단위로 결합합니다. `R`개 행으로 구성된 각 검증 창이 실행될 때 기본 엔진은 레이어 경계마다 정해진 트랙 훅을 호출합니다:

```mermaid
flowchart TD
  WB["window_begin: 디바이스 테이블 패치, 임대 슬롯 및 스케줄러 계획 적재"] --> L0["레이어 l: 입력 및 어텐션 / GDN 상태 갱신"]
  L0 --> P0["attn_begin: 조기 라우터 예측기 0 -> 1등급 링크 프리페치 (레이어 l)"]
  P0 --> HC["어텐션 / GDN 혼합 및 Hyper-Connection"]
  HC --> P1["ffn_mixed: 선행 예측기 1/2 -> 사이드 스트림 프리페치 (레이어 l+1, l+2)"]
  P1 --> RT["MoE 라우터 Top-K 및 오프로딩/티어 창 실행 계획"]
  RT --> HIT["VRAM 히트 + 공유 전문가 실행 (GPU 메인/사이드 스트림)"]
  RT --> PULL["0등급 온디맨드 PCIe 당겨오기 (GPU Pull 스트림)"]
  RT --> CPU["CPU 차선 도어벨 -> AVX2 양자화 전문가 연산"]
  RT --> SSD["계층 SSD 게이트 및 비동기 NVMe 읽기 (SSD 계층 활성 시)"]
  HIT --> JOIN["join: 정확히 한 번(Exactly-Once) 원자적 셀 수거 + 지연 CPU 청크 GPU 폴백"]
  PULL --> JOIN
  CPU --> JOIN
  SSD --> JOIN
  JOIN --> CMB["순위 순서(Rank-Order) 결합 및 레이어 드레인 소유권 해제"]
  CMB --> TAIL["window_tail / window_end: 2등급 백그라운드 시장 보충 및 호스트 동기화"]
```

#### 핵심 아키텍처 불변성 (Invariants)
- **통합 검증 창 (`src/exec/window.h`)**: 모든 순전파는 하나 이상의 요청에 걸친 확정 토큰 사슬(Certain Chain)과 투기적 트리 가지들로 이루어진 `R`개 행의 `Window` 단위로 동작합니다. 상태 쓰기(KV 캐시, GDN 순환 상태)는 스크래치 슬롯에 기록되며 수락된 토큰만 최종 커밋됩니다.
- **3등급 링크 스케줄러 (`src/offload/sched.h`)**:
  - **0등급 (긴급 온디맨드 당겨오기)**: 라우팅된 전문가가 VRAM에 없고 CPU 차선에도 배정되지 않은 경우 희생(Victim) 슬롯으로 즉시 가져옵니다.
  - **1등급 (선행 예측 프리페치)**: 어텐션/FFN 조기 라우터 예측기(`predictor 0/1/2`)가 레이어 `l`, `l+1`, `l+2`에 대해 예측한 전문가를 메인 스트림 연산과 동시에 전용 사이드 스트림(1 SM)으로 비동기 복사합니다.
  - **2등급 (시장 보충 Refill)**: 링크 유휴 구간이나 창 꼬리(`Head` 연산과 중첩) 동안 가치가 높은 전문가를 VRAM 이동 시장으로 승격시킵니다.
- **정확히 한 번(Exactly-Once) 하이브리드 CPU/GPU 합류 (`src/exec/lane.h`, `src/offload/moe_stage_gpu.cuh`)**:
  - 호스트 AVX2 CPU 차선에 배정된 각 전문가 청크는 원자적 상태 워드(`UNCLAIMED -> CLAIMED_CPU` 또는 `CLAIMED_GPU`)를 가집니다.
  - 만약 CPU 차선이 배정된 청크를 모두 끝내기 전에 GPU가 VRAM 히트 및 0등급 당겨오기 연산을 마치면, GPU가 아직 `UNCLAIMED` 상태인 남은 청크를 PCIe 너머로 직접 가져와 처리("GPU 폴백")하므로 호스트 스레드 지연이나 OS 지터가 임계 경로를 가로막지 않습니다.
- **창 임대(Window Lease) 및 레이어 드레인 안전성 (`src/offload/p1_window_lease.h`, `src/offload/layer_drain_owner.h`)**:
  - 이동 시장의 VRAM 슬롯과 고정 RAM 페이지는 에포크 기반 창 임대와 레이어별 드레인 카운터로 보호되어, GPU 스트림이나 CPU 작업자가 읽고 있는 전문가 가중치를 백그라운드 보충이나 SSD 교체가 덮어쓰지 않음을 보장합니다.

---

### 3. 하드웨어 적응형 정책 및 커널 등록부

#### 아키텍처 인지형 정책 (`src/gpu/arch_policy.cuh` & `src/plan/hw_profile.h`)
- **SM 마이크로아키텍처별 보조 정책 (`src/gpu/arch_policy.cuh`)**: `recommended_pull_ctas(sm_count)`, 옵트인 L2 캐시 상주 창 설정(`persistingL2CacheMaxSize > 0`을 지원하는 `sm_80+` GPU의 `VX_L2_PERSIST=1`), `ArchTraits`(`arch_traits_for(cc_code)`)와 함께 Pascal(`sm_61`)부터 Blackwell(`sm_100a`/`sm_120a`/`sm_121a`)까지 11개 네이티브 SASS 타깃의 PTX MMA(`m8n8k4`, `m16n8k8`, `m16n8k16`, `m16n8k32.s32.s8`, `m16n8k64.block_scale`) 및 `cp.async`/`ldmatrix` 래퍼를 제공합니다.
- **통합 하드웨어 용량·대역폭 판정 (`src/plan/hw_profile.h`)**: `< 7 GB` / `< 13 GB` 보급형 GPU(PCIe x4/x1 라이저에 장착된 `CMP 170HX 8 GB` 등 포함)부터 16 GB~24 GB 소비자/워크스테이션 카드, 32 GB~80 GB 데이터센터 카드, 다중 GPU 서버까지 감지된 VRAM과 PCIe 대역폭에 맞춰 기본 서빙 슬롯·문맥 길이, 프리필 작업 공간, 전문가 스테이징 버퍼, 링크 스케줄러 비동기 옵션(`g2_async`, `defer_after`, `pull_async`)을 조정합니다.

#### 자기 선택형 커널 등록부 (`src/kern/registry.h`)
- 모든 양자화 GEMV/GEMM, 어텐션, GDN, 전문가 커널 및 오프로딩 정책 항목은 연산 이름(`op`), 구현 계열(`impl`), 가중치 양자화 형식(`F32`, `F16`, `BF16`, `Q1_0`, `Q2_0`, `Q4_0..Q8_1`, `Q2_K..Q8_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS..IQ4_XS`, `TQ1_0`, `TQ2_0`, `MXFP4`, `NVFP4`, `VX_NVFP4`, `VX_NVFP3` 등 32종), 행 버킷 구간(`r_min`, `r_max`), 대상 아키텍처(`CardMatch{cc_major, cc_minor}`), 정밀도 등급(`Precision::Exact`, `Lossy`, `Unverified`)을 담은 `vx::kern::Entry`를 `vx::kern::Registry`에 등록합니다.
- `--mode exact`(또는 `VX_STRICT_VERIFIED=1`)에서는 `sm_70` 종단간 참조 교사 강제(TF) $\text{KL} \le 0.001$ 검증을 통과한 `(op, format)` 조합(`gemv` 10종, `pf_gemm_hilo` 14종 GGUF + `NL3_32`/`NL3_8` 및 `_L4` 3종, `expert_gate_up` 9종, `expert_down` 3종[`IQ4_NL`, `Q2_0`, `Q8_0`], `AVX2` 전용 CPU `gu` 9종 / `down` 3종)의 `Precision::Exact` 커널만 선택되며(`--verify` 지정 시 예외), `--mode default` 및 `--mode reproducible`에서는 2단계 선택기가 검증된 커널을 우선 고른 뒤 종단 모델 KL 미측정 연산·형식 조합에 한해 `vx gpu-kcheck` 검증을 마친 호환 커널(`kcheck_compat = true`)로 안전하게 폴백합니다.

---

### 4. 전체 디렉터리 및 소스 파일 지도

```text
CUDAXceed/
├── CMakeLists.txt                     # 마스터 빌드 설정 (CUDA 아키텍처, 컴파일러 경고, 타깃, ctest)
├── cmake/
│   └── arch_pack.cmake                # 아키텍처 팩 선택 및 디스패치 연결
├── CHANGELOG.md                       # CUDAXceed 및 아키텍처 포크 릴리스 이력
├── LICENSE                            # MIT 라이선스 전문
├── README.md                          # 영/한 사용자 가이드, 빠른 시작, CLI 및 튜닝 레퍼런스
├── CONTRIBUTING.md                    # 영/한 기여 가이드 (하드웨어 프로파일, 커널 등록부, PR 체크리스트)
├── THIRD_PARTY_NOTICES.md             # 오픈소스 출처 및 라이선스 고지
├── docs/
│   ├── ARCHITECTURE.md                # 영/한 아키텍처 및 소스 트리 가이드 (본 문서)
│   └── ARCH_FORK_GUIDE.md             # 무충돌 아키텍처 포크 팩 가이드 (`src/arch/<pack>/`)
├── profiles/
│   └── README.md                      # 아키텍처 포크용 하드웨어 프로파일 디렉터리 안내
├── assets/                            # 기본 동봉 런타임 데이터 파일 (Qwen3.8-Flash-Next & Qwen4-35B-A3B)
│   ├── qwen38fn_popularity.txt        # 레이어별 MoE 전문가 라우팅 실측 인기도 프로파일 (Qwen3.8-Flash-Next)
│   ├── qwen4_popularity.txt           # 레이어별 MoE 전문가 라우팅 실측 인기도 프로파일 (Qwen4-35B-A3B)
│   └── qwen38fn_vocab64k_ids.txt      # 축소 64K 드래프트 어휘 토큰 ID 매핑 테이블
├── scripts/                           # 독립 보조 스크립트
│   ├── cx_verify.sh                   # 빌드 및 검증 관문 헬퍼 스크립트
│   └── vx_mtp_fetch.py                # 이어받기를 지원하는 Hugging Face BF16 MTP 드래프터 텐서 다운로더 (`vx fetch-mtp`)
├── third_party/                       # 내장 서드파티 의존성 (cpp-httplib, nlohmann/json, minja, llama GBNF)
├── src/
│   ├── arch/                          # 아키텍처별 커널 훅 팩 (`portable` 기본 베이스)
│   │   ├── arch_hooks.h               # 공통 아키텍처 훅 선언부
│   │   └── portable/                  # 포터블 멀티-아키텍처 기본 훅 구현체
│   │       ├── arch_pack.cmake        # 포터블 팩 CMake 연결
│   │       ├── arch_decode_hooks.cuh  # 기본 디코드 훅 스텁
│   │       ├── arch_pf_gemm_hook.cuh  # 기본 프리필 GEMM 훅 스텁
│   │       ├── arch_registry_hook.cpp # 기본 커널 등록부 훅 스텁
│   │       └── arch_tc2_table.cuh     # 기본 TC2 승자 테이블 스텁
│   ├── platform/                      # OS 추상화 (Linux & Windows), NUMA/CPU 친화도, 파일 I/O, RAM 탐색
│   │   ├── platform.h                 # 크로스 플랫폼 메모리, 스레딩, 고해상도 타이머 및 파일 API
│   │   ├── platform_internal.h        # 플랫폼 내부 헬퍼
│   │   ├── platform_common.cpp        # 공통 OS 유틸리티
│   │   ├── platform_linux.cpp         # Linux 시스템 콜 (numa, pthread 친화도, Direct I/O, /proc/interrupts)
│   │   ├── platform_windows.cpp       # Windows Win32/VirtualAlloc/ProcessorGroup/IOCP 구현체
│   │   └── ram_probe.h                # 실시간 가용 호스트 RAM 및 안전 여유분 탐색
│   ├── core/                          # 기본 데이터 타입, 에러 처리, JSON 파서, 병렬 스레드 풀
│   │   ├── error.h                    # 상태 코드, VX_CK 매크로, 예외 안전 에러 전파
│   │   ├── ggml_types.h / .cpp        # 블록 양자화 서술자, 텐서 타입 특성, 바이트 크기 계산기
│   │   ├── kv_mode.h                  # 런타임 KV 캐시 정밀도 모드 (`f16`, `k32`, `f32`, `i8`)
│   │   ├── json.h / .cpp              # 외부 의존성 없는 JSON 파서 및 직렬화기
│   │   └── parallel.h                 # 경량 병렬 루프 및 배리어 프리미티브
│   ├── quant/                         # 양자화 형식, 룩업 테이블, CPU 참조 역양자화
│   │   ├── dequant.h / .cpp           # 참조 블록 역양자화기 (IQ3_S, IQ3_XXS, IQ4_XS, Q2_K..Q8_0, FP16/BF16)
│   │   ├── ggml_tables.h              # 중요도 양자화(IQ) 격자, 부호 및 비선형 룩업 테이블
│   │   ├── nl3.h                      # 비선형 3비트 코드북 헬퍼
│   │   ├── nl4.h                      # 비선형 4비트 코드북 헬퍼 (`NL4`)
│   │   └── nvfp4.h                    # 4비트 부동소수점 형식 헬퍼
│   ├── gguf/                          # GGUF v2/v3 컨테이너 파서 및 다중 샤드 메모리 매퍼
│   │   └── gguf.h / .cpp              # 제로카피 GGUF 헤더 리더, 메타데이터 추출기, 텐서 인덱스
│   ├── model/                         # 모델 하이퍼파라미터, 레이어 토폴로지, 텐서 이름 매핑
│   │   └── qwen4exp.h / .cpp          # Qwen3.8-Flash-Next 하이브리드 GDN + QSA + 512 전문가 MoE + MTP 명세
│   ├── ref/                           # 비트 정확도 검증을 위한 골든 CPU FP32 참조 순전파 엔진
│   │   └── ref_model.h / .cpp         # 레이어별 CPU FP32 참조 실행기 및 교사 강제(Teacher-Forcing) 평가기
│   ├── probe/                         # 기동 시 하드웨어 및 대역폭 탐색 (`vx probe`)
│   │   ├── probe.h                    # `GpuInfo`, `LinkMeasure`, `MemBwMeasure`, `PairTopo`, `MultiGpuProbe`, `Options`, `Result` 구조체
│   │   ├── probe_host.cpp             # CPU 토폴로지, IRQ 집중 코어 감지, 호스트 RAM 대역폭 및 디스크 등급 탐색
│   │   └── probe_cuda.cu              # CUDA 장치 열거, TCC/WDDM 감지, PCIe H2D/D2H 및 P2P 대역폭 측정
│   ├── plan/                          # 용량 장부(Ledger), 하드웨어 등급 분류, 손실형 경로 이력 관리
│   │   ├── hw_profile.h               # 표준 VRAM/PCIe 용량·대역폭 임계값 및 적응형 예산 판정 함수
│   │   ├── ledger.h / .cpp            # 통합 VRAM/RAM/SSD 바이트 회계 장부 (`vx plan`, `vx sim`)
│   │   ├── loss_identity.h / .cpp     # 손실형 옵트인 마스크/정책의 암호화 해시 신원 확인
│   │   └── loss_provenance.h / .cpp   # 런타임 손실형/정확 모드 스위치 감사 추적
│   ├── mem/                           # 정적 및 통합 메모리 시장 가격 책정
│   │   └── market.h / .cpp            # 통합 VRAM 바이트당 가치 계산기 (KV 대 전문가 대 PLE 대 드래프터)
│   ├── exec/                          # 모듈 간 실행 계약 (검증 창, 차선, 상태 장부, 샘플링)
│   │   ├── window.h                   # 검증 창(Window) 서술자 (`R`개 행, 부모 트리 링크, 상태 슬롯)
│   │   ├── work.h                     # MoE 셀 작업 서술자 (`(row, rank) -> (layer, expert, scale)`)
│   │   ├── lane.h                     # 연산/링크/CPU/디스크 차선 추상화 및 원자적 셀 수거 프로토콜
│   │   ├── layer_drain.h              # 레이어별 비동기 리더 드레인 추적 계약
│   │   ├── close_coordinator.h        # 엔진/스트림 안전 종료 및 자원 해제 조율기
│   │   └── sampling.h                 # 결정론적 Philox-4x32-10 난수 생성기 및 토큰 샘플링 계약
│   ├── kern/                          # 수작업 최적화 CUDA 커널 (`sm_61`~`sm_121a`) 및 커널 등록부
│   │   ├── registry.h / .cpp          # `vx::kern::Entry` 및 `Registry`, `CardMatch` 디스패치, Exact/Lossy 등급 판정
│   │   ├── kcommon.cuh                # 워프 리덕션, `dp4a`, 텐서 코어 MMA 헬퍼, 공유 메모리 레이아웃
│   │   ├── deq.cuh                    # 레지스터 내 타일 역양자화 프리미티브
│   │   ├── gemv.cuh                   # 다중 행 양자화 GEMV 커널 (IQ3_S, IQ4_XS, Q4_K..Q8_0)
│   │   ├── ops.cuh                    # RMSNorm, RoPE, SiLU-gate, GDN 순환 단계 및 Hyper-Connection 커널
│   │   ├── dense_register.h           # 밀집(Dense) 및 어텐션 커널 전역 등록부 연결
│   │   ├── dense_gemv.cuh             # 밀집 투영 GEMV (Q/K/V/O, 라우터, 공유 전문가, LM 헤드)
│   │   ├── dense_ops.cuh              # 융합 정규화, 잔차 연결 및 활성화 커널
│   │   ├── dense_expert.cuh           # 라우팅 및 공유 MoE 전문가 GEMV/GEMM 커널
│   │   ├── dense_gdn_input.cuh        # Gated Delta-Net (GDN) 입력 투영 및 합성곱 커널
│   │   ├── dense_hcq8.h               # Hyper-Connection int8 양자화 상태 혼합 헬퍼
│   │   ├── dense_tc2.cuh / dense_tc2x.cuh / dense_tc2_v3.cuh / dense_tc2_16816.cuh / dense_tc2_dispatch.cuh # 텐서 코어(`mma.m8n8k4` 및 `sm_80+` `mma.m16n8k16`) 다중 행 커널
│   │   ├── hc3_expert.cuh / hc3_expert_g3.cuh / hc3_expert_g4.cuh # 고처리량 다중 워프 양자화 MoE 전문가 커널
│   │   ├── expert_lane_layout.h       # 배치 불변(Batch-Invariant) 전문가 커널을 위한 워프/레인 분할 기하 구조
│   │   ├── qsa_fast.cuh               # 양자화 희소 어텐션(QSA) 및 라이트닝 인덱서 커널
│   │   ├── kv_q8.cuh                  # 양자화 KV 캐시 읽기/쓰기 커널
│   │   ├── nl3_shfl_lut.cuh           # 워프 셔플 LUT 역양자화 (`__shfl_sync` 코드북 조회)
│   │   ├── pf_gemm.cuh / pf_idx.cuh / pf_ops.cuh # 청크 프리필 GEMM, 토큰 그룹화 및 어텐션 커널
│   │   ├── h6_combine_u.cuh           # 융합 MoE 전문가 출력 순위 순서(Rank-Order) 결합 커널
│   │   ├── h7_q6_kv_ks4.cuh           # 최적화 Q6_K / KV 투영 커널
│   │   └── h8_upm6_t4.cuh             # 최적화 다중 행 게이트/업 투영 커널
│   ├── gpu/                           # 단일 GPU 실행 엔진, CUDA 그래프 러너 및 트랙 호스트
│   │   ├── arch_policy.cuh            # SM 아키텍처별 정책 (`sm_61`..`sm_121a` L1 분할 비율 및 워프 튜닝)
│   │   ├── engine.h / .cu             # 공개 GPU 엔진 인터페이스 및 컴파일 루트
│   │   ├── engine_impl.cuh            # 엔진 상태 할당, 가중치 적재 및 CUDA 그래프 캡처
│   │   ├── engine_api.cuh             # 트랙 모듈에 노출되는 내부 디바이스/호스트 API
│   │   ├── engine_kcheck.cu           # 온디바이스 커널 정확도 및 마이크로벤치마크 하니스 (`vx gpu-kcheck`)
│   │   ├── engine_pf_gemm.cu          # 프리필 GEMM 디스패치 번역 단위
│   │   ├── kv_page_pool.h             # 64토큰 CoW 참조 카운팅 물리 KV 페이지 풀
│   │   ├── track.h / tracks.cuh       # 트랙 훅 인터페이스 및 spec/offload/prefill/tier/serve/multi 단일 TU 통합 허브
│   │   └── weight_cache.h             # 벤치마크 팔(--arms) 간 프로세스 내 가중치 재사용 캐시
│   ├── offload/                       # VRAM <-> RAM 이동 시장, 링크 스케줄러, 하이브리드 CPU 차선
│   │   ├── offload.cmake              # VRAM-RAM 오프로딩 CMake 소스 목록
│   │   ├── engine_track.cuh           # 오프로딩 트랙 통합 (옵션 파서, NUMA 풀 설정, 창 실행 훅)
│   │   ├── moe_stage.h                # 레이어당 6개 훅에 걸친 `MoeStage` 조율기 인터페이스
│   │   ├── moe_stage_gpu.cuh          # 디바이스 측 오프로딩 커널 (계획, 온디맨드 당겨오기, 프리페치, 원자적 합류, 폴백)
│   │   ├── moe_stage_host.cuh         # 호스트 측 창 수명주기 (`before_launch`, `after_sync`, 시장 갱신)
│   │   ├── moe_stage_numa.cuh         # NUMA 노드 풀 바인딩, THP 계측 및 작업자 코어 배정
│   │   ├── moe_stage_window.cuh       # 창별 오프로딩 스테이지 실행 헬퍼 및 텔레메트리
│   │   ├── market_dyn.h / .cpp        # 동적 이동 시장 (EMA 빈도/가치 추적, 희생 슬롯 선택)
│   │   ├── sched.h / .cpp             # 워터필링(Water-filling) 및 임계 경로 시간표 스케줄러 (0, 1, 2등급)
│   │   ├── cpu_lane.h / .cpp          # NUMA 고정 호스트 작업자 스레드 풀 및 futex/스핀 도어벨
│   │   ├── cpu_kernels.h / .cpp       # 호스트 CPU MoE 전문가 연산 진입점 (AVX-512 / AVX2 / NEON / 스칼라 디스패치)
│   │   ├── e2cpu/                     # 벡터화 AVX2 / FMA / F16C 호스트 양자화 커널
│   │   │   ├── vx_act.hpp             # 호스트 활성값 양자화 (FP32 / Q8 블록 양자화)
│   │   │   ├── vx_formats.hpp         # 호스트 블록 레이아웃 정의
│   │   │   ├── vx_iq_tables.hpp       # IQ3_S / IQ4_XS용 호스트 SIMD 룩업 테이블
│   │   │   ├── vx_kernels_avx2.hpp    # AVX2 게이트/업/SiLU/다운 전문가 커널
│   │   │   └── vx_r4_avx2.hpp         # 4행 단위 캐시라인 정렬 재배치(R4) AVX2 전문가 커널
│   │   ├── s3_registry.h / .cpp       # 전문가 상주 등록부 (VRAM 정적, VRAM 이동, RAM, SSD)
│   │   ├── s3_fifo.h                  # S3-FIFO 진입 및 퇴거 큐
│   │   ├── p1_window_lease.h          # 이동 VRAM/RAM 슬롯 보호를 위한 에포크 기반 창 임대 계약
│   │   ├── p1_leased_policy.h         # 임대 기반 라우팅 재사용 정책 (`P1` 옵트인)
│   │   ├── layer_drain_owner.h / layer_drain_shared.h # 비동기 스트림/작업자 리더 드레인 배리어
│   │   ├── read_lifetime.h            # 전문가 버퍼 읽기 수명 추적기
│   │   ├── defer_queue.h              # 창 종료 후 지연 시장 유지보수 큐
│   │   ├── expert_accept.h            # 전문가 승격 진입 필터
│   │   ├── fixed_loss_policy.h        # 차가운 전문가 꼬리 생략 및 정적 마스크 정책 (`Q2`)
│   │   ├── loss_policy.h              # 동적 순위/질량 가지치기 정책 (`tail_depth`, `union_cap`, `mass_k`)
│   │   ├── ssd_regime.h               # SSD 체제 감지 및 링크 대 SSD 스케줄러 인계
│   │   └── shared.h                   # 오프로딩 계획 및 텔레메트리용 호스트/디바이스 공유 구조체
│   ├── tier/                          # 3계층 SSD <-> RAM 오프로딩 및 상태 영속화
│   │   ├── tier.cmake                 # SSD 계층 CMake 소스 목록
│   │   ├── engine_track.cuh           # SSD 전문가 스테이징 및 PLE 페이징용 SSD 계층 트랙 훅
│   │   ├── expert_tier.h / .cpp       # SSD 전문가 저장소, 비동기 I/O 큐, RAM 스테이징 승격기
│   │   ├── ple_tier.h / .cpp          # 레이어별 임베딩(PLE) RAM/SSD 페이징 관리자
│   │   ├── ram_market.h / .cpp        # 호스트 RAM 전문가 캐시 시장 (VRAM과 SSD 사이의 2계층)
│   │   ├── ssd_io.h / .cpp            # 크로스 플랫폼 Direct/비버퍼링 비동기 NVMe/SATA 리더
│   │   ├── ssd_gate.cuh               # 미도착 SSD 전문가용 디바이스 측 게이트 마스킹 (`conservative_gate`)
│   │   ├── conservative_gate_contract.h # 안전한 SSD 미스 생략 대 동기 대기 계약
│   │   ├── s3_bridge.cuh              # SSD/RAM 계층 상태를 오프로딩 디바이스 테이블로 연결하는 브리지
│   │   ├── pinned.h / .cpp            # 샤딩된 `cudaHostAlloc` 고정(Pinned) 메모리 풀 관리자
│   │   ├── page_cache.h / .cpp        # SSD 전문가 샤드용 유저 공간 페이지 캐시
│   │   ├── slot_state_store.h / .cpp  # 일시 중지/선점된 요청의 디스크 기반 KV + GDN 상태 저장소
│   │   ├── state_image_io.cpp / state_api.h # 프리픽스 상태 스냅샷 직렬화 및 입출력
│   │   └── vx_tier_main.cpp           # 독립 실행형 SSD 계층 벤치마크 및 검증 드라이버
│   ├── spec/                          # 투기적 디코딩 (MTP 드래프터, 트리 어텐션, 토큰 재활용)
│   │   ├── spec.cmake                 # 투기적 디코딩 CMake 소스 목록
│   │   ├── engine_track.cuh           # 투기적 디코딩 트랙 훅 (트리 검증 창, MTP 드래프터 패스, 커밋/롤백)
│   │   ├── spec_drafter_kernels.cuh   # MTP 드래프터 순전파 및 전문가 디스패치 디바이스 커널
│   │   ├── spec_env_config.cuh        # 투기적 런타임 환경 변수 파싱 및 드래프터 지문 검증
│   │   ├── spec_step_runtime.cuh      # 다단계 트리 검증, L1 웨이브프론트 및 수락 커밋 런타임
│   │   ├── spec_engine.h              # 공개 투기적 엔진 설정 및 텔레메트리 구조체
│   │   ├── tree.h / .cpp              # 후보 토큰 트리 토폴로지, 동적 가지치기 및 예산 배분
│   │   ├── tree_ops.cuh               # 트리 KV 수집, 트리 마스크 구성 및 상태 커밋 디바이스 커널
│   │   ├── qsa_tree_fast.cuh          # 트리 인지형 양자화 희소 어텐션(QSA) 검증 커널
│   │   ├── topk_fast.cuh              # 고속 GPU Top-K / 소프트맥스 드래프트 분기 커널
│   │   ├── sampler.h / .cpp           # 투기적 검증 수락 샘플러 (그리디 및 확률적 샘플링)
│   │   ├── dsampler.h / dsampler_dev.cuh / dsampler_gpu.h / .cuh # 디바이스 상주 드래프트 및 검증 샘플러
│   │   ├── drafter_file.h / .cpp      # MTP 드래프터 GGUF 가중치 로더 및 검증기
│   │   ├── draft_vocab.h              # 축소된 드래프트 어휘 매핑 테이블
│   │   ├── dflash2_bridge.h / dflash2_engine.cuh / dflash2_cuda.cu / dflash2_stub.cpp # 선택형 4+1 DFlash2 및 T1 조건부 DMTP 드래프터
│   │   ├── side_drafter.cuh           # 보조 사이드 GPU 드래프터 스트리밍 조율
│   │   ├── suffix_drafter.h           # 온라인 접미사 트리 정밀 연속 드래프터
│   │   ├── token_recycling.h          # 인접 행렬 토큰 재활용 (오버헤드 없는 드래프트 분기 백업)
│   │   ├── prose.h / .cpp             # 반복/구조화 텍스트를 위한 온라인 N-gram 접미사 매칭 드래프터
│   │   ├── philox.h                   # 재현 가능한 확률적 트리 검증을 위한 카운터 기반 Philox RNG
│   │   ├── enumerate.h                # 트리 경로 열거 헬퍼
│   │   ├── gold_verify_input.h        # 트리 불변성 검사를 위한 골든 검증 입력 생성기
│   │   ├── pipeline_caller.h          # 다중 스테이지 파이프라인 트리 스텝 디스패처
│   │   ├── prefill_bridge.h           # 청크 프리필에서 디코드 엔진으로의 상태 인계 브리지
│   │   ├── stage_attachment.h         # 다중 GPU 파이프라인을 위한 스테이지별 투기 상태 부착기
│   │   ├── snapshot_validation.h      # 프리픽스 스냅샷 해시 및 상태 호환성 검증기
│   │   ├── selftest.h / .cpp          # 내장 투기적 트리 및 샘플러 자체 테스트
│   │   └── vx_spec_main.cpp / vx_spec_gpu.cpp # 독립 실행형 투기적 디코딩 벤치마크 드라이버
│   ├── prefill/                       # 청크 프리필 및 호스트 유도형 전문가 프리페치 (단일·PP·TP+EP·Hybrid StageGroup)
│   │   ├── prefill.cmake              # 청크 프리필 CMake 소스 목록
│   │   ├── engine_track.cuh           # 청크 프리필 트랙 통합, 작업 공간 대여, PP / TP+EP / Hybrid S4 드라이버
│   │   ├── prefill.h                  # 청크 프리필 설정 및 측정 지표
│   │   ├── pf_engine.cuh              # 디바이스 측 그룹화 전문가 GEMM, 다중 랭크 PfPipe 및 청크 어텐션 실행
│   │   ├── tpep_cublas.cuh / tpep_pf_ops.h / tpep_pf_ops.cu # 런타임 dlopen cuBLAS 밀집 프리필 GEMM 및 TP+EP 프리필 연산
│   │   ├── host_plan.h                # 호스트 측 청크 라우팅 히스토그램 및 대량 전문가 스테이징 계획기
│   │   └── vx_pf_main.cpp             # 독립 실행형 프리필 벤치마크 드라이버
│   ├── multi/                         # 다중 GPU 레이어 분할 파이프라인 병렬화
│   │   ├── multi.cmake                # 다중 GPU CMake 소스 목록
│   │   ├── engine_track.cuh           # 스테이지 간 활성값/트리 인계 훅
│   │   ├── split_plan.h / .cpp        # 용량 및 PCIe 대역폭 가중 자동 레이어 분할기 (`--stages auto`)
│   │   ├── stage.h                    # 단일 파이프라인 스테이지 서술자 (`[l_begin, l_end)`, 장치 UUID, 스트림)
│   │   ├── multi_engine.h / .cpp      # 다중 GPU 런타임 조율기, P2P / 고정 메일박스 전송, 마이크로 배칭
│   │   ├── peer_lifetime.h            # GPU 간 P2P 버퍼 수명 및 이벤트 동기화 가드
│   │   └── layer_topk.h               # 스테이지 간 레이어별 동적 Top-K 라우팅 설정
│   ├── serve/                         # 다중 요청 스케줄러, 프리픽스 캐시, OpenAI/Ollama HTTP 서버
│   │   ├── serve.cmake / serve_sources.cmake # 서빙 CMake 소스 목록
│   │   ├── engine_track.cuh / engine_hooks.h # GPU 엔진 내 다중 슬롯 배칭 훅
│   │   ├── backend.h                  # 추상 추론 백엔드 인터페이스
│   │   ├── gpu_backend.cpp            # 프로덕션 GPU 백엔드 (서버/CLI와 통합 GPU·오프로딩·투기 엔진 연결)
│   │   ├── mock_backend.cpp           # 프로토콜 및 스케줄러 단위 테스트용 결정론적 모의 백엔드
│   │   ├── sched.h / .cpp             # 다중 요청 슬롯 스케줄러, 청크 프리필 인터리빙, 프리픽스 캐시
│   │   ├── http_server.h / .cpp       # 크로스 플랫폼 멀티스레드 HTTP/1.1 및 SSE 스트리밍 서버
│   │   ├── openai.h / .cpp            # OpenAI `/v1/chat/completions` & `/v1/models` 핸들러 + 도구 호출 파서
│   │   ├── ollama.h / .cpp            # Ollama `/api/generate`, `/api/chat`, & `/api/tags` 핸들러
│   │   ├── tokenizer.h / .cpp         # GGUF BPE 토크나이저 (UTF-8 바이트 폴백, 특수 토큰, 어휘 조회)
│   │   ├── chat_template.h / .cpp     # ChatML / Qwen3 도구 호출 및 추론(<think>) 프롬프트 포매터
│   │   ├── grammar.h / .cpp           # JSON 스키마 및 구조화 출력 제약 상태 머신
│   │   ├── sha256.h / .cpp            # 프리픽스 캐시 키 및 샤드 영수증용 SHA-256 구현체
│   │   ├── notice.h / .cpp            # 기동 시 하드웨어 및 설정 진단 배너 출력기
│   │   ├── cli.h / .cpp               # 명령줄 파서 및 대화형 `vx chat` REPL
│   │   └── vx_serve_main.cpp          # 독립 실행형 서버 테스트 진입점
│   └── cli/                           # 통합 `vx` 바이너리 진입점
│       ├── vx_main.cpp                # 최상위 서브커맨드 라우터 (`probe`, `plan`, `sim`, `chat`, `run`, `serve`, `bench`, `gpu-kcheck`)
│       ├── vx_gpu_cmd.cpp             # GPU 실행 및 커널 검증 서브커맨드 핸들러
│       └── vx_pf_cmd.cpp              # 프리필 서브커맨드 핸들러
└── tests/                             # CTest 자동화 단위 및 계약 검증 테스트 스위트
    ├── plan_fixture.cpp               # 하드웨어 프로파일, VRAM/RAM 장부, 다중 GPU 분할 계획기 테스트
    ├── close_fixture.cpp              # 비동기 엔진 종료 및 드레인 조율기 테스트
    ├── gold_verify_input_fixture.cpp  # 투기적 트리 검증 입력 불변성 테스트
    ├── loss_policy_fixture.cpp        # 동적 전문가 가지치기 정책 테스트
    ├── p1_lease_bulk_fixture.cpp      # 창 임대 안전성 및 대량 퇴거/승격 테스트
    ├── quant_30fmt_fixture.cpp        # 32종 GGUF 양자화 역양자화, 참조 내적 및 SIMD 배치 불변성 테스트
    └── test_mtp_fetch_offline.py      # 오프라인 루프백 Range 다운로드 및 SHA-256 검증 테스트 스위트
```
