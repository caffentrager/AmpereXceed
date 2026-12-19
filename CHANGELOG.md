# Changelog

All notable changes to **CUDAXceed** (portable CUDA upstream base) and its architecture forks (starting with **VoltaXceed** for NVIDIA Volta `sm_70`) are documented in this file.

---

## [0.6.0] - 2026-12-19

### Native Ampere (`sm_80` + `sm_86`) Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`) Support, Tekken v15 Rank-BPE & Serving Dialect, and `O(N)` Top-K Sampler
- **Model, Planner & Architecture Dispatch (`src/model/mistral5.cpp`, `src/model/qwen4exp.{h,cpp}`, `src/plan/{ledger.h,ledger.cpp,vram_budget.cpp}`, `src/prefill/host_plan.h`, `src/multi/split_plan.cpp`)**:
  - Added `model::bind_model()` dispatcher routing `general.architecture == "mistral5"` (`ArchKind::Mistral5`) alongside `qwen4exp` (`ArchKind::Qwen4Exp`) with tightened kernel-bounds validation (`wide_residual.stream_count == 3`, `indexer.head_count <= 8`, `indexer.key_length == 128`).
  - Added full 40-block NemoChonk-Nano-95B layout support (`30 GDP + 10 Sparse MQA+DSA`; `4 DenseReLU2 + 28 Latent Shortcut MoE [512E/10A, latent=768] + 8 Mixer-only`), accurate `n_moe_layer`-scaled ledger & byte accounting, zero-blob non-MoE handling in `pf_host` and `split_plan::plan_input`, and clean `evaluate_model_vram_plan` isolation (never attaching Qwen4 DFlash2 to Mistral 5).
- **Native Ampere `sm_80` / `sm_86` Mistral 5 Kernels & Engine (`src/mistral5/{mistral5_fitq.cuh,mistral5_kernels.cuh,mistral5_kernels.cu,mistral5_engine.h,mistral5_engine.cu,mistral5_backend.cpp,mistral5.cmake}`)**:
  - **GGUF FITQ-128 (`FITQ_T2..T5`, types `58..63`) + Standard GGUF (`Q8_0`/`BF16`/`F16`/`F32`)**: Zero load-time swizzling; native Ampere 2-stage `cp.async.cg.16B` + `dp4a` decode (`KS=4` Split-K on Down), `mma.m16n8k32` INT8 Tensor Core prefill, exact rotated FP32 path (`--mode exact`/`lossless`), smooth tanh-clamped `ReLU²` `(c·tanh(x/c))²`, native `Q8_0` MoE/linear + fused `Q8_0` LM head argmax, and native Ampere `BF16` (`CUDA_R_16BF`) cuBLAS prefill GEMM.
  - **Ampere `mma.m16n8k16` WY Gated Delta Product (`GDP`) & Sparse DSA**: Replaced Volta HMMA with native `mma.m16n8k16` FP16->FP32 Tensor Core WY `GDP` (`H_h = 3`) prefill, deterministic top-k (`2048`) DSA indexer + FlashAttention-2 sparse MQA (`16Q / 1KV`), and full batch-invariance (`--mode reproducible` / `--mode exact` / `--mode lossless`) across cuBLAS bypass, `KS=1` gating, exact conv1d prefill eval order, and accumulate-in-place MoE reduction.
  - **Offload, Low-VRAM, Multi-GPU `TP+EP` & Native `mistral5_mtp`**: Direct contiguous VRAM upload, pinned RAM or zero-copy `mmap` (`VX_M5_MMAP_OFFLOAD=1` / auto-fallback) expert offloading, `<= 14 GiB` low-VRAM scratch scaling, up to 8-GPU `TP+EP` with `LL8` P2P AllReduce (`VX_M5_LL8=1`) and CUDA Graphs (`VX_M5_GRAPH=1`), and native depth-`1..3` `mistral5_mtp` sidecar speculative decoding with OpenAI `logprobs`/`top_logprobs` parity and explicit HTTP 400 / CLI fail-fast on unsupported vision/`--mmproj` inputs.
- **Tekken v15 Tokenizer, Mistral Serving Dialect & `O(N)` Sampler (`src/serve/{tokenizer.h,tokenizer.cpp,openai.cpp,cli.cpp,gpu_backend.cpp,ollama.cpp}`, `src/spec/{sampler.cpp,tree.h,tree.cpp,selftest.cpp}`, `src/cli/{vx_main.cpp,vx_gpu_cmd.cpp,vx_pf_cmd.cpp}`)**:
  - Implemented 7-class Unicode `tekken` / `tekken-num3` (right-aligned 3-digit grouping) pre-tokenizer, `ignore_merges`, and exact rank-based BPE (scan + `O(n log n)` heap) when `tokenizer.ggml.merges` is omitted.
  - Implemented Mistral v15 `[THINK]...[/THINK]` reasoning extraction, streaming & non-streaming multi-call `[TOOL_CALLS]name[CALL_ID]id[ARGS]{...}` parsing, isolated per-function JSON Schema GBNF tool constraints (`strict: true` HTTP 400 validation, including lazy `[TOOL_CALLS]`-triggered enforcement under `tool_choice: "auto"` on Mistral; **compatibility note**: `strict: true` with `tool_choice: "auto"` now fails fast with HTTP 400 on non-Mistral dialects such as Qwen4 rather than silently skipping schema enforcement), single-BOS enforcement (preserving AmpereXceed Vision `vision_spans` offset shifting), `is_protected` control-token gating in `verify_relaxed`, and `O(N)` `nth_element` top-k sampling (fast over `262,144` vocab).
  - Registered public `VX_M5_GRAPH`, `VX_M5_LL8` (disable with `VX_M5_P2P=0` to force host-pinned FP32 AllReduce), `VX_M5_P2P`, and `VX_M5_MMAP_OFFLOAD` controls in `src/core/env_registry.h` and `docs/CLI_AND_ENV.md`.
- **Verification**:
  - Windows `sm_86` & `sm_80` (`-DVX_WERROR=ON`) + Linux host-only (`-DVX_CUDA=OFF -DVX_WERROR=ON`) zero-warning builds, full CTest pass (including `PASS 58–59` Mistral 5 binding/bounds/planner/config checks and `serve_protocol_fixture` Tekken rank-BPE / `[THINK]` / `[TOOL_CALLS]` / strict tool GBNF / logprobs suites), and `vx gpu-kcheck --synthetic` (`0 failure(s)` across both `qwen4exp` and all native Ampere Mistral 5 FITQ-128 / WY `m16n8k16` GDP / `Q8_0` LM head / `BF16` cuBLAS / DSA top-k checks).

---

## [0.5.2] - 2026-12-19

### EN-DFlash2-B16 & Multi-Profile `--lang-guard` (PR #34), VoltaXceed v0.3.9 Portable Sync, S3 `R=16..64` Lossless `B=16` Unlock & PR #48 Hardening (PR #35)
- **EN-DFlash2-B16, Multi-Profile Language Guard & Unified Native MTP VRAM Accounting (PR #34)**:
  - Added auto-discovery of pure-English 64K draft vocabularies (`vocab64k_en.txt`, `*_en_vocab64k_ids.txt`) and multi-profile `--lang-guard` / `--lang-profile ko-en|en|latin|ko` (`auto-en`/`force-en`/`auto-latin`/`force-latin`/`auto-ko-only`/`force-ko-only`).
  - Unified `--mode lossless` DFlash2/`dense2` gating, Native MTP VRAM & diet accounting (`estimate_native_mtp_vram` prioritizing runtime `resolved_compact_vocab`), `--arm` planner gating, and prefill speedups.
- **S3 `R=16..64` Exact/Lossless Unlock & Auto Draft Window (`src/offload/s3_registry.{h,cpp}`, `src/serve/gpu_backend.cpp`)**:
  - Updated S3 exact/lossless selection validation (`s3_registry.cpp`) to accept window caps up to `R=64` while verifying kernels over `min(max_rows, 8)` (the existing verified `R=1..8` buckets), enabling `DFlash2 B=16` (`R=16`) to run natively under `--mode lossless` with `0` violations (while `--mode exact` keeps its existing strict non-DFlash2 gate).
  - Fixed `GpuBackend` auto draft policy (`gpu_backend.cpp`) to honor `c.sel.lossless_preset` alongside `Mode::Default`, unlocking full `chain15c0.4` (`nodes=15`, clamped to `min(c.max_rows, sc.max_rows) - 1`) automatically under `--mode lossless` instead of capping at `nodes=3`.
- **Portable VoltaXceed v0.3.9 Core & Serving Hardening (strictly zero VTQ / Volta `sm_70` leakage)**:
  - **Adaptive Variable Relaxed Acceptance (`src/spec/adaptive_relax.h`, `src/serve/sched.cpp`)**: Per-request `AdaptiveRelaxState` (`VX_ADAPTIVE_RELAX=1` default) composed cleanly on top of AmpereXceed's 5-domain `prose`/`relax_domain` thresholds (auto-bypass on high exact hit, tighten/backoff on post-relax drift, 8-window probe; lossless `<think>` / `Json` domains remain strictly `0.0` without polluting EMA and propagate `0.0` verbatim to the GPU device sampler).
  - **Security, Privacy, & Atomic Lifecycle Fixes (`src/serve/{cli,sched,openai,anthropic,gpu_backend,prefix_disk_cache,mock_backend}.{h,cpp}`, `src/lora/lora.h`, `src/gguf/gguf.h`, `src/spec/{suffix_drafter.h,spec_step_runtime.cuh,vx_spec_gpu.cpp}`)**:
    - P0-2 heap `ServeRuntime` + unified `build_runtime` preserving vision (`has_vision`); P0-3 validated 3-phase `POST /v1/models/swap` with automatic rollback & `prev_lora` restoration; atomic 4-phase `set_lora_scales_batch` (`AdmitPauseGuard` + `defer_publish` rollback + fault latching); GGUF bounded string/array reads + `lora.h` overflow guards.
    - `vx_reuse=false` / `--no-reuse` end-to-end privacy isolation across Radix LCP/snapshots and `SharedSuffixPool` (`shareable=false`); L2 RAM `effective_l2_ram_cap()` + `trim_radix_l2()`; L3 `.vxp` `compat_hash` full-env binding (`VXPFCFG5` via shared `pf_resolve_hilo` including Ampere auto-`pf_hi`) + magic/header validation; Anthropic deferred `message_start` & non-overlapping `input_tokens` / `cache_read_input_tokens` usage; multi-set `vx bench --set a@1;b@1 --out a;b` + `tok/win` + `sample_token_ids`.
  - **Offload & Spec Reliability (`src/offload/*`, `src/gpu/engine*{.h,.cuh}`, `src/kern/registry.h`, `src/plan/vram_budget.{h,cpp}`, `src/prefill/*`, `src/multi/*`)**:
    - Default `VX_FITQ_CPU_I8=0` (exact FP32 CPU offload activations), HOBBIT exact-mode guard, shared `explicit_{dense,head}_rq_allowed` policy across planner and loader (`--verify` & `VX_AUTO_VRAM_PLAN=lossless` parity), `kv_token_dump_bytes` across all 7 KV modes + QJL sidecar, and synced `env_registry.h` + `docs/CLI_AND_ENV.md`.
- **Live RTX 3060 12GB Verification (`Qwen4-35B-A3B-KO FITQ-4.2bpw`, `slots=1 ctx=4096 --no-reuse`, `sparkDash` + `sparkDash-KO`, Best-of-3 excl. warmup, `128` tok, `0` S3 violations)**:
  - **`--mode lossless` (`T=0.0`, `KO-DFlash2-B16`, 100.0% bit-exact parity `1,280/1,280` tok across `nodes=3`, `nodes=15`, and `EN-DFlash2-B16`)**: unlocking `nodes=15` improved `EN structured` `32.23 → 41.56 tok/s (+29.0%, E[τ]=8.73)`, `EN code` `29.35 → 35.00 (+19.3%, E[τ]=7.53)`, `KO structured` `32.10 → 39.59 (+23.3%, E[τ]=9.85)`, `KO code` `28.36 → 35.28 (+24.4%, E[τ]=7.53)`; `EN-DFlash2-B16` led English (`EN json` `29.02` vs `26.62`, `EN json_guided` `28.60` vs `25.82`) while `KO-DFlash2-B16` led Korean (`KO structured` `39.59` vs `35.51`, `KO json_guided` `26.29` vs `22.85`).
  - **`--mode default --no-relax` (`T=0.0`, 100% lossless, hybrid S3 waterfill + `act=fp32` `int8=0`, `KO-DFlash2-B16`)**: `EN structured` **`246.61`** (`E[τ]=9.85`), `EN code` **`212.70`** (`7.84`), `EN prose` **`95.89`** (`1.99`), `EN json` **`128.43`** (`4.00`), `EN json_guided` **`158.31`** (`4.92`), `KO structured` **`243.45`** (`9.37`), `KO code` **`211.74`** (`9.14`), `KO prose` **`93.86`** (`2.30`), `KO json` **`116.78`** (`3.69`), `KO json_guided` **`142.94`** (`4.47`).
  - **`--mode default --no-relax` (`T=0.7`, lossless, `KO-DFlash2-B16`)**: `EN structured` `196.14` (`9.14`), `EN code` `146.23` (`6.00`), `EN prose` `80.67` (`2.39`), `EN json` `104.34` (`3.80`), `EN json_guided` `126.92` (`4.09`), `KO structured` `199.00` (`9.14`), `KO code` `169.57` (`6.86`), `KO prose` `70.16` (`2.00`), `KO json` `127.41` (`4.86`), `KO json_guided` `156.54` (`5.82`).
  - **Verification**: Windows `sm_86` & `sm_80` (`-DVX_WERROR=ON`) + Linux GCC 13 `-Werror` zero-warning builds, **`13/13` CTest PASS** (including **`PASS 57`** + all **13 PR #48 `serve_protocol_fixture` suites**), and **`vx gpu-kcheck --synthetic` `0 failure(s)`**.

---

## [0.5.1] - 2026-12-18

### Ampere Prefill / Multi-User `R=64` Scaling, Active `KvTier::Ram`, 5-Domain Adaptive Relax (`--mode fast` / `--relax auto`), & GitHub Issues `#28` / `#29` / `#30`
- **Prefill & Int8 KV Acceleration (`src/arch/ampere/{pf_imma_sm86.cu,pf_attn_gdn_sm86.cu,arch_pf_ops_hook.cuh}`, `src/prefill/pf_engine.cuh`, `src/kern/pf_ops.cuh`)**:
  - Upgraded `pf_imma_sm86` to B128 FWHT-128 warp-specialized IMMA with `sm_80` FP32 HMMA path, parallel FITQ chunks, pipelined GDN/Indexer SMEM, and `cp.async` + `kvq8_u2_to_half8` vectorized `KvMode::I8` FA2 prefill (`--decode-check 8`: `0 failure(s)`).
  - Live RTX 3090 24GB (`Qwen4-35B-A3B-KO FITQ-4.2bpw`, `vx-prefill`, Best-of-3 excl. warmup, `0 failure(s)`):
    - **`F16 KV`**: `4K` **`7,934.6 → 8,947.0 tok/s (+12.8%)`**, `16K` **`7,179.6 → 7,957.1 tok/s (+10.8%)`**, `32K` **`6,941.5 → 7,674.1 tok/s (+10.6%)`**.
    - **`I8 KV`**: `4K` **`8,753.6 tok/s`** (`97.8%` of F16), `16K` **`7,696.6 tok/s`** (`96.7%` of F16), `32K` **`7,399.6 tok/s`** (`96.4%` of F16).
- **Decode, S3 Offload & Multi-User `R=64` Scaling (`src/kern/{ops,hc3_expert}.cuh`, `src/spec/{tree_ops,spec_step_runtime}.cuh`, `src/spec/dflash2_cuda.cu`, `src/offload/{cpu_kernels,moe_stage_host,moe_stage_window}.cuh`, `src/serve/{gpu_backend,sched}.cpp`)**:
  - Added Q4/Q8 MMA64 kernels, AVX2 INT8 FITQ CPU offload lane, closed-loop S3 waterfill, prepped `lm_head` + fused argmax (`VX_FUSED_HEAD_ARGMAX=1`), batched DFlash2 multi-user commit, and active `KvTier::Ram` host-RAM KV spillback with hoisted zero-overhead `!has_ram` 2-tier fast paths in `tree_qsa_attn*` and `qsa_attn_kernel`.
  - Unlocked single-GPU `R=64` at `m >= 5` while keeping `m=2..4` on fused `R=16` (`tc2_16816 + hc3`), preserving multi-GPU TP+EP `R=32/64` policies untouched.
  - Live RTX 3090 24GB Multi-User (`DFlash2 B=16`, `f16 KV`, `T=0.0`, lossless, `slots=16 ctx=4096`, Best-of-3 excl. warmup):
    - **`sparkDash structured_c16`**: `N=2` **`845.97`** (`ov 921.13`, `v0.5.0` `845.41`), `N=4` **`800.86`** (`ov 908.99`, `v0.5.0` `793.25`), `N=8` **`905.55`** (`ov 1,074.83`, **`+24.7% / +27.2%`** vs `v0.5.0` `726.16 / 844.92`), `N=16` **`886.08`** (`ov 1,063.45`, **`+18.7% / +20.2%`** vs `v0.5.0` `746.42 / 884.73`).
    - **`sparkDash code_c16`**: `N=2` **`729.48`** (`ov 803.89`, `v0.5.0` `726.49`), `N=4` **`721.48`** (`ov 849.04`, `+3.3%` vs `v0.5.0` `698.40`), `N=8` **`794.50`** (`ov 994.96`, **`+16.9% / +20.1%`** vs `v0.5.0` `679.52 / 828.62`), `N=16` **`850.18`** (`ov 1,072.68`, **`+25.1% / +26.6%`** vs `v0.5.0` `679.86 / 846.93`).
- **5-Domain Adaptive Relaxed Acceptance (`--mode fast` / `--relax auto`, keeping `--mode default` strictly lossless `0.0`) (`src/spec/{prose.h,prose.cpp,sampler.h,sampler.cpp,vx_spec_gpu.cpp,spec_step_runtime.cuh,dflash2_cuda.cu}`, `src/serve/{selection_opts.h,openai.h,openai.cpp,cli.cpp,sched.cpp,gpu_backend.cpp}`)**:
  - Classifies each active window into 5 domains (`Prose → 0.10`, `Structured → 0.25`, `Code` fence → `0.45`, `Json` / Grammar → **`0.0` strictly lossless**, `<think>` / digit-dense `Reasoning` → **`0.0` strictly lossless**), isolates `<think>...</think>` reasoning from the post-answer classifier, fixes code-fence boundary `brace_depth` leakage, routes `0.0`-threshold windows directly onto the zero-overhead plain-greedy fast path, and fixes DFlash2 relaxed prose `gamma` calibration. Explicit numeric `--relax <val>` preserves legacy 2-tier compatibility.
- **GitHub Issues `#28`, `#29`, `#30` Fixes (`src/core/kv_mode.h`, `src/gpu/engine_impl.cuh`, `src/spec/spec_env_config.cuh`, `src/plan/{vram_budget.h,vram_budget.cpp,ledger.cpp}`, `src/prefill/host_plan.h`, `src/serve/gpu_backend.cpp`)**:
  - **`#28`**: Unified `kv_qjl_env_enabled()` across `engine_impl.cuh` and `spec_env_config.cuh` and synced `mp.mrope_sec` after `E` bind, fixing `--kv q4 --opt-in kv_q4` + `DFlash2` QJL sidecar mismatches (verified live on RTX 3060 and RTX 3090).
  - **`#29`**: Wired exact `kv_k16v8_bytes` / `kv_k8v4_bytes` into `VramBudgetInput` & `cur_kv_bytes()`, added the `720 B/tok` Q4 QJL sidecar to `state_bytes()`, and excluded embedded MTP tensors (`blk.<n_layer>.*` / `mtp.*`) from `count_rq_eligible_bytes()`.
  - **`#30`**: Accounted for DFlash2 `d2_pf_tap` (`C*5*H*2+4096`) across all `pf_workspace_bytes()` call sites and added a compact 1-buf `960 MB` S4 prefill floor step-down on 8 GB GPUs.
- **Verification**: Windows `sm_86` & `sm_80` (`-DVX_WERROR=ON`) and Linux GCC 13 `-Werror` zero-warning builds, **`13/13` CTest PASS** (including **`PASS 52–54`**), and **`vx gpu-kcheck --synthetic` `0 failure(s)`**.

---

## [0.5.0] - 2026-12-17

### Consolidated M1–M6 Milestone Release: Suffix Decoding 2.0, Asymmetric KV (`K16V8`/`K8V4`) + TurboQuant QJL, Radix `HiCache` L2 RAM / L3 NVMe, Single-GPU Async Overlap, S3 `S3-FIFO`/`LRFU` + Prefill Reuse, & HOBBIT / Runtime LoRA / Live Model Hot-Swap
- **M1 — Suffix Decoding 2.0 (`SharedSuffixPool`) (`src/spec/suffix_drafter.h`, `src/spec/spec_step_runtime.cuh`, `src/serve/sched.cpp`)**:
  - Added a 256K-token hashed rolling `SharedSuffixPool` (`VX_SUFFIX_POOL=1` default) capturing cross-request and long-context (32K+) n-gram continuations with zero drafter VRAM, wired into `--no-drafter` and DFlash2 across both greedy (`T=0.0`) and lossless speculative sampling (`T>0`).
  - Live RTX 3060 12GB (`Qwen4-35B-A3B 4.2bpw`, `--no-drafter`) Python Code-Edit A/B verification: **`T=0.0` `49.3 → 70.7 tok/s (+43.5%)`**, **`T=0.7` `49.0 → 69.2 tok/s (+41.2%)`** (0 MB drafter VRAM, 100% lossless).
- **M2 — Asymmetric KV (`KvMode::K16V8` / `KvMode::K8V4`) + TurboQuant 1-bit QJL on `KvMode::Q4` (`src/core/kv_mode.h`, `src/kern/{kv_q4,ops,dense_ops,pf_ops}.cuh`, `src/spec/{tree_ops,spec_env_config,spec_step_runtime}.cuh`, `src/arch/ampere/{r5_mega_ampere.cuh,arch_pf_ops_hook.cuh,pf_attn_gdn_sm86.cu}`, `src/prefill/tpep_pf_ops.cu`, `src/gpu/{engine,engine_impl,engine_api,engine_kcheck}`)**:
  - Decoupled K and V KV traits across S1 decode, S2 speculative tree, R5 mega-kernel, S4 prefill (FA2 / Sparse / TP+EP TC), CoW paging, snapshots, and `gpu-kcheck`:
    - **`--kv k16v8 --opt-in kv_k16v8`**: K FP16 (zero attention-score error) + V Int8 (`-22.8%` KV bytes/token: `21,760 → 16,800 B/tok`), `gpu-kcheck` relL2 `6.33e-03` (beats symmetric `Int8` `7.65e-03`).
    - **`--kv k8v4 --opt-in kv_k8v4`**: K Int8 (`8.1×` lower K RMSE than Q4) + V NVFP4 (`-56.6%` KV bytes/token: `21,760 → 9,440 B/tok`), `gpu-kcheck` relL2 `1.09e-01` (beats symmetric `Q4` `1.20e-01`).
    - **TurboQuant 1-bit QJL K-cache residual sketch (`VX_KV_QJL=1` default on `KvMode::Q4`)**: compact `36 B/head` Rademacher-Hadamard 1-bit inner-product residual correction improving Q4 K-dot RMSE (`gpu-kcheck` `1.20e-01 → 1.18e-01`).
  - Live RTX 3060 3,426-token needle-in-a-haystack verification: `k16v8` (`3.21s` vs `3.73s` F16), `k8v4` (`3.46s`), and `q4+qjl` all achieved **100.0% exact character-for-character match with `F16`**.
- **M3 — Radix `HiCache` L2 Host RAM Demotion + L3 NVMe Persistent Prefix Cache (`src/serve/prefix_disk_cache.h`, `src/serve/{backend.h,gpu_backend.cpp,mock_backend.cpp,sched.h,sched.cpp,cli.cpp}`, `src/gpu/engine_impl.cuh`, `src/spec/{spec_engine.h,spec_step_runtime.cuh}`)**:
  - Under VRAM page pressure, LRU L1 VRAM Radix checkpoints demote seamlessly to **L2 Host RAM** (`--prefix-cache-ram MB` / `VX_PREFIX_CACHE_RAM_MB`, auto default) freeing VRAM pages immediately while keeping prefixes hot for fast PCIe H2D restore.
  - Added **L3 NVMe Persistent Prefix Cache** (`--prefix-cache-dir DIR` / `VX_PREFIX_CACHE_DIR`, `--prefix-cache-max-gb GB` default `16`): atomic temp-file + rename `.vxp` format with model/KV `compat_hash` guard + FNV1a-64 integrity checksum, LRU disk cap eviction, and zero-VRAM/zero-RAM startup index warming.
  - Live RTX 3060 **Cold Server Restart** verification (3,426-token prompt across complete `vx serve` termination & restart): **`3,426 / 3,426` tokens (`100%`) restored from NVMe (`142.4 MB` `.vxp`)**, TTFT **`1,919.5 ms → 357.8 ms (5.4× faster)`**, **100% bit-exact output parity**.
- **M4 — Single-GPU Async CPU Overlap Delivery Scheduler (`src/serve/{sched.h,sched.cpp,openai.cpp,cli.cpp}`)**:
  - Dedicated FIFO async delivery worker thread (`VX_ASYNC_OVERLAP=1` default in non-reproducible mode; `--no-async-overlap` to disable) with per-window batched enqueue offloading BPE detokenization, `<think>`/`<tool_call>` routing, `logprobs` JSON construction, SSE formatting, and HTTP queue push off the GPU-dispatch Scheduler thread (requests with custom stop strings stay synchronous for exact 0-overgen stop precision).
- **M5 — S3 VRAM L1 `S3-FIFO` / `LRFU` Cache Policies & S4 Prefill Expert Cache Reuse (`src/offload/{market_dyn.h,market_dyn.cpp,moe_stage.h,moe_stage_host.cuh,moe_stage_window.cuh}`, `src/prefill/pf_engine.cuh`)**:
  - Integrated scan-resistant **S3-FIFO** (Small probation / Main core / Ghost direct-to-Main promotion, default in non-repro S3) and **LRFU** Combined Recency-Frequency (`VX_S3_EVICT=s3fifo|lrfu|val`, `VX_S3_LRFU_LAMBDA`) into `MovingMarket` VRAM L1 dynamic eviction.
  - Added **S4 Prefill → S3 Expert Cache Reuse** (`MoeStage::warm_from_prefill`, `VX_S3_PF_REUSE=1` default): feeds S4 prefill's per-layer expert routing histogram directly into S3 `p_use`/`p_short` and `MovingMarket` warmth so decode token 0 starts domain-warm.
- **M6 — HOBBIT Mixed-Precision Offload, Runtime GGUF LoRA (`--lora`, `/v1/lora`), & Live Model Hot-Swap (`/v1/models/swap`) (`src/offload/hobbit.h`, `src/lora/lora.h`, `src/kern/lora_ops.cuh`, `src/gpu/{engine.h,engine_impl.cuh,engine_api.cuh}`, `src/serve/{http_server.h,http_server.cpp,openai.h,openai.cpp,cli.cpp}`)**:
  - **HOBBIT Mixed-Precision Expert Offload (`--opt-in hobbit`)**: routing-weight-adaptive precision tiering + on-the-fly GGML `Q4_0` shadow blob builder (`-47.1%` vs `Q8_0`, `-71.9%` vs `F16`/`BF16` DRAM bandwidth on low-weight tail misses).
  - **Runtime GGUF LoRA (`--lora <adapter.gguf>[:scale]`, repeatable, `GET/POST /v1/lora`, `vx ctl lora`)**: loads standard llama.cpp GGUF LoRAs across all 30 base quantization formats in both decode (`gemv`) and prefill (`pf_gemm`), with GPU-resident scale array enabling live hot-scaling even inside captured CUDA Graphs.
  - **Live Model Hot-Swap (`POST /v1/models/swap`, `vx ctl swap <model.gguf>`)**: `std::shared_mutex`-guarded zero-downtime runtime swap draining active requests, freeing 100% of old VRAM/RAM pools, and loading the replacement model + optional LoRA on the same live HTTP port. Verified live on RTX 3060 12GB swapping `Qwen4-35B-A3B 4.2bpw → 2.2bpw` (`HTTP 200`, `0` OOM, seamless `/v1/chat/completions` immediately after swap).
- **Verification**: Windows CUDA `sm_86` (`-DVX_WERROR=ON`) **`13/13` CTest PASS** (including new **`PASS 48–51`** + `serve_protocol_fixture` M3 HiCache L1/L2/L3 + M4 Async Overlap + M6 LoRA & Hot-Swap suites) and **`vx gpu-kcheck --synthetic` `0 failure(s)`** across all 7 KV modes.

---

## [0.4.2] - 2026-12-17

### Lossless Grammar/Tool Jump-Forward, Native Anthropic Messages API (`/v1/messages`), & `Top-N-Sigma` / `XTC` Samplers
- **100% Lossless Grammar & Tool-Call Jump-Forward (`src/serve/grammar.cpp`, `src/serve/sched.cpp`, `src/spec/spec_step_runtime.cuh`, `src/spec/sampler.h`)**:
  - Added `Grammar::forced_tokens(state, max_tokens)` with `O(1)` per-state memoized GBNF byte-DFA literal-span walking + optional JSON whitespace bridging (`single_forced_cp` + `optional_ws_bridge_cp`) and greedy longest-match tokenization via `VocabTrie::by_text` — eliminating full 248K-token trie scans during speculative recovery.
  - Integrated into **DFlash2**, **DMTP**, and **target-only (`--no-drafter`)** decode paths (`VX_GRAMMAR_JUMP=1` default, `0` disables; automatically bypassed in `Exact`/`Reproducible` modes). Because every forced token proposal is verified by the exact target model in `verify()`, output remains 100% lossless.
  - Live RTX 3060 12GB (`Qwen4-35B-A3B 4.2bpw` offload) A/B verification on `sparkDash` Guided JSON: **`--no-drafter` EN `50.9 → 63.0 tok/s (+23.7%)`**, **KO `49.5 → 60.4 tok/s (+22.0%)`** with zero drafter model loaded; DFlash2 EN `111.2 → 112.3 tok/s`.
- **Native Anthropic Messages API (`POST /v1/messages` & `POST /v1/messages/count_tokens`) (`src/serve/anthropic.{h,cpp}`, `src/serve/http_server.cpp`, `src/serve/openai.{h,cpp}`)**:
  - Direct proxy-free compatibility with **Claude Code, OpenCode, Anthropic Python/TS SDKs, Cline, and Roo Code** (`ANTHROPIC_BASE_URL=http://127.0.0.1:8080`, `x-api-key` auth, `anthropic-version`/`anthropic-beta` CORS headers).
  - Full support for `system` string/block arrays (`cache_control` accepted & `cache_read_input_tokens` mapped from Radix cache hits), multi-turn `thinking` + `text` + `image` (base64/URL) + `tool_use` + `tool_result` blocks, `tools` (`input_schema`), `tool_choice` (`auto`/`none`/`any`/`tool` + `disable_parallel_tool_use`), `thinking` (`enabled`+`budget_tokens`/`disabled`/`adaptive`), non-streaming JSON, canonical typed SSE streaming (`message_start`, `content_block_start/delta/stop`, `thinking_delta`, `text_delta`, `input_json_delta`, `message_delta`, `message_stop`, `ping`), Anthropic error envelopes, and exact `/v1/messages/count_tokens`.
- **`Top-N-Sigma` (`--top-nsigma`) & Exact-Marginal `XTC` (`--xtc-probability`, `--xtc-threshold`) Samplers (`src/spec/sampler.{h,cpp}`, `src/serve/{cli,openai,ollama,anthropic}.cpp`)**:
  - **`Top-N-Sigma`** (`top_nsigma` / `top_n_sigma`): pre-temperature statistical logit tail cutoff (`max_z - n·σ`) suppressing high-temperature noise tails without curbing creativity. Verified live on RTX 3060 Korean prose stress test at extreme `T=1.2` (`top_p=1, top_k=0, min_p=0`): foreign-script/garbage collapse dropped **`232 → 6 chars (-97.4%)`** while restoring fluent Korean prose.
  - **`XTC` (Exclude Top Choices)**: implemented via exact closed-form marginal distribution $P_{\text{final}} = (1 - p_{\text{xtc}}) P + p_{\text{xtc}} P_{\text{excluded}}$, guaranteeing 100% lossless speculative rejection sampling, exact `logprobs`, and `--mode reproducible` invariance.
- **Verification**: Windows CUDA `sm_86` (`-DVX_WERROR=ON`) **`13/13` CTest PASS** (including new **`PASS 47`** and `serve_protocol_fixture` Jump-Forward + Anthropic `/v1/messages` + `top_nsigma`/`xtc` suites).

---

## [0.4.1] - 2026-12-17

### Opt-In Korean-Conversation-Only Soft English Prose Penalty (`--ko-en-penalty on|off|<val>`)
- **Simple Opt-In Toggle (`--ko-en-penalty off|on|<0..10>|force[:<val>]`, `VX_KO_EN_PENALTY`, per-request JSON `"vx_ko_en_penalty"`) (`src/spec/lang_guard.{h,cpp}`, `src/serve/{cli,gpu_backend,openai,sched}.cpp`, `src/spec/{spec_env_config,spec_drafter_kernels,spec_step_runtime,dflash2_engine,side_drafter}.cuh`, `src/spec/dflash2_cuda.cu`)**:
  - **Strictly `off` by default**: Zero extra VRAM, zero extra kernel launches, and 0% impact on English, coding, JSON, translation, or benchmarks unless enabled.
  - **Automatically Scoped to Korean Conversation Turns Only**: When enabled (`--ko-en-penalty on`, default strength `1.5`), inspects the active user turn and automatically steps aside (`0.0`, bit-exact) on English/non-Korean prompts, coding/Python/C++/SQL/JSON/markup requests, explicit English/translation requests, `"Respond in English"` system directives, Grammar/JSON Schema requests, and Tool Calling.
  - **Acronyms, Brands & SI Units Preserved**: Builds a compact `30 KB` 1-bit mask (`en_soft_bits`) targeting generic lowercase/Title-case Latin prose words (`counter`, `dryer`, `shelf`, etc.) while keeping ALL-CAPS acronyms (`AI`, `GPU`, `API`, `VRAM`, `TV`, `KTX`), camelCase brands/units (`iPhone`, `OpenAI`, `mL`, `kWh`), SI units (`cm`, `kg`, `ml`, `ms`, `GB`), single letters, digits, code symbols, and Hangul 100% exempt.
  - **Bit-Exact Target + Drafter Alignment**: Bit-packs hard foreign-script ban (`bit 0`) and soft English penalty (`bits 1..15`, 0.01-logit steps) into a single 32-bit per-slot guard code shared across Host first-token sampling, `SpecEngine` target head, `Native MTP`, `SideDrafter`, and `DFlash2`/`DMTP` (`d2_topk_stage1_*`) with zero CUDA graph re-capture overhead.
  - **Live Verification (`RTX 3060 12GB`, `Qwen4-35B-A3B 4.2bpw` + `DFlash2`, `--lang-guard auto --ko-en-penalty on`)**:
    - 3 pure Korean prompts × 3 seeds (9 runs, `T=0.7`): **`foreign = 0`**, stray English prose leaks in `KO_story` & `KO_advice` reduced to **`0`** (`16 → 6` total EN words including intentional parenthetical `Superposition`), throughput unchanged (`61.1 vs 60.7 tok/s`), `RTX`/`GPU`/`VRAM`/`GB`/`AI` acronyms 100% preserved (`stray_en = []`).
    - Added `PASS 46` unit test suite (`13/13` CTest PASS under `-DVX_WERROR=ON`) and updated `docs/QUALITY_GUIDE.{md,ko.md}` & `docs/CLI_AND_ENV.md`.

---

## [0.4.0] - 2026-12-17

### Quality-First Precision Hardening (0 Foreign Leaks OOB), Unified `sm_80+` Prefill & Decode Kernels, OOB Lightweight `DMTP`, Dynamic `slot_lend`, 5.5× Faster Builds & Unified `--mode lossless|fast` (#20–#27)
- **5 Root-Cause Generation Quality & Precision Fixes (`src/serve/{cli,gpu_backend}.cpp`, `src/arch/ampere/{pf_imma_sm86,pf_attn_gdn_sm86}.cu`, `src/kern/dense_ops.cuh`, `src/spec/tree_ops.cuh`, `src/plan/vram_budget.cpp`, `docs/QUALITY_GUIDE{,.ko}.md`, #27)**:
  - **Safe API Default Sampling**: Changed `vx serve` / `vx chat` defaults from unfiltered `T=1.0, top_p=1.0, top_k=0, min_p=0.0` to **`T=0.7, top_p=0.95, top_k=20, min_p=0.05`** (100% overridable via CLI or per-request JSON). Verified on live Korean + English audits: `4.2bpw` OOB foreign-script leaks dropped **`292 → 0`** (RTX 3060 & RTX 3090 `cjk=0, cyr=0, oth=0, fffd=0`), `2.2bpw` OOB dropped **`580 → 24`** (**`0`** with `--lang-guard auto`).
  - **Clean `Q8_0→FP16` / cuBLAS FP32-acc Dense Prefill Default**: Switched `pf_imma_sm86.cu` default `VX_PF_Q8_MODE` from `2` (BF16 FWHT-128 per-row INT8, 512-pos KL `0.0744 / p99 1.14`) to **`1` (Exact `Q8_0→FP16` HMMA, KL `0.0415 / p99 0.547`)** on `sm_86+` and **cuBLAS FP16→FP32-acc** on `sm_80` (keeping `VX_PF_Q8_MODE=2` as opt-in for peak prefill benchmarks: `9,163.3 tok/s` 4K on RTX 3090).
  - **Exact FP32/FP16 `Q × dequant(K_i8)` for `--kv i8`**: Removed `dp4a Q-INT8` double quantization in decode (`dense_ops.cuh`), speculative verify (`tree_ops.cuh`), and default prefill (`pf_attn_gdn_sm86.cu`), restoring full consistency with `ops.cuh` and achieving **`0` foreign leaks** on RTX 3090 `--kv i8`.
  - **Strictly Lossless `--mode default` Greedy Verify (`relax=0`)**: Moved default-on greedy relaxed acceptance (`R=0.30, prose=0.10`) out of `--mode default` into **`--mode fast`** (or explicit `--relax 0.30` / `VX_DEFAULT_RELAX=1`).
  - **`VramBudget` Quality Guard**: Raised Rung 3 `kv_f16_share` threshold (`0.08 → 0.14`) so 20–24 GB long-context runs preserve `f16 KV`, and added **`VX_AUTO_VRAM_PLAN=lossless`** (retains target-lossless Rung 1–2 drafter/staging reclamation while blocking all automatic KV/dense/head downgrades).
  - Added bilingual **[Quality & Troubleshooting Guide](docs/QUALITY_GUIDE.md)** ([한국어](docs/QUALITY_GUIDE.ko.md)).
- **M1 — 9-TU Parallel No-RDC CUDA Build Split (`CMakeLists.txt`, `src/gpu/engine*.cu`, #20)**:
  - Split monolithic `engine.cu` / `engine_kcheck.cu` into 9 parallel No-RDC CUDA translation units, cutting full builds **`~5.5×`** (`35–47 min → 6.75–8.85 min` even for dual-arch `sm_80+sm_86`).
- **M2 — Lossless `DFlash2 Q4=2` Rung 2 + Offload-Aware Adaptive Verify Depth (`src/plan/vram_budget.cpp`, `src/spec/{dmtp_policy.{h,cpp},dflash2_cuda.cu}`, #21, #27)**:
  - Promoted target-lossless `DFlash2 Q4=2` into Rung 2 (`cur_cov < 0.75`, keeping 128K multilingual vocab) and added offload-isolated `DmtpBucketEwma` (smoothly calibrated for S3 PCIe offload while preserving rock-steady All-VRAM RTX 3090 / A100 stability).
- **M3 — Dynamic Idle-Slot VRAM Lending (`slot_lend`) (`src/serve/sched.{h,cpp}`, `src/gpu/kv_pool.{h,cpp}`, #22)**:
  - Dynamically lends idle request KV page tails (`KvPagePool::lent_tail_lo` + `reclaim_lent_cb`) to S3 dynamic expert caches and reclaims cleanly on demand before concurrent slot activation.
- **M4 & M4.5 — Audited `pf_hi` OOB Default & `sm_80+` Prefill Unification (`src/arch/ampere/`, `src/prefill/`, #23, #24, #27)**:
  - Promoted audited `pf_hi` to `Mode::Default` across `sm_80+` (A100 / CMP 170HX / RTX 30·40·50) while strictly preserving 2-limb `hilo` in `exact`/`lossless`/`reproducible`/`--disable pf_hi`.
  - Unified `sm_80` (A100 / CMP 170HX) across Stage A5.2 FITQ IMMA, fused `hc_q8s_up_mix` (`mma.f32.f16`), and `Br=2` sorted-union sparse QSA (`mma.f32.f16`) without FP16-acc downgrades.
  - Verified OOB Pure Prefill (clean `Q8→FP16` HMMA default, `0 fail`): RTX 3090 `4.2bpw` **`7,714.9 / 6,992.2 / 6,818.9 tok/s`** (`4K/16K/32K`, **`2.64×`** vs v0.3.2 OOB `2,921`; opt-in `VX_PF_Q8_MODE=2`: **`9,163.3 / 8,160.0 / 7,908.6 tok/s`**), `5.1bpw` **`6,903.8 / 6,376.6 / 6,248.4 tok/s`**; RTX 3060 `4.2bpw` **`2,843.1 / 2,658.4 tok/s`** (`4K/16K`, **`+87.0% / +80.9%`** vs v0.3.2 OOB).
- **M5 — S3 Route-Plan Fusion & SM-Aware `R=1..31` Grouped-MoE FITQ Tiles (`src/kern/fitq_hc3.cuh`, `src/offload/`, #25, #27)**:
  - Fused inline `shg` + 16-warp `FitqAct128` quant into S3 `k_route_plan` (`-120` launches/window), fused `prep_fitq_kernel`, added SM-aware `fitq_amp_nc_for_rows` (`R<=8 -> NC=2`, `R=9..31 -> NC=8` on `<=48` SMs / `NC=4, gy=96/128` on `>48` SMs RTX 3090/A100), and 128T `flat_hbuf_to_hq`.
  - Verified on RTX 3090 350W `4.2bpw`: **`C2 907.21` (steady `863.01`, `+6.8%`), `C4 895.48` (`+3.2%`), `C8 832.61` (`+2.5%`)**, `DMTP T=0.7` EN/KO Code **`462.27 / 526.26`** (`+9.1% / +11.9%`), EN/KO Prose **`238.98 / 221.11`** (`+39.5% / +48.8%`), DFlash2 EN Prose `T=0.7` **`263.12`** (`+46.0%`), KO Code `T=0.0` **`605.02`** (`+6.0%`), EN/KO Guided JSON **`370.23 / 356.53`** (`+9.6% / +6.1%`).
  - Verified on RTX 3060 12 GB OOB: `4.2bpw` DFlash2 EN/KO Code **`157.80 / 218.68`** (`+20.1% / +32.7%`), EN/KO Prose **`99.80 / 83.50`** (`+19.0% / +8.7%`), EN/KO Guided JSON **`151.59 / 167.01`** (`+15.6% / +44.3%`), `2.2bpw` **`C8 1,032.30 tok/s` steady (`1,126.68` overlap-dec)**.
- **M6 — Safe `pf_slots + ws_lend` Coexistence & OOB Lightweight `DMTP` Diet (`src/offload/`, `src/plan/vram_budget.{h,cpp}`, `src/serve/gpu_backend.cpp`, #26)**:
  - Enabled safe `pf_slots + ws_lend` coexistence (`pf_transient > 0` + `pf_min_prec=0.20` gate, RTX 3060 `R=1 +41.6%`) and added target-lossless OOB Lightweight `DMTP` diet (`main-head=1`, `mtp_rows=4/8`, `mtp_resident=96/256`, `dflash2 q4=2`, `-426 MB` Native MTP VRAM): RTX 3090 `5.1bpw` `T=0.7` KO Code **`437.08` (`+24.1%`)**, EN/KO Prose **`227.52 / 190.58`** (`+47.5% / +23.9%`); RTX 3060 `4.2bpw` EN Struct **`231.59`**, EN/KO Prose `T=0.7` **`90.75 / 78.76 tok/s`**.
- **VoltaXceed Backports (`PRs #34, #36–#39`, #27)**:
  - Unified `--mode exact|lossless|reproducible|default|fast` (`VX_MODE`, `src/serve/selection_opts.h`, `--mode lossless` supporting FITQ/NL4 `kcheck_compat` on `sm_80`/`sm_86`), `--route-tau` (`pf_route_tau_drop_kernel` + `tau_drop_slot`), `--pf-far-topk`/`--pf-far-near`/`--pf-lastdead`, offload `chain7/chain6` MTP burst depth, and `relax_tests_kernel` `want_pmax` certainty guard.
  - Verified Host & CUDA `sm_86` & Linux `sm_80+sm_86` `13/13` CTest PASS (`-DVX_WERROR=ON`, `PASS 45`), `gpu-kcheck 0 failure(s)`, `invariance 0 mismatch(es)`.

---

## [0.3.2] - 2026-12-16

### Same-GPU `DMTP` Direct Zero-Copy Mode (+9–23% `T=0.7`), Bit-Exact Fast Grammar-Guided JSON (+10–16%) & Verified RTX 3090 24 GB (350 W) Benchmarks (#19)
- **Same-GPU `DMTP` Direct Zero-Copy Default (`src/spec/dflash2_cuda.cu`, #19)**:
  - Unified single-GPU `DMTP` (`draft_device == target_device && draft_device2 < 0`) with standalone `DFlash2` to default to `worker_on = false, early_l45_on = false`, eliminating unnecessary thread wakeup, 16-slot staging copies, and same-GPU stream/SM contention (while keeping async worker + `early_l45` on dedicated aux-GPU and dual-GPU topologies; explicit `VX_DFLASH2_WORKER=1` still respected).
  - Verified on full-power **1× RTX 3090 24 GB (350 W, `Qwen4-35B-A3B` FITQ, `T=0.7` lossless)**: **`8/8`** wins across `5.1bpw` & `4.2bpw` EN/KO — `5.1bpw` EN prose **`141.5 → 154.3 tok/s` (`+9.1%`)**, KO prose **`125.3 → 153.8 tok/s` (`+22.8%`)**, KO code **`338.1 → 352.3 tok/s` (`+4.2%`)**; `4.2bpw` KO code **`408.1 → 470.2 tok/s` (`+15.2%`)**, EN code **`418.1 → 423.9 tok/s` (`+1.4%`)**.
- **100% Bit-Exact Grammar-Guided JSON Fast Path (`src/spec/sampler.h`, `src/serve/grammar.cpp`, `src/spec/spec_env_config.cuh`, `src/spec/spec_step_runtime.cuh`, `tests/serve_protocol_fixture.cpp`, #19)**:
  - Added `is_allowed()` (O(1) cached or ~30 ns direct DFA byte step), `copy_allowed_u32()` (~2 µs direct `uint64_t → uint32_t` bitset copy), and `unique_allowed_token()` (`std::countr_zero` scan) to `spec::Grammar` / `GbnfGrammar`, eliminating `15× 248 KB` mask expansions per round in `draft()`.
  - Added bit-exact **Lazy Greedy Grammar Walk** in `device_walk()` (skips `ensure_main_logits()`, `ds_row_in`, `ds_masks` H2D, `ds_build`, and `ds_walk` whenever unconstrained GPU `argmax` along the greedy path is already grammar-allowed) plus per-batch `grammar_state` mask deduplication on fallback.
  - Verified on **1× RTX 3090 24 GB (350 W, `T=0.0`, JSON Schema GBNF, 100% bit-exact)**: **`4/4`** wins — `5.1bpw` EN **`240.1 → 275.5 tok/s` (`+14.7%`)**, KO **`275.3 → 320.0 tok/s` (`+16.2%`)**; `4.2bpw` EN **`302.9 → 337.8 tok/s` (`+11.5%`, 96.7% of unconstrained Free JSON)**, KO **`305.0 → 336.0 tok/s` (`+10.2%`, med `+14.5%`)**.
  - Added exhaustive cold/warm bit-exact parity test `test_grammar_fast_helpers_exact_parity` (`serve_protocol_fixture`: `2,021 checks passed`).
- **Verified 1× RTX 3090 24 GB (350 W) Full `sparkDash` + `vx-prefill` Benchmark Tables (`README.md`, `README.ko.md`)**:
  - `Qwen4-35B-A3B` FITQ `4.2bpw` (100% VRAM) / `5.1bpw` (`90–99.6%` VRAM): EN Struct `--no-relax` **`657.2 / 562.7 tok/s`**, KO Struct **`651.3 / 559.9 tok/s`**, EN Code **`605.9 / 498.8 tok/s`**, Multi-Request `C2` **`886.2 / 770.1 tok/s`**, Pure Prefill `4K pf_hi` **`9,007 / 7,968 tok/s`** (`3.08× / 2.93×` over standard).

---

## [0.3.1] - 2026-12-16

### DFlash2 `M=32` Dual-Arch & Multi-Replica Spec/Serve Optimizations, Dynamic Low-VRAM & `KvMode::Q4` Suite, `sm_86+` High-Speed Prefill & Multi-GPU Guide (#14, #15, #16, #17, #18)
- **DFlash2 `M=32` Dual-Arch Kernels, Batched Flash-WMMA GQA, Multi-Replica Lookahead & Serve Zero-Malloc (`src/spec/{dflash2_engine.cuh,dflash2_cuda.cu,dmtp_policy.h,spec_step_runtime.cuh}`, `src/serve/{http_server.cpp,gpu_backend.cpp,sched.cpp}`, `src/multi/{engine_track.cuh,split_plan.cpp}`, #14)**:
  - Added dual-arch `Q8` `M=32` Tensor Core projection kernels (`d2_q8_mm_m32_*`) with dynamic SMEM guards and batched `d2_gqa_flash_wmma_batch_kernel` (unified with `kv_ring_mask` SWA wrapping), lifting multi-slot RTX 3060 12 GB `Qwen4-35B-A3B 2.2bpw` `DFlash2` throughput to **`243.19 tok/s` (`Q8`) / `264.61 tok/s` (`Q4=2`, `E[τ]=9.14`)** at `N=1` (`T=0.0`, lossless), **`213.94 tok/s`** at `T=0.7` (`E[τ]=8.53`), and **`327.07 tok/s` (`N=2`) / `309.10 tok/s` (`N=4`)** overlap-decode at `ctx=8192 (ring=4096)`.
  - Added multi-replica drafter pooling (`VX_DFLASH2_DEVICE=0,1` comma-separated device lists), dual-GPU async lookahead (`worker2` with exact batch-size non-truncation), `TP-EP` planner pool-collision filtering, lazy L3 walk, async `TP-EP` commit, `TCP_NODELAY` + 64 KB SSE chunk coalescing, and zero-malloc steady-state decode.
- **Dynamic Low-VRAM Pareto Suite, `KvMode::Q4` (`--kv q4`), DFlash2 SWA Ring KV & Zero-Warmup Popularity (`src/plan/{vram_budget.{h,cpp},vram_plan_cli.h}`, `src/kern/kv_q4.cuh`, `src/offload/qwen4_default_pop.h`, `src/spec/{dflash2_engine.cuh,dmtp_policy.h}`, #16, #17)**:
  - Replaced static GB cutoffs with model-footprint × available-VRAM Pareto planning (`VramBudgetPlan`, Rung 1–5): automatically keeps Tier 0 uncompressed on surplus GPUs (A100 40/80 GB, CMP 170HX, small models) while progressively enabling compact DFlash2 (`host_emb`/`host_cb`/`Q4=2`/64K vocab, 16-row single-slot workspace diet), `KvMode::Int8`/`Q4`, and 1-buffer prefill on 6–12 GiB cards (`--vram-plan`, `VX_SIM_VRAM_GB`).
  - Added `KvMode::Q4` (`--kv q4`, `4-bit` KV cache with per-group FP16 scale+min) and DFlash2 Sliding-Window Ring KV (`kv_ring_mask` power-of-two ring capping drafter KV at `<= 4096` even on 8K–128K contexts).
  - Added embedded shape-guarded Qwen4-35B-A3B default expert popularity prior (`qwen4_default_pop.h`, gated strictly to `40L × 256E` in Default mode, `VX_NO_POP_CACHE=1` override), cutting cold-start S3 misses (`111.7 -> 92.7`) and lifting RTX 3060 `4.2bpw` `prose_c1` decode (`76.58 -> 80.34 tok/s`).
- **`sm_86+` High-Speed Prefill (Zero-cuBLAS IMMA + INT8 QSA) & Unified NVIDIA Arch Compatibility Matcher (`src/arch/ampere/{pf_imma_sm86.{h,cu},pf_attn_gdn_sm86.{h,cu},arch_pf_ops_hook.cuh}`, `src/core/cuda_arch_compat.h`, `src/prefill/host_plan.h`, `src/probe/probe_cuda.cu`, #18)**:
  - Added `sm_86+` zero-cuBLAS INT8 IMMA dense/HC prefill kernels and `QSA` FlashAttention-2 kernels (`pf_attn_gdn_sm86.cu`, `pf_imma_sm86.cu`) with `PfArchWsPolicy` workspace sizing and strict `sm_80` / `--mode reproducible` / `--mode exact` isolation (`vx-prefill --opt-in pf_hi` `4K F16` on RTX 3060 12 GB: **`2,658.4 tok/s`**, `0 failure(s)`).
  - Unified NVIDIA SASS/PTX architecture compatibility matching into `src/core/cuda_arch_compat.h` shared across `host_plan.h` and `probe_cuda.cu`, and gated Ampere-specific `PASS 42.1c~e` tests cleanly for `CX_ARCH_PACK=portable`.
- **Multi-GPU `TP+EP` + `DFlash2`/`DMTP` Configuration Guide (#15)**:
  - Added comprehensive optimal multi-GPU `TP+EP` + speculative decoding topology and tuning documentation (`README.md`, `README.ko.md`, `profiles/ampere/README.md`, `docs/MODELS.md`).

---

## [0.3.0] - 2026-12-14

### Pure-PCIe Auto-TP + DFlash2/DMTP Auto-Unlock, Distilled `B=16` Drafters, Next-Gen AVX2 FITQ-128 & Release CI / `vx pull` Hardening (#12)
- **Pure-PCIe Auto-TP & DFlash2 Co-Location Auto-Unlock (`src/multi/split_plan.cpp`, `src/multi/engine_track.cuh`, `src/spec/dmtp_policy.h`, `src/serve/gpu_backend.cpp`, #12)**:
  - Ported VoltaXceed's **Pure-PCIe Auto-TP (`--stages auto`)** cost model and planner promotion: homogeneous multi-GPU PCIe rigs whose aggregate VRAM fits the model now automatically promote from `PP` to `TP+EP` (with Host-L3 AllReduce + multi-SM Zero-Bounce + S4 Skip-Own DMA) and automatically unlock co-resident **`DFlash2` / `DMTP`** speculative decoding (with symmetric VRAM budget reservation across ranks and per-rank safe fallback).
  - Verified across 2× RTX 3080 Ti (PCIe), 1×/2× A100-SXM4-80GB (NVLink), and heterogeneous/multi-quant topology simulations (`vx-plan-fixture`, `vx-solo-fixture`).
- **Next-Gen `B=16` DFlash2 / DMTP Engine & Distilled Hugging Face Drafters (`src/spec/{dflash2_cuda.cu,dflash2_engine.cuh,dmtp_policy.{h,cpp},spec_env_config.cuh,spec_step_runtime.cuh}`)**:
  - Unified checkpoint shape & active-vocab resolution (`resolve_active_vocab`, UTF-8 BOM-safe strict JSON parser, deferred `DFlash2Engine::init()` auto-vocab matching 128K EN+KO / 64K KO compact heads across `share/amperexceed/assets/`), `Q4_0` runtime drafter quantization (`VX_DFLASH2_Q4`), Same-GPU Zero-Copy co-location on both **Linux & Windows**, and `B=16` horizon support.
  - Published distilled **`B=16`** drafters on Hugging Face: [`karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16`](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16), [`karwin7664/Qwen4-35B-A3B-KO-DMTP-B16`](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16), and [`karwin7664/vx-p6-ko-dmtp-b16`](https://huggingface.co/karwin7664/vx-p6-ko-dmtp-b16) alongside [`karwin7664/vx-p6-ko-dflash2-gen3`](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3).
- **8-Wide AVX2 Rotated-Activation `FITQ-128` CPU Lane & Windows WDDM Offload Hardening (`src/offload/`, #12)**:
  - Added AVX2 FWHT + `FITQ_T2..T5` rotated-activation CPU expert kernels (`11.9×` faster than scalar FWHT on RTX 3060 12 GB offload) and hardened WDDM headroom / `VX_WDDM_POST_MARGIN_MB` guards.
- **`vx pull` Preset Repair, `vx-vision-fixture` GPU-Less CI Fix & Docs/Env Sync**:
  - Fixed 4 broken (`404`/`401`) `Qwen3.8-Flash-Next` presets in `scripts/vx_pull.py` (`flash-3.4bpw`, `flash-4.5bpw`, `flash-nl3`, `flash-dmtp`) and added `flash-4.2bpw`, `flash-5.1bpw`, `flash-dflash2`, `flash-dmtp-b16`, `qwen4-dflash2-b16`, and `qwen4-dmtp-b16`.
  - Fixed `tests/vision_fixture.cpp` LRU cache test (`clear_cache()` before section `1b`) so GPU-less Linux CUDA Release CI containers (`build-ampere`) pass `13/13` CTest cleanly instead of failing when CUDA ViT falls back to CPU.
  - Synced `src/core/env_registry.h` (`vx env`), `docs/CLI_AND_ENV.md`, `docs/MODELS.md`, `docs/ARCHITECTURE.md`, `README.md`, and `README.ko.md` (`13/13` CTest).

---

## [0.2.0] - 2026-12-12

### Ampere `sm_86` Prefill Throughput (+13–24% on 4K–16K, 6.02× on 1M Tight VRAM), 334× Vision LRU Cache, 4.17× HDD Load, Opt-in Async `ws_lend` & Community PRs (#4–#11)
- **FITQ MoE Prefill Correctness & `sm_86` Occupancy (`src/arch/ampere/pf_fitq_imma_ampere.cuh`, `src/arch/ampere/arch_pf_ops_hook.cuh`, `src/kern/kv_q8.cuh`, #4, #6, `4a0a750`)**:
  - Fixed P0 stale `order[]` / `inv_pos` race & OOB in FITQ MoE prefill (`0` tail race across `6/6` deterministic 16K 24-token runs) and added finite-value guards on `kvfp8_code` / KV scale computation (#4, `4a0a750`, thanks `@moamoa-code`).
  - Packed `GuSmemLayout` for `FITQ_T2..T4` into `<= 50 KiB` shared memory (`static_assert` verified), doubling `sm_86` occupancy from `1 -> 2 CTAs/SM` and lifting RTX 3060 12 GB 4K prefill **`1,452.7 -> 1,642.7 tok/s` (+13.1%)** while reclaiming temporary workspace cleanly before growing (#6, thanks `@moamoa-code`).
- **Prefill Q8_0 Coalesced Dequant, Auto QSA `BC=32`, Mid-VRAM cuBLAS Tier & Tight Long-Context (`>= 512K`) Chunking (`src/prefill/{tpep_pf_ops.{h,cu},pf_engine.cuh}`, `src/gpu/engine_pf_gemm.cu`, #5, #11, `4a0a750`)**:
  - Added coalesced `Q8_0 -> FP16` prefill dequantization, auto QSA `BC=32` on 100 KiB SMEM (`sm_86`) with max-shared carveout hardening, and mid-VRAM cuBLAS Tier-1 (`416 MiB` IMMA headroom guard), lifting RTX 3060 4K **`+5.3%`** and 16K **`+10.4%`** (#5, thanks `@moamoa-code`).
  - Clamped live VRAM `live_cap = cur_free - 144 MiB` *before* `pick_chunk_sub()` (avoiding lockstep `chunk`/`sub` halving under tight live VRAM) and added `{512, 1.38}` sub-chunk candidate + `sel_rows <= 64` + exact `idx_tc = false` (S1 v1) fallback on tight `>= 512K` budgets (`< 2.4 GB`), delivering **`6.02×` faster 1M prefill (`898 -> 5,411 tok/s`)** and `-52%` H2D traffic on 256K+DFlash2 with 4/4 Needle accuracy (#11, thanks `@moamoa-code`).
- **Vision Embedding SHA-256 LRU Cache (`334×` Hit Speedup) & `--vision-max-tokens` CLI (`src/vision/vision_model.{h,cpp}`, `src/serve/{cli,gpu_backend}.cpp`, `src/core/env_registry.h`, `tests/vision_fixture.cpp`, #7, #10, `4a0a750`)**:
  - Added thread-safe bounded SHA-256 LRU cache for `VisionEncoder` (`VX_VISION_CACHE_ENTRIES`, default `16`, `0..256`), cutting repeated image encoding **`11,887 -> 35.6 ms` (`334×`)**, hardened with raw `width×height` + actual `ran_cuda` cache keys (#7, `4a0a750`, thanks `@moamoa-code`).
  - Added `--vision-max-tokens N` (`[4, 16384]`) on `vx serve` and `vx chat` with explicit CLI > `VX_VISION_MAX_PIXELS` precedence, `< 64`-token lower-bound support, upfront validation, and unit tests (#10, thanks `@moamoa-code`).
- **HDD Sequential Tensor-Pass Load (`4.17×`), Explicit `--load-threads` & Opt-in 8 GiB WDDM / Async `ws_lend` Tuning (`src/offload/{market_dyn.{h,cpp},moe_stage_{host,numa,window}.cuh,engine_track.cuh}`, `src/gpu/engine{,_impl.cuh}.h`, `src/prefill/pf_engine.cuh`, `tests/close_fixture.cpp`, #8, #9)**:
  - Fixed `--load-threads` propagation via explicit `gpu::Config::load_threads_explicit` across all CLI/serve/spec/tier entrypoints and added layer-wise sequential `gate`/`up`/`down` tensor-pass copy (`VX_HDD_SEQ_LOAD=1`, isolated dedicated loader thread with full multi-NUMA 3-pass first-touch), accelerating single-threaded HDD loads up to **`4.17×`** (#9, thanks `@caffentrager`).
  - Added opt-in 8 GiB (`<= 9 GB`) Windows WDDM tuning (`VX_WDDM_S4_SUB`, default `0`; `VX_WDDM_GROW_FLOOR_MB`, default `1050`) wired consistently through deferred reservation and `pf_executor()` (#9, thanks `@caffentrager`).
  - Added opt-in progressive async multi-wave `ws_lend` H2D fill (`VX_WS_LEND_ASYNC`, default `0`; `VX_WS_LEND_WAVE_MB`, default `128`) cutting post-prefill TTFT by `-121 ms` to `-189 ms` (and `+7.2%` end-to-end on 2.3K -> 16-tok short replies) while keeping startup lend full-sync and full lifecycle/UAF/drain/`free_after`/S5-tier/mixed-quant/startup-trial safety + unit tests (#8, thanks `@moamoa-code`).
- **Release CI & Benchmark Checksums (`.github/workflows/release.yml`, `benchmarks/prompts/SHA256SUMS.txt`, `4a0a750`, `073c043`)**:
  - Reduced dual-arch Linux CUDA release workflow concurrency to `-DVX_NVCC_THREADS=1 -j 2` to prevent 16 GB runner OOM during `sm_80+sm_86` compilation, and synced `sparkdash_ko/*_c16.json` checksums in `SHA256SUMS.txt`.

---

## [0.1.9] - 2026-12-12

### Native Qwen4 Vision / Multimodal Encoding (`mmproj` 27L ViT + 3D Interleaved M-RoPE), OpenAI/Ollama API Parity (`logprobs`, `echo`, Streaming `tool_calls`, `/metrics`) & Multi-GPU/FITQ Backports
- **Native Qwen4 / Qwen3-VL Vision Encoding (`src/vision/{vision_types.h,image.{h,cpp},vision_model.{h,cpp},vision_cuda.{h,cu}}`, `third_party/stb/stb_image.h`)**:
  - Added full end-to-end multimodal image encoding for `Qwen4-35B-A3B` (`mmproj-F16.gguf` / `mmproj-BF16.gguf` / `mmproj-F32.gguf` / quantized `mmproj` via `--mmproj <file>`, `VX_MMPROJ`, auto-discovery beside the model, or embedded `v.*` tensors), including `stb_image` decoding (PNG/JPEG/BMP/GIF/TGA/PNM) with SSRF-safe base64/`data:` URI parsing, `smart_resize` (`factor=32`, `VX_VISION_MAX_PIXELS`), antialiased Keys bicubic resampling, spatial-merge 2×2 patch packing, bilinear `align_corners=true` 2D learned position embeddings, 2D Vision RoPE, 27-layer ViT (`gelu_pytorch_tanh`), post-LayerNorm, and 2×2 spatial patch merger (`mm.0 -> GELU -> mm.2 -> 2048`).
  - **Low-VRAM Block-Streaming CUDA ViT (`src/vision/vision_cuda.cu`)**: streams ViT layers through a compact aliased scratch workspace (`< 128 MB` peak VRAM, freed immediately after encoding) using dynamic `cuBLAS` Tensor Core FP16→FP32 GEMMs (with pure-CUDA FP16 GEMM fallback) and `O(N)`-memory tiled online-softmax FlashAttention, plus automatic multi-threaded CPU FP32 fallback — allowing even 8–12 GB GPUs running `Qwen4-35B-A3B` to process images without evicting LLM expert cache slots.
  - **Exact 3D Interleaved M-RoPE & Vision Embedding Injection (`src/kern/{ops,pf_ops}.cuh`, `src/spec/tree_ops.cuh`, `src/prefill/pf_engine.cuh`, `src/gpu/engine_impl.cuh`, `src/spec/{spec_engine.h,spec_env_config.cuh,spec_step_runtime.cuh}`)**:
    - Implemented Qwen4 interleaved 3D M-RoPE (`mrope_section = [11, 11, 10]`) across QSA `Q`/`K`/`IQ`/pooled `IK` in S1/S2/S4 and embedded MTP kernels with zero overhead on text-only workloads (`mrope_pos == nullptr`), persistent per-slot `mrope_delta` across multi-turn conversations and `SlotSnapshot` / `PrefixCheckpoint` save/restore, and vision embedding injection in `embed_kernel` across single-GPU, PP, TP+EP, and Hybrid topologies.
  - **Multimodal OpenAI / Ollama / CLI Integration (`src/serve/{openai,ollama,sched,gpu_backend,cli}.cpp`, `src/cli/vx_main.cpp`)**:
    - Added OpenAI `/v1/chat/completions` `image_url` / `input_image` parts with anti-injection token-space `<|vision_start|><|image_pad|>...<|vision_end|>` splicing, Ollama `/api/chat` & `/api/generate` `images` array + `/api/show` `"vision"` capability, prefix-cache SHA-256 image isolation (preserving shared text system-prompt radix hits while preventing cross-image cache poisoning), `vx chat --mmproj ... --image <path>` + interactive `/image <path>`, and `vx inspect <mmproj.gguf>`.
- **OpenAI / Ollama Serving Protocol Parity, `logprobs`/`top_logprobs`, `echo` & CLI Infrastructure (`src/serve/{openai,ollama,http_server,sched,gpu_backend,cli}.cpp`, `src/cli/vx_main.cpp`, `src/core/{env_registry,parse_util}.h`, `scripts/vx_pull.py`)**:
  - Added OpenAI `logprobs` / `top_logprobs` (`0..20`) on `/v1/chat/completions` and `/v1/completions` (streaming & non-streaming, exact post-mask log-softmax across greedy, sampled, and speculative multi-token windows) and `/v1/completions` `echo: true`.
  - Backported incremental SSE streaming OpenAI `tool_calls` (with JSON fallback & GBNF support), `<think>` reasoning-block alignment without prompt prefill (`completion_tokens_details.reasoning_tokens`), Prometheus `/metrics`, `GET /`, `GET /v1/models/:id`, Ollama `/api/ps` and rich `/api/show`.
  - Added `vx env [--json FILE|-]` (central `vx::kPublicEnvVars` registry redacting `VX_API_KEY`), `vx pull` (`scripts/vx_pull.py` with curated AmpereXceed presets & SHA-256 verification), unified `src/gpu/cublas_loader.h` (shared across dense prefill, DFlash2, and CUDA Vision), Windows UTF-8 `env_utf8`/`set_env_utf8`, `.github/workflows/release.yml`, and `.github/ISSUE_TEMPLATE/*`.
- **Multi-GPU, Offload, Prefill & Grammar P0/P1 Fixes (`src/offload/`, `src/multi/`, `src/prefill/`, `src/serve/`, `src/spec/`)**:
  - Backported `FITQ-128` multi-GPU offload scalar CPU trap guard (`!any_fitq_layer` + `chunk_us0_layer = 2400.0`), odd-rank Pure-EP S4 prefill fix, `VX_DFLASH2_MODEL` + `--parallel pp` embedded MTP fallback, exact `hc_q8` BF16 dense savings accounting, decoupled Hybrid suffix `tpep_stage` prefill `chunk`/`sub` (`est_tpep_ws` + `sub <= 4096` + `gch_compact_shape_ok`), Prefix-S3 Hybrid `Family 3b` + state-aware `stage_needs_cpu`, asymmetric 2-GPU PP (`K >= 2`) L1 balance, multi-GPU `vx-prefill --stages` over-reservation fix (plus PP & Hybrid `vx-prefill` dispatch), P0 L1 pipeline overlap grammar suppression (`c.grammar != nullptr`), `apply_first_token_lang_guard` policy-neutral radix logits, `strict_grammar_on_premasked`, and `allow_auto_128` for `C=16`.
- **New Automated Test Coverage & Live GPU Verification (`tests/{vision_fixture,serve_protocol_fixture}.cpp`, `tests/test_vx_pull_offline.py`)**:
  - Added `vx-vision-fixture` (`1,066` checks: image decode, SSRF guards, smart_resize, bicubic, 3D M-RoPE, synthetic mmproj ViT CPU+CUDA parity `max_diff = 3.43e-05`, OpenAI/Ollama multimodal + anti-injection + prefix-cache isolation + `logprobs` + `echo`), `vx-serve-protocol-fixture`, and `vx-pull-offline` (`12/12` Host & CUDA CTest PASS under `-DVX_WERROR=ON`, `vx gpu-kcheck --synthetic` `0 failure(s)`).
  - Verified live end-to-end on RTX 3060 12 GB WDDM with `Qwen4-35B-A3B-KO-FITQ-4.2bpw` + `mmproj-F16.gguf` (`899.3 MB`): accurate shape/color/spatial-order & English/Korean OCR via OpenAI `/v1/chat/completions` (`logprobs` + `top_logprobs`, `55.3 tok/s`), multi-turn follow-up with `mrope_delta` + parked-slot reuse (`325/359` cached, `88.1 tok/s`), real high-res benchmark chart Korean OCR via Ollama `/api/chat`, and `/v1/completions` `echo` + `logprobs`.

---

## [0.1.8] - 2026-12-12

### 8 GB WDDM / Mixed-Quant `ws_lend` Fix, Windows Direct-Pin Load, S4 cuBLAS Margin & `Qwen4-35B-A3B` Popularity Asset (#2, Fixes #1)
- **Zero-Static-Slot & Mixed-Quant `ws_carve()` / `ws_lend()` / `grow_after_capture()` (`src/offload/moe_stage_host.cuh`, `src/offload/moe_stage_numa.cuh`)**:
  - Fixed P0 bug where `ws_carve()` skipped size classes with `n_slots == 0` or `arena_bytes == 0`, which previously starved 2 of 3 expert size classes on mixed-quant GGUFs (`UD-Q4_K_XL`) or all classes on tight 8 GB WDDM GPUs; now proportionally allocates across all non-resident RAM-backed size classes (`!have[i] && host_ptr[i]`) with Pass 2 greedy tail packing.
  - Restored `prepare()`'s `uniform_prior` layer round-robin tie-breaker (`ea < eb`) in `grow_after_capture()` and `ws_lend()`, ensured `ws_lend()` tops up remaining empty lent slots in descending `p_use` order after every prefill cycle, and guarded `static_excl` (`!has_future_dynamic`) so deferred `ws_lend`/`grow` dynamic slots retain demand-landing and G2 promotions.
- **8 GB Windows WDDM Cap, Direct-Pin Chunk Loading & S4 cuBLAS Headroom (`src/gpu/engine.h`, `src/offload/moe_stage_{host,numa}.cuh`, `src/offload/engine_track.cuh`)**:
  - Raised `wddm_proc_cap_bytes()` default from `0.765` (`6.57 GB`) to `0.865` (`7.43 GB / 7,086 MiB` on 8 GiB, overridable via `VX_WDDM_CAP_FRAC` in `[0.50, 0.95]`) and lowered `wddm_post_mb` from `380 → 256 MB`.
  - Added Windows direct `<= 256 MiB` `cudaHostAllocMapped` chunk pinning (`VX_WIN_DIRECT_PIN=1` default), eliminating 2× host RAM spikes and pagefile thrashing during model load.
  - Raised single-stage `<= 18 GiB` default `grow_margin_mb` from `0.0 → 64.0 MB`, preventing multi-class arena padding from starving `tpep_pf_ops.cu`'s cuBLAS dense prefill scratch buffer (`1,324 → 1,568 tok/s` 4K, `1,308 → 1,559 tok/s` 16K on RTX 3070 8 GB).
- **Empirical `Qwen4-35B-A3B` Popularity Profile (`assets/qwen4_popularity.txt`, `src/serve/gpu_backend.cpp`, `src/spec/vx_spec_gpu.cpp`)**:
  - Added `assets/qwen4_popularity.txt` (`40L × 256E = 10,240` exact integer routing counts from 20 `sparkDash` EN + `sparkDash-KO` transcripts totaling `11,359` tokens; top-15% covers `57.6%`, top-25% covers `73.0%`), auto-resolved for `Qwen4-35B-A3B` and verified in CI install layout.
- **Verified RTX 3070 8 GB & RTX 3060 12 GB WDDM Results**:
  - RTX 3070 8 GB `UD-Q4_K_XL` (`--ctx 16384 --slots 1`, 10-prompt `sparkDash` EN+KO Best-of-3): Default `relax` ON **`39.46 → 69.62 tok/s`** (**+76.4%**), Lossless `--no-relax` `T=0.0` **`37.12 → 68.51 tok/s`** (**+84.6%**), `T=0.7` lossless **`63.63 tok/s`**, `5.5K` Post-Prefill Decode **`37.62 → 52.93 tok/s`** (**+40.7%**), true `arena_bytes == 0` (`--expert-vram-gb 0`) **`27.09 → 53.56 tok/s`** (`ws_lend` `0 → 1,317` slots / `2.75 GB`), Pure Prefill `4K/5.5K/16K/32K` **`1,568 / 1,529 / 1,559 / 1,536 tok/s`**.
  - RTX 3070 8 GB `FITQ-4.2bpw`: OOB `relax` ON **`113.98 tok/s`**, lossless `T=0.0` **`112.69 tok/s`**, `T=0.7` **`98.69 tok/s`**, WDDM `6.57 → 7.43 GB` **`91.80 → 108.86 tok/s`** (**+18.6%**).

### AmpereXceed `sm_80` / `sm_86` Release Readiness — A100 SXM4 NVLink & RTX 3060 12GB Offload Optimization
- **8-Wide AVX2 Rotated-Activation CPU Expert Lane for `FITQ_T2..T5` (`src/offload/cpu_kernels.cpp`, `tests/quant_30fmt_fixture.cpp`)**:
  - Replaced scalar 128-point FWHT fallback with once-per-chunk rotated activation (`R_128^T R_128 = I_128`) and 8-wide `__m256i` vectorized `decode_step` across all 6 `FITQ` formats (`FITQ_T2..T5`), registered in `fast_gu()` and `fast_down()`.
  - Cut RTX 3060 + Threadripper 2970WX `FITQ_T4` CPU chunk latency **`11.9×`** (`2,499.7 us → 210.9 us/row`), eliminating deadline timeouts (`0` skipped across `>1.1M` chunks) and raising CPU miss absorption to `48–52%`. Verified bit-exact `T=1 vs T=3` thread invariance (`inv=0`) and `<3e-6` relative parity across all 6 `FITQ` formats in `vx-quant-30fmt-fixture`.
- **Windows WDDM Stability, Clean Shutdown & Offload `DFlash2`/`DMTP` Auto-Tuning (`src/gpu/engine_impl.cuh`, `src/offload/{engine_track,moe_stage_numa}.cuh`, `src/serve/gpu_backend.cpp`)**:
  - Fixed Windows exit double-free crash (`0xC0000005` in `_aligned_free`) on S3-borrowed host pool pointers (`bytes == 0` guard in `host_pool_free` / `st_pool_free` + pointer reset in `unload()` / `destroy_runtime()`).
  - Enforced Windows WDDM non-paging process ceiling (`wddm_proc_cap_bytes`) + post-margin inside `grow_after_capture()`, restoring full PCIe Gen3 x16 `13.11 GB/s` bandwidth and lifting RTX 3060 4K pure prefill **`3.15×`** (`483 → 1,520.1 tok/s`, `16K pf_far 1,639.5 tok/s`) and slashing `TTFT` from `3.88 s → 214–301 ms`.
  - Unlocked automatic `DFlash2`/`DMTP` draft depth on non-all-VRAM offload GPUs (`auto_draft_nodes = min(block_size - 1, window_rows - 1)` → `7` on `R=8` 12 GB GPUs, `+62%` OOB speedup to `252.2 tok/s`), reserved `DFlash2` footprint on `<=13.5 GB` GPUs via `s3:reserve_gb`, and prevented sequential-MTP `DepthRule::default_16g()` from clipping single-pass parallel `DMTP`.
- **2× A100 SXM4 NVLink `DFlash2`/`DMTP` Fixes & Verified `sparkDash` Sweeps (`src/spec/`, `src/serve/gpu_backend.cpp`, `benchmarks/prompts/qwen4_35b/{sparkdash,sparkdash_ko}/`)**:
  - Fixed `2× NVLink` standalone `DFlash2` deadlock, auto-skipped unused `@embedded` MTP weights under standalone `VX_DFLASH2_MODEL` (saving `~0.8 GB` VRAM), and added grammar-aware `DMTP` drafting + `sparkDash` / `sparkDash-KO` benchmark prompt suites with `72/72` verified `SHA256SUMS.txt` entries.
  - Verified full `1×` & `2× A100-SXM4-80GB` (`Qwen4-35B` up to `799.8 tok/s` strict `C1`, `1,314 tok/s` `C8`, `18,952 tok/s` `16K` prefill; `Flash-Next 125.7B` up to `552.5 tok/s` `C1`, `819.6 tok/s` `C8`, `11,888 tok/s` `16K` prefill) and `RTX 3060 12GB` (`Qwen4-35B 4.2bpw` up to `252.2 tok/s` `DFlash2`, `102.4 / 100.5 tok/s` EN/KO Prose `@embedded MTP`, `219.1 tok/s` `C2`, `1,639.5 tok/s` `16K` prefill).

### Upstream Sync: `Qwen4-35B-A3B`, GGUF-Native `FITQ-128`, `DMTP-v3`, `--lang-guard` & Reproducible Prompt Suites
- **Native `Qwen4-35B-A3B` (`40L / H=2048 / 256E-K8 / d.ff=512`) & 38-Format `FITQ-128` (`FITQ_T2..T5`, types `58..63`)**:
  - Backported generalized `qwen4exp` model topology (`Qwen3.8-Flash-Next` + `Qwen4-35B-A3B`), `@embedded` MTP drafters, community third-party Qwen4 GGUF compatibility, `minja` Jinja2 `sort` filter, fragmented-VRAM `grow_after_capture()` backoff, and all 6 GGUF-native FITQ-128 Hadamard-trellis formats (`src/quant/fitq.h`, `src/kern/fitq_kernels.cuh`) across CPU reference, GPU dense GEMV, HC3 MoE, and S4 prefill.
- **Qwen4 `DMTP-v3` (`L20/24/28/32/36` `attn_mix` Taps), Prompt-Aware `--lang-guard` & `Q8_0` DFlash2/DMTP**:
  - Added Qwen4 5-layer `attn_mix` tap capture, `assets/qwen4_ko_vocab64k_ids.txt`, `d2_embed_q8_0_kernel` / `d2_dequant_q8_0_to_f16_kernel`, and `--lang-guard off|auto|force` (`VX_LANG_GUARD`) / `--ban-mask <file>` (`src/spec/lang_guard.{h,cpp}`) across target and speculative drafters.
- **Reproducible Prompt Suites & Host CI (`benchmarks/`, `.github/workflows/ci.yml`, `SECURITY.md`, `docs/{MODELS,PRECISION_MODES,CLI_AND_ENV}.md`)**:
  - Added 59 committed `.tok`/`.json` benchmark prompts with `SHA256SUMS.txt` and `eval_kl_bootstrap.py`, plus host-only GitHub Actions CI (`-DVX_CUDA=OFF -DVX_WERROR=ON`) and split precision/CLI/model documentation.

## [0.1.7] - 2026-12-05

### Security, Parser & Runtime Safety Hardening (30-Round 4-Domain Audit) & Native DMTP
- **HTTP/1.1, WebSocket, Chat Template (`minja`), Grammar (`vx_gbnf` / `vx_json_schema_to_grammar`) & Runtime Hardening**:
  - Added monotonic pre-auth header deadline (`header_read_timeout_ms`, default 10 s), RFC 9112 §6.3 zero-length body handling, pre-DOM JSON key/node caps, SSE backlog caps, `minja` cumulative work budget & depth caps, `vx_gbnf` / schema depth/rule budgets, load-time PLE/GDN/Safetensors bounds checks, `VX_WERROR=ON` CUDA warning promotion, `vx fetch-mtp` origin-scoped `HF_TOKEN` & atomic `.part` verification, and `share/licenses/<brand>/` install rules.
- **Native DMTP (`T1`-Conditioned Parallel Continuation) Drafter Support (`src/spec/dflash2_*`)**:
  - Auto-resolves `model.safetensors`, `model-00001-of-00001.safetensors`, or direct `.safetensors` paths and auto-detects `mtp_prefix_conditioner.linear_fc.weight` (`norm1`, `norm2`, `linear_fc`).
  - Added single-pass fused `M=1` Q8 GEMV + residual kernel (`d2_q8_gemv_add_kernel<4>`, `0` SMEM, `0` split-K, in-place residual add into slot 1) with clean FP16 fallback, plus CUDA-Graph `M = B - 2` (`T2..T7`) continuation drafting (`run_draft_block_dmtp_staged`).
- **Async P2P / Worker-0 Pipelining, `T1` Confidence Gate & Discrete Bucket-Aware Cutoff (`src/spec/dflash2_bridge.h`, `src/spec/dflash2_stub.cpp`, `src/spec/dflash2_cuda.cu`, `src/spec/spec_step_runtime.cuh`)**:
  - Stages Native MTP pass-0 post-norm `mixed` hidden state asynchronously via GPU-to-GPU `cudaMemcpyPeerAsync` (with automatic pinned host fallback, `VX_DMTP_P2P`) and overlaps DMTP draft execution on `Worker 0` (`kick_dmtp_async`, `VX_DMTP_EARLY_KICK`) with `ple_ahead_new`, `TreeBuilder`, and suffix matching.
  - Added `T1` confidence gate (`VX_DMTP_MIN_T1_P=0.55` / `VX_DMTP_MIN_T1_P_RELAX=0.40`) so low-confidence prose windows fall back to fast sequential Native MTP passes, discrete CUDA-Graph bucket-aware cutoff (`R ∈ {2, 4, 8, 16}`, `VX_DMTP_BUCKET_COST=1`), full-block option (`VX_DMTP_FULL=1`), and fixed `cap_dmtp` so `VX_PROSE_CAP3=1` does not truncate single-pass DMTP budgets.
- **Long-Context `max_context` Propagation Fix & Multi-Slot GPU-Batched DMTP (`N = 1..8`) (`src/spec/dflash2_{bridge.h,stub.cpp,engine.cuh,cuda.cu}`, `src/spec/spec_{env_config,step_runtime}.cuh`)**:
  - Fixed a pre-existing pipeline initialization bug where `dflash2_init_session(mf)` ran before `MultiEngine` attached `E`, silently clamping `max_ctx = 4096` and disabling DFlash2/DMTP for `pos >= 4096`; now propagates `cfg.max_context` directly (`max_ctx_hint`).
  - Added multi-slot GPU-batched DMTP (`kv_slots <= 8`, per-slot KV cache pool with automatic free-VRAM budget guard, batched T1 conditioner, block-isolated GDCC, L2-friendly batched sliding-window GQA, single-pass `N × (B-2)` 64K Q8 LM-head, parallel `N`-CTA CandidateSelector, and amortized shared-window cutoff) while preserving the `N == 1` slot-0 CUDA-Graph fast path 100% untouched. Verified bit-exact lossless `fnv1a` parity across `N = 4` concurrent requests (`256/256` tokens).
- **Phase 1C–3 DMTP Serving Optimization, S4 Tensor-Core 5-Layer Tap Prefill & Contiguity Hardening (`src/spec/dflash2_{bridge.h,stub.cpp,cuda.cu}`, `src/spec/spec_{env_config,step_runtime}.cuh`, `src/prefill/pf_engine.cuh`, `src/cli/vx_main.cpp`, `src/serve/cli.cpp`, `scripts/cx_verify.sh`)**:
  - **S4 Tensor-Core Prefill 5-Layer Tap Capture (`VX_DFLASH2_S4_PREFILL=1`)**: Captures `L5/15/25/35/45` HC-mean taps directly inside S4 chunked prefill (`d2_pf_tap` + `pf_tpep_allgather_hyper`), cutting `12K` TTFT `4.46×` (`26.25 s → 5.89 s` on 4× V100) with verified `S1 == S2` `0 mismatches` across odd prompt lengths (`257`, `513`, `2,051`, `4,099` tokens).
  - **Zero-Overhead Auto-Fallback at High Concurrency (`VX_DMTP_BATCH_MIN_CAP=4`) & `MTPHID1` Capture (`VX_DFLASH2_DUMP_MTP_HID=1`)**: Automatically bypasses D2H/ingest with zero overhead (`dmtp_multi_bypass`) during `N >= 4` / low-cap Native MTP fallback (`N=4` `498.37 tok/s`, `N=8` `551.89 tok/s` on 4× V100).
  - **Serving Contiguity & Edge-Case Hardening**: Added `dflash2::invalidate_req()` and per-slot KV contiguity tracking (`slot_kv_valid`/`slot_kv_end`) across `load_slot_local()`, `restore_prefix_checkpoint()`, `prefill_hch()`, `step_certain()`, and `N >= 2` single-slot bypass; preserved multi-slot DMTP slot 0 in `worker0` across `N=2 → N=1` transitions; separated non-chain single-request disarm from `multi_bypass`; added `vx --version`/`-V` aliases and portable `cpu_pause()`. Verified `vx bench --mode reproducible --check-invariance --cancel-after 8 --turns 2` (`0 mismatch(es)`) and ASan+UBSan (`9/9 CTest`).
  - *Experimental status*: activated automatically only when `VX_DFLASH2_MODEL` points to a DMTP checkpoint; standard Native MTP and `4+1` DFlash2 paths are completely unchanged.

### 한국어 요약 (`Unreleased` — 실험 기능 및 서빙 하드닝)
- **DMTP (`T1` 조건부 병렬 드래프터) 최적화(Phase 1C–3), S4 텐서 코어 5-레이어 탭 프리필 및 서빙 연속성 하드닝**:
  - `VX_DFLASH2_MODEL`에 DMTP 체크포인트(`mtp_prefix_conditioner.*`) 지정 시 자동 활성화되며 기존 Native MTP 및 DFlash2 경로에는 영향이 없음.
  - `M=1` 전용 퓨즈드 Q8 GEMV+Residual 커널, Pass 0 `mixed` 비동기 P2P/고정 메모리 스테이징 + `Worker 0` 조기 발사(`kick_dmtp_async`), `T1` 신뢰도 게이트(`VX_DMTP_MIN_T1_P`), 이산 버킷(`R=2/4/8/16`) 컷오프(`VX_DMTP_BUCKET_COST`), 장기 컨텍스트 `max_ctx` 전파 수정 및 멀티슬롯 배치 DMTP(`N=1..8`) 구현.
  - S4 텐서 코어 프리필 5-레이어 탭 추출(`VX_DFLASH2_S4_PREFILL=1`, `12K` TTFT `4.46×` 단축, 홀수 길이 `257/513/2,051/4,099` `0 mismatches`), `N >= 4` 무오버헤드 자동 폴백(`VX_DMTP_BATCH_MIN_CAP=4` + `dmtp_multi_bypass`), `dflash2::invalidate_req()` 기반 Radix/스냅샷 복원·`N=2→N=1` 전환 KV 연속성 보호(`--mode reproducible --check-invariance` `0 mismatch(es)`, ASan+UBSan `9/9 CTest`) 반영.

---

## [0.1.6] - 2026-12-01

### Generalized Hybrid / Multi-Group `StageGroup` S4 Prefill, `TP+EP`/`Hybrid` Radix Prefix Cache, Multi-Island NVLink Planner & `1.5–16 bpw` Kernel Backport
- **Generalized Hybrid / Multi-Group `StageGroup` Tensor Core S4 Chunked Prefill (`src/prefill/pf_engine.cuh`, `src/prefill/engine_track.cuh`, `src/spec/prefill_bridge.h`, `src/spec/spec_step_runtime.cuh`, `src/multi/multi_engine.{h,cpp}`, `src/multi/split_plan.cpp`)**:
  - Enabled full Tensor Core S4 chunked prefill across arbitrary ordered `StageGroup` chains (`1PP + TP-4`, `Dual TP-2 -> TP-2`, `Dual TP-4 -> TP-4`, `1PP + Dual TP-2 -> TP-2`, `TP-4 -> 1PP`) via `run_hch_prefill_hybrid()` and multi-rank `PfPipe::Stage` (`in_done_ranks` / `in_rec_ranks`, `pp_rank`, `pp_is_sender`, `balanced_passes`).
  - Uses double-buffered NUMA-local pinned host staging (`pipe.host_link = true`, zero cross-group P2P DMA, strict `AMD-Vi`/`VT-d` IOMMU safe) for inter-group 1-to-W broadcast while preserving per-group NVLink P2P or Host-L3 `PfTpEp` AllReduce (`MultiEngine::group_tp_ep_host_link()`), synchronized terminal multi-rank `VX_S4_MTP_BATCH`, and non-terminal `TP+EP` head/workspace guards.
  - Preserves **zero deferred S4 reservation** (`prefill_workspace_bytes = 0`, `ws_lend` disabled at load) on Hybrid prefix `PP` stages and `TP+EP` ranks so **100% decode expert VRAM residency (`0` misses)** stays intact, lazily sizing S4 workspaces within live free VRAM with automatic `PfWorkspaceOom` fallback down to `chunk = 128`.
- **Copy-on-Write Radix Prefix Cache & Multi-Rank Snapshots on `TP+EP` and `Hybrid` (`src/serve/gpu_backend.cpp`, `src/spec/spec_step_runtime.cuh`)**:
  - Unlocked CoW Paged KV + Radix Prefix Cache + GDN/MTP prefix checkpoints (`info_.radix_cache` & `info_.snapshots`) across both pure `TP+EP` and `Hybrid` modes (`paged_ckpt_ok = se_->paged_kv_enabled()`).
  - Fixed `restore_prefix_checkpoint()` to restore `n_mtp` & `pend` across all `m_tp_active` terminal `TP+EP` ranks (with explicit `cudaStreamSynchronize(stg->E->st)` after `install_request_kv_pages`), and fixed `slot_regions()` / `mtp_regions()` to index `d_pend` by `pend_stride()` instead of `Rm + 1` for safe multi-slot serving when `pend_cap > Rm + 1`.
- **Multi-Island NVLink + Mixed-PCIe Topology Planner, Multi-Group `TP+EP` Chaining & NVLink-Aware DP Replicas (`src/probe/probe_cuda.cu`, `src/multi/`, `src/spec/`, `src/serve/`)**:
  - Queries per-GPU active NVLink remote PCI bus IDs via runtime `nvmlDeviceGetNvLinkRemotePciInfo_v2` (with legacy fallback) and evaluates `PairTopo::NvLink` after `measure_p2p_pair_bandwidth()` (with corrected `4.0 * bytes` bidirectional byte accounting), requiring direct NVLink remote-PCI match or sustained NVLink P2P bandwidth (`>= 40 GB/s` bi-dir or `>= 28 GB/s` uni-dir) so disjoint NVLink islands are never misclassified across PCIe.
  - Generalized `ParallelMode::Hybrid` to arbitrary ordered `StageGroup` sequences (`PP` size `1` and `TP+EP` size `W ∈ {2, 4, 8}` in any order) with dedicated per-group `TpLaunchPool`s, non-terminal `TP+EP` `s7` forward handoff, group-level L1 wavefront (`VX_L1_PW`) overlap, explicit `--parallel hybrid --split CUTS@G0+G1+...` CLI syntax (e.g., `--split 24@4+4`, `--split 27@2+2`, `--split 10,29@1+2+2`), exact CPU-side `PlanIn::spec_measure_tp_fn` S2 sizing (`PASS 33.7`), and `K = 8` dense TP sharding parity (`hc_count = 4`).
  - Extracts maximal NVLink cliques (`find_nvlink_islands`) over the full GPU pool before subset truncation, evaluates Single-Clique `TP+EP`, Multi-Island `Dual TP+EP`, Clique-Aware `Hybrid`, `PP + Dual TP+EP`, and `PP` under calibrated headroom (`0 / 60` suboptimal full-VRAM `PP` fallbacks across 60 simulated topologies), and preserves NVLink islands intact under `--replicas N` via `group_dp_replicas_by_topology()`.
- **Full Precision-Spectrum (`1.5–16 bpw`) Host AVX2 & Dense GPU Kernels + Multi-Stage Offload Margin (`src/offload/`, `src/kern/dense_expert.cuh`)**:
  - Replaced scalar `quant::dequant_row` fallback in `gu_rows_t` with bit-exact inline AVX2 decoders `dec_q4k`, `dec_q5k`, and `dec_q6k` (`0.000e+00` max abs; EPYC single-core speedups `7.46×` / `5.48×` / `11.96×`).
  - Added `DN4<T_BF16>` and `DN4<T_F16>` (`GB=256, AL=4, NC=17`, `44.16 KB` SMEM `< 48 KB`) to v4 `expert_down4_kernel`.
  - Raised post-capture multi-stage `s3:grow` VRAM reserve from `96 / 32 MB` to `192 / 128 MB`, preventing `check_link()` `probe_alloc` OOM failures on tight high-bit multi-GPU offload pipelines.
- **Verification (`tests/plan_fixture.cpp` `PASS 33.1–33.8`)**:
  - Host-only (`-DVX_CUDA=OFF -DVX_WERROR=ON`) and CUDA (`-DVX_WERROR=ON`) builds pass with `0` warnings, `CTest 9/9 PASS`, and `vx sim` (`21/21` rigs, `0` violations).
  - Live `6× Tesla V100` (`sm_70`, `2 PIX x8 + 4 NV2`, `1,053 MHz`) validation via **VoltaXceed v0.1.6**: `Dual TP-2 -> TP-2` (`NL3-CNY256`) 4K Hybrid S4 prefill **`2,516.4 tok/s`** (`0` misses, **`25.4×`** vs S1) + decode **`231.85 tok/s`** (`0 mismatches`); `vx serve` `N=4` SSE + Radix Prefix Cache + mid-stream abort recovery verified on `TP+EP-4` (`7.059 s -> 1.430 s`, **`4.94×`**, `errors: 0`) and `Hybrid 1PP+TP-4` (`9.919 s -> 1.656 s`, **`5.99×`**, `errors: 0`).

### 한국어 요약 (`v0.1.6`)
- **일반화 `Hybrid` / 멀티-그룹 `StageGroup` 텐서 코어 S4 청크드 프리필**: `1PP + TP-4`, `Dual TP-2 -> TP-2`, `Dual TP-4 -> TP-4`, `1PP + Dual TP-2 -> TP-2`, `TP-4 -> 1PP` 등 임의 순서 `StageGroup` 체인에서 풀 S4 프리필(`run_hch_prefill_hybrid`), 그룹 간 이중 버퍼 NUMA 고정 호스트 브로드캐스트(엄격 IOMMU 호환), 그룹별 NVLink/Host-L3 `PfTpEp`, 다중 랭크 종단 `VX_S4_MTP_BATCH`, 지연 S4 예약 `0`바이트(디코드 전문가 `100%` VRAM 상주 보존, 실시간 여유 VRAM 산정 및 `chunk = 128` 자동 폴백) 구현.
- **`TP+EP` 및 `Hybrid` CoW Radix Prefix Cache · 다중 랭크 스냅샷 활성화**: `gpu_backend.cpp`의 `TP+EP`/`Hybrid` Radix Prefix Cache·스냅샷 차단 해제, `restore_prefix_checkpoint()`의 모든 종단 랭크 `n_mtp`/`pend` 동기 복원 및 `slot_regions()`/`mtp_regions()`의 `pend_stride()` 오프셋 통일.
- **다중 NVLink 아일랜드 + 혼합 PCIe 프로브·클리크 플래너·멀티-그룹 `TP+EP` 체이닝·NVLink 보존 DP 분할**: `probe_cuda.cu` NVML 원격 PCI 버스 ID 조회(`nvmlDeviceGetNvLinkRemotePciInfo_v2`) 및 양방향 P2P 바이트 계산(`4.0 * bytes`) 수정, 최대 NVLink 클리크 추출(`find_nvlink_islands`)과 통합 후보 점수화, 정확한 CPU `PlanIn::spec_measure_tp_fn` S2 실측(`PASS 33.7`), `K = 8` 밀집 `TP` 샤딩 조건 통일, `--parallel hybrid --split CUTS@G0+G1+...` CLI 문법 및 `--replicas N` NVLink 아일랜드 보존 분할(`group_dp_replicas_by_topology`) 백포트.
- **전 비트폭(`1.5–16 bpw`) 호스트 AVX2·밀집 GPU 커널 및 멀티-스테이지 오프로드 마진 개선**: bit-exact inline AVX2 `dec_q4k`/`dec_q5k`/`dec_q6k`(`7.46×`/`5.48×`/`11.96×`), `DN4<T_BF16>`/`DN4<T_F16>`, 멀티-스테이지 `s3:grow` 여유 마진 `192/128 MB` 상향 반영.
- **검증 통과**: 호스트(`-DVX_CUDA=OFF`) 및 CUDA `-DVX_WERROR=ON` 경고 `0`건, **`CTest 9/9 PASS`**(`PASS 33.1–33.8`), `vx sim` `0` 위반 및 실기 `6× V100` (`VoltaXceed v0.1.6`) `Dual TP-2 -> TP-2` 4K S4 **`2,516.4 tok/s`** · `vx serve` `N=4` Radix 캐시 `TP+EP-4` **`4.94×`** / `Hybrid 1PP+TP-4` **`5.99×`** 가속 및 중도 중단 복구(`errors: 0`) 확인.

---

## [0.1.2] - 2026-11-30

### Speculative Decoding (`DFlash2` Hybrid Fix) & Companion Model Benchmarks
- **DFlash2 Worker NUMA Affinity Fix (`src/spec/dflash2_cuda.cu`)**:
  - Updated `pin_thread_to_device_numa()` to parse the full PCIe `local_cpulist` range mask (e.g. `24-31,88-95`) instead of pinning solely to the node's first core (`std::atoi`), preventing single-core RT IRQ threads (such as PCIe `aerdrv`) from starving the DFlash2 background worker (`avg_main_commit_ms` `125.9 ms -> 0.010 ms`).
  - Enabled `nonblock_handoff = false` by default in single-auxiliary-GPU (`4+1`, `draft_device2 < 0`) hybrid mode unless `VX_DFLASH2_NONBLOCK` is explicitly overridden, eliminating `d=2` poll misses (`+8.5 tok/s` out-of-the-box).
- **Verified Base & Uncensored `NL3-CNY256` + Universal `mtp.vxd` + `vx-p6-ko-dflash2-gen3` Benchmarks (`VoltaXceed README.md`)**:
  - Documented verified `4× V100-SXM2 NVLink @ 1,053 MHz` (`#120` 12-prompt `512t`, `relax 0.30`, `0 mismatches`) results: **Base `295.50 -> 318.64 tok/s`** (`2.78×`, Korean avg `290.7`), **Uncensored `297.48 -> 315.47 tok/s`** (`2.74×`, Korean avg `288.0`).

### 한국어 요약 (`v0.1.2`)
- **`dflash2_cuda.cu` 워커 NUMA 전체 코어 마스크 패치 및 `4+1` `nonblock_handoff` 자동 기본값 적용**: 단일 코어 IRQ 기아 스톨(`125.9 ms -> 0.010 ms`)을 근본 해결하고 무플래그 `4+1` 하이브리드에서 **Base `318.64 tok/s` · Uncensored `315.47 tok/s`** (`0 mismatches`) 달성.
- **Base/Uncensored `NL3-CNY256` · 공용 `mtp.vxd` · 자체 제작 `vx-p6-ko-dflash2-gen3` 실측 표와 드래프터 목적 안내를 `VoltaXceed README.md`에 반영**.

---

## [0.1.1] - 2026-11-30

### Core Engine & Multi-GPU Serving (`CUDAXceed`)
- **Async 2-Lane `PP` Concurrent Serving (`VX_PP_LANES`, zero-flag auto-probed)**:
  - Enabled `max_lanes() == 2` (`decode_launch` / `decode_wait` with disjoint scratch slots) across `SpecEngine`, `GpuBackend`, and `Scheduler`, overlapping `Stage 0..N-2` and drafter execution behind `Stage N-1` in multi-GPU Pipeline Parallelism (`PP`) serving (`N >= 2`).
  - Automatic 1-lane / 2-lane prober prevents host-CPU contention regressions on NUMA-constrained offload topologies while unlocking large `N=2..8` speedups (`+19%` to `+71%`) with unchanged `TTFT`.
- **Variable-bpw Tightest-Stage `PP` Prefill & OOM Guard**:
  - Raised `pc_avs` safety reserve (`0.35 GB` for multi-request/PP), raised `ws_lend` all-VRAM reserve tail (`240 MB`), capped `Prefiller` workspace allocation via live `cudaMemGetInfo` (`cur_free - 144 MiB`) to eliminate `check_link` `probe_alloc` OOMs, and allowed `sub = 512` on tight static-VRAM `PP` stages to unlock `chunk 4096+` (`3.99×` 32K prefill recovery on `3×16 GB` `IQ3_XXS`).
- **Single-GPU & `PP` Prefill Acceleration & Full-VRAM `PP` `KV-BUDGET`**:
  - Enabled runtime `libcublas` dense prefill GEMM on single-GPU and `PP` paths, vectorized `L4` staging, balanced prefill chunk pass splitting, fixed asymmetric `PP` `KV-BUDGET` residency sizing, and enabled `100% VRAM` batch-MTP scheduling.
- **Exception Safety & Exact-Mode Speculative Compatibility**:
  - Added RAII `cudaStreamEndCapture` unwind guards to all CUDA graph capture sites in `spec_drafter_kernels.cuh` and `dflash2_engine.cuh` so fallback paths never inherit a stream stuck in capture mode.
  - Fixed `enqueue_mtp()` in `--mode exact` / `--mode reproducible` to dispatch `S1` drafter experts directly without falsely rejecting `IQ4_NL` drafter weights.
- **Brand, Install & Hygiene Unification**:
  - Propagated `CX_BRAND_NAME` / `CX_BRAND_SLUG` consistently across `vx --help`, `vx probe`, `vx plan --notice`, `vx serve`, `/v1/models` (`owned_by`), `/api/version`, CMake diagnostics, and `cmake --install` (`share/${CX_BRAND_SLUG}/` with `share/voltaxceed/` lookup fallback).
  - Normalized repository line endings to LF and stripped UTF-8 BOM from `src/prefill/tpep_pf_ops.cu`.

### Volta `sm_70` Verified 9-Topology Roofline Milestones (`VoltaXceed`)
- **`16+16+32 GB` Pure-PCIe `PP-3` (`NL3-CNY256`, stock `877.5 MHz`)**: `N=8` concurrent serving **`192.4 → 329.7 tok/s` (`+71.4%`, forced 2L `334.7 tok/s`, `TTFT 704 ms`)**; 32K `pf_hi` **`2,667 tok/s` (`+63.0%`)**.
- **`2×16 GB` Pure-PCIe `PP-2`**: `N=4 172.4 (+68.3%)` / `N=8 160.1 (+42.2%)`, overtaking `1×32 GB` (`135.3`) across every workload.
- **`3×16 GB` NVLink `PP-3` (`IQ3_XXS`)**: 32K `pf_hi` **`764 → 3,052 tok/s` (`3.99×`)**; `vx-serve 8×8192` OOM resolved (`N=4 209.9`, `N=8 187.5`, forced 2L `200.0 tok/s`).
- **`4×16 GB` NVLink `TP-4+EP-4`**: 32K `pf_hi` **`5,437 tok/s`** (`IQ3_XXS` `5,611 tok/s`), `N=8` **`527.8 tok/s`** (`TTFT 324 ms`).

### 한국어 요약 (`v0.1.1`)
- **무플래그 비동기 2-레인 `PP` 동시 서빙 (`VX_PP_LANES`)**, **가변 비트폭 최밀 스테이지 `PP` 프리필·OOM 가드**, **단일/`PP` `cuBLAS`·L4 벡터화·균등 패스 프리필**, **CUDA 그래프 캡처 RAII 예외 안전성 및 `--mode exact` MTP 호환 수정**, **전역 브랜드(`CUDAXceed`/`VoltaXceed`) 통일 및 LF/BOM 위생 정리** 완료.

---

## [0.1.0] - 2026-11-29

First public release of **CUDAXceed** (`sm_61`–`sm_121a` portable upstream base) and **VoltaXceed** (`sm_70` Tesla V100-SXM2 / V100-PCIe architecture pack).

### Core Engine & Multi-GPU Parallelism (`CUDAXceed`)
- **Zero-Flag Auto Parallelism (`--stages auto`)**: Automatically discovers local GPUs, probes P2P/PCIe/NVLink bandwidth, and chooses the optimal topology:
  - Full-VRAM 4× NVLink 2.0 or Pure-PCIe rigs: auto-selects **TP-4 + EP-4** (toggleable via `VX_AUTO_TP_EP=0` or `--parallel pp|tp_ep|hybrid`).
  - Asymmetric / offload / mixed-capacity rigs (e.g., `16+16+32 GB` non-NVLink): auto-selects latency-optimal **Pipeline Parallelism (`PP`)** with balanced per-card headroom (`0` violations across `1,200` asymmetric 2-card DP checks and `10,500` ledger cells in `vx sim`).
- **NVLink & Pure-PCIe Host-L3 `TP+EP` AllReduce**:
  - Multi-SM Zero-Bounce Host-L3 AllReduce (`VX_TP_HOST_FP16`, lock-free `host_flag` barriers, zero PCIe P2P DMA so strict `AMD-Vi` / Intel `VT-d` IOMMU hosts run cleanly with `0` IOMMU faults).
  - NVLink 2.0 4× direct P2P fused AllReduce + batched `Q/K/V` / `Gate/Up` GEMMs.
- **64K Long-Context Chunked Prefill**: Verified up to `65,561` tokens (`ctx=67584`, `2,904.6 tok/s` on 4× V100-SXM2-16GB) with zero OOM and `PfPipeSetupGuard` RAII resource safety.
- **3-Tier Offloading & Speculative Decoding**: VRAM / pinned Host RAM / SSD `ExpertTier` with waterfill scheduling, `DFlash2` / `MTP` speculative decoding (`--drafter`), and 30+ GGUF quantization formats including `NL3`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `Q4_K`, `Q8_0`, `BF16`, `FP16`.
- **OpenAI & Ollama-Compatible HTTP Server (`vx serve`) & Control CLI (`vx ctl`)**:
  - Continuous batching, SSE streaming, structured JSON grammar (`json_object`), reasoning/thinking toggles, `/api/tags`, `/api/generate`, `/api/chat`, `/api/version`.
  - Loopback security hardening: `Host` DNS-rebinding protection (`403`), browser `Origin` CSRF guard (`403`), `POST Content-Type` check (`415`), `--api-key` bearer auth (`401`), and `--cors-allow-origin`.
- **Portability & Release Hygiene**:
  - Portable `libcublas` resolution (`VX_CUBLAS_LIB` → `dlopen` via `LD_LIBRARY_PATH` / ELF `RUNPATH` / `ld.so.cache` → `CUDA_HOME`/`CUDA_PATH`/`CUDAToolkit_ROOT` → `/usr/local/cuda/lib64` → `dladdr(&cudaGetDevice)`), relocatable `cmake --install` (embedding CUDA Toolkit `RUNPATH`), Win32 MSVC guards (`LoadLibraryA`/`GetProcAddress`, `CX_ENABLE_DFLASH2 AND NOT WIN32`), and unified `PROJECT_VERSION` + per-fork branding in `vx version` and `/api/version`.
  - Zero-conflict architecture fork layout (`cmake/fork_default.cmake`, `src/arch/<pack>/`, `profiles/<pack>/`).

### Volta `sm_70` Architecture Pack (`VoltaXceed`)
- Hand-tuned Volta `mma.m8n8k4` FP16 Tensor Core kernels (`hc_tc_volta.cuh`, `l1x_tc2_volta.cuh`, `arch_pf_gemm_hook.cuh`, `arch_tc2_table.cuh`) with zero C++ compiler warnings under `-DVX_WERROR=ON` (`-Werror` / `/WX`) and zero `nvcc` warnings/remarks.
- Verified roofline performance on 4× Tesla V100-SXM2-16GB (NVLink 2.0 & Pure-PCIe Host-L3) and 3× non-NVLink V100 (`16+16+32 GB`, strict `AMD-Vi` IOMMU), plus `vx gpu-kcheck` (`0 failure(s)`) on both `V100-SXM2-16GB` and `V100-PCIE-32GB`.

### Verification Summary
- `-DVX_WERROR=ON` clean build (`0` C++ warnings under `-Werror` / `/WX`, `0` `nvcc` warnings/remarks); CPU-only `-DVX_CUDA=OFF` (`CTest 9/9`); cross-arch `sm_80 + sm_86` clean compile.
- `vx sim` full suite (`RC=0`): `21` representative rigs (`0` failures), `1,200` asymmetric 2-card DP (`0` violations), `150` S2 (`0` violations), `10,500` ledger/APU cells (`0` violations).
- `ASan + UBSan` (`0` ASan / `0` UBSan errors across all 9 tests).
- `--mode reproducible --check-invariance` (`N=1,2,4`): `0` mismatches on both NVLink 4× and Pure-PCIe 4×.

---

### 한국어 요약 (`v0.1.0`)
- **CUDAXceed** (이식 가능한 범용 CUDA 코어) 및 **VoltaXceed** (NVIDIA Volta `sm_70` 전용 최적화 포크) 최초 정식 릴리스.
- **제로-플래그 `--stages auto`**: NVLink 4× / Pure-PCIe 4× 풀-VRAM 환경은 `TP+EP` 자동 선택, 비대칭(`16+16+32 GB`)·오프로드 환경은 균형 헤드룸 `PP` 자동 선택.
- **Host-L3 Zero-Bounce Pure-PCIe AllReduce**: PCIe P2P DMA 없이 동작하여 엄격한 `AMD-Vi` / `VT-d` IOMMU 환경에서도 `IOMMU=0 / Xid=0`으로 안정 구동.
- **64K 롱컨텍스트 프리필**, **OpenAI·Ollama 호환 `vx serve` + 루프백 보안(DNS 리바인딩/CSRF/Bearer 인증)**, **C++ 경고 0건(`-DVX_WERROR=ON`, `-Werror` / `/WX`) 및 `nvcc` 경고·remark 0건**, **`vx sim` 위반 0건**, **`CTest 9/9`**, **`vx gpu-kcheck` 실패 0건**, **`reproducible` 배치 불변성 불일치 0건** 검증 완료.
