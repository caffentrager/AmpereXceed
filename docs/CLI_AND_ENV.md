# Build Instructions, CLI Reference & Environment Variables

---

## 1. Build Instructions (Linux `x86_64` · Ampere `sm_80` + `sm_86` · CUDA 12.9 / 13.x)

### Prerequisites
- **CMake**: `>= 3.24` (`Ninja` recommended: `-G Ninja`)
- **CUDA Toolkit**: **CUDA 12.9** or **CUDA 13.x** (static `cudart`, zero compile-time cuBLAS/cuDNN/CUTLASS link dependencies; optional runtime `dlopen` of `libcublas` via `VX_CUBLAS_LIB`).
- **C++20 Host Compiler**: `GCC >= 13` (`GCC 13–14` for CUDA 12.9; `GCC 13–15+` for CUDA 13.2+) or `Clang >= 17`.

### Default AmpereXceed `sm_80 + sm_86` Release Build
`cmake/fork_default.cmake` sets `CX_ARCH_PACK=ampere` and `CX_CUDA_ARCH="80-real;86-real"` (native SASS for A100 40/80 GB, Fully-Unlocked CMP 170HX 64/80 GB, and Consumer/Workstation RTX 30-Series / A40 / A6000):

```bash
cmake -S . -B build-ampere -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-ampere -j
# Optional install (<prefix>/bin and <prefix>/share/amperexceed)
cmake --install build-ampere --prefix /opt/amperexceed
```

### GA100-Only Cloud Build (`sm_80` Only)
```bash
cmake -S . -B build-sm80 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_CUDA_ARCH=80-real -DVX_WERROR=ON
cmake --build build-sm80 -j
```

### Host-Only Build Without CUDA (`-DVX_CUDA=OFF`)
```bash
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure
./build-host/vx sim
```

---

## 2. CLI Command Reference

| Command | Description & Example |
|---|---|
| **`vx probe`** | Probes GPUs, VRAM, NUMA/CPU topology, host RAM & PCIe/HBM bandwidth, and P2P/NVLink topology.<br>`./build/vx probe [--remeasure] [--no-mem] [--no-link] [--json probe.json]` |
| **`vx plan`** | Computes the 3-tier memory ledger (`V`/`VR`/`VRS`), expert residency, hit rate, and startup notice for local or hypothetical hardware.<br>`./build/vx plan <model.gguf> [--ctx 8192] [--slots 8] [--kv f16\|k32\|f32\|i8\|q4] [--notice]`<br>`./build/vx plan <model.gguf> --cards 64 --ram 64 --ctx 8192` |
| **`vx sim`** | Runs the deterministic planner & budget invariant suite (`CUDA` and `-DVX_CUDA=OFF`).<br>`./build/vx sim` |
| **`vx chat`** | Interactive terminal chat directly on GPU(s) or attached to a running `vx serve` daemon (supports `--mmproj`, `--vision-max-tokens`, `--image`, and interactive `/image <path>`).<br>`./build/vx chat <model.gguf> [--mmproj mmproj-F16.gguf] [--vision-max-tokens 1024] [--image photo.png] [--drafter mtp.vxd\|@embedded] [--stages auto] [--lang-guard auto] [--no-relax] [--max-tokens 1024] [--no-think]`<br>`./build/vx chat --url http://127.0.0.1:8080/v1 [--image photo.png]` |
| **`vx serve`** | Starts the OpenAI, Anthropic, and Ollama-compatible HTTP server (`/v1/chat/completions` incl. `image_url`, streaming `tool_calls`, `logprobs`/`top_logprobs`; `/v1/completions` incl. `echo` & `logprobs`; `/v1/messages` & `/v1/messages/count_tokens` incl. SSE, `thinking`, `tool_use`/`tool_result`, Vision; `/api/chat` & `/api/generate` incl. `images`; `/api/ps`, `/api/show`, `/metrics`, `/health`, `/v1/status`).<br>`./build/vx serve <model.gguf> [--mmproj mmproj-F16.gguf] [--vision-max-tokens 1024] [--drafter mtp.vxd\|@embedded] [--lang-guard auto] [--ko-en-penalty on] [--host 127.0.0.1] [--port 8080] [--api-key SECRET] [--stages auto] [--ctx 8192]` |
| **`vx bench`** | Runs multi-request serving benchmarks (`--no-relax` for strict lossless greedy; `--backend mock` for GPU-free tests).<br>`./build/vx bench <model.gguf> [--drafter mtp.vxd\|@embedded] --set prompts.json [--n 1,2,4,8] [--max-tokens 128] [--no-relax]` |
| **`vx run`** | Low-level token-ID runner (ASCII comma-separated `.tok` files), reference KL evaluation (`--kl-ref`), and batch-invariance testing.<br>`./build/vx run <model.gguf> --prompts p1.tok [--gen 64] [--bench 128] [--check-invariance]` |
| **`vx gpu-kcheck`** | Verifies dequantization, all 7 KV modes (`f16`, `k32`, `f32`, `k16v8`, `i8`, `k8v4`, `q4` + QJL), GDN, router sync, GEMV/MoE accuracy across all 38 `qwen4exp` formats, and native Ampere Mistral 5 FITQ-128 / WY `m16n8k16` GDP / `Q8_0` LM-head / `BF16` cuBLAS / DSA top-k kernels (`--synthetic` or model GGUF).<br>`./build/vx gpu-kcheck [--synthetic \| <model.gguf>] [--device 0] [--rows 64] [--timing]` |
| **`vx stage-plan`** / **`vx stage-trial`** | Inspects or benchmarks multi-GPU pipeline layer-split candidates.<br>`./build/vx stage-plan <model.gguf> (--cards 0,1 \| --what-if 16x8,32x8)` |
| **`vx inspect`** | Validates GGUF shard layout, tensor bindings, layer pattern, byte breakdown, or standalone `mmproj-*.gguf` ViT architecture.<br>`./build/vx inspect <model.gguf\|mmproj.gguf> [--json inspect.json]` |
| **`vx ctl`** | Controls a running `vx serve` daemon (`status`, `sleep`, `wake`, `cancel <id>`, `swap <model.gguf>`, `lora [NAME SCALE]`).<br>`./build/vx ctl swap new_model.gguf [--kv k16v8] [--url http://127.0.0.1:8080]` |
| **`vx pull`** | Pulls curated Hugging Face presets (`--list`, including `qwen4-4.2bpw`, `qwen4-dflash2-b16`, `qwen4-dmtp-b16`, `flash-4.2bpw`, `flash-dflash2`, `flash-dmtp-b16`) or arbitrary `owner/repo` repositories with resumable SHA-256 verification.<br>`./build/vx pull --list`<br>`./build/vx pull qwen4-4.2bpw --dir ./models/qwen4` |
| **`vx env`** | Lists all supported public `VX_*` environment variables, defaults, categories, and active values (redacting `VX_API_KEY`).<br>`./build/vx env [--json -]` |
| **`vx fetch-mtp`** | Downloads the 31 BF16 MTP drafter tensors (`~5.21 GB`, SHA-256 verified) for `vx-spec convert`.<br>`./build/vx fetch-mtp ./mtp_raw [--yes] [--conns 4]` |

### HTTP Loopback Security (`403` / `415`)
When bound to `127.0.0.1` without `--api-key`, `vx serve` rejects non-loopback `Host` headers (`403`), cross-origin browser `Origin` headers (`403`), and non-JSON `POST` `Content-Type` headers (`415`) to block DNS rebinding and CSRF. Behind Docker UIs (e.g., Open WebUI) or reverse proxies, pass `--api-key <secret>` (or `VX_API_KEY`); for browser apps, also set `--cors-allow-origin <origin>`.

---

## 3. Key CLI Flags

- **`--stages auto`** (or `--stages 0,1,...`, `--split auto|B1,B2,...|CUTS@G0+G1+...`, `--parallel auto|pp|tp_ep|hybrid`, `--stage-link auto|p2p|host`, `--replicas auto|N`): plans single-GPU offloading, full-VRAM `TP+EP` (NVLink or Pure-PCIe Host-L3), `Dual TP+EP` / `Auto-Hybrid` chains, headroom-aware `PP` (with 2-lane concurrent serving), or DP replicas.
- **`--kv f16|k32|f32|k16v8|i8|k8v4|q4|auto`**: runtime KV cache precision (`f16` default in surplus/reproducible runs; `f32` enforced in `--mode exact`; explicit `--kv k16v8` [asymmetric FP16 K + Int8 V, `-23%` KV] requires `--mode default --opt-in kv_k16v8`, `--kv i8` requires `--mode default --opt-in kv_int8`, `--kv k8v4` [asymmetric Int8 K + NVFP4 V, `-57%` KV] requires `--mode default --opt-in kv_k8v4`, and `--kv q4` [NVFP4 + 256-pt Hadamard + TurboQuant 1-bit QJL] requires `--mode default --opt-in kv_q4`; when unset/`auto` in non-reproducible `--mode default`, `VX_AUTO_VRAM_PLAN=1` may dynamically step down `f16 -> i8 -> q4` under VRAM pressure across `vx plan`, `vx plan --notice`, `vx serve`, and `vx bench` — pin `--kv f16` to lock KV precision only, pass `--disable kv_int8,kv_q4,dense_rq,head_rq` / `--disable all` to block automatic lossy KV and weight requantization, or set `VX_AUTO_VRAM_PLAN=0` to disable all dynamic planner rungs).
- **`--prefix-cache-dir <dir>`**, **`--prefix-cache-ram <MB>`**, **`--prefix-cache-max-gb <GB>`**: enables `HiCache` L2 Host RAM demotion (auto default when Radix cache is enabled; `0` disables) and L3 NVMe persistent prefix cache (`*.vxp`, default max `16 GB` with LRU eviction and startup index warming across cold server restarts).
- **`--lora <adapter.gguf>[:scale]`**: loads one or more standard GGUF LoRA adapters (repeatable or comma-separated; dynamically scalable at runtime via `GET/POST /v1/lora` or `vx ctl lora`).
- **`--no-async-overlap`**: disables the single-GPU async CPU detokenize/SSE delivery overlap worker (`VX_ASYNC_OVERLAP=0`).
- **`--api-key <key>`** & **`--cors-allow-origin <origin>`**: Bearer/API-key auth and CORS origin allowlist.
- **`--expert-ram-gb <GB>`** & **`--expert-vram-gb <GB>`**: caps pinned host RAM pool or GPU VRAM expert cache (`-1` = auto).
- **`--max-context <tokens>`** (or `--ctx <tokens>`): per-slot max context (`VX_AUTO_MAX_CONTEXT=1` clamps automatically to VRAM).
- **`--mode exact|lossless|reproducible|default|fast`** (`VX_MODE`), **`--no-relax`**, **`--relax R`**, **`--route-tau F`**, **`--pf-far-topk N`**, **`--pf-far-near N`**, **`--pf-lastdead 0|1`**, **`--disable <name>`**, **`--opt-in <feature>`**: controls precision presets and individual lossy levers (see [PRECISION_MODES.md](PRECISION_MODES.md)).
- **`--temperature T`** (`0.7`), **`--top-p P`** (`0.95`), **`--top-k K`** (`20`), **`--min-p M`** (`0.05`), **`--top-nsigma N`** (`0`), **`--xtc-probability P`** (`0`), **`--xtc-threshold T`** (`0.1`), **`--repeat-penalty R`** (`1.0`), **`--dry-multiplier M`** (`0.0`): server-level default sampling parameters for `vx serve` / `vx chat` when HTTP requests omit them (`top_nsigma` applies a pre-temperature `max_z - n·σ` statistical tail cutoff; `xtc` applies an exact closed-form marginal distribution for lossless speculative sampling; `dry-multiplier` curbs phrase loops without breaking Korean particles; all 100% overridable per request or via CLI).
- **`--lang-guard off|auto|force|auto-en|force-en|auto-latin|force-latin|auto-ko-only|force-ko-only`**, **`--lang-profile ko-en|en|latin|ko`**, & **`--ban-mask <file>`**: prompt-aware script guard applied consistently across target and speculative drafter heads (`ko-en` default keeps Korean + English/Latin + code/math/emoji while banning CJK/Kana/Cyrillic/Arabic/Thai/Indic/Hebrew/Vietnamese; `en` keeps strict English/ASCII/code/math and bans Hangul/accented Latin; `latin` keeps European Latin + English; `ko` keeps pure Korean Hangul + digits/punct/emoji and ignores `<|im_start|>` role headers in `auto` mode). Pasted CJK fullwidth punctuation stays banned in output without disarming `auto`; `auto` passes JSON/GBNF structured requests through untouched. Selecting `en`/`latin` (or placing `vocab64k_en.txt` inside a drafter directory) also automatically prefers the pure-English 64K draft vocabularies (`assets/qwen4_en_vocab64k_ids.txt` / `assets/qwen38fn_en_vocab64k_ids.txt`).
- **`--ko-en-penalty off|on|<0..10>|force[:<val>]`** (default `off`, `VX_KO_EN_PENALTY`, per-request `"vx_ko_en_penalty"`): opt-in soft logit penalty (`1.5` default) on generic lowercase/Title-case Latin prose words applied **strictly to Korean conversation turns** across target, Native MTP, and DFlash2/DMTP heads (automatically disabled on English/non-Korean turns, coding/JSON/translation prompts, tool calls, and grammar requests; preserves ALL-CAPS acronyms, camelCase brands, and SI units).
- **`--track-opt s3:...`**: offloading policy options (e.g., `s3:auto_policy=2;cpus=0-7;policy=waterfill`).

---

## 4. Public Environment Variables

| Variable | Default | Description |
|---|---|---|
| **`VX_MODE`** | `default` | Default runtime precision/acceleration mode preset (`default\|exact\|lossless\|reproducible\|fast`) when `--mode` is omitted. |
| **`VX_DEFAULT_RELAX`** | `0` | Enables greedy relaxed acceptance (`R=0.30, prose=0.10`) in `--mode default` (`0` = strictly lossless default; auto-enabled in `--mode fast`, overridable via `--no-relax` or `VX_DEFAULT_RELAX=0`). |
| **`VX_ADAPTIVE_RELAX`** | `1` | Per-request adaptive variable relaxed acceptance composed on top of the active domain/base threshold (auto-bypass on high exact hit, tighten/backoff on drift, 8-window probe; `0` keeps static base `R`). |
| **`VX_ROUTE_TAU`** | `0` | Dynamic MoE routing gate weight threshold `w_k < tau * sum(w)` (`0` disables; top-1 always preserved; rejected in `exact`/`lossless`/`reproducible`). |
| **`VX_PF_FAR_TOPK`** / **`VX_PF_FAR_KEEP`** / **`VX_PF_LASTDEAD`** | *(auto)* / *(auto)* / `1` | Far-context prefill MoE top-k (`0` disables far pruning), protected near-tail token count (`4096`), and terminal-layer unused-row skip (`1` enabled by default in non-reproducible `default`/`fast` mode; `0` disables; always off in `exact`/`lossless`/`reproducible`). |
| **`VX_LANG_GUARD`** / **`VX_LANG_PROFILE`** / **`VX_BAN_MASK`** | `off` / `ko-en` / *(unset)* | Environment equivalents of `--lang-guard off\|auto\|force\|auto-en\|force-en\|auto-latin\|force-latin\|auto-ko-only\|force-ko-only`, `--lang-profile ko-en\|en\|latin\|ko`, and `--ban-mask <file>` (`en`/`latin` also prefers `vocab64k_en.txt` / `*_en_vocab64k_ids.txt`). |
| **`VX_KO_EN_PENALTY`** | `off` | Environment equivalent of `--ko-en-penalty off\|on\|<0..10>\|force[:<val>]` (Korean-conversation-only soft English prose penalty, default `1.5` when `on`). |
| **`VX_GRAMMAR_JUMP`** | `1` | Lossless O(1) DFA Grammar/Tool-Call Jump-Forward speculative drafting (`1` = on in `Default`/`Fast` modes across DFlash2, DMTP, and `--no-drafter`; `0` = off). |
| **`VX_SUFFIX_DRAFT`** / **`VX_SUFFIX_CROSS_REQ`** | `1` / `1` | Lossless Suffix Decoding 2.0 history continuation drafting across DFlash2 and `--no-drafter` (`0` = off) and 256K hashed rolling cross-request `SharedSuffixPool` (`0` restricts to per-request history; always bypassed when `vx_reuse=false` / `--no-reuse`). |
| **`VX_KV_DTYPE`** / **`VX_KV_QJL`** / **`VX_KV_RAM`** / **`VX_KV_RAM_PAGES`** | `f16` / `1` / `1` / `0` | Runtime KV cache precision (`f16`, `k32`, `f32`, `k16v8`, `i8`, `k8v4`, `q4`, `auto`), TurboQuant 1-bit QJL K-cache residual sidecar (`36 B/head` on `q4`; `0` = off), lossless active `KvTier::Ram` overflow (`0` = disable), and explicit pinned RAM KV page count (`0` = auto). |
| **`VX_PREFIX_CACHE_DIR`** / **`VX_PREFIX_CACHE_RAM_MB`** / **`VX_HICACHE_RAM_MB`** / **`VX_PREFIX_CACHE_MAX_GB`** | *(unset)* / *(auto)* / *(auto)* / `16` | Radix `HiCache` L3 NVMe persistent prefix directory, L2 Host RAM demotion budget (`0` = off; `VX_HICACHE_RAM_MB` alias), and L3 NVMe LRU cap (GB). |
| **`VX_ASYNC_OVERLAP`** | `1` | Single-GPU async CPU detokenize/SSE delivery worker thread overlapped with GPU decode (`0` = off; auto-off in `reproducible`/`exact`). |
| **`VX_S3_EVICT`** / **`VX_S3_LRFU_LAMBDA`** / **`VX_S3_PF_REUSE`** / **`VX_S3_SLOT_LEND`** | `s3fifo` / `0.02` / `1` / `1` | S3 VRAM L1 dynamic expert eviction policy (`s3fifo\|lrfu\|val`), LRFU half-life decay constant, S4 prefill routing histogram reuse into S3 (`0` = off), and idle slot/KV-tail lending to S3 expert cache in default mode (`0` = off). |
| **`VX_API_KEY`** | *(unset)* | Bearer / `x-api-key` authentication token for `vx serve` HTTP endpoints (redacted in `vx env`). |
| **`VX_MMPROJ`** | *(auto-detect)* | Explicit path to standalone `mmproj-*.gguf` vision projector (`0`/`off` disables auto-discovery beside the model). |
| **`VX_VISION_MAX_PIXELS`** / **`VX_VISION_CACHE_ENTRIES`** | `1003520` / `16` | Maximum smart-resized pixel budget (`[65536, 16777216]`) and SHA-256 LRU embedding cache capacity (`0` disables, max `256`) for Qwen4 vision encoding. |
| **`VX_AUTO_TP_EP`** / **`VX_PARALLEL_MODE`** | `1` / `auto` | Automatic `TP+EP`, `Dual TP+EP`, and `Hybrid` selection under `--stages auto` (`VX_PARALLEL_MODE`: `auto\|pp\|tp_ep\|hybrid`). |
| **`VX_PP_LANES`** | `1` *(auto-probed)* | Async 2-lane `PP` concurrent serving (`0` = disable; OFF in `reproducible`/`exact`). |
| **`VX_L1_PW`** | `auto` | Multi-GPU L1 Pipeline Wavefront overlap (`0` = serialized stages, `1` = overlapped wavefront). |
| **`VX_TP_HOST_FP16`** | `0` | Pure-PCIe Host-L3 AllReduce wire precision (`0` = lossless FP32 default; `2` = FP16 D2H/FP32 H2D; `1` = Full FP16 wire). |
| **`VX_TP_LL16`** / **`VX_TP_LL16_EAGER`** | `0` / `1` | Opt-in release/acquire NVLink `LL16` AllReduce (packs 3 FP32 values + 32-bit seq tag; `1` enables on verified NVLink cliques; `0` = disable) and concurrent peer prefetch on `WORLD=4` `SS4` (`0` = disable). |
| **`VX_CUBLAS_LIB`** | *(auto-detect)* | Explicit path to `libcublas.so.12` / `libcublas.so.13` (Linux) or `cublas64_12.dll` / `cublas64_13.dll` (Windows). |
| **`VX_DRAFTER`** / **`VX_POPULARITY`** / **`VX_ASSETS_DIR`** | *(auto-detect)* | Override paths to `.vxd` / `@embedded` MTP drafter, expert popularity profile, or relocated `assets/` directory. |
| **`VX_DFLASH2_MODEL`** / **`VX_DFLASH2_VOCAB`** / **`VX_DFLASH2_DEVICE`** / **`VX_DFLASH2_DEVICE2`** | *(unset)* | Optional DFlash2/DMTP model directory, 64K-128K vocab file, and primary/secondary GPU device index (supports Linux & Windows, auxiliary GPU or Same-GPU Zero-Copy co-location). |
| **`VX_DFLASH2_Q4`** / **`VX_DFLASH2_Q8`** / **`VX_DFLASH2_HOST_EMB`** / **`VX_DFLASH2_HOST_CB`** / **`VX_DFLASH2_BLOCK`** | `auto` / `1` / `auto` / `auto` / `auto` | DFlash2/DMTP runtime weight quantization (`Q4`: `auto`=2 when model+overhead squeezes Volta+ VRAM and `VX_DFLASH2_Q8!=0`, `0=off, 1=head, 2=all, 3=head+mlp, 4=mlp, 5=mlp+attn+fc`; `Q8`: `1=on, 0=BF16`), zero-copy mapped host `token_embd` & selector codebooks (`auto`=1 whenever model+overhead exceeds VRAM, saving `~800 MB` bit-identically; `0=VRAM`, `1=host`), and block horizon cap (`<= checkpoint block_size`, e.g., `8` or `16`). |
| **`VX_DFLASH2_HYBRID_MTP`** / **`VX_DFLASH2_WORKER`** / **`VX_DFLASH2_ASYNC`** | `auto` / `1` / `1` | Hybrid Native-MTP + DFlash2 handoff policy (`auto\|0\|1`), dedicated async worker thread, and overlapped aux-GPU context ingestion. |
| **`VX_DFLASH2_S4_PREFILL`** / **`VX_DFLASH2_TAP_MODE`** / **`VX_DFLASH2_TAP_LAYERS`** / **`VX_DFLASH2_ZFULL`** | `1` / `auto` / `auto` / `0` | DFlash2/DMTP S4 tap capture (`L5/15/25/35/45` Flash-Next; `L20/24/28/32/36` Qwen4), tap mode/layer overrides, and opt-in full partition logsumexp normalization. |
| **`VX_DFLASH2_TREE`** / **`VX_DFLASH2_SOLO_LOOKAHEAD`** / **`VX_DFLASH2_AUX_ALT`** | `0` / `0` / `0` | Opt-in standalone DFlash2 Free-Slot Top-2 sibling branching (`0=off, 1=all, 2=strict`), async solo lookahead drafting, and auxiliary top-2 alternate preservation. |
| **`VX_DFLASH2_OFFLOAD_ADAPT`** / **`VX_DFLASH2_PRE_SUFFIX`** / **`VX_DMTP_BUCKET_COST`** | *(unset)* / `1` / `1` | Offload-aware `DmtpBucketEwma` verify-bucket latency scaling (unset = auto at `<0.85` expert coverage; `0=off, 1=force on`), pre-DFlash2 lossless Suffix Decoding 2.0 fast bypass (`0=off, 1=intra-request, 2=intra+shared`), and bucket-aware DMTP verify cost model (`1=on, 0=off`; manual per-bucket ms priors via `VX_DMTP_R2_MS`..`VX_DMTP_R16_MS`). |
| **`VX_DMTP_BATCH_MIN_CAP`** / **`VX_DMTP_MIN_T1_P`** / **`VX_DMTP_MIN_T1_P_RELAX`** | `4` / `0.55` / `0.40` | Multi-slot DMTP budget floor and Native MTP `T1` confidence gates (`0.45` strict on Qwen4). |
| **`VX_DMTP_TREE`** / **`VX_DMTP_EWMA`** / **`VX_DMTP_D2D`** | `1` / `1` / `1` | Free-slot sibling branching (`0=off, 1=all, 2=strict`), online verify-bucket EWMA latency tracker, and direct VRAM D2D tap staging. |
| **`VX_PLE_VRAM`** | `auto` | Place per-layer token embedding (PLE) table in VRAM when headroom permits (`0\|1\|auto`). |
| **`VX_L2_PERSIST`** / **`VX_L2_PERSIST_MB`** | `0` / *(auto)* | Opt-in (`1`) L2 cache persistence window on `sm_80+` GPUs (`VX_L2_PERSIST_MB` optionally caps the persisted bytes, e.g. `16` on A100 40 MB L2). |
| **`VX_FITQ_IMMA`** | `1` *(auto)* | FITQ-128 HC3 INT8 Tensor Core (`mma.m16n8k32.u8.s8`) dispatch on `sm_80+`: `0` = `dp4a`, `1` = auto (`rows >= 32`), `2` = force ON (`rows >= 1`). |
| **`VX_FITQ_AMPERE_R1`** | `1` *(on `sm_80+`)* | Native Ampere `R=1..16` 2-stage `cp.async.cg.16B` fused `gate+up+SwiGLU` + fused in-CTA FWHT128 `down` pair for FITQ-128 (`0` = Volta 3-kernel `dp4a`). |
| **`VX_ROUTER_BF16_TC`** | `1` *(on `sm_80+`)* | Native Ampere BF16 Tensor Core 2-limb (`hi+lo`) router+shg GEMM with dynamic SM-count Split-K (`0` = fallback to `gemv2`). |
| **`VX_P15_FUSED_RP`** | `1` *(on `sm_80+`)* | 1-launch fused `route + plan + Groups prep + xq/FitqAct128` for both EP-4 (`<=128`) and single-GPU all-VRAM (`E<=512`, zero-fence `R=1` fast path). |
| **`VX_P15_HC_Q8S`** / **`VX_P15_SS4`** | `1` *(on `sm_80+`)* | Native Ampere 16B-aligned Split-Q8_0 (`Q8S`) Fused Hyper-Connections (`R=1` coalesced zero-Split-K, `R=2..16` 1-pass `mma.m16n8k16` 2-limb FP16) + multi-GPU SS4 fusion. |
| **`VX_TC2_16816_R16`** | `1` *(on `sm_80+`)* | Native Ampere 1-pass `R=9..16` (`NP=4`) `mma.m16n8k16` dense decode GEMV (`EpStore` + `EpInject`) across 11 quantized/FP16/BF16/FP4 formats (`0` = split into two `R=8` passes). |
| **`VX_PF_AMPERE_T64`** | `1` *(on `sm_80+`)* | Zero-shuffle Ampere `mma.m16n8k16` T64/Dynamic-`NB` S4 Dense + MoE prefill for FITQ-128 & 19 GGML formats including `Q4_K`/`Q5_K`/`Q3_K`/`Q2_K` (`0` = fallback to generic `pf_gemm_kernel`). |
| **`VX_GDN_STAGE4`** / **`VX_GDN_STEP_NORM_FUSE`** | `1` / `1` | 4-stage pipelined Tree-verify GDN step kernel for `m==1` chains and 1-warp `COL_W=8` fused GDN step+norm for low-`v_heads` TP-2/TP-4 decode (`0` = disable). |
| **`VX_M5_GRAPH`** / **`VX_M5_LL8`** / **`VX_M5_LL8_F16`** / **`VX_M5_P2P`** / **`VX_M5_Q8_IMMA`** / **`VX_M5_ROUTER_F32`** / **`VX_M5_MMAP_OFFLOAD`** | `1` / `1` / `0` / `auto` / `1` / `0` / `0` | Mistral 5 (`mistral5`) Ampere runtime controls: CUDA Graph decode capture (`0` = disable), double-buffered low-latency `LL8` AllReduce on multi-GPU `TP+EP` (VRAM P2P ring on NVLink or explicit `VX_M5_P2P=1`, IOMMU-safe mapped host-RAM ring on PCIe; `0` falls back to standard GPU P2P or host-pinned FP32 AllReduce), optional FP16 wire packing for `LL8` AllReduce only (`VX_M5_LL8_F16=1`; standard non-LL8 P2P AllReduce uses FP16 in default mode and FP32 in `exact`/`reproducible`), IOMMU-safe BAR1 P2P mode (`auto` enables BAR1 P2P on pure NVLink only; `1` opts into PCIe BAR1 P2P; `0` disables P2P), native Ampere direct INT8 Tensor Core (`mma.m16n8k32`) dense `Q8_0` prefill GEMM (`0` = FP16 dequant + cuBLAS FP32-accum fallback, or `Q8_0` `dp4a` GEMV when cuBLAS is unavailable/capturing), FP32 MoE router override (`0` = default FP16 router saving `91 MB/GPU`; `1` = FP32; always FP32 in `exact`/`reproducible`), and zero-copy `mmap` host expert offload (`1` = force zero-copy `mmap`; auto-fallback when pinned host allocation fails). |
| **`VX_ALLOW_CROSS_ARCH_EXACT`** | `0` | **Unverified**: allows `--mode exact` on architectures without dedicated KL certification. |
| **`VX_CPU_ISA`** / **`VX_FITQ_CPU_I8`** | `auto` (`avx2`) / `0` | Host CPU expert kernel ISA (`avx2`, `scalar`, or opt-in `avxvnni`, `avx512vnni`, `avx512`) and opt-in AVX2 INT8 CPU expert lane for FITQ MoE (`0` default uses exact FP32 activations; always OFF in `exact`/`lossless`/`reproducible` or `cpu_act=f32`). |
| **`VX_S3`** / **`VX_S3_CROSS_NUMA`** / **`VX_S3_MAX_STAGE_SLOTS`** / **`VX_S3_AUTO_GROW`** | *(empty)* / `0` / `auto` / `1` | Offloading track options, NUMA worker locality (`0` = primary local NUMA node), compact miss-staging slot cap (`auto` caps `<= 48` when offloading `< 50%` without S5 tier), and automatic post-capture `s3:grow=64` expansion in default non-reproducible mode. |
| **`VX_POP_AUTOCACHE`** | `1` | Automatically persists observed MoE expert popularity profiles to disk cache (`0` = disable; embedded Qwen4 cold-start profile used when no profile is present). |
| **`VX_PF_SHORT_MAX`** | *(auto)* | Prompt length threshold switching from `CertainChain` decode-graph prefill to S4 chunked prefill in `default` mode. |
| **`VX_PAGED_KV`** / **`VX_RADIX_CACHE`** | `1` | 64-token physical KV paging and Copy-on-Write radix prefix caching (`0` = disable). |
| **`VX_PREFILL_INTERLEAVE`** | `1` | Interleaves long-prompt prefill chunks with active decode requests (`0` = disable). |
| **`VX_AUTO_KV_BUDGET`** / **`VX_AUTO_VRAM_PLAN`** / **`VX_DENSE_RQ`** / **`VX_HEAD_RQ`** | `1` / `1` / *(unset)* / *(unset)* | Dynamic model-footprint × available-VRAM Pareto budget planner (`VX_AUTO_VRAM_PLAN=1` in non-reproducible `--mode default`, Tier 0 surplus untouched; `VX_AUTO_VRAM_PLAN=lossless` keeps target-lossless Rungs 1–2 drafter/staging reclamation while blocking all automatic KV/Dense/Head lossy downgrades; `VX_AUTO_VRAM_PLAN=0` disables all rungs). `VX_DENSE_RQ` / `VX_HEAD_RQ` manually opt into load-time dense / `lm_head` requantization (e.g. `q4_k`, `q6_k`; rejected in `exact`/`lossless`/`reproducible`). Opt-out scopes: `--kv f16` pins KV precision only; `--disable kv_int8,kv_q4,dense_rq,head_rq` or `VX_AUTO_VRAM_PLAN=lossless` blocks automatic lossy KV and weight requantization; `VX_AUTO_VRAM_PLAN=0` (or `--mode reproducible`/`--mode lossless`/`--mode exact`) disables all dynamic budget rungs. `VX_AUTO_KV_BUDGET=1` enables the attention HBM + offloading slope KV budgeter. |
| **`VX_STARTUP_TRIAL`** / **`VX_ONLINE_REPLAN`** | `auto` / `1` | Cached startup micro-trials and `20%` EWMA drift replanning (OFF in `reproducible`/`exact`). |
| **`VX_WS_LEND_ASYNC`** / **`VX_WS_LEND_WAVE_MB`** | `1` / `128` | Progressive async multi-wave H2D fill for post-prefill lent S4 workspace (default `1` in non-repro mode to cut post-prefill TTFT by syncing only Wave 0 before Token 0; `0` = full sync; `VX_WS_LEND_WAVE_MB` sets per-wave MiB cap in `[64, 4096]`). |
| **`VX_FAST_LOAD`** / **`VX_MMAP_PREFETCH`** | `1` | Parallel NUMA shard prefetching and weight upload (`0` = disable). |
| **`VX_PROBE_CACHE_DIR`** | `~/.cache/voltaxceed` | Directory storing hardware probe and autotune caches. |
| **`VX_SIM_VRAM_GB`** / **`VX_SIM_LINK_GBS`** | *(unset)* | Simulated per-card VRAM or PCIe link speed overrides for planner testing. |
| **`VX_WDDM_CAP_FRAC`** / **`VX_WIN_DIRECT_PIN`** | `0.865` / `1` | Windows WDDM process VRAM cap fraction (`[0.50, 0.95]`, default `0.865` ≈ `7.43 GB` on 8 GiB) and direct `<= 256 MB` `cudaHostAllocMapped` chunk pinning (`1` eliminates 2x RAM spike during load; `0` uses `cudaHostRegister`). |
| **`VX_WDDM_S4_SUB`** / **`VX_WDDM_GROW_FLOOR_MB`** / **`VX_WDDM_POST_MARGIN_MB`** | `0` / `1050` / *(auto)* | Opt-in 8 GiB Windows WDDM tuning: caps deferred S4 sub-chunk scratch (`VX_WDDM_S4_SUB=1024`, keeping single-pass `chunk>=8192` + 2-buf H2D), overrides `s3:grow` post-capture WDDM headroom floor (MB), and optionally overrides post-allocation WDDM safety margin (MB). |
| **`VX_HDD_SEQ_LOAD`** | `1` | Enables layer-wise sequential `gate`/`up`/`down` tensor-pass copy during single-threaded (`--load-threads 1`) HDD loads to avoid interleaved seeks (`0` disables). |

> **Note on Internal `VX_*` Knobs**: The variables listed above form the supported public configuration surface. Undocumented `VX_*` diagnostic, ablation, and micro-benchmark variables in the source tree are internal development knobs subject to change or removal without notice.
