# AmpereXceed

**English** · [한국어](README.ko.md) · [Quality Guide](docs/QUALITY_GUIDE.md) · [Hardware Profiles](profiles/ampere/README.md) · [Models & Drafters](docs/MODELS.md) · [Precision Modes](docs/PRECISION_MODES.md) · [CLI & Env Reference](docs/CLI_AND_ENV.md) · [Architecture](docs/ARCHITECTURE.md) · [Ampere Pack Guide](docs/ARCH_FORK_GUIDE.md)

[![Target: NVIDIA Ampere sm_80 + sm_86](https://img.shields.io/badge/Target-NVIDIA%20Ampere%20sm__80%20%2B%20sm__86-76B900.svg)](#scope--hardware-targets)
[![CUDA](https://img.shields.io/badge/CUDA-12.9%20%7C%2013.x-blue.svg)](#1-build)
[![Verified: A100 + RTX 3090 + RTX 3060](https://img.shields.io/badge/Verified-A100%20%2B%20RTX%203090%20%2B%20RTX%203060-0D9488.svg)](#verified-hardware-benchmarks)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**AmpereXceed** is a standalone C++20/CUDA inference engine forked from **CUDAXceed** and specialized for **NVIDIA Ampere (`sm_80` + `sm_86`)** — **NVIDIA A100 (40/80 GB PCIe & SXM4 NVLink)**, **Fully-Unlocked NVIDIA CMP 170HX (64/80 GB HBM2e)**, and **Consumer/Workstation RTX 30-Series / A40 / A6000** — running **`qwen4exp`-family MoE models** (**Qwen3.8-Flash-Next 125.7B**, **Qwen4-35B-A3B**) and **`mistral5` models** (**Mistral 5 / NemoChonk-Nano-95B-A7B-Preview**) with first-class **FITQ-128** (`FITQ_T2..T5`) quantization, **Native MTP / `mistral5_mtp` / DFlash2 / DMTP** speculative decoding, **AVX2 rotated-activation CPU expert lane** for offload cards, prompt-aware `--lang-guard`, and an OpenAI/Anthropic/Ollama-compatible HTTP server.

> **New in `v0.6.0` (Mistral 5 / NemoChonk-Nano-95B Native Ampere Support)**: Full native `sm_80`/`sm_86` engine for `general.architecture == "mistral5"` (`40` blocks: `30 GDP + 10 Sparse MQA+DSA`, `4 Dense ReLU² + 28 Latent Shortcut MoE [512E/10A] + 8 Mixer-only`) supporting **GGUF FITQ-128 (`58..63`) + standard GGUF (`Q8_0`/`BF16`/`F16`/`F32`)** with zero load-time swizzling, native `mma.m16n8k16` WY GDP prefill, `mma.m16n8k32` FITQ IMMA prefill, 2-stage `cp.async.cg.16B`+`dp4a` decode, fused `Q8_0` LM head argmax, pinned/zero-copy-`mmap` offload (`VX_M5_MMAP_OFFLOAD`), multi-GPU `TP+EP` (`LL8` AllReduce + CUDA Graphs), native `mistral5_mtp` speculative decoding, and full **Tekken v15** rank-BPE + `[THINK]`/`[TOOL_CALLS]`/`strict:true` serving.
>
> **Verified Status (`v0.5.2` → `v0.6.0`)**: End-to-end verified on physical **1× & 2× NVIDIA A100-SXM4-80GB (NVLink 3.0, Linux, CUDA 13.0 `sm_80`)**, **1× NVIDIA RTX 3090 24GB (350 W, Linux, CUDA 12.9 `sm_80+sm_86`)**, **2× RTX 3080 Ti (Pure-PCIe Auto-TP + DFlash2)**, and **RTX 3060 12GB (Windows WDDM + Threadripper 2970WX 64GB RAM, CUDA 13.5 `sm_86`)** — `gpu-kcheck 0 failure(s)` (all 7 KV modes + Mistral 5 synthetic suite), CTest `13/13 PASS` (`-DVX_WERROR=ON`, `PASS 59`), `invariance_mismatches = 0`, live Korean/English OOB foreign leaks **`0`**.
>
> **v0.5.0 New (Consolidated M1–M6)**: **Suffix Decoding 2.0** (`SharedSuffixPool` 256K ring, `--no-drafter` Code-Edit **`+43.5%` `T=0.0` / `+41.2%` `T=0.7`**, 0 MB drafter VRAM), **Asymmetric KV (`--kv k16v8` `-23%`, `--kv k8v4` `-57%`) + TurboQuant 1-bit QJL on `Q4`** (3.4K needle-in-a-haystack **100% match with F16**), **Radix `HiCache` L2 RAM Demotion + L3 NVMe Persistent Prefix Cache (`--prefix-cache-dir`)** (**`5.4×`** faster cold-restart TTFT on 3.4K context, 100% bit-exact), **Single-GPU Async CPU Overlap Scheduler (`VX_ASYNC_OVERLAP`)**, **S3 VRAM L1 `S3-FIFO`/`LRFU` + S4 Prefill Cache Reuse**, and **HOBBIT Mixed-Precision Offload (`--opt-in hobbit`) + Runtime GGUF LoRA (`--lora`, `/v1/lora`) + Live Model Hot-Swap (`POST /v1/models/swap`, `vx ctl swap`)**.
>
> **v0.4.2**: **Lossless Grammar/Tool Jump-Forward** (`+22–24%` Guided JSON on `--no-drafter`), **Native Anthropic Messages API (`POST /v1/messages` + `/v1/messages/count_tokens`)**, and **`Top-N-Sigma` (`--top-nsigma`) + Exact-Marginal `XTC` (`--xtc-probability`) Samplers**.
>
> **v0.4.1**: **Opt-in Korean-Conversation-Only Soft English Prose Penalty (`--ko-en-penalty on`, default `off`, `1.5` logit penalty)** — suppresses stray English words strictly on Korean conversation turns while preserving acronyms/units (`AI`, `GPU`, `VRAM`, `cm`) and stepping aside (`0.0`) on English, coding, JSON, translation, grammar, and tool calls ([Quality Guide](docs/QUALITY_GUIDE.md)).
>
> **v0.4.0 Highlights**: **5 Quality & Precision Fixes** (safe OOB sampling `T=0.7/top_p=0.95/top_k=20/min_p=0.05` cutting foreign leaks `292 → 0`, clean `Q8→FP16`/cuBLAS prefill default, exact FP32-Q `--kv i8`, strictly lossless `--mode default` greedy verify, `VX_AUTO_VRAM_PLAN=lossless` + [Quality Guide](docs/QUALITY_GUIDE.md)), **Unified `sm_80+` `pf_hi` OOB Prefill** (`2.64×` OOB on RTX 3090 `7,715 tok/s` / `9,163` opt-in; `+87%` on RTX 3060 `2,843 tok/s`), **SM-Aware Grouped-MoE FITQ & S3 Route Fusion** (`+39–49%` `T=0.7` Prose, RTX 3090 `C2 907.2 / C4 895.5 / C8 832.6 tok/s`, RTX 3060 `2.2bpw` `C8 1,032.3 / 1,126.7 tok/s`), **OOB Lightweight `DMTP` Diet** (`-426 MB` VRAM, `5.1bpw` KO Code `T=0.7` `+24.1%`), **Dynamic `slot_lend`**, **Unified `--mode exact|lossless|reproducible|default|fast` + `--route-tau`**, and **`5.5×` Faster 9-TU Parallel CUDA Builds**.

---

## Verified Hardware Benchmarks

All decode numbers below follow the standardized **`sparkDash (EN)` + `sparkDash-KO`** suite ([`benchmarks/prompts/qwen4_35b/`](benchmarks/prompts/README.md)), reported as **Best-of-3 excluding warmup (`--reps 4`)** with `invariance_mismatches = 0`. Pure prefill is measured separately from TTFT via `vx-prefill` (`f16 KV`).

### 1. NVIDIA A100-SXM4-80GB (`1×` & `2× NVLink 3.0`, `sm_80`, All-HBM)

#### Qwen4-35B-A3B (`VX-Qwen4-35B-A3B-KO-FITQ`, `4.2bpw` / `5.1bpw`, `f16 KV`, `B=16` DFlash2 & DMTP)
| Workload (`sparkDash EN / KO`) | `2× NVLink` (`4.2bpw` / `5.1bpw`) | `1× A100 80GB` (`4.2bpw` / `5.1bpw`) | Notes |
|---|---:|---:|---|
| **EN Struct (`T=0.0`, `--no-relax`)** | **799.8** / 765.4 tok/s | **697.1** / 653.6 tok/s | Strict lossless (`E[τ]=9.85`) |
| **KO Struct (`T=0.0`)** | 770.7 / **796.0 tok/s** | 667.1 / 650.3 tok/s | `5.1bpw` strict `795.1 tok/s` |
| **EN / KO Code (`T=0.0`)** | **736.9–788.2** / **764.9–755.0 tok/s** | **710.2–641.2** / 641.1–609.7 tok/s | `E[τ]=9.1–10.7` |
| **EN / KO Code (`T=0.7` Lossless)** | **673.9–698.3** / — tok/s | **590.9–558.5** / — tok/s | Distilled `DMTP B=16` (`+16–27%`) |
| **EN / KO Prose (`T=0.0`)** | **375.3–364.2** / **333.7–337.2 tok/s** | 312.2–309.6 / 282.4–265.7 tok/s | `E[τ]=2.7–3.5` |
| **EN / KO Prose (`T=0.7` Lossless)** | **370.8–304.3** / **260.8–254.5 tok/s** | 305.6–286.4 / 210.5–223.6 tok/s | `DMTP` `+35%` over DFlash2 (`E[τ]=4.02`) |
| **EN / KO JSON Free (`T=0.0`)** | **520.0–434.0** / **576.0–553.7 tok/s** | 451.9–377.7 / 478.0–429.5 tok/s | Unconstrained JSON |
| **EN / KO JSON Guided (`T=0.0`)** | **379.2–328.9** / **356.1–347.0 tok/s** | 347.7–294.8 / 335.3–320.1 tok/s | Strict JSON Schema GBNF |
| **Multi-Request `C8` Struct (8 users)** | **1,314 / 1,275 tok/s** *(steady 1,194/1,156)* | **946.9 / 913.2 tok/s** | Batched `DFlash2`, `149 tok/s/user` |
| **Pure Prefill `4K` (`pf_hi`)** | **18,237 / 17,667 tok/s** *(0.23 s)* | **13,247 / 12,776 tok/s** *(0.31 s)* | `vx-prefill`, `f16 KV`, `0 fail` |
| **Pure Prefill `16K` (`pf_hi,pf_far` / std)** | **18,952** *(16,470)* / **18,512** *(15,833)* | **14,028** *(11,894)* / **13,897** *(11,534)* | `0.86 s` (2×) / `1.17 s` (1×) |
| **Pure Prefill `32K` (`pf_hi,pf_far` / std)** | **18,809** *(15,893)* / **18,429** *(14,981)* | **14,176** *(11,424)* / **13,999** *(11,155)* | `1.74 s` (2×) / `2.31 s` (1×) |

#### Qwen3.8-Flash-Next 125.7B (`VX-P6-Uncensored-FITQ`, `4.2bpw` KL `0.0074` & `5.1bpw` KL `0.0029`, `100%` Lossless)
| Workload (`sparkDash EN / KO`) | `2× NVLink` (`4.2bpw` / `5.1bpw`) | `1× A100 80GB` (`4.2bpw` / `5.1bpw`) | Notes |
|---|---:|---:|---|
| **EN / KO Struct (`T=0.0`)** | 522.1–530.1 / **552.5–547.0 tok/s** | 429.1–352.7 / **453.7–378.2 tok/s** | `E[τ]=12.8–13.5` (`R=12`, `B=16`) |
| **EN / KO Code (`T=0.0`)** | 504.2–**522.1** / 474.9–**521.5 tok/s** | 417.7–362.8 / 383.6–373.3 tok/s | `T=0.7` EN Code `475.6 / 458.8 tok/s` |
| **EN / KO Prose (`T=0.0`)** | **297.5**–266.5 / **232.0**–223.5 tok/s | 233.4–207.7 / 186.0–140.5 tok/s | `T=0.7` `213.9 / 220.8 tok/s` (`DMTP` KO +18.5%) |
| **EN Free JSON / KO Guided JSON** | **449.4–437.2** / **368.4–330.0 tok/s** | 357.0–295.8 / 272.9–245.3 tok/s | `DMTP` Free JSON `+33%` |
| **Multi-Request `C8` Struct (8 users)** | **819.6 / 782.8 tok/s** *(steady 740.5/705.4)* | **531.0 tok/s** *(4.2bpw)* | Batched `DFlash2`, `92.6 tok/s/user` |
| **Pure Prefill `4K` (`pf_hi`)** | **10,421 / 10,015 tok/s** *(0.39 s)* | **7,106** / 3,280* tok/s | *5.1bpw on 1× 80GB uses RAM offload |
| **Pure Prefill `16K` / `32K` (`pf_hi,pf_far`)** | **11,888 / 11,811 tok/s** *(4.2bpw)* | **8,261 / 8,361 tok/s** *(4.2bpw)* | `5.1bpw` 2×: `11,510 / 11,432 tok/s` |

### 2. Consumer Flagship Ampere — 1× NVIDIA RTX 3090 24GB (`sm_86`, 350 W, Linux, PCIe 4.0 x16)

Measured on **`v0.4.0`** (`sparkDash EN + KO`, Best-of-3 excl. warmup, **100% OOB strict lossless default** `relax_r=0.00`, `f16 KV`, `gpu-kcheck 0 fail`, `invariance_mismatches = 0`, live KO/EN quality audit **`0` foreign leaks**). `4.2bpw` runs **100.0% All-VRAM** (`misses = 0.0`); `5.1bpw` holds **93.6–93.8% (`slots=8`, OOB Lightweight DMTP `q4=2`) / 99.6% (prefill)** of routed experts in VRAM.

#### Qwen4-35B-A3B (`VX-Qwen4-35B-A3B-KO-FITQ`, `4.2bpw` / `5.1bpw`, `B=16` DFlash2 & OOB Lightweight DMTP)
| Workload (`sparkDash EN / KO`, OOB Lossless) | `4.2bpw` (`100%` VRAM) | `5.1bpw` (`93.6–99.6%` VRAM) | Notes |
|---|---:|---:|---|
| **EN Struct (`T=0.0`, OOB lossless)** | **636.6 tok/s** *(TTFT 52 ms)* | **544.0 tok/s** *(TTFT 62 ms)* | `relax=0` default OOB (`DMTP` 5.1bpw `483.0 tok/s`) |
| **KO Struct (`T=0.0`, OOB lossless)** | **639.3 tok/s** *(TTFT 67 ms)* | **541.6 tok/s** *(TTFT 81 ms)* | Strict lossless (`invariance = 0`) |
| **EN / KO Code (`T=0.0`, OOB lossless)** | 493.6 / **605.0 tok/s** | 487.3 / **514.1 tok/s** | KO Code **`+6.0% / +4.2%`** vs `v0.3.2` |
| **EN / KO Prose (`T=0.0`, OOB lossless)** | 222.9 / **230.8 tok/s** | 243.7 / 214.2 tok/s | KO Prose `4.2bpw` **`+5.6%`** vs `v0.3.2` |
| **EN Free JSON (`T=0.0`)** | **393.2 tok/s** *(TTFT 80 ms)* | **333.4 tok/s** *(TTFT 96 ms)* | **`+12.5% / +10.9%`** vs `v0.3.2` |
| **EN / KO Guided JSON (`T=0.0`)** | **370.2 / 356.5 tok/s** | **308.1 / 326.8 tok/s** | Bit-exact GBNF (**`+9.6% / +11.8%` EN**) |
| **EN / KO Code (`T=0.7` Lossless `DMTP`)** | **462.3 / 526.3 tok/s** | **347.8 / 437.1 tok/s** | **`+9.1% / +11.9%`** (`4.2bpw`), **`+24.1%` KO** (`5.1bpw` OOB diet) |
| **EN / KO Prose (`T=0.7` Lossless)** | **263.1 / 202.4** *(D2)* · **239.0 / 221.1** *(DMTP)* | **227.5 / 190.6 tok/s** *(DMTP OOB)* | **`+39.5% ~ +48.8%`** vs `v0.3.2`! |
| **Multi-Request `C2 / C4 / C8` Struct** | **907.2 / 895.5 / 832.6 tok/s** | **716.4 / 741.6** *(C2/C4)* | Overlap-dec (`4.2bpw` `C2` steady **`863.0`**, **`+6.8%`**; all 3 records!) |
| **Pure Prefill `4K` OOB (`Q8→FP16` / `MODE=2`)** | **7,715** *(9,163)* tok/s *(0.53 s)* | **6,904** *(8,005)* tok/s *(0.59 s)* | **`2.64× / 2.54×`** OOB vs `v0.3.2` (`2×` lower KL than FWHT) |
| **Pure Prefill `16K` / `32K` OOB** | **6,992 / 6,819 tok/s** *(8,160 / 7,909)* | **6,377 / 6,248 tok/s** *(7,302)* | `vx-prefill`, `f16 KV`, `0 failure(s)` |

### 3. Consumer Ampere Offload — RTX 3060 12GB (`sm_86`, Windows WDDM, PCIe 3.0 x16 + 64 GB RAM)

Measured on **`v0.4.0`** with zero tuning flags (**100% OOB strict lossless default** `relax_r=0.00`, `f16 KV`, live KO/EN quality audit **`0` foreign leaks**). Features WDDM non-paging headroom guards, Rung 2 target-lossless `DFlash2 Q4=2` + OOB Lightweight `DMTP`, and an **8-wide AVX2 rotated-activation `FITQ_T2..T5` CPU expert lane** (`210.9 us/row` on `FITQ_T4`, `11.9×` faster than scalar FWHT).

#### Qwen4-35B-A3B `FITQ-4.2bpw` (`32.03 GB` model on `12 GB` VRAM, `f16 KV`)
| Workload (`sparkDash EN / KO`, OOB Lossless) | `DFlash2` OOB (`T=0.0` lossless) | OOB Lightweight `DMTP` | Gain vs `v0.3.2` strict lossless |
|---|---:|---:|---|
| **EN / KO Struct (`1→200`)** | **255.0 / 256.3 tok/s** *(TTFT 155 ms)* | **231.6 tok/s** *(EN Struct)* | **`+3.8% / +6.3%`** (`DMTP` `-426 MB` VRAM OOB) |
| **EN / KO Code (`binary_search`)** | **157.8 / 218.7 tok/s** | — | **`+20.1% / +32.7%`** |
| **EN / KO Prose (`hash map`)** | **99.8 / 83.5 tok/s** | — | **`+19.0% / +8.7%`** |
| **EN Free JSON / EN·KO Guided JSON** | **159.4** / **151.6 · 167.0 tok/s** | — | **`+26.1%`** Free / **`+15.6% · +44.3%`** Guided |
| **EN / KO Prose (`T=0.7` Lossless)** | **90.0 tok/s** *(EN)* | **90.8 / 78.8 tok/s** | **`+34.0% / +35.0%`** EN, **`+14.1%`** KO |
| **Pure Prefill `4K` / `16K` OOB (`f16 KV`)** | **`4K` `2,843.1 tok/s`** *(1.44 s)* | **`16K` `2,658.4 tok/s`** *(6.16 s)* | **`+87.0% / +80.9%`** OOB (`H2D 13.0 GB/s`, `0 fail`) |

- **Multi-Request `C8` on 12 GB (`FITQ-2.2bpw` OOB, 8 concurrent users)**: **`1,032.3 tok/s` steady (`129.0 tok/s/user`, `1,126.7 tok/s` overlap-dec)** — breaking `1,000+ tok/s` on a single consumer RTX 3060 12 GB!
- **Additional FITQ Tiers Verified on RTX 3060 12GB (`@embedded MTP` OOB, `EXIT=0`)**:
  - `FITQ-2.2bpw` (`FITQ_T2`, `73.5%` VRAM-resident): **EN/KO Struct `188.1 / 187.1`**, **Code `159.1 / 167.3`**, **Prose `100.8 / 106.1 tok/s`** (`TTFT 170 ms`, CPU chunk `152.3 us/row`).
  - `FITQ-5.1bpw` (`FITQ_T5`): **EN/KO Struct `138.4 / 137.1`**, **Code `98.0 / 102.3`**, **Prose `85.5 / 74.4 tok/s`** (CPU chunk `235.9 us/row`).

---

## Optimal Setup Guide (Multi-GPU `TP+EP` + `DFlash2` / `DMTP`)

Choosing the right **quantization tier × parallel mode × speculative drafter** makes a `2×–3×` difference in real-world decode speed — especially on **2+ GPU PCIe rigs without NVLink**.

### 1. Golden Rule for 2+ GPUs: Prefer All-VRAM `TP+EP` + `DFlash2`/`DMTP` Over `PP`
- **Why `TP+EP` beats `PP` so heavily with `DFlash2`/`DMTP`**: `DFlash2` and `DMTP` require all 5 target hidden-state tap layers (`L20/24/28/32/36` on Qwen4-35B; `L5/15/25/35/45` on Flash-Next) on the same rank. Under **Pipeline Parallel (`PP`)** or **Hybrid**, layers are split across cards, so `VX_DFLASH2_MODEL` cannot attach and falls back to the 1-layer Native MTP drafter when available (or target-only decode if no MTP drafter is present). Under **`TP+EP`** (including **Pure-PCIe Auto-TP without NVLink**), every layer runs across all GPUs simultaneously, keeping all 5 taps accessible on the terminal TP rank and unlocking **`B=16` `DFlash2`/`DMTP`** (`+47–80%` faster than `PP` + `@embedded MTP`, and up to `2×+` on code/structured outputs).
- **How `--stages auto` selects Pure-PCIe `TP+EP`**: Pass **`--stages auto`** with **`VX_DFLASH2_MODEL=<dir>`**. When the rig satisfies the Pure-PCIe `TP+EP` eligibility rules (`K ∈ {2, 4}`, `min_link >= 6.0 GB/s`, `min_spd >= 0.70 × max_spd`, VRAM homogeneity — relaxed under DFlash2 preference — and `100%` per-rank routed-expert residency `expert_vram == expert_total`), `v0.3.0` applies a `0.70×` effective latency preference to single-GPU and `TP+EP` candidates and selects `TP+EP` when it wins the planner's latency and tie-break comparison. *(PLE tables are placed in host RAM, SSD, or VRAM depending on available memory and placement policy.)* Note that `--stages auto` can still fall back to single-GPU if planning or multi-GPU init fails; to require `TP+EP` strictly, pass an explicit device list such as `--stages 0,1 --parallel tp_ep`.
- **Key sizing trick on 2-card consumer rigs (`2× 12 GB` / `2× 16 GB`)**: Because `TP+EP` requires `100%` All-VRAM expert residency per rank, **stepping down one FITQ tier so all ranks fit in VRAM under `TP-2` + `DFlash2` is usually much faster** than running a larger quant in `PP` or offload. Also, standalone **`DFlash2` (`qwen4-dflash2-b16`) automatically skips loading the unused `@embedded` MTP head (`~0.8 GB` VRAM saved)**, while **`VX_DFLASH2_Q4=2`** enables asymmetric 4-bit (`Q4_1`-style) runtime drafter compression when VRAM is tight.

### 2. Recommended Starting Combinations by GPU Configuration

> Actual residency and KV headroom depend on context length, Windows commit/WDDM limits, and drafter init peak — verify the final mode in `vx serve` startup output: confirm the initialized `engine` line shows `(TP-EP-2)` or `(TP-EP-4)` with no subsequent `falling back to single card` warning, alongside the final `dflash2: LIVE engine loaded` (`B=16` / `dmtp`) log.

| Hardware Setup | Recommended Model (`vx pull`) | Parallel Mode | Recommended Drafter | Key Tip |
|---|---|---|---|---|
| **1× 8–12 GB** (`RTX 3060/3070/3080`) | `qwen4-4.2bpw` *(or `qwen4-2.2bpw` on 8 GB)* | Single-GPU `VR` Offload | `VX_DFLASH2_MODEL`: `qwen4-dflash2-b16` *(Code/Struct)*; or Native MTP (`--drafter @embedded`, unset `VX_DFLASH2_MODEL`) *(Prose)* | Auto low-VRAM `DFlash2`: `<= 13.5 GB` keeps `token_embd` in zero-copy pinned RAM (`VX_DFLASH2_HOST_EMB=auto`), `< 10 GiB` auto-enables `VX_DFLASH2_Q4=2` + `64K` head (`~0.69 GB` VRAM OOB); AVX2 FITQ CPU lane runs OOB |
| **1× 24 GB** (`RTX 3090/3090 Ti/A5000`) | `qwen4-4.2bpw` / `qwen4-3.4bpw` | Single-GPU All-VRAM | `VX_DFLASH2_MODEL`: `qwen4-dflash2-b16` *(or `qwen4-dmtp-b16` for `T=0.7`)* | Same-GPU Zero-Copy; `qwen4-3.4bpw` leaves extra headroom for long ctx / `mmproj` |
| **2× 12 GB PCIe** (`2× RTX 3060 / 3080 Ti`, No NVLink) | **`qwen4-3.4bpw`** *(Linux: `qwen4-4.2bpw` tight)* | **Pure-PCIe Auto-TP (`TP-2`)** | `VX_DFLASH2_MODEL`: **`qwen4-dflash2-b16`** *(saves `~0.8 GB` vs DMTP)* | Recommended `2× 12 GB` starting point for `TP-2` + `DFlash2` (`VX_DFLASH2_Q4=2` recommended when tight on Windows WDDM) |
| **2× 16–24 GB PCIe** (`2× RTX 3090 / A4000 / A5000`, No NVLink) | **`qwen4-5.1bpw`** *(or `qwen4-4.5bpw`; `qwen4-q8` on 48 GB)* | **Pure-PCIe Auto-TP (`TP-2`)** | `VX_DFLASH2_MODEL`: **`qwen4-dflash2-b16`** *(T=0/C8)* / **`qwen4-dmtp-b16`** *(T=0.7)* | High-precision All-VRAM `TP-2` + `B=16` drafter |
| **4× 16–24 GB PCIe / 2× 40–48 GB** (`A40 / A6000 / A100-40GB`) | `flash-3.4bpw` / `flash-4.2bpw` *(125.7B)* | **Auto-TP (`TP-4` / `TP-2`)** | `VX_DFLASH2_MODEL`: `flash-dflash2` *(T=0/C8)* / `flash-dmtp-b16` *(T=0.7)* | On `N+1` rigs with a spare card, pass `--stages <tp_ids>` + `VX_DFLASH2_DEVICE=<aux_id>` for dedicated async drafting |
| **1× 64–80 GB** (`CMP 170HX / A100-80GB`) | `flash-3.4bpw` *(64 GB)* / `flash-4.2bpw` *(80 GB)* | Single-GPU All-HBM | `VX_DFLASH2_MODEL`: `flash-dflash2` / `flash-dmtp-b16` | Or `qwen4-4.2bpw` (`697.1 tok/s`) / `qwen4-5.1bpw` (`653.6 tok/s`) + `qwen4-dflash2-b16` on `1× A100` |
| **2× 80 GB NVLink** (`2× A100-SXM4-80GB`) | `qwen4-4.2bpw` / `qwen4-5.1bpw` or `flash-4.2bpw` / `flash-5.1bpw` | **NVLink `TP-2`** | `VX_DFLASH2_MODEL`: `qwen4-dflash2-b16` / `flash-dflash2` *(T=0/C8)* or `qwen4-dmtp-b16` / `flash-dmtp-b16` *(T=0.7/Prose)* | Up to `799.8 tok/s` (Qwen4) / `552.5 tok/s` (Flash-Next) single-user; `1,314 tok/s` `C8` |

### 3. Which Drafter Should I Pick?
- **`DFlash2 B=16`** (`VX_DFLASH2_MODEL=<dir>` using `qwen4-dflash2-b16` or `flash-dflash2`): **Default recommendation.** Fastest for `T=0.0`, coding, structured output, Grammar JSON, and batched multi-user serving (`C8`); automatically skips loading unused `@embedded` MTP to save `~0.8 GB` VRAM.
- **`DMTP B=16`** (`VX_DFLASH2_MODEL=<dir>` using `qwen4-dmtp-b16` or `flash-dmtp-b16`): **Best for stochastic sampling (`T=0.7`) & creative prose / free JSON** (`+16–35%` faster than standalone DFlash2 at `T=0.7`). Requires a Native MTP head (`@embedded` or `--drafter mtp.vxd`) to condition `T1` before drafting `T2..T15` in parallel (disables automatically if no Native MTP drafter is available).
- **Native MTP Only** (unset `VX_DFLASH2_MODEL`; auto-discovered, or set `--drafter @embedded` / `VX_DRAFTER=@embedded` / `--drafter mtp.vxd`): Requires no separate DFlash2 checkpoint (budget VRAM for the MTP weights, KV cache, and runtime buffers); solid fallback for `PP` topologies or tight 8–12 GB single-GPU prose workloads.

See [profiles/ampere/README.md](profiles/ampere/README.md) for detailed per-card VRAM budgets, Pure-PCIe Auto-TP eligibility rules (`--parallel tp_ep`, `VX_TP_HOST_FP16`, `VX_DFLASH2_Q4`), and verified benchmark tables.

---

## Scope & Hardware Targets

- **Primary GA100 (`sm_80`) Targets**:
  - **NVIDIA A100 40 GB / 80 GB** (PCIe Gen4 x16 & SXM4 NVLink 3.0 `600 GB/s`, 108 SMs, 40 MB L2, 164 KB SMEM/SM, full-rate FP16/BF16 `m16n8k16` & INT8 `m16n8k32` Tensor Cores).
  - **Fully-Unlocked NVIDIA CMP 170HX 64 GB / 80 GB** (`sm_80` GA100 silicon: 70 SMs SW-unlock or 108–128 SMs VFI full-unlock, `~1,493–1,900 GB/s` HBM2e, 250W TDP, Gen1/Gen3 x4 or cap-modded Gen4 x16, no NVLink).
- **Consumer / Workstation Ampere (`sm_86`) First-Class Support**:
  - RTX 3050–3090 Ti / RTX A2000–A6000 / A40 share the `sm_86` ISA (full-rate `m16n8k32` INT8 TC, 100 KB SMEM/SM 2-stage `cp.async`) and are compiled by default alongside `sm_80` (`CX_CUDA_ARCH="80-real;86-real"`).
- **Platforms**:
  - **Linux `x86_64`** (`AVX2` / `AVX-VNNI` / `AVX-512`), **CUDA 12.9 or CUDA 13.x**, GCC `>= 13` or Clang `>= 17`.
  - **Windows `x86_64`** (MSVC 2022 + Ninja + CUDA 12.9 / 13.x, WDDM-safe VRAM headroom & clean pool lifecycle).
- **Models**: `Qwen3.8-Flash-Next` (`48L / 512E`) and `Qwen4-35B-A3B` (`40L / 256E`) (`general.architecture == "qwen4exp"`, all 38 weight formats `1.5–16 bpw`, centered on **FITQ-128** `FITQ_T2..T5` + **Native MTP / DFlash2 / DMTP**), plus **Mistral 5 / NemoChonk-Nano-95B-A7B-Preview** (`general.architecture == "mistral5"`, `40B` hybrid `GDP`/`DSA` + Latent Shortcut MoE, **GGUF FITQ-128 `58..63` + standard `Q8_0`/`BF16`/`F16`/`F32`** + **`mistral5_mtp`** sidecar).

---

## Quickstart

### 1. Build

#### Linux (`x86_64`, CUDA 12.9 / 13.x)
```bash
# Default AmpereXceed release build (GA100 sm_80 + Consumer/Workstation sm_86)
cmake -S . -B build-ampere -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-ampere -j

# Fast GA100-only cloud build (A100 / CMP 170HX only)
cmake -S . -B build-sm80 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_CUDA_ARCH=80-real -DVX_WERROR=ON
cmake --build build-sm80 -j

# Host-only build (CTest 13/13, vx sim, vx inspect, vx plan --cards; no GPU required)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```

#### Windows (`x86_64`, Visual Studio 2022 Build Tools + Ninja + CUDA 12.9 / 13.x)
```powershell
# Run from "x64 Native Tools Command Prompt for VS 2022" (with nvcc on PATH)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DCX_CUDA_ARCH="80-real;86-real"
cmake --build build-cuda --parallel 8

# Host-only unit test suite (13/13 CTest)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF
cmake --build build-host --parallel 8
ctest --test-dir build-host --output-on-failure
```

### 2. Pull Quantized Models & `B=16` Speculative Drafters
```bash
# List curated Hugging Face presets (FITQ-128 models + B=16 DFlash2 & DMTP drafters)
./build-ampere/vx pull --list

# Pull Qwen4-35B-A3B FITQ 4.2bpw + distilled B=16 DFlash2 (or qwen4-dmtp-b16 for best T=0.7)
./build-ampere/vx pull qwen4-4.2bpw --dir ./models/qwen4-4.2bpw
./build-ampere/vx pull qwen4-dflash2-b16 --dir ./models/qwen4-dflash2-b16
```

### 3. Kernel & Correctness Verification
```bash
# Synthetic GPU kernel self-check (0 failures expected on sm_80 & sm_86)
./build-ampere/vx gpu-kcheck --synthetic

# Reproducible prompt checksum integrity (72/72 files)
(cd benchmarks/prompts && sha256sum -c SHA256SUMS.txt)
```

### 4. Inspect, Plan, Chat, Bench, or Serve (with Optional `B=16` DFlash2 / DMTP)
```bash
./build-ampere/vx probe
./build-ampere/vx plan /path/to/model-00001.gguf --notice
./build-ampere/vx chat /path/to/model-00001.gguf --stages auto --lang-guard auto --temperature 0 --no-relax

# Serve with Pure-PCIe / NVLink Auto-TP + Same-GPU Zero-Copy DFlash2/DMTP (Linux & Windows)
VX_DFLASH2_MODEL=./models/qwen4-dflash2-b16 \
  ./build-ampere/vx serve ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080

# Pure prefill benchmark (f16 KV, standard vs long-context opt-in full-accel)
./build-ampere/vx-prefill prefill /path/to/model-00001.gguf --prompts benchmarks/prompts/qwen38_flash_next/en_16k.tok --kv f16 --context 16384 --opt-in pf_hi,pf_far --bench 4
```

---

## Precision Modes & Opt-In Controls

See [docs/PRECISION_MODES.md](docs/PRECISION_MODES.md) for full details on `--mode default|reproducible|exact`, strict lossless (`--no-relax`, `--disable relax`) vs default-on relaxed greedy acceptance, and opt-in features (`--opt-in kv_int8`, `--opt-in kv_k32`, `--opt-in gdn-fp16`, `--opt-in tail-vram`, `--opt-in pf_hi`, `--opt-in pf_far`, `--opt-in relax`).

## License
MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
