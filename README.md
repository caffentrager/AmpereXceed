# AmpereXceed

**English** · [한국어](README.ko.md) · [Hardware Profiles](profiles/ampere/README.md) · [Models & Drafters](docs/MODELS.md) · [Precision Modes](docs/PRECISION_MODES.md) · [CLI & Env Reference](docs/CLI_AND_ENV.md) · [Architecture](docs/ARCHITECTURE.md) · [Ampere Pack Guide](docs/ARCH_FORK_GUIDE.md)

[![Target: NVIDIA Ampere sm_80 + sm_86](https://img.shields.io/badge/Target-NVIDIA%20Ampere%20sm__80%20%2B%20sm__86-76B900.svg)](#scope--hardware-targets)
[![CUDA](https://img.shields.io/badge/CUDA-12.9%20%7C%2013.x-blue.svg)](#1-build)
[![Verified: A100 SXM4 + RTX 3060](https://img.shields.io/badge/Verified-A100%20SXM4%20%2B%20RTX%203060%2012GB-0D9488.svg)](#verified-hardware-benchmarks)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**AmpereXceed** is a standalone C++20/CUDA inference engine forked from **CUDAXceed** and specialized for **NVIDIA Ampere (`sm_80` + `sm_86`)** — **NVIDIA A100 (40/80 GB PCIe & SXM4 NVLink)**, **Fully-Unlocked NVIDIA CMP 170HX (64/80 GB HBM2e)**, and **Consumer/Workstation RTX 30-Series / A40 / A6000** — running **`qwen4exp`-family MoE models** (**Qwen3.8-Flash-Next 125.7B** and **Qwen4-35B-A3B**) with first-class **FITQ-128** (`FITQ_T2..T5`) quantization, **Native MTP / DFlash2 / DMTP** speculative decoding, **AVX2 rotated-activation CPU expert lane** for offload cards, prompt-aware `--lang-guard`, and an OpenAI/Ollama-compatible HTTP server.

> **Verified Status (`v0.3.2`)**: End-to-end verified on physical **1× & 2× NVIDIA A100-SXM4-80GB (NVLink 3.0, Linux, CUDA 13.0 `sm_80`)**, **1× NVIDIA RTX 3090 24GB (350 W, Linux, CUDA 12.9 `sm_86`)**, **2× RTX 3080 Ti (Pure-PCIe Auto-TP + DFlash2)**, and **RTX 3060 12GB (Windows WDDM + Threadripper 2970WX 64GB RAM, CUDA 13.5 `sm_86`)** — `gpu-kcheck 0 failure(s)`, `pf-kcheck 0 failure(s)`, CTest `13/13 PASS` (`-DVX_WERROR=ON`), `invariance_mismatches = 0`.
>
> **v0.3.2 Highlights**: **Bit-Exact Fast Grammar-Guided JSON** (`+10.2–16.2%` via `is_allowed()` + Lazy Greedy Grammar Walk — `337.8 tok/s` on RTX 3090 `4.2bpw`, `96.7%` of Free JSON), **Same-GPU `DMTP` Direct Zero-Copy Default** (`+9–23%` on `T=0.7` lossless sampling — `470.2 tok/s` KO Code on RTX 3090 `4.2bpw`), **RTX 3090 24GB Verified `657.2 tok/s` strict lossless / `9,007 tok/s` `4K pf_hi` prefill**, plus **DFlash2 `M=32` / Dynamic Low-VRAM Pareto Suite / `KvMode::Q4` / `sm_86+` Zero-cuBLAS Prefill**.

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

Measured on `v0.3.2` (`sparkDash EN + KO`, Best-of-3 excl. warmup, `f16 KV`, `invariance_mismatches = 0`, `exactly-once violations = 0`). `4.2bpw` runs **100.0% All-VRAM** (`misses = 0.0`, `4.2 GB` spare); `5.1bpw` holds **90.3% (`slots=8`) / 98.0% (`slots=2`) / 99.6% (prefill)** of routed experts in VRAM.

#### Qwen4-35B-A3B (`VX-Qwen4-35B-A3B-KO-FITQ`, `4.2bpw` / `5.1bpw`, `B=16` DFlash2 & DMTP)
| Workload (`sparkDash EN / KO`) | `4.2bpw` (`100%` VRAM) | `5.1bpw` (`90.3–98.0%` VRAM) | Notes |
|---|---:|---:|---|
| **EN Struct (`T=0.0`, `--no-relax`)** | **657.2 tok/s** *(TTFT 51 ms)* | **562.7 tok/s** *(TTFT 60 ms)* | Strict lossless (`E[τ]=9.48`, `94.3%` of 1× A100) |
| **KO Struct (`T=0.0`)** | **651.3 tok/s** *(TTFT 67 ms)* | **559.9 tok/s** *(TTFT 79 ms)* | `5.1bpw` `--slots 2`: `566.1 tok/s` (`med 564.2`) |
| **EN / KO Code (`T=0.0`)** | **605.9 / 570.8 tok/s** | **498.8 / 493.5 tok/s** | `E[τ]=8.1–8.3`; Native MTP `388.7 / 339.9` |
| **EN / KO Prose (`T=0.0`)** | **286.3 / 218.5 tok/s** | **269.0 / 239.7 tok/s** | Native MTP EN `281.6 / 249.5 tok/s` |
| **EN / KO Free JSON (`T=0.0`)** | **349.4 / 468.7 tok/s** | **300.6 / 433.8 tok/s** | Unconstrained JSON |
| **EN / KO Guided JSON (`T=0.0`)** | **337.8 / 336.0 tok/s** | **275.5 / 320.0 tok/s** | Bit-exact GBNF (`+10.2–16.2%` in `v0.3.2`) |
| **EN / KO Code (`T=0.7` Lossless)** | **423.9 / 470.2 tok/s** | **370.2 / 352.3 tok/s** | Same-GPU `DMTP B=16` (`+15.2%` KO in `v0.3.2`) |
| **EN / KO Prose (`T=0.7` Lossless)** | **180.2** *(D2)* · **171.3 / 148.6** *(DMTP)* | **157.2** *(D2)* · **154.3 / 153.8** *(DMTP)* | `DMTP` direct mode `+9.1–22.8%` in `v0.3.2` |
| **Multi-Request `C2 / C4 / C8` Struct** | **886.2 / 868.0 / 812.5 tok/s** | **770.1 / 751.1 / 712.9 tok/s** | Overlap-dec (`C2` steady `807.7 / 697.9 tok/s`) |
| **Pure Prefill `4K` (`pf_hi` / std)** | **9,007** *(2,921)* tok/s *(0.46 s)* | **7,968** *(2,716)* tok/s *(0.51 s)* | **`3.08× / 2.93×`** `sm_86` IMMA/QSA speedup |
| **Pure Prefill `16K` / `32K` (`pf_hi`)** | **8,039 / 7,789 tok/s** *(2.04 / 4.21 s)* | **7,245 / 7,044 tok/s** *(2.26 / 4.65 s)* | `vx-prefill`, `f16 KV`, `0 failure(s)` |

### 3. Consumer Ampere Offload — RTX 3060 12GB (`sm_86`, Windows WDDM, PCIe 3.0 x16 + 64 GB RAM)

Zero tuning flags required (100% out-of-the-box default). Features WDDM non-paging headroom guards and an **8-wide AVX2 rotated-activation `FITQ_T2..T5` CPU expert lane** (`210.9 us/row` on `FITQ_T4`, `11.9×` faster than scalar FWHT, `0` skipped chunks across `>1.1M` chunks).

#### Qwen4-35B-A3B `FITQ-4.2bpw` (`32.03 GB` model on `12 GB` VRAM, `f16 KV`)
| Workload (`sparkDash EN / KO`) | `DFlash2` OOB (`relax` / `--no-relax`) | `@embedded MTP` OOB (`relax` / `--no-relax`) | `T=0.7` Lossless (`D2` / `MTP`) |
|---|---:|---:|---:|
| **EN / KO Struct (`1→200`)** | **252.2 / 242.8** *(strict 245.6 / 241.0)* | 143.5 / 146.5 *(strict 148.0 / 144.9)* | **208.5 / 208.5** · 124.9 / 121.5 |
| **EN / KO Code (`binary_search`)** | **171.5 / 165.6** *(strict 131.4 / 164.8)* | 113.5 / 126.5 *(strict 120.7 / 123.1)* | **114.6 / 137.9** · 100.6 / 102.6 |
| **EN / KO Prose (`hash map`)** | 90.9 / 89.5 *(strict 83.9 / 76.8)* | **102.4 / 100.5** *(strict 95.3 / 92.0)* | 67.2 / 69.0 · **69.9 / 82.3** |
| **EN / KO JSON Free / Guided** | **126.4–149.4** / **131.1–115.7** | 121.7–125.3 / 100.0–98.7 | `invariance_mismatches = 0` |
| **Multi-Request `C2` (`N=2`, MTP OOB)** | — | **219.1** (Struct) / **164.3 tok/s** (Code) | `109.5` / `82.2 tok/s/user` |
| **Pure Prefill `4K` / `16K` (`f16 KV`)** | **`4K` `1,520.1 tok/s`** (`2.71 s`) | **`16K` `1,469.8` → `1,639.5 tok/s`** (`pf_far`, `10.01 s`) | `H2D 13.11 GB/s`, `GPU waited 0.000 s` |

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
- **Models**: `Qwen3.8-Flash-Next` (`48L / 512E`) and `Qwen4-35B-A3B` (`40L / 256E`) GGUF v2/v3 shards (`general.architecture == "qwen4exp"`), across all 38 weight formats (`1.5–16 bpw`, centered on **FITQ-128** `FITQ_T2..T5` + **Native MTP / DFlash2 / DMTP**).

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
