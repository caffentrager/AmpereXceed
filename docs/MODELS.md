# Companion Models, Drafters & 3-Tier Memory Regimes

AmpereXceed natively runs **`qwen4exp`-family MoE GGUF v2/v3** models and **`mistral5` (`NemoChonk-Nano-95B-A7B-Preview`) GGUF v2/v3** models (other GGUF architectures are rejected with an explicit error):

- **Qwen3.8-Flash-Next (125.7B MoE, `qwen4exp`)**: `48` layers, `H = 2560`, `512` routed / `10` active + `1` shared expert, `d.ff = 640`, `248,320` vocab, all 38 weight formats (`1.5–16 bpw`, centered on **FITQ-128** `FITQ_T2..T5`), external `mtp.vxd` (`1.89 GB`) and optional `B=16` `DFlash2` / `DMTP` drafters (`1.20–1.23 GB`).
- **Qwen4-35B-A3B (35B MoE, `qwen4exp`)**: `40` layers, `H = 2048`, `256` routed / `8` active + `1` shared expert, `d.ff = 512`, `248,320` vocab, all 38 weight formats, `@embedded` or external `mtp.vxd` / `.gguf` drafter, optional `B=16` `DFlash2` / `DMTP` drafters (`790–807 MB`, `L20/24/28/32/36` `attn_mix` taps), optional `mmproj-*.gguf` ViT vision projector, and prompt-aware `--lang-guard off|auto|force`.
- **Mistral 5 / NemoChonk-Nano-95B-A7B-Preview (95B MoE / 7B Active, `mistral5`)**: `40` blocks (`30` Gated Delta Product `GDP` + `10` Sparse MQA+DSA `16Q/1KV` with `top_k=2048` indexer; `4` Dense smooth-tanh-clamped `ReLU²` FFN + `28` Latent Shortcut MoE [`512` routed / `10` active, `latent=768`, `d.ff=4096`] + `8` mixer-only blocks), `H = 3072`, `3`-stream wide residual, `262,144` Tekken v15 vocabulary (`tekken` / `tekken-num3`, rank-based BPE, `[THINK]` / `[TOOL_CALLS]` / `[CALL_ID]` / `[ARGS]`), native Ampere **GGUF FITQ-128 (`FITQ_T2..T5`, types `58..63`)** and **standard GGUF (`Q8_0` / `BF16` / `F16` / `F32`)** with zero load-time swizzling, plus optional `mistral5_mtp` speculative sidecar GGUF (depth `1..3`).

---

## 1. Qwen3.8-Flash-Next Catalog (`Hugging Face: karwin7664`)

### A. Calibration-Free GGUF-Native FITQ-128 Ladder (`2.2 → 5.1 bpw`, Zero Imatrix)
All 7 tiers retain dense projections (`2.8B`) in `Q8_0` and routers in `BF16`, encode MoE routed experts in `FITQ_T2..FITQ_T5` (`58..63`), bundle universal `mtp.vxd` (`1.89 GB`), and pair with the shared `28.80 GB` RAM-resident `IQ4_NL` PLE shard.

| Hugging Face Repository (`karwin7664`) | Core Size (`bpw`) | MoE Recipe (`SQNR`) | `KL_mean` vs `Q8_0` (`95%` Cluster CI) | Recommended VRAM Tier |
|---|---:|---|---:|---|
| [VX-P6-Uncensored-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.2bpw) | `37.43 GB` (`2.38`) | `FITQ_T2` (`10.48 dB`) | `0.06735` `[0.0505, 0.0881]` | `48 GB` (or `40 GB` tight / offload) |
| [VX-P6-Uncensored-FITQ-2.8bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.8bpw) | `47.50 GB` (`3.02`) | `FITQ_T2P5 / T3` (`13.1/15.9 dB`) | `0.03017` `[0.0239, 0.0370]` | `64 GB` (`1× 64 GB`, `4× 16 GB`, `2× 32 GB`) |
| **[VX-P6-Uncensored-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw)** | `55.04 GB` (`3.50`) | `FITQ_T3 / T3P5` (`15.9/19.2 dB`) | **`0.01506` `[0.0112, 0.0196]`** | **`64 GB` Quality Flagship (`1× 64 GB CMP 170HX` / `3× 24 GB`)** |
| [VX-P6-Uncensored-FITQ-3.7bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.7bpw) | `60.08 GB` (`3.82`) | `FITQ_T3P5` (`19.18 dB`) | `0.00962` `[0.0074, 0.0121]` | `64–80 GB` |
| **[VX-P6-Uncensored-FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.2bpw)** | `67.63 GB` (`4.30`) | `FITQ_T4` (`22.24 dB`) | `0.00742` `[0.0054, 0.0097]` | **`80 GB` (`1× A100-80GB` / `80 GB CMP 170HX`)** |
| [VX-P6-Uncensored-FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.5bpw) | `72.66 GB` (`4.62`) | `FITQ_T4 / T5` (`22.2/28.0 dB`) | `0.00558` `[0.0040, 0.0073]` | `80–96 GB` (`1× A100-80GB`) |
| [VX-P6-Uncensored-FITQ-5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-5.1bpw) | `82.73 GB` (`5.26`) | `FITQ_T5` (`27.95 dB`) | `0.00290` `[0.0021, 0.0038]` | `96–160 GB` (`2× 80 GB` / `2× 64 GB`) |

### B. Standard & Non-Linear (`NL3` / `NL4`) Catalog
- `NL3-XXS` (`46.5 GB`), [VX-P6-Uncensored-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256) (`55.5 GB`), `T4-IQ4XS-IQ4NL` (`70.6 GB`), `NL4` (`71.3 GB`), `T5-Q5K-Q51` (`90.8 GB`), `T6-Q6K-Q80` (`114.2 GB`), `Q8_0` (`133.7 GB`), and full `BF16`/`F16` (`251.5 GB`).

---

## 2. Qwen4-35B-A3B FITQ-128 Ladder (`2.2 → 5.1 bpw`)

| Hugging Face Repository (`karwin7664`) | Core Size (`+ 11.52 GB` RAM PLE) | MoE Recipe | `KL_mean` vs `KO-Q8_0` (`95%` Cluster CI) | Recommended VRAM Tier |
|---|---:|---|---:|---|
| [VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw) | `12.46 GB` | `FITQ_T2` | `0.51530` `[0.4609, 0.5677]` | `1× 16 GB` All-VRAM (or `8–12 GB` `VR` offload) |
| [VX-Qwen4-35B-A3B-KO-FITQ-2.8bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.8bpw) | `15.15 GB` | `FITQ_T2P5 / T3` | `0.28141` `[0.2438, 0.3269]` | `1× 24–32 GB` / `2× 12–16 GB` |
| [VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw) | `17.16 GB` | `FITQ_T3 / T3P5` | `0.17944` `[0.1566, 0.2062]` | `1× 24–32 GB` / `2× 12–16 GB` |
| [VX-Qwen4-35B-A3B-KO-FITQ-3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.7bpw) | `18.50 GB` | `FITQ_T3P5` | `0.12514` `[0.1105, 0.1400]` | `1× 24–40 GB` |
| **[VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw)** | `20.52 GB` | `FITQ_T4` | `0.08303` `[0.0680, 0.0997]` | **`1× 24–40 GB` / `2× 12–16 GB` PCIe TP / `12 GB` Offload** |
| **[VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw)** | `21.86 GB` | `FITQ_T4 / T5` | **`0.07574` `[0.0626, 0.0899]`** | **`1× 32–40 GB` / `2× 16–24 GB` Flagship** |
| [VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw) | `24.54 GB` | `FITQ_T5` | `0.04593` `[0.0365, 0.0568]` | `1× 40–80 GB` (`A100`) / `2× 24 GB` |
| [VX-Qwen4-35B-A3B-KO-Q8_0](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-Q8_0) | `38.1 GB` | `Q8_0` | `0.00000` (reference) | `1× 48–80 GB` / `2× 24 GB` |

- Community third-party `Qwen4-35B-A3B` GGUFs (e.g., `IQ4_XS`..`Q8_0` + `mtp-Qwen4-35B-A3B-Q8_0.gguf`) and `@embedded` MTP drafters are supported natively.
- Drafter lookup order: `--drafter <file.vxd|file.gguf|@embedded>` → `VX_DRAFTER` → `@embedded` → adjacent `mtp.vxd` / `qwen38fn_mtp.vxd`.

---

## 3. Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`, `general.architecture == "mistral5"`)

AmpereXceed includes a dedicated native Ampere (`sm_80` + `sm_86`) execution engine for **`mistral5`** models:

- **Supported Quantization Formats**:
  - **GGUF-native FITQ-128 (`FITQ_T2..FITQ_T5`, GGML types `58..63`)**: zero load-time swizzling; native 2-stage `cp.async.cg.16B` + `dp4a` decode (`KS=4` Split-K on Down), `32`-cell (`4` N-tile) `mma.m16n8k32` INT8 Tensor Core prefill, and exact rotated FP32 mode (`--mode exact` / `--mode lossless`).
  - **Standard GGUF (`Q8_0`, `BF16`, `F16`, `F32`)**: native Ampere direct INT8 Tensor Core (`mma.m16n8k32`, `VX_M5_Q8_IMMA=1`) dense `Q8_0` prefill GEMM (with single-quantization split-output `gate+up` / `QKV` fusion; `VX_M5_Q8_IMMA=0` falls back to FP16 dequant + cuBLAS FP32-accum, or `Q8_0` `dp4a` GEMV when cuBLAS is unavailable/capturing), native `BF16` (`CUDA_R_16BF`) cuBLAS for `BF16` weights, `128`-bit `uint4` FP16/BF16 GEMV + FP16 MoE router (`VX_M5_ROUTER_F32=0`), and grammar-masked fused `Q8_0` LM head argmax (`16`-warp warp-reduced argmax without materializing the `262,144`-float logit buffer during greedy/constrained decode).
- **Native Ampere Core Kernels & Full 7-Mode KV Quantization**:
  - Compact `-39%` HBM WY Gated Delta Product (`GDP`, `H_h = 3` Householder updates) with `mma.m16n8k16` FP16->FP32 Tensor Core prefill, native `mma.m16n8k16` `16×64` tiled Tensor Core DSA indexer prefill scorer + deterministic top-k (`2048`) radix select, fused Wide-Residual write + next-layer (dual-)read + RMSNorm, smooth tanh-clamped `ReLU²` `(c·tanh(x/c))²`, and **all 7 KV precision modes** (`--kv f32|f16|k32|k16v8|i8|k8v4|q4|auto`, including NVFP4 + `256`-pt Hadamard `Q4` KV and automatic low-VRAM budget planner compression).
- **Memory & Multi-GPU Execution**:
  - Direct contiguous VRAM upload (`0` load-time repacking), pinned host RAM or zero-copy `mmap` (`VX_M5_MMAP_OFFLOAD=1` / automatic fallback) expert offloading for single-GPU cards (`8–80 GB`), single-pass GPU-sliced resident MoE (`cap_limit` scaling without host sync), low-VRAM (`<= 14 GiB`) scratch scaling, and multi-GPU `TP+EP` (`--stages 0,1,...` / `--stages auto`, up to 8 GPUs) with double-buffered ping-pong `LL8` AllReduce (`VX_M5_LL8=1`, IOMMU-safe `ll8=host` default on PCIe / direct BAR1 P2P on pure NVLink via `VX_M5_P2P=auto`, optional FP16 `LL8` wire via `VX_M5_LL8_F16=1`, standard non-LL8 P2P uses FP16 in default mode / FP32 in `exact`/`reproducible`) and CUDA Graph decode + MTP KV warmup capture (`VX_M5_GRAPH=1`).
- **Native `mistral5_mtp` Speculative Decoding & Zero-Copy GPU Sampling**:
  - Auto-discovers the sidecar GGUF listed in `mistral5.mtp.file` (or override via `--drafter <mtp.gguf>` / disable via `--no-drafter` or `--draft 0`), supporting depth `1..3` chain drafting, **Lossless Grammar Jump** (`VX_GRAMMAR_JUMP=1`), GPU logit penalties + masked fused argmax + 3-pass radix Top-K (eliminating full-vocab D2H during constrained, sampled, and relaxed verification), control-token protection, and OpenAI `logprobs`/`top_logprobs`.
- **Tekken v15 Serving Dialect**:
  - Exact 7-class Unicode pre-tokenizer (`tekken` & `tekken-num3` right-aligned 3-digit chunking), rank-based BPE when `tokenizer.ggml.merges` is absent, single-BOS handling, `[THINK]...[/THINK]` reasoning extraction, multi-call `[TOOL_CALLS]name[CALL_ID]id[ARGS]{...}` streaming & non-streaming parsing, and strict JSON Schema (`strict: true`) tool-calling GBNF constraints. (Text-only architecture: `--mmproj` and `image_url` requests fail cleanly with explicit errors.)

---

## 4. Speculative Drafters (`DFlash2` / `DMTP`, `B=16` & `B=8`, `qwen4exp`)

All drafters below run on **both Linux and Windows** (Same-GPU Zero-Copy co-location, dedicated Aux GPU, NVLink `TP+EP`, or Pure-PCIe Auto-TP) with automatic 128K EN+KO / 64K KO compact head selection, chunked 4096-row head loading, zero-copy pinned-RAM `token_embd` on `<= 13.5 GB` GPUs (`VX_DFLASH2_HOST_EMB=auto`), and automatic `Q4_1` runtime compression on `< 10 GiB` Volta+ GPUs (`VX_DFLASH2_Q4=auto`, override with `0..5`).

| Target Model | Hugging Face Repository (`karwin7664`) | `vx pull` Preset | Type / Block | Size | Notes |
|---|---|---|---|---:|---|
| **Qwen4-35B-A3B** | **[Qwen4-35B-A3B-KO-DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16)** | `qwen4-dflash2-b16` | DFlash2 `B=16` | `790 MB` | **Recommended** (`T=0.0`, C8 batched, `E[τ]` up to `10.7`) |
| **Qwen4-35B-A3B** | **[Qwen4-35B-A3B-KO-DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16)** | `qwen4-dmtp-b16` | DMTP `B=16` | `807 MB` | **Best for `T=0.7` & Prose** (`+16–35%` lossless sampling, pairs with `@embedded` MTP) |
| **Qwen4-35B-A3B** | [Qwen4-35B-A3B-KO-DMTP-v4](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4) | `qwen4-dmtp-v4` | DMTP `B=8` | `807 MB` | Legacy `B=8` bilingual DMTP |
| **Qwen3.8-Flash-Next** | **[vx-p6-ko-dflash2-gen3](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3)** | `flash-dflash2` | DFlash2 `B=16` | `1.20 GB` | **Recommended** (`E[τ]=12.8–13.5` on structured/code, C8 batched) |
| **Qwen3.8-Flash-Next** | **[vx-p6-ko-dmtp-b16](https://huggingface.co/karwin7664/vx-p6-ko-dmtp-b16)** | `flash-dmtp-b16` | DMTP `B=16` | `1.23 GB` | **Best for `T=0.7` & Free JSON** (pairs with `mtp.vxd`) |
| **Qwen3.8-Flash-Next** | [vx-p6-ko-dmtp](https://huggingface.co/karwin7664/vx-p6-ko-dmtp) | `flash-dmtp` | DMTP `B=8` | `1.23 GB` | Legacy `B=8` bilingual DMTP |

---

## 5. 3-Tier Memory Regimes & Bundled Assets
- **`V` (All-VRAM)**: Aggregate VRAM fits all routed experts + dense layers + KV cache (`0` misses).
- **`VR` (VRAM + Pinned Host RAM)**: GPU(s) paired with pinned NUMA host RAM.
- **`VRS` (VRAM + RAM + NVMe/SATA SSD)**: Low-RAM setups streaming cold experts from SSD.
- **Bundled Assets**: `assets/qwen38fn_popularity.txt`, `assets/qwen4_popularity.txt`, `assets/qwen38fn_vocab64k_ids.txt`, `assets/qwen38fn_enko_vocab128k_ids.txt`, `assets/qwen4_ko_vocab64k_ids.txt`, and `assets/qwen4_enko_vocab128k_ids.txt` are installed under `share/amperexceed/assets/` (and auto-discovered by `vx`, `vx-serve`, `vx-spec`, and `DFlash2`/`DMTP`).
