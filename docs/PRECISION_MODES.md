# Precision Modes & Default-On Lossy Optimizations

AmpereXceed separates numerical precision into five explicit runtime presets (`--mode exact|lossless|reproducible|default|fast`, or `VX_MODE`) and prints every active lossy optimization in its startup notice (`vx plan --notice`, `vx serve`, `vx chat`).

---

## 1. Mode Summary

| Mode | KV Cache Default | Greedy Speculative `relax` | Autotuning & Work-Stealing | Kernel Selection Gate |
|---|---|---|---|---|
| **`--mode fast`** | `f16` *(auto `i8`/`q4` under VRAM squeeze)* | **ON** (`R=0.30, prose=0.10`, individually overridable via `--no-relax`) | Enabled | Bundles `pf_hi` + `pf_far` + `pf_lastdead` + `relax` (all individually overridable) |
| **`--mode default`** *(default)* | `f16` *(auto `i8`/`q4` under VRAM squeeze; set `VX_AUTO_VRAM_PLAN=lossless` to block lossy rungs)* | **OFF (strictly lossless `R=0`)**; opt in via `--mode fast`, `--relax 0.30`, or `VX_DEFAULT_RELAX=1` | Enabled | `Precision::Exact` + quality-gated `Lossy` (`pf_hi` clean HMMA/cuBLAS on `sm_80+`) + `gpu-kcheck` compat |
| **`--mode reproducible`** | `f16` | **OFF** (rejected if requested) | Disabled (fixed R-bucket batch-invariant reduction) | Deterministic `Exact` / compat kernels (`hilo` prefill; draft depth defaults to `0`) |
| **`--mode lossless`** | **`f32`** (enforced) | **OFF** (rejected if requested) | Disabled | Zero lossy kernels (`hilo` prefill, `f32` KV, no `hc_q8`/`tail_skip`) + `kcheck`-verified lossless formats (`FITQ`/`NL4`) on Ampere `sm_80`/`sm_86` |
| **`--mode exact`** | **`f32`** (enforced) | **OFF** (rejected if requested) | Disabled | **Only** `Precision::Exact` entries verified `KL <= 0.001` on certified architectures (currently `sm_70`; on Ampere use `--mode lossless`, `--mode reproducible`, or `VX_ALLOW_CROSS_ARCH_EXACT=1` [unverified]) |

---

## 2. Details of `--mode default` Lossy Entries

All default-on approximations below were measured against the CPU FP32 reference on Volta `sm_70` (~6,400 positions, compared against the `--mode exact` gate of `KL <= 0.001`):

- **Runtime Kernel Approximations**:
  - `FP16` KV cache (`KL = 0.00678`)
  - `pf_gdn_gch` chunked FP16-state GDN prefill recurrence with lossless FP32 overflow fallback (`KL = 0.01233`)
  - `hc_q8` INT8 Hyper-Connection state mixing (`KL = 0.0266`)
  - `h6_combine_u` fused MoE combine + Hyper-Connection decoder (`KL = 0.00043..0.00067` across `R = 1..8`)
  - `hc3` INT8-activation grouped MoE experts on `IQ2_*` / `IQ3_*` / `NL3` / `FITQ` (`KL = 0.0436` measured on `IQ3`; `FITQ` shares the `dp4a` path pending dedicated KL certification; `Q8_0` via `VX_HC3_Q8=1` and `IQ4_XS`/`Q4_K` via `VX_HC3_IQ4_Q4K=1` are OFF by default)
  - `fitq-dense-dp4a` INT8 `dp4a` GEMV for `FITQ` dense weights in `Mode::Default` (automatically switched to exact FP32 in `Mode::Reproducible`, `Mode::Exact`, batch-invariant runs, and `vx gpu-kcheck` FP32 checks; pending dedicated KL certification)
- **Offloading-Only Pruning (Automatically OFF When All Experts Fit in VRAM)**:
  - `q2_r7` cold-expert window tail-skip when offloading (`fv < 0.98`, `KL = 0.0556`)
  - `cpu-act-q8` host AVX2 INT8 activations for `IQ`-family routed experts on `<= 20 GiB`, SSD-tier, or narrow-link (`<= 4.5 GB/s`) offloading (`KL = 0.0164`)
  - `s3_tail_depth_r6` tree-depth cold-miss pruning strictly on non-tier `13..20 GiB` cards with `0.15 <= fv < 0.38` (`KL = 0.0740`) and `q2_live_r7` SSD demand-miss tail-skip (`KL = 0.0459`)
- **Dynamic Low-VRAM Pareto Compression (`VX_AUTO_VRAM_PLAN=1`, Automatically OFF on Surplus / Tier 0 GPUs and OFF in `exact`/`reproducible`)**:
  - When `(model footprint + requested KV/state + workspace)` exceeds usable VRAM in non-reproducible `--mode default`, the budget planner applies progressively stronger memory-saving rungs (reflected identically in `vx plan`, `vx plan --notice`, `vx serve`, and `vx bench`):
    - **Rung 1–2 (Zero-loss)**: DFlash2/DMTP `host_emb` + `host_cb` zero-copy pinned RAM, compact S3 staging (`<= 48`), `s3:grow`, and async `ws_lend`.
    - **Rung 3–4 (KV compression)**: automatic `kv_int8` (`-45.6%` KV) and `kv_q4` (NVFP4 + 256-pt Hadamard, `-67.7%` KV) plus 1-buffer S4 prefill (`pf_1buf`).
    - **Rung 5 (Severe squeeze)**: DFlash2 Q4 + 64K vocab head (target verification stays lossless) and load-time `Q8_0` dense/head K-quant requantization (`dense_rq` `Q5_K`/`Q4_K`, `head_rq` `Q6_K`/`Q5_K`).
  - **How to opt out (three distinct scopes)**:
    - **Pin KV precision only**: `--kv f16` (locks KV cache to FP16 while keeping non-KV rungs such as `pf_1buf`, DFlash2 host tables/Q4, or `dense_rq`/`head_rq` under `VX_AUTO_VRAM_PLAN=1`).
    - **Block automatic lossy compression (KV + weight RQ)**: `--disable kv_int8,kv_q4,dense_rq,head_rq` or `--disable all` (keeps FP16 KV and original `Q8_0` dense/head weights; lossless rungs such as DFlash2 `host_emb`/`host_cb` or `pf_1buf` remain eligible).
    - **Disable the entire dynamic planner (all rungs 1–5)**: set `VX_AUTO_VRAM_PLAN=0`, or run with `--mode reproducible` / `--mode exact`.
- **Short-Prefill `CertainChain` Routing**:
  - Active only in non-reproducible `--mode default` (bypassed in `reproducible`/`exact` whenever S4 is available). Non-SSD RAM offload auto-calibrates in `32..256` (override via `VX_PF_SHORT_MAX`); SSD-tier defaults to `32`; all-VRAM `TP+EP`/`Hybrid` uses `VX_PF_TPEP_SHORT_MAX` (default `256`).

---

## 3. Speculative Verification: Strict Lossless vs Relaxed Greedy

- **Strict Lossless Verification** (**Default ON** in `--mode default`, and always enforced under `--no-relax`, `--mode lossless`, `--mode exact`, `--mode reproducible`, `temperature > 0`, or grammar-constrained output such as `json_schema`, `json_object`, GBNF, or forced `tool_choice`):
  - Only tokens matching the target model's exact argmax (or exact rejection-sampling distribution for `temperature > 0`) are accepted.
- **Relaxed Greedy Acceptance (`--relax 0.30`, `prose=0.10`)**:
  - **OFF by default in `--mode default` (since `v0.4.0`)** to eliminate silent token substitutions in coding, tool calling, and Korean/English generation.
  - **Auto-ON in `--mode fast`** (or opt in via `--relax 0.30` / `VX_DEFAULT_RELAX=1` in `--mode default`).
  - **Not strictly lossless**: accepts a draft token when the target model assigns it high probability within the threshold (`0.30` general / `0.10` prose).
  - **How to disable even in `--mode fast`**: pass `--no-relax`, `--relax 0`, `--disable relax`, set `VX_DEFAULT_RELAX=0`, or pass `"vx_relax": 0` per HTTP request.

### Concurrent Speculative Depth Rules
- `TP+EP` full-VRAM caps `2..4` active decoders to `<= 3` draft nodes and `>= 5` to `<= 1`.
- Non-`TP+EP` single-lane (`residency >= 0.45`) caps `3..4` decoders to `<= 1` and `>= 5` to `0` by default (`VX_SERVE_MULTI_SPEC=1` unlocks `<= 1` for `5..8` when non-tier `residency >= 0.80`).
- 2-lane `PP` offloading (`residency < 0.999`) caps `>= 3` decoders per lane (`>= 5` total) to `0` by default (`VX_SERVE_MULTI_SPEC=1` unlocks `<= 1` for `3..4` per lane when `residency >= 0.80` and `rows >= 8`). Low-residency offloading (`residency < 0.45`) stays at `0` for `>= 3` decoders.

---

## 4. Explicit Opt-In Lossy Features (Rejected in `exact`/`lossless`/`reproducible`)

- `--opt-in kv_int8` (with explicit `--kv i8`): INT8 KV cache (`v0.4.0` uses exact FP32/FP16 `Q × dequant(K_i8)` by default — no Q-INT8 double-quantization drift; `VX_PF_QSA_SM86=2` re-enables opt-in INT8-Q IMMA prefill)
- `--opt-in kv_q4` (with explicit `--kv q4`): 4-bit NVFP4 + 256-pt Hadamard KV cache (`-71.9%` KV payload)
- `--opt-in kv_k32` (with `--kv k32`): FP32 K + FP16 V KV cache
- `--opt-in gdn-fp16`: IEEE FP16 GDN recurrent state compression (`VX_GDN_STATE_FP16=1` requires `--opt-in gdn-fp16`)
- `--opt-in tail-vram`: allow tail-skip on VRAM-resident experts
- `--opt-in pf_hi`: single-pass FP16 Tensor-Core prefill (default-on across `sm_80+` in `--mode default` using clean `Q8_0→FP16` HMMA / cuBLAS FP32-acc; set `VX_PF_Q8_MODE=2` for opt-in FWHT-128 per-row INT8 peak prefill speed; disable via `--disable pf_hi`)
- `--opt-in pf_far` / `--pf-far-topk N` / `--pf-far-near N`: far-context prefill MoE top-k pruning (bundled in `--mode fast`, OFF in `--mode default`)
- `--route-tau F` (`VX_ROUTE_TAU`): dynamic MoE routing gate threshold `w_k < tau * sum(w)` preserving top-1 expert
- `--opt-in relax`: lifts the `0.30` floor for aggressive `--relax` / `"vx_relax"` thresholds

---

## 5. `--mode exact` Certified Kernel Coverage (`KL <= 0.001` on `sm_70`)

- `gemv` (10 formats): `Q6_K`, `BF16`, `F32`, `Q2_0`, `IQ3_S`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q8_0`, `IQ4_NL`
- `pf_gemm_hilo` (14 GGUF + `NL3_32`/`NL3_8` + 3 `_L4` formats): `F32`, `BF16`, `Q8_0`, `IQ4_NL`, `Q2_0`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`
- `expert_gate_up` (9 formats): `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q8_0`, `NL3_32`, `NL3_8`
- `expert_down` (3 formats): `IQ4_NL`, `Q2_0`, `Q8_0`
- `AVX2` host CPU offload: `s3_cpu_gu` (9 formats) / `s3_cpu_down` (3 formats)
- Architecture forks (such as `AmpereXceed` `sm_80`) register per-architecture `Precision::Exact` certifications via `src/arch/<pack>/arch_registry_hook.cpp` once reference KL gates are verified on physical hardware.
- Remaining `Precision::Unverified` formats (including `FITQ_T2..T5` pending end-to-end KL certification) require `--verify` in `--mode exact`, or run out of the box in `--mode default` / `--mode reproducible` after passing `vx gpu-kcheck`.
