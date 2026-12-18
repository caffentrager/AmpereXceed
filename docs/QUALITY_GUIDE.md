# Generation Quality & Troubleshooting Guide (Foreign-Script Leaks, Garbled Words, Tool Calling)

If you observe unexpected Chinese/Japanese/Cyrillic characters, garbled words (e.g., broken Korean syllables or nonsense English words), or degraded tool calling when serving Qwen4 / Qwen3.8 models locally, **this guide explains the exact root causes fixed in `v0.4.0` and the verified settings to guarantee clean output.**

---

## 1. What `v0.4.0` Fixed Automatically (Out of the Box)

Controlled empirical audits on `Qwen4-35B-A3B` (`4.2bpw` / `2.2bpw`) and community long-context (32K–256K) verification identified **5 concrete causes** of quality degradation, all fixed in `v0.4.0`:

| Root Cause | Symptom Before `v0.4.0` | Fix in `v0.4.0` |
|---|---|---|
| **1. Unfiltered API default sampling (`T=1.0, top_p=1.0, top_k=0, min_p=0.0`)** | Clients that omit `top_p`/`top_k`/`min_p` (curl, agent harnesses, Open WebUI defaults) sampled raw 248K multilingual tail tokens: **292 foreign chars on `4.2bpw` / 580 on `2.2bpw`** across 4 short Korean prompts + gibberish words. | `vx serve` / `vx chat` now default to **`T=0.7, top_p=0.95, top_k=20, min_p=0.05`** (still 100% overridable via CLI or per-request JSON). Eliminates Cyrillic/Arabic/token-soup collapse AND boosts speculative acceptance. |
| **2. BF16 FWHT-128 per-row INT8 Dense Prefill (`VX_PF_Q8_MODE=2`)** | Crushed `Q8_0` dense weights (64 scales/row) and activations through BF16 Hadamard stages into 1 scale/row, doubling prefill KL (`0.0415 → 0.0744`, `p99 0.547 → 1.14`, first-token `|Δlp| 0.0023 → 0.1382`). | Default switched to **Exact `Q8_0→FP16` HMMA (`VX_PF_Q8_MODE=1`, `KL 0.0415 / |Δlp| 0.0042`)** on `sm_86+` and **cuBLAS FP16→FP32-acc (`|Δlp| 0.0023`)** on `sm_80`. `VX_PF_Q8_MODE=2` remains opt-in for peak prefill benchmarks. |
| **3. INT8 KV `dp4a` Q-INT8 Double Quantization (`--kv i8`)** | Quantizing RoPE/QK-norm queries to 64-elem INT8 in decode (`dense_ops.cuh`, `tree_ops.cuh`) and prefill (`pf_attn_gdn_sm86.cu`) caused `--kv i8` Korean drift and `ops.cuh` vs `tree_ops.cuh` mismatch. | Restored **exact FP32/FP16 `Q × dequant(K_i8)`** across decode, speculative verify, and default prefill (`VX_PF_QSA_SM86=2` keeps opt-in INT8-Q IMMA). Zero decode speed loss. |
| **4. Default-ON Greedy `--relax 0.30`** | `T=0` coding, tool-calling, and benchmarks silently substituted non-argmax tokens unless `--no-relax` was passed. | `--mode default` is now **strictly lossless (`relax=0`)** by default. Relaxed greedy acceptance moved to **`--mode fast`** (or explicit `--relax 0.30` / `VX_DEFAULT_RELAX=1`). |
| **5. Aggressive `VramBudget` Silent KV/Weight Downgrade** | On 20–24 GB GPUs at 32K–256K context, `kv_f16_share > 0.08` could silently step down `f16 KV → i8/q4 KV` or requantize dense/head weights. | Raised Rung 3 trigger (`0.08 → 0.14`) and added **`VX_AUTO_VRAM_PLAN=lossless`** (keeps all target-lossless Rung 1–2 drafter/staging savings while blocking every lossy KV/dense/head downgrade). |

---

## 2. Recommended Quality Recipes

### A. Everyday Clean Korean & English Serving (Recommended Default)
```bash
# Single-GPU 12-24 GB (default T=0.7, top_p=0.95, top_k=20, min_p=0.05, lossless T=0 verify)
VX_DFLASH2_MODEL=./qwen4-dflash2-b16 \
./vx serve ./VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --lang-guard auto --kv f16 --ctx 32768 --slots 2
```
- **When to enable `--lang-guard auto`**: Strongly recommended for **Korean/English-only chat, coding, and writing** (especially on `2.2bpw`–`3.4bpw` quantizations). It applies a GPU 1-bit ban mask on CJK Hanzi/Kana, Cyrillic, Arabic, Thai, Indic, and broken CJK UTF-8 lead bytes (`0xE4..0xE9`) across both target and speculative drafter heads — reducing foreign-script leaks to **strictly 0**.
- **When to keep `--lang-guard off` (default)**: If you write prompts in Korean/English that ask the model to **translate into or output Chinese, Japanese, Russian, or other scripts**, keep `--lang-guard off` (because `auto` only disables itself when the prompt itself contains a foreign script character).

### A-2. Optional Korean-Conversation-Only Soft English Penalty (`v0.4.1`, `--ko-en-penalty on`)
```bash
# Combine foreign-script guard (--lang-guard auto) with soft English prose penalty strictly on Korean chat turns:
VX_DFLASH2_MODEL=./qwen4-dflash2-b16 \
./vx serve ./VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --lang-guard auto --ko-en-penalty on --kv f16 --ctx 32768 --slots 2
```
- **Strictly `off` by default**: Zero extra VRAM, zero extra kernel launches, and 0% impact on English, coding, translation, or benchmarks unless opted in.
- **Opt-in toggle (`--ko-en-penalty on|<0..10>`, `VX_KO_EN_PENALTY`, or per-request `"vx_ko_en_penalty": 0|false|<float>`)**:
  - **Automatically scoped to Korean conversation turns only**: Steps aside (`0.0`) on English/non-Korean prompts, coding/SQL/JSON/markup prompts, explicit English/translation requests, grammar-guided requests, tool-calling requests, and `"Respond in English"` system directives.
  - **Preserves technical acronyms, brands, and SI units**: Subtracts `-1.5` (default) only from generic lowercase/Title-case Latin prose words (`counter`, `dryer`, `shelf`, etc.) identically across target, MTP, and DFlash2/DMTP heads, while leaving ALL-CAPS acronyms (`AI`, `GPU`, `API`, `VRAM`, `TV`, `KTX`), camelCase brands (`iPhone`, `OpenAI`, `mL`, `kWh`), and SI units (`cm`, `kg`, `ml`, `ms`, `GB`) completely untouched.

### A-3. Global English (`en` / `latin`) & Pure-Korean (`ko-only`) Language Profiles
```bash
# English-only serving + EN-specialized DFlash2-B16 (auto-selects vocab64k_en.txt / qwen4_en_vocab64k_ids.txt):
VX_DFLASH2_MODEL=./qwen4-en-dflash2-b16 \
./vx serve ./Qwen4-35B-A3B-FITQ-4.2bpw.gguf \
  --lang-guard auto-en --kv f16 --ctx 32768 --slots 2

# Pure-Korean chat (bans English/Latin letters on pure-Korean prompts; auto-steps aside on English/code prompts):
./vx serve ./VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --lang-guard auto-ko-only --kv f16 --ctx 32768 --slots 2
```
- **Supported profiles (`--lang-profile ko-en|en|latin|ko` or shorthand `--lang-guard auto-en|force-en|auto-latin|force-latin|auto-ko-only|force-ko-only`)**:
  - `ko-en` (default): keeps Hangul + English/Latin + code/math/Greek/emoji; bans CJK/Kana/Cyrillic/Arabic/Thai/Indic/Hebrew/Vietnamese. Pasted CJK fullwidth punctuation (`【】，《》。`) remains banned in output without disarming `auto`.
  - `en`: strict English + ASCII + code/math/Greek/emoji (also bans Hangul & accented European Latin); automatically prefers pure-English 64K draft vocabularies (`vocab64k_en.txt`, `assets/qwen4_en_vocab64k_ids.txt`, `assets/qwen38fn_en_vocab64k_ids.txt`).
  - `latin`: Western/European Latin + English + code/math/emoji (bans Hangul/CJK/Kana/Cyrillic/etc.); also prefers pure-English 64K draft vocabularies.
  - `ko`: pure-Korean chat (bans Latin alphabet letters in addition to foreign scripts; ignores chat-template role headers `system/user/assistant/tool/developer` after `<|im_start|>` and requires at least one Hangul token in `auto` mode).

### B. Zero-Drift Long Context & Tool Calling (24K–256K)
```bash
# Keep target model, KV, and dense/head weights 100% lossless while retaining Rung 1-2 drafter VRAM savings:
VX_AUTO_VRAM_PLAN=lossless VX_DFLASH2_MODEL=./qwen4-dflash2-b16 \
./vx serve ./VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --kv f16 --ctx 65536 --slots 1 --lang-guard auto
```
- **Keep `--kv f16` whenever VRAM permits**: INT8 KV (`--kv i8`) has roughly `~10–13×` higher KL than a `4.2–4.5bpw` FITQ model itself. Use `--kv i8` only when extending context beyond what `f16 KV` can fit (`v0.4.0`'s exact FP32-Q fix makes `--kv i8` dramatically cleaner than `v0.3.2`).
- **Avoid `--opt-in pf_far` / `--mode fast` on long-context precision tasks**: `pf_far` prunes far-context MoE experts and can soften retrieval/Korean nuance past 16K tokens.
- **Avoid low-bit `2.2–2.8bpw` for precision Korean prose or complex tool calling**: `4.2bpw` (`FITQ_T4`) or `5.1bpw` (`FITQ_T5`) has `10×` lower quantization KL than `2.2bpw`.

### C. Reference / Bit-Exact Verification Mode
```bash
# Zero lossy kernels on Ampere (sm_80 / sm_86) including FITQ models:
./vx serve ./model.gguf --mode lossless

# Bitwise batch-invariant serving with F16 KV and hilo prefill:
./vx serve ./model.gguf --mode reproducible
```

---

## 3. Client / Frontend Checklist (Open WebUI, SillyTavern, OpenClaw, Agent Harnesses)

Even with `v0.4.0`'s safe server defaults, **many GUI clients explicitly send `"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0` in every JSON payload**, which overrides server defaults! Check your client preset:
1. **Chat / Writing / General**: `temperature = 0.7`, `top_p = 0.80–0.95`, `top_k = 20`, `min_p = 0.05` (for high-temperature creative writing `T=0.9–1.2`, enable **`top_nsigma = 1.0–1.5`** to suppress tail noise without hurting diversity; add **`xtc_probability = 0.5, xtc_threshold = 0.1`** to reduce clichés).
2. **Coding / Tool Calling / Agents**: `temperature = 0.0–0.3`, `top_p = 0.90`, `top_k = 20`, `min_p = 0.05`.
3. **Never send `top_p = 1.0` + `top_k = 0` + `min_p = 0.0` with `temperature >= 0.8`** on a 248K-vocab multilingual MoE model — tail noise will inevitably inject stray CJK/Cyrillic/garbage tokens.
4. **Keep `repetition_penalty = 1.0` (avoid `>= 1.15` on Korean)**: high `repetition_penalty` penalizes Korean particles (`은/는/이/가`) and induces coined words or Hanzi detours; use `--dry-multiplier 0.6` (`dry_multiplier: 0.6`) and `--repeat-stop 64` instead to stop phrase loops cleanly.
5. **Keep the GGUF's native chat template** unless you have verified a custom template does not alter `<think>` or tool-call tags.
