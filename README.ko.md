# AmpereXceed (한국어)

[English](README.md) · **한국어** · [품질 & 외국어 혼입 해결 가이드](docs/QUALITY_GUIDE.ko.md) · [하드웨어 프로필](profiles/ampere/README.md) · [모델 & 드래프터](docs/MODELS.md) · [정밀도 모드](docs/PRECISION_MODES.md) · [CLI & 환경변수](docs/CLI_AND_ENV.md) · [아키텍처](docs/ARCHITECTURE.md) · [Ampere 팩 가이드](docs/ARCH_FORK_GUIDE.md)

[![Target: NVIDIA Ampere sm_80 + sm_86](https://img.shields.io/badge/Target-NVIDIA%20Ampere%20sm__80%20%2B%20sm__86-76B900.svg)](#주요-타깃-하드웨어)
[![CUDA](https://img.shields.io/badge/CUDA-12.9%20%7C%2013.x-blue.svg)](#빠른-시작)
[![Verified: A100 + RTX 3090 + RTX 3060](https://img.shields.io/badge/Verified-A100%20%2B%20RTX%203090%20%2B%20RTX%203060-0D9488.svg)](#실기-하드웨어-벤치마크)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**AmpereXceed**는 **CUDAXceed**에서 분기된 **NVIDIA Ampere (`sm_80` + `sm_86`) 전용** C++20/CUDA 추론 엔진입니다. **NVIDIA A100 (40/80 GB PCIe·SXM4 NVLink)**, **풀언락 NVIDIA CMP 170HX (64/80 GB HBM2e)**, 그리고 **소비자/워크스테이션 RTX 30시리즈 · A40 · A6000**에서 **`qwen4exp` 계열 MoE 모델**(**Qwen3.8-Flash-Next 125.7B**, **Qwen4-35B-A3B**) 및 **`mistral5` 모델**(**Mistral 5 / NemoChonk-Nano-95B-A7B-Preview**)을 **자체 양자화 `FITQ-128` (`FITQ_T2..T5`)**, **Native MTP · `mistral5_mtp` · DFlash2 · DMTP** 투기 디코딩, 오프로드용 **AVX2 회전 활성화 CPU 전문가 레인**, 프롬프트 인지형 `--lang-guard`, OpenAI/Anthropic/Ollama 호환 HTTP 서버와 함께 구동합니다.

> **v0.6.0 신기능 (Mistral 5 / NemoChonk-Nano-95B 네이티브 Ampere 지원)**: `general.architecture == "mistral5"` (`40`블록: `30 GDP + 10 Sparse MQA+DSA`, `4 Dense ReLU² + 28 Latent Shortcut MoE [512E/10A] + 8 Mixer-only`) 전용 `sm_80`/`sm_86` 네이티브 엔진을 추가했습니다. 로드 타임 리패킹 없는 **GGUF FITQ-128 (`58..63`) + 표준 GGUF (`Q8_0`/`BF16`/`F16`/`F32`)**, `mma.m16n8k16` WY GDP 프리필, `mma.m16n8k32` FITQ IMMA 프리필, 2-stage `cp.async.cg.16B`+`dp4a` 디코드, 퓨즈드 `Q8_0` LM 헤드 argmax, 핀드/제로카피 `mmap` 오프로드(`VX_M5_MMAP_OFFLOAD`), 멀티 GPU `TP+EP` (`LL8` AllReduce + CUDA Graphs), `mistral5_mtp` 투기 디코딩, 및 **Tekken v15** rank-BPE + `[THINK]`/`[TOOL_CALLS]`/`strict:true` 서빙을 완비했습니다.
>
> **실기 검증 완료 (`v0.5.2` → `v0.6.0`)**: **1× & 2× NVIDIA A100-SXM4-80GB (NVLink 3.0, Linux, CUDA 13.0 `sm_80`)**, **1× NVIDIA RTX 3090 24GB (350 W, Linux, CUDA 12.9 `sm_80+sm_86`)**, **2× RTX 3080 Ti (Pure-PCIe Auto-TP + DFlash2)**, 및 **RTX 3060 12GB (Windows WDDM + Threadripper 2970WX 64GB RAM, CUDA 13.5 `sm_86`)** 실기 검증 통과 — `gpu-kcheck 0 failure(s)` (7종 KV + Mistral 5 합성 스위트 전수 통과), CTest `13/13 PASS` (`-DVX_WERROR=ON`, `PASS 59`), `invariance_mismatches = 0`, 실시간 한국어·영문 OOB 외국어 혼입 **`0건`**.
>
> **v0.5.0 신기능 (M1–M6 통합 마일스톤)**: **Suffix Decoding 2.0** (`SharedSuffixPool` 256K 링, `--no-drafter` 코드 편집 **`+43.5%` `T=0.0` / `+41.2%` `T=0.7`**, 드래프터 VRAM 0 MB), **비대칭 KV (`--kv k16v8` `-23%`, `--kv k8v4` `-57%`) + `Q4` TurboQuant 1-bit QJL 잔차 보정** (3.4K 문서 탐색 **F16과 100% 일치**), **Radix `HiCache` L2 RAM 강등 + L3 NVMe 영속 프리픽스 캐시 (`--prefix-cache-dir`)** (서버 재시작 후에도 3.4K TTFT **`5.4×`** 가속, 100% 무손실 일치), **단일 GPU 비동기 CPU 오버랩 스케줄러 (`VX_ASYNC_OVERLAP`)**, **S3 VRAM L1 `S3-FIFO`/`LRFU` & S4 프리필 캐시 재사용**, 그리고 **HOBBIT 혼합정밀 오프로딩 (`--opt-in hobbit`) + 런타임 GGUF LoRA (`--lora`, `/v1/lora`) + 무중단 모델 Hot-Swap (`POST /v1/models/swap`, `vx ctl swap`)**.
>
> **v0.4.2**: **무손실 Grammar/Tool Jump-Forward** (`--no-drafter` Guided JSON `+22~24%`), **네이티브 Anthropic Messages API (`POST /v1/messages` + `/v1/messages/count_tokens`)**, 및 **`Top-N-Sigma` (`--top-nsigma`) · `XTC` (`--xtc-probability`) 샘플러**.
>
> **v0.4.1**: **한국어 대화 전용 영문 혼입 억제 옵션 (`--ko-en-penalty on`, 기본 `off`, 기본 강도 `1.5`)** — 한국어 대화 턴에만 불필요한 영문 산문 단어를 소프트 감산하고 대문자 약어·단위(`AI`, `GPU`, `VRAM`, `cm`)는 100% 보존하며 영문·코딩·JSON·번역·툴콜 턴에서는 자동 비활성화됩니다 ([품질 해결 가이드](docs/QUALITY_GUIDE.ko.md)).
>
> **v0.4.0 주요 신기능**: **5대 품질·정밀도 근본 수정**(안전 OOB 기본 샘플링 `T=0.7/top_p=0.95/top_k=20/min_p=0.05`로 외국어 혼입 `292자 → 0자`, 정밀 `Q8→FP16`/cuBLAS 프리필 기본화, `--kv i8` 정확 FP32-Q 복원, `--mode default` 엄격 무손실 기본, `VX_AUTO_VRAM_PLAN=lossless` + [품질 해결 가이드](docs/QUALITY_GUIDE.ko.md)), **`sm_80+` 통합 `pf_hi` OOB 프리필**(RTX 3090 OOB `2.64×` `7,715 tok/s` / 옵트인 `9,163`, RTX 3060 `+87%` `2,843 tok/s`), **SM 인지 Grouped-MoE FITQ & S3 라우트 퓨전**(`T=0.7` 산문 `+39~49%`, RTX 3090 `C2 907.2 / C4 895.5 / C8 832.6 tok/s`, RTX 3060 `2.2bpw` `C8 1,032.3 / 1,126.7 tok/s`), **OOB 경량 `DMTP` 다이어트**(`-426 MB` VRAM, `5.1bpw` KO 코드 `T=0.7` `+24.1%`), **동적 유휴 슬롯 대여(`slot_lend`)**, **`--mode exact|lossless|reproducible|default|fast` & `--route-tau`**, 및 **`5.5×` 고속 9-TU 병렬 빌드**.

---

## 실기 하드웨어 벤치마크

모든 디코드 수치는 표준 **`sparkDash (EN)` + `sparkDash-KO`** 세트([`benchmarks/prompts/qwen4_35b/`](benchmarks/prompts/README.md)) 기준 **워밍업 제외 Best-of-3 (`--reps 4`)**, `invariance_mismatches = 0`으로 측정했습니다. 순수 프리필은 `vx-prefill` (`f16 KV`)로 TTFT와 분리 측정했습니다.

### 1. NVIDIA A100-SXM4-80GB (`1×` & `2× NVLink 3.0`, `sm_80`, All-HBM)

#### Qwen4-35B-A3B (`VX-Qwen4-35B-A3B-KO-FITQ`, `4.2bpw` / `5.1bpw`, `f16 KV`, `B=16` DFlash2 & DMTP)
| 워크로드 (`sparkDash EN / KO`) | `2× NVLink` (`4.2bpw` / `5.1bpw`) | `1× A100 80GB` (`4.2bpw` / `5.1bpw`) | 비고 |
|---|---:|---:|---|
| **EN 구조화 (`T=0.0`, `--no-relax`)** | **799.8** / 765.4 tok/s | **697.1** / 653.6 tok/s | 엄격 무손실 (`E[τ]=9.85`) |
| **KO 구조화 (`T=0.0`)** | 770.7 / **796.0 tok/s** | 667.1 / 650.3 tok/s | `5.1bpw` 엄격 무손실 `795.1 tok/s` |
| **EN / KO 코드 (`T=0.0`)** | **736.9–788.2** / **764.9–755.0 tok/s** | **710.2–641.2** / 641.1–609.7 tok/s | `E[τ]=9.1–10.7` |
| **EN 코드 (`T=0.7` 무손실 샘플링)** | **673.9–698.3 tok/s** | **590.9–558.5 tok/s** | 자체 증류 `DMTP B=16` (`+16–27%`) |
| **EN / KO 산문 (`T=0.0`)** | **375.3–364.2** / **333.7–337.2 tok/s** | 312.2–309.6 / 282.4–265.7 tok/s | `E[τ]=2.7–3.5` |
| **EN / KO 산문 (`T=0.7` 무손실 샘플링)** | **370.8–304.3** / **260.8–254.5 tok/s** | 305.6–286.4 / 210.5–223.6 tok/s | `DMTP` DFlash2 대비 `+35%` (`E[τ]=4.02`) |
| **EN / KO 자유 JSON (`T=0.0`)** | **520.0–434.0** / **576.0–553.7 tok/s** | 451.9–377.7 / 478.0–429.5 tok/s | 비제약 JSON 생성 |
| **EN / KO Grammar JSON (`T=0.0`)** | **379.2–328.9** / **356.1–347.0 tok/s** | 347.7–294.8 / 335.3–320.1 tok/s | JSON Schema GBNF 무손실 |
| **다중 요청 `C8` 구조화 (8명 동시)** | **1,314 / 1,275 tok/s** *(steady 1,194/1,156)* | **946.9 / 913.2 tok/s** | Batched `DFlash2`, 유저당 `149 tok/s` |
| **순수 프리필 `4K` (`pf_hi`)** | **18,237 / 17,667 tok/s** *(0.23 s)* | **13,247 / 12,776 tok/s** *(0.31 s)* | `vx-prefill`, `f16 KV`, `0 fail` |
| **순수 프리필 `16K` (풀가속 / 표준)** | **18,952** *(16,470)* / **18,512** *(15,833)* | **14,028** *(11,894)* / **13,897** *(11,534)* | `0.86 s` (2×) / `1.17 s` (1×) |
| **순수 프리필 `32K` (풀가속 / 표준)** | **18,809** *(15,893)* / **18,429** *(14,981)* | **14,176** *(11,424)* / **13,999** *(11,155)* | `1.74 s` (2×) / `2.31 s` (1×) |

#### Qwen3.8-Flash-Next 125.7B (`VX-P6-Uncensored-FITQ`, `4.2bpw` KL `0.0074` & `5.1bpw` KL `0.0029`, `100%` 무손실)
| 워크로드 (`sparkDash EN / KO`) | `2× NVLink` (`4.2bpw` / `5.1bpw`) | `1× A100 80GB` (`4.2bpw` / `5.1bpw`) | 비고 |
|---|---:|---:|---|
| **EN / KO 구조화 (`T=0.0`)** | 522.1–530.1 / **552.5–547.0 tok/s** | 429.1–352.7 / **453.7–378.2 tok/s** | `E[τ]=12.8–13.5` (`R=12`, `B=16`) |
| **EN / KO 코드 (`T=0.0`)** | 504.2–**522.1** / 474.9–**521.5 tok/s** | 417.7–362.8 / 383.6–373.3 tok/s | `T=0.7` EN 코드 `475.6 / 458.8 tok/s` |
| **EN / KO 산문 (`T=0.0`)** | **297.5**–266.5 / **232.0**–223.5 tok/s | 233.4–207.7 / 186.0–140.5 tok/s | `T=0.7` `213.9 / 220.8 tok/s` (`DMTP` KO +18.5%) |
| **EN 자유 JSON / KO Grammar JSON** | **449.4–437.2** / **368.4–330.0 tok/s** | 357.0–295.8 / 272.9–245.3 tok/s | `DMTP` 자유 JSON `+33%` |
| **다중 요청 `C8` 구조화 (8명 동시)** | **819.6 / 782.8 tok/s** *(steady 740.5/705.4)* | **531.0 tok/s** *(4.2bpw)* | Batched `DFlash2`, 유저당 `92.6 tok/s` |
| **순수 프리필 `4K` (`pf_hi`)** | **10,421 / 10,015 tok/s** *(0.39 s)* | **7,106** / 3,280* tok/s | *5.1bpw 단일 80GB는 RAM 오프로드 |
| **순수 프리필 `16K` / `32K` (풀가속)** | **11,888 / 11,811 tok/s** *(4.2bpw)* | **8,261 / 8,361 tok/s** *(4.2bpw)* | `5.1bpw` 2×: `11,510 / 11,432 tok/s` |

### 2. 소비자 플래그십 Ampere — 1× NVIDIA RTX 3090 24GB (`sm_86`, 350 W, Linux, PCIe 4.0 x16)

**`v0.4.0`** 실측(`sparkDash EN + KO`, 워밍업 제외 Best-of-3, **100% OOB 엄격 무손실 기본값** `relax_r=0.00`, `f16 KV`, `gpu-kcheck 0 fail`, `invariance_mismatches = 0`, 실시간 한국어·영문 품질 감사 **외국어 혼입 `0건`**). `4.2bpw`는 **100.0% All-VRAM**(`misses = 0.0`)으로 구동되며, `5.1bpw`는 라우티드 전문가 **`93.6~93.8%` (`slots=8`, OOB 경량 DMTP `q4=2`) / `99.6%` (프리필)**가 VRAM에 상주합니다.

#### Qwen4-35B-A3B (`VX-Qwen4-35B-A3B-KO-FITQ`, `4.2bpw` / `5.1bpw`, `B=16` DFlash2 & OOB 경량 DMTP)
| 워크로드 (`sparkDash EN / KO`, OOB 무손실) | `4.2bpw` (`100%` VRAM) | `5.1bpw` (`93.6–99.6%` VRAM) | 비고 |
|---|---:|---:|---|
| **EN 구조화 (`T=0.0`, OOB 무손실)** | **636.6 tok/s** *(TTFT 52 ms)* | **544.0 tok/s** *(TTFT 62 ms)* | `relax=0` 기본 OOB (`DMTP` 5.1bpw `483.0 tok/s`) |
| **KO 구조화 (`T=0.0`, OOB 무손실)** | **639.3 tok/s** *(TTFT 67 ms)* | **541.6 tok/s** *(TTFT 81 ms)* | 엄격 무손실 (`invariance = 0`) |
| **EN / KO 코드 (`T=0.0`, OOB 무손실)** | 493.6 / **605.0 tok/s** | 487.3 / **514.1 tok/s** | KO 코드 `v0.3.2` 대비 **`+6.0% / +4.2%`** |
| **EN / KO 산문 (`T=0.0`, OOB 무손실)** | 222.9 / **230.8 tok/s** | 243.7 / 214.2 tok/s | KO 산문 `4.2bpw` **`+5.6%`** |
| **EN 자유 JSON (`T=0.0`)** | **393.2 tok/s** *(TTFT 80 ms)* | **333.4 tok/s** *(TTFT 96 ms)* | `v0.3.2` 대비 **`+12.5% / +10.9%`** |
| **EN / KO Grammar JSON (`T=0.0`)** | **370.2 / 356.5 tok/s** | **308.1 / 326.8 tok/s** | 비트동일 GBNF (**EN `+9.6% / +11.8%`**) |
| **EN / KO 코드 (`T=0.7` 무손실 `DMTP`)** | **462.3 / 526.3 tok/s** | **347.8 / 437.1 tok/s** | **`+9.1% / +11.9%`** (`4.2bpw`), **`+24.1%` KO** (`5.1bpw` OOB) |
| **EN / KO 산문 (`T=0.7` 무손실)** | **263.1 / 202.4** *(D2)* · **239.0 / 221.1** *(DMTP)* | **227.5 / 190.6 tok/s** *(DMTP OOB)* | `v0.3.2` 대비 **`+39.5% ~ +48.8%`** 도약! |
| **다중 요청 `C2 / C4 / C8` 구조화** | **907.2 / 895.5 / 832.6 tok/s** | **716.4 / 741.6** *(C2/C4)* | Overlap-dec (`4.2bpw` `C2` steady **`863.0`**, **`+6.8%`**; 전 구간 신기록!) |
| **순수 프리필 `4K` OOB (`Q8→FP16` / `MODE=2`)** | **7,715** *(9,163)* tok/s *(0.53 s)* | **6,904** *(8,005)* tok/s *(0.59 s)* | `v0.3.2` OOB 대비 **`2.64× / 2.54×`** (FWHT 대비 KL `2×` 정밀) |
| **순수 프리필 `16K` / `32K` OOB** | **6,992 / 6,819 tok/s** *(8,160 / 7,909)* | **6,377 / 6,248 tok/s** *(7,302)* | `vx-prefill`, `f16 KV`, `0 failure(s)` |

### 3. 소비자 Ampere 오프로드 — RTX 3060 12GB (`sm_86`, Windows WDDM, PCIe 3.0 x16 + 64 GB RAM)

**`v0.4.0`** 별도 튜닝 플래그 없는 **100% OOB 엄격 무손실 기본값** 기준입니다(`relax_r=0.00`, `f16 KV`, 실시간 한국어·영문 품질 감사 **외국어 혼입 `0건`**). Windows WDDM 비페이징 VRAM 가드, Rung 2 타깃 무손실 `DFlash2 Q4=2` + OOB 경량 `DMTP`, **8-wide AVX2 회전 활성화 `FITQ_T2..T5` CPU 전문가 레인**(`11.9×` 가속)이 기본 동작합니다.

#### Qwen4-35B-A3B `FITQ-4.2bpw` (`32.03 GB` 모델을 `12 GB` VRAM에서 구동, `f16 KV`)
| 워크로드 (`sparkDash EN / KO`, OOB 무손실) | `DFlash2` OOB (`T=0.0` 무손실) | OOB 경량 `DMTP` | `v0.3.2` 엄격 무손실 대비 |
|---|---:|---:|---|
| **EN / KO 구조화 (`1→200`)** | **255.0 / 256.3 tok/s** *(TTFT 155 ms)* | **231.6 tok/s** *(EN 구조화)* | **`+3.8% / +6.3%`** (`DMTP` `-426 MB` VRAM OOB) |
| **EN / KO 코드 (`binary_search`)** | **157.8 / 218.7 tok/s** | — | **`+20.1% / +32.7%`** |
| **EN / KO 산문 (`hash map`)** | **99.8 / 83.5 tok/s** | — | **`+19.0% / +8.7%`** |
| **EN 자유 JSON / EN·KO Grammar JSON** | **159.4** / **151.6 · 167.0 tok/s** | — | 자유 **`+26.1%`** / Grammar **`+15.6% · +44.3%`** |
| **EN / KO 산문 (`T=0.7` 무손실)** | **90.0 tok/s** *(EN)* | **90.8 / 78.8 tok/s** | EN **`+34.0% / +35.0%`**, KO **`+14.1%`** |
| **순수 프리필 `4K` / `16K` OOB (`f16 KV`)** | **`4K` `2,843.1 tok/s`** *(1.44 s)* | **`16K` `2,658.4 tok/s`** *(6.16 s)* | **`+87.0% / +80.9%`** OOB (`H2D 13.0 GB/s`, `0 fail`) |

- **12 GB 다중 요청 `C8` 서빙 (`FITQ-2.2bpw` 순정 OOB, 8명 동시)**: **`1,032.3 tok/s` steady (`129.0 tok/s/유저`, `1,126.7 tok/s` overlap-dec)** — 단일 RTX 3060 12 GB에서 `1,000+ tok/s` 돌파!
- **RTX 3060 12GB 추가 FITQ 티어 검증 (`@embedded MTP` 순정 OOB, `EXIT=0`)**:
  - `FITQ-2.2bpw` (`FITQ_T2`, 전문가 `73.5%` VRAM 상주): **EN/KO 구조화 `188.1 / 187.1`**, **코드 `159.1 / 167.3`**, **산문 `100.8 / 106.1 tok/s`** (`TTFT 170 ms`, CPU 청크 `152.3 us/row`).
  - `FITQ-5.1bpw` (`FITQ_T5`): **EN/KO 구조화 `138.4 / 137.1`**, **코드 `98.0 / 102.3`**, **산문 `85.5 / 74.4 tok/s`** (CPU 청크 `235.9 us/row`).

---

## GPU 구성별 최적 조합 가이드 (`TP+EP` + `DFlash2` / `DMTP`)

실제 추론 속도는 **양자화 티어 × 병렬 모드 × 투기 드래프터** 조합에 따라 **`2×~3×`**까지 차이가 납니다. 특히 **NVLink가 없는 2장 이상 PCIe 멀티 GPU**에서는 아래 원칙이 핵심입니다.

### 1. 2장 이상 멀티 GPU 핵심 원칙: `PP` 대신 All-VRAM `TP+EP` + `DFlash2`/`DMTP` 우선 고려
- **왜 `TP+EP` + `DFlash2`가 `PP`보다 압도적으로 빠른가?**
  - `DFlash2` / `DMTP`는 타깃 모델의 5개 중간 레이어 히든 탭(`Qwen4-35B`: `L20/24/28/32/36`, `Flash-Next`: `L5/15/25/35/45`)을 한 랭크에서 모두 수집해야 합니다.
  - **파이프라인 병렬(`PP`)** 및 **Hybrid**는 레이어가 카드별로 나뉘어 `VX_DFLASH2_MODEL`을 붙일 수 없으므로 사용 가능한 MTP 드래프터가 있으면 **1-레이어 Native MTP로 폴백**됩니다(MTP 드래프터가 없으면 타깃 단독 디코딩).
  - 반면 **`TP+EP`**(NVLink 없는 **Pure-PCIe Auto-TP** 포함)는 모든 레이어를 전 카드가 함께 실행하므로 종단 TP 랭크에서 5개 탭을 모두 수집해 **`B=16` `DFlash2`/`DMTP`를 활성화**할 수 있습니다(`PP` + `@embedded MTP` 대비 **`+47~80%`**, 코드·구조화 워크로드 최대 **`2×+`** 향상).
- **`--stages auto`의 Pure-PCIe `TP+EP` 자동 우선 평가 조건**: **`VX_DFLASH2_MODEL=<드래프터 폴더>`**와 함께 **`--stages auto`**를 지정하면, Pure-PCIe TP 조건(`K ∈ {2, 4}`, `min_link >= 6.0 GB/s`, `min_spd >= 0.70 × max_spd`, VRAM 동질성 — DFlash2 우대 시 완화 — 및 랭크별 라우팅 전문가 `100%` 상주 `expert_vram == expert_total`)을 충족하는 후보에 **`0.70×` 실효 지연 우대**를 적용해 플래너의 비용·동률 비교에서 유리할 때 `TP+EP`를 자동 선택합니다. *(PLE 테이블은 가용 메모리와 배치 정책에 따라 호스트 RAM, SSD 또는 VRAM에 배치됩니다.)* 단, `--stages auto`는 계획 또는 멀티 GPU 초기화 실패 시 단일 GPU로 폴백할 수 있으므로 `TP+EP`를 엄격히 요구하려면 `--stages 0,1 --parallel tp_ep`처럼 장치 목록을 함께 지정하세요.
- **2× 12 GB / 2× 16 GB 소비자 GPU 핵심 팁**:
  - `TP+EP`는 각 카드의 전문가 슬라이스가 **`100%` VRAM에 상주**해야 활성화됩니다. 큰 양자화로 `PP`·오프로드에 빠지는 것보다 **FITQ 티어를 한 단계 낮춰 All-VRAM `TP-2` + `DFlash2 B=16`을 켜는 편이 체감 속도가 훨씬 빠릅니다.**
  - 단독 **`DFlash2` (`qwen4-dflash2-b16`)**는 미사용 `@embedded` MTP 자동 로드를 생략해 **VRAM을 `~0.8 GB` 절약**하며, VRAM이 빠듯할 때 **`VX_DFLASH2_Q4=2`**를 추가하면 드래프터 가중치를 **비대칭 4비트(`Q4_1` 계열)**로 런타임 압축해 KV 캐시 여유를 더 확보할 수 있습니다.

### 2. 내 GPU 구성별 추천 시작 조합표

> 실제 상주율과 KV 여유 공간은 컨텍스트 길이·Windows 커밋/WDDM 한도·드래프터 초기화 피크에 따라 달라지므로, `vx serve` 최종 기동 출력에서 `engine` 표시가 `(TP-EP-2)` 또는 `(TP-EP-4)`인지, 이후 `falling back to single card` 경고가 없는지, 그리고 최종 `dflash2: LIVE engine loaded` (`B=16` / `dmtp`) 로그가 출력됐는지 함께 확인하세요.

| GPU 구성 | 추천 모델 (`vx pull`) | 병렬 모드 | 추천 드래프터 | 실전 운영 팁 |
|---|---|---|---|---|
| **1× 8–12 GB** (`RTX 3060/3070/3080`) | `qwen4-4.2bpw` *(8 GB는 `qwen4-2.2bpw` 선택 가능)* | 단일 GPU `VR` 오프로드 | `VX_DFLASH2_MODEL`: `qwen4-dflash2-b16` *(코드/구조화)*; 또는 Native MTP (`VX_DFLASH2_MODEL` 미설정, `--drafter @embedded`) *(산문)* | 저VRAM 자동 최적화(`<= 13.5 GB` `VX_DFLASH2_HOST_EMB=auto` 제로카피 RAM 임베딩, `< 10 GiB` `VX_DFLASH2_Q4=2` + `64K` 헤드 자동 적용 → 8 GB에서 `~0.69 GB` VRAM 무설정 구동); AVX2 FITQ CPU 레인 자동 동작 |
| **1× 24 GB** (`RTX 3090/3090 Ti/A5000`) | `qwen4-4.2bpw` / `qwen4-3.4bpw` | 단일 GPU All-VRAM | `VX_DFLASH2_MODEL`: `qwen4-dflash2-b16` *(또는 `T=0.7`용 `qwen4-dmtp-b16`)* | 단일 GPU Zero-Copy; 긴 컨텍스트·`mmproj` 병행 시 `qwen4-3.4bpw` 권장 |
| **2× 12 GB PCIe** (`2× RTX 3060 / 3080 Ti`, NVLink 없음) | **`qwen4-3.4bpw`** *(Linux: `qwen4-4.2bpw` 타이트)* | **Pure-PCIe Auto-TP (`TP-2`)** | `VX_DFLASH2_MODEL`: **`qwen4-dflash2-b16`** *(DMTP 대비 `~0.8 GB` 절약)* | `2× 12 GB` `TP-2`+`DFlash2` 추천 시작 조합 (Windows WDDM 여유 부족 시 `VX_DFLASH2_Q4=2` 권장) |
| **2× 16–24 GB PCIe** (`2× RTX 3090 / A4000 / A5000`, NVLink 없음) | **`qwen4-5.1bpw`** *(또는 `qwen4-4.5bpw`; 48 GB는 `qwen4-q8` 가능)* | **Pure-PCIe Auto-TP (`TP-2`)** | `VX_DFLASH2_MODEL`: **`qwen4-dflash2-b16`** *(T=0/C8)* / **`qwen4-dmtp-b16`** *(T=0.7)* | 고정밀 All-VRAM `TP-2` + `B=16` 드래프터 권장 조합 |
| **4× 16–24 GB PCIe / 2× 40–48 GB** (`A40 / A6000 / A100-40GB`) | `flash-3.4bpw` / `flash-4.2bpw` *(125.7B)* | **Auto-TP (`TP-4` / `TP-2`)** | `VX_DFLASH2_MODEL`: `flash-dflash2` *(T=0/C8)* / `flash-dmtp-b16` *(T=0.7)* | 여분 카드가 있으면(`N+1`) `--stages <TP카드>` + `VX_DFLASH2_DEVICE=<보조GPU>`로 전용 비동기 드래프팅 |
| **1× 64–80 GB** (`CMP 170HX / A100-80GB`) | `flash-3.4bpw` *(64 GB)* / `flash-4.2bpw` *(80 GB)* | 단일 GPU All-HBM | `VX_DFLASH2_MODEL`: `flash-dflash2` / `flash-dmtp-b16` | 또는 `1× A100`에서 `qwen4-4.2bpw` (`697.1 tok/s`) / `qwen4-5.1bpw` (`653.6 tok/s`) + `qwen4-dflash2-b16` |
| **2× 80 GB NVLink** (`2× A100-SXM4-80GB`) | `qwen4-4.2bpw` / `qwen4-5.1bpw` 또는 `flash-4.2bpw` / `flash-5.1bpw` | **NVLink `TP-2`** | `VX_DFLASH2_MODEL`: `qwen4-dflash2-b16` / `flash-dflash2` *(T=0/C8)* 또는 `qwen4-dmtp-b16` / `flash-dmtp-b16` *(T=0.7/산문)* | 단일 요청 `799.8` (Qwen4) / `552.5 tok/s` (Flash-Next), `C8` `1,314 tok/s` |

```bash
# 예시: 2× 12GB PCIe (RTX 3060 / 3080 Ti × 2) 추천 시작 실행 (All-VRAM TP-2 + DFlash2 B=16)
./build-ampere/vx pull qwen4-3.4bpw --dir ./models/qwen4-3.4bpw
./build-ampere/vx pull qwen4-dflash2-b16 --dir ./models/qwen4-dflash2-b16
VX_DFLASH2_MODEL=./models/qwen4-dflash2-b16 VX_DFLASH2_Q4=2 \
  ./build-ampere/vx serve ./models/qwen4-3.4bpw/VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw-00001-of-00002.gguf \
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080
```

### 3. 드래프터 선택 한눈에 보기
- **`DFlash2 B=16`** (`VX_DFLASH2_MODEL=<폴더>`, `qwen4-dflash2-b16` 또는 `flash-dflash2`): **기본 추천.** `T=0.0`, 코딩, 구조화 출력, Grammar JSON, 다중 요청(`C8`) 최강. 미사용 `@embedded` MTP 생략으로 VRAM `~0.8 GB` 절약.
- **`DMTP B=16`** (`VX_DFLASH2_MODEL=<폴더>`, `qwen4-dmtp-b16` 또는 `flash-dmtp-b16`): **`T=0.7` 무손실 샘플링·창작 산문·자유 JSON 최강**(`T=0.7`에서 DFlash2 대비 `+16~35%`). Native MTP(`@embedded` 또는 `--drafter mtp.vxd`)의 `T1` 예측을 조건으로 `T2..T15`를 병렬 생성(Native MTP가 없으면 DMTP 비활성화).
- **Native MTP 단독** (`VX_DFLASH2_MODEL` 미설정; 자동 탐색 또는 `--drafter @embedded` / `VX_DRAFTER=@embedded` / `--drafter mtp.vxd`): 추가 VRAM 부담 최소. `PP` 분할 환경이나 8–12 GB 단일 카드 산문 위주 사용에 적합.

세부 VRAM 계산, Pure-PCIe Auto-TP 판정 조건(`--parallel tp_ep`, `VX_TP_HOST_FP16`, `VX_DFLASH2_Q4`) 및 하드웨어별 실측표는 [profiles/ampere/README.md](profiles/ampere/README.md)를 참고하세요.

---

## 주요 타깃 하드웨어

- **GA100 (`sm_80`, 주력)**:
  - **NVIDIA A100 40/80 GB** (PCIe Gen4 x16 / SXM4 NVLink 3.0 `600 GB/s`, 108 SMs, 40 MB L2, 164 KB SMEM/SM, 풀레이트 FP16/BF16 `m16n8k16` & INT8 `m16n8k32` Tensor Core)
  - **풀언락 CMP 170HX 64/80 GB** (동일 GA100 `sm_80` 다이, 70 SM SW 언락 / 108~128 SM VFI 풀언락, `~1,493–1,900 GB/s` HBM2e, 250W TDP, PCIe x4 또는 캡모드 Gen4 x16, NVLink 없음)
- **소비자/워크스테이션 Ampere (`sm_86`, 기본 동시 지원)**:
  - RTX 3050~3090 Ti / RTX A2000~A6000 / A40 (`sm_86`, 풀레이트 INT8 TC, 100 KB SMEM/SM) — 기본 `CX_CUDA_ARCH="80-real;86-real"`로 Linux & Windows 즉시 실행 가능.

## 빠른 시작

### Linux (`x86_64`, CUDA 12.9 / 13.x)
```bash
# 1. 기본 AmpereXceed 빌드 (GA100 sm_80 + RTX 30시리즈/A6000 sm_86 동시 포함)
cmake -S . -B build-ampere -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-ampere -j

# 2. GA100 단독 고속 빌드 (클라우드 A100 / CMP 170HX 전용)
cmake -S . -B build-sm80 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_CUDA_ARCH=80-real -DVX_WERROR=ON
cmake --build build-sm80 -j

# 3. 호스트 단위 테스트 (13/13 CTest) 및 합성 커널 검증
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
./build-ampere/vx gpu-kcheck --synthetic

# 4. 모델 + 자체 증류 B=16 DFlash2/DMTP 드래프터 다운로드 및 실행
./build-ampere/vx pull --list
./build-ampere/vx pull qwen4-4.2bpw --dir ./models/qwen4-4.2bpw
./build-ampere/vx pull qwen4-dflash2-b16 --dir ./models/qwen4-dflash2-b16
VX_DFLASH2_MODEL=./models/qwen4-dflash2-b16 \
  ./build-ampere/vx serve ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080
```

### Windows (`x86_64`, Visual Studio 2022 Build Tools + Ninja + CUDA 12.9 / 13.x)
```powershell
# "x64 Native Tools Command Prompt for VS 2022" (nvcc PATH 포함)에서 실행
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DCX_CUDA_ARCH="80-real;86-real"
cmake --build build-cuda --parallel 8
.\build-cuda\vx.exe gpu-kcheck --synthetic

# 모델 + B=16 DFlash2 드래프터 다운로드 후 서빙 (Same-GPU Zero-Copy / Pure-PCIe Auto-TP)
.\build-cuda\vx.exe pull qwen4-4.2bpw --dir .\models\qwen4-4.2bpw
.\build-cuda\vx.exe pull qwen4-dflash2-b16 --dir .\models\qwen4-dflash2-b16
$env:VX_DFLASH2_MODEL = ".\models\qwen4-dflash2-b16"
.\build-cuda\vx.exe serve .\models\qwen4-4.2bpw\VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf --stages auto --lang-guard auto
```

## 라이선스
MIT — [LICENSE](LICENSE) 및 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 참고.
