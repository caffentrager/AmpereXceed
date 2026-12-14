# AmpereXceed (한국어)

[English](README.md) · **한국어** · [하드웨어 프로필](profiles/ampere/README.md) · [모델 & 드래프터](docs/MODELS.md) · [정밀도 모드](docs/PRECISION_MODES.md) · [CLI & 환경변수](docs/CLI_AND_ENV.md) · [아키텍처](docs/ARCHITECTURE.md) · [Ampere 팩 가이드](docs/ARCH_FORK_GUIDE.md)

[![Target: NVIDIA Ampere sm_80 + sm_86](https://img.shields.io/badge/Target-NVIDIA%20Ampere%20sm__80%20%2B%20sm__86-76B900.svg)](#주요-타깃-하드웨어)
[![CUDA](https://img.shields.io/badge/CUDA-12.9%20%7C%2013.x-blue.svg)](#빠른-시작)
[![Verified: A100 SXM4 + RTX 3060](https://img.shields.io/badge/Verified-A100%20SXM4%20%2B%20RTX%203060%2012GB-0D9488.svg)](#실기-하드웨어-벤치마크)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**AmpereXceed**는 **CUDAXceed**에서 분기된 **NVIDIA Ampere (`sm_80` + `sm_86`) 전용** C++20/CUDA 추론 엔진입니다. **NVIDIA A100 (40/80 GB PCIe·SXM4 NVLink)**, **풀언락 NVIDIA CMP 170HX (64/80 GB HBM2e)**, 그리고 **소비자/워크스테이션 RTX 30시리즈 · A40 · A6000**에서 **`qwen4exp` 계열 MoE 모델**(**Qwen3.8-Flash-Next 125.7B**, **Qwen4-35B-A3B**)을 **자체 양자화 `FITQ-128` (`FITQ_T2..T5`)**, **Native MTP · DFlash2 · DMTP** 투기 디코딩, 오프로드용 **AVX2 회전 활성화 CPU 전문가 레인**, 프롬프트 인지형 `--lang-guard`, OpenAI/Ollama 호환 HTTP 서버와 함께 구동합니다.

> **실기 검증 완료 (`v0.3.0`)**: **1× & 2× NVIDIA A100-SXM4-80GB (NVLink 3.0, Linux, CUDA 13.0 `sm_80`)**, **2× RTX 3080 Ti (Pure-PCIe Auto-TP + DFlash2)**, 및 **RTX 3060 12GB (Windows WDDM + Threadripper 2970WX 64GB RAM, CUDA 13.5 `sm_86`)** 실기 검증 통과 — `gpu-kcheck 0 failure(s)`, `pf-kcheck 0 failure(s)`, CTest `13/13 PASS` (`-DVX_WERROR=ON`), 전수 `158/158` JSON `invariance_mismatches = 0`.
>
> **v0.3.0 주요 신기능**: **Pure-PCIe Auto-TP (`--stages auto`) + DFlash2/DMTP 자동 언락**(NVLink 없는 멀티 GPU PCIe 환경에서 총 VRAM 적합 시 `TP+EP` 및 코로케이션 DFlash2 자동 활성화), **자체 증류 `B=16` DFlash2 · DMTP** **Linux & Windows** 기본 지원(단일 GPU Zero-Copy, 128K EN+KO / 64K KO 어휘 자동 탐색, `VX_DFLASH2_Q4=2` 옵션), **8-wide AVX2 FITQ-128**(`11.9×` CPU 오프로드 가속), **네이티브 Qwen4 비전(`mmproj`) + 334× LRU 캐시**.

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

### 2. 소비자 Ampere 오프로드 — RTX 3060 12GB (`sm_86`, Windows WDDM, PCIe 3.0 x16 + 64 GB RAM)

별도 튜닝 플래그 없는 **순정 OOB 기본값** 기준입니다. Windows WDDM 비페이징 VRAM 가드와 **8-wide AVX2 회전 활성화 `FITQ_T2..T5` CPU 전문가 레인**(`FITQ_T4` `210.9 us/row`, 기존 스칼라 FWHT 대비 **`11.9×` 가속**, `110만+` 청크 중 스킵 `0건`)이 기본 동작합니다.

#### Qwen4-35B-A3B `FITQ-4.2bpw` (`32.03 GB` 모델을 `12 GB` VRAM에서 구동, `f16 KV`)
| 워크로드 (`sparkDash EN / KO`) | `DFlash2` OOB (`relax` / `--no-relax`) | `@embedded MTP` OOB (`relax` / `--no-relax`) | `T=0.7` 무손실 (`D2` / `MTP`) |
|---|---:|---:|---:|
| **EN / KO 구조화 (`1→200`)** | **252.2 / 242.8** *(엄격 245.6 / 241.0)* | 143.5 / 146.5 *(엄격 148.0 / 144.9)* | **208.5 / 208.5** · 124.9 / 121.5 |
| **EN / KO 코드 (`binary_search`)** | **171.5 / 165.6** *(엄격 131.4 / 164.8)* | 113.5 / 126.5 *(엄격 120.7 / 123.1)* | **114.6 / 137.9** · 100.6 / 102.6 |
| **EN / KO 산문 (`hash map`)** | 90.9 / 89.5 *(엄격 83.9 / 76.8)* | **102.4 / 100.5** *(엄격 95.3 / 92.0)* | 67.2 / 69.0 · **69.9 / 82.3** |
| **EN / KO 자유 / Grammar JSON** | **126.4–149.4** / **131.1–115.7** | 121.7–125.3 / 100.0–98.7 | `invariance_mismatches = 0` |
| **다중 요청 `C2` (`N=2`, MTP OOB)** | — | **219.1** (구조화) / **164.3 tok/s** (코드) | 유저당 `109.5` / `82.2 tok/s` |
| **순수 프리필 `4K` / `16K` (`f16 KV`)** | **`4K` `1,520.1 tok/s`** (`2.71 s`) | **`16K` `1,469.8` → `1,639.5 tok/s`** (`pf_far`, `10.01 s`) | `H2D 13.11 GB/s`, `GPU 대기 0.000 s` |

- **RTX 3060 12GB 추가 FITQ 티어 검증 (`@embedded MTP` 순정 OOB, `EXIT=0`)**:
  - `FITQ-2.2bpw` (`FITQ_T2`, 전문가 `73.5%` VRAM 상주): **EN/KO 구조화 `188.1 / 187.1`**, **코드 `159.1 / 167.3`**, **산문 `100.8 / 106.1 tok/s`** (`TTFT 170 ms`, CPU 청크 `152.3 us/row`).
  - `FITQ-5.1bpw` (`FITQ_T5`): **EN/KO 구조화 `138.4 / 137.1`**, **코드 `98.0 / 102.3`**, **산문 `85.5 / 74.4 tok/s`** (CPU 청크 `235.9 us/row`).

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
