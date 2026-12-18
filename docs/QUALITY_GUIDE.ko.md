# 생성 품질 및 외국어 혼입·깨짐 해결 가이드

로컬에서 Qwen4 / Qwen3.8 모델을 서빙할 때 **한자·일본어·키릴 문자 등 외국어 혼입**, **이상한 합성어/외계어(예: `프롰티어`, `물拧기`)**, **장문 툴콜 실패**가 나타날 경우의 근본 원인과 `v0.4.0`에서 적용된 수정 사항·권장 세팅을 정리합니다.

---

## 1. `v0.4.0`에서 엔진 기본값으로 해결된 5대 품질 저하 원인

로컬 실측(`Qwen4-35B-A3B` `4.2bpw`/`2.2bpw`) 및 커뮤니티 장문(32K~256K) 정밀도 검증을 통해 확인된 **5가지 핵심 원인**을 `v0.4.0`에 기본 반영했습니다.

| 원인 | `v0.4.0` 이전 증상 | `v0.4.0` 기본 수정 |
|---|---|---|
| **1. 무필터 API 기본 샘플링 (`T=1.0, top_p=1.0, top_k=0, min_p=0.0`)** | 클라이언트/하네스가 샘플링 파라미터를 생략하면 248K 다국어 어휘 꼬리 확률까지 그대로 샘플링되어 **`4.2bpw` 292자 / `2.2bpw` 580자**의 한자·키릴·외계어 혼입 발생. | `vx serve` / `vx chat` 기본값을 **`T=0.7, top_p=0.95, top_k=20, min_p=0.05`**로 변경(CLI·요청 JSON으로 언제든 덮어쓰기 가능). 외계어 붕괴 차단 + 투기적 디코딩 수락률 상승. |
| **2. BF16 FWHT-128 Per-Row INT8 Dense 프리필 (`VX_PF_Q8_MODE=2`)** | `Q8_0` 밀집 가중치(64개 스케일/행)와 활성값을 BF16 아다마르 회전 후 행당 1개 INT8 스케일로 압축하면서 프리필 KL이 2배(`0.0415 → 0.0744`, `p99 0.547 → 1.14`, 첫 토큰 `|Δlp| 0.0023 → 0.1382`) 상승. | 기본값을 **`sm_86+`: 정밀 `Q8_0→FP16` HMMA (`VX_PF_Q8_MODE=1`, `KL 0.0415 / |Δlp| 0.0042`)**, **`sm_80`: cuBLAS FP16→FP32 누적 (`|Δlp| 0.0023`)**으로 전환(`VX_PF_Q8_MODE=2`는 최고속 벤치용 옵트인 유지). |
| **3. INT8 KV `dp4a` Q-INT8 이중 양자화 (`--kv i8`)** | 디코드(`dense_ops.cuh`, `tree_ops.cuh`) 및 프리필(`pf_attn_gdn_sm86.cu`)에서 쿼리 `Q`까지 64원소 INT8로 재양자화해 한글 드리프트 및 단일/투기 경로 불일치 발생. | 디코드·투기 검증·기본 프리필 전 경로에서 **정확한 FP32/FP16 `Q × dequant(K_i8)`** 복원(`VX_PF_QSA_SM86=2`만 옵트인 INT8-Q IMMA). 디코드 속도 손실 없음. |
| **4. 그리디 `--relax 0.30` 기본 활성화** | `T=0` 코딩·툴콜·벤치마크에서 `--no-relax`를 주지 않으면 근사 토큰이 자동 치환됨. | **`--mode default`는 엄격 무손실(`relax=0`)이 기본**. 완화 수락은 **`--mode fast`**(또는 `--relax 0.30` / `VX_DEFAULT_RELAX=1`)로 분리. |
| **5. `VramBudget` 자동 저정밀 강등** | 20~24 GB 장문(32K~256K)에서 `kv_f16_share > 0.08` 조건으로 예고 없이 `f16 → i8/q4 KV` 또는 Dense/Head 재양자화가 발동할 수 있음. | Rung 3 임계치 상향(`0.08 → 0.14`) + **`VX_AUTO_VRAM_PLAN=lossless`** 신설(타깃 무손실인 Rung 1~2 드래프터 절감만 유지하고 모든 KV/가중치 손실 강등 차단). |

---

## 2. 용도별 권장 품질 레시피

### A. 일반 한국어·영문 대화 / 코딩 (권장 기본)
```bash
VX_DFLASH2_MODEL=./qwen4-dflash2-b16 \
./vx serve ./VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --lang-guard auto --kv f16 --ctx 32768 --slots 2
```
- **`--lang-guard auto` 권장 시점**: **한국어·영문 전용** 대화/작문/코딩 환경(특히 `2.2bpw~3.4bpw` 저비트 양자화)에서는 `--lang-guard auto`를 켜면 타깃과 드래프터 헤드 양쪽에서 한자·가나·키릴·아랍·태국어 및 깨진 한자 UTF-8 선행 바이트(`0xE4..0xE9`)를 GPU 1-bit 마스크로 차단해 **외국어 혼입 0건**을 보장합니다.
- **`--lang-guard off`(기본값) 유지 시점**: 한국어로 *"이 문장을 일본어/중국어로 번역해줘"*처럼 **프롬프트에 외국어가 없지만 외국어 출력을 원하는 경우**에는 `off`를 유지하세요.

### A-2. 한국어 대화 영문 단어 혼입 억제 (`v0.4.1`, `--ko-en-penalty on`)
```bash
# 한자·키릴 차단(--lang-guard auto) + 한국어 대화 중 불필요한 영문 산문 단어 혼입 억제(--ko-en-penalty on)
VX_DFLASH2_MODEL=./qwen4-dflash2-b16 \
./vx serve ./VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --lang-guard auto --ko-en-penalty on --kv f16 --ctx 32768 --slots 2
```
- **기본값은 `off`**이므로 옵션을 켜지 않으면 영문·코딩·번역·벤치마크에 추가 VRAM/커널 런치/로짓 변경이 전혀 없습니다.
- **`--ko-en-penalty on`** (또는 강도 지정 `--ko-en-penalty 1.5`, 환경변수 `VX_KO_EN_PENALTY=on`, 요청 JSON `"vx_ko_en_penalty": 0|false|<값>`):
  - **한국어 대화 턴에만 자동 동작**: 영문 대화, 코딩/코드블록/파이썬/C++/SQL/JSON 요청, 영어 번역·영작 요청, Grammar/JSON Schema, Tool Calling, `"Respond in English"` 시스템 지시 턴에서는 자동으로 **0.0(완전 비활성)**으로 전환됩니다.
  - **약어·단위·브랜드 자동 보존**: 일반 소문자/첫글자 대문자 영문 산문 단어(`counter`, `dryer`, `shelf` 등)에만 소프트 로짓 감산(`-1.5`, 기본값)을 타깃·MTP·DFlash2 헤드 전 경로에 동일 적용하므로, `AI/GPU/API/VRAM/TV/KTX` 대문자 약어, `iPhone/OpenAI/mL/kWh` 카멜케이스, `cm/kg/ml/ms/GB` 단위는 그대로 자연스럽게 출력됩니다.

### A-3. 글로벌 영문(`en`/`latin`) 및 순수 한국어(`ko-only`) 언어 프로필
```bash
# 영문 전용 서빙 + EN 특화 DFlash2-B16 (vocab64k_en.txt / qwen4_en_vocab64k_ids.txt 자동 선택):
VX_DFLASH2_MODEL=./qwen4-en-dflash2-b16 \
./vx serve ./Qwen4-35B-A3B-FITQ-4.2bpw.gguf \
  --lang-guard auto-en --kv f16 --ctx 32768 --slots 2

# 순수 한국어 대화 전용 (순수 한국어 질문 시 영문·외국어 차단, 영문/코드 질문 시 자동 해제):
./vx serve ./VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --lang-guard auto-ko-only --kv f16 --ctx 32768 --slots 2
```
- **지원 프로필 (`--lang-profile ko-en|en|latin|ko` 또는 축약 `--lang-guard auto-en|force-en|auto-latin|force-latin|auto-ko-only|force-ko-only`)**:
  - `ko-en`(기본값): 한글 + 영문/라틴 + 코드/수학/그리스/이모지 허용, 한자·가나·키릴·아랍·태국·인도·히브리·베트남어 차단. 프롬프트에 중국어 전각 문장부호(`【】，《》。`)가 붙여넣기 되어도 출력에서는 차단하면서 `auto` 모드는 해제하지 않습니다.
  - `en`: 엄격한 영문 + ASCII + 코드/수학/이모지 전용(한글 및 유럽 악센트 라틴도 차단). 드래프터에서 순수 영문 64K 어휘(`vocab64k_en.txt`, `assets/qwen4_en_vocab64k_ids.txt`, `assets/qwen38fn_en_vocab64k_ids.txt`)를 자동 우선 선택합니다.
  - `latin`: 서구 유럽 라틴어 + 영문 + 코드/수학/이모지 허용(한글·CJK·키릴 등 차단). 순수 영문 64K 어휘를 자동 우선 선택합니다.
  - `ko`: 순수 한국어 채팅 전용(영문 알파벳 포함 차단; `auto` 모드에서는 `<|im_start|>` 직후의 챗 템플릿 역할 헤더 `system/user/assistant/tool/developer`를 무시하고 프롬프트에 한글이 1토큰 이상 있을 때만 자동 발동).

### B. 24K~256K 장문 · 에이전트 · 툴콜 (최고 정밀도)
```bash
VX_AUTO_VRAM_PLAN=lossless VX_DFLASH2_MODEL=./qwen4-dflash2-b16 \
./vx serve ./VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --kv f16 --ctx 65536 --slots 1 --lang-guard auto
```
- **가능하면 `--kv f16` 유지**: `FITQ-4.2~4.5bpw` 자체 양자화 오차보다 `--kv i8` 오차가 훨씬 큽니다(`v0.4.0`의 FP32-Q 복원으로 `--kv i8` 품질이 대폭 개선되었으나, 여유 VRAM이 있으면 `--kv f16`이 최선입니다).
- **장문 한국어 정밀 작업에서는 `--mode fast` / `--opt-in pf_far` 비권장**: 원거리 토큰 전문가 프루닝(`pf_far`)은 16K 이상 장문 한국어 뉘앙스·툴콜 일관성을 떨어뜨릴 수 있습니다.
- **권장 양자화 티어**: 정밀한 한국어 작문·복잡한 툴콜은 `4.2bpw` (`FITQ_T4`) 이상을 권장합니다(`2.2bpw`는 VRAM 8GB 이하 극한 절약용이며 `--lang-guard auto` 병용 필수).

### C. 완전 무손실 / 비트 재현 검증 모드
```bash
# Ampere(sm_80 / sm_86)에서 FITQ 모델 포함 모든 손실 커널 0개 (f32 KV + hilo 프리필):
./vx serve ./model.gguf --mode lossless

# 배치 불변 결정론적 실행 (f16 KV + hilo 프리필):
./vx serve ./model.gguf --mode reproducible
```

---

## 3. 프론트엔드 / 하네스 체크리스트 (Open WebUI, SillyTavern, OpenClaw 등)

`v0.4.0` 서버 기본값이 안전해졌더라도, **클라이언트가 매 요청 JSON에 `"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0`을 명시적으로 실어 보내면 서버 기본값이 덮어씌워집니다!** 사용 중인 UI/하네스 설정을 반드시 확인하세요.

1. **일반 대화 / 한국어 작문**: `temperature = 0.7`, `top_p = 0.80~0.95`, `top_k = 20`, `min_p = 0.05` (창의적 고온 `T=0.9~1.2`가 필요하면 **`top_nsigma = 1.0~1.5`**를 켜면 꼬리 붕괴 없이 창의성을 유지할 수 있으며, 상투어 완화는 **`xtc_probability = 0.5, xtc_threshold = 0.1`**을 권장합니다).
2. **코딩 / 툴콜 / 에이전트**: `temperature = 0.0~0.3`, `top_p = 0.90`, `top_k = 20`, `min_p = 0.05`
3. **`temperature >= 0.8`에서 `top_p = 1.0` + `top_k = 0` + `min_p = 0.0` 조합 금지**: 248K 다국어 MoE 모델에서는 저확률 꼬리 토큰이 연쇄적으로 유입되어 외국어 혼입과 문장 붕괴를 유발합니다.
4. **`repetition_penalty = 1.0` 유지 (한국어에서 `1.15+` 금지)**: 높은 `repetition_penalty`는 한국어 조사(`은/는/이/가`)를 회피하게 만들어 이상한 조어·한자 우회를 유발합니다. 구절 반복 차단은 **`--dry-multiplier 0.6`**(`dry_multiplier: 0.6`)과 **`--repeat-stop 64`**를 사용하세요.
5. **GGUF 내장 순정 챗 템플릿 유지**: 커스텀 챗 템플릿이 `<think>`나 툴콜 태그를 변형하면 조기 종료나 외계어가 유발될 수 있습니다.
