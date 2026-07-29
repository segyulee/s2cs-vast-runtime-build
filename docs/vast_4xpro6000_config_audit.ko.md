# Vast 4×RTX PRO 6000 no-SEAL canonical 감사

감사 기준일: 2026-07-29
대상: Qwen3-4B-Thinking-2507, value4k band `[1, 7]`, LoRA, no-SEAL,
4×RTX PRO 6000 Blackwell 96GB

## 판정

4×PRO6000 launcher는 기존 감사된 `LegacyValue4kRecipe`와
`LoraAdaptation`을 그대로 사용하고 topology만 `GPU=4`, rollout
replicas `4`, FSDP `2`, TP `1`로 고정한다. SEAL coefficient는 정확히
`0.0`만 허용하고 모든 실험명에 `noseal`을 요구한다.

고정 model snapshot을 사용한 dry-run에서 다음을 확인했다.

| 항목 | 값 |
| --- | ---: |
| seal coefficient | `0.0` |
| experiment name | `value4k-band17-lora-noseal-4xpro6000-v1` |
| GPU / rollout replicas | `4 / 4` |
| FSDP / TP | `2 / 1` |
| train / val batch | `32 / 32` |
| rollout `n` | `8` |
| trajectories/step | `256` |
| prompt / response / context | `4096 / 57344 / 65536` |
| max assistant turns / turn length | `20 / 4096` |
| temperature / top-p / top-k | `0.7 / 0.95 / -1` |
| LR | `1e-6` |
| total epochs / save frequency | `5 / 20` |
| LoRA rank / alpha / target | `32 / 32 / all-linear` |

## 고정 artifact와 digest

| 항목 | 값 |
| --- | --- |
| launcher | `src/s2cs/trainer/qwen3_lora_4xpro6000.py` |
| launcher SHA-256 | `49e4dd78e8d95bb8dcf08d8f3f6cd11acf8e1a71101324df57d8ce1cece35053` |
| dry-run | `/mnt/DATA0/segyu/s2cs-vast-staging/canonical-dry-run-4xpro6000.txt` |
| dry-run SHA-256 | `a72f572a67bf96176cc1a327a8180217f9f9af31c294612cd54710389ea8430d` |
| canonical JSONL SHA-256 | `4f73bb307c8bf6c47953c5a39caa4aa60243c0b24376db9249260031fb02deb0` |
| canonical parquet SHA-256 | `c716e9434eac18596ce87c90f09aeaa75d4160d29e29096043675fe380b2b46b` |
| canonical dataset revision | `e3228efbacef6823e04cc22fd5c766f788485100` |
| model repository | `Qwen/Qwen3-4B-Thinking-2507` |
| model revision | `768f209d9ea81521153ed38c47d515654e938aea` |
| local retrieval model | `BAAI/bge-m3` |
| BGE-M3 revision | `5617a9f61b028005a4858fdac845db406aefb181` |

dry-run은 위 model revision을 기록한
`.s2cs-model-manifest.json`이 있는 고정 local snapshot을 사용했다.
canonical JSONL/parquet는 기존 SHA 계약을 그대로 유지한다.

## 강제 gate

- `LegacyValue4kRecipe()`와 다른 dataclass 값은 거부한다.
- LoRA rank/alpha/target/LR 변경을 거부한다.
- FSDP가 `2`가 아니거나 GPU visibility가 4장이 아니면 거부한다.
- canonical override와 충돌하는 trailing Hydra override는 기본적으로
  거부한다.
- production 환경에서 OpenRouter embedding 변수를 발견하면 거부한다.
- production judge는 `http://127.0.0.1:8010/v1`과
  `s2cs-local-proxy` dummy key만 허용한다.
- 실제 OpenRouter judge key는 mode-600 file을 읽는 loopback proxy에만
  존재하며 Ray runtime environment에 전달하지 않는다.

## 아직 이 단계에서 검증하지 않는 항목

GPU를 사용하는 2-step smoke, peak VRAM, checkpoint 생성 후 실제 resume,
full training은 Vast 대여 이후 검증한다. 이 문서 작성 과정에서는 Vast
instance mutation이나 학습을 수행하지 않았다.
