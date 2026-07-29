# Qwen value4k 학습 config 최종 감사

감사 기준일: 2026-07-28
대상: Qwen3-4B-Thinking-2507, value4k difficulty band `[1, 7]`, LoRA, 8× RTX 5090

## 결론

5090으로 옮기면서 바뀌면 안 되는 기존 실험 의미는 그대로 유지했다.
legacy launcher가 명시한 65개 key를 canonical model ID를 사용하는
학습 의미 프로필과 기계적으로 비교한 결과는 다음과 같다.

- 같은 값: 55개
- 누락: 0개
- 차이: 10개
- 설명되지 않은 학습 의미 차이: 0개

10개 차이는 canonical 파일의 실제 위치 2개, 저장소 내 경로 변경 2개,
실험명/체크포인트 위치 2개, 8×32GB GPU 메모리 overlay 3개,
`NGPU` 표현을 확정값 `8`로 바꾼 것 1개다. LoRA는 기존 full-parameter
학습에서 의도적으로 추가한 유일한 알고리즘 변경이다.

실제 canonical dry-run은 Hugging Face model ID 대신 고정 revision을
미리 받은 로컬 디렉터리를 `actor_rollout_ref.model.path`에 넣는다.
따라서 최종 실행 문자열 자체를 비교하면 같은 값 54개, 누락 0개,
차이 11개다. 늘어난 1개는 모델 내용이 아니라 아래 표에 명시한
artifact 위치 차이다. model manifest가 repository와 revision을 모두
검사하므로 임의의 다른 모델로 바뀔 수 없다.

SEAL은 임의로 결정하지 않는다. 실행자가 `0.02` 또는 `0.0`을 명시하지
않으면 launcher가 실행을 거부한다.

## 감사 원본

| 항목 | 값 |
| --- | --- |
| legacy launcher | `scholar-search-main/slurm/trainer_verl_value4k.sh` |
| legacy launcher SHA-256 | `043776bbeb91523037f292304a3d47232a0445ed41671a032988434771394de8` |
| legacy LiteResearcher commit | `a44a2c1d0c55c15cb617eb4bacf2a1658ee59d70` |
| legacy stage config SHA-256 | `b17ce8db5e8b89a5b85701eece354e4ec354c0575f60297589871d1a558a38f9` |
| legacy generated PPO config SHA-256 | `1558343e0126e7713eb59113866aaa4f9ddde2e78d9084fc060f6ebaa7fc60d1` |
| 현재 launcher | `src/s2cs/trainer/qwen3_lora_8x5090.py` |
| 현재 launcher SHA-256 | `48c3c42fbc5484b8d1dd9bc4c225796364b311d7becb0304ce07b92db01f34bf` |
| canonical JSONL SHA-256 | `4f73bb307c8bf6c47953c5a39caa4aa60243c0b24376db9249260031fb02deb0` |
| canonical parquet SHA-256 | `c716e9434eac18596ce87c90f09aeaa75d4160d29e29096043675fe380b2b46b` |
| canonical dry-run SHA-256 | `561c296f593556fdc4a059c1638046fbcd3bfd5c0113920671b068d08b229f13` |

현재 launcher hash는 이 문서 작성 시점의 값이다. launcher를 수정하면
이 감사와 dry-run을 다시 수행하고 hash도 갱신해야 한다.

dry-run은 실제 staged model 디렉터리
`Qwen3-4B-Thinking-2507-768f209d`의 manifest를 검사한 뒤 생성했다.
존재하지 않는 경로나 다른 revision은 dry-run 단계에서도 거부한다.

## 세 설정 계층

| 계층 | 내용 | 5090 때문에 변경 가능한가 |
| --- | --- | --- |
| `LegacyValue4kRecipe` | 데이터 batch, rollout, context, turn, optimizer, PPO/TIS, epoch/save | 아니오 |
| `LoraAdaptation` | rank 32, alpha 32, all-linear | 명시적 실험 변경 |
| `EightRTX5090Hardware` | GPU 배치, FSDP, token memory budget, SGLang capacity, worker/retention | 예 |

extra Hydra override가 위 계층의 key를 덮으려 하면 기본적으로 거부한다.
2-step smoke처럼 비정규 진단일 때만
`--allow-noncanonical-overrides`를 명시해야 한다.

`--offer-id`는 실제 Vast 계약 ID를 launch manifest에 남기는 운영
메타데이터다. 어떤 값을 주어도 Hydra override 목록은 변하지 않는다.

정확한 LiteResearcher commit에서 stage config를 Hydra로 compose한 뒤
현재 110개 override를 전부 적용했다. strict key 미존재 0개였고,
`max_turn_length`와 SGLang engine argument처럼 의도적으로 `+`/`++`를
사용한 항목까지 포함한 전체 OmegaConf resolve도 성공했다.

## 고정된 legacy 학습 의미

| 분류 | 설정 | 확정값 |
| --- | --- | ---: |
| 모델 | canonical model | `Qwen/Qwen3-4B-Thinking-2507` |
| 모델 | revision | `768f209d9ea81521153ed38c47d515654e938aea` |
| 데이터 | train/val source | 동일한 `value4k_band17.parquet` |
| 데이터 | train/val rows | 1,613 / 1,613 |
| 데이터 | train/val batch | 32 / 32 |
| rollout | `n` | 8 |
| rollout | trajectories per step | 256 |
| 길이 | max prompt | 4,096 |
| 길이 | max response | 57,344 |
| 길이 | max model context | 65,536 |
| turn | max assistant turns | 20 |
| turn | max turn length | 4,096 |
| turn | max tool response chars | 10,000,000 |
| turn | tool truncation | left |
| sampling | temperature / top-p / top-k | 0.7 / 0.95 / -1 |
| optimizer | LR | `1e-6` |
| optimizer | warmup / weight decay | 0 / 0.01 |
| optimizer | scheduler | constant |
| PPO | mini batch / epochs | 32 / 1 |
| PPO | KL loss/reward | off / off |
| PPO | clip low/base/high | 0.2 / 0.2 / 0.4 |
| PPO | loss aggregation | `seq-mean-token-mean` |
| TIS | enabled / threshold | true / 2.0 |
| TIS | level / mode | token / truncate |
| lifecycle | total epochs | 5 |
| lifecycle | save/test frequency | 20 / -1 |
| judge | model | `openai/gpt-oss-120b` |
| historical SEAL | coefficient / projection layers | 0.02 / 3 |

특히 기존에 별도로 설정되어 있던 `max_assistant_turns=20`,
`max_turn_length=4096`, `max_tool_response_length=10000000`을 모두
명시적으로 고정했다.

## legacy config에서 상속되던 기본값

legacy launcher가 stage config에 맡겼던 값도 현재 launcher에 명시적으로
고정해 upstream drift를 막았다.

| 분류 | 고정값 |
| --- | --- |
| GRPO | `norm_adv_by_std_in_grpo=true` |
| TIS | lower threshold `null`, veto `0.0001` |
| model | remove padding, fused kernels, gradient checkpointing on |
| model | activation offload off |
| actor | dynamic batch on, shuffle off, entropy 0, grad clip 1 |
| actor | Ulysses sequence parallel 1 |
| actor | checkpoint contents `model,optimizer,extra` |
| FSDP | parameter/optimizer offload off, forward prefetch off, ZeRO-2 off |
| rollout | bf16, TP 1, DP 1, async SGLang |
| rollout | eager off, free cache on |
| rollout | chunked prefill와 prefix cache on |
| tool agent | max parallel calls 1, strict tokenization |
| trainer | balance batch on, critic warmup 0, validation-before-train off |

`critic.enable=false`는 GRPO에서 critic이 없는 기존 동작을 명시한 것이며
학습 의미 변경이 아니다.

## 10개 의미 프로필 차이와 1개 runtime artifact 차이의 전수 설명

| key/항목 | legacy | 현재 | 분류 |
| --- | --- | --- | --- |
| `actor_rollout_ref.model.path` | `Qwen/Qwen3-4B-Thinking-2507` | 검증된 로컬 snapshot 절대 경로 | runtime artifact 위치 |
| `data.train_files` | `$DATA` | canonical parquet 절대 경로 | artifact 위치 |
| `data.val_files` | `$DATA` | train과 같은 canonical 절대 경로 | artifact 위치 |
| tool config path | legacy `trainer_verl` 경로 | 현재 `configs/trainer` 경로 | 저장소 이동 |
| reward path | legacy `trainer_verl` 경로 | 현재 `s2cs/trainer` 경로 | 저장소 이동 |
| experiment name | `value4k_band17_lr_seal` | 실행 시 명시하는 새 이름 | LoRA run 구분 |
| checkpoint dir | legacy repo 내부 | Vast `/workspace/checkpoints` | 저장 위치 |
| actor token budget | 115,376 | 65,536 per GPU | 32GB memory overlay |
| rollout log-prob budget | 701,344 | 65,536 per GPU | 32GB memory overlay |
| rollout GPU utilization | 0.80 | 0.50 | BGE 동거/OOM 여유 |
| GPU count 표현 | `$NGPU`, default 8 | `8` | 같은 확정값 |

`actor token budget`과 `rollout log-prob budget`은 optimizer나 context
길이가 아니라 dynamic batch가 한 GPU에 한꺼번에 담는 token 상한이다.
둘 다 최대 한 trajectory인 65,536 token을 수용하므로
`max_model_len=65,536`은 바뀌지 않는다.

## 의도적인 LoRA와 8×5090 overlay

LoRA:

```text
lora_rank=32
lora_alpha=32
target_modules=all-linear
learning_rate=legacy 1e-6
rollout.load_format=safetensors
```

마지막 항목은 optimizer나 sampling 변경이 아니다. legacy full-parameter
run의 `dummy` load는 첫 전환 때 actor 전체 가중치를 rollout으로
보냈지만, 현재 verl의 SGLang 경로는 native LoRA delta를 직접 받지
못한다. 따라서 고정 revision base snapshot을 safetensors로 먼저 읽고,
각 update 때 LoRA가 merge된 linear weight만 동기화한다. sync patch는
`dummy`가 들어오면 첫 rollout 전에 명시적으로 실패하도록 되어 있다.

하드웨어:

```text
GPU=8
rollout TP=1
actor/ref FSDP group=2
actor/rollout/ref per-GPU token budget=65,536
SGLang max_num_seqs=64
SGLang max_num_batched_tokens=32,768
SGLang gpu_memory_utilization=0.50
agent workers=32
local actor checkpoints=2
```

LoRA learning rate도 자동으로 별도 값으로 바꾸지 않았다. 다른 LR을
시험하려면 `--lora-learning-rate`로 명시해야 하며 그 실행은 legacy
재현 run이 아니라 별도 ablation이다.

## SEAL 실행 정책

legacy `value4k_band17_lr_seal`을 재현할 때:

```bash
scripts/train_qwen3_4b_lora_8x5090.sh --seal-coef 0.02 ...
```

동일 recipe의 no-SEAL ablation:

```bash
scripts/train_qwen3_4b_lora_8x5090.sh --seal-coef 0.0 ...
```

허용값은 정확히 `0.02`와 `0.0`뿐이다. projection layer는 legacy
worker patch의 기본값과 같은 3으로 고정된다.

## 최종 판정

- legacy explicit key 누락 없음
- batch, rollout `n`, context, max turns, optimizer, PPO, TIS, lifecycle 동일
- train/val 모두 canonical 1,613행 parquet
- 모델 ID와 revision 고정
- LoRA와 하드웨어 변경이 legacy recipe와 코드상 분리됨
- SEAL 여부를 자동 선택하지 않음
- canonical key의 조용한 override 차단

따라서 8×5090 이식 때문에 바뀐 고유 학습 config는 없다. 실제 전체
학습 전에는 고정 revision 모델 경로로 `--dry-run`을 한 번 더 실행하고,
생성된 `launch_manifest.json`과 이 문서를 함께 보존한다.

## 2026-07-28 최종 재검증

Vast bundle 생성 직전에 감사 원본과 현재 launcher를 다시 검사했다.

- legacy zip, launcher, LiteResearcher commit, stage config,
  `_generated_ppo_trainer.yaml`의 SHA-256이 위 표와 모두 일치
- canonical JSONL/parquet와 현재 launcher SHA-256 일치
- 고정 revision 로컬 모델을 사용한 dry-run을 새로 생성해 기존
  `canonical-dry-run.txt`와 byte-for-byte 동일
- dry-run SHA-256
  `561c296f593556fdc4a059c1638046fbcd3bfd5c0113920671b068d08b229f13`
- legacy commit의 실제 Hydra config에 110개 override를 compose하고
  `OmegaConf.resolve` 완료
- compose 결과: batch `32/32`, rollout `n=8`, prompt/response
  `4096/57344`, context `65536`, max turns `20`, max turn length `4096`,
  tool response `10000000`, LR `1e-6`, epochs/save `5/20`, GPU `8`
- LoRA rank/alpha `32/32`, target `all-linear`, load format
  `safetensors`
- config 집중 테스트 `13 passed`; 전체 비-vendor 테스트
  `116 passed, 1 skipped`
- canonical data 두 파일은 `/data/` ignore 규칙 적용, Git staged 파일 0

최종 판정은 기존과 같다. legacy 고유 학습 config의 누락이나 설명되지
않은 변경은 없으며, SEAL은 실행 시 `0.02` 또는 `0.0`을 명시적으로
선택한다.
