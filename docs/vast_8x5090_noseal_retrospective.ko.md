# Vast 8×RTX 5090 no-SEAL 실행 회고

- 실행일: 2026-07-28~29
- Vast offer ID: `45028032`
- 목표: canonical value4k LoRA 학습을 SEAL 없이 배치하고, smoke 통과 후 full run을 시작
- 최종 결과: 데이터·Milvus·검색 도구 배치는 성공했으나 첫 rollout wake-up의 LoRA weight merge에서 반복 OOM이 발생해 학습 step 0에서 중단

## 1. 변경 불가 조건

이번 실행에서 다음 조건을 고정했다.

- 모든 학습은 `--seal-coef 0.0`
- 실험 이름에 `noseal` 명시
- `0.02`는 적용하지 않음
- GPU 0을 포함한 RTX 5090 8장 모두 학습에 사용
- train batch 32, PPO mini batch 32
- rollout `n=8`
- prompt/response/context `4,096/57,344/65,536`
- max turns 20, max turn tokens 4,096
- temperature 0.7, `top_p=0.95`, `top_k=-1`
- LR `1e-6`, warmup 0, weight decay 0.01
- PPO epochs 1, total epochs 5
- LoRA rank/alpha `32/32`, target `all-linear`
- FSDP size 2, rollout TP 1
- agent workers 32
- SGLang memory utilization 0.50
- checkpoint retention 2
- train/val 모두 동일한 1,613-row parquet
- `agent_name=tool_agent`

120 logical CPU는 정상 장비 사양으로 취급했고, 이를 이유로 batch, rollout, workers 등을 축소하지 않았다.

## 2. 배치 결과 요약

| 단계 | 결과 | 비고 |
|---|---|---|
| Vast hardware 확인 | 통과 | RTX 5090×8, GPU당 32,607 MiB, CPU 120 |
| canonical assets 업로드 | 통과 | 모델, JSONL, parquet 검증 |
| metadata 업로드 | 통과 | `papers.duckdb`와 edges 배치 |
| Milvus snapshot 임시 HF 전송 | 통과 | public dataset repo 사용 후 repo 전체 삭제 |
| rolling snapshot 복원 | 통과 | 전체 archive를 Vast에 저장하지 않음 |
| Milvus health/entity/index | 통과 | papers/chunks 수와 pending 0 확인 |
| 검색 tool smoke | 통과 | 9개 도구 모두 실행 |
| no-SEAL dry-run | 통과 | resolved config audit 통과 |
| no-SEAL 2-step smoke | 실패 | step 0, LoRA merge 중 반복 OOM |
| checkpoint/resume | 미실행 | checkpoint 생성 전 실패 |
| full no-SEAL run | 미실행 | 반복 OOM 중단 조건 적용 |

## 3. 데이터 및 snapshot 전송

### Metadata

`papers.duckdb` 전송은 기존 8-stream 작업을 중단하지 않고 완료했다.

- 크기: `101,822,509,056` bytes
- SHA-256: `713f3d45d8707268f0814a096aed60baefe689e8b0d49080d0885dee81e45a58`
- paper rows: `1,117,706`
- section rows: `28,813,299`
- edge rows: `752,801`

### Milvus cold snapshot

- 로컬 authoritative 파일:
  `/mnt/DATA0/segyu/s2cs-vast-staging/milvus-cold-snapshot.tar.zst`
- 크기: `276,608,602,029` bytes
- SHA-256:
  `7a8020113c9542cd978d47a55c88ffaa08017febb6b5ccf2d6e431018927d0cd`

임시 public Hugging Face dataset repo:

`segyulee/s2cs-milvus-cold-snapshot-temp-20260729`

전송 방식:

- 16 GiB part 16개
- 마지막 `1,730,695,085`-byte part 1개
- 총 17 parts
- 각 part 생성 후 SHA-256 계산, 업로드, remote size/hash 확인
- 첫 1 GiB 측정 속도: 26.17 MiB/s
- 첫 16 GiB 측정 속도: 96.92 MiB/s
- Vast public download 측정: 약 31 MiB/s

Vast에서는 part를 최대 8개 이하로 병렬 다운로드하되, 검증된 순서대로 하나의 지속적인 stream에 공급했다.

```text
parts -> concatenated SHA-256 -> zstd -dc -> tar -x -C /workspace/services
```

- 17/17 part size 및 SHA 검증 성공
- concatenated archive SHA 일치
- `tee`, `zstd`, `tar` exit code 모두 0
- rolling staging 최대 사용량: `34,359,738,368` bytes, 정확히 32 GiB
- 모든 검증 후에만 `.initialized` 생성

복원 검증이 끝난 뒤 HF dataset repo 자체를 삭제했다. API에서 repo not found, public URL 비활성을 확인했다. 로컬 authoritative snapshot은 삭제하지 않았다.

## 4. 복원된 서비스 상태

Milvus 복원 결과:

- `papers`: 1,117,706 entities
  - dense HNSW: Finished, pending 0
  - sparse inverted index: Finished, pending 0
- `chunks`: 34,091,607 entities
  - dense HNSW: Finished, pending 0
- Milvus health: HTTP 200

고정 image의 Milvus launcher는 `libmilvus-storage.so`를 찾지 못해 supervisor에서 FATAL이 발생했다. image 내부를 수정하지 않고 `/workspace/staging`의 운영 helper로 기존 launcher에 필요한 library path를 제공해 Milvus를 기동했다.

전체 preflight에서는 데이터, 모델, DuckDB, edges, embedding, Milvus가 통과했다. 유일한 오류는 preflight 코드가 128 logical CPU를 요구한 데 따른 다음 항목이었다.

```text
host has fewer than 128 logical CPUs
```

실제 장비는 확인된 정상 사양인 120 CPU였으므로 학습 설정은 변경하지 않았다. 별도로 실행한 9개 검색 도구 smoke는 모두 통과했다.

## 5. 고정 image 호환성 문제

학습을 실제 기동하면서 고정 image에 다음 문제가 발견됐다.

1. 학습 Python 환경에 `hydra-core`, `torchdata`, `wandb` 등 일부 runtime dependency가 없었다.
2. PEFT 0.19.1은 `torchao>=0.16`을 요구했지만, SGLang 0.5.7 경로는 image의 torchao 0.15 API에 의존했다.
3. `uv run`과 Ray runtime hook 조합에서 `working_dir=None` 관련 오류가 발생했다.
4. canonical launcher는 다음 allocator 설정을 기본으로 사용했다.

   ```text
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
   ```

5. 동시에 vendored VERL/SGLang은 `enable_memory_saver=True`를 하드코딩했다.
6. 설치된 `torch-memory-saver` 0.0.9와 당시 최신 0.0.9.post1 모두 expandable segments를 지원하지 않아 시작 단계에서 이를 거부했다.

image 내부 코드는 수정하지 않았다. `/workspace/staging`에 dependency overlay와 source shim을 구성하고 고정 image의 Python을 직접 실행했다. allocator를 비운 실행은 호환성 진단 목적으로만 사용했으며 canonical 성공으로 간주하지 않았다.

## 6. OOM 분석

실패 위치는 모든 시도에서 동일했다.

```text
first rollout wake-up
  -> WorkerDict.rollout_mode()
  -> collect_merged_lora_params()
  -> lora_module.get_delta_weight()
  -> 96 MiB allocation
  -> CUDA OOM
```

문제의 구현은 LoRA target layer마다 다음 작업을 수행한다.

1. base weight를 GPU에서 clone
2. LoRA delta weight를 계산해 더함
3. merged tensor를 `OrderedDict`에 보관
4. 모든 target layer 수집이 끝날 때까지 이전 tensor를 해제하지 않음

즉 SGLang으로 전달할 merged weight 전체를 한 번에 GPU에 materialize한다. LoRA rank를 낮추더라도 최종 merged matrix 크기는 base weight와 같기 때문에 이 peak의 근본 해결이 되지 않는다.

### 로컬 BGE가 있던 시도

- actor/rollout process: 약 27.9~29.6 GiB
- SGLang 또는 BGE process: 각각 약 1.7 GiB
- 실패 시 free memory: 약 50~52 MiB
- 추가 요청: 96 MiB

### OpenRouter BGE-M3로 전환한 시도

OpenRouter의 `baai/bge-m3` embedding endpoint를 확인했다.

- HTTP 200
- vector dimension 1,024
- 2문장 latency 1.75초
- 모든 값 finite
- OpenRouter 경로를 사용한 9-tool smoke: 2.80초, 9/9 통과

OpenRouter embeddings API는 dense vector만 제공하므로 learned-sparse query vector는 사용할 수 없었다. 따라서 `search_papers`는 hybrid dense+sparse가 아니라 dense-only 경로로 동작했다.

로컬 BGE를 완전히 정지한 뒤 GPU 0 사용량이 0 MiB인 상태에서 재실행했지만 동일하게 실패했다.

- actor/LoRA merge: 약 29.60 GiB
- SGLang process: 약 1.70 GiB
- free memory: 52.25 MiB
- 추가 요청: 96 MiB

BGE가 사용하던 공간을 제거하자 merged weights 수집이 그만큼 더 진행됐을 뿐, 전체 수집 완료 전 다시 GPU를 소진했다. 따라서 BGE는 GPU 0의 여유를 악화시킨 요소였지만 근본 원인은 아니었다.

### 결론

현재 코드 경로와 설정에서 GPU당 32 GiB는 첫 LoRA-to-SGLang weight sync peak를 감당하지 못한다. OOM 메시지에서 reserved-but-unallocated memory가 약 28 MiB에 불과했으므로 단순 fragmentation 문제로 보기 어렵다.

## 7. 성공한 no-SEAL audit

dry-run에서 다음을 확인했다.

- `seal_coefficient: 0.0`
- experiment name에 `noseal`
- GPU `0,1,2,3,4,5,6,7`
- rollout replicas 8
- FSDP size 2
- TP 1
- prompts per step 32
- trajectories per step 256
- max model length 65,536
- learning rate `1e-6`

OpenRouter embedding 실험은 다음 이름으로 분리했다.

- dry-run/full 후보:
  `value4k-band17-lora-noseal-openrouter-bge-v1`
- smoke:
  `value4k-band17-lora-noseal-openrouter-bge-smoke`

두 smoke 모두 training progress `0/2`에서 실패했다. checkpoint tracker는 생성되지 않았고 NaN/Inf는 관찰되지 않았다.

## 8. 보안 회고

- OpenRouter 및 HF token 값을 명령 인자로 전달하지 않았다.
- secret 파일은 mode 600을 유지했다.
- HF credential을 Vast로 복사하지 않았다.
- snapshot archive의 forbidden secret path와 MinIO password literal 포함 여부를 값 출력 없이 검사했다.

Ray가 worker runtime environment를 driver output에 직렬화하면서 OpenRouter key가 한 차례 출력되는 사고가 있었다. 원격 로그와 Ray log에서 즉시 redaction했고 이후 secret pattern 검사 결과는 0건이었다. 그러나 대화 출력은 회수할 수 없으므로 해당 key는 회전하는 것이 안전하다.

향후에는 judge와 embedding 모두 다음 중 하나를 사용해 worker environment에 실제 key를 넣지 않아야 한다.

- localhost credential-injecting proxy
- secret file descriptor 또는 file-path 기반 로딩
- Ray runtime env 출력 자체를 비활성화한 뒤 별도 secret 전달 채널 사용

redaction은 마지막 방어선이어야 하며 secret 전달 설계의 대체물이 되어서는 안 된다.

4×RTX PRO 6000 사전 준비에서는 이 권고 중 localhost
credential-injecting proxy를 구현했다. production embedding은 외부화하지
않고 기존 local BGE-M3 dense+sparse 계약을 유지한다.

## 9. 종료 상태

- 반복 OOM 중단 조건에 따라 full run을 시작하지 않음
- 현재 training step: 0
- checkpoint: 없음
- resume 검증: 미실행
- 로컬 checkpoint polling tmux: 정지
- Vast instance: 사용자에 의해 종료
- 종료 직전 마지막 원격 로그의 추가 로컬 복사는 연결 종료로 실패
- authoritative snapshot과 원본 metadata는 로컬에 보존
- 임시 HF repo는 삭제 완료

## 10. 다음 실행 권고안

### 권고안 A: GPU당 48 GiB 이상으로 이동

가장 낮은 구현 위험의 경로다.

- OpenRouter BGE-M3를 유지해 embedding GPU 상주를 제거
- GPU당 최소 48 GiB 권장
- 2-step smoke에서 첫 rollout, reward, optimizer update, checkpoint까지 재검증
- allocator와 memory-saver 비호환은 새 immutable image에서 별도로 해결

40 GiB도 현재 실패 지점은 넘을 가능성이 있지만 response 57,344, context 65,536와 이후 optimizer peak를 고려하면 48 GiB 이상이 안전하다.

### 권고안 B: 8×RTX 5090 유지

새 immutable image에서 weight sync 구조를 바꿔야 한다.

- merged LoRA weights를 전체 `OrderedDict`에 보관하지 않기
- layer 또는 bounded chunk 단위로 merge
- 각 chunk를 즉시 SGLang에 전송한 후 GPU tensor 해제
- 가능하면 CPU pinned buffer를 staging 영역으로 사용
- 전체 model sync가 끝난 뒤 rollout wake-up 완료 처리
- base actor weight를 in-place merge/unmerge하지 않아 누적 BF16 rounding drift 방지

이 변경은 image 내부 즉석 patch가 아니라 코드 리뷰, 단위 테스트, peak-memory 계측 후 새 digest로 빌드해야 한다.

### 재실행 필수 gate

1. no-SEAL dry-run 및 resolved config audit
2. embedding dense 결과가 기존 Milvus vector space와 호환되는지 cosine 검증
3. 9-tool smoke
4. LoRA sync peak VRAM 계측
5. 2-step smoke
6. checkpoint 생성 확인
7. 같은 설정으로 resume해 다음 step 진입
8. 첫 reward와 optimizer update에서 NaN/Inf 검사
9. checkpoint 역전송 검증
10. 이후에만 full run 시작

## 11. 핵심 교훈

1. 정적 hardware preflight의 “GPU당 32 GB 이상”만으로 hybrid actor/SGLang의 순간 peak를 검증할 수 없다.
2. embedding model을 외부화하면 GPU 0 비대칭은 제거되지만, 전체 merged LoRA weight materialization 문제는 남는다.
3. LoRA는 학습 parameter가 작더라도 inference backend에 full merged weights를 전달하는 구현이면 sync 순간에는 full-model 수준의 추가 메모리가 필요하다.
4. smoke는 checkpoint나 optimizer 이전에 실패하더라도 실제 설계 결함을 조기에 찾는 데 충분한 가치가 있다.
5. immutable image는 package 설치 여부뿐 아니라 torch, torchao, PEFT, SGLang, memory-saver, allocator의 조합까지 통합 검증해야 한다.
6. secret을 Ray worker environment에 직접 넣는 방식은 driver logging 동작까지 포함해 위협 모델을 검토해야 한다.
7. 반복 OOM 중단 조건을 지켜 full run을 시작하지 않은 것은 올바른 결정이었다.
