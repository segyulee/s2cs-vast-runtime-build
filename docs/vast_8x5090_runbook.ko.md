# Vast.ai 8× RTX 5090 학습 실행서

> 이 문서는 8×5090 실행의 역사적 기준 문서다. 새 4×RTX PRO 6000
> production 실행에서는 아래의 직접 `JUDGE_API_KEY` 주입 절차를 사용하지
> 않는다. 실제 key는 mode-600 file과 loopback credential proxy에만 두고
> Ray에는 proxy URL과 dummy key만 전달한다.

작성 기준일: 2026-07-28
기준 offer: `45028032` (결제 직전 가용한 동급 8×5090 offer로 교체 가능)

이 문서는 코퍼스 임베딩과 Milvus ingest를 연구실 서버에서 끝낸 뒤,
검색 런타임과 Qwen3-4B LoRA GRPO 학습을 하나의 Vast.ai 인스턴스에서
실행하는 절차다. 대여 시간에는 다운로드·빌드·코퍼스 ingest를 하지 않는
것이 목표다.

## 1. 확정 구조

| 항목 | 결정 |
| --- | --- |
| paper/chunk embedding | 연구실 서버 |
| Milvus 최초 ingest와 검색 검증 | 연구실 서버 |
| 학습 중 검색 | Vast 로컬 Milvus + BGE-M3 |
| 학습 | Vast의 RTX 5090 8장 |
| 디스크 | 700GB |
| 체크포인트 | Vast 최신 2개 유지, 완성 직후 연구실로 비동기 전송 |
| 장기 보관 | 연구실 서버가 authoritative copy |

학습의 critical path에는 연구실 서버 통신이 없다. query embedding,
Milvus 검색, DuckDB 조회, citation graph 조회는 모두 `/workspace`와
localhost에서 처리한다. 외부 통신은 judge API와 비동기 checkpoint
업로드뿐이다.

```mermaid
flowchart LR
    subgraph LAB["연구실 서버"]
        EMB["paper/chunk embedding"]
        LDB["Milvus 2.6.15 ingest"]
        SNAP["cold snapshot"]
        ARCHIVE["checkpoint archive"]
        EMB --> LDB --> SNAP
    end

    subgraph VAST["선택한 Vast offer · 8×5090 · 700GB"]
        TRAIN["Qwen3-4B LoRA GRPO"]
        BGE["BGE-M3 batched server · GPU 0"]
        DB["Milvus 2.6.15 + MinIO + etcd"]
        META["papers.duckdb + edges.parquet"]
        TRAIN --> BGE --> DB
        TRAIN --> META
    end

    SNAP -->|"대여 직후 1회 전송·복원"| DB
    TRAIN -->|"완성된 step만 비동기 전송"| ARCHIVE
```

## 2. 선택한 offer 검증 결과

조회 원본의 필요한 필드는
[`deploy/vast/offer-45028032.json`](../deploy/vast/offer-45028032.json)에
보존했다.

가용성은 고정값이 아니다. 2026-07-28 최종 준비 중 `45028032`이
`rentable=false, rented=false`로 바뀐 시점이 있었다. 따라서 이 문서의
사양 검증과 별개로 결제 직전 아래 명령의 `ok=true`가 필수다.

```bash
python scripts/check_vast_offer.py
```

선택 offer가 비가용이면 이 명령은 같은 hard minimum을 만족하는
8×5090 대체 offer를 가격순으로 함께 출력한다. 대체 offer로 자동 결제하지
않으며, ID·가격·신뢰도·네트워크를 확인하고 사용자가 선택한 뒤 진행한다.
대체 ID를 선택했다면 모든 dry-run/smoke/full 학습 명령에
`--offer-id 실제_ID`를 추가한다. 이 값은 manifest 메타데이터일 뿐
Hydra 학습 config를 바꾸지 않는다.

| 자원 | offer 45028032 |
| --- | ---: |
| GPU | RTX 5090 8장 |
| VRAM | 카드당 32,607MiB |
| CPU | EPYC 9654, effective CPU 192 |
| RAM | 773,644MiB |
| PCIe | Gen5 x16/GPU |
| NVLink | 없음 |
| 디스크 여유(조회 당시) | 2,125.5GB |
| 디스크 읽기 | 약 6,308MB/s |
| 네트워크 | down 3,222.6 / up 3,670.2Mbps |
| 신뢰도 | verified, 99.85877% |
| 드라이버/CUDA 상한 | 575.51.03 / 12.9 |
| compute 가격 | 약 $5.3333/h |
| 700GB 포함 추정 | 약 $5.5277/h |

8장 사이에 NVLink가 없으므로 TP=8로 한 모델을 가르는 구성은 사용하지
않는다. rollout은 `TP=1` 복제본 8개, actor/ref는 `fsdp_size=2`의
hybrid shard 그룹을 사용한다. 이 선택만 하드웨어 overlay이며 학습
recipe의 고유값은 바꾸지 않는다.

인스턴스를 연 직후 다음 검사가 이 사양과 700GB 볼륨, 32GiB 이상의
`/dev/shm`을 확인한다.

```bash
python scripts/vast_preflight.py --hardware-only
```

## 3. 실측 후 700GB로 올린 이유

가장 큰 항목은 약 3,400만 chunk의 1024차원 float32 vector다.

```text
34,000,000 × 1,024 × 4 bytes ≈ 139GB ≈ 130GiB
```

Milvus는 raw segment와 `HNSW(M=32, efConstruction=256)` index를 함께
보관한다. 연구실에서 실제 34,091,607개 chunk를 적재하고 FP32 HNSW를
생성해 보니, 영구 object와 94.84GiB DuckDB뿐 아니라 컬렉션 load 때
생기는 로컬 index cache도 고려해야 했다. paper dense/sparse index,
citation graph, 모델 11.78GiB, 최신 checkpoint 두 개, checkpoint 작성
중 임시 공간과 compaction 여유까지 합치면 500GB는 안전하지 않다.

최종 실측에서는 index build와 drop 대기 segment가 겹친 MinIO 사용량이
약 507GiB까지 올라 500GB를 실제로 초과했다. staging 124.706GiB를
제거하고 drop된 segment를 Milvus GC로 정리한 영구 object는 약 259GiB
(`HNSW index 129.338GiB`, active insert log `128.708GiB`)다. chunks를
실제 검색에 load했을 때 Milvus RSS peak는 약 148GiB였다. 따라서
정리된 steady state만 보고 디스크를 정하면 안 된다.

700GB에도 원본 S2ORC와 완료된 embedding parquet를 상시 두지 않는다.
Vast에서 cold snapshot 복원이 검증되면 전송 archive도 제거할 수 있다.
학습 전 `/workspace` 여유가 80GiB 미만이면 시작하지 말고 원인을
확인한다. 이 변경은 검색 index와 학습 config를 건드리지 않고 저장
여유만 늘린 것이다.

## 4. 고정된 소프트웨어와 모델

[`deploy/vast/versions.env`](../deploy/vast/versions.env)가 단일 source of
truth다.

| 항목 | pin |
| --- | --- |
| PyTorch image | `2.9.1-cuda12.8-cudnn9-devel` + digest |
| uv | `0.8.15` |
| Milvus | `2.6.15` |
| PyMilvus | lockfile의 `2.6.15` |
| etcd | `3.5.25` |
| MinIO | `RELEASE.2024-12-18T13-15-44Z` |
| LiteResearcher | `a44a2c1d0c55c15cb617eb4bacf2a1658ee59d70` |
| Qwen model revision | `768f209d9ea81521153ed38c47d515654e938aea` |
| BGE-M3 revision | `5617a9f61b028005a4858fdac845db406aefb181` |

legacy compose는 Milvus 2.5.4였지만 현재 lockfile의 PyMilvus 2.6.15와
연구실/Vast 양쪽을 동일하게 맞추기 위해 인프라만 2.6.15로 통일했다.
collection schema, embedding, 검색 파라미터, 학습 recipe는 바꾸지 않았다.

모델은 이미 다음 위치에 고정 revision으로 받아 검증했다.

```text
/mnt/DATA0/segyu/s2cs-vast-staging/models/
├── Qwen3-4B-Thinking-2507-768f209d/  7.51GiB
└── bge-m3-5617a9f6/                  4.27GiB
```

각 디렉터리의 `.s2cs-model-manifest.json`에 모든 파일의 크기와 SHA-256이
있다. 재검사는 다음과 같다.

```bash
/mnt/DATA0/segyu/s3-work/.venv/bin/python \
  scripts/prefetch_vast_models.py --verify-only
```

## 5. canonical 학습 데이터

원본 JSONL은 수정하지 않는다. `data/`는 Git ignore 대상이며 절대
stage/commit하지 않는다.

```text
dataset: trillionlabs/sim-scholar-qa-archive
revision: e3228efbacef6823e04cc22fd5c766f788485100
JSONL: data/qa/trainer_value4k_band.jsonl
SHA-256: 4f73bb307c8bf6c47953c5a39caa4aa60243c0b24376db9249260031fb02deb0
rows: 1,613
```

변환된 canonical parquet도 준비·전수 검증됐다.

```text
path: data/trajectories/verl/value4k_band17.parquet
SHA-256: c716e9434eac18596ce87c90f09aeaa75d4160d29e29096043675fe380b2b46b
rows: 1,613
agent_name: tool_agent
data_source: s2cs_qa
extra_info.answer_type: qa
```

원 실험 재현에서는 `train_files`와 `val_files` 모두 이 parquet이다.

## 6. 원 실험에서 바꾸면 안 되는 설정

`LegacyValue4kRecipe`에 아래 값을 고정했다.

| 설정 | 값 |
| --- | ---: |
| 모델 ID | `Qwen/Qwen3-4B-Thinking-2507` |
| train/val batch | 32 / 32 prompts |
| GRPO rollout `n` | 8 |
| trajectories/step | 256 |
| max prompt/response | 4,096 / 57,344 |
| rollout context | 65,536 |
| max assistant turns | 20 |
| max turn length | 4,096 |
| tool response | 10,000,000 chars, left truncation |
| sampling | temperature 0.7, top-p 0.95, top-k -1 |
| learning rate | `1e-6` |
| optimizer | warmup 0, weight decay 0.01, constant |
| PPO | epoch 1, KL off, clip 0.2/0.4, `seq-mean-token-mean` |
| TIS | threshold 2.0, token-level truncate |
| epochs / save frequency | 5 / 20 steps |
| historical SEAL | coefficient 0.02, projection layers 3 |
| judge model | `openai/gpt-oss-120b` |

LoRA만 의도적 알고리즘 변경이다.

```text
rank=32, alpha=32, target_modules=all-linear
SGLang load_format=safetensors
```

`safetensors`는 고정 revision base model을 먼저 읽은 뒤 merge된 LoRA
weight를 SGLang에 동기화하기 위한 필수 runtime 설정이다. 기존
full-parameter run의 `dummy` load를 그대로 쓰면 LoRA sync guard가 첫
rollout 전에 실행을 중단한다.

SEAL 여부는 자동 선택하지 않는다.

- `--seal-coef 0.02`: 기존 `value4k_band17_lr_seal`
- `--seal-coef 0.0`: 동일 recipe의 no-SEAL ablation

8×5090 overlay는 다음뿐이다.

```text
GPU=8, rollout TP=1, rollout replicas=8
FSDP group=2
actor/rollout/ref token budget=65,536 per GPU
SGLang memory utilization=0.50
agent workers=32
local actor checkpoint retention=2
```

## 7. 연구실에서 대여 전에 끝낼 순서

### 7.1 embedding 완료 검증

paper/chunk shard의 row 수를 기록하고 `.tmp`/`.partial`이 없어야 한다.

```bash
find data/processed/embeddings_paper data/processed/embeddings_chunk \
  -type f \( -name '*.tmp' -o -name '*.partial' \) -print

python scripts/tree_manifest.py create data/processed \
  --require papers.duckdb \
  --require edges.parquet \
  --require papers_meta.parquet \
  --require embeddings_paper \
  --require embeddings_chunk
```

현재 연구실 canonical 결과:

```text
corpus revision: 062f13fc37490221eac1ab6770e5adb0899819c4
BGE-M3 revision: 5617a9f61b028005a4858fdac845db406aefb181
paper embedding: 23 shards, 1,117,706 rows, 1,024-d dense + learned sparse
chunk embedding: 171 shards, 34,091,607 rows, 1,024-d dense
papers_meta: 1,117,706 rows
edges: 752,801 rows
```

### 7.2 동일 버전 Milvus에 ingest

연구실 `.env`를 만든 뒤 pin된 stack을 시작한다.

```bash
cp deploy/lab/runtime.env.example deploy/lab/.env
# 비밀번호와 S2CS_LAB_STATE_ROOT 수정
docker compose --env-file deploy/lab/.env \
  -f deploy/lab/docker-compose.yml up -d
```

그 다음 기존 bulk importer를 실행한다.

```bash
uv run python -m s2cs.env.etl.ingest_milvus \
  --milvus-uri http://127.0.0.1:19530 \
  --minio-endpoint 127.0.0.1:9000 \
  --minio-access-key minioadmin \
  --minio-secret-key 'DEPLOY_LAB_ENV의_값' \
  --embeddings-paper-dir data/processed/embeddings_paper \
  --embeddings-chunk-dir data/processed/embeddings_chunk \
  --papers-meta-path data/processed/papers_meta.parquet \
  --stage-workers 16
```

부분 ingest에서 `num_entities > 0`만 보고 완료로 오판하지 않도록 실제
기대 row 수와 collection entity count를 비교한다. paper dense/sparse,
chunk dense index와 실제 검색도 확인한다.

staging은 같은 `s3_prefix` 아래 MinIO에 완전히 올라간 shard를 재사용한다.
중단된 multipart upload는 완료 object로 보이지 않으므로 재시작해도
깨진 shard를 완료로 오판하지 않는다.

### 7.3 cold snapshot 생성

Milvus/MinIO/etcd를 모두 정상 종료한 뒤 세 데이터 디렉터리를 함께
snapshot한다. 실행 중인 상태를 복사하면 안 된다.

```bash
docker compose --env-file deploy/lab/.env \
  -f deploy/lab/docker-compose.yml down

scripts/pack_milvus_cold_snapshot.sh \
  /mnt/DATA0/segyu/s2cs-milvus-state \
  /mnt/DATA0/segyu/s2cs-vast-staging/milvus-cold-snapshot.tar.zst \
  --services-stopped
```

### 7.4 fixed bundle 갱신

모든 코드 변경이 끝난 시점에 source archive와 canonical data index를
다시 만든다.

```bash
python scripts/prepare_vast_bundle.py
```

이 시점의 bundle은 offer와 무관하게 만든다. `artifact-index.json`의
`vast_offer_id`는 `null`이며, 결제할 offer를 확정한 뒤 기록할 필요가
있을 때만 `--offer-id 실제_ID`로 다시 생성한다. 학습 launcher에도 같은
`--offer-id`를 주면 launch manifest에 남지만 Hydra config는 변하지 않는다.

### 7.5 runtime image build

일반 Vast 인스턴스에서는 Docker-in-Docker를 쓰지 않는다. 한 container
안에서 `supervisord`가 etcd, MinIO, Milvus, BGE-M3를 실행한다.

```bash
scripts/build_vast_image.sh REGISTRY/s2cs-vast:2026-07-28 --push
```

연구실 계정에는 Docker socket 권한이 없으므로 실제 build/push는 공개
builder 저장소의 GitHub Actions에서 수행한다.

```text
https://github.com/segyulee/s2cs-vast-runtime-build
```

workflow는 dependency cache를 사용하고, `verl`, `sglang`, `peft`,
`transformers`, `flash_attn`, `flashinfer` 및 LoRA-to-SGLang sync
함수를 image build 중 검사한다. 최종 실행에는 tag가 아니라 workflow가
기록한 `ghcr.io/...@sha256:...` digest를 쓴다.

2026-07-28 최종 build 결과:

```text
builder commit: 18ede53a442dce8d98c80aa763c6856021f83806
workflow run: https://github.com/segyulee/s2cs-vast-runtime-build/actions/runs/30346022523
image: ghcr.io/segyulee/s2cs-vast@sha256:bdaaf80f76fd2d098325b891e4dec8ee1a9f8642660ac4bab006889a19005b1b
vendor tests: 6 passed
anonymous GHCR digest verification: passed
```

연구실에서 생성한 cold snapshot은 다음과 같다.

```text
path: /mnt/DATA0/segyu/s2cs-vast-staging/milvus-cold-snapshot.tar.zst
bytes: 276,608,602,029
SHA-256: 7a8020113c9542cd978d47a55c88ffaa08017febb6b5ccf2d6e431018927d0cd
archive entries: 56,805
unexpected top-level paths: 0
```

## 8. 대여 직후 실행 순서

결제 버튼을 누르기 직전에 availability와 사양을 다시 확인한다.

```bash
python scripts/check_vast_offer.py
```

1. 직전 검사에서 `ok=true`인 offer(또는 사용자가 선택한 대체 offer)를
   700GB로 생성한다.
2. 미리 push한 image digest를 사용한다.
3. launch mode는 `SSH`로 선택하고 on-start에 아래 한 줄을 넣는다.
4. Docker options에 `--shm-size=64g`를 넣는다.
5. 외부로는 SSH port만 사용하고 19530/8000/9000을 공개하지 않는다.
6. SSH host와 port를 받은 즉시 hardware preflight를 실행한다.

```bash
bash /opt/scholar-search-rl/deploy/vast/onstart.sh
```

Vast의 SSH/Jupyter launch mode는 image의 원래 `ENTRYPOINT`를 대체하므로
on-start가 supervisor wrapper를 명시적으로 실행해야 한다. 최초 기동에는
빈 Milvus를 자동 시작하지 않는다. snapshot 복원이 `.initialized` marker를
만든 뒤부터 재기동 시 서비스가 자동 복구된다.

참고: [Vast Docker 실행 환경](https://docs.vast.ai/guides/instances/docker-environment),
[Vast template launch mode](https://docs.vast.ai/guides/templates/template-settings)

```bash
python scripts/vast_preflight.py --hardware-only
```

고정 artifact를 전송한다.

```bash
scripts/upload_vast_assets.sh USER@HOST SSH_PORT
scripts/upload_vast_metadata.sh USER@HOST SSH_PORT \
  /shared/segyu/datasets/s3/processed
scripts/stream_milvus_snapshot.sh USER@HOST SSH_PORT \
  /mnt/DATA0/segyu/s2cs-vast-staging/milvus-cold-snapshot.tar.zst
```

마지막 명령은 local archive를 checksum 검증한 뒤 SSH pipe에서 바로
압축 해제한다. Vast에 `archive + 풀린 state` 두 벌을 동시에 저장하지
않으므로 700GB 볼륨의 peak 사용량을 줄인다.

Vast에서 runtime 환경을 만든다. 서비스는 loopback에만 bind한다.

```bash
cd /workspace/scholar-search-rl
cp deploy/vast/runtime.env.example /workspace/runtime.env
# MinIO 비밀번호는 연구실 snapshot과 같은 값으로 수정

cp .env.example /workspace/training.env
# 아래 경로와 judge key를 설정
```

```dotenv
S2CS_MILVUS_URI=http://127.0.0.1:19530
S2CS_PAPERS_DB=/workspace/data/processed/papers.duckdb
S2CS_EDGES_PATH=/workspace/data/processed/edges.parquet
S2CS_MODEL=BAAI/bge-m3
S2CS_EMBED_URL=http://127.0.0.1:8000
JUDGE_BASE_URL=https://openrouter.ai/api/v1
JUDGE_MODEL=openai/gpt-oss-120b
JUDGE_API_KEY=REDACTED
JUDGE_MAX_CONCURRENCY=16
WANDB_API_KEY=REDACTED
# API key를 쓰지 않을 때: WANDB_MODE=offline
```

stream 복원이 만든 `.initialized` marker를 확인한 뒤 서비스를 시작한다.

```bash
test -f /workspace/services/.initialized
supervisorctl -s unix:///workspace/services/supervisor.sock start etcd minio milvus embed
supervisorctl -s unix:///workspace/services/supervisor.sock status
curl -fsS http://127.0.0.1:8000/health | jq
curl -fsS http://127.0.0.1:9091/healthz
```

BGE-M3 query encoder는 기본적으로 GPU 0에 함께 올리고 batch 32를 쓴다.
GPU 0도 학습 GPU에서 제외하지 않는다. 첫 2-step smoke에서는 SGLang
memory utilization `0.50`으로 시작하고, GPU 0만 OOM이면 `0.45`로 낮춘다.
그래도 부족할 때만 `S2CS_EMBED_DEVICE=cpu`로 fallback한다.

## 9. 전체 preflight와 smoke training

다음 명령은 모델·canonical data SHA, DuckDB/edges schema, BGE dense
1024차원과 sparse 출력, Milvus collection/entity/index를 확인한다.
`--smoke-tools`는 citation graph까지 읽어 실제 도구를 호출하므로 전체
학습 전에 한 번 실행한다.

```bash
python scripts/vast_preflight.py --smoke-tools
```

canonical command만 먼저 확인한다.

```bash
scripts/train_qwen3_4b_lora_8x5090.sh \
  --seal-coef 0.02 \
  --model-path /workspace/models/Qwen3-4B-Thinking-2507-768f209d \
  --dry-run
```

그 다음 2-step 진단 실행으로 checkpoint 생성과 resume를 시험한다.
아래는 의도적으로 save/total step만 바꾸므로 canonical 학습이 아니다.

```bash
scripts/train_qwen3_4b_lora_8x5090.sh \
  --seal-coef 0.02 \
  --model-path /workspace/models/Qwen3-4B-Thinking-2507-768f209d \
  --experiment-name value4k-band17-lora-seal-smoke \
  --allow-noncanonical-overrides \
  -- \
  trainer.total_training_steps=2 \
  trainer.save_freq=1
```

smoke 성공 후 전체 학습은 override 없이 실행한다.

```bash
scripts/train_qwen3_4b_lora_8x5090.sh \
  --seal-coef 0.02 \
  --model-path /workspace/models/Qwen3-4B-Thinking-2507-768f209d \
  --experiment-name value4k-band17-lora-seal-v1
```

## 10. checkpoint 즉시 역전송

verl의 `latest_checkpointed_iteration.txt`가 갱신된 checkpoint만 보낸다.
수신 측에서는 `.incoming/global_step_N.partial`에 받은 뒤 atomic rename
한다. tensor는 압축하지 않고 기본 50MiB/s로 제한하여 judge/학습 통신과
디스크를 잠식하지 않는다.

```bash
python scripts/sync_checkpoints.py \
  --source-root /workspace/checkpoints/value4k-band17-lora-seal-v1 \
  --remote checkpoint-uploader@LAB_SERVER:/data/s2cs-checkpoints/value4k-band17-lora-seal-v1 \
  --port 22 \
  --identity-file /workspace/secrets/checkpoint_ed25519 \
  --bandwidth-mib 50
```

운영 규칙:

- 전송은 한 번에 한 checkpoint만 한다.
- 실패하면 같은 `.partial`로 rsync가 재개한다.
- remote final rename 전에는 성공으로 기록하지 않는다.
- 연구실에는 model, optimizer, extra/RNG state를 모두 보관한다.
- 업로드가 두 save 주기보다 느리면 retention만 3으로 늘린다.

## 11. 중단 기준과 모니터링

```bash
nvidia-smi topo -m
nvidia-smi dmon -s pucvmet -d 1
watch -n 10 df -h /workspace
curl -fsS http://127.0.0.1:8000/metrics | jq
```

다음을 계속 본다.

- GPU별 VRAM/OOM, PCIe 오류, temperature
- Ray/SGLang worker와 cache eviction
- BGE queue depth, batch size, latency
- Milvus 검색 오류와 p95
- judge 429/5xx/timeout
- reward trace
- Vast checkpoint step과 연구실 수신 step 차이
- `/workspace` 사용률

디스크 90%, 반복 OOM, Milvus entity/index 불일치, BGE sparse 출력 소실,
checkpoint 역전송 두 주기 이상 지연 중 하나라도 발생하면 전체 학습을
중단하고 원인을 먼저 해결한다.

## 12. 준비 상태

- [x] offer 45028032 사양/가격 snapshot
- [x] 8×5090 launcher와 하드웨어/recipe 분리
- [x] legacy value4k 고유 config 고정 및 override 보호
- [x] canonical 1,613행 JSONL/parquet 전수 검증
- [x] Qwen/BGE 고정 revision 다운로드와 파일별 SHA-256
- [x] batched BGE-M3 `/encode`, `/health`, `/metrics`
- [x] Docker-in-Docker 없는 supervisor runtime
- [x] 연구실/Vast Milvus 2.6.15 고정 stack
- [x] 재개 가능한 asset/corpus/snapshot 업로드 도구
- [x] checkpoint atomic 역전송 도구
- [x] hardware/service/corpus/tool preflight
- [x] 연구실 paper/chunk embedding 완료 및 34,091,607 chunk 전수 무결성 검사
- [x] 연구실 ingest, 전체 9-tool smoke, GC 후 재검증, cold snapshot 생성
- [x] GitHub Actions runtime image build/push 및 anonymous digest 검증
- [ ] Vast 대여 후 hardware preflight
- [ ] snapshot restore와 전체 preflight
- [ ] 2-step smoke, checkpoint 왕복, resume
- [ ] 전체 학습
