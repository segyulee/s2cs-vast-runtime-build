# Vast 4×RTX PRO 6000 no-SEAL 사전 대여 handoff

생성 시각: 2026-07-29T08:22:00Z  
판정: **READY_TO_RENT**

이 문서는 Vast instance를 생성하지 않은 상태에서 완료한 재현 가능한 사전
준비 결과다. 이 작업 중 Vast 변경 작업, 학습, GPU smoke, R2 object 삭제는
수행하지 않았다. Vast mutation 수는 `0`이다.

## 고정 source와 image

| 항목 | 값 |
| --- | --- |
| build/source commit | `d3d79e4b3e035c3c915b1f21f3d954bfdb64c84d` |
| source tree | `b5fdd8e321160a46780c104aa73060966e626dff` |
| build source clean | `true` |
| source bundle SHA-256 | `bd7b822fb11b27b3b14dafa8726e190006afc9c2272a912865a49571ff931b0e` |
| immutable image | `ghcr.io/segyulee/s2cs-vast@sha256:d7cb1db745cbea3a7ec8a6d4edab6fe6db2dc8f4f4d8077410dcce9dd091ed93` |
| image workflow | [run 30433216945](https://github.com/segyulee/s2cs-vast-runtime-build/actions/runs/30433216945) |
| workflow source/head commit | `d3d79e4b3e035c3c915b1f21f3d954bfdb64c84d` |
| workflow 결과 | `success` |
| OCI revision | source commit과 일치 |
| anonymous pull | workflow 통과, 별도 manifest GET `HTTP 200`, digest 일치 |
| CPU container smoke | entrypoint, judge proxy, supervisor, service binaries, Python imports 통과 |

image build context와 R2 source bundle은 같은 clean commit에서 생성됐다.
builder 저장소의 branch에는 원본과 동일한 commit object와 tree가 게시됐다.
원본 `origin`에는 현재 계정의 push 권한이 없어 `403`으로 실패했으며 main
branch에는 merge하지 않았다. 위 image는 tag가 아니라 digest로 사용해야 한다.

image는 digest가 고정된 PyTorch CUDA base, frozen `uv.lock`, checksum이 고정된
Milvus/etcd/MinIO를 사용한다. build 중 exact package version, import, LoRA
lazy merge/sync, allocator guard, proxy, R2 checkpoint marker 관련 테스트를
통과했다.

## 학습·보안 계약

- 4×RTX PRO 6000, rollout replicas `4`, FSDP `2`, TP `1`만 허용한다.
- no-SEAL만 허용하며 coefficient는 `0.0`, experiment name에는 `noseal`을
  강제한다.
- train/val batch `32/32`, rollout `n=8`, trajectories/step `256`,
  prompt/response/context `4096/57344/65536`, turns `20`, turn length
  `4096`, temperature/top-p/top-k `0.7/0.95/-1`, LR `1e-6`,
  epochs/save `5/20`, LoRA rank/alpha `32/32`와 `all-linear`를 유지한다.
- production retrieval은 local BGE-M3 dense `1024` + learned sparse이며
  OpenRouter embedding 변수가 있으면 preflight가 실패한다.
- 실제 judge credential은 mode-600 secret file과 `127.0.0.1` 전용
  credential-injecting proxy에만 존재한다. Ray driver/worker에는 loopback
  URL과 dummy key만 전달하고 실제 key와 secret file 경로를 제거한다.
- proxy는 Authorization header, body, 요청 경로를 로그로 남기지 않는다.
- checkpoint는 `.partial`을 무시하고 파일 목록·크기 검증 뒤
  `complete.json`을 마지막에 게시한다. downloader는 marker가 있는
  checkpoint만 선택한다. checkpoint 전체 SHA는 계산하지 않는다.

## 검증 결과

| 검사 | 결과 |
| --- | --- |
| `tests/trainer tests/env` | `179 passed`, `9 warnings` |
| Ruff | 통과 |
| vendor patch clean apply | 통과 |
| secret literal/source-path scan | 후보 `0` |
| canonical dry-run | 통과 |
| launcher SHA-256 | `49e4dd78e8d95bb8dcf08d8f3f6cd11acf8e1a71101324df57d8ce1cece35053` |
| dry-run SHA-256 | `a72f572a67bf96176cc1a327a8180217f9f9af31c294612cd54710389ea8430d` |
| canonical JSONL SHA-256 | `4f73bb307c8bf6c47953c5a39caa4aa60243c0b24376db9249260031fb02deb0` |
| canonical parquet SHA-256 | `c716e9434eac18596ce87c90f09aeaa75d4160d29e29096043675fe380b2b46b` |
| canonical dataset revision | `e3228efbacef6823e04cc22fd5c766f788485100` |
| Qwen model revision | `768f209d9ea81521153ed38c47d515654e938aea` |
| BGE-M3 revision | `5617a9f61b028005a4858fdac845db406aefb181` |

상세 canonical 감사는
[`vast_4xpro6000_config_audit.ko.md`](vast_4xpro6000_config_audit.ko.md)에
기록했다.

## R2 staging

| 항목 | 값 |
| --- | ---: |
| transfer plan SHA-256 | `f0477108d5b9f845b812ae189345e10a2344baafb05ebb63e6c69f932ba53fab` |
| planned/verified objects | `184 / 184` |
| total bytes | `391,108,440,315` |
| HEAD size + SHA-256 metadata | 전체 통과 |
| 마지막 upload | 변경 source object `1`, 기존 object skip `183` |
| presigned runtime manifest | 생성하지 않음 |

고정 artifact 계약:

- Milvus cold snapshot:
  `7a8020113c9542cd978d47a55c88ffaa08017febb6b5ccf2d6e431018927d0cd`
- papers metadata DB:
  `713f3d45d8707268f0814a096aed60baefe689e8b0d49080d0885dee81e45a58`
- Qwen model manifest:
  `4022ff271f2a4053f019b596408c68f376cc10c3b1f0434a2832abd20502b99d`
- BGE-M3 manifest:
  `f6c118e5691855143cc31220dec6362567e8eb6c7aad67402e8bf2e474067827`

실측 R2→machine 48274 전송률은 `148.5 MiB/s`다. bootstrap 목표/경고/hard
timeout은 각각 `60/75/90분`이다. presigned runtime manifest는 만료 시간을
피하기 위해 실제 대여 직전에만 만들며 URL을 로그나 handoff에 기록하지 않는다.

## 마지막 read-only offer 조회

조회 시각: 2026-07-29T07:54:13Z

| 우선순위 | machine / offer | 상태 | 주요 gate |
| --- | --- | --- | --- |
| 1 | `48274 / 28705524` | 통과, rentable | verified, 4×RTX PRO 6000, GPU `97,887 MiB`, CPU `128`, RAM `503.7 GiB`, reliability `99.76788%`, 700GB 포함 예상 `$7.1926/h` |
| 2 | `56389 / 32092408` | 실패 | 조회 시점에 rentable이 아님 |
| 기타 동일 GPU 후보 | 없음 | 해당 없음 | 다른 GPU 계열 fallback 금지 |

offer 상태는 변할 수 있으므로 실제 대여 직전에 같은 read-only validator를 다시
실행한다. 우선순위 1이 gate를 통과하지 못하면 우선순위 2, 그다음 verified
exact 4×RTX PRO 6000만 검토하며, 없으면 `BLOCKED`로 전환한다.

## 대여 직전/직후 절차

대여 직전에는 offer를 read-only로 재조회하고, 고정 plan용 presigned runtime
manifest를 새로 생성한다. 그 전까지의 사전 준비는 완료됐다. 이 handoff 작성
과정에서는 Vast instance를 생성하지 않았다.

대여 후 처음 검증할 항목은 다음 네 가지다.

1. 실제 GPU VRAM peak
2. canonical 2-step GPU smoke
3. marker가 완료된 checkpoint의 실제 resume
4. full training

이 네 항목은 의도적으로 아직 미검증이다. 예측값이나 CPU 검증을 GPU 실측으로
간주하지 않는다.

## READY_TO_RENT 판정 근거

clean source commit 고정, 새 4×PRO6000 immutable image, anonymous pull,
관련 테스트, loopback secret proxy, canonical dry-run, R2 planned object
전체 HEAD 검증이 모두 통과했다. presign만 실제 대여 직전에 남아 있고 Vast
mutation은 `0`이므로 `READY_TO_RENT`다.
