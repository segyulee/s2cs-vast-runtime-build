<p align="center">
  <img src="assets/s3-logo.png" alt="Simulated Scholar Search (S3) logo" width="240">
</p>

<h1 align="center">Simulated Scholar Search (S3)</h1>

<p align="center">
  A local scientific-literature environment for training and evaluating search agents.
</p>

<p align="center">
  <a href="https://github.com/trillion-labs/scholar-search-rl/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-4f46e5.svg" alt="Apache 2.0 license"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white" alt="Python 3.12">
  <a href="https://huggingface.co/collections/trillionlabs/simulated-scholar-search-s3-models-and-datasets-6a42188a4d64a10aa86ccd61"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face%20Collection-FFD21E.svg" alt="Hugging Face collection"></a>
  <img src="https://img.shields.io/badge/Trainer-verl-7C3AED.svg" alt="verl trainer">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#system-overview">System overview</a> ·
  <a href="#repository-map">Repository map</a> ·
  <a href="#citation">Citation</a>
</p>

S3 is a controlled scientific-literature search environment for reinforcement
learning. Agents search a local corpus, inspect papers, follow citations, and
submit answers through a nine-tool interface—without calling a live search API
during every rollout.

| Corpus | Retrieval | Agent | Training |
| --- | --- | --- | --- |
| ~1.12M computer-science papers | Milvus + DuckDB + BGE-M3 | Multi-turn ReAct, 9 tools | verl integration |

The main research question is whether search behavior learned in a reproducible
local environment transfers to new corpora and search surfaces.

## Start here

| If you want to… | Start with |
| --- | --- |
| Understand the search environment | [`src/s2cs/env`](src/s2cs/env) and the [system overview](#system-overview) |
| Study the agent loop and tool calls | [`src/s2cs/agent`](src/s2cs/agent) |
| Generate research questions | [`src/s2cs/synthesis`](src/s2cs/synthesis) |
| Connect S3 to verl | [`src/s2cs/trainer`](src/s2cs/trainer) and [`configs/trainer`](configs/trainer) |
| Run evaluation adapters | [`src/s2cs/eval`](src/s2cs/eval) |
| Inspect behavior without services | [`tests`](tests) |

## System overview

```mermaid
flowchart LR
    Q[Questions] --> A[ReAct agent]
    A <--> T[Nine literature tools]
    T --> M[(Milvus)]
    T --> D[(DuckDB)]
    T --> C[Citation graph]
    A --> R[Trajectory + outcome reward]
    R --> V[verl training]
```

The environment supports hybrid paper and passage retrieval, full-text reading,
forward and reverse citation traversal, and explicit answer submission. The
synthesis modules create single-hop, multi-hop, and paper-set questions; the
evaluation modules adapt the same agent to literature and general-search
benchmarks.

## Quick start

The resolved environment targets Python 3.12 on Linux with CUDA 12.8.
[uv](https://docs.astral.sh/uv/) is used for dependency management.

```bash
git clone https://github.com/trillion-labs/scholar-search-rl.git
cd scholar-search-rl

cp .env.example .env
uv sync --group dev --group eval
uv run pytest tests --ignore=tests/trainer
```

The tests use mocks for external services, so they are the quickest way to
inspect tool and agent behavior before building the corpus.

### Trainer environment

```bash
uv sync --group dev --group trainer
src/s2cs/trainer/vendor_setup.sh
```

`vendor_setup.sh` checks out the exact LiteResearcher commit used by the legacy
value4k run (`a44a2c1d0c55c15cb617eb4bacf2a1658ee59d70`) into a gitignored
directory, applies the integration patches, and installs it as an editable
package. `VERL_SRC` remains available for an already-pinned local checkout.

### Qwen3-4B LoRA on 8× RTX 5090

The launcher separates the recovered legacy `value4k_band17_lr_seal` semantics
from the explicit LoRA adaptation and the eight-5090 hardware overlay. It uses
`Qwen/Qwen3-4B-Thinking-2507`, the canonical 1,613-row difficulty-band parquet,
rank-32 all-linear LoRA, two-GPU FSDP shard groups, and eight independent TP=1
SGLang rollout replicas. The patch set merges adapted layers for SGLang weight
synchronization so rollout follows the current LoRA policy.

The canonical ignored data files are:

- `data/qa/trainer_value4k_band.jsonl`
- `data/trajectories/verl/value4k_band17.parquet`

Both train and validation use the same parquet. Do not stage anything under
`data/`.

The original run used SEAL coefficient `0.02`, but the new LoRA run may disable
it. The launcher therefore requires an explicit choice: pass `--seal-coef 0.02`
for the legacy `lr_seal` behavior or `--seal-coef 0.0` for an ablation.
Retrieval must use a full BGE-M3 dense+sparse `/encode` service through
`S2CS_EMBED_URL`; the dense-only OpenAI-compatible embedding path changes the
retrieval environment.

Inspect the complete command without requiring CUDA:

```bash
scripts/train_qwen3_4b_lora_8x5090.sh \
  --seal-coef 0.02 \
  --dry-run
```

Launch after the trainer environment and services are ready:

```bash
scripts/train_qwen3_4b_lora_8x5090.sh \
  --seal-coef 0.02 \
  --experiment-name value4k-band17-lora-seal-v1
```

The launcher validates GPU count/VRAM, shared memory, packages, dataset paths,
and service settings before starting Ray. It writes a redacted launch manifest,
keeps full reward traces, resumes checkpoints automatically, and retains the
latest two actor checkpoints. Generated recipe values are protected from
accidental trailing Hydra overrides. A deliberately non-canonical diagnostic
run must say so explicitly:

```bash
scripts/train_qwen3_4b_lora_8x5090.sh \
  --seal-coef 0.0 \
  --allow-noncanonical-overrides \
  -- \
  trainer.total_training_steps=100 \
  actor_rollout_ref.actor.optim.lr=5e-6
```

For a container, allocate at least 10 GiB of `/dev/shm`; otherwise pass
`--no-use-shm`. `--skip-runtime-service-check` is only for isolated diagnostics;
it is not a valid canonical value4k run mode.

The Korean deployment and operations checklist for the baseline Vast.ai offer
`45028032` or a revalidated equivalent (8× RTX 5090) is in
[`docs/vast_8x5090_runbook.ko.md`](docs/vast_8x5090_runbook.ko.md).

The current pre-rental target is the fixed no-SEAL 4×RTX PRO 6000 profile:

```bash
scripts/train_qwen3_4b_lora_4xpro6000.sh \
  --seal-coef 0.0 \
  --model-path /workspace/models/Qwen3-4B-Thinking-2507-768f209d \
  --dry-run
```

That profile forces rollout/FSDP/TP topology `4/2/1`, keeps the canonical
batch, rollout, context, optimizer and lifecycle values, and rejects
OpenRouter embeddings in production. The actual judge key is read only by a
loopback credential proxy from a mode-600 file; Ray receives a dummy key.

### Working with coding agents

Point the agent to the [repository map](#repository-map) and `.env.example`
first. On a non-CUDA machine, use read-only or dependency-light checks instead
of rewriting the Linux lockfile:

```bash
uv lock --check
python -m compileall -q src tests
```

## Build the corpus

The base corpus is
[`AlgorithmicResearchGroup/s2orc-cs-enriched`](https://huggingface.co/datasets/AlgorithmicResearchGroup/s2orc-cs-enriched).
Start with the downloader:

```bash
uv run python -m s2cs.env.etl.download --help
uv run python -m s2cs.env.etl.download --revision <dataset-revision>
```

The complete environment also requires paper and passage embeddings, DuckDB
indexes, a citation-edge store, and Milvus ingestion. Configure local paths and
service endpoints in `.env`.

## Repository map

```text
src/s2cs/env/         Retrieval environment, corpus ETL, and paper tools
src/s2cs/agent/       Agent loop, policy, judging, and trajectories
src/s2cs/synthesis/   Question synthesis, filtering, and difficulty grading
src/s2cs/eval/        Literature-search and web-search evaluation adapters
src/s2cs/trainer/     verl data, tools, rewards, and integration patches
configs/trainer/      Trainer tool configuration
tests/                Mock-based unit tests
```

The Python package is named `s2cs`; the project and environment are referred to
as **Simulated Scholar Search (S3)**.

## Research scope

S3 is intended for studying:

- simulated-to-real transfer of search behavior;
- curriculum and question design for search agents;
- scientific-literature retrieval with citation navigation; and
- outcome-based rewards for multi-turn tool use.

It is not a hosted search product or a drop-in Semantic Scholar replacement.

## Acknowledgements

The training integration uses [verl](https://github.com/volcengine/verl).
Integration patches are included under `src/s2cs/trainer/patches/`.

## Citation

If S3 is useful in your research, cite the software using
[`CITATION.cff`](CITATION.cff).

## License

Released under the [Apache License 2.0](LICENSE).
