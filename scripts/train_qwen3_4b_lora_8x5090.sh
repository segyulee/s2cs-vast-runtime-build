#!/usr/bin/env bash
set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

exec uv run --no-sync python -m s2cs.trainer.qwen3_lora_8x5090 "$@"
