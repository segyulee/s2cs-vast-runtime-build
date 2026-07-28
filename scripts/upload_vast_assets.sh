#!/usr/bin/env bash
# Upload immutable artifacts after Vast supplies an SSH host and port.
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "usage: $0 USER@HOST SSH_PORT [STAGING_ROOT]" >&2
  exit 64
fi

target="$1"
port="$2"
staging_root="${3:-/mnt/DATA0/segyu/s2cs-vast-staging}"
ssh_command="ssh -p ${port} -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=4"

for required in \
  "${staging_root}/artifact-index.json" \
  "${staging_root}/models/Qwen3-4B-Thinking-2507-768f209d/.s2cs-model-manifest.json" \
  "${staging_root}/models/bge-m3-5617a9f6/.s2cs-model-manifest.json" \
  "${staging_root}/data/qa/trainer_value4k_band.jsonl" \
  "${staging_root}/data/trajectories/verl/value4k_band17.parquet"; do
  if [[ ! -f "${required}" ]]; then
    echo "required staged artifact is missing: ${required}" >&2
    exit 66
  fi
done

${ssh_command} "${target}" \
  "mkdir -p /workspace/models /workspace/data/qa /workspace/data/trajectories/verl /workspace/staging"

rsync --archive --partial --delay-updates --info=progress2,stats2 \
  -e "${ssh_command}" \
  "${staging_root}/models/" "${target}:/workspace/models/"

rsync --archive --partial --delay-updates --info=progress2,stats2 \
  -e "${ssh_command}" \
  "${staging_root}/data/" "${target}:/workspace/data/"

rsync --archive --partial --delay-updates --info=progress2,stats2 \
  -e "${ssh_command}" \
  "${staging_root}/artifact-index.json" \
  "${staging_root}/source/scholar-search-rl.tar.zst" \
  "${target}:/workspace/staging/"

${ssh_command} "${target}" \
  "/opt/scholar-search-rl/.venv/bin/python /opt/scholar-search-rl/scripts/prefetch_vast_models.py \
    --output-dir /workspace/models --verify-only"

echo "fixed Vast assets uploaded; run scripts/vast_preflight.py on the instance"
