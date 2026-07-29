#!/usr/bin/env bash
set -euo pipefail

# shellcheck source=load-runtime-env.sh
source /opt/scholar-search-rl/deploy/vast/bin/load-runtime-env.sh

model_path="${S2CS_EMBED_MODEL_PATH:-/workspace/models/bge-m3-5617a9f6}"
if [[ ! -d "${model_path}" ]]; then
  echo "BGE-M3 snapshot is missing: ${model_path}" >&2
  exit 66
fi

export OMP_NUM_THREADS="${S2CS_EMBED_OMP_NUM_THREADS:-32}"
export MKL_NUM_THREADS="${S2CS_EMBED_MKL_NUM_THREADS:-32}"

exec /opt/scholar-search-rl/.venv/bin/python -m s2cs.env.embed_server \
  --host 127.0.0.1 \
  --port "${S2CS_EMBED_PORT:-8000}" \
  --model "${model_path}" \
  --device "${S2CS_EMBED_DEVICE:-cuda:0}" \
  --max-batch "${S2CS_EMBED_MAX_BATCH_SIZE:-32}" \
  --wait-ms "${S2CS_EMBED_BATCH_WAIT_MS:-5}" \
  --request-timeout "${S2CS_EMBED_REQUEST_TIMEOUT_SECONDS:-120}"
