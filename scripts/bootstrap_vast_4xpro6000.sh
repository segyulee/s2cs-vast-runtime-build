#!/usr/bin/env bash
set -euo pipefail

manifest="${1:-/workspace/transfer-runtime.json}"
repo="/opt/scholar-search-rl"
supervisor_url="unix:///workspace/services/supervisor.sock"

python "${repo}/scripts/bootstrap_from_object_store.py" \
  --manifest "${manifest}" \
  --snapshot-workers 8 \
  --auxiliary-workers 4

for env_file in /workspace/runtime.env /workspace/training.env; do
  if [[ ! -f "${env_file}" ]]; then
    echo "required secret/runtime environment file is missing: ${env_file}" >&2
    exit 66
  fi
  if [[ "$(stat -c '%a' "${env_file}")" != "600" ]]; then
    echo "environment file must have mode 600: ${env_file}" >&2
    exit 65
  fi
done

judge_secret="${JUDGE_PROXY_SECRET_FILE:-/workspace/secrets/openrouter_judge.key}"
if [[ ! -f "${judge_secret}" ]]; then
  echo "required judge credential file is missing: ${judge_secret}" >&2
  exit 66
fi
if [[ "$(stat -c '%a' "${judge_secret}")" != "600" ]]; then
  echo "judge credential file must have mode 600: ${judge_secret}" >&2
  exit 65
fi

# The training file contains only the loopback proxy URL and dummy judge key.
# It may also contain W&B credentials needed by the driver.
set -a
# shellcheck disable=SC1091
source /workspace/training.env
set +a

for service in etcd minio milvus embed judge-proxy; do
  status="$(supervisorctl -s "${supervisor_url}" status "${service}" 2>/dev/null || true)"
  if [[ "${status}" != *"RUNNING"* ]]; then
    supervisorctl -s "${supervisor_url}" start "${service}"
  fi
done

python "${repo}/scripts/vast_preflight.py" \
  --hardware-profile 4xpro6000 \
  --smoke-tools

"${repo}/scripts/train_qwen3_4b_lora_4xpro6000.sh" \
  --seal-coef 0.0 \
  --experiment-name value4k-band17-lora-noseal-4xpro6000-v1 \
  --offer-id "${VAST_OFFER_ID:-28705524}" \
  --model-path /workspace/models/Qwen3-4B-Thinking-2507-768f209d \
  --dry-run

mkdir -p /workspace/.bootstrap
touch /workspace/.bootstrap/ready-for-2-step-smoke
echo "ready for canonical no-SEAL 2-step smoke"
