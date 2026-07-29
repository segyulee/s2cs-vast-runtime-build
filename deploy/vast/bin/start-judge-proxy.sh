#!/usr/bin/env bash
set -euo pipefail

# shellcheck source=load-runtime-env.sh
source /opt/scholar-search-rl/deploy/vast/bin/load-runtime-env.sh

secret_file="${JUDGE_PROXY_SECRET_FILE:-/workspace/secrets/openrouter_judge.key}"
upstream="${JUDGE_PROXY_UPSTREAM_URL:-https://openrouter.ai/api/v1}"

if [[ ! -f "${secret_file}" ]]; then
  echo "judge proxy credential file is missing: ${secret_file}" >&2
  exit 66
fi
if [[ "$(stat -c '%a' "${secret_file}")" != "600" ]]; then
  echo "judge proxy credential file must have mode 600: ${secret_file}" >&2
  exit 65
fi

exec /opt/scholar-search-rl/.venv/bin/python \
  /opt/scholar-search-rl/scripts/judge_credential_proxy.py \
  --secret-file "${secret_file}" \
  --upstream "${upstream}" \
  --host 127.0.0.1 \
  --port "${JUDGE_PROXY_PORT:-8010}"
