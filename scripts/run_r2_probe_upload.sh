#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
config="${S2CS_R2_ENV_FILE:-${XDG_CONFIG_HOME:-${HOME}/.config}/s2cs/r2.env}"
plan="${S2CS_R2_PROBE_PLAN:-/mnt/DATA0/segyu/s2cs-vast-staging/r2-probe-plan.json}"
runtime="${S2CS_R2_PROBE_RUNTIME:-/mnt/DATA0/segyu/s2cs-vast-staging/r2-probe-runtime.json}"
staging_python="${S2CS_STAGING_PYTHON:-/mnt/DATA0/segyu/s2cs-vast-4xpro6000-venv/bin/python}"

if [[ ! -f "${config}" || "$(stat -c '%a' "${config}")" != "600" ]]; then
  echo "R2 credential file must exist with mode 600: ${config}" >&2
  exit 2
fi
if [[ ! -x "${staging_python}" ]]; then
  echo "staging Python is unavailable: ${staging_python}" >&2
  exit 2
fi

# shellcheck disable=SC1090
set -a
source "${config}"
set +a
: "${R2_ENDPOINT_URL:?missing R2_ENDPOINT_URL}"
: "${R2_BUCKET:?missing R2_BUCKET}"
: "${AWS_ACCESS_KEY_ID:?missing AWS_ACCESS_KEY_ID}"
: "${AWS_SECRET_ACCESS_KEY:?missing AWS_SECRET_ACCESS_KEY}"

"${staging_python}" "${repo}/scripts/s3_transfer.py" upload \
  --plan "${plan}" \
  --bucket "${R2_BUCKET}" \
  --region auto \
  --endpoint-url "${R2_ENDPOINT_URL}" \
  --workers 8

"${staging_python}" "${repo}/scripts/s3_transfer.py" presign \
  --plan "${plan}" \
  --bucket "${R2_BUCKET}" \
  --region auto \
  --endpoint-url "${R2_ENDPOINT_URL}" \
  --expires-seconds 7200 \
  --output "${runtime}"

echo "Verified probe objects and wrote a mode-600 runtime manifest:"
echo "  ${runtime}"
