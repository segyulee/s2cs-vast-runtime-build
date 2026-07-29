#!/usr/bin/env bash
# Upload DuckDB/citation metadata alongside a pre-ingested Milvus snapshot.
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "usage: $0 USER@HOST SSH_PORT LOCAL_PROCESSED_DIR [ARTIFACT_INDEX]" >&2
  exit 64
fi

target="$1"
port="$2"
source_dir="$(realpath "$3")"
artifact_index="${4:-/mnt/DATA0/segyu/s2cs-vast-staging/artifact-index.json}"
ssh_command="ssh -p ${port} -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=4"

files=(papers.duckdb edges.parquet papers_meta.parquet)
for file in "${files[@]}"; do
  if [[ ! -f "${source_dir}/${file}" ]]; then
    echo "metadata artifact is missing: ${source_dir}/${file}" >&2
    exit 66
  fi
done

${ssh_command} "${target}" "mkdir -p /workspace/data/processed"
for file in "${files[@]}"; do
  rsync --archive --partial --delay-updates --info=progress2,stats2 \
    -e "${ssh_command}" \
    "${source_dir}/${file}" "${target}:/workspace/data/processed/${file}"
  local_hash=""
  if [[ -f "${artifact_index}" ]]; then
    local_hash="$(
      python3 - "${artifact_index}" "processed/${file}" <<'PY'
import json
import sys

manifest_path, wanted = sys.argv[1:]
with open(manifest_path, encoding="utf-8") as handle:
    manifest = json.load(handle)
for item in manifest.get("corpus", {}).get("metadata", []):
    if item.get("path") == wanted:
        print(item.get("sha256", ""))
        break
PY
    )"
  fi
  if [[ ! "${local_hash}" =~ ^[0-9a-f]{64}$ ]]; then
    local_hash="$(sha256sum "${source_dir}/${file}" | cut -d' ' -f1)"
  fi
  remote_hash="$(${ssh_command} "${target}" "sha256sum '/workspace/data/processed/${file}' | cut -d' ' -f1")"
  if [[ "${local_hash}" != "${remote_hash}" ]]; then
    echo "remote checksum mismatch: ${file}" >&2
    exit 65
  fi
done

echo "metadata upload complete"
