#!/usr/bin/env bash
# Restore a cold snapshot into the fresh Vast service directories.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 /workspace/staging/milvus-cold-snapshot.tar.zst" >&2
  exit 64
fi

archive="$(realpath "$1")"
checksum_file="${archive}.sha256"
if [[ ! -f "${archive}" || ! -f "${checksum_file}" ]]; then
  echo "snapshot or checksum is missing: ${archive}" >&2
  exit 66
fi
(
  cd "$(dirname "${archive}")"
  sha256sum --check "$(basename "${checksum_file}")"
)

if tar --zstd --list --file "${archive}" | awk '$0 ~ /^\// || $0 ~ /(^|\\/\\.\\.\\/)|(^\\.\\.\\/)/ {bad=1} END {exit bad ? 0 : 1}'; then
  echo "snapshot contains an unsafe path" >&2
  exit 65
fi

for directory in /workspace/services/etcd /workspace/services/minio /workspace/services/milvus; do
  mkdir -p "${directory}"
  if find "${directory}" -mindepth 1 -print -quit | grep -q .; then
    echo "refusing to overwrite non-empty service directory: ${directory}" >&2
    exit 65
  fi
done

supervisorctl -s unix:///workspace/services/supervisor.sock stop embed milvus minio etcd || true
tar --zstd --extract --file "${archive}" --directory /workspace/services
touch /workspace/services/.initialized
supervisorctl -s unix:///workspace/services/supervisor.sock start etcd minio milvus embed
