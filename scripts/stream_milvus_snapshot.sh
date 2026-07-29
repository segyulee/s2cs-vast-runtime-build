#!/usr/bin/env bash
# Restore a verified cold snapshot over SSH without storing a second copy on Vast.
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 USER@HOST SSH_PORT MILVUS_SNAPSHOT.tar.zst" >&2
  exit 64
fi

target="$1"
port="$2"
archive="$(realpath "$3")"
checksum="${archive}.sha256"

if [[ ! -f "${archive}" || ! -f "${checksum}" ]]; then
  echo "snapshot or checksum is missing: ${archive}" >&2
  exit 66
fi

(
  cd "$(dirname "${archive}")"
  sha256sum --check --strict "$(basename "${checksum}")"
)

ssh -p "${port}" "${target}" 'bash -se' <<'REMOTE'
set -euo pipefail
mkdir -p /workspace/services
for directory in etcd minio milvus; do
  target="/workspace/services/${directory}"
  if [[ -e "${target}" ]] && find "${target}" -mindepth 1 -print -quit | grep -q .; then
    echo "refusing to replace non-empty service state: ${target}" >&2
    exit 65
  fi
done
REMOTE

zstd --decompress --stdout "${archive}" |
  ssh -p "${port}" "${target}" \
    'tar --extract --file=- --directory=/workspace/services && touch /workspace/services/.initialized'

ssh -p "${port}" "${target}" \
  'test -f /workspace/services/.initialized && du -sh /workspace/services/{etcd,minio,milvus}'
