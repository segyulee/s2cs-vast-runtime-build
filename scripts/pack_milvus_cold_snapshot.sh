#!/usr/bin/env bash
# Pack a stopped, version-matched lab Milvus stack for fast Vast restore.
set -euo pipefail

if [[ $# -ne 3 || "$3" != "--services-stopped" ]]; then
  echo "usage: $0 LAB_STATE_ROOT OUTPUT_TAR_ZST --services-stopped" >&2
  exit 64
fi

state_root="$(realpath "$1")"
output="$2"
mkdir -p "$(dirname "${output}")"

for directory in etcd minio milvus; do
  if [[ ! -d "${state_root}/${directory}" ]]; then
    echo "state directory is missing: ${state_root}/${directory}" >&2
    exit 66
  fi
done

for port in 2379 2380 9000 9001 19530 9091; do
  if timeout 1 bash -c "exec 3<>/dev/tcp/127.0.0.1/${port}" >/dev/null 2>&1; then
    echo "a service still responds on port ${port}; stop the lab stack first" >&2
    exit 65
  fi
done

temporary="${output}.partial"
zstd_threads="${S2CS_SNAPSHOT_ZSTD_THREADS:-8}"
if [[ ! "${zstd_threads}" =~ ^[1-9][0-9]*$ ]]; then
  echo "S2CS_SNAPSHOT_ZSTD_THREADS must be a positive integer" >&2
  exit 64
fi
# Eight threads keep the shared lab server responsive. A dedicated machine can
# opt in to more with S2CS_SNAPSHOT_ZSTD_THREADS.
tar --use-compress-program="zstd -T${zstd_threads} -3" \
  --create --file "${temporary}" --directory "${state_root}" etcd minio milvus
mv "${temporary}" "${output}"
(
  cd "$(dirname "${output}")"
  sha256sum "$(basename "${output}")" > "$(basename "${output}").sha256"
)
du -h "${output}"
cat "${output}.sha256"
