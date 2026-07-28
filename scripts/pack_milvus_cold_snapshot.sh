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
# The snapshot is hundreds of GiB before compression. Use all available CPU
# cores at a moderate level so packing does not become the rental blocker.
tar --use-compress-program='zstd -T0 -3' \
  --create --file "${temporary}" --directory "${state_root}" etcd minio milvus
mv "${temporary}" "${output}"
(
  cd "$(dirname "${output}")"
  sha256sum "$(basename "${output}")" > "$(basename "${output}").sha256"
)
du -h "${output}"
cat "${output}.sha256"
