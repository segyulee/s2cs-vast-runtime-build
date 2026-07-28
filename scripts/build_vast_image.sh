#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || ( $# -eq 2 && "$2" != "--push" ) ]]; then
  echo "usage: $0 REGISTRY/s2cs-vast:TAG [--push]" >&2
  exit 64
fi

image="$1"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

set -a
# shellcheck source=../deploy/vast/versions.env
source "${repo_root}/deploy/vast/versions.env"
set +a

docker info >/dev/null
docker build \
  -f "${repo_root}/deploy/vast/Dockerfile" \
  --build-arg "PYTORCH_IMAGE=${PYTORCH_IMAGE}" \
  --build-arg "UV_VERSION=${UV_VERSION}" \
  --build-arg "MILVUS_VERSION=${MILVUS_VERSION}" \
  --build-arg "MILVUS_DEB_SHA256=${MILVUS_DEB_SHA256}" \
  --build-arg "ETCD_VERSION=${ETCD_VERSION}" \
  --build-arg "ETCD_TARBALL_SHA256=${ETCD_TARBALL_SHA256}" \
  --build-arg "MINIO_RELEASE=${MINIO_RELEASE}" \
  --build-arg "MINIO_BINARY_SHA256=${MINIO_BINARY_SHA256}" \
  --tag "${image}" \
  "${repo_root}"

if [[ "${2:-}" == "--push" ]]; then
  docker push "${image}"
  docker image inspect "${image}" --format '{{json .RepoDigests}}'
else
  docker image inspect "${image}" --format 'built image id: {{.Id}}'
fi

