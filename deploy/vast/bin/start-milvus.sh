#!/usr/bin/env bash
set -euo pipefail

# shellcheck source=load-runtime-env.sh
source /opt/scholar-search-rl/deploy/vast/bin/load-runtime-env.sh

export ETCD_ENDPOINTS="${ETCD_ENDPOINTS:-127.0.0.1:2379}"
export ETCD_USE_EMBED="${ETCD_USE_EMBED:-false}"
export MINIO_ADDRESS="${MINIO_ADDRESS:-127.0.0.1}"
export MINIO_PORT="${MINIO_PORT:-9000}"
export MINIO_ACCESS_KEY_ID="${MINIO_ACCESS_KEY_ID:-${MINIO_ROOT_USER:-minioadmin}}"
export MINIO_SECRET_ACCESS_KEY="${MINIO_SECRET_ACCESS_KEY:-${MINIO_ROOT_PASSWORD:-minioadmin}}"
export COMMON_STORAGETYPE="${COMMON_STORAGETYPE:-remote}"
export MQ_TYPE="${MQ_TYPE:-woodpecker}"

until ETCDCTL_API=3 /opt/etcd/etcdctl --endpoints=http://127.0.0.1:2379 endpoint health >/dev/null 2>&1; do
  sleep 1
done
until curl --fail --silent http://127.0.0.1:9000/minio/health/live >/dev/null; do
  sleep 1
done

cd /opt/milvus-root/etc/milvus
exec /opt/milvus-root/usr/bin/milvus run standalone
