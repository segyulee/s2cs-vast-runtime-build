#!/usr/bin/env bash
set -euo pipefail

# shellcheck source=load-runtime-env.sh
source /opt/scholar-search-rl/deploy/vast/bin/load-runtime-env.sh

# The extracted Milvus package ships private OpenSSL libraries. Keep them local
# to the Milvus process: exporting this path image-wide makes Vast's injected
# sshd load Milvus's libcrypto and abort with an OpenSSL version mismatch.
milvus_library_path="/opt/milvus-root/usr/lib/milvus"
export LD_LIBRARY_PATH="${milvus_library_path}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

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

guard_script="/opt/scholar-search-rl/deploy/vast/bin/milvus_metrics_loopback_guard.py"
guard_pid=""
milvus_pid=""

cleanup() {
  trap - EXIT TERM INT
  for child_pid in "${milvus_pid}" "${guard_pid}"; do
    if [[ -n "${child_pid}" ]] && kill -0 "${child_pid}" 2>/dev/null; then
      kill -TERM "${child_pid}" 2>/dev/null || true
    fi
  done
  for child_pid in "${milvus_pid}" "${guard_pid}"; do
    if [[ -n "${child_pid}" ]]; then
      wait "${child_pid}" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

/opt/scholar-search-rl/.venv/bin/python "${guard_script}" &
guard_pid="$!"
guard_ready=false
for _ in {1..50}; do
  if curl \
    --fail \
    --silent \
    --max-time 1 \
    http://127.0.0.1:9091/_s2cs_loopback_guard \
    >/dev/null; then
    guard_ready=true
    break
  fi
  sleep 0.1
done
if [[ "${guard_ready}" != "true" ]]; then
  echo "Milvus loopback management-port guard failed to start" >&2
  exit 70
fi

cd /opt/milvus-root/etc/milvus
/opt/milvus-root/usr/bin/milvus run standalone &
milvus_pid="$!"

set +e
exited_pid=""
wait -n -p exited_pid "${milvus_pid}" "${guard_pid}"
child_status="$?"
set -e

if [[ "${exited_pid}" == "${guard_pid}" ]]; then
  echo "Milvus loopback management-port guard exited unexpectedly" >&2
  exit 70
fi
exit "${child_status}"
