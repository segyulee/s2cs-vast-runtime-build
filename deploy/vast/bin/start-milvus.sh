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
guard_ready_file="/workspace/services/milvus/.loopback-ready.json"
guard_pid=""
milvus_pid=""
cleanup_mode="graceful"

remove_guard_ready_file() {
  if [[ -L "${guard_ready_file}" ]]; then
    echo "refusing to remove symlink at Milvus loopback-ready path" >&2
    return 0
  fi
  if [[ -e "${guard_ready_file}" && ! -f "${guard_ready_file}" ]]; then
    echo "refusing to remove non-file at Milvus loopback-ready path" >&2
    return 0
  fi
  if [[ -f "${guard_ready_file}" ]] \
    && ! rm -f -- "${guard_ready_file}"; then
    echo "failed to remove Milvus loopback-ready file" >&2
  fi
  return 0
}

child_is_running() {
  local child_pid="$1"
  local state=""
  [[ -n "${child_pid}" ]] || return 1
  kill -0 "${child_pid}" 2>/dev/null || return 1
  [[ -r "/proc/${child_pid}/stat" ]] || return 1
  state="$(awk '{print $3}' "/proc/${child_pid}/stat" 2>/dev/null)" || return 1
  [[ "${state}" != "Z" && "${state}" != "X" ]]
}

guard_ready_matches_process() {
  /opt/scholar-search-rl/.venv/bin/python - \
    "${guard_ready_file}" "${milvus_pid}" <<'PY'
import json
import os
import stat
import sys

path, expected_pid = sys.argv[1], int(sys.argv[2])
flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
descriptor = os.open(path, flags)
with os.fdopen(descriptor, encoding="utf-8") as handle:
    metadata = os.fstat(handle.fileno())
    if not stat.S_ISREG(metadata.st_mode):
        raise RuntimeError("loopback-ready path is not a regular file")
    if stat.S_IMODE(metadata.st_mode) != 0o600:
        raise RuntimeError("loopback-ready file mode is not 0600")
    if metadata.st_uid != os.geteuid() or metadata.st_nlink != 1:
        raise RuntimeError("loopback-ready file ownership is unsafe")
    if not 0 < metadata.st_size <= 1024:
        raise RuntimeError("loopback-ready file size is invalid")
    encoded = handle.read(1025)
    if len(encoded.encode("utf-8")) > 1024:
        raise RuntimeError("loopback-ready payload is too large")

payload = json.loads(encoded)
if type(payload) is not dict:
    raise RuntimeError("loopback-ready payload is not an object")
if set(payload) != {"host", "pid", "ports", "verified_at_unix"}:
    raise RuntimeError("loopback-ready payload keys are invalid")
if payload["host"] != "127.0.0.1":
    raise RuntimeError("loopback-ready host is invalid")
if type(payload["pid"]) is not int or payload["pid"] != expected_pid:
    raise RuntimeError("loopback-ready PID is invalid")
if payload["ports"] != [9091, 19529, 19530, 21123, 21124, 22125, 22222]:
    raise RuntimeError("loopback-ready ports are invalid")
verified_at = payload["verified_at_unix"]
if type(verified_at) is not int or verified_at <= 0:
    raise RuntimeError("loopback-ready timestamp is invalid")
PY
}

reap_killed_child_bounded() {
  local child_pid="$1"
  local state=""
  for _ in {1..50}; do
    if ! kill -0 "${child_pid}" 2>/dev/null; then
      wait "${child_pid}" 2>/dev/null || true
      return
    fi
    if [[ -r "/proc/${child_pid}/stat" ]]; then
      state="$(awk '{print $3}' "/proc/${child_pid}/stat" 2>/dev/null || true)"
      if [[ "${state}" == "Z" ]]; then
        wait "${child_pid}" 2>/dev/null || true
        return
      fi
    fi
    sleep 0.1
  done
  echo "child ${child_pid} did not exit promptly after SIGKILL" >&2
}

cleanup() {
  trap - EXIT TERM INT
  set +e
  remove_guard_ready_file

  if [[ "${cleanup_mode}" == "fail-closed" ]]; then
    # A guard failure can mean that Milvus is externally reachable. Do not use
    # its potentially long graceful shutdown path while an unsafe socket is open.
    for child_pid in "${milvus_pid}" "${guard_pid}"; do
      if [[ -n "${child_pid}" ]] && kill -0 "${child_pid}" 2>/dev/null; then
        kill -KILL "${child_pid}" 2>/dev/null || true
      fi
    done
    for child_pid in "${milvus_pid}" "${guard_pid}"; do
      if [[ -n "${child_pid}" ]]; then
        reap_killed_child_bounded "${child_pid}"
      fi
    done
    return
  fi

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

if [[ -L "${guard_ready_file}" ]] || {
  [[ -e "${guard_ready_file}" ]] && [[ ! -f "${guard_ready_file}" ]]
}; then
  echo "refusing unexpected Milvus loopback-ready path" >&2
  exit 70
fi
if [[ -f "${guard_ready_file}" ]]; then
  rm -f -- "${guard_ready_file}"
fi

cd /opt/milvus-root/etc/milvus
/opt/milvus-root/usr/bin/milvus run standalone &
milvus_pid="$!"

/opt/scholar-search-rl/.venv/bin/python \
  "${guard_script}" \
  --pid "${milvus_pid}" \
  --ready-file "${guard_ready_file}" &
guard_pid="$!"

guard_ready=false
for _ in {1..720}; do
  if [[ -e "${guard_ready_file}" || -L "${guard_ready_file}" ]]; then
    if ! child_is_running "${milvus_pid}" \
      || ! child_is_running "${guard_pid}"; then
      break
    fi
    if guard_ready_matches_process; then
      guard_ready=true
      break
    fi
    echo "Milvus loopback-ready metadata validation failed" >&2
    cleanup_mode="fail-closed"
    exit 70
  fi
  if ! child_is_running "${milvus_pid}" \
    || ! child_is_running "${guard_pid}"; then
    break
  fi
  sleep 0.25
done
if [[ "${guard_ready}" != "true" ]]; then
  echo "Milvus loopback listener validation failed during startup" >&2
  cleanup_mode="fail-closed"
  exit 70
fi

set +e
exited_pid=""
wait -n -p exited_pid "${milvus_pid}" "${guard_pid}"
child_status="$?"
set -e

if [[ "${exited_pid}" == "${guard_pid}" ]]; then
  guard_pid=""
  echo "Milvus loopback management-port guard exited unexpectedly" >&2
  cleanup_mode="fail-closed"
  exit 70
fi
if [[ "${exited_pid}" != "${milvus_pid}" ]]; then
  echo "wait returned an unknown Milvus child PID" >&2
  cleanup_mode="fail-closed"
  exit 70
fi
milvus_pid=""
exit "${child_status}"
