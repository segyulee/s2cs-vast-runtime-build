#!/usr/bin/env bash
set -Eeuo pipefail

readonly SELF_PATH="$(realpath "${BASH_SOURCE[0]}")"
readonly VERIFY_DIAGNOSTICS_DIR="${VERIFY_DIAGNOSTICS_DIR:-${PWD}/vast-verification-diagnostics}"
VERIFY_ENTRYPOINT_PID=""

usage() {
  echo "usage: $0 IMAGE@sha256:DIGEST EXPECTED_SOURCE_COMMIT EXPECTED_SOURCE_REPOSITORY" >&2
}

redact_diagnostics() {
  sed -E \
    -e 's/((^|[[:space:]])Authorization:[[:space:]]*).*/\1[REDACTED]/Ig' \
    -e 's/("[^"]*(access|secret|password|token|authorization|credential|api[_ -]?key)[^"]*"[[:space:]]*:[[:space:]]*)"[^"]*"/\1"[REDACTED]"/Ig' \
    -e 's/((access|secret|password|token|authorization|credential|api[_ -]?key)[A-Za-z0-9_. -]*[=:])[[:space:]]*[^[:space:],;]+/\1[REDACTED]/Ig' \
    -e 's#(https?://)[^/@[:space:]]+:[^/@[:space:]]+@#\1[REDACTED]@#g'
}

self_test_redaction() {
  local redacted
  redacted="$(
    printf '%s\n' \
      'Authorization: Bearer bearer-fixture-secret' \
      'Authorization: Basic basic-fixture-secret' \
      '{"token":"json-fixture-secret"}' \
      'AWS_SECRET_ACCESS_KEY=env-fixture-secret' \
      'OPENROUTER_API_KEY=openrouter-fixture-secret' \
      'WANDB_API-KEY=wandb-fixture-secret' \
      'https://fixture-user:fixture-password@example.invalid/path' |
      redact_diagnostics
  )"
  for fixture in \
    bearer-fixture-secret \
    basic-fixture-secret \
    json-fixture-secret \
    env-fixture-secret \
    openrouter-fixture-secret \
    wandb-fixture-secret \
    fixture-user \
    fixture-password; do
    if grep -Fq "${fixture}" <<<"${redacted}"; then
      echo "diagnostics redaction self-test failed" >&2
      return 1
    fi
  done
}

collect_inside_diagnostics() {
  local status
  {
    echo "timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "supervisor_status:"
    supervisorctl -s unix:///workspace/services/supervisor.sock status 2>&1 || true
    echo "relevant_processes:"
    ps -eo pid,ppid,stat,comm |
      awk 'NR == 1 || $4 ~ /^(supervisord|etcd|minio|milvus|python3?)$/'
    echo "tcp_listeners:"
    lsof -nP -iTCP -sTCP:LISTEN 2>&1 || true
    for status in \
      /workspace/logs/services/etcd.err.log \
      /workspace/logs/services/minio.err.log \
      /workspace/logs/services/milvus.err.log \
      /workspace/logs/services/milvus.log \
      /workspace/logs/services/supervisord.log; do
      if [[ -f "${status}" ]]; then
        echo "tail:${status}:"
        tail -n 120 "${status}"
      fi
    done
  } | redact_diagnostics >"${VERIFY_DIAGNOSTICS_DIR}/service-diagnostics.txt"
  chmod 0644 "${VERIFY_DIAGNOSTICS_DIR}/service-diagnostics.txt"
}

check_supervisor_processes() {
  local service status
  for service in etcd minio milvus; do
    status="$(supervisorctl -s unix:///workspace/services/supervisor.sock status "${service}")"
    if ! grep -Eq "^${service}[[:space:]]+RUNNING([[:space:]]|$)" <<<"${status}"; then
      echo "${service} left RUNNING state: ${status}" >&2
      return 1
    fi
  done
}

assert_ipv4_loopback_listeners() {
  local exe guard_listener guard_pid guard_pids milvus_listeners proc_pid
  local -a milvus_pids=()

  for exe in /proc/[0-9]*/exe; do
    if [[ "$(readlink -f "${exe}" 2>/dev/null || true)" == \
      "/opt/milvus-root/usr/bin/milvus" ]]; then
      proc_pid="${exe#/proc/}"
      milvus_pids+=("${proc_pid%/exe}")
    fi
  done
  if [[ "${#milvus_pids[@]}" -ne 1 ]]; then
    echo "expected exactly one /opt/milvus-root/usr/bin/milvus process; found ${#milvus_pids[@]}" >&2
    return 1
  fi

  milvus_listeners="$(
    lsof -nP -a -p "${milvus_pids[0]}" -iTCP -sTCP:LISTEN || true
  )"
  if [[ -z "${milvus_listeners}" ]]; then
    echo "Milvus has no TCP listeners" >&2
    return 1
  fi
  printf 'milvus_listeners:\n%s\n' "${milvus_listeners}"
  if ! grep -Eq 'TCP[[:space:]]+127\.0\.0\.1:19530[[:space:]]+\(LISTEN\)' <<<"${milvus_listeners}"; then
    echo "Milvus is not listening on IPv4 loopback port 19530" >&2
    return 1
  fi
  if ! awk '
    NR > 1 && $9 !~ /^127\.0\.0\.1:[0-9]+$/ {
      print "non-IPv4-loopback Milvus listener: " $9 > "/dev/stderr"
      bad = 1
    }
    END { exit bad }
  ' <<<"${milvus_listeners}"; then
    return 1
  fi

  guard_listener="$(lsof -nP -iTCP:9091 -sTCP:LISTEN || true)"
  if [[ -z "${guard_listener}" ]]; then
    echo "Milvus management guard has no TCP listener on port 9091" >&2
    return 1
  fi
  printf 'guard_listener:\n%s\n' "${guard_listener}"
  if ! grep -Eq 'TCP[[:space:]]+127\.0\.0\.1:9091[[:space:]]+\(LISTEN\)' <<<"${guard_listener}"; then
    echo "Milvus management guard is not listening on IPv4 loopback port 9091" >&2
    return 1
  fi
  if ! awk '
    NR > 1 && $9 !~ /^127\.0\.0\.1:9091$/ {
      print "unexpected port 9091 listener: " $9 > "/dev/stderr"
      bad = 1
    }
    END { exit bad }
  ' <<<"${guard_listener}"; then
    return 1
  fi

  guard_pids="$(lsof -nP -t -iTCP:9091 -sTCP:LISTEN | sort -u)"
  if [[ "$(wc -l <<<"${guard_pids}")" -ne 1 ]]; then
    echo "expected exactly one Milvus management guard PID" >&2
    return 1
  fi
  guard_pid="${guard_pids}"
  if ! tr '\0' ' ' <"/proc/${guard_pid}/cmdline" |
    grep -Fq '/opt/scholar-search-rl/deploy/vast/bin/milvus_metrics_loopback_guard.py'; then
    echo "port 9091 listener is not the Milvus management guard" >&2
    return 1
  fi
}

assert_proc_net_loopback_listeners() {
  local port tcp6_relevant tcp_relevant

  tcp_relevant="$(
    awk '
      NR > 1 && $4 == "0A" {
        split($2, local, ":")
        if (local[2] == "4C4A" || local[2] == "4C49" || local[2] == "2383") {
          print local[1] ":" local[2]
        }
      }
    ' /proc/net/tcp
  )"
  tcp6_relevant="$(
    awk '
      NR > 1 && $4 == "0A" {
        split($2, local, ":")
        if (local[2] == "4C4A" || local[2] == "4C49" || local[2] == "2383") {
          print local[1] ":" local[2]
        }
      }
    ' /proc/net/tcp6
  )"
  printf 'proc_net_tcp_relevant_listeners:\n%s\n' "${tcp_relevant:-<none>}"
  printf 'proc_net_tcp6_relevant_listeners:\n%s\n' "${tcp6_relevant:-<none>}"

  if [[ -n "${tcp6_relevant}" ]]; then
    echo "ports 19529/19530/9091 must have no IPv6 listeners" >&2
    return 1
  fi
  if awk -F: '$1 != "0100007F" { bad = 1 } END { exit bad }' \
    <<<"${tcp_relevant}"; then
    :
  else
    echo "ports 19529/19530/9091 must be bound only to IPv4 loopback" >&2
    return 1
  fi
  for port in 4C4A 2383; do
    if ! grep -Eq "^0100007F:${port}$" <<<"${tcp_relevant}"; then
      echo "required IPv4 loopback listener is missing for hex port ${port}" >&2
      return 1
    fi
  done
}

check_pymilvus_connection() {
  python - <<'PY'
from pymilvus import connections, utility

alias = "vast_image_verification"
connections.connect(alias=alias, host="127.0.0.1", port="19530", timeout=10)
try:
    utility.list_collections(using=alias, timeout=10)
finally:
    connections.disconnect(alias=alias)
PY
}

verify_inside_container() {
  local deadline ready=0 supervisor_pid supervisor_url
  supervisor_url="unix:///workspace/services/supervisor.sock"
  mkdir -p "${VERIFY_DIAGNOSTICS_DIR}"

  test -x /opt/scholar-search-rl/deploy/vast/entrypoint.sh
  test -x /opt/scholar-search-rl/deploy/vast/bin/start-judge-proxy.sh
  test -x /opt/scholar-search-rl/deploy/vast/bin/milvus_metrics_loopback_guard.py
  command -v supervisorctl etcd minio milvus zstd lsof curl timeout
  python -c \
    'import boto3, hydra, peft, sglang, torch, torchao, torchdata, torch_memory_saver, verl, wandb'

  /opt/scholar-search-rl/deploy/vast/entrypoint.sh &
  VERIFY_ENTRYPOINT_PID="$!"
  cleanup() {
    local exit_code="$1"
    trap - EXIT
    if (( exit_code != 0 )); then
      collect_inside_diagnostics || true
    fi
    if [[ -n "${VERIFY_ENTRYPOINT_PID}" ]]; then
      kill -TERM "${VERIFY_ENTRYPOINT_PID}" 2>/dev/null || true
      wait "${VERIFY_ENTRYPOINT_PID}" 2>/dev/null || true
    fi
    exit "${exit_code}"
  }
  trap 'cleanup "$?"' EXIT

  deadline=$((SECONDS + 30))
  while (( SECONDS < deadline )); do
    if ! kill -0 "${VERIFY_ENTRYPOINT_PID}" 2>/dev/null; then
      echo "Vast entrypoint exited before Supervisor became ready" >&2
      return 1
    fi
    supervisor_pid="$(
      supervisorctl -s "${supervisor_url}" pid 2>/dev/null || true
    )"
    if [[ "${supervisor_pid}" =~ ^[1-9][0-9]*$ ]]; then
      ready=1
      break
    fi
    sleep 1
  done
  if (( ready == 0 )); then
    echo "Supervisor did not become ready within 30 seconds" >&2
    return 1
  fi

  supervisorctl -s "${supervisor_url}" start etcd minio milvus
  check_supervisor_processes

  ready=0
  deadline=$((SECONDS + 180))
  while (( SECONDS < deadline )); do
    if ! kill -0 "${VERIFY_ENTRYPOINT_PID}" 2>/dev/null; then
      echo "Vast entrypoint exited while waiting for Milvus readiness" >&2
      return 1
    fi
    check_supervisor_processes
    if curl --fail --silent --show-error --max-time 2 \
      http://127.0.0.1:9091/healthz >/dev/null 2>&1 &&
      timeout 2 bash -c '</dev/tcp/127.0.0.1/19530' 2>/dev/null &&
      check_pymilvus_connection >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 2
  done
  if (( ready == 0 )); then
    echo "Milvus ports 9091/healthz and 19530 did not become ready within 180 seconds" >&2
    return 1
  fi

  check_supervisor_processes
  assert_ipv4_loopback_listeners
  assert_proc_net_loopback_listeners
  curl --fail --silent --show-error --max-time 2 \
    http://127.0.0.1:9091/healthz >/dev/null
  check_pymilvus_connection
  check_supervisor_processes
}

verify_host() {
  local expected_source_commit="$1" expected_source_repository="$2"
  local image="$3" revision source_label

  if [[ ! "${image}" =~ ^ghcr\.io/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@sha256:[0-9a-f]{64}$ ]]; then
    echo "image must be an immutable GHCR sha256 reference" >&2
    return 2
  fi
  if [[ ! "${expected_source_commit}" =~ ^[0-9a-f]{40}$ ]]; then
    echo "expected source commit must be a full lowercase Git SHA" >&2
    return 2
  fi
  if [[ ! "${expected_source_repository}" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
    echo "expected source repository must be owner/name" >&2
    return 2
  fi

  self_test_redaction
  mkdir -p "${VERIFY_DIAGNOSTICS_DIR}"
  docker pull "${image}"
  if ! docker image inspect "${image}" \
    --format '{{ range .RepoDigests }}{{ println . }}{{ end }}' |
    grep -Fxq "${image}"; then
    echo "local image metadata is not bound to requested immutable digest" >&2
    return 1
  fi
  revision="$(
    docker image inspect "${image}" \
      --format '{{ index .Config.Labels "org.opencontainers.image.revision" }}'
  )"
  if [[ "${revision}" != "${expected_source_commit}" ]]; then
    echo "OCI source revision does not match expected source commit" >&2
    return 1
  fi
  source_label="$(
    docker image inspect "${image}" \
      --format '{{ index .Config.Labels "org.opencontainers.image.source" }}'
  )"
  if [[ "${source_label}" != "https://github.com/${expected_source_repository}" ]]; then
    echo "OCI source label does not match expected source repository" >&2
    return 1
  fi

  docker run --rm --shm-size=1g \
    --entrypoint /bin/bash \
    --volume "${SELF_PATH}:/verify-vast-runtime.sh:ro" \
    --volume "${VERIFY_DIAGNOSTICS_DIR}:/verification-diagnostics" \
    --env VERIFY_DIAGNOSTICS_DIR=/verification-diagnostics \
    "${image}" /verify-vast-runtime.sh --inside
}

if [[ "${1:-}" == "--inside" ]]; then
  verify_inside_container
elif [[ "${1:-}" == "--self-test-redaction" && "$#" -eq 1 ]]; then
  self_test_redaction
elif [[ "$#" -eq 3 ]]; then
  verify_host "$2" "$3" "$1"
else
  usage
  exit 2
fi
