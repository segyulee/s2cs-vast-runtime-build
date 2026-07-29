#!/usr/bin/env bash
set -Eeuo pipefail

SELF_PATH="$(realpath "${BASH_SOURCE[0]}")"
readonly SELF_PATH
readonly VERIFY_DIAGNOSTICS_DIR="${VERIFY_DIAGNOSTICS_DIR:-${PWD}/vast-verification-diagnostics}"
readonly SUPERVISOR_URL="unix:///workspace/services/supervisor.sock"
readonly READY_FILE="/workspace/services/milvus/.loopback-ready.json"
readonly MILVUS_BINARY="/opt/milvus-root/usr/bin/milvus"
readonly GUARD_SCRIPT="/opt/scholar-search-rl/deploy/vast/bin/milvus_metrics_loopback_guard.py"
readonly START_SCRIPT="/opt/scholar-search-rl/deploy/vast/bin/start-milvus.sh"
readonly MILVUS_CONFIG="/opt/milvus-root/etc/milvus/configs/user.yaml"
readonly PATCH_FILE="/opt/scholar-search-rl/deploy/vast/patches/milvus-v2.6.15-loopback.patch"
readonly -a EXPECTED_PORTS=(9091 19529 19530 21123 21124 22125 22222)
readonly STABILITY_SECONDS="${VERIFY_STABILITY_SECONDS:-15}"

VERIFY_ENTRYPOINT_PID=""
CURRENT_MILVUS_PID=""
CURRENT_GUARD_PID=""

usage() {
  echo "usage: $0 IMAGE@sha256:DIGEST EXPECTED_SOURCE_COMMIT EXPECTED_SOURCE_REPOSITORY" >&2
}

redact_diagnostics() {
  sed -E \
    -e 's/([?&](X-Amz-Credential|X-Amz-Signature|X-Amz-Security-Token)=)[^&[:space:]'"'"'"]*/\1[REDACTED]/Ig' \
    -e 's/("[^"]*(access|secret|password|token|authorization|credential|api[_ -]?key)[^"]*"[[:space:]]*[:=][[:space:]]*)"[^"]*"/\1"[REDACTED]"/Ig' \
    -e "s/('[^']*(access|secret|password|token|authorization|credential|api[_ -]?key)[^']*'[[:space:]]*[:=][[:space:]]*)'[^']*'/\\1'[REDACTED]'/Ig" \
    -e 's/((^|[[:space:]])Authorization[[:space:]]*[:=][[:space:]]*).*/\1[REDACTED]/Ig' \
    -e 's/((^|[[:space:]])[A-Za-z0-9_.-]*(access|secret|password|token|authorization|credential|api[_ -]?key)[A-Za-z0-9_. -]*[[:space:]]*[:=][[:space:]]*).*/\1[REDACTED]/Ig' \
    -e 's/((^|[[:space:]'"'"'"])(Bearer|Basic)[[:space:]]+)[^[:space:]'"'"'"]+/\1[REDACTED]/Ig' \
    -e 's#(https?://)[^/@[:space:]]+:[^/@[:space:]]+@#\1[REDACTED]@#g'
}

self_test_redaction() {
  local presigned_expected presigned_fixture redacted
  presigned_fixture='https://objects.example.invalid/model?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=presigned-credential-fixture%2F20260730%2Fregion%2Fs3%2Faws4_request&X-Amz-Signature=presigned-signature-fixture&X-Amz-Security-Token=presigned-token-fixture%2Fwith%2Bencoding&response-content-type=application%2Foctet-stream'
  presigned_expected='https://objects.example.invalid/model?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=[REDACTED]&X-Amz-Signature=[REDACTED]&X-Amz-Security-Token=[REDACTED]&response-content-type=application%2Foctet-stream'
  redacted="$(
    printf '%s\n' \
      'Authorization:Bearer bearer-colon-tight-fixture' \
      'Authorization : Bearer bearer-colon-spaced-fixture' \
      'Authorization=Basic basic-equals-tight-fixture' \
      'Authorization = Basic basic-equals-spaced-fixture' \
      '{"token" : "double quoted fixture with spaces"}' \
      "{'api_key' = 'single quoted fixture with spaces'}" \
      'AWS_SECRET_ACCESS_KEY = unquoted fixture with spaces' \
      'prefix Bearer bare-bearer-fixture' \
      'prefix Basic bare-basic-fixture' \
      'https://fixture-user:fixture-password@example.invalid/path' \
      "${presigned_fixture}" |
      redact_diagnostics
  )"
  for fixture in \
    bearer-colon-tight-fixture \
    bearer-colon-spaced-fixture \
    basic-equals-tight-fixture \
    basic-equals-spaced-fixture \
    "double quoted fixture with spaces" \
    "single quoted fixture with spaces" \
    "unquoted fixture with spaces" \
    bare-bearer-fixture \
    bare-basic-fixture \
    fixture-user \
    fixture-password \
    presigned-credential-fixture \
    presigned-signature-fixture \
    presigned-token-fixture; do
    if grep -Fq "${fixture}" <<<"${redacted}"; then
      echo "diagnostics redaction self-test failed" >&2
      return 1
    fi
  done
  if ! grep -Fxq "${presigned_expected}" <<<"${redacted}"; then
    echo "diagnostics redaction self-test failed to preserve URL structure" >&2
    return 1
  fi
}

require_host_environment() {
  local variable
  for variable in \
    PUBLISHED_IMAGE_REGISTRY_REPOSITORY \
    PUBLISHED_IMAGE_DIGEST \
    PUBLISHED_IMAGE_SOURCE_REPOSITORY \
    PUBLISHED_IMAGE_SOURCE_COMMIT \
    PUBLISHED_MILVUS_SOURCE_COMMIT \
    PUBLISHED_MILVUS_LOOPBACK_PATCH_SHA256 \
    PUBLISHED_MILVUS_BUILDER_IMAGE \
    PUBLISHED_MILVUS_BINARY_SHA256 \
    PUBLISHED_MILVUS_GUARD_SHA256 \
    PUBLISHED_MILVUS_START_SHA256 \
    PUBLISHED_MILVUS_CONFIG_SHA256; do
    if [[ -z "${!variable:-}" ]]; then
      echo "missing required verifier environment: ${variable}" >&2
      return 2
    fi
  done

  [[ "${PUBLISHED_IMAGE_REGISTRY_REPOSITORY}" =~ ^ghcr\.io/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]
  [[ "${PUBLISHED_IMAGE_DIGEST}" =~ ^sha256:[0-9a-f]{64}$ ]]
  [[ "${PUBLISHED_IMAGE_SOURCE_REPOSITORY}" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]
  [[ "${PUBLISHED_IMAGE_SOURCE_COMMIT}" =~ ^[0-9a-f]{40}$ ]]
  [[ "${PUBLISHED_MILVUS_SOURCE_COMMIT}" =~ ^[0-9a-f]{40}$ ]]
  [[ "${PUBLISHED_MILVUS_BUILDER_IMAGE}" =~ ^[^[:space:]@]+@sha256:[0-9a-f]{64}$ ]]
  for variable in \
    PUBLISHED_MILVUS_LOOPBACK_PATCH_SHA256 \
    PUBLISHED_MILVUS_BINARY_SHA256 \
    PUBLISHED_MILVUS_GUARD_SHA256 \
    PUBLISHED_MILVUS_START_SHA256 \
    PUBLISHED_MILVUS_CONFIG_SHA256; do
    [[ "${!variable}" =~ ^[0-9a-f]{64}$ ]]
  done
}

require_runtime_environment() {
  if [[ -z "${PUBLISHED_MILVUS_BINARY_SHA256:-}" ]] ||
    [[ ! "${PUBLISHED_MILVUS_BINARY_SHA256}" =~ ^[0-9a-f]{64}$ ]]; then
    echo "runtime verifier requires an exact Milvus binary SHA-256" >&2
    return 2
  fi
  if [[ ! "${STABILITY_SECONDS}" =~ ^[0-9]+$ ]] ||
    ((STABILITY_SECONDS < 15)); then
    echo "guard stability interval must be at least 15 seconds" >&2
    return 2
  fi
}

collect_inside_diagnostics() {
  local log_path
  {
    echo "timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "supervisor_status:"
    supervisorctl -s "${SUPERVISOR_URL}" status 2>&1 || true
    echo "relevant_processes:"
    ps -eo pid,ppid,stat,comm,args |
      awk 'NR == 1 || $4 ~ /^(supervisord|etcd|minio|milvus|python3?|bash)$/'
    echo "tcp_listeners:"
    lsof -nP -iTCP -sTCP:LISTEN 2>&1 || true
    echo "ready_file:"
    stat "${READY_FILE}" 2>&1 || true
    for log_path in \
      /workspace/logs/services/etcd.err.log \
      /workspace/logs/services/minio.err.log \
      /workspace/logs/services/milvus.err.log \
      /workspace/logs/services/milvus.log \
      /workspace/logs/services/supervisord.log; do
      if [[ -f "${log_path}" ]]; then
        echo "tail:${log_path}:"
        tail -n 120 "${log_path}"
      fi
    done
  } | redact_diagnostics >"${VERIFY_DIAGNOSTICS_DIR}/service-diagnostics.txt"
  chmod 0644 "${VERIFY_DIAGNOSTICS_DIR}/service-diagnostics.txt"
}

check_supervisor_service_running() {
  local service="$1" status
  status="$(supervisorctl -s "${SUPERVISOR_URL}" status "${service}")"
  if [[ ! "${status}" =~ ^${service}[[:space:]]+RUNNING([[:space:]]|$) ]]; then
    echo "${service} left RUNNING state: ${status}" >&2
    return 1
  fi
}

check_supervisor_processes() {
  local service
  for service in etcd minio milvus; do
    check_supervisor_service_running "${service}"
  done
}

read_ready_pid() {
  python - "${READY_FILE}" <<'PY'
import json
import os
import stat
import sys
import time

path = sys.argv[1]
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
pid = payload["pid"]
if type(pid) is not int or pid <= 1:
    raise RuntimeError("loopback-ready PID is invalid")
if payload["ports"] != [9091, 19529, 19530, 21123, 21124, 22125, 22222]:
    raise RuntimeError("loopback-ready ports are invalid")
verified_at = payload["verified_at_unix"]
now = int(time.time())
if type(verified_at) is not int or not now - 600 <= verified_at <= now + 5:
    raise RuntimeError("loopback-ready timestamp is stale or invalid")
print(pid)
PY
}

process_state() {
  local pid="$1"
  awk '{print $3}' "/proc/${pid}/stat"
}

process_parent_pid() {
  local pid="$1"
  awk '/^PPid:/ {print $2}' "/proc/${pid}/status"
}

assert_milvus_process_identity() {
  local check_hash="${2:-true}" exe actual_sha parent state supervisor_pid
  local pid="$1"

  [[ "${pid}" =~ ^[1-9][0-9]*$ ]]
  kill -0 "${pid}"
  state="$(process_state "${pid}")"
  if [[ "${state}" == "Z" || "${state}" == "X" ]]; then
    echo "Milvus PID ${pid} is not live: state=${state}" >&2
    return 1
  fi
  exe="$(readlink -f "/proc/${pid}/exe")"
  if [[ "${exe}" != "${MILVUS_BINARY}" ]]; then
    echo "Milvus PID ${pid} executes unexpected binary: ${exe}" >&2
    return 1
  fi
  supervisor_pid="$(supervisorctl -s "${SUPERVISOR_URL}" pid milvus)"
  [[ "${supervisor_pid}" =~ ^[1-9][0-9]*$ ]]
  parent="$(process_parent_pid "${pid}")"
  if [[ "${parent}" != "${supervisor_pid}" ]]; then
    echo "Milvus PID ${pid} is not a child of the supervised wrapper" >&2
    return 1
  fi
  if [[ "${check_hash}" == "true" ]]; then
    actual_sha="$(sha256sum "/proc/${pid}/exe" | awk '{print $1}')"
    if [[ "${actual_sha}" != "${PUBLISHED_MILVUS_BINARY_SHA256}" ]]; then
      echo "running Milvus binary SHA-256 differs from the published pin" >&2
      return 1
    fi
  fi
}

assert_exact_milvus_listeners() {
  local pid="$1" verbose="${2:-false}"
  timeout --signal=TERM --kill-after=2s 10s \
    python - "${pid}" "${verbose}" <<'PY'
import json
import os
import socket
import sys
from collections import defaultdict
from pathlib import Path

pid = int(sys.argv[1])
verbose = sys.argv[2] == "true"
expected_ports = (9091, 19529, 19530, 21123, 21124, 22125, 22222)
expected_addresses = {("127.0.0.1", port) for port in expected_ports}


def decode_address(encoded: str, family: int) -> str:
    raw = bytes.fromhex(encoded)
    if family == socket.AF_INET:
        packed = raw[::-1]
    else:
        packed = b"".join(
            raw[offset : offset + 4][::-1] for offset in range(0, 16, 4)
        )
    return socket.inet_ntop(family, packed)


listeners = []
for filename, family in (("tcp", socket.AF_INET), ("tcp6", socket.AF_INET6)):
    table = (Path("/proc/net") / filename).read_text(encoding="ascii")
    for line in table.splitlines()[1:]:
        fields = line.split()
        if len(fields) < 10 or fields[3] != "0A":
            continue
        address_hex, port_hex = fields[1].split(":", 1)
        listeners.append(
            (
                decode_address(address_hex, family),
                int(port_hex, 16),
                int(fields[9]),
                filename,
            )
        )

namespace_expected = [
    entry for entry in listeners if entry[1] in expected_ports
]
namespace_addresses = {(host, port) for host, port, _inode, _family in namespace_expected}
if len(namespace_expected) != len(expected_addresses) or (
    namespace_addresses != expected_addresses
):
    rendered = sorted(
        (host, port, family) for host, port, _inode, family in namespace_expected
    )
    raise RuntimeError(f"unexpected namespace Milvus listeners: {rendered}")

target_inodes = {inode for _host, _port, inode, _family in namespace_expected}
owners_by_inode = defaultdict(set)
for descriptor_directory in Path("/proc").glob("[0-9]*/fd"):
    try:
        descriptors = list(descriptor_directory.iterdir())
    except OSError:
        continue
    owner = int(descriptor_directory.parent.name)
    for descriptor in descriptors:
        try:
            target = os.readlink(descriptor)
        except OSError:
            continue
        if not (target.startswith("socket:[") and target.endswith("]")):
            continue
        inode = int(target[8:-1])
        if inode in target_inodes:
            owners_by_inode[inode].add(owner)

for host, port, inode, family in namespace_expected:
    owners = owners_by_inode.get(inode, set())
    if owners != {pid}:
        raise RuntimeError(
            "expected listener is not owned exclusively by the pinned Milvus PID: "
            f"{family} {host}:{port} owners={sorted(owners)}"
        )

pid_owned_inodes = set()
try:
    descriptors = list((Path("/proc") / str(pid) / "fd").iterdir())
except OSError as error:
    raise RuntimeError(f"cannot inspect Milvus PID {pid} descriptors") from error
for descriptor in descriptors:
    try:
        target = os.readlink(descriptor)
    except OSError:
        continue
    if target.startswith("socket:[") and target.endswith("]"):
        pid_owned_inodes.add(int(target[8:-1]))

pid_listeners = [
    entry for entry in listeners if entry[2] in pid_owned_inodes
]
pid_addresses = {(host, port) for host, port, _inode, _family in pid_listeners}
if len(pid_listeners) != len(expected_addresses) or pid_addresses != expected_addresses:
    rendered = sorted(
        (host, port, family) for host, port, _inode, family in pid_listeners
    )
    raise RuntimeError(f"unexpected PID-owned Milvus listeners: {rendered}")
if verbose:
    print(
        "namespace_milvus_listeners="
        + json.dumps(
            [
                {"host": host, "port": port}
                for host, port, _inode, _family in sorted(namespace_expected)
            ],
            separators=(",", ":"),
        ),
        file=sys.stderr,
    )
PY
}

find_guard_pid() {
  local milvus_pid="$1"
  python - "${milvus_pid}" "${GUARD_SCRIPT}" "${READY_FILE}" <<'PY'
import sys
from pathlib import Path

milvus_pid, guard_script, ready_file = sys.argv[1:]
matches = []
for command_path in Path("/proc").glob("[0-9]*/cmdline"):
    try:
        encoded = command_path.read_bytes()
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
    command = [part.decode(errors="replace") for part in encoded.split(b"\0") if part]
    if guard_script not in command:
        continue
    try:
        pid_value = command[command.index("--pid") + 1]
        ready_value = command[command.index("--ready-file") + 1]
    except (ValueError, IndexError):
        continue
    if pid_value == milvus_pid and ready_value == ready_file:
        matches.append(int(command_path.parent.name))
if len(matches) != 1:
    raise RuntimeError(f"expected exactly one matching loopback guard; found {matches}")
print(matches[0])
PY
}

assert_guard_process() {
  local guard_pid parent state supervisor_pid
  local milvus_pid="$1"

  guard_pid="$(find_guard_pid "${milvus_pid}")"
  kill -0 "${guard_pid}"
  state="$(process_state "${guard_pid}")"
  if [[ "${state}" == "Z" || "${state}" == "X" ]]; then
    echo "Milvus loopback guard PID ${guard_pid} is not live" >&2
    return 1
  fi
  supervisor_pid="$(supervisorctl -s "${SUPERVISOR_URL}" pid milvus)"
  parent="$(process_parent_pid "${guard_pid}")"
  if [[ "${parent}" != "${supervisor_pid}" ]]; then
    echo "loopback guard is not a child of the supervised Milvus wrapper" >&2
    return 1
  fi
  if lsof -nP -a -p "${guard_pid}" -iTCP -sTCP:LISTEN 2>/dev/null |
    tail -n +2 | grep -q .; then
    echo "loopback guard must not own any TCP listener" >&2
    return 1
  fi
  CURRENT_GUARD_PID="${guard_pid}"
}

assert_native_health() {
  curl --fail --silent --show-error --max-time 3 \
    http://127.0.0.1:9091/healthz >/dev/null
}

assert_outer_interface_unreachable() {
  timeout --signal=TERM --kill-after=2s 30s python - <<'PY'
import ipaddress
import socket
import sys

ports = (9091, 19529, 19530, 21123, 21124, 22125, 22222)
probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
try:
    probe.connect(("192.0.2.1", 9))
    outer = probe.getsockname()[0]
finally:
    probe.close()
address = ipaddress.ip_address(outer)
if address.is_loopback or address.is_unspecified:
    raise RuntimeError(f"could not resolve a non-loopback container address: {outer}")

for port in ports:
    with socket.create_connection(("127.0.0.1", port), timeout=2):
        pass
    try:
        exposed = socket.create_connection((outer, port), timeout=1)
    except OSError:
        continue
    exposed.close()
    raise RuntimeError(f"Milvus port {port} is reachable through {outer}")
print(f"outer_interface_unreachable={outer}", file=sys.stderr)
PY
}

run_pymilvus_crud() {
  timeout --signal=TERM --kill-after=5s 120s python - <<'PY'
import math
import os
import time

from pymilvus import MilvusClient

name = f"s2cs_published_verifier_{os.getpid()}_{time.time_ns()}"
operation_timeout = 20
client = MilvusClient(uri="http://127.0.0.1:19530")
try:
    if client.has_collection(collection_name=name, timeout=operation_timeout):
        client.drop_collection(
            collection_name=name,
            timeout=operation_timeout,
        )
    client.create_collection(
        collection_name=name,
        dimension=2,
        consistency_level="Strong",
        timeout=operation_timeout,
    )
    client.insert(
        collection_name=name,
        data=[
            {"id": 1, "vector": [0.25, 0.75]},
            {"id": 2, "vector": [0.75, 0.25]},
        ],
        timeout=operation_timeout,
    )
    client.flush(collection_name=name, timeout=operation_timeout)

    rows = client.query(
        collection_name=name,
        filter="id in [1, 2]",
        output_fields=["id", "vector"],
        consistency_level="Strong",
        timeout=operation_timeout,
    )
    if sorted(row["id"] for row in rows) != [1, 2]:
        raise RuntimeError(f"Strong query did not return inserted rows: {rows}")

    result = client.search(
        collection_name=name,
        data=[[0.25, 0.75]],
        limit=1,
        output_fields=["id"],
        consistency_level="Strong",
        timeout=operation_timeout,
    )
    if not result or not result[0] or result[0][0]["id"] != 1:
        raise RuntimeError(f"Strong search did not return the nearest row: {result}")

    client.upsert(
        collection_name=name,
        data=[{"id": 1, "vector": [0.9, 0.1]}],
        timeout=operation_timeout,
    )
    client.flush(collection_name=name, timeout=operation_timeout)
    updated = client.query(
        collection_name=name,
        filter="id == 1",
        output_fields=["id", "vector"],
        consistency_level="Strong",
        timeout=operation_timeout,
    )
    if len(updated) != 1 or updated[0]["id"] != 1:
        raise RuntimeError(f"Strong query did not return the upserted row: {updated}")
    vector = updated[0]["vector"]
    if len(vector) != 2 or not all(
        math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-6)
        for actual, expected in zip(vector, (0.9, 0.1), strict=True)
    ):
        raise RuntimeError(f"upserted vector differs: {updated}")

    client.delete(
        collection_name=name,
        ids=[2],
        timeout=operation_timeout,
    )
    client.flush(collection_name=name, timeout=operation_timeout)
    deleted = client.query(
        collection_name=name,
        filter="id == 2",
        output_fields=["id"],
        consistency_level="Strong",
        timeout=operation_timeout,
    )
    if deleted:
        raise RuntimeError(f"deleted row remains visible under Strong consistency: {deleted}")
finally:
    try:
        if client.has_collection(
            collection_name=name,
            timeout=operation_timeout,
        ):
            client.drop_collection(
                collection_name=name,
                timeout=operation_timeout,
            )
    finally:
        client.close()
print("pymilvus_strong_crud_search=passed")
PY
}

wait_for_supervisor() {
  local deadline ready=0 supervisor_pid
  deadline=$((SECONDS + 45))
  while ((SECONDS < deadline)); do
    if ! kill -0 "${VERIFY_ENTRYPOINT_PID}" 2>/dev/null; then
      echo "Vast entrypoint exited before Supervisor became ready" >&2
      return 1
    fi
    supervisor_pid="$(
      supervisorctl -s "${SUPERVISOR_URL}" pid 2>/dev/null || true
    )"
    if [[ "${supervisor_pid}" =~ ^[1-9][0-9]*$ ]]; then
      ready=1
      break
    fi
    sleep 1
  done
  if ((ready == 0)); then
    echo "Supervisor did not become ready within 45 seconds" >&2
    return 1
  fi
}

wait_for_runtime_generation() {
  local deadline marker_pid old_pid="${1:-}" status
  deadline=$((SECONDS + 180))
  while ((SECONDS < deadline)); do
    if ! kill -0 "${VERIFY_ENTRYPOINT_PID}" 2>/dev/null; then
      echo "Vast entrypoint exited while waiting for Milvus readiness" >&2
      return 1
    fi
    status="$(
      supervisorctl -s "${SUPERVISOR_URL}" status milvus 2>/dev/null || true
    )"
    if [[ "${status}" =~ ^milvus[[:space:]]+RUNNING([[:space:]]|$) ]] &&
      marker_pid="$(read_ready_pid 2>/dev/null)" &&
      [[ -z "${old_pid}" || "${marker_pid}" != "${old_pid}" ]] &&
      kill -0 "${marker_pid}" 2>/dev/null &&
      assert_native_health 2>/dev/null; then
      CURRENT_MILVUS_PID="${marker_pid}"
      return
    fi
    sleep 1
  done
  echo "guarded Milvus runtime did not become ready within 180 seconds" >&2
  return 1
}

assert_guard_stability() {
  local deadline guard_pid marker_pid milvus_pid="$1"
  guard_pid="$2"
  deadline=$((SECONDS + STABILITY_SECONDS))
  while ((SECONDS < deadline)); do
    check_supervisor_processes
    marker_pid="$(read_ready_pid)"
    if [[ "${marker_pid}" != "${milvus_pid}" ]]; then
      echo "Milvus ready marker PID changed during stability interval" >&2
      return 1
    fi
    assert_milvus_process_identity "${milvus_pid}" false
    assert_exact_milvus_listeners "${milvus_pid}" false
    assert_native_health
    if [[ "$(find_guard_pid "${milvus_pid}")" != "${guard_pid}" ]]; then
      echo "Milvus guard PID changed during stability interval" >&2
      return 1
    fi
    kill -0 "${guard_pid}"
    sleep 1
  done
  echo "guard_stability_seconds=${STABILITY_SECONDS}"
}

verify_runtime_generation() {
  local marker_pid old_pid="${1:-}"
  wait_for_runtime_generation "${old_pid}"
  marker_pid="$(read_ready_pid)"
  if [[ "${marker_pid}" != "${CURRENT_MILVUS_PID}" ]]; then
    echo "ready marker changed immediately after readiness" >&2
    return 1
  fi

  check_supervisor_processes
  assert_milvus_process_identity "${CURRENT_MILVUS_PID}" true
  assert_exact_milvus_listeners "${CURRENT_MILVUS_PID}" true
  assert_guard_process "${CURRENT_MILVUS_PID}"
  assert_native_health
  assert_outer_interface_unreachable
  run_pymilvus_crud
  assert_guard_stability "${CURRENT_MILVUS_PID}" "${CURRENT_GUARD_PID}"

  check_supervisor_processes
  assert_milvus_process_identity "${CURRENT_MILVUS_PID}" true
  assert_exact_milvus_listeners "${CURRENT_MILVUS_PID}" true
  assert_guard_process "${CURRENT_MILVUS_PID}"
  assert_native_health
}

assert_no_expected_listeners() {
  python - <<'PY'
from pathlib import Path

expected = {9091, 19529, 19530, 21123, 21124, 22125, 22222}
found = []
for filename in ("tcp", "tcp6"):
    for line in (Path("/proc/net") / filename).read_text(encoding="ascii").splitlines()[1:]:
        fields = line.split()
        if len(fields) < 4 or fields[3] != "0A":
            continue
        port = int(fields[1].split(":", 1)[1], 16)
        if port in expected:
            found.append((filename, port))
if found:
    raise RuntimeError(f"Milvus listeners remained after fail-closed shutdown: {found}")
PY
}

assert_no_milvus_process() {
  local exe
  for exe in /proc/[0-9]*/exe; do
    if [[ "$(readlink -f "${exe}" 2>/dev/null || true)" == "${MILVUS_BINARY}" ]]; then
      echo "Milvus process remained after fail-closed shutdown" >&2
      return 1
    fi
  done
}

assert_pid_absent() {
  local label="$2" pid="$1"
  [[ "${pid}" =~ ^[1-9][0-9]*$ ]]
  if [[ -d "/proc/${pid}" ]] || kill -0 "${pid}" 2>/dev/null; then
    echo "${label} PID ${pid} remained present" >&2
    return 1
  fi
}

verify_guard_fail_closed() {
  local deadline guard_pid="$2" marker_absent=0 milvus_pid="$1" status success=0

  kill -TERM "${guard_pid}"
  deadline=$((SECONDS + 45))
  while ((SECONDS < deadline)); do
    status="$(
      supervisorctl -s "${SUPERVISOR_URL}" status milvus 2>/dev/null || true
    )"
    if [[ ! -e "${READY_FILE}" && ! -L "${READY_FILE}" ]]; then
      marker_absent=1
    else
      marker_absent=0
    fi
    if ((marker_absent == 1)) &&
      ! kill -0 "${milvus_pid}" 2>/dev/null &&
      ! kill -0 "${guard_pid}" 2>/dev/null &&
      [[ "${status}" =~ ^milvus[[:space:]]+EXITED([[:space:]]|$) ]] &&
      assert_no_expected_listeners &&
      assert_no_milvus_process; then
      success=1
      break
    fi
    sleep 1
  done

  if ((success != 1)); then
    echo "Milvus did not fail closed within 45 seconds after guard termination" >&2
    return 1
  fi
  status="$(
    supervisorctl -s "${SUPERVISOR_URL}" status milvus 2>/dev/null || true
  )"
  if [[ ! "${status}" =~ ^milvus[[:space:]]+EXITED([[:space:]]|$) ]]; then
    echo "Milvus did not reach expected EXITED state after guard termination: ${status}" >&2
    return 1
  fi
  [[ ! -e "${READY_FILE}" && ! -L "${READY_FILE}" ]]
  assert_no_expected_listeners
  assert_no_milvus_process
  assert_pid_absent "${milvus_pid}" "Milvus"
  assert_pid_absent "${guard_pid}" "loopback guard"

  sleep "${STABILITY_SECONDS}"
  status="$(
    supervisorctl -s "${SUPERVISOR_URL}" status milvus 2>/dev/null || true
  )"
  if [[ ! "${status}" =~ ^milvus[[:space:]]+EXITED([[:space:]]|$) ]]; then
    echo "Milvus automatically restarted after fail-closed exit: ${status}" >&2
    return 1
  fi
  [[ ! -e "${READY_FILE}" && ! -L "${READY_FILE}" ]]
  assert_no_expected_listeners
  assert_no_milvus_process
  assert_pid_absent "${milvus_pid}" "Milvus"
  assert_pid_absent "${guard_pid}" "loopback guard"
  echo "guard_fail_closed_no_autorestart=passed"
}

verify_inside_container() {
  local first_guard_pid first_milvus_pid second_guard_pid second_milvus_pid

  require_runtime_environment
  install -d -m 0700 "${VERIFY_DIAGNOSTICS_DIR}"
  test -x /opt/scholar-search-rl/deploy/vast/entrypoint.sh
  test -x /opt/scholar-search-rl/deploy/vast/bin/start-judge-proxy.sh
  test -x "${START_SCRIPT}"
  test -x "${GUARD_SCRIPT}"
  test -x "${MILVUS_BINARY}"
  command -v supervisorctl etcd minio milvus zstd lsof curl timeout sha256sum
  python -c \
    'import boto3, hydra, peft, pymilvus, sglang, torch, torchao, torchdata, torch_memory_saver, verl, wandb'

  /opt/scholar-search-rl/deploy/vast/entrypoint.sh &
  VERIFY_ENTRYPOINT_PID="$!"
  cleanup() {
    local exit_code="$1"
    trap - EXIT
    if ((exit_code != 0)); then
      collect_inside_diagnostics || true
    fi
    if [[ -n "${VERIFY_ENTRYPOINT_PID}" ]]; then
      kill -TERM "${VERIFY_ENTRYPOINT_PID}" 2>/dev/null || true
      wait "${VERIFY_ENTRYPOINT_PID}" 2>/dev/null || true
    fi
    exit "${exit_code}"
  }
  trap 'cleanup "$?"' EXIT

  wait_for_supervisor
  supervisorctl -s "${SUPERVISOR_URL}" start etcd minio milvus
  verify_runtime_generation
  first_milvus_pid="${CURRENT_MILVUS_PID}"
  first_guard_pid="${CURRENT_GUARD_PID}"

  supervisorctl -s "${SUPERVISOR_URL}" restart milvus
  verify_runtime_generation "${first_milvus_pid}"
  second_milvus_pid="${CURRENT_MILVUS_PID}"
  second_guard_pid="${CURRENT_GUARD_PID}"
  if [[ "${second_milvus_pid}" == "${first_milvus_pid}" ]]; then
    echo "Milvus PID did not change after supervised restart" >&2
    return 1
  fi
  assert_pid_absent "${first_milvus_pid}" "old Milvus"
  assert_pid_absent "${first_guard_pid}" "old loopback guard"
  echo "supervised_restart_new_pid=passed"

  verify_guard_fail_closed "${second_milvus_pid}" "${second_guard_pid}"
  assert_pid_absent "${first_milvus_pid}" "initial Milvus"
  assert_pid_absent "${first_guard_pid}" "initial loopback guard"
  assert_pid_absent "${second_milvus_pid}" "restarted Milvus"
  assert_pid_absent "${second_guard_pid}" "restarted loopback guard"
  {
    echo "verification_result=success"
    echo "expected_host=127.0.0.1"
    echo "expected_ports=${EXPECTED_PORTS[*]}"
    echo "initial_milvus_pid=${first_milvus_pid}"
    echo "initial_guard_pid=${first_guard_pid}"
    echo "restarted_milvus_pid=${second_milvus_pid}"
    echo "restarted_guard_pid=${second_guard_pid}"
    echo "native_9091_health=passed"
    echo "outer_interface_unreachable=passed"
    echo "pymilvus_strong_crud_search=passed"
    echo "guard_stability_seconds=${STABILITY_SECONDS}"
    echo "supervised_restart_new_pid=passed"
    echo "guard_fail_closed_no_autorestart=passed"
    echo "fail_closed_no_autorestart_seconds=${STABILITY_SECONDS}"
  } >"${VERIFY_DIAGNOSTICS_DIR}/verification-summary.txt"
  chmod 0644 "${VERIFY_DIAGNOSTICS_DIR}/verification-summary.txt"
}

image_file_sha256() {
  local image="$1" path="$2"
  timeout --signal=TERM --kill-after=10s 2m \
    docker run --rm --entrypoint sha256sum "${image}" "${path}" |
    awk 'NR == 1 {print $1}'
}

assert_image_file_sha256() {
  local actual expected="$3" image="$1" path="$2"
  actual="$(image_file_sha256 "${image}" "${path}")"
  if [[ "${actual}" != "${expected}" ]]; then
    echo "image file SHA-256 differs for ${path}" >&2
    return 1
  fi
}

image_label() {
  local image="$1" label="$2"
  timeout --signal=TERM --kill-after=5s 30s \
    docker image inspect "${image}" \
    --format "{{ index .Config.Labels \"${label}\" }}"
}

verify_host() {
  local architecture expected_image expected_source_commit="$1"
  local expected_source_repository="$2" image="$3" milvus_builder milvus_patch
  local milvus_revision os_name revision source_label

  require_host_environment
  command -v docker timeout
  expected_image="${PUBLISHED_IMAGE_REGISTRY_REPOSITORY}@${PUBLISHED_IMAGE_DIGEST}"
  if [[ "${image}" != "${expected_image}" ]]; then
    echo "image must exactly match the pinned immutable GHCR reference" >&2
    return 2
  fi
  if [[ "${expected_source_commit}" != "${PUBLISHED_IMAGE_SOURCE_COMMIT}" ]]; then
    echo "source commit input differs from the published pin" >&2
    return 2
  fi
  if [[ "${expected_source_repository}" != "${PUBLISHED_IMAGE_SOURCE_REPOSITORY}" ]]; then
    echo "source repository input differs from the published pin" >&2
    return 2
  fi

  self_test_redaction
  install -d -m 0700 "${VERIFY_DIAGNOSTICS_DIR}"
  timeout --signal=TERM --kill-after=30s 15m docker pull "${image}"
  if ! timeout --signal=TERM --kill-after=5s 30s \
    docker image inspect "${image}" \
    --format '{{ range .RepoDigests }}{{ println . }}{{ end }}' |
    grep -Fxq "${image}"; then
    echo "local image metadata is not bound to requested immutable digest" >&2
    return 1
  fi
  os_name="$(
    timeout --signal=TERM --kill-after=5s 30s \
      docker image inspect "${image}" --format '{{ .Os }}'
  )"
  architecture="$(
    timeout --signal=TERM --kill-after=5s 30s \
      docker image inspect "${image}" --format '{{ .Architecture }}'
  )"
  if [[ "${os_name}/${architecture}" != "linux/amd64" ]]; then
    echo "published image platform is not linux/amd64" >&2
    return 1
  fi

  revision="$(image_label "${image}" "org.opencontainers.image.revision")"
  source_label="$(image_label "${image}" "org.opencontainers.image.source")"
  if [[ "${revision}" != "${expected_source_commit}" ]]; then
    echo "OCI source revision does not match expected source commit" >&2
    return 1
  fi
  if [[ "${source_label}" != "https://github.com/${expected_source_repository}" ]]; then
    echo "OCI source label does not match expected source repository" >&2
    return 1
  fi
  milvus_revision="$(image_label "${image}" "io.s2cs.milvus.source.commit")"
  milvus_patch="$(image_label "${image}" "io.s2cs.milvus.loopback.patch.sha256")"
  milvus_builder="$(image_label "${image}" "io.s2cs.milvus.builder.image")"
  if [[ "${milvus_revision}" != "${PUBLISHED_MILVUS_SOURCE_COMMIT}" ]]; then
    echo "OCI Milvus source commit label differs from the published pin" >&2
    return 1
  fi
  if [[ "${milvus_patch}" != "${PUBLISHED_MILVUS_LOOPBACK_PATCH_SHA256}" ]]; then
    echo "OCI Milvus loopback patch label differs from the published pin" >&2
    return 1
  fi
  if [[ "${milvus_builder}" != "${PUBLISHED_MILVUS_BUILDER_IMAGE}" ]]; then
    echo "OCI Milvus builder image label differs from the published pin" >&2
    return 1
  fi

  assert_image_file_sha256 \
    "${image}" "${MILVUS_BINARY}" "${PUBLISHED_MILVUS_BINARY_SHA256}"
  assert_image_file_sha256 \
    "${image}" "${GUARD_SCRIPT}" "${PUBLISHED_MILVUS_GUARD_SHA256}"
  assert_image_file_sha256 \
    "${image}" "${START_SCRIPT}" "${PUBLISHED_MILVUS_START_SHA256}"
  assert_image_file_sha256 \
    "${image}" "${MILVUS_CONFIG}" "${PUBLISHED_MILVUS_CONFIG_SHA256}"
  assert_image_file_sha256 \
    "${image}" "${PATCH_FILE}" "${PUBLISHED_MILVUS_LOOPBACK_PATCH_SHA256}"

  timeout --signal=TERM --kill-after=60s 12m \
    docker run --rm --stop-timeout 45 --shm-size=1g --network bridge \
      --entrypoint /bin/bash \
      --volume "${SELF_PATH}:/verify-vast-runtime.sh:ro" \
      --volume "${VERIFY_DIAGNOSTICS_DIR}:/verification-diagnostics" \
      --env VERIFY_DIAGNOSTICS_DIR=/verification-diagnostics \
      --env "PUBLISHED_MILVUS_BINARY_SHA256=${PUBLISHED_MILVUS_BINARY_SHA256}" \
      "${image}" /verify-vast-runtime.sh --inside
}

if [[ "${1:-}" == "--inside" && "$#" -eq 1 ]]; then
  verify_inside_container
elif [[ "${1:-}" == "--self-test-redaction" && "$#" -eq 1 ]]; then
  self_test_redaction
elif [[ "${1:-}" == "--redact-stdin" && "$#" -eq 1 ]]; then
  redact_diagnostics
elif [[ "$#" -eq 3 ]]; then
  verify_host "$2" "$3" "$1"
else
  usage
  exit 2
fi
