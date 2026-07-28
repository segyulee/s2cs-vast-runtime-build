#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 USER@HOST SSH_PORT SNAPSHOT_TAR_ZST" >&2
  exit 64
fi

target="$1"
port="$2"
snapshot="$(realpath "$3")"
checksum="${snapshot}.sha256"
if [[ ! -f "${snapshot}" || ! -f "${checksum}" ]]; then
  echo "snapshot or checksum is missing: ${snapshot}" >&2
  exit 66
fi

ssh_command="ssh -p ${port} -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
${ssh_command} "${target}" "mkdir -p /workspace/staging"
rsync --archive --partial --delay-updates --info=progress2,stats2 \
  -e "${ssh_command}" \
  "${snapshot}" "${checksum}" "${target}:/workspace/staging/"

echo "snapshot uploaded; restore only into a fresh, empty service state"
