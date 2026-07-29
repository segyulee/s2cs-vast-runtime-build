#!/usr/bin/env bash
set -euo pipefail

mkdir -p \
  /workspace/data \
  /workspace/checkpoints \
  /workspace/logs/services \
  /workspace/secrets \
  /workspace/services/etcd \
  /workspace/services/minio \
  /workspace/services/milvus \
  /workspace/services/run

if [[ ! -e /workspace/scholar-search-rl ]]; then
  ln -s /opt/scholar-search-rl /workspace/scholar-search-rl
fi

for name in data checkpoints logs; do
  target="/workspace/${name}"
  link="/opt/scholar-search-rl/${name}"
  if [[ -L "${link}" ]]; then
    current_target="$(readlink "${link}")"
    if [[ "${current_target}" != "${target}" ]]; then
      echo "refusing to replace unexpected repository ${name} symlink: ${current_target}" >&2
      exit 1
    fi
  elif [[ -e "${link}" ]]; then
    echo "${link} exists; the image must be built with runtime artifacts excluded" >&2
    exit 1
  else
    ln -s "${target}" "${link}"
  fi
done

touch /workspace/training.env
chmod 0600 /workspace/training.env
if [[ ! -e /opt/scholar-search-rl/.env && ! -L /opt/scholar-search-rl/.env ]]; then
  ln -s /workspace/training.env /opt/scholar-search-rl/.env
fi

if [[ -L /var/lib/milvus ]]; then
  current_target="$(readlink /var/lib/milvus)"
  if [[ "${current_target}" != "/workspace/services/milvus" ]]; then
    echo "refusing to replace unexpected /var/lib/milvus symlink: ${current_target}" >&2
    exit 1
  fi
elif [[ -e /var/lib/milvus ]]; then
  echo "/var/lib/milvus exists and is not a symlink" >&2
  exit 1
else
  mkdir -p /var/lib
  ln -s /workspace/services/milvus /var/lib/milvus
fi

/usr/bin/supervisord -c /etc/supervisor/supervisord.conf &
supervisor_pid=$!
trap 'kill -TERM "${supervisor_pid}" 2>/dev/null || true; wait "${supervisor_pid}" || true' TERM INT

supervisor_url="unix:///workspace/services/supervisor.sock"
for _ in {1..30}; do
  if supervisorctl -s "${supervisor_url}" status >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

if [[ -f /workspace/services/.initialized ]]; then
  supervisorctl -s "${supervisor_url}" start etcd minio milvus embed judge-proxy
fi

wait "${supervisor_pid}"
