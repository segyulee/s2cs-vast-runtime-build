#!/usr/bin/env bash
# Vast SSH/Jupyter modes replace Docker ENTRYPOINT; invoke this as the on-start script.
set -euo pipefail

if supervisorctl -c /etc/supervisor/supervisord.conf status >/dev/null 2>&1; then
  exit 0
fi

mkdir -p /workspace/logs/services
nohup /opt/scholar-search-rl/deploy/vast/entrypoint.sh \
  > /workspace/logs/services/onstart.log 2>&1 </dev/null &

for _ in {1..30}; do
  if supervisorctl -c /etc/supervisor/supervisord.conf status >/dev/null 2>&1; then
    exit 0
  fi
  sleep 1
done

echo "S2CS supervisor did not become ready; inspect /workspace/logs/services/onstart.log" >&2
exit 1
