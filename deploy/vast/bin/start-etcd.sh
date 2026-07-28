#!/usr/bin/env bash
set -euo pipefail

# shellcheck source=load-runtime-env.sh
source /opt/scholar-search-rl/deploy/vast/bin/load-runtime-env.sh

exec /opt/etcd/etcd \
  --name s2cs-etcd \
  --data-dir /workspace/services/etcd \
  --advertise-client-urls http://127.0.0.1:2379 \
  --listen-client-urls http://127.0.0.1:2379 \
  --listen-peer-urls http://127.0.0.1:2380 \
  --initial-advertise-peer-urls http://127.0.0.1:2380 \
  --initial-cluster s2cs-etcd=http://127.0.0.1:2380 \
  --initial-cluster-state new \
  --auto-compaction-mode revision \
  --auto-compaction-retention 1000 \
  --quota-backend-bytes 4294967296

