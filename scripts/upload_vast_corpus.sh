#!/usr/bin/env bash
# Upload completed laboratory corpus artifacts without sending them through Git.
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "usage: $0 USER@HOST SSH_PORT LOCAL_PROCESSED_DIR [REMOTE_DIR]" >&2
  exit 64
fi

target="$1"
port="$2"
source_dir="$(realpath "$3")"
remote_dir="${4:-/workspace/data/processed}"
ssh_command="ssh -p ${port} -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=4"

for required in papers.duckdb edges.parquet papers_meta.parquet embeddings_paper embeddings_chunk; do
  if [[ ! -e "${source_dir}/${required}" ]]; then
    echo "corpus artifact is not complete: ${source_dir}/${required}" >&2
    exit 66
  fi
done

python scripts/tree_manifest.py create "${source_dir}" \
  --require papers.duckdb \
  --require edges.parquet \
  --require papers_meta.parquet \
  --require embeddings_paper \
  --require embeddings_chunk

${ssh_command} "${target}" "mkdir -p '${remote_dir}'"
rsync --archive --partial --delay-updates --info=progress2,stats2 \
  -e "${ssh_command}" \
  "${source_dir}/" "${target}:${remote_dir}/"

${ssh_command} "${target}" \
  "/opt/scholar-search-rl/.venv/bin/python /opt/scholar-search-rl/scripts/tree_manifest.py \
    verify '${remote_dir}' --exact"

echo "corpus upload complete: ${target}:${remote_dir}"
