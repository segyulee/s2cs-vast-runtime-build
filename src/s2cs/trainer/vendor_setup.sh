#!/usr/bin/env bash
# Vendors the exact LiteResearcher verl tree used by the legacy value4k run and
# applies the S3 integration patches. The vendored tree is importable as `verl`
# (via tests/trainer/conftest.py path injection in dev, or a full install
# after running this setup script).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
VENDOR_PARENT="$REPO_ROOT/src/s2cs/trainer/vendor"
VENDOR="$VENDOR_PARENT/verl_patched"
SOURCE_CACHE="$VENDOR_PARENT/LiteResearcher"
PATCHES="$REPO_ROOT/src/s2cs/trainer/patches"
UPSTREAM_URL="https://github.com/simplexai-labs/LiteResearcher.git"
UPSTREAM_SHA="a44a2c1d0c55c15cb617eb4bacf2a1658ee59d70"
PIN_FILE="$VENDOR/.upstream_sha"

mkdir -p "$VENDOR_PARENT"
if [ -n "${VERL_SRC:-}" ]; then
  SRC="$(realpath "$VERL_SRC")"
  SOURCE_SHA="$(git -C "$SRC" rev-parse HEAD 2>/dev/null || true)"
  if [ "$SOURCE_SHA" != "$UPSTREAM_SHA" ]; then
    echo "VERL_SRC must be a checkout of LiteResearcher $UPSTREAM_SHA (found ${SOURCE_SHA:-no git SHA})"
    exit 1
  fi
else
  if [ ! -d "$SOURCE_CACHE/.git" ]; then
    git clone --filter=blob:none --no-checkout "$UPSTREAM_URL" "$SOURCE_CACHE"
  fi
  git -C "$SOURCE_CACHE" fetch --depth=1 origin "$UPSTREAM_SHA"
  git -C "$SOURCE_CACHE" checkout --detach "$UPSTREAM_SHA"
  SRC="$SOURCE_CACHE/Training"
fi

if [ ! -e "$VENDOR/verl/__init__.py" ]; then
  [ -d "$SRC" ] || { echo "pinned verl source not found: $SRC"; exit 1; }
  rsync -a --exclude='.git' "$SRC/" "$VENDOR/"
  echo "$UPSTREAM_SHA" > "$PIN_FILE"
  echo "vendored LiteResearcher $UPSTREAM_SHA -> $VENDOR"
elif [ ! -f "$PIN_FILE" ] || [ "$(cat "$PIN_FILE")" != "$UPSTREAM_SHA" ]; then
  echo "existing vendor has no matching source pin: $VENDOR"
  echo "move the ignored vendor directory aside, then rerun this script"
  exit 1
fi

# Apply SEAL graft patches idempotently (patches/ is empty until the SEAL task).
shopt -s nullglob
for p in "$PATCHES"/*.patch; do
  if patch -p1 -d "$VENDOR" --forward --reverse --dry-run -i "$p" >/dev/null 2>&1; then
    echo "already applied: $(basename "$p")"
  else
    patch -p1 -d "$VENDOR" --forward -i "$p" || { echo "patch failed: $p"; exit 1; }
    echo "applied: $(basename "$p")"
  fi
done

# Editable-install the vendored verl as a real package (--no-deps: the venv
# already satisfies torch/sglang/ray via the `trainer` group; we must NOT pull
# the fork's torch-2.6/vllm pins). This makes `verl` importable in Ray workers,
# not just via the test conftest path injection.
( cd "$REPO_ROOT" && uv pip install -e "$VENDOR" --no-deps -q )

# Neutralize sglang's non-CUDA vllm fallback (we always run on CUDA; vllm absent).
# Patches the installed sglang package, so re-run after any `uv sync`.
( cd "$REPO_ROOT" && uv run --no-sync python "$PATCHES/sglang_no_vllm_fallback.py" )

# Stop sglang force-defaulting compatible bf16 DeepSeek-architecture checkpoints
# to fp8 on Blackwell. Patches the
# installed sglang package, so re-run after any `uv sync`.
( cd "$REPO_ROOT" && uv run --no-sync python "$PATCHES/sglang_no_deepseek_fp8_default.py" )

echo "vendor ready at $VENDOR (LiteResearcher $UPSTREAM_SHA)"
