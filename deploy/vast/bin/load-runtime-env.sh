#!/usr/bin/env bash

runtime_env="${S2CS_RUNTIME_ENV:-/workspace/runtime.env}"
if [[ -f "${runtime_env}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${runtime_env}"
  set +a
fi

