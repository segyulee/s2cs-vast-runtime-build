#!/usr/bin/env bash
set -euo pipefail

# Interactive input is not echoed and never appears in shell history or this repository.
umask 077
config_dir="${XDG_CONFIG_HOME:-${HOME}/.config}"
r2_dir="${config_dir}/s2cs"
vast_dir="${config_dir}/vastai"
mkdir -p "${r2_dir}" "${vast_dir}"

read -r -p "Cloudflare account ID: " r2_account_id
read -r -p "Private R2 bucket name: " r2_bucket
read -r -s -p "R2 Access Key ID: " r2_access_key
printf '\n'
read -r -s -p "R2 Secret Access Key: " r2_secret_key
printf '\n'
read -r -s -p "Vast API key (manage_instances permission): " vast_api_key
printf '\n'

if [[ ! "${r2_account_id}" =~ ^[[:xdigit:]]{32}$ ]]; then
  echo "Cloudflare account ID must be 32 hexadecimal characters" >&2
  exit 2
fi
if [[ ! "${r2_bucket}" =~ ^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$ ]]; then
  echo "R2 bucket name is invalid" >&2
  exit 2
fi
if [[ -z "${r2_access_key}" || -z "${r2_secret_key}" || -z "${vast_api_key}" ]]; then
  echo "All credential fields are required" >&2
  exit 2
fi

r2_temporary="$(mktemp "${r2_dir}/.r2.env.XXXXXX")"
trap 'rm -f "${r2_temporary:-}"' EXIT
{
  printf 'export R2_ENDPOINT_URL=%q\n' "https://${r2_account_id}.r2.cloudflarestorage.com"
  printf 'export R2_BUCKET=%q\n' "${r2_bucket}"
  printf 'export AWS_ACCESS_KEY_ID=%q\n' "${r2_access_key}"
  printf 'export AWS_SECRET_ACCESS_KEY=%q\n' "${r2_secret_key}"
  printf 'export AWS_REGION=%q\n' "auto"
} >"${r2_temporary}"
chmod 600 "${r2_temporary}"
mv "${r2_temporary}" "${r2_dir}/r2.env"

vast_temporary="$(mktemp "${vast_dir}/.vast_api_key.XXXXXX")"
printf '%s' "${vast_api_key}" >"${vast_temporary}"
chmod 600 "${vast_temporary}"
mv "${vast_temporary}" "${vast_dir}/vast_api_key"

unset r2_access_key r2_secret_key vast_api_key
echo "Saved mode-600 credentials outside the repository:"
echo "  ${r2_dir}/r2.env"
echo "  ${vast_dir}/vast_api_key"
