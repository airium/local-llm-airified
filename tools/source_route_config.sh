#!/usr/bin/env bash
# Sourced by both engine runners with ROUTE_DIR, _caller_keys and _caller_prefixes set.
# shellcheck disable=SC2154
# Preserve caller overrides, including engine-specific tuning variables.
declare -A _caller_env=()
for _k in "${_caller_keys[@]}"; do
  if [[ -n "${!_k+x}" ]]; then
    _caller_env["$_k"]="${!_k}"
  fi
done
for _prefix in "${_caller_prefixes[@]}"; do
  while IFS= read -r _k; do
    _caller_env["$_k"]="${!_k}"
  done < <(compgen -e "$_prefix" || true)
done

_cfg_path=""
if [[ -n "${CONFIG_FILE:-}" ]]; then
  _cfg_path=$CONFIG_FILE
  if [[ "$_cfg_path" != */* ]]; then
    _cfg_path="${ROUTE_DIR}/${_cfg_path}"
  fi
  if [[ "$_cfg_path" != /dev/null && ! -f "$_cfg_path" ]]; then
    echo "serve.sh: CONFIG_FILE not found or not a regular file: $_cfg_path" >&2
    exit 2
  fi
elif [[ -f "${ROUTE_DIR}/config.env" ]]; then
  _cfg_path="${ROUTE_DIR}/config.env"
fi

if [[ -n "$_cfg_path" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "$_cfg_path"
  set +a
fi
for _k in "${!_caller_env[@]}"; do
  export "$_k=${_caller_env[$_k]}"
done
