#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)

# Prefer PYTHON_BIN from env or host config.env, else .venv/bin/python, else python3.
if [[ -z "${PYTHON_BIN:-}" && -f "${ROOT}/config.env" ]]; then
  _cfg_py=$(awk -F= '/^[[:space:]]*(export[[:space:]]+)?PYTHON_BIN[[:space:]]*=/{sub(/^[[:space:]]*(export[[:space:]]+)?PYTHON_BIN[[:space:]]*=[[:space:]]*/,""); gsub(/^["'\'']|["'\'']$/,""); print; exit}' "${ROOT}/config.env" || true)
  [[ -z "$_cfg_py" ]] || PYTHON_BIN=$_cfg_py
fi
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "${ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${ROOT}/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi
case "$PYTHON_BIN" in
  /*) ;;
  */*) PYTHON_BIN="${ROOT}/${PYTHON_BIN}" ;;
  *) PYTHON_BIN=$(command -v "$PYTHON_BIN") ;;
esac

exec "$PYTHON_BIN" "${ROOT}/tools/launcher.py" "$@"
