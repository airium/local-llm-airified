#!/usr/bin/env bash
# Shared single-instance route runner sourced by routes/<route>/serve.sh.
# Expected variables from caller script:
#   ROOT                  Repo root directory
#   ROUTE_DIR             This route's directory (routes/<route>)
#   ROUTE_ID              Route identifier (matches folder name)
#   ROUTE_DEFAULT_PROFILE Default profile stem in ROUTE_DIR/profiles/
#   ROUTE_DEFAULT_GPUS    Default GPU_DEVICES list for this route (e.g. "2,3" or "0")

set -euo pipefail

# Parse strictly core model-free wrapper flags before sourcing configs so CLI flags always win.
# Tuning and model selection (MAX_CONTEXT, VRAM_RESERVE_MIB, TARGET_MODEL, PACK_DIR, etc.)
# use config.env (or CONFIG_FILE) and identically named environment variables.
cli_vision=""
cli_profile=""
cli_gpu=""
cli_port=""
cli_host=""
passthrough=()
while (($#)); do
  case "$1" in
    --vision)
      [[ $# -ge 2 && "$2" != -* ]] || { echo "serve.sh: --vision needs off, cpu or gpu" >&2; exit 2; }
      cli_vision=$2; shift 2 ;;
    --vision=*) cli_vision=${1#--vision=}; shift ;;
    --profile)
      [[ $# -ge 2 && "$2" != -* ]] || { echo "serve.sh: --profile needs a profile name" >&2; exit 2; }
      cli_profile=$2; shift 2 ;;
    --profile=*) cli_profile=${1#--profile=}; shift ;;
    --gpu)
      [[ $# -ge 2 && "$2" != -* ]] || { echo "serve.sh: --gpu needs a comma-separated GPU list" >&2; exit 2; }
      cli_gpu=$2; shift 2 ;;
    --gpu=*) cli_gpu=${1#--gpu=}; shift ;;
    --port)
      [[ $# -ge 2 && "$2" != -* ]] || { echo "serve.sh: --port needs a port number" >&2; exit 2; }
      cli_port=$2; shift 2 ;;
    --port=*) cli_port=${1#--port=}; shift ;;
    --host)
      [[ $# -ge 2 && "$2" != -* ]] || { echo "serve.sh: --host needs a host address" >&2; exit 2; }
      cli_host=$2; shift 2 ;;
    --host=*) cli_host=${1#--host=}; shift ;;
    *) passthrough+=("$1"); shift ;;
  esac
done
set -- ${passthrough[@]+"${passthrough[@]}"}

# Capture explicit caller environment overrides before sourcing any config file
# so precedence is always: profile defaults -> config file -> caller env -> core CLI flags.
_caller_keys=(
  PROFILE GPU_DEVICES HOST PORT SERVED_NAME MAX_CONTEXT
  VRAM_RESERVE_MIB GPU_PREFLIGHT GPU_BUSY_ABORT_MIB
  VISION_MODE VISION_CUDA_DEVICE VISION_MAX_TOKENS VISION_THREADS VISION_BIN VISION_LIBRARY_PATH VISION_VRAM_RESERVE_MIB
  RUNTIME_DIR CPU_NUMA_POLICY
  MODEL_ROOT TARGET_MODEL PLE_GGUF MMPROJ PACK_DIR DRAFT_PACK MTP_DIR
  PERSISTENT_CACHE_DIR PERSISTENT_CACHE_GIB PERSISTENT_CACHE_MIN_TOKENS
  PYTHON_BIN CUDA_TOOLKIT SERVER_BIN ENGINE_LIBRARY_PATH STRATA_SOURCE_DIR UPSTREAM_MANIFEST
  REPLICA_HOST_CORES
)
declare -A _caller_env=()
for _k in "${_caller_keys[@]}"; do
  if [[ -n "${!_k+x}" ]]; then
    _caller_env["$_k"]="${!_k}"
  fi
done
while IFS= read -r _k; do
  [[ -n "$_k" ]] && _caller_env["$_k"]="${!_k}"
done < <(compgen -e STRATA_ || true)

_cfg_path=""
if [[ -n "${CONFIG_FILE:-}" ]]; then
  if [[ -f "$CONFIG_FILE" ]]; then
    _cfg_path="$CONFIG_FILE"
  elif [[ "$CONFIG_FILE" != */* && -f "${ROUTE_DIR}/${CONFIG_FILE}" ]]; then
    _cfg_path="${ROUTE_DIR}/${CONFIG_FILE}"
  fi
elif [[ -f "${ROUTE_DIR}/config.env" ]]; then
  _cfg_path="${ROUTE_DIR}/config.env"
fi

if [[ -n "$_cfg_path" ]]; then
  set -a
  source "$_cfg_path"
  set +a
fi

# Re-apply explicit caller environment overrides.
for _k in "${!_caller_env[@]}"; do
  printf -v "$_k" '%s' "${_caller_env[$_k]}"
  export "$_k"
done

# CLI flags always override config files and environment variables.
[[ -z "$cli_vision" ]] || VISION_MODE=$cli_vision
[[ -z "$cli_profile" ]] || PROFILE=$cli_profile
[[ -z "$cli_gpu" ]] || GPU_DEVICES=$cli_gpu
[[ -z "$cli_port" ]] || PORT=$cli_port
[[ -z "$cli_host" ]] || HOST=$cli_host

case "${VISION_MODE:-}" in
  ""|off|cpu|gpu) ;;
  *) echo "serve.sh: VISION_MODE must be off, cpu or gpu (got '${VISION_MODE}')" >&2; exit 2 ;;
esac

# Optional per-route upstream manifest override when not explicitly overridden by caller.
if [[ -z "${UPSTREAM_MANIFEST:-}" && -f "${ROUTE_DIR}/upstream.json" ]]; then
  export UPSTREAM_MANIFEST="${ROUTE_DIR}/upstream.json"
fi

PROFILE=${PROFILE:-"${ROUTE_DEFAULT_PROFILE}"}
GPU_DEVICES=${GPU_DEVICES:-"${ROUTE_DEFAULT_GPUS}"}
RUNTIME_DIR=${RUNTIME_DIR:-"${ROOT}/runtime/routes/${ROUTE_ID}"}
case "$RUNTIME_DIR" in
  /*) ;;
  *) RUNTIME_DIR="${ROOT}/${RUNTIME_DIR}" ;;
esac

export ROUTE_DIR ROUTE_ID PROFILE GPU_DEVICES RUNTIME_DIR
[[ -z "${VISION_MODE:-}" ]] || export VISION_MODE
[[ -z "${HOST:-}" ]] || export HOST
[[ -z "${PORT:-}" ]] || export PORT
[[ -z "${CPU_NUMA_POLICY:-}" ]] || export CPU_NUMA_POLICY
[[ -z "${SERVED_NAME:-}" ]] || export SERVED_NAME
[[ -z "${MAX_CONTEXT:-}" ]] || export MAX_CONTEXT
[[ -z "${VRAM_RESERVE_MIB:-}" ]] || export VRAM_RESERVE_MIB
[[ -z "${GPU_PREFLIGHT:-}" ]] || export GPU_PREFLIGHT
[[ -z "${GPU_BUSY_ABORT_MIB:-}" ]] || export GPU_BUSY_ABORT_MIB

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

if [[ "${1:-}" == --print-config ]]; then
  exec "$PYTHON_BIN" "${ROOT}/engines/strata/render_config.py"
fi

mkdir -p "$RUNTIME_DIR"
resolved="${RUNTIME_DIR}/resolved.json"
"$PYTHON_BIN" "${ROOT}/engines/strata/render_config.py" --check > "${resolved}.tmp"
mv -- "${resolved}.tmp" "$resolved"
_engine_lib_path=${ENGINE_LIBRARY_PATH:-}
if [[ -z "$_engine_lib_path" ]]; then
  _engine_lib_path=$("$PYTHON_BIN" -c 'import json, os, sys; cfg = json.load(open(sys.argv[1])); print(cfg.get("env", {}).get("LD_LIBRARY_PATH") or os.path.dirname(cfg["exe"]))' "$resolved")
fi
case "$_engine_lib_path" in
  /*|*:* ) ;;
  *) _engine_lib_path="${ROOT}/${_engine_lib_path}" ;;
esac
export LD_LIBRARY_PATH="${_engine_lib_path}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
SOURCE=$("$PYTHON_BIN" "${ROOT}/tools/source_config.py" --engine strata --terminal)
cd -- "$SOURCE"
exec "$PYTHON_BIN" -m serve.server --engine strata --config "$resolved" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-3893}" --offline --no-fit-max-tokens "$@"
