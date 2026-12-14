#!/usr/bin/env bash
# Shared single-instance route runner sourced by routes/<route>/serve.sh.
# Expected variables from caller script:
#   ROOT                  Repo root directory
#   ROUTE_DIR             This route's directory (routes/<route>)
#   ROUTE_ID              Route identifier (matches folder name)
#   ROUTE_DEFAULT_PROFILE Default profile stem in ROUTE_DIR/profiles/
#   ROUTE_DEFAULT_GPUS    Default GPU_DEVICES list for this route (e.g. "2,3" or "0")
#   ROUTE_EXPECTED_GPUS   Exact expected GPU count for validating inherited root config.env (optional)
#   ROUTE_MIN_GPUS        Minimum GPU count for variable-GPU DP routes (optional)
#   ROUTE_GPU_STEP        GPU count step/divisor for variable-GPU DP routes (default 1)

set -euo pipefail

# Parse wrapper flags before sourcing configs so CLI flags always win.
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

_gpu_list_count() {
  local raw="${1// /}"
  [[ -n "$raw" ]] || { echo 0; return; }
  local IFS=,
  local parts=()
  read -r -a parts <<< "$raw"
  echo "${#parts[@]}"
}

if [[ -n "${CONFIG_FILE:-}" ]]; then
  # Explicit CONFIG_FILE mode: load only that file (isolated experiments / tests).
  set -a
  [[ ! -f "$CONFIG_FILE" ]] || source "$CONFIG_FILE"
  set +a
else
  # Two-tier default mode: optional repo-root config.env -> optional route config.env,
  # while preserving explicit caller environment overrides.
  _caller_keys=(
    PROFILE GPU_DEVICES HOST PORT SERVED_NAME
    VISION_MODE VISION_CUDA_DEVICE VISION_MAX_TOKENS VISION_THREADS VISION_BIN VISION_LIBRARY_PATH
    RUNTIME_DIR CPU_NUMA_POLICY
    MODEL_ROOT TARGET_MODEL PLE_GGUF MMPROJ PACK_DIR DRAFT_PACK
    PERSISTENT_CACHE_DIR PERSISTENT_CACHE_GIB PERSISTENT_CACHE_MIN_TOKENS
    PYTHON_BIN CUDA_TOOLKIT SERVER_BIN ENGINE_LIBRARY_PATH STRATA_SOURCE_DIR UPSTREAM_MANIFEST
    STRATA_HOST_CORE STRATA_POOL_CORES REPLICA_HOST_CORES
  )
  declare -A _caller_env=()
  for _k in "${_caller_keys[@]}"; do
    if [[ -n "${!_k+x}" ]]; then
      _caller_env["$_k"]="${!_k}"
    fi
  done

  if [[ -f "${ROOT}/config.env" ]]; then
    set -a
    source "${ROOT}/config.env"
    set +a
    # Do not let a foreign route's PROFILE or mismatched GPU count from root config.env break this route.
    if [[ -n "${PROFILE:-}" && ! -f "${ROUTE_DIR}/profiles/${PROFILE}.json" ]]; then
      unset PROFILE
    fi
    if [[ -n "${GPU_DEVICES:-}" ]]; then
      _cnt=$(_gpu_list_count "$GPU_DEVICES")
      if [[ -n "${ROUTE_EXPECTED_GPUS:-}" && "$_cnt" != "$ROUTE_EXPECTED_GPUS" ]]; then
        unset GPU_DEVICES
      elif [[ -n "${ROUTE_MIN_GPUS:-}" ]]; then
        _step=${ROUTE_GPU_STEP:-1}
        if (( _cnt < ROUTE_MIN_GPUS || _cnt % _step != 0 )); then
          unset GPU_DEVICES
        fi
      fi
    fi
  fi

  if [[ -f "${ROUTE_DIR}/config.env" ]]; then
    set -a
    source "${ROUTE_DIR}/config.env"
    set +a
  fi

  # Re-apply explicit caller environment overrides.
  for _k in "${!_caller_env[@]}"; do
    printf -v "$_k" '%s' "${_caller_env[$_k]}"
    export "$_k"
  done
fi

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

export ROUTE_DIR ROUTE_ID PROFILE GPU_DEVICES RUNTIME_DIR
[[ -z "${VISION_MODE:-}" ]] || export VISION_MODE
[[ -z "${HOST:-}" ]] || export HOST
[[ -z "${PORT:-}" ]] || export PORT
[[ -z "${CPU_NUMA_POLICY:-}" ]] || export CPU_NUMA_POLICY
[[ -z "${SERVED_NAME:-}" ]] || export SERVED_NAME

PYTHON_BIN=${PYTHON_BIN:-python3}
case "$PYTHON_BIN" in
  /*) ;;
  */*) PYTHON_BIN="${ROOT}/${PYTHON_BIN}" ;;
  *) PYTHON_BIN=$(command -v "$PYTHON_BIN") ;;
esac

if [[ "${1:-}" == --print-config ]]; then
  exec "$PYTHON_BIN" "${ROOT}/tools/render_config.py"
fi

mkdir -p "$RUNTIME_DIR"
resolved="${RUNTIME_DIR}/resolved.json"
"$PYTHON_BIN" "${ROOT}/tools/render_config.py" --check > "${resolved}.tmp"
mv -- "${resolved}.tmp" "$resolved"
export LD_LIBRARY_PATH=${ENGINE_LIBRARY_PATH:-"${ROOT}/build/sm75"}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
SOURCE=$("$PYTHON_BIN" "${ROOT}/tools/source_config.py" --terminal)
cd -- "$SOURCE"
exec "$PYTHON_BIN" -m serve.server --engine strata --config "$resolved" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-3893}" --offline --no-fit-max-tokens "$@"
