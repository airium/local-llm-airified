#!/usr/bin/env bash
# Shared llama.cpp route runner sourced by routes/<route>/serve.sh.
# Expected variables from caller script:
#   ROOT                  Repo root directory
#   ROUTE_DIR             This route's directory (routes/<route>)
#   ROUTE_ID              Route identifier (matches folder name)
#   ROUTE_DEFAULT_PROFILE Default profile stem in ROUTE_DIR/profiles/
#   ROUTE_DEFAULT_GPUS    Default GPU_DEVICES list for this route (e.g. "2,3")

set -euo pipefail

# Parse strictly core model-free wrapper flags before sourcing configs so CLI flags always win.
# Tuning and model selection (MAX_CONTEXT, PARALLEL, TARGET_MODEL, VISION_MODEL, DRAFT_MODEL, etc.)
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

# Expose REPO_ROOT for compatibility with llama-cpp-airified config.env expressions.
REPO_ROOT="$ROOT"

# Capture explicit caller environment overrides before sourcing any config file
# so precedence is always: profile defaults -> config file -> caller env -> core CLI flags.
_caller_keys=(
  PROFILE GPU_DEVICES HOST PORT SERVED_NAME MAX_CONTEXT CONTEXT PARALLEL KV_UNIFIED
  GPU_PREFLIGHT GPU_BUSY_ABORT_MIB
  BATCH UBATCH SPLIT_MODE TENSOR_SPLIT KV_TYPE_K KV_TYPE_V CPU_THREADS REASONING VERBOSITY
  DRAFT_ENABLED DRAFT_QUANT DRAFT_MODEL DRAFT_MODEL_SUBPATH DRAFT_TOKENS DRAFT_UBATCH DRAFT_DEVICE
  DRAFT_TYPE_K DRAFT_TYPE_V SPEC_TYPE TARGET_TENSOR_OVERRIDES DRAFT_TENSOR_OVERRIDES
  VISION_MODE VISION_DEVICE VISION_GPU VISION_MODEL IMAGE_MIN_TOKENS IMAGE_MAX_TOKENS
  PERSISTENT_CACHE KV_CACHE_DIR KV_CACHE_RAM_MIB KV_CACHE_MAX_MIB KV_CACHE_TARGET_MIB KV_CACHE_MIN_FREE_MIB KV_CACHE_MIN_TOKENS
  MODEL_ROOT TARGET_MODEL SERVER_BIN RUNTIME_DIR PYTHON_BIN NCCL_ROOT UPSTREAM_MANIFEST LLAMA_CPP_SOURCE_DIR
)
declare -A _caller_env=()
for _k in "${_caller_keys[@]}"; do
  if [[ -n "${!_k+x}" ]]; then
    _caller_env["$_k"]="${!_k}"
  fi
done
while IFS= read -r _k; do
  [[ -n "$_k" ]] && _caller_env["$_k"]="${!_k}"
done < <(compgen -e GGML_ LLAMA_ || true)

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

for _k in "${!_caller_env[@]}"; do
  printf -v "$_k" '%s' "${_caller_env[$_k]}"
  export "$_k"
done

[[ -z "$cli_vision" ]] || VISION_MODE=$cli_vision
[[ -z "$cli_profile" ]] || PROFILE=$cli_profile
[[ -z "$cli_gpu" ]] || GPU_DEVICES=$cli_gpu
[[ -z "$cli_port" ]] || PORT=$cli_port
[[ -z "$cli_host" ]] || HOST=$cli_host

case "${VISION_MODE:-}" in
  ""|off|cpu|gpu) ;;
  *) echo "serve.sh: VISION_MODE must be off, cpu or gpu (got '${VISION_MODE}')" >&2; exit 2 ;;
esac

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
[[ -z "${SERVED_NAME:-}" ]] || export SERVED_NAME
[[ -z "${MAX_CONTEXT:-}" ]] || export MAX_CONTEXT
[[ -z "${PARALLEL:-}" ]] || export PARALLEL
[[ -z "${KV_UNIFIED:-}" ]] || export KV_UNIFIED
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
  exec "$PYTHON_BIN" "${ROOT}/engines/llama-cpp/render_config.py"
fi

mkdir -p "$RUNTIME_DIR"
resolved="${RUNTIME_DIR}/resolved.json"
"$PYTHON_BIN" "${ROOT}/engines/llama-cpp/render_config.py" --check > "${resolved}.tmp"
mv -- "${resolved}.tmp" "$resolved"

exec "$PYTHON_BIN" - "$resolved" "$@" <<'PY'
import json, os, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
extra = sys.argv[2:]
env = os.environ.copy()
for k, v in cfg["environment"].items():
    if k == "LD_LIBRARY_PATH" and env.get("LD_LIBRARY_PATH"):
        env[k] = v + os.pathsep + env["LD_LIBRARY_PATH"]
    else:
        env[k] = str(v)
if cfg.get("kv_cache_dir"):
    os.makedirs(cfg["kv_cache_dir"], exist_ok=True)
cmd = list(cfg["command"]) + extra
os.execvpe(cmd[0], cmd, env)
PY
