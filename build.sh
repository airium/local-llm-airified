#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)

ENGINE=""
ROUTE=""
GEOMETRY=""
BUILD_VISION=0
VISION_ONLY=0
REBUILD=0

while (($#)); do
  case "$1" in
    --engine)
      [[ $# -ge 2 && "$2" != -* ]] || { echo "build.sh: --engine needs strata, llama-cpp or all" >&2; exit 2; }
      ENGINE=$2; shift 2 ;;
    --engine=*) ENGINE=${1#--engine=}; shift ;;
    --route)
      [[ $# -ge 2 && "$2" != -* ]] || { echo "build.sh: --route needs a route ID" >&2; exit 2; }
      ROUTE=$2; shift 2 ;;
    --route=*) ROUTE=${1#--route=}; shift ;;
    --geometry)
      [[ $# -ge 2 && "$2" != -* ]] || { echo "build.sh: --geometry needs flash_next, q4_lite or all" >&2; exit 2; }
      GEOMETRY=$2; shift 2 ;;
    --geometry=*) GEOMETRY=${1#--geometry=}; shift ;;
    --vision) BUILD_VISION=1; shift ;;
    --vision-only) VISION_ONLY=1; shift ;;
    --rebuild) REBUILD=1; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: bash build.sh [OPTIONS]

Build pinned SM75 engine(s) for Local LLM Airified.

Options:
  --route <id>                        Build the exact engine/geometry required by a route
  --engine strata|llama-cpp|all       Select engine(s) to build (default: all present in vendor/)
  --geometry flash_next|q4_lite|all   Strata model geometry (implies --engine strata if --engine unset)
  --vision                            Also build Strata's standalone vision reader (strata-vision)
  --vision-only                       Build only Strata's standalone vision reader
  --rebuild                           Reset CMake configuration and rebuild targets from scratch
EOF
      exit 0 ;;
    *) printf 'Unknown argument: %s (see --help)\n' "$1" >&2; exit 2 ;;
  esac
done

if [[ -n "$ROUTE" && -n "$ENGINE" ]]; then
  echo "build.sh: cannot combine --route with --engine" >&2
  exit 2
fi

PYTHON_BIN=${PYTHON_BIN:-python3}
if [[ "$PYTHON_BIN" == "python3" && -x "${ROOT}/.venv/bin/python" ]]; then
  PYTHON_BIN="${ROOT}/.venv/bin/python"
fi

if [[ -n "$ROUTE" ]]; then
  read -r ROUTE_ENGINE ROUTE_GEOMETRY ROUTE_MANIFEST < <("$PYTHON_BIN" - "$ROOT" "$ROUTE" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root / "tools"))
from route_registry import resolve_route
try:
    r = resolve_route(root, sys.argv[2])
except KeyError as exc:
    raise SystemExit(str(exc))
print(r["engine"], r.get("geometry", ""), r.get("custom_manifest") or "-")
PY
)
  ENGINE="$ROUTE_ENGINE"
  if [[ "$ENGINE" == "strata" && -z "$GEOMETRY" ]]; then
    GEOMETRY="$ROUTE_GEOMETRY"
  fi
  if [[ "$ROUTE_MANIFEST" != "-" && -z "${UPSTREAM_MANIFEST:-}" ]]; then
    export UPSTREAM_MANIFEST="$ROUTE_MANIFEST"
  fi
fi

if [[ -z "$ENGINE" ]]; then
  if [[ -n "$GEOMETRY" || "$BUILD_VISION" == 1 || "$VISION_ONLY" == 1 ]]; then
    ENGINE="strata"
  else
    ENGINE="all"
  fi
fi

run_strata() {
  local args=()
  [[ -z "$GEOMETRY" ]] || args+=(--geometry "$GEOMETRY")
  [[ "$BUILD_VISION" == 0 ]] || args+=(--vision)
  [[ "$VISION_ONLY" == 0 ]] || args+=(--vision-only)
  [[ "$REBUILD" == 0 ]] || args+=(--rebuild)
  bash "${ROOT}/engines/strata/build.sh" ${args[@]+"${args[@]}"}
}

run_llama_cpp() {
  local args=()
  [[ "$REBUILD" == 0 ]] || args+=(--rebuild)
  bash "${ROOT}/engines/llama-cpp/build.sh" ${args[@]+"${args[@]}"}
}

case "$ENGINE" in
  strata)
    run_strata
    ;;
  llama-cpp)
    run_llama_cpp
    ;;
  all)
    built_any=0
    if [[ -d "${ROOT}/vendor/strata" ]]; then
      built_any=1
      if [[ -z "$GEOMETRY" ]]; then
        GEOMETRY="all"
      fi
      run_strata
    fi
    if [[ -d "${ROOT}/vendor/llama.cpp" ]]; then
      built_any=1
      run_llama_cpp
    fi
    for rmanifest in "${ROOT}"/routes/*/upstream.json; do
      [[ -f "$rmanifest" ]] || continue
      rsrc=$("$PYTHON_BIN" "${ROOT}/tools/source_config.py" --manifest "$rmanifest" 2>/dev/null || true)
      if [[ -n "$rsrc" && -d "$rsrc" ]]; then
        built_any=1
        UPSTREAM_MANIFEST="$rmanifest" run_llama_cpp
      fi
    done
    if [[ "$built_any" == 0 ]]; then
      echo "build.sh: no vendor checkouts found under vendor/; run python3 tools/setup_sources.py first" >&2
      exit 1
    fi
    ;;
  *)
    printf 'build.sh: --engine must be strata, llama-cpp or all (got %s)\n' "$ENGINE" >&2
    exit 2
    ;;
esac
