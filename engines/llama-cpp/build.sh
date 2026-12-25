#!/usr/bin/env bash
set -euo pipefail

configure_extra=()
build_extra=()
while (($#)); do
  case "$1" in
    --rebuild)
      configure_extra=(--fresh)
      build_extra=(--clean-first)
      shift
      ;;
    -h|--help)
      printf 'Usage: bash engines/llama-cpp/build.sh [--rebuild]\n\nBuild the pinned SM75 llama.cpp binaries incrementally; refresh stale CMake paths automatically.\n  --rebuild  Reset CMake configuration and rebuild all targets from scratch.\n'
      exit 0
      ;;
    *) printf 'Unknown argument: %s (see --help)\n' "$1" >&2; exit 2 ;;
  esac
done

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
export UPSTREAM_MANIFEST=${UPSTREAM_MANIFEST:-"${ROOT}/engines/llama-cpp/upstream.json"}
CUDA_TOOLKIT=${CUDA_TOOLKIT:-/usr/local/cuda}
BUILD_JOBS=${BUILD_JOBS:-16}
FA_QUANTS=${GGML_CUDA_FA_QUANTS:-"q8_0-q8_0;f16-f16"}
read -r -a cmake_extra <<< "${CMAKE_EXTRA_ARGS:-}"
extra=()

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "${ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${ROOT}/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

if [[ -z "${BUILD_DIR:-}" ]]; then
  BUILD_DIR=$("$PYTHON_BIN" - "$UPSTREAM_MANIFEST" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
default = "build/llama-cpp/sm75-q8-persist"
if p.is_file():
    data = json.loads(p.read_text(encoding="utf-8"))
    default = (data.get("build") or {}).get("default_build_dir") or default
print(default)
PY
)
fi

"$PYTHON_BIN" "${ROOT}/tools/apply_patches.py" --engine llama-cpp
SOURCE_DIR=$("$PYTHON_BIN" "${ROOT}/tools/source_config.py" --engine llama-cpp)
[[ "$BUILD_DIR" == /* ]] || BUILD_DIR="${ROOT}/${BUILD_DIR}"
mkdir -p -- "${BUILD_DIR}"
BUILD_DIR=$(cd -- "${BUILD_DIR}" && pwd -P)

# CMake stores absolute source/build paths; moved checkouts need a fresh cache,
# not merely a clean compile. Leave unchanged checkouts incremental.
if [[ -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
  cached_source=
  cached_build=
  while IFS='=' read -r key value; do
    case "${key}" in
      CMAKE_HOME_DIRECTORY:INTERNAL) cached_source=${value} ;;
      CMAKE_CACHEFILE_DIR:INTERNAL) cached_build=${value} ;;
    esac
  done < "${BUILD_DIR}/CMakeCache.txt"
  if [[ "${cached_source}" != "${SOURCE_DIR}" || "${cached_build}" != "${BUILD_DIR}" ]]; then
    printf 'Stale CMake paths detected; refreshing configuration for this checkout.\n'
    configure_extra=(--fresh)
  fi
fi

# Auto-detect NCCL from repo .venv wheel when NCCL_ROOT is not set explicitly.
if [[ -z "${NCCL_ROOT:-}" ]]; then
  NCCL_ROOT=$("$PYTHON_BIN" -c 'import nvidia.nccl; print(next(iter(nvidia.nccl.__path__)))' 2>/dev/null || true)
fi
if [[ -n "${NCCL_ROOT:-}" ]]; then
  extra+=("-DNCCL_INCLUDE_DIR=${NCCL_ROOT}/include" "-DNCCL_LIBRARY=${NCCL_ROOT}/lib/libnccl.so.2")
fi

cmake "${configure_extra[@]}" -S "${SOURCE_DIR}" -B "${BUILD_DIR}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="${CUDA_TOOLKIT}/bin/nvcc" \
  -DCUDAToolkit_ROOT="${CUDA_TOOLKIT}" \
  -DCMAKE_CUDA_ARCHITECTURES=75-real \
  -DGGML_CUDA=ON \
  "-DGGML_CUDA_FA_QUANTS=${FA_QUANTS}" \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF \
  "${extra[@]}" "${cmake_extra[@]}"

cmake --build "${BUILD_DIR}" "${build_extra[@]}" --parallel "${BUILD_JOBS}" \
  --target llama-server llama-fit-params llama-quantize llama-bench

if [[ -f "${ROOT}/engines/llama-cpp/build_manifest.py" ]]; then
  "$PYTHON_BIN" "${ROOT}/engines/llama-cpp/build_manifest.py" --build-dir "${BUILD_DIR}"
fi
