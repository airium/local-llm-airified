#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
CUDA_TOOLKIT=${CUDA_TOOLKIT:-/usr/local/cuda-13.4}
BUILD_JOBS=${BUILD_JOBS:-16}
VISION_BUILD_JOBS=${VISION_BUILD_JOBS:-8}
# Extra engine CMake options, whitespace-separated (e.g. CMAKE_EXTRA_ARGS="-DSTRATA_KEEP_SYMBOLS=ON"); empty by default.
read -r -a cmake_extra <<< "${CMAKE_EXTRA_ARGS:-}"
export UPSTREAM_MANIFEST=${UPSTREAM_MANIFEST:-"${ROOT}/engines/strata/upstream.json"}
GEOMETRY=${STRATA_GEOMETRY:-flash_next}
CUSTOM_BUILD_DIR=${BUILD_DIR:-}
VISION_BUILD_DIR=${VISION_BUILD_DIR:-"${ROOT}/build/strata/vision-sm75"}
build_engine=1
build_vision=0
configure_extra=()
build_extra=()

while (($#)); do
  case "$1" in
    --rebuild) configure_extra=(--fresh); build_extra=(--clean-first); shift ;;
    --geometry)
      [[ $# -ge 2 && "$2" != -* ]] || { echo "engines/strata/build.sh: --geometry needs flash_next, q4_lite or all" >&2; exit 2; }
      GEOMETRY=$2; shift 2 ;;
    --geometry=*) GEOMETRY=${1#--geometry=}; shift ;;
    --vision) build_vision=1; shift ;;
    --vision-only) build_engine=0; build_vision=1; shift ;;
    -h|--help)
      printf 'Usage: bash engines/strata/build.sh [--geometry flash_next|q4_lite|all] [--vision|--vision-only] [--rebuild]\nBuild the pinned SM75 Strata engine(s) and/or vision reader.\n'
      exit 0 ;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
  esac
done

case "$GEOMETRY" in
  flash_next) geometries=(flash_next) ;;
  q4_lite)    geometries=(q4_lite) ;;
  all)        geometries=(flash_next q4_lite) ;;
  *) printf 'engines/strata/build.sh: --geometry must be flash_next, q4_lite or all (got %s)\n' "$GEOMETRY" >&2; exit 2 ;;
esac

if [[ "$build_engine" == 1 && -n "$CUSTOM_BUILD_DIR" && ${#geometries[@]} -gt 1 ]]; then
  printf 'engines/strata/build.sh: BUILD_DIR cannot be combined with --geometry all\n' >&2
  exit 2
fi

if [[ "$build_engine" == 1 ]]; then
  python3 "${ROOT}/tools/apply_patches.py" --engine strata
else
  python3 "${ROOT}/tools/apply_patches.py" --engine strata --check
fi

build_one() {
  local geom=$1
  local source
  source=$(python3 "${ROOT}/tools/source_config.py" --engine strata --cmake-dir)
  local bdir
  if [[ -n "$CUSTOM_BUILD_DIR" ]]; then
    bdir=$CUSTOM_BUILD_DIR
  elif [[ "$geom" == "flash_next" ]]; then
    bdir="${ROOT}/build/strata/sm75"
  else
    bdir="${ROOT}/build/strata/sm75-${geom//_/}"
  fi
  [[ "$bdir" == /* ]] || bdir="${ROOT}/${bdir}"
  local cfg_extra=("${configure_extra[@]}")
  local geometry_extra=()
  if [[ -f "${source}/cmake/strata_geometry.cmake" ]]; then
    geometry_extra=(-DSTRATA_GEOMETRY="${geom}")
  fi
  mkdir -p "$bdir"
  bdir=$(cd -- "$bdir" && pwd -P)
  if [[ -f "${bdir}/CMakeCache.txt" ]]; then
    local cached_source= cached_build= cached_geom=
    while IFS='=' read -r key value; do
      case "$key" in
        CMAKE_HOME_DIRECTORY:INTERNAL) cached_source=$value ;;
        CMAKE_CACHEFILE_DIR:INTERNAL) cached_build=$value ;;
        STRATA_GEOMETRY:STRING) cached_geom=$value ;;
      esac
    done < "${bdir}/CMakeCache.txt"
    if [[ "$cached_source" != "$source" || "$cached_build" != "$bdir" || ( -n "$cached_geom" && "$cached_geom" != "$geom" ) ]]; then
      printf 'Moved checkout/build or geometry change detected (%s); refreshing CMake configuration.\n' "$geom"
      cfg_extra=(--fresh)
    fi
  fi
  cmake "${cfg_extra[@]}" "${geometry_extra[@]}" -S "$source" -B "$bdir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
    -DCMAKE_CUDA_COMPILER="${CUDA_TOOLKIT}/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_TOOLKIT" \
    -DCMAKE_CUDA_ARCHITECTURES=75-real -DSTRATA_PORTABLE=ON \
    -DSTRATA_BUILD_TESTS=ON -DSTRATA_BUILD_CONVERSATION_TESTS=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON \
    "${cmake_extra[@]}"
  cmake --build "$bdir" "${build_extra[@]}" --parallel "$BUILD_JOBS" --target strata
  python3 "${ROOT}/engines/strata/build_manifest.py" --build-dir "$bdir"
}

build_vision_reader() {
  local terminal
  terminal=$(python3 "${ROOT}/tools/source_config.py" --engine strata --terminal)
  local source="${terminal}/tools/vision"
  local vdir=$VISION_BUILD_DIR
  [[ "$vdir" == /* ]] || vdir="${ROOT}/${vdir}"
  local vfresh=("${configure_extra[@]}")
  mkdir -p "$vdir"
  vdir=$(cd -- "$vdir" && pwd -P)
  if [[ -f "${vdir}/CMakeCache.txt" ]]; then
    while IFS='=' read -r key value; do
      case "$key" in
        CMAKE_HOME_DIRECTORY:INTERNAL) [[ "$value" == "$source" ]] || vfresh=(--fresh) ;;
        CMAKE_CACHEFILE_DIR:INTERNAL) [[ "$value" == "$vdir" ]] || vfresh=(--fresh) ;;
      esac
    done < "${vdir}/CMakeCache.txt"
  fi
  cmake "${vfresh[@]}" -S "$source" -B "$vdir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=ON -DSTRATA_VISION_CUDA=ON \
    -DCMAKE_CUDA_COMPILER="${CUDA_TOOLKIT}/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_TOOLKIT" \
    -DCMAKE_CUDA_ARCHITECTURES=75-real
  cmake --build "$vdir" "${build_extra[@]}" --parallel "$VISION_BUILD_JOBS" \
    --target strata-vision strata-vision-arch-test
  python3 "${ROOT}/engines/strata/vision_build_manifest.py" "$vdir"
}

if [[ "$build_engine" == 1 ]]; then
  for g in "${geometries[@]}"; do
    build_one "$g"
  done
fi

if [[ "$build_vision" == 1 ]]; then
  build_vision_reader
fi
