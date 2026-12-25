#!/usr/bin/env bash
set -euo pipefail
ROUTE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
ROOT=$(cd -- "${ROUTE_DIR}/../.." && pwd -P)
ROUTE_ID="muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp"
ROUTE_DEFAULT_PROFILE="tp-q8kv-262144-q8draft-sharedhead-gpuvision-u1024"
ROUTE_DEFAULT_GPUS="2,3"
source "${ROOT}/engines/llama-cpp/serve_route.sh"
