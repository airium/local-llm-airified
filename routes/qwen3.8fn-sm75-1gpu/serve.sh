#!/usr/bin/env bash
set -euo pipefail
ROUTE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
ROOT=$(cd -- "${ROUTE_DIR}/../.." && pwd -P)
ROUTE_ID="qwen3.8fn-sm75-1gpu"
ROUTE_DEFAULT_PROFILE="q4km-int8kv-256k-dflash2-sm75-1gpu-32k-hcnative-persistent"
ROUTE_DEFAULT_GPUS="0"
ROUTE_EXPECTED_GPUS="1"
source "${ROOT}/tools/serve_route.sh"
