#!/usr/bin/env bash
set -euo pipefail
ROUTE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
ROOT=$(cd -- "${ROUTE_DIR}/../.." && pwd -P)
ROUTE_ID="qwen3.8fn-sm75-dp-1gpu-strata"
ROUTE_DEFAULT_PROFILE="q4km-int8kv-256k-dflash2-sm75-dp-1gpu-32k-hcnative-shared"
ROUTE_DEFAULT_GPUS="0,1,2,3"
source "${ROOT}/engines/strata/serve_route.sh"
