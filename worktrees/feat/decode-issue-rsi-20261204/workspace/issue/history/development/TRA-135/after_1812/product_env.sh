#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$LANE/bridge_1812/adapter-das:$LANE/bridge_1812/vllm-hcu/adapter_extension/src:$LANE/bridge_1812/vllm-hcu:$PYTHONPATH"
exec "$@"
