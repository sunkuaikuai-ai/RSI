#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$LANE/checkpoint_1812/adapter-das:$LANE/checkpoint_1812/vllm-hcu/adapter_extension/src:$LANE/checkpoint_1812/vllm-hcu:$PYTHONPATH"
exec "$@"
