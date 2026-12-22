#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$LANE/scoped_1812/adapter-das:$LANE/scoped_1812/vllm-hcu/adapter_extension/src:$LANE/scoped_1812/vllm-hcu:$PYTHONPATH"
exec "$@"
