#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$LANE/candidates_1812/adapter-das:$PYTHONPATH"
exec "$@"
