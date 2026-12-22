#!/usr/bin/env bash
set -eu
mode=$1
tag=$2
dir="$LANE/ext_cache/trace_$tag"
mkdir -p "$dir/data"
export EXTERNAL_HIPPROF=1
cd "$dir"
exec hipprof --hip-trace --trace-off --output-type 0 -d "$dir/data" -o "$dir/run" python3 -u "$DEV/chain.py" --uniform --m 24 --tag "$tag" --modes "$mode"
