#!/usr/bin/env bash
set -euo pipefail
dir="$LANE/ext_cache/$(basename "$PROFILE_DIR")/rank$LOCAL_RANK"
mkdir -p "$dir/data"
cd "$dir"
export EXTERNAL_HIPPROF=1 TRACE_PRODUCT=1
exec hipprof --hip-trace --trace-off --output-type 0 -d "$dir/data" -o "$dir/run" python3 -u "$DEV/after_1812/product_probe.py" --uniform --modes "$SCHEDULE"
