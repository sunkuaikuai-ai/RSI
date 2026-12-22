#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P)
lane=$(realpath "$d/../_lanes/TRA-135")
for tag in accepted2 base2 base3 accepted3; do
 v=(env IPC_VARIANT=accepted)
 mode=after_router
 if [[ $tag == base* ]]; then v=(env ADAPTER_BASE=1 IPC_BASE=1); mode=aux; fi
 "$d/run.sh" "${v[@]}" bash "$d/wave.sh" bash "$d/trace.sh" "$mode" "trace_$tag" >"$d/trace_${tag}.log" 2>&1
 f="$lane/ext_cache/trace_trace_$tag/run.json"
 python3 "$d/trace_metrics.py" "$f" > "$d/trace_${tag}_timeline.log"
 gzip -c "$f" > "$d/trace_${tag}_hipprof.json.gz"
done
