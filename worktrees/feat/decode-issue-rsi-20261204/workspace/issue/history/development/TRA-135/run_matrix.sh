#!/usr/bin/env bash
set -euo pipefail
# Run from the shared host workspace; the caller supplies a unique log prefix.
d=$(cd "$(dirname "$0")" && pwd -P)
tag=${1:?provide a run label}
for variant in base accepted; do
 mode=aux
 [[ $variant == accepted ]] && mode=after_router
 bash "$d/replay_chain.sh" "$variant" "$mode" "${tag}_${variant}" >"$d/${tag}_${variant}_chain.log" 2>&1
 bash "$d/replay_chain.sh" "$variant" "$mode" "${tag}_${variant}_160" --layers 160 --m 24 >"$d/${tag}_${variant}_160.log" 2>&1
 v=(env IPC_VARIANT="$variant")
 [[ $variant == base ]] && v=(env ADAPTER_BASE=1 IPC_BASE=1)
 "$d/run.sh" "${v[@]}" bash "$d/wave.sh" bash "$d/trace.sh" "$mode" "${tag}_${variant}" >"$d/${tag}_${variant}_hipprof.log" 2>&1
 lane=$(realpath "$d/../_lanes/TRA-135")
 gzip -c "$lane/ext_cache/trace_${tag}_${variant}/run.json" >"$d/${tag}_${variant}_hipprof.json.gz"
 python3 "$d/trace_metrics.py" "$lane/ext_cache/trace_${tag}_${variant}/run.json" >"$d/${tag}_${variant}_timeline.log"
done
