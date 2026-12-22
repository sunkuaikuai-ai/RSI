#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P); dev=$(dirname "$d"); lane=$(realpath "$dev/../_lanes/TRA-135")
out=$(mktemp -d "$d/product_trace24.XXXXXXXX"); echo "$out"
for v in base candidate; do
 mode=aux; flavor=plain; envcmd=(bash "$d/base_env.sh"); ipc=IPC_BASE=1
 if [[ $v == candidate ]]; then mode=after_router; flavor=scoped; envcmd=(bash "$d/product_env.sh"); ipc=IPC_VARIANT=accepted; fi
 cache="$lane/ext_cache/$(basename "$out")/$v"; mkdir -p "$cache/data"
 rc=0
 "$dev/run.sh" env "$ipc" EXTERNAL_HIPPROF=1 TRACE_PRODUCT=1 EVICT_L2=1 CHAIN_DRIVER="$lane/ext_cache/chain_1812_warm_$flavor.py" \
     "${envcmd[@]}" bash "$dev/wave.sh" bash -c 'cd "$1" && exec hipprof --hip-trace --trace-off --output-type 0 -d "$1/data" -o "$1/run" python3 -u "$2/product_probe.py" --uniform --m 24 --modes "$3"' _ "$cache" "$d" "$mode" >"$out/$v.log" 2>&1 || rc=$?
 [[ $rc == 0 ]] && ! grep -qE 'Traceback|AssertionError' "$out/$v.log" && grep -q "outputs_sha256 24 $mode" "$out/$v.log" || exit 1
 python3 -B "$dev/trace_metrics.py" "$cache/run.json" >"$out/$v.metrics"
 gzip -c "$cache/run.json" >"$out/$v.json.gz"
 echo 0 >"$out/$v.rc"
done
