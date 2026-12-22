#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P)
for variant in base accepted; do
 v=(env IPC_VARIANT="$variant" IPC_ROTATION=40 EVICT_L2=1)
 flag=()
 mode=after_router
 if [[ $variant == base ]]; then v=(env IPC_BASE=1 ADAPTER_BASE=1 IPC_ROTATION=40 EVICT_L2=1); flag=(--save); mode=aux; fi
 for op in bench_ab bench_ipc chain; do
   extra=()
   if [[ $op == bench_ipc ]]; then extra=("${flag[@]}"); elif [[ $op == chain ]]; then extra=(--uniform --modes "$mode" --tag "cold_$variant"); fi
   "$d/run.sh" "${v[@]}" bash "$d/wave.sh" python3 -u "$d/$op.py" "${extra[@]}" >"$d/scrub_${variant}_${op}.log" 2>&1
 done
done
