#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P)
lane=$(realpath "$d/../_lanes/TRA-135")
# New tags keep the interrupted runs and their logs intact.
run_one() {
    local name=$1
    shift
    if "$d/run.sh" "$@" >"$d/resume_1750_$name.log" 2>&1; then
        echo "$name PASS" >>"$d/resume_1750_status.log"
    else
        local rc=$?
        echo "$name FAIL $rc" >>"$d/resume_1750_status.log"
        return "$rc"
    fi
}
for job in routes ipc; do
   if [[ $job == routes ]]; then script=l1_ipc_routes; else script=bench_ipc; fi
   bash "$d/check_pair.sh" "resume_1750_${job}_accepted_2" env IPC_VARIANT=accepted IPC_ROTATION=40 bash "$d/wave.sh" python3 -m torch.distributed.run --standalone --nproc-per-node=2 "$d/$script.py"
done
for variant in base accepted; do
  mode=aux; v=(env ADAPTER_BASE=1 IPC_BASE=1)
  if [[ $variant == accepted ]]; then mode=after_router; v=(env IPC_VARIANT=accepted); fi
  run_one "${variant}_chain" "${v[@]}" EVICT_L2=1 bash "$d/wave.sh" python3 -u "$d/chain.py" --uniform --modes "$mode" --tag "resume_1750_$variant"
done
for job in bench_ab bench_ipc l1_ipc_routes; do
  run_one "accepted_$job" env IPC_VARIANT=accepted IPC_ROTATION=40 EVICT_L2=1 bash "$d/wave.sh" python3 -u "$d/$job.py"
done
for variant in base accepted; do
  mode=aux; v=(env ADAPTER_BASE=1 IPC_BASE=1)
  if [[ $variant == accepted ]]; then mode=after_router; v=(env IPC_VARIANT=accepted); fi
  tag="resume_1750_${variant}3"
  run_one "${variant}3_hipprof" "${v[@]}" bash "$d/wave.sh" bash "$d/trace.sh" "$mode" "$tag"
  path="$lane/ext_cache/trace_$tag/run.json"
  python3 "$d/trace_metrics.py" "$path" >"$d/${tag}_timeline.log"
  gzip -c "$path" >"$d/${tag}_hipprof.json.gz"
done
run_one vector_ticket_ab env PACK_FUSED=9 bash "$d/wave.sh" python3 -u "$d/bench_ab.py" --fused
