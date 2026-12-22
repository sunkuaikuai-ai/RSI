#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P)
out=${1:?supply a new log directory inside this delivery directory}
case "$out" in ''|*/*|.|..) exit 2;; esac
mkdir "$d/$out"
run() {
    local name=$1
    shift
    local rc=0
    "$d/run_card.sh" "$@" > "$d/$out/$name.log" 2>&1 || rc=$?
    echo "$name $rc" | tee -a "$d/$out/exit_codes.tsv"
    return "$rc"
}
failed=0
if run mhc_build bash "$d/build_probe.sh" mhc_prefetch_ticket &&
   run mhc_l1 env TRA136_MHC_KERNEL=mhc_prefetch_ticket python "$d/mhc_probe.py" &&
   run mhc_checkpoint_l1 env STAGE2_VARIANT=columns_exact TRA136_MHC_KERNEL=mhc_prefetch_ticket python "$d/checkpoint_l1.py"; then
    run mhc_cold env TRA136_MHC_KERNEL=mhc_prefetch_ticket python -S "$d/cold_graph.py" --candidate --checkpoint A || failed=1
else
    failed=1
fi
if run wo_checkpoint_l1 env TRA136_WO_KERNEL=wo_ticket python "$d/wo_checkpoint_l1.py"; then
    run wo_cold env TRA136_WO_KERNEL=wo_ticket python -S "$d/cold_graph.py" --candidate --checkpoint B || failed=1
else
    failed=1
fi
if [[ $failed == 0 ]]; then
    run nodes_final_candidates env HIP_GRAPH_ACCUMULATE_DISPATCH=0 TRA136_MHC_KERNEL=mhc_prefetch_ticket TRA136_WO_KERNEL=wo_ticket python "$d/graph_nodes.py" || failed=1
fi
exit "$failed"
