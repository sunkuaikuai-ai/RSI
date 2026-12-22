#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P)
lane=$(realpath "$d/../_lanes/TRA-135")
logs=$(mktemp -d "$d/recovery.XXXXXXXX")
echo "$logs"
oracle=$(mktemp -d "$lane/build_deepep/solo_oracle.XXXXXXXX")
run() {
    local name=$1 rc=0
    shift
    "$d/run.sh" "$@" >"$logs/$name.log" 2>&1 || rc=$?
    echo "$name $rc" >>"$logs/status.log"
    return "$rc"
}
for v in base accepted; do
    mode=after_router
    select=(IPC_VARIANT=accepted)
    save=()
    if [[ $v == base ]]; then
        mode=aux
        select=(ADAPTER_BASE=1 IPC_BASE=1)
        save=(--save)
    fi
    for op in chain chain160 bench_ab bench_ipc; do
        program=$op
        args=()
        case $op in
            chain*) program=chain; args=(--uniform --modes "$mode" --timing-only)
                    if [[ $op == chain160 ]]; then args+=(--layers 160 --m 24); fi ;;
            bench_ipc) args=("${save[@]}");;
        esac
        run "${v}_$op" env "${select[@]}" EVICT_L2=1 IPC_ROTATION=40 IPC_ORACLE_DIR="$oracle" \
            bash "$d/wave.sh" python3 -u "$d/$program.py" "${args[@]}"
    done
done
run base_routes env IPC_BASE=1 IPC_ORACLE_DIR="$oracle" bash "$d/wave.sh" python3 -u "$d/l1_ipc_routes.py" --save
for script in l1_tail l1_router l1_ipc_routes validate_overlap_entry; do
    run "$script" env IPC_VARIANT=accepted IPC_ORACLE_DIR="$oracle" bash "$d/wave.sh" python3 -u "$d/$script.py"
done
for v in base accepted; do
    mode=after_router
    select=(IPC_VARIANT=accepted)
    if [[ $v == base ]]; then mode=aux; select=(ADAPTER_BASE=1 IPC_BASE=1); fi
    tag="$(basename "$logs")_$v"
    run "${v}_hipprof" env "${select[@]}" EVICT_L2=1 bash "$d/wave.sh" bash "$d/trace.sh" "$mode" "$tag"
    path="$lane/ext_cache/trace_$tag/run.json"
    python3 -B "$d/trace_metrics.py" "$path" >"$logs/${v}_timeline.log"
    gzip -c "$path" >"$logs/${v}_hipprof.json.gz"
done
run vector_l1 env ADAPTER_BASE=1 PACK_FUSED=9 bash "$d/wave.sh" python3 -u "$d/l1_fusion.py"
run vector_ticket_ab env PACK_FUSED=9 bash "$d/wave.sh" python3 -u "$d/bench_ab.py" --fused
