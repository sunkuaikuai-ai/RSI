#!/usr/bin/env bash
set -eu -o pipefail
d=$(cd "$(dirname "$0")" && pwd -P)
lane=$(realpath "$d/../_lanes/TRA-135")
op=${1:-ipc}
case $op in ipc|chain|routes) ;; *) exit 2 ;; esac
oracle=$(mktemp -d "$lane/build_deepep/pair_oracle.XXXXXXXX")
logs=$(mktemp -d "$d/pair_${op}.XXXXXXXX")
echo "$logs"
for variant in base accepted; do
    flags=()
    selection=(IPC_VARIANT=accepted)
    mode=after_router
    program=bench_ipc
    if [[ $variant == base ]]; then
        flags=(--save)
        selection=(IPC_BASE=1 ADAPTER_BASE=1)
        mode=aux
    fi
    if [[ $op == chain ]]; then
        program=chain
        flags=(--uniform --modes "$mode" --timing-only)
    elif [[ $op == routes ]]; then
        program=l1_ipc_routes
    fi
    rc=0
    "$d/run.sh" --ipc-pair env "${selection[@]}" IPC_ORACLE_DIR="$oracle" \
        IPC_ROTATION=40 EVICT_L2=1 bash "$d/wave.sh" \
        python3 -m torch.distributed.run --standalone --nproc-per-node=2 \
        "$d/$program.py" "${flags[@]}" >"$logs/$variant.log" 2>&1 || rc=$?
    echo "$variant $rc" >>"$logs/status.log"
    ssh -o BatchMode=yes -o UpdateHostKeys=no nmz30 /opt/hyhal/bin/hy-smi |
        awk '$1==1 || $1==2' >"$logs/${variant}_after.log"
    [[ $rc == 0 ]] || exit "$rc"
done
