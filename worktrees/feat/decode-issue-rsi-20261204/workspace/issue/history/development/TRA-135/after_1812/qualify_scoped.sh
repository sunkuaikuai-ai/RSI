#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P)
dev=$(dirname "$d")
out=$(mktemp -d "$d/qualification_scoped.XXXXXXXX"); echo "$out"
run() {
    local tag=$1 world=$2 rc=0
    shift 2
    local cmd=(python3 -u) args=()
    if [[ $world == 2 ]]; then
        args=(--ipc-pair); cmd=(python3 -m torch.distributed.run --standalone --nproc-per-node=2)
    fi
    "$dev/run.sh" "${args[@]}" env GEMM=new ROUTER=new IPC_VARIANT=accepted EVICT_L2=1 \
        env CHAIN_DRIVER="$(realpath "$dev/../_lanes/TRA-135")/ext_cache/chain_1812_scoped.py" bash "$d/scoped_env.sh" bash "$dev/wave.sh" "${cmd[@]}" "$@" >"$out/$tag.log" 2>&1 || rc=$?
    echo "$rc" >"$out/$tag.rc"
    if [[ $world == 2 ]]; then ssh -n -o BatchMode=yes -o UpdateHostKeys=no nmz30 /opt/hyhal/bin/hy-smi | awk '$1==1 || $1==2' >"$out/$tag.release"; fi
    return "$rc"
}
run tail 1 "$dev/l1_tail.py"
run pair 2 "$d/probe.py" --uniform --timing-only --modes after_router
run solo 1 "$d/probe.py" --uniform --timing-only --modes after_router
run shared 1 "$dev/bench_ab.py"
run pair_repeat 2 "$d/probe.py" --uniform --timing-only --modes after_router
run solo160 1 "$d/probe.py" --uniform --timing-only --layers 160 --m 24 48 --modes after_router
run entry 1 "$dev/validate_overlap_entry.py"
