#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P)
dev=$(dirname "$d")
log=$1; world=$2; gemm=$3; router=$4; ipc=$5; mode=$6; shift 6
mkdir -p "$(dirname "$log")"
set -C
exec 4>"$log.log"
args=(); launcher=(python3 -u)
if [[ $world == 2 ]]; then
    args=(--ipc-pair)
    launcher=(python3 -m torch.distributed.run --standalone --nproc-per-node=2)
fi
grid=()
choice=IPC_VARIANT=accepted
if [[ $ipc == base ]]; then choice=IPC_BASE=1; fi
if [[ $ipc =~ ^grid(32|48|64)x(32|48|64)$ ]]; then
    choice=IPC_VARIANT=grid_1812
    grid=(TRA135_DISPATCH_BLOCKS="${BASH_REMATCH[1]}" TRA135_COMBINE_BLOCKS="${BASH_REMATCH[2]}")
fi
rc=0
"$dev/run.sh" "${args[@]}" env "$choice" "${grid[@]}" GEMM="$gemm" ROUTER="$router" EVICT_L2=1 \
    bash "$dev/wave.sh" "${launcher[@]}" "$d/probe.py" --uniform --timing-only --modes "$mode" "$@" >&4 2>&1 || rc=$?
echo "$rc" >"$log.rc"
if [[ $world == 2 ]]; then
    ssh -o BatchMode=yes -o UpdateHostKeys=no nmz30 /opt/hyhal/bin/hy-smi | awk '$1==1 || $1==2' >"$log.release"
fi
exit "$rc"
