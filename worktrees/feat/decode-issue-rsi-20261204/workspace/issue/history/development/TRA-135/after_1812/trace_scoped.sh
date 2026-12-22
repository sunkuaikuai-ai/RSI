#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P)
dev=$(dirname "$d"); lane=$(realpath "$dev/../_lanes/TRA-135")
gemm=$1; router=$2; ipc=$3; mode=$4
log=$(mktemp -d "$d/trace_scoped_${gemm}_${router}_${ipc}_${mode}.XXXXXXXX")
echo "$log"
cache="$lane/ext_cache/$(basename "$log")"
mkdir "$cache"
python3 -B "$d/make_scoped_chain.py" "$dev/chain.py" "$cache/chain_scoped.py"
python3 -B "$d/make_trace_driver.py" "$cache/chain_scoped.py" "$cache/trace_chain.py" >"$log/source.log"
choice=IPC_VARIANT=accepted
if [[ $ipc == base ]]; then choice=IPC_BASE=1; fi
rc=0
"$dev/run.sh" --ipc-pair env "$choice" GEMM="$gemm" ROUTER="$router" EVICT_L2=1 \
    SCHEDULE="$mode" PROFILE_DIR="$cache" CHAIN_DRIVER="$cache/trace_chain.py" \
    bash "$dev/wave.sh" python3 -m torch.distributed.run --standalone --nproc-per-node=2 \
    --no-python bash "$d/scoped_env.sh" bash "$d/rank_trace.sh" >"$log/trace.log" 2>&1 || rc=$?
echo "$rc" >"$log/trace.rc"
ssh -o BatchMode=yes -o UpdateHostKeys=no nmz30 /opt/hyhal/bin/hy-smi | awk '$1==1 || $1==2' >"$log/release"
[[ $rc == 0 ]] || exit "$rc"
for rank in 0 1; do
    gzip -c "$cache/rank$rank/run.json" >"$log/rank$rank.json.gz"
    python3 -B "$dev/trace_metrics.py" "$cache/rank$rank/run.json" >"$log/rank$rank.metrics"
done
