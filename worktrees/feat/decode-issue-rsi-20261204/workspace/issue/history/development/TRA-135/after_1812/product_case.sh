#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P); dev=$(dirname "$d")
lane=$(realpath "$dev/../_lanes/TRA-135")
log=$1; world=$2; flavor=$3; shift 3
case $flavor in
  base) envcmd=(bash "$d/base_env.sh"); driver="$dev/chain.py"; ipc=IPC_BASE=1; mode=aux;;
  checkpoint) envcmd=(bash "$d/checkpoint_env.sh"); driver="$dev/chain.py"; ipc=IPC_VARIANT=accepted; mode=after_router;;
  candidate) envcmd=(bash "$d/product_env.sh"); driver="$lane/ext_cache/chain_1812_scoped.py"; ipc=IPC_VARIANT=accepted; mode=after_router;;
esac
args=(); cmd=(python3 -u)
if [[ $world == 2 ]]; then args=(--ipc-pair); cmd=(python3 -m torch.distributed.run --standalone --nproc-per-node=2); fi
set -C
rc=0
"$dev/run.sh" "${args[@]}" env "$ipc" EVICT_L2=1 CHAIN_DRIVER="$driver" "${envcmd[@]}" bash "$dev/wave.sh" \
    "${cmd[@]}" "$d/product_probe.py" --uniform --timing-only --modes "$mode" "$@" >"$log.log" 2>&1 || rc=$?
echo "$rc" >"$log.rc"
if [[ $world == 2 ]]; then ssh -n -o BatchMode=yes -o UpdateHostKeys=no nmz30 /opt/hyhal/bin/hy-smi |awk '$1==1 || $1==2' >"$log.release"; fi
exit "$rc"
