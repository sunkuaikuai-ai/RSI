#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P); dev=$(dirname "$d")
lane=$(realpath "$dev/../_lanes/TRA-135")
flavor=$1
mode=after_router; envcmd=(); ipc=IPC_VARIANT=accepted; source=plain
case $flavor in
  candidate) envcmd=(bash "$d/product_env.sh"); source=scoped;;
  base) envcmd=(bash "$d/base_env.sh"); ipc=IPC_BASE=1; mode=aux;;
  checkpoint) envcmd=(bash "$d/checkpoint_env.sh");;
  *) exit 2;;
esac
out=$(mktemp -d "$d/product_trace_$flavor.XXXXXXXX"); echo "$out"
cache="$lane/ext_cache/$(basename "$out")"
mkdir "$cache"
python3 -B "$d/make_trace_driver.py" "$lane/ext_cache/chain_1812_warm_$source.py" "$cache/trace_chain.py" >"$out/source.log"
rc=0
"$dev/run.sh" --ipc-pair env "$ipc" EVICT_L2=1 SCHEDULE="$mode" PROFILE_DIR="$cache" CHAIN_DRIVER="$cache/trace_chain.py" \
    "${envcmd[@]}" bash "$dev/wave.sh" python3 -m torch.distributed.run --standalone --nproc-per-node=2 \
    --no-python bash "$d/product_rank_trace.sh" >"$out/trace.log" 2>&1 || rc=$?
echo "$rc" >"$out/launcher.rc"
ssh -n -o BatchMode=yes -o UpdateHostKeys=no nmz30 /opt/hyhal/bin/hy-smi | awk '$1==1 || $1==2' >"$out/release"
[[ $rc == 0 ]] || exit "$rc"
if grep -qE 'Traceback|AssertionError|ChildFailedError' "$out/trace.log"; then exit 1; fi
for rank in 0 1; do
  grep -q "outputs_sha256_rank $rank 48 " "$out/trace.log"
  path="$cache/rank$rank/run.json"; test -s "$path"
  python3 -B "$dev/trace_metrics.py" "$path" >"$out/rank$rank.metrics"
  gzip -c "$path" >"$out/rank$rank.json.gz"
done
python3 -B "$d/summarize_trace.py" "$out"/rank?.json.gz >"$out/components.log"
echo 0 >"$out/evidence.rc"
