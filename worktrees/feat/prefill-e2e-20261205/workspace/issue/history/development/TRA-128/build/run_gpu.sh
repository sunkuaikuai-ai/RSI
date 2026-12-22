#!/usr/bin/env bash
set -eu
out=$(cd "$(dirname "$0")/.." && pwd -P)
lane=$(cd "$out/../_lanes_20261210_batch2/TRA-128" && pwd -P)
log=$1
shift
# Check on the host immediately before docker exec. Preserve the remote exit code.
ssh -o BatchMode=yes nmz30 bash -s -- "$out" "$lane" "$@" >"$out/$log" 2>&1 <<'REMOTE'
set -eu
out=$1
lane=$2
shift 2
date -Is
report=$(/opt/hyhal/bin/hy-smi --showpids)
echo "$report"
[[ "$report" == *'PIDs for KFD processes:'* && "$report" == *'End of SMI Log'* ]] || { echo 'unrecognized host report'; exit 3; }
if echo "$report" | grep -E 'HCU Index:.*[^0-9]1([^0-9]|$)' >/dev/null; then echo 'BLOCKED: HCU Index 1 occupied'; exit 4; fi
docker exec -e HIP_VISIBLE_DEVICES=1 -e TORCH_EXTENSIONS_DIR="$out/torch_ext" -e TRITON_CACHE_DIR="$out/build/triton" -e TMPDIR="$out/build/tmp" -e XDG_CACHE_HOME="$out/build/cache" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH="$lane/adapter-das" -w "$out" vllm_033_1126_laibao timeout 1800 python -u "$@"
REMOTE
