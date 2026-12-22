#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
root=$(cd "$here/../../../../../../.." && pwd)
source "$root/test/issues/bw1000-prefill-20261219/overlay.sh"
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0} PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 ROCBLAS_TENSILE_LIBPATH=/opt/dtk/lib/rocblas/library_gpu5
temp=$(mktemp -d)
trap 'rm -rf -- "$temp"' EXIT
mkdir "$temp"/{bridge,tl}
export HCU_ADAPTER_HOST=vllm VLLM_PLUGINS='' HCU_VLLM_MHC_IMPL=aiter
export VLLM_HCU_USE_AITER_TILELANG_MHC=${1:-1}
out=${2:-$here}
mkdir -p "$out"
if [[ $VLLM_HCU_USE_AITER_TILELANG_MHC = 1 ]]; then
    rsi_overlay 179-fix "$temp/tl"
    export TILELANG_CACHE_DIR=$temp/cache
fi
rsi_overlay 181-on "$temp/bridge"
export PYTHONPATH="$PYTHONPATH:$root/opt-aiopt1086-1202/worktrees_rsi/base/kernels/deepgemm/op_test"
rc=0
for mode in 1 0 default; do
    if [[ $mode = default ]]; then unset HCU_VLLM_MHC_MEGA; else export HCU_VLLM_MHC_MEGA=$mode; fi
    log="$out/bridge-$mode.log"
    python3 -Bu check_bridge.py >"$log" 2>&1 || { tail -8 "$log"; rc=1; }
    tail -2 "$log" | cut -c1-160
done
exit "$rc"
