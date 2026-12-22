#!/usr/bin/env bash
set -euo pipefail
dev=$(cd "$(dirname "$0")" && pwd -P)
lane=$(cd "$dev/../_lanes/TRA-136" && pwd -P)
container=vllm_033_1126_laibao
mkdir -p "$lane/ext_cache"/{tmp,home,xdg,triton}
args=(docker exec -w "$lane" -e HIP_VISIBLE_DEVICES=6 -e PYTHONDONTWRITEBYTECODE=1
  -e TORCH_EXTENSIONS_DIR="$lane/ext_cache" -e HCU_INT8_HIP_CACHE_DIR="$lane/int8_hip_cache"
  -e PYTHONPATH="$lane/py_overlay:$lane/adapter-das:$lane/vllm-hcu/adapter_extension/src:$lane/vllm-hcu"
  -e TRITON_CACHE_DIR="$lane/ext_cache/triton" -e HOME="$lane/ext_cache/home"
  -e XDG_CACHE_HOME="$lane/ext_cache/xdg" -e TMPDIR="$lane/ext_cache/tmp"
  -e PYTORCH_ROCM_ARCH=gfx938 -e PYTHONUNBUFFERED=1 -e MAX_JOBS=3 -e DEV="$dev" -e LANE="$lane"
  "$container")
exec 9>"$lane/ext_cache/card.lock"
flock 9
printf -v check '%q ' "${args[@]}" hy-smi
smi=$(ssh -o BatchMode=yes -o UpdateHostKeys=no -o StrictHostKeyChecking=yes nmz30 "$check")
awk '$1 == 6 {print; if ($7 ~ /^0([.]0+)?%$/) idle=1} END {exit !idle}' <<<"$smi"
printf -v cmd '%q ' "${args[@]}" timeout --kill-after=30s 1200 "$@"
ssh -o BatchMode=yes -o UpdateHostKeys=no -o StrictHostKeyChecking=yes nmz30 "$cmd"
