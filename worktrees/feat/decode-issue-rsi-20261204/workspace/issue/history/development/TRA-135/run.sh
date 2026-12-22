#!/usr/bin/env bash
set -euo pipefail
dev=$(cd "$(dirname "$0")" && pwd -P)
lane=$(realpath "$dev/../_lanes/TRA-135")
exec 8>"$lane/ext_cache/runner.lock"
if [[ ${1:-} == --build-only ]]; then shift; else flock 8; fi
devices=1
if [[ ${1:-} == --ipc-pair ]]; then
  shift
  state=$(ssh -o BatchMode=yes -o UpdateHostKeys=no nmz30 /opt/hyhal/bin/hy-smi)
  echo "$state"
  awk '$1==1 || $1==2 {if ($6 != "0%" || $7+0 != 0) exit 1; n++} END {if(n!=2) exit 1}' <<< "$state"
  devices=1,2
fi
mkdir -p "$lane/ext_cache"/{tmp,xdg,triton,inductor}
args=(docker exec -w "$lane" -e HIP_VISIBLE_DEVICES="$devices" -e TORCH_EXTENSIONS_DIR="$lane/ext_cache" -e HCU_INT8_HIP_CACHE_DIR="$lane/int8_hip_cache" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH="$lane/py_overlay:$lane/adapter-das:$lane/vllm-hcu/adapter_extension/src:$lane/vllm-hcu" -e XDG_CACHE_HOME="$lane/ext_cache/xdg" -e TMPDIR="$lane/ext_cache/tmp" -e TRITON_CACHE_DIR="$lane/ext_cache/triton" -e TORCHINDUCTOR_CACHE_DIR="$lane/ext_cache/inductor" -e CUDA_CACHE_PATH="$lane/ext_cache/driver" -e MPLCONFIGDIR="$lane/ext_cache/mpl" -e LANE="$lane" -e DEV="$dev" vllm_033_1126_laibao timeout -k 15 1200 "$@")
printf -v cmd '%q ' "${args[@]}"
ssh -o BatchMode=yes -o UpdateHostKeys=no nmz30 "$cmd"
