#!/bin/bash
# Run from the shared workspace. Check the physical device immediately before docker exec.
set -eu
out=$(realpath "$(dirname "$0")/..")
ssh nmz30 bash -s -- "$out" <<'REMOTE'
set -eu
out=$1
pids=$(/opt/hyhal/bin/hy-smi --showpids)
printf '%s\n' "$pids"
if [[ "$pids" != *"KFD processes"* && "$pids" != *"No KFD"* ]]; then
  echo "HCU process list unavailable"; exit 4
fi
if echo "$pids" | grep -E 'HCU Index:' | grep -Eq '(^|[^0-9])3([^0-9]|$)'; then
  echo "BLOCKED: nmz30 physical GPU 3 occupied"; exit 3
fi
docker exec -e HIP_VISIBLE_DEVICES=3 -e TORCH_EXTENSIONS_DIR="$out/torch_ext" \
  -e TRITON_CACHE_DIR="$out/build/triton" -e XDG_CACHE_HOME="$out/build/cache" \
  -e TMPDIR="$out/build" -e PYTHONDONTWRITEBYTECODE=1 \
  vllm_033_1126_laibao bash -c '
set -eu
out=$1
export LD_LIBRARY_PATH="/public2/home/laibao/hyhal-lib-share:/opt/dtk/.hyhal/lib:/opt/dtk/.hyhal/lib64:/opt/dtk/.hyhal/rocm_smi/lib:/opt/dtk/.hyhal/hydm/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$out/../_lanes_20261210/TRA-126/vllm-hcu/adapter_extension/src:${PYTHONPATH:-}"
cd "$out"
exec timeout 300 python3 -u test_tra126.py
' bash "$out"
REMOTE
