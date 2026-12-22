#!/usr/bin/env bash
set -euo pipefail
out=$(cd "$(dirname "$0")" && pwd -P)
lane=$(dirname "$out")/_lanes_20261210_batch2/TRA-131
ssh nmz30 bash -s -- "$out" "$lane" "$@" <<'REMOTE'
set -euo pipefail
out=$1
lane=$2
shift 2
smi=$(/opt/hyhal/bin/hy-smi --showpids)
printf '%s\n' "$smi" | awk '/PID:|HCU Index:|VRAM USED\(MiB\)/'
SMI="$smi" python3 - <<'PY'
import os,re,sys
s=os.environ['SMI']
if 'End of SMI Log' not in s: sys.exit('Incomplete KFD inspection')
for p in re.split(r'(?m)^PID: ',s)[1:]:
    idx=re.search(r'(?m)^\s*HCU Index:[ \t]*(.*)$',p)
    if idx is None or '6' in re.findall(r'\d+',idx[1]):
        sys.exit('BLOCKED KFD PID '+p.splitlines()[0])
PY
exec docker exec -e HIP_VISIBLE_DEVICES=6 -e TORCH_EXTENSIONS_DIR="$out/torch_ext" \
  -e TRITON_CACHE_DIR="$out/torch_ext/triton" -e TORCHINDUCTOR_CACHE_DIR="$out/torch_ext/inductor" \
  -e XDG_CACHE_HOME="$out/build/cache" -e VLLM_CACHE_ROOT="$out/build/vllm" \
  -e TMPDIR="$out/build" -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_ROCM_ARCH=gfx938 \
  -e PYTHONPATH="$out/build:$lane/adapter-das:$lane/vllm-hcu/adapter_extension/src" \
  -e LANE="$lane" -e OUT_DIR="$out" -w "$lane" vllm_033_1126_laibao \
  timeout -k 10 1200 python -Bu "$out/test_tra131.py" "$@"
REMOTE
