#!/usr/bin/env bash
set -eu
out=$(cd "$(dirname "$0")" && pwd)
lane=$(dirname "$out")/_lanes_20261210/TRA-123-offline
ssh nmz30 bash -s -- "$out" "$lane" "$@" <<'REMOTE'
set -eu
out=$1
lane=$2
shift 2
smi=$(/opt/hyhal/bin/hy-smi --showpids)
printf '%s\n' "$smi" | awk '/PID:|HCU Index:|VRAM USED\(MiB\)/'
if ! SMI="$smi" python3 - <<'PY'
import os, re, sys
s = os.environ['SMI']
if 'End of SMI Log' not in s:
    sys.exit('incomplete hy-smi output')
for p in re.split(r'(?m)^PID: ', s)[1:]:
    index = re.search(r'(?m)^\s*HCU Index:[ \t]*(.*)$', p)
    if index is None or '2' in re.findall(r'\d+', index[1]):
        sys.exit('BLOCKED by KFD PID ' + p.splitlines()[0])
PY
then exit 75; fi
exec docker exec -w "$lane" -e HIP_VISIBLE_DEVICES=2 \
    -e PYTHONDONTWRITEBYTECODE=1 -e TORCH_EXTENSIONS_DIR="$out/torch_ext" \
    -e TRITON_CACHE_DIR="$out/torch_ext/triton" -e XDG_CACHE_HOME="$out/torch_ext/cache" \
    -e TORCHINDUCTOR_CACHE_DIR="$out/torch_ext/inductor" -e VLLM_CACHE_ROOT="$out/torch_ext/vllm" \
    -e PYTHONPATH="$lane/vllm-hcu/adapter_extension/src:$lane/adapter-das:/usr/local/lib/python3.12/site-packages" \
    vllm_033_1126_laibao timeout -k 10 1200 python -Bu "$out/test_tra123_offline.py" "$@"
REMOTE
