#!/usr/bin/env bash
set -euo pipefail
OUT_DIR="/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/prefill-e2e-20261205/workspace/issue/history/development/TRA-130"
BUILD_DIR="$OUT_DIR/build_gfx938"
ssh -o BatchMode=yes nmz30 bash -s -- "$OUT_DIR" "$BUILD_DIR" "$@" <<'REMOTE'
set -euo pipefail
out=$1
bdir=$2
shift 2
smi=$(/opt/hyhal/bin/hy-smi --showpids)
printf '%s\n' "$smi" | awk '/PID:|HCU Index:|VRAM USED\(MiB\)/'
SMI="$smi" python3 - <<'PY'
import os, re, sys
s = os.environ['SMI']
if 'PIDs for KFD processes:' not in s or 'End of SMI Log' not in s:
    sys.exit('Incomplete HCU occupancy report')
for p in re.split(r'(?m)^PID:\s*', s)[1:]:
    idx = re.search(r'(?m)^\s*HCU Index:[ \t]*(.*)$', p)
    if idx is None or '3' in re.findall(r'\d+', idx[1]):
        sys.exit('BLOCKED KFD PID ' + p.splitlines()[0])
PY
exec docker exec -i \
  -e HIP_VISIBLE_DEVICES=3 \
  -e TORCH_EXTENSIONS_DIR="$out/torch_ext" \
  -e TMPDIR="$bdir/tmp" \
  -e XDG_CACHE_HOME="$bdir/cache" \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONPATH="$bdir" \
  -e OUT_DIR="$out" \
  -w "$out" \
  vllm_033_1126_laibao \
  timeout 1800 python -u "$bdir/test_tra130_gfx938.py" --worker "$@"
REMOTE
