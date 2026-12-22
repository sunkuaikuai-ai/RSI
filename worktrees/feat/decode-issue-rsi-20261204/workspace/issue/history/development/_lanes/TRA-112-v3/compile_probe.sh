#!/bin/bash
set -euo pipefail
LANE=/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-112-v3
mkdir -p "$LANE/build_test"

INCS=$(python3 - <<'PY'
import sysconfig
from torch.utils import cpp_extension
paths = list(cpp_extension.include_paths()) + [sysconfig.get_paths()['include']]
print(' '.join(f'-I{p}' for p in paths))
PY
)
echo "INCS=$INCS"
echo "=== Compiling stock paged_mqa_logits_fp4.cu for gfx938 resource usage ==="
hipcc -O3 -std=c++17 --offload-arch=gfx938 -fno-gpu-rdc -Rpass-analysis=kernel-resource-usage \
  -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DCUDA_HAS_FP16=1 -fPIC \
  -I"$LANE/lightop/csrc" -I"$LANE/lightop/csrc/include" \
  $INCS \
  -c "$LANE/lightop/csrc/mqa_logits/paged/paged_mqa_logits_fp4.cu" \
  -o "$LANE/build_test/fp4_stock.o" 2>&1 \
  | grep -E "Function Name:|VGPRs|SGPRs|ScratchSize|Occupancy|LDS Size|Instructions|error:" | head -n 80
