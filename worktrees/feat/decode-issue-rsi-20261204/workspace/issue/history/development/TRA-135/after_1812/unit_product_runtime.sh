#!/usr/bin/env bash
set -euo pipefail
variant=$1
export PYTHONPATH="$LANE/build_deepep/$variant:$PYTHONPATH"
python3 -u "$DEV/../TRA-108-v3/test_tra108_v3.py" --mode parity
python3 -m pytest -p no:cacheprovider -q "$LANE/bridge_1812/adapter-das/tests/kernels/test_router_stagger.py" "$LANE/lightop/test/ci_tests/test_fuse_silu_mul_clamp_quant.py" "$LANE/bridge_1812/vllm-hcu/tests/runtime_patch/test_shared_experts_deepep_overlap.py"
