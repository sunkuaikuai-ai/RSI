#!/usr/bin/env bash
set -eu
cd "$LANE"
case "$1" in
  deep) exec python3 -u "$DEV/../TRA-108-v3/test_tra108_v3.py" --mode parity ;;
  router) exec python3 -m pytest -q -p no:cacheprovider "$DEV/../TRA-121/test_tra121.py" ;;
  clamp) exec python3 -m pytest -q -p no:cacheprovider "$LANE/lightop/test/ci_tests/test_fuse_silu_mul_clamp_quant.py" ;;
  overlap) exec python3 -m pytest -q -p no:cacheprovider "$LANE/vllm-hcu/tests/runtime_patch/test_shared_experts_deepep_overlap.py" ;;
esac
