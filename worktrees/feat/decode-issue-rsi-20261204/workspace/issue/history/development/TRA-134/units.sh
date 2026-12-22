#!/usr/bin/env bash
set -euo pipefail
dev=$(cd "$(dirname "$0")" && pwd -P)
cd "$dev/../_lanes/TRA-134"
out=${1:-$dev}
"$dev/remote.sh" gpu timeout 1200 python3 -m pytest -p no:cacheprovider --basetemp="$PWD/ext_cache/pytest_gpu" -q \
  lightop/test/ci_tests/test_topk_transform_512.py \
  lightop/test/ci_tests/test_paged_mqa_logits_fp4.py \
  lightop/test/ci_tests/test_paged_mqa_logits_fp4_metadata.py \
  adapter-das/tests/kernels/test_fp4_staging_launch.py > "$out/gpu_units.log" 2>&1
"$dev/remote.sh" gpu timeout 600 python3 -m pytest -p no:cacheprovider --basetemp="$PWD/ext_cache/pytest_cpu" -q \
  adapter-das/tests/adapter/test_indexpool_top511.py \
  adapter-das/tests/test_indexpool_top511_gfx936_admission.py > "$out/cpu_units.log" 2>&1
"$dev/remote.sh" gpu timeout 600 python3 "$dev/flash_units.py" > "$out/flash_units.log" 2>&1
