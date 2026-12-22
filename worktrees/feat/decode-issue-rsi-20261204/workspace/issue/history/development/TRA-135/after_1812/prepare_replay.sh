#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P); dev=$(dirname "$d"); lane=$(realpath "$dev/../_lanes/TRA-135")
bash "$d/restore_snapshot.sh" checkpoint
bash "$d/restore_snapshot.sh" product
base="$lane/ext_cache/l0-base.JztsryJi"
if [[ ! -d "$base" ]]; then
    staging=$(mktemp -d "$lane/ext_cache/adapter_base_1812.XXXXXXXX")
    git -C "$lane/adapter-das" archive phase2-base | tar xf - -C "$staging"
    mv "$staging" "$base"
fi
git -C "$lane/adapter-das" show phase2-base:hcu_adapter/bridges/vllm_scaled_mm.py | cmp - "$base/hcu_adapter/bridges/vllm_scaled_mm.py"
python3 -B "$d/make_scoped_chain.py" "$dev/chain.py" "$lane/ext_cache/chain_1812_scoped.py"
python3 -B "$d/prepare_product_drivers.py" "$dev" "$lane"
