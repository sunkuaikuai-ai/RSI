#!/usr/bin/env bash
set -euo pipefail
site=/usr/local/lib/python3.12/site-packages
mkdir -p "$LANE/py_overlay/lightop"
# Keep the installed binary dependencies with the package; use the baseline Python wrapper.
for path in "$site"/lightop/*; do
  name=$(basename "$path")
  [[ $name == __pycache__ || $name == fuse_silu_mul_quant.py ]] && continue
  ln -sfn "$path" "$LANE/py_overlay/lightop/$name"
done
ln -sfn "$LANE/lightop/python/lightop/fuse_silu_mul_quant.py" "$LANE/py_overlay/lightop/fuse_silu_mul_quant.py"
ln -sfn "$site/lightop.libs" "$LANE/py_overlay/lightop.libs"
