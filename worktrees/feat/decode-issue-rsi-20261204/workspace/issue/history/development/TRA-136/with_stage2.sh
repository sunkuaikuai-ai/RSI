#!/usr/bin/env bash
set -euo pipefail
variant=${STAGE2_VARIANT:-columns_exact}
lib=("$LANE/build_lightop/$variant"/_mhc_stage2_dual*.so)
target="$LANE/py_overlay/lightop/${lib[0]##*/}"
test -f "${lib[0]}" && test -L "$target"
old=$(readlink "$target")
trap 'ln -sfnT "$old" "$target"' EXIT
ln -sfnT "${lib[0]}" "$target"
"$@"
