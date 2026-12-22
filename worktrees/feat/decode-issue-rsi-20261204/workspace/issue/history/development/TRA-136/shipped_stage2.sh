#!/usr/bin/env bash
set -euo pipefail
# Executed inside the isolated container under run_card.sh's card lock.
lib=( "$LANE/build_lightop/${STAGE2_VARIANT:-stationary}"/_mhc_stage2_dual*.so )
target="$LANE/py_overlay/lightop/${lib[0]##*/}"
base="$LANE/build_lightop/${lib[0]##*/}"
test -f "${lib[0]}" && test -f "$base" && test -L "$target"
trap 'ln -sfn "$base" "$target"' EXIT
ln -sfn "${lib[0]}" "$target"
python -S "$DEV/cold_graph.py" --shipped "$@"
