#!/usr/bin/env bash
set -euo pipefail
bash "$DEV/overlay.sh"
bash "$DEV/select_adapter.sh"
base="$LANE/build_deepep/base_src"
mkdir -p "$base"
git -c safe.directory="$LANE/DeepEP" -C "$LANE/DeepEP" archive phase2-base | tar xf - -C "$base"
DEEP_EP_SOURCE="$base" DEEP_EP_OBJ_DIR="$LANE/build_deepep/base_obj" DEEP_EP_OUTPUT_DIR="$LANE/build_deepep/phase2_base/deep_ep" bash "$DEV/build_deepep.sh" 1
DEEP_EP_OBJ_DIR="$LANE/build_deepep/final_obj" DEEP_EP_OUTPUT_DIR="$LANE/build_deepep/accepted/deep_ep" bash "$DEV/build_deepep.sh" 1
