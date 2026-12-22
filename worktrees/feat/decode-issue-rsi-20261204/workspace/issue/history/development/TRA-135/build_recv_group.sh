#!/usr/bin/env bash
set -euo pipefail
src="$LANE/build_deepep/recv_group_src"
obj="$LANE/build_deepep/recv_group_obj"
mkdir -p "$src" "$obj"
git -c safe.directory="$LANE/DeepEP" -C "$LANE/DeepEP" archive phase2-base | tar xf - -C "$src"
cd "$src"
git init -q
git apply "$DEV/DeepEP_inc.patch"
python3 "$DEV/make_recv_group.py" "$src/csrc/kernels/internode_ll_ipc_fast.cuh"
cp -p "$LANE"/build_deepep/*.o "$obj/"
touch "$src/csrc/kernels/internode_ll_ipc_fast.cuh"
DEEP_EP_SOURCE="$src" DEEP_EP_OBJ_DIR="$obj" DEEP_EP_OUTPUT_DIR="$LANE/build_deepep/recv_group/deep_ep" bash "$DEV/build_deepep.sh"
