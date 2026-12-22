#!/usr/bin/env bash
set -euo pipefail
root="$LANE/build_deepep/grid_1812_build"
mkdir "$root"
mkdir -p "$root/src" "$root/obj"
git -c safe.directory="$LANE/DeepEP" -C "$LANE/DeepEP" archive phase2-base | tar xf - -C "$root/src"
(cd "$root/src" && git init -q && git apply "$DEV/DeepEP_inc.patch")
cp -p "$LANE"/build_deepep/*.o "$root/obj/"
python3 - "$root/src/csrc/kernels/internode_ll_ipc_fast.cuh" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1]);s=p.read_text()
old="const int num_sms = num_device_sms;"
assert s.count(old)==2
for m,var in (("num_tokens","TRA135_DISPATCH_BLOCKS"),("num_combined_tokens","TRA135_COMBINE_BLOCKS")):
 new=f"""const char* override_grid = std::getenv("{var}");
    const int requested = override_grid ? std::atoi(override_grid) : 64;
    const int num_sms = {m} == 48 && num_experts == 384 && num_device_sms == 64 &&
                        num_ranks <= 2 && (requested == 48 || requested == 32) ? requested : num_device_sms;"""
 s=s.replace(old,new,1)
p.write_text(s.replace('#pragma once','#pragma once\n#include <cstdlib>',1))
PY
DEEP_EP_SOURCE="$root/src" DEEP_EP_OBJ_DIR="$root/obj" DEEP_EP_OUTPUT_DIR="$LANE/build_deepep/grid_1812/deep_ep" bash "$DEV/build_deepep.sh"
