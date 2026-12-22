#!/usr/bin/env bash
set -eu
/opt/dtk/bin/hipcc -O3 -std=c++17 -fPIC -shared --offload-arch=gfx938 -mcode-object-version=6 "$DEV/fused_gate.hip" -o "$LANE/build_lightop/fused_gate.so"
python3 "$DEV/make_ck_fusion.py"
/opt/dtk/bin/hipcc -O3 -std=c++17 -fPIC -shared --offload-arch=gfx938 -mcode-object-version=6 "$LANE/build_lightop/ck_fused.hip" -o "$LANE/build_lightop/ck_fused.so"
