#!/usr/bin/env bash
set -eu
python3 "$DEV/make_ck_fusion.py"
python3 "$DEV/make_ticket.py"
/opt/dtk/bin/hipcc -O3 -std=c++17 -fPIC -shared --offload-arch=gfx938 -mcode-object-version=6 "$LANE/build_lightop/ticket.hip" -o "$LANE/build_lightop/ticket.so"
