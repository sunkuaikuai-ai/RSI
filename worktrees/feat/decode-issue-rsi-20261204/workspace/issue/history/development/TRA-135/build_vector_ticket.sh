#!/usr/bin/env bash
set -eu
bash "$DEV/build_ticket.sh"
python3 "$DEV/make_vector_ticket.py"
/opt/dtk/bin/hipcc -O3 -std=c++17 -fPIC -shared --offload-arch=gfx938 -mcode-object-version=6 "$LANE/build_lightop/vector_ticket.hip" -o "$LANE/build_lightop/vector_ticket.so"
