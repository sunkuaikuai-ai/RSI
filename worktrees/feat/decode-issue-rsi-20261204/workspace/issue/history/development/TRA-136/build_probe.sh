#!/usr/bin/env bash
set -euo pipefail
hipcc -O3 -std=c++17 -fPIC --shared --offload-arch=gfx938 "$DEV/$1.cu" -o "$LANE/build_lightop/$1.so"
