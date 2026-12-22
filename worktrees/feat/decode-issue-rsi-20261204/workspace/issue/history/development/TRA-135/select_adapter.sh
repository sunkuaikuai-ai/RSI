#!/usr/bin/env bash
set -eu
mkdir -p "$LANE/ext_cache/adapter_base"
for f in int8_hip_gemm.py int8_hip_gemm.hip router_stagger_triton.py; do
    git -c safe.directory="$LANE/adapter-das" -C "$LANE/adapter-das" show "phase2-base:hcu_adapter/kernels/$f" > "$LANE/ext_cache/adapter_base/$f"
done
