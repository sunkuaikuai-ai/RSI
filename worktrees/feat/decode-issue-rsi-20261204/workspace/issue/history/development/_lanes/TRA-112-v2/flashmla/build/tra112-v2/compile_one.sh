#!/bin/bash
set -euo pipefail
export LD_LIBRARY_PATH=/opt/dtk/.hyhal/rocm_smi/lib:${LD_LIBRARY_PATH:-}
cd /repo
if [[ ${1} == candidate ]]; then
  python3 /output/hipify_one.py
fi
mapfile -t lines </output/flags
read -r -a includes <<< "${lines[0]}"
read -r -a flags <<< "${lines[1]}"
aicc "${includes[@]}" "${flags[@]}" csrc/gfx93/decode/sparse_fp8/instantiations/model1_persistent_h64.hip -o "/output/$1.o"
