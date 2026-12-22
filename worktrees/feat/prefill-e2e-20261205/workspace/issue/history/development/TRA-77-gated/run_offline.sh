#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
cache=/public2/home/laibao/.cache/uv/archive-v0
project=$(realpath ../../../../../../../../)
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$project/data/frameworks/rsibox/core:$project/data/frameworks/rsibox/core/livelab"
for package in _-ophjZqgxWBJDYFbGkIv 7Vdfemnf6k_POmJAqC9DB 0SwXtEK1CAkDtQtc3odeV hl9V_xfzjhMJRbaqRenWa 4ifCDCBOzQ4lPZlecAyRH sXem_y9UqRZ6JukP6l-oN _mnhYSCU86AXAbgKoCrP9 7rQLtHD39JkvGdv4xUFS6 D35COQ7SBW93bweP-g7nK 87TX9Xz07Zon4ft9UGXXC l9ncKXs11bTpHo23WCtN4; do
    PYTHONPATH="$PYTHONPATH:$cache/$package"
done
export TRITON_CACHE_DIR="$PWD/triton-cache"
if (($# == 0)); then set -- check_candidate.py; fi
exec python3.11 -B "$@"
