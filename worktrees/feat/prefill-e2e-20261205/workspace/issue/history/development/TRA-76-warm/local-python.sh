#!/usr/bin/env bash
set -euo pipefail
candidate_dir=$(cd "$(dirname "$0")" && pwd)
project_dir=$(cd "$candidate_dir/../../../../../../../.." && pwd)
rsi="$project_dir/data/frameworks/rsibox/core/livelab"
archive=/public2/home/laibao/.cache/uv/archive-v0
export PYTHONDONTWRITEBYTECODE=1
export HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=
export TRITON_INTERPRET=0 TRITON_CACHE_DIR="$candidate_dir/triton-cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$candidate_dir"
export PYTHONPATH="$rsi:${rsi%/livelab}"
for package in _-ophjZqgxWBJDYFbGkIv 7Vdfemnf6k_POmJAqC9DB 0SwXtEK1CAkDtQtc3odeV hl9V_xfzjhMJRbaqRenWa 4ifCDCBOzQ4lPZlecAyRH sXem_y9UqRZ6JukP6l-oN _mnhYSCU86AXAbgKoCrP9 7rQLtHD39JkvGdv4xUFS6 D35COQ7SBW93bweP-g7nK 87TX9Xz07Zon4ft9UGXXC l9ncKXs11bTpHo23WCtN4 GPPvG9PRX1xjZGyMttdWc; do
    PYTHONPATH="$PYTHONPATH:$archive/$package"
done
exec python3.11 "$@"
