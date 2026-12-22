#!/usr/bin/env bash
set -euo pipefail

ab_dir=$(cd -- "$(dirname -- "$0")" && pwd)
ab_uv_cache=/public2/home/laibao/.cache/uv/archive-v0
ab_rsi=/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/data/frameworks/rsibox/core/livelab
export PYTHONPATH="$ab_rsi"
for package in _-ophjZqgxWBJDYFbGkIv 7Vdfemnf6k_POmJAqC9DB 0SwXtEK1CAkDtQtc3odeV \
    hl9V_xfzjhMJRbaqRenWa 4ifCDCBOzQ4lPZlecAyRH sXem_y9UqRZ6JukP6l-oN \
    _mnhYSCU86AXAbgKoCrP9 7rQLtHD39JkvGdv4xUFS6 D35COQ7SBW93bweP-g7nK \
    87TX9Xz07Zon4ft9UGXXC l9ncKXs11bTpHo23WCtN4; do
    PYTHONPATH="$PYTHONPATH:$ab_uv_cache/$package"
done
export ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=
export TRITON_CACHE_DIR="$ab_dir/triton-cache" TMPDIR="$ab_dir"
exec python3.11 -B "$@"
