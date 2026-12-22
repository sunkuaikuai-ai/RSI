#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
cache_dir=/public2/home/laibao/.cache/uv/archive-v0
export PYTHONPATH="$cache_dir/7Vdfemnf6k_POmJAqC9DB:$cache_dir/0SwXtEK1CAkDtQtc3odeV:$cache_dir/hl9V_xfzjhMJRbaqRenWa:$cache_dir/uJQQXAv3BHojhVQnzhbUy:$cache_dir/l9ncKXs11bTpHo23WCtN4"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
exec python3.11 -B check_candidate.py
