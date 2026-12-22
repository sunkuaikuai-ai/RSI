#!/usr/bin/env bash
set -eu
out=$(cd "$(dirname "$0")/.." && pwd -P)
mkdir -p "$out/build/tmp" "$out/build/cache"
remote=(docker exec -i -e HIP_VISIBLE_DEVICES=-1 -e ROCR_VISIBLE_DEVICES=-1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_ROCM_ARCH=gfx936 -e TORCH_EXTENSIONS_DIR="$out/torch_ext" -e TMPDIR="$out/build/tmp" -e XDG_CACHE_HOME="$out/build/cache" -e MAX_JOBS=3 -e OUT_DIR="$out" -w "$out" vllm_033_1126_laibao timeout 1200 "$@")
printf -v cmd '%q ' "${remote[@]}"
ssh -o BatchMode=yes nmz30 "$cmd"
