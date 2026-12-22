#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P)
variant=$1
pair=$2
save=()
v=(env IPC_ROTATION=40)
if [[ $variant == base ]]; then v+=(IPC_BASE=1); save=(--save); else v+=(IPC_VARIANT="$variant"); fi
args=()
cmd=(python3 -u)
if [[ $pair == 2 ]]; then args=(--ipc-pair); cmd=(python3 -m torch.distributed.run --standalone --nproc-per-node=2); fi
exec "$d/run.sh" "${args[@]}" "${v[@]}" bash "$d/wave.sh" "${cmd[@]}" "$d/bench_ipc.py" "${save[@]}"
