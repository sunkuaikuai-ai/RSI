#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P)
job=$1
shift
case $job in
  ipc_base) v=(env IPC_BASE=1); cmd=(python3 -u "$d/bench_ipc.py" --save);;
  ipc_group) v=(env IPC_VARIANT=group_v4); cmd=(python3 -u "$d/bench_ipc.py");;
  pair_base|pair_group) 
    v=(env IPC_BASE=1); extra=(--save)
    if [[ $job == pair_group ]]; then v=(env IPC_VARIANT=group_v4); extra=(); fi
    exec "$d/run.sh" --ipc-pair "${v[@]}" bash "$d/wave.sh" python3 -m torch.distributed.run --standalone --nproc-per-node=2 "$d/bench_ipc.py" "${extra[@]}" "$@";;
  full_base) v=(env IPC_BASE=1); cmd=(python3 -u "$d/chain.py" --uniform --tag "$job" --modes aux);;
  full_group) v=(env IPC_VARIANT=group_v4); cmd=(python3 -u "$d/chain.py" --uniform --tag "$job" --modes after_router);;
  compare_a) v=(env IPC_BASE=1); cmd=(python3 -u "$d/chain.py" --uniform --tag "$job" --modes aux after_router);;
  router_unit) v=(env); cmd=(python3 -m pytest -q -p no:cacheprovider adapter-das/tests/kernels/test_router_stagger.py);;
  lds_l1) v=(env PACK_FUSED=5); cmd=(python3 -u "$d/l1_fusion.py");;
  lds_ab) v=(env PACK_FUSED=5); cmd=(python3 -u "$d/bench_ab.py" --fused);;
  *) exit 2;;
esac
exec "$d/run.sh" "${v[@]}" bash "$d/wave.sh" "${cmd[@]}" "$@"
