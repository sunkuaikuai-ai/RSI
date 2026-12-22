#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P)
tag=$1
shift
for attempt in $(seq 1 24); do
 log="$d/${tag}_try${attempt}.log"
 if "$d/run.sh" --ipc-pair "$@" >"$log" 2>&1; then
    echo "$tag $attempt PASS" >>"$d/pair_status.log"
    exit 0
 fi
 # A launch or collective error is diagnostic evidence; only retry a failed
 # idle preflight. The runner checks VRAM and activity again under the lock.
 if grep -qE 'Traceback|torch.distributed|^\*+|NCCL|ProcessRaisedException' "$log"; then
    echo "$tag $attempt FAIL" >>"$d/pair_status.log"
    exit 1
 fi
 sleep 5
done
exit 1
