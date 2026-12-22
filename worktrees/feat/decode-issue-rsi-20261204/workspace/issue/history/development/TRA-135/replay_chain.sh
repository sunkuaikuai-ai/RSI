#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P)
variant=$1 mode=$2 tag=$3
shift 3
case "$variant" in
  base) v=(env IPC_BASE=1 ADAPTER_BASE=1);;
  accepted|token_v5|token_v6|group_v4) v=(env IPC_VARIANT="$variant");;
  *) exit 2;;
esac
exec "$d/run.sh" "${v[@]}" bash "$d/wave.sh" python3 -u "$d/chain.py" --uniform --modes "$mode" --tag "$tag" "$@"
