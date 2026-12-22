#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P)
out=${1:-$(mktemp -d "$d/matrix.XXXXXXXX")}
echo "$out"
# Each fresh process captures one mode per shape and visits all five buckets, as in the checkpoint.
while read -r name gemm router ipc mode; do
    if [[ -f $out/$name.rc ]] && [[ $(cat "$out/$name.rc") == 0 ]]; then continue; fi
    bash "$d/case.sh" "$out/$name" 2 "$gemm" "$router" "$ipc" "$mode" </dev/null
done <<'CASES'
baseline base base base aux
checkpoint new new new after_router
early new new new aux
vendor_late base new new after_router
vendor_early base new new aux
oldipc_late new new base after_router
oldipc_early new new base aux
oldipc_vendor_late base new base after_router
oldipc_vendor_early base new base aux
checkpoint_again new new new after_router
baseline_again base base base aux
CASES
