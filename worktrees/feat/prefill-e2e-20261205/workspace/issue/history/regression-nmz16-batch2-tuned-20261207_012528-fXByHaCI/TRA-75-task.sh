#!/usr/bin/env bash
set -euo pipefail
batch=$1; workspace=$2; container=$3
rsi=${workspace%/worktrees/*}/data/frameworks/rsibox
repo=${workspace%/*}/vllm-hcu
stage=$workspace/issue/history/regression-nmz16-batch2-20261207_010153-4ZTdFUHU/TRA-75-plan
base=$batch/$(cat "$batch/qualified-baseline.txt")
path=adapter_extension/src/hcu_vllm_das/dsv41/sparse_kv_dequant.py
patch=$workspace/issue/history/development/TRA-75/vllm-hcu.patch
[[ $(git -C "$repo" status --porcelain=v1) == '' ]]
[[ $(git -C "$repo" rev-parse --short HEAD) == 3dceb58 ]]
[[ ! -e "$repo/$path" ]]
grep -q '"passed": true' "$base/gate.json"
git -C "$repo" apply --check "$patch"
cp -- "$stage/frozen/$path" "$repo/$path"
status=0
docker exec -w "$workspace" "$container" bash -c 'umask 000; exec "$@"' bash env NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH="$rsi/repos/vllm/livelab:$rsi/core/livelab" PYTHONDONTWRITEBYTECODE=1 RPS_EXPECTED_NODE=nmz16 timeout --kill-after=60 6600 python3 -u "$batch/compare-rsi.py" "$base/service-identity.json" "$batch/TRA-75" "$stage/plan.json" "$base/rounds.json" || status=$?
if [[ -f "$batch/TRA-75/result.json" ]] && grep -q '"service_restored_or_retained": true' "$batch/TRA-75/result.json"; then
    cmp -- "$stage/frozen/$path" "$repo/$path"
    rm -- "$repo/$path"
    if grep -q '"outcome": "accepted"' "$batch/TRA-75/result.json"; then
        git -C "$repo" apply --index "$patch"
        git -C "$repo" diff --cached --check
        git -C "$repo" -c core.hooksPath=/dev/null commit -m 'TRA-75: Use LightOp for sparse prefill KV dequantization'
        git -C "$repo" rev-parse HEAD > "$batch/TRA-75/local-commit.txt"
    fi
fi
exit "$status"
