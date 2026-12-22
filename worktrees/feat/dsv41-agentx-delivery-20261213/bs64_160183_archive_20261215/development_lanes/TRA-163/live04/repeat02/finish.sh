set -euo pipefail
umask 077
root=/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue
kit=$root/development/_lanes/TRA-163/live04
out=$root/verification/tra163_w11_live04_r2
for tick in $(seq 1 30); do
    if test -d "$out"; then break; fi
    sleep 2
done
cd "$out"
exec 8<>finish.lock
flock -n 8
test ! -e finish.status
trap 'echo "$?" > finish.status' EXIT
date -Is
for tick in $(seq 1 240); do
    if test -s exit && test -s driver.status; then break; fi
    sleep 5
done
test "$(cat exit)" = 0
test "$(cat driver.status)" = 0
(cd "$kit" && sha256sum -c ready.sha256)
cmp "$kit/plan/plan.jsonl" plan.jsonl
test ! -e prefill_verified.log
tail -n "+$(( $(cat preline) + 1 ))" "$root/verification/tra161_exact_512k_p01/startup.log" > prefill_verified.pending
cmp -n "$(wc -c < prefill_delta.log)" prefill_delta.log prefill_verified.pending
test "$(grep -c 'AXPREFIX mode=' prefill_verified.pending)" = 314
mv prefill_verified.pending prefill_verified.log
python3 -B "$kit/analyze.py" "$out" > summary.pending
python3 -B "$kit/repeat02/compare.py" > compare.pending
mv summary.pending summary.json
mv compare.pending compare.json
python3 -B - <<'PY'
import json
with open("summary.json") as stream:
    result = json.load(stream)
assert result["validated"] and result["total"] == 314
for key in ("total", "errors", "cancellations", "actual_fixed", "actual_end_window", "actual_open", "total_s"):
    print(key, result[key])
PY
date -Is
