set -euo pipefail
umask 077
export TZ=Asia/Shanghai
[[ $(hostname) == bw1100-5 ]]
root=/nfs/laibao/decode-agentx-rsi-20261213
base=$root/workspace/issue
kit=$base/development/_lanes/TRA-161
verify=$base/verification
prefill=$verify/tra161_exact_512k_p01
run=$verify/ax64_tra161_formal_bs64_1800s
expected=65ddce4b177bec7d3e678c31f0b8206558717f0589dcf141c022a215e0d7dbbd
cd "$kit"
exec 8>formal_guard.lock
flock -n 8
[[ ! -e "$run" && ! -f formal.log && ! -e after_formal.log ]]
trap 'echo "$?" > formal_guard.exit' EXIT
check_service() {
    [[ $(docker inspect -f '{{.Id}} {{.State.Status}} {{index .Config.Labels "agentx.rsi"}}' dsv41-int4-pd-prefill) == "$expected running tra161_exact_512k_p01" ]]
    sha256sum -c ready.sha256
    sha256sum -c "$prefill/mixed.sha256"
    grep -q 'AX160 short prefill:' "$prefill/startup.log"
    ! grep -Eq 'EngineCore encountered|OutOfMemoryError|Traceback|AXMEM.*ooms=[1-9]' "$prefill/startup.log" || exit 7
}
check_service
for mode in cold warm;do
    sample=$verify/ax64_tra161_${mode}_bs64_180s
    [[ $(cat "$sample/driver.status") == REPORT_READY && $(cat "$sample/driver.exit") == 0 ]]
    grep -q '^FINISHED rc=0' "$mode.log"
    python3 -B - "$sample" <<'PY'
import json
import sys
from pathlib import Path
sample = Path(sys.argv[1])
counts = json.loads((sample / "coverage.json").read_text())
assert counts["runner_completed"] == counts["good"] > 0
assert not any(counts[key] for key in ("errors", "runner_errors", "output_mismatch", "incomplete",
                                       "skipped", "duplicate_turns", "gaps", "outside_dataset"))
last = json.loads(Path(str(sample) + ".windows.jsonl").read_text().splitlines()[-1])
assert last["final"] and last["bad"] == 0 and last["judged"] >= 1
print(sample.name, counts["good"], "short only, grace cancellations", counts["runner_cancelled"])
PY
done
for url in 1.1.1.5:1659 1.1.1.8:8020; do
    until curl --noproxy '*' -fsSm 5 "http://$url/metrics" | awk '/^vllm:num_requests_(running|waiting)\{/{count++;total+=$NF}END{exit(count<2||total>0)}';do
        (( SECONDS < 300 )) || exit 6
        sleep 4
    done
done
check_service
echo "START_FORMAL $(date -Is)"
ssh -T -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=yes root@10.41.102.183 "set -eu; cd '$kit'; umask 077; test ! -e formal.log; nohup setsid bash run.sh formal </dev/null >formal.log 2>&1 & echo DRIVER_SUPERVISOR=\$!"
deadline=$((SECONDS + 100))
until [[ -s "$run/driver.pid" && -s "$run/prefill" ]];do
    (( SECONDS < deadline )) || exit 8
    sleep 2
done
echo "DRIVER=$(cat "$run/driver.pid")"
bash after_formal.sh "$expected" "$(cat "$run/driver.pid")" >after_formal.log 2>&1
