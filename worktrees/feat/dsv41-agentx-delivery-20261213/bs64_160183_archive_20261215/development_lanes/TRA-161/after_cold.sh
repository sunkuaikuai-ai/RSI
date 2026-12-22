set -euo pipefail
umask 077
export TZ=Asia/Shanghai
[[ $(hostname) == bw1100-8 ]]
base=/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue
kit=$base/development/_lanes/TRA-161
prefill=$base/verification/tra161_exact_512k_p01
cold=$base/verification/ax64_tra161_cold_bs64_180s
cd "$kit"
exec 8>after_cold.lock
flock -n 8
[[ $(cat "$cold/driver.pid") == 3247929 && ! -e warm.log ]]
sha256sum -c ready.sha256
sha256sum -c "$prefill/mixed.sha256"
while ! grep -q '^FINISHED rc=0' cold.log; do
    if [[ -s "$cold/driver.exit" && $(cat "$cold/driver.exit") != 0 ]]; then exit 4; fi
    (( SECONDS < 480 )) || exit 5
    sleep 5
done
[[ $(cat "$cold/driver.status") == REPORT_READY ]]
python3 -B - "$cold/coverage.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as stream:
    audit = json.load(stream)
assert audit["good"] == audit["runner_completed"] > 0
assert not any(audit[name] for name in ("errors", "runner_errors", "skipped", "incomplete", "output_mismatch", "gaps"))
PY
grep -q "AX160 short prefill" "$prefill/startup.log"
! grep -Eq 'Traceback|EngineCore encountered|OutOfMemoryError|AXMEM.*ooms=[1-9]' "$prefill/startup.log" || exit 8
for url in 1.1.1.5:1659 127.0.0.1:8020; do
    until curl --noproxy '*' -fsSm 5 "http://$url/metrics" | awk '/^vllm:num_requests_(running|waiting)\{/{count++;total+=$NF}END{exit(count<2||total>0)}';do
        (( SECONDS < 480 )) || exit 6
        sleep 5
    done
done
date -Is
exec bash run.sh warm >warm.log 2>&1
