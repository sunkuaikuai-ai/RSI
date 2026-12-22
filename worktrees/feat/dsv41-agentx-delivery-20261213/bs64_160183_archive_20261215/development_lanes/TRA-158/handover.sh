set -euo pipefail
umask 077
export TZ=Asia/Shanghai
[[ $(hostname) == bw1100-5 ]]
work=/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue
lanes=$work/development/_lanes
verify=$work/verification
lane=$lanes/TRA-158
old=$verify/ax64_tra157_spf_kv160_512k_bs64_1800s
new=$verify/ax64_tra158_fair90_kv160_512k_bs64_1800s
newp=$verify/tra157_fair_kv160_512k_p01
[[ $(cat "$old/driver.pid") == 3039063 && ! -e "$newp" && ! -e "$newp.switch" && ! -e "$new" && ! -e "$new.launch" ]]
[[ $(cat "$lane/guard03.exit") == 0 && $(cat "$lane/stall01.exit") == 0 ]]
exec 7>"$lane/handover.lock"
flock -n 7
trap 'echo "$?" > "$lane/handover02.exit"' EXIT
echo "waiting_for_previous_run pid=$$ $(date -Is)"
until [[ -s "$old/driver.exit" && -s "$old/coverage.json" && -s "$old/stages.txt" ]] && ! kill -0 1189128 2>/dev/null; do
  (( $(date +%s) - $(stat -c %Y "$old/start") < 2490 )) || exit 5
  sleep 5
done
test "$(cat "$old/driver.status")" = REPORT_READY
test "$(cat "$old/driver.exit")" = 0
test ! -e "$verify/ax128_tra158_spf_kv160_512k_bs128_1800s.launch"
grep -q "Timeout waiting for P side ready" "$verify/tra157_spf_kv160_512k_p01/startup.log"
python3 -B - "$old/coverage.json" <<'PY'
import json,sys
report=json.load(open(sys.argv[1]))
assert report["runner_completed"] == report["sent_records"] == 5125
assert report["good"] == 5119 and sum(report["errors"].values()) == 6
assert report["runner_cancelled"] == 5 and report["runner_errors"] == 0
assert not report["skipped"] and not report["output_mismatch"]
print("Verified failed baseline", report)
PY
idle() {
  local endpoint
  for endpoint in 1.1.1.5:1659 1.1.1.8:8020; do
    curl --noproxy '*' -fsSm 4 "http://$endpoint/health" -o /dev/null || return 1
    curl --noproxy '*' -fsSm 5 "http://$endpoint/metrics" | awk '/^vllm:num_requests_(running|waiting)\{/{n++;total+=$NF}END{if(n<2 || total)exit 1}' || return 1
  done
}
until idle; do
  (( $(date +%s) - $(stat -c %Y "$old/start") < 2630 )) || exit 6
  sleep 6
done
sha256sum -c "$lanes/TRA-157/ready_fair.sha256"
echo "switching $(date -Is)"
timeout 240 bash "$lanes/TRA-157/switch.sh" 867feaad163f18ff7dd79c17afc14ba4d7594ca7745948430f1d0c841c31b9ab tra157_spf_kv160_512k_p01 tra157_fair_kv160_512k_p01 > "$newp.switch" 2>&1
current=$(docker inspect -f '{{.Id}}' dsv41-int4-pd-prefill)
[[ "$(docker inspect -f '{{.State.Status}} {{index .Config.Labels "agentx.rsi"}}' dsv41-int4-pd-prefill)" == "running tra157_fair_kv160_512k_p01" ]]
echo "current_id=$current $(date -Is)"
ssh -T -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=yes root@10.41.102.183 "set -eu; umask 077; test ! -e '$new'; test ! -e '$new.launch'; cd '$lane'; nohup setsid bash run_fair64.sh </dev/null > '$new.launch' 2>&1 & echo BS64_SUPERVISOR=\$!"
bash "$lane/attach_fair.sh" "$current"
