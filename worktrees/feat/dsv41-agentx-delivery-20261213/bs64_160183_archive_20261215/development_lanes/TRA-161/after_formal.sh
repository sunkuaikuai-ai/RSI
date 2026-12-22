set -euo pipefail
umask 077
export TZ=Asia/Shanghai
[[ $(hostname) == bw1100-5 ]]
work=/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue
lanes=$work/development/_lanes
verify=$work/verification
run=$verify/ax64_tra161_formal_bs64_1800s
accuracy=$verify/he164_tra161_exact_01
[[ "$1" =~ ^[a-f0-9]{64}$ && "$2" =~ ^[0-9]+$ && "$(cat "$run/driver.pid")" == "$2" && ! -e "$accuracy" ]]
exec 8>"$lanes/TRA-161/after_formal.lock"
flock -n 8
expected=$1
check_p() {
  [[ "$(docker inspect -f '{{.Id}} {{.State.Status}} {{index .Config.Labels "agentx.rsi"}}' dsv41-int4-pd-prefill)" == "$expected running tra161_exact_512k_p01" ]]
  grep -qxF "$verify/tra161_exact_512k_p01" "$run/prefill"
  sha256sum -c "$verify/tra161_exact_512k_p01/connector.sha256"
  sha256sum -c "$verify/tra161_exact_512k_p01/scheduler.sha256"
  sha256sum -c "$verify/tra161_exact_512k_p01/mixed.sha256"
  sha256sum -c "$run/versions.sha256"
  grep -q 'AX160 short prefill' "$verify/tra161_exact_512k_p01/startup.log"
  ! grep -Eq 'EngineCore encountered|OutOfMemoryError|AXMEM.*ooms=[1-9]' "$verify/tra161_exact_512k_p01/startup.log" || exit 7
}
remote() {
  ssh -T -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=yes root@10.41.102.183 "$@"
}
trap 'echo "$?" > "$lanes/TRA-161/after_formal.exit"' EXIT
echo "WAIT_BS64 pid=$$ $(date -Is)"
until [[ -s "$run/driver.exit" && -s "$run/coverage.json" && -s "$run/stages.txt" ]]; do
  if [[ -s "$run/driver.exit" && $(cat "$run/driver.exit") != 0 ]]; then exit 5; fi
  if [[ -s "$run/driver.status" && $(cat "$run/driver.status") != REPORT_READY ]]; then exit 5; fi
  modtime=$(stat -c %Y "$run/start")
  (( $(date +%s) - modtime < 2550 )) || exit 6
  sleep 6
done
check_p
python3 -B "$lanes/TRA-161/analyze.py" "$run" > "$run/audit.txt"
python3 -B "$lanes/TRA-158/gate.py" "$run"
echo "BS64_METRIC_AND_COMPLETENESS_PASS $(date -Is)"
for attempt in $(seq 1 36); do
  if curl --noproxy '*' -fsSm 5 http://1.1.1.5:1659/metrics | awk '/^vllm:num_requests_(running|waiting)\{/{count++;total+=$NF}END{exit(count<2||total>0)}';then break;fi
  sleep 5
done
remote "set -eu; test ! -e '$accuracy'; test ! -e '$accuracy.launch'; umask 077; bash '$lanes/TRA-139/he_run.sh' 'he164_tra161_exact_01' 'ax64_tra161_formal_bs64_1800s' tra151_512k_72cu_d01 > '$accuracy.launch' 2>&1"
check_p
python3 -B "$lanes/TRA-158/gate.py" "$run" "$accuracy"
echo "END_BS64_HE $(date -Is)"
