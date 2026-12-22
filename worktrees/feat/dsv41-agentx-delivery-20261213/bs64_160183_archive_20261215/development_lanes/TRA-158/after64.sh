set -euo pipefail
umask 077
export TZ=Asia/Shanghai
[[ $(hostname) == bw1100-5 ]]
work=/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue
lanes=$work/development/_lanes
verify=$work/verification
run=$verify/ax64_tra157_spf_kv160_512k_bs64_1800s
accuracy=$verify/he164_tra157_spf_kv160_01
next=$verify/ax128_tra158_spf_kv160_512k_bs128_1800s
[[ "$(cat "$run/driver.pid")" == 3039063 && ! -e "$accuracy" && ! -e "$next" && ! -e "$next.launch" ]]
exec 8>"$lanes/TRA-158/after64.lock"
flock -n 8
check_p() {
  [[ "$(docker inspect -f '{{.Id}} {{.State.Status}} {{index .Config.Labels "agentx.rsi"}}' dsv41-int4-pd-prefill)" == "867feaad163f18ff7dd79c17afc14ba4d7594ca7745948430f1d0c841c31b9ab running tra157_spf_kv160_512k_p01" ]]
  grep -qxF "$verify/tra157_spf_kv160_512k_p01" "$run/prefill"
  sha256sum -c "$verify/tra157_spf_kv160_512k_p01/connector.sha256"
  sha256sum -c "$verify/tra157_spf_kv160_512k_p01/scheduler.sha256"
  ! grep -Eq 'EngineCore encountered|OutOfMemoryError|AXMEM.*ooms=[1-9]' "$verify/tra157_spf_kv160_512k_p01/startup.log" || exit 7
}
remote() {
  ssh -T -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=yes root@10.41.102.183 "$@"
}
echo "WAIT_BS64 pid=$$ $(date -Is)"
until [[ -s "$run/driver.exit" && -s "$run/coverage.json" && -s "$run/stages.txt" ]]; do
  if [[ -s "$run/driver.exit" && $(cat "$run/driver.exit") != 0 ]]; then exit 5; fi
  if [[ -s "$run/driver.status" && $(cat "$run/driver.status") != REPORT_READY ]]; then exit 5; fi
  modtime=$(stat -c %Y "$run/start")
  (( $(date +%s) - modtime < 2550 )) || exit 6
  sleep 6
done
check_p
python3 -B "$lanes/TRA-158/gate.py" "$run"
remote "set -eu; test ! -e '$accuracy'; test ! -e '$accuracy.launch'; umask 077; bash '$lanes/TRA-139/he_run.sh' 'he164_tra157_spf_kv160_01' 'ax64_tra157_spf_kv160_512k_bs64_1800s' tra151_512k_72cu_d01 > '$accuracy.launch' 2>&1"
check_p
python3 -B "$lanes/TRA-158/gate.py" "$run" "$accuracy"
echo "START_128 $(date -Is)"
remote "set -eu; umask 077; test ! -e '$next'; test ! -e '$next.launch'; cd '$lanes/TRA-158'; nohup setsid bash run128.sh </dev/null > '$next.launch' 2>&1 & echo SUPERVISOR=\$!"
date -Is
