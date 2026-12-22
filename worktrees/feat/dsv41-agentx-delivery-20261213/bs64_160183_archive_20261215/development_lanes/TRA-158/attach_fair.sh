set -euo pipefail
umask 077
export TZ=Asia/Shanghai
[[ $(hostname) == bw1100-5 && $1 =~ ^[a-f0-9]{64}$ ]]
work=/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue
lane=$work/development/_lanes/TRA-158
run=$work/verification/ax64_tra158_fair90_kv160_512k_bs64_1800s
exec 8>"$lane/attach.lock"
flock -n 8
test ! -e "$lane/after_fair.log"
trap 'echo "$?" > "$lane/attach.exit"' EXIT
check() {
  test "$(docker inspect -f '{{.Id}} {{.State.Status}} {{index .Config.Labels "agentx.rsi"}}' dsv41-int4-pd-prefill)" = "$1 running tra157_fair_kv160_512k_p01"
}
check "$1"
echo "WAITING_FOR_DRIVER pid=$$ $(date -Is)"
deadline=$((SECONDS + 750))
until [[ -s "$run/driver.pid" && -s "$run/supervisor.pid" && -s "$run/prefill" && -s "$run/start" ]]; do
  (( SECONDS < deadline )) || exit 7
  sleep 5
done
grep -qF "WAITING_FOR_SPF pid=$(cat "$run/supervisor.pid") " "$run.launch"
check "$1"
echo "BS64_DRIVER=$(cat "$run/driver.pid") $(date -Is)"
bash "$lane/after_fair.sh" "$1" "$(cat "$run/driver.pid")" > "$lane/after_fair.log" 2>&1
