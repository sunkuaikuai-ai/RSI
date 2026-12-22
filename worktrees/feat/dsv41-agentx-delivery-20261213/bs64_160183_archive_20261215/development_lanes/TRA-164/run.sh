set -euo pipefail
umask 077
export TZ=Asia/Shanghai
[[ $(hostname) == bw1100-5 ]]
work=/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue
kit=$work/development/_lanes/TRA-164
verify=$work/verification
name=dsv41-int4-pd-prefill
profile=tra164_w11_prof_p01
clean=tra164_exact_restore_p01
out=$verify/tra164_w11_live04_profile01
cd "$kit"
exec 8<>/data2/laibao/agentx-bs64.lock
flock -n 8
test ! -e driver.pid
echo $$ > driver.pid
trap 'rc=$?; echo "$rc" > controller.exit; date -Is' EXIT
state() {
    date -Is
    echo "$1"
}
healthy() {
    local deadline=$((SECONDS+940))
    while (( SECONDS < deadline )); do
        [[ $(docker inspect -f '{{.Id}} {{index .Config.Labels "agentx.rsi"}} {{.State.Status}}' "$name") == "$2 $1 running" ]] || return 1
        if curl -fs --noproxy '*' -m 4 -o /dev/null http://1.1.1.5:1659/health; then
            curl -fsS --noproxy '*' -m 5 http://1.1.1.5:1659/v1/models | python3 -B -c 'import sys,json; assert json.load(sys.stdin)["data"][0]["max_model_len"]==524288' || return 1
            grep -q 'AXSPF enabled pure=0 page=64 half_step_limit=1 protect_wait_s=90' "$verify/$1/startup.log" || return 1
            [[ $(grep -oE 'AXKV rank=[0-7] wait_slots=160 previous=20 send_workers=10' "$verify/$1/startup.log" | sort -u | wc -l) == 8 ]] || return 1
            return 0
        fi
        sleep 5
    done
    return 1
}
state SWITCH_PROFILE
bash switch.sh 65ddce4b177bec7d3e678c31f0b8206558717f0589dcf141c022a215e0d7dbbd tra161_exact_512k_p01 "$profile" > switch.log 2>&1
cp "$profile.id" profile.id
state WARMING
healthy "$profile" "$(cat profile.id)"
state PROFILE_READY
rc=0
ssh -nT -o BatchMode=yes -o ConnectTimeout=7 -o ServerAliveInterval=20 -o StrictHostKeyChecking=yes root@10.41.102.183 "bash '$kit/start.sh'" > remote.log 2>&1 || rc=$?
echo "$rc" > remote.exit
state "DRIVER_DONE $rc"
for tick in $(seq 1 90); do
    if [[ -s "$out/exit" && -s "$out/driver.status" && -s "$out/capture.exit" ]]; then break; fi
    sleep 2
done
[[ -s "$out/exit" && -s "$out/driver.status" && -s "$out/capture.exit" ]]
sleep 3
tail -n "+$(( $(cat "$out/preline") + 1 ))" "$verify/$profile/startup.log" > "$out/prefill_verified.log"
state RESTORING
bash switch.sh "$(cat profile.id)" "$profile" "$clean" > restore.log 2>&1
state CLEAN_STARTING
healthy "$clean" "$(cat "$clean.id")"
state CLEAN_READY
exit "$rc"
