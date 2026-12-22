set -euo pipefail
umask 077
export TZ=Asia/Shanghai
[[ $(hostname) == bw1100-5 ]]
root=/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue
lanes=$root/development/_lanes
kit=$lanes/TRA-167
verify=$root/verification
version=tra167_p090_p01
out=$verify/ax64_tra167_p090_512k_bs32_1800s
name=dsv41-int4-pd-prefill
cd "$kit"
exec 8<>/data2/laibao/agentx-bs64.lock
flock -n 8
[[ ! -e controller.pid && ! -e "$out" && ! -e "$verify/$version" ]]
echo $$ > controller.pid
trap 'rc=$?; echo "$rc" > controller.exit; date -Is' EXIT
date -Is
sha256sum -c ready.sha256
for digest in mixed mhc scheduler connector; do
    sha256sum --quiet -c "$verify/tra164_exact_restore_p01/$digest.sha256"
done
for num in 157 159 160 161 164; do sha256sum --quiet -c "$lanes/TRA-$num/ready.sha256"; done
test -f "$lanes/TRA-160/gpu_pass"
[[ $(/opt/hyhal/bin/hy-smi --showpids) == *"No KFD PIDs currently running!"* ]]
source "$lanes/TRA-151/context.env"
source /nfs/zhiyu/wph/recipe_1203/dsv41_int4/server/dsv41_pd_vllm_160183/config.env
[[ $(docker image inspect "$PD_IMAGE" --format '{{.Id}}') == sha256:4ffe765f03d3a1c39f2bbc4a50ac5b570a9502c679af1f52ec48491c6af0c97f ]]
remote=(ssh -nT -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=7 -o ServerAliveInterval=15 root@10.41.102.183)
"${remote[@]}" 'set -eu; flock -n /data2/laibao/agentx-bs64.lock true; ss -H -lntp "sport = :1025" |grep -q "pid=2594981,"; test "$(docker inspect -f "{{.Id}}" dsv41-decode-opt-rsi)" = cdb63c5578247d2e93a424796e82122f58bd22e8fc41646951d7cfb58aa690d2; curl --noproxy "*" -fsm 4 -o /dev/null http://127.0.0.1:8020/health'
export AX_PREFIX_MODE=probe AX_RETENTION=8192 AX_P_CAP=1 AX_P_KEEPALIVE=60 AX_EAGER_SCRATCH=1 AX_P_ORDER_BOUND=0
bash launch.sh "$version" 0.90 32768
docker inspect -f '{{.Id}}' "$name" > p.id
[[ $(docker inspect -f '{{index .Config.Labels "agentx.rsi"}} {{.State.Status}}' "$name") == "$version running" ]]
echo "WARMING $(date -Is)"
"${remote[@]}" "cd '$kit' && test ! -e supervisor.pid && { nohup setsid bash run.sh </dev/null >supervisor.log 2>&1 & echo \$!; }"
for tick in $(seq 1 780); do
    if [[ -s supervisor.exit ]]; then break; fi
    sleep 5
done
test -s supervisor.exit
rc=$(cat supervisor.exit)
echo "SUPERVISOR_EXIT=$rc $(date -Is)"
for tick in $(seq 1 40); do
    if curl --noproxy '*' -fsm 4 http://1.1.1.5:1659/metrics | awk '/^vllm:num_requests_(running|waiting)\{/{count++; total+=$NF} END{if(count<2 || total)exit 1}' &&
       curl --noproxy '*' -fsm 4 http://1.1.1.8:8020/metrics | awk '/^vllm:num_requests_(running|waiting)\{/{count++; total+=$NF} END{if(count<2 || total)exit 1}'; then
        echo "PD_DRAINED $(date -Is)"
        break
    fi
    sleep 4
done
python3 -B "$lanes/TRA-140/alloc_report.py" "$verify/$version/startup.log" > memory.txt
if grep -Eq "FATAL ERROR|EngineCore encountered|OutOfMemoryError|WorkerProc hit an exception" "$verify/$version/startup.log"; then echo P_FATAL; exit 8; fi
test "$tick" -lt 40
test -s "$out/verdict.json"
cat "$out/verdict.json"
exit "$rc"
