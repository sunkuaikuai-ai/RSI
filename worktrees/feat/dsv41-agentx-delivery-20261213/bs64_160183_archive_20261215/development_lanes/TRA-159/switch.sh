set -euo pipefail
umask 077
export TZ=Asia/Shanghai
[[ $(hostname) == bw1100-5 ]]
root=/nfs/laibao/decode-agentx-rsi-20261213
work=$root/workspace/issue
lanes=$work/development/_lanes
here=$lanes/TRA-155
logdir=$work/verification
name=dsv41-int4-pd-prefill
expected=$1
oldtag=$2
tag=$3
[[ "$expected" =~ ^[a-f0-9]{64}$ && ! -e "$logdir/$tag" ]]
lane157=$lanes/TRA-157
export AX_PREFIX_MODE=probe AX_RETENTION=8192 AX_P_CAP=1 AX_P_KEEPALIVE=60 AX_EAGER_SCRATCH=1 AX_P_ORDER_BOUND=0
sha256sum -c "$here/spf_ready.sha256"
lane159=$lanes/TRA-159
case "$tag" in
  tra159_p32k_fair90_01)
    [[ "$oldtag" == "tra157_fair_kv160_512k_p01" && "$expected" == "dbe1228c6931b471c3c015c4aa009cc4282266ef92ba1567dbd22fb5d8b26ede" ]]
    sha256sum -c "$lane159/ready.sha256"
    launch=$lane159/launch_p.sh
    ;;
  tra159_clean_fair90_01)
    [[ "$oldtag" == "tra159_p32k_fair90_01" ]]
    launch=$lane157/launch_fair.sh
    ;;
  *) exit 2;;
esac
sha256sum -c "$lane157/ready.sha256"
sha256sum -c "$lane157/ready_fair.sha256"
bash -n "$launch"
cd "$root"
sha256sum -c workspace/issue/baseline/so.sha256 > /dev/null
sha256sum -c "$logdir/tra151_512k_order12_p01/mhc.sha256"
source "$lanes/TRA-151/context.env"
preflight=$(bash /nfs/zhiyu/wph/recipe_1203/dsv41_int4/server/dsv41_pd_vllm_160183/run_160183.sh check-prefill) || {
  printf '%s\n' "$preflight" | grep -F '[FAIL]'
  unexpected=$(grep -F '[FAIL]' <<< "$preflight" | grep -Ev '\[FAIL\] ([0-9]+ 张卡显存被占用|端口 (1659|29019) 已被占用|容器 dsv41-int4-pd-prefill 已存在)$' || true)
  [[ -z "$unexpected" ]] && grep -q '生效配置: CONTEXT=524288' <<< "$preflight" || exit 3
}
coproc GUARD { ssh -T -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=yes root@10.41.102.183 'set -eu; exec 9<>/data2/laibao/agentx-bs64.lock; flock -n 9; test "$(docker inspect -f "{{.Id}}" dsv41-decode-opt-rsi)" = cdb63c5578247d2e93a424796e82122f58bd22e8fc41646951d7cfb58aa690d2; test "$(docker inspect -f "{{index .Config.Labels \"agentx.rsi\"}}" dsv41-decode-opt-rsi)" = tra151_512k_72cu_d01; processes=$(docker top agentx-eval-dsv41-int4 -eo pid,args); if echo "$processes" |grep -Eq "[a]iperf profile|[r]un_one_round.sh |[a]gentx (profile|benchmark)"; then exit 9; fi; echo EXCLUSIVE; read -r -t 420 release'; }
read -r -t 18 -u "${GUARD[0]}" state
[[ "$state" == EXCLUSIVE ]]
check_owner() {
  [[ "$(docker inspect -f '{{.Id}} {{index .Config.Labels "agentx.rsi"}} {{.State.Status}}' "$name")" == "$expected $oldtag running" ]]
  kill -0 "$GUARD_PID"
  for url in 1.1.1.5:1659 1.1.1.8:8020; do
    curl -fsS --noproxy '*' -m 5 -o /dev/null "http://$url/health"
    curl -fsS --noproxy '*' -m 5 "http://$url/metrics" | awk '/^vllm:num_requests_(running|waiting)\{/{count++; total+=$NF} END{if(count<2 || total)exit 1}'
  done
}
check_owner
owned=$(docker top "$name" -eo pid | tail -n+2 | awk '{print $1}')
gpus=$(/opt/hyhal/bin/hy-smi --showpids | awk '/^PID:/{print $2}')
[[ -n "$gpus" ]]
for pid in $gpus;do grep -qx "$pid" <<< "$owned";done
for port in 1659 29019; do
  holders=$(ss -H -lntp "sport = :$port" | grep -oE 'pid=[0-9]+' | cut -d= -f2)
  [[ -n "$holders" ]]
  for pid in $holders; do grep -qx "$pid" <<< "$owned"; done
done
sleep 2
check_owner
date -Is
docker stop -t 50 "$expected"
for attempt in $(seq 1 30); do
  free=$(/opt/hyhal/bin/hy-smi | awk '$1~/^[0-7]$/ && $6~/%/ && $6+0<=5 {num++} END {print num+0}')
  [[ "$free" == 8 ]] && break
  sleep 2
done
[[ "$free" == 8 ]]
kill -0 "$GUARD_PID"
bash "$launch" "$tag" 0.925 32768
echo release >&"${GUARD[1]}"
date -Is
