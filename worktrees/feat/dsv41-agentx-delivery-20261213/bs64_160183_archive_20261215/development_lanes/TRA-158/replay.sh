set -euo pipefail
umask 077
[[ $(hostname) == bw1100-8 ]]
export TZ=Asia/Shanghai
root=/nfs/laibao/decode-agentx-rsi-20261213
cd /nfs/zhiyu/wph/recipe_1203/dsv41_int4/client
export CONCS=$1 DURATION=$2 SLEEP_BETWEEN=0 CLIENT_CONTAINER=agentx-eval-dsv41-int4
[[ "$CONCS" =~ ^128$ && "$DURATION" =~ ^(180|1800)$ && "$3" =~ ^ax128_tra158_[a-z0-9_]+$ ]]
exec 9>/data2/laibao/agentx-bs64.lock
flock -n 9 || exit 3
processes=$(docker top "$CLIENT_CONTAINER" -eo pid,args)
if grep -Eq '[a]iperf profile|[r]un_one_round.sh |[a]gentx (profile|benchmark)' <<<"$processes"; then exit 4; fi
for url in 1.1.1.5:1659 127.0.0.1:8020; do
  curl -fsS -m 5 -o /dev/null "http://$url/health"
  curl -fsS -m 8 "http://$url/metrics" | awk '/^vllm:num_requests_(running|waiting)\{/{count++; num+=$NF} END{if(!count || num>0) exit 1}'
done
export ARTIFACT_DIR="$PWD/artifacts/$3"
[[ ! -e "$ARTIFACT_DIR" ]]
out="$root/workspace/issue/verification/$3"
mkdir "$out"
printf '%s\n' "$ARTIFACT_DIR/conc$CONCS" >"$out/path"
date -Is >"$out/start"
set +e
timeout "$((DURATION+550))" bash run_slo_pd.sh 2 >"$out/driver.log" 2>&1
rc=$?
set -e
date -Is >"$out/end"
echo "$rc" >"$out/outer.exit"
if [[ "$rc" != 0 ]] || grep -q '非零退出' "$out/driver.log" || ! test -s "$ARTIFACT_DIR/conc$CONCS/WINDOW_SLO.md"; then
  echo 'ERROR' >"$out/driver.status"
  exit 5
fi
echo 'REPORT_READY' >"$out/driver.status"
