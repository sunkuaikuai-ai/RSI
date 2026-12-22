set -euo pipefail
umask 077
export TZ=Asia/Shanghai
[[ $(hostname) == bw1100-8 ]]
root=/nfs/laibao/decode-agentx-rsi-20261213
lanes=$root/workspace/issue/development/_lanes
kit=$lanes/TRA-163/live04
base=$lanes/TRA-163/live02
verify=$root/workspace/issue/verification
prefill=$verify/tra164_w11_prof_p01
client=/nfs/zhiyu/wph/recipe_1203/dsv41_int4/client
tag=tra164_w11_live04_profile01
out=$verify/$tag
cd "$kit"
exec 9<>/data2/laibao/agentx-bs64.lock
flock -n 9
test ! -e "$out"
mkdir "$out"
exec > "$out/driver.log" 2>&1
trap 'rc=$?; echo "$rc" > "$out/exit"; date -Is > "$out/end"' EXIT
echo $$ > "$out/pid"
date -Is > "$out/start"
sha256sum -c ready.sha256
sha256sum -c "$prefill/mixed.sha256"
sha256sum -c "$prefill/scheduler.sha256"
sha256sum -c "$prefill/connector.sha256"
sha256sum -c "$verify/ax64_tra161_formal_bs64_1800s/versions.sha256"
[[ $(docker inspect -f '{{.Id}} {{index .Config.Labels "agentx.rsi"}} {{.State.Status}}' dsv41-decode-opt-rsi) == "cdb63c5578247d2e93a424796e82122f58bd22e8fc41646951d7cfb58aa690d2 tra151_512k_72cu_d01 running" ]]
docker top dsv41-decode-opt-rsi -eo pid |awk '$1==2594981 {ok=1} END{exit !ok}'
ss -H -lntp 'sport = :1025' |grep 'pid=2594981,'
processes=$(docker top agentx-eval-dsv41-int4 -eo pid,args)
if grep -Eq '[a]iperf profile|[r]un_one_round.sh |[a]gentx (profile|benchmark)' <<< "$processes"; then exit 4; fi
for url in 1.1.1.5:1659 127.0.0.1:8020; do
    curl -fsSm5 --noproxy '*' -o /dev/null "http://$url/health"
    curl -fsSm5 --noproxy '*' "http://$url/v1/models" |python3 -B -c 'import json,sys; assert [(row["id"],row["max_model_len"])for row in json.load(sys.stdin)["data"]]==[("DeepSeek-V4.1-Flash-1017",524288)]'
    curl -fsSm6 --noproxy '*' "http://$url/metrics" |awk '/^vllm:num_requests_(running|waiting)\{/{count++;total+=$NF}END{exit(count<2||total>0)}'
done
curl -fsSm8 --noproxy '*' http://1.1.1.5:1659/openapi.json | python3 -B -c 'import json,sys;assert {"/start_profile","/stop_profile"} <= set(json.load(sys.stdin)["paths"])'
[[ -d "$prefill/profiles" && -z "$(ls -A "$prefill/profiles")" ]]
wc -l < "$prefill/startup.log" > "$out/preline"
date -Is
python3 -B "$base/sample_pd.py" "$out" 1000 > "$out/pd.jsonl" 2>"$out/pd.err" &
sampler=$!
python3 -B "$lanes/TRA-164/capture.py" "$out" "$prefill" "$$" > "$out/capture.log" 2>&1 &
capture=$!
echo "$capture" > "$out/capture.pid"
set +e
docker run --rm --name "$tag" --network host --cap-drop ALL --security-opt no-new-privileges --pids-limit 160 --memory 5g --cpus 4 --entrypoint /usr/bin/timeout \
   -v "$client:/trace:ro" -v "$base:/kit:ro" -v "$kit/replay.py:/driver.py:ro" -v "$base/manifest.json:/manifest.json:ro" -v "$out:/out" -w /tmp \
   sha256:56ede5614e5677d1af6579147492602072cfec7cc40fb165a400505490d4de0c \
   -k 15 1050 /opt/agentx/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12 -B /driver.py run
rc=$?
set -e
echo "$rc" > "$out/driver.status"
prof_rc=0
wait "$capture" || prof_rc=$?
echo "$prof_rc" > "$out/capture.exit"
wait "$sampler" || true
tail -n "+$(( $(cat "$out/preline") + 1 ))" "$prefill/startup.log" > "$out/prefill_delta.log"
if [[ "$rc" == 0 ]];then cmp "$out/plan.jsonl" "$kit/plan/plan.jsonl";fi
if (( rc )); then exit "$rc";fi
exit "$prof_rc"
