set -euo pipefail
umask 077
export TZ=Asia/Shanghai
[[ $(hostname) == bw1100-8 ]]
root=/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue
lanes=$root/development/_lanes
verify=$root/verification
client=/nfs/zhiyu/wph/recipe_1203/dsv41_int4/client
version=tra167_p090_p01
duration=1800
tag=ax64_tra167_p090_512k_bs32_1800s
kit=$lanes/TRA-167
cd "$kit"
test ! -e supervisor.pid
echo $$ > supervisor.pid
trap 'echo "$?" > supervisor.exit' EXIT
sha256sum -c ready.sha256
sha256sum -c "$verify/tra151_512k_72cu_d01/overlays.sha256"
prefill=$verify/$version
sha256sum -c "$verify/ax64_tra161_formal_bs64_1800s/versions.sha256"
sha256sum -c "$prefill/mixed.sha256"
test -f "$lanes/TRA-160/gpu_pass"
out=$verify/$tag
[[ ! -e "$out" && ! -e "$client/artifacts/$tag" ]]
echo "WAITING_FOR_SPF pid=$$ $(date -Is)"
for attempt in $(seq 1 235); do
  if [[ -f "$prefill/startup.log" ]] && grep -q 'AXSPF enabled pure=0 page=64 half_step_limit=1 protect_wait_s=90' "$prefill/startup.log" &&
      curl --noproxy '*' -fsm 3 -o /dev/null http://1.1.1.5:1659/health; then break; fi
  if [[ -f "$prefill/startup.log" ]] && grep -Eq 'EngineCore encountered|Engine core initialization failed|OutOfMemoryError|Traceback' "$prefill/startup.log"; then exit 6; fi
  sleep 4
done
grep -q 'AXSPF enabled pure=0 page=64 half_step_limit=1 protect_wait_s=90' "$prefill/startup.log"
grep -q 'AX launch: P mem=0.90 chunk=32768 alloc=native' "$prefill/startup.log"
grep -q 'Desired GPU memory utilization is (0.9,' "$prefill/startup.log"
ss -H -lntp 'sport = :1025' | grep -q 'pid=2594981,'
grep -qx 'AX_P_ORDER_BOUND=0' "$prefill/order.env"
sha256sum -c "$prefill/connector.sha256"
count=$(grep -oE 'AXKV rank=[0-7] wait_slots=160 previous=20 send_workers=10' "$prefill/startup.log" | sort -u | wc -l)
[[ "$count" == 8 ]]
sha256sum -c "$lanes/TRA-157/ready.sha256"
grep -q '^cd82125dd945477e34467fbd3e02936f39ddbcba1aabf5f44b8ac50bf8ed5daf ' "$prefill/scheduler.sha256"
sha256sum -c "$prefill/scheduler.sha256"
sha256sum -c "$lanes/TRA-157/ready_fair.sha256"
[[ "$(docker inspect -f '{{.Id}} {{index .Config.Labels "agentx.rsi"}} {{.State.Status}}' dsv41-decode-opt-rsi)" == "cdb63c5578247d2e93a424796e82122f58bd22e8fc41646951d7cfb58aa690d2 tra151_512k_72cu_d01 running" ]]
for url in 1.1.1.5:1659 127.0.0.1:8020; do
  curl --noproxy '*' -fsS -m 5 "http://$url/v1/models" | python3 -B -c 'import sys,json; assert [(m["id"],m["max_model_len"]) for m in json.load(sys.stdin)["data"]]==[("DeepSeek-V4.1-Flash-1017",524288)]'
done
wc -l < "$prefill/startup.log" > "$out.preline"
echo "START_DRIVER $(date -Is)"
bash "$lanes/TRA-139/replay.sh" 32 "$duration" "$tag" &
driver=$!
for attempt in $(seq 1 50); do
  if [[ -s "$out/path" ]]; then break; fi
  if ! kill -0 "$driver" 2>/dev/null; then wait "$driver"; exit 7; fi
  sleep 1
done
test -s "$out/path"
echo "$$" > "$out/supervisor.pid"
echo "$driver" > "$out/driver.pid"
echo "$prefill" > "$out/prefill"
sha256sum "$client/run_slo_pd.sh" "$client/scripts/run_one_round.sh" "$client/scripts/window_slo.py" "$client/config/agentx_pd178183.yaml" "$lanes/TRA-139/replay.sh" "$lanes/TRA-158/dsa_cache_scheduler.py" > "$out/versions.sha256"
python3 -B "$lanes/TRA-143/sample_pd.py" "$out" "$duration" > "$out/pd.jsonl" 2> "$out/pd.err" &
sampler=$!
echo "$sampler" > "$out/sampler.pid"
python3 -B "$lanes/TRA-157/watch.py" "$out" > "$out.windows.jsonl" 2> "$out.windows.err" &
echo "$!" > "$out/watcher.pid"
echo "DRIVER=$driver SAMPLER=$sampler"
set +e
wait "$driver"
result=$?
set -e
echo "$result" > "$out/driver.exit"
tail -n "+$(( $(cat "$out.preline") + 1 ))" "$prefill/startup.log" > "$out/prefill_delta.log"
if [[ "$result" -eq 0 ]]; then
  python3 -B "$kit/coverage.py" "$tag" --full > "$out/coverage.json"
  python3 -B "$lanes/TRA-139/measure.py" "$(cat "$out/path")" > "$out/measured.txt"
  python3 -B "$kit/verdict.py" "$out" > "$out/verdict.json"
  cat "$out/verdict.json"
  cat "$out/coverage.json"
  tail -10 "$out/measured.txt"
fi
echo "FINISHED rc=$result $(date -Is)"
exit "$result"
