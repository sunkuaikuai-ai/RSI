set -euo pipefail
umask 077
export TZ=Asia/Shanghai
[[ $(hostname) == bw1100-8 ]]
root=/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue
lanes=$root/development/_lanes
verify=$root/verification
client=/nfs/zhiyu/wph/recipe_1203/dsv41_int4/client
tag=ax128_tra158_fair90_kv160_512k_bs128_1800s
prefill=$verify/tra157_fair_kv160_512k_p01
out=$verify/$tag
[[ ! -e "$out" && ! -e "$client/artifacts/$tag" ]]
echo "WAITING_FOR_SPF pid=$$ $(date -Is)"
for attempt in $(seq 1 155); do
  if [[ -f "$prefill/startup.log" ]] && grep -q 'AXSPF enabled pure=0 page=64 half_step_limit=1 protect_wait_s=90' "$prefill/startup.log" &&
      curl --noproxy '*' -fsm 3 -o /dev/null http://1.1.1.5:1659/health; then break; fi
  if [[ -f "$prefill/startup.log" ]] && grep -Eq 'EngineCore encountered|Engine core initialization failed|OutOfMemoryError|Traceback' "$prefill/startup.log"; then exit 6; fi
  sleep 4
done
grep -q 'AXSPF enabled pure=0 page=64 half_step_limit=1 protect_wait_s=90' "$prefill/startup.log"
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
python3 -B "$lanes/TRA-158/gate.py" "$verify/ax64_tra158_fair90_kv160_512k_bs64_1800s" "$verify/he164_tra158_fair90_kv160_01"
sha256sum -c "$verify/ax64_tra158_fair90_kv160_512k_bs64_1800s/versions.sha256"
echo "START_DRIVER $(date -Is)"
bash "$lanes/TRA-158/replay.sh" 128 1800 "$tag" &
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
sha256sum "$client/run_slo_pd.sh" "$client/scripts/run_one_round.sh" "$client/scripts/window_slo.py" "$client/config/agentx_pd178183.yaml" "$lanes/TRA-158/replay.sh" "$lanes/TRA-158/dsa_cache_scheduler.py" > "$out/versions.sha256"
python3 -B "$lanes/TRA-143/sample_pd.py" "$out" 1800 > "$out/pd.jsonl" 2> "$out/pd.err" &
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
if [[ "$result" -eq 0 ]]; then
  python3 -B "$lanes/TRA-158/coverage.py" "$tag" --full > "$out/coverage.json"
  python3 -B "$lanes/TRA-139/measure.py" "$(cat "$out/path")" > "$out/measured.txt"
  python3 -B "$lanes/TRA-157/stages.py" "$(cat "$out/path")" "$prefill/startup.log" > "$out/stages.txt"
  cat "$out/coverage.json"
  tail -10 "$out/measured.txt"
fi
echo "FINISHED rc=$result $(date -Is)"
exit "$result"
