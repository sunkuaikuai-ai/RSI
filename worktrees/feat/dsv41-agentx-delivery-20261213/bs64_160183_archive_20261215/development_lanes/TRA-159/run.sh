set -euo pipefail
umask 077
export TZ=Asia/Shanghai
[[ $(hostname) == bw1100-8 ]]
root=/nfs/laibao/decode-agentx-rsi-20261213/workspace/issue
lanes=$root/development/_lanes
kit=$lanes/TRA-159
tag=ax64_tra159_p32k_fair90_180s
out=$root/verification/$tag
prefill=$root/verification/tra159_p32k_fair90_01
log=$prefill/startup.log
client=/nfs/zhiyu/wph/recipe_1203/dsv41_int4/client
url=http://1.1.1.5:1659
[[ ! -e "$out" && ! -e "$client/artifacts/$tag" ]]
echo "SUPERVISOR=$$ waiting $(date -Is)"
trap 'echo "$?" > "$out.supervisor.exit"' EXIT
deadline=$((SECONDS + 780))
until grep -q 'AXSPF enabled pure=0 page=64 half_step_limit=1 protect_wait_s=90' "$log" 2>/dev/null &&
      curl --noproxy '*' -fsm 4 -o /dev/null "$url/health"; do
  if [[ -s "$log" ]] && grep -Eq 'EngineCore encountered|Engine core initialization failed|OutOfMemoryError|Traceback' "$log"; then exit 6; fi
  (( SECONDS < deadline )) || exit 7
  sleep 5
done
sha256sum -c "$kit/ready.sha256"
sha256sum -c "$prefill/connector.sha256"
sha256sum -c "$prefill/scheduler.sha256"
sha256sum -c "$lanes/TRA-157/ready_fair.sha256"
sha256sum -c "$root/verification/ax64_tra158_fair90_kv160_512k_bs64_1800s/versions.sha256"
[[ $(grep -oE 'AXKV rank=[0-7] wait_slots=160 previous=20 send_workers=10' "$log" | sort -u | wc -l) == 8 ]]
[[ "$(docker inspect -f '{{.Id}} {{index .Config.Labels "agentx.rsi"}} {{.State.Status}}' dsv41-decode-opt-rsi)" == "cdb63c5578247d2e93a424796e82122f58bd22e8fc41646951d7cfb58aa690d2 tra151_512k_72cu_d01 running" ]]
for endpoint in "$url" http://127.0.0.1:8020; do
  curl --noproxy '*' -fsS -m 5 "$endpoint/v1/models" | python3 -B -c 'import json,sys;assert [(entry["id"],entry["max_model_len"])for entry in json.load(sys.stdin)["data"]]==[("DeepSeek-V4.1-Flash-1017",524288)]'
done
curl --noproxy '*' -fsS -m 8 "$url/openapi.json" | python3 -B -c 'import json,sys;assert {"/start_profile","/stop_profile"} <= set(json.load(sys.stdin)["paths"])'
[[ -d "$prefill/profiles" && -z "$(ls -A "$prefill/profiles")" ]]
echo "LAUNCH $(date -Is)"
bash "$lanes/TRA-139/replay.sh" 64 180 "$tag" &
driver=$!
until [[ -s "$out/path" ]]; do
  if ! kill -0 "$driver" 2>/dev/null;then wait "$driver";exit 8;fi
  sleep 1
done
echo "$driver" > "$out/driver.pid"
echo "$prefill" > "$out/prefill"
echo "$$" > "$out/supervisor.pid"
python3 -B "$lanes/TRA-143/sample_pd.py" "$out" 180 > "$out/pd.jsonl" 2>"$out/pd.err" &
echo "$!" > "$out/sampler.pid"
python3 -B "$kit/capture.py" "$out" "$prefill" "$driver" > "$out/capture.log" 2>&1 &
capture=$!
echo "$capture" > "$out/capture.pid"
echo "DRIVER=$driver CAPTURE=$capture"
set +e
wait "$capture"
profiler_rc=$?
echo "$profiler_rc" > "$out/capture.exit"
wait "$driver"
driver_rc=$?
echo "$driver_rc" > "$out/driver.exit"
set -e
echo "FINISHED $(date -Is) driver=$driver_rc capture=$profiler_rc"
if [[ -s "$out/path" ]]; then
  python3 -B "$lanes/TRA-151/coverage.py" "$tag" > "$out/coverage.json"
  python3 -B "$lanes/TRA-139/measure.py" "$(cat "$out/path")" > "$out/measured.txt"
fi
[[ "$driver_rc" == 0 && "$profiler_rc" == 0 ]]
