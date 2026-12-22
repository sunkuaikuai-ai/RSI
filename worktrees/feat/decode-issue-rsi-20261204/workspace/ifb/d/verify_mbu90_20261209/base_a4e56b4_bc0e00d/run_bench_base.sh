#!/bin/bash
set -euo pipefail

BASE="/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204"
OUT="${BASE}/workspace/ifb/d/verify_mbu90_20261209/base_a4e56b4_bc0e00d"
PROF_DIR="${OUT}/torch_profiler"
CONTAINER="vllm_033_1204_test_laibao"
HOST="nmz10"
PORT=6543

mkdir -p "${OUT}/round0_profile" "${OUT}/round1_clean" "${OUT}/round2_clean" "${PROF_DIR}"
chmod 777 "${OUT}/round0_profile" "${OUT}/round1_clean" "${OUT}/round2_clean" "${PROF_DIR}"

run_one_round() {
  local name="$1"
  local do_profile="$2"
  local rdir="${OUT}/${name}"

  echo "[$(date '+%F %T')] === Starting ${name} (profile=${do_profile}) ==="
  ssh -o ConnectTimeout=10 "${HOST}" "docker exec -i ${CONTAINER} bash -s -- '${rdir}' '${do_profile}' '${OUT}/server.pid' '${PROF_DIR}'" <<'REMOTE'
set -euo pipefail
umask 000

result_dir="$1"
do_profile="$2"
pid_file="$3"
prof_dir="$4"
api="http://127.0.0.1:6543"

export LD_LIBRARY_PATH="/public2/home/laibao/hyhal-lib-share:/opt/dtk/.hyhal/lib:/opt/dtk/.hyhal/lib64:/opt/dtk/.hyhal/rocm_smi/lib:/opt/dtk/.hyhal/hydm/lib:${LD_LIBRARY_PATH:-}"
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost
export PYTHONDONTWRITEBYTECODE=1

server_pid=$(cat "$pid_file")
kill -0 "$server_pid"
tr '\000' '\n' < "/proc/${server_pid}/environ" | grep -E '^(VLLM_MOE_ROUTING_SIMULATION_STRATEGY|HCU_DSV41_LL_SHARED_OVERLAP|VLLM_HCU_DSPARK_ALLOW_DECODE_BENCH)=' > "${result_dir}/server.env"
grep -Fx 'VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random' "${result_dir}/server.env" >/dev/null
grep -Fx 'HCU_DSV41_LL_SHARED_OVERLAP=aux' "${result_dir}/server.env" >/dev/null

curl --noproxy '*' -fsS --max-time 5 "${api}/health" > "${result_dir}/health.txt"

metrics() {
  curl --noproxy '*' -fsS --max-time 5 "${api}/metrics" | awk '
    /^vllm:num_requests_running\{/ { running += $NF }
    /^vllm:num_requests_waiting\{/ { waiting += $NF }
    /^vllm:time_to_first_token_seconds_count\{/ { ttft += $NF }
    /^vllm:request_success_total\{/ { done += $NF }
    END { printf "%d %d %d %d\n", running, waiting, ttft, done }'
}

# Wait briefly for idle before starting round
for _ in $(seq 1 30); do
  read -r running waiting initial_ttft initial_done <<< "$(metrics)"
  if (( running == 0 && waiting == 0 )); then
    break
  fi
  sleep 2
done
read -r running waiting initial_ttft initial_done <<< "$(metrics)"
if (( running || waiting )); then
  printf 'ERROR: Service not idle: running=%d waiting=%d\n' "$running" "$waiting" >&2
  exit 1
fi

cmd=(
  vllm bench serve
  --backend openai
  --host 127.0.0.1
  --port 6543
  --endpoint /v1/completions
  --model dsv41-flash-d
  --tokenizer /model/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head
  --dataset-name random
  --random-input-len 131072
  --random-output-len 1024
  --random-range-ratio 0
  --num-prompts 96
  --num-warmups 0
  --max-concurrency 64
  --request-rate inf
  --ignore-eos
  --seed 0
  --temperature 0
  --disable-tqdm
  --save-result
  --save-detailed
  --percentile-metrics ttft,tpot,itl,e2el
  --metric-percentiles 95,99
  --result-dir "${result_dir}"
  --result-filename bench_result.json
)
printf '%s\n' "${cmd[@]}" > "${result_dir}/bench_cmd.txt"

client_pid=
profile_started=0
cleanup() {
  local rc=$?
  trap - EXIT
  if [[ -n "$client_pid" ]] && kill -0 "$client_pid" 2>/dev/null; then
    kill -TERM "$client_pid" 2>/dev/null || true
    wait "$client_pid" 2>/dev/null || true
  fi
  if (( profile_started )); then
    curl --noproxy '*' -sS --max-time 60 -o "${result_dir}/profile-stop.json" -w '%{http_code}\n' -X POST "${api}/stop_profile" > "${result_dir}/profile-stop.http" || true
  fi
  printf '%s\n' "$rc" > "${result_dir}/bench.exit"
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

timeout --signal=TERM --kill-after=30s 900 "${cmd[@]}" > "${result_dir}/bench.log" 2>&1 &
client_pid=$!

if [[ "$do_profile" == "1" ]]; then
  active_s=0
  while kill -0 "$client_pid" 2>/dev/null; do
    if sample=$(metrics 2>/dev/null); then
      read -r running waiting ttft done_c <<< "$sample"
      decoding=$(( ttft - initial_ttft - done_c + initial_done ))
      printf '%s %s %d\n' "$(date -Is)" "$sample" "$decoding" >> "${result_dir}/profile-metrics.log"
      if (( running || decoding > 0 )); then
        active_s=$(( active_s + 1 ))
      fi
      if (( decoding >= 56 || (active_s >= 12 && decoding >= 32) || active_s >= 45 )); then
        printf '[mid-profile] trigger /start_profile: active_s=%d running=%d decoding=%d\n' "$active_s" "$running" "$decoding" >&2
        curl --noproxy '*' -fsS --max-time 30 -X POST "${api}/start_profile" \
          -H 'Content-Type: application/json' -d '{"delay_iterations":0}' > "${result_dir}/profile-start.json"
        profile_started=1
        date -Is > "${result_dir}/profile-start.time"
        sleep 5
        curl --noproxy '*' -fsS --max-time 120 -X POST "${api}/stop_profile" > "${result_dir}/profile-stop.json"
        date -Is > "${result_dir}/profile-stop.time"
        profile_started=0
        break
      fi
    fi
    sleep 1
  done
  [[ -e "${result_dir}/profile-start.time" ]]
fi

wait "$client_pid"
client_pid=

python3 - "${result_dir}/bench_result.json" <<'PY'
import json, sys
from pathlib import Path
result = json.loads(Path(sys.argv[1]).read_text())
assert result["completed"] == 96 and result["failed"] == 0, (result["completed"], result["failed"])
assert result["total_input_tokens"] == 12_582_912 and result["total_output_tokens"] == 98_304, (
    result["total_input_tokens"], result["total_output_tokens"]
)
keys = ("completed", "failed", "mean_tpot_ms", "p95_tpot_ms", "p99_tpot_ms",
        "mean_itl_ms", "p95_itl_ms", "p99_itl_ms", "output_throughput", "duration")
print(json.dumps({key: result.get(key) for key in keys}, indent=2))
PY

if [[ "$do_profile" == "1" ]]; then
  echo "Waiting for 8 trace files in ${prof_dir}..."
  for _ in $(seq 1 60); do
    count=$(find "${prof_dir}" -maxdepth 1 -name 'dp*.pt.trace.json.gz' -size +0c | wc -l)
    if (( count >= 8 )); then
      sleep 3
      break
    fi
    sleep 2
  done
  ls -lh "${prof_dir}"/dp*.pt.trace.json.gz
  count=$(find "${prof_dir}" -maxdepth 1 -name 'dp*.pt.trace.json.gz' -size +0c | wc -l)
  if (( count != 8 )); then
    echo "ERROR: Expected 8 trace files, found ${count}" >&2
    exit 1
  fi
fi
REMOTE
}

run_one_round "round0_profile" 1
run_one_round "round1_clean" 0
run_one_round "round2_clean" 0
echo "[$(date '+%F %T')] === All 3 benchmark rounds completed successfully ==="
