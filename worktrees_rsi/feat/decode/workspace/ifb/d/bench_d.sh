#!/bin/bash
# 用法：bash ifb/d/bench_d.sh {acc_d|bench_d|prof_d|test_d|test_prof_d|rsipod_d|rsipod_graph_d|rsipod_control_d}
#       IFB_RSIPOD=1 bash ifb/d/bench_d.sh {test_prof_d|prof_d|bench_d}  # 启用热更新，成功后保留服务
# 服务定义在 serve_d.sh，这里只放三套请求和分派。
# test_prof_d = 一次起服先跑 D 端冒烟（test_cmd，逐字不变）再跑 prof（bench_cmd，逐字不变），
# 把「冒烟 + prof」从两次起服压成一次；test_d 仍然不带 --profiler-config（见 serve_d.sh 门禁）。
set -euo pipefail

mode="${1:-}"
case "${mode}" in
  acc_d|bench_d|prof_d|test_d|test_prof_d|rsipod_d|rsipod_graph_d|rsipod_control_d) ;;
  acc|bench|prof|test|test_prof) mode="${mode}_d" ;;
  *) echo "用法: bash $0 {acc_d|bench_d|prof_d|test_d|test_prof_d|rsipod_d|rsipod_graph_d|rsipod_control_d}" >&2; exit 1 ;;
esac

source "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/../runtime.sh"
ifb_init "${BASH_SOURCE[0]}" "${mode}"

# 0 测吞吐；1 在 prof 子命令中同时启用服务端和客户端的采集。
# prof_d / test_prof_d 必须置 1 才会挂 --profiler-config 并给客户端加 --profile；
# 其余模式保持 0，历史冒烟/精度基线同条件可复现（与 P 端 bench_p.sh 口径一致）。
if [[ "${mode}" == prof_d || "${mode}" == test_prof_d ]]; then
  export BENCH_PROFILE=1
else
  export BENCH_PROFILE=0
fi
export IFB_RSIPOD="${IFB_RSIPOD:-0}"
if [[ ${mode} == rsipod_d || ${mode} == rsipod_graph_d ]]; then
  RSIPOD_BOOT_DIR=$(mktemp -d /tmp/ifb-d-rsipod.XXXXXXXX)
  rsipod_cleanup() {
    local status=$? resolved
    trap - EXIT
    (ifb_cleanup) || true
    resolved=$(realpath -e -- "${RSIPOD_BOOT_DIR}") || exit "${status}"
    if [[ ${resolved} == "${RSIPOD_BOOT_DIR}" && ${resolved} =~ ^/tmp/ifb-d-rsipod\.[a-zA-Z0-9]{8}$ && -O ${resolved} ]]; then
      rm -rf -- "${resolved}" || true
    fi
    exit "${status}"
  }
  trap rsipod_cleanup EXIT
  export RSIPOD_ROOT RSIPOD_BOOT_DIR
  (umask 077; mkdir -- "${RSIPOD_BOOT_DIR}/ctl"
    printf '%s\n' 'from hcu_adapter.infra.bootstrap import install' 'install()' 'import adapter.host' > "${RSIPOD_BOOT_DIR}/sitecustomize.py")
  install -m 0644 -- "$(dirname "${script_path}")/rsipod_trial.py" "${run_dir}/rsipod_trial.py"
  if [[ ${mode} == rsipod_graph_d ]]; then
    install -m 0644 -- "$(dirname "${script_path}")/rsipod_graph_trial.py" "${run_dir}/rsipod_graph_trial.py"
    sha256sum "${RSIPOD_ROOT}"/repos/vllm/livelab/adapter/{dp.py,dp_graph_probe.py,worker_ext.py,recapture.py} \
      "${run_dir}"/rsipod_graph_trial.py > "${run_dir}/candidate.sha256"
  fi
fi
source "$(dirname "${script_path}")/serve_d.sh"
cp -- "${script_path}" "$(dirname "${script_path}")/serve_d.sh" "${run_dir}/"

### 请求
# 精度评测
acc_cmd=(
  evalscope eval
  --model dsv41-flash-d
  --api-url http://127.0.0.1:6543/v1
  --api-key EMPTY
  --eval-type openai_api
  --generation-config '{"timeout":120000,"max_tokens":32768,"temperature":0,"top_p":0.95,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'
  --stream
  --eval-batch-size 32
  --timeout 600000
  --limit 100
  --work-dir "${run_dir}"
  --datasets humaneval
  --seed 42
)

# Decode 吞吐压测：128K (131072) 输入、1024 输出、96 条、64 并发、零预热；
# bench_d 与 prof_d/test_prof_d 共用该配置；抓 profiler 时去掉 t=0 的 --profile，由中段 Decode 窗口触发 /start_profile。
bench_output_len=1024
bench_num_prompts=96
bench_concurrency=64
bench_cmd=(
  vllm bench serve
  --backend openai
  --host 127.0.0.1
  --port 6543
  --endpoint /v1/completions
  --model dsv41-flash-d
  --tokenizer /model/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head
  --dataset-name random
  --random-input-len 131072
  --random-output-len "${bench_output_len}"
  --random-range-ratio 0
  --num-prompts "${bench_num_prompts}"
  --num-warmups 0
  --max-concurrency "${bench_concurrency}"
  --request-rate inf
  --ignore-eos
  --seed 0
  --disable-tqdm
  --save-result
  --result-dir "${run_dir}"
  --result-filename bench_result.json
)

# 仅在有请求进入 Decode 稳态窗口后触发服务端 /start_profile（delay_iterations=0），避免抓在开头 Prefill 爬坡段。
ifb_run_mid_profile_bench() {
  local metrics_url="http://127.0.0.1:6543/metrics"
  local start_url="http://127.0.0.1:6543/start_profile"
  local stop_url="http://127.0.0.1:6543/stop_profile"
  local base_stats base_ttft base_done
  base_stats=$(curl --noproxy '*' -fsS --max-time 2 "${metrics_url}" 2>/dev/null | awk '
    /^vllm:time_to_first_token_seconds_count\{/ { ttft += $NF + 0; }
    /^vllm:request_success_total\{/ { done_c += $NF + 0; }
    END { printf "%d %d\n", ttft + 0, done_c + 0; }
  ') || true
  read -r base_ttft base_done <<< "${base_stats:-0 0}"

  "$@" &
  local bench_pid=$!
  local prof_started=0 active_seen=0 active_secs=0
  local target_in_decode=$(( bench_concurrency * 7 / 8 ))
  local half_in_decode=$(( bench_concurrency / 2 ))
  local stats sum_r ttft_c done_c delta_ttft delta_done in_decode

  while kill -0 "${bench_pid}" 2>/dev/null; do
    if ((prof_started == 0)); then
      stats=$(curl --noproxy '*' -fsS --max-time 2 "${metrics_url}" 2>/dev/null | awk '
        /^vllm:num_requests_running\{/ { sum_r += $NF + 0; }
        /^vllm:time_to_first_token_seconds_count\{/ { ttft += $NF + 0; }
        /^vllm:request_success_total\{/ { done_c += $NF + 0; }
        END { printf "%d %d %d\n", sum_r + 0, ttft + 0, done_c + 0; }
      ') || true
      read -r sum_r ttft_c done_c <<< "${stats:-0 0 0}"
      delta_ttft=$(( ttft_c - base_ttft ))
      delta_done=$(( done_c - base_done ))
      in_decode=$(( delta_ttft - delta_done ))
      if ((sum_r > 0 || delta_ttft > 0)); then
        active_seen=1
        active_secs=$((active_secs + 1))
      fi
      if ((active_seen == 1 && (in_decode >= target_in_decode || (active_secs >= 30 && in_decode >= half_in_decode) || active_secs >= 45))); then
        printf '[mid-profile] 触发 /start_profile: active_secs=%d sum_running=%d delta_ttft=%d delta_done=%d in_decode=%d\n' \
          "${active_secs}" "${sum_r}" "${delta_ttft}" "${delta_done}" "${in_decode}" >&2
        curl --noproxy '*' -fsS --max-time 5 -X POST "${start_url}" \
          -H 'Content-Type: application/json' -d '{"delay_iterations":0}' >/dev/null || true
        prof_started=1
        sleep 4
        curl --noproxy '*' -fsS --max-time 5 -X POST "${stop_url}" >/dev/null || true
      fi
    fi
    sleep 1
  done
  wait "${bench_pid}"
}
if [[ "${mode}" == bench_d || "${mode}" == prof_d || "${mode}" == test_prof_d ]]; then
  printf '%s\n' "${bench_cmd[@]}" > "${run_dir}/bench_cmd.txt"
fi

# 冒烟：与压测/prof 统一为 D 端 128K (131072) 输入 / 1024 输出、96 条、64 并发、零预热。
# 与 prof 段共用同一套服务参数（见 serve_d.sh 的 prof_d|test_prof_d 分支）：
# test 段先跑一遍无 profiler 验收，prof 段再跑一遍中段抓表。
test_cmd=(
  vllm bench serve
  --backend openai
  --host 127.0.0.1
  --port 6543
  --endpoint /v1/completions
  --model dsv41-flash-d
  --tokenizer /model/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head
  --dataset-name random
  --random-input-len 131072
  --random-output-len "${bench_output_len}"
  --random-range-ratio 0
  --num-prompts "${bench_num_prompts}"
  --num-warmups 0
  --max-concurrency "${bench_concurrency}"
  --request-rate inf
  --ignore-eos
  --seed 0
  --disable-tqdm
  --save-result
  --result-dir "${run_dir}/test"
  --result-filename test_result.json
)
if [[ "${mode}" == test_d || "${mode}" == test_prof_d ]]; then
  mkdir -p -- "${run_dir}/test"
  printf '%s\n' "${test_cmd[@]}" > "${run_dir}/test_cmd.txt"
fi

# ---- 以下固定执行，不要改 ----
ifb_start
case "${mode}" in
  rsipod_control_d)
    curl --noproxy '*' --max-time 10 -fsS http://127.0.0.1:6543/v1/models > "${run_dir}/ready.json"
    ;;
  rsipod_graph_d)
    ifb_run_client rsipod_graph_trial env PYTHONPATH="${RSIPOD_ROOT}/repos/vllm/livelab:${RSIPOD_ROOT}/core/livelab" \
      python3 -u "${run_dir}/rsipod_graph_trial.py" "${RSIPOD_BOOT_DIR}/ctl" "${run_dir}"
    ;;
  rsipod_d)
    ifb_run_client rsipod_trial env PYTHONPATH="${RSIPOD_ROOT}/repos/vllm/livelab:${RSIPOD_ROOT}/core/livelab" \
      python3 -u "$(dirname "${script_path}")/rsipod_trial.py" "${RSIPOD_BOOT_DIR}/ctl" "${run_dir}"
    ;;
  acc_d)
    ifb_run_client eval "${acc_cmd[@]}"
    ;;
  bench_d)
    ifb_run_client bench_serve "${bench_cmd[@]}"
    ;;
  prof_d)
    ifb_run_client bench_serve ifb_run_mid_profile_bench "${bench_cmd[@]}"
    ;;
  test_d)
    ((${#test_cmd[@]} > 0)) || ifb_die '请先填写 test_cmd。'
    ifb_run_client test "${test_cmd[@]}"
    ;;
  test_prof_d)
    # ① 先跑 D 端冒烟（test_cmd 逐字不变）：失败就直接收口，不拿可疑服务去抓 trace（trap 会停服）。
    set +e
    ifb_run_client test "${test_cmd[@]}"
    test_rc=$?
    set -e
    ((${#bench_cmd[@]} > 0)) || ifb_die '请先填写 bench_cmd。'
    if ((test_rc != 0)); then
      printf 'test_prof_d 冒烟段失败 rc=%s，跳过 prof 段\n' "${test_rc}" >&2
      exit "${test_rc}"
    fi
    ifb_run_client test_check ifb_verify_benchmark_smoke "${run_dir}/test/test_result.json"
    # ② prof 段：bench_cmd 原样，仅把结果目录指到 ${run_dir}/prof（避免与冒烟撞目录），
    #    外面套 timeout 900，超时/失败都不阻塞停服与解锁。
    mkdir -p -- "${run_dir}/prof"
    prof_cmd=()
    for ((i = 0; i < ${#bench_cmd[@]}; i++)); do
      if [[ ${bench_cmd[i]} == --result-dir ]]; then
        prof_cmd+=("--result-dir" "${run_dir}/prof")
        ((i++))
      else
        prof_cmd+=("${bench_cmd[i]}")
      fi
    done
    printf '%s\n' "${prof_cmd[@]}" > "${run_dir}/prof_client_cmd.txt"
    set +e
    ifb_run_mid_profile_bench timeout 900 "${prof_cmd[@]}" > "${run_dir}/prof.log" 2>&1
    prof_rc=$?
    set -e
    printf '%s\n' "${prof_rc}" > "${run_dir}/prof.exit"
    printf 'prof 段 rc=%s（124 = timeout 900 兜底）\n' "${prof_rc}" >&2
    exit "${prof_rc}"
    ;;
esac
