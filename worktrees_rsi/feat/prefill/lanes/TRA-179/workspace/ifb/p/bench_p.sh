#!/bin/bash
# 用法：bash ifb/p/bench_p.sh {acc_p|bench_p|prof_p|test_p|test_prof_p|rsipod_p}
# bench_p 使用 test_prof_p 的无采样批次，不抓 trace，不留服。
# 服务定义在 serve_p.sh，这里只放请求配置和分派。
# test_prof_p 预热共享前缀，完整跑无采样冒烟，再用同口径采样至 worker 上限或全批结束。
set -euo pipefail

mode="${1:-}"
case "${mode}" in
  acc_p|bench_p|prof_p|test_p|test_prof_p|rsipod_p) ;;
  acc|bench|prof|test|test_prof) mode="${mode}_p" ;;
  *) echo "用法: bash $0 {acc_p|bench_p|prof_p|test_p|test_prof_p|rsipod_p}" >&2; exit 1 ;;
esac

source "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/../runtime.sh"
ifb_init "${BASH_SOURCE[0]}" "${mode}"

export BENCH_PROFILE=0
if [[ $mode == prof_p || $mode == test_prof_p ]]; then
  export BENCH_PROFILE=1
fi
# 默认保留原 test_prof_p 的留服行为，IFB_RSIPOD=0 可关闭。
export IFB_RSIPOD="${IFB_RSIPOD:-1}"
source "$(dirname "${script_path}")/serve_p.sh"
cp -- "${script_path}" "$(dirname "${script_path}")/serve_p.sh" "${run_dir}/"

### 请求
# 精度评测
acc_cmd=(
  evalscope eval
  --model dsv41-flash
  --api-url http://127.0.0.1:1659/v1
  --api-key EMPTY
  --eval-type openai_api
  --generation-config '{"timeout":120000,"max_tokens":32768,"temperature":0,"top_p":0.95,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'
  --stream
  --eval-batch-size 32
  --timeout 600000
  --work-dir "${run_dir}"
  --datasets humaneval
  --seed 42
)

# 压测：采集开启时，客户端负责调用 /start_profile 和 /stop_profile。
test_result_dir="${run_dir}"
prof_result_dir="${run_dir}"
bench_profiler_args=()
if [[ "${BENCH_PROFILE}" == 1 ]]; then
  bench_profiler_args=(--profile)
fi
bench_cmd=(
  vllm bench serve
  --backend openai
  --host 127.0.0.1
  --port 1659
  --endpoint /v1/completions
  --model dsv41-flash
  --tokenizer "${p_model_path}"
  --dataset-name random
  --random-input-len 32768
  --random-output-len 10
  --num-prompts 1
  --num-warmups 4
  --max-concurrency 1
  --ignore-eos
  --temperature 0
  "${bench_profiler_args[@]}"
  --disable-tqdm
  --save-result
  --result-dir "${prof_result_dir}"
  --result-filename bench_result.json
)
if [[ "${mode}" == prof_p ]]; then
  printf '%s\n' "${bench_cmd[@]}" > "${run_dir}/bench_cmd.txt"
fi

# 冒烟：4k 输入 / 10 输出、128 条、并发 16（DP8 下每卡 2），不采 profiler。
test_cmd=(
  vllm bench serve
  --backend openai
  --host 127.0.0.1
  --port 1659
  --endpoint /v1/completions
  --model dsv41-flash
  --tokenizer "${p_model_path}"
  --dataset-name random
  --random-input-len 4096
  --random-output-len 10
  --num-prompts 128
  --max-concurrency 16
  --ignore-eos
  --temperature 0
  --disable-tqdm
  --save-result
  --result-dir "${test_result_dir}"
  --result-filename test_result.json
)

# 单 P DP1/PCP8：64K 输入 / 1 输出，64 条 c16。
# 90% 目标按 512-token 前缀块向下对齐，逐条校验 58880 个缓存命中 token。
if [[ $mode == bench_p || $mode == test_prof_p ]]; then
  cp -- "$(dirname "${script_path}")/bench_prefix90.py" "${run_dir}/"
  prefix_cmd=(
    python3 -u "${run_dir}/bench_prefix90.py"
    --base-url http://127.0.0.1:1659
    --model "${p_model_path}"
    --served-model-name dsv41-flash
    --input-len 65536
    --cached-tokens 58880
    --num-prompts 64
    --max-concurrency 16
    --seed 42
    --timeout 900
  )
  if [[ $mode == bench_p ]]; then
    prefix_cmd+=(--bench-only --smoke-output-file "$run_dir/bench_result.json")
    printf '%s\n' "${prefix_cmd[@]}" > "$run_dir/bench_cmd.txt"
  else
    mkdir -- "$run_dir/prof"
    prefix_cmd+=(
      --expected-traces 8
      --trace-dir "$run_dir/torch_profiler"
      --server-log "$service_log"
      --smoke-output-file "$run_dir/smoke_result.json"
      --output-file "$run_dir/prof/bench_result.json"
    )
    printf '%s\n' "${prefix_cmd[@]}" > "$run_dir/prof_client_cmd.txt"
  fi
fi

# 热切换只在验证入口启用。控制目录独立于 IFB 的公共产物目录。
if [[ "${mode}" == rsipod_p ]]; then
  trial_client="$(dirname "${script_path}")/rsipod_trial.py"
  [[ -r ${trial_client} && -r ${rsipod_repo}/repos/vllm/livelab/adapter/host.py ]] ||
    ifb_die 'RSI Box 源码或验证客户端不可读。'
  rsipod_private=$(mktemp -d /tmp/ifb-rsipod.XXXXXXXX)
  rsipod_cleanup() {
    local status=$? resolved
    trap - EXIT
    ( ifb_cleanup ) || true
    resolved=$(realpath -e -- "${rsipod_private}") || exit "${status}"
    if [[ ${resolved} == "${rsipod_private}" && ${resolved} =~ ^/tmp/ifb-rsipod\.[a-zA-Z0-9]{8}$ && -O ${resolved} ]]; then
      rm -rf -- "${resolved}" || true
    fi
    exit "${status}"
  }
  trap rsipod_cleanup EXIT
  (umask 077; mkdir -- "${rsipod_private}/ctl")
  export RSIPOD_BOOT_DIR="${rsipod_private}"
  export RSIPOD_KERNEL_DIR="${rsipod_private}/ctl"
  python3 "${trial_client}" bootstrap "${rsipod_private}"
  rsipod_cmd=(python3 -u "${trial_client}" run "${rsipod_repo}" "${RSIPOD_KERNEL_DIR}"
    "${run_dir}" "${p_model_path}" "${plugin_src}/hcu_vllm_das/fp4_indexer_lightop.py")
  cp -- "${trial_client}" "${run_dir}/"
fi

# ---- 固定执行 ----
if [[ "${mode}" == test_p ]]; then
  ((${#test_cmd[@]} > 0)) || ifb_die '请先填写 test_cmd。'
fi
ifb_start
case "${mode}" in
  acc_p)
    ifb_run_client eval "${acc_cmd[@]}"
    ;;
  bench_p)
    ifb_run_client bench_serve "${prefix_cmd[@]}"
    ;;
  prof_p)
    ifb_run_client bench_serve "${bench_cmd[@]}"
    ;;
  test_p)
    ifb_run_client test "${test_cmd[@]}"
    ;;
  test_prof_p)
    ifb_run_client prof "${prefix_cmd[@]}"
    ;;
  rsipod_p)
    ifb_run_client rsipod_trial "${rsipod_cmd[@]}"
    ;;
esac
