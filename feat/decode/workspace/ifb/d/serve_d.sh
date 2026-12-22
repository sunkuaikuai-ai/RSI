#!/bin/bash
# Decode 侧服务定义。acc / prof / test 共用基础参数。
# 在容器内直接执行 bash ifb/d/serve_d.sh rsipod，可前台托管支持热更新的服务。
# IFB_RSIPOD=1 bash ifb/d/bench_d.sh test_prof_d 启用热更新，成功后保留服务。
set -euo pipefail

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  if [[ $# != 1 || ${1:-} != rsipod ]]; then
    printf '用法: bash %s rsipod\n' "$0" >&2
    exit 1
  fi
  source "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/../runtime.sh"
  ifb_init "${BASH_SOURCE[0]}" rsipod_live
fi

### cookbook
ifb_use_plugin_metadata

export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_HCU_USE_CUSTOM_OPS=1
# 保持 FP8 indexer reference 路径关闭，插件默认开启。
export VLLM_HCU_DSV41_FP8_INDEXER_REFERENCE=0
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_BREAKABLE_CUDAGRAPH=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export HIP_GRAPH_ACCUMULATE_DISPATCH=0
export NO_PROXY=127.0.0.1,localhost
export no_proxy="${NO_PROXY}"
export ROCSHMEM_BOOTSTRAP_TIMEOUT=1200
export GPU_MAX_HW_QUEUES=3
export ROCSHMEM_MAX_NUM_CONTEXTS=48
export ROCSHMEM_DISABLE_HDP_FLUSH=1
export DEEPEP_ENABLE_LL_LAYERED_OPT=1
export VLLM_HCU_DSPARK_ALLOW_DECODE_BENCH=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False,max_split_size_mb:256}"
# 新容器 vllm_033_1126_laibao 未挂 /opt/hyhal，用共享盘驱动库补上，否则 import torch 失败。
export LD_LIBRARY_PATH="/public2/home/laibao/hyhal-lib-share:/opt/dtk/.hyhal/lib:/opt/dtk/.hyhal/lib64:/opt/dtk/.hyhal/rocm_smi/lib:/opt/dtk/.hyhal/hydm/lib:${LD_LIBRARY_PATH:-}"

ifb_configure_rdma 13.13.3

export run_mode

rsipod_keep_running=0
if [[ ( ${run_mode} == test_prof_d || ${run_mode} == prof_d || ${run_mode} == bench_d ) && ${IFB_RSIPOD:-0} == 1 ]]; then
  rsipod_keep_running=1
fi
export rsipod_keep_running

rsipod_enabled=${rsipod_keep_running}
if [[ ${run_mode} == rsipod_d || ${run_mode} == rsipod_graph_d || ${run_mode} == rsipod_live ]]; then
  rsipod_enabled=1
fi
export rsipod_enabled

d_model_path=/model/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head
[[ -f ${d_model_path}/config.json ]] || ifb_die "找不到权重：${d_model_path}"
export d_model_path
# 1 = 起服前顺序读一遍权重预热页缓存（实测顺序读 ~5.4 GB/s）。
PRELOAD_WEIGHTS=1
export PRELOAD_WEIGHTS

serve() {
  local -a mode_args=()

  # 预热页缓存：公共实现见 ifb/runtime.sh 的 ifb_preload_weights。
  ifb_preload_weights "${d_model_path}"


  local -a rsipod_args=()
  local -a capture_sizes=(6 12 18 24 30 36 42 48 60 72 84 96 108 120 144 168 192 216 240 252)
  local max_model_len=262144
  if [[ ${run_mode} == rsipod_d || ${run_mode} == rsipod_graph_d || ${run_mode} == rsipod_control_d ]]; then
    # Eight-rank smoke uses 4K prompts. Keep the V2 request-state UVA buffers small.
    max_model_len=8192
    # Keep the runtime's normal asynchronous kernel launches for this smoke run.
    unset AMD_SERIALIZE_KERNEL
    rsipod_args=(--api-server-count 1)
  fi
  if [[ ${rsipod_enabled} == 1 ]]; then
    unset AMD_SERIALIZE_KERNEL
    unset RSIPOD_DP_GRAPH_SMOKE
    if [[ ${run_mode} == rsipod_graph_d ]]; then
      export RSIPOD_DP_GRAPH_SMOKE=1
      rsipod_args=(--api-server-count 1 --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}')
      capture_sizes=(6 12)
    else
      rsipod_args=(--api-server-count 1)
    fi
    export RSIPOD_DP_LIVE=1
    export RSIPOD_KERNEL_DIR="${RSIPOD_BOOT_DIR}/ctl"
    export PYTHONPATH="${RSIPOD_BOOT_DIR}:${PYTHONPATH}:${RSIPOD_ROOT}/repos/vllm/livelab:${RSIPOD_ROOT}/core/livelab"
    rsipod_args+=(--worker-extension-cls adapter.worker_ext.KernelWorkerExtension)
  elif [[ ${run_mode} == rsipod_control_d ]]; then
    unset RSIPOD_DP_LIVE RSIPOD_KERNEL_DIR
  fi
  if [[ ${rsipod_keep_running} == 1 ]]; then
    # 压测脚本退出后，由服务子 shell 在停服时回收控制目录。
    trap 'rm -rf -- "${RSIPOD_BOOT_DIR}"' EXIT
    trap 'exit 143' TERM
  fi
  case "${run_mode}" in
    acc_d)
      mode_args=(
        --speculative-config '{"method":"dspark","num_speculative_tokens":5,"moe_backend":"deep_gemm"}'
        --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer"}'
      )
      ;;
    prof_d|test_prof_d|bench_d|rsipod_d|rsipod_graph_d|rsipod_control_d|rsipod_live)
      mode_args=(
        --speculative-config '{"method":"dspark","num_speculative_tokens":5,"moe_backend":"deep_gemm","rejection_sample_method":"synthetic","synthetic_acceptance_rates":[0.6,0.6,0.6,0.6,0.6]}'
        --kv-transfer-config '{"kv_connector":"DecodeBenchConnector","kv_role":"kv_both","kv_connector_extra_config":{"fill_mean":0.0,"fill_std":0.0}}'
      )
      if [[ "${BENCH_PROFILE:-0}" == 1 ]]; then
        mkdir -- "${run_dir}/torch_profiler" || return 1
        mode_args+=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"${run_dir}/torch_profiler\",\"torch_profiler_with_stack\":false,\"torch_profiler_record_shapes\":false,\"torch_profiler_with_memory\":false,\"torch_profiler_dump_cuda_time_total\":false,\"ignore_frontend\":true,\"wait_iterations\":2,\"warmup_iterations\":1,\"active_iterations\":5,\"delay_iterations\":40,\"max_iterations\":0}")
      elif [[ ${run_mode} == rsipod_live ]]; then
        mkdir -- "${run_dir}/torch_profiler" || return 1
        mode_args+=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"${run_dir}/torch_profiler\",\"torch_profiler_with_stack\":false,\"torch_profiler_record_shapes\":false,\"torch_profiler_with_memory\":false,\"torch_profiler_dump_cuda_time_total\":false,\"ignore_frontend\":true,\"wait_iterations\":2,\"warmup_iterations\":1,\"active_iterations\":5,\"delay_iterations\":0,\"max_iterations\":0}")
      fi
      ;;
  esac

  vllm serve "${d_model_path}" \
    --tensor-parallel-size 1 \
    --data-parallel-size 8 \
    --enable-expert-parallel \
    --moe-backend deep_gemm \
    --all2all-backend deepep_low_latency \
    --gpu-memory-utilization 0.85 \
    --block-size 64 \
    --max-num-seqs 256 \
    --max-model-len "${max_model_len}" \
    --cudagraph-capture-sizes "${capture_sizes[@]}" \
    --engram-config '{"cpu_offload": true, "dp_shared_memory": false, "embedding_across_dp": true}' \
    --no-enable-prefix-caching \
    --reasoning-parser deepseek_v41 \
    --skip-mm-profiling \
    --served-model-name dsv41-flash-d \
    "${mode_args[@]}" "${rsipod_args[@]}" \
    --host 127.0.0.1 \
    --port 6543
}

if [[ "${BASH_SOURCE[0]}" == "$0" || ${rsipod_keep_running} == 1 ]]; then
  [[ -r ${RSIPOD_ROOT}/repos/vllm/livelab/adapter/host.py ]] ||
    ifb_die 'RSI Box 源码不可读。'
  RSIPOD_BOOT_DIR=$(mktemp -d /tmp/ifb-d-rsipod.XXXXXXXX)
  export RSIPOD_BOOT_DIR
  export RSIPOD_KERNEL_DIR="${RSIPOD_BOOT_DIR}/ctl"
  rsipod_serve_cleanup() {
    local status=$? resolved
    trap - EXIT
    if [[ ${status} == 0 && ${rsipod_keep_running} == 1 ]]; then
      if [[ -n ${server_pid:-} ]] && kill -0 "${server_pid}" 2>/dev/null; then
        printf 'RSI Box 服务仍在运行，PID %s，控制目录 %s\n' "${server_pid}" "${RSIPOD_KERNEL_DIR}"
        printf '在同一容器内停服: kill -TERM -- -%s\n' "${server_pid}"
        exit 0
      fi
      printf 'ERROR: 压测已结束，但 RSI Box 服务已退出。\n' >&2
      status=1
    fi
    ( ifb_cleanup ) || true
    resolved=$(realpath -e -- "${RSIPOD_BOOT_DIR}") || exit "${status}"
    if [[ ${resolved} == "${RSIPOD_BOOT_DIR}" && ${resolved} =~ ^/tmp/ifb-d-rsipod\.[a-zA-Z0-9]{8}$ && -O ${resolved} ]]; then
      rm -rf -- "${resolved}" || true
    fi
    exit "${status}"
  }
  trap rsipod_serve_cleanup EXIT
  (umask 077
    mkdir -- "${RSIPOD_KERNEL_DIR}"
    printf '%s\n' 'from hcu_adapter.infra.bootstrap import install' 'install()' 'import adapter.host' > "${RSIPOD_BOOT_DIR}/sitecustomize.py")
  printf 'RSI Box control directory: %s\n' "${RSIPOD_KERNEL_DIR}"
fi

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  ifb_start
  wait "${server_pid}"
fi
