#!/bin/bash
# Prefill 侧服务定义：acc / prof / test 三个子命令共用这一份，改服务参数只改这里。
# 在容器内直接执行 bash ifb/p/serve_p.sh rsipod，可前台托管支持热更新的服务。
# IFB_RSIPOD=1 bash ifb/p/bench_p.sh test_prof_p 启用热更新，成功后保留服务。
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

# BW1101(96G) W4A8-Int4 2026-12-2：单 P 使用 CP8/EP8。
export HIP_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
export VLLM_USE_V2_MODEL_RUNNER="1"
export VLLM_USE_BREAKABLE_CUDAGRAPH="0"
export VLLM_ENGINE_READY_TIMEOUT_S="3600"
export VLLM_ROCM_USE_AITER_MOE="0"
export VLLM_HCU_DSV41_PCP_ATTENTION="1"
export HCU_VLLM_PCP_IMPL="native"
export HCU_VLLM_MHC_MEGA="1"
# FP8 Indexer 的 PyTorch 路径按 head 展开 logits，缩小单块以限制临时显存。
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="32"
export VLLM_DEEPEP_BUFFER_SIZE_MB="2048"
export ROCSHMEM_GDR_DISABLE_XDP="1"
export ROCSHMEM_MAX_NUM_CONTEXTS="48"
export ROCSHMEM_BOOTSTRAP_TIMEOUT="1200"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False,max_split_size_mb:256"
export NO_PROXY=127.0.0.1,localhost
export no_proxy="${NO_PROXY}"

# 新容器 vllm_033_1126_laibao 未挂 /opt/hyhal，用共享盘驱动库补上，否则 import torch 失败。
export LD_LIBRARY_PATH="/public2/home/laibao/hyhal-lib-share:/opt/dtk/.hyhal/lib:/opt/dtk/.hyhal/lib64:/opt/dtk/.hyhal/rocm_smi/lib:/opt/dtk/.hyhal/hydm/lib:${LD_LIBRARY_PATH:-}"

# 极致优化权重（Channel INT4 + INT8 wo_a/lm_head/markov_head），挂在容器的 /model 下。
export p_model_path="/model/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head"
# 温重启用 0，跳过权重预读，由 vLLM 正常加载。冷启动可设 1，先顺序读一遍权重以填页缓存。
PRELOAD_WEIGHTS=0
export PRELOAD_WEIGHTS
p_assets="${adapter_root%/*}/workspace/ifb/assets/prof_p"
export ROCBLAS_TENSILE_LIBPATH="${p_assets}/dpsk-v41-dp8ep8-lib"
# Cookbook 12-02 附件的 EP8 32K 静态 EPLB 映射，仅将 model_name 改为容器内 /model 路径。
export expert_map_path="${p_assets}/expert_map_ep8_32k_from_20261123_for_1017_w4a8_model.json"
[[ -r "${expert_map_path}" ]] || ifb_die "找不到 P 端静态 EPLB 映射：${expert_map_path}"
[[ -r "${ROCBLAS_TENSILE_LIBPATH}/TensileLibrary_lazy_gfx938.dat" ]] ||
  ifb_die "找不到 P 端 rocBLAS 调优库：${ROCBLAS_TENSILE_LIBPATH}"

ifb_configure_rdma 12.12.12
export run_mode
export rsipod_repo="${RSIPOD_ROOT}"

rsipod_keep_running=0
if [[ ${run_mode} == test_prof_p && ${IFB_RSIPOD:-0} == 1 ]]; then
  rsipod_keep_running=1
fi
export rsipod_keep_running

rsipod_enabled=${rsipod_keep_running}
if [[ ${run_mode} == rsipod_p || ${run_mode} == rsipod_live ]]; then
  rsipod_enabled=1
fi
export rsipod_enabled

serve() {
  local -a profiler_args=() worker_extension_args=()
  local test_prof_config='' gpu_memory_utilization=0.9

  if [[ ${rsipod_enabled} == 1 ]]; then
    export PYTHONPATH="${RSIPOD_BOOT_DIR}:${PYTHONPATH}:${rsipod_repo}/repos/vllm/livelab:${rsipod_repo}/core/livelab"
    worker_extension_args=(--worker-extension-cls adapter.worker_ext.KernelWorkerExtension)
  fi
  if [[ ${rsipod_keep_running} == 1 ]]; then
    # 压测脚本退出后，由服务子 shell 在停服时回收控制目录。
    trap 'rm -rf -- "${RSIPOD_BOOT_DIR}"' EXIT
    trap 'exit 143' TERM
  fi

  # 预热页缓存：公共实现见 ifb/runtime.sh 的 ifb_preload_weights。
  ifb_preload_weights "${p_model_path}"

  if [[ ( "${run_mode}" == prof_p || "${run_mode}" == test_prof_p ) && "${BENCH_PROFILE}" == 1 ]]; then
    mkdir -- "${run_dir}/torch_profiler" || return 1
    # 从 Prefill 首步开始采样，避免跳过短请求。
    if [[ "${run_mode}" == test_prof_p ]]; then
      # 为 64K 带栈采样留出设备显存余量。
      gpu_memory_utilization=0.85
      # 八个 worker 在步内同步停止 profiler 并写出 trace，计入模型 RPC 耗时。
      export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-900}"
      # 采集五步，覆盖首步及后续填满批预算的 Prefill。
      test_prof_config=',"torch_profiler_with_stack":true,"max_iterations":5'
    fi
    profiler_args=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"${run_dir}/torch_profiler\",\"ignore_frontend\":true,\"wait_iterations\":0,\"warmup_iterations\":0,\"delay_iterations\":0,\"torch_profiler_dump_cuda_time_total\":false${test_prof_config}}")
  elif [[ ${run_mode} == rsipod_p || ${run_mode} == rsipod_live ]]; then
    # 验证和独立起服时，客户端按需调用 start/stop。
    mkdir -- "${run_dir}/torch_profiler" || return 1
    profiler_args=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"${run_dir}/torch_profiler\",\"ignore_frontend\":true,\"torch_profiler_with_stack\":false,\"torch_profiler_dump_cuda_time_total\":false}")
  fi

  vllm serve "${p_model_path}" \
    --quantization compressed-tensors \
    --dtype bfloat16 \
    --tensor-parallel-size 1 \
    --data-parallel-size 1 \
    --prefill-context-parallel-size 8 \
    --language-model-only \
    --enable-expert-parallel \
    --moe-backend deep_gemm \
    --all2all-backend deepep_high_throughput \
    --enforce-eager \
    --no-async-scheduling \
    --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true,"moe_backend":"deep_gemm"}' \
    --gpu-memory-utilization "${gpu_memory_utilization}" \
    --block-size 64 \
    --max-num-seqs 128 \
    --max-num-batched-tokens 32768 \
    --enable-chunked-prefill \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":false,"embedding_across_dp":false,"use_thp":false}' \
    --additional-config "{\"hcu_dsv41_w4a8_ht_fixed_capacity\":true,\"hcu_dsv41_w4a8_ht_sender_int8\":true,\"hcu_static_eplb\":{\"num_redundant_experts\":32,\"static_dispatch_policy\":\"locality_fair\",\"expert_map_path\":\"${expert_map_path}\"}}" \
    --enable-prefix-caching \
    --enable-prompt-tokens-details \
    --swa-bounded-replay \
    --enable-layer-split \
    --reasoning-parser deepseek_v41 \
    "${profiler_args[@]}" \
    "${worker_extension_args[@]}" \
    --host 127.0.0.1 \
    --port 1659 \
    --served-model-name dsv41-flash
}

if [[ "${BASH_SOURCE[0]}" == "$0" || ${rsipod_keep_running} == 1 ]]; then
  [[ -r ${rsipod_repo}/repos/vllm/livelab/adapter/host.py ]] ||
    ifb_die 'RSI Box 源码不可读。'
  RSIPOD_BOOT_DIR=$(mktemp -d /tmp/ifb-rsipod.XXXXXXXX)
  export RSIPOD_BOOT_DIR
  export RSIPOD_KERNEL_DIR="${RSIPOD_BOOT_DIR}/ctl"
  rsipod_serve_cleanup() {
    local status=$?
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
    rm -rf -- "${RSIPOD_BOOT_DIR}" || true
    exit "${status}"
  }
  trap rsipod_serve_cleanup EXIT
  mkdir -m 700 -- "${RSIPOD_KERNEL_DIR}"
  cat > "${RSIPOD_BOOT_DIR}/sitecustomize.py" <<'PY'
from hcu_adapter.infra.bootstrap import install

install()
import adapter.host
PY

  printf 'RSI Box control directory: %s\n' "${RSIPOD_KERNEL_DIR}"
fi

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  ifb_start
  wait "${server_pid}"
fi
