#!/usr/bin/env bash
# 容器内 Prefill：CP8 / EP8。命令口径见 dsv41_pd_vllm.md。
set -euo pipefail
exec > >(tee -a /axlog/startup.log) 2>&1
script_dir=/rsi/workspace/agentx/server/dsv41_pd_vllm_160183
# shellcheck disable=SC1091
source "${script_dir}/config.env"
# shellcheck disable=SC1091
source "${script_dir}/common.sh"

model="${CONTAINER_MODEL:?}"
run_dir="${SERVER_LOG_RUN:-/tmp/dsv41-pd-prefill}"
mkdir -p "${run_dir}"
[[ -f "${model}/config.json" ]] || { echo "缺少模型: ${model}" >&2; exit 2; }
[[ -d "${ROCBLAS_TENSILE_LIBPATH:-}" ]] || { echo "缺少 ROCBLAS_TENSILE_LIBPATH" >&2; exit 2; }

pip install --no-index --no-deps --no-cache-dir --disable-pip-version-check --target /tmp/axwheel /workspace/assets/wheels/{hcu_adapter-*g047a33*,hcu_vllm_das_plugin-*ga4799b*,sgl_kernel-*g047a33*}.whl
export PYTHONPATH=/rsi/build/DeepEP/lib:/rsi/build/deepgemm/lib:/rsi/build/flashmla/lib:/rsi/build/lightop/lib:/rsi/vllm-hcu:/rsi/adapter-das:/rsi/vllm-hcu/adapter_extension/src:/tmp/axwheel
echo "AX launch: P mem=$PD_PREFILL_MEM chunk=$PD_MAX_BATCHED_TOKENS alloc=${PYTORCH_ALLOC_CONF:-native} root=$PYTHONPATH"
detect_rdma
map_path="${run_dir}/P_static64.vllm.json"
write_expert_map "${EXPERT_MAP_SRC}" "${map_path}" "${model}"

export HCU_ADAPTER_HOST=vllm
export VLLM_PLUGINS=hcu_adapter
export VLLM_USE_V2_MODEL_RUNNER=1
export W4A8_HANG_FIX=1
export HCU_DSV41_SHARED_EXPERT_INT8_FUSION=1
export VLLM_ROCM_USE_AITER_MOE=0
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32
export VLLM_DEEPEP_BUFFER_SIZE_MB="${PD_DEEPEP_BUFFER_MB}"
export HSA_USERPTR_FOR_PAGED_MEM=0
export ROCSHMEM_GDR_DISABLE_XDP=1
export ROCSHMEM_MAX_NUM_CONTEXTS=48
export VLLM_MOONCAKE_BOOTSTRAP_PORT="${PD_BOOTSTRAP_PORT}"
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONUNBUFFERED=1

spec='{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true,"moe_backend":"deep_gemm"}'
engram='{"cpu_offload":true,"dp_shared_memory":false,"embedding_across_dp":false,"use_thp":false}'
extra="$(printf '{"hcu_static_eplb":{"num_redundant_experts":64,"static_dispatch_policy":"locality_fair","expert_map_path":"%s"},"hcu_dsv41_w4a8_ht_fixed_capacity":true,"hcu_dsv41_w4a8_ht_sender_int8":true,"hcu_prefill_batch_wait_ms":8}' "${map_path}")"
kv="$(printf '{"kv_connector":"HcuLayerSplitMooncakeConnector","kv_connector_module_path":"hcu_vllm_das.mooncake_layer_split","kv_role":"kv_producer","kv_load_failure_policy":"fail","kv_connector_extra_config":{"mooncake_protocol":"rdma","device_name":"%s","hcu_dspark_context":true,"hcu_sender_wait_slots":160}}' "${PD_RDMA_HCA}")"

echo "prefill ${SERVED_NAME} @ ${PD_RDMA_IP}:${PD_PREFILL_PORT}  hca=${PD_RDMA_HCA}  log=${run_dir}/prefill.log"
mkdir -p /axlog/profiles
vllm serve "${model}" \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"/axlog/profiles","torch_profiler_with_stack":false,"torch_profiler_record_shapes":false,"torch_profiler_with_memory":false,"torch_profiler_use_gzip":true,"torch_profiler_dump_cuda_time_total":false,"detailed_trace_annotation":true,"ignore_frontend":true,"delay_iterations":2,"max_iterations":8}' \
  --served-model-name "${SERVED_NAME}" \
  --host 0.0.0.0 --port "${PD_PREFILL_PORT}" \
  --tensor-parallel-size 1 --data-parallel-size 1 --prefill-context-parallel-size 8 \
  --enable-expert-parallel --all2all-backend deepep_high_throughput \
  --moe-backend deep_gemm_mega_moe --language-model-only --enforce-eager \
  --gpu-memory-utilization "${PD_PREFILL_MEM}" --block-size 64 \
  --max-model-len "${PD_MAX_MODEL_LEN}" --prefix-cache-retention-interval "${AX_RETENTION:-0}" \
  --max-num-seqs "${PD_MAX_NUM_SEQS}" --max-num-batched-tokens "${PD_MAX_BATCHED_TOKENS}" \
  --enable-chunked-prefill --enable-prefix-caching --enable-prompt-tokens-details \
  --no-async-scheduling --swa-bounded-replay --enable-layer-split \
  --reasoning-parser deepseek_v41 \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 \
  --speculative-config "${spec}" \
  --engram-config "${engram}" \
  --additional-config "${extra}" \
  --kv-transfer-config "${kv}" \
  2>&1 | tee "${run_dir}/prefill.log"
