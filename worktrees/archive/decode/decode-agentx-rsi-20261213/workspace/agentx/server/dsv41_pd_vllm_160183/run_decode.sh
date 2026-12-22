#!/usr/bin/env bash
# 容器内 Decode：DP8 / EP8，起来之后在本机起 router。
# 文档把 D 的 kv_role 也写成了 kv_producer，跨机传输要用 kv_consumer。
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${script_dir}/config.env"
# shellcheck disable=SC1091
source "${script_dir}/common.sh"

model="${CONTAINER_MODEL:?}"
run_dir="${SERVER_LOG_RUN:-/tmp/dsv41-pd-decode}"
mkdir -p "${run_dir}"
[[ -f "${model}/config.json" ]] || { echo "缺少模型: ${model}" >&2; exit 2; }
[[ -d "${HIPBLASLT_TENSILE_LIBPATH:-}" ]] || { echo "缺少 HIPBLASLT_TENSILE_LIBPATH" >&2; exit 2; }

mode="${1:-}"
case "${mode}" in
  rollback|6pr|6pr-check) ;;
  *) echo "Usage: bash run_decode.sh rollback|6pr|6pr-check" >&2; exit 2 ;;
esac
detect_rdma

export VLLM_PLUGINS=hcu_adapter
export HCU_ADAPTER_HOST=vllm
export VLLM_HCU_USE_CUSTOM_OPS=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export HCU_VLLM_MHC_MEGA=1
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HIP_GRAPH_ACCUMULATE_DISPATCH=0
export GPU_MAX_HW_QUEUES=3
export DEEPEP_ENABLE_LL_LAYERED_OPT=1
export ROCSHMEM_BOOTSTRAP_TIMEOUT=1200
export ROCSHMEM_MAX_NUM_CONTEXTS=48
export ROCSHMEM_DISABLE_HDP_FLUSH=1
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost,${PD_PREFILL_IP},${PD_DECODE_IP}}"
export no_proxy="${NO_PROXY}"
export PYTHONUNBUFFERED=1

spec='{"method":"dspark","num_speculative_tokens":5,"moe_backend":"deep_gemm"}'
engram='{"cpu_offload":true,"dp_shared_memory":false,"embedding_across_dp":true}'
kv="$(printf '{"kv_connector":"HcuLayerSplitMooncakeConnector","kv_connector_module_path":"hcu_vllm_das.mooncake_layer_split","kv_role":"kv_consumer","kv_load_failure_policy":"fail","kv_connector_extra_config":{"mooncake_protocol":"rdma","device_name":"%s","hcu_dspark_context":true}}' "${PD_DECODE_IB_DEVICE}")"

echo "decode ${SERVED_NAME} @ ${PD_RDMA_IP}:${PD_DECODE_PORT}  ib=${PD_DECODE_IB_DEVICE}  log=${run_dir}/decode.log"
decode_cmd=(vllm serve "${model}")
if [[ "${mode}" != rollback ]]; then
  spec='{"method":"dspark","num_speculative_tokens":5,"moe_backend":"deep_gemm","draft_sample_method":"probabilistic","rejection_sample_method":"standard","enable_adaptive_verification":false}'
  root="$(realpath -e "${script_dir}/../../../..")"
  rsibox="${root}/rsibox"
  plugin="${root}/vllm-hcu"
  adapter="${root}/adapter-das"
  [[ "${PD_RDMA_IP}" == "${PD_DECODE_IP}" && "${PD_RDMA_HCA}" == "${PD_DECODE_IB_DEVICE}" ]] || {
    echo "Decode RDMA mismatch: ${PD_RDMA_IP} / ${PD_RDMA_HCA}" >&2
    exit 2
  }
  overlay=""
  for repo in DeepEP deepgemm flashmla lightop; do
    [[ -r "${root}/build/logs/${repo}.exit" && "$(<"${root}/build/logs/${repo}.exit")" == 0 ]] || {
      echo "Build not ready: ${repo}" >&2
      exit 2
    }
    overlay+="${root}/build/${repo}/lib:"
  done
  ctl="$(mktemp -d /tmp/agentx-d-rsipod.XXXXXXXX)"
  rsi_env=(env PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
    "PYTHONPATH=${script_dir}/rsipod_boot:${overlay}${plugin}:${adapter}:${plugin}/adapter_extension/src:${rsibox}/repos/vllm/livelab:${rsibox}/core/livelab"
    HCU_DSV41_LL_SHARED_OVERLAP=aux HCU_DSV41_LL_PINNED_LAYOUT=1 HCU_DEEPEP_IPC_FAST=1
    HCU_INT8_HIP_GEMM=1 "HCU_INT8_HIP_CACHE_DIR=${root}/build/int8_hip_cache"
    "RSIPOD_ROOT=${rsibox}" "RSIPOD_KERNEL_DIR=${ctl}" RSIPOD_DP_LIVE=1)
  "${rsi_env[@]}" python3 - "${root}" "${mode}" "${PD_DECODE_PORT}" "${PD_ROUTER_PORT}" <<'PY'
import importlib
import socket
import sys
from pathlib import Path

root = Path(sys.argv[1])
if "adapter.host" not in sys.modules:
    raise SystemExit("RSIPod bootstrap failed")
import adapter.host
import adapter.worker_ext
import hcu_adapter
import hcu_vllm_das
from adapter import dp

for module, directory in ((hcu_adapter, "adapter-das"), (hcu_vllm_das, "vllm-hcu"),
                          (adapter.host, "rsibox"), (adapter.worker_ext, "rsibox")):
    path = Path(module.__file__).resolve()
    if not path.is_relative_to(root / directory):
        raise SystemExit(f"Unexpected import: {path}")
    print(f"{module.__name__}: {path}")
if not dp.enabled() or not hasattr(adapter.worker_ext, "KernelWorkerExtension"):
    raise SystemExit("RSIPod DP extension unavailable")
import torch
from hcu_adapter.kernels import int8_hip_gemm_cpp
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core import DPEngineCoreProc

if not getattr(AsyncLLM, "_rsipod_dp_frontend", False) or not hasattr(DPEngineCoreProc, dp.UTILITY):
    raise SystemExit("RSIPod DP hooks missing")
for name, repo in (("deep_ep.deep_ep_cpp", "DeepEP"), ("deepgemm.op", "deepgemm"),
                   ("flash_mla.cuda", "flashmla"), ("lightop.op", "lightop")):
    path = Path(importlib.import_module(name).__file__).resolve()
    if not path.is_relative_to(root / "build" / repo / "lib"):
        raise SystemExit(f"Unexpected kernel library: {path}")
    print(f"{name}: {path}")
if int8_hip_gemm_cpp._compile_or_load_library() is None:
    raise SystemExit("INT8 HIP GEMM failed to load")
if sys.argv[2] == "6pr":
    for port in sys.argv[3:]:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("0.0.0.0", int(port)))
PY
  if [[ "${mode}" == 6pr-check ]]; then
    rmdir -- "${ctl}"
    exit 0
  fi
  printf 'RSIPod control directory: %s\n' "${ctl}"
  printf '%s\n' "${ctl}" > "${run_dir}/rsipod_ctl"
  decode_cmd=("${rsi_env[@]}" "${decode_cmd[@]}" --api-server-count 1
    --worker-extension-cls adapter.worker_ext.KernelWorkerExtension)
fi
"${decode_cmd[@]}" \
  --served-model-name "${SERVED_NAME}" \
  --tensor-parallel-size 1 \
  --data-parallel-size 8 \
  --enable-expert-parallel \
  --moe-backend deep_gemm \
  --all2all-backend deepep_low_latency \
  --gpu-memory-utilization "${PD_DECODE_MEM}" \
  --block-size 64 \
  --max-num-seqs "${PD_MAX_NUM_SEQS}" \
  --cudagraph-capture-sizes 6 12 18 24 30 36 42 48 60 72 84 96 108 120 144 168 192 216 240 252 \
  --max-model-len "${PD_MAX_MODEL_LEN}" \
  --engram-config "${engram}" \
  --speculative-config "${spec}" \
  --reasoning-parser deepseek_v41 \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 \
  --skip-mm-profiling \
  --host 0.0.0.0 \
  --port "${PD_DECODE_PORT}" \
  --kv-transfer-config "${kv}" \
  > >(tee "${run_dir}/decode.log") 2>&1 &
vllm_pid=$!

prefill_url="http://${PD_PREFILL_IP}:${PD_PREFILL_PORT}"
decode_url="http://127.0.0.1:${PD_DECODE_PORT}"
deadline=$((SECONDS + 3600))
until curl --noproxy '*' -fsS --max-time 5 -o /dev/null "${decode_url}/health"; do
  if (( SECONDS >= deadline )); then
    echo "decode 启动超时" >&2
    kill "${vllm_pid}" 2>/dev/null || true
    exit 1
  fi
  kill -0 "${vllm_pid}" 2>/dev/null || { echo "decode 退出，见 ${run_dir}/decode.log" >&2; exit 1; }
  sleep 5
done

echo "router http://${PD_ROUTER_HOST}:${PD_ROUTER_PORT}  prefill=${prefill_url} bootstrap=${PD_BOOTSTRAP_PORT}"
python3 -u "${script_dir}/pd_proxy.py" \
  --prefill "${prefill_url}" "${PD_BOOTSTRAP_PORT}" \
  --decode "${decode_url}" \
  --host "${PD_ROUTER_HOST}" \
  --port "${PD_ROUTER_PORT}" \
  > >(tee -a "${run_dir}/proxy.log") 2>&1 &
proxy_pid=$!

wait -n "${vllm_pid}" "${proxy_pid}"
status=$?
kill "${vllm_pid}" "${proxy_pid}" 2>/dev/null || true
exit "${status}"
