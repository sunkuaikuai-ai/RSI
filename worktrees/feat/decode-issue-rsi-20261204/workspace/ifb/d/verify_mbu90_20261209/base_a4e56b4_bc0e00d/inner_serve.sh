#!/bin/bash
set -euo pipefail
umask 000

BASE="/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204"
OUT="${BASE}/workspace/ifb/d/verify_mbu90_20261209/base_a4e56b4_bc0e00d"
PROF_DIR="${OUT}/torch_profiler"

mkdir -p "${OUT}" "${PROF_DIR}"
chmod 777 "${OUT}" "${PROF_DIR}" 2>/dev/null || true

source "${BASE}/workspace/ifb/runtime.sh"

export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_HCU_USE_CUSTOM_OPS=1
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
export VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random
export HCU_DSV41_LL_SHARED_OVERLAP=aux
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False,max_split_size_mb:256}"
export LD_LIBRARY_PATH="/public2/home/laibao/hyhal-lib-share:/opt/dtk/.hyhal/lib:/opt/dtk/.hyhal/lib64:/opt/dtk/.hyhal/rocm_smi/lib:/opt/dtk/.hyhal/hydm/lib:${LD_LIBRARY_PATH:-}"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export VLLM_PLUGINS=hcu_adapter
export HCU_ADAPTER_HOST=vllm
export PRELOAD_WEIGHTS=1
unset AMD_SERIALIZE_KERNEL

ifb_configure_rdma 13.13.3

export PYTHONPATH="${BASE}/adapter-das:${BASE}/vllm-hcu/adapter_extension/src:${BASE}/workspace/ifb/assets/prof_p/plugin-site:${PYTHONPATH:-}"

# Pre-launch verification: ensure modules load from updated main worktrees and PR #303 / TRA-108 code is active
python3 - "${BASE}" <<'PY'
import importlib.metadata as metadata
import inspect
from pathlib import Path
import socket
import sys

base = Path(sys.argv[1]).resolve()

import hcu_vllm_das.moe.ct_w4a8_overlap as overlap
import hcu_adapter.kernels.int8_scaled_mm_cpp as int8_cpp
import hcu_adapter.bridges.vllm_scaled_mm as scaled_mm
import vllm

overlap_path = Path(overlap.__file__).resolve()
int8_py_path = Path(int8_cpp.__file__).resolve()
int8_cpp_path = int8_py_path.with_suffix(".cpp")
scaled_mm_path = Path(scaled_mm.__file__).resolve()

expected_overlap = (base / "vllm-hcu/adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_overlap.py").resolve()
expected_int8 = (base / "adapter-das/hcu_adapter/kernels/int8_scaled_mm_cpp.py").resolve()
expected_scaled_mm = (base / "adapter-das/hcu_adapter/bridges/vllm_scaled_mm.py").resolve()

assert overlap_path == expected_overlap, f"Unexpected ct_w4a8_overlap: {overlap_path} != {expected_overlap}"
assert overlap.shared_mode() == "aux", f"Unexpected shared_mode: {overlap.shared_mode()}"
assert int8_py_path == expected_int8, f"Unexpected int8_scaled_mm_cpp: {int8_py_path} != {expected_int8}"
assert scaled_mm_path == expected_scaled_mm, f"Unexpected vllm_scaled_mm: {scaled_mm_path} != {expected_scaled_mm}"

cpp_src = int8_cpp_path.read_text()
for marker in ("capture_spares", "retire_graph_handle", "max_capture_handles", "capture_handle"):
    assert marker in cpp_src, f"Missing PR #303 marker {marker!r} in {int8_cpp_path}"
py_src = inspect.getsource(int8_cpp.try_scaled_mm)
assert "is_current_stream_capturing" in py_src, "Missing capture check in try_scaled_mm"

# Verify port 6543 is free
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    probe.bind(("127.0.0.1", 6543))

print(f"PRECHECK_OK vllm={metadata.version('vllm')} ({vllm.__file__})")
print(f"PRECHECK_OK ct_w4a8_overlap={overlap_path} mode={overlap.shared_mode()}")
print(f"PRECHECK_OK int8_scaled_mm_cpp={int8_py_path} pr303_markers=OK")
print(f"PRECHECK_OK vllm_scaled_mm={scaled_mm_path}")
PY

d_model_path=/model/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head
[[ -f "${d_model_path}/config.json" ]] || ifb_die "找不到权重：${d_model_path}"
ifb_preload_weights "${d_model_path}"

capture_sizes=(6 12 18 24 30 36 42 48 60 72 84 96 108 120 144 168 192 216 240 252)

printf '%s\n' "$$" > "${OUT}/server.pid"

exec vllm serve "${d_model_path}" \
  --tensor-parallel-size 1 \
  --data-parallel-size 8 \
  --enable-expert-parallel \
  --moe-backend deep_gemm \
  --all2all-backend deepep_low_latency \
  --gpu-memory-utilization 0.85 \
  --block-size 64 \
  --max-num-seqs 256 \
  --max-model-len 262144 \
  --cudagraph-capture-sizes "${capture_sizes[@]}" \
  --engram-config '{"cpu_offload": true, "dp_shared_memory": false, "embedding_across_dp": true}' \
  --no-enable-prefix-caching \
  --reasoning-parser deepseek_v41 \
  --skip-mm-profiling \
  --served-model-name dsv41-flash-d \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"moe_backend":"deep_gemm","rejection_sample_method":"synthetic","synthetic_acceptance_rates":[0.6,0.6,0.6,0.6,0.6]}' \
  --kv-transfer-config '{"kv_connector":"DecodeBenchConnector","kv_role":"kv_both","kv_connector_extra_config":{"fill_mean":0.0,"fill_std":0.0}}' \
  --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"${PROF_DIR}\",\"torch_profiler_with_stack\":false,\"torch_profiler_record_shapes\":false,\"torch_profiler_with_memory\":false,\"torch_profiler_dump_cuda_time_total\":false,\"ignore_frontend\":true,\"wait_iterations\":2,\"warmup_iterations\":1,\"active_iterations\":5,\"delay_iterations\":0,\"max_iterations\":0}" \
  --api-server-count 1 \
  --host 127.0.0.1 \
  --port 6543
