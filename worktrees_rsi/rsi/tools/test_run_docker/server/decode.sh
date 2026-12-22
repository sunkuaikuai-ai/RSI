#!/usr/bin/env bash
set -euo pipefail

# BW1101 144G W4A8 Decode，四卡 DP4/EP4。
export HIP_VISIBLE_DEVICES="$D_HIP_DEVICES"
if [[ "$SERVER_MODE" == pd && "$P_IP" == "$D_IP" ]]; then
    export HIP_VISIBLE_DEVICES="$D_COLOCATED_HIP_DEVICES"
fi
export VLLM_HCU_USE_CUSTOM_OPS=1
export VLLM_HCU_DSV41_FP8_INDEXER_REFERENCE=0
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_BREAKABLE_CUDAGRAPH=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export HIP_GRAPH_ACCUMULATE_DISPATCH=0
export NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"
export ROCSHMEM_BOOTSTRAP_TIMEOUT=1200
export GPU_MAX_HW_QUEUES=3
export ROCSHMEM_MAX_NUM_CONTEXTS=48
export ROCSHMEM_DISABLE_HDP_FLUSH=1
export DEEPEP_ENABLE_LL_LAYERED_OPT=1

setup_server
configure_rdma 13.13.3

max_model_len=262144
if [[ "$SERVER_MODE" == pd ]]; then
    # Layer Split 严格比对两端 KV schema，D 的上下文长度必须与 P 一致。
    max_model_len="$PD_MAX_MODEL_LEN"
    unset VLLM_HCU_DSPARK_ALLOW_DECODE_BENCH
    # 两端都带 DSpark：D 端 speculative 与 P 端对称（真实拒绝采样，不用 synthetic），
    # 草稿页通过 hcu_dspark_context 与 P 端一一对应。
    mode_args=(
        --enable-auto-tool-choice
        --tool-call-parser deepseek_v41
        --attention-config '{"indexer_kv_dtype":"mxfp4"}'
        --speculative-config '{"method":"dspark","num_speculative_tokens":5,"moe_backend":"deep_gemm"}'
        --kv-transfer-config "$(mooncake_config kv_consumer "$D_KV_PORT" 1)"
    )
else
    export VLLM_HCU_DSPARK_ALLOW_DECODE_BENCH=1
    mode_args=(
        --attention-config '{"indexer_kv_dtype":"fp8"}'
        --speculative-config '{"method":"dspark","num_speculative_tokens":5,"moe_backend":"deep_gemm","rejection_sample_method":"synthetic","synthetic_acceptance_rates":[0.6,0.6,0.6,0.6,0.6]}'
        --kv-transfer-config '{"kv_connector":"DecodeBenchConnector","kv_role":"kv_both","kv_connector_extra_config":{"fill_mean":0.0,"fill_std":0.0}}'
    )
fi

launch_vllm "$D_MODEL_PATH" "$D_IP" "$D_PORT" \
    --tensor-parallel-size 1 \
    --data-parallel-size 4 \
    --prefill-context-parallel-size 1 \
    --enable-expert-parallel \
    --moe-backend deep_gemm \
    --all2all-backend deepep_low_latency \
    --gpu-memory-utilization 0.85 \
    --block-size 64 \
    --max-num-seqs 256 \
    --cudagraph-capture-sizes 6 12 18 24 30 36 42 48 60 72 84 96 108 120 144 168 192 216 240 252 \
    --max-model-len "$max_model_len" \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":false,"embedding_across_dp":true}' \
    --no-enable-prefix-caching \
    --reasoning-parser deepseek_v41 \
    --skip-mm-profiling \
    "${mode_args[@]}"
