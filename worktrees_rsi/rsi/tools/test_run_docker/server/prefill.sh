#!/usr/bin/env bash
set -euo pipefail

# BW1101 144G W4A8 Prefill，四卡 PCP4/EP4。
export HIP_VISIBLE_DEVICES="$P_HIP_DEVICES"
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_ROCM_USE_AITER_MOE=0
export VLLM_HCU_DSV41_PCP_ATTENTION=1
export HCU_VLLM_PCP_IMPL=native
# 文档最佳实践显式导出：本容器的 deepgemm 版本不满足 _supports_mega_default()，默认路径不会开。
export HCU_VLLM_MHC_MEGA=1
max_model_len=81920
max_batched_tokens=65536
if [[ "$SERVER_MODE" == pd ]]; then
    max_model_len="$PD_MAX_MODEL_LEN"
    max_batched_tokens="$PD_P_MAX_BATCHED_TOKENS"
    export VLLM_DEEPEP_BUFFER_SIZE_MB="$PD_P_DEEPEP_BUFFER_SIZE_MB"
    export PYTORCH_CUDA_ALLOC_CONF='max_split_size_mb:256'
else
    export AITER_MHC_POST_KERNEL=v3
    # The standalone Prefill profile uses a larger token budget and HT buffer.
    export VLLM_DEEPEP_BUFFER_SIZE_MB=4096
    export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:False,max_split_size_mb:256'
fi
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32
export ROCSHMEM_GDR_DISABLE_XDP=1
export ROCSHMEM_MAX_NUM_CONTEXTS=48
export ROCSHMEM_BOOTSTRAP_TIMEOUT=1200
export NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"
export ROCBLAS_TENSILE_LIBPATH="$SERVER_ASSETS/dpsk-v41-dp8ep8-lib"
expert_map="$P_EXPERT_MAP"

setup_server
# 文档最佳实践：P 端只走 12.12.12 单口收发 KV，D 端才用多口。
configure_rdma 12.12.12
export NCCL_SOCKET_IFNAME="$GLOO_SOCKET_IFNAME"
export NCCL_IB_HCA="${UCX_NET_DEVICES%%:*}"
[[ -r "$expert_map" ]] || server_die "找不到 P 端 EPLB 映射：$expert_map"
[[ -r "$ROCBLAS_TENSILE_LIBPATH/TensileLibrary_lazy_gfx938.dat" ]] ||
    server_die "找不到 P 端 rocBLAS 调优库：$ROCBLAS_TENSILE_LIBPATH"

# PD listens on all interfaces and uses the selected 12.12.12 address for KV transfer.
host_bind="$P_IP"
if [[ "$SERVER_MODE" == pd ]]; then
    host_bind=0.0.0.0
    export NO_PROXY="$NO_PROXY,$VLLM_HOST_IP" no_proxy="$no_proxy,$VLLM_HOST_IP"
    export VLLM_MOONCAKE_BOOTSTRAP_PORT="$P_BOOTSTRAP_PORT"
    printf '[server] Mooncake bootstrap port=%s\n' "$VLLM_MOONCAKE_BOOTSTRAP_PORT"
    printf '[server] Prefill DeepEP buffer=%s MiB, allocator=%s\n' "$VLLM_DEEPEP_BUFFER_SIZE_MB" "$PYTORCH_CUDA_ALLOC_CONF"
    # 两端都带 DSpark：P/D 的 speculative 与草稿上下文必须对称，
    # 双方都在 mooncake extra config 里声明 hcu_dspark_context，草稿页才比对得上。
    # Mooncake requires matching Indexer KV page formats on both PD roles.
    mode_args=(
        --enable-auto-tool-choice
        --tool-call-parser deepseek_v41
        --no-async-scheduling
        --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true,"moe_backend":"deep_gemm"}'
        --attention-config '{"indexer_kv_dtype":"mxfp4"}'
        --kv-transfer-config "$(mooncake_config kv_producer "$P_KV_PORT" 1)"
    )
else
    mode_args=(--speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true,"moe_backend":"deep_gemm"}')
fi

launch_vllm "$P_MODEL_PATH" "$host_bind" "$P_PORT" \
    --quantization compressed-tensors \
    --dtype bfloat16 \
    --tensor-parallel-size 1 \
    --data-parallel-size 1 \
    --prefill-context-parallel-size 4 \
    --language-model-only \
    --enable-expert-parallel \
    --expert-placement-strategy linear \
    --moe-backend deep_gemm \
    --all2all-backend deepep_high_throughput \
    --enforce-eager \
    --gpu-memory-utilization 0.9 \
    --block-size 64 \
    --max-num-seqs 128 \
    --max-num-batched-tokens "$max_batched_tokens" \
    --max-model-len "$max_model_len" \
    --enable-chunked-prefill \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":false,"embedding_across_dp":false,"use_thp":false}' \
    --additional-config "{\"hcu_static_eplb\":{\"num_redundant_experts\":32,\"static_dispatch_policy\":\"locality_fair\",\"expert_map_path\":\"$expert_map\"},\"hcu_dsv41_w4a8_ht_fixed_capacity\":true,\"hcu_dsv41_w4a8_ht_sender_int8\":true}" \
    --no-enable-prefix-caching \
    --swa-bounded-replay \
    --enable-layer-split \
    --reasoning-parser deepseek_v41 \
    "${mode_args[@]}"
