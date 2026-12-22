"""Read vLLM's per-engine benchmark settings from its HTTP endpoints."""

import json
import os
import re
import sys
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener


def server_config(base_url):
    headers = {}
    if api_key := os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = f"Bearer {api_key}"
    opener = build_opener(ProxyHandler({}))

    def read(path):
        try:
            with opener.open(Request(base_url.rstrip("/") + path, headers=headers), timeout=5) as response:
                return response.read().decode()
        except (URLError, TimeoutError):
            return ""

    try:
        config = json.loads(read("/server_info?config_format=json")).get("vllm_config")
    except (AttributeError, ValueError):
        config = None
    config = config if isinstance(config, dict) else {}
    parallel = config.get("parallel_config") or {}
    scheduler = config.get("scheduler_config") or {}
    cache = config.get("cache_config") or {}
    connector = config.get("kv_transfer_config") or {}

    cache_metrics = []
    engines = set()
    for line in read("/metrics").splitlines():
        if line.startswith(("vllm:cache_config_info{", "vllm:num_requests_running{")):
            labels = dict(re.findall(r'(\w+)="([^"\\]*)"', line))
            if engine := labels.get("engine"):
                engines.add(engine)
            if line.startswith("vllm:cache_config_info{"):
                cache_metrics.append(labels)

    capacities = [
        int(value) for labels in cache_metrics
        if (value := labels.get("kv_cache_size_tokens", "")).isdigit() and int(value) > 0
    ]
    block_sizes = [
        int(value) for labels in cache_metrics
        if (value := labels.get("block_size", "")).isdigit() and int(value) > 0
    ]
    return {
        "DP_SIZE": parallel.get("data_parallel_size") or len(engines) or None,
        "MAX_TOTAL_TOKENS": min(capacities, default=cache.get("kv_cache_size_tokens")),
        "MAX_RUNNING_REQUESTS": scheduler.get("max_num_seqs"),
        "TP_SIZE": parallel.get("tensor_parallel_size"),
        "PP_SIZE": parallel.get("pipeline_parallel_size"),
        "ATTN_CP_SIZE": parallel.get("decode_context_parallel_size"),
        "ENABLE_EXPERT_PARALLEL": parallel.get("enable_expert_parallel"),
        "KV_CACHE_DTYPE": cache.get("cache_dtype") or next(
            (labels["cache_dtype"] for labels in cache_metrics if "cache_dtype" in labels), None
        ),
        "GPU_MEMORY_UTILIZATION": cache.get("gpu_memory_utilization"),
        "CACHE_BLOCK_SIZE": max(block_sizes, default=cache.get("block_size")),
        "KV_CONNECTOR": (connector.get("kv_connector") or "none") if config else None,
    }


if __name__ == "__main__":
    for key, value in server_config(sys.argv[1]).items():
        if value is not None and value != "":
            print(f"{key}={value}")
