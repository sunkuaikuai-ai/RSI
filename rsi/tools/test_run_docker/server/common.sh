# Common runtime for the automation's Prefill and Decode service scripts.
server_die() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 1
}

setup_server() {
    adapter_root="$BASE_ROOT/adapter-das"
    plugin_root="$BASE_ROOT/vllm-hcu"
    plugin_src="$plugin_root/adapter_extension/src"
    local plugin_site="$SERVER_ASSETS/plugin-site"
    cd -- "$BASE_ROOT/workspace"
    [[ -r "$plugin_site/hcu_vllm_das_plugin-0.33.0.dist-info/entry_points.txt" ]] ||
        server_die "找不到自动化 Plugin 入口点元数据：$plugin_site"
    export PYTHONPATH="$plugin_root:$adapter_root:$plugin_src:$plugin_site"
    export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
    export VLLM_PLUGINS=hcu_adapter HCU_ADAPTER_HOST=vllm

    command -v setsid >/dev/null || server_die '找不到 setsid 可执行文件'
    command -v vllm >/dev/null || server_die '找不到 vllm 可执行文件'
    python3 - "$adapter_root" "$plugin_src" <<'PY'
import importlib.metadata as metadata
import importlib.util
from pathlib import Path
import sys

for name, root in zip(('hcu_adapter', 'hcu_vllm_das'), sys.argv[1:]):
    spec = importlib.util.find_spec(name)
    if spec is None or Path(root).resolve() not in Path(spec.origin).resolve().parents:
        sys.exit('错误：未加载 Base 源码: {}'.format(name))
entry_points = metadata.entry_points()
group = 'vllm.general_plugins'
plugins = entry_points.select(group=group) if hasattr(entry_points, 'select') else entry_points.get(group, ())
if not any(ep.name == 'hcu_adapter' for ep in plugins):
    sys.exit('错误：容器缺少 hcu_adapter 的 vLLM 入口')
PY
}

# Select Gloo's role-specific subnet and retain the existing NCCL/UCX ordering.
configure_rdma() {
    local network_config
    network_config=$(
        { LC_ALL=C ibdev2netdev && LC_ALL=C ifconfig; } | awk -v gloo_subnet="$1" '
          $2 == "port" && $4 == "==>" && $6 == "(Up)" {
            hca[$5] = $1
            port[$5] = $3
            next
          }
          /^[^[:space:]]/ { iface = $1; sub(/:$/, "", iface) }
          $1 == "inet" && (iface in hca) { ipv4[iface] = $2 }
          END {
            count = split("12.12.12 13.13.3 13.13.4 13.13.1 13.13.2 13.13.7 13.13.8 13.13.5 13.13.6", subnets)
            for (i = 1; i <= count; i++) {
              for (iface in ipv4) {
                if (index(ipv4[iface], subnets[i] ".") != 1) continue
                nccl_ifaces = nccl_ifaces (nccl_ifaces ? "," : "") iface
                if (!seen_hca[hca[iface]]++)
                  nccl_hcas = nccl_hcas (nccl_hcas ? "," : "") hca[iface]
                if (!ucx) ucx = hca[iface] ":" port[iface]
                if (!gloo || subnets[i] == gloo_subnet) gloo = iface
              }
            }
            if (!gloo) exit 1
            print gloo, ipv4[gloo], nccl_ifaces, nccl_hcas, ucx
          }
        '
    ) || server_die '无法通过 ibdev2netdev 和 ifconfig 找到通信网段内带 IPv4 的活动 RDMA 端口'
    read -r GLOO_SOCKET_IFNAME VLLM_HOST_IP NCCL_SOCKET_IFNAME NCCL_IB_HCA UCX_NET_DEVICES <<< "$network_config"
    export GLOO_SOCKET_IFNAME VLLM_HOST_IP NCCL_SOCKET_IFNAME NCCL_IB_HCA UCX_NET_DEVICES
}

launch_vllm() {
    local model_path="$1" host="$2" port="$3" adapter_commit plugin_commit
    shift 3
    local -a flags=("$@" --host "$host" --port "$port" --served-model-name "$SERVED_MODEL_NAME")
    if [[ "${RUN_DOCKER_PROFILE:-0}" == 1 ]]; then
        flags+=(--profiler-config "${RUN_DOCKER_PROFILE_CONFIG:?}")
        if [[ "$serve_action" != --check ]]; then
            mkdir -p -- "${RUN_DOCKER_PROFILE_ROLE_DIR:?}"
            printf '[profile] 全栈 Torch profiler，输出 %s\n' "$RUN_DOCKER_PROFILE_ROLE_DIR"
        fi
    fi

    [[ -r "$model_path/config.json" ]] || server_die "模型目录不可读：$model_path"
    # The container runs with a different UID from the owner of these two bind-mounted worktrees.
    adapter_commit=$(git -c "safe.directory=$adapter_root" -C "$adapter_root" rev-parse HEAD)
    plugin_commit=$(git -c "safe.directory=$plugin_root" -C "$plugin_root" rev-parse HEAD)
    [[ "$adapter_commit" == "$EXPECTED_ADAPTER" && "$plugin_commit" == "$EXPECTED_PLUGIN" ]] ||
        server_die '提交后 Base 版本发生变化，停止本次验证'
    printf '[server] model=%s HIP_VISIBLE_DEVICES=%s host_ip=%s rdma=%s\n' \
        "$model_path" "$HIP_VISIBLE_DEVICES" "$VLLM_HOST_IP" "$UCX_NET_DEVICES"
    printf '[server] Adapter %s\n[server] Plugin %s\n' "$adapter_commit" "$plugin_commit"
    local -a launcher=()
    if [[ -n "${SERVER_NUMA_NODES:-}" ]]; then
        command -v numactl >/dev/null || server_die '找不到 numactl 可执行文件'
        launcher=(numactl "--cpunodebind=$SERVER_NUMA_NODES" "--interleave=$SERVER_NUMA_NODES")
        "${launcher[@]}" true || server_die "NUMA 绑定失败：$SERVER_NUMA_NODES"
    fi
    printf '[server] launch:'
    printf ' %q' "${launcher[@]}" vllm serve "$model_path" "${flags[@]}"
    printf '\n'
    [[ "$serve_action" != --check ]] || return 0
    exec "${launcher[@]}" vllm serve "$model_path" "${flags[@]}"
}

mooncake_config() {
    python3 - "$1" "$2" "${UCX_NET_DEVICES%:*}" "${3:-0}" <<'PY'
import json
import sys
role, port, device, dspark_context = sys.argv[1:]
extra = {'mooncake_protocol': 'rdma', 'device_name': device}
if dspark_context == '1':
    extra['hcu_dspark_context'] = True
config = {
    'kv_connector': 'HcuLayerSplitMooncakeConnector',
    'kv_connector_module_path': 'hcu_vllm_das.mooncake_layer_split',
    'kv_role': role,
    'kv_port': int(port),
    'kv_connector_extra_config': extra,
}
if dspark_context == '1':
    config['kv_load_failure_policy'] = 'fail'
print(json.dumps(config))
PY
}

serve_action=${1:-}
