#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$ROUTER_SITE"
export PYTHONDONTWRITEBYTECODE=1
export LD_PRELOAD="$ROUTER_LIB_DIR/libcrypto.so.1.1 $ROUTER_LIB_DIR/libssl.so.1.1"
if [[ ${1:-} == --check ]]; then
    for file in "$ROUTER_SITE/vllm-router" "$ROUTER_LIB_DIR/libcrypto.so.1.1" "$ROUTER_LIB_DIR/libssl.so.1.1"; do
        [[ -r "$file" ]] || { printf 'Router 依赖不可读: %s\n' "$file" >&2; exit 1; }
    done
    exec python3 "$ROUTER_SITE/vllm-router" --help >/dev/null
fi

exec python3 "$ROUTER_SITE/vllm-router" \
    --vllm-pd-disaggregation \
    --kv-connector mooncake \
    --policy round_robin \
    --intra-node-data-parallel-size 1 \
    --prefill "http://$P_IP:$P_PORT" "$P_BOOTSTRAP_PORT" \
    --decode "http://$D_IP:$D_PORT" \
    --host "$D_IP" --port "$ROUTER_PORT" \
    --prometheus-port "$ROUTER_METRICS_PORT" \
    --request-timeout-secs 1800 \
    --log-level info
