#!/bin/bash
set -euo pipefail

BASE="/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204"
OUT="${BASE}/workspace/ifb/d/verify_mbu90_20261209/base_a4e56b4_bc0e00d"
CONTAINER="vllm_033_1204_test_laibao"
HOST="nmz10"
PORT=6543
SVC_LOG="${OUT}/vllm_server.log"

mkdir -p "${OUT}/torch_profiler"
chmod 777 "${OUT}" "${OUT}/torch_profiler"
chmod +x "${OUT}/inner_serve.sh"

echo "[$(date '+%F %T')] === Checking nmz10 VRAM (0%) and port ${PORT} free ==="
ssh -o ConnectTimeout=10 "${HOST}" "docker exec -i ${CONTAINER} bash -s" <<'REMOTE'
set -euo pipefail
out=$(hy-smi --showmemuse)
printf '%s\n' "$out"
printf '%s\n' "$out" | awk '/HCU\[[0-7]\]/ { if ($NF + 0 != 0) { print "NONZERO_VRAM: " $0 > "/dev/stderr"; exit 2 } }'
python3 - <<'PY'
import socket
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 6543))
print("PORT_6543_FREE")
PY
REMOTE

rm -f "${OUT}/server.pid"

echo "[$(date '+%F %T')] === Starting clean standalone vllm serve on ${HOST}:${PORT} ==="
ssh -o ConnectTimeout=10 "${HOST}" "docker exec -d ${CONTAINER} bash -lc 'setsid bash ${OUT}/inner_serve.sh > ${SVC_LOG} 2>&1'"

sleep 3
echo "[$(date '+%F %T')] Waiting for http://127.0.0.1:${PORT}/health ..."

ready=0
for i in $(seq 1 240); do
  if ssh -o ConnectTimeout=10 "${HOST}" "docker exec ${CONTAINER} curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:${PORT}/health >/dev/null 2>&1"; then
    ready=1
    break
  fi
  if [[ -f "${OUT}/server.pid" ]]; then
    spid=$(cat "${OUT}/server.pid" 2>/dev/null || true)
    if [[ -n "${spid}" ]] && ! ssh -o ConnectTimeout=10 "${HOST}" "docker exec ${CONTAINER} kill -0 ${spid} 2>/dev/null"; then
      echo "[$(date '+%F %T')] ERROR: vllm serve (PID ${spid}) exited before becoming healthy!" >&2
      tail -n 100 "${SVC_LOG}" >&2 || true
      exit 1
    fi
  elif (( i >= 15 )); then
    # If inner_serve failed during precheck or preload, check log
    if ! ssh -o ConnectTimeout=10 "${HOST}" "docker exec ${CONTAINER} pgrep -f '${OUT}/inner_serve.sh' >/dev/null 2>&1"; then
      echo "[$(date '+%F %T')] ERROR: inner_serve.sh exited before writing server.pid!" >&2
      tail -n 100 "${SVC_LOG}" >&2 || true
      exit 1
    fi
  fi
  if (( i % 6 == 0 )); then
    echo "[$(date '+%F %T')] Still starting (elapsed ~$((i * 10))s)..."
    tail -n 5 "${SVC_LOG}" 2>/dev/null || true
  fi
  sleep 10
done

if [[ "${ready}" != "1" ]]; then
  echo "[$(date '+%F %T')] ERROR: Service failed to become healthy within 40 min" >&2
  tail -n 100 "${SVC_LOG}" >&2 || true
  if [[ -f "${OUT}/server.pid" ]]; then
    spid=$(cat "${OUT}/server.pid" 2>/dev/null || true)
    if [[ -n "${spid}" ]]; then
      ssh -o ConnectTimeout=10 "${HOST}" "docker exec ${CONTAINER} bash -lc 'kill -TERM -- -${spid} 2>/dev/null || kill -TERM ${spid} 2>/dev/null || true'"
    fi
  fi
  exit 2
fi

spid=$(cat "${OUT}/server.pid" 2>/dev/null || echo unknown)
echo "[$(date '+%F %T')] Service HEALTH_OK! server_pid=${spid}"
ssh -o ConnectTimeout=10 "${HOST}" "docker exec ${CONTAINER} curl --noproxy '*' -fsS --max-time 5 http://127.0.0.1:${PORT}/v1/models" > "${OUT}/models.json"
cat "${OUT}/models.json"
echo ""
