#!/usr/bin/env bash
set -euo pipefail
[[ $(hostname -s) == nmz30 ]]
identity=$(realpath -- "${1:?Pass the fresh nmz30 service-identity.json}")
[[ -s $identity ]]
shadow_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
ws=$(realpath -- "$shadow_dir/../../../../..")
rsi=${ws%/worktrees/*}/data/frameworks/rsibox
for path in /tmp/laibao-nmz30-perf.lock /tmp/laibao-nmz30-vllm-1659.lock; do
  exec {lock_fd}<>"$path"
  flock -n "$lock_fd" || { printf 'LOCK BUSY %s\n' "$path" >&2; exit 75; }
  printf 'LOCK HELD %s\n' "$path"
done
run=$(mktemp -d "$shadow_dir/shadow-nmz30-TRA-80-retry-$(date +%Y%m%d_%H%M%S)-XXXXXXXX")
printf 'TRA-80 run %s\n' "$run"
exec > >(tee "$run/run.log") 2>&1
trap 'status=$?; printf "%s\n" "$status" > "$run/run.exit"' EXIT
cp -- "$identity" "$run/service-identity.json"
docker exec -w "$ws" vllm_033_1126_laibao \
  env PYTHONPATH="$rsi/repos/vllm/livelab:$rsi/core/livelab" PYTHONDONTWRITEBYTECODE=1 \
  RPS_EXPECTED_NODE=nmz30 TRA80_SHADOW_OWNER_RUN=1 \
  python3 -u "$shadow_dir/shadow_tra80.py" "$run" --execute
