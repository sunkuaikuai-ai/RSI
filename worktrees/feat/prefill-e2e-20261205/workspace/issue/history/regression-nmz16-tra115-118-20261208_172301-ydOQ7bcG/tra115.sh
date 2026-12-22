#!/usr/bin/env bash
set -euo pipefail
run=$(dirname "$(realpath "$0")")
ws=$(realpath "$run/../../..")
rsi=${ws%/worktrees/*}/data/frameworks/rsibox
test "$(hostname -s)" = nmz16
trap 'rc=$?; printf "%s\n" "$rc" > "$run/TRA-115.exit"' EXIT
while [[ ! -f "$run/baseline.exit" ]]; do
  test ! -f "$run/controller.exit"
  sleep 5
done
test "$(cat "$run/baseline.exit")" = 0
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$rsi/core/livelab" python3 "$run/plan.py" 115 "$run/TRA-115-plan.json"
bash "$run/stage.sh" txn TRA-115-install "$run/TRA-115-plan.json"
bash "$run/stage.sh" round TRA-115-warmup
bash "$run/stage.sh" prove TRA-115-before-witness
bash "$run/stage.sh" round TRA-115-B1
bash "$run/stage.sh" prove TRA-115-after-witness
bash "$run/stage.sh" undo TRA-115-off
bash "$run/stage.sh" round TRA-115-A3
bash "$run/stage.sh" txn TRA-115-reapply "$run/TRA-115-plan.json"
bash "$run/stage.sh" round TRA-115-B2
