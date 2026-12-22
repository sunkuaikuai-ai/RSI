#!/usr/bin/env bash
set -euo pipefail
run=$(dirname "$(realpath "$0")")
test "$(hostname -s)" = nmz16
trap 'rc=$?; printf "%s\n" "$rc" > "$run/TRA-115-evaluate.exit"' EXIT
while [[ ! -f "$run/TRA-115.exit" ]]; do
  test ! -f "$run/controller.exit"
  sleep 5
done
test "$(cat "$run/TRA-115.exit")" = 0
python3 "$run/compare.py" TRA-115 baseline-A1,baseline-A2,TRA-115-A3 TRA-115-B1,TRA-115-B2
witness_rc=0
python3 "$run/witness.py" TRA-115 TRA-115-before-witness TRA-115-after-witness \
  hcu_vllm_das.dsv41.sparse_kv_dequant:_rsi_small_q_padded || witness_rc=$?
printf '%s\n' "$witness_rc" > "$run/TRA-115-witness.exit"
bash "$run/stage.sh" accuracy TRA-115-accuracy
