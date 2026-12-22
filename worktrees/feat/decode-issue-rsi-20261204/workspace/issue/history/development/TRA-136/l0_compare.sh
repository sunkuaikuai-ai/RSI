#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P)
lane=$(cd "$d/../_lanes/TRA-136" && pwd -P)
out=${1:?output directory}
out=$(cd "$out" && pwd -P)
[[ $out == "$d" || $out == "$d/"* ]] || exit 2
for mode in base final; do
    repo="$lane/adapter-das"
    if [[ $mode == base ]]; then repo="$lane/build_lightop/base/adapter-das"; fi
    rc=0
    (cd "$repo" && PYTHONDONTWRITEBYTECODE=1 "${L0_PYTHON:-python3.11}" -B ci/l0_gate.py --strict) > "$out/l0_${mode}_strict.log" 2>&1 || rc=$?
    echo "exit_code=$rc" >> "$out/l0_${mode}_strict.log"
    grep -q '^l0 gate: scanned' "$out/l0_${mode}_strict.log"
    grep -Eq '^l0 gate: (RED|GREEN)' "$out/l0_${mode}_strict.log"
done
diff -u <(grep -E '^(FAIL|WARN|exit_code)' "$out/l0_base_strict.log") <(grep -E '^(FAIL|WARN|exit_code)' "$out/l0_final_strict.log")
