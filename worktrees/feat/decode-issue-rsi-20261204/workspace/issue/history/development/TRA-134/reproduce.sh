#!/usr/bin/env bash
# Invoke from any directory. All output and build products stay in TRA-134.
set -euo pipefail
dev=$(cd "$(dirname "$0")" && pwd -P)
lane=$(cd "$dev/../_lanes/TRA-134" && pwd -P)
cd "$lane"
run=$(mktemp -d "$dev/reproduce.XXXXXX")
for repo in flashmla lightop adapter-das; do
    mkdir -p "$lane/verify_base/$repo"
    git -C "$repo" archive phase2-base | tar -x -C "$lane/verify_base/$repo"
done
"$dev/remote.sh" build env TRA134_SOURCE=base bash "$dev/build.sh" all > "$run/base-build.log" 2>&1
for repo in flashmla lightop; do
    package=$repo
    if [[ "$repo" == flashmla ]]; then package=flash_mla; fi
    cp "py_overlay/base/$package"/_tra134*.so "build_$repo/"
done
# Use the clean overlay even when starting without an existing candidate installation.
run_base() {
    "$dev/remote.sh" gpu timeout 1800 python3 -c '
import runpy, sys
from pathlib import Path
script = Path(sys.argv[1])
sys.argv = sys.argv[1:]
sys.path[:0] = [str(script.parent), str(Path("py_overlay/base").resolve()),
                str(Path("verify_base/adapter-das").resolve())]
runpy.run_path(str(script), run_name="__main__")' "$@"
}
run_base "$dev/bench.py" --profile > "$run/base.log" 2>&1
run_base "$dev/cold_gate.py" base > "$run/base_cold.log" 2>&1
"$dev/remote.sh" build bash "$dev/build.sh" all > "$run/opt-build.log" 2>&1
for track in A B; do
    "$dev/remote.sh" gpu timeout 900 python3 "$dev/l1.py" "$track" > "$run/l1_$track.log" 2>&1
done
for variant in base opt; do
    "$dev/remote.sh" gpu timeout 900 python3 "$dev/graph_gate.py" "$variant" > "$run/graph_$variant.log" 2>&1
done
"$dev/remote.sh" gpu timeout 1800 python3 "$dev/bench.py" --profile > "$run/opt.log" 2>&1
"$dev/remote.sh" gpu timeout 1800 python3 "$dev/cold_gate.py" opt > "$run/opt_cold.log" 2>&1
for variant in base opt; do
    "$dev/remote.sh" gpu timeout 1200 python3 "$dev/cold_gate.py" "$variant" --trace-alloc > "$run/hip_alloc_$variant.log" 2>&1
done
"$dev/remote.sh" gpu timeout 900 python3 "$dev/metadata_reuse.py" > "$run/metadata_reuse.log" 2>&1
"$dev/remote.sh" gpu timeout 900 python3 "$dev/shared_bench.py" > "$run/shared.log" 2>&1
"$dev/units.sh" "$run"
python3 "$dev/resources.py" > "$run/resources.csv"
"$dev/export.sh" "$run" > "$run/apply_check.log" 2>&1
for variant in base opt; do
    repo=adapter-das
    if [[ "$variant" == base ]]; then repo=verify_base/adapter-das; fi
    status=0
    "$dev/remote.sh" build python3 "$repo/ci/l0_gate.py" --strict > "$run/l0_$variant.log" 2>&1 || status=$?
    echo "$status" > "$run/l0_$variant.exit"
done
cmp "$run/l0_base.exit" "$run/l0_opt.exit"
cmp "$run/l0_base.log" "$run/l0_opt.log"
echo "Evidence in $run"
