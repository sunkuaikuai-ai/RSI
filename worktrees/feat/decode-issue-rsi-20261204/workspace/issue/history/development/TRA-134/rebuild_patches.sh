#!/usr/bin/env bash
set -euo pipefail
dev=$(cd "$(dirname "$0")" && pwd -P)
lane=$(cd "$dev/../_lanes/TRA-134" && pwd -P)
cd "$lane"
audit_dir=$(mktemp -d "$lane/build_flashmla/audit.XXXXXX")
id=${audit_dir##*/}
for repo in flashmla lightop; do
    tree="build_$repo/$id/source"
    mkdir -p "$tree"
    git -C "$repo" archive phase2-base | tar -x -C "$tree"
    patch="$dev/${repo}_inc.patch"
    GIT_CEILING_DIRECTORIES="$lane/build_$repo/$id" git -C "$tree" apply --check "$patch"
    GIT_CEILING_DIRECTORIES="$lane/build_$repo/$id" git -C "$tree" apply "$patch"
done
"$dev/remote.sh" build env TRA134_SOURCE=patch-audit TRA134_AUDIT_ID="$id" bash "$dev/build.sh" all
python3 "$dev/audit_code.py" "$id"
# Optional correctness and Cold-L2 replay on the reconstructed extension.
if [[ -n "${1:-}" ]]; then
    output=$(cd "$1" && pwd -P)
    [[ "$output/" == "$dev/"* ]]
    "$dev/remote.sh" gpu timeout 900 python3 "$dev/run_patch_audit.py" "$id" "$dev/l1.py" B > "$output/rebuild_l1_b.log" 2>&1
    "$dev/remote.sh" gpu timeout 1200 python3 "$dev/run_patch_audit.py" "$id" pytest -p no:cacheprovider --basetemp="$lane/ext_cache/pytest_audit_fp4" -q \
        lightop/test/ci_tests/test_paged_mqa_logits_fp4.py lightop/test/ci_tests/test_paged_mqa_logits_fp4_metadata.py > "$output/rebuild_fp4_units.log" 2>&1
    "$dev/remote.sh" gpu timeout 1200 python3 "$dev/run_patch_audit.py" "$id" "$dev/cold_gate.py" opt > "$output/rebuild_cold.log" 2>&1
fi
