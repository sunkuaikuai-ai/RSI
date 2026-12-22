#!/usr/bin/env bash
set -euo pipefail
out=$(cd "$(dirname "$0")" && pwd -P)
lane=$(cd "$out/../_lanes/TRA-136" && pwd -P)
for repo in adapter-das vllm-hcu lightop; do
    source="$lane/$repo"
    base="$lane/build_lightop/base/$repo"
    if [[ ! -d "$base/.git" ]]; then
        git clone -q --no-hardlinks -b phase2-base "$source" "$base"
    fi
    test "$(git -C "$source" rev-parse phase2-base)" = "$(git -C "$base" rev-parse HEAD)"
    test -z "$(git -C "$base" status --porcelain)"
    test -z "$(git -C "$source" ls-files --others --exclude-standard)"
    git -C "$source" diff --check phase2-base
    git -C "$source" diff phase2-base > "$out/${repo}_inc.patch"
    git -C "$base" apply --check "$out/${repo}_inc.patch"
    echo "$repo $(git -C "$base" rev-parse HEAD) git apply --check PASS"
    git -C "$source" diff --name-only phase2-base
    sha256sum "$out/${repo}_inc.patch"
done
