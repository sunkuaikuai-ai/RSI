#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P)
lane=$(realpath "$d/../_lanes/TRA-135")
verify=$(mktemp -d "$lane/ext_cache/applycheck.XXXXXXXX")
for repo in adapter-das DeepEP vllm-hcu lightop; do
    src="$lane/$repo"
    base=$(git -C "$src" rev-parse phase2-base)
    if git -C "$src" diff --quiet phase2-base; then
        echo "$repo $base no changes"
        continue
    fi
    git -C "$src" diff --check phase2-base
    git -C "$src" diff phase2-base >"$d/${repo}_inc.patch"
    target="$verify/$repo"
    git init -q "$target"
    git -C "$src" archive phase2-base | tar xf - -C "$target"
    git -C "$target" apply --check "$d/${repo}_inc.patch"
    git -C "$target" apply "$d/${repo}_inc.patch"
    while IFS= read -r file; do
        cmp "$src/$file" "$target/$file"
    done < <(git -C "$src" diff --name-only phase2-base)
    echo "$repo $base git apply --check PASS; applied files byte-identical"
    git -C "$src" diff --stat phase2-base
done
