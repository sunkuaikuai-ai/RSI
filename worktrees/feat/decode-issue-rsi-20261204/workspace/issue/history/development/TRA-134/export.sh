#!/usr/bin/env bash
set -euo pipefail
dev=$(cd "$(dirname "$0")" && pwd -P)
lane=$(cd "$dev/../_lanes/TRA-134" && pwd -P)
out=${1:-"$dev"}
for repo in flashmla lightop adapter-das; do
    git -C "$lane/$repo" diff --check phase2-base
    patch="$out/${repo}_inc.patch"
    git -C "$lane/$repo" diff phase2-base > "$patch"
    index=$(mktemp -d "$lane/ext_cache/index.XXXXXX")
    GIT_INDEX_FILE="$index/base" git -C "$lane/$repo" read-tree phase2-base
    GIT_INDEX_FILE="$index/base" git -C "$lane/$repo" apply --check --cached "$patch"
    mkdir "$index/tree"
    GIT_INDEX_FILE="$index/base" git -C "$lane/$repo" checkout-index --all --prefix="$index/tree/"
    GIT_CEILING_DIRECTORIES="$index" git -C "$index/tree" apply --check --verbose "$patch"
    printf '%s %s git apply --check (base files) and --check --cached PASS\n' "$repo" "$(git -C "$lane/$repo" rev-parse phase2-base)"
    sha256sum "$patch"
    rm -rf -- "$index"
done
