#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P)
dev=$(dirname "$d"); lane=$(realpath "$dev/../_lanes/TRA-135")
out=$1; mkdir "$out"
tmp=$(mktemp -d "$lane/ext_cache/verify_1812.XXXXXXXX")
for r in adapter-das vllm-hcu DeepEP lightop; do
 src="$lane/$r"
 if [[ $r == adapter-das || $r == vllm-hcu ]]; then src="$lane/bridge_1812/$r"; fi
 test -z "$(git -C "$src" ls-files -o --exclude-standard)"
 test -z "$(git -C "$src" ls-files -oi --exclude-standard)"
 git -C "$src" diff --check phase2-base
 if git -C "$src" diff --quiet phase2-base; then echo "$r clean"; continue; fi
 f="$out/${r}_inc.patch"
 git -C "$src" diff phase2-base >"$f"
 mkdir "$tmp/$r"
 git -C "$src" archive phase2-base | tar xf - -C "$tmp/$r"
 git init -q "$tmp/$r"
 git -C "$tmp/$r" apply --check "$f"
 git -C "$tmp/$r" apply "$f"
 while IFS= read -r file; do cmp "$src/$file" "$tmp/$r/$file"; done < <(git -C "$src" diff --name-only phase2-base)
 echo "$r $(git -C "$src" rev-parse phase2-base) apply --check PASS; bytes identical"
 git -C "$src" diff --stat phase2-base
 sha256sum "$f"
done
