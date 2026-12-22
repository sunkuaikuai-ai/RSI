#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P); dev=$(dirname "$d"); lane=$(realpath "$dev/../_lanes/TRA-135")
case "$1" in
  checkpoint) root="$lane/checkpoint_1812"; patches=$dev;;
  product) root="$lane/bridge_1812"; patches=$d/patches_product;;
  *) exit 2;;
esac
for repo in adapter-das vllm-hcu; do
  target="$root/$repo"
  if [[ ! -e "$target" ]]; then
    mkdir -p "$root"
    git clone -q --local --no-hardlinks --no-checkout "$lane/$repo" "$target"
    git -C "$target" checkout -q --detach phase2-base
    git -C "$target" apply --check "$patches/${repo}_inc.patch"
    git -C "$target" apply "$patches/${repo}_inc.patch"
  fi
  git -C "$target" diff phase2-base | cmp - "$patches/${repo}_inc.patch"
done
