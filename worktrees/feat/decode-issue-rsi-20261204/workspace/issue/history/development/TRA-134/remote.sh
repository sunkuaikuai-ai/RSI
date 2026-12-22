#!/usr/bin/env bash
set -euo pipefail
dev=$(cd "$(dirname "$0")" && pwd -P)
lane=$(cd "$dev/../_lanes/TRA-134" && pwd -P)
mode=${1:?use gpu or build}; shift
case "$mode" in gpu|build);; *) exit 2;; esac
mkdir -p "$lane/ext_cache"/{tmp,home}
# Quote the remote argv because OpenSSH joins it into a shell command.
printf -v remote '%q ' docker exec -w "$lane" -e HIP_VISIBLE_DEVICES=0 \
    -e TORCH_EXTENSIONS_DIR="$lane/ext_cache" -e PYTHONDONTWRITEBYTECODE=1 \
    -e PYTHONPATH="$lane/py_overlay:$lane/adapter-das" -e HOME="$lane/ext_cache/home" \
    -e TMPDIR="$lane/ext_cache/tmp" -e TRITON_CACHE_DIR="$lane/ext_cache/triton" \
    -e XDG_CACHE_HOME="$lane/ext_cache/xdg" -e TORCHINDUCTOR_CACHE_DIR="$lane/ext_cache/inductor" \
    -e "PYTEST_ADDOPTS=-p no:cacheprovider" -e PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    vllm_033_1126_laibao bash -c '
set -eu
if [ "$1" = gpu ]; then
  exec 9>"$TORCH_EXTENSIONS_DIR/hcu0.lock"
  flock -x 9
  while true; do
    smi=$(hy-smi)
    printf "%s\n" "$smi"
    awk '"'"'$1=="0" && $7 ~ /^0([.]0+)?%$/ && $6 ~ /^0([.]0+)?%$/ {ok=1} END {exit !ok}'"'"' <<<"$smi" && break
    sleep 10
  done
  for lib in py_overlay/*/_tra134*.so build_flashmla/_tra134*.so build_lightop/_tra134*.so; do
    if test -f "$lib"; then sha256sum "$lib"; fi
  done
fi
shift
exec "$@"' -- "$mode" "$@"
exec ssh -o BatchMode=yes -o UpdateHostKeys=no -o StrictHostKeyChecking=yes nmz30 "$remote"
