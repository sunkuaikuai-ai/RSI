#!/usr/bin/env bash
set -eu
out=$(cd "$(dirname "$0")/.." && pwd -P)
printf -v cmd '%q ' python3 "$out/build/guard_and_run.py" "$out" "$@"
exec ssh -o BatchMode=yes nmz30 "$cmd"
