#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Dedicated CI checkout only. Use the same paired wheels as the existing lanes.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export HCU_ADAPTER_HOST=none
# Packaging SCM subprocesses use this step's HOME and need the same checkout trust.
git config --global --add safe.directory "$ROOT"
if [ -n "${1:-}" ]; then
    expected_tree="${2:-}"
    [[ "$expected_tree" =~ ^[0-9a-f]{40}$ ]] \
        && [ "$(git -c safe.directory="$ROOT" rev-parse 'HEAD^{tree}')" = "$expected_tree" ] \
        || { echo "Build wheel/check-out Git tree mismatch or missing binding" >&2; exit 1; }
    WHEELS="$(realpath "$1")"
else
    bash packaging/build.sh
    WHEELS="$ROOT/dist"
fi
shopt -s nullglob
native=("$WHEELS"/sgl_kernel-*.whl)
adapter=("$WHEELS"/hcu_adapter-*.whl)
[ "${#native[@]}" = 1 ] && [ "${#adapter[@]}" = 1 ] \
    || { echo "Expected one paired sgl-kernel/hcu-adapter wheel" >&2; exit 1; }
python3 -m pip uninstall -y sgl-kernel hcu-adapter
# Build metadata in cwd must not masquerade as an installed distribution.
rm -rf "$ROOT/build" "$ROOT"/*.egg-info \
    "$ROOT/packaging/hcu-adapter/build" "$ROOT/packaging/hcu-adapter"/*.egg-info
python3 -m pip install --no-deps --force-reinstall "${native[0]}" "${adapter[0]}"
purelib="$(cd / && env -u PYTHONPATH python3 -c 'import importlib.metadata as m; print(m.distribution("hcu-adapter").locate_file(""))')"
python3 - "$ROOT" "$purelib" <<'PY'
from pathlib import Path
import sys
source, installed = map(Path, sys.argv[1:])
for path in (source / 'hcu_adapter').rglob('*.py'):
    relative = path.relative_to(source)
    target = installed / relative
    assert target.is_file() and path.read_bytes() == target.read_bytes(), f'wheel/source mismatch: {relative}'
print('Adapter wheel/source byte identity: PASS')
PY
for name in hcu_adapter sgl_kernel sitecustomize.py; do
    [ -e "$purelib/$name" ] || { echo "Missing installed package: $name" >&2; exit 1; }
    rm -rf "$ROOT/$name"
    ln -s "$purelib/$name" "$ROOT/$name"
done
python3 - <<'PY'
import importlib.metadata as m
from pathlib import Path
from packaging.requirements import Requirement
import hcu_adapter, sgl_kernel, sitecustomize
dist = m.distribution('hcu-adapter')
root = Path(dist.locate_file('')).resolve()
for module in (hcu_adapter, sgl_kernel, sitecustomize):
    assert Path(module.__file__).resolve().is_relative_to(root), module.__file__
requirements = [Requirement(r) for r in dist.requires or []]
pins = [r for r in requirements if r.name.replace('_', '-') == 'sgl-kernel']
assert len(pins) == 1 and m.version('sgl-kernel') in pins[0].specifier, pins
print('Installed paired wheels:', m.version('hcu-adapter'), m.version('sgl-kernel'))
PY
