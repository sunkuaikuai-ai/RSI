#!/usr/bin/env bash
set -eu
stage="$OUT_DIR/build/package-src"
src="$OUT_DIR/../_lanes_20261210_batch2/TRA-130/lightop"
mkdir -p "$stage"
cp -a "$src"/{setup.py,get_version.py,LICENSE,THIRD_PARTY_NOTICES.md,csrc,third_party,python,hsa,lib,configs} "$stage/"
cd "$stage"
export MAX_JOBS=24
python setup.py build_ext --build-temp "$OUT_DIR/build/package-objects" --build-lib "$OUT_DIR/build/package"
