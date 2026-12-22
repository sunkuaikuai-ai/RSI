#!/bin/bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# Strict L1.5 HCU gate. Run inside the designated container on one visible GPU.
# The matrix binds its default SGLang release; a tree of another release names
# its binding manifest through L15_UPSTREAM_MANIFEST (tests/manifests/...).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
UP_TREE="${1:?usage: l15_readiness_gate.sh /path/to/sglang [output.json]}"
OUTPUT="${2:-$ROOT/results/l15-readiness/$(date +%Y%m%dT%H%M%S).json}"
binding_args=()
if [ -n "${L15_UPSTREAM_MANIFEST:-}" ]; then
    binding_args=(--upstream-manifest "$L15_UPSTREAM_MANIFEST")
fi
# The orchestrator has no host; test children explicitly select SGLang.
HCU_ADAPTER_HOST=none python3 tools/l15_family_matrix.py run \
    --adapter-root "$ROOT" --up-tree "$UP_TREE" --out "$OUTPUT" "${binding_args[@]}"
