# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Execute the gate's ownership-transfer block without launching GPU tests."""

import json
import os
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(os.name != "posix", reason="Linux Bash gate")


@pytest.mark.parametrize("mode,tree,families,transferred", [
    # 2026-11-19: the transfer no longer depends on the L15 modes or on an
    # upstream tree -- family representatives are always owned by the manual
    # family lane (measured 0.5.22 drift + a long-running case blew the 900s
    # kernels budget; failures reproduce on the base tree 759ac7d).
    ("off", "available", "dense", {"dense"}),
    ("observe", "available", "dense", {"dense"}),
    ("blocking", "", "dense", {"dense"}),
    ("blocking", "available", "dense", {"dense"}),
    ("blocking", "available", "mla,moe", {"mla", "moe"}),
    ("blocking", "available", "dense,mla,moe,quantization,mamba",
     {"dense", "mla", "moe", "quantization", "mamba"}),
])
def test_gate_transfers_selected_family_cases(mode, tree, families, transferred):
    result = _run_block(mode, tree, families)
    assert result.returncode == 0, result.stderr
    args = result.stdout.split("CAPTURE\n", 1)[1].splitlines()
    assert args[:7] == ["kernels", "900", "python3", "-m", "pytest",
                        "tests/kernels", "tests/adapter"]
    # W4: the emu_parity/fresh_process marks stay out of the serial
    # kernels segment (fresh_process lives in the concurrent gates lane)
    assert "not emu_parity and not fresh_process" in args
    actual = [args[i + 1] for i, value in enumerate(args) if value == "--deselect"]
    manifest = json.loads((ROOT / "tests/manifests/l15_family_matrix_v1.json").read_text())
    expected = [case["nodeid"] for family in manifest["families"]
                if family["id"] in transferred for case in family["cases"]
                if case["kind"] == "adapter-pytest"]
    assert actual == expected


def test_invalid_family_stops_before_broad_test_execution():
    result = _run_block("blocking", "available", "does-not-exist")
    assert result.returncode == 2
    assert "CAPTURE" not in result.stdout


def test_affected_list_replaces_the_kernels_inventory(tmp_path):
    # The PR lane writes its selection (tools/l1_affected.py select --out) and points
    # L1_AFFECTED_FILE at it; the gate then passes exactly those paths to pytest, in place of
    # the two directories. Blank lines and trailing blanks in the list are not paths.
    listing = tmp_path / "l1_affected.txt"
    listing.write_text("tests/kernels/test_a.py\n\ntests/adapter/test_b.py  \n", encoding="utf-8")
    result = _run_block("off", "", "dense", extra_env={"L1_AFFECTED_FILE": str(listing)})
    assert result.returncode == 0, result.stderr
    args = result.stdout.split("CAPTURE\n", 1)[1].splitlines()
    assert args[:7] == ["kernels", "900", "python3", "-m", "pytest",
                        "tests/kernels/test_a.py", "tests/adapter/test_b.py"]
    assert "tests/kernels" not in args and "tests/adapter" not in args


def test_empty_affected_list_stops_before_broad_test_execution(tmp_path):
    # A list that names nothing must not shrink the segment to an empty, green pytest run.
    listing = tmp_path / "l1_affected.txt"
    listing.write_text("\n  \n", encoding="utf-8")
    result = _run_block("off", "", "dense", extra_env={"L1_AFFECTED_FILE": str(listing)})
    assert result.returncode == 2
    assert "CAPTURE" not in result.stdout


def _run_block(mode, tree, families, extra_env=None):
    source = (ROOT / "ci/l1_gpu_gate.sh").read_text()
    start = source.index("# Family-representative cases are owned")
    end = source.index("# L1.5: upstream attention", start)
    # Keep the production selection and actual pytest argv construction. Only
    # replace the executor, so this CPU test cannot allocate a device.
    script = 'set -u\nrun_seg() { printf "CAPTURE\\n"; printf "%s\\n" "$@"; }\n'
    script += source[start:end]
    env = dict(os.environ, ROOT=str(ROOT), UP_TREE=tree,
               L15_FAMILY_MATRIX_MODE=mode, L15_FAMILY_MATRIX_FAMILIES=families,
               HCU_ADAPTER_HOST="none", PYTHONPATH=str(ROOT))
    env.pop("L1_AFFECTED_FILE", None)  # a developer's own selection must not leak into the capture
    env.update(extra_env or {})
    return subprocess.run(["bash", "-c", script], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=30)
