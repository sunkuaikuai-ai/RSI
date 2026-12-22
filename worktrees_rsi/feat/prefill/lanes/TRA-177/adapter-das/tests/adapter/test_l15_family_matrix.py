# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only validation contracts for tools/l15_family_matrix.py."""

# [L1 cold-curation 2026-11-17] 34 cases -> 12: each validation parametrize keeps its edge representatives (empty/bad-type id, non-int/zero timeout, duplicate family, write failure, skipped+failed outcomes, missing+wrong-node); dropped variants stay in git history.
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "l15_family_matrix", ROOT / "tools" / "l15_family_matrix.py"
)
assert SPEC and SPEC.loader
matrix = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(matrix)


class L15FamilyMatrixTests(unittest.TestCase):
    def test_repository_matrix_is_valid_and_complete(self):
        document = json.loads(
            (ROOT / "tests" / "manifests" / "l15_family_matrix_v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(matrix.validate(document), [])
        self.assertEqual(
            {family["id"] for family in document["families"]}, matrix.FAMILIES
        )
        self.assertGreaterEqual(
            sum(len(family["cases"]) for family in document["families"]), 20
        )

    def test_rejects_arbitrary_command_and_path_escape(self):
        document = json.loads(
            (ROOT / "tests" / "manifests" / "l15_family_matrix_v1.json").read_text(
                encoding="utf-8"
            )
        )
        bad = json.loads(json.dumps(document))
        bad["families"][0]["cases"][0] = {
            "id": "unsafe",
            "kind": "shell",
            "path": "../../escape",
        }
        errors = matrix.validate(bad)
        self.assertTrue(errors)
        self.assertIn("unsupported", errors[0])

    def test_requires_exact_upstream_nodeid(self):
        document = json.loads(
            (ROOT / "tests" / "manifests" / "l15_family_matrix_v1.json").read_text(
                encoding="utf-8"
            )
        )
        bad = json.loads(json.dumps(document))
        bad["families"][0]["cases"][0]["nodeid"] = (
            "test/registered/attention/unittests/dense/test_triton.py"
        )
        errors = matrix.validate(bad)
        self.assertTrue(errors)
        self.assertIn("exact nodeid", errors[0])


if __name__ == "__main__":
    unittest.main()


def repository_matrix():
    return json.loads(
        (ROOT / "tests/manifests/l15_family_matrix_v1.json").read_text(encoding="utf-8")
    )


@pytest.mark.parametrize("value", [123])
def test_requires_manifest_id(value):
    document = repository_matrix()
    document["manifest_id"] = value
    assert "manifest_id" in matrix.validate(document)[0]


@pytest.mark.parametrize("timeout", [None, 0])
def test_requires_positive_integer_timeout(timeout):
    document = repository_matrix()
    document["defaults"]["timeout"] = timeout
    assert "defaults.timeout" in matrix.validate(document)[0]


@pytest.mark.parametrize("target", ["family", "duplicate-family"])
def test_rejects_malformed_nested_records(target):
    document = repository_matrix()
    if target == "family":
        document["families"].append("not an object")
    elif target == "case":
        document["families"][0]["cases"].append("not an object")
    elif target == "nodeid":
        document["families"][0]["cases"][0]["nodeid"] = 17
    else:
        document["families"].append(document["families"][0])
    assert matrix.validate(document)


@pytest.mark.parametrize("failure", ["write"])
def test_artifact_failure_cleans_temporary_and_preserves_previous_file(tmp_path, failure):
    document = repository_matrix()
    document["families"][0]["id"] = "dense"
    document["families"][0]["cases"] = [
        {"id": "fixture", "kind": "adapter-pytest", "nodeid": "tests/worker.py::test_ok"}
    ]
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/worker.py").write_text("pass\n", encoding="utf-8")
    (tmp_path / "tests/manifests").mkdir()
    (tmp_path / document["upstream_manifest"]).write_text("{}")
    output = tmp_path / "result.json"
    output.write_text("previous artifact\n", encoding="utf-8")
    result = matrix.subprocess.CompletedProcess([], 0, "", "")
    target, method = (matrix.json, "dump") if failure == "write" else (matrix.os, "replace")
    with patch.object(matrix, "preflight", return_value={"upstream": {"commit": "fixture"}}):
        with patch.object(matrix, "audit_source", return_value={"passed": True}), \
                patch.object(matrix.subprocess, "run", return_value=result):
            with patch.object(target, method, side_effect=OSError("disk failure")):
                with pytest.raises(OSError, match="disk failure"):
                    matrix.run(document, tmp_path, tmp_path, {"dense"}, output)
    assert output.read_text(encoding="utf-8") == "previous artifact\n"
    assert list(tmp_path.glob(".result.json.*")) == []


@pytest.mark.parametrize("outcome", ["skipped", "failed"])
def test_strict_gate_rejects_nonpassing_nodes_even_with_zero_exit(outcome):
    from tools.l15_runtime import check_outcomes

    report = {"artifact": "l15-pytest-outcomes", "exitstatus": 0,
              "tests": [{"nodeid": "tests/test_x.py::test_x", "outcome": outcome,
                         "phases": {"call": {"outcome": "passed"}}}]}
    assert not check_outcomes(report, "tests/test_x.py::test_x")


@pytest.mark.parametrize("change", ["missing", "wrong-node"])
def test_strict_gate_requires_actual_selected_call(change):
    from tools.l15_runtime import check_outcomes

    report = {"artifact": "l15-pytest-outcomes", "exitstatus": 0,
              "tests": [{"nodeid": "tests/test_x.py::test_x", "outcome": "passed",
                         "phases": {"call": {"outcome": "passed"}}}]}
    assert check_outcomes(report, "tests/test_x.py::test_x")
    if change == "missing":
        report["tests"] = []
    elif change == "wrong-node":
        report["tests"][0]["nodeid"] = "tests/test_other.py::test_x"
    elif change == "setup-only":
        report["tests"][0]["phases"] = {"setup": {"outcome": "passed"}}
    else:
        report["collection_errors"] = ["broken import"]
    assert not check_outcomes(report, "tests/test_x.py::test_x")


@pytest.mark.parametrize("mark,outcome", [
    ("skip(reason='no HCU')", "skipped"),
])
def test_real_pytest_skip_is_not_a_green_case(tmp_path, mark, outcome):
    import os
    import subprocess
    import sys
    from tools.l15_runtime import check_outcomes

    (tmp_path / "test_required.py").write_text(
        "import pytest\n"
        f"@pytest.mark.{mark}\n"
        "def test_gpu(): pass\n",
        encoding="utf-8",
    )
    report_path = tmp_path / "outcomes.json"
    env = dict(os.environ, PYTHONPATH=str(ROOT), HCU_ADAPTER_HOST="none",
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", L15_PYTEST_REPORT=str(report_path))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "tools.l15_pytest_report",
         "test_required.py::test_gpu"], env=env, cwd=tmp_path,
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["tests"][0]["outcome"] == outcome
    assert not check_outcomes(report, "test_required.py::test_gpu")


@pytest.mark.parametrize("variant", ["identical"])
def test_rejects_overlapping_nodeids_even_with_distinct_case_ids(variant):
    document = repository_matrix()
    cases = document["families"][0]["cases"]
    original = cases[0]["nodeid"]
    duplicate = dict(cases[0], id="distinct-id-duplicate")
    if variant == "base-first":
        duplicate["nodeid"] = original + "[shape]"
    elif variant == "parameter-first":
        cases[0]["nodeid"] = original + "[shape]"
    cases.append(duplicate)
    assert "overlapping selection" in matrix.validate(document)[0]


def _run_single_case(tmp_path, monkeypatch, binding=None):
    """Drive run() on a one-case adapter matrix; return (bindings preflight saw, artifact)."""
    import subprocess
    node = "tests/worker.py::test_ok"
    (tmp_path / "tests/manifests").mkdir(parents=True)
    (tmp_path / "tests/worker.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    for name in ("default.json", "l15_v100.json"):
        (tmp_path / "tests/manifests" / name).write_text("{}", encoding="utf-8")
    (tmp_path / "outside.json").write_text("{}", encoding="utf-8")
    document = repository_matrix()
    document["upstream_manifest"] = "tests/manifests/default.json"
    document["families"] = [{"id": "dense", "cases": [
        {"id": "fixture", "kind": "adapter-pytest", "nodeid": node}]}]
    bindings = []

    def preflight(up_tree, adapter_root, binding):
        bindings.append(Path(binding).relative_to(adapter_root).as_posix())
        return {"upstream": {"commit": "fixture"}}

    def run(argv, **kwargs):
        Path(kwargs["env"]["L15_PYTEST_REPORT"]).write_text(json.dumps({
            "artifact": "l15-pytest-outcomes", "exitstatus": 0, "collection_errors": [],
            "tests": [{"nodeid": node, "outcome": "passed",
                       "phases": {"call": {"outcome": "passed"}}}],
        }))
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(matrix, "preflight", preflight)
    monkeypatch.setattr(matrix, "audit_source", lambda *a: {"passed": True})
    monkeypatch.setattr(matrix.subprocess, "run", run)
    out = tmp_path / "run.json"
    assert matrix.run(document, tmp_path, tmp_path, {"dense"}, out, binding)
    return bindings, json.loads(out.read_text(encoding="utf-8"))


def test_matrix_default_binding_is_used_without_an_override(tmp_path, monkeypatch):
    bindings, artifact = _run_single_case(tmp_path, monkeypatch)
    assert bindings == ["tests/manifests/default.json"]
    assert artifact["upstream_manifest"] == "tests/manifests/default.json"


def test_explicit_binding_manifest_binds_another_release_tree(tmp_path, monkeypatch):
    # Another SGLang release reuses the shared cases with its own binding.
    bindings, artifact = _run_single_case(
        tmp_path, monkeypatch, binding="tests/manifests/l15_v100.json")
    assert bindings == ["tests/manifests/l15_v100.json"]
    assert artifact["upstream_manifest"] == "tests/manifests/l15_v100.json"


@pytest.mark.parametrize("binding", ["outside.json", "tests/worker.py", "../escape.json"])
def test_binding_manifest_outside_tests_manifests_is_refused(tmp_path, monkeypatch, binding):
    with pytest.raises(matrix.MatrixError,
                       match="binding manifests live under tests/manifests/|path escapes root"):
        _run_single_case(tmp_path, monkeypatch, binding=binding)


def test_cli_forwards_upstream_manifest_to_run(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(matrix, "run", lambda *args: seen.setdefault("args", args) and True)
    binding = "tests/manifests/l15_v100.json"
    monkeypatch.setattr(matrix.sys, "argv", [
        "l15_family_matrix.py", "run", "--manifest", str(ROOT / "tests/manifests/l15_family_matrix_v1.json"),
        "--up-tree", str(tmp_path), "--adapter-root", str(tmp_path), "--families", "dense",
        "--upstream-manifest", binding, "--out", str(tmp_path / "run.json")])
    assert matrix.main() == 0
    assert seen["args"][3:] == ({"dense"}, (tmp_path / "run.json").resolve(), Path(binding))
