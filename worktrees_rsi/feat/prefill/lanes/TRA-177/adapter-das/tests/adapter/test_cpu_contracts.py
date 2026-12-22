# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""tools/cpu_contracts.py: the manifest that decides what the PR CPU job runs."""

import json
import re
import xml.etree.ElementTree as ET

import pytest

from tools import cpu_contracts


def test_parse_summary_reads_counts_in_any_order():
    assert cpu_contracts.parse_summary("2 failed, 1 passed, 3 errors in 0.5s") == {
        "failed": 2, "passed": 1, "errors": 3}
    assert cpu_contracts.parse_summary("1 passed, 2 skipped, 1 warning in 1.00s") == {
        "passed": 1, "skipped": 2, "warnings": 1}
    assert cpu_contracts.parse_summary("no tests ran in 0.12s") == {}
    assert cpu_contracts.parse_summary("collecting ...") is None


def test_suggest_names_why_a_file_waits_for_the_gpu_lane():
    assert cpu_contracts.suggest({"timed_out": True}) == "no card: CPU probe exceeded the time box"
    assert cpu_contracts.suggest({"passed": 0, "skipped": 7, "failed": 0, "errors": 0}) == \
        "no card: every test skips without a device"
    assert cpu_contracts.suggest({"passed": 1, "skipped": 0, "failed": 3, "errors": 0,
                                  "red": ["FAILED tests/x.py::t - ModuleNotFoundError: No module named 'vllm'"]}) == \
        "needs the host package 'vllm' (absent from the CPU job)"
    assert cpu_contracts.suggest({"passed": 1, "skipped": 0, "failed": 3, "errors": 0,
                                  "red": ["FAILED tests/x.py::t - AssertionError: Torch not compiled with CUDA enabled"]}) == \
        "no card: CPU probe red -- FAILED tests/x.py::t - AssertionError: Torch not compiled with CUDA enabled"


def test_only_test_files_are_classified(tmp_path, monkeypatch):
    tests = tmp_path / "tests"
    (tests / "adapter" / "__pycache__").mkdir(parents=True)
    (tests / "adapter" / "test_a.py").write_text("def test_a(): pass\n")
    (tests / "adapter" / "helper.py").write_text("")
    (tests / "adapter" / "__pycache__" / "test_stale.py").write_text("")
    (tests / "kernels" / ".hidden").mkdir(parents=True)
    (tests / "kernels" / ".hidden" / "test_dot.py").write_text("")
    monkeypatch.setattr(cpu_contracts, "ROOT", tmp_path)
    assert cpu_contracts.test_files() == ["tests/adapter/test_a.py"]


def _tree(tmp_path, monkeypatch, document):
    tests = tmp_path / "tests"
    (tests / "adapter").mkdir(parents=True)
    (tests / "manifests").mkdir()
    for name in ("test_a.py", "test_b.py", "test_c.py", "test_d.py"):
        (tests / "adapter" / name).write_text(f"def {name[:-3]}(): pass\n")
    manifest = tests / "manifests" / "cpu_contracts.json"
    manifest.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(cpu_contracts, "ROOT", tmp_path)
    monkeypatch.setattr(cpu_contracts, "MANIFEST", manifest)
    return manifest


def test_findings_list_every_inconsistency(tmp_path, monkeypatch):
    _tree(tmp_path, monkeypatch, {
        "schema_version": 1,
        "cpu": ["tests/adapter/test_a.py", "tests/adapter/test_a.py", "tests/adapter/test_gone.py"],
        "gpu": {"tests/adapter/test_a.py": "no card", "tests/adapter/test_b.py": "  "},
    })
    assert cpu_contracts.findings() == [
        "tests/manifests/cpu_contracts.json: tests/adapter/test_a.py classified twice (cpu + gpu)",
        "tests/manifests/cpu_contracts.json: tests/adapter/test_gone.py does not exist",
        "tests/adapter/test_c.py: not classified in tests/manifests/cpu_contracts.json "
        "(add it to 'cpu' if it passes the CPU job, else to 'gpu' with the reason)",
        "tests/adapter/test_d.py: not classified in tests/manifests/cpu_contracts.json "
        "(add it to 'cpu' if it passes the CPU job, else to 'gpu' with the reason)",
        "tests/manifests/cpu_contracts.json: tests/adapter/test_b.py is 'gpu' without a reason",
        "tests/manifests/cpu_contracts.json: duplicate entries in 'cpu'",
    ]


def test_consistent_manifest_has_no_findings(tmp_path, monkeypatch):
    _tree(tmp_path, monkeypatch, {
        "schema_version": 1,
        "cpu": ["tests/adapter/test_a.py", "tests/adapter/test_b.py"],
        "gpu": {"tests/adapter/test_c.py": "no card", "tests/adapter/test_d.py": "no card"},
    })
    assert cpu_contracts.findings() == []


def test_load_rejects_other_schemas(tmp_path, monkeypatch):
    manifest = _tree(tmp_path, monkeypatch, {"schema_version": 2, "cpu": [], "gpu": {}})
    with pytest.raises(SystemExit, match="unsupported schema_version 2"):
        cpu_contracts.load()
    manifest.write_text(json.dumps({"schema_version": 1, "cpu": "tests/adapter/test_a.py", "gpu": {}}),
                        encoding="utf-8")
    with pytest.raises(SystemExit, match="'cpu' must be a list"):
        cpu_contracts.load()


def test_shipped_manifest_classifies_the_whole_tree():
    assert cpu_contracts.findings() == []
    cpu, gpu = cpu_contracts.load()["cpu"], cpu_contracts.load()["gpu"]
    # Keep CPU-only regressions from drifting back into the GPU lane.
    for path in ("tests/adapter/test_ar_norm_install.py", "tests/adapter/test_hisparse_host_model.py",
                 "tests/adapter/test_hisparse_registered_span.py",
                 "tests/kernels/test_dsv41_candidate_mask_oracle.py"):
        assert path in cpu, path
    assert all(reason.strip() for reason in gpu.values())


def test_the_cpu_job_takes_its_list_from_the_manifest():
    workflow = (cpu_contracts.ROOT / ".github" / "workflows" / "adapter-cpu.yml").read_text(encoding="utf-8")
    assert "tools.cpu_contracts run" in workflow
    # A hand-written path here would bypass the classification l0_gate enforces.
    assert not re.search(r"^\s+tests/\S+\.py\s*\\?\s*$", workflow, re.M)


@pytest.mark.parametrize("record, expected", [
    ({"rc": 0, "timed_out": False, "summary": "3 passed in 0.1s"}, "green"),
    # rc 5 is "collected nothing": a cpu file that runs no test proves nothing.
    ({"rc": 5, "timed_out": False, "summary": "no tests ran in 0.1s"}, "red: rc=5 no tests ran in 0.1s"),
    ({"rc": None, "timed_out": True}, "red: timed out"),
    ({"rc": 1, "timed_out": False, "summary": "1 failed in 0.1s"}, "red: rc=1 1 failed in 0.1s"),
])
def test_verdict_is_green_only_when_tests_ran_and_passed(record, expected):
    assert cpu_contracts.verdict(record) == expected


def test_merge_junit_counts_every_file(tmp_path):
    good = tmp_path / "good.xml"
    good.write_text('<testsuites><testsuite name="a" tests="3" failures="0" errors="0" skipped="1">'
                    '<testcase classname="t" name="x"/></testsuite></testsuites>', encoding="utf-8")
    bad = tmp_path / "bad.xml"
    bad.write_text('<testsuites><testsuite name="b" tests="2" failures="1" errors="1" skipped="0">'
                   '<testcase classname="t" name="y"><failure message="boom"/></testcase></testsuite></testsuites>',
                   encoding="utf-8")
    target = tmp_path / "merged.xml"
    # The third run died before pytest wrote anything: it must still show up as an error.
    totals = cpu_contracts.merge_junit([("tests/a.py", good), ("tests/b.py", bad), ("tests/c.py", None)], target)
    assert totals == {"tests": 6, "failures": 1, "errors": 2, "skipped": 1}
    suites = ET.parse(target).getroot().findall("testsuite")
    assert [s.get("name") for s in suites] == ["tests/a.py", "tests/b.py", "tests/c.py"]
    assert suites[2].find("testcase/error").get("message").startswith("no junit output")
