# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the Adapter-owned upstream vLLM gate."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import vllm_upstream_gate as gate


class UpstreamGateTests(unittest.TestCase):
    def manifest(self):
        return {"schema_version": 1, "version": "0.33.0", "commit": "a" * 40,
                "files": {"tests/kernels/test_x.py": "b" * 64},
                "cases": [{"id": "norm", "nodeids": ["tests/kernels/test_x.py::test_x[a]"],
                           "timeout": 60, "mode": "observe"}]}

    def test_manifest_requires_safe_bound_unique_nodeids(self):
        gate.validate_manifest(self.manifest())
        for path in ("../test_x.py", "/test_x.py", "tests/../test_x.py"):
            bad = self.manifest()
            bad["cases"][0]["nodeids"] = [path + "::test_x"]
            with self.subTest(path=path), self.assertRaises(gate.GateError):
                gate.validate_manifest(bad)
        bad = self.manifest()
        bad["cases"].append(copy.deepcopy(bad["cases"][0]))
        with self.assertRaises(gate.GateError):
            gate.validate_manifest(bad)

    def test_incomplete_skipped_xfail_and_collection_errors_are_red(self):
        expected = ["tests/test_x.py::test_x"]
        for report, rc in ((None, 0), ([], 0), ({"collected": None, "results": []}, 0),
                           ({}, 0), ({"collected": expected, "results": {}}, 0),
                           ({"collected": expected, "results": {expected[0]: "SKIP"}}, 0),
                           ({"collected": expected, "results": {expected[0]: "XFAIL"}}, 0),
                           ({"collected": [], "results": {}}, 5),
                           ({"collected": expected, "results": {expected[0]: "PASS"}}, 124)):
            with self.subTest(report=report, rc=rc):
                self.assertEqual(gate.evaluate(expected, report, rc)["verdict"], "FAIL")

    def test_extra_or_duplicate_collection_is_red(self):
        expected = ["tests/test_x.py::test_x"]
        for collected in (expected * 2, expected + ["tests/test_x.py::test_y"]):
            result = gate.evaluate(expected, {"collected": collected, "results":
                                   {key: "PASS" for key in collected}}, 0)
            self.assertEqual(result["verdict"], "FAIL")

    def test_only_complete_passing_report_is_green(self):
        expected = ["tests/test_x.py::test_x"]
        report = {"collected": expected, "results": {expected[0]: "PASS"}, "errors": []}
        self.assertEqual(gate.evaluate(expected, report, 0)["verdict"], "PASS")

    def test_pytest_phases_cannot_overwrite_failure_with_teardown_pass(self):
        from tools.vllm_gate_pytest import combine_phase
        self.assertEqual(combine_phase("FAIL", "PASS"), "FAIL")
        self.assertEqual(combine_phase("PASS", "SKIP"), "SKIP")
        self.assertEqual(combine_phase(None, "PASS"), "PASS")

    def test_source_binding_rejects_changed_bytes_and_wrong_commit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            (root/"tests").mkdir()
            source = root/"tests/test_x.py"
            source.write_text("def test_x(): pass\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "add", "."], check=True)
            subprocess.run(["git", "-C", str(root), "-c", "user.name=CI", "-c", "user.email=ci@example.test",
                            "commit", "-qm", "fixture"], check=True)
            data = self.manifest()
            data["commit"] = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
            data["files"] = {"tests/test_x.py": hashlib.sha256(source.read_bytes()).hexdigest()}
            gate.check_sources(data, root)
            source.write_text("def test_x(): assert False\n", encoding="utf-8")
            with self.assertRaises(gate.GateError):
                gate.check_sources(data, root)
            data["commit"] = "0"*40
            with self.assertRaises(gate.GateError):
                gate.check_sources(data, root)

    def test_real_pytest_plugin_reports_failure_skip_xfail_and_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"test_cases.py").write_text(
                "import pytest\ndef test_pass(): pass\ndef test_fail(): assert False\n"
                "@pytest.mark.skip(reason='unsupported')\ndef test_skip(): pass\n"
                "@pytest.mark.xfail(reason='known')\ndef test_xfail(): assert False\n", encoding="utf-8")
            report = root/"report.json"
            env = {**os.environ, "HCU_ADAPTER_HOST": "none", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                   "PYTHONPATH": str(gate.ROOT), "PYTEST_ADDOPTS": ""}
            result = subprocess.run([sys.executable, "-m", "pytest", "--rootdir="+str(root), "-p",
                                     "tools.vllm_gate_pytest", "--hcu-report="+str(report), "-q", str(root/"test_cases.py")],
                                    cwd=root, env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 1, result.stdout+result.stderr)
            observed = json.loads(report.read_text())
            self.assertEqual(set(observed["results"].values()), {"PASS", "FAIL", "SKIP", "XFAIL"})
            self.assertEqual(gate.evaluate(observed["collected"], observed, result.returncode)["verdict"], "FAIL")

    def test_reasonless_xpass_is_not_a_passing_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"test_xpass.py").write_text(
                "import pytest\ndef test_normal(): pass\n"
                "@pytest.mark.xfail(strict=False)\ndef test_no_reason(): pass\n"
                "@pytest.mark.xfail(reason='known', strict=False)\ndef test_with_reason(): pass\n", encoding="utf-8")
            report = root/"report.json"
            env = {**os.environ, "HCU_ADAPTER_HOST": "none", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                   "PYTHONPATH": str(gate.ROOT), "PYTEST_ADDOPTS": ""}
            result = subprocess.run([sys.executable, "-m", "pytest", "--rootdir="+str(root), "-p",
                                     "tools.vllm_gate_pytest", "--hcu-report="+str(report), "-q", str(root/"test_xpass.py")],
                                    cwd=root, env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertIn("2 xpassed", result.stdout)
            observed = json.loads(report.read_text())
            self.assertEqual(observed["results"]["test_xpass.py::test_normal"], "PASS")
            for name in ("test_no_reason", "test_with_reason"):
                node = "test_xpass.py::" + name
                self.assertNotEqual(observed["results"][node], "PASS")
                isolated = {"collected": [node], "results": {node: observed["results"][node]}}
                self.assertEqual(gate.evaluate([node], isolated, 0)["verdict"], "FAIL")

    def test_real_pytest_initializes_general_plugins_before_upstream_fixtures(self):
        for broken in (False, True):
            with self.subTest(broken=broken), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                package = root / "vllm"
                package.mkdir()
                origin = package / "__init__.py"
                origin.write_text("activated = False\n", encoding="utf-8")
                plugin = ("raise RuntimeError('bootstrap refused')\n" if broken else
                          "vllm.activated = True\n")
                (package / "plugins.py").write_text(
                    "import vllm\ndef load_general_plugins():\n    " + plugin,
                    encoding="utf-8")
                (root / "conftest.py").write_text(
                    "import pytest, vllm\n@pytest.fixture(autouse=True)\n"
                    "def default_config():\n    assert vllm.activated, 'runtime not activated'\n",
                    encoding="utf-8")
                (root / "test_native.py").write_text("def test_native(): pass\n", encoding="utf-8")
                report = root / "report.json"
                env = {**os.environ, "HCU_ADAPTER_HOST": "none", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                       "PYTHONPATH": os.pathsep.join((str(gate.ROOT), str(root))), "PYTEST_ADDOPTS": ""}
                result = subprocess.run(
                    [sys.executable, "-m", "pytest", "--rootdir=" + str(root), "-p",
                     "tools.vllm_gate_pytest", "--hcu-report=" + str(report),
                     "--hcu-core-origin=" + str(origin.resolve()), "-q", str(root / "test_native.py")],
                    cwd=root, env=env, capture_output=True, text=True, timeout=30)
                if broken:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("bootstrap refused", result.stdout + result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    observed = json.loads(report.read_text())
                    self.assertEqual(observed["exitstatus"], result.returncode)
                    self.assertEqual(gate.evaluate(observed["collected"], observed, 0)["verdict"], "PASS")

    def test_origin_mismatch_reports_the_final_process_exit_code(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = root / "vllm"
            package.mkdir()
            origin = package / "__init__.py"
            origin.write_text("", encoding="utf-8")
            (package / "plugins.py").write_text("def load_general_plugins(): pass\n", encoding="utf-8")
            (root / "test_native.py").write_text("def test_native(): pass\n", encoding="utf-8")
            report = root / "report.json"
            env = {**os.environ, "HCU_ADAPTER_HOST": "none", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                   "PYTHONPATH": os.pathsep.join((str(gate.ROOT), str(root))), "PYTEST_ADDOPTS": ""}
            result = subprocess.run(
                [sys.executable, "-m", "pytest", "--rootdir=" + str(root), "-p",
                 "tools.vllm_gate_pytest", "--hcu-report=" + str(report),
                 "--hcu-core-origin=" + str(root / "another-install" / "__init__.py"),
                 "-q", str(root / "test_native.py")],
                cwd=root, env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            observed = json.loads(report.read_text())
            self.assertEqual(observed["core_origin"], str(origin.resolve()))
            self.assertEqual(list(observed["results"].values()), ["PASS"])
            self.assertTrue(any("Core origin mismatch" in error for error in observed["errors"]))
            self.assertEqual(gate.evaluate(observed["collected"], observed, result.returncode)["verdict"], "FAIL")
            self.assertEqual(observed["exitstatus"], result.returncode)

    def test_upstream_environment_keeps_selected_hip_and_cuda_masks_consistent(self):
        for selected in ("2", ""):
            with self.subTest(selected=selected), patch.dict(os.environ, {
                "HIP_VISIBLE_DEVICES": selected, "CUDA_VISIBLE_DEVICES": "0,1,2,3",
            }):
                env = gate.execution_environment(Path("/test-view"))
                self.assertEqual(env["HIP_VISIBLE_DEVICES"], selected)
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], selected)
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0,1,2,3")


if __name__ == "__main__":
    unittest.main()
