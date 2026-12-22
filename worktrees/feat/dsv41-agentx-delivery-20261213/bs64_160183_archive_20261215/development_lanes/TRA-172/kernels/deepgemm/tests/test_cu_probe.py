"""CPU regression tests for deepgemm.utils.get_CUs()."""

import importlib.util
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def _load_utils():
    os.environ.setdefault("GPU_ARCHS", "gfx938")
    utils_path = Path(__file__).resolve().parents[1] / "deepgemm" / "utils.py"
    spec = importlib.util.spec_from_file_location("deepgemm_utils_standalone", utils_path)
    assert spec is not None and spec.loader is not None
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    utils.get_CUs.cache_clear()
    return utils


def _rocminfo(agents, returncode=0):
    blocks = []
    for idx, fields in enumerate(agents):
        lines = [f"Agent {idx}"]
        for key, value in fields.items():
            lines.append(f"  {key}: {value}")
        blocks.append("\n".join(lines))
    return SimpleNamespace(returncode=returncode, stdout="\n\n".join(blocks), stderr="")


class TestGetCUs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.utils = _load_utils()

    def setUp(self):
        self.utils.get_CUs.cache_clear()

    def tearDown(self):
        self.utils.get_CUs.cache_clear()

    def test_homogeneous_64_and_72_ignore_cpu_agents(self):
        for cu in ("64", "72"):
            output = _rocminfo([
                {"Name": "EPYC 9654", "Compute Unit": "96"},
                {"Name": "gfx938", "Compute Unit": cu},
                {"Name": "gfx938", "Compute Unit": cu},
            ])
            with patch.object(self.utils.subprocess, "run", return_value=output):
                self.utils.get_CUs.cache_clear()
                self.assertEqual(self.utils.get_CUs(), cu)

    def test_heterogeneous_topology_returns_none(self):
        output = _rocminfo([
            {"Name": "gfx938", "Compute Unit": "72"},
            {"Name": "gfx938", "Compute Unit": "64"},
        ])
        with patch.object(self.utils.subprocess, "run", return_value=output):
            self.assertIsNone(self.utils.get_CUs())

    def test_partial_gpu_agent_missing_cu_is_never_misjudged_homogeneous(self):
        output = _rocminfo([
            {"Name": "gfx938", "Compute Unit": "64"},
            {"Name": "gfx938"},
        ])
        with patch.object(self.utils.subprocess, "run", return_value=output):
            self.assertIsNone(self.utils.get_CUs())

    def test_zero_cu_or_probe_errors_return_none(self):
        zero_output = _rocminfo([
            {"Name": "gfx938", "Compute Unit": "64"},
            {"Name": "gfx938", "Compute Unit": "0"},
        ])
        with patch.object(self.utils.subprocess, "run", return_value=zero_output):
            self.assertIsNone(self.utils.get_CUs())

        err_output = _rocminfo([{"Name": "gfx938", "Compute Unit": "64"}], returncode=1)
        with patch.object(self.utils.subprocess, "run", return_value=err_output):
            self.utils.get_CUs.cache_clear()
            self.assertIsNone(self.utils.get_CUs())

        for exc in (FileNotFoundError("rocminfo"), subprocess.SubprocessError("timeout")):
            with patch.object(self.utils.subprocess, "run", side_effect=exc):
                self.utils.get_CUs.cache_clear()
                self.assertIsNone(self.utils.get_CUs())

    def test_no_gpu_agents_returns_none(self):
        output = _rocminfo([{"Name": "EPYC 9654", "Compute Unit": "96"}])
        with patch.object(self.utils.subprocess, "run", return_value=output):
            self.assertIsNone(self.utils.get_CUs())


if __name__ == "__main__":
    unittest.main()
