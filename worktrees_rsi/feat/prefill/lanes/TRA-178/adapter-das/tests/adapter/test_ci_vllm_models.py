# SPDX-License-Identifier: Apache-2.0
"""No model/GPU dependencies: exercise HTTP validation and owned processes."""
import json
import os
from pathlib import Path
import socket
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from tools import vllm_model_suite as suite


class ModelSuiteTests(unittest.TestCase):
    def response(self, text="4", finish="stop", tokens=32):
        return {"choices": [{"message": {"content": text}, "finish_reason": finish}],
                "usage": {"prompt_tokens": tokens}}

    def test_completion_rejects_errors_empty_truncated_and_reasoning_only(self):
        for response in ({"error": "bad"}, {}, self.response(""),
                         self.response("4", "length"),
                         {"choices": [{"message": {"reasoning_content": "4"}, "finish_reason": "stop"}]}):
            with self.subTest(response=response), self.assertRaises(suite.SuiteError):
                suite.completion_text(response)
        self.assertEqual(suite.completion_text(self.response()), "4")

    def test_long_gate_requires_real_prompt_token_count_and_needle(self):
        self.assertFalse(suite.long_answer_ok(self.response("BLUEBIRD42", tokens=12)))
        self.assertFalse(suite.long_answer_ok(self.response("wrong", tokens=3000)))
        self.assertTrue(suite.long_answer_ok(self.response("BLUEBIRD42", tokens=3000)))
        response = self.response("BLUEBIRD42")
        response["usage"] = None
        self.assertFalse(suite.long_answer_ok(response))

    def test_launch_is_vllm_serve_with_graph_and_owned_model_name(self):
        argv = suite.server_argv({"tp": 1}, Path("/models/qwen"), 49123, "ci-owned")
        self.assertEqual(argv[:2], ["vllm", "serve"])
        self.assertIn("--served-model-name", argv)
        self.assertIn("ci-owned", argv)
        self.assertNotIn("--enforce-eager", argv)
        self.assertIn("FULL_AND_PIECEWISE", " ".join(argv))

    def test_missing_weights_emits_four_failed_gates(self):
        with tempfile.TemporaryDirectory() as temp:
            result = suite.run_case({"id": "missing", "path": "missing", "tp": 1},
                                    Path(temp), Path(temp) / "out", devices=[0], startup_timeout=2)
            self.assertEqual(set(result["gates"]), set(suite.GATES))
            self.assertEqual(set(result["gates"].values()), {"FAIL"})
            self.assertEqual(result["verdict"], "FAIL")

    def test_busy_port_rejected_without_touching_existing_listener(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            with self.assertRaises(suite.SuiteError):
                suite.require_free_port(port)
            self.assertGreaterEqual(listener.fileno(), 0)

    def test_process_cleanup_only_stops_owned_process(self):
        with tempfile.TemporaryDirectory() as temp:
            unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            try:
                with suite.OwnedServer([sys.executable, "-c", "import time; time.sleep(60)"],
                                       Path(temp)/"server.log", {} ) as server:
                    owned = server.process
                    self.assertIsNone(owned.poll())
                self.assertIsNotNone(owned.poll())
                self.assertIsNone(unrelated.poll())
            finally:
                unrelated.terminate()
                unrelated.wait(timeout=5)

    def test_real_http_process_four_gates_and_failure_artifacts(self):
        fake = Path(__file__).parent / "cases/ci_vllm_http_server.py"
        for mode, expected in (("good", "PASS"), ("short-context", "FAIL"),
                               ("truncated", "FAIL"), ("foreign", "FAIL")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root/"weights").mkdir()
                (root/"weights/config.json").write_text("{}")
                def builder(case, path, port, model_name):
                    return [sys.executable, str(fake), str(port), model_name, mode]
                owned_server = suite.OwnedServer
                def cpu_server(command, log_path, env):
                    return owned_server(command, log_path, {**env, "HCU_ADAPTER_HOST": "none"})
                with patch.object(suite, "OwnedServer", cpu_server):
                    result = suite.run_case({"id": "fake", "path": "weights", "tp": 1}, root, root/"out",
                                            devices=[0], startup_timeout=2, _command_builder=builder)
                self.assertEqual(result["verdict"], expected, result)
                saved = json.loads((root/"out/result.json").read_text())
                self.assertEqual(saved, result)
                self.assertTrue((root/"out/server.log").exists())
                if mode == "short-context":
                    self.assertEqual(result["gates"]["G4-long"], "FAIL")
                    self.assertEqual(result["gates"]["G1-launch"], "PASS")

    @unittest.skipUnless(os.name == "posix", "HCU controllers use POSIX process groups")
    def test_sigterm_cleans_actual_model_cli_and_upstream_owned_process(self):
        root_module = Path(__file__).resolve().parents[2]
        for kind in ("models", "upstream"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                pid_file = root/"owned.pid"
                (root/"weights").mkdir()
                (root/"weights/config.json").write_text("{}")
                manifest = root/"models.json"
                manifest.write_text(json.dumps({"schema_version": 1, "models": [{"id": "cpu", "path": "weights", "tp": 1}]}))
                child = "import os,time;from pathlib import Path;Path(os.environ['CI_OWNED_PID']).write_text(str(os.getpid()));time.sleep(60)"
                if kind == "models":
                    wrapper = """
import importlib.metadata, os, runpy, subprocess, sys
importlib.metadata.version = lambda name: 'cpu-fixture'
original = subprocess.Popen
def launch(command, *args, **kwargs):
    if command[0] == 'vllm':
        command = [sys.executable, '-c', os.environ['CI_CHILD_SCRIPT']]
        kwargs['env'] = dict(kwargs.get('env', os.environ), HCU_ADAPTER_HOST='none')
    return original(command, *args, **kwargs)
subprocess.Popen = launch
runpy.run_module('tools.vllm_model_suite', run_name='__main__')
"""
                    args = ["--manifest", str(manifest), "--model-root", str(root), "--out", str(root/"out")]
                else:
                    wrapper = """
import os, sys
from pathlib import Path
from tools.vllm_gate_process import install_sigterm_handler
from tools.vllm_upstream_gate import execute
install_sigterm_handler()
with open(os.devnull, 'w') as log:
    execute([sys.executable, '-c', os.environ['CI_CHILD_SCRIPT']], Path.cwd(), dict(os.environ), log, 60)
"""
                    args = []
                env = {**os.environ, "HCU_ADAPTER_HOST": "none", "PYTHONPATH": str(root_module),
                       "CI_CHILD_SCRIPT": child, "CI_OWNED_PID": str(pid_file)}
                unrelated = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(60)"], env=env)
                owned_pid = None
                with (root/"controller.log").open("w") as log:
                    controller = subprocess.Popen([sys.executable, "-c", wrapper, *args], env=env, cwd=root,
                                                  stdout=log, stderr=subprocess.STDOUT)
                    try:
                        deadline = time.monotonic()+10
                        while not pid_file.exists() and time.monotonic() < deadline and controller.poll() is None:
                            time.sleep(.05)
                        self.assertTrue(pid_file.exists(), (root/"controller.log").read_text())
                        owned_pid = int(pid_file.read_text())
                        controller.send_signal(signal.SIGTERM)
                        controller.wait(timeout=12)
                        self.assertNotEqual(controller.returncode, 0)
                        self.assertIsNone(unrelated.poll())
                        stat = Path(f"/proc/{owned_pid}/stat")
                        self.assertTrue(not stat.exists() or stat.read_text().split()[2] == "Z")
                        if kind == "models":
                            self.assertEqual(json.loads((root/"out/summary.json").read_text())["verdict"], "FAIL")
                    finally:
                        if controller.poll() is None:
                            controller.kill()
                            controller.wait()
                        if owned_pid:
                            try:
                                os.killpg(owned_pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                        unrelated.terminate()
                        unrelated.wait(timeout=5)

    def test_selected_devices_override_both_parent_visibility_masks(self):
        fake = Path(__file__).parent / "cases/ci_vllm_http_server.py"
        for tp, devices, expected in ((1, [0, 1, 2, 3], "0"), (2, [3, 5, 7], "3,5")):
            with self.subTest(tp=tp), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root/"weights").mkdir()
                (root/"weights/config.json").write_text("{}")
                captured = []
                def builder(case, path, port, model_name):
                    return [sys.executable, str(fake), str(port), model_name, "good"]
                owned_server = suite.OwnedServer
                def cpu_server(command, log_path, env):
                    server = owned_server(command, log_path, {**env, "HCU_ADAPTER_HOST": "none"})
                    captured.append(server.env)
                    return server
                with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2,3", "HIP_VISIBLE_DEVICES": "7,6,5,4"}), \
                        patch.object(suite, "OwnedServer", cpu_server):
                    result = suite.run_case({"id": "fake", "path": "weights", "tp": tp}, root, root/"out",
                                            devices=devices, startup_timeout=2, _command_builder=builder)
                    self.assertEqual(result["verdict"], "PASS", result)
                    self.assertEqual(captured[0]["HIP_VISIBLE_DEVICES"], expected)
                    self.assertEqual(captured[0]["CUDA_VISIBLE_DEVICES"], expected)
                    self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0,1,2,3")
                    self.assertEqual(os.environ["HIP_VISIBLE_DEVICES"], "7,6,5,4")


if __name__ == "__main__":
    unittest.main()
