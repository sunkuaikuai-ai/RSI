# SPDX-License-Identifier: Apache-2.0
"""Adapter L2: launch an owned vllm serve process and run four smoke gates."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
import uuid

from tools.vllm_upstream_gate import write_json
from tools.vllm_gate_process import install_sigterm_handler, terminate_owned_group

ROOT = Path(__file__).resolve().parents[1]
GATES = ("G1-launch", "G2-generation", "G3-precision", "G4-long")
DEFAULT_MANIFEST = ROOT / "tests/manifests/vllm_l2_models.json"


class SuiteError(ValueError):
    pass


def completion_text(response):
    try:
        choice = response["choices"][0]
        text = choice["message"]["content"]
        if choice["finish_reason"] != "stop" or not isinstance(text, str) or not text.strip():
            raise SuiteError("empty, incomplete or non-text completion")
        return text.strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise SuiteError("invalid chat completion") from exc


def long_answer_ok(response):
    text = completion_text(response)
    usage = response.get("usage")
    tokens = usage.get("prompt_tokens", 0) if isinstance(usage, dict) else 0
    return isinstance(tokens, int) and tokens >= 2048 and "BLUEBIRD42" in text


def require_free_port(port):
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as exc:
            raise SuiteError(f"port {port} is already in use") from exc


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def server_argv(case, path, port, model_name):
    return ["vllm", "serve", str(path), "--served-model-name", model_name,
            "--host", "127.0.0.1", "--port", str(port), "--trust-remote-code",
            "--tensor-parallel-size", str(case["tp"]), "--dtype", "bfloat16",
            "--gpu-memory-utilization", "0.80", "--max-model-len", "8192",
            "--max-num-batched-tokens", "8192", "--max-num-seqs", "4",
            "--enable-prefix-caching", "--compilation-config",
            '{"cudagraph_mode":"FULL_AND_PIECEWISE"}']


class OwnedServer:
    """Never discover/terminate processes by name or port."""
    def __init__(self, command, log_path, env):
        self.command, self.log_path, self.env = command, Path(log_path), {**os.environ, **env}
        self.process = None
        self.log = None

    def __enter__(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = self.log_path.open("w", encoding="utf-8")
        try:
            self.process = subprocess.Popen(self.command, env=self.env, stdout=self.log,
                                            stderr=subprocess.STDOUT, start_new_session=os.name == "posix")
        except BaseException:
            self.log.close()
            raise
        return self

    def __exit__(self, *_):
        try:
            if self.process is not None:
                terminate_owned_group(self.process)
        finally:
            if self.log:
                self.log.close()


def http_json(base, path, payload=None, timeout=120):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    # Loopback validation must not inherit a corporate HTTP proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        value = json.load(response)
    if not isinstance(value, dict) or "error" in value:
        raise SuiteError("server returned an error or non-object response")
    return value


def wait_ready(server, base, model_name, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.process.poll() is not None:
            raise SuiteError(f"server exited during startup: {server.process.returncode}")
        try:
            response = http_json(base, "/v1/models", timeout=2)
            rows = response.get("data")
            if isinstance(rows, list) and any(isinstance(row, dict) and row.get("id") == model_name for row in rows):
                return
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise SuiteError("server readiness timeout")


def chat(base, name, prompt):
    return http_json(base, "/v1/chat/completions", {
        "model": name, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": 128, "chat_template_kwargs": {"enable_thinking": False},
    })


def run_case(case, model_root, output, *, devices, startup_timeout=1500, port=None,
             _command_builder=server_argv):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    result = {"id": case["id"], "gates": dict.fromkeys(GATES, "FAIL"), "verdict": "FAIL",
              "framework": "vllm", "layer": "L2", "accuracy_scope": "smoke-anchors-only"}
    try:
        root = Path(model_root).resolve()
        path = (root / case["path"]).resolve()
        if not path.is_relative_to(root) or not (path / "config.json").is_file():
            raise SuiteError(f"local checkpoint missing or outside model root: {path}")
        if len(devices) < case["tp"]:
            raise SuiteError("insufficient explicitly assigned devices")
        port = free_port() if port is None else port
        require_free_port(port)
        name = "ci-" + case["id"] + "-" + uuid.uuid4().hex
        command = _command_builder(case, path, port, name)
        result.update(command=command, model_path=str(path), devices=devices[:case["tp"]], served_model_name=name,
                      model_config_sha256=hashlib.sha256((path/"config.json").read_bytes()).hexdigest())
        visibility = ",".join(map(str, devices[:case["tp"]]))
        env = {"HIP_VISIBLE_DEVICES": visibility, "CUDA_VISIBLE_DEVICES": visibility, "HCU_ADAPTER_HOST": "vllm",
               "VLLM_ENGINE_READY_TIMEOUT_S": str(startup_timeout), "HF_HUB_OFFLINE": "1"}
        base = f"http://127.0.0.1:{port}"
        with OwnedServer(command, output/"server.log", env) as server:
            result["pid"] = server.process.pid
            wait_ready(server, base, name, startup_timeout)
            result["gates"]["G1-launch"] = "PASS"
            # Warmup is not counted as validation.
            completion_text(chat(base, name, "Say hello in one short sentence."))
            requests = [
                ("G2-generation", "Write one short sentence about the ocean.", lambda r: len(completion_text(r)) >= 4),
                ("G3-precision", "What is 2 + 2? Answer with the number only.",
                 lambda r: bool(re.fullmatch(r"4[.!]?", completion_text(r)))),
                ("G4-long", "The secret passphrase is BLUEBIRD42.\n" +
                 ("Paris is the capital of France. The Seine divides the city into the Left Bank and the Right Bank.\n" * 180) +
                 "What is the secret passphrase? Reply with the passphrase only.", long_answer_ok),
            ]
            result["responses"] = {}
            for gate, prompt, judge in requests:
                try:
                    response = chat(base, name, prompt)
                    result["responses"][gate] = response
                    result["gates"][gate] = "PASS" if judge(response) else "FAIL"
                except (OSError, ValueError, TypeError) as exc:
                    result.setdefault("errors", {})[gate] = str(exc)
            if server.process.poll() is not None:
                raise SuiteError("server exited before validation finished")
        result["verdict"] = "PASS" if all(state == "PASS" for state in result["gates"].values()) else "FAIL"
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        result["error"] = str(exc)
    finally:
        write_json(output/"result.json", result)
    return result


def load_models(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or not data.get("models"):
        raise SuiteError("invalid or empty model manifest")
    ids = set()
    for model in data["models"]:
        mid, path, tp = model.get("id", ""), model.get("path", ""), model.get("tp")
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", mid) or mid in ids:
            raise SuiteError("invalid or duplicate model id")
        parts = Path(path)
        if not path or parts.is_absolute() or ".." in parts.parts or "\\" in path or not isinstance(tp, int) or not 1 <= tp <= 8:
            raise SuiteError(f"invalid local checkpoint or TP: {mid}")
        ids.add(mid)
    return data["models"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model-root", type=Path, default=Path("/public/opendas/DL_DATA/llm-models"))
    parser.add_argument("--out", type=Path, default=Path("results/vllm-l2"))
    parser.add_argument("--devices", default="0")
    parser.add_argument("--startup-timeout", type=int, default=1500)
    args = parser.parse_args(argv)
    cases = load_models(args.manifest)
    ids = args.models or [case["id"] for case in cases]
    if len(ids) != len(set(ids)) or set(ids) - {case["id"] for case in cases}:
        parser.error("unknown or duplicate model ids")
    if not re.fullmatch(r"\d+(,\d+)*", args.devices) or len(set(args.devices.split(','))) != len(args.devices.split(',')):
        parser.error("devices must be unique explicit numeric IDs")
    devices = list(map(int, args.devices.split(',')))
    summary = {"framework": "vllm", "layer": "L2", "models": {}, "items": {}, "verdict": "FAIL"}
    try:
        summary["packages"] = {key: importlib.metadata.version(key) for key in ("vllm", "hcu-adapter", "torch")}
        for mid in ids:
            case = next(case for case in cases if case["id"] == mid)
            result = run_case(case, args.model_root, args.out/mid, devices=devices, startup_timeout=args.startup_timeout)
            summary["models"][mid] = result["gates"]
            summary["items"][mid] = result["verdict"]
            print(f"VLLM-L2: {mid} {result['verdict']}", flush=True)
        summary["verdict"] = "PASS" if all(value == "PASS" for value in summary["items"].values()) else "FAIL"
    except (OSError, ValueError, importlib.metadata.PackageNotFoundError) as exc:
        summary["error"] = str(exc)
    finally:
        write_json(args.out/"summary.json", summary)
    return int(summary["verdict"] != "PASS")


if __name__ == "__main__":
    install_sigterm_handler()
    raise SystemExit(main())
