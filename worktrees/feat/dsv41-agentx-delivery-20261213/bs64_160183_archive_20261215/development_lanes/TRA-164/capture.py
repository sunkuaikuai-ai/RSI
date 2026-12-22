import datetime
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path


out, prefill = map(Path, sys.argv[1:3])
driver = int(sys.argv[3])
anchor_file = out / "anchor_ns"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
base = "http://1.1.1.5:1659"


def mark(*values):
    print(datetime.datetime.now().isoformat(timespec="milliseconds"), *values, flush=True)


def call(endpoint, payload=None):
    req = urllib.request.Request(base + "/" + endpoint, data=payload, method="POST",
                                 headers={"Content-Type": "application/json"})
    with opener.open(req, timeout=90) as response:
        mark(endpoint, response.status)
        assert response.status == 200


def files():
    return sorted((prefill / "profiles").glob("*.pt.trace.json.gz"))


deadline = time.monotonic() + 650
while time.monotonic() < deadline:
    os.kill(driver, 0)
    if (out / "driver.status").exists():
        raise RuntimeError("client exited before capture")
    if anchor_file.exists() and anchor_file.stat().st_size >= 18:
        offset = (time.time_ns() - int(anchor_file.read_text())) / 1e9
        if offset >= 10:
            with opener.open(base + "/metrics", timeout=5) as response:
                metrics = response.read().decode()
            waiting = sum(float(line.split()[-1]) for line in metrics.splitlines()
                          if line.startswith("vllm:num_requests_waiting{"))
            running = sum(float(line.split()[-1]) for line in metrics.splitlines()
                          if line.startswith("vllm:num_requests_running{"))
            if offset > 85:
                raise RuntimeError("no active P window")
            if running and (waiting >= 4 or offset >= 55):
                mark("W11 offset", offset, "P running", running, "waiting", waiting)
                break
    time.sleep(1)
else:
    raise RuntimeError("no live04 anchor")
assert not files()
mark("start requested")
call("start_profile", json.dumps(dict(delay_iterations=2, max_iterations=8)).encode())
deadline = time.monotonic() + 155
previous = None
while time.monotonic() < deadline:
    traces = files()
    sizes = [path.stat().st_size for path in traces]
    if len(traces) == 8 and min(sizes) > 0 and sizes == previous:
        break
    previous = sizes
    time.sleep(3)
mark("artifacts", len(traces), sizes)
if len(traces) != 8:
    call("stop_profile")
    time.sleep(5)
traces = files()
assert len(traces) == 8 and all(path.stat().st_size > 0 for path in traces)
mark("complete", [path.name for path in traces])
