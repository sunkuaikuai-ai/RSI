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
art = Path((out / "path").read_text().strip())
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


deadline = time.monotonic() + 140
clock = None
while time.monotonic() < deadline:
    os.kill(driver, 0)
    if (out / "driver.status").exists():
        raise RuntimeError("driver already stopped")
    if clock is None and (art / "console.log").exists():
        if "Waiting for event 'profiling phase sending'" in (art / "console.log").read_text(errors="replace"):
            clock = time.monotonic()
            mark("actual workload started")
    if clock is not None and time.monotonic() - clock >= 35:
        text = (prefill / "startup.log").read_text(errors="replace")
        sizes = list(map(int, re.findall(r"AX159 step=\d+ ts=[\d.]+ rows=(\d+)", text)))
        if sizes.count(32768) >= 4 or time.monotonic() - clock >= 60:
            mark("recent global row counts", sizes[-12:])
            break
    time.sleep(1)
else:
    raise RuntimeError("no confirmed traffic")
assert not files()
mark("start requested")
call("start_profile", json.dumps(dict(delay_iterations=2, max_iterations=8)).encode())
deadline = time.monotonic() + 90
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
