"""Read the archived dp0 target graph, grouping by the hipGraphLaunch correlation."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
with gzip.open(path, "rt") as source:
    events = json.load(source)["traceEvents"]
groups = defaultdict(list)
for event in events:
    if event.get("cat") == "kernel":
        groups[event["args"]["correlation"]].append(event)
launches = sorted((e["ts"], e["args"]["correlation"]) for e in events if e["name"] == "hipGraphLaunch")
correlation = next(cid for _, cid in launches if sum("router_splitk_stage1" in e["name"] for e in groups[cid]) == 40)
group = groups[correlation]
streams = defaultdict(list)
for event in sorted(group, key=lambda e: e["ts"]):
    streams[event["tid"]].append(event)
shared = []
windows = []
for queue in streams.values():
    for i, event in enumerate(queue):
        if "swiglu_clamp_quant" in event["name"]:
            up, down = queue[i - 1], queue[i + 1]
            assert all("v30_ck_2buf" in e["name"] for e in (up, down))
            shared.extend((up, event, down))
            windows.append(down["ts"] + down["dur"] - up["ts"])
router = [e for e in group if "router_splitk_" in e["name"]]
ipc = [e for e in group if "_ipc_fast_kernel" in e["name"]]
combine = [e for e in ipc if "combine_" in e["name"]]
assert len(shared) == 120 and len(router) == 80 and len(ipc) == 160 and len(combine) == 80

def intersect(a, b):
    return sum(max(0, min(e["ts"] + e["dur"], f["ts"] + f["dur"]) - max(e["ts"], f["ts"]))
               for e in a for f in b) / 1000

def total(group):
    return sum(e["dur"] for e in group) / 1000

print(json.dumps(dict(trace=path.name, correlation=correlation, router_ms=total(router),
                      shared_up_ms=total(shared[::3]), clamp_ms=total(shared[1::3]),
                      shared_down_ms=total(shared[2::3]), shared_window_ms=sum(windows)/1000,
                      ipc_ms=total(ipc), combine_ms=total(combine),
                      ipc_intersection_shared_ms=intersect(ipc, shared),
                      combine_intersection_shared_ms=intersect(combine, shared)), indent=2))
