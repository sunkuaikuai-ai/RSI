import bisect
import collections
import gzip
import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
for path in sorted(root.glob("*.pt.trace.json.gz")):
    with gzip.open(path, "rt", errors="replace") as stream:
        events = json.load(stream)["traceEvents"]
    rank = int(re.search(r"_ep(\d+)_", path.name)[1])
    labels = sorted((entry["ts"], entry["ts"] + entry["dur"]) for entry in events
                    if entry.get("cat") == "user_annotation" and entry.get("ph") == "X"
                    and entry["name"].startswith("execute_"))
    starts = [time for time, _ in labels]
    tracked = [collections.Counter() for row in starts]
    grids = [collections.Counter() for row in starts]
    longer = [[] for row in starts]
    calls = [collections.Counter() for row in starts]
    launch = {}
    for event in events:
        if event.get("ph") != "X" or "dur" not in event or event.get("cat") != "cuda_runtime":
            continue
        index = bisect.bisect_right(starts, event["ts"]) - 1
        if index < 0:
            continue
        elapsed = event["dur"] / 1000
        key = event["name"]
        corr = event.get("args", {}).get("correlation")
        if corr is not None:
            launch[corr] = index
        tracked[index][key] += elapsed
        calls[index][key] += 1
        if elapsed > 8:
            longer[index].append([round(elapsed, 3), key, round((event["ts"] - starts[index]) / 1000, 3)])
    for event in events:
        if event.get("cat") != "kernel" or "fusedDeepseekV4QNormRope" not in event["name"]:
            continue
        args = event["args"]
        if args.get("correlation") not in launch:
            continue
        index = launch[args["correlation"]]
        width = re.search("Float16, (\\d+),", event["name"])[1]
        key = f"{width}:{args['grid'][0]}"
        grids[index][key] += 1
    for index in range(len(starts)):
        print(json.dumps(dict(rank=rank, step=index, totals=tracked[index], calls=calls[index],
                              grids=grids[index], longest=sorted(longer[index], reverse=True)[:12])), flush=True)
