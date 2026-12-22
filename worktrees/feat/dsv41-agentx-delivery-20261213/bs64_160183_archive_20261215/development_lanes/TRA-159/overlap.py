import bisect
import collections
import gzip
import json
import re
import sys
from pathlib import Path


def merge(pairs):
    union = []
    for left, right in sorted(pairs):
        if union and left <= union[-1][1]:
            union[-1][1] = max(union[-1][1], right)
        elif right > left:
            union.append([left, right])
    return union


def clip(pairs, begin, end):
    return merge((max(left, begin), min(right, end)) for left, right in pairs if left < end and right > begin)


def overlap(first, second):
    total = 0.0
    pointer = 0
    for left, right in first:
        while pointer < len(second) and second[pointer][1] <= left:
            pointer += 1
        for index in range(pointer, len(second)):
            start, finish = second[index]
            if start >= right:
                break
            total += max(0, min(finish, right) - max(start, left))
    return round(total / 1000, 4)


def measure(path, parsed):
    prefix = path.name.split(".")[0]
    steps = json.loads((parsed / (prefix + ".summary.json")).read_text())["steps"]
    events = json.load(gzip.open(path, "rt", errors="replace"))["traceEvents"]
    runtime = collections.defaultdict(list)
    gpu = []
    parents = collections.defaultdict(list)
    for event in events:
        if event.get("ph") != "X" or "dur" not in event:
            continue
        span = (event["ts"], event["ts"] + event["dur"])
        if event.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
            gpu.append(span)
        if event.get("cat") == "cuda_runtime":
            runtime[event["name"]].append(span)
        if event.get("cat") == "cpu_op" and event["dur"] >= 8000:
            parents[event["tid"]].append((*span, event["name"]))
    allocations = collections.Counter()
    for event in events:
        if event.get("cat") != "cuda_runtime" or event.get("name") != "hipMalloc" or event["dur"] < 8000:
            continue
        enclosing = [(right - left, name) for left, right, name in parents[event["tid"]]
                     if left <= event["ts"] and event["ts"] + event["dur"] <= right + 1]
        for _, name in sorted(enclosing)[:4]:
            allocations[name] += 1
    for item in steps[:-1]:
        begin = item["marker_us"]
        end = begin + 1000 * item["cycle_ms"]
        busy = clip(gpu, begin, end)
        gaps = [(earlier, later) for earlier, later in zip([begin] + [tick[1] for tick in busy],
                                                          [tick[0] for tick in busy] + [end])
                if later > earlier]
        assert abs(overlap(gaps, gaps) - item["gap_ms"]) < .05
        result = dict(rank=prefix, step=item["index"], rows=item["rows"], cycle=item["cycle_ms"],
                      gap=item["gap_ms"], parents=allocations if item["index"] == 0 else {})
        for channel, keys in (("malloc", ("hipMalloc",)), ("free", ("hipFree",)),
                              ("memory", ("hipMalloc", "hipFree")), ("sync", ("hipEventSynchronize", "hipStreamSynchronize", "hipDeviceSynchronize"))):
            operations = clip([span for key in keys for span in runtime[key]], begin, end)
            result[channel] = overlap(operations, operations)
            result[channel + "_gap"] = overlap(operations, gaps)
        print(json.dumps(result), flush=True)


for trace in sorted(Path(sys.argv[1]).glob("*.pt.trace.json.gz")):
    measure(trace, Path(sys.argv[2]))
