import collections
import json
import re
import statistics
import sys
from pathlib import Path


def read_steps(log):
    pattern = re.compile(r"AX159 step=(\d+) ts=([\d.]+) rows=(\d+) reqs=(\d+) continued=(\d+) largest=(\d+)")
    steps = []
    with log.open(errors="replace") as stream:
        for line in stream:
            match = pattern.search(line)
            if not match:
                continue
            step, timestamp, rows, count, continued, largest = match.groups()
            steps.append(dict(step=int(step), ts=float(timestamp), rows=int(rows), reqs=int(count),
                              continued=int(continued), largest=int(largest)))
    return steps


def stats(values):
    if not values:
        return None
    return dict(n=len(values), median=round(statistics.median(values), 3),
                mean=round(statistics.mean(values), 3), low=round(min(values), 3), high=round(max(values), 3))


def summarize(log, root):
    samples = read_steps(log)
    traces = [json.loads(path.read_text()) for path in sorted(root.glob("*.summary.json"))]
    assert len(traces) == 8
    shapes = [(step["rows"], step["reqs"]) for step in traces[0]["steps"]]
    assert all([(step["rows"], step["reqs"]) for step in trace["steps"]] == shapes for trace in traces)
    observed = [(step["rows"], step["reqs"]) for step in samples]
    positions = [spot for spot in range(len(samples) - len(shapes) + 1)
                 if observed[spot:spot+len(shapes)] == shapes]
    if len(positions) != 1:
        raise ValueError(("non-unique start", positions, shapes))
    anchor, = positions
    recorder = collections.defaultdict(list)
    for index, (first, second) in enumerate(zip(samples, samples[1:])):
        elapsed = 1000 * (second["ts"] - first["ts"])
        if index < 6 or first["rows"] != 32768 or second["ts"] - samples[3]["ts"] >= 179:
            continue
        side = ("prior" if index < anchor - 4 else "later"
                if index >= anchor + len(shapes) + 4 else "instrumented")
        if side != "instrumented":
            recorder[side].append(elapsed)
            recorder["no_trace"].append(elapsed)
            if (first["reqs"] == 1):
                recorder["solo"].append(elapsed)
            else:
                recorder["mixed"].append(elapsed)
    print("trace_first", samples[anchor]["step"], "sample_count", len(samples), "shapes", shapes)
    for key, values in recorder.items():
        print(key, stats(values), "effective_TPS", round(len(values)*32768000/sum(values)))
    for index, (rows, count) in enumerate(shapes[:-1]):
        group = [trace["steps"][index] for trace in traces]
        print(index, "rows", rows, "n", count, "continued", samples[anchor+index]["continued"],
              "largest", samples[anchor+index]["largest"], "cycle_ms", stats([step["cycle_ms"] for step in group]),
              "gap_ms", stats([step["gap_ms"] for step in group]))
    print("full_global_steps", [index for index, (rows, count) in enumerate(shapes[:-1]) if rows == 32768])


if __name__ == "__main__":
    summarize(*map(Path, sys.argv[1:]))
