import bisect
import collections
import gzip
import json
import re
import statistics
import sys
from pathlib import Path


def compact(name):
    return re.sub(r"\s+", " ", name).strip()[:230]


def extract(path):
    with gzip.open(path, "rt", errors="replace") as stream:
        events = json.load(stream)["traceEvents"]
    cpu = []
    launches = {}
    gpu = []
    markers = []
    for event in events:
        if event.get("ph") != "X" or "dur" not in event:
            continue
        kind = event.get("cat")
        name = event["name"]
        begin = event["ts"]
        end = begin + event["dur"]
        args = event.get("args") or {}
        correlation = args.get("correlation")
        if kind in ("cuda_runtime", "cuda_driver", "hip_runtime") and correlation is not None:
            launches[correlation] = begin
        if name.startswith("execute_") and "_generation_" in name:
            if kind == "user_annotation":
                cpu.append((begin, end, name))
            if kind == "gpu_user_annotation":
                markers.append((begin, end, name))
        if kind in ("kernel", "gpu_memcpy", "gpu_memset"):
            gpu.append((begin, end, name, args.get("stream"), correlation, kind))
    cpu.sort()
    gpu.sort(key=lambda item: item[0])
    markers.sort()
    starts = [annotation[0] for annotation in cpu]
    linked = [[] for annotation in cpu]
    for event in gpu:
        stamp = launches.get(event[4])
        if stamp is None:
            continue
        index = bisect.bisect_right(starts, stamp) - 1
        if index >= 0 and stamp < cpu[index][1]:
            linked[index].append(event)
    bounds = []
    for index, (begin, end, name) in enumerate(cpu):
        group = linked[index]
        if not group:
            raise RuntimeError(f"missing GPU correlation: {index} {name}")
        bounds.append((min(event[0] for event in group), max(event[1] for event in group)))
    assert bounds and all(left[0] < right[0] for left, right in zip(bounds, bounds[1:]))
    result = dict(file=path.name, annotations=len(cpu), gpu_markers=len(markers),
                  gpu_events=len(gpu), correlated=sum(map(len, linked)), steps=[])
    cursor = 0
    for index, (annot_begin, annot_end, name) in enumerate(cpu):
        begin, last_kernel = bounds[index]
        complete = index + 1 < len(cpu)
        end = bounds[index + 1][0] if complete else last_kernel
        extent = end - begin
        assert extent > 0
        hits = collections.Counter()
        duration = collections.Counter()
        streams = collections.Counter()
        gaps = []
        intervals = []
        previous = begin
        while cursor < len(gpu) and gpu[cursor][1] <= begin:
            cursor += 1
        for offset in range(cursor, len(gpu)):
            left, right, kernel, stream, corr, kind = gpu[offset]
            if left >= end:
                break
            left, right = max(begin, left), min(end, right)
            if left >= right:
                continue
            if left > previous:
                gaps.append((left - previous, previous - begin, compact(kernel)))
            previous = max(previous, right)
            label = compact(kernel)
            duration[label] += (right - left) / 1000
            hits[label] += 1
            streams[str(stream)] += (right - left) / 1000
            intervals.append((round((left - begin) / 1000, 6), round((right - begin) / 1000, 6), label, stream))
        if previous < end:
            gaps.append((end - previous, previous - begin, "end"))
        match = re.match(r"execute_(\d+)_context_(\d+)\(sq(\d+)sk(\d+)", name)
        row = dict(index=index, name=name, complete=complete, rows=int(match[1]) if match else None,
                   reqs=int(match[2]) if match else None, ctx=int(match[3]) if match else None,
                   sum_seq=int(match[4]) if match else None, marker_us=begin,
                   cpu_ms=(annot_end - annot_begin) / 1000, gpu_span_ms=(last_kernel - begin) / 1000,
                   cycle_ms=extent / 1000, gap_ms=sum(gap[0] for gap in gaps) / 1000,
                   max_gap_ms=max((gap[0] for gap in gaps), default=0) / 1000,
                   gaps=sorted(gaps, reverse=True)[:6], calls=len(intervals),
                   streams=streams, top=[(key, hits[key], round(value, 4)) for key, value in duration.most_common(65)])
        result['steps'].append(row)
        yield index, row, intervals
    yield None, result, None


def main():
    root, output = map(Path, sys.argv[1:])
    paths = sorted(root.glob("*.pt.trace.json.gz"))
    assert len(paths) == 8
    output.mkdir(exist_ok=False)
    for path in paths:
        print(path.name, flush=True)
        prefix = path.name.split(".")[0]
        with gzip.open(output / (prefix + ".kernels.jsonl.gz"), "xt", compresslevel=1) as stream:
            for index, row, intervals in extract(path):
                if index is None:
                    (output / (prefix + ".summary.json")).write_text(json.dumps(row, indent=2))
                    print("meta", row["annotations"], row["gpu_events"], row["correlated"], flush=True)
                else:
                    print(json.dumps(intervals, separators=(",", ":")), file=stream)
                    print(index, row["rows"], row["reqs"], row["sum_seq"], row["complete"],
                          *[round(row[key], 3) for key in ("cycle_ms", "gap_ms", "gpu_span_ms")], flush=True)
    print("validated 8 trace files", flush=True)


if __name__ == "__main__":
    main()
