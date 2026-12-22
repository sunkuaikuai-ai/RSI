#!/usr/bin/env python3
"""Attribute rank-local DtoD copies and count relevant device launches."""
import argparse
from collections import Counter, defaultdict
import gzip
import heapq
import json
import re


def events(path):
    select = re.compile(rb'"cat": "(?:kernel|gpu_memcpy|cuda_runtime|cuda_driver|cpu_op|python_function)"|ProfilerStep#')
    with gzip.open(path, 'rb') as source:
        for line in source:
            if line.strip() == b'"traceEvents": [':
                break
        record = bytearray()
        for line in source:
            if line.startswith(b'  ],'):
                return
            record.extend(line)
            if line.startswith(b'  }'):
                if select.search(record):
                    event = json.loads(record.strip().rstrip(b','))
                    if event.get('ph') == 'X':
                        yield event
                record.clear()


def audit(path):
    copies, kernels, steps = [], [], []
    launches, frames = {}, defaultdict(list)
    pyframes = {}
    for event in events(path):
        name, cat = event['name'], event.get('cat')
        args = event.get('args', {})
        if 'Memcpy DtoD' in name:
            copies.append(event)
        elif cat == 'kernel':
            if re.search(r'rope|copy|gather|swiglu|rmsnorm|rms_norm', name, re.I):
                kernels.append(event)
        elif cat in ('cuda_runtime', 'cuda_driver') and 'Memcpy' in name:
            launches[args.get('correlation')] = event
        elif name.startswith('ProfilerStep#'):
            steps.append(event)
        elif cat in ('python_function', 'cpu_op'):
            if cat == 'python_function':
                pyframes[args.get('Python id')] = event
            frames[event['tid']].append(event)

    by_thread = defaultdict(list)
    groups = defaultdict(lambda: [0, 0.0])
    for copy in copies:
        launch = launches.get(copy.get('args', {}).get('correlation'))
        if launch:
            by_thread[launch['tid']].append((launch, copy))
        else:
            groups[('unmatched',)][0] += 1
            groups[('unmatched',)][1] += copy['dur']
    for tid, pairs in by_thread.items():
        outer = iter(sorted(frames[tid], key=lambda e: e['ts']))
        frame = next(outer, None)
        active = []
        for launch, copy in sorted(pairs, key=lambda pair: pair[0]['ts']):
            ts = launch['ts']
            while frame is not None and frame['ts'] <= ts:
                heapq.heappush(active, (frame['ts'] + frame['dur'], id(frame), frame))
                frame = next(outer, None)
            while active and active[0][0] <= ts:
                heapq.heappop(active)
            path = [e['name'] for _, _, e in sorted(active, key=lambda x: x[2]['ts'])
                    if e['name'].startswith('aten::') or re.search(r'\.py\([0-9]+\):', e['name'])]
            step = next((s['name'] for s in steps if s['ts'] <= ts < s['ts'] + s['dur']), 'outside')
            key = (step, str(copy['args'].get('bytes')), *path[-9:])
            groups[key][0] += 1
            groups[key][1] += copy['dur']
    counts = defaultdict(lambda: [0, 0.0])
    for event in kernels:
        step = next((s['name'] for s in steps if s['ts'] <= event['ts'] < s['ts'] + s['dur']), 'outside')
        name = event['name'].split('<')[0].split('(')[0]
        counts[step, name][0] += 1
        counts[step, name][1] += event['dur']
    print(json.dumps(dict(
        copy_count=len(copies), copy_ms=sum(c['dur'] for c in copies) / 1000,
        copy_groups=[(n, round(us / 1000, 6), key) for key, (n, us) in sorted(groups.items(), key=lambda x: -x[1][1])],
        kernel_groups=[(n, round(us / 1000, 6), key) for key, (n, us) in sorted(counts.items(), key=lambda x: -x[1][1])],
    ), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace')
    audit(parser.parse_args().trace)
