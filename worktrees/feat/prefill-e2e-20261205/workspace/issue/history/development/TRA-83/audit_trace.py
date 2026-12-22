#!/usr/bin/env python3
"""Attribute archived PCP gathers to the CPU call stack by HIP correlation."""
import argparse
from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys


EVENT_NAMES = re.compile(
    rb'"cat": "(?:kernel|cuda_runtime|cuda_driver)"|"name": "(?:nccl:|execute_context_)|'
    rb'"name": "[^"\n]*(?:vllm/models/deepseek_v41/|hcu_adapter/kernels/pcp|'
    rb'pcp_manager.py\(|moe_runner.py\(|/gpu/model_runner.py\(|dspark_graph.py\(|'
    rb'dsa_cache_layer_split.py\(|v41_pcp_layer_split.py\(|prefill_workspace.py\()'
)
SITE = re.compile(r'vllm/models/deepseek_v41/|hcu_adapter/kernels/pcp|pcp_manager.py\(|moe_runner.py\(|/gpu/model_runner.py\(|dspark_graph.py\(|dsa_cache_layer_split.py\(|v41_pcp_layer_split.py\(|prefill_workspace.py\(')


def records(path):
    with gzip.open(path, 'rb') as trace:
        for line in trace:
            if line.strip() == b'"traceEvents": [':
                break
        pending = bytearray()
        for line in trace:
            if line.startswith(b'  ],'):
                return
            pending.extend(line)
            if line.startswith(b'  }'):
                if EVENT_NAMES.search(pending):
                    event = json.loads(pending.strip().rstrip(b','))
                    if event['ph'] == 'X':
                        yield event
                pending.clear()
    raise ValueError(f'Incomplete traceEvents: {path}')


def interval_us(intervals):
    end = 0.0
    total = 0.0
    for start, stop in sorted(intervals):
        total += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return total


def summarize(rows, kernels):
    by_site = defaultdict(list)
    for row in rows:
        by_site[(row['stack'][0] if row['stack'] else '(unbound)', row['dtype'], row['in_nelems'])].append(row)
    per_site = []
    for (site, dtype, elems), calls in by_site.items():
        ranges = [(r['gpu_ts'], r['gpu_ts'] + r['gpu_us']) for r in calls]
        launch_starts = [r['launch_ts'] for r in calls]
        other = [
            (max(start, t), min(stop, t + d))
            for start, stop in ranges
            for t, d, kind in kernels if kind != '_allgather_base' and t < stop and t + d > start
        ]
        per_site.append(dict(site=site, calls=len(calls), dtype=dtype, in_nelems=elems,
                             gpu_us=round(sum(r['gpu_us'] for r in calls), 3),
                             gpu_overlap_other_kernel_us=round(interval_us(other), 3),
                             cpu_launch_span_us=round(max(launch_starts) - min(launch_starts), 3)))
    return per_site


def audit(path):
    print(f'begin {path}', file=sys.stderr, flush=True)
    phases, collectives, gathers, kernels, comm = [], [], [], [], []
    launches = {}
    frames = defaultdict(list)
    for event in records(path):
        cat, name, args = event['cat'], event['name'], event.get('args', {})
        if cat == 'kernel':
            kind = args.get('Collective name', '')
            kernels.append((event['ts'], event['dur'], kind))
            if 'nccl' in name.lower() or 'rccl' in name.lower() or kind:
                comm.append(event)
            if kind == '_allgather_base':
                gathers.append(event)
        elif cat in ('cuda_runtime', 'cuda_driver') and 'Launch' in name and 'correlation' in args:
            launches[args['correlation']] = event
        elif cat == 'python_function' and SITE.search(name):
            frames[event['tid']].append(event)
        elif name.startswith('execute_context_') and cat == 'user_annotation':
            phases.append(event)
        elif name.startswith('nccl:') and 'gather' in name:
            collectives.append(event)

    phases.sort(key=lambda e: e['ts'])
    phase_starts = [e['ts'] for e in phases]
    rows = defaultdict(list)
    for gather in sorted(gathers, key=lambda e: e['ts']):
        args = gather['args']
        launch = launches.get(args['correlation'])
        if launch is None:
            raise ValueError((path, 'missing launch', args))
        t, tid = launch['ts'], launch['tid']
        stack = sorted((e for e in frames[tid] if e['ts'] <= t < e['ts'] + e['dur']),
                       key=lambda e: (e['ts'], -e['dur']), reverse=True)
        host = [e for e in collectives if e['tid'] == tid and e['ts'] <= t < e['ts'] + e['dur']]
        assert len(host) == 1, (path, args, host)
        phase_i = bisect_right(phase_starts, t) - 1
        phase = phases[phase_i] if phase_i >= 0 else None
        inside = phase is not None and phase['tid'] == tid and t < phase['ts'] + phase['dur']
        rows[phase_i].append(dict(
            stack=[e['name'] for e in stack],
            stack_ids=[e.get('args', {}).get('Python id') for e in stack],
            inside_execute=inside, seq=args['Seq'], correlation=args['correlation'],
            event_id=host[0]['args'].get('Ev Idx'), collective=host[0]['name'],
            cpu_us=host[0]['dur'], launch_ts=t, gpu_ts=gather['ts'], gpu_us=gather['dur'],
            stream=args['stream'], dtype=args['dtype'], in_nelems=args['In msg nelems'],
            out_nelems=args['Out msg nelems'], group_ranks=args['Process Group Ranks'],
        ))
    result = []
    for i, calls in sorted(rows.items()):
        phase = phases[i] if i >= 0 else None
        step_kernels = [k for k in kernels if calls[0]['gpu_ts'] - 300_000 < k[0] < calls[-1]['gpu_ts'] + 300_000]
        result.append(dict(step=phase['name'] if phase else None,
                           execute_start_ts=phase['ts'] if phase else None,
                           execute_cpu_us=phase['dur'] if phase else None,
                           sites=summarize(calls, step_kernels), gathers=calls))
    comm_by_step = defaultdict(list)
    for event in comm:
        args = event.get('args', {})
        launch = launches.get(args.get('correlation'))
        if launch is None:
            continue
        t, tid = launch['ts'], launch['tid']
        i = bisect_right(phase_starts, t) - 1
        if i < 0:
            continue
        stack = sorted((e for e in frames[tid] if e['ts'] <= t < e['ts'] + e['dur']),
                       key=lambda e: (e['ts'], -e['dur']), reverse=True)
        comm_by_step[i].append(dict(
            name=event['name'], kind=args.get('Collective name'), args=args,
            launch_ts=t, gpu_ts=event['ts'], gpu_us=event['dur'],
            stack=[e['name'] for e in stack],
        ))
    for step, (i, _) in zip(result, sorted(rows.items())):
        step['comm'] = comm_by_step[i]
    with open(path, 'rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    print(f'end {path}: {len(gathers)} gathers, {len(phases)} steps', file=sys.stderr, flush=True)
    rank = int(re.search(r'_rank(\d+)\.', path.name)[1])
    return dict(path=str(path), sha256=digest, rank=rank, steps=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('traces', type=Path, nargs='+')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        print(json.dumps(list(pool.map(audit, args.traces)), indent=2))


if __name__ == '__main__':
    main()
