"""Read the recovered trace and attribute GPU launches to SWA prefill call sites."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import re
import sys


PYTHON = re.compile(rb'v41_pcp_layer_split\.py\(|prefill_workspace\.py\(|dsa_prefill_runner\.py\(|'
                    rb'dsa_cache_layer_split\.py\(|common/ops/cache_utils\.py\(|amd/rocm\.py\(|'
                    rb'v41_indexer\.py\(|mla_sparse_prefill_dtk\.py\(|flash_mla_interface\.py\(')


def read_events(path):
    with gzip.open(path, 'rb') as trace:
        for line in trace:
            if line.strip() == b'"traceEvents": [':
                break
        pending = b''
        while block := trace.read(8 * 1024**2):
            *rows, pending = (pending + block).split(b'\n  },\n')
            for row in rows:
                if (b'"cat": "kernel"' in row or b'LaunchKernel' in row
                        or b'"cat": "python_function"' in row and PYTHON.search(row)
                        or b'execute_context_' in row):
                    try:
                        yield json.loads(row + b'\n  }')
                    except json.JSONDecodeError:
                        if b'\n  ],\n' not in row:
                            raise


def index(events):
    grouped = defaultdict(list)
    for event in sorted(events, key=lambda event: event['ts']):
        grouped[event['tid']].append(event)
    return {tid: ([event['ts'] for event in group], group) for tid, group in grouped.items()}


def containing(by_tid, event):
    starts, group = by_tid.get(event['tid'], ([], []))
    offset = bisect_right(starts, event['ts']) - 1
    if offset >= 0:
        parent = group[offset]
        if event['ts'] < parent['ts'] + parent['dur']:
            return parent
    return None


def summarize(events):
    counts = Counter(event['name'] for event in events)
    times = Counter()
    for event in events:
        times[event['name']] += event['dur'] / 1000
    return {name: {'calls': counts[name], 'ms': round(time, 3)}
            for name, time in times.most_common()}


def read_rank(path):
    grouped = defaultdict(list)
    for event in read_events(path):
        if event['ph'] == 'X':
            grouped[event.get('cat')].append(event)
    cpu = grouped['python_function']
    core = index(event for event in cpu if 'amd/rocm.py(1224)' in event['name'])
    prepared = index(event for event in cpu if event['name'].endswith(': try_prepared_prefill'))
    combine_events = [event for event in cpu if event['name'].endswith(': combine_topk_swa_indices')
                      and containing(core, event)]
    combine = index(combine_events)
    launches = {event['args']['correlation']: event
                for category in ('cuda_runtime', 'cuda_driver') for event in grouped[category]
                if 'correlation' in event['args']}
    combine_kernels = [event for event in grouped['kernel']
                       if (launch := launches.get(event['args'].get('correlation'))) is not None
                       and containing(combine, launch)]
    calls = {}
    for event in combine_events:
        calls[event['ts']] = {'kernels': []}
    for event in combine_kernels:
        launch = launches[event['args']['correlation']]
        parent = containing(combine, launch)
        calls[parent['ts']]['kernels'].append(event)
    steps = [event for event in grouped['user_annotation'] if event['name'].startswith('execute_context_')]
    steps = index(steps)
    forwards = [event for event in cpu if 'v41_pcp_layer_split.py(' in event['name']
                and event['name'].endswith(': forward_mqa')]
    layer_index = index(forwards)
    layer_ids = {}
    step_ids = Counter()
    forwards = sorted(forwards, key=lambda event: event['ts'])
    for event in forwards:
        step = containing(steps, event)
        if step:
            key = (step['name'], step['ts'])
            layer_ids[event['ts']] = (step['name'], step['ts'], step_ids[key])
            step_ids[key] += 1
    forward_times = [event['ts'] for event in forwards]
    publishers = defaultdict(list)
    for event in cpu:
        if not event['name'].endswith(': _fp4_execute'):
            continue
        step = containing(steps, event)
        assert step is not None
        next_forward = forwards[bisect_left(forward_times, event['ts'] + event['dur'])]
        label, timestamp, order = layer_ids[next_forward['ts']]
        assert timestamp == step['ts']
        publishers[(label, timestamp)].append(order)
    samples = []
    for event in sorted(combine_events, key=lambda event: event['ts']):
        own = containing(layer_index, event)
        step, timestamp, layer = layer_ids[own['ts']]
        kernels = calls[event['ts']]['kernels']
        fill = [k['args'] for k in kernels if 'FillFunctor<int>' in k['name']]
        assert len(fill) == 1, fill
        samples.append({'step': step, 'step_ts': timestamp, 'layer_order': layer,
                        'prepared': bool(containing(prepared, event)),
                        'fill_grid': fill[0]['grid'], 'fill_block': fill[0]['block']})
    return {'rank': int(re.search(r'_rank(\d+)', path.name)[1]), 'trace': path.name,
            'python': summarize(cpu), 'combine_kernels': summarize(combine_kernels),
            'forwards_per_step': [[name, count] for (name, _), count in sorted(step_ids.items())],
            'index_published_at_layers': [[name, ts, sorted(layers)] for (name, ts), layers in sorted(publishers.items())],
            'chunks': samples}



if __name__ == '__main__':
    traces = sorted(Path(sys.argv[1]).glob('*.pt.trace.json.gz'))
    assert len(traces) == 8, len(traces)
    with ProcessPoolExecutor(max_workers=4) as pool:
        print(json.dumps(list(pool.map(read_rank, traces)), indent=2))
