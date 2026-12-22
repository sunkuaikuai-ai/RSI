"""Summarize live baseline gather kernels by Python caller and worker step."""

import json
import re
import subprocess
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


_PYTHON = re.compile(rb'"name": "(?:hcu_vllm_das/(?:dsa_prefill_runner\.py\(\d+\): execute_model|dsv41/(?:kv_gather|prefill_workspace)\.py\(\d+\): (?:gather|_gather|try_prepared_prefill))|vllm/models/deepseek_v41/(?:amd/rocm\.py\(\d+\): _forward_prefill|common/ops/cache_utils\.py\(\d+\): dequantize_and_gather_k_cache_triton)|hcu_adapter/kernels/dsv41_prefill_kv_gather_triton\.py\(\d+\): try_gather_compressed_prefill|vllm/v1/attention/backends/mla/sparse_swa\.py\(\d+\): get_prefill_chunk_plan)"')
_GATHER_NAMES = (b'"_dequantize_and_gather_k_one_pass_kernel"', b'"_gather_fp8_rows"')
_EVENT_NAME = b'    "name": '


def find_interval(intervals, starts, timestamp):
    index = bisect_right(starts, timestamp) - 1
    if index >= 0 and timestamp < intervals[index]['ts'] + intervals[index]['dur']:
        return index
    return None


def summarize(path):
    cpu = defaultdict(list)
    launches = {}
    kernels = []
    tid = None
    process = subprocess.Popen(['pigz', '-dc', str(path)], stdout=subprocess.PIPE)
    assert process.stdout is not None
    with process.stdout as trace:
        for line in trace:
            if not line.startswith(_EVENT_NAME):
                continue
            is_python = _PYTHON.match(line.lstrip()) is not None
            is_kernel = any(name in line for name in _GATHER_NAMES)
            is_launch = b'"hipModuleLaunchKernel"' in line
            if not (is_python or is_kernel or is_launch):
                continue
            record = [b'{\n', line]
            for body in trace:
                record.append(body)
                if body in (b'  },\n', b'  }\n'):
                    break
            if is_launch and not any(name in record[-3] for name in _GATHER_NAMES):
                continue
            event = json.loads(b''.join(record).rstrip().rstrip(b','))
            if is_python:
                label = event['name'].split('/')[-1].split('): ')[-1]
                cpu[label].append(event)
                if label == 'execute_model':
                    tid = event['tid']
            elif is_launch:
                launches[event['args']['correlation']] = (event['ts'], event['tid'])
            else:
                kernels.append(event)
    if process.wait() != 0:
        raise RuntimeError(f'Could not decompress {path}')

    for events in cpu.values():
        events[:] = sorted((event for event in events if event['tid'] == tid),
                           key=lambda event: event['ts'])
    starts = {label: [event['ts'] for event in events] for label, events in cpu.items()}
    totals = defaultdict(list)
    step_totals = defaultdict(list)
    unmatched = Counter()
    for event in kernels:
        correlation = event['args']['correlation']
        if correlation not in launches:
            unmatched[event['name']] += 1
            continue
        ts, launch_tid = launches[correlation]
        if launch_tid != tid:
            unmatched[event['name']] += 1
            continue
        step = find_interval(cpu['execute_model'], starts['execute_model'], ts)
        path_labels = ['_forward_prefill', '_gather', 'gather',
                       'try_gather_compressed_prefill', 'dequantize_and_gather_k_cache_triton']
        caller = ','.join(label for label in path_labels
                          if find_interval(cpu[label], starts.get(label, []), ts) is not None)
        grid = tuple(event['args']['grid'])
        step_totals[(step, event['name'], caller)].append(event['dur'])
        totals[(event['name'], grid, caller)].append(event['dur'])

    def aggregate(values):
        return {'calls': len(values), 'sum_ms': round(sum(values) / 1000, 3),
                'max_ms': round(max(values) / 1000, 3)}

    return {'file': path.name,
            'cpu': {label: aggregate([event['dur'] for event in events])
                    for label, events in cpu.items() if events},
            'kernels': [{'kernel': name, 'grid': grid, 'caller': caller, **aggregate(values)}
                        for (name, grid, caller), values in sorted(totals.items())],
            'steps': [{'step': step, 'kernel': name, 'caller': caller, **aggregate(values)}
                      for (step, name, caller), values in step_totals.items()],
            'unmatched': unmatched}


if __name__ == '__main__':
    files = sorted(Path(sys.argv[1]).glob('*.gz'))
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(summarize, files))
    json.dump(results, sys.stdout, indent=2)
    print()
