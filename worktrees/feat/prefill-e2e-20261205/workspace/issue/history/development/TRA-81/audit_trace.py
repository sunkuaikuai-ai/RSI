#!/usr/bin/env python3
"""Recover host frames, collective payloads, and HIP kernel timings."""
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
TRACE = HERE.parents[3] / 'ifb/p/test_prof_p/20261205_082152_fMa4FR/torch_profiler'
SELECT = re.compile(rb'"cat": "(?:kernel|cuda_runtime|cuda_driver)"|pcp_dspark.py\([0-9]+\): _link_pcp_chunks|sparse_mla.py\(78\): build|nccl:_all_gather_base|execute_context_|aten::slice')


def events(path):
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
                if SELECT.search(record):
                    event = json.loads(record.strip().rstrip(b','))
                    if event.get('ph') == 'X':
                        yield event
                record.clear()
        raise ValueError(f'Unterminated trace array in {path}')


def audit(path):
    frames, phases, ops, launches, kernels, slices = [], [], [], {}, {}, []
    for event in events(path):
        cat, name, args = event['cat'], event['name'], event['args']
        if cat == 'python_function' and ('_link_pcp_chunks' in name or 'sparse_mla.py(78): build' in name):
            frames.append(event)
        elif cat == 'kernel' and args.get('Collective name') == '_allgather_base':
            kernels[args['correlation']] = event
        elif cat in ('cuda_runtime', 'cuda_driver') and 'Launch' in name and 'correlation' in args:
            launches[args['correlation']] = event
        elif name == 'nccl:_all_gather_base':
            ops.append(event)
        elif name.startswith('execute_context_'):
            phases.append(event)
        elif name == 'aten::slice' and 1008042 in args.values():
            slices.append(event)

    def within(child, parent):
        return (child['tid'] == parent['tid'] and parent['ts'] <= child['ts']
                < parent['ts'] + parent['dur'])

    found = []
    for frame in sorted(frames, key=lambda e: e['ts']):
        phase = next((e['name'] for e in phases if within(frame, e)), None)
        for op in (x for x in ops if within(x, frame)):
            for corr, kernel in kernels.items():
                if corr in launches and within(launches[corr], op):
                    found.append({'frame': frame['name'], 'frame_us': frame['dur'], 'step': phase,
                                  'cpu_collective_us': op['dur'], 'kernel_us': kernel['dur'],
                                  'kernel_ts': kernel['ts'], 'host_ts': op['ts'],
                                  'trace_event_idx': op['args'].get('Ev Idx'),
                                  **{k: kernel['args'].get(k) for k in
                                     ('In msg nelems', 'Out msg nelems', 'Group size', 'dtype', 'Seq')}})
    assert found, path
    return {'path': str(path), 'collectives': found, 'slice_event_1008042': slices}


if __name__ == '__main__':
    paths = sorted(TRACE.glob('*.trace.json.gz'))
    assert len(paths) == 8
    with ProcessPoolExecutor(max_workers=8) as pool:
        print(json.dumps(list(pool.map(audit, paths)), indent=2))
