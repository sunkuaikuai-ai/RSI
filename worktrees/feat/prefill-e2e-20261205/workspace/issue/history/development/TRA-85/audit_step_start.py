#!/usr/bin/env python3
"""Measure the exposed portions of named worker CPU frames in archived traces."""

import argparse
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import re


WINDOW_US = 27000
DEVICE = {'kernel', 'gpu_memcpy', 'gpu_memset'}
DEVICE_CATEGORY = tuple(f'"cat": "{cat}"'.encode() for cat in DEVICE)
RUNTIME = {'cuda_runtime', 'cuda_driver'}
FRAME = re.compile(
    r'(?:^|/)(dsa_prefill_runner|dsa_prefill_pages|model_runner|pcp_manager|'
    r'block_table|buffer_utils|states|model_state|pcp_replay|torch_utils|'
    r'sparse_mla|pcp_dspark|shm_broadcast|multiproc_executor|model_worker|worker)'
    r'\.py\(\d+\): (.+)$'
)
SELECT = re.compile(
    rb'"cat": "(?:kernel|gpu_memcpy|gpu_memset|cuda_runtime|cuda_driver)"'
    rb'|aten::(?:item|_local_scalar_dense)'
    rb'|(?:dsa_prefill_runner|dsa_prefill_pages|model_runner|pcp_manager|block_table|'
    rb'buffer_utils|states|model_state|pcp_replay|torch_utils|sparse_mla|pcp_dspark)\.py\('
)
PREP = {
    'main_pages': ('dsa_prefill_pages', 'fresh_prefill_page_ids'),
    'swa_pages': ('dsa_prefill_pages', 'fresh_swa_prefill_page_ids'),
    'page_upload': ('dsa_prefill_runner', '_upload_page_lists'),
    'plugin_replay_plan': ('dsa_prefill_runner', 'prepare_inputs'),
    'core_inputs': ('model_runner', 'prepare_inputs'),
    'pcp_partition': ('pcp_manager', 'partition_batch'),
    'block_table_writes': ('block_table', 'apply_staged_writes'),
    'request_add': ('model_runner', 'add_requests'),
    'request_update': ('model_runner', 'update_requests'),
    'request_state': ('model_runner', 'gather_batch_req_state'),
    'pcp_attention': ('pcp_manager', 'prepare_attn'),
    'attention_metadata': ('model_state', 'prepare_attn'),
    'h2d_host': ('torch_utils', 'async_tensor_h2d'),
}


def trace_records(path, header):
    separator = b'\n  },\n'
    with gzip.open(path, 'rb') as source:
        for line in source:
            if b'"baseTimeNanoseconds"' in line:
                header['base_ns'] = int(line.split(b':', 1)[1].strip().rstrip(b','))
            if line.strip() == b'"traceEvents": [':
                break
        tail = b''
        while block := source.read(1 << 20):
            *records, tail = (tail + block).split(separator)
            for raw in records:
                yield raw
        raw, marker, _ = tail.partition(b'\n  ],')
        if not marker:
            raise ValueError(f'Unterminated trace in {path}')
        yield raw.removesuffix(b'\n  }')


def decode(raw):
    return json.loads(raw + b'\n  }')


def number(raw, field):
    start = raw.index(field) + len(field)
    return float(raw[start:raw.index(b'\n', start)].rstrip(b','))


def interval(event):
    return event['ts'], event['ts'] + event['dur']


def union(intervals, start, end):
    merged = []
    for left, right in sorted(intervals):
        left, right = max(start, left), min(end, right)
        if left >= right:
            continue
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(right, merged[-1][1])
        else:
            merged.append([left, right])
    return merged


def duration(intervals):
    return sum(right - left for left, right in intervals)


def overlap(left, right):
    return sum(max(0, min(b, d) - max(a, c)) for a, b in left for c, d in right)


def ms(microseconds):
    return round(microseconds / 1000, 6)


def frame_key(event):
    match = FRAME.search(event['name'])
    return match.groups() if match else None


def audit_step(step, host, device, launches):
    start, _ = interval(step)
    end = start + WINDOW_US
    host = [e for e in host if e['tid'] == step['tid'] and start <= e['ts'] < end]
    device = [e for e in device if e['ts'] < end and interval(e)[1] > start]
    busy = union(map(interval, device), start, end)
    kernels = [e for e in device if e['cat'] == 'kernel']
    nccl = [e for e in kernels if 'Collective name' in e['args'] or 'nccl' in e['name'].lower()]
    h2d = [e for e in device if e['cat'] == 'gpu_memcpy' and 'HtoD' in e['name']]
    frames = {key: [] for key in PREP}
    for event in host:
        key = frame_key(event)
        for group, target in PREP.items():
            if key == target:
                frames[group].append(event)

    def measured(events):
        own = union(map(interval, events), start, end)
        return dict(wall_ms=ms(duration(own)), device_idle_overlap_ms=ms(duration(own) - overlap(own, busy)))

    def exclusive(container, child):
        parent = union(map(interval, frames[container]), start, end)
        nested = union(map(interval, frames[child]), start, end)
        return ms(duration(parent) - overlap(parent, nested))

    def relative(event):
        return {'frame': event['name'].rsplit('/', 1)[-1], 'start_ms': ms(event['ts'] - start),
                'duration_ms': ms(event['dur'])}

    def device_record(event):
        call = launches.get(event['args'].get('correlation'))
        frame = None
        if call:
            candidates = [e for e in host if frame_key(e) and e['tid'] == call['tid']
                          and e['ts'] <= call['ts'] < interval(e)[1]]
            if candidates:
                frame = min(candidates, key=lambda e: e['dur'])['name'].rsplit('/', 1)[-1]
        return dict(relative(event), correlation=event['args'].get('correlation'),
                    sequence=event['args'].get('Seq'), host_frame=frame,
                    host_submit_us=call['ts'] if call else None, start_us=event['ts'])

    # A generous budget covering the named non-page operations before attention
    # metadata builders. The union includes nested H2D once and counts
    # request state, Core inputs, partition and the plugin replay extension once.
    remaining = ('plugin_replay_plan', 'core_inputs', 'pcp_partition', 'block_table_writes',
                 'request_add', 'request_update', 'request_state', 'pcp_attention')
    whole = ('main_pages', 'swa_pages', 'page_upload', *remaining, 'attention_metadata')
    frames_overlap = {key: measured(events) for key, events in frames.items()}
    clipped = [e for e in host if e['cat'] in RUNTIME and 'Synchronize' in e['name']]
    observed = union(map(interval, (e for key in whole for e in frames[key])), start, end)
    boundaries = union(observed + busy, start, end)
    return dict(
        step=step['name'], step_start_us=start, host_thread=step['tid'],
        device_idle_ms=ms(WINDOW_US - duration(busy)),
        kernels_only_idle_ms=ms(WINDOW_US - duration(union(map(interval, kernels), start, end))),
        idle_outside_named_cpu_ms=ms(WINDOW_US - duration(boundaries)),
        frames=frames_overlap,
        frame_names={key: [relative(e) for e in events] for key, events in frames.items() if events},
        partition_subset_of_core_inputs_ms=round(
            frames_overlap['core_inputs']['wall_ms'] - exclusive('core_inputs', 'pcp_partition'), 6),
        plugin_prepare_excluding_core_inputs_ms=exclusive('plugin_replay_plan', 'core_inputs'),
        non_page_no_metadata_budget=measured([e for key in remaining for e in frames[key]]),
        h2d_count=len(h2d), h2d_sum_ms=ms(sum(e['dur'] for e in h2d)),
        h2d_bytes=sum(e['args'].get('bytes', 0) for e in h2d),
        h2d_events=[device_record(e) for e in h2d],
        d2h=[relative(e) for e in device if 'DtoH' in e['name']],
        host_sync=[relative(e) for e in clipped],
        aten_item=measured([e for e in host if e['name'] == 'aten::item']),
        other_long_frames=[relative(e) for e in host if e['cat'] == 'python_function'
                           and 500 <= e['dur'] <= WINDOW_US and frame_key(e) not in PREP.values()],
        first_device=[device_record(e) for e in device[:4]],
        early_nccl=[device_record(e) for e in nccl],
    )


def audit(path):
    header, phases, host, device, launches = {}, [], [], [], {}
    for raw in trace_records(path, header):
        if b'"name": "execute_context_' in raw and b'"ph": "X"' in raw:
            phases.append(decode(raw))
    starts = sorted({e['ts'] for e in phases})
    for raw in trace_records(path, header):
        if b'"ph": "X"' not in raw:
            continue
        ts = number(raw, b'\n    "ts": ')
        prev = bisect_right(starts, ts) - 1
        in_window = prev >= 0 and ts < starts[prev] + WINDOW_US
        if not in_window:
            # Early launches can feed device work that crosses a step marker.
            if prev + 1 < len(starts) and any(cat in raw[:100] for cat in DEVICE_CATEGORY):
                if ts + number(raw, b'\n    "dur": ') > starts[prev + 1]:
                    device.append(decode(raw))
            continue
        if not SELECT.search(raw):
            continue
        event = decode(raw)
        category = event['cat']
        if category in DEVICE:
            device.append(event)
        else:
            host.append(event)
            if category in RUNTIME and 'correlation' in event['args']:
                launches[event['args']['correlation']] = event

    # Engine annotations can share the same name. The actual worker step
    # encloses Core input preparation on the same worker thread.
    input_frames = [e for e in host if frame_key(e) == PREP['core_inputs']]
    phases = [e for e in phases if any(x['tid'] == e['tid'] and e['ts'] <= x['ts'] < interval(e)[1]
                                     for x in input_frames)]
    assert phases, path
    phases.sort(key=lambda e: e['ts'])
    host.sort(key=lambda e: e['ts'])
    device.sort(key=lambda e: e['ts'])
    return dict(path=str(path), rank=int(re.search(r'rank(\d+)\.', path.name)[1]), **header,
                steps=[audit_step(e, host, device, launches) for e in phases])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('traces', type=Path, nargs='+')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        print('[')
        for idx, result in enumerate(pool.map(audit, args.traces)):
            print(',' if idx else '', json.dumps(result), flush=True)
        print(']')
