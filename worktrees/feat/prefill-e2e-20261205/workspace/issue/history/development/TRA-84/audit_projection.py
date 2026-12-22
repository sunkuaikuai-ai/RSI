#!/usr/bin/env python3
"""Read a saved Kineto trace and join compressor projection events by launch ID."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re


DEVICE = {"kernel", "gpu_memcpy", "gpu_memset"}
RUNTIME = {"cuda_runtime", "cuda_driver"}
SELECT = re.compile(
    rb'"cat": "(?:kernel|gpu_memcpy|gpu_memset|cuda_runtime|cuda_driver)"'
    rb'|compressor_kv_score|_run_parallel_input_projections|execute_context_'
    rb'|ProfilerStep#|aten::mm|1008042'
)


def trace_events(path):
    with gzip.open(path, 'rb') as source:
        for line in source:
            if line.strip() == b'"traceEvents": [':
                break
        record = bytearray()
        index = 0
        for line in source:
            if line.startswith(b'  ],'):
                return
            record.extend(line)
            if line.startswith(b'  }'):
                if index == 1008042 or SELECT.search(record):
                    event = json.loads(record.strip().rstrip(b','))
                    if event['ph'] == 'X' or index == 1008042:
                        event['array_index'] = index
                        yield event
                index += 1
                record.clear()
        raise ValueError(f'Unterminated traceEvents in {path}')


def end(event):
    return event['ts'] + event['dur']


def summary(event):
    return {key: event[key] for key in (
        'name', 'ph', 'cat', 'pid', 'tid', 'ts', 'dur', 'args', 'array_index'
    ) if key in event}


def stream(event):
    return event.get('args', {}).get('stream', event['tid'])


def union_us(events, begin, stop):
    cursor = begin
    total = 0.0
    for event in events:
        left, right = max(cursor, event['ts']), min(stop, end(event))
        if right > left:
            total += right - left
            cursor = right
    return total


def audit(path):
    device = []
    host = []
    index_matches = []
    for event in trace_events(path):
        if event['array_index'] == 1008042 or event.get('args', {}).get('Ev Idx') == 1008042:
            index_matches.append(summary(event))
        if event['ph'] != 'X':
            continue
        if event['cat'] in DEVICE:
            device.append(event)
        else:
            host.append(event)

    device.sort(key=lambda event: event['ts'])
    host.sort(key=lambda event: event['ts'])
    host_starts = [event['ts'] for event in host]
    device_starts = [event['ts'] for event in device]
    max_device_duration = max(event['dur'] for event in device)
    by_correlation = defaultdict(list)
    for event in device:
        by_correlation[event['args'].get('correlation')].append(event)

    frames = [event for event in host if event['name'].endswith(': compressor_kv_score')]
    phases = [event for event in host if (
        event['name'].startswith('execute_context_') or event['name'].startswith('ProfilerStep#')
    )]
    projections = []
    for frame in frames:
        inside = [event for event in host[
            bisect_left(host_starts, frame['ts']):bisect_left(host_starts, end(frame))
        ] if event['tid'] == frame['tid']]
        matmuls = [event for event in inside if event['name'] == 'aten::mm']
        launches = [event for event in inside if event['cat'] in RUNTIME
                    and event.get('args', {}).get('correlation') in by_correlation]
        gpu = []
        for launch in launches:
            for kernel in by_correlation[launch['args']['correlation']]:
                begin, stop = kernel['ts'], end(kernel)
                overlapping = [event for event in device[
                    bisect_left(device_starts, begin - max_device_duration):
                    bisect_left(device_starts, stop)
                ] if end(event) > begin and stream(event) != stream(kernel)]
                stream_neighbors = [event for event in device[
                    bisect_left(device_starts, begin - max_device_duration - 2000):
                    bisect_right(device_starts, stop + 2000)
                ] if stream(event) == stream(kernel) and event is not kernel]
                gpu.append({
                    'launch': summary(launch),
                    'device': summary(kernel),
                    'overlap_any_us': union_us(overlapping, begin, stop),
                    'overlap_kernel_us': union_us(
                        [event for event in overlapping if event['cat'] == 'kernel'], begin, stop
                    ),
                    'overlapping': [summary(event) for event in overlapping],
                    'same_stream_neighbors': [summary(event) for event in stream_neighbors],
                })
        projections.append({
            'frame': summary(frame),
            'phases': [summary(event) for event in phases if event['ts'] <= frame['ts'] < end(event)],
            'matmuls': [summary(event) for event in matmuls],
            'gpu': gpu,
        })

    return {
        'trace': str(path),
        'index_matches': index_matches,
        'phase_events': [summary(event) for event in phases],
        'runtime_sync_calls': Counter(event['name'] for event in host
                                      if event['cat'] in RUNTIME and any(
                                          marker in event['name'] for marker in ('WaitEvent', 'Record', 'Synchronize')
                                      )),
        'projections': projections,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.trace), indent=2))
