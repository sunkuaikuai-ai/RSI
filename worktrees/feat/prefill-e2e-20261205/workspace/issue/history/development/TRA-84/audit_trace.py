#!/usr/bin/env python3
"""Correlate rank-local host frames with HIP launches and device intervals."""
import argparse
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import re

SELECT = re.compile(
    rb'"cat": "(?:kernel|gpu_memcpy|gpu_memset|cuda_runtime|cuda_driver)"'
    rb'|1008042|execute_context_|ProfilerStep#|compressor_kv_score|fresh_prefill_page_ids'
    rb'|fresh_swa_prefill_page_ids|_request_pages|_upload_page_lists|async_tensor_h2d'
    rb'|partition_batch|_build.*segments|apply_staged_writes|aten::mm|aten::item'
    rb'|prepare_inputs|execute_model|_local_scalar_dense|hipStreamSynchronize'
)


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


def stop(event):
    return event['ts'] + event['dur']


def contains(parent, child):
    return parent['tid'] == child['tid'] and parent['ts'] <= child['ts'] < stop(parent)


def record(event, start):
    args = event.get('args', {})
    return dict(name=event['name'], start_ms=round((event['ts'] - start) / 1000, 6),
                duration_ms=round(event['dur'] / 1000, 6), tid=event['tid'],
                args={key: args[key] for key in ('correlation', 'stream', 'grid', 'block',
                                                'Ev Idx', 'Input Dims', 'Input type',
                                                'Input Strides', 'External id', 'bytes') if key in args})


def audit(path):
    ops = sorted(events(path), key=lambda e: e['ts'])
    worker_threads = {e['tid'] for e in ops if e['name'].endswith(': compressor_kv_score')}
    phases = [e for e in ops if e['tid'] in worker_threads and e['name'].startswith('execute_context_')]
    by_corr = {}
    for e in ops:
        corr = e.get('args', {}).get('correlation')
        if corr is not None and e['cat'] in ('kernel', 'gpu_memcpy', 'gpu_memset'):
            by_corr.setdefault(corr, []).append(e)
    exact = [e for e in ops if e.get('args', {}).get('Ev Idx') == 1008042]
    device_events = [e for e in ops if e['cat'] in ('kernel', 'gpu_memcpy', 'gpu_memset')]
    result = []
    for phase in phases:
        start = phase['ts']
        early = start + 27000
        host = [e for e in ops if contains(phase, e)]
        launches = [e for e in host if e['cat'] in ('cuda_runtime', 'cuda_driver')]
        device = [e for e in device_events if e['ts'] < early and stop(e) > start]
        cursor, busy = start, 0.
        for e in device:
            begin, end = max(cursor, e['ts']), min(early, stop(e))
            if end > begin:
                busy += end - begin
                cursor = end
        gemms = []
        for frame in (e for e in host if e['name'].endswith(': compressor_kv_score')):
            mm = [record(e, start) for e in host if e['name'] == 'aten::mm' and contains(frame, e)]
            calls = [e for e in launches if contains(frame, e)]
            gpu = []
            for call in calls:
                for event in by_corr.get(call.get('args', {}).get('correlation'), ()):
                    data = record(event, start)
                    concurrent = [other for other in device_events if other['tid'] != event['tid']
                                  and other['ts'] < stop(event) and stop(other) > event['ts']]
                    data['other_stream_kernel_overlap_ms'] = round(
                        union_ms(concurrent, event['ts'], stop(event), 'kernel'), 6)
                    gpu.append(data)
            gemms.append(dict(frame=record(frame, start), mm=mm,
                              hip_calls=[record(e, start) for e in calls], device=gpu))
        prep = [record(e, start) for e in host if e['ts'] < early and
                (e['cat'] == 'python_function' or e['name'] in ('aten::item', 'aten::_local_scalar_dense')
                 or 'Synchronize' in e['name'] or e['name'].endswith(': item'))]
        result.append(dict(step=phase['name'], start_us=start,
                           duration_ms=phase['dur']/1000, gemms=gemms,
                           early_device_busy_ms=busy/1000,
                           early_kernel_busy_ms=union_ms(device, start, early, 'kernel'),
                           early_device=[record(e, start) for e in device], early_cpu=prep))
    with path.open('rb') as f:
        digest = file_digest(f, 'sha256').hexdigest()
    return dict(path=str(path), sha256=digest,
                trace_events_at_index=[dict(record(e, e['ts']), ts_us=e['ts']) for e in exact],
                steps=result)


def union_ms(events, start, stop_us, category):
    cursor, busy = start, 0.
    for e in events:
        if e['cat'] == category:
            begin, end = max(cursor, e['ts']), min(stop_us, stop(e))
            if end > begin:
                busy += end - begin
                cursor = end
    return busy/1000


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    print(json.dumps(audit(parser.parse_args().path), indent=2))
