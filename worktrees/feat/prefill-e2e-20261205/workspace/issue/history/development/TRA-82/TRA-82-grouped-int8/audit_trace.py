"""Attribute every archived nmz30 grouped INT8 launch to its WO-A call."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import re


FRAMES = {
    '_int8_o_proj': 'projection',
    'try_grouped_projection': 'prepared',
    'grouped_projection': 'generic',
    '_wo_b_after_wo_a': 'consumer',
}
NEEDLES = re.compile(rb'_grouped_int8|_per_token_quant_int8|per_token_dynamic_quant_int8|'
                     rb'_wo_b_after_wo_a|v41_int8_projections\.py|execute_context_|'
                     rb'LaunchKernel|LaunchByPtr|Memcpy DtoD|hipMemcpy|cudaMemcpy')


def read_events(path):
    with gzip.open(path, 'rb') as trace:
        for line in trace:
            if line.strip() == b'"traceEvents": [':
                break
        else:
            raise ValueError(f'missing traceEvents in {path}')
        lines = []
        for line in trace:
            if line.startswith(b'  ]'):
                for _ in trace:
                    pass  # Verify the gzip CRC by reading to EOF.
                return
            lines.append(line)
            if line.startswith(b'  }'):
                payload = b''.join(lines)
                lines.clear()
                if NEEDLES.search(payload):
                    event = json.loads(payload.strip().rstrip(b','))
                    if event.get('ph') == 'X':
                        yield event
        raise ValueError(f'unterminated traceEvents in {path}')


def build_index(events):
    by_thread = defaultdict(list)
    for event in events:
        by_thread[event['pid'], event['tid']].append(event)
    for thread, spans in by_thread.items():
        spans.sort(key=lambda event: event['ts'])
        by_thread[thread] = ([event['ts'] for event in spans], spans)
    return by_thread


def enclosing(index, event):
    starts, spans = index.get((event['pid'], event['tid']), ((), ()))
    offset = bisect_right(starts, event['ts']) - 1
    if offset >= 0 and event['ts'] < starts[offset] + spans[offset]['dur']:
        return spans[offset]
    return None


def read_rank(path):
    calls = defaultdict(list)
    launches = defaultdict(list)
    kernels = []
    for event in read_events(path):
        name, category = event['name'], event['cat']
        if category == 'python_function':
            role = FRAMES.get(name.rsplit(': ', 1)[-1])
            if role:
                calls[role].append(event)
        elif category == 'user_annotation' and name.startswith('execute_context_'):
            calls['step'].append(event)
        elif category in ('cuda_runtime', 'cuda_driver'):
            correlation = event.get('args', {}).get('correlation')
            if correlation is not None:
                launches[correlation].append(event)
        elif ((category == 'kernel' and (name in ('_grouped_int8', '_per_token_quant_int8')
                                         or 'per_token_dynamic_quant_int8' in name))
              or (category == 'gpu_memcpy' and name == 'Memcpy DtoD')):
            kernels.append(event)

    index = {role: build_index(events) for role, events in calls.items()}
    by_projection = defaultdict(list)
    grouped_count = 0
    for event in kernels:
        correlation = event['args'].get('correlation')
        matches = []
        for launch in launches[correlation]:
            projection = enclosing(index['projection'], launch)
            if projection is not None:
                matches.append((launch, projection))
        if event['name'] == '_grouped_int8':
            grouped_count += 1
            assert len(matches) == 1, (path, event, matches)
        if matches:
            assert len(matches) == 1, (path, event, matches)
            launch, projection = matches[0]
            by_projection[projection['ts']].append((event, launch))

    by_step = defaultdict(list)
    for projection in calls['projection']:
        events = by_projection[projection['ts']]
        grouped, = ((event, launch) for event, launch in events
                    if event['name'] == '_grouped_int8')
        gemm, launch = grouped
        step = enclosing(index['step'], launch)
        assert step is not None, (path, launch)
        providers = [(role, span) for role in ('prepared', 'generic')
                     if role in index and (span := enclosing(index[role], launch))]
        (provider, provider_span), = providers
        ((quant, quant_launch),) = [(event, runtime) for event, runtime in events
                                    if 'quant_int8' in event['name']
                                    and enclosing(index[provider], runtime) == provider_span]
        assert quant['args']['stream'] == gemm['args']['stream'], (path, quant, gemm)
        assert quant['ts'] < gemm['ts'], (path, quant, gemm)
        consumers = [call for call in calls['consumer']
                     if call['tid'] == projection['tid']
                     and launch['ts'] < call['ts'] < projection['ts'] + projection['dur']]
        consumer, = consumers
        assert quant_launch['ts'] < launch['ts'] < consumer['ts'], path
        copies = [event for event, runtime in events if event['name'] == 'Memcpy DtoD'
                  and runtime['ts'] < consumer['ts']]
        by_step[step['ts']].append({
            'grouped_correlation': gemm['args']['correlation'],
            'grouped_us': gemm['dur'],
            'grouped_grid': gemm['args']['grid'],
            'grouped_block': gemm['args']['block'],
            'stream': gemm['args']['stream'],
            'projection': projection['name'],
            'provider': provider_span['name'],
            'consumer': consumer['name'],
            'quant': quant['name'],
            'quant_grid': quant['args']['grid'],
            'quant_correlation': quant['args']['correlation'],
            'quant_us': quant['dur'],
            'pre_consumer_dtod_us': round(sum(copy['dur'] for copy in copies), 6),
        })

    steps = []
    for step in sorted(calls['step'], key=lambda event: event['ts']):
        rows = by_step[step['ts']]
        assert len(rows) == 40, (path, step, len(rows))
        steps.append({
            'annotation': step['name'],
            'grouped_ms': round(sum(row['grouped_us'] for row in rows) / 1000, 6),
            'quant_ms': round(sum(row['quant_us'] for row in rows) / 1000, 6),
            'pre_consumer_dtod_ms': round(sum(row['pre_consumer_dtod_us'] for row in rows) / 1000, 6),
            'providers': dict(Counter(row['provider'] for row in rows)),
            'calls': rows,
        })
    assert grouped_count == 200 and len(steps) == 5, (path, grouped_count, len(steps))
    with path.open('rb') as trace:
        digest = hashlib.file_digest(trace, 'sha256').hexdigest()
    return {'rank': int(re.search(r'_rank(\d+)', path.name)[1]),
            'trace': path.name, 'sha256': digest, 'steps': steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace_dir', type=Path)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=8) as executor:
        ranks = sorted(executor.map(read_rank, args.trace_dir.glob('*.pt.trace.json.gz')),
                       key=lambda result: result['rank'])
    assert [result['rank'] for result in ranks] == list(range(8))
    print(json.dumps({'trace_dir': str(args.trace_dir), 'ranks': ranks}, indent=2))


if __name__ == '__main__':
    main()
