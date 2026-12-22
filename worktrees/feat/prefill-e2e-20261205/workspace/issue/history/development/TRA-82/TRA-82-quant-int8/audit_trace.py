"""Join archived quantization kernels to HIP launches and enclosing host API frames."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
import re


TRITON = '_per_token_quant_int8'
NATIVE = 'per_token_dynamic_quant_int8_kernel'
APP_FRAME = re.compile(rb'"name": "(?:adapter[/.]|hcu_adapter/|hcu_vllm_das/|lightop/|vllm/|<built-in method .*quant)')
TARGET = re.compile(rb'_per_token_quant_int8|per_token_dynamic_quant_int8_kernel')


def events(path):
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
                    pass  # Verify gzip CRC.
                return
            lines.append(line)
            if not line.startswith(b'  }'):
                continue
            payload = b''.join(lines)
            lines.clear()
            if (TARGET.search(payload) or b'execute_context_' in payload
                    or b'"cat": "cpu_op"' in payload and b'quant' in payload
                    or b'"cat": "python_function"' in payload and APP_FRAME.search(payload)):
                event = json.loads(payload.strip().rstrip(b','), parse_float=Decimal)
                if event.get('ph') == 'X':
                    yield event
        raise ValueError(f'unterminated traceEvents in {path}')


def key(event):
    return event['pid'], event['tid']


def active_at(spans, launches):
    """Return every enclosing interval on the launch thread, outermost first."""
    spans = iter(sorted(spans, key=lambda event: (event['ts'], -event['dur'])))
    next_span = next(spans, None)
    active = []
    for launch in sorted(launches, key=lambda event: event['ts']):
        timestamp = launch['ts']
        active = [span for span in active if timestamp < span['ts'] + span['dur']]
        while next_span and next_span['ts'] <= timestamp:
            if timestamp < next_span['ts'] + next_span['dur']:
                active.append(next_span)
            next_span = next(spans, None)
        yield launch, active


def read_rank(path):
    kernels, launches, spans = {}, defaultdict(list), defaultdict(list)
    steps = []
    for event in events(path):
        category, name = event['cat'], event['name']
        if category == 'kernel' and (name == TRITON or NATIVE in name):
            correlation = event['args']['correlation']
            assert correlation not in kernels, (path, correlation)
            kernels[correlation] = event
        elif category in ('cuda_runtime', 'cuda_driver'):
            if 'correlation' in event['args'] and 'Launch' in name:
                launches[event['args']['correlation']].append(event)
        elif category in ('python_function', 'cpu_op'):
            spans[key(event)].append(event)
        elif category == 'user_annotation' and name.startswith('execute_context_'):
            steps.append(event)
            spans[key(event)].append(event)

    by_thread = defaultdict(list)
    for correlation, kernel in kernels.items():
        matches = [launch for launch in launches[correlation]
                   if launch['args'].get('kernel') == kernel['name']]
        launch, = matches
        by_thread[key(launch)].append(launch)

    signatures = {}
    calls = defaultdict(list)
    for thread, thread_launches in by_thread.items():
        for launch, active in active_at(spans[thread], thread_launches):
            step, = [span for span in active if span['cat'] == 'user_annotation'] or [None]
            frames = tuple(span['name'] for span in active if span['cat'] == 'python_function')
            ops = tuple(span['name'] for span in active if span['cat'] == 'cpu_op')
            assert frames or step is None, (path, launch)
            signature = signatures.setdefault((frames, ops), len(signatures))
            correlation = launch['args']['correlation']
            kernel = kernels[correlation]
            args = kernel['args']
            reference_ts = step['ts'] if step is not None else steps[0]['ts']
            calls[step['ts'] if step is not None else None].append({
                'stack': signature,
                'correlation': correlation,
                'api': launch['name'],
                'launch_external_id': launch['args'].get('External id'),
                'kernel': kernel['name'],
                'stream': args['stream'],
                'grid': args['grid'],
                'block': args['block'],
                'launch_offset_us': float(launch['ts'] - reference_ts),
                'gpu_offset_us': float(kernel['ts'] - reference_ts),
                'duration_us': float(kernel['dur']),
            })

    assert sum(map(len, calls.values())) == len(kernels), path
    assert Counter('(32768)' in step['name'] for step in steps) == {True: 4, False: 1}, path
    with path.open('rb') as trace:
        digest = hashlib.file_digest(trace, 'sha256').hexdigest()
    return {
        'rank': int(re.search(r'_rank(\d+)', path.name)[1]),
        'trace': path.name,
        'sha256': digest,
        'stacks': [{'frames': frames, 'cpu_ops': ops} for frames, ops in signatures],
        'outside_step_calls_relative_to_first_step': calls[None],
        'steps': [{'annotation': step['name'], 'calls': calls[step['ts']]}
                  for step in sorted(steps, key=lambda event: event['ts'])],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace_dir', type=Path)
    parser.add_argument('--rank', type=int)
    args = parser.parse_args()
    paths = sorted(args.trace_dir.glob('*.pt.trace.json.gz'))
    if args.rank is None:
        with ProcessPoolExecutor(max_workers=4) as executor:
            ranks = sorted(executor.map(read_rank, paths), key=lambda result: result['rank'])
        assert [result['rank'] for result in ranks] == list(range(8))
    else:
        path, = [path for path in paths if f'_rank{args.rank}.' in path.name]
        ranks = [read_rank(path)]
    print(json.dumps({'trace_dir': str(args.trace_dir), 'ranks': ranks}, separators=(',', ':')))


if __name__ == '__main__':
    main()
