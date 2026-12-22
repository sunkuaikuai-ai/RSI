"""Read archived Kineto traces and attribute the fixed-HT SwiGLU device cost."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import re
from statistics import median


KERNELS = {
    'native': b'swiglu_clamp_quant_kernel',
    'segmented': b'_quantize_segments',
    'row_id': b'_clamped_int8_2304',
    'scatter': b'"_scatter_fixed_int8"',
    'gemm': b'm_grouped_w4a8_gemm_nt_contiguous_wasp_bm128_bn512_bk64',
}
FRAMES = {
    'apply': b'ct_w4a8_runtime.py(',
    'row_count': b': _aligned_expert_row_count"',
    'wrapper': b': fuse_silu_mul_clamp_quant"',
}
NEEDLES = re.compile(b'|'.join(map(re.escape, (
    *KERNELS.values(), *FRAMES.values(), b'LaunchKernel', b'LaunchByPtr',
    b'execute_context_',
))))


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
                    pass  # Read to EOF to verify the gzip CRC.
                return
            lines.append(line)
            if not line.startswith(b'  }'):
                continue
            payload = b''.join(lines)
            lines.clear()
            if NEEDLES.search(payload):
                event = json.loads(payload.strip().rstrip(b','))
                if event.get('ph') == 'X':
                    yield payload, event
        raise ValueError(f'unterminated traceEvents in {path}')


def index_calls(calls):
    threads = defaultdict(list)
    for call in calls:
        threads[call['tid']].append(call)
    for tid, calls in threads.items():
        calls.sort(key=lambda call: call['ts'])
        threads[tid] = ([call['ts'] for call in calls], calls)
    return threads


def enclosing_call(index, launch):
    starts, calls = index.get(launch['tid'], ((), ()))
    pos = bisect_right(starts, launch['ts']) - 1
    if pos >= 0 and launch['ts'] < starts[pos] + calls[pos]['dur']:
        return calls[pos]
    return None


def milliseconds(durations):
    return round(sum(durations) / 1000, 6)


def read_rank(path):
    kernels, calls = defaultdict(list), defaultdict(list)
    launches = {}
    for payload, event in events(path):
        name, category = event['name'], event['cat']
        if category == 'kernel':
            for role, needle in KERNELS.items():
                if needle in payload:
                    kernels[role].append(event)
                    break
        elif category in ('cuda_runtime', 'cuda_driver'):
            correlation = event['args'].get('correlation')
            if correlation is not None:
                launches[correlation] = event
        elif category == 'python_function':
            for role, needle in FRAMES.items():
                if needle in payload and (role != 'apply' or name.endswith(': apply')):
                    calls[role].append(event)
        elif category == 'user_annotation' and name.startswith('execute_context_'):
            calls['step'].append(event)

    steps = sorted(calls['step'], key=lambda event: event['ts'])
    indexes = {role: index_calls(entries) for role, entries in calls.items()}
    sequences = defaultdict(list)
    for role, entries in kernels.items():
        for event in entries:
            launch = launches.get(event['args'].get('correlation'))
            if launch is None:
                continue
            apply = enclosing_call(indexes['apply'], launch)
            if apply is not None:
                sequences[apply['tid'], apply['ts']].append((role, event, launch))

    step_sequences = defaultdict(list)
    signatures, frame_names, stream_orders = Counter(), Counter(), Counter()
    for sequence in sequences.values():
        sequence.sort(key=lambda item: item[1]['ts'])
        roles = [item[0] for item in sequence]
        signatures[' '.join(roles)] += 1
        for position, (role, event, launch) in enumerate(sequence):
            if role != 'native':
                continue
            step = enclosing_call(indexes['step'], launch)
            assert step is not None, (path, launch)
            wrapper = enclosing_call(indexes.get('wrapper', {}), launch)
            frame_names[wrapper['name'] if wrapper else 'missing'] += 1
            neighbors = sequence[max(0, position - 1):position + 2]
            streams = [kernel['args']['stream'] for _, kernel, _ in neighbors]
            stream_orders['/'.join(map(str, streams))] += 1
            step_sequences[step['ts']].append(event)

    per_step = []
    for step in steps:
        entries = step_sequences[step['ts']]
        durations = [event['dur'] for event in entries]
        row_counts = [call['dur'] for call in calls['row_count']
                      if call['tid'] == step['tid']
                      and step['ts'] <= call['ts'] < step['ts'] + step['dur']]
        per_step.append({
            'annotation': step['name'],
            'native_launches': len(entries),
            'native_ms': milliseconds(durations),
            'native_us_min_median_max': [min(durations), median(durations), max(durations)]
            if durations else [],
            'grid_x_counts': dict(sorted(Counter(event['args']['grid'][0]
                                                for event in entries).items())),
            'row_count_calls': len(row_counts),
            'row_count_inclusive_host_ms': milliseconds(row_counts),
        })
    assert sum(step['native_launches'] for step in per_step) == len(kernels['native']), path
    with path.open('rb') as trace:
        digest = hashlib.file_digest(trace, 'sha256').hexdigest()
    return {
        'rank': int(re.search(r'_rank(\d+)', path.name)[1]),
        'trace': path.name,
        'sha256': digest,
        'kernel_counts': {role: len(kernels[role]) for role in KERNELS},
        'linked_sequences': dict(signatures),
        'native_kernel_symbols': sorted({event['name'] for event in kernels['native']}),
        'native_wrapper_frames': dict(frame_names),
        'gemm1_clamp_gemm2_streams': dict(stream_orders),
        'steps': per_step,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace_dirs', nargs='+', type=Path)
    args = parser.parse_args()
    runs = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for directory in args.trace_dirs:
            traces = sorted(directory.glob('*.pt.trace.json.gz'))
            ranks = sorted(pool.map(read_rank, traces), key=lambda rank: rank['rank'])
            assert [rank['rank'] for rank in ranks] == list(range(8)), directory
            runs.append({'trace_dir': str(directory), 'ranks': ranks})
    print(json.dumps({'runs': runs}, indent=2))


if __name__ == '__main__':
    main()
