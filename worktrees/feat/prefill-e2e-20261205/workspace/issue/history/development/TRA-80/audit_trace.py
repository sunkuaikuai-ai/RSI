#!/usr/bin/env python3
"""Bind the four stock restores and DSpark projection to actual HIP kernels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import re

NEEDLES = re.compile(
    rb'"cat": "(?:kernel|cuda_runtime|cuda_driver)"|execute_context_|'
    rb'restore_for_sampling|restore_hidden_states|: sample_tokens|: sample"|'
    rb'vllm_hcu/v1/hcu_model_runner_v2|compute_prompt|: compute_logits|'
    rb'dspark_graph.py\(369\)|dflash/speculator.py\(|amd/dspark.py\(|'
    rb'dsv41_dspark.py\(104\)|nccl:all_gather|AllGather|aten::index|aten::cat|aten::linear|'
    rb'fused_deepseek_v4_kv_rope_insert'
)


def events(path):
    with gzip.open(path, 'rb') as source:
        for line in source:
            if line.strip() == b'"traceEvents": [':
                break
        else:
            raise ValueError(f'No trace event array in {path}')
        record = bytearray()
        for line in source:
            if line.startswith(b'  ],'):
                return
            record.extend(line)
            if line.startswith(b'  }'):
                if NEEDLES.search(record):
                    event = json.loads(record.strip().rstrip(b','))
                    if event.get('ph') == 'X':
                        yield event
                record.clear()
        raise ValueError(f'Unterminated trace event array in {path}')


def within(event, parent):
    return (event['tid'] == parent['tid'] and parent['ts'] <= event['ts']
            < parent['ts'] + parent['dur'])


def summarize(event):
    args = event['args']
    return {'name': event['name'], 'correlation': args['correlation'],
            'grid': args['grid'], 'stream': args['stream'], 'gpu_us': event['dur'],
            **{key: args[key] for key in ('Collective name', 'In msg nelems', 'Out msg nelems',
                                            'Group size', 'dtype', 'Seq', 'Process Group Ranks') if key in args}}


def audit(path):
    frames = []
    annotations = []
    gpu = {}
    launches = {}
    ops = []
    for event in events(path):
        category, name = event['cat'], event['name']
        if category == 'kernel':
            if event['args'].get('Collective name') == '_allgather_base' or 'Cijk_' in name:
                gpu[event['args']['correlation']] = event
        elif category in ('cuda_runtime', 'cuda_driver'):
            corr = event['args'].get('correlation')
            if corr is not None and 'Launch' in name:
                launches[corr] = event
        elif category == 'python_function':
            frames.append(event)
        elif category == 'cpu_op' and name in ('aten::index', 'aten::cat', 'aten::linear'):
            ops.append(event)
        elif category == 'user_annotation' and name.startswith('execute_context_'):
            annotations.append(event)
    paired = [(launches[corr], kernel) for corr, kernel in gpu.items() if corr in launches]
    steps = []
    restore_calls = sorted((e for e in frames if e['name'].endswith(': restore_for_sampling')),
                           key=lambda event: event['ts'])
    assert len(restore_calls) == len(annotations) == 5, (path, len(restore_calls), len(annotations))
    for restore in restore_calls:
        runner, = (e for e in frames if '/gpu/model_runner.py(' in e['name']
                   and e['name'].endswith(': sample_tokens') and within(restore, e))
        phase = max((e for e in annotations if e['ts'] < runner['ts']), key=lambda e: e['ts'])
        calls = sorted((e for e in frames if within(e, restore)
                        and e['name'].endswith(': restore_hidden_states')), key=lambda e: e['ts'])
        assert len(calls) == 4 and 'generation_0(0)' in phase['name']
        kernels = []
        for call in calls:
            gpu_call, = (kernel for launch, kernel in paired if within(launch, call)
                         and kernel['args'].get('Collective name') == '_allgather_base')
            summary = summarize(gpu_call)
            assert summary['Group size'] == 8 and summary['dtype'] == 'BFloat16'
            assert summary['Process Group Ranks'] == '[0, 1, 2, 3, 4, 5, 6, 7]'
            assert summary['Out msg nelems'] == 8 * summary['In msg nelems']
            kernels.append(summary)
        model, = (e for e in frames if within(e, runner) and 'amd/dspark.py(145)' in e['name'])
        wrapper, = (e for e in frames if within(model, e) and 'dspark_graph.py(369)' in e['name'])
        # The host library launch lies inside the exact F.linear operator.
        linear, = (e for e in ops if within(e, model) and e['name'] == 'aten::linear')
        gemm, = (kernel for launch, kernel in paired if within(launch, linear)
                 and 'Cijk_' in kernel['name'])
        query_frames = [e['name'] for e in frames if within(e, wrapper)
                        and e['name'].endswith((': _generate_draft', ': _run_model', ': _prepare_graph_replay'))]
        assert not query_frames
        logprobs = [e for e in frames if within(e, runner) and '/sample/prompt_logprob.py(' in e['name']]
        assert len(logprobs) == 2 and not any(
            e['name'].endswith(': compute_logits') and any(within(e, p) for p in logprobs)
            for e in frames
        ), path
        adapters = [e['name'] for e in frames if within(runner, e)
                    and 'hcu_model_runner_v2.py(' in e['name'] and e['name'].endswith(': sample_tokens')]
        assert not adapters, adapters
        steps.append({'phase': phase['name'], 'phase_start_us': phase['ts'],
                      'runner': runner['name'], 'restore': restore['name'],
                      'restore_cpu_us': restore['dur'], 'four_gathers': kernels,
                      'wrapper': wrapper['name'], 'projection': summarize(gemm),
                      'gather_rows_per_rank': [k['In msg nelems'] // 5120 for k in kernels],
                      'prompt_logprobs_compute_logits_calls': 0, 'draft_query_calls': 0})
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    return {'rank': int(re.search(r'_rank(\d+)\.', path.name)[1]), 'path': str(path),
            'sha256': digest, 'steps': steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace_dir', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    paths = sorted(args.trace_dir.glob('*.pt.trace.json.gz'))
    assert len(paths) == 8, paths
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        ranks = sorted(pool.map(audit, paths), key=lambda rank: rank['rank'])
    assert [rank['rank'] for rank in ranks] == list(range(8))
    assert all([s['phase'] for s in r['steps']] == [s['phase'] for s in ranks[0]['steps']]
               for r in ranks)
    for index in range(len(ranks[0]['steps'])):
        contracts = [tuple((k['Seq'], k['In msg nelems']) for k in r['steps'][index]['four_gathers'])
                     for r in ranks]
        assert len(set(contracts)) == 1, (index, contracts)
    print(json.dumps({'ranks': ranks}, indent=2))


if __name__ == '__main__':
    main()
