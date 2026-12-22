#!/usr/bin/env python3
"""Verify the current archive's call counts and report rank-aligned timings."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
ARCHIVE = '20261206_134918_9FHgbQ'
EXPECTED = {
    'metadata': 8, 'Engram hashes': 2, 'full SWA': 20, 'replay SWA': 20,
    'CR2 history': 3, 'latent': 4, 'cut KV-only': 2, 'old sampling': 4,
}


def site(event):
    stack = ' '.join(event['stack'])
    if event['kind'] == 'broadcast':
        if '_broadcast_swa_cache' in stack:
            return 'SWA history broadcast'
        if '_broadcast_compressed_cache' in stack:
            return 'main KV broadcast'
        assert 'v41_pcp_layer_split.py(31): forward' in stack, stack
        return 'index K broadcast'
    if event['kind'] == 'all_to_allv':
        return 'all-to-all'
    assert event['kind'] == '_allgather_base', event['kind']
    if 'restore_hidden_states' in stack:
        return 'old sampling'
    if 'attention.py(701): forward_kv' in stack:
        return 'cut KV-only'
    if '_fused_qnorm_rope_kv_insert' in stack:
        return 'full SWA' if event['args']['In msg nelems'] == 2097152 else 'replay SWA'
    if 'compressor.py(322): forward' in stack:
        return 'CR2 history'
    if 'attention.py(859): _prepare_and_attn' in stack:
        return 'latent'
    if 'model.py(688): forward' in stack:
        return 'Engram hashes'
    assert any(tag in stack for tag in ('sparse_mla.py', 'model_state.py', 'pcp_dspark.py')), stack
    return 'metadata'


def ms_range(values):
    return ' / '.join(f'{n / 1000:.3f}' for n in (min(values), median(values), max(values)))


def aligned_timings(events):
    start = [row['gpu_ts'] for row in events]
    ends = [r['gpu_ts'] + r['gpu_us'] for r in events]
    return max(ends) - max(start), max(start) - min(start), max(ends) - min(ends)


def main():
    audit = json.loads((HERE / 'trace-audit-v4.json').read_text())
    traces = sorted((r for r in audit if ARCHIVE in r['path']), key=lambda r: r['rank'])
    assert [r['rank'] for r in traces] == list(range(8))
    print('Trace set', ARCHIVE)
    per_site = defaultdict(lambda: defaultdict(list))
    for index in range(1, 5):
        steps = [trace['steps'][index] for trace in traces]
        assert all('(32768)' in step['step'] for step in steps)
        step_calls = defaultdict(list)
        print('Window', index, steps[0]['step'])
        for rank, step in enumerate(steps):
            events = step['comm']
            counts = Counter(map(site, events))
            assert all(counts[k] == v for k, v in EXPECTED.items()), counts
            assert len(step['gathers']) == 63
            assert sum(row['inside_execute'] for row in step['gathers']) == 59
            assert counts['all-to-all'] == 2
            buckets = defaultdict(list)
            for event in events:
                label = site(event)
                args = event['args']
                step_calls[args['Seq'], args['Comms Id']].append(event)
                buckets[label].append(event['gpu_us'])
            groups = [
                ('all-gather', [v for k, a in buckets.items() if k in EXPECTED and k != 'old sampling' for v in a]),
                ('broadcast', [v for k, a in buckets.items() if k.endswith('broadcast') for v in a]),
            ]
            n = sum(len(a) for _, a in groups)
            total = sum(sum(a) for _, a in groups) / 1000
            print(f'  rank {rank}: {n} events, {total:.6f} ms',
                  ', '.join(f'{label} {len(a)} / {sum(a)/1000:.6f} ms' for label, a in groups))
            for label, times in buckets.items():
                per_site[label]['rank sums'].append(sum(times))
        step_sites = defaultdict(list)
        for calls in step_calls.values():
            assert len(calls) == 8, calls
            assert len({(site(row), row['kind'], row['args']['In msg nelems'], row['args']['dtype'])
                        for row in calls}) == 1
            step_sites[site(calls[0])].append(aligned_timings(calls))
        for label, calls in step_sites.items():
            per_site[label]['latest start to latest end'].append(sum(a for a, _, _ in calls))
            per_site[label]['start skew sums'].append(sum(b for _, b, _ in calls))
            per_site[label]['per-call end skew'].extend(c for _, _, c in calls)
            print(f'  {label}: {len(calls)} calls')
    print('\nSite, metric, ms min / median / max')
    for label, metrics in per_site.items():
        for metric, values in metrics.items():
            print(f'{label}\t{metric}\t{ms_range(values)}')
    print('\nRank0 historical full steps with exactly 92 all-gather plus broadcast events')
    for trace in audit:
        if trace['rank'] != 0:
            continue
        for index, step in enumerate(trace['steps']):
            if '(32768)' not in step['step']:
                continue
            events = [e for e in step['comm'] if e['kind'] == 'broadcast' or
                      (e['kind'] == '_allgather_base' and 'restore_hidden_states' not in ' '.join(e['stack']))]
            if len(events) == 92:
                print(trace['path'], index, f'{sum(e["gpu_us"] for e in events)/1000:.6f} ms')


if __name__ == '__main__':
    main()
