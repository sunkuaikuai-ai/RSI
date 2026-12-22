#!/usr/bin/env python3
"""Measure collective kernel spans across synchronized ranks from the audit."""
from collections import Counter
import json
from pathlib import Path
import re
from statistics import median
import sys


def aggregate(path):
    traces = json.loads(path.read_text())
    assert len(traces) == 8
    by_rank = {int(re.search(r'_rank(\d+)\.', trace['path'])[1]): trace['collectives']
               for trace in traces}
    assert set(by_rank) == set(range(8))
    sequences = [e['Seq'] for e in by_rank[0]]
    assert all([e['Seq'] for e in events] == sequences for events in by_rank.values())
    assert len(sequences) % 5 == 0
    steps = []
    for start in range(0, len(sequences), 5):
        events = [rank_events[start:start + 5] for rank_events in by_rank.values()]
        assert len({e['step'] for batch in events for e in batch}) == 1
        assert Counter(e['frame'].split(': ')[-1] for e in events[0]) == {
            'build': 4, '_link_pcp_chunks': 1}
        collectives = []
        for call in zip(*events):
            for field in ('frame', 'Seq', 'In msg nelems', 'Out msg nelems', 'Group size', 'dtype'):
                assert len({e[field] for e in call}) == 1
            assert call[0]['Group size'] == 8 and call[0]['dtype'] == 'Long'
            starts = [e['kernel_ts'] for e in call]
            ends = [e['kernel_ts'] + e['kernel_us'] for e in call]
            collectives.append({
                'sequence': call[0]['Seq'], 'frame': call[0]['frame'],
                'per_rank_input_bytes': call[0]['In msg nelems'] * 8,
                'per_rank_output_bytes': call[0]['Out msg nelems'] * 8,
                'kernel_us_by_rank': [e['kernel_us'] for e in call],
                'rank_arrival_spread_us': round(max(starts) - min(starts), 3),
                'post_last_start_us': round(max(ends) - max(starts), 3),
                'cpu_collective_us_by_rank': [e['cpu_collective_us'] for e in call],
            })
        sums = [round(sum(c['kernel_us_by_rank'][r] for c in collectives), 3) for r in range(8)]
        steps.append({
            'step': events[0][0]['step'], 'calls': collectives,
            'sum_kernel_us_by_rank': sums,
            'sum_post_last_start_us': round(sum(c['post_last_start_us'] for c in collectives), 3),
            'median_cpu_collective_sum_us': round(median(sum(e['cpu_collective_us'] for e in batch)
                                                        for batch in events), 3),
        })
    return {'trace': str(path), 'steps': steps}


if __name__ == '__main__':
    print(json.dumps([aggregate(Path(arg)) for arg in sys.argv[1:]], indent=2))
