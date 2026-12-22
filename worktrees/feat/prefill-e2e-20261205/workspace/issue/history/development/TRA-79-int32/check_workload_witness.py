#!/usr/bin/env python3
"""Require a real Core packing hit in each pair of saved workload receipts."""
import json
from pathlib import Path
import sys


def deltas(before, after, target):
    def count(receipt):
        return sum(value for key, value in receipt['receipt']['witness'].get('core', {}).items()
                   if key.startswith(target + ':'))
    return count(after) - count(before)


def main(run):
    spec = json.loads((Path(__file__).resolve().parent / 'candidate.json').read_text())
    witness, = spec['core_witness']
    hits = {}
    for workload in ('4k', '64k'):
        before, after = [json.loads((run / 'B' / f'prove-{workload}-{side}.json').read_text())
                         for side in ('before', 'after')]
        hits[workload] = deltas(before, after, witness)
    print(json.dumps({'core_witness': witness, 'delta': hits}, indent=2))
    return 0 if all(count > 0 for count in hits.values()) else 1


if __name__ == '__main__':
    sys.exit(main(Path(sys.argv[1])))
