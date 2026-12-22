#!/usr/bin/env python3
"""Check saved timed-batch receipts for zero 4K hits and 64 hits at 64K."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check(spec, batches):
    target, = spec['core_witness']
    expected = spec['expected_core_witness_per_workload']
    observed = {}
    for workload, (before, after) in batches.items():
        counts = []
        for snapshot in (before, after):
            core = snapshot['receipt']['witness']['core']
            matching = [value for key, value in core.items() if key.startswith(target + ':')]
            if len(matching) != 1 or type(matching[0]) is not int or matching[0] < 0:
                raise ValueError(f'Missing or invalid Core witness for {workload}: {matching}')
            counts.append(matching[0])
        observed[workload] = counts[1] - counts[0]
    return {'ok': observed == expected, 'target': target, 'expected': expected, 'delta': observed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Formal run directory containing B/')
    args = parser.parse_args()
    spec = json.loads((HERE / 'candidate.json').read_text())
    batches = {
        label: [json.loads((args.run / 'B' / f'prove-{label}-{side}.json').read_text())
                for side in ('before', 'after')]
        for label in spec['expected_core_witness_per_workload']
    }
    result = check(spec, batches)
    print(json.dumps(result, indent=2))
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
