"""Read existing proof snapshots and check each rank's length gate without RPC."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
GATE = json.loads((HERE / 'candidate.json').read_text())['kernel_witness_per_workload']


def counts(bucket, symbol):
    return sum(value for key, value in bucket.items()
               if key.startswith(symbol + ':') and '@' not in key)


def verdict(before, after, mode):
    result = {}
    helper = GATE['symbol'].rsplit(':', 1)[0] + ':_gather_prefill_chunk'
    for rank in range(8):
        key = f'workers/rank{rank}'
        a, b = before.get(key, {}), after[key]
        calls = counts(b, helper) - counts(a, helper)
        launches = counts(b, GATE['symbol']) - counts(a, GATE['symbol'])
        expected = launches == 0 if mode == 'zero' else launches > 0
        result[str(rank)] = {'helper': calls, 'kernel': launches, 'ok': calls > 0 and expected}
    return result


def check(directory):
    results = {}
    for label in ('4k', '64k'):
        snapshots = [json.loads((directory / f'prove-{label}-{side}.json').read_text())
                     for side in ('before', 'after')]
        results[label] = verdict(*(s['receipt']['witness'] for s in snapshots), GATE[label])
    return {'ok': all(row['ok'] for case in results.values() for row in case.values()), 'ranks': results}


def self_test():
    helper = GATE['symbol'].rsplit(':', 1)[0] + ':_gather_prefill_chunk:416'
    kernel = GATE['symbol'] + ':416'
    previous = {f'workers/rank{r}': {helper: 20, kernel: 10} for r in range(8)}
    short = {r: {**counts_by_fn, helper: 21} for r, counts_by_fn in previous.items()}
    long = {r: {**counts_by_fn, kernel: 12} for r, counts_by_fn in short.items()}
    assert all(r['ok'] for r in verdict(previous, short, 'zero').values())
    assert all(r['ok'] for r in verdict(previous, long, 'positive').values())
    assert not any(r['ok'] for r in verdict(previous, long, 'zero').values())
    assert not any(r['ok'] for r in verdict(previous, short, 'positive').values())
    assert not any(r['ok'] for r in verdict(previous, previous, 'zero').values())
    print(json.dumps({'synthetic_cases': 5, 'ranks_each': 8, 'ok': True}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('proof_dir', type=Path, nargs='?')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if args.proof_dir is None:
            parser.error('provide B proof snapshots or --self-test')
        result = check(args.proof_dir)
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result['ok'] else 1)
