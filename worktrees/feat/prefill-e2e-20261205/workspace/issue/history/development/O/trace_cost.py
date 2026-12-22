"""Attribute the archived 52-expert fixed-receive scan, by HIP correlation."""
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sys


def one(path):
    fixed, calls, launches, scans, notify = [], [], {}, [], []
    needles = ('_count_expert_num_tokens', ': count_expert_num_tokens', ': _dispatch_fixed',
               'notify_dispatch<8, 128>')
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            if line.strip() == '"traceEvents": [':
                break
        row = []
        keep = False
        for line in stream:
            if line.strip() == '],':
                break
            row.append(line)
            keep |= any(needle in line for needle in needles)
            if not line.startswith('  }'):
                continue
            if keep:
                event = json.loads(''.join(row).strip().rstrip(','))
                name, kind = event['name'], event['cat']
                if kind == 'python_function' and name.endswith(': _dispatch_fixed'):
                    fixed.append(event)
                elif kind == 'python_function' and name.endswith(': count_expert_num_tokens'):
                    calls.append(event)
                elif kind == 'kernel' and name == '_count_expert_num_tokens':
                    scans.append(event)
                elif kind == 'kernel' and 'notify_dispatch<8, 128>' in name:
                    notify.append(event)
                elif kind in ('cuda_runtime', 'cuda_driver') and event['args'].get('kernel') == '_count_expert_num_tokens':
                    launches[event['args']['correlation']] = event
            row.clear()
            keep = False
    for event in scans:
        launch = launches[event['args']['correlation']]
        assert launch['args']['grid'] == [52, 1, 1], launch
        assert any(c['tid'] == launch['tid'] and c['ts'] <= launch['ts'] < c['ts'] + c['dur']
                   for c in calls), launch
    assert len(fixed) == len(calls) == len(scans) == len(notify) == 200
    return {'rank': int(path.name.split('_rank')[1].split('.')[0]), 'trace': path.name,
            'fixed_dispatch': len(fixed), 'notify_int64_pointer': sum('long*' in e['name'] for e in notify),
            'scan_launches': len(scans), 'scan_gpu_ms': round(sum(e['dur'] for e in scans) / 1000, 3),
            'scan_python_inclusive_ms': round(sum(e['dur'] for e in calls) / 1000, 3)}


if __name__ == '__main__':
    files = sorted(Path(sys.argv[1]).glob('*.pt.trace.json.gz'))
    assert len(files) == 8
    with ProcessPoolExecutor(max_workers=4) as pool:
        result = sorted(pool.map(one, files), key=lambda record: record['rank'])
    print(json.dumps(result, indent=2))
