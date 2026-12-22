"""Attach host scopes to each rank-0 GPU dispatch launched in a 32K annotation."""
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

path = Path(sys.argv[1])
rows = json.load(gzip.open(path))['traceEvents']
windows = sorted((e['ts'], e['ts'] + e['dur'], e['name']) for e in rows
                 if e.get('cat') == 'user_annotation' and '(32768)' in e['name'])
devices = defaultdict(list)
threads = defaultdict(list)
for e in rows:
    cat = e.get('cat')
    if cat in ('kernel', 'gpu_memcpy', 'gpu_memset') and e['pid'] == 0:
        devices[e['args']['correlation']].append(e)
    elif cat in ('python_function', 'cpu_op', 'cuda_runtime'):
        if any(e['ts'] < end and e['ts'] + e['dur'] >= start for start, end, _ in windows):
            threads[e['tid']].append(e)
launch = {e['args']['correlation']: e for e in rows if e.get('cat') == 'cuda_runtime' and 'correlation' in e['args']}
seen = set()
print(path.name, windows)
dest = Path(__file__).parent / (path.parents[1].name + '.tsv.gz')
with gzip.open(dest, 'wt') as stream:
    out = csv.writer(stream, delimiter='\t')
    out.writerow(['step', 'kernel', 'us', 'ops', 'stack', 'stream', 'ts', 'bytes'])
    for tid, es in threads.items():
        stack = []
        for e in sorted(es, key=lambda x: (x['ts'], -x['dur'])):
            while stack and stack[-1]['ts'] + stack[-1]['dur'] <= e['ts']:
                stack.pop()
            if e['cat'] == 'cuda_runtime':
                for i, (start, end, _) in enumerate(windows):
                    if start <= e['ts'] < end:
                        for g in devices.get(e['args'].get('correlation'), []):
                            assert id(g) not in seen
                            seen.add(id(g))
                            chain = [x['name'] for x in stack if x['cat']=='python_function'
                                     and any(k in x['name'] for k in ('vllm','adapter','lightop','deep_ep','deep_gemm','aiter/'))]
                            ops = [x['name'] for x in stack if x['cat']=='cpu_op']
                            out.writerow([i, g['name'], g['dur'], '|'.join(ops), '|'.join(chain),
                                          g['tid'], g['ts'], g['args'].get('bytes','')])
            else:
                stack.append(e)
    for i, (start, end, _) in enumerate(windows):
        wall = [g for group in devices.values() for g in group if start <= g['ts'] < end]
        missing = [g for g in wall if id(g) not in seen]
        print(i, 'device-starts', len(wall), 'no in-window host launch', len(missing))
        # A sampling step from before this host scope may still be executing.
        # Verify these dispatches have a known CPU launch outside our full windows.
        for g in missing:
            host = launch[g['args']['correlation']]
            assert not any(a <= host['ts'] < b for a, b, _ in windows)
        print(i, 'outside-window launches verified', len(missing))
