"""Summarize the saved profiler, including whether page planning reached attention."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import re
import sys


NAMES = re.compile(rb'"name": "(?:hcu_vllm_das/(?:dsa_prefill_runner\.py\(\d+\): (?:execute_model|_add_swa_pages)|v41_pcp_layer_split\.py\(\d+\): _forward_prefill|dsv41/prefill_workspace\.py\(\d+\): plan)|vllm/v1/attention/backends/mla/sparse_swa\.py\(\d+\): get_prefill_chunk_plan)"')


def summarize(path):
    events = defaultdict(list)
    with gzip.open(path, 'rb') as trace:
        for line in trace:
            if not line.startswith(b'    "name": ') or not NAMES.match(line.lstrip()):
                continue
            record = [b'{\n', line]
            for body in trace:
                record.append(body)
                if body in (b'  },\n', b'  }\n'):
                    break
            event = json.loads(b''.join(record).rstrip().rstrip(b','))
            events[event['name'].rsplit('): ', 1)[1]].append(event)
    steps = []
    for step in sorted(events['execute_model'], key=lambda item: item['ts']):
        def inside(parent, child):
            return (parent['tid'] == child['tid'] and
                    parent['ts'] <= child['ts'] < parent['ts'] + parent['dur'])

        calls = [e for e in events['get_prefill_chunk_plan'] if inside(step, e)]
        owned = [e for e in calls if any(inside(p, e) for p in events['_forward_prefill'])]
        prepared = [e for e in owned if any(inside(p, e) for p in events['plan'])]
        steps.append(dict(calls=len(calls), owned=len(owned), prepared=len(prepared),
                          pages_created=any(inside(step, e) for e in events['_add_swa_pages']),
                          inclusive_ms=round(sum(e['dur'] for e in calls) / 1000, 3)))
    return {'file': path.name, 'steps': steps}


if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(summarize, sorted(Path(sys.argv[1]).glob('*.gz'))))
    print(json.dumps(results, indent=2))
