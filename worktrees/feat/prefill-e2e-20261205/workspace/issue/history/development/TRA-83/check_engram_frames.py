#!/usr/bin/env python3
"""Find the inner Plugin frames for the two model-level gather launches."""
import gzip
import json
from pathlib import Path
import re


audit = json.loads(Path(__file__).with_name('trace-audit-v4.json').read_text())[0]
launches = [r['launch_ts'] for r in audit['steps'][2]['gathers']
            if r['stack'][0].endswith('model.py(688): forward')]
pattern = re.compile(rb'"ts": ([\d.]+),\s*"dur": ([\d.]+)')
frames = {launch: [] for launch in launches}
with gzip.open(audit['path'], 'rb') as stream:
    for line in stream:
        if line.strip() == b'"traceEvents": [':
            break
    record = bytearray()
    for line in stream:
        record.extend(line)
        if not line.startswith(b'  }'):
            continue
        if b'"cat": "python_function"' in record:
            match = pattern.search(record)
            if match:
                start, length = (float(x) for x in match.groups())
                if any(start <= launch < start + length for launch in launches):
                    event = json.loads(record.strip().rstrip(b','))
                    for launch in launches:
                        if start <= launch < start + length:
                            frames[launch].append(event)
        record.clear()

for launch, events in frames.items():
    print('HIP launch', launch)
    for event in sorted(events, key=lambda row: row['dur'])[:35]:
        print(event['tid'], event['dur'], event['name'])
assert len(launches) == 2 and all(frames.values())
