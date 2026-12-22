"""Executed on nmz30 host immediately before the container command."""
from datetime import datetime
import os
from pathlib import Path
import re
import subprocess
import sys

out = Path(sys.argv[1])
report = subprocess.run(['/opt/hyhal/bin/hy-smi', '--showpids'], text=True,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
log = out/'build'/f'guard-{datetime.now().strftime("%Y%m%d-%H%M%S-%f")}.log'
log.write_text(report.stdout)
if report.returncode or 'PIDs for KFD processes:' not in report.stdout or 'End of SMI Log' not in report.stdout:
    sys.exit(f'Incomplete HCU occupancy report: {log}')
pids = []
for pid, record in re.findall(r'^PID:\s*(\d+)(.*?)(?=^PID:|\Z)', report.stdout, re.M | re.S):
    match = re.search(r'^\s*HCU Index:[ \t]*(.*)$', record, re.M)
    if match is None:
        sys.exit(f'Missing HCU Index for {pid}: {log}')
    if '3' in re.findall(r'\d+', match[1]):
        pids.append(pid)
if pids:
    sys.exit(f'BLOCKED nmz30 HCU 3 KFD PIDs {pids}: {log}')
print(f'HCU 3 preflight passed: {log}', flush=True)
env = {'HIP_VISIBLE_DEVICES': '3', 'TORCH_EXTENSIONS_DIR': str(out/'torch_ext'),
       'TMPDIR': str(out/'build/tmp'), 'XDG_CACHE_HOME': str(out/'build/cache'),
       'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONPATH': str(out/'build'), 'OUT_DIR': str(out)}
args = ['docker', 'exec', '-i']
for key, value in env.items():
    args.extend(['-e', f'{key}={value}'])
os.execvp('docker', args + ['-w', str(out), 'vllm_033_1126_laibao', 'timeout', '1800', *sys.argv[2:]])
