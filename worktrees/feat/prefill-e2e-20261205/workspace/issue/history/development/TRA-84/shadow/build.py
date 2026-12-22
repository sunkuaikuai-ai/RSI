#!/usr/bin/env python3
"""Build the Worker-only TRA-84 stock-output feasibility probe."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from textwrap import indent


HERE = Path(__file__).resolve().parent
MODULE = 'vllm.models.deepseek_v41.attention'
CORE = HERE.parent.parent / 'TRA-80/worktrees/vllm'
BASE_REF = 'ac16089b56c7b870d45c377adedb673c2342ae77:vllm/models/deepseek_v41/attention.py'
BASE_SHA = '6f288f1a1393378eafaef16483e0d6ee13c5ae1ff63d9552453a34237919c371'
TARGET = 'DeepseekV4Attention._run_parallel_input_projections'
STOCK = '''            def compressor_kv_score() -> torch.Tensor:
                return torch.mm(
                    hidden_states,
                    compressor.fused_wkv_wgate.weight.T,
                    out_dtype=torch.float32,
                )
'''


def build(output, phase_file=None):
    output = Path(output).resolve()
    phase_file = Path(phase_file or output / 'workload.phase').resolve()
    if phase_file != output / 'workload.phase':
        raise ValueError('candidate.json and workload.phase must be in the same directory')
    base = subprocess.check_output(['git', '-C', str(CORE), 'show', BASE_REF])
    source = base.decode()
    if hashlib.sha256(base).hexdigest() != BASE_SHA or source.count(STOCK) != 1:
        raise ValueError('Retained TRA-80 attention source does not match the audited source')
    replacement = (HERE / 'compare.py.inc').read_text().replace('__PHASE_FILE__', repr(str(phase_file)))
    patched = source.replace(STOCK, indent(replacement, ' ' * 12))
    compile(patched, MODULE, 'exec')
    output.mkdir(parents=True, exist_ok=True)
    base_file = output / f'{MODULE}.base.py'
    base_file.write_bytes(base)
    payload = output / f'{MODULE}.shadow.py'
    payload.write_bytes(patched.encode())
    manifest = {
        'ticket': 'TRA-84-split-n-shadow',
        'accepted_txns': ['txn-a6cf8a0d'],
        'phase_file': str(phase_file),
        'phase2_deadline_s': 20,
        'witness': [f'{MODULE}:{TARGET}'],
        'modules': {MODULE: {
            'base': str(base_file),
            'base_sha256': BASE_SHA,
            'candidate': str(payload),
            'candidate_sha256': hashlib.sha256(payload.read_bytes()).hexdigest(),
            'on': ['worker'],
            'rsi': {'base_hash': BASE_SHA[:16], 'targets': [[TARGET, 981]]},
        }},
    }
    (output / 'candidate.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase-file', type=Path)
    args = parser.parse_args()
    build(args.output, args.phase_file)
