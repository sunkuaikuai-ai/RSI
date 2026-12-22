"""Bind a frozen vllm-hcu module to the exact Git blob and RSI base source."""
from difflib import unified_diff
import hashlib
import json
from pathlib import Path
import subprocess

from livelab.kernel import locate, swap

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
HCU = WORKSPACE.parent / 'vllm-hcu'
BASES = {'vllm-hcu': '947c66a38e6e539961da3640e49b04ba48da2dae',
         'adapter-das': '6a1648f1389a5aeb3ca8bf8886215ccccdb494ba'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(repo, *args, data=None):
    return subprocess.check_output(['git', '--no-optional-locks', '-C', repo, *args], input=data)


def freeze(module, witness, expected_targets, kernel_witness):
    for repo, version in BASES.items():
        assert git(WORKSPACE.parent / repo, 'rev-parse', version).decode().strip() == version
    filename = 'adapter_extension/src/' + module.replace('.', '/') + '.py'
    git_object = f"{BASES['vllm-hcu']}:{filename}"
    base = HERE / f'{module}.base.py'
    candidate = HERE / f'{module}.candidate.py'
    before, after = base.read_bytes(), candidate.read_bytes()
    assert before == git(HCU, 'show', git_object)
    assert before == (HCU / filename).read_bytes()
    targets = swap.changed_targets(before.decode(), after.decode())
    assert [name for name, _ in targets] == expected_targets, targets
    payload = HERE / f'{HERE.name}-vllm-hcu.patch'
    diff = ''.join(unified_diff(before.decode().splitlines(keepends=True),
                                after.decode().splitlines(keepends=True),
                                fromfile='a/' + filename, tofile='b/' + filename))
    payload.write_text(f'diff --git a/{filename} b/{filename}\n' + diff)
    subprocess.run(['git', '--no-optional-locks', '-C', HCU, 'apply', '--check',
                    '--whitespace=error-all', payload], check=True)
    info = {'base': str(base), 'candidate': str(candidate), 'on': ['worker'],
            'base_blob': git(HCU, 'rev-parse', git_object).decode().strip(),
            'candidate_blob': git(HCU, 'hash-object', '--stdin', data=after).decode().strip(),
            'base_sha256': sha(before), 'candidate_sha256': sha(after),
            'rsi': {'base_hash': locate.text_hash(before.decode()), 'targets': targets}}
    manifest = {'ticket': HERE.name, 'bases': BASES, 'modules': {module: info},
                'patches': {'vllm-hcu': {'path': str(payload), 'sha256': sha(payload.read_bytes())}},
                'accepted_txns': ['txn-a6cf8a0d'], 'witness': [f'{module}:{witness}'],
                'proof_per_workload': True,
                'kernel_witness_per_workload': {
                    'symbol': f'{module}:{kernel_witness}', '4k': 'zero', '64k': 'positive'}}
    (HERE / 'candidate.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return info



def verify_frozen(module):
    manifest = json.loads((HERE / 'candidate.json').read_text())
    assert manifest['ticket'] == HERE.name and manifest['bases'] == BASES
    info = manifest['modules'][module]
    before, after = (Path(info[key]).read_bytes() for key in ('base', 'candidate'))
    assert sha(before) == info['base_sha256'] and sha(after) == info['candidate_sha256']
    assert locate.text_hash(before.decode()) == info['rsi']['base_hash']
    assert swap.changed_targets(before.decode(), after.decode()) == info['rsi']['targets']
    patch = manifest['patches']['vllm-hcu']
    assert sha(Path(patch['path']).read_bytes()) == patch['sha256']
    return info
