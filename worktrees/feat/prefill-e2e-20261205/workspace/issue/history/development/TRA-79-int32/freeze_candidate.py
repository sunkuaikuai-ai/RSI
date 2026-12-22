#!/usr/bin/env python3
"""Freeze an exact-source Core RSI candidate and a Git-compatible patch."""
import ast
from difflib import unified_diff
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
PROJECT = WORKSPACE.parents[3]
REPOS = {'vllm': PROJECT / 'vllm', 'vllm-hcu': WORKSPACE.parent / 'vllm-hcu',
         'adapter-das': WORKSPACE.parent / 'adapter-das'}
SOURCE_CORE = 'c440c089fe9621c5b03e1618cf86a13e95de8bf1'
BASES = {'vllm': 'ac16089b56c7b870d45c377adedb673c2342ae77',
         'vllm-hcu': '947c66a38e6e539961da3640e49b04ba48da2dae',
         'adapter-das': '6a1648f1389a5aeb3ca8bf8886215ccccdb494ba'}
MODULE = 'vllm.v1.executor.multiproc_executor'
REPO_PATH = MODULE.replace('.', '/') + '.py'
TRA80 = HERE.parent / 'TRA-80'
RETAINED = (HERE.parents[1] / 'rps-nmz30-TRA-80-formal-20261206_142038-VCqSm7Yp'
            / 'retained-source-binding.json')


def git(repository, *args):
    return subprocess.check_output(['git', '--no-optional-locks', '-C', REPOS[repository], *args])


def sha(source):
    return hashlib.sha256(source).hexdigest()


def blob(source):
    return hashlib.sha1(f'blob {len(source)}\0'.encode() + source).hexdigest()


def replace(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new, 1)


def line(source, target):
    scope = ast.parse(source)
    for part in target.split('.'):
        scope, = (node for node in scope.body if getattr(node, 'name', None) == part)
    return min([scope.lineno, *(deco.lineno for deco in scope.decorator_list)])


def patch(path, base, candidate):
    body = ''.join(unified_diff(base.decode().splitlines(keepends=True),
                               candidate.decode().splitlines(keepends=True),
                               f'a/{path}', f'b/{path}'))
    return f'diff --git a/{path} b/{path}\nindex {blob(base)}..{blob(candidate)} 100644\n{body}'


def freeze():
    retained = json.loads(RETAINED.read_text())
    assert retained['verified_heads'] == BASES and retained['committed_files_match_measured_payloads']
    for repo in ('vllm-hcu', 'adapter-das'):
        assert git(repo, 'rev-parse', 'HEAD').decode().strip() == BASES[repo]
    # TRA-80 modifies two other Core files. Use the repository object for this unchanged file.
    stock = git('vllm', 'show', f'{SOURCE_CORE}:{REPO_PATH}')
    prior = json.loads((TRA80 / 'candidate.json').read_text())
    assert not any(name == MODULE for name in prior['modules'])
    source = replace(stock.decode(), 'import pickle\n', 'import pickle\nfrom array import array\nfrom copy import copy\n')
    source = replace(source, '\nclass FutureWrapper(',
                     '\n' + (HERE / 'int32_transport.py.inc').read_text() + '\n\nclass FutureWrapper(')
    target = 'MultiprocExecutor.execute_model'
    signature = '    ) -> ModelRunnerOutput | None | Future[ModelRunnerOutput | None]:\n        return self.collective_rpc(\n            "execute_model",'
    source = replace(source, signature, signature.replace('        return',
                     '        scheduler_output = _pack_long_prompt_for_rpc(self.vllm_config, scheduler_output)\n        return'))
    candidate = source.encode()
    compile(candidate, MODULE, 'exec')
    base_path = HERE / (MODULE + '.base.py')
    candidate_path = HERE / (MODULE + '.candidate.py')
    base_path.write_bytes(stock)
    candidate_path.write_bytes(candidate)
    patch_path = HERE / 'TRA-79-int32-vllm.patch'
    patch_path.write_text(patch(REPO_PATH, stock, candidate))
    git('vllm', 'apply', '--check', '--whitespace=error-all', patch_path)
    report = {'ticket': 'TRA-79-int32', 'installed_core_version': prior['installed_core_version'],
              'bases': BASES, 'core_source_reference': SOURCE_CORE,
              'modules': {MODULE: {'base': str(base_path), 'candidate': str(candidate_path),
                  'on': ['core'], 'base_blob': blob(stock), 'candidate_blob': blob(candidate),
                  'base_sha256': sha(stock), 'candidate_sha256': sha(candidate),
                  'rsi': {'base_hash': sha(stock)[:16], 'targets': [[target, line(stock, target)]]}}},
              'patches': {'vllm': {'path': str(patch_path), 'sha256': sha(patch_path.read_bytes())}},
              'accepted_txns': retained['service_txns'], 'witness': [],
              'core_witness': [MODULE + ':_int32_prompt_wire_pair'], 'proof_per_workload': True}
    (HERE / 'candidate.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    freeze()
