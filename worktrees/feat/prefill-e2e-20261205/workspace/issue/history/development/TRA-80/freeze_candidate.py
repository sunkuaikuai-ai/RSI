#!/usr/bin/env python3
"""Freeze the two exact-base patches and the unchanged-name RSI source bundle."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
PROJECT = HERE.parents[7]
CORE = 'c440c089fe9621c5b03e1618cf86a13e95de8bf1'
PLUGIN = '8f64168998d838e84b89e733159ee87465141b05'
ADAPTER = '6a1648f1389a5aeb3ca8bf8886215ccccdb494ba'
RUNNER = 'vllm.v1.worker.gpu.model_runner'
PCP = 'vllm.v1.worker.gpu.pcp_manager'
DSPARK = 'hcu_vllm_das.models.dsv41_dspark'
MODULES = {
    RUNNER: ('vllm', CORE, 'vllm/v1/worker/gpu/model_runner.py'),
    PCP: ('vllm', CORE, 'vllm/v1/worker/gpu/pcp_manager.py'),
    DSPARK: ('vllm-hcu', PLUGIN,
             'adapter_extension/src/hcu_vllm_das/models/dsv41_dspark.py'),
}


def git(repo, *args):
    return subprocess.check_output(['git', '--no-optional-locks', '-C', repo, *args],
                                   env={**os.environ, 'GIT_OPTIONAL_LOCKS': '0'})


def sha(source):
    return hashlib.sha256(source).hexdigest()


def main():
    assert WORKSPACE.name == 'workspace' and (PROJECT / 'vllm').is_dir()
    installed = json.loads((HERE / 'installed-source.json').read_text())
    binding = json.loads((HERE / 'source-binding.json').read_text())
    for name, metadata in installed['files'].items():
        source = (HERE / 'installed' / name).read_bytes()
        assert sha(source) == metadata['sha256'] and metadata['record_matches'], name
        assert source == git(PROJECT / 'vllm', 'show', f'{CORE}:vllm/{name}'), name
    for name, metadata in binding['plugin'].items():
        assert sha(git(WORKSPACE.parent / 'vllm-hcu', 'show', f'{PLUGIN}:{name}')) == metadata['sha256']
    for name, digest in binding['adapter'].items():
        assert sha(git(WORKSPACE.parent / 'adapter-das', 'show', f'{ADAPTER}:{name}')) == digest

    manifest = {'ticket': 'TRA-80', 'installed_core_version': installed['version'],
                'bases': {'vllm': CORE, 'vllm-hcu': PLUGIN, 'adapter-das': ADAPTER},
                'modules': {}, 'patches': {}, 'accepted_txns': [],
                'witness': [f'{PCP}:PCPManager.restore_sampled_hidden_states',
                            f'{DSPARK}:HcuDSparkDeepseekV41ForCausalLM._project_pcp_context']}
    for repository, pinned in [('vllm', CORE), ('vllm-hcu', PLUGIN)]:
        worktree = HERE / 'worktrees' / repository
        assert git(worktree, 'rev-parse', 'HEAD').decode().strip() == pinned
        git(worktree, 'diff', '--check', 'HEAD')
        patch = HERE / f'TRA-80-{repository}.patch'
        patch.write_bytes(git(worktree, 'diff', '--full-index', 'HEAD'))
        git(worktree, 'apply', '--reverse', '--check', '--whitespace=error-all', patch)
        manifest['patches'][repository] = {'path': str(patch), 'sha256': sha(patch.read_bytes())}
        expected = {path for repo, _, path in MODULES.values() if repo == repository}
        assert set(git(worktree, 'diff', '--name-only', 'HEAD').decode().splitlines()) == expected

    for module, (repository, revision, name) in MODULES.items():
        worktree = HERE / 'worktrees' / repository
        base = git(worktree, 'show', f'{revision}:{name}')
        base_path = HERE / f'{module}.base.py'
        base_path.write_bytes(base)
        candidate = worktree / name
        compile(candidate.read_bytes(), str(candidate), 'exec')
        manifest['modules'][module] = {
            'base': str(base_path), 'candidate': str(candidate), 'on': ['worker'],
            'base_blob': git(worktree, 'rev-parse', f'{revision}:{name}').decode().strip(),
            'candidate_blob': git(worktree, 'hash-object', name).decode().strip(),
            'candidate_sha256': sha(candidate.read_bytes()),
            'rsi': {'base_hash': sha(base)[:16], 'targets': (
                [['GPUModelRunner.sample_tokens', 2147]] if module == RUNNER else [])},
        }
    (HERE / 'candidate.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
