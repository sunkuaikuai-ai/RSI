#!/usr/bin/env python3
"""Freeze the threshold-only change against the measured Core source."""

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PRIOR = HERE.with_name('TRA-79-int32')
sys.dont_write_bytecode = True
sys.path.insert(0, str(PRIOR))
from freeze_candidate import MODULE, REPO_PATH, SOURCE_CORE, blob, git, patch, replace, sha


def main():
    spec = json.loads((PRIOR / 'candidate.json').read_text())
    for repo in ('vllm-hcu', 'adapter-das'):
        assert git(repo, 'rev-parse', 'HEAD').decode().strip() == spec['bases'][repo]
    assert git('vllm', 'rev-parse', 'HEAD').decode().strip() == SOURCE_CORE

    module = spec['modules'][MODULE]
    base = git('vllm', 'show', f'{SOURCE_CORE}:{REPO_PATH}')
    assert base == (PRIOR / Path(module['base']).name).read_bytes()
    assert sha(base) == module['base_sha256']
    measured = (PRIOR / Path(module['candidate']).name).read_bytes()
    assert sha(measured) == module['candidate_sha256']
    source = replace(measured.decode(), 'or len(prompt) < 4096', 'or len(prompt) < 8192').encode()
    compile(source, MODULE, 'exec')

    base_file = HERE / Path(module['base']).name
    candidate_file = HERE / Path(module['candidate']).name
    patch_file = HERE / 'TRA-79-int32-gated-vllm.patch'
    base_file.write_bytes(base)
    candidate_file.write_bytes(source)
    patch_file.write_text(patch(REPO_PATH, base, source))
    git('vllm', 'apply', '--check', '--whitespace=error-all', patch_file)

    module.update(base=str(base_file), candidate=str(candidate_file),
                  candidate_blob=blob(source), candidate_sha256=sha(source))
    spec.update(ticket='TRA-79-int32-gated', accepted_txns=[], min_prompt_tokens=8192,
                measured_source_sha256=sha(measured),
                expected_core_witness_per_workload={'4k': 0, '64k': 64})
    spec['patches']['vllm'] = {'path': str(patch_file), 'sha256': sha(patch_file.read_bytes())}
    (HERE / 'candidate.json').write_text(json.dumps(spec, indent=2) + '\n')


if __name__ == '__main__':
    main()
