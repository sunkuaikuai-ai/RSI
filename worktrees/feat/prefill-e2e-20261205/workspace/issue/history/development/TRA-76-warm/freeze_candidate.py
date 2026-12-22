#!/usr/bin/env python3
"""Bind the exact historical Y implementation to the current read-only checkouts."""

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
Y = HERE.with_name('Y')
Y_TARGET = HERE.with_name('Y-target')
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.with_name('TRA-79-int32')))
from freeze_candidate import SOURCE_CORE, blob, git, line, patch, sha

MODULE = 'hcu_adapter.kernels.mla_sparse_prefill_dtk'
ADAPTER_PATH = MODULE.replace('.', '/') + '.py'
PLUGIN = '947c66a38e6e539961da3640e49b04ba48da2dae'
ADAPTER = '6a1648f1389a5aeb3ca8bf8886215ccccdb494ba'
PREFIX = 'adapter_extension/src/'
READER_PATHS = (
    PREFIX + 'hcu_vllm_das/dsv41/prefill_workspace.py',
    PREFIX + 'hcu_vllm_das/v41_pcp_layer_split.py',
)


def main():
    prior = json.loads((Y / 'expected-paths.json').read_text())
    compiled = json.loads((Y_TARGET / 'installed-compile.json').read_text())
    historical_plan = (Y / 'rsi-plan.json').read_bytes()
    assert sha(historical_plan) == prior['patch']['rsi_plan_sha256']
    assert historical_plan == (Y_TARGET / 'rsi-plan.json').read_bytes()
    edit = json.loads(historical_plan)['modules'][MODULE]
    assert git('vllm-hcu', 'rev-parse', 'HEAD').decode().strip() == PLUGIN
    assert git('adapter-das', 'rev-parse', 'HEAD').decode().strip() == ADAPTER
    assert git('vllm', 'rev-parse', 'HEAD').decode().strip() == SOURCE_CORE

    base = git('adapter-das', 'show', f'{ADAPTER}:{ADAPTER_PATH}')
    candidate = edit['source'].encode()
    assert base == (Y / 'mla_sparse_prefill_dtk.base.py').read_bytes()
    assert candidate == (Y / 'mla_sparse_prefill_dtk.candidate.py').read_bytes()
    assert candidate == (Y_TARGET / 'mla_sparse_prefill_dtk.candidate.py').read_bytes()
    assert sha(base) == prior['patch']['base_sha256']
    assert sha(candidate) == prior['patch']['candidate_sha256'] == compiled['module_sha256']
    assert edit['base_hash'] == sha(base)[:16]
    assert edit['targets'] == [['try_prefill', line(base, 'try_prefill')]]
    compile(candidate, MODULE, 'exec')

    readers = {}
    for path in READER_PATHS:
        source = git('vllm-hcu', 'show', f'{PLUGIN}:{path}')
        assert source == git('vllm-hcu', 'show', f'{prior["base"]["plugin"]}:{path}')
        readers[path] = sha(source)

    base_file = HERE / 'mla_sparse_prefill_dtk.base.py'
    candidate_file = HERE / 'mla_sparse_prefill_dtk.candidate.py'
    patch_file = HERE / 'TRA-76-warm-adapter.patch'
    base_file.write_bytes(base)
    candidate_file.write_bytes(candidate)
    patch_file.write_text(patch(ADAPTER_PATH, base, candidate))
    git('adapter-das', 'apply', '--check', '--whitespace=error-all', patch_file)
    witness = MODULE + ':_mask_prefill_selectors'
    assert prior['runtime_target']['kernel_witness'] == f'{witness}:{line(candidate, "_mask_prefill_selectors")}'
    spec = {
        'ticket': 'TRA-76-warm',
        'bases': {'vllm-hcu': PLUGIN, 'adapter-das': ADAPTER},
        'core_source_reference': SOURCE_CORE,
        'modules': {MODULE: {
            'base': str(base_file), 'candidate': str(candidate_file), 'on': edit['on'],
            'base_blob': blob(base), 'candidate_blob': blob(candidate),
            'base_sha256': sha(base), 'candidate_sha256': sha(candidate),
            'rsi': {'base_hash': edit['base_hash'], 'targets': edit['targets']},
        }},
        'patches': {'adapter-das': {'path': str(patch_file), 'sha256': sha(patch_file.read_bytes())}},
        'plugin_reader_sha256': readers,
        'accepted_txns': [],
        'witness': [witness],
        'proof_per_workload': True,
        'warmup': {'required_before_formal_measurement': True, 'workloads': ['4k', '64k'],
                   'fused_widths': [128, 640], 'ready_instructions': 'READY_FOR_ONLINE.md'},
        'historical_compile_receipt': '../Y-target/installed-compile.json',
    }
    (HERE / 'candidate.json').write_text(json.dumps(spec, indent=2) + '\n')


if __name__ == '__main__':
    main()
