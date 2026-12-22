#!/usr/bin/env python3
"""Freeze the TRA-81 Core/Adapter candidate on top of retained TRA-80."""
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
PCP = 'vllm.v1.worker.gpu.pcp_manager'
SWA = 'vllm.models.deepseek_v41.sparse_mla'
COMPRESSOR = 'vllm.models.deepseek_v41.compressor'
DSPARK = 'hcu_adapter.kernels.pcp_dspark'
TRA80 = HERE.parent / 'TRA-80'
FORMAL = HERE.parents[1] / 'rps-nmz30-TRA-80-formal-20261206_142038-VCqSm7Yp'
TARGETS = {
    PCP: ['PCPManager.partition_batch', 'PCPManager.prepare_attn'],
    SWA: ['DeepseekV41SparseSWAMetadataBuilder.build'],
    COMPRESSOR: ['CompressorMetadataBuilder.build'],
    DSPARK: ['HcuPcpDSparkCompressorMetadataBuilder._link_pcp_chunks'],
}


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


def candidate_for(module, source):
    if module == PCP:
        source = replace(source, '\nclass PCPManager:',
                         '\n' + (HERE / 'local_layout.py.inc').read_text() + '\n\nclass PCPManager:')
        source = replace(source, '        return self._local_batch\n', '''        if (
            self.pcp_world_size == 8
            and self.dcp_world_size == 1
            and batch_desc.cg_mode == CUDAGraphMode.NONE
            and global_batch.num_draft_tokens == 0
            and num_scheduled_tokens.size > 0
            and is_prefilling.all()
        ):
            self._local_batch._local_pcp_metadata_segments = segments_by_rank
        return self._local_batch
''')
        return replace(source, '        return block_tables, slot_mappings\n',
                       '        _set_local_pcp_metadata_layout(self, input_batch, block_tables)\n'
                       '        return block_tables, slot_mappings\n')
    if module == SWA:
        source = replace(source, '\nclass DeepseekV41SparseSWAMetadataBuilder(', '''
def _local_pcp_cache_positions(layout):
    if layout.cache_positions is None:
        layout.cache_positions = torch.where(
            layout.live_rows, layout.positions.index_select(0, layout.gather_idx), 0
        )
    return layout.cache_positions


class DeepseekV41SparseSWAMetadataBuilder(''')
        return replace(source, '            metadata.cache_positions = get_pcp_group().all_gather(cm.positions, dim=0)\n', '''            packet = getattr(common_attn_metadata.block_table_tensor,
                             "_local_pcp_metadata", None)
            if packet is not None and packet[0].local_positions is cm.positions:
                metadata.cache_positions = _local_pcp_cache_positions(packet[0])
            else:
                metadata.cache_positions = get_pcp_group().all_gather(cm.positions, dim=0)
''')
    if module == COMPRESSOR:
        return replace(source, '            self._link_pcp_chunks(metadata, common_attn_metadata.num_reqs, positions)\n', '''            packet = getattr(block_table, "_local_pcp_metadata", None)
            if packet is not None and packet[0].local_positions is positions:
                metadata._local_pcp_metadata = packet
            self._link_pcp_chunks(metadata, common_attn_metadata.num_reqs, positions)
            if packet is not None and packet[0].local_positions is positions:
                del metadata._local_pcp_metadata
''')
    source = replace(source, '\nclass HcuPcpDSparkCompressorMetadataBuilder(',
                     '\n' + (HERE / 'ring_keys.py.inc').read_text() + 'class HcuPcpDSparkCompressorMetadataBuilder(')
    return replace(source, '''        local_keys = torch.full_like(gather_tokens, -1)
        slots = metadata.slot_mapping[tail]
        keys = ((slots // self.capacity) << 32) | positions[tail]
        local_keys.scatter_(0, scatter_indices, torch.where(valid & (slots >= 0), keys, -1))
        gathered = compressor.get_pcp_group().all_gather(local_keys[:num_rows].flatten(), dim=0)
''', '''        packet = getattr(metadata, '_local_pcp_metadata', None)
        if packet is None:
            local_keys = torch.full_like(gather_tokens, -1)
            slots = metadata.slot_mapping[tail]
            keys = ((slots // self.capacity) << 32) | positions[tail]
            local_keys.scatter_(0, scatter_indices, torch.where(valid & (slots >= 0), keys, -1))
            gathered = compressor.get_pcp_group().all_gather(local_keys[:num_rows].flatten(), dim=0)
        else:
            gathered = _local_pcp_ring_keys(packet, num_rows, self.capacity)
''')


def freeze():
    retained = json.loads((FORMAL / 'retained-source-binding.json').read_text())
    assert retained['verified_heads'] == BASES and retained['committed_files_match_measured_payloads']
    for repo in ('vllm-hcu', 'adapter-das'):
        assert git(repo, 'rev-parse', 'HEAD').decode().strip() == BASES[repo]
    prior = json.loads((TRA80 / 'candidate.json').read_text())
    formal = json.loads((FORMAL / 'candidate.json').read_text())
    pcp_prior = prior['modules'][PCP]
    pcp_retained = Path(pcp_prior['candidate']).read_bytes()
    assert sha(pcp_retained) == pcp_prior['candidate_sha256'] == formal['modules'][PCP]['candidate_sha256']
    manifests, diffs = {}, {}
    for module, targets in TARGETS.items():
        repo = 'adapter-das' if module == DSPARK else 'vllm'
        repo_path = module.replace('.', '/') + '.py'
        revision = BASES[repo] if repo == 'adapter-das' else SOURCE_CORE
        stock = git(repo, 'show', f'{revision}:{repo_path}')
        if module == PCP:
            assert stock == Path(pcp_prior['base']).read_bytes()
            stock = pcp_retained
        source = stock.decode()
        candidate = candidate_for(module, source).encode()
        compile(candidate, module, 'exec')
        base_path = HERE / (module + '.base.py')
        candidate_path = HERE / (module + '.candidate.py')
        base_path.write_bytes(stock)
        candidate_path.write_bytes(candidate)
        diffs.setdefault(repo, []).append(patch(repo_path, stock, candidate))
        manifests[module] = {'base': str(base_path), 'candidate': str(candidate_path),
                             'on': ['worker'], 'base_blob': blob(stock), 'candidate_blob': blob(candidate),
                             'base_sha256': sha(stock), 'candidate_sha256': sha(candidate),
                             'rsi': {'base_hash': sha(stock)[:16],
                                     'targets': [[target, line(source, target)] for target in targets]}}
    patches = {}
    for repo, changes in diffs.items():
        patch_path = HERE / f'TRA-81-{repo}.patch'
        patch_path.write_text(''.join(changes))
        patches[repo] = {'path': str(patch_path), 'sha256': sha(patch_path.read_bytes())}
    report = {'ticket': 'TRA-81', 'installed_core_version': prior['installed_core_version'],
              'bases': BASES, 'core_source_reference': SOURCE_CORE, 'modules': manifests,
              'patches': patches, 'accepted_txns': retained['service_txns'],
              'witness': [SWA + ':_local_pcp_cache_positions', DSPARK + ':_local_pcp_ring_keys'],
              'proof_per_workload': True}
    (HERE / 'candidate.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    freeze()
