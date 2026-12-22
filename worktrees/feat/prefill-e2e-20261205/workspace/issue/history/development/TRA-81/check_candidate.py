#!/usr/bin/env python3
"""Replay exact-source metadata on eight CPU ranks with a local RSI worker."""
import ast
from collections.abc import Iterator
from dataclasses import dataclass, replace
from enum import Enum
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import torch

from freeze_candidate import COMPRESSOR, DSPARK, HERE, PCP, PROJECT, SWA, TRA80, sha

assert all(os.environ.get(key) == '' for key in
           ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES'))
assert torch.version.cuda is None and torch.version.hip is None
sys.path.insert(0, str(PROJECT / 'data/frameworks/rsibox/core/livelab'))
from kernel.locate import code_tree
from rsipod.lab import RoleEndpoint

MANIFEST = json.loads((HERE / 'candidate.json').read_text())
MODULES = MANIFEST['modules']
N = 8
MAX_CHUNKS = 256
CAPACITY = 8


class CUDAGraphMode(Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2


def stub(name, **bindings):
    if name not in sys.modules:
        mod = sys.modules[name] = ModuleType(name)
        mod.__package__, _, leaf = name.rpartition('.')
        mod.__path__ = []
        if mod.__package__:
            setattr(stub(mod.__package__), leaf, mod)
    mod = sys.modules[name]
    vars(mod).update(bindings)
    return mod


def load(path, module, selected):
    """Execute selected definitions with real class scopes and source coordinates."""
    body = ast.parse(path.read_bytes())
    for node in body.body:
        if isinstance(node, ast.ClassDef) and node.name in selected and selected[node.name] is not None:
            node.body = [entry for entry in node.body if getattr(entry, 'name', '') in selected[node.name]]
    body.body = [n for n in body.body if getattr(n, 'name', '') in selected
                 or isinstance(n, ast.ImportFrom) and n.module == '__future__']
    module.__file__ = str(path)
    exec(compile(body, str(path), 'exec', dont_inherit=True), vars(module))


def cpu_transfer(value, device=None, out=None):
    return torch.as_tensor(value, device=device) if out is None else out.copy_(torch.as_tensor(value))


@dataclass
class Common:
    slot_mapping: torch.Tensor
    block_table_tensor: torch.Tensor
    positions: torch.Tensor
    query_start_loc: torch.Tensor
    num_reqs: int
    num_actual_tokens: int

    def replace(self, **updates):
        return replace(self, **updates)

    def token_to_req_indices(self, storage):
        counts = self.query_start_loc.diff().long()
        return torch.arange(self.num_reqs).repeat_interleave(counts)


class ParentSWA:
    def build(self, common_prefix_len, cm, fast_build=False, replay_start=None):
        return NS(slot_mapping=cm.slot_mapping, replay_start=replay_start)


class RingSlotKernel:
    def __getitem__(self, grid):
        return self.run

    @staticmethod
    def run(out, tables, stride, token_to_req, positions, nreal, ntokens, CAPACITY, BLOCK):
        out.fill_(-1)
        blocks = tables[token_to_req[:nreal], 0].long()
        out[:nreal] = torch.where(blocks != 0, blocks * CAPACITY + positions[:nreal] % CAPACITY, -1)


def verify_patch(repo, changes):
    with TemporaryDirectory(dir=HERE) as directory:
        for name, info in changes.items():
            staged = Path(directory) / (name.replace('.', '/') + '.py')
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_bytes(Path(info['base']).read_bytes())
        path = MANIFEST['patches'][repo]['path']
        assert sha(Path(path).read_bytes()) == MANIFEST['patches'][repo]['sha256']
        cmd = ['git', '--no-optional-locks', 'apply', '--whitespace=error-all']
        subprocess.run([*cmd, '--check', path], cwd=directory, check=True)
        subprocess.run([*cmd, path], cwd=directory, check=True)
        for name, info in changes.items():
            staged = Path(directory) / (name.replace('.', '/') + '.py')
            assert staged.read_bytes() == Path(info['candidate']).read_bytes()
        subprocess.run([*cmd, '--reverse', '--check', path], cwd=directory, check=True)


def setup(original_pcp_path):
    pcp = stub(PCP, torch=torch, np=np, dataclass=dataclass, replace=replace,
               Iterator=Iterator, async_tensor_h2d=cpu_transfer, CUDAGraphMode=CUDAGraphMode,
               PAD_SLOT_ID=-1, BlockTables=object, logger=NS(debug=lambda *args: None),
               get_dcp_local_seq_lens=lambda seq, *args: seq)
    input_batch = stub('vllm.v1.worker.gpu.input_batch', np=np, torch=torch, dataclass=dataclass)
    load(TRA80 / 'installed/v1/worker/gpu/input_batch.py', input_batch,
         {'InputBuffers': None})
    # Use the real dataclass field definitions, while retaining no unrelated methods.
    path = TRA80 / 'installed/v1/worker/gpu/input_batch.py'
    node, = (n for n in ast.parse(path.read_bytes()).body if getattr(n, 'name', '') == 'InputBatch')
    node.body = [n for n in node.body if isinstance(n, ast.AnnAssign)]
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), vars(input_batch))
    pcp.InputBuffers = input_batch.InputBuffers
    pcp.InputBatch = input_batch.InputBatch
    load(original_pcp_path, pcp, {'RankSegment': None, 'PCPBatchMetadata': None,
                                 'PCPManager': {'_reorder_segments', 'replicated_requests', '_iter_rank_chunks',
                                                '_get_rank_segments', '_build_batch_layout',
                                                '_resolve_num_reqs_after_padding', 'global_batch',
                                                'partition_batch', 'prepare_attn', 'prepare_slot_mappings',
                                                '_convert_to_gathered_slot_mappings'}})
    comp = stub(COMPRESSOR, torch=torch, dataclass=dataclass, CommonAttentionMetadata=Common,
                AttentionMetadataBuilder=object, triton=NS(cdiv=lambda n, d: (n + d - 1) // d),
                _ring_slot_mapping_kernel=RingSlotKernel())
    load(Path(MODULES[COMPRESSOR]['base']), comp,
         {'CompressorMetadata': None, 'CompressorMetadataBuilder': {'build', '_link_pcp_chunks'}})
    swa = stub(SWA, torch=torch, DeepseekSparseSWAMetadataBuilder=ParentSWA,
               DeepseekSparseSWAMetadata=NS, CommonAttentionMetadata=Common)
    load(Path(MODULES[SWA]['base']), swa, {'DeepseekV41SparseSWAMetadataBuilder': {'build'}})
    dspark = stub(DSPARK, torch=torch, compressor=comp)
    load(Path(MODULES[DSPARK]['base']), dspark,
         {'HcuPcpDSparkCompressorMetadataBuilder': {'_link_pcp_chunks'}})
    for name, info in MODULES.items():
        live = vars(sys.modules[name])
        # Restore exact CPython constant encoding from full module compilation.
        base = original_pcp_path if name == PCP else Path(info['base'])
        defs, _ = code_tree(compile(base.read_bytes(), str(base), 'exec', dont_inherit=True))
        for qualname, lineno in info['rsi']['targets']:
            owner, method = qualname.split('.')
            getattr(live[owner], method).__code__ = defs[qualname, lineno][0]
        for node in ast.parse(Path(info['base']).read_bytes()).body:
            if isinstance(node, ast.Import):
                for item in node.names:
                    try:
                        import_module(item.name)
                    except ModuleNotFoundError:
                        stub(item.name)
            if isinstance(node, ast.ImportFrom) and node.module != '__future__':
                package = sys.modules[name].__package__
                relative = '.' * node.level + node.module
                from importlib.util import resolve_name
                resolved = resolve_name(relative, package)
                try:
                    owner = import_module(resolved)
                except ModuleNotFoundError:
                    owner = stub(resolved)
                for item in node.names:
                    if not hasattr(owner, item.name):
                        setattr(owner, item.name, live.get(item.asname or item.name, object))
    return pcp, comp, swa, dspark


@dataclass(frozen=True)
class Shape:
    label: str
    lengths: list[int]
    starts: list[int]
    prefills: list[bool] | None = None
    draft: int = 0
    pcp: int = N
    dcp: int = 1
    mode: CUDAGraphMode = CUDAGraphMode.NONE
    compact: bool = False
    null_requests: tuple[int, ...] = ()
    stale_block_rows: tuple[int, ...] = ()
    cursor_delta: int = 0
    rotated: bool = False


def global_input(pcp, shape):
    n = len(shape.lengths)
    lengths = np.array(shape.lengths, np.int32)
    starts = np.array(shape.starts, np.int32)
    ends = starts + lengths
    pos = torch.cat([torch.arange(start, start + length, dtype=torch.long)
                     for start, length in zip(starts - shape.cursor_delta, lengths)])
    offsets = np.r_[np.int32(0), lengths.cumsum(dtype=np.int32)]
    # Deliberately permute sparse Worker request-state indices.
    idx = np.arange(n, 0, -1, dtype=np.int32) * 3
    prefills = np.ones(n, np.bool_) if shape.prefills is None else np.array(shape.prefills, np.bool_)
    return pcp.InputBatch(
        req_ids=[str(i) for i in range(n)], num_reqs=n, num_reqs_after_padding=n,
        idx_mapping=torch.from_numpy(idx), idx_mapping_np=idx, expanded_idx_mapping=torch.from_numpy(idx),
        expanded_local_pos=torch.arange(n), num_scheduled_tokens=lengths,
        num_tokens=len(pos), num_tokens_after_padding=len(pos), num_draft_tokens=shape.draft,
        num_draft_tokens_per_req=None, query_start_loc=torch.from_numpy(offsets), query_start_loc_np=offsets,
        seq_lens=torch.from_numpy(ends), seq_lens_cpu_upper_bound=torch.from_numpy(ends),
        dcp_local_seq_lens=None, num_computed_tokens_np=starts,
        prefill_len_np=np.where(prefills, ends + 1, starts), num_computed_prefill_tokens_np=starts,
        is_prefilling_np=prefills, has_prefill=bool(prefills.any()), decode_graph_eligible=False,
        input_ids=torch.arange(len(pos), dtype=torch.int32), positions=pos, is_padding=torch.zeros(len(pos), dtype=torch.bool),
        logits_indices=torch.from_numpy(offsets[1:] - 1), cu_num_logits=torch.arange(n + 1),
        cu_num_logits_np=np.arange(n + 1), has_structured_output_reqs=False, prompt_lens=None)


def new_rank(pcp, shape, rank, batch):
    class TestManager(pcp.PCPManager):
        def _iter_rank_chunks(self, rank, lengths, prefills):
            if shape.rotated:
                for req in range(len(lengths)):
                    part = slice(req, req + 1)
                    for _, off, size in super()._iter_rank_chunks((rank + req) % shape.pcp,
                                                                   lengths[part], prefills[part]):
                        yield req, off, size
            else:
                yield from super()._iter_rank_chunks(rank, lengths, prefills)

    manager = TestManager()
    manager.pcp_world_size, manager.pcp_rank, manager.dcp_world_size = shape.pcp, rank, shape.dcp
    manager.device = 'cpu'
    manager.cp_interleave = 1
    manager.shard_decode_requests = False
    max_tokens = batch.num_tokens + 3
    manager._input_buffers = pcp.InputBuffers(MAX_CHUNKS, max_tokens, 'cpu')
    manager._moe_is_padding = None
    manager._global_batch_slot_mappings = torch.empty((2, max_tokens), dtype=torch.long)
    manager._gathered_kv_slot_mappings = None
    manager._pad_slot_id = torch.tensor(-1, dtype=torch.long)
    raw = torch.zeros((3 * batch.num_reqs + 1, 1), dtype=torch.int32)
    raw[batch.idx_mapping, 0] = torch.arange(17, 17 + batch.num_reqs, dtype=torch.int32)
    counts = torch.ones((2, raw.shape[0]), dtype=torch.int32)
    for req in shape.null_requests:
        raw[batch.idx_mapping[req], 0] = 0
    for req in shape.stale_block_rows:
        counts[1, batch.idx_mapping[req]] = 0
    manager._local_block_tables = (torch.empty((MAX_CHUNKS, 1), dtype=torch.int32),
                                   torch.empty((MAX_CHUNKS, 1), dtype=torch.int32))
    manager._local_block_table_ptrs = object()

    def table_rows(idx, num_reqs, out, out_ptrs):
        for group, local in enumerate(out):
            vals = raw.index_select(0, idx)
            local[:len(idx)].copy_(torch.where(counts[group, idx, None] > 0, vals, 0))
            local[len(idx):num_reqs].zero_()
        return tuple(table[:num_reqs] for table in out)

    def slots(idx, query, positions, n, out):
        out[:, :n] = torch.arange(n, dtype=torch.long) + 11
        return out[:, :n]

    manager._block_tables = NS(gather_block_tables=table_rows, compute_slot_mappings=slots,
                               block_tables=[NS(gpu=raw)] * 2, num_blocks=NS(gpu=counts))
    return manager


def trimmed_positions(locals_):
    widths = [int(torch.minimum(local.query_start_loc.diff(), torch.tensor(3)).sum()) for local in locals_]
    padded = max(widths)
    trimmed = []
    for width, local in zip(widths, locals_, strict=True):
        positions = local.positions.new_zeros(padded)
        offset = 0
        for start, stop in zip(local.query_start_loc.tolist(), local.query_start_loc.tolist()[1:]):
            tail = local.positions[max(start, stop - 3):stop]
            positions[offset:offset+len(tail)] = tail
            offset += len(tail)
        assert offset == width
        trimmed.append(positions)
    return trimmed


def exact(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


def replay(modules, shape, fast):
    pcp, comp, swa, dspark = modules
    batch = global_input(pcp, shape)
    managers = [new_rank(pcp, shape, rank, batch) for rank in range(shape.pcp)]
    locals_ = [manager.partition_batch(batch, NS(cg_mode=shape.mode, num_tokens=batch.num_tokens,
                                                num_reqs=None)) for manager in managers]
    prepared = [manager.prepare_attn(local) for manager, local in zip(managers, locals_, strict=True)]
    all_positions = torch.cat([local.positions for local in locals_])
    all_trimmed = trimmed_positions(locals_) if shape.compact else None
    ring_inputs = []
    rows = min(locals_[0].positions.numel(), MAX_CHUNKS)
    for local, (tables, _) in zip(locals_, prepared, strict=True):
        # Independent direct stock packet oracle. Include null rows and absent blocks.
        keys = torch.full((rows, CAPACITY), -1, dtype=torch.long)
        for req, (start, end) in enumerate(zip(local.query_start_loc.tolist(), local.query_start_loc.tolist()[1:])):
            block = int(tables[1][req, 0])
            positions = local.positions[max(start, end - CAPACITY):end]
            if block and len(positions):
                keys[req, -len(positions):] = (block << 32) | positions
        ring_inputs.append(keys.flatten())
    all_keys = torch.cat(ring_inputs)
    expected_hits = [0, 0]
    snapshot = hashlib.sha256()
    for rank, (local, (tables, slots)) in enumerate(zip(locals_, prepared, strict=True)):
        calls = []
        swab = swa.DeepseekV41SparseSWAMetadataBuilder()
        swab.pcp_size, swab.pcp_rank = shape.pcp, rank
        ring = dspark.HcuPcpDSparkCompressorMetadataBuilder()
        ring.pcp_size, ring.capacity, ring.device = shape.pcp, CAPACITY, 'cpu'
        ring.vllm_config = NS(scheduler_config=NS(max_num_seqs=MAX_CHUNKS // 2))
        ring.token_to_req_indices = torch.empty(local.positions.numel(), dtype=torch.int32)
        ring.slot_mapping_buffer = local.positions.new_empty(local.positions.numel())
        common = Common(slots[0], tables[0], local.positions, local.query_start_loc,
                        local.num_reqs, local.num_tokens)
        common_ring = replace(common, slot_mapping=slots[1], block_table_tensor=tables[1])

        def swa_gather(value, dim):
            assert dim == 0
            exact(value, local.positions)
            calls.append('swa_positions')
            return all_positions

        def ring_gather(value, dim):
            assert dim == 0
            exact(value, ring_inputs[rank])
            calls.append('ring_keys')
            return all_keys

        swa.get_pcp_group = lambda: NS(all_gather=swa_gather)
        comp.get_pcp_group = lambda: NS(all_gather=ring_gather)
        built_swa = swab.build(0, common)
        built_ring = ring.build(0, common_ring)
        assert not hasattr(built_ring, '_local_pcp_metadata')
        if shape.pcp == 1:
            assert calls == [] and not hasattr(built_swa, 'cache_positions')
        else:
            exact(built_swa.cache_positions, all_positions)
            assert calls == ([] if fast else ['swa_positions', 'ring_keys']), (shape.label, rank, calls)
            expected_hits[0] += int(fast)
            expected_hits[1] += int(fast)
            if fast:
                packet = getattr(tables[1], '_local_pcp_metadata')
                exact(dspark._local_pcp_ring_keys(packet, rows, CAPACITY), all_keys)
            snapshot.update(built_swa.cache_positions.numpy().tobytes())
        if shape.compact:
            def trim_gather(value, dim):
                exact(value, all_trimmed[rank])
                calls.append('trim_positions')
                return torch.cat(all_trimmed)
            swa.get_pcp_group = lambda: NS(all_gather=trim_gather)
            p = all_trimmed[rank]
            trim = replace(common, positions=p, slot_mapping=torch.zeros(p.numel() * shape.pcp, dtype=torch.long))
            exact(swab.build(0, trim).cache_positions, torch.cat(all_trimmed))
            assert calls[-1] == 'trim_positions'
        for name in ('slot_mapping', 'query_start_loc', 'token_to_req_indices', 'gather_tokens',
                     'ring_write_slots', 'prev_row_indices'):
            value = getattr(built_ring, name)
            if value is not None:
                snapshot.update(value.contiguous().numpy().tobytes())
        snapshot.update(built_swa.slot_mapping.numpy().tobytes())
    return {'case': shape.label, 'ranks': shape.pcp, 'local_fast_paths': expected_hits,
            'stock_trimmed_swa': shape.compact, 'output_sha256': snapshot.hexdigest(),
            'ring_input_bytes_per_rank_stock': rows * CAPACITY * 8,
            'swa_input_bytes_per_rank_stock': locals_[0].positions.numel() * 8}


def checked(reply):
    assert reply['ok'] and not reply.get('findings'), reply
    return reply


def payload(info):
    return {**info['rsi'], 'on': info['on'], 'source': Path(info['candidate']).read_text()}


def activate(endpoint, txn, modules):
    return {'prepare': checked(endpoint.prepare({'id': txn, 'modules': modules})),
            'validate': checked(endpoint.local('validate', txn)),
            'commit': checked(endpoint.local('commit', txn))}


def main():
    torch.set_num_threads(1)
    for name, info in MODULES.items():
        for side in ('base', 'candidate'):
            assert sha(Path(info[side]).read_bytes()) == info[f'{side}_sha256'], (name, side)
    verify_patch('vllm', {name: info for name, info in MODULES.items() if name != DSPARK})
    verify_patch('adapter-das', {DSPARK: MODULES[DSPARK]})
    prior = json.loads((TRA80 / 'candidate.json').read_text())['modules'][PCP]
    modules = setup(Path(prior['base']))
    pcp, comp, swa, dspark = modules
    endpoint = RoleEndpoint('worker', rank=0)
    before_all = checked(endpoint.dispatch('fingerprint', list(MODULES)))
    retained = activate(endpoint, 'tra80-local', {PCP: payload(prior)})
    baseline = checked(endpoint.dispatch('fingerprint', list(MODULES)))
    tra80_restore = pcp.PCPManager.restore_sampled_hidden_states.__code__
    testcases = [
        (Shape('4K x8', [4096]*8, [0]*8, compact=True), True),
        (Shape('64K prefix hit, continued', [6656], [58880], compact=True), True),
        (Shape('64K uneven suffix, rotated chunks', [6656, 6400, 5297, 4311, 3081, 7023],
               [58880, 59136, 60239, 61225, 62455, 58880], compact=True, rotated=True), True),
        (Shape('short chunks, empty PCP ranks, odd starts', [1, 2, 3], [13, 17, 19],
               null_requests=(1,), stale_block_rows=(2,)), True),
        (Shape('device cursor differs from CPU cursor', [127, 139, 409], [88, 126, 809], cursor_delta=3), True),
        (Shape('mixed verification and prefill', [4, 17], [22, 80], [False, True], draft=3), False),
        (Shape('no draft mixed', [1, 234], [88, 456], [False, True]), False),
        (Shape('piecewise graph', [1, 51], [190, 890], mode=CUDAGraphMode.PIECEWISE), False),
        (Shape('PCP4 topology', [32, 64], [4, 30], pcp=4), False),
        (Shape('PCP1 topology', [32, 64], [4, 30], pcp=1), False),
        (Shape('PCP8 with DCP2', [1, 2, 3], [14, 18, 36], dcp=2), False),
        (Shape('decode only', [1, 4], [14, 90], [False, False]), False),
    ]
    original = {name: replay(modules, shape, False) for shape, _ in testcases for name in [shape.label]}
    prebound = swa.DeepseekV41SparseSWAMetadataBuilder().build
    original_swa = prebound.__func__.__code__
    txn = 'tra81-local'
    rsi = activate(endpoint, txn, {name: payload(info) for name, info in MODULES.items()})
    try:
        assert prebound.__func__.__code__ is not original_swa
        assert pcp.PCPManager.restore_sampled_hidden_states.__code__ is tra80_restore
        results = []
        for shape, fast in testcases:
            result = replay(modules, shape, fast)
            assert result['output_sha256'] == original[shape.label]['output_sha256'], shape.label
            results.append(result)
        rsi['proof'] = checked(endpoint.local('proof', txn))
        useful_cases = sum(fast for _, fast in testcases)
        for witness, count in zip(MANIFEST['witness'], (N * useful_cases, 2 * N * useful_cases), strict=True):
            assert any(key.startswith(witness + ':') and value == count
                       for key, value in rsi['proof']['witness'].items()), rsi['proof']['witness']
    finally:
        rsi['undo'] = checked(endpoint.local('undo', txn))
    assert prebound.__func__.__code__ is original_swa
    assert pcp.PCPManager.restore_sampled_hidden_states.__code__ is tra80_restore
    assert checked(endpoint.dispatch('fingerprint', list(MODULES)))['code'] == baseline['code']
    after = replay(modules, testcases[1][0], False)
    assert after == original[after['case']]
    retained['undo'] = checked(endpoint.local('undo', 'tra80-local'))
    rsi['at_base'] = checked(endpoint.lp.at_base())
    assert checked(endpoint.dispatch('fingerprint', list(MODULES)))['code'] == before_all['code']
    print(json.dumps({'outcome': 'pass', 'cases': results,
                      'undo_stock_replay': after, 'rsi': rsi, 'prior_tra80_local': retained,
                      'scope': 'exact Python methods on CPU torch, simulated ring-slot kernel, block tables and collectives',
                      'torch': torch.__version__, 'numpy': np.__version__}, indent=2))


if __name__ == '__main__':
    main()
