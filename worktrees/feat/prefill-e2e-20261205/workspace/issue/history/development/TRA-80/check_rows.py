#!/usr/bin/env python3
"""Replay stock PCP layout and test the TRA-80 row exchanges on CPU."""
import ast
from collections.abc import Iterator
from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GPU = HERE / 'installed/v1/worker/gpu'


def load_layout():
    source = ast.parse((GPU / 'pcp_manager.py').read_text())
    segment = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == 'RankSegment')
    manager = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == 'PCPManager')
    needed = {'_reorder_segments', 'replicated_requests', '_iter_rank_chunks', '_get_rank_segments',
              '_build_batch_layout', 'restore_hidden_states'}
    manager.body = [n for n in manager.body if getattr(n, 'name', '') in needed]
    assert {node.name for node in manager.body} == needed
    module = ast.Module(body=[segment, manager], type_ignores=[])
    namespace = dict(__name__=__name__, dataclass=dataclass, replace=replace, np=np,
                     Iterator=Iterator, async_tensor_h2d=lambda array, device: array.copy(),
                     torch=type('Torch', (), {'Tensor': np.ndarray}))
    exec(compile(module, str(GPU / 'pcp_manager.py'), 'exec', dont_inherit=True), namespace)
    return namespace['PCPManager'], namespace


def project(aux):
    # Exact integer row function. This proves row movement independently of FP reduction.
    return aux[0] * 2 - aux[1] * 3 + aux[2] * 5


def compare_case(manager_cls, namespace, case):
    name, lengths, starts, prefill, verified, rejected, shard_decode = case
    size, block_size = 8, 64
    lengths = np.asarray(lengths)
    starts = np.asarray(starts)
    prefill = np.asarray(prefill, dtype=bool)
    offsets = np.r_[0, np.cumsum(lengths)]
    row_count = int(offsets[-1])
    rank_counts = None
    layout_keys = []
    for rank in range(size):
        manager = manager_cls()
        manager.device = 'cpu'
        manager.pcp_world_size = size
        manager.dcp_world_size = 1
        manager.shard_decode_requests = shard_decode
        manager.pcp_rank = rank
        _, counts = manager._build_batch_layout(lengths, starts, prefill, offsets)
        maps = (manager._hidden_restore_idx, manager._padded_gather_idx,
                manager._gathered_kv_write_mask)
        if rank_counts is None:
            rank_counts, layout_keys = counts, maps
        else:
            assert rank_counts == counts
            for expected, actual in zip(layout_keys, maps):
                np.testing.assert_array_equal(expected, actual)
    restore, rank_to_global, canonical = layout_keys
    pad = max(rank_counts)
    all_rows = np.arange(row_count, dtype=np.int64)
    np.testing.assert_array_equal(rank_to_global[restore], all_rows)
    assert canonical.sum() == row_count and canonical[restore].all()
    hidden = all_rows * 17 + 100
    aux = (all_rows * 11 + 1, all_rows * 7 + 3, all_rows * 5 - 9)
    local_hidden = hidden[rank_to_global].reshape(size, pad)
    local_aux = tuple(h[rank_to_global].reshape(size, pad) for h in aux)
    global_projected = project(tuple(h.reshape(-1)[restore] for h in local_aux))
    projected = project(local_aux)
    # Reuse the actual method with a recording all-gather and a vector standing in for H columns.
    class Group:
        def all_gather(self, rows, dim):
            assert dim == 0 and np.shares_memory(rows, projected)
            return projected.reshape(-1)
    namespace['get_pcp_group'] = Group
    for rows in projected:
        np.testing.assert_array_equal(manager.restore_hidden_states(rows), global_projected)

    # Installed input_batch kernel uses the final 1 + num_draft_tokens rows per request.
    requested = np.concatenate([np.arange(end - n, end) for end, n in zip(offsets[1:], verified)])
    source = restore[requested]
    owner, local_row = np.divmod(source, pad)
    # Stock sampled order is retained once after gathering K ordered row positions from all ranks.
    compact = np.stack([np.where(owner == rank, rows[local_row], -1)
                        for rank, rows in enumerate(local_hidden)])
    np.testing.assert_array_equal(compact[owner, np.arange(len(requested))], hidden[requested])
    assert np.count_nonzero(compact != -1) == len(requested)

    # Replay CP_SIZE=1 context addressing with null blocks and rejection masks.
    positions = np.concatenate([np.arange(start, start + length) for start, length in zip(starts, lengths)])
    req = np.repeat(np.arange(len(lengths)), lengths)
    valid = np.concatenate([np.arange(length) < length - reject for length, reject in zip(lengths, rejected)])
    # Each request has its own physical block range. Mask old SWA blocks via null block 0.
    block = (req + 1) * 2048 + positions // block_size
    last_block = (starts[req] + lengths[req] - 1) // block_size
    block = np.where(positions // block_size >= last_block - 1, block, 0)
    written = valid & (block != 0)
    slots = np.where(written, block * block_size + positions % block_size, -1)
    assert len(np.unique(slots[written])) == int(written.sum())
    stock_cache = dict(zip(slots[written], global_projected[written]))
    route_cache = dict(zip(slots[written], projected.reshape(-1)[restore][written]))
    assert route_cache == stock_cache
    counts_if_rank_only = [int((written & (restore // pad == rank)).sum()) for rank in range(size)]
    assert sum(counts_if_rank_only) == len(stock_cache)
    assert any(count < len(stock_cache) for count in counts_if_rank_only)
    return dict(case=name, global_rows=row_count, rank_rows=rank_counts, padded_rows=pad,
                logit_rows=len(requested), logit_owners=owner.tolist(),
                stock_slots_per_rank=len(stock_cache), stock_null_or_rejected=int((~written).sum()),
                canonical_owner_only_slots=counts_if_rank_only,
                projected_restore_matches_all_ranks=True)


def rounding_counterexample():
    # 1, 2^-24 and -1 are each exactly representable BF16 products. Pad K to 15360.
    # FP32 round-to-nearest-even changes the accumulator when their order changes.
    activation = np.zeros(15360, dtype=np.float32)
    activation[:3] = [1, 2.0 ** -24, -1]
    weight = np.ones_like(activation)
    terms = activation * weight
    small_dropped = np.float32(np.float32(terms[0] + terms[1]) + terms[2])
    small_kept = np.float32(np.float32(terms[0] + terms[2]) + terms[1])
    # Both final values themselves have exact BF16 encodings.
    bits = [int(value.view(np.uint32) >> 16) for value in (small_dropped, small_kept)]
    assert bits == [0x0000, 0x3380]
    return dict(k=len(terms), bf16_hex=[f'{value:04x}' for value in bits],
                provider_result=False)


def main():
    cases = [
        ('64K one full new suffix', [6656], [58880], [1], [1], [0], False),
        ('64K batch with unequal final chunk', [6656] * 4 + [6144],
         [58880] * 5, [1] * 5, [1] * 5, [0] * 5, False),
        ('64K six-request mixed progress', [6656, 6400, 5297, 4311, 3081, 7023],
         [58880, 59136, 60239, 61225, 62455, 58880], [1] * 6, [1] * 6, [0] * 6, False),
        ('4K batch', [4096] * 8, [0] * 8, [1] * 8, [1] * 8, [0] * 8, False),
        ('short prefills with empty ranks', [1, 2, 3], [0, 0, 0], [1] * 3,
         [1] * 3, [0] * 3, False),
        ('mixed prefill and replicated verification with rejection', [37, 6, 5],
         [0, 4096, 65536], [1, 0, 0], [1, 6, 5], [0, 2, 4], False),
        ('mixed prefill and sharded verification with rejection', [6, 41, 5],
         [4096, 0, 65536], [0, 1, 0], [6, 1, 5], [2, 0, 4], True),
    ]
    manager, namespace = load_layout()
    result = [compare_case(manager, namespace, case) for case in cases]
    print(json.dumps(dict(cases=result, rounding_counterexample=rounding_counterexample()), indent=2))


if __name__ == '__main__':
    main()
