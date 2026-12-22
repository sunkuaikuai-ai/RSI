# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Framework-free FlashMLA sparse prefill ABI adapter (gathered BF16 KV).

No cache format conversion, RoPE or attention math lives here. Unsupported
metadata returns False before touching output; vendor launch errors propagate.
"""
from __future__ import annotations

import torch

SUPPORTED_ARCHES = frozenset({'gfx936', 'gfx938'})
SUPPORTED_HEADS = frozenset({4, 8, 16, 64, 128})
_PREFILL_OUTPUT_TILE_BYTES = 128 * 1024**2
_MIN_RETRY_TILE_ROWS = 128


def _supported_device(q):
    if q.device.type != 'cuda' or torch.version.hip is None:
        return False
    return (torch.cuda.get_device_properties(q.device).gcnArchName.split(':')[0]
            in SUPPORTED_ARCHES)


def _prefill_tile_rows(q):
    if q.device.type == 'cuda' and torch.cuda.get_device_properties(q.device).total_memory <= 96 * 1024**3:
        row_bytes = q.shape[1] * q.shape[2] * q.element_size()
        return min(q.shape[0], _PREFILL_OUTPUT_TILE_BYTES // row_bytes)
    return q.shape[0]


def _write_prefill_tile(q, kv, dense, lengths, columns, scale, sink, output, provider):
    if lengths is None:
        selectors = dense.clone()
    else:
        selectors = torch.where(columns[None, None, :] < lengths[:, None, None], dense, -1)
    result, _, _ = provider(q, kv, selectors, scale, 512, sink, lengths)
    output.copy_(result)


def try_prefill(q, kv, indices, topk_length, scale, head_dim, nope_head_dim,
                rope_head_dim, attn_sink, output, ragged_indices=None,
                ragged_indptr=None, *, provider):
    """Adapt dense selectors without mutating caller indices or reading GPU data.

    The provider's optional topk_length can still read NaN padding in its tiled
    path. Mask inactive columns to -1 as well as passing the original lengths.
    Clone even without lengths: the vendor Python wrapper may sort in place.
    """
    if (ragged_indices is not None or ragged_indptr is not None
            or (head_dim, nope_head_dim, rope_head_dim) != (512, 448, 64)):
        return False
    if (q.ndim != 3 or kv.ndim != 3 or kv.shape[1:] != (1, 512)
            or q.shape[-1] != 512 or q.shape[0] == 0 or kv.shape[0] == 0
            or q.shape[1] not in SUPPORTED_HEADS or output.shape != q.shape
            or q.dtype != torch.bfloat16 or kv.dtype != q.dtype
            or output.dtype != q.dtype or kv.device != q.device
            or output.device != q.device or q.stride(-1) != 1
            or kv.stride(-1) != 1):
        return False
    if (indices is None or indices.ndim not in (2, 3)
            or indices.shape[0] != q.shape[0]
            or (indices.ndim == 3 and indices.shape[1] != 1)
            or indices.shape[-1] == 0 or indices.shape[-1] % 128
            or indices.dtype != torch.int32 or indices.device != q.device):
        return False
    if topk_length is not None and (
            topk_length.shape != (q.shape[0],) or topk_length.dtype != torch.int32
            or topk_length.device != q.device):
        return False
    if attn_sink is not None and (
            attn_sink.ndim != 1 or attn_sink.numel() < q.shape[1]
            or attn_sink.dtype != torch.float32 or attn_sink.device != q.device):
        return False
    if not _supported_device(q):
        return False

    dense = indices.reshape(q.shape[0], 1, -1)
    columns = None if topk_length is None else torch.arange(dense.shape[-1], device=q.device)
    sink = None if attn_sink is None else attn_sink[:q.shape[1]].contiguous()
    tile_rows = _prefill_tile_rows(q)
    start = 0
    while start < q.shape[0]:
        end = min(start + tile_rows, q.shape[0])
        rows = slice(start, end)
        lengths = None if topk_length is None else topk_length[rows].contiguous()
        # The vendor ABI allocates an output. Smaller independent Q tiles
        # allow a retry without changing the batch or writing any other row.
        try:
            _write_prefill_tile(q[rows], kv, dense[rows], lengths, columns,
                                scale, sink, output[rows], provider)
        except torch.OutOfMemoryError:
            if end - start <= _MIN_RETRY_TILE_ROWS:
                raise
            tile_rows = max(_MIN_RETRY_TILE_ROWS, (end - start) // 2)
        else:
            start = end
    return True
