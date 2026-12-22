# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Framework-free FlashMLA sparse prefill ABI adapter (gathered BF16 KV).

No cache format conversion, RoPE or attention math lives here. Unsupported
metadata returns False before touching output; vendor launch errors propagate.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import os
import sys

import torch
import triton
import triton.language as tl

SUPPORTED_ARCHES = frozenset({'gfx936', 'gfx938'})
SUPPORTED_HEADS = frozenset({4, 8, 16, 64, 128})
_ZERO_COPY_ROOT: ContextVar[torch.Tensor | None] = ContextVar(
    'hcu_mla_prefill_zero_copy_root', default=None)


def can_swap_prefill_output(output: torch.Tensor) -> bool:
    return (os.environ.get('HCU_MLA_PREFILL_ZERO_COPY', '1').strip().lower()
            not in ('0', 'false', 'off', 'no')
            and output.is_cuda and output.ndim == 3
            and output.shape[1:] == (64, 512) and output.dtype == torch.bfloat16
            and output._base is None and output.is_contiguous()
            and output.storage_offset() == 0
            and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing())


@contextmanager
def zero_copy_output_scope(root: torch.Tensor):
    """Carry the exact PCP-owned output through the native prefill slices."""
    token = _ZERO_COPY_ROOT.set(root)
    try:
        yield
    finally:
        _ZERO_COPY_ROOT.reset(token)


def _supported_device(q):
    if q.device.type != 'cuda' or torch.version.hip is None:
        return False
    return (torch.cuda.get_device_properties(q.device).gcnArchName.split(':')[0]
            in SUPPORTED_ARCHES)


@triton.jit(do_not_specialize=['rows'])
def _mask_prefill_selectors(indices, lengths, prepared, rows,
                            WIDTH: tl.constexpr, BLOCK_WIDTH: tl.constexpr):
    row = tl.program_id(0) * 4 + tl.arange(0, 4)
    col = tl.arange(0, BLOCK_WIDTH)
    length = tl.load(lengths + row, row < rows, other=0)
    offset = row[:, None].to(tl.int64) * WIDTH + col[None, :]
    in_bounds = (row[:, None] < rows) & (col[None, :] < WIDTH)
    value = tl.load(indices + offset, in_bounds & (col[None, :] < length[:, None]),
                    other=-1)
    tl.store(prepared + offset, value, in_bounds)


def _can_fuse_prefill_mask(q, dense, lengths, provider):
    vendor = sys.modules.get('flash_mla.flash_mla_interface')
    return (vendor is not None
            and provider is getattr(vendor, 'flash_mla_sparse_fwd', None)
            and q.shape[1] == 64 and dense.shape[-1] in (128, 640)
            and dense.is_contiguous() and lengths.is_contiguous()
            and torch.cuda.get_device_properties(q.device).gcnArchName.split(':', 1)[0] == 'gfx938'
            and torch.cuda.current_device() == q.device.index
            and not torch.cuda.is_current_stream_capturing())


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
    if topk_length is None:
        dense = dense.clone()
    elif _can_fuse_prefill_mask(q, dense, topk_length, provider):
        rows, _, width = dense.shape
        prepared = torch.empty_like(dense, memory_format=torch.contiguous_format)
        _mask_prefill_selectors[(triton.cdiv(rows, 4),)](
            dense, topk_length, prepared, rows, width, triton.next_power_of_2(width),
            num_warps=4)
        dense = prepared
    else:
        columns = torch.arange(dense.shape[-1], device=q.device)
        dense = torch.where(columns[None, None, :] < topk_length[:, None, None],
                            dense, -1)
    sink = None if attn_sink is None else attn_sink[:q.shape[1]].contiguous()
    result, _, _ = provider(q, kv, dense, scale, 512, sink,
                           None if topk_length is None else topk_length.contiguous())
    root = _ZERO_COPY_ROOT.get()
    if (root is not None and output.shape == root.shape
            and output.stride() == root.stride()
            and output.device == root.device
            and output.data_ptr() == root.data_ptr()
            and result.shape == root.shape and result.stride() == root.stride()
            and result.dtype == root.dtype and result.device == root.device
            and result.storage_offset() == 0 and result._base is None):
        root.set_(result)
    else:
        output.copy_(result)
    return True
