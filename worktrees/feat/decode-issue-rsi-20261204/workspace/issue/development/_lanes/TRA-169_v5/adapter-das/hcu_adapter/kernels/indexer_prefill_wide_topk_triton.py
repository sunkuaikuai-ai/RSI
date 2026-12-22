# SPDX-License-Identifier: Apache-2.0
"""Restore the multiblock torch Top512 ordering after native candidate selection."""
import torch
import triton
import triton.language as tl

from .indexer_topk_lightop import _radix_key, select_topk_candidates
from .indexer_topk_post_triton import finish_topk


@triton.jit(do_not_specialize=['row_stride'])
def _order_wide_top512(logits, candidates, lengths, output, row_stride):
    # LightOp selects the lowest column IDs at a tie, in unspecified order.
    # Restore column order before the stable score sort, including padding.
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, 512)
    end = tl.load(lengths + row)
    ids = tl.load(candidates + row * 512 + lane)
    ordered = tl.sort(tl.where((ids >= 0) & (ids < end), ids, 0x7fffffff))
    valid = ordered < end
    scores = tl.load(logits + row * row_stride + ordered, valid, other=-float('inf'))
    keys = _radix_key(scores)
    dst = output + row * 512
    if tl.min(keys, axis=0) == 0x7fffffff:
        # Scratch coalesces signed zeros. A selected -0 at the boundary may
        # have displaced a later +0. Keep strict winners and rescan for +0;
        # the native set already contains every earliest -0 still needed.
        positive = keys > 0x80000000
        pos = tl.cumsum(positive.to(tl.int32), axis=0) - 1
        tl.store(dst + pos, ordered, positive)
        written = tl.sum(positive.to(tl.int32), axis=0)
        start = 0
        while (written < 512) & (start < end):
            col = start + lane
            value = tl.load(logits + row * row_stride + col, col < end, other=-float('inf'))
            plus_zero = value.to(tl.uint32, bitcast=True) == 0
            pos = written + tl.cumsum(plus_zero.to(tl.int32), axis=0) - 1
            tl.store(dst + pos, col, plus_zero & (pos < 512))
            written += tl.sum(plus_zero.to(tl.int32), axis=0)
            start += 512
        minus_zero = keys == 0x7fffffff
        pos = written + tl.cumsum(minus_zero.to(tl.int32), axis=0) - 1
        tl.store(dst + pos, ordered, minus_zero & (pos < 512))
    else:
        tl.store(dst + lane, tl.where(valid, ordered, -1))


def select_wide_prefill_topk(logits, starts, lengths, out, *, bounded=True):
    if logits.ndim != 2:
        return False
    rows, width = logits.shape
    if (rows < 2 or not 32768 < width < 2**31 or out.shape != (rows, 512)
            or out.dtype != torch.int32 or out.device != logits.device or out.is_neg()
            or lengths.shape != (rows,) or lengths.dtype != torch.int32
            or lengths.device != logits.device or not lengths.is_contiguous()
            or lengths.is_neg()):
        return False
    # Native ragged TopK trusts these device lengths. Use absolute candidates
    # here and translate against starts exactly once, in finish_topk.
    scan_lengths = (lengths.clamp(0, width) if bounded
                    else torch.full((rows,), width, dtype=torch.int32, device=logits.device))
    candidates = select_topk_candidates(logits, starts, lengths, 512, valid_lengths=scan_lengths)
    if candidates is None:
        return False
    idx = torch.empty((rows, 512), dtype=torch.int64, device=logits.device)
    _order_wide_top512[(rows,)](logits, candidates, scan_lengths, idx, logits.stride(0), num_warps=4)
    values = logits.gather(1, idx.clamp_min(0)).masked_fill_(idx < 0, -float('inf'))
    scores, permutation = values.sort(dim=1, descending=True, stable=True)
    result = finish_topk(scores, idx.gather(1, permutation), starts, lengths, 512, width)
    if result is None:
        return False
    out.copy_(result)
    return True
