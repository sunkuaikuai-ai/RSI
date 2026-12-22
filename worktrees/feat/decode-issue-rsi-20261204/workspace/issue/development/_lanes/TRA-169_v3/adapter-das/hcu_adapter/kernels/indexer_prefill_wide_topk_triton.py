# SPDX-License-Identifier: Apache-2.0
"""Restore the multiblock torch Top512 ordering after native candidate selection."""
import torch
import triton
import triton.language as tl

from .indexer_topk_lightop import _radix_key, select_split_topk_candidates, select_topk_candidates
from .indexer_topk_post_triton import finish_topk


@triton.jit(do_not_specialize=['row_stride'])
def _unsorted_indices(logits, candidates, lengths, output, row_stride):
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, 1024)
    idx = tl.load(candidates + row * 1024 + lane)
    end = tl.maximum(0, tl.load(lengths + row))
    valid = (idx >= 0) & (idx < end)
    value = tl.load(logits + row * row_stride + idx, valid, other=-float('inf'))
    valid &= value != -float('inf')
    # For a tied boundary torch's multiblock gather emits lower source indices first.
    pair = (_radix_key(value).to(tl.uint64) << 32) | (0xffffffff - idx.to(tl.uint32)).to(tl.uint64)
    ordered = tl.sort(tl.where(valid, pair, 0), descending=True)
    keys = (ordered >> 32).to(tl.uint32)
    source = (0xffffffff - ordered.to(tl.uint32)).to(tl.int32)
    cutoff = tl.max(tl.where(lane == 511, keys, 0))
    last = tl.max(tl.where(lane == 1023, keys, 0))
    strict = (keys > cutoff) & (lane < 512)
    src64 = source.to(tl.uint32).to(tl.uint64)
    group = tl.where(strict, src64, tl.where((lane < 512) & (ordered != 0),
                                             (1 << 32) | src64, 0xffffffffffffffff))
    grouped = tl.sort(group)
    zero_cutoff = (cutoff == 0x80000000) | (cutoff == 0x7fffffff)
    truncated_ties = (cutoff == last) & (last != 0)
    strict_count = tl.sum(strict.to(tl.int32), axis=0)
    # The fallback scans own their output lanes, including across waves.
    direct_count = tl.where(zero_cutoff, 0, tl.where(truncated_ties, strict_count, 512))
    tl.store(output + row * 512 + lane,
             tl.where(grouped == 0xffffffffffffffff, -1, grouped.to(tl.int32)), lane < direct_count)
    if zero_cutoff:
        # Native selection coalesces signed zero. Count the original radix keys
        # to recover torch's boundary, including positive zero, exactly.
        nonnegative = 0
        positive = 0
        strict_write = 0
        for start in range(tl.cdiv(end, 1024)):
            col = start * 1024 + lane
            key = _radix_key(tl.load(logits + row * row_stride + col, col < end, other=-float('inf')))
            nonnegative += tl.sum(((col < end) & (key >= 0x80000000)).to(tl.int32), axis=0)
            positive += tl.sum(((col < end) & (key > 0x80000000)).to(tl.int32), axis=0)
        cutoff = tl.where(nonnegative >= 512, 0x80000000, 0x7fffffff).to(tl.uint32)
        strict_total = tl.where(cutoff == 0x80000000, positive, nonnegative)
        eq_write = strict_total
        for start in range(tl.cdiv(end, 1024)):
            col = start * 1024 + lane
            key = _radix_key(tl.load(logits + row * row_stride + col, col < end, other=-float('inf')))
            bigger = (col < end) & (key > cutoff)
            equal = (col < end) & (key == cutoff)
            pos = strict_write + tl.cumsum(bigger.to(tl.int32), axis=0) - 1
            tie_pos = eq_write + tl.cumsum(equal.to(tl.int32), axis=0) - 1
            tl.store(output + row * 512 + pos, col, bigger & (pos < 512))
            tl.store(output + row * 512 + tie_pos, col, equal & (tie_pos < 512))
            strict_write += tl.sum(bigger.to(tl.int32), axis=0)
            eq_write += tl.sum(equal.to(tl.int32), axis=0)
    elif truncated_ties:
        # More than 1024 entries may span the cut. The native subset contains
        # every strict winner; fetch the first ties directly from the original row.
        next_pos = strict_count
        start = 0
        while (next_pos < 512) & (start < end):
            col = start + lane
            key = _radix_key(tl.load(logits + row * row_stride + col, col < end, other=-float('inf')))
            equal = (col < end) & (key == cutoff)
            pos = next_pos + tl.cumsum(equal.to(tl.int32), axis=0) - 1
            tl.store(output + row * 512 + pos, col, equal & (pos < 512))
            next_pos += tl.sum(equal.to(tl.int32), axis=0)
            start += 1024


@triton.jit(do_not_specialize=['row_stride', 'splits'])
def _merge_split_topk(logits, candidates, lengths, output, row_stride, splits):
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, 1024)
    end = tl.maximum(0, tl.load(lengths + row))
    cand_row_base = row * splits * 512

    u64_zero = tl.zeros((), dtype=tl.uint64)
    acc = tl.zeros((1024,), dtype=tl.uint64)
    any_full = tl.zeros((), dtype=tl.int32)
    any_full_zero_min = tl.zeros((), dtype=tl.int32)
    max_full_min = tl.zeros((), dtype=tl.uint32)

    for split in range(splits):
        in_chunk = lane >= 512
        idx = tl.load(candidates + cand_row_base + split * 512 + (lane - 512),
                      in_chunk, other=-1)
        valid = in_chunk & (idx >= 0) & (idx < end)
        value = tl.load(logits + row * row_stride + idx.to(tl.int64),
                        valid, other=-float('inf'))
        valid &= value != -float('inf')
        key = _radix_key(value)
        pair = (key.to(tl.uint64) << 32) | (0xffffffff - idx.to(tl.uint32)).to(tl.uint64)
        cand_pair = tl.where(valid, pair, u64_zero)

        chunk_valid_cnt = tl.sum(valid.to(tl.int32), axis=0)
        chunk_min_key = tl.min(tl.where(valid, key, 0xffffffff).to(tl.uint32), axis=0)
        is_full = chunk_valid_cnt == 512
        any_full = any_full | is_full.to(tl.int32)
        is_zero_min = (chunk_min_key == 0x80000000) | (chunk_min_key == 0x7fffffff)
        any_full_zero_min = any_full_zero_min | (is_full.to(tl.int32) & is_zero_min.to(tl.int32))
        max_full_min = tl.where(is_full, tl.maximum(max_full_min, chunk_min_key), max_full_min)

        combined = tl.where(lane < 512, acc, cand_pair)
        ordered = tl.sort(combined, descending=True)
        acc = tl.where(lane < 512, ordered, u64_zero)

    ordered = acc
    keys = (ordered >> 32).to(tl.uint32)
    source = (0xffffffff - ordered.to(tl.uint32)).to(tl.int32)
    cutoff = tl.max(tl.where(lane == 511, keys, 0))
    strict = (keys > cutoff) & (lane < 512)
    src64 = source.to(tl.uint32).to(tl.uint64)
    group = tl.where(strict, src64, tl.where((lane < 512) & (ordered != 0),
                                             (1 << 32) | src64, 0xffffffffffffffff))
    grouped = tl.sort(group)
    zero_cutoff = (cutoff == 0x80000000) | (cutoff == 0x7fffffff)
    zero_fallback = zero_cutoff | ((cutoff < 0x80000000) & (any_full_zero_min != 0))
    truncated_ties = (any_full != 0) & (max_full_min == cutoff) & (cutoff != 0)
    strict_count = tl.sum(strict.to(tl.int32), axis=0)
    direct_count = tl.where(zero_fallback, 0, tl.where(truncated_ties, strict_count, 512))
    tl.store(output + row * 512 + lane,
             tl.where(grouped == 0xffffffffffffffff, -1, grouped.to(tl.int32)), lane < direct_count)
    if zero_fallback:
        nonnegative = 0
        positive = 0
        strict_write = 0
        for start in range(tl.cdiv(end, 1024)):
            col = start * 1024 + lane
            key = _radix_key(tl.load(logits + row * row_stride + col, col < end, other=-float('inf')))
            nonnegative += tl.sum(((col < end) & (key >= 0x80000000)).to(tl.int32), axis=0)
            positive += tl.sum(((col < end) & (key > 0x80000000)).to(tl.int32), axis=0)
        cutoff = tl.where(nonnegative >= 512, 0x80000000, 0x7fffffff).to(tl.uint32)
        strict_total = tl.where(cutoff == 0x80000000, positive, nonnegative)
        eq_write = strict_total
        for start in range(tl.cdiv(end, 1024)):
            col = start * 1024 + lane
            key = _radix_key(tl.load(logits + row * row_stride + col, col < end, other=-float('inf')))
            bigger = (col < end) & (key > cutoff)
            equal = (col < end) & (key == cutoff)
            pos = strict_write + tl.cumsum(bigger.to(tl.int32), axis=0) - 1
            tie_pos = eq_write + tl.cumsum(equal.to(tl.int32), axis=0) - 1
            tl.store(output + row * 512 + pos, col, bigger & (pos < 512))
            tl.store(output + row * 512 + tie_pos, col, equal & (tie_pos < 512))
            strict_write += tl.sum(bigger.to(tl.int32), axis=0)
            eq_write += tl.sum(equal.to(tl.int32), axis=0)
    elif truncated_ties:
        next_pos = strict_count
        start = 0
        while (next_pos < 512) & (start < end):
            col = start + lane
            key = _radix_key(tl.load(logits + row * row_stride + col, col < end, other=-float('inf')))
            equal = (col < end) & (key == cutoff)
            pos = next_pos + tl.cumsum(equal.to(tl.int32), axis=0) - 1
            tl.store(output + row * 512 + pos, col, equal & (pos < 512))
            next_pos += tl.sum(equal.to(tl.int32), axis=0)
            start += 1024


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
    idx = None
    if rows < 85 or width > 98304:
        split_candidates = select_split_topk_candidates(
            logits, starts, lengths, valid_lengths=scan_lengths)
        if split_candidates is not None:
            idx = torch.empty((rows, 512), dtype=torch.int64, device=logits.device)
            _merge_split_topk[(rows,)](
                logits, split_candidates, scan_lengths, idx,
                logits.stride(0), split_candidates.shape[1], num_warps=8)
            del split_candidates
    if idx is None:
        candidates = select_topk_candidates(logits, starts, lengths, 1024, valid_lengths=scan_lengths)
        if candidates is None:
            return False
        idx = torch.empty((rows, 512), dtype=torch.int64, device=logits.device)
        _unsorted_indices[(rows,)](logits, candidates, scan_lengths, idx, logits.stride(0), num_warps=8)
    values = logits.gather(1, idx.clamp_min(0)).masked_fill_(idx < 0, -float('inf'))
    scores, permutation = values.sort(dim=1, descending=True, stable=True)
    result = finish_topk(scores, idx.gather(1, permutation), starts, lengths, 512, width)
    if result is None:
        return False
    out.copy_(result)
    return True
