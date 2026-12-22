# SPDX-License-Identifier: Apache-2.0
"""Finish PyTorch's unsorted uniform Top-6 gather on gfx938 and emit unit weights."""
import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_fill(values, indices, weights, result):
    row = tl.program_id(0)
    lane = tl.arange(0, 32)
    live = lane < 6
    index = tl.load(indices + row * 6 + lane, mask=live, other=0)
    # All uniform scores are nonnegative. -1 places inactive lanes last.
    value = tl.load(values + row * 6 + lane, mask=live, other=-1.)
    # Match the native 32-slot bitonicSortKVInPlace. Descending comparators
    # exchange equal valid keys. This matters for tied random FP32 scores.
    for level in tl.static_range(1, 6):
        for step in tl.static_range(level - 1, -1, -1):
            stride = 1 << step
            peer = lane ^ stride
            peer_value = tl.gather(value, peer, 0)
            peer_index = tl.gather(index, peer, 0)
            left = (lane & stride) == 0
            lhs = tl.where(left, value, peer_value)
            rhs = tl.where(left, peer_value, value)
            descending = (lane & (1 << level)) == 0
            swap = tl.where(descending, lhs <= rhs, lhs > rhs)
            value = tl.where(swap, peer_value, value)
            index = tl.where(swap, peer_index, index)
    tl.store(result + row * 6 + lane, index, mask=live)
    tl.store(weights + row * 6 + lane, 1., mask=live)


def finish(values, indices, dtype):
    weights = torch.empty_like(values)
    result = torch.empty_like(indices, dtype=dtype)
    _sort_and_fill[(values.shape[0],)](values, indices, weights, result, num_warps=1)
    return weights, result
