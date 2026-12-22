# SPDX-License-Identifier: Apache-2.0
"""Torch transcription of the upstream DSA candidate mask on packed columns.

The upstream Triton kernel is not usable as a test oracle in the CI image: its
dependency scan resolves ``next_power_of_2`` from inside a jitted function,
which the image's Triton rejects. This transcription follows the two kernels
(``_candidate_flags_kernel`` then ``_mask_candidates_kernel``, ``row_repeat=1``
with explicit starts) statement by statement, so the adapter kernels are still
checked against the upstream semantics.
"""
import torch


def apply_candidate_mask(scores, starts, ends, candidates, block_size):
    """Return ``scores`` with every column outside the candidate blocks at -inf."""
    rows, width = scores.shape
    nblocks = -(-width // block_size)
    # Column 0 bins absent (negative) candidates; columns 1.. hold the flags.
    # Duplicate candidates write the same value, so scatter order is irrelevant.
    flags = torch.zeros((rows, nblocks + 2), dtype=torch.uint8, device=scores.device)
    block = candidates.to(torch.int64)
    # A candidate whose first column lies beyond the width pins the edge slot.
    block = torch.where(starts[:, None] + block * block_size >= width, nblocks, block)
    flags.scatter_(1, (block + 1).clamp_(0, nblocks + 1), 1)
    flags = flags[:, 1:].bool()
    cols = torch.arange(width, device=scores.device)
    start, end = starts[:, None], ends[:, None]
    inbounds = (cols >= start) & (cols < end)
    slot = ((cols - start) // block_size).clamp_(0, nblocks - 1)
    keep = torch.gather(flags[:, :nblocks], 1, slot) & inbounds
    keep |= (cols == width - 1) & flags[:, nblocks:nblocks + 1]
    return torch.where(keep, scores, scores.new_full((), -float('inf')))
