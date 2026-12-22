# SPDX-License-Identifier: Apache-2.0
"""The candidate-mask oracle must agree with a literal reading of the kernels."""
import torch

from dsv41_candidate_mask_oracle import apply_candidate_mask


def _naive_mask(scores, starts, ends, candidates, block_size):
    """Per-element loop over the upstream kernel's definitions."""
    rows, width = scores.shape
    nblocks = -(-width // block_size)
    keep = torch.zeros_like(scores, dtype=torch.bool)
    for row in range(rows):
        start, end = int(starts[row]), int(ends[row])
        flags = set()
        for candidate in candidates[row].tolist():
            if candidate >= 0:
                flags.add(nblocks if start + candidate * block_size >= width else candidate)
        for col in range(width):
            if col == width - 1 and nblocks in flags:
                keep[row, col] = True
            elif start <= col < end and (col - start) // block_size in flags:
                keep[row, col] = True
    return keep


def test_vectorized_mask_matches_the_loop_reading():
    generator = torch.Generator().manual_seed(1201)
    for width, block_size in ((32772, 8), (1000, 8), (129, 4), (64, 16), (65, 64)):
        nblocks = -(-width // block_size)
        rows = 12
        scores = torch.randn((rows, width), generator=generator)
        scores[:, ::7] = float('nan')
        starts = torch.randint(0, width, (rows,), generator=generator, dtype=torch.int32)
        ends = starts + torch.randint(0, width, (rows,), generator=generator, dtype=torch.int32)
        candidates = torch.randint(-2, nblocks + 3, (rows, 2048), generator=generator,
                                   dtype=torch.int32)
        candidates[:, 5] = candidates[:, 0]
        masked = apply_candidate_mask(scores, starts, ends, candidates, block_size)
        keep = _naive_mask(scores, starts, ends, candidates, block_size)
        assert torch.equal(torch.isneginf(masked), ~keep)
        # Bitwise: NaN payloads and -0.0 survive untouched inside kept columns.
        assert torch.equal(masked.view(torch.int32)[keep], scores.view(torch.int32)[keep])
