# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from lightop._fp4_prefill_topk import prefill_topk


def reference(scores, start, length, k, bank=None):
    x = scores[start:start + length]
    ids = torch.arange(len(x))
    valid = x != -float('inf')
    if bank is not None:
        slots = (len(scores) - start + 7) // 8
        valid &= torch.isin(ids // 8, bank) | (
            (ids == len(scores) - start - 1) & (bank >= slots).any())
    ids = ids[valid]
    if length > k:
        ids = ids[torch.argsort(x[ids], descending=True, stable=True)[:k]]
    result = torch.full((k,), -1, dtype=torch.int32)
    result[:len(ids)] = ids.int()
    return result


@pytest.mark.parametrize("width", [4096, 32768, 65536])
@pytest.mark.parametrize("k", [512, 1024, 2048])
@pytest.mark.parametrize("masked", [False, True])
def test_prefill_topk(width, k, masked):
    gen = torch.Generator().manual_seed(width + k)
    starts = [0, 13, 1, 8, 3, 0, 17, 19, 0, 0, 0, 0, 0, 0, 0]
    lengths = [0, 1, k - 1, k, k + 1, width, width - 17, width - 19,
               width, width, width, width, width, width, width]
    rows = len(starts)
    x = torch.randn((rows, width + 7), generator=gen)[:, :width]
    x[2:5, ::3] = -float('inf')
    x[5].fill_(-float('inf'))
    x[6, k // 4:] = -float('inf')
    x[7] = torch.randint(-3, 4, (width,), generator=gen).float()
    x[8].zero_()
    x[8, ::2] = -0.
    x[8, -13:] = 1.
    x[9, ::4] = float('inf')
    x[10, ::3] = float('nan')
    # Make systematic samples overestimate and underestimate the cutoff.
    step = width // 1024
    x[11, ::step] = 50.
    x[12, ::step] = -50.
    x[13, k:] = -float('inf')
    x[14].fill_(float('inf'))
    bank = torch.randint(-1, width // 8 + 3, (rows, 2048), generator=gen)
    bank[:, :5] = torch.tensor([-1, 0, 0, width, 1])
    bank[14].fill_(width)
    expected = torch.stack([
        reference(x[i], start, n, k, bank[i] if masked else None)
        for i, (start, n) in enumerate(zip(starts, lengths))])
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        # Both row pitches exceed the visible width. Catch an overwrite
        # in the output stride gap on every row.
        scores = torch.empty((rows, width + 7), device='cuda')[:, 2:width + 2]
        scores.copy_(x)
        offsets = torch.tensor(starts, device='cuda', dtype=torch.int32)
        lens = torch.tensor(lengths, device='cuda', dtype=torch.int32)
        candidates = bank.to('cuda', torch.int32) if masked else None
        storage = torch.full((rows, k + 3), -99, device='cuda', dtype=torch.int32)
        out = storage[:, 1:k + 1]
        for _ in range(2):
            assert prefill_topk(scores, offsets, lens, out, candidates, 8)
            torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
        assert (storage[:, 0] == -99).all() and (storage[:, -2:] == -99).all()
