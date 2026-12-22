#!/usr/bin/env python3
"""TRA-90 single-GPU parity and microbenchmark suite for LightOp prefill TopK."""
import importlib.metadata
import os
import statistics
import time

import torch
from hcu_adapter.kernels.indexer_prefill_wide_topk_triton import select_wide_prefill_topk
from hcu_adapter.kernels.indexer_topk_lightop import select_topk
from hcu_vllm_das.dsv41.prefill_topk_lightop import (
    FAST_TOPK_ENV,
    try_lightop_prefill_topk,
)


def times(call, repeat=10):
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    samples = []
    for _ in range(5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        wall = time.perf_counter()
        start.record()
        for _ in range(repeat):
            call()
        end.record()
        end.synchronize()
        samples.append((start.elapsed_time(end) / repeat, (time.perf_counter() - wall) * 1000 / repeat))
    return tuple(round(statistics.median(s[i] for s in samples), 4) for i in range(2))


def reference_topk(logits, starts, lengths, k):
    rows, width = logits.shape
    cols = torch.arange(width, device=logits.device)[None, :]
    valid = (cols >= starts[:, None]) & (cols < (starts + lengths)[:, None])
    masked = logits.masked_fill(~valid, -float('inf'))
    kk = min(k, width)
    vals, idx = torch.topk(masked, kk, dim=-1)
    local = (idx - starts[:, None]).to(torch.int32)
    local.masked_fill_(vals == -float('inf'), -1)
    ordered = idx.masked_fill(vals == -float('inf'), width).sort(dim=-1).values
    ordered = (ordered - starts[:, None]).to(torch.int32).masked_fill(ordered == width, -1)
    out = torch.full((rows, k), -1, dtype=torch.int32, device=logits.device)
    out[:, :kk] = torch.where((lengths <= k)[:, None], ordered, local)
    return out


def verify_parity(name, logits, starts, lengths, k, *, check_exact_order=False, use_wide_1024=None):
    rows, width = logits.shape
    ref = reference_topk(logits, starts, lengths, k)
    cand = torch.full((rows, k), -999, dtype=torch.int32, device=logits.device)
    ok = try_lightop_prefill_topk(logits, starts, lengths, cand, use_wide_1024=use_wide_1024)
    assert ok, f'{name}: try_lightop_prefill_topk returned False'
    ref_cpu = ref.cpu()
    cand_cpu = cand.cpu()
    logits_cpu = logits.cpu()
    starts_cpu = starts.cpu()
    lengths_cpu = lengths.cpu()
    for r in range(rows):
        ref_row = ref_cpu[r]
        cand_row = cand_cpu[r]
        if lengths_cpu[r].item() <= k:
            # Short rows must match exact ascending order and -1 padding.
            assert torch.equal(cand_row, ref_row), (
                f'{name} row={r} short-row mismatch: len={lengths_cpu[r].item()}'
            )
            continue
        ref_valid = ref_row[ref_row >= 0]
        cand_valid = cand_row[cand_row >= 0]
        assert ref_valid.numel() == cand_valid.numel(), (
            f'{name} row={r} valid count mismatch: {cand_valid.numel()} vs {ref_valid.numel()}'
        )
        # No duplicate valid indices
        assert torch.unique(cand_valid).numel() == cand_valid.numel(), (
            f'{name} row={r} duplicate indices'
        )
        if check_exact_order:
            assert torch.equal(cand_row, ref_row), f'{name} row={r} order mismatch'
        else:
            # Compare exact score multisets (handles ties cleanly)
            s = starts_cpu[r].item()
            ref_scores = logits_cpu[r, s + ref_valid.long()].sort(descending=True).values
            cand_scores = logits_cpu[r, s + cand_valid.long()].sort(descending=True).values
            assert torch.equal(ref_scores, cand_scores), (
                f'{name} row={r} score multiset mismatch: max diff '
                f'{(ref_scores - cand_scores).abs().max().item()}'
            )
            # Verify candidate output is sorted descending by score
            cand_seq_scores = logits_cpu[r, s + cand_valid.long()]
            assert torch.all(cand_seq_scores[:-1] >= cand_seq_scores[1:]), (
                f'{name} row={r} candidate output not sorted descending'
            )
    print(f'parity {name} shape=({rows},{width}) k={k} wide1024={use_wide_1024}: PASS', flush=True)


def test_parity_suite():
    # 1. Ragged batch with non-zero starts, len==0, len<k, len==k, len>k
    rows, width = 64, 4096
    logits = torch.randn((rows, width), dtype=torch.float32, device='cuda')
    starts = torch.randint(0, 1024, (rows,), dtype=torch.int32, device='cuda')
    lengths = torch.tensor(
        [0, 1, 17, 255, 511, 512, 513, 1024] * 8, dtype=torch.int32, device='cuda'
    )
    lengths = lengths.minimum(width - starts)
    verify_parity('ragged_nonzero_starts', logits, starts, lengths, 512)

    # 2. Heavy ties + signed zeros (+0.0 / -0.0)
    tied = torch.randint(-3, 4, (32, 8192), device='cuda').float()
    tied[:, 100:200] = -0.0
    starts_t = torch.zeros(32, dtype=torch.int32, device='cuda')
    lens_t = torch.full((32,), 8192, dtype=torch.int32, device='cuda')
    verify_parity('heavy_ties_and_signed_zeros', tied, starts_t, lens_t, 512)

    # 3. -inf masks: >k finite, <k finite, and all -inf
    masked = torch.randn((16, 4096), dtype=torch.float32, device='cuda')
    masked[0:4, :] = -float('inf')  # all -inf
    masked[4:8, 123:] = -float('inf')  # < k finite
    masked[8:12, ::2] = -float('inf')  # 50% masked, > k finite
    starts_m = torch.zeros(16, dtype=torch.int32, device='cuda')
    lens_m = torch.full((16,), 4096, dtype=torch.int32, device='cuda')
    verify_parity('neg_inf_masks', masked, starts_m, lens_m, 512)

    # 4. Wide 64K (both wide_1024=True and wide_1024=False) + k=1024 + k=2048
    wide = torch.randn((16, 65536), dtype=torch.float32, device='cuda').clamp_min(0.0)
    wide[:, ::7] = -float('inf')
    starts_w = torch.zeros(16, dtype=torch.int32, device='cuda')
    lens_w = torch.tensor(
        [0, 32, 512, 1024, 2048, 8192, 32768, 65536] * 2, dtype=torch.int32, device='cuda'
    )
    verify_parity('wide_64k_k512_wide1024', wide, starts_w, lens_w, 512, use_wide_1024=True)
    verify_parity('wide_64k_k512_direct512', wide, starts_w, lens_w, 512, use_wide_1024=False)
    verify_parity('wide_64k_k1024', wide, starts_w, lens_w, 1024)
    verify_parity('wide_64k_k2048', wide, starts_w, lens_w, 2048)

    # 5. Guards & env toggle
    out = torch.empty((16, 512), dtype=torch.int32, device='cuda')
    os.environ[FAST_TOPK_ENV] = '0'
    assert not try_lightop_prefill_topk(wide, starts_w, lens_w, out)
    os.environ[FAST_TOPK_ENV] = '1'
    assert not try_lightop_prefill_topk(wide.half(), starts_w, lens_w, out)
    assert not try_lightop_prefill_topk(
        wide, starts_w, lens_w, torch.empty((16, 128), dtype=torch.int32, device='cuda')
    )
    print('guards_and_env_toggle: PASS', flush=True)


def run_bench(name, rows, width, avg_len, k):
    x = torch.randn((rows, width), dtype=torch.float32, device='cuda').clamp_min(0.0)
    starts = torch.zeros((rows,), dtype=torch.int32, device='cuda')
    lens = torch.full((rows,), avg_len, dtype=torch.int32, device='cuda')
    out = torch.empty((rows, k), dtype=torch.int32, device='cuda')

    t_torch = times(lambda: torch.topk(x, k, dim=-1))
    t_cand = times(lambda: try_lightop_prefill_topk(x, starts, lens, out))

    extra = ''
    if k == 512:
        t_sel_b = times(lambda: select_topk(x, starts, lens, 512, valid_lengths=lens))
        extra += f' select_topk_bounded={t_sel_b[0]}ms ({t_sel_b[0]/t_cand[0]:.2f}x)'
        if width <= 32768:
            t_sel_u = times(lambda: select_topk(x, starts, lens, 512, valid_lengths=None))
            extra += f' select_topk_unbounded={t_sel_u[0]}ms ({t_sel_u[0]/t_cand[0]:.2f}x)'
        else:
            t_wide = times(lambda: select_wide_prefill_topk(x, starts, lens, out))
            extra += f' wide_prefill_topk={t_wide[0]}ms ({t_wide[0]/t_cand[0]:.2f}x)'

    print(
        f'bench {name} ({rows},{width}) len={avg_len} k={k}: '
        f'torch.topk={t_torch[0]}ms -> candidate={t_cand[0]}ms ({t_torch[0]/t_cand[0]:.2f}x){extra}',
        flush=True,
    )


if __name__ == '__main__':
    torch.manual_seed(90075)
    assert torch.cuda.device_count() == 1
    print(
        torch.cuda.get_device_properties(0).gcnArchName,
        importlib.metadata.version('lightop'),
        flush=True,
    )
    test_parity_suite()
    run_bench('4k_zero_hit', 4096, 4096, 2048, 512)
    run_bench('32k_c2', 4096, 32768, 32768, 512)
    run_bench('64k_high_hit_q4096', 4096, 65536, 65536, 512)
    run_bench('64k_high_hit_q1024', 1024, 65536, 65536, 512)
    run_bench('64k_k1024', 4096, 65536, 65536, 1024)
    run_bench('64k_k2048', 4096, 65536, 65536, 2048)
    print('TRA90_ALL_PASS', flush=True)
