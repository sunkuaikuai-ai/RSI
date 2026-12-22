#!/usr/bin/env python3
"""TRA-75 single-GPU parity and microbenchmark suite for integrated LightOp KV dequant."""
import importlib.metadata
import math
import os
import statistics
import time

import torch
from hcu_adapter.kernels.dsv41_prefill_kv_gather_triton import try_gather_compressed_prefill
from hcu_vllm_das.dsv41.sparse_kv_dequant import (
    DEFAULT_MIN_ROWS,
    DEFAULT_PAGED_MIN_ROWS,
    SPARSE_ENV,
    PAGED_ENV,
    can_defer_sparse_dequant,
    try_paged_dequant_compressed,
    try_sparse_dequant_compressed,
)


def times(call, repeat=30):
    for _ in range(5):
        call()
    torch.cuda.synchronize()
    samples = []
    for _ in range(5):
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        wall = time.perf_counter()
        start.record()
        for _ in range(repeat):
            call()
        end.record()
        end.synchronize()
        samples.append((start.elapsed_time(end) / repeat, (time.perf_counter() - wall) * 1000 / repeat))
    return tuple(round(statistics.median(s[i] for s in samples), 4) for i in range(2))


def build_cache(p, pages, padding):
    raw = torch.empty((pages, p * 584 + padding), dtype=torch.uint8, device='cuda')
    payload = raw[:, :p * 576].view(pages, p, 576)
    values = torch.randint(0, 254, (pages, p, 448), dtype=torch.uint8, device='cuda')
    values.masked_fill_(values == 127, 0)
    payload[..., :448].copy_(values)
    rope = torch.randn(pages, p, 64, device='cuda', dtype=torch.bfloat16)
    payload[..., 448:].copy_(rope.view(torch.uint8))
    raw[:, p * 576:p * 584].random_(119, 131)
    return raw, raw[:, :p * 584].view(pages, p, 584)


def run_case(name, p, seqs, query_rows, ratios, padding=0, include_swa_indices=False):
    live_max = max(seqs)
    b = len(seqs)
    m = live_max + 512
    n = (b - 1) * m + live_max
    table_width = math.ceil(live_max / p)
    pages = b * table_width
    _, cache_3d = build_cache(p, pages, padding)
    table = torch.randperm(pages, device='cuda', dtype=torch.int32).view(b, table_width)
    lengths = torch.tensor(seqs, device='cuda', dtype=torch.int32)
    baseline = torch.full((b, m, 512), -999, device='cuda', dtype=torch.bfloat16)
    output = torch.full_like(baseline, -999)
    out_flat = output.view(-1, 1, 512)[:n]

    def stock():
        if live_max >= 512:
            assert try_gather_compressed_prefill(baseline, cache_3d, lengths, table, p, 0, live_max)
        else:
            from vllm.models.deepseek_v41.common.ops.cache_utils import dequantize_and_gather_k_cache
            dequantize_and_gather_k_cache(
                baseline, cache_3d, lengths, None, table, p, 0, False, live_max
            )

    live = (torch.arange(m, device='cuda')[None, :] < lengths[:, None]).flatten()[:n]
    logical = torch.where(live)[0]
    expected = baseline.view(-1, 1, 512)[:n]
    base_ms = times(stock)
    print(f'case {name} p={p} B={b} N={n} Q={query_rows} pad={padding} baseline={base_ms}', flush=True)

    # Test paged_out path (only admitted for B=1 and p in (2, 64, 256))
    output.fill_(-999)
    paged_default = try_paged_dequant_compressed(output, cache_3d, lengths, table, p, live_max)
    assert paged_default == (b == 1 and p in (2, 64, 256) and n >= DEFAULT_PAGED_MIN_ROWS)
    paged_ok = try_paged_dequant_compressed(output, cache_3d, lengths, table, p, live_max, min_rows=1)
    if b == 1 and p in (2, 64, 256):
        assert paged_ok, f'expected paged_out to succeed for {name}'
        diff = (out_flat[live].float() - expected[live].float()).abs().max().item()
        assert torch.equal(out_flat[live].view(torch.int16), expected[live].view(torch.int16)), diff
        paged_ms = times(lambda: try_paged_dequant_compressed(output, cache_3d, lengths, table, p, live_max, min_rows=1))
        print(f'  paged_out={paged_ms} speedup={base_ms[0]/paged_ms[0]:.2f}x default_admit={paged_default} parity_max_diff={diff}', flush=True)
    else:
        assert not paged_ok, f'expected paged_out to decline for {name}'

    k, width = 512, 640
    if n > query_rows * k:
        assert not ratios
        return

    for ratio in ratios:
        active = min(len(logical), max(1, round(len(logical) * ratio))) if ratio else 0
        order = torch.randperm(len(logical), device='cuda')
        selected = logical[order[:active]].int()
        relative = torch.arange(query_rows * k, device='cuda').view(-1, k) % max(active, 1)
        indices = torch.full((query_rows, width), -1, dtype=torch.int32, device='cuda')
        if active:
            indices[:, :k].copy_(selected[relative])
        if include_swa_indices and b > 1:
            # Place real SWA indices (< n) for request 0 in columns [k, k+64)
            swa_cols = torch.arange(live_max, live_max + 64, dtype=torch.int32, device='cuda')
            indices[:, k:k + 64] = swa_cols[None, :]
            lens = torch.full((query_rows,), k + 64, dtype=torch.int32, device='cuda')
        else:
            lens = torch.full((query_rows,), k, dtype=torch.int32, device='cuda')

        output.fill_(-999)
        ok = try_sparse_dequant_compressed(
            output, cache_3d, lengths, table, p, live_max, indices, lens, k, min_rows=1
        )
        assert ok, f'expected sparse_topk_out to succeed for {name} ratio={ratio}'
        if active:
            diff = (out_flat[selected].float() - expected[selected].float()).abs().max().item()
            assert torch.equal(out_flat[selected].view(torch.int16), expected[selected].view(torch.int16)), diff
        else:
            diff = 0.0
        # Verify default min_rows gate behavior
        admitted_default = can_defer_sparse_dequant(output, cache_3d, lengths, table, p, live_max)
        assert admitted_default == (n >= DEFAULT_MIN_ROWS), (n, admitted_default)
        sp_ms = times(lambda: try_sparse_dequant_compressed(
            output, cache_3d, lengths, table, p, live_max, indices, lens, k, min_rows=1
        ))
        print(
            f'  sparse ratio={ratio:<5} active={active:<6} ms={sp_ms} '
            f'speedup={base_ms[0]/sp_ms[0]:.2f}x default_admit={admitted_default} parity_max_diff={diff}',
            flush=True,
        )


def test_edge_cases_and_guards():
    _, cache_3d = build_cache(32, 16, 0)
    table = torch.arange(16, dtype=torch.int32, device='cuda').view(1, 16)
    lengths = torch.tensor([512], dtype=torch.int32, device='cuda')
    out = torch.empty((1, 1024, 512), dtype=torch.bfloat16, device='cuda')
    # 1. N > Q * topk must fall back cleanly (return False)
    idx_small_q = torch.zeros((1, 512), dtype=torch.int32, device='cuda')
    lens_small_q = torch.tensor([512], dtype=torch.int32, device='cuda')
    _, big_cache = build_cache(32, 32, 0)
    big_table = torch.arange(32, dtype=torch.int32, device='cuda').view(1, 32)
    big_lens = torch.tensor([1024], dtype=torch.int32, device='cuda')
    big_out = torch.empty((1, 1536, 512), dtype=torch.bfloat16, device='cuda')
    assert not try_sparse_dequant_compressed(
        big_out, big_cache, big_lens, big_table, 32, 1024, idx_small_q, lens_small_q, 512, min_rows=1
    ), 'N > Q*topk must return False'

    # 2. Env toggles disable paths cleanly
    os.environ[SPARSE_ENV] = '0'
    assert not can_defer_sparse_dequant(out, cache_3d, lengths, table, 32, 512, min_rows=1)
    assert not try_sparse_dequant_compressed(
        out, cache_3d, lengths, table, 32, 512, idx_small_q, lens_small_q, 512, min_rows=1
    )
    os.environ[SPARSE_ENV] = '1'

    _, c64 = build_cache(64, 8, 0)
    t64 = torch.arange(8, dtype=torch.int32, device='cuda').view(1, 8)
    os.environ[PAGED_ENV] = '0'
    assert not try_paged_dequant_compressed(out, c64, lengths, t64, 64, 512, min_rows=1)
    os.environ[PAGED_ENV] = '1'
    assert try_paged_dequant_compressed(out, c64, lengths, t64, 64, 512, min_rows=1)

    # 3. Non-contiguous / wrong-dtype guards return False
    assert not try_sparse_dequant_compressed(
        out.float(), cache_3d, lengths, table, 32, 512, idx_small_q, lens_small_q, 512, min_rows=1
    )
    assert not try_sparse_dequant_compressed(
        out, cache_3d[:, :, :512], lengths, table, 32, 512, idx_small_q, lens_small_q, 512, min_rows=1
    )
    print('edge_cases_and_guards: PASS', flush=True)


if __name__ == '__main__':
    torch.manual_seed(75090)
    assert torch.cuda.device_count() == 1
    print(
        torch.cuda.get_device_properties(0).gcnArchName,
        importlib.metadata.version('lightop'),
        f'DEFAULT_MIN_ROWS={DEFAULT_MIN_ROWS}',
        flush=True,
    )
    test_edge_cases_and_guards()
    # Threshold crossover sweep
    for p in (32, 64):
        for seq in (2048, 4096, 8192, 16384):
            q = 512 if seq <= 4096 else 832
            run_case(f'sweep_p{p}_n{seq}', p, [seq], q, (0.125, 0.25, 0.5, 1.0))
    # Main workloads
    run_case('4k_zero_hit_c2', 32, [2048], 512, (1.0,))
    run_case('64k_high_hit_c2', 32, [32768], 832, (0.05, 0.125, 0.25, 0.5, 1.0))
    run_case('64k_high_hit_paged', 64, [65536], 832, (0.05, 0.125, 0.25, 0.5, 1.0))
    run_case(
        '64k_stock_ragged_c2_with_swa',
        32,
        [32768, 32352, 32768, 31200, 31968, 32768, 32640, 31680, 32000, 32768],
        4096,
        (0.05, 0.125, 0.25, 0.5, 1.0),
        padding=32,
        include_swa_indices=True,
    )
    run_case('short_paged', 64, [17], 1, (0.0, 1.0))
    run_case('ragged_paged', 64, [1024, 0, 733], 32, (0.0, 0.25, 1.0), padding=32, include_swa_indices=True)
    print('TRA75_ALL_PASS', flush=True)
