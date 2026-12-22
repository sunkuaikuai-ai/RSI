#!/usr/bin/env python3
"""Single gfx938 qualification and microbenchmark for TRA-101."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from statistics import median

SWITCH = "HCU_DSV41_DECODE_BALANCED_MLA"
CAPTURE_ROWS = (6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96, 108, 120,
                144, 168, 192, 216, 240, 252)
REQUIRED_ROWS = (6, 42, 84, 252)
Q_LEN = 6
HEADS, DIM = 64, 512
SWA_WIDTH, SWA_SLOTS, EXTRA_SLOTS = 128, 8192, 131072
LIMIT_BYTES, ALLOCATOR_CAP_BYTES = 3_000_000_000, 2_400_000_000


def reference_plan(rows, width):
    """Independent CPU oracle using explicit row/part intersections."""
    tiles = SWA_WIDTH // 64 + width // 64
    n_tiles = rows * tiles
    parts = min(64, n_tiles)
    records = [(rows, rows - 1, 0, tiles, 0, 0, 0, 0)] * 64
    cuts = [0] * rows
    segments = [0] * rows
    for part in range(parts):
        begin = part * n_tiles // parts
        end = (part + 1) * n_tiles // parts
        first, first_block = divmod(begin, tiles)
        last, last_block = divmod(end - 1, tiles)
        last_block += 1
        first_split = first_block != 0
        last_split = last_block != tiles
        if first == last:
            first_split = last_split = first_split or last_split
        records[part] = (first, last, first_block, last_block, segments[first],
                         int(first_split), int(last_split), 0)
        for row in range(first, last + 1):
            lo = max(begin, row * tiles) - row * tiles
            hi = min(end, (row + 1) * tiles) - row * tiles
            assert lo == cuts[row] and lo < hi <= tiles
            cuts[row] = hi
            segments[row] += 1
    prefix = [0]
    for end, count in zip(cuts, segments):
        assert end == tiles and count > 0
        prefix.append(prefix[-1] + count)
    return records, prefix


def check_split_arithmetic():
    # Check the kernel's closed-form split indices and prefix against explicit
    # intersections across admitted rows, including rows outside the service buckets.
    def ceildiv(x, y):
        return (x + y - 1) // y

    for width in (512, 2048):
        tiles = SWA_WIDTH // 64 + width // 64
        for rows in range(1, 65):
            total = rows * tiles
            parts = min(64, total)
            records, prefix = reference_plan(rows, width)
            for part, (first, _, first_block, _, split, _, _, _) in enumerate(records[:parts]):
                assert first_block == (part * total // parts) % tiles
                assert split == part - (ceildiv((first * tiles + 1) * parts, total) - 1)
            internal = [ceildiv((row + 1) * tiles * parts, total)
                        - ceildiv((row * tiles + 1) * parts, total) for row in range(rows)]
            assert [prefix[i + 1] - prefix[i] for i in range(rows)] == [1 + x for x in internal]
            assert prefix[-1] <= rows + 63
    print("CPU scheduling arithmetic PASS (both widths, rows 1..64)")


@contextmanager
def mode(enabled):
    original = os.environ.get(SWITCH)
    os.environ[SWITCH] = str(int(enabled))
    try:
        yield
    finally:
        if original is None:
            os.environ.pop(SWITCH, None)
        else:
            os.environ[SWITCH] = original


def packed_cache(torch, slots, page_size):
    cache = torch.zeros((slots // page_size, page_size, 584),
                        device="cuda", dtype=torch.uint8)
    chunk = 4096
    positions = torch.arange(chunk, device="cuda", dtype=torch.int64)
    cos_sin = torch.zeros((chunk, 64), device="cuda")
    cos_sin[:, :32] = 1
    for start in range(0, slots, chunk):
        latent = torch.randn((chunk, DIM), device="cuda", dtype=torch.bfloat16) * .35
        torch.ops._C.fused_deepseek_v4_kv_rope_insert(
            latent, cache, positions + start, positions, cos_sin, page_size, None, False)
    assert int(cache[-1].count_nonzero()) > 100, "Core packed-cache writer made no meaningful KV"
    return cache.unsqueeze(-2)


def inputs(torch, rows, width, caches):
    # DSpark verify supplies q_len=6. The vLLM-HCU adapter treats each token
    # as a separate sparse request, giving vendor [M,1,H,D] and [M,1,K].
    q = torch.empty((rows // Q_LEN, Q_LEN, HEADS, DIM), device="cuda", dtype=torch.bfloat16)
    def indices(k):
        return torch.empty((rows, 1, k), device="cuda", dtype=torch.int32)

    return dict(q=q.view(rows, 1, HEADS, DIM), k_cache=caches[0], block_table=None,
                cache_seqlens=None, head_dim_v=DIM, softmax_scale=DIM ** -.5,
                causal=False, is_fp8_kvcache=True, indices=indices(SWA_WIDTH),
                topk_length=torch.empty(rows, device="cuda", dtype=torch.int32),
                attn_sink=torch.linspace(-2, 0, HEADS, device="cuda"),
                extra_k_cache=caches[1], extra_indices_in_kvcache=indices(width),
                extra_topk_length=torch.empty(rows, device="cuda", dtype=torch.int32))


def change_inputs(torch, args, pattern, step):
    rows = args["q"].shape[0]
    row = torch.arange(rows, device="cuda", dtype=torch.int32)
    args["q"].normal_(std=.5)
    for ids_key, len_key, slots in (
        ("indices", "topk_length", SWA_SLOTS),
        ("extra_indices_in_kvcache", "extra_topk_length", EXTRA_SLOTS),
    ):
        ids, lengths = args[ids_key], args[len_key]
        width = ids.shape[-1]
        column = torch.arange(width, device="cuda", dtype=torch.int32)
        # Distinct slots within each row. Move the sparse gather to new pages
        # between replays without reallocating any captured inputs.
        ids[:, 0].copy_((row[:, None] * 271 + column * 811 + step * 359) % slots)
        if pattern == "mixed":
            lengths.copy_((row * 89) % (width + 1))
        elif pattern == "tile_tails":
            lengths.copy_(width - (row * 17) % 64)
        else:
            lengths.fill_(width)
        ids.masked_fill_(column >= lengths[:, None, None], -1)


def compare(torch, got, expected, live, *, atol, rtol):
    result = []
    for actual, target in zip(got, expected):
        assert actual.shape == target.shape
        if not bool(live.any()):
            continue
        a, b = actual[live].float(), target[live].float()
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
        assert bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())
        absolute = (a - b).abs()
        result.append((float(absolute.max()), float((absolute / b.abs().clamp_min(1e-6)).max())))
    return result


def check_same_plan(torch, actual, expected, rows):
    active = expected.tile_scheduler_metadata[:, 0] < rows
    torch.testing.assert_close(actual.tile_scheduler_metadata[:, 0],
                               expected.tile_scheduler_metadata[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(actual.tile_scheduler_metadata[active, :7],
                               expected.tile_scheduler_metadata[active, :7], rtol=0, atol=0)
    torch.testing.assert_close(actual.num_splits, expected.num_splits, rtol=0, atol=0)


def benchmark(torch, graph, repeats):
    for _ in range(4):
        graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / repeats


def check_adapter_dispatch(torch, native, args, expected):
    from hcu_adapter.kernels.mla_sparse_decode_dtk import try_decode

    # Build Core-style CSR outside the timed region, retaining its capacity.
    def csr(ids, lengths):
        offsets = torch.empty(lengths.numel() + 1, device="cuda", dtype=torch.int32)
        offsets[0] = 0
        offsets[1:] = lengths.cumsum(0, dtype=torch.int32)
        packed = torch.empty_like(ids).view(-1)
        values = ids[ids >= 0]
        packed[:values.numel()].copy_(values)
        return packed, offsets

    swa, swa_ptr = csr(args["indices"], args["topk_length"])
    topk, topk_ptr = csr(args["extra_indices_in_kvcache"], args["extra_topk_length"])
    q = args["q"][:, 0]
    out = torch.empty_like(q)
    with mode(True):
        rotated = try_decode(
            q=q, kv_cache=args["extra_k_cache"].squeeze(-2),
            swa_k_cache=args["k_cache"].squeeze(-2), swa_only=False,
            topk_indices=None, topk_lens=args["extra_topk_length"],
            swa_indices=None, swa_lens=args["topk_length"],
            swa_ragged_indices=swa, swa_ragged_indptr=swa_ptr,
            topk_ragged_indices=topk, topk_ragged_indptr=topk_ptr,
            attn_sink=args["attn_sink"], scale=args["softmax_scale"],
            head_dim=DIM, nope_head_dim=448, rope_head_dim=64, output=out,
            provider=native.flash_mla_with_kvcache, metadata_factory=native.get_mla_metadata,
            epilogue=None,
        )
    assert rotated == 0
    torch.testing.assert_close(out, expected[:, 0], rtol=0, atol=0)


def run_case(torch, native, prepare, rows, width, caches, repeats):
    args = inputs(torch, rows, width, caches)
    provider, factory = native.flash_mla_with_kvcache, native.get_mla_metadata

    def call():
        meta = prepare(args["topk_length"], args["extra_topk_length"], HEADS,
                       SWA_WIDTH, width, provider, factory, (64, 32))
        assert meta.num_splits is not None, "the adapter rejected the external plan ABI"
        return meta, provider(tile_scheduler_metadata=meta, **args)

    change_inputs(torch, args, "full", 0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs, captured = [], []
    for enabled in (False, True):
        with mode(enabled):
            with torch.cuda.stream(stream):
                for _ in range(3):
                    call()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = call()
            graphs.append(graph)
            captured.append(result)

    plan, prefix = reference_plan(rows, width) if rows <= 64 else (None, None)
    max_errors = [[0., 0.], [0., 0.]]
    for step, pattern in enumerate(("full", "mixed", "tile_tails", "full"), 1):
        change_inputs(torch, args, pattern, step)
        for graph in graphs:
            graph.replay()
        oracle = factory()[0]
        expected = provider(tile_scheduler_metadata=oracle, **args)
        live = (args["topk_length"] + args["extra_topk_length"]) > 0
        base, opt = captured
        check_same_plan(torch, base[0], oracle, rows)
        compare(torch, base[1], expected, live, atol=0, rtol=0)
        if plan is not None and pattern != "mixed":
            torch.testing.assert_close(opt[0].tile_scheduler_metadata.cpu(),
                                       torch.tensor(plan, dtype=torch.int32), atol=0, rtol=0)
            torch.testing.assert_close(opt[0].num_splits.cpu(),
                                       torch.tensor(prefix, dtype=torch.int32), atol=0, rtol=0)
            oracle_prefix = oracle.num_splits.cpu()
            if rows == 42 and pattern == "full":
                assert not torch.equal(opt[0].num_splits.cpu(), oracle_prefix), "candidate did not change the plan"
            atol, rtol = .002, .025
        else:
            check_same_plan(torch, opt[0], oracle, rows)
            atol, rtol = 0, 0
        for worst, errors in zip(max_errors, compare(torch, opt[1], base[1], live, atol=atol, rtol=rtol)):
            worst[:] = [max(a, b) for a, b in zip(worst, errors)]
    if rows == 42:
        check_adapter_dispatch(torch, native, args, captured[1][1][0])

    # End with full lengths and measure the combined planner/split-KV/combine
    # device time. Alternate A/B order to reduce warm-device order bias.
    times = [[], []]
    if repeats:
        for order in ((0, 1), (1, 0), (0, 1)):
            for i in order:
                times[i].append(benchmark(torch, graphs[i], repeats))
    perf = "" if not repeats else f" base_us={median(times[0]):.2f} opt_us={median(times[1]):.2f}"
    print(f"bs={rows // Q_LEN:2} q_len=6 M={rows:3} topk={width:4} PASS "
          f"out_abs/rel={max_errors[0]} lse_abs/rel={max_errors[1]}{perf}")
    for graph in graphs:
        graph.reset()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true", help="run only scheduling arithmetic")
    parser.add_argument("--quick", action="store_true", help="use bs=1,7,14,42")
    parser.add_argument("--repeats", type=int, default=30, help="graph replays per timing round, 0 to skip timing")
    opts = parser.parse_args()
    if opts.repeats < 0:
        parser.error("--repeats must be nonnegative")
    check_split_arithmetic()
    if opts.cpu_only:
        return

    import torch
    import vllm._custom_ops  # Register the Core packed-cache writer.
    from flash_mla import flash_mla_interface as native
    from hcu_adapter.kernels.mla_native_plan_triton import prepare_native_plan, qualify_native_plan

    assert torch.version.hip and torch.cuda.device_count() == 1, "Expose one ROCm device"
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    assert props.gcnArchName.split(":")[0] == "gfx938" and props.multi_processor_count == 64
    torch.cuda.set_per_process_memory_fraction(ALLOCATOR_CAP_BYTES / props.total_memory, device)
    free_before, _ = torch.cuda.mem_get_info(device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(101)
    max_observed = 0
    with torch.inference_mode():
        assert qualify_native_plan(device), "native H64 metadata preflight failed"
        caches = (packed_cache(torch, SWA_SLOTS, 64), packed_cache(torch, EXTRA_SLOTS, 32))
        for width in (2048, 512):
            for rows in REQUIRED_ROWS if opts.quick else CAPTURE_ROWS:
                run_case(torch, native, prepare_native_plan, rows, width, caches, opts.repeats)
                torch.cuda.synchronize(device)
                free_now, _ = torch.cuda.mem_get_info(device)
                allocated = torch.cuda.max_memory_allocated(device)
                reserved = torch.cuda.max_memory_reserved(device)
                observed = max(0, free_before - free_now)
                max_observed = max(max_observed, observed)
                assert max(allocated, reserved, observed) < LIMIT_BYTES, (
                    f"3 GB limit exceeded (allocated={allocated}, reserved={reserved}, device_delta={observed})"
                )
        print(f"Peak allocated={allocated:,} B, peak reserved={reserved:,} B, "
              f"max sampled device delta={max_observed:,} B, limit={LIMIT_BYTES:,} B")


if __name__ == "__main__":
    main()
