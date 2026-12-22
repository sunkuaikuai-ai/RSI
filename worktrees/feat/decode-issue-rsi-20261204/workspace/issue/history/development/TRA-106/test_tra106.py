#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-device TRA-106 acceptance. Run in the patched gfx938 image."""
import argparse
import gc
import os
import statistics
from types import SimpleNamespace


BATCHES = (1, 7, 14, 42)
BUCKETS = (6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96, 108, 120,
           144, 168, 192, 216, 240, 252)
VOCAB, RANK, STEPS = 129280, 256, 5
DEVICE = "cuda:0"
MEMORY_LIMIT = 3_000_000_000


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = fn()
    return graph, output


def graph_time(graph, replays):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / replays


def compare(label, reference, candidate, change, replays, *, check=exact):
    torch.cuda.empty_cache()
    change(0)
    check(candidate(), reference())
    g_ref, ref = capture(reference)
    g_new, new = capture(candidate)
    for i in (1, 2, 3):
        change(i)
        expected = reference()
        g_ref.replay()
        g_new.replay()
        check(ref, expected)
        check(new, expected)
    base_us, new_us = [], []
    for i in range(4):
        order = ((g_ref, base_us), (g_new, new_us))
        for graph, samples in (order if i % 2 == 0 else reversed(order)):
            samples.append(graph_time(graph, replays))
    a, b = statistics.median(base_us), statistics.median(new_us)
    print(f"{label} parity=PASS replay_us_base={a:.2f} replay_us_candidate={b:.2f}",
          flush=True)


def dynamic_quant(x, smooth):
    q = torch.empty_like(x, dtype=torch.int8)
    scale = torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device)
    op.per_token_dynamic_quant_int8(q, x, scale, smooth, False, -1.0)
    return q, scale


def markov(replays):
    from hcu_vllm_das.dspark_greedy_admission import write_lightop_markov
    from hcu_vllm_das.dspark_greedy_pointwise import greedy
    from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (
        triton_scaled_mm,
    )

    w1 = torch.randn((VOCAB, RANK), dtype=torch.bfloat16, device=DEVICE)
    w2 = torch.randint(-127, 128, (VOCAB, RANK), dtype=torch.int8, device=DEVICE)
    wscale = torch.rand((VOCAB, 1), dtype=torch.float32, device=DEVICE) * 0.02 + 0.001
    smooth = torch.ones(RANK, dtype=torch.float32, device=DEVICE)

    def embed(ids):
        return torch.nn.functional.embedding(ids, w1)

    def ct_bias(x):
        q, scale = dynamic_quant(x, smooth)
        return triton_scaled_mm(q, w2.T, scale, wscale, torch.bfloat16)

    def run(batch, label, bias, write):
        base = torch.empty((batch, STEPS, VOCAB), dtype=torch.bfloat16, device=DEVICE)
        anchors = torch.empty(batch, dtype=torch.int32, device=DEVICE)
        ref_out = torch.empty((batch + 1, STEPS), dtype=torch.int64, device=DEVICE)
        opt_out = torch.empty_like(ref_out)

        def change(i):
            anchors.random_(0, VOCAB)
            base.normal_()
            ref_out.fill_(-11)
            opt_out.fill_(-11)
            if i == 1:
                # All -inf tie; next step still depends on the token selected.
                base[0, 0].fill_(-torch.inf)
            if i == 2:
                # NaNs at two different indices must choose the first one.
                base[0, 1, 17] = torch.nan
                base[0, 1, 4000] = torch.nan

        def baseline():
            prev = anchors
            for step in range(STEPS):
                prev = (base[:, step] + bias(embed(prev))).argmax(-1)
                ref_out[:batch, step].copy_(prev)
            return ref_out

        def candidate():
            write(base, anchors, opt_out[:batch])
            return opt_out

        compare(f"{label} bs={batch} V={VOCAB} steps={STEPS}", baseline, candidate,
                change, replays)

    for batch in BATCHES:
        run(batch, "markov_ct_int8_pointwise", ct_bias,
            lambda base, anchors, out: greedy(
                w1, w2.T, base, anchors, bias_fn=ct_bias, embed_fn=embed, out=out))

    # Integral operands make the exact GEMV oracle independent of reduction order.
    # The live BF16 route additionally qualifies the loaded checkpoint weights.
    w1.random_(-4, 5)
    bf16_w2 = w2.bfloat16()
    for batch in (1, 2, 3, 4):
        run(batch, "markov_bf16_lightop",
            lambda x: torch.nn.functional.linear(x, bf16_w2),
            lambda base, anchors, out: write_lightop_markov(
                base, anchors, bf16_w2, embed, out))


def make_engram_table(cpu_offload):
    from vllm.models.deepseek_v41.common.engram import ParallelEngramEmbedding
    from hcu_vllm_das.v41_engram_lightop import bind_tra106_engram

    # Exercise the actual Core lookup and the installed instance binding at
    # an EDP head-shard offset without constructing a distributed model.
    table = ParallelEngramEmbedding.__new__(ParallelEngramEmbedding)
    torch.nn.Module.__init__(table)
    table.dim, table.block_size, table.n_hash_cols = 256, 32, 24
    table.dp_size, table.head_start, table.part_n_hash_cols = 8, 9, 3
    table.vocab_start_idx, table.vocab_end_idx = 173, 8365
    table._num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    table.cpu_offload, table.dp_shared_memory, table.peer_rows = cpu_offload, False, 0
    table._shared_memory = table._packed = table._views = table._view_src = None
    n = table.vocab_end_idx - table.vocab_start_idx
    weights = torch.randn((n, 256), dtype=torch.float32, device=DEVICE).to(torch.float8_e4m3fn)
    scales = torch.randint(120, 132, (n, 8), dtype=torch.uint8, device=DEVICE)
    if cpu_offload:
        weights = weights.cpu().pin_memory()
        scales = scales.cpu().pin_memory()
    table.weight, table.weight_scale_inv = weights, scales
    native = table.lookup
    bind_tra106_engram(SimpleNamespace(embed_tokens=table,
                                       staged_rows=torch.empty(0, device=DEVICE)))
    assert table.lookup != native, "Engram LightOp instance binding missing"
    calls = []
    gather = table._hcu_tra106_gather

    def counted(*args):
        calls.append(1)
        return gather(*args)

    table._hcu_tra106_gather = counted
    return table, native, calls


def engram(replays, buckets):
    key = "HCU_DSV41_TRA106_ENGRAM"
    saved = os.environ.get(key)
    os.environ[key] = "1"
    try:
        for cpu in (False, True):
            table, native, calls = make_engram_table(cpu)
            for m in buckets:
                # DP8 fixture: three local heads out of 24 and a gapped
                # row stride like hashes[:, layer] from the target.
                ids = torch.empty((m * 8, 2, 24), dtype=torch.int32, device=DEVICE)[:, 1]
                base = torch.empty((m * 8, 3, 256), dtype=torch.bfloat16, device=DEVICE)
                new = torch.empty_like(base)

                def change(i):
                    ids.random_(0, table.vocab_end_idx + 200)
                    ids[0, 9:12] = -1 if i % 2 else table.vocab_start_idx
                    base.fill_(17)
                    new.fill_(19)

                def reference():
                    native(ids, base, background=cpu)
                    return base

                def candidate():
                    table.lookup(ids, new, background=cpu)
                    return new

                compare(f"engram_{'uva' if cpu else 'hbm'} M={m} EDP=8",
                        reference, candidate, change, replays)
                assert calls, "Engram lookup fell back for an admitted fixture"
                calls.clear()
                # Disabling the switch has to preserve the lookup output.
                os.environ[key] = "0"
                new.fill_(23)
                exact(candidate(), reference())
                assert not calls, "Engram lookup bypassed the off switch"
                os.environ[key] = "1"
    finally:
        if saved is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = saved


def engram_hash(replays, buckets):
    from lightop.engram import engram_hash_ids_hcu

    token_map = torch.arange(1024, dtype=torch.int64, device=DEVICE) // 2
    mult = torch.arange(1, 16, 2, dtype=torch.int64, device=DEVICE).view(2, 4)
    primes = torch.arange(251, 299, dtype=torch.int64, device=DEVICE).view(2, 3, 8)
    offsets = torch.arange(48, dtype=torch.int64, device=DEVICE).view(2, 24) * 512
    for m in buckets:
        block = 6
        ids = torch.empty(m, dtype=torch.int32, device=DEVICE)
        history = torch.empty((m // block, 3), dtype=torch.int32, device=DEVICE)
        positions = torch.empty_like(ids)
        live = torch.arange(m, device=DEVICE) < m - 2
        cols = torch.arange(3, 3 + block, device=DEVICE)

        def change(i):
            ids.random_(0, 1024)
            history.random_(0, 1024)
            positions.copy_((torch.arange(m, device=DEVICE) + i) % 11)

        def reference():
            joined = torch.cat((history, ids.view(-1, block)), dim=1)
            predecessors = torch.stack(
                [joined[:, cols - s].flatten() for s in range(4)], dim=1).long()
            predecessors = torch.where(live[:, None], predecessors, 0)
            rolling = torch.zeros((m, 2), dtype=torch.int64, device=DEVICE)
            values = []
            for s in range(4):
                valid = live & (positions >= s)
                x = torch.where(valid, token_map[predecessors[:, s]], 1)
                rolling = rolling ^ (x[:, None] * mult[:, s])
                if s:
                    values.append(rolling[:, :, None] % primes[:, s - 1])
            return torch.cat(values, dim=2) + offsets, predecessors

        def candidate():
            return engram_hash_ids_hcu(ids, positions, history, None, None, token_map,
                                       mult, primes, offsets, m - 2, 1, block=block)

        compare(f"engram_hash_fixed_block_diagnostic M={m}", reference, candidate,
                change, replays)


def quant_ref(x, *, floor, half_away=False):
    x = x.float()
    absmax = x.abs().amax(-1, keepdim=True).clamp_min(floor)
    inverse = torch.where(absmax == 0, 0.0, torch.full_like(absmax, 127.0) / absmax)
    values = x * inverse
    if half_away:
        values = values.sign() * (values.abs() + 0.5).floor()
    else:
        values = values.round()
    return values.clamp(-127, 127).to(torch.int8), absmax / 127.0


def check_quant(actual, expected):
    exact(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1], rtol=2e-7, atol=0)


def quant(replays, buckets):
    from lightop.quant.transforms import rope_per_token_quant, scale_per_token_quant_int8

    groups, head_dim, rope_dim = 8, 512, 64
    # Quarter-turn frequencies give exact FP32 rotations and exercise the
    # BF16 materialization boundary without transcendental rounding noise.
    freqs = torch.tensor([1, 1j, -1, -1j], dtype=torch.complex64, device=DEVICE)
    freqs = freqs[:, None].expand(4, rope_dim // 2).contiguous()
    head_count, rank = 64, 1024
    for m in buckets:
        x = torch.empty((m, 5120), dtype=torch.bfloat16, device=DEVICE)
        smooth = torch.ones(x.shape[1], dtype=torch.float32, device=DEVICE)

        def change_quant(i):
            x.uniform_(-32, 32)
            x[:, 0] = 127
            x[0].zero_()
            x[1, 1:7] = torch.tensor([0.5, 1.5, 2.5, -0.5, -1.5, -2.5],
                                     dtype=x.dtype, device=DEVICE)

        compare(f"existing_dynamic_quant M={m} K=5120",
                lambda: quant_ref(x, floor=0), lambda: dynamic_quant(x, smooth),
                change_quant, replays, check=check_quant)

        accum = torch.empty((m, groups, rank), dtype=torch.int32, device=DEVICE)
        sa = torch.full((m, groups, 1), 0.125, dtype=torch.float32, device=DEVICE)
        sb = torch.full((groups * rank, 1), 0.25, dtype=torch.float32, device=DEVICE)

        def change_accum(i):
            accum.random_(-2048, 2049)
            accum[:, 0, 0] = 4064
            sa[0].zero_()

        def scale_reference():
            bf = ((accum.float() * sa) * sb.view(1, groups, rank)).to(torch.bfloat16)
            return quant_ref(bf.flatten(1), floor=1e-10)

        def scale_candidate():
            out, q, s = scale_per_token_quant_int8(accum, sa, sb, materialize_output=False)
            assert out is None
            return q, s

        compare(f"scale_quant_diagnostic M={m} G={groups} R={rank}",
                scale_reference, scale_candidate, change_accum, replays, check=check_quant)

        rx = torch.empty((m, head_count, head_dim), dtype=torch.bfloat16, device=DEVICE)
        pos = torch.empty(m, dtype=torch.int32, device=DEVICE)

        def change_rope(i):
            rx.uniform_(-32, 32)
            rx[:, ::head_count // groups, 0] = 127
            rx[0].zero_()
            pos.copy_((torch.arange(m, device=DEVICE) + i) % 4)

        def rope_reference():
            tail = rx[..., -rope_dim:].float().reshape(m, head_count, rope_dim // 2, 2)
            freq = freqs.index_select(0, pos)[:, None, :].conj()
            rotated = (torch.view_as_complex(tail) * freq).resolve_conj()
            y = torch.cat((rx[..., :-rope_dim], torch.view_as_real(rotated).flatten(-2)
                           .to(rx.dtype)), dim=-1)
            return quant_ref(y.reshape(m, groups, -1), floor=1e-10, half_away=True)

        compare(f"rope_quant_diagnostic M={m} H={head_count} D={head_dim}",
                rope_reference,
                lambda: rope_per_token_quant(rx, freqs, pos, groups, rope_dim, True),
                change_rope, replays, check=check_quant)


def fill(replays, buckets):
    shape = (6, 16)
    try:
        op.fill_zeros(torch.ones(shape, dtype=torch.int32, device=DEVICE), *shape)
    except RuntimeError as error:
        if "not implemented for 'Int'" not in str(error):
            raise
    else:
        raise AssertionError("LightOp build has different INT32 fill support; recheck ABI")
    print("fill_zeros INT32 rejected as expected", flush=True)

    for m in buckets:
        shape = (m, 256)  # row width is a multiple of LightOp's vector length.
        base = torch.empty(shape, dtype=torch.float32, device=DEVICE)
        new = torch.empty_like(base)

        def change(i):
            base.fill_(i + 1)
            new.fill_(-i - 1)

        def reference():
            return base.zero_()

        def candidate():
            op.fill_zeros(new, *shape)
            return new

        compare(f"fill_zeros_float_diagnostic M={m}", reference, candidate, change, replays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", nargs="+",
                        choices=("markov", "engram", "hash", "quant", "fill"))
    parser.add_argument("--buckets", type=int, nargs="+", choices=BUCKETS, default=BUCKETS)
    parser.add_argument("--replays", type=int, default=20)
    args = parser.parse_args()
    if args.replays < 1:
        parser.error("--replays must be positive")

    global torch, op
    import torch
    if torch.cuda.device_count() != 1 or not torch.version.hip:
        raise SystemExit("Expose exactly one ROCm device using HIP_VISIBLE_DEVICES.")
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(":")[0] != "gfx938":
        raise SystemExit(f"gfx938 required, got {props.gcnArchName}.")
    from lightop import op

    torch.manual_seed(106)
    print(f"torch={torch.__version__} hip={torch.version.hip} lightop={op.__file__} "
          f"device={props.gcnArchName}", flush=True)
    sections = {"markov": lambda: markov(args.replays),
                "engram": lambda: engram(args.replays, args.buckets),
                "hash": lambda: engram_hash(args.replays, args.buckets),
                "quant": lambda: quant(args.replays, args.buckets),
                "fill": lambda: fill(args.replays, args.buckets)}
    with torch.inference_mode():
        for name in args.section or sections:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            sections[name]()
            torch.cuda.synchronize()
            used = torch.cuda.max_memory_allocated()
            reserved = torch.cuda.max_memory_reserved()
            print(f"{name} peak_allocated_bytes={used} peak_reserved_bytes={reserved}",
                  flush=True)
            if max(used, reserved) >= MEMORY_LIMIT:
                raise AssertionError(f"{name} reached the 3 GB budget")


if __name__ == "__main__":
    main()
