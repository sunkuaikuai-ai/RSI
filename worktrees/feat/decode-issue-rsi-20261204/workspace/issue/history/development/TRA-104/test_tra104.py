#!/usr/bin/env python3
"""Single-HCU qualification for TRA-104. Uses synthetic data and no serving process."""
from __future__ import annotations

import argparse
from dataclasses import replace
import os
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import torch

FLAG = "HCU_DSV41_DECODE_LIGHTOP_TOPK"
BACKEND = "SGL_USE_LIGHTOP_TOPK_BACKAND"
K = 512
BUCKETS = (6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96, 108, 120, 144,
           168, 192, 216, 240, 252)
PAGE = 64
MODEL_WIDTH = 262144
CONTEXT = 131072 + 1024


def check_topk(scores, lengths, ids, label, *, base=None):
    """Compare exact score ranks and enforce ID/ordering/padding contracts."""
    ids = ids.long()
    valid = ids >= 0
    n = scores.shape[1]
    logical = torch.arange(n, device=scores.device)
    mask = logical[None, :] < lengths.reshape(-1, 1)
    ranked = scores.masked_fill(~mask, -torch.inf).topk(min(n, K + 1), dim=1)
    expected = ranked.values[:, :K]
    if n < K:
        expected = torch.nn.functional.pad(expected, (0, K - n), value=-torch.inf)
    gathered = scores.gather(1, ids.clamp(0, n - 1)).masked_fill(~valid, -torch.inf)
    assert bool((valid | (ids == -1)).all()), label
    assert bool((~valid | (ids < lengths.reshape(-1, 1))).all()), label
    assert bool((~valid | (ids < n)).all()), label
    assert bool((~valid | (gathered > -torch.inf)).all()), label
    assert not bool((~valid[:, :-1] & valid[:, 1:]).any()), label
    ordered = ids.masked_fill(~valid, n).sort(dim=1).values
    assert not bool(((ordered[:, :-1] == ordered[:, 1:]) & (ordered[:, :-1] < n)).any()), label
    torch.testing.assert_close(gathered.sort(dim=1, descending=True).values, expected,
                               rtol=0, atol=0, msg=label)
    short = lengths.reshape(-1) <= K
    torch.testing.assert_close(ids[short], ordered[short].masked_fill(ordered[short] == n, -1),
                               rtol=0, atol=0, msg=label)
    torch.testing.assert_close(gathered[~short], expected[~short], rtol=0, atol=0, msg=label)
    if base is not None:
        # Torch and native may choose different IDs tied at the Kth score.
        # For all other rows the selected ID set must be identical.
        certain = torch.ones_like(short)
        if n > K:
            certain = (ranked.values[:, K] != expected[:, -1]) | (expected[:, -1] == -torch.inf)
        torch.testing.assert_close(ids[certain].sort(dim=1).values,
                                   base.long()[certain].sort(dim=1).values,
                                   rtol=0, atol=0, msg=label)


def capture(run):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()
    return graph


def bench_pair(base, candidate, iterations, repeats, label):
    def time(run):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(iterations):
            run()
        end.record()
        end.synchronize()
        return begin.elapsed_time(end) * 1000 / iterations

    samples = ([], [])
    runs = (base, candidate)
    for i in range(repeats):
        for arm in (i % 2, 1 - i % 2):
            samples[arm].append(time(runs[arm]))
    a, b = map(median, samples)
    print(f"{label} (us) base={a:.2f} candidate={b:.2f} delta={b-a:+.2f}"
          f" base_samples={samples[0]} candidate_samples={samples[1]}", flush=True)


def topk_case(rows, width, strided_out, args):
    from hcu_adapter.kernels import indexer_topk_lightop as kernel
    from hcu_vllm_das.v41_indexer import _select

    # The score view has a larger pitch and live-tail poison. The shuffled
    # physical table catches accidental publication of mapped slots.
    scores = torch.randn((rows, ((width + 255) // 256 + 1) * 256),
                         device="cuda")[:, :width]
    initial = (0, 1, 63, 511, 512, 513, 4097, width)
    updated = (width, 0, 512, 513, 65, width - 1, 1, 4095)
    lengths = torch.empty(rows, dtype=torch.int32, device="cuda")
    starts = torch.zeros_like(lengths)
    pages = torch.randperm((width + PAGE - 1) // PAGE, device="cuda").int()
    table = pages.expand(rows, -1).contiguous()
    output_width = K + 7 if strided_out else K
    base_backing = torch.full((rows, output_width), -123, device="cuda", dtype=torch.int32)
    cand_backing = base_backing.clone()
    base, candidate = base_backing[:, :K], cand_backing[:, :K]

    def update(pattern):
        lengths.copy_(torch.tensor(
            [max(0, min(width, pattern[r % len(pattern)])) for r in range(rows)],
            device="cuda", dtype=torch.int32))
        # Work from finite scores before poisoning the undefined tails.
        scores.uniform_(-1, 1)
        scores[::4, :min(width, 800)] = -0.0
        scores[::4, :min(width, 800):2] = 0.0
        scores[1::4, :min(width, 32)] = torch.inf
        scores[:, ::7] = -torch.inf
        scores.masked_fill_(torch.arange(width, device="cuda")[None, :] >= lengths[:, None],
                            torch.inf)

    def run_base():
        _select(scores, starts, lengths, base, None, 8, False, bounded=True)

    def run_candidate():
        assert kernel.select_decode_paged_top512(scores, starts, lengths, table, candidate)

    update(initial)
    run_base()
    run_candidate()
    check_topk(scores, lengths, base, "standalone base")
    check_topk(scores, lengths, candidate, "standalone eager", base=base)
    orig = torch.clone(candidate)
    base_graph = capture(run_base)
    cand_graph = capture(run_candidate)
    for pattern in (initial, updated):
        update(pattern)
        base_graph.replay()
        cand_graph.replay()
        check_topk(scores, lengths, candidate, f"TopK graph M={rows} W={width}", base=base)
    assert not torch.equal(orig, candidate), (rows, width)
    if strided_out:
        assert bool((cand_backing[:, K:] == -123).all()), (rows, width)

    if rows == 6 and width == MODEL_WIDTH:
        from lightop import op
        with patch.dict(os.environ, {BACKEND: "1"}):
            assert not kernel.select_decode_paged_top512(scores, starts, lengths, table, candidate)
        with patch.object(op, "topk_transform_512", None):
            assert not kernel.select_decode_paged_top512(scores, starts, lengths, table, candidate)
    if width == MODEL_WIDTH:
        bench_pair(base_graph.replay, cand_graph.replay, args.iterations, args.repeats,
                   f"TopK graph M={rows} W={width}")


def pack_cache(pages, page_records):
    # A page has a payload plane followed by a plane of packed UE8M0 words.
    backing = torch.empty((pages, page_records * 68), dtype=torch.uint8, device="cuda")
    backing[:, :page_records * 64].random_(0, 256)
    # Uniform scale bytes with a little per-record variation exercise both
    # common-exponent and general routes. All scales and scores are finite.
    scales = backing[:, page_records * 64:].view(torch.int32)
    scales.copy_(torch.randint(125, 128, scales.shape, device="cuda", dtype=torch.int32)
                 * 0x01010101)
    return backing.view(pages, page_records, 68)


def fp4_case(rows, ratio, bank_mode, args):
    from hcu_adapter.kernels import indexer_topk_lightop as kernel
    from hcu_vllm_das import fp4_indexer_lightop as reader
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata

    width = MODEL_WIDTH // ratio
    page_records = PAGE // ratio
    physical_pages = (width + page_records - 1) // page_records
    cache = pack_cache(physical_pages, page_records)
    lengths = torch.empty((rows, 1), device="cuda", dtype=torch.int32)
    order = torch.randperm(physical_pages, device="cuda").int()
    table = order.expand(rows, -1).contiguous()
    static = SimpleNamespace(seq_lens=lengths, block_table=table, requires_padding=False,
                             write_max_decode_len=6, decode_is_uniform=True, indices=None,
                             decode_lens=torch.full((rows // 6,), 6, dtype=torch.int32,
                                                    device="cuda"))
    meta = DeepseekV32IndexerMetadata(
        seq_lens=lengths.flatten(), max_seq_len=width,
        slot_mapping=torch.full((rows,), -1, dtype=torch.int64, device="cuda"),
        num_decodes=rows // 6, num_decode_tokens=rows,
        num_prefills=0, num_prefill_tokens=0, prefill=None, decode=static, block_table=table)
    context = SimpleNamespace(attn_metadata={"tra104": meta})
    query = reader.Fp4Query(
        torch.randint(0, 256, (rows, 32, 64), device="cuda", dtype=torch.uint8),
        torch.full((rows, 32), 0x7f7f7f7f, device="cuda", dtype=torch.int32),
        torch.empty((rows, 32, 128), device="cuda", dtype=torch.bfloat16))
    weights = torch.randn((rows, 32), device="cuda")
    hidden = torch.empty((rows, 1), device="cuda", dtype=torch.bfloat16)

    def make_layer():
        bank = None
        if bank_mode == "read":
            bank = torch.arange(0, 128, 2, dtype=torch.int32, device="cuda").repeat(rows, 1)
            bank[::6, 16:] = -1
        elif bank_mode == "write":
            bank = torch.empty((rows, 64), dtype=torch.int32, device="cuda")
        return SimpleNamespace(
            k_cache=SimpleNamespace(kv_cache=cache, prefix="tra104"),
            max_model_len=width, topk_tokens=K, candidate_block_size=8,
            candidate_blocks=bank, candidate_write=bank_mode == "write",
            topk_indices_buffer=torch.empty((rows, K), dtype=torch.int32, device="cuda"))

    layers = (make_layer(), make_layer())
    p = reader.load_providers()
    assert p.plan is not None, "need the Flash FP4 paged planner from LightOp"
    scores_seen = [None, None]
    active = 0

    def record_decode(*a, **kw):
        logits = p.decode(*a, **kw)
        scores_seen[active] = logits
        return logits

    calls = [0, 0]
    paged = kernel.select_decode_paged_top512

    def witness(*a):
        taken = paged(*a)
        calls[active] += taken
        return taken

    def update(endings, phase):
        lengths.copy_(torch.tensor(
            [max(0, endings[(r // 6) % len(endings)] - (5 - r % 6) // ratio)
             for r in range(rows)], device="cuda", dtype=torch.int32).unsqueeze(1))
        table.copy_(order.roll(17 * phase).expand_as(table))

    def run(arm):
        reader.execute(layers[arm], hidden, query, weights)

    def check(label):
        base, candidate = (layer.topk_indices_buffer for layer in layers)
        lens = lengths.flatten()
        assert all(s is not None for s in scores_seen), label
        check_topk(scores_seen[0], lens, base, label + " base")
        check_topk(scores_seen[1], lens, candidate, label + " candidate", base=base)
        if bank_mode == "write":
            torch.testing.assert_close(layers[0].candidate_blocks, layers[1].candidate_blocks,
                                       rtol=0, atol=0, msg=label)

    label = f"FP4 reader M={rows} ratio={ratio} bank={bank_mode}"
    live = CONTEXT // ratio
    update((live, live - 33), 0)
    recordings = replace(p, decode=record_decode)
    with (patch.object(reader, "get_forward_context", return_value=context),
          patch.object(reader, "providers", return_value=recordings),
          patch.object(kernel, "select_decode_paged_top512", side_effect=witness)):
        for active in range(2):
            with patch.dict(os.environ, {FLAG: str(active)}):
                run(active)
        assert calls == [0, 1], calls
        check(label + " eager")
        if rows == 6:
            from lightop import op
            with (patch.dict(os.environ, {FLAG: "1"}),
                  patch.object(op, "topk_transform_512", None)):
                run(1)
            assert calls == [0, 1], calls
            check(label + " fallback")
        graphs = []
        for active in range(2):
            with patch.dict(os.environ, {FLAG: str(active)}):
                graphs.append(capture(lambda: run(active)))
        assert calls == [0, 5], calls
        for phase, endings in enumerate(((live, live - 43), (0,), (513, 64, 512, live))):
            update(endings, phase)
            for graph in graphs:
                graph.replay()
            check(label + f" replay {phase}")
        assert calls == [0, 5], calls
        update((live, live - 33), 4)
        bench_pair(graphs[0].replay, graphs[1].replay,
                   args.iterations, args.repeats, label + " graph")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.iterations, args.repeats) < 1:
        parser.error("iterations and repeats must be positive")
    if torch.version.hip is None or torch.cuda.device_count() != 1:
        parser.error("expose one ROCm HCU to the container process")
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(":")[0] != "gfx938":
        parser.error(f"the baseline LightOp path is qualified for gfx938, got {props.gcnArchName}")
    if os.environ.get(BACKEND, "0") not in ("", "0"):
        parser.error(f"{BACKEND} must be 0 or unset before first use")
    torch.manual_seed(104)
    with torch.inference_mode():
        for rows in BUCKETS:
            topk_case(rows, MODEL_WIDTH, strided_out=rows == 12, args=args)
        for width in (63, 511, 512, 513, 131073):
            topk_case(12, width, strided_out=True, args=args)
        for rows, bank_mode in ((6, "none"), (12, "none"), (42, "write"), (48, "read"),
                                (72, "none"), (252, "none")):
            fp4_case(rows, 1, bank_mode, args)
        fp4_case(42, 2, "read", args)
    torch.cuda.synchronize()
    print("TRA-104 PASS", flush=True)


if __name__ == "__main__":
    main()
