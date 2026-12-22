#!/usr/bin/env python3
"""Check the LightOp FP4 Decode scorer in separate baseline and candidate processes."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path


@dataclass(frozen=True)
class Case:
    name: str
    requests: int
    rows: int
    width: int
    context: int
    ratio: int = 1
    heads: int = 32
    table_block: int = 64
    scheduled: bool = True
    pad_page: int = 0


CASES = (
    Case("m24_ratio1", 4, 6, 262144, 131072),
    Case("m30_ratio1", 5, 6, 262144, 131072, pad_page=16),
    Case("m24_ratio2", 4, 6, 131072, 131072, ratio=2),
    Case("m30_ratio2", 5, 6, 131072, 131072, ratio=2),
    Case("m24_no_row_groups", 24, 1, 8192, 4224),
    Case("paired_routes", 8, 6, 8192, 4224),
    Case("short_persistent", 4, 6, 256, 128),
    Case("h16_persistent", 4, 6, 8192, 4224, heads=16),
    Case("dense_grid", 4, 6, 256, 128, scheduled=False),
    Case("sparse_grid", 4, 1, 256, 128, table_block=8, scheduled=False),
)
PAGE_BYTES = 64 * 68
SENTINEL = -12345.0


def make_inputs(torch, case, phase):
    block = case.table_block
    batch = case.requests * case.rows
    gen = torch.Generator().manual_seed(113 + phase)
    max_live = (case.context + case.requests * 7 + case.rows) // case.ratio
    units = (max_live + block - 1) // block
    cols = (case.width + block - 1) // block
    entries = case.requests * units
    pages = (entries * block + 63) // 64
    physical = torch.randperm(entries, generator=gen).reshape(case.requests, units)
    raw_lengths = case.context + torch.arange(case.requests)[:, None] * 7
    raw_lengths = raw_lengths + torch.arange(case.rows) - phase * 65
    lens = (raw_lengths.clamp_min(0) // case.ratio).int()
    if case.name in ("short_persistent", "m24_no_row_groups"):
        lens[0, 0] = 0

    # Padded entries carry -1. Scoring may only read each row's live pages.
    table = torch.full((batch, cols), -1, dtype=torch.int32)
    required = (lens.reshape(-1, 1) + block - 1) // block
    physical = physical.repeat_interleave(case.rows, dim=0).int()
    table[:, :units] = torch.where(torch.arange(units) < required, physical, -1)
    lens = lens.flatten().contiguous()

    pool = torch.randint(0, 256, (pages, PAGE_BYTES + case.pad_page), dtype=torch.uint8,
                         generator=gen)
    scales = pool[:, 4096:PAGE_BYTES]
    scales.copy_(torch.randint(121, 129, scales.shape, dtype=torch.uint8, generator=gen))
    # Pages exercise equal-scale FP8, mixed-scale FP8 and BF16 fallback.
    scales[::3] = 124
    scales[2::3, 0::4] = 112
    scales[2::3, 1::4] = 135
    q = torch.randint(0, 256, (batch, 1, case.heads, 64), dtype=torch.uint8, generator=gen)
    scale = torch.randint(122, 129, (batch, 1, case.heads, 4), dtype=torch.uint8,
                          generator=gen).view(torch.int32).squeeze(-1)
    weights = torch.randn((batch, case.heads), generator=gen)
    return q, scale, pool, weights, lens, table


def unpack(torch, packed, scales):
    e2m1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6],
                        dtype=torch.float64)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    return torch.ldexp(e2m1[codes.long()], (scales.int() - 127).repeat_interleave(32, -1))


def reference(torch, data, case):
    q, scale, pool, weights, lens, table = data
    anchors = [(row, col) for row, end in enumerate(lens.tolist())
               for col in sorted({0, 15, 16, 63, 64, 255, 256, end - 2, end - 1})
               if 0 <= col < end]
    rows, cols = torch.tensor(anchors, dtype=torch.long).T
    slots = table[rows, cols // case.table_block].long() * case.table_block
    slots += cols % case.table_block
    assert (slots >= 0).all() and (slots < pool.shape[0] * 64).all()
    pages, offsets = slots // 64, slots % 64
    k_bytes = pool[pages[:, None], offsets[:, None] * 64 + torch.arange(64)]
    k_scale = pool[pages[:, None], 4096 + offsets[:, None] * 4 + torch.arange(4)]
    k = unpack(torch, k_bytes, k_scale)
    q_scale = scale[rows, 0].contiguous().view(torch.uint8).reshape(-1, case.heads, 4)
    products = unpack(torch, q[rows, 0], q_scale) * k[:, None, :]
    expected = (products.sum(-1).clamp_min(0) * weights[rows]).sum(-1)
    bound = (products.abs().sum(-1) * weights[rows].abs()).sum(-1)
    return rows, cols, expected, bound * (4 * (128 + case.heads) * 2.0**-24) + 1e-7


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_case(torch, case, cu_count, plan, decode):
    inputs = make_inputs(torch, case, 0)
    q, scale, pool_flat, weights, lens, table = gpu = tuple(t.cuda() for t in inputs)
    pool = pool_flat[:, :PAGE_BYTES].view(-1, 64, 1, 68)
    assert pool.stride(0) == PAGE_BYTES + case.pad_page

    def score():
        schedule = plan(lens, 64, cu_count, case.rows) if case.scheduled else None
        return decode(q, scale, pool, weights, lens, table, schedule, case.width,
                      case.table_block, None, case.rows)

    warmup_stream = torch.cuda.Stream()
    warmup_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup_stream):
        score()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = score()

    results = []
    for phase in (0, 1):
        if phase:
            inputs = make_inputs(torch, case, phase)
            for target, source in zip(gpu, inputs):
                target.copy_(source)
        eager = score()
        valid = torch.arange(case.width, device=lens.device) < lens[:, None]
        captured.fill_(SENTINEL)
        graph.replay()
        assert (captured[~valid] == SENTINEL).all(), (case.name, phase, "tail write")
        live = eager[valid].contiguous()
        # Compare FP32 bits, including signed zero.
        assert torch.equal(captured[valid].view(torch.int32), live.view(torch.int32)), (
            case.name, phase, "eager/graph mismatch")
        rows, cols, expected, bound = reference(torch, inputs, case)
        actual = eager[rows.cuda(), cols.cuda()].double().cpu()
        assert ((actual - expected).abs() <= bound).all(), (case.name, phase, "reference mismatch")
        results.append(dict(live_elements=live.numel(), anchors=len(rows),
                            sha256=hashlib.sha256(live.cpu().numpy().tobytes()).hexdigest()))
    assert results[0]["sha256"] != results[1]["sha256"], (case.name, "stale replay")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="check CPU fixture and reference only")
    parser.add_argument("--output", type=Path, help="write one run's device evidence to a new JSON file")
    parser.add_argument("--expect-sha256", help="expected loaded lightop.op SHA-256")
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("BASE", "CANDIDATE"))
    args = parser.parse_args()
    if args.compare:
        base, candidate = (json.loads(path.read_text()) for path in args.compare)
        assert base["device"] == candidate["device"], "use the same device and Torch/HIP build"
        assert base["probe_sha256"] == candidate["probe_sha256"], "different probe scripts"
        assert base["extension_sha256"] != candidate["extension_sha256"], "same native library"
        assert base["cases"] == candidate["cases"], "baseline/candidate live-logit mismatch"
        print("Baseline and candidate live logits match bitwise in all cases and replays.")
        return

    import torch

    torch.set_num_threads(1)
    if args.cpu:
        for case in CASES:
            for phase in (0, 1):
                rows, _, expected, bound = reference(torch, make_inputs(torch, case, phase), case)
                assert len(rows) > 0 and expected.isfinite().all() and (bound > 0).all()
        packed = torch.full((1, 64), 0xC3, dtype=torch.uint8)
        decoded = unpack(torch, packed, torch.full((1, 4), 128, dtype=torch.uint8))
        assert decoded.flatten().tolist() == [3.0, -4.0] * 64
        print(f"CPU fixture and reference checks passed for {len(CASES)} cases × 2 inputs.")
        return

    if args.output is None:
        parser.error("--output is required for device runs")
    if not torch.version.hip or not torch.cuda.is_available():
        parser.error("device runs require HIP PyTorch and a visible GPU")
    from lightop import op
    from lightop.attention.mqa import get_paged_mqa_logits_fp4_metadata, paged_mqa_logits_fp4

    props = torch.cuda.get_device_properties(0)
    assert props.gcnArchName.split(":")[0] == "gfx938", props
    assert props.multi_processor_count == 64, props
    native = Path(op.__file__).resolve()
    sha = sha_file(native)
    if args.expect_sha256:
        assert sha == args.expect_sha256, (native, sha)
    results = {
        "device": dict(name=props.name, arch=props.gcnArchName, cus=props.multi_processor_count,
                       torch=str(torch.__version__), hip=torch.version.hip),
        "extension": str(native),
        "extension_sha256": sha,
        "lightop_version": metadata.version("lightop"),
        "probe_sha256": sha_file(__file__),
        "cases": {},
    }
    for case in CASES:
        results["cases"][case.name] = check_case(
            torch, case, props.multi_processor_count,
            get_paged_mqa_logits_fp4_metadata, paged_mqa_logits_fp4)
        print(f"{case.name}: eager and both graph replays passed", flush=True)
    with args.output.open("x") as stream:
        json.dump(results, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
