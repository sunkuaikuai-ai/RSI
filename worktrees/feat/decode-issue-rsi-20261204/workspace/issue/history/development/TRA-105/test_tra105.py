#!/usr/bin/env python3
"""Single-card HIP differential and CUDA Graph microbenchmark for TRA-105."""
import argparse
import gc
import json
import os
from pathlib import Path
from statistics import median

import torch


BUCKETS = (6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96, 108, 120,
           144, 168, 192, 216, 240, 252)
DEFAULT_ROWS = (6, 12, 24, 42, 96, 252)
LIMIT_BYTES = 3_000_000_000
DEVICE = "cuda:0"
BF16 = torch.bfloat16


def errors(base, candidate):
    if base.shape != candidate.shape or base.dtype != candidate.dtype:
        raise AssertionError("output metadata differs")
    a, b = base.float(), candidate.float()
    diff = (a - b).abs()
    # Report near-zero comparisons with a fixed denominator floor.
    return {
        "max_abs": diff.max().item() if diff.numel() else 0.0,
        "max_rel": (diff / a.abs().clamp_min(1e-12)).max().item() if diff.numel() else 0.0,
        "exact": torch.equal(base.contiguous().view(torch.uint8),
                             candidate.contiguous().view(torch.uint8)),
    }


def compare(left, right):
    return {name: errors(left[name], right[name]) for name in left}


def graph(fn):
    stream = torch.cuda.Stream()
    current = torch.cuda.current_stream()
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    current.wait_stream(stream)
    torch.cuda.synchronize()
    captured = torch.cuda.CUDAGraph()
    with torch.cuda.graph(captured, stream=stream):
        value = fn()
    current.wait_stream(stream)
    captured.replay()
    return captured, value


def timings(base, candidate, iters, samples):
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    values = [[], []]
    for sample in range(samples):
        for arm in (sample % 2, 1 - sample % 2):
            run = (base, candidate)[arm]
            starts[arm].record()
            for _ in range(iters):
                run()
            ends[arm].record()
            ends[arm].synchronize()
            values[arm].append(starts[arm].elapsed_time(ends[arm]) * 1000 / iters)
    return {name: {"median_us": median(data), "samples_us": data}
            for name, data in zip(("base", "candidate"), values)}


def exercise(base, candidate, change, read, args, *, required=True):
    base_graph, base_output = graph(base)
    candidate_graph, candidate_output = graph(candidate)
    comparisons = {}
    for variant in (0, 1):
        change(variant)
        eager_base = read(base())
        eager_candidate = read(candidate())
        base_graph.replay()
        candidate_graph.replay()
        current_base = read(base_output)
        current_candidate = read(candidate_output)
        comparisons[str(variant)] = {
            "eager_ab": compare(eager_base, eager_candidate),
            "replay_ab": compare(current_base, current_candidate),
            "base_self": compare(eager_base, current_base),
            "candidate_self": compare(eager_candidate, current_candidate),
        }
    # Measure the nominal routing fixture. The second fixture stresses replay
    # with changed metadata and deliberately skewed expert occupancy.
    change(0)
    graph_us = timings(base_graph.replay, candidate_graph.replay, args.iters, args.samples)
    eager_us = timings(base, candidate, args.iters, args.samples)
    exact = all(m["exact"] for variant in comparisons.values()
                for label, tensors in variant.items()
                if required or label.endswith("_self")
                for m in tensors.values())
    return {"status": "pass" if exact else "diff", "comparisons": comparisons,
            "graph": graph_us, "eager": eager_us}


def random(shape):
    return torch.empty(shape, device=DEVICE, dtype=BF16).normal_()


def qs(pair):
    return dict(codes=pair[0], scales=pair[1])


def swiglu_masked(m, args, *, experts, topk):
    from lightop import fuse_silu_mul_clamp_quant_ep
    from hcu_vllm_das.moe.clamped_int8_triton import clamped_int8_2304
    from hcu_vllm_das.moe.ct_w4a8_hints import expected_m
    from hcu_vllm_das.moe.ct_w4a8_runtime import decode_lightop_activation_hint

    cap = args.capacity
    padded = random((experts, cap, 4608))
    padded.mul_(8)
    padded[0, :1].zero_()
    rows = torch.arange(cap, device=DEVICE)
    counts = torch.zeros(experts, device=DEVICE, dtype=torch.int32)
    hint = decode_lightop_activation_hint(m, topk, experts, cap)
    # The default LL policy rounds the mean expert load up to 16. The
    # override can reproduce a separate launch whose exact hint is known.
    base_hint = args.base_hint or expected_m(m, 8, topk, experts * 8, cap)
    base_q = torch.empty((experts, cap, 2304), device=DEVICE, dtype=torch.int8)
    candidate_q = torch.empty_like(base_q)

    def change(variant):
        if variant:
            padded[0, min(m, cap) - 1].neg_()
        values = [hint + i % 3 - 1 if i % 5 else 0 for i in range(experts)]
        values[0] = min(cap, max(1, 2 * hint)) if not variant else cap
        if variant:
            values[1], values[-1] = 0, min(cap, m + hint)
        counts.copy_(torch.tensor(values, device=DEVICE, dtype=torch.int32))

    def base():
        return clamped_int8_2304(padded, counts, masked=True,
                                 expected_m=base_hint, output=base_q)

    def candidate():
        return fuse_silu_mul_clamp_quant_ep(padded, 10., counts, hint, output=candidate_q)

    def read(value):
        live = rows[None, :] < counts[:, None]
        return qs(tuple(part[live] for part in value))

    change(0)
    result = exercise(base, candidate, change, read, args)
    return dict(result, base_hint=base_hint, candidate_hint=hint, cap=cap)


def swiglu_grouped(m, args):
    from lightop import fuse_silu_mul_clamp_quant
    from hcu_vllm_das.moe.clamped_int8_triton import clamped_int8_2304

    capacity = 4096
    x = random((capacity, 4608))
    ids = torch.arange(capacity, device=DEVICE, dtype=torch.int32) // 256
    indices = torch.empty_like(ids)
    row = torch.arange(capacity, device=DEVICE) % 256

    def change(variant):
        indices.copy_(torch.where(row < min(m + variant, 256), ids, -1))
        x[0].zero_()

    def read(value):
        return qs(tuple(part[indices >= 0] for part in value))

    change(0)
    return exercise(lambda: clamped_int8_2304(x, indices, masked=False),
                    lambda: fuse_silu_mul_clamp_quant(x, 10.), change, read, args)


def swiglu_shared(m, args):
    from lightop import fuse_silu_mul_clamp_quant
    from vllm import _custom_ops as ops

    x = random((m, 4608))

    def change(variant):
        x[0].zero_()
        x[-1].fill_(-7 if variant else 7)

    def unfused():
        y = torch.empty((m, 2304), device=DEVICE, dtype=BF16)
        torch.ops._C.silu_and_mul_with_clamp(y, x, 10., 1., 0.)
        q, s, _ = ops.scaled_int8_quant(y, symmetric=True)
        return q, s

    change(0)
    return exercise(lambda: fuse_silu_mul_clamp_quant(x, 10.), unfused,
                    change, qs, args, required=False)


def angle_table(m):
    angle = torch.randn((2 * m + 8, 32), device=DEVICE)
    return torch.cat((angle.cos(), angle.sin()), dim=1)


def q_rope(m, args, *, block_size):
    from hcu_vllm_das.qkv_split import _native_ops, _split_qkv

    fused, _ = _native_ops()
    q, kv = random((m, 64, 512)), random((m, 512))
    cos_sin = angle_table(m)
    order = torch.arange(m, device=DEVICE)
    positions, slots = order.clone(), order.clone()
    pages = (2 * m + block_size - 1) // block_size
    pitch = block_size * 584 + 128
    backing = torch.empty((2, pages, pitch), device=DEVICE, dtype=torch.uint8)
    caches = backing[..., :block_size * 584]

    def change(variant):
        positions.copy_(order * 2 + variant)
        slots.copy_(torch.where(order % 3 == variant, -1, order * 2 + variant))
        q[0].fill_(-0.0 if variant else 0.0)
        kv[1].fill_(1 if variant else -1)

    def base():
        backing[0].fill_(17)
        out = _split_qkv(q, kv, caches[0].view(pages, block_size, 584),
                         slots, positions, cos_sin)
        return out, backing[0]

    def candidate():
        backing[1].fill_(17)
        out = fused(q, kv, caches[1], slots, positions, cos_sin, 64,
                    1e-6, block_size, False, False, True, False)
        return out, backing[1]

    # Cache buffers are persistent and overwritten with the same values by
    # their own eager/replay arm. Snapshot cache bytes to detect replay drift.
    def read(value):
        return dict(q=value[0], kv=value[1].clone())

    change(0)
    return exercise(base, candidate, change, read, args)


def inv_rope(m, args, *, heads):
    from hcu_adapter.kernels.mla_decode_io_triton import try_mask_copy
    from hcu_adapter.kernels.mla_decode_rope_triton import try_decode_hip_inverse
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_inverse_rope_rows_

    x = random((m, heads, 512))
    cos_sin = angle_table(m)
    order = torch.arange(m, device=DEVICE, dtype=torch.int32)
    positions = order.to(torch.int64 if heads == 64 else torch.int32)
    main = order.clone()
    extra = None if heads == 64 else order % 2

    def change(variant):
        positions.copy_(order * 2 + variant)
        main.copy_((order + variant) % 3 - 1)
        x[1].fill_(-0.0 if variant else 0.0)

    def masked():
        out = torch.empty_like(x)
        if not try_mask_copy(x, out, main, extra):
            raise AssertionError("existing DTK BF16 mask/copy refused")
        return out

    def base():
        out = masked()
        rocm_inverse_rope_rows_(out, positions, cos_sin, 64)
        return out

    def candidate():
        out = masked()
        if not try_decode_hip_inverse(out, positions, cos_sin, 64):
            raise AssertionError("HIP inverse RoPE was not admitted by verified route")
        return out

    change(0)
    return exercise(base, candidate, change, lambda y: dict(output=y), args)


def rms_int8(m, args):
    from hcu_adapter.kernels.rms_int8_cpp import module
    from lightop.rmsnorm import rms_norm_dynamic_per_token_quant_sglang

    x, weight = random((m, 5120)), random((5120,))
    eps = 1e-6
    exact = module().apply

    def change(variant):
        x[0].zero_()
        x[1].fill_(-1e-12 if variant else 1e-12)
        weight[0].fill_(2 if variant else 1)

    def candidate():
        norm = torch.empty_like(x)
        codes, scales = rms_norm_dynamic_per_token_quant_sglang(
            x, weight, eps, update_input=False, norm_output=norm)
        return norm, codes, scales

    def read(result):
        return dict(zip(("norm", "codes", "scales"), result))

    change(0)
    # This comparison is intentionally diagnostic. SGLang floors absmax; the
    # production exact path returns zero scale on an all-zero normalized row.
    a, b = exact(x, weight, eps), candidate()
    zero_scales = [a[2][0].item(), b[2][0].item()]
    if zero_scales[0] != 0 or zero_scales[1] <= 0:
        raise AssertionError(f"unexpected RMS zero-row scale convention: {zero_scales}")
    result = exercise(lambda: exact(x, weight, eps), candidate, change, read,
                      args, required=False)
    return dict(result, zero_row_scales=zero_scales, production_candidate=False)


def run(args):
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(":")[0] != "gfx938":
        raise RuntimeError(f"expected gfx938, got {props.gcnArchName}")
    print(json.dumps({"device": props.name, "arch": props.gcnArchName,
                      "cus": props.multi_processor_count, "torch": torch.__version__,
                      "hip": torch.version.hip}), flush=True)
    torch.manual_seed(105)
    inverse_env = "HCU_DSV41_TRA105_INV_ROPE_MAX_M"
    old_inverse = os.environ.get(inverse_env)
    os.environ[inverse_env] = "252"
    cases = (
        ("masked-verify", lambda m: swiglu_masked(m, args, experts=48, topk=6)),
        ("masked-draft", lambda m: swiglu_masked(m, args, experts=16, topk=3)),
        ("grouped-diagnostic", lambda m: swiglu_grouped(m, args)),
        ("shared-diagnostic", lambda m: swiglu_shared(m, args)),
        ("q-rope-32", lambda m: q_rope(m, args, block_size=32)),
        ("q-rope-64", lambda m: q_rope(m, args, block_size=64)),
        ("inv-rope-64", lambda m: inv_rope(m, args, heads=64)),
        ("inv-rope-128", lambda m: inv_rope(m, args, heads=128)),
        ("rms-diagnostic", lambda m: rms_int8(m, args)),
    )
    report = []
    try:
        for m in BUCKETS if args.all_buckets else DEFAULT_ROWS:
            for name, case in cases:
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                try:
                    result = case(m)
                except (AssertionError, AttributeError, ImportError, OSError, RuntimeError,
                        TypeError, ValueError) as exc:
                    result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
                torch.cuda.synchronize()
                result.update(case=name, m=m, allocated_bytes=torch.cuda.max_memory_allocated(),
                              reserved_bytes=torch.cuda.max_memory_reserved())
                print(json.dumps(result, allow_nan=False), flush=True)
                report.append(result)
    finally:
        if old_inverse is None:
            os.environ.pop(inverse_env, None)
        else:
            os.environ[inverse_env] = old_inverse
    thresholds = {}
    if args.all_buckets:
        for env, variants in (
                ("HCU_DSV41_TRA105_MOE_MAX_M", ("masked-verify", "masked-draft")),
                ("HCU_DSV41_TRA105_QKV_MAX_M", ("q-rope-32", "q-rope-64")),
                ("HCU_DSV41_TRA105_INV_ROPE_MAX_M", ("inv-rope-64", "inv-rope-128"))):
            thresholds[env] = 0
            for m in BUCKETS:
                selected = [r for r in report if r["m"] == m and r["case"] in variants]
                if not all(r["status"] == "pass" and r["reserved_bytes"] < LIMIT_BYTES
                           and r["graph"]["candidate"]["median_us"] < r["graph"]["base"]["median_us"]
                           for r in selected):
                    break
                thresholds[env] = m
        print(json.dumps({"single_card_contiguous_prefix_max_m": thresholds}), flush=True)
    if args.output:
        payload = {"cases": report, "single_card_contiguous_prefix_max_m": thresholds}
        Path(args.output).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return int(any(row["status"] != "pass" or row["reserved_bytes"] >= LIMIT_BYTES
                   for row in report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-buckets", action="store_true")
    parser.add_argument("--capacity", type=int, choices=(1024, 2048), default=2048)
    parser.add_argument("--base-hint", type=int, default=0,
                        help="override Base masked launch hint (0 uses DP8 scheduling policy)")
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--output", help="optional JSON report path")
    args = parser.parse_args()
    if min(args.iters, args.samples) <= 0 or not 0 <= args.base_hint <= args.capacity:
        parser.error("invalid timing counts or Base hint")
    if torch.version.hip is None or torch.cuda.device_count() != 1:
        parser.error("expose exactly one HIP device")
    with torch.inference_mode():
        return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
