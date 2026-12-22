#!/usr/bin/env python3
"""Single-card TRA-100 qualification. Run in the nmz10 Decode image."""
from __future__ import annotations

import argparse
from functools import wraps
import os
from statistics import median

import torch
from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (
    triton_scaled_mm as native_scaled_mm,
)

FLAG = "HCU_DSV41_DECODE_LIGHTOP_W8A8"
MODE = FLAG + "_BMM_MODE"
BUCKETS = (6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96, 108, 120,
           144, 168, 192, 216, 240, 252)
BOUNDARIES = (1, 5, 16, 17, 253, 256)
LAYERS = {
    "fused_wqa_wkv": (1792, 5120),
    "attention_wq_b": (32768, 1280),
    "indexer_wq_b": (4096, 1280),
    "wo_b": (5120, 8192),
    "shared_gate_up": (4608, 5120),
    "shared_down": (5120, 2304),
    "engram_wkv": (25600, 6144),
}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", nargs="+", choices=LAYERS, default=list(LAYERS))
    parser.add_argument("--rows", nargs="+", type=int, choices=BUCKETS + BOUNDARIES,
                        default=BUCKETS + BOUNDARIES)
    parser.add_argument("--modes", nargs="+", choices=("auto", "0", "1"),
                        default=("auto", "0", "1"))
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--max-bf16-ulp", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    if min(args.iters, args.samples) < 1:
        parser.error("--iters and --samples must be positive")
    return args


def install_bridge():
    from lightop import gemm_ops
    from hcu_adapter.bridges import vllm_scaled_mm
    from hcu_adapter.kernels import scaled_mm_lightop

    assert set(LAYERS.values()) == scaled_mm_lightop.DSV41_DECODE_W8A8_SHAPES
    assert BUCKETS == scaled_mm_lightop.DSV41_DECODE_W8A8_BUCKETS

    # Witness the public provider even when a numerical comparison alone could
    # pass via fallback. Do not keep tensors or mutate graph inputs here.
    witness = []
    vendor = gemm_ops.fused_bmm

    @wraps(vendor)
    def observed(*args, **kwargs):
        witness.append(kwargs["config"]["MODE"])
        return vendor(*args, **kwargs)

    gemm_ops.fused_bmm = observed
    try:
        if not vllm_scaled_mm.install():
            raise RuntimeError("start a fresh process with the Adapter scaled-MM bridge enabled")
    finally:
        gemm_ops.fused_bmm = vendor
    return torch.ops.vllm.int8_scaled_mm_func.default, witness


def capture(fn, stream):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = fn()
    return graph, output


def graph_us(graph, iters, samples):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(samples):
        start.record()
        for _ in range(iters):
            graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / iters)
    return median(times)


def check(actual, expected, max_ulp, label):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f"{label}: unexpected output metadata")
    # INT16 signed representations are monotonic within each BF16 sign.
    ai = actual.contiguous().view(torch.int16).int()
    ei = expected.contiguous().view(torch.int16).int()
    mismatch = actual != expected
    ulps = torch.where(mismatch, (ai - ei).abs(), 0)
    distance = int(ulps.max())
    count = int(mismatch.sum())
    if not bool(torch.isfinite(actual).all()) or distance > max_ulp:
        raise AssertionError(f"{label}: {count} mismatches, max BF16 ULP={distance}")
    return count, distance


def assert_calls(witness, expected):
    if witness != expected:
        raise AssertionError(f"provider calls={witness}, expected={expected}")
    witness.clear()


def codes_and_scale(m, k, device):
    from vllm import _custom_ops as ops

    x = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    x[0].zero_()
    codes, scale, azp = ops.scaled_int8_quant(x, None, None, symmetric=True)
    assert azp is None and scale.shape == (m, 1)
    return codes, scale


def sampled_int64_reference(a, b, sa, sb, output):
    # Probe independently of Triton and LightOp, including the zero-input row.
    n = b.shape[1]
    cols = torch.tensor(sorted({0, 1, n // 2, n - 2, n - 1}), device=b.device)
    lhs = a.cpu().to(torch.int64)
    rhs = b.index_select(1, cols).cpu().to(torch.int64)
    dot = (lhs @ rhs).float()
    expected = ((dot * sa.cpu()) * sb.index_select(0, cols).cpu().view(1, -1))
    check(output.index_select(1, cols).cpu(), expected.bfloat16(), 0, "native vs INT64")


def fallback_checks(op, witness, weight, weight_scale, stream):
    from hcu_adapter.kernels.scaled_mm_lightop import try_decode_w8a8

    os.environ[FLAG] = "1"
    os.environ[MODE] = "auto"
    k, n = weight.shape
    a, sa = codes_and_scale(6, k, weight.device)
    bias = torch.zeros(n, dtype=torch.bfloat16, device=weight.device)
    backing = torch.empty((7, k), device=a.device, dtype=a.dtype)
    shifted = backing[1:]
    shifted.copy_(a)

    def must_not_launch(*args, **kwargs):
        raise AssertionError("fallback case entered LightOp")

    for aa, aas, bbs in (
        (a[:0], sa[:0], weight_scale),
        (a, sa[:1], weight_scale),
        (a, sa, weight_scale[:1]),
        (shifted, sa, weight_scale),
    ):
        assert try_decode_w8a8(aa, weight, aas, bbs, bmm=must_not_launch) is None

    def fn():
        return op(a, weight, sa, weight_scale, torch.bfloat16, bias)

    expected = native_scaled_mm(a, weight, sa, weight_scale, torch.bfloat16, bias)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    graph, output = capture(fn, stream)
    graph.replay()
    check(output, expected, 0, "bias fallback")
    assert_calls(witness, [])


def verify_shape(args, name, m, weight, weight_scale, op, witness, stream, table):
    k, n = weight.shape
    a, sa = codes_and_scale(m, k, weight.device)
    next_a, next_sa = codes_and_scale(m, k, weight.device)
    sb = weight_scale.clone()
    next_sb = weight_scale * 0.75

    def run():
        return op(a, weight, sa, sb, torch.bfloat16, None)

    def reference():
        # The direct upstream Triton function is independent of Adapter policy.
        return native_scaled_mm(a, weight, sa, sb, torch.bfloat16, None)

    os.environ[FLAG] = "0"
    expected = reference()
    sampled_int64_reference(a, weight, sa, sb, expected)
    # Unique buffers for the alternate inputs are copied into the graph's fixed
    # addresses after capture. This exercises the live codes and both scales.
    old_a, old_sa = a.clone(), sa.clone()
    a.copy_(next_a)
    sa.copy_(next_sa)
    sb.copy_(next_sb)
    next_expected = reference()
    a.copy_(old_a)
    sa.copy_(old_sa)
    sb.copy_(weight_scale)
    if torch.equal(expected, next_expected):
        raise AssertionError("replay operands did not change the reference output")

    # Compile/warm native Triton on the capture stream via the raw reference.
    # This also avoids an eager startup of the Adapter's legacy C++ provider.
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        reference()
    base_graph, base_output = capture(run, stream)
    assert_calls(witness, [])
    base_graph.replay()
    check(base_output, expected, 0, f"{name}/{m}/switch-off graph")
    base_us = graph_us(base_graph, args.iters, args.samples)

    choices = args.modes if m in BUCKETS else ("auto",)
    results = []
    for mode in choices:
        os.environ[FLAG] = "1"
        os.environ[MODE] = mode
        if m not in BUCKETS:
            launched = []
        elif mode == "auto":
            launched = [int(((m + 15) // 16) * (n // 128) >= 64)]
        else:
            launched = [int(mode)]
        label = f"{name}/{m}/{mode}"
        # The first invocation of each mode may occur inside Graph capture.
        graph, output = capture(run, stream)
        assert_calls(witness, launched)
        os.environ[FLAG] = "0"
        graph.replay()
        mismatch, ulp = check(output, expected, args.max_bf16_ulp, label)
        a.copy_(next_a)
        sa.copy_(next_sa)
        sb.copy_(next_sb)
        graph.replay()
        changed_mismatch, changed_ulp = check(output, next_expected, args.max_bf16_ulp,
                                              label + "/changed-input replay")
        assert_calls(witness, [])
        if launched:
            os.environ[FLAG] = "1"
            eager = run()
            check(eager, next_expected, args.max_bf16_ulp, label + "/eager")
            assert_calls(witness, launched)
        tested_us = graph_us(graph, args.iters, args.samples)
        route = f"bmm{launched[0]}" if launched else "fallback"
        print(f"{name},{m},{n},{k},{mode},{route},{base_us:.3f},{tested_us:.3f},"
              f"{base_us / tested_us:.4f},{mismatch},{changed_mismatch},"
              f"{max(ulp, changed_ulp)},{table}", flush=True)
        a.copy_(old_a)
        sa.copy_(old_sa)
        sb.copy_(weight_scale)
        if launched:
            results.append((tested_us, launched[0]))
    if results:
        best_us, best_mode = min(results)
        print(f"# fastest {name} M={m}: mode={best_mode} graph_us={best_us:.3f}", flush=True)


@torch.inference_mode()
def main():
    args = arguments()
    if torch.cuda.device_count() != 1 or not torch.version.hip:
        raise RuntimeError("expose one HIP device with HIP_VISIBLE_DEVICES in the Decode container")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    if props.gcnArchName.partition(":")[0] != "gfx938":
        raise RuntimeError(f"expected gfx938, got {props.gcnArchName}")
    torch.manual_seed(100)
    print(f"# device={props.name} arch={props.gcnArchName} CUs={props.multi_processor_count}")
    op, witness = install_bridge()
    stream = torch.cuda.Stream(device=device)
    try:
        from lightop.tuning import scaled_w8a8_solution
    except ImportError:
        scaled_w8a8_solution = None
    print("layer,m,n,k,policy,route,native_graph_us,test_graph_us,speedup,"
          "mismatches,changed_mismatches,max_bf16_ulp,lightop_table", flush=True)
    for name in args.layers:
        n, k = LAYERS[name]
        weight = torch.randint(-128, 128, (n, k), device=device, dtype=torch.int8).t()
        weight_scale = torch.rand((n, 1), device=device, dtype=torch.float32) * 0.025 + 0.001
        for m in args.rows:
            if scaled_w8a8_solution is None:
                table = "unavailable"
            else:
                entry = scaled_w8a8_solution(m, n, k, device)
                table = "miss" if entry is None else f"{entry[0]}:{entry[1]}"
            verify_shape(args, name, m, weight, weight_scale, op, witness, stream, table)
        fallback_checks(op, witness, weight, weight_scale, stream)
    print("PASS: all requested INT8 cases, switch-off and changed-input Graph replay")


if __name__ == "__main__":
    main()
