#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""TRA-174_v5 gfx938 parity, allocation, kernel and timing checks.

Use --use-installed after integration. The default loads the lane Adapter.
--checkpoint-scales accepts a torch.save dictionary of FP32 channel vectors
named wo_a and wo_b from the same layer. Weights and activations are synthetic.
"""
from __future__ import annotations

import argparse
import hashlib
from unittest.mock import patch
import gc
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import torch


LANE_DIR = Path(__file__).resolve().parent
LANE_MODULE_PATH = (
    LANE_DIR / "adapter-das" / "hcu_adapter" / "kernels" / "dsv41_grouped_int8_triton.py"
)

DECODE_M_VALUES = (1, 8, 16, 17, 32, 33, 48)
SMALL_PREFILL_M_VALUES = (0, 49, 127, 128, 256, 257, 1024, 2047)
LARGE_PREFILL_M_VALUES = (2048, 2049, 4096, 8192)
GROUPS = 8
RANK = 1024
WIDTH = 4096


def _load_module(use_installed: bool):
    if use_installed:
        return importlib.import_module("hcu_adapter.kernels.dsv41_grouped_int8_triton")
    if not LANE_MODULE_PATH.is_file():
        raise FileNotFoundError(f"Lane module missing: {LANE_MODULE_PATH}")
    import hcu_adapter.kernels  # Ensure compiled C++ .so siblings remain resolvable.

    spec = importlib.util.spec_from_file_location(
        "hcu_adapter.kernels.dsv41_grouped_int8_triton", LANE_MODULE_PATH
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hcu_adapter.kernels.dsv41_grouped_int8_triton"] = mod
    spec.loader.exec_module(mod)
    setattr(hcu_adapter.kernels, "dsv41_grouped_int8_triton", mod)
    return mod


def _require_gfx938():
    if not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError("HIP/ROCm CUDA device is required for GPU verification")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = getattr(props, "gcnArchName", "").split(":", 1)[0]
    if arch != "gfx938":
        raise RuntimeError(f"Expected gfx938 device, got {props.gcnArchName!r}")
    return props


def _clear_cublas_workspaces():
    fn = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if callable(fn):
        fn()


def _profile_kernels(fn):
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as prof:
        fn()
        torch.cuda.synchronize()
    events = []
    for evt in prof.key_averages():
        dev_time = getattr(evt, "self_device_time_total", 0) or getattr(
            evt, "self_cuda_time_total", 0
        )
        if dev_time > 0 or getattr(evt, "device_type", None) == torch.profiler.DeviceType.CUDA:
            events.append((evt.key, int(evt.count), float(dev_time)))
    return events


def _bench_ms(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)) / float(iters)


def _weights(checkpoint_scales):
    scales = None
    if checkpoint_scales:
        scales = torch.load(checkpoint_scales, map_location='cpu', weights_only=True)

    def channel_scale(key, channels):
        if scales is None:
            return torch.rand((channels, 1), device='cuda', dtype=torch.float32) * 0.04 + 0.005
        value = scales[key]
        if (value.dtype != torch.float32 or value.shape not in ((channels,), (channels, 1))
                or not torch.isfinite(value).all() or (value <= 0).any()):
            raise ValueError(f'Invalid {key} channel scales for {channels} outputs')
        return value.reshape(channels, 1).contiguous().cuda()

    def weight(shape):
        w = torch.randint(-128, 128, shape, dtype=torch.int8, device='cuda')
        w[0, 0], w[0, 1] = -128, 127
        return w

    # CT transposes WO-B during load. WO-A retains its checkpoint layout.
    return (weight((GROUPS * RANK, WIDTH)), channel_scale('wo_a', 8192),
            weight((5120, 8192)).t(), channel_scale('wo_b', 5120))


def _input(m):
    x = torch.randn((m, GROUPS, WIDTH), dtype=torch.bfloat16, device='cuda') * 0.5
    if m >= 3:
        x[0].zero_()
        x[1].fill_(1e-12)
        x[2, :, :6] = torch.tensor([127, 0.5, 1.5, 2.5, -1.5, -2.5], device=x.device)
    return x


def _wo_b_quant(value):
    # Importing the consumer also registers int8_scaled_mm_func.
    from vllm.model_executor.kernels.linear.scaled_mm.triton import ops

    q, s, zp = ops.scaled_int8_quant(value.contiguous(), None, None, symmetric=True)
    if zp is not None:
        raise RuntimeError('Unexpected zero point for symmetric WO-B')
    return q, s


def _baseline(mod, x, weight, scale, cached=False):
    if cached:
        out = mod.try_grouped_projection(x, weight, scale)
        if out is None:
            raise RuntimeError(f'Cached reference unavailable at M={len(x)}')
    else:
        out = mod.grouped_projection(x, weight, scale)
    return _wo_b_quant(out.flatten(1))


def _fused(mod, x, weight, scale):
    result = mod.grouped_projection_quantized(x, weight, scale)
    if result is None:
        raise RuntimeError(f'Expected fused result at M={len(x)}')
    return result


def _mismatch_rows(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype or actual.device != expected.device:
        raise ValueError('Parity tensor shape, dtype or device mismatch')
    # Compare bytes, including signed zero. Reduce per token before copying to CPU.
    left = actual.contiguous().view(torch.uint8).reshape(len(actual), -1)
    right = expected.contiguous().view(torch.uint8).reshape(len(expected), -1)
    return int((left != right).any(dim=1).sum().item())


def _compare(got, ref, w_b, s_b, rows):
    q, s = got
    q_ref, s_ref = ref
    if (q.shape != (rows, 8192) or q.dtype != torch.int8 or not q.is_contiguous()
            or s.shape != (rows, 1) or s.dtype != torch.float32 or not s.is_contiguous()):
        raise ValueError('Invalid fused WO-B input layout')
    mm = torch.ops.vllm.int8_scaled_mm_func
    output = mm(q, w_b, s, s_b, torch.bfloat16, None)
    expected = mm(q_ref, w_b, s_ref, s_b, torch.bfloat16, None)
    if output.dtype != torch.bfloat16 or output.shape != (rows, w_b.shape[1]):
        raise ValueError('Invalid WO-B output layout')
    differences = {
        'codes': _mismatch_rows(q, q_ref),
        'scales': _mismatch_rows(s, s_ref),
        'wo_b': _mismatch_rows(output, expected),
    }
    finite = bool(torch.isfinite(s).all() and torch.isfinite(output).all())
    return {'mismatched_tokens': differences, 'finite': finite,
            'max_q_diff': int((q.short() - q_ref.short()).abs().max().item()),
            'max_s_diff': float((s - s_ref).abs().max().item()),
            'ok': finite and not any(differences.values())}


def _quant_edges(mod):
    from lightop.quant import per_token_quant_int8

    x = _input(3)
    codes = torch.empty((3, 8, 4096), device=x.device, dtype=torch.int8)
    scales = torch.empty((3, 8), device=x.device, dtype=torch.float32)
    mod._fast_in_quant_int8[(24,)](x, codes, scales, 4096, 4096, num_warps=4, num_stages=1)
    q_ref, s_ref = per_token_quant_int8(x.reshape(24, 4096))
    acc = torch.zeros((3, 8, 1024), device=x.device, dtype=torch.int32)
    acc[1].fill_(1)
    acc[2, 0, :6] = torch.tensor([254, 1, 3, 5, -3, -5], device=x.device)
    xs = torch.ones((3, 8), device=x.device, dtype=torch.float32)
    xs[1].fill_(1e-12)
    xs[2].fill_(0.5)
    ws = torch.ones((8192,), device=x.device, dtype=torch.float32)
    y = (acc.float() * xs[:, :, None]).bfloat16()
    q = torch.empty((3, 8192), device=x.device, dtype=torch.int8)
    s = torch.empty((3, 1), device=x.device, dtype=torch.float32)
    mod._grouped_int8_splitk_s2_quant[(3,)](
        acc, xs, ws, q, s, 3, 8, 1024, 1, num_warps=8, num_stages=1,
    )
    q_native, s_native = _wo_b_quant(y.flatten(1))
    checks = {
        'wo_a_codes': _mismatch_rows(codes, q_ref.reshape(3, 8, 4096)) == 0,
        'wo_a_scales': _mismatch_rows(scales, s_ref.reshape(3, 8)) == 0,
        'wo_b_codes': _mismatch_rows(q, q_native) == 0,
        'wo_b_scales': _mismatch_rows(s, s_native) == 0,
        'zero': s_native[0].item() == 0 and not bool(q_native[0].any()),
        'tiny': 0 < s_native[1].item() < 1e-10 / 127 and bool((q_native[1] == 127).all()),
        'ties': q_native[2, :6].tolist() == [127, 0, 2, 2, -2, -2],
    }
    return {**checks, 'ok': all(checks.values())}


def _parity(mod, weights, m):
    weight, scale, w_b, s_b = weights
    x = _input(m)
    got = _fused(mod, x, weight, scale)
    reports = []
    for cached in ((False, True) if m >= 2048 else (False,)):
        ref = _baseline(mod, x, weight, scale, cached)
        stats = _compare(got, ref, w_b, s_b, m)
        reports.append({'M': m, 'cached': cached, **stats})
    return reports


def _guard(mod, weights, m):
    weight, scale, w_b, s_b = weights
    x = _input(m)
    missed = mod.grouped_projection_quantized(x, weight, scale) is None
    report = {'M': m, 'returned_none': missed, 'ok': missed}
    if m == 2047:
        cold = _baseline(mod, x, weight, scale)
        cached = _baseline(mod, x, weight, scale, cached=True)
        report['fallback_parity'] = _compare(cached, cold, w_b, s_b, m)
        report['ok'] = missed and report['fallback_parity']['ok']
    return report


def _audit(mod, weights):
    from hcu_adapter.kernels import dsv41_int8_cpp as provider
    quant, gemm, scale = provider._native_ops()
    calls = []

    def tracked(codes, weight, acc, *args):
        calls.append((list(codes.shape), list(acc.shape), list(args)))
        return gemm(codes, weight, acc, *args)

    x = _input(4096)
    with patch.object(provider, '_native_ops', lambda: (quant, tracked, scale)):
        events = _profile_kernels(lambda: _fused(mod, x, *weights[:2]))
    names = ('_fast_in_quant_int8', '_grouped_int8_splitk_s2_quant')
    hits = {name: any(name in key for key, _, _ in events) for name in names}
    expected = [([4096, 8, 4096], [4096, 8, 1024], [8, 0, False, 0])]
    return {'M': 4096, 'hits': hits, 'kernels': events, 'gemm_calls': calls,
            'ok': all(hits.values()) and calls == expected}


def _benchmark(mod, weights, m, args):
    x = _input(m)
    base = _bench_ms(lambda: _baseline(mod, x, *weights[:2]), args.warmup, args.iters)
    fused = _bench_ms(lambda: _fused(mod, x, *weights[:2]), args.warmup, args.iters)
    with patch.object(mod, '_batched_prefill_quantized', lambda *args: None):
        v4 = _bench_ms(lambda: _fused(mod, x, *weights[:2]), args.warmup, args.iters)
    return {'M': m, 'baseline_plus_quant_ms': base, 'batched_fused_ms': fused,
            'v4_eight_mm_ms': v4, 'speedup_vs_v4': v4 / fused,
            'estimated_saved_40L_ms': (base - fused) * 40,
            'estimated_saved_20L_ms': (base - fused) * 20, 'speedup': base / fused}


def _snapshot():
    gc.collect()
    torch.cuda.synchronize()
    _clear_cublas_workspaces()
    torch.cuda.synchronize()
    return {'allocated': torch.cuda.memory_allocated(), 'reserved': torch.cuda.memory_reserved(),
            'device_free': torch.cuda.mem_get_info()[0]}


def _measure(fn):
    # Discard each return immediately, including warmup tuples. Keep only scalars.
    fn()
    before = _snapshot()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        fn()
    after = _snapshot()
    delta = after['allocated'] - before['allocated']
    return {'before_bytes': before, 'after_bytes': after,
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'persistent_delta_bytes': delta, 'ok': delta == 0}


def _measure_projection(mod, weights, m):
    x = _input(m)
    return {'M': m, **_measure(lambda: _fused(mod, x, *weights[:2]))}


def _allocation_control():
    def allocate():
        return (torch.empty((8192, 8192), dtype=torch.int8, device='cuda'),
                torch.empty((8192, 1), dtype=torch.float32, device='cuda'))

    result = _measure(allocate)
    result['expected_bytes'] = 8192 * (8192 + 4)
    peak_delta = result['peak_allocated_bytes'] - result['before_bytes']['allocated']
    result['ok'] = result['ok'] and peak_delta >= result['expected_bytes']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--use-installed', action='store_true')
    parser.add_argument('--checkpoint-scales')
    parser.add_argument('--warmup', type=int, default=15)
    parser.add_argument('--iters', type=int, default=60)
    parser.add_argument('--json-out', '--out-json', dest='json_out')
    args = parser.parse_args()
    if args.iters <= 0 or args.warmup < 0:
        parser.error('Require iters > 0 and warmup >= 0')
    if os.environ.get('HCU_DSV41_WOA_PREFILL_MIN_ROWS') not in (None, '', '2048'):
        parser.error('The boundary matrix requires the default threshold 2048')
    if os.environ.get('HCU_DSV41_WOA_SGLANG_INT8', '0').strip().lower() in ('1', 'on', 'true', 'yes'):
        parser.error('The explicit whole-projection override has priority over fused v5 in the Plugin')
    props = _require_gfx938()
    mod = _load_module(args.use_installed)
    from hcu_adapter.kernels import dsv41_int8_cpp as provider
    if provider._native_ops() is None:
        raise RuntimeError('The batched HIP extension is required for v5 measurements')
    if Path(mod.__file__).read_bytes() != LANE_MODULE_PATH.read_bytes():
        raise RuntimeError('Installed Adapter does not match the staged source')
    binary = Path(provider._packaged_library())
    torch.manual_seed(20261214)
    weights = _weights(args.checkpoint_scales)
    edges = _quant_edges(mod)
    control = _allocation_control()
    warmup = _parity(mod, weights, 8) + _parity(mod, weights, 2048)
    before = _snapshot()
    memory = [_measure_projection(mod, weights, m) for m in DECODE_M_VALUES + LARGE_PREFILL_M_VALUES]
    decode = [_parity(mod, weights, m)[0] for m in DECODE_M_VALUES]
    guards = [_guard(mod, weights, m) for m in SMALL_PREFILL_M_VALUES]
    prefill = [row for m in LARGE_PREFILL_M_VALUES for row in _parity(mod, weights, m)]
    audit = _audit(mod, weights)
    bench = [_benchmark(mod, weights, m, args) for m in LARGE_PREFILL_M_VALUES]
    after = _snapshot()
    delta = after['allocated'] - before['allocated']
    checks = [edges, control, audit, *warmup, *memory, *decode, *guards, *prefill]
    all_ok = delta == 0 and all(row['ok'] for row in checks)
    summary = {
        'ticket': 'TRA-174_v5', 'device': props.name, 'arch': props.gcnArchName,
        'hip_extension': str(binary), 'hip_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
        'module': mod.__file__, 'checkpoint_scales': args.checkpoint_scales,
        'wo_b_reference': 'vllm._custom_ops.scaled_int8_quant', 'quant_edges': edges,
        'allocation_control': control, 'projection_memory': memory, 'warmup_parity': warmup,
        'before_bytes': before, 'after_bytes': after, 'persistent_delta_bytes': delta,
        'decode_guard': decode, 'small_prefill_guard': guards,
        'large_prefill_parity': prefill, 'kernel_audit': audit,
        'benchmark': bench, 'all_ok': all_ok,
    }
    report = json.dumps(summary, indent=2) + '\n'
    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report, encoding='utf-8')
    print(report)
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
