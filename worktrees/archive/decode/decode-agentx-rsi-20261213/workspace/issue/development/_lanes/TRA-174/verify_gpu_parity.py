#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Real-GPU parity, kernel audit, zero-VRAM, and A/B/Bonus speedup benchmark for TRA-174.

Intended to run inside the 160 gfx938 container:
    python3 /nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-174/verify_gpu_parity.py \
        --json-out /tmp/tra174_gpu_report.json
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
import triton


LANE_DIR = Path(__file__).resolve().parent
LANE_MODULE_PATH = (
    LANE_DIR / "adapter-das" / "hcu_adapter" / "kernels" / "dsv41_grouped_int8_triton.py"
)

PARITY_M_VALUES = (128, 257, 512, 1024, 2048, 2049, 4096, 8192)
BENCH_M_VALUES = (128, 512, 1024, 2048, 4096, 8192)
DECODE_M_VALUES = (1, 8, 32, 48)
GROUPS = 8
RANK = 1024
WIDTH = 4096
NUM_LAYERS = 40

SCHEME_B_TILE_CANDIDATES = (
    # (bm, bn, bk, group_m, num_warps, num_stages)
    (128, 128, 128, 1, 8, 1),
    (128, 128, 128, 4, 8, 1),
    (128, 128, 128, 4, 8, 2),
    (128, 128, 64, 4, 8, 2),
    (128, 128, 64, 8, 8, 2),
    (128, 256, 64, 4, 8, 2),
    (256, 64, 64, 4, 8, 2),
    (256, 64, 128, 4, 8, 1),
    (128, 64, 128, 4, 8, 2),
    (64, 128, 128, 4, 8, 2),
)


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


@contextmanager
def _env_impl(mode: str | None):
    key = "HCU_DSV41_WOA_PREFILL_IMPL"
    prev = os.environ.get(key)
    if mode is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = mode
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prev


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


def _load_dynamic_quant_fn():
    """Return existing container WO-B per-token dynamic INT8 quantizer or exact fallback."""
    try:
        mod = importlib.import_module("hcu_adapter.bridges.vllm_input_quant_int8_lightop")
        fn = getattr(mod, "per_token_dynamic_quant_int8", None)
        if callable(fn):
            return fn, "hcu_adapter.bridges.vllm_input_quant_int8_lightop.per_token_dynamic_quant_int8"
    except Exception:
        pass
    try:
        from lightop.quant.int8 import per_token_quant_int8

        def _wrap(x2d):
            q = torch.empty_like(x2d, dtype=torch.int8)
            s = torch.empty((x2d.shape[0], 1), dtype=torch.float32, device=x2d.device)
            per_token_quant_int8(q, s, x2d)
            return q, s

        return _wrap, "lightop.quant.int8.per_token_quant_int8"
    except Exception:
        pass

    def _torch_ref(x2d):
        xf = x2d.float()
        absmax = xf.abs().amax(dim=-1, keepdim=True)
        scale = absmax / 127.0
        inv = torch.where(absmax == 0.0, torch.zeros_like(absmax), 127.0 / absmax)
        q = torch.round(xf * inv).clamp(-128.0, 127.0).to(torch.int8)
        return q, scale

    return _torch_ref, "torch_reference"


def _reference_quantized_grouped_mm(mod, x, weight, scale):
    """Ground-truth reference matching test_dsv41_pc_prefill.py exact dequantized INT32 dot."""
    rows = x.shape[0]
    quantize = mod._quantizer()
    if quantize is None:
        raise RuntimeError("Baseline _quantizer() unavailable")
    codes = torch.empty((rows * GROUPS, WIDTH), dtype=torch.int8, device=x.device)
    row_scales = torch.empty(rows * GROUPS, dtype=torch.float32, device=x.device)
    quantize[(rows * GROUPS,)](x, codes, row_scales, WIDTH, WIDTH, WIDTH, WIDTH, num_warps=8, num_stages=1)
    codes_g = codes.view(rows, GROUPS, WIDTH)
    scales_g = row_scales.view(rows, GROUPS)
    w_g = weight.view(GROUPS, RANK, WIDTH)
    ws_g = scale.view(GROUPS, RANK)
    out = x.new_empty((rows, GROUPS, RANK))
    for g in range(GROUPS):
        accum = torch.mm(codes_g[:, g].float(), w_g[g].float().t())
        out[:, g] = (accum * scales_g[:, g : g + 1] * ws_g[g : g + 1]).bfloat16()
    return out


def _compare_bf16(got: torch.Tensor, ref: torch.Tensor):
    got_f = got.float()
    ref_f = ref.float()
    diff = (got_f - ref_f).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    denom = ref_f.abs().clamp_min(1e-6)
    max_rel = float((diff / denom).max().item())
    cosine = float(
        F.cosine_similarity(got_f.reshape(1, -1), ref_f.reshape(1, -1), eps=1e-12).item()
    )
    bit_mismatch = int((got.view(torch.uint16) != ref.view(torch.uint16)).sum().item())
    allclose = bool(torch.allclose(got_f, ref_f, rtol=1e-2, atol=1e-2))
    return {
        "bit_mismatch": bit_mismatch,
        "total_elems": int(got.numel()),
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "max_rel": max_rel,
        "cosine": cosine,
        "allclose": allclose,
    }


def _scheme_a_stack_combine(mod, x, weight, scale):
    outs = mod._run_scheme_a_group_mms(x, weight, scale)
    if outs is None:
        return None
    return torch.stack(outs, dim=1).contiguous()


def _scheme_b_custom_tile(mod, x, weight, scale, tile):
    bm, bn, bk, group_m, num_warps, num_stages = tile
    rows = x.shape[0]
    codes, scales = mod._quantize_group_major(x)
    out = x.new_empty((rows, GROUPS, RANK))
    num_pid_m = triton.cdiv(rows, bm)
    num_pid_n = triton.cdiv(RANK, bn)
    mod._grouped_int8_prefill[(num_pid_m * num_pid_n, GROUPS)](
        codes, weight, scales, scale, out, rows,
        rows % bm == 0, GROUPS, RANK, WIDTH, bm, bn, bk, group_m,
        num_warps=num_warps, num_stages=num_stages, matrix_instr_nonkdim=16,
    )
    return out


def _wo_a_flops(rows: int) -> float:
    return 2.0 * float(rows) * float(GROUPS) * float(RANK) * float(WIDTH)


def _tops(rows: int, latency_ms: float) -> float:
    if latency_ms <= 0:
        return 0.0
    return _wo_a_flops(rows) / (latency_ms * 1e-3) / 1e12


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--use-installed", action="store_true", help="Test installed hcu_adapter")
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument("--json-out", "--out-json", dest="json_out", default="")
    args = parser.parse_args()

    props = _require_gfx938()
    mod = _load_module(args.use_installed)
    dyn_quant_fn, dyn_quant_source = _load_dynamic_quant_fn()
    try_scaled_mm = mod._scaled_mm_provider()

    print(f"[INFO] Device={props.name} arch={props.gcnArchName}")
    print(f"[INFO] Module={mod.__file__}")
    print(f"[INFO] try_scaled_mm={'available' if try_scaled_mm is not None else 'UNAVAILABLE'}")
    print(f"[INFO] dyn_quant_source={dyn_quant_source}")

    torch.manual_seed(20261214)
    weight = torch.randint(-64, 65, (GROUPS * RANK, WIDTH), dtype=torch.int8, device="cuda")
    w_scale = (torch.rand((GROUPS * RANK, 1), dtype=torch.float32, device="cuda") * 0.04) + 0.005

    # Warm up once before persistent VRAM baseline measurement so JIT/hipBLASLt handle caches settle.
    warm_x = torch.randn((128, GROUPS, WIDTH), dtype=torch.bfloat16, device="cuda") * 0.5
    with _env_impl("baseline"):
        _ = mod.try_grouped_projection(warm_x, weight, w_scale)
    with _env_impl("scheme_b"):
        _ = mod.try_grouped_projection(warm_x, weight, w_scale)
        _ = mod.try_grouped_projection_quantized(warm_x, weight, w_scale, impl="scheme_b")
    if try_scaled_mm is not None:
        with _env_impl("scheme_a"):
            _ = mod.try_grouped_projection(warm_x, weight, w_scale)
            _ = mod.try_grouped_projection_quantized(warm_x, weight, w_scale, impl="scheme_a")
    _ = dyn_quant_fn(warm_x.reshape(128, 8192)[:, :8192].contiguous())
    del warm_x
    gc.collect()
    torch.cuda.synchronize()
    steady_mem_base = torch.cuda.memory_allocated()

    all_ok = True
    parity_rows = []
    decode_rows = []
    kernel_audit = []
    bench_rows = []
    bonus_rows = []

    # 1. Decode non-regression guard check (M <= 48)
    for m in DECODE_M_VALUES:
        xd = torch.randn((m, GROUPS, WIDTH), dtype=torch.bfloat16, device="cuda") * 0.5
        out_d = mod.grouped_projection(xd, weight, w_scale)
        ref_d = _reference_quantized_grouped_mm(mod, xd, weight, w_scale)
        prefill_none = mod.try_grouped_projection(xd, weight, w_scale)
        stats_d = _compare_bf16(out_d, ref_d)
        ok_d = bool(prefill_none is None and stats_d["allclose"] and stats_d["cosine"] > 0.9999)
        all_ok = all_ok and ok_d
        decode_rows.append({"M": m, "try_prefill_is_none": prefill_none is None, **stats_d, "ok": ok_d})
        print(
            f"[DECODE] M={m:3d} try_prefill=None:{prefill_none is None} "
            f"max_abs={stats_d['max_abs']:.6f} cosine={stats_d['cosine']:.8f} -> {'PASS' if ok_d else 'FAIL'}"
        )
        del xd, out_d, ref_d

    # 2. Prefill strict parity across PARITY_M_VALUES + boundary zeros
    for m in PARITY_M_VALUES:
        x = torch.randn((m, GROUPS, WIDTH), dtype=torch.bfloat16, device="cuda") * 0.5
        # Inject exact all-zero token + negative/positive peak row to exercise floor/absmax edges.
        x[0].zero_()
        x[-1, 3, 17] = 12.5

        with _env_impl("baseline"):
            out_base = mod.try_grouped_projection(x, weight, w_scale)
        out_ref = _reference_quantized_grouped_mm(mod, x, weight, w_scale)
        base_vs_ref = _compare_bf16(out_base, out_ref)

        with _env_impl("scheme_b"):
            out_b = mod.try_grouped_projection(x, weight, w_scale)
        b_vs_base = _compare_bf16(out_b, out_base)
        b_vs_ref = _compare_bf16(out_b, out_ref)
        b_ok = bool(b_vs_base["allclose"] and b_vs_base["cosine"] > 0.99999)

        a_vs_base = None
        a_stack_vs_a = None
        out_a = None
        a_ok = True
        if try_scaled_mm is not None:
            with _env_impl("scheme_a"):
                out_a = mod.try_grouped_projection(x, weight, w_scale)
            a_vs_base = _compare_bf16(out_a, out_base)
            out_a_stack = _scheme_a_stack_combine(mod, x, weight, w_scale)
            a_stack_vs_a = _compare_bf16(out_a_stack, out_a) if out_a_stack is not None else None
            a_ok = bool(a_vs_base["allclose"] and a_vs_base["cosine"] > 0.9999)
            del out_a_stack

        # Bonus quantized output parity vs unfused dyn_quant_fn(out_base.view(m, 8192))
        q_ref, s_ref = dyn_quant_fn(out_base.view(m, 8192))
        q_b, s_b = mod.try_grouped_projection_quantized(x, weight, w_scale, impl="scheme_b")
        q_b_diff = int((q_b.int() - q_ref.int()).abs().max().item())
        s_b_diff = float((s_b - s_ref).abs().max().item())
        qb_ok = bool(q_b_diff <= 1 and s_b_diff <= 1e-4)

        qa_diff = None
        sa_diff = None
        qa_vs_a_q_diff = None
        qa_ok = True
        if try_scaled_mm is not None and out_a is not None:
            q_a_ref, _ = dyn_quant_fn(out_a.view(m, 8192))
            q_a, s_a = mod.try_grouped_projection_quantized(x, weight, w_scale, impl="scheme_a")
            qa_vs_a_q_diff = int((q_a.int() - q_a_ref.int()).abs().max().item())
            qa_diff = int((q_a.int() - q_ref.int()).abs().max().item())
            sa_diff = float((s_a - s_ref).abs().max().item())
            deq_a = (q_a.float() * s_a).reshape(1, -1)
            deq_ref = (q_ref.float() * s_ref).reshape(1, -1)
            qa_cos = float(F.cosine_similarity(deq_a, deq_ref, eps=1e-12).item())
            qa_ok = bool(qa_vs_a_q_diff <= 1 and qa_cos > 0.9995)
            del q_a, s_a, q_a_ref, deq_a, deq_ref, out_a

        row_ok = b_ok and a_ok and qb_ok and qa_ok
        all_ok = all_ok and row_ok
        parity_rows.append({
            "M": m,
            "baseline_vs_ref": base_vs_ref,
            "scheme_b_vs_baseline": b_vs_base,
            "scheme_b_vs_ref": b_vs_ref,
            "scheme_a_vs_baseline": a_vs_base,
            "scheme_a_stack_vs_interleave": a_stack_vs_a,
            "quant_b_max_q_diff": q_b_diff,
            "quant_b_max_s_diff": s_b_diff,
            "quant_a_vs_a_q_diff": qa_vs_a_q_diff,
            "quant_a_max_q_diff": qa_diff,
            "quant_a_max_s_diff": sa_diff,
            "ok": row_ok,
        })
        a_msg = (
            f"scheme_a max_abs={a_vs_base['max_abs']:.5f} cos={a_vs_base['cosine']:.7f}"
            if a_vs_base is not None
            else "scheme_a=N/A"
        )
        print(
            f"[PARITY] M={m:5d} scheme_b bit_err={b_vs_base['bit_mismatch']:5d} "
            f"max_abs={b_vs_base['max_abs']:.6f} cos={b_vs_base['cosine']:.7f} | "
            f"{a_msg} | quant_b_qdiff={q_b_diff} -> {'PASS' if row_ok else 'FAIL'}"
        )
        del x, out_base, out_ref, out_b, q_ref, s_ref, q_b, s_b

    # 3. Kernel dispatch profiler audit at M=4096
    x_audit = torch.randn((4096, GROUPS, WIDTH), dtype=torch.bfloat16, device="cuda") * 0.5
    for label, env_val, expected_substrings in (
        ("baseline", "baseline", ("_per_token_quant_int8", "_grouped_int8")),
        ("scheme_b", "scheme_b", ("_quant_group_major_int8", "_grouped_int8_prefill")),
        ("scheme_a", "scheme_a", ("_quant_group_major_int8", "Cijk", "_interleave_8_groups_bf16")),
    ):
        if label == "scheme_a" and try_scaled_mm is None:
            continue
        with _env_impl(env_val):
            evts = _profile_kernels(lambda: mod.try_grouped_projection(x_audit, weight, w_scale))
        keys = [k for k, _, _ in evts]
        hits = {sub: any(sub in k for k in keys) for sub in expected_substrings}
        # Confirm Scheme A does not silently fall back to _grouped_int8_prefill.
        no_unexpected_fb = True if label != "scheme_a" else not any("_grouped_int8_prefill" in k for k in keys)
        audit_ok = all(hits.values()) and no_unexpected_fb
        all_ok = all_ok and audit_ok
        kernel_audit.append({"mode": label, "hits": hits, "no_unexpected_fallback": no_unexpected_fb, "kernels": evts, "ok": audit_ok})
        print(f"[AUDIT] {label:8s} hits={hits} no_fb={no_unexpected_fb} kernels={keys} -> {'PASS' if audit_ok else 'FAIL'}")

    # Audit Bonus fused kernels
    for label in ("scheme_b", "scheme_a"):
        if label == "scheme_a" and try_scaled_mm is None:
            continue
        evts = _profile_kernels(lambda: mod.try_grouped_projection_quantized(x_audit, weight, w_scale, impl=label))
        keys = [k for k, _, _ in evts]
        expected = ("_interleave_quant_8_groups_int8",) if label == "scheme_a" else ("_quant_bf16_8192_int8",)
        hits = {sub: any(sub in k for k in keys) for sub in expected}
        audit_ok = all(hits.values())
        all_ok = all_ok and audit_ok
        kernel_audit.append({"mode": f"quantized_{label}", "hits": hits, "kernels": evts, "ok": audit_ok})
        print(f"[AUDIT] q_{label:6s} hits={hits} kernels={keys} -> {'PASS' if audit_ok else 'FAIL'}")
    del x_audit

    # 4. Same-arena performance benchmark across BENCH_M_VALUES (Scheme A untuned measured BEFORE tune=True)
    for m in BENCH_M_VALUES:
        x = torch.randn((m, GROUPS, WIDTH), dtype=torch.bfloat16, device="cuda") * 0.5
        with _env_impl("baseline"):
            base_ms = _bench_ms(lambda: mod.try_grouped_projection(x, weight, w_scale), args.warmup, args.iters)
        with _env_impl("scheme_b"):
            b_def_ms = _bench_ms(lambda: mod.try_grouped_projection(x, weight, w_scale), args.warmup, args.iters)

        # Sweep Scheme B static tiles safely (catch LDS OutOfResources / launch limits).
        tile_results = []
        best_b_tile = None
        best_b_ms = b_def_ms
        for tile in SCHEME_B_TILE_CANDIDATES:
            try:
                _ = _scheme_b_custom_tile(mod, x, weight, w_scale, tile)
                t_ms = _bench_ms(lambda t=tile: _scheme_b_custom_tile(mod, x, weight, w_scale, t), args.warmup, args.iters)
                tile_results.append({"tile": list(tile), "ms": t_ms, "step40_ms": t_ms * NUM_LAYERS, "tops": _tops(m, t_ms)})
                if t_ms < best_b_ms:
                    best_b_ms = t_ms
                    best_b_tile = list(tile)
            except Exception as exc:
                tile_results.append({"tile": list(tile), "error": f"{type(exc).__name__}: {exc}"})

        a_interleave_ms = None
        a_stack_ms = None
        if try_scaled_mm is not None:
            with _env_impl("scheme_a"):
                a_interleave_ms = _bench_ms(lambda: mod.try_grouped_projection(x, weight, w_scale), args.warmup, args.iters)
            a_stack_ms = _bench_ms(lambda: _scheme_a_stack_combine(mod, x, weight, w_scale), args.warmup, args.iters)

        # Bonus end-to-end (WO-A + WO-B pre-quant)
        with _env_impl("baseline"):
            bonus_base_ms = _bench_ms(
                lambda: dyn_quant_fn(mod.try_grouped_projection(x, weight, w_scale).view(m, 8192)),
                args.warmup,
                args.iters,
            )
        with _env_impl("scheme_b"):
            bonus_b_unfused_ms = _bench_ms(
                lambda: dyn_quant_fn(mod.try_grouped_projection(x, weight, w_scale).view(m, 8192)),
                args.warmup,
                args.iters,
            )
        bonus_b_fused_ms = _bench_ms(
            lambda: mod.try_grouped_projection_quantized(x, weight, w_scale, impl="scheme_b"),
            args.warmup,
            args.iters,
        )
        bonus_a_fused_ms = None
        if try_scaled_mm is not None:
            bonus_a_fused_ms = _bench_ms(
                lambda: mod.try_grouped_projection_quantized(x, weight, w_scale, impl="scheme_a"),
                args.warmup,
                args.iters,
            )

        brow = {
            "M": m,
            "baseline_ms": base_ms,
            "baseline_step40_ms": base_ms * NUM_LAYERS,
            "baseline_tops": _tops(m, base_ms),
            "scheme_b_default_ms": b_def_ms,
            "scheme_b_default_step40_ms": b_def_ms * NUM_LAYERS,
            "scheme_b_default_tops": _tops(m, b_def_ms),
            "scheme_b_best_ms": best_b_ms,
            "scheme_b_best_step40_ms": best_b_ms * NUM_LAYERS,
            "scheme_b_best_tops": _tops(m, best_b_ms),
            "scheme_b_best_tile": best_b_tile,
            "scheme_b_sweep": tile_results,
            "scheme_a_interleave_ms": a_interleave_ms,
            "scheme_a_interleave_step40_ms": None if a_interleave_ms is None else a_interleave_ms * NUM_LAYERS,
            "scheme_a_interleave_tops": None if a_interleave_ms is None else _tops(m, a_interleave_ms),
            "scheme_a_stack_ms": a_stack_ms,
            "scheme_a_stack_step40_ms": None if a_stack_ms is None else a_stack_ms * NUM_LAYERS,
        }
        bench_rows.append(brow)

        qrow = {
            "M": m,
            "baseline_plus_dyn_quant_step40_ms": bonus_base_ms * NUM_LAYERS,
            "scheme_b_plus_dyn_quant_step40_ms": bonus_b_unfused_ms * NUM_LAYERS,
            "scheme_b_fused_quant_step40_ms": bonus_b_fused_ms * NUM_LAYERS,
            "scheme_a_fused_quant_step40_ms": None if bonus_a_fused_ms is None else bonus_a_fused_ms * NUM_LAYERS,
        }
        bonus_rows.append(qrow)

        a_str = (
            f"A_triton={brow['scheme_a_interleave_step40_ms']:.2f}ms A_stack={brow['scheme_a_stack_step40_ms']:.2f}ms"
            if a_interleave_ms is not None
            else "A=N/A"
        )
        print(
            f"[BENCH40] M={m:4d} | base={brow['baseline_step40_ms']:.2f}ms ({brow['baseline_tops']:.1f}T) | "
            f"B_def={brow['scheme_b_default_step40_ms']:.2f}ms B_best={brow['scheme_b_best_step40_ms']:.2f}ms "
            f"({brow['scheme_b_best_tops']:.1f}T, tile={best_b_tile}) | {a_str}"
        )
        print(
            f"[BONUS40] M={m:4d} | base+dynQ={qrow['baseline_plus_dyn_quant_step40_ms']:.2f}ms | "
            f"B+dynQ={qrow['scheme_b_plus_dyn_quant_step40_ms']:.2f}ms | "
            f"B_fusedQ={qrow['scheme_b_fused_quant_step40_ms']:.2f}ms | "
            f"A_fusedQ={qrow['scheme_a_fused_quant_step40_ms']}"
        )
        del x

    # 5. Optional Scheme A try_scaled_mm(tune=True) check after untuned measurements
    if try_scaled_mm is not None:
        try:
            for row_idx, m in enumerate(BENCH_M_VALUES):
                x = torch.randn((m, GROUPS, WIDTH), dtype=torch.bfloat16, device="cuda") * 0.5
                a_t = torch.randint(-127, 128, (m, WIDTH), dtype=torch.int8, device="cuda")
                sa_t = torch.ones((m,), dtype=torch.float32, device="cuda")
                _ = try_scaled_mm(a_t, weight[:RANK], sa_t, w_scale[:RANK], tune=True)
                with _env_impl("scheme_a"):
                    a_tuned_ms = _bench_ms(lambda: mod.try_grouped_projection(x, weight, w_scale), args.warmup, args.iters)
                a_tuned_q_ms = _bench_ms(
                    lambda: mod.try_grouped_projection_quantized(x, weight, w_scale, impl="scheme_a"),
                    args.warmup,
                    args.iters,
                )
                bench_rows[row_idx]["scheme_a_tuned_interleave_ms"] = a_tuned_ms
                bench_rows[row_idx]["scheme_a_tuned_interleave_step40_ms"] = a_tuned_ms * NUM_LAYERS
                bonus_rows[row_idx]["scheme_a_tuned_fused_quant_step40_ms"] = a_tuned_q_ms * NUM_LAYERS
                print(
                    f"[A_TUNED] M={m:4d} | A_tuned={a_tuned_ms * NUM_LAYERS:.2f}ms/step | "
                    f"A_tuned_fusedQ={a_tuned_q_ms * NUM_LAYERS:.2f}ms/step"
                )
                del x, a_t, sa_t
        except TypeError as exc:
            print(f"[A_TUNED] skipped: {exc}")

    gc.collect()
    torch.cuda.synchronize()
    persistent_delta_bytes = int(torch.cuda.memory_allocated() - steady_mem_base)
    vram_ok = persistent_delta_bytes == 0
    all_ok = all_ok and vram_ok
    print(f"[VRAM] persistent_delta_bytes={persistent_delta_bytes} -> {'PASS' if vram_ok else 'FAIL'}")

    summary = {
        "ticket": "TRA-174",
        "device": props.name,
        "arch": props.gcnArchName,
        "module": mod.__file__,
        "persistent_delta_bytes": persistent_delta_bytes,
        "all_ok": all_ok,
        "decode_guard": decode_rows,
        "parity": parity_rows,
        "kernel_audit": kernel_audit,
        "benchmark_wo_a": bench_rows,
        "benchmark_wo_a_plus_wo_b_quant": bonus_rows,
    }
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[REPORT] wrote {out_path}")

    print(f"[TRA-174] OVERALL={'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
