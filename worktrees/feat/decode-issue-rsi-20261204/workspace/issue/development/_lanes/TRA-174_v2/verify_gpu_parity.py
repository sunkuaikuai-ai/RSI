#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Real-GPU parity, kernel audit, zero-VRAM, and speedup verification for TRA-174 v2.

Tests razor-clean `grouped_projection_quantized` hot-swap:
  - Decode contract M in (1, 8, 32, 48): exact Decode Split-K preserved
  - Small Prefill M in (128, 257, 1024): returns None -> baseline grouped_projection
  - Large Prefill M in (2048, 4096, 8192): Scheme-A fused quant -> parity vs
    grouped_projection(x) + per_token_quant_int8(wo_b_in) + 40-layer speedup
  - Zero persistent GPU memory delta (clears hipBLAS workspaces before measurement)

Intended to run inside the 160 gfx938 container:
    python3 /nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-174_v2/verify_gpu_parity.py \
        --json-out /tmp/tra174_v2_gpu_report.json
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


LANE_DIR = Path(__file__).resolve().parent
LANE_MODULE_PATH = (
    LANE_DIR / "adapter-das" / "hcu_adapter" / "kernels" / "dsv41_grouped_int8_triton.py"
)

DECODE_M_VALUES = (1, 8, 32, 48)
SMALL_PREFILL_M_VALUES = (128, 257, 1024)
LARGE_PREFILL_M_VALUES = (2048, 4096, 8192)
GROUPS = 8
RANK = 1024
WIDTH = 4096
NUM_LAYERS = 40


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


def _load_per_token_quant():
    try:
        from lightop.quant import per_token_quant_int8

        return per_token_quant_int8, "lightop.quant.per_token_quant_int8"
    except Exception:
        def _torch_ref(x2d):
            xf = x2d.float()
            absmax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10)
            scale = absmax / 127.0
            q = torch.round(xf * (127.0 / absmax)).clamp(-128.0, 127.0).to(torch.int8)
            return q, scale

        return _torch_ref, "torch_reference"


@contextmanager
def _env_min_rows(value: str | None):
    key = "HCU_DSV41_WOA_PREFILL_MIN_ROWS"
    prev = os.environ.get(key)
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value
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


def _dequant_compare(zq: torch.Tensor, zs: torch.Tensor, q_ref: torch.Tensor, s_ref: torch.Tensor):
    got = (zq.float() * zs).reshape(-1)
    ref = (q_ref.float() * s_ref).reshape(-1)
    diff = (got - ref).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    cosine = float(F.cosine_similarity(got.unsqueeze(0), ref.unsqueeze(0), eps=1e-12).item())
    max_q_diff = int((zq.int() - q_ref.int()).abs().max().item())
    max_s_diff = float((zs - s_ref).abs().max().item())
    allclose = bool(torch.allclose(got, ref, rtol=2e-2, atol=2e-2))
    return {
        "max_q_diff": max_q_diff,
        "max_s_diff": max_s_diff,
        "dequant_max_abs": max_abs,
        "dequant_mean_abs": mean_abs,
        "dequant_cosine": cosine,
        "dequant_allclose": allclose,
    }


def _baseline_wo_a_plus_quant(mod, quant_fn, x, weight, w_scale):
    out_bf16 = mod.grouped_projection(x, weight, w_scale)
    wo_b_in = out_bf16.flatten(1)
    return quant_fn(wo_b_in)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--use-installed", action="store_true", help="Test installed hcu_adapter")
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument("--json-out", "--out-json", dest="json_out", default="")
    args = parser.parse_args()

    props = _require_gfx938()
    mod = _load_module(args.use_installed)
    quant_fn, quant_src = _load_per_token_quant()

    print(f"[INFO] Device={props.name} arch={props.gcnArchName}")
    print(f"[INFO] Module={mod.__file__}")
    print(f"[INFO] per_token_quant_int8 source={quant_src}")

    torch.manual_seed(20261214)
    weight = torch.randint(-64, 65, (GROUPS * RANK, WIDTH), dtype=torch.int8, device="cuda")
    w_scale = (torch.rand((GROUPS * RANK, 1), dtype=torch.float32, device="cuda") * 0.04) + 0.005

    # Warm up before steady-state VRAM baseline measurement.
    warm_x = torch.randn((2048, GROUPS, WIDTH), dtype=torch.bfloat16, device="cuda") * 0.5
    with _env_min_rows(None):
        _ = mod.grouped_projection_quantized(warm_x[:8], weight, w_scale)
        _ = _baseline_wo_a_plus_quant(mod, quant_fn, warm_x, weight, w_scale)
        _ = mod.grouped_projection_quantized(warm_x, weight, w_scale)
    del warm_x
    gc.collect()
    _clear_cublas_workspaces()
    torch.cuda.synchronize()
    steady_mem_base = torch.cuda.memory_allocated()

    all_ok = True
    decode_rows = []
    guard_rows = []
    prefill_parity_rows = []
    kernel_audit = []
    bench_rows = []

    with _env_min_rows(None):
        # 1. Decode non-regression (M=1,8,32,48)
        for m in DECODE_M_VALUES:
            xd = torch.randn((m, GROUPS, WIDTH), dtype=torch.bfloat16, device="cuda") * 0.5
            res = mod.grouped_projection_quantized(xd, weight, w_scale)
            assert res is not None, f"Decode M={m} unexpectedly returned None"
            zq, zs = res
            q_ref, s_ref = _baseline_wo_a_plus_quant(mod, quant_fn, xd, weight, w_scale)
            stats = _dequant_compare(zq, zs, q_ref, s_ref)
            ok = bool(stats["dequant_cosine"] > 0.9999 and stats["dequant_allclose"])
            all_ok = all_ok and ok
            decode_rows.append({"M": m, **stats, "ok": ok})
            print(
                f"[DECODE] M={m:3d} max_q_diff={stats['max_q_diff']} "
                f"dequant_cos={stats['dequant_cosine']:.7f} -> {'PASS' if ok else 'FAIL'}"
            )
            del xd, zq, zs, q_ref, s_ref

        # 2. Small Prefill guard check (M=128,257,1024 -> None)
        for m in SMALL_PREFILL_M_VALUES:
            xs = torch.randn((m, GROUPS, WIDTH), dtype=torch.bfloat16, device="cuda") * 0.5
            res = mod.grouped_projection_quantized(xs, weight, w_scale)
            ok = res is None
            all_ok = all_ok and ok
            guard_rows.append({"M": m, "returned_none": ok, "ok": ok})
            print(f"[GUARD]  M={m:4d} grouped_projection_quantized -> {'None (PASS)' if ok else 'UNEXPECTED TENSOR (FAIL)'}")
            del xs, res

        # 3. Large Prefill parity (M=2048, 4096, 8192)
        for m in LARGE_PREFILL_M_VALUES:
            xp = torch.randn((m, GROUPS, WIDTH), dtype=torch.bfloat16, device="cuda") * 0.5
            xp[0].zero_()
            xp[-1, 3, 17] = 12.5
            res = mod.grouped_projection_quantized(xp, weight, w_scale)
            assert res is not None, f"Large Prefill M={m} returned None"
            zq, zs = res
            q_ref, s_ref = _baseline_wo_a_plus_quant(mod, quant_fn, xp, weight, w_scale)
            stats = _dequant_compare(zq, zs, q_ref, s_ref)
            ok = bool(
                zq.shape == (m, 8192)
                and zq.dtype == torch.int8
                and zs.shape == (m, 1)
                and zs.dtype == torch.float32
                and stats["dequant_cosine"] > 0.9995
            )
            all_ok = all_ok and ok
            prefill_parity_rows.append({"M": m, **stats, "ok": ok})
            print(
                f"[PARITY] M={m:4d} max_q_diff={stats['max_q_diff']:3d} "
                f"max_abs={stats['dequant_max_abs']:.5f} cos={stats['dequant_cosine']:.7f} "
                f"-> {'PASS' if ok else 'FAIL'}"
            )
            del xp, zq, zs, q_ref, s_ref

        # 4. Profiler kernel audit at M=4096
        x_audit = torch.randn((4096, GROUPS, WIDTH), dtype=torch.bfloat16, device="cuda") * 0.5
        evts = _profile_kernels(lambda: mod.grouped_projection_quantized(x_audit, weight, w_scale))
        keys = [k for k, _, _ in evts]
        hits = {
            "_quant_group_major_int8": any("_quant_group_major_int8" in k for k in keys),
            "Cijk": any("Cijk" in k for k in keys),
            "_interleave_quant_8_groups_int8": any("_interleave_quant_8_groups_int8" in k for k in keys),
        }
        audit_ok = all(hits.values())
        all_ok = all_ok and audit_ok
        kernel_audit.append({"M": 4096, "hits": hits, "kernels": evts, "ok": audit_ok})
        print(f"[AUDIT]  M=4096 hits={hits} kernels={keys} -> {'PASS' if audit_ok else 'FAIL'}")
        del x_audit

        # 5. 40-layer benchmark: Scheme A fused quantized vs baseline grouped_projection + per_token_quant_int8
        for m in LARGE_PREFILL_M_VALUES:
            xb = torch.randn((m, GROUPS, WIDTH), dtype=torch.bfloat16, device="cuda") * 0.5
            base_ms = _bench_ms(
                lambda: _baseline_wo_a_plus_quant(mod, quant_fn, xb, weight, w_scale),
                args.warmup,
                args.iters,
            )
            fused_ms = _bench_ms(
                lambda: mod.grouped_projection_quantized(xb, weight, w_scale),
                args.warmup,
                args.iters,
            )
            base_40 = base_ms * NUM_LAYERS
            fused_40 = fused_ms * NUM_LAYERS
            delta_40 = base_40 - fused_40
            speedup = base_ms / fused_ms if fused_ms > 0 else 0.0
            bench_rows.append({
                "M": m,
                "baseline_plus_quant_ms": base_ms,
                "baseline_plus_quant_40L_ms": base_40,
                "scheme_a_fused_ms": fused_ms,
                "scheme_a_fused_40L_ms": fused_40,
                "saved_40L_ms": delta_40,
                "saved_20L_ms": delta_40 * 0.5,
                "speedup": speedup,
            })
            print(
                f"[BENCH]  M={m:4d} | base+quant 40L={base_40:.2f}ms | "
                f"scheme_a_fused 40L={fused_40:.2f}ms | "
                f"saved 40L={delta_40:.2f}ms (20L={delta_40 * 0.5:.2f}ms, {speedup:.2f}x)"
            )
            del xb

    gc.collect()
    _clear_cublas_workspaces()
    torch.cuda.synchronize()
    persistent_delta_bytes = int(torch.cuda.memory_allocated() - steady_mem_base)
    vram_ok = persistent_delta_bytes == 0
    all_ok = all_ok and vram_ok
    print(f"[VRAM]   persistent_delta_bytes={persistent_delta_bytes} -> {'PASS' if vram_ok else 'FAIL'}")

    summary = {
        "ticket": "TRA-174_v2",
        "device": props.name,
        "arch": props.gcnArchName,
        "module": mod.__file__,
        "per_token_quant_source": quant_src,
        "persistent_delta_bytes": persistent_delta_bytes,
        "all_ok": all_ok,
        "decode_guard": decode_rows,
        "small_prefill_guard": guard_rows,
        "large_prefill_parity": prefill_parity_rows,
        "kernel_audit": kernel_audit,
        "benchmark": bench_rows,
    }
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[REPORT] wrote {out_path}")

    print(f"[TRA-174_v2] OVERALL={'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
