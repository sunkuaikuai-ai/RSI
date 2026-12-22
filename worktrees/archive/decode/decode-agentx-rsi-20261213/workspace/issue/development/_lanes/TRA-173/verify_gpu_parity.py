#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Real-GPU parity, kernel-audit, zero-VRAM, and speedup verification for TRA-173.

Intended to run inside the 160 gfx938 container:
    python3 /nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-173/verify_gpu_parity.py
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

LANE_DIR = Path(__file__).resolve().parent
LANE_MODULE_PATH = (
    LANE_DIR / "adapter-das" / "hcu_adapter" / "kernels" / "compressor_gemm_triton.py"
)

M_VALUES = (1, 30, 128, 256, 257, 511, 1024, 2048, 4096, 8192, 16384, 32768)
N_VALUES = (512, 1024)
K_DIM = 5120


def _load_module(use_installed: bool):
    if use_installed:
        return importlib.import_module("hcu_adapter.kernels.compressor_gemm_triton")
    if not LANE_MODULE_PATH.is_file():
        raise FileNotFoundError(f"Lane module missing: {LANE_MODULE_PATH}")
    spec = importlib.util.spec_from_file_location(
        "hcu_adapter.kernels.compressor_gemm_triton", LANE_MODULE_PATH
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hcu_adapter.kernels.compressor_gemm_triton"] = mod
    spec.loader.exec_module(mod)
    return mod


def _require_gfx938():
    if not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError("HIP/ROCm CUDA device is required for GPU verification")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = getattr(props, "gcnArchName", "").split(":", 1)[0]
    if arch != "gfx938":
        raise RuntimeError(f"Expected gfx938 device, got {props.gcnArchName!r}")
    return props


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
    return float(start.elapsed_time(end)) / iters


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--use-installed",
        action="store_true",
        help="Import installed hcu_adapter.kernels.compressor_gemm_triton instead of lane file",
    )
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--json-out", type=str, default=None)
    args = ap.parse_args()

    props = _require_gfx938()
    mod = _load_module(args.use_installed)
    print(
        f"[TRA-173] device={props.name} arch={props.gcnArchName} "
        f"cu={props.multi_processor_count} module={mod.__file__}"
    )

    parity_rows = []
    kernel_audit = []
    bench_rows = []
    all_ok = True

    with torch.inference_mode():
        # Verify out-of-range guards
        w_guard = torch.randn((512, K_DIM), device="cuda", dtype=torch.bfloat16)
        assert not mod.supported(
            torch.empty((0, K_DIM), device="cuda", dtype=torch.bfloat16), w_guard
        ), "M=0 must be rejected"
        assert not mod.supported(
            torch.empty((32769, K_DIM), device="cuda", dtype=torch.bfloat16), w_guard
        ), "M=32769 must be rejected"
        del w_guard

        for n in N_VALUES:
            gen_w = torch.Generator(device="cuda").manual_seed(173000 + n)
            w = torch.randn((n, K_DIM), device="cuda", dtype=torch.bfloat16, generator=gen_w) * 0.25
            for m in M_VALUES:
                gen_x = torch.Generator(device="cuda").manual_seed(173000 + m * 17 + n)
                x = torch.randn((m, K_DIM), device="cuda", dtype=torch.bfloat16, generator=gen_x) * 0.25
                if not mod.supported(x, w):
                    raise AssertionError(f"supported(x, w) returned False for M={m}, N={n}")

                ref = torch.mm(x, w.T, out_dtype=torch.float32)

                # Warmup JIT compilation before measuring allocated delta
                warm = mod.bf16_to_fp32_mm(x, w)
                del warm
                torch.cuda.synchronize()

                base_alloc = torch.cuda.memory_allocated()
                got = mod.bf16_to_fp32_mm(x, w)
                torch.cuda.synchronize()
                peak_after_alloc = torch.cuda.memory_allocated()
                out_bytes = got.numel() * got.element_size()
                workspace_leaked = (peak_after_alloc - base_alloc) - out_bytes

                abs_diff = (got - ref).abs()
                max_abs = float(abs_diff.max().item())
                max_rel = float((abs_diff / ref.abs().clamp_min(1e-3)).max().item())
                l2_rel = float(
                    (abs_diff.pow(2).sum().sqrt() / ref.pow(2).sum().sqrt().clamp_min(1e-8)).item()
                )
                cos_sim = float(
                    F.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
                )
                is_allclose = bool(torch.allclose(got, ref, rtol=1e-3, atol=5e-3))

                del got
                torch.cuda.synchronize()
                persistent_delta_bytes = torch.cuda.memory_allocated() - base_alloc

                row_ok = (
                    is_allclose
                    and cos_sim > 0.99999
                    and persistent_delta_bytes == 0
                    and workspace_leaked <= 0
                )
                all_ok = all_ok and row_ok
                row = {
                    "M": m,
                    "N": n,
                    "K": K_DIM,
                    "path": "splitk" if m <= 256 else "prefill",
                    "max_abs_err": max_abs,
                    "max_rel_err": max_rel,
                    "l2_rel_err": l2_rel,
                    "cosine_sim": cos_sim,
                    "allclose": is_allclose,
                    "persistent_delta_bytes": persistent_delta_bytes,
                    "ok": row_ok,
                }
                parity_rows.append(row)
                print(
                    f"[PARITY] M={m:5d} N={n:4d} path={row['path']:7s} "
                    f"max_abs={max_abs:.6g} max_rel={max_rel:.6g} "
                    f"l2_rel={l2_rel:.6g} cos={cos_sim:.8f} "
                    f"allclose={is_allclose} persist_delta={persistent_delta_bytes}B "
                    f"-> {'PASS' if row_ok else 'FAIL'}"
                )

                if m in (30, 256, 257, 4096, 32768):
                    evts = _profile_kernels(lambda: mod.bf16_to_fp32_mm(x, w))
                    names = [k for k, _, _ in evts]
                    isa000_hits = [
                        k for k in names if ("ISA000" in k or "MT128x64x16" in k)
                    ]
                    expected_kernel = (
                        "_bf16_fp32_splitk_kernel"
                        if m <= 256
                        else "_bf16_fp32_prefill_kernel"
                    )
                    expected_hits = [k for k in names if expected_kernel in k]
                    prof_ok = (len(isa000_hits) == 0) and (len(expected_hits) >= 1)
                    all_ok = all_ok and prof_ok
                    audit = {
                        "M": m,
                        "N": n,
                        "expected_kernel": expected_kernel,
                        "expected_hits": len(expected_hits),
                        "isa000_hits": isa000_hits,
                        "kernels": evts,
                        "ok": prof_ok,
                    }
                    kernel_audit.append(audit)
                    print(
                        f"[PROFILER] M={m:5d} N={n:4d} expected={expected_kernel} "
                        f"hits={len(expected_hits)} isa000_hits={len(isa000_hits)} "
                        f"kernels={[k for k, _, _ in evts]} -> {'PASS' if prof_ok else 'FAIL'}"
                    )

                if m == 4096:
                    base_alloc_bench = torch.cuda.memory_allocated()
                    triton_ms = _bench_ms(
                        lambda: mod.bf16_to_fp32_mm(x, w), args.warmup, args.iters
                    )
                    torch.cuda.synchronize()
                    bench_persist_delta = torch.cuda.memory_allocated() - base_alloc_bench
                    torch_ms = _bench_ms(
                        lambda: torch.mm(x, w.T, out_dtype=torch.float32),
                        args.warmup,
                        args.iters,
                    )
                    speedup = torch_ms / triton_ms if triton_ms > 0 else 0.0
                    # Also verify baseline torch.mm profiler behavior for comparison
                    base_evts = _profile_kernels(
                        lambda: torch.mm(x, w.T, out_dtype=torch.float32)
                    )
                    bench_ok = bench_persist_delta == 0
                    all_ok = all_ok and bench_ok
                    brow = {
                        "M": m,
                        "N": n,
                        "triton_ms": triton_ms,
                        "torch_mm_ms": torch_ms,
                        "speedup": speedup,
                        "persistent_delta_bytes": bench_persist_delta,
                        "torch_mm_kernels": [k for k, _, _ in base_evts],
                    }
                    bench_rows.append(brow)
                    print(
                        f"[BENCH] M={m} N={n}: triton={triton_ms:.4f} ms "
                        f"torch_mm={torch_ms:.4f} ms speedup={speedup:.2f}x "
                        f"persist_delta={bench_persist_delta}B "
                        f"torch_mm_kernels={brow['torch_mm_kernels']}"
                    )

                del x
            del w

    summary = {
        "ticket": "TRA-173",
        "device": props.name,
        "arch": props.gcnArchName,
        "module": mod.__file__,
        "all_ok": all_ok,
        "parity": parity_rows,
        "kernel_audit": kernel_audit,
        "benchmark_m4096": bench_rows,
    }
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[REPORT] wrote {out_path}")

    print(f"[TRA-173] OVERALL={'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
