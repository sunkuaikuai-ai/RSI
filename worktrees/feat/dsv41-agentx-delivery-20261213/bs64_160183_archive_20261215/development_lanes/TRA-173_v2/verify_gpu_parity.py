#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Real-GPU parity, kernel-audit, zero-VRAM, and speedup verification for TRA-173 v2.

Intended to run inside the 160 gfx938 container:
    python3 /nfs/laibao/decode-agentx-rsi-20261213/workspace/issue/development/_lanes/TRA-173_v2/verify_gpu_parity.py
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import types

import torch
import torch.nn.functional as F

LANE_DIR = Path(__file__).resolve().parent
LANE_MODULE_PATH = (
    LANE_DIR / "adapter-das" / "hcu_adapter" / "kernels" / "compressor_gemm_triton.py"
)
LANE_ATTENTION_PATH = (
    LANE_DIR
    / "vllm-hcu"
    / "vllm_hcu"
    / "patch"
    / "worker"
    / "core_fix"
    / "patch_deepseek_v4_attention.py"
)

M_VALUES = (1, 30, 128, 256, 257, 511, 1024, 2048, 4096, 8192, 16384, 32768)
N_VALUES = (512, 1024)
K_DIM = 5120


def _bind_submodule(full_name: str, mod: types.ModuleType) -> None:
    sys.modules[full_name] = mod
    if "." in full_name:
        parent_name, attr = full_name.rsplit(".", 1)
        parent = sys.modules.get(parent_name)
        if parent is not None:
            setattr(parent, attr, mod)


def _load_triton_module(use_installed: bool):
    name = "hcu_adapter.kernels.compressor_gemm_triton"
    if use_installed:
        return importlib.import_module(name)
    if not LANE_MODULE_PATH.is_file():
        raise FileNotFoundError(f"Lane module missing: {LANE_MODULE_PATH}")
    # Ensure parent package attributes are imported first so "from hcu_adapter.kernels
    # import compressor_gemm_triton" resolves the staged lane module cleanly.
    importlib.import_module("hcu_adapter.kernels")
    spec = importlib.util.spec_from_file_location(name, LANE_MODULE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    _bind_submodule(name, mod)
    spec.loader.exec_module(mod)
    return mod


def _load_attention_patch(use_installed: bool):
    name = "vllm_hcu.patch.worker.core_fix.patch_deepseek_v4_attention"
    if use_installed:
        return importlib.import_module(name)
    if not LANE_ATTENTION_PATH.is_file():
        raise FileNotFoundError(f"Lane patch module missing: {LANE_ATTENTION_PATH}")
    importlib.import_module("vllm_hcu.patch.worker.core_fix")
    spec = importlib.util.spec_from_file_location(name, LANE_ATTENTION_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    _bind_submodule(name, mod)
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


def _verify_attention_dispatch(patch_mod) -> list[dict]:
    results = []
    m = 4096
    gen_x = torch.Generator(device="cuda").manual_seed(173200)
    x = torch.randn((m, K_DIM), device="cuda", dtype=torch.bfloat16, generator=gen_x) * 0.25

    for n in N_VALUES:
        gen_w = torch.Generator(device="cuda").manual_seed(173200 + n)
        w_nt = torch.randn((n, K_DIM), device="cuda", dtype=torch.bfloat16, generator=gen_w) * 0.25
        linear_nt = types.SimpleNamespace(weight=w_nt)
        ref = torch.mm(x, w_nt.T, out_dtype=torch.float32)
        got = patch_mod._compressor_mm(x, linear_nt)
        evts = _profile_kernels(lambda: patch_mod._compressor_mm(x, linear_nt))
        names = [k for k, _, _ in evts]
        isa000_hits = [k for k in names if ("ISA000" in k or "MT128x64x16" in k)]
        prefill_hits = [k for k in names if "_bf16_fp32_prefill_kernel" in k]
        is_allclose = bool(torch.allclose(got, ref, rtol=1e-3, atol=5e-3))
        cos_sim = float(F.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item())
        ok = is_allclose and cos_sim > 0.99999 and len(isa000_hits) == 0 and len(prefill_hits) >= 1
        row = {
            "case": f"nt_{m}x{K_DIM}_n{n}",
            "allclose": is_allclose,
            "cosine_sim": cos_sim,
            "prefill_hits": len(prefill_hits),
            "isa000_hits": isa000_hits,
            "kernels": evts,
            "ok": ok,
        }
        results.append(row)
        print(
            f"[ATTN_DISPATCH] {row['case']} allclose={is_allclose} cos={cos_sim:.8f} "
            f"prefill_hits={len(prefill_hits)} isa000_hits={len(isa000_hits)} "
            f"-> {'PASS' if ok else 'FAIL'}"
        )
        del w_nt, ref, got

    # NN layout [5120, 1024] must continue executing torch.mm(x, w, out_dtype=float32) cleanly.
    gen_nn = torch.Generator(device="cuda").manual_seed(173299)
    w_nn = torch.randn((K_DIM, 1024), device="cuda", dtype=torch.bfloat16, generator=gen_nn) * 0.25
    linear_nn = types.SimpleNamespace(weight=w_nn)
    ref_nn = torch.mm(x, w_nn, out_dtype=torch.float32)
    got_nn = patch_mod._compressor_mm(x, linear_nn)
    is_allclose_nn = bool(torch.allclose(got_nn, ref_nn, rtol=1e-3, atol=5e-3))
    cos_nn = float(F.cosine_similarity(got_nn.flatten(), ref_nn.flatten(), dim=0).item())
    row_nn = {
        "case": f"nn_{m}x{K_DIM}_n1024",
        "allclose": is_allclose_nn,
        "cosine_sim": cos_nn,
        "ok": is_allclose_nn and cos_nn > 0.99999,
    }
    results.append(row_nn)
    print(
        f"[ATTN_DISPATCH] {row_nn['case']} allclose={is_allclose_nn} cos={cos_nn:.8f} "
        f"-> {'PASS' if row_nn['ok'] else 'FAIL'}"
    )
    del x, w_nn, ref_nn, got_nn
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--use-installed",
        action="store_true",
        help="Import installed modules instead of staged TRA-173_v2 lane files",
    )
    ap.add_argument(
        "--skip-attention-dispatch",
        action="store_true",
        help="Skip patch_deepseek_v4_attention._compressor_mm dispatch parity checks",
    )
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--json-out", type=str, default=None)
    args = ap.parse_args()

    props = _require_gfx938()
    mod = _load_triton_module(args.use_installed)
    patch_mod = None if args.skip_attention_dispatch else _load_attention_patch(args.use_installed)
    print(
        f"[TRA-173_v2] device={props.name} arch={props.gcnArchName} "
        f"cu={props.multi_processor_count} triton_mod={mod.__file__} "
        f"attn_mod={getattr(patch_mod, '__file__', None)}"
    )

    parity_rows = []
    kernel_audit = []
    bench_rows = []
    attention_rows = []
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

                # Warmup JIT compilation before measuring exact allocator stats
                warm = mod.bf16_to_fp32_mm(x, w)
                del warm
                torch.cuda.synchronize()

                base_alloc = torch.cuda.memory_allocated()
                base_stats = torch.cuda.memory_stats()
                base_requested = base_stats["requested_bytes.all.current"]
                base_count = base_stats["allocation.all.current"]

                got = mod.bf16_to_fp32_mm(x, w)
                torch.cuda.synchronize()

                peak_after_alloc = torch.cuda.memory_allocated()
                out_bytes = got.numel() * got.element_size()
                allocated_padding = (peak_after_alloc - base_alloc) - out_bytes
                after_stats = torch.cuda.memory_stats()
                requested_extra = (
                    after_stats["requested_bytes.all.current"] - base_requested - out_bytes
                )
                count_extra = after_stats["allocation.all.current"] - base_count - 1
                storage_ok = got.untyped_storage().nbytes() == out_bytes
                workspace_leaked = requested_extra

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

                del got, abs_diff
                torch.cuda.synchronize()
                persistent_delta_bytes = torch.cuda.memory_allocated() - base_alloc

                row_ok = (
                    is_allclose
                    and cos_sim > 0.99999
                    and persistent_delta_bytes == 0
                    and storage_ok
                    and requested_extra <= 0
                    and count_extra <= 0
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
                    "out_bytes": out_bytes,
                    "allocated_padding_bytes": allocated_padding,
                    "requested_extra_bytes": requested_extra,
                    "alloc_count_extra": count_extra,
                    "workspace_leaked_bytes": workspace_leaked,
                    "persistent_delta_bytes": persistent_delta_bytes,
                    "ok": row_ok,
                }
                parity_rows.append(row)
                print(
                    f"[PARITY] M={m:5d} N={n:4d} path={row['path']:7s} "
                    f"max_abs={max_abs:.6g} max_rel={max_rel:.6g} "
                    f"l2_rel={l2_rel:.6g} cos={cos_sim:.8f} "
                    f"req_extra={requested_extra}B cnt_extra={count_extra} "
                    f"pad={allocated_padding}B persist_delta={persistent_delta_bytes}B "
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

                del x, ref
            del w

        if patch_mod is not None:
            attention_rows = _verify_attention_dispatch(patch_mod)
            all_ok = all_ok and all(r["ok"] for r in attention_rows)

    summary = {
        "ticket": "TRA-173_v2",
        "device": props.name,
        "arch": props.gcnArchName,
        "triton_module": mod.__file__,
        "attention_patch_module": getattr(patch_mod, "__file__", None),
        "all_ok": all_ok,
        "parity": parity_rows,
        "kernel_audit": kernel_audit,
        "benchmark_m4096": bench_rows,
        "attention_dispatch": attention_rows,
    }
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[REPORT] wrote {out_path}")

    print(f"[TRA-173_v2] OVERALL={'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
