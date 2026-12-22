#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Real-GPU parity, kernel-audit, output lifetime and LayerSplit checks for TRA-173 v5.

Intended to run inside the 160 gfx938 container:
    python3 verify_gpu_parity.py
"""
from __future__ import annotations

import argparse
import hashlib
from unittest.mock import patch
import importlib
import importlib.util
import json
from pathlib import Path
from runpy import run_path
import sys
import types

import torch
import torch.nn.functional as F

LANE_DIR = Path(__file__).resolve().parent
MEMORY_CHECK = LANE_DIR / "adapter-das" / "tests" / "kernels" / "tra173_memory.py"
measure_output_memory = run_path(str(MEMORY_CHECK))["measure_output_memory"]
LANE_MODULE_PATH = (
    LANE_DIR / "adapter-das" / "hcu_adapter" / "kernels" / "compressor_gemm_triton.py"
)
LANE_LAYER_SPLIT_PATH = (
    LANE_DIR
    / "vllm-hcu"
    / "adapter_extension"
    / "src"
    / "hcu_vllm_das"
    / "v41_pcp_layer_split.py"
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
    importlib.import_module("hcu_adapter.kernels")
    spec = importlib.util.spec_from_file_location(name, LANE_MODULE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    _bind_submodule(name, mod)
    spec.loader.exec_module(mod)
    return mod


def _load_layer_split_module(use_installed: bool):
    name = "hcu_vllm_das.v41_pcp_layer_split"
    if use_installed:
        return importlib.import_module(name)
    if not LANE_LAYER_SPLIT_PATH.is_file():
        raise FileNotFoundError(f"Lane layer-split module missing: {LANE_LAYER_SPLIT_PATH}")
    # Preload sibling dependencies from installed hcu_vllm_das package so relative
    # imports inside staged v41_pcp_layer_split.py resolve cleanly.
    importlib.import_module("hcu_vllm_das")
    importlib.import_module("hcu_vllm_das.adapter_api")
    importlib.import_module("hcu_vllm_das.dsa_prefill_pages")
    importlib.import_module("hcu_vllm_das.dsa_cache_layer_split")
    spec = importlib.util.spec_from_file_location(name, LANE_LAYER_SPLIT_PATH)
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


def _profile_projection(fn, expect_lt=True):
    # The vendor kernel name varies by installed DTK. Count calls into the
    # actual pybind function independently of the device trace.
    import hcu_tra173_bf16_fp32_lt as binding
    with patch.object(binding, 'linear_bf16_fp32', wraps=binding.linear_bf16_fp32) as op:
        events = _profile_kernels(fn)
        if op.call_count != int(expect_lt) or not events:
            raise RuntimeError(f'hipBLASLt calls={op.call_count}, expected={int(expect_lt)}, trace={events}')
        return events, op.call_count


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


def _verify_layer_split_dispatch(ls_mod) -> list[dict]:
    results = []
    super_calls: list[tuple] = []

    class _BaseNativeAttn:
        def _run_parallel_input_projections(self, hidden_states):
            super_calls.append(tuple(hidden_states.shape))
            qr = torch.empty((hidden_states.shape[0], 576), device=hidden_states.device, dtype=torch.bfloat16)
            kv = torch.mm(hidden_states, self.compressor.fused_wkv_wgate.weight.T, out_dtype=torch.float32)
            idx = self.indexer.weights_proj(hidden_states)[0] if self.indexer is not None else None
            return qr, kv, idx

    class _Fp4LayerSplitProbe(ls_mod.LayerSplitAttentionMixin, _BaseNativeAttn):
        pass

    m = 4096
    gen_x = torch.Generator(device="cuda").manual_seed(173300)
    x = torch.randn((m, K_DIM), device="cuda", dtype=torch.bfloat16, generator=gen_x) * 0.25
    w_qkv = torch.randn((576, K_DIM), device="cuda", dtype=torch.bfloat16) * 0.1
    w_idx = torch.randn((64, K_DIM), device="cuda", dtype=torch.bfloat16) * 0.1

    attn = _Fp4LayerSplitProbe()
    attn.aux_stream_list = None
    attn._fused_wqa_wkv_gemm = lambda inp: torch.mm(inp, w_qkv.T)
    attn.indexer = types.SimpleNamespace(
        weights_proj=lambda inp: (torch.mm(inp, w_idx.T, out_dtype=torch.float32), None)
    )

    orig_active_pages = ls_mod.active_prefill_pages
    orig_get_fwd_ctx = ls_mod.get_forward_context
    try:
        # 1. Active prefill dispatches through LayerSplitAttentionMixin -> compressor_gemm_triton
        ls_mod.active_prefill_pages = lambda: None
        for n in N_VALUES:
            super_calls.clear()
            gen_w = torch.Generator(device="cuda").manual_seed(173300 + n)
            w_nt = torch.randn((n, K_DIM), device="cuda", dtype=torch.bfloat16, generator=gen_w) * 0.25
            attn.compressor = types.SimpleNamespace(fused_wkv_wgate=types.SimpleNamespace(weight=w_nt))
            ref = torch.mm(x, w_nt.T, out_dtype=torch.float32)

            warm_qr, warm_kv, warm_idx = attn._run_parallel_input_projections(x)
            del warm_qr, warm_kv, warm_idx
            torch.cuda.synchronize()

            base_alloc = torch.cuda.memory_allocated()
            qr_kv, kv_score, idx_w = attn._run_parallel_input_projections(x)
            torch.cuda.synchronize()
            is_allclose = bool(torch.allclose(kv_score, ref, rtol=1e-3, atol=5e-3))
            cos_sim = float(F.cosine_similarity(kv_score.flatten(), ref.flatten(), dim=0).item())
            del qr_kv, kv_score, idx_w
            torch.cuda.synchronize()
            persist_delta = torch.cuda.memory_allocated() - base_alloc

            evts, prefill_hits = _profile_projection(lambda: attn._run_parallel_input_projections(x))
            names = [k for k, _, _ in evts]
            isa000_hits = [k for k in names if ("ISA000" in k or "MT128x64x16" in k)]
            ok = (
                is_allclose
                and cos_sim > 0.99999
                and persist_delta == 0
                and len(super_calls) == 0
                and len(isa000_hits) == 0
                and prefill_hits >= 1
            )
            row = {
                "case": f"layer_split_nt_{m}x{K_DIM}_n{n}",
                "allclose": is_allclose,
                "cosine_sim": cos_sim,
                "persistent_delta_bytes": persist_delta,
                "super_calls": len(super_calls),
                "prefill_hits": prefill_hits,
                "isa000_hits": isa000_hits,
                "kernels": evts,
                "ok": ok,
            }
            results.append(row)
            print(
                f"[LAYER_SPLIT] {row['case']} allclose={is_allclose} cos={cos_sim:.8f} "
                f"persist_delta={persist_delta}B super_calls={len(super_calls)} "
                f"prefill_hits={prefill_hits} isa000_hits={len(isa000_hits)} "
                f"-> {'PASS' if ok else 'FAIL'}"
            )
            del w_nt, ref

        # 2. Replay slice_rows=True (rows=300 padded to projection_rows=512 -> prefill kernel -> sliced back to 300)
        super_calls.clear()
        gen_w512 = torch.Generator(device="cuda").manual_seed(173399)
        w512 = torch.randn((512, K_DIM), device="cuda", dtype=torch.bfloat16, generator=gen_w512) * 0.25
        attn.compressor = types.SimpleNamespace(fused_wkv_wgate=types.SimpleNamespace(weight=w512))
        x_replay = x[:300].contiguous()
        ref_replay = torch.mm(x_replay, w512.T, out_dtype=torch.float32)

        replay_meta = object()
        ls_mod.get_forward_context = lambda: types.SimpleNamespace(attn_metadata=replay_meta)
        ls_mod.active_prefill_pages = lambda: types.SimpleNamespace(
            replay_layers=types.SimpleNamespace(
                replay_batch=types.SimpleNamespace(
                    hcu_projection_rows=512,
                    forward_context=types.SimpleNamespace(attn_metadata=replay_meta),
                )
            )
        )
        qr_r, kv_r, idx_r = attn._run_parallel_input_projections(x_replay)
        evts_r, prefill_r = _profile_projection(lambda: attn._run_parallel_input_projections(x_replay))
        names_r = [k for k, _, _ in evts_r]
        isa_r = [k for k in names_r if ("ISA000" in k or "MT128x64x16" in k)]
        ok_r = (
            tuple(qr_r.shape) == (300, 576)
            and tuple(kv_r.shape) == (300, 512)
            and tuple(idx_r.shape) == (300, 64)
            and bool(torch.allclose(kv_r, ref_replay, rtol=1e-3, atol=5e-3))
            and float(F.cosine_similarity(kv_r.flatten(), ref_replay.flatten(), dim=0).item()) > 0.99999
            and len(super_calls) == 0
            and prefill_r >= 1
            and len(isa_r) == 0
        )
        results.append(
            {
                "case": "layer_split_replay_slice_300_proj512_n512",
                "prefill_hits": prefill_r,
                "isa000_hits": isa_r,
                "super_calls": len(super_calls),
                "ok": ok_r,
            }
        )
        print(
            f"[LAYER_SPLIT] replay_300->512->300 shapes=({tuple(qr_r.shape)},{tuple(kv_r.shape)},{tuple(idx_r.shape)}) "
            f"prefill_hits={prefill_r} isa000_hits={len(isa_r)} -> {'PASS' if ok_r else 'FAIL'}"
        )
        del w512, x_replay, ref_replay, qr_r, kv_r, idx_r

        # 3. Fallback when aux_stream_list is not None delegates cleanly to super()
        ls_mod.active_prefill_pages = lambda: None
        super_calls.clear()
        attn.aux_stream_list = [torch.cuda.Stream()]
        w_fb = torch.randn((512, K_DIM), device="cuda", dtype=torch.bfloat16) * 0.25
        attn.compressor = types.SimpleNamespace(fused_wkv_wgate=types.SimpleNamespace(weight=w_fb))
        qr_fb, kv_fb, idx_fb = attn._run_parallel_input_projections(x)
        ok_fb = len(super_calls) == 1 and super_calls[0] == (m, K_DIM) and tuple(kv_fb.shape) == (m, 512)
        results.append(
            {
                "case": "layer_split_fallback_aux_stream",
                "super_calls": list(super_calls),
                "ok": ok_fb,
            }
        )
        print(
            f"[LAYER_SPLIT] fallback_aux_stream super_calls={super_calls} "
            f"-> {'PASS' if ok_fb else 'FAIL'}"
        )
        del w_fb, qr_fb, kv_fb, idx_fb
    finally:
        ls_mod.active_prefill_pages = orig_active_pages
        ls_mod.get_forward_context = orig_get_fwd_ctx
        del x, w_qkv, w_idx

    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--use-installed",
        action="store_true",
        help="Import installed modules instead of staged TRA-173_v5 lane files",
    )
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--json-out", type=str, default=None)
    args = ap.parse_args()

    props = _require_gfx938()
    mod = _load_triton_module(args.use_installed)
    ls_mod = _load_layer_split_module(args.use_installed)
    for module, expected in ((mod, LANE_MODULE_PATH), (ls_mod, LANE_LAYER_SPLIT_PATH)):
        if Path(module.__file__).read_bytes() != expected.read_bytes():
            raise RuntimeError(f'Wrong installed source for {module.__name__}')
    provider = mod._hipblaslt_module()
    if provider is None:
        raise RuntimeError('Prepare the v5 hipBLASLt extension before running the verifier')
    binary = Path(provider[1].__file__).resolve()
    print(
        f"[TRA-173_v5] device={props.name} arch={props.gcnArchName} "
        f"cu={props.multi_processor_count} triton_mod={mod.__file__} "
        f"layer_split_mod={ls_mod.__file__}"
    )

    parity_rows = []
    kernel_audit = []
    bench_rows = []
    layer_split_rows = []
    all_ok = True

    with torch.inference_mode():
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

                warm = mod.bf16_to_fp32_mm(x, w)
                del warm
                memory = measure_output_memory(torch, mod.bf16_to_fp32_mm, x, w)

                got = mod.bf16_to_fp32_mm(x, w)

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
                row_ok = is_allclose and cos_sim > 0.99999 and memory["memory_ok"]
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
                    **memory,
                    "ok": row_ok,
                }
                parity_rows.append(row)
                print(
                    f"[PARITY] M={m:5d} N={n:4d} path={row['path']:7s} "
                    f"max_abs={max_abs:.6g} max_rel={max_rel:.6g} "
                    f"l2_rel={l2_rel:.6g} cos={cos_sim:.8f} "
                    f"req_extra={memory['requested_extra_bytes']}B cnt_extra={memory['alloc_count_extra']} "
                    f"pad={memory['allocated_padding_bytes']}B persist_delta={memory['persistent_delta_bytes']}B "
                    f"-> {'PASS' if row_ok else 'FAIL'}"
                )

                if m in (30, 256, 257, 4096, 32768):
                    evts, lt_calls = _profile_projection(lambda: mod.bf16_to_fp32_mm(x, w), m > 256)
                    names = [k for k, _, _ in evts]
                    isa000_hits = [
                        k for k in names if ("ISA000" in k or "MT128x64x16" in k)
                    ]
                    expected_kernel = (
                        "_bf16_fp32_splitk_kernel"
                        if m <= 256
                        else "hipBLASLt binding"
                    )
                    expected_hits = lt_calls if m > 256 else sum(expected_kernel in k for k in names)
                    prof_ok = (len(isa000_hits) == 0) and (expected_hits >= 1)
                    all_ok = all_ok and prof_ok
                    audit = {
                        "M": m,
                        "N": n,
                        "expected_kernel": expected_kernel,
                        "expected_hits": expected_hits,
                        "isa000_hits": isa000_hits,
                        "kernels": evts,
                        "ok": prof_ok,
                    }
                    kernel_audit.append(audit)
                    print(
                        f"[PROFILER] M={m:5d} N={n:4d} expected={expected_kernel} "
                        f"hits={expected_hits} isa000_hits={len(isa000_hits)} "
                        f"kernels={[k for k, _, _ in evts]} -> {'PASS' if prof_ok else 'FAIL'}"
                    )

                if m == 4096:
                    base_alloc_bench = torch.cuda.memory_allocated()
                    hipblaslt_ms = _bench_ms(
                        lambda: mod.bf16_to_fp32_mm(x, w), args.warmup, args.iters
                    )
                    torch.cuda.synchronize()
                    bench_persist_delta = torch.cuda.memory_allocated() - base_alloc_bench
                    with patch.object(mod, '_prefill_hipblaslt', lambda x, w: None):
                        v4_ms = _bench_ms(lambda: mod.bf16_to_fp32_mm(x, w), args.warmup, args.iters)
                    torch_ms = _bench_ms(
                        lambda: torch.mm(x, w.T, out_dtype=torch.float32),
                        args.warmup,
                        args.iters,
                    )
                    speedup = torch_ms / hipblaslt_ms if hipblaslt_ms > 0 else 0.0
                    base_evts = _profile_kernels(
                        lambda: torch.mm(x, w.T, out_dtype=torch.float32)
                    )
                    bench_ok = bench_persist_delta == 0
                    all_ok = all_ok and bench_ok
                    brow = {
                        "M": m,
                        "N": n,
                        "hipblaslt_ms": hipblaslt_ms,
                        "v4_triton_ms": v4_ms,
                        "speedup_vs_v4": v4_ms / hipblaslt_ms,
                        "torch_mm_ms": torch_ms,
                        "speedup": speedup,
                        "persistent_delta_bytes": bench_persist_delta,
                        "torch_mm_kernels": [k for k, _, _ in base_evts],
                    }
                    bench_rows.append(brow)
                    print(
                        f"[BENCH] M={m} N={n}: hipblaslt={hipblaslt_ms:.4f} ms "
                        f"torch_mm={torch_ms:.4f} ms speedup={speedup:.2f}x "
                        f"persist_delta={bench_persist_delta}B "
                        f"torch_mm_kernels={brow['torch_mm_kernels']}"
                    )

                del x, ref
            del w

        layer_split_rows = _verify_layer_split_dispatch(ls_mod)
        all_ok = all_ok and all(r["ok"] for r in layer_split_rows)

    summary = {
        "ticket": "TRA-173_v5",
        "device": props.name,
        "arch": props.gcnArchName,
        "adapter_module": mod.__file__,
        "hipblaslt_binding": str(binary),
        "binding_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "layer_split_module": ls_mod.__file__,
        "all_ok": all_ok,
        "parity": parity_rows,
        "kernel_audit": kernel_audit,
        "benchmark_m4096": bench_rows,
        "layer_split_dispatch": layer_split_rows,
    }
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[REPORT] wrote {out_path}")

    print(f"[TRA-173_v5] OVERALL={'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
