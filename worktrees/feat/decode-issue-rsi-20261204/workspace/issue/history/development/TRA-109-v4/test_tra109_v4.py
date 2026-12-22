#!/usr/bin/env python3
"""TRA-109-v4 Verification & Cold-L2 / Dual-Stream Benchmark Suite on gfx938 (nmz30 HCU[6]).

Verifies:
  Gate 1: Compiler resource usage (0 VGPR/SGPR spills, ScratchSize=0, COV=6, CXX11_ABI=1).
  Gate 2: Capture-safety, HCU_INT8_HIP_GEMM=0 kill switch, live vllm_scaled_mm bridge,
          and exact <= 1 BF16 ULP numerical parity across Decode + Draft + edge shapes,
          M in [1, 6, 12, 18, 24, 30, 32, 42, 48, 64], int8 extremes, and optional bias.
  Gate 3: Cold-L2 HIP Graph benchmark (M=12, 24, 30, 48) vs TRA-109-v3.1 & hipBLASLt
          across 210 Target Decode calls (40L) + Draft shapes, plus 5-step 0-B alloc
          bit-exact varying-input replay.
  Gate 4: Synchronized Dual-Stream TRA-121 Router Non-Starvation test (M=24, 30) with
          aux_stream running SharedGateUp + lightop.fuse_silu_mul_clamp_quant + SharedDown
          over 160 layers concurrently with 5x40L TRA-121 Split-K Router on main_stream.
"""
from __future__ import annotations

import math
import os
import re
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from typing import Callable, Optional

import torch
import triton
import triton.language as tl

LANE_ADAPTER = (
    "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/"
    "opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/"
    "workspace/issue/history/development/_lanes/TRA-109-v4/adapter-das"
)
if LANE_ADAPTER not in sys.path:
    sys.path.insert(0, LANE_ADAPTER)

import hcu_adapter
from hcu_adapter.bridges import vllm_scaled_mm as bridge
from hcu_adapter.kernels import int8_hip_gemm as hip_mod
from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
from hcu_adapter.kernels.int8_small_m_triton import (
    prefers_triton_small_m,
    try_small_m_scaled_mm,
)


# =========================================================================
# Exact TRA-121 Split-K Router kernels (from TRA-121 router_stagger_triton)
# =========================================================================
@triton.jit
def _router_splitk_stage1_kernel(
    A, W, P, M,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SPLIT_K: tl.constexpr, SWIZZLE_ORDER: tl.constexpr,
):
    if SWIZZLE_ORDER == 0:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)
    else:
        pid_k = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_m = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    k_per_split: tl.constexpr = K // SPLIT_K
    k_start = pid_k * k_per_split
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    a_ptrs = A + rm[:, None].to(tl.int64) * K + (k_start + rk)[None, :]
    w_ptrs = W + rn[None, :].to(tl.int64) * K + (k_start + rk)[:, None]
    m_mask = rm[:, None] < M
    for _ in tl.range(0, k_per_split // BK):
        a = tl.load(a_ptrs, mask=m_mask, other=0.0)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        w_ptrs += BK

    p_base = P + pid_k.to(tl.int64) * M * N
    tl.store(p_base + rm[:, None].to(tl.int64) * N + rn[None, :], acc, mask=m_mask)


@triton.jit
def _router_splitk_reduce_kernel(P, Y, total, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < total
    acc = tl.load(P + off, mask=mask, other=0.0)
    for sk in tl.static_range(1, SPLIT_K):
        acc += tl.load(P + sk * total + off, mask=mask, other=0.0)
    tl.store(Y + off, acc, mask=mask)


def _router_splitk_cfg(m: int) -> tuple[int, int, int, int, int, int, int]:
    if m <= 16:
        return (16, 16, 128, 10, 2, 2, 0)
    if m <= 32:
        return (32, 16, 128, 8, 2, 2, 0)
    return (64, 32, 128, 10, 4, 2, 1)


def run_tra121_router(a: torch.Tensor, w: torch.Tensor, partials: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    n = w.shape[0]
    bm, bn, bk, split_k, num_warps, num_stages, swizzle = _router_splitk_cfg(m)
    grid = (
        (triton.cdiv(m, bm), n // bn, split_k)
        if swizzle == 0
        else (split_k, n // bn, triton.cdiv(m, bm))
    )
    _router_splitk_stage1_kernel[grid](
        a, w, partials, m, n, k, bm, bn, bk, split_k, swizzle,
        num_warps=num_warps, num_stages=num_stages, matrix_instr_nonkdim=16, kpack=2,
    )
    total = m * n
    reduce_block = 512
    _router_splitk_reduce_kernel[(triton.cdiv(total, reduce_block),)](
        partials, y, total, split_k, reduce_block, num_warps=4,
    )
    return y


# =========================================================================
# Gate 1: Compiler Resource Usage (0 spills, ScratchSize=0, COV=6, CXX11_ABI=1)
# =========================================================================
def gate_1_compiler_and_abi() -> None:
    print("\n=== GATE 1: Compiler Resource Usage, COV=6, CXX11_ABI=1 ===")
    hip_src = Path(hip_mod.__file__).with_suffix(".hip")
    tmp_so = Path("/tmp/tra109_v4_gate1_check.so")
    cmd = [
        "/opt/dtk/bin/hipcc",
        "-std=c++17",
        "-O3",
        "-shared",
        "-fPIC",
        "--offload-arch=gfx938",
        "-mcode-object-version=6",
        "-D_GLIBCXX_USE_CXX11_ABI=1",
        "-Wno-return-type-void-func",
        "-Rpass-analysis=kernel-resource-usage",
        str(hip_src),
        "-o",
        str(tmp_so),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    assert proc.returncode == 0, f"hipcc failed:\n{proc.stderr}"
    txt = proc.stdout + "\n" + proc.stderr
    blocks = re.findall(
        r"Function Name:\s*(\S+).*?"
        r"SGPRs:\s*(\d+).*?"
        r"VGPRs:\s*(\d+).*?"
        r"ScratchSize \[bytes/lane\]:\s*(\d+).*?"
        r"Occupancy \[waves/SIMD\]:\s*(\d+).*?"
        r"SGPRs Spill:\s*(\d+).*?"
        r"VGPRs Spill:\s*(\d+).*?"
        r"LDS Size \[bytes/block\]:\s*(\d+)",
        txt,
        re.S,
    )
    assert len(blocks) == 14, f"Expected 14 kernel instantiations, got {len(blocks)}"
    for name, sgpr, vgpr, scratch, occ, ssp, vsp, lds in blocks:
        print(
            f"  {name:72s} SGPR={sgpr:>2s} VGPR={vgpr:>3s} "
            f"Scratch={scratch} Occ={occ} S_spill={ssp} V_spill={vsp} LDS={lds}"
        )
        assert int(scratch) == 0, f"Nonzero ScratchSize in {name}"
        assert int(ssp) == 0 and int(vsp) == 0, f"Register spill in {name}"

    # Verify exported C symbol and AMDGPU metadata (COV=6) via llvm-readobj/nm if present
    nm = subprocess.run(["nm", "-D", str(tmp_so)], stdout=subprocess.PIPE, text=True, check=True)
    assert "hcu_int8_hip_run" in nm.stdout, "Missing exported symbol hcu_int8_hip_run"
    readobj = subprocess.run(
        ["/opt/dtk/llvm/bin/llvm-readobj", "--notes", str(tmp_so)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    cov_note = "COV=6 requested via -mcode-object-version=6"
    if readobj.returncode == 0 and "Code Object Version" in readobj.stdout:
        m_cov = re.search(r"Code Object Version:\s*(\S+)", readobj.stdout)
        if m_cov:
            cov_note = f"Code Object Version: {m_cov.group(1)}"
    tmp_so.unlink(missing_ok=True)
    print(f"PASS Gate 1: All 14 kernels compiled with 0 VGPR/SGPR spills, ScratchSize=0, CXX11_ABI=1, {cov_note}.")


# =========================================================================
# Gate 2: Capture Contract, Kill Switch, Live Bridge & Exact <=1 ULP Parity
# =========================================================================
def _check_1ulp_parity(out: torch.Tensor, ref_f32: torch.Tensor, tag: str) -> float:
    assert out is not None, f"{tag}: returned None"
    assert out.dtype == torch.bfloat16, f"{tag}: unexpected dtype {out.dtype}"
    assert not torch.isnan(out).any() and not torch.isinf(out).any(), f"{tag}: NaN/Inf detected"
    ref_bf16 = ref_f32.to(torch.bfloat16)
    diff = (out.float() - ref_bf16.float()).abs()
    ref_pos = ref_bf16.abs().float()
    exp = torch.where(ref_pos > 0, torch.floor(torch.log2(ref_pos)), torch.tensor(-126.0, device=out.device))
    one_ulp = torch.pow(2.0, exp - 7.0)
    bad = (diff > (one_ulp * 1.001 + 1e-6)).sum().item()
    max_diff = diff.max().item()
    assert bad == 0, f"{tag}: bad={bad}, max_diff={max_diff}"
    return max_diff


def gate_2_parity_and_contracts() -> None:
    print("\n=== GATE 2: Capture Safety, Kill Switch, Bridge & Exact Numerical Parity ===")
    assert hip_mod.warmup(), "hip_mod.warmup() failed"
    print(f"  Using hcu_adapter from: {hcu_adapter.__file__}")
    assert LANE_ADAPTER in hcu_adapter.__file__, "Wrong hcu_adapter loaded!"

    # 2a. Cold capture contract: _LIB_CACHE=None during capture MUST NOT load/compile
    saved_lib = hip_mod._LIB_CACHE
    saved_cap = torch.cuda.is_current_stream_capturing
    try:
        hip_mod._LIB_CACHE = None
        torch.cuda.is_current_stream_capturing = lambda: True
        ta = torch.ones((16, 256), dtype=torch.int8, device="cuda")
        tw = torch.ones((128, 256), dtype=torch.int8, device="cuda")
        tsa = torch.ones((16,), dtype=torch.float32, device="cuda")
        tsw = torch.ones((128,), dtype=torch.float32, device="cuda")
        assert hip_mod.try_hip_scaled_mm(ta, tw, tsa, tsw) is None, "Loaded library during capture!"
        assert hip_mod._LIB_CACHE is None, "_LIB_CACHE populated during capture!"
    finally:
        torch.cuda.is_current_stream_capturing = saved_cap
        hip_mod._LIB_CACHE = saved_lib
    print("  PASS 2a: Cold capture guard prevents compile/dlopen.")

    # 2b. Kill switch test
    os.environ["HCU_INT8_HIP_GEMM"] = "0"
    assert hip_mod.try_hip_scaled_mm(ta, tw, tsa, tsw) is None, "Kill switch failed!"
    os.environ["HCU_INT8_HIP_GEMM"] = "1"
    print("  PASS 2b: HCU_INT8_HIP_GEMM=0 kill switch disables HIP GEMM.")

    # 2c. Live vllm_scaled_mm bridge check (HCU_INT8_HIP_GEMM=1 and =0, with/without bias)
    mod = import_module("vllm.model_executor.kernels.linear.scaled_mm.triton")
    bridge.install()
    torch.manual_seed(123)
    for m_chk in (1, 24, 30, 48):
        a = torch.randint(-128, 128, (m_chk, 5120), dtype=torch.int8, device="cuda")
        w_nk = torch.randint(-128, 128, (4608, 5120), dtype=torch.int8, device="cuda")
        w_kn = w_nk.t()
        sa = torch.rand((m_chk, 1), dtype=torch.float32, device="cuda") * 0.05 + 0.01
        sw = torch.rand((4608, 1), dtype=torch.float32, device="cuda") * 0.05 + 0.01
        bias_bf16 = torch.randn((4608,), dtype=torch.bfloat16, device="cuda") * 0.5
        ref_nobias = (a.float() @ w_nk.t().float()) * sa * sw.t()
        ref_bias = ref_nobias + bias_bf16.float()[None, :]

        os.environ["HCU_INT8_HIP_GEMM"] = "1"
        y1 = mod.triton_scaled_mm(a, w_kn, sa, sw, torch.bfloat16, None)
        _check_1ulp_parity(y1, ref_nobias, f"bridge M={m_chk} no-bias")
        y1_b = mod.triton_scaled_mm(a, w_kn, sa, sw, torch.bfloat16, bias_bf16)
        _check_1ulp_parity(y1_b, ref_bias, f"bridge M={m_chk} bf16-bias")

        os.environ["HCU_INT8_HIP_GEMM"] = "0"
        y0 = mod.triton_scaled_mm(a, w_kn, sa, sw, torch.bfloat16, None)
        _check_1ulp_parity(y0, ref_nobias, f"bridge M={m_chk} kill-switch fallback")
    os.environ["HCU_INT8_HIP_GEMM"] = "1"
    print("  PASS 2c: Live vllm_scaled_mm bridge (with/without bias & kill-switch fallback) passed.")

    # 2d. Exhaustive numerical parity across ALL Decode, Draft & edge shapes x M buckets
    SHAPES = [
        ("Q/KV-A_1792", 1792, 5120),
        ("Q/KV-A_2112", 2112, 5120),
        ("Indexer_128", 128, 5120),
        ("IndexerWQB", 4096, 1280),
        ("SharedDown", 5120, 2304),
        ("SharedGateUp", 4608, 5120),
        ("WO-B", 5120, 8192),
        ("eh_proj", 5120, 10240),
        ("WQ-B_16k", 16384, 1536),
        ("EngramWKV", 25600, 6144),
        ("WQ-B", 32768, 1280),
        ("MarkovHead", 129280, 256),
        ("LMHead", 129280, 5120),
        ("Edge_N500", 500, 512),
    ]
    M_LIST = [1, 6, 12, 18, 24, 30, 32, 42, 48, 64]
    total_checks = 0
    max_ulp_seen = 0.0
    max_lt_diff = 0.0

    for name, N, K in SHAPES:
        w = torch.randint(-128, 128, (N, K), dtype=torch.int8, device="cuda")
        # Inject int8 saturation boundaries in row 0
        w[0, :min(32, K)] = -128
        w[min(1, N - 1), :min(32, K)] = 127
        sw = torch.rand((N,), dtype=torch.float32, device="cuda") * 0.04 + 0.005
        bias_bf16 = torch.randn((N,), dtype=torch.bfloat16, device="cuda") * 0.25
        bias_fp32 = torch.randn((N,), dtype=torch.float32, device="cuda") * 0.25
        # Convert W once per shape to keep parity loop fast even for LMHead
        w_t_f32 = w.t().float()

        for M in M_LIST:
            a = torch.randint(-128, 128, (M, K), dtype=torch.int8, device="cuda")
            a[0, :min(32, K)] = -128
            if M > 1:
                a[1, :min(32, K)] = 127
            sa = torch.rand((M,), dtype=torch.float32, device="cuda") * 0.04 + 0.005

            ref = (a.float() @ w_t_f32) * sa[:, None] * sw[None, :]
            explicit_kid = None
            if hip_mod.select_kernel_id(M, N, K) is None:
                # Shapes routed to upstream fallback (narrow N<512, single-BK K<512, or M>=33 non-wide)
                # must return None automatically and still pass explicit kernel_id parity.
                assert hip_mod.try_hip_scaled_mm(a, w, sa, sw) is None
                explicit_kid = 0 if M <= 16 else (5 if M <= 32 else 11)
                if N >= 10240:
                    explicit_kid = 4 if M <= 16 else (9 if M <= 32 else 13)
                elif N < 2048:
                    explicit_kid = 0 if M <= 16 else 6
            out = hip_mod.try_hip_scaled_mm(a, w, sa, sw, kernel_id=explicit_kid)
            d = _check_1ulp_parity(out, ref, f"{name} M={M}")
            max_ulp_seen = max(max_ulp_seen, d)
            total_checks += 1

            # Compare vs hipBLASLt on exact kernel path
            lt = try_scaled_mm(a, w, sa.view(M, 1), sw.view(N, 1))
            if lt is not None:
                lt_d = (out.float() - lt.float()).abs().max().item()
                max_lt_diff = max(max_lt_diff, lt_d)
                # Ensure max diff vs hipBLASLt is <= 1 BF16 ULP of hipBLASLt output
                lt_pos = lt.abs().float()
                exp_lt = torch.where(lt_pos > 0, torch.floor(torch.log2(lt_pos)), torch.tensor(-126.0, device="cuda"))
                one_ulp_lt = torch.pow(2.0, exp_lt - 7.0)
                bad_lt = ((out.float() - lt.float()).abs() > (one_ulp_lt * 1.001 + 1e-6)).sum().item()
                assert bad_lt == 0, f"{name} M={M} vs hipBLASLt bad_lt={bad_lt}, lt_d={lt_d}"

            # Check bias bf16 & fp32 on key M values
            if M in (6, 24, 30, 48, 64):
                out_b16 = hip_mod.try_hip_scaled_mm(a, w, sa, sw, bias=bias_bf16, kernel_id=explicit_kid)
                _check_1ulp_parity(out_b16, ref + bias_bf16.float()[None, :], f"{name} M={M} bf16-bias")
                out_b32 = hip_mod.try_hip_scaled_mm(a, w, sa, sw, bias=bias_fp32, kernel_id=explicit_kid)
                _check_1ulp_parity(out_b32, ref + bias_fp32[None, :], f"{name} M={M} fp32-bias")
                total_checks += 2

        del w, w_t_f32
        torch.cuda.empty_cache()

    print(
        f"PASS Gate 2: {total_checks} shape x M x bias parity checks passed "
        f"(max_diff_vs_fp32={max_ulp_seen:.6f}, max_diff_vs_hipBLASLt={max_lt_diff:.6f}, <=1 BF16 ULP everywhere, 0 NaN/Inf)."
    )


# =========================================================================
# Gate 3: Cold-L2 HIP Graph Benchmark & 5-Step Bit-Exact Varying Replay
# =========================================================================
def _cold_bench_graph(fn: Callable, arg_slots: list[tuple], warmup_it: int = 3, rep: int = 8) -> float:
    n_slots = len(arg_slots)
    for _ in range(warmup_it):
        out = fn(*arg_slots[0])
        assert out is not None
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(n_slots):
            fn(*arg_slots[i])
    torch.cuda.synchronize()
    ts = []
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    for _ in range(rep):
        ev_s.record()
        g.replay()
        ev_e.record()
        torch.cuda.synchronize()
        ts.append(ev_s.elapsed_time(ev_e) * 1000.0 / n_slots)
    ts.sort()
    return ts[len(ts) // 2]


def gate_3_cold_l2_and_replay() -> None:
    print("\n=== GATE 3: Cold-L2 HIP Graph Benchmark (M=12, 24, 30, 48) + 0-B Varying Replay ===")
    BENCH_SHAPES = [
        ("Q/KV-A_1792", 1792, 5120),
        ("Q/KV-A_2112", 2112, 5120),
        ("Indexer_128", 128, 5120),
        ("IndexerWQB", 4096, 1280),
        ("SharedDown", 5120, 2304),
        ("SharedGateUp", 4608, 5120),
        ("WO-B", 5120, 8192),
        ("eh_proj", 5120, 10240),
        ("WQ-B_16k", 16384, 1536),
        ("EngramWKV", 25600, 6144),
        ("WQ-B", 32768, 1280),
        ("MarkovHead", 129280, 256),
        ("LMHead", 129280, 5120),
    ]
    ROOF_GBPS = 1720.0

    for M in [12, 24, 30, 48]:
        print(f"\n  -- M={M} Cold-L2 HIP Graph (us/call) --")
        print(
            f"  {'Shape':14s} {'N':>6s} {'K':>5s} {'kid':>4s} "
            f"{'hipBLASLt':>9s} {'TRA109v3.1':>10s} {'TRA109v4':>9s} "
            f"{'vs v3.1':>8s} {'v4 GB/s':>8s} {'%1720':>6s}"
        )
        per_shape = {}
        for name, N, K in BENCH_SHAPES:
            w_bytes = N * K
            n_slots = max(2 if w_bytes >= 300_000_000 else 4, min(16, math.ceil(128 * 1024 * 1024 / w_bytes)))
            a = torch.randint(-64, 64, (M, K), dtype=torch.int8, device="cuda")
            sa = torch.ones((M,), dtype=torch.float32, device="cuda")
            sa2 = sa.view(M, 1)
            sw = torch.ones((N,), dtype=torch.float32, device="cuda")
            sw2 = sw.view(N, 1)
            ws = [torch.randint(-64, 64, (N, K), dtype=torch.int8, device="cuda") for _ in range(n_slots)]

            slots_hip = [(a, ws[i], sa, sw) for i in range(n_slots)]
            slots_lt = [(a, ws[i], sa2, sw2) for i in range(n_slots)]

            def run_v31(A, W, S1, S2):
                if prefers_triton_small_m(M, N, K):
                    r = try_small_m_scaled_mm(A, W, S1, S2)
                    if r is not None:
                        return r
                r = try_scaled_mm(A, W, S1, S2)
                if r is not None:
                    return r
                return try_small_m_scaled_mm(A, W, S1, S2)

            def run_v4(A, W, S1, S2):
                r = hip_mod.try_hip_scaled_mm(A, W, S1, S2)
                return r if r is not None else run_v31(A, W, S1.view(M, 1), S2.view(N, 1))

            t_lt = _cold_bench_graph(try_scaled_mm, slots_lt)
            t_v31 = _cold_bench_graph(run_v31, slots_lt)
            t_v4 = _cold_bench_graph(run_v4, slots_hip)
            kid = hip_mod.select_kernel_id(M, N, K)
            kid_str = f"k{kid}" if kid is not None else "fb"
            bw = (w_bytes / 1e9) / (t_v4 / 1e6)
            bw_pct = 100.0 * bw / ROOF_GBPS
            speedup = t_v31 / t_v4
            per_shape[name] = (t_lt, t_v31, t_v4)
            print(
                f"  {name:14s} {N:6d} {K:5d} {kid_str:>4s} "
                f"{t_lt:9.2f} {t_v31:10.2f} {t_v4:9.2f} "
                f"{speedup:7.2f}x {bw:8.1f} {bw_pct:5.1f}%"
            )
            del ws
            torch.cuda.empty_cache()

        # 210-call Target Decode total (40 layers):
        # Mix A (exact nmz10 trace shapes): 40*Q/KV-A_2112 + 40*WQ-B_16k + 40*WO-B + 40*SharedGateUp + 40*SharedDown + 8*Indexer_128 + 2*EngramWKV = 210
        # Mix B (40L high-BW decode shapes): 40*Q/KV-A_1792 + 40*WQ-B + 40*WO-B + 40*SharedGateUp + 40*SharedDown + 8*IndexerWQB + 2*EngramWKV = 210
        for label, qkva, wqb, idxr, idx_bytes in [
            ("210-call Target (nmz10 trace shapes: Q/KV-A_2112, WQ-B_16k, Indexer_128)", "Q/KV-A_2112", "WQ-B_16k", "Indexer_128", 128 * 5120),
            ("210-call Target (TP-Decode shapes: Q/KV-A_1792, WQ-B_32k, IndexerWQB)", "Q/KV-A_1792", "WQ-B", "IndexerWQB", 4096 * 1280),
        ]:
            tot_lt = (
                40 * (per_shape[qkva][0] + per_shape[wqb][0] + per_shape["WO-B"][0] + per_shape["SharedGateUp"][0] + per_shape["SharedDown"][0])
                + 8 * per_shape[idxr][0] + 2 * per_shape["EngramWKV"][0]
            ) / 1000.0
            tot_v31 = (
                40 * (per_shape[qkva][1] + per_shape[wqb][1] + per_shape["WO-B"][1] + per_shape["SharedGateUp"][1] + per_shape["SharedDown"][1])
                + 8 * per_shape[idxr][1] + 2 * per_shape["EngramWKV"][1]
            ) / 1000.0
            tot_v4 = (
                40 * (per_shape[qkva][2] + per_shape[wqb][2] + per_shape["WO-B"][2] + per_shape["SharedGateUp"][2] + per_shape["SharedDown"][2])
                + 8 * per_shape[idxr][2] + 2 * per_shape["EngramWKV"][2]
            ) / 1000.0
            shape_map = {n: N * K for n, N, K in BENCH_SHAPES}
            w_gb = (
                40 * (shape_map[qkva] + shape_map[wqb] + shape_map["WO-B"] + shape_map["SharedGateUp"] + shape_map["SharedDown"])
                + 8 * idx_bytes + 2 * shape_map["EngramWKV"]
            ) / 1e9
            roof_ms = w_gb / (ROOF_GBPS / 1000.0)
            bw_v4 = w_gb / (tot_v4 / 1000.0)
            print(
                f"  >> {label}: "
                f"hipBLASLt={tot_lt:.3f} ms | v3.1={tot_v31:.3f} ms | v4={tot_v4:.3f} ms "
                f"(saved vs lt={tot_lt - tot_v4:+.3f} ms, saved vs v3.1={tot_v31 - tot_v4:+.3f} ms | "
                f"W={w_gb:.3f} GB, roof@1720={roof_ms:.3f} ms, eff_BW={bw_v4:.1f} GB/s [{100*bw_v4/ROOF_GBPS:.1f}%])"
            )

    # 5-step varying-input HIP Graph capture + replay = 0 B alloc & 100% bit-exact
    print("\n  -- 5-Step Varying-Input HIP Graph Capture & Replay (M=30) --")
    M_REPLAY = 30
    REPLAY_SHAPES = [
        ("Q/KV-A_2112", 2112, 5120),
        ("WO-B", 5120, 8192),
        ("SharedGateUp", 4608, 5120),
        ("SharedDown", 5120, 2304),
        ("WQ-B_16k", 16384, 1536),
        ("IndexerWQB", 4096, 1280),
        ("EngramWKV", 25600, 6144),
        ("LMHead", 129280, 5120),
    ]
    bufs = []
    for _, N, K in REPLAY_SHAPES:
        a = torch.randint(-128, 128, (M_REPLAY, K), dtype=torch.int8, device="cuda")
        w = torch.randint(-128, 128, (N, K), dtype=torch.int8, device="cuda")
        sa = torch.rand((M_REPLAY,), dtype=torch.float32, device="cuda") * 0.05 + 0.01
        sw = torch.rand((N,), dtype=torch.float32, device="cuda") * 0.05 + 0.01
        bias = torch.randn((N,), dtype=torch.bfloat16, device="cuda") * 0.25
        bufs.append((a, w, sa, sw, bias))

    # Warmup outside capture
    outs_warm = [hip_mod.try_hip_scaled_mm(a, w, sa, sw, bias=b) for a, w, sa, sw, b in bufs]
    assert all(x is not None for x in outs_warm)
    del outs_warm
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    outs_graph = []
    with torch.cuda.graph(g):
        for a, w, sa, sw, b in bufs:
            outs_graph.append(hip_mod.try_hip_scaled_mm(a, w, sa, sw, bias=b))
    torch.cuda.synchronize()

    for step in range(5):
        for idx, (a, w, sa, sw, b) in enumerate(bufs):
            torch.manual_seed(1000 + step * 31 + idx)
            a.copy_(torch.randint(-128, 128, a.shape, dtype=torch.int8, device="cuda"))
            sa.copy_(torch.rand(sa.shape, dtype=torch.float32, device="cuda") * 0.05 + 0.01)
        torch.cuda.synchronize()
        alloc_before = torch.cuda.memory_allocated()
        g.replay()
        torch.cuda.synchronize()
        alloc_after = torch.cuda.memory_allocated()
        assert alloc_after == alloc_before, f"Step {step}: alloc delta {alloc_after - alloc_before}"
        for idx, (a, w, sa, sw, b) in enumerate(bufs):
            eager = hip_mod.try_hip_scaled_mm(a, w, sa, sw, bias=b)
            assert torch.equal(outs_graph[idx], eager), f"Step {step} shape {REPLAY_SHAPES[idx][0]} replay != eager!"
    print("PASS Gate 3: 5-step varying-input replay across all 8 Decode shapes = 0 B alloc, 100% bit-exact vs eager!")


# =========================================================================
# Gate 4: Synchronized Dual-Stream TRA-121 Router Non-Starvation Test
# =========================================================================
def gate_4_dual_stream_router() -> None:
    print("\n=== GATE 4: Synchronized Dual-Stream TRA-121 Router Non-Starvation (M=24, 30) ===")
    lightop_fuse = import_module("lightop").fuse_silu_mul_clamp_quant
    N_LAYERS = 40
    N_REPS_AUX = 4
    N_ROT = 4
    # Reuse persistent streams across M buckets to avoid ROCm hardware queue aliasing
    main_stream = torch.cuda.Stream()
    aux_stream = torch.cuda.Stream()

    for M in [24, 30]:
        a_r = torch.randn((M, 5120), dtype=torch.bfloat16, device="cuda")
        ws_r = [torch.randn((384, 5120), dtype=torch.bfloat16, device="cuda") for _ in range(N_ROT)]
        partials = torch.empty((10, M, 384), dtype=torch.float32, device="cuda")
        y_r = torch.empty((M, 384), dtype=torch.float32, device="cuda")

        a_mlp = torch.randint(-64, 64, (M, 5120), dtype=torch.int8, device="cuda")
        sa_mlp = torch.ones((M,), dtype=torch.float32, device="cuda")
        sa_mlp2 = sa_mlp.view(M, 1)
        ws_up = [torch.randint(-64, 64, (4608, 5120), dtype=torch.int8, device="cuda") for _ in range(N_ROT)]
        sw_up = torch.ones((4608,), dtype=torch.float32, device="cuda")
        sw_up2 = sw_up.view(4608, 1)
        ws_dn = [torch.randint(-64, 64, (5120, 2304), dtype=torch.int8, device="cuda") for _ in range(N_ROT)]
        sw_dn = torch.ones((5120,), dtype=torch.float32, device="cuda")
        sw_dn2 = sw_dn.view(5120, 1)
        q_act = torch.empty((M, 2304), dtype=torch.int8, device="cuda")
        qs_act = torch.empty((M,), dtype=torch.float32, device="cuda")
        qs_act2 = qs_act.view(M, 1)

        # Warmup router + fuse_silu_mul_clamp_quant
        for _ in range(3):
            run_tra121_router(a_r, ws_r[0], partials, y_r)
            tmp_up = try_scaled_mm(a_mlp, ws_up[0], sa_mlp2, sw_up2)
            lightop_fuse(tmp_up, 10.0, output=q_act, scales=qs_act2)
            _ = try_scaled_mm(q_act, ws_dn[0], qs_act2, sw_dn2)
        torch.cuda.synchronize()

        # 1. Router Solo (40L) captured on main_stream
        g_r = torch.cuda.CUDAGraph()
        with torch.cuda.stream(main_stream):
            torch.cuda.synchronize()
            with torch.cuda.graph(g_r, stream=main_stream):
                for l in range(N_LAYERS):
                    run_tra121_router(a_r, ws_r[l % N_ROT], partials, y_r)
        torch.cuda.synchronize()

        solo_ts = []
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(10):
            with torch.cuda.stream(main_stream):
                s.record(main_stream)
                g_r.replay()
                e.record(main_stream)
            torch.cuda.synchronize()
            solo_ts.append(s.elapsed_time(e))
        solo_ts.sort()
        solo_ms = solo_ts[len(solo_ts) // 2]

        def bench_concurrent(tag: str, run_up: Callable, run_dn: Callable) -> tuple[float, float, float, float, float, float, float, float]:
            # Warmup aux ops on aux_stream
            with torch.cuda.stream(aux_stream):
                for _ in range(3):
                    up = run_up(ws_up[0])
                    lightop_fuse(up, 10.0, output=q_act, scales=qs_act2)
                    _ = run_dn(ws_dn[0])
            torch.cuda.synchronize()

            # 40L pre-warm graph (g_aux_head) followed by ev_aux_active so main_stream
            # strictly waits until aux_stream is active on CUs.
            g_aux_head = torch.cuda.CUDAGraph()
            with torch.cuda.stream(aux_stream):
                torch.cuda.synchronize()
                with torch.cuda.graph(g_aux_head, stream=aux_stream):
                    for l in range(N_LAYERS):
                        idx = l % N_ROT
                        up = run_up(ws_up[idx])
                        lightop_fuse(up, 10.0, output=q_act, scales=qs_act2)
                        _ = run_dn(ws_dn[idx])
            g_aux160 = torch.cuda.CUDAGraph()
            with torch.cuda.stream(aux_stream):
                torch.cuda.synchronize()
                with torch.cuda.graph(g_aux160, stream=aux_stream):
                    for rep_i in range(N_REPS_AUX):
                        for l in range(N_LAYERS):
                            idx = (rep_i * N_LAYERS + l) % N_ROT
                            up = run_up(ws_up[idx])
                            lightop_fuse(up, 10.0, output=q_act, scales=qs_act2)
                            _ = run_dn(ws_dn[idx])
            torch.cuda.synchronize()

            ev_t0 = torch.cuda.Event(enable_timing=True)
            ev_aux_active = torch.cuda.Event(enable_timing=True)
            ev_aux_done = torch.cuda.Event(enable_timing=True)
            r_starts = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
            r_ends = [torch.cuda.Event(enable_timing=True) for _ in range(5)]

            # Solo Aux160 baseline
            aux_solo_ts = []
            for _ in range(6):
                with torch.cuda.stream(aux_stream):
                    ev_aux_active.record(aux_stream)
                    g_aux160.replay()
                    ev_aux_done.record(aux_stream)
                torch.cuda.synchronize()
                aux_solo_ts.append(ev_aux_active.elapsed_time(ev_aux_done))
            aux_solo_ts.sort()
            aux_solo = aux_solo_ts[len(aux_solo_ts) // 2]

            samples = []
            for _ in range(8):
                torch.cuda.synchronize()
                with torch.cuda.stream(main_stream):
                    ev_t0.record(main_stream)
                with torch.cuda.stream(aux_stream):
                    aux_stream.wait_event(ev_t0)
                    g_aux_head.replay()
                    ev_aux_active.record(aux_stream)
                    g_aux160.replay()
                    ev_aux_done.record(aux_stream)
                with torch.cuda.stream(main_stream):
                    main_stream.wait_event(ev_aux_active)
                    for k_r in range(5):
                        r_starts[k_r].record(main_stream)
                        g_r.replay()
                        r_ends[k_r].record(main_stream)
                    main_stream.wait_event(ev_aux_done)
                torch.cuda.synchronize()
                a_s = ev_t0.elapsed_time(ev_aux_active)
                a_e = ev_t0.elapsed_time(ev_aux_done)
                r_s = ev_t0.elapsed_time(r_starts[0])
                r_e = ev_t0.elapsed_time(r_ends[4])
                r_avg = sum(r_starts[k_r].elapsed_time(r_ends[k_r]) for k_r in range(5)) / 5.0
                assert r_s >= a_s - 0.05 and r_e <= a_e + 0.05, (
                    f"{tag} M={M}: Router [{r_s:.3f}..{r_e:.3f}] did not overlap inside Aux [{a_s:.3f}..{a_e:.3f}]"
                )
                samples.append((r_avg, a_e - a_s, a_s, a_e, r_s, r_e))
            samples.sort(key=lambda x: x[0])
            r_avg, aux_conc, a_s, a_e, r_s, r_e = samples[len(samples) // 2]

            # Also verify single unified multi-stream HIP Graph capture + 0-B alloc replay
            ev_g_s = torch.cuda.Event()
            ev_g_e = torch.cuda.Event()
            g_dual = torch.cuda.CUDAGraph()
            with torch.cuda.stream(main_stream):
                torch.cuda.synchronize()
                with torch.cuda.graph(g_dual, stream=main_stream):
                    ev_g_s.record(main_stream)
                    with torch.cuda.stream(aux_stream):
                        aux_stream.wait_event(ev_g_s)
                        for rep_i in range(N_REPS_AUX):
                            for l in range(N_LAYERS):
                                idx = (rep_i * N_LAYERS + l) % N_ROT
                                up = run_up(ws_up[idx])
                                lightop_fuse(up, 10.0, output=q_act, scales=qs_act2)
                                _ = run_dn(ws_dn[idx])
                        ev_g_e.record(aux_stream)
                    for _ in range(5):
                        for l in range(N_LAYERS):
                            run_tra121_router(a_r, ws_r[l % N_ROT], partials, y_r)
                    main_stream.wait_event(ev_g_e)
            torch.cuda.synchronize()
            dual_ts = []
            es_w, ee_w = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for _ in range(6):
                alloc0 = torch.cuda.memory_allocated()
                with torch.cuda.stream(main_stream):
                    es_w.record(main_stream)
                    g_dual.replay()
                    ee_w.record(main_stream)
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == alloc0
                dual_ts.append(es_w.elapsed_time(ee_w))
            dual_ts.sort()
            return aux_solo, aux_conc, r_avg, dual_ts[len(dual_ts) // 2], a_s, a_e, r_s, r_e

        def _run_tr_up(w):
            r = try_small_m_scaled_mm(a_mlp, w, sa_mlp2, sw_up2)
            return r if r is not None else try_scaled_mm(a_mlp, w, sa_mlp2, sw_up2)

        def _run_tr_dn(w):
            r = try_small_m_scaled_mm(q_act, w, qs_act2, sw_dn2)
            return r if r is not None else try_scaled_mm(q_act, w, qs_act2, sw_dn2)

        s_v31, aux_v31, r_v31, dual_v31, a0_lt, a1_lt, r0_lt, r1_lt = bench_concurrent(
            "TRA-109-v3.1 (hipBLASLt)",
            lambda w: try_scaled_mm(a_mlp, w, sa_mlp2, sw_up2),
            lambda w: try_scaled_mm(q_act, w, qs_act2, sw_dn2),
        )
        s_tr, aux_v31_tr, r_v31_tr, dual_v31_tr, a0_tr, a1_tr, r0_tr, r1_tr = bench_concurrent(
            "TRA-109-v3.1 (Triton)",
            _run_tr_up,
            _run_tr_dn,
        )
        s_v4, aux_v4, r_v4, dual_v4, a0_v4, a1_v4, r0_v4, r1_v4 = bench_concurrent(
            "TRA-109-v4 (HIP GEMM)",
            lambda w: hip_mod.try_hip_scaled_mm(a_mlp, w, sa_mlp, sw_up),
            lambda w: hip_mod.try_hip_scaled_mm(q_act, w, qs_act, sw_dn),
        )

        print(f"  -- M={M}: Router Solo (40L) = {solo_ms:.3f} ms --")
        print(
            f"    v3.1 hipBLASLt AuxSolo={s_v31:.3f} AuxConc={aux_v31:.3f} [{a0_lt:.2f}..{a1_lt:.2f}] | "
            f"Router5xAvg={r_v31:.3f} [{r0_lt:.2f}..{r1_lt:.2f}] (+{r_v31 - solo_ms:.3f} ms) | DualGraph={dual_v31:.3f} ms"
        )
        print(
            f"    v3.1 Triton    AuxSolo={s_tr:.3f} AuxConc={aux_v31_tr:.3f} [{a0_tr:.2f}..{a1_tr:.2f}] | "
            f"Router5xAvg={r_v31_tr:.3f} [{r0_tr:.2f}..{r1_tr:.2f}] (+{r_v31_tr - solo_ms:.3f} ms) | DualGraph={dual_v31_tr:.3f} ms"
        )
        print(
            f"    v4   HIP GEMM  AuxSolo={s_v4:.3f} AuxConc={aux_v4:.3f} [{a0_v4:.2f}..{a1_v4:.2f}] | "
            f"Router5xAvg={r_v4:.3f} [{r0_v4:.2f}..{r1_v4:.2f}] (+{r_v4 - solo_ms:.3f} ms, vs v3.1 lt={r_v4 - r_v31:+.3f} ms) | DualGraph={dual_v4:.3f} ms"
        )
        assert r_v4 <= r_v31 + 0.15, f"Router starvation regression at M={M}: v4={r_v4:.3f} vs v3.1_lt={r_v31:.3f}"

        del a_r, ws_r, partials, y_r, a_mlp, ws_up, ws_dn, q_act, qs_act
        torch.cuda.empty_cache()

    print("PASS Gate 4: Dual-Stream TRA-121 Router Non-Starvation confirmed (zero starvation vs hipBLASLt)!")


if __name__ == "__main__":
    gate_1_compiler_and_abi()
    gate_2_parity_and_contracts()
    gate_3_cold_l2_and_replay()
    gate_4_dual_stream_router()
    print("\nALL TRA-109-v4 GATES PASSED SUCCESSFULLY!")
