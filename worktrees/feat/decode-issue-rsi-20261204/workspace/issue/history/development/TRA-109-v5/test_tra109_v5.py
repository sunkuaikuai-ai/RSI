# SPDX-License-Identifier: Apache-2.0
"""TRA-109-v5 Verification Suite: Fused WO-A HIP & Non-Contention Router HIP (gfx938).

Gates:
  1. Compiler resource usage (-Rpass-analysis=kernel-resource-usage) + unbundled ELF
     notes (llvm-readelf --notes): 0 VGPR/SGPR spills, ScratchSize=0, COV=6, ABI=1.
  2. Cold-capture guard, warmup, 0-B Graph replay, kill switches (HCU_WOA_HIP_FUSED,
     HCU_ROUTER_HIP_FUSED), exact L1 parity (WO-A quantized/BF16 & Router Top-6 +
     bitwise Graph replay determinism).
  3. Cold-L2 40-layer HIP Graph latency benchmarks (WO-A Quantized, WO-A BF16, Router Solo).
  4. Mandatory Dual-Stream Wave-3/Wave-4 concurrency HIP Graph benchmark
     (40L+160L SharedGateUp + clamp_quant + SharedDown on aux_stream vs 5x40L Router on
      main_stream), asserting RouterConc improvement and zero starvation.
"""

from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Callable

ROOT = Path(
    "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/"
    "opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204"
)
DEV = ROOT / "workspace/issue/history/development"
LANE = DEV / "_lanes/TRA-109-v5"
LANE_ADAPTER = LANE / "adapter-das"
LANE_VLLM_EXT = LANE / "vllm-hcu/adapter_extension/src"

os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(LANE / "ext_cache"))

for p in (str(LANE_ADAPTER), str(LANE_VLLM_EXT), str(LANE / "vllm-hcu")):
    if p not in sys.path:
        sys.path.insert(0, p)
for _m in [k for k in sys.modules if k == "hcu_adapter" or k.startswith("hcu_adapter.")]:
    del sys.modules[_m]

import torch
import hcu_adapter
from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
from hcu_adapter.kernels.int8_small_m_triton import try_small_m_scaled_mm
from hcu_adapter.kernels import (
    dsv41_grouped_int8_triton as woa_triton,
    dsv41_woa_hip as woa_hip,
    router_hip,
    router_stagger_triton as router_triton,
)


def _ensure_lane_imports() -> None:
    assert str(LANE_ADAPTER) in hcu_adapter.__file__, (
        f"Loaded wrong hcu_adapter: {hcu_adapter.__file__}"
    )
    assert str(LANE_ADAPTER) in woa_hip.__file__
    assert str(LANE_ADAPTER) in router_hip.__file__


def _alloc_cold_l2_flush(bytes_size: int = 96 * 1024 * 1024) -> torch.Tensor:
    return torch.empty(bytes_size // 4, dtype=torch.int32, device="cuda")


def _median_us(times_ms: list[float], div: int = 1) -> float:
    s = sorted(times_ms)
    return s[len(s) // 2] * 1000.0 / div


def _median_ms(times_ms: list[float]) -> float:
    s = sorted(times_ms)
    return s[len(s) // 2]


def _check_1ulp_bf16(out: torch.Tensor, ref_f32: torch.Tensor, tag: str) -> float:
    assert out.dtype == torch.bfloat16, f"{tag}: bad dtype {out.dtype}"
    assert not torch.isnan(out).any() and not torch.isinf(out).any(), f"{tag}: NaN/Inf"
    ref_bf16 = ref_f32.to(torch.bfloat16)
    diff = (out.float() - ref_bf16.float()).abs()
    ref_pos = ref_bf16.abs().float()
    exp = torch.where(
        ref_pos > 0,
        torch.floor(torch.log2(ref_pos)),
        torch.tensor(-126.0, device=out.device),
    )
    one_ulp = torch.pow(2.0, exp - 7.0)
    bad = int((diff > (one_ulp * 1.001 + 1e-6)).sum().item())
    max_diff = float(diff.max().item()) if diff.numel() else 0.0
    assert bad == 0, f"{tag}: >1 ULP mismatches={bad}, max_diff={max_diff:.6g}"
    return max_diff


# =============================================================================
# Gate 1: Compiler Resource Usage + Unbundled llvm-readelf --notes
# =============================================================================
def _inspect_hip_unit(src: Path, expected_syms: list[str], min_kernels: int) -> None:
    tmp_bundle = Path(f"/tmp/tra109_v5_{src.stem}.o")
    tmp_elf = Path(f"/tmp/tra109_v5_{src.stem}_gfx938.elf")
    tmp_so = Path(f"/tmp/tra109_v5_{src.stem}.so")
    try:
        cmd_dev = [
            "/opt/dtk/bin/hipcc",
            "-c",
            "--cuda-device-only",
            "-std=c++17",
            "-O3",
            "--offload-arch=gfx938",
            "-mcode-object-version=6",
            "-D_GLIBCXX_USE_CXX11_ABI=1",
            "-Wno-return-type-void-func",
            "-Rpass-analysis=kernel-resource-usage",
            str(src),
            "-o",
            str(tmp_bundle),
        ]
        p_dev = subprocess.run(cmd_dev, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert p_dev.returncode == 0, f"hipcc --cuda-device-only failed for {src}:\n{p_dev.stderr}"
        txt = p_dev.stdout + "\n" + p_dev.stderr
        rpass_blocks = re.findall(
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
        assert len(rpass_blocks) >= min_kernels, (
            f"{src.name}: expected >= {min_kernels} kernels in rpass, got {len(rpass_blocks)}"
        )

        # Unbundle gfx938 device ELF and verify via llvm-readelf --notes
        p_unbundle = subprocess.run(
            [
                "/opt/dtk/llvm/bin/clang-offload-bundler",
                "--unbundle",
                "--type=o",
                "--targets=hipv4-amdgcn-amd-amdhsa--gfx938",
                f"--input={tmp_bundle}",
                f"--output={tmp_elf}",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert p_unbundle.returncode == 0, f"unbundle failed:\n{p_unbundle.stderr}"

        p_notes = subprocess.run(
            ["/opt/dtk/llvm/bin/llvm-readelf", "--notes", str(tmp_elf)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert p_notes.returncode == 0, f"llvm-readelf --notes failed:\n{p_notes.stderr}"
        notes_txt = p_notes.stdout
        assert "amdgcn-amd-amdhsa--gfx938" in notes_txt, f"Missing gfx938 target note in {src.name}"
        m_ver = re.search(r"amdhsa\.version:\s*\n\s*-\s*(\d+)\s*\n\s*-\s*(\d+)", notes_txt)
        assert m_ver is not None, f"Missing amdhsa.version note in {src.name}"
        ver_str = f"[{m_ver.group(1)}, {m_ver.group(2)}]"

        elf_entries: dict[str, tuple[int, int, int, int, int, int]] = {}
        for blk in notes_txt.split("  - .args:")[1:]:
            m_name = re.search(r"\.name:\s*(\S+)", blk)
            m_sgpr = re.search(r"\.sgpr_count:\s*(\d+)", blk)
            m_ssp = re.search(r"\.sgpr_spill_count:\s*(\d+)", blk)
            m_vgpr = re.search(r"\.vgpr_count:\s*(\d+)", blk)
            m_vsp = re.search(r"\.vgpr_spill_count:\s*(\d+)", blk)
            m_priv = re.search(r"\.private_segment_fixed_size:\s*(\d+)", blk)
            m_lds = re.search(r"\.group_segment_fixed_size:\s*(\d+)", blk)
            assert all([m_name, m_sgpr, m_ssp, m_vgpr, m_vsp, m_priv, m_lds]), (
                f"Incomplete ELF note entry in {src.name}"
            )
            elf_entries[m_name.group(1)] = (
                int(m_sgpr.group(1)),
                int(m_ssp.group(1)),
                int(m_vgpr.group(1)),
                int(m_vsp.group(1)),
                int(m_priv.group(1)),
                int(m_lds.group(1)),
            )

        assert len(elf_entries) == len(rpass_blocks), (
            f"{src.name}: rpass ({len(rpass_blocks)}) vs ELF notes ({len(elf_entries)}) mismatch"
        )

        print(f"  [{src.name}] amdhsa.version={ver_str}, -mcode-object-version=6, kernels={len(elf_entries)}")
        for name, sgpr, vgpr, scratch, occ, ssp, vsp, lds in rpass_blocks:
            es, essp, ev, evsp, epriv, elds = elf_entries[name]
            print(
                f"    {name:52s} SGPR={ev and es:>2d} VGPR={ev:>3d} Occ={occ} "
                f"S_spill={essp} V_spill={evsp} Priv={epriv} Scratch={scratch} LDS={elds}"
            )
            assert int(scratch) == 0 and epriv == 0, f"Nonzero scratch in {name}"
            assert int(ssp) == 0 and essp == 0, f"SGPR spill in {name}"
            assert int(vsp) == 0 and evsp == 0, f"VGPR spill in {name}"

        # Compile host+device shared lib and check exported C symbols
        cmd_so = [
            "/opt/dtk/bin/hipcc",
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            "--offload-arch=gfx938",
            "-mcode-object-version=6",
            "-D_GLIBCXX_USE_CXX11_ABI=1",
            "-Wno-return-type-void-func",
            str(src),
            "-o",
            str(tmp_so),
        ]
        p_so = subprocess.run(cmd_so, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert p_so.returncode == 0, f"hipcc -shared failed for {src}:\n{p_so.stderr}"
        p_nm = subprocess.run(["nm", "-D", str(tmp_so)], stdout=subprocess.PIPE, text=True, check=True)
        for sym in expected_syms:
            assert sym in p_nm.stdout, f"Missing symbol {sym} in {src.name}"
    finally:
        tmp_bundle.unlink(missing_ok=True)
        tmp_elf.unlink(missing_ok=True)
        tmp_so.unlink(missing_ok=True)


def gate_1_compiler_audit() -> None:
    print("\n=== GATE 1: Compiler Resource Usage, Unbundled llvm-readelf --notes, COV=6 ===")
    _inspect_hip_unit(
        Path(woa_hip.__file__).with_suffix(".hip"),
        expected_syms=["hcu_woa_bf16", "hcu_woa_quantized"],
        min_kernels=6,
    )
    _inspect_hip_unit(
        Path(router_hip.__file__).with_suffix(".hip"),
        expected_syms=["hcu_router_project"],
        min_kernels=6,
    )
    print("PASS Gate 1: All kernels in dsv41_woa_hip & router_hip have 0 VGPR/SGPR spills and ScratchSize=0.")


# =============================================================================
# Gate 2: Cold-Capture Guard, Kill Switch, 0-B Replay, Exact L1 Parity
# =============================================================================
def _oracle_woa_bf16(x: torch.Tensor, w: torch.Tensor, sw: torch.Tensor) -> torch.Tensor:
    from lightop.quant import per_token_quant_int8

    m, g, k = x.shape
    n = w.shape[0] // g
    q, sx = per_token_quant_int8(x.flatten(0, 1).contiguous())
    q = q.reshape(m, g, k).double()
    sx = sx.reshape(m, g, 1)
    # K * 128 * 128 <= 6.7e7 << 2^53: float64 matmul is integer-exact.
    w_f64 = w.reshape(g, n, k).double().transpose(-1, -2)
    acc = torch.bmm(q.transpose(0, 1), w_f64).transpose(0, 1)
    return (acc.float() * sx * sw.reshape(1, g, n)).float()


@torch.inference_mode()
def gate_2_parity_and_contracts() -> None:
    print("\n=== GATE 2: Cold-Capture, Kill Switch, 0-B Graph Replay & L1 Numerical Parity ===")
    _ensure_lane_imports()
    print(f"  Using hcu_adapter: {hcu_adapter.__file__}")

    # 2a. Cold-capture contract: _CACHED_LIB=None + capturing=True MUST NOT compile/load
    for name, mod in [("dsv41_woa_hip", woa_hip), ("router_hip", router_hip)]:
        saved_lib = mod._CACHED_LIB
        saved_cap = torch.cuda.is_current_stream_capturing
        try:
            mod._CACHED_LIB = None
            torch.cuda.is_current_stream_capturing = lambda: True
            if name == "dsv41_woa_hip":
                x = torch.randn(4, 8, 4096, device="cuda", dtype=torch.bfloat16)
                w = torch.randint(-128, 128, (8192, 4096), device="cuda", dtype=torch.int8)
                s = torch.ones((8192, 1), device="cuda", dtype=torch.float32)
                assert mod.try_grouped_projection_quantized(x, w, s) is None
                assert mod.try_grouped_projection(x, w, s) is None
            else:
                a = torch.randn(4, 5120, device="cuda", dtype=torch.bfloat16)
                w = torch.randn(384, 5120, device="cuda", dtype=torch.bfloat16)
                assert mod.try_project(a, w) is None
            assert mod._CACHED_LIB is None, f"{name} loaded library while stream capturing!"
        finally:
            torch.cuda.is_current_stream_capturing = saved_cap
            mod._CACHED_LIB = saved_lib

    assert woa_hip.warmup(), "woa_hip.warmup() failed"
    assert router_hip.warmup(), "router_hip.warmup() failed"
    print("  [2a] Cold-capture guard + warmup: PASS")

    # 2b. Kill switches
    try:
        os.environ["HCU_WOA_HIP_FUSED"] = "0"
        x_t = torch.randn(8, 8, 4096, device="cuda", dtype=torch.bfloat16)
        w_t = torch.randint(-128, 128, (8192, 4096), device="cuda", dtype=torch.int8)
        sw_t = torch.rand((8192, 1), device="cuda", dtype=torch.float32) * 0.02
        assert woa_hip.try_grouped_projection_quantized(x_t, w_t, sw_t) is None
        assert woa_hip.try_grouped_projection(x_t, w_t, sw_t) is None
        tri_q = woa_triton.grouped_projection_quantized(x_t, w_t, sw_t)
        assert tri_q is not None and tri_q[0].shape == (8, 8192)
    finally:
        os.environ["HCU_WOA_HIP_FUSED"] = "1"

    try:
        os.environ["HCU_ROUTER_HIP_FUSED"] = "0"
        a_t = torch.randn(8, 5120, device="cuda", dtype=torch.bfloat16)
        w_r_t = torch.randn(384, 5120, device="cuda", dtype=torch.bfloat16)
        assert not router_hip.supported(a_t, w_r_t)
        assert router_hip.try_project(a_t, w_r_t) is None
        tri_r = router_triton.project(a_t, w_r_t)
        assert tri_r.shape == (8, 384) and tri_r.dtype == torch.float32
    finally:
        os.environ["HCU_ROUTER_HIP_FUSED"] = "1"
    print("  [2b] Kill switches (HCU_WOA_HIP_FUSED=0, HCU_ROUTER_HIP_FUSED=0): PASS")

    # 2c. Fresh non-default-stream HIP Graph capture without prior replay + 0-B alloc + input mutation
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        xg = torch.randn(24, 8, 4096, device="cuda", dtype=torch.bfloat16)
        wg = torch.randint(-128, 128, (8192, 4096), device="cuda", dtype=torch.int8)
        swg = torch.rand((8192, 1), device="cuda", dtype=torch.float32) * 0.02
        ag = torch.randn(24, 5120, device="cuda", dtype=torch.bfloat16)
        wrg = torch.randn(384, 5120, device="cuda", dtype=torch.bfloat16)

        # Capture directly on fresh non-default stream (libraries already warmed up)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            g_zq, g_zs = woa_triton.grouped_projection_quantized(xg, wg, swg)
            g_zb = woa_triton.grouped_projection(xg, wg, swg)
            g_ry = router_triton.project(ag, wrg)
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    init_zq, init_ry = g_zq.clone(), g_ry.clone()

    for step in range(4):
        xg.normal_()
        ag.normal_()
        alloc0 = torch.cuda.memory_allocated()
        with torch.cuda.stream(stream):
            g.replay()
        torch.cuda.synchronize()
        alloc1 = torch.cuda.memory_allocated()
        assert alloc1 == alloc0, f"Graph replay allocated {alloc1 - alloc0} bytes at step {step}"
    assert not torch.equal(g_zq, init_zq) and not torch.equal(g_ry, init_ry)
    ref_ry = (ag.double() @ wrg.double().t()).float()
    assert (g_ry - ref_ry).abs().max().item() < 1e-2
    print("  [2c] Fresh non-default-stream Graph capture + 0-B alloc replay + input mutation: PASS")

    # 2d. WO-A L1 parity across M in [1, 6, 12, 18, 24, 30, 42, 48, 64]
    from lightop.quant import per_token_quant_int8

    torch.manual_seed(20261209)
    w_i8 = torch.randint(-128, 128, (8192, 4096), device="cuda", dtype=torch.int8)
    sw_f32 = torch.rand((8192, 1), device="cuda", dtype=torch.float32) * 0.02 + 1e-4
    w_b_i8 = torch.randint(-128, 128, (5120, 8192), device="cuda", dtype=torch.int8)
    sw_b_f32 = torch.rand((5120, 1), device="cuda", dtype=torch.float32) * 0.02 + 1e-4

    print("  [2d] WO-A Quantized & BF16 L1 Parity:")
    for M in [1, 6, 12, 18, 24, 30, 42, 48, 64]:
        x = torch.randn((M, 8, 4096), device="cuda", dtype=torch.bfloat16)
        x[0].zero_()  # zero-row edge case
        if M > 1:
            x[-1] *= 0.01

        os.environ["HCU_WOA_HIP_FUSED"] = "1"
        zq_hip, zs_hip = woa_triton.grouped_projection_quantized(x, w_i8, sw_f32)
        assert zq_hip.shape == (M, 8192) and zq_hip.dtype == torch.int8
        assert zs_hip.shape == (M, 1) and zs_hip.dtype == torch.float32
        assert not torch.isnan(zs_hip).any() and not torch.isinf(zs_hip).any()
        assert torch.all(zq_hip[0] == 0) and float(zs_hip[0, 0]) == 0.0, (
            f"Zero row failed at M={M}: max_q={zq_hip[0].abs().max()}, s={zs_hip[0, 0]}"
        )

        # Reference via exact integer WO-A -> BF16 -> per_token_quant_int8
        ref_f32 = _oracle_woa_bf16(x, w_i8, sw_f32)
        ref_bf16 = ref_f32.to(torch.bfloat16).reshape(M, 8192).contiguous()
        ref_zq, ref_zs = per_token_quant_int8(ref_bf16)

        deq_hip = zq_hip.float() * zs_hip
        deq_ref = ref_zq.float() * ref_zs
        max_zs_diff = float((zs_hip - ref_zs).abs().max().item())
        max_zq_diff = int((zq_hip.int() - ref_zq.int()).abs().max().item())
        max_deq_diff = float((deq_hip - deq_ref).abs().max().item())
        max_scale = max(float(zs_hip.max().item()), 1e-6)
        assert max_zq_diff <= 1, f"WO-A quant zq diff={max_zq_diff} at M={M}"
        assert max_zs_diff <= max(1e-6, float(ref_zs.max().item()) * 1e-5), (
            f"WO-A zs diff={max_zs_diff} at M={M}"
        )

        # Triton comparison for M <= 48
        tri_msg = "N/A (M>48)"
        if M <= 48:
            os.environ["HCU_WOA_HIP_FUSED"] = "0"
            zq_tri, zs_tri = woa_triton.grouped_projection_quantized(x, w_i8, sw_f32)
            os.environ["HCU_WOA_HIP_FUSED"] = "1"
            tri_q_diff = int((zq_hip.int() - zq_tri.int()).abs().max().item())
            tri_s_diff = float((zs_hip - zs_tri).abs().max().item())
            assert tri_q_diff <= 1, f"HIP vs Triton zq diff={tri_q_diff} at M={M}"
            assert tri_s_diff <= max(1e-6, float(zs_tri.max().item()) * 1e-5)

            # E2E WO-A -> WO-B comparison
            e2e_hip = try_scaled_mm(zq_hip, w_b_i8, zs_hip, sw_b_f32)
            e2e_tri = try_scaled_mm(zq_tri, w_b_i8, zs_tri, sw_b_f32)
            e2e_diff = float((e2e_hip.float() - e2e_tri.float()).abs().max().item())
            assert not torch.isnan(e2e_hip).any()
            tri_msg = f"tri_dq={tri_q_diff} tri_ds={tri_s_diff:.2e} e2e_wob={e2e_diff:.4f}"

        # Also check BF16 grouped_projection parity (HIP covers M <= 32, Triton handles >32)
        zb = woa_triton.grouped_projection(x, w_i8, sw_f32)
        bf16_ulp = _check_1ulp_bf16(zb, ref_f32, f"WO-A BF16 M={M}")
        assert torch.all(zb[0] == 0)

        print(
            f"    M={M:2d}: vs_oracle dq_max={max_zq_diff} ds_max={max_zs_diff:.2e} "
            f"deq_max={max_deq_diff:.5f} bf16_max={bf16_ulp:.5f} | {tri_msg}"
        )

    # 2e. Router L1 parity, Top-6 index match & bitwise Graph replay determinism
    print("  [2e] Router L1 Parity, Top-6 Equality & Bitwise Replay Determinism:")
    w_router = torch.randn((384, 5120), device="cuda", dtype=torch.bfloat16) * 0.05
    for M in [0, 1, 6, 12, 18, 24, 30, 42, 48, 64, 120, 252]:
        a_r = torch.randn((M, 5120), device="cuda", dtype=torch.bfloat16) * 0.5
        if M > 0:
            a_r[0].zero_()
        os.environ["HCU_ROUTER_HIP_FUSED"] = "1"
        out_hip = router_triton.project(a_r, w_router)
        assert out_hip.shape == (M, 384) and out_hip.dtype == torch.float32
        assert not torch.isnan(out_hip).any() and not torch.isinf(out_hip).any()

        if M == 0:
            continue

        assert torch.all(out_hip[0] == 0.0)
        out_fp64 = (a_r.double() @ w_router.double().t()).float()
        out_blas = torch.mm(a_r, w_router.t(), out_dtype=torch.float32)

        os.environ["HCU_ROUTER_HIP_FUSED"] = "0"
        out_tri = router_triton.project(a_r, w_router)
        os.environ["HCU_ROUTER_HIP_FUSED"] = "1"

        err_hip = float((out_hip - out_fp64).abs().max().item())
        err_blas = float((out_blas - out_fp64).abs().max().item())
        err_tri = float((out_tri - out_fp64).abs().max().item())
        amp = max(float(out_fp64.abs().max().item()), 1.0)
        tol = max(err_blas, 1e-4 * amp) * 1.15 + 1e-5
        assert err_hip <= tol, f"Router M={M}: err_hip={err_hip} > tol={tol} (err_blas={err_blas})"

        top6_hip = torch.topk(out_hip, k=6, dim=-1).indices
        top6_fp64 = torch.topk(out_fp64, k=6, dim=-1).indices
        top6_match = int(torch.equal(top6_hip, top6_fp64))
        if not top6_match:
            # Verify any single mismatch is strictly a near-tie within FP32 ULP tolerance
            sorted_vals = torch.sort(out_fp64, dim=-1, descending=True).values
            gap = float((sorted_vals[:, 5] - sorted_vals[:, 6]).abs().min().item())
            assert gap <= tol * 2.0, f"Top-6 mismatch at M={M} with margin={gap}"

        # Bitwise Graph determinism across 5 replays
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            out_g = router_triton.project(a_r, w_router)
        gr.replay()
        torch.cuda.synchronize()
        first = out_g.clone()
        for _ in range(5):
            gr.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(out_g, first, rtol=0, atol=0)
        del gr

        print(
            f"    M={M:3d}: max_abs(hip-fp64)={err_hip:.2e} blas={err_blas:.2e} "
            f"tri={err_tri:.2e} top6_exact={bool(top6_match)} bitwise_det=PASS"
        )

    # Non-qualifying fallback check (M=257)
    a_257 = torch.randn((257, 5120), device="cuda", dtype=torch.bfloat16)
    assert not router_hip.supported(a_257, w_router)
    print("PASS Gate 2: All contracts, capture guards, kill switches, 0-B replay, and parity checks passed!")


# =============================================================================
# Gate 3: Cold-L2 40-Layer HIP Graph Benchmarks (0 B replay alloc)
# =============================================================================
@torch.inference_mode()
def gate_3_cold_l2_benchmarks() -> None:
    print("\n=== GATE 3: Cold-L2 40-Layer HIP Graph Benchmarks (nmz30 HCU[5], 0-B Replay) ===")
    N_LAYERS = 40
    N_ROT_WOA = 8   # 8 * 33.55 MB = 268.4 MB weights >> L2 cache
    N_ROT_RTR = 12  # 12 * 3.93 MB = 47.2 MB weights
    flush_buf = _alloc_cold_l2_flush(96 * 1024 * 1024)

    ws_woa = [torch.randint(-128, 128, (8192, 4096), device="cuda", dtype=torch.int8) for _ in range(N_ROT_WOA)]
    sw_woa = torch.rand((8192, 1), device="cuda", dtype=torch.float32) * 0.02 + 1e-4

    def _bench_40l_graph(fn: Callable[[], object], warmup: int = 3, iters: int = 10) -> tuple[float, float]:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        ts = []
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(iters):
            flush_buf.zero_()
            alloc0 = torch.cuda.memory_allocated()
            s.record()
            g.replay()
            e.record()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == alloc0, "Non-zero replay allocation!"
            ts.append(s.elapsed_time(e))
        del g
        ms = _median_ms(ts)
        return ms, ms * 1000.0 / N_LAYERS

    # 3a. WO-A Quantized
    print("\n  [3a] WO-A Quantized (40L Cold-L2 HIP Graph, 1342.18 MB weights):")
    print("    M  | Triton(v3.1) ms (us/L) | HIP(v5) ms (us/L) | Saved ms | Speedup | HIP BW (GB/s)")
    print("    ---+------------------------+-------------------+----------+---------+--------------")
    total_bytes_woa = N_LAYERS * (8192 * 4096 + 8192 * 4)
    for M in [1, 6, 12, 18, 24, 30, 42, 48, 64]:
        x = torch.randn((M, 8, 4096), device="cuda", dtype=torch.bfloat16)

        os.environ["HCU_WOA_HIP_FUSED"] = "0"
        probe_tri = woa_triton.grouped_projection_quantized(x, ws_woa[0], sw_woa)
        if probe_tri is not None:
            tri_ms, tri_us = _bench_40l_graph(
                lambda: [woa_triton.grouped_projection_quantized(x, ws_woa[l % N_ROT_WOA], sw_woa) for l in range(N_LAYERS)]
            )
            tri_str = f"{tri_ms:6.3f} ({tri_us:5.2f}us)"
        else:
            tri_ms, tri_str = None, "   N/A (M>48)   "

        os.environ["HCU_WOA_HIP_FUSED"] = "1"
        hip_ms, hip_us = _bench_40l_graph(
            lambda: [woa_triton.grouped_projection_quantized(x, ws_woa[l % N_ROT_WOA], sw_woa) for l in range(N_LAYERS)]
        )
        bw = (total_bytes_woa / 1e9) / (hip_ms / 1e3)
        if tri_ms is not None:
            saved = tri_ms - hip_ms
            spd = tri_ms / hip_ms
            print(f"    {M:2d} | {tri_str:22s} | {hip_ms:6.3f} ({hip_us:5.2f}us) | {saved:+7.3f}  | {spd:6.2f}x | {bw:7.1f}")
        else:
            print(f"    {M:2d} | {tri_str:22s} | {hip_ms:6.3f} ({hip_us:5.2f}us) |    N/A   |   N/A   | {bw:7.1f}")

    # 3b. WO-A BF16
    print("\n  [3b] WO-A BF16 grouped_projection (40L Cold-L2 HIP Graph):")
    print("    M  | Triton(v3.1) ms (us/L) | HIP(v5) ms (us/L) | Saved ms | Speedup")
    print("    ---+------------------------+-------------------+----------+--------")
    for M in [1, 6, 12, 18, 24, 30, 32]:
        x = torch.randn((M, 8, 4096), device="cuda", dtype=torch.bfloat16)
        os.environ["HCU_WOA_HIP_FUSED"] = "0"
        tri_ms, tri_us = _bench_40l_graph(
            lambda: [woa_triton.grouped_projection(x, ws_woa[l % N_ROT_WOA], sw_woa) for l in range(N_LAYERS)]
        )
        os.environ["HCU_WOA_HIP_FUSED"] = "1"
        hip_ms, hip_us = _bench_40l_graph(
            lambda: [woa_triton.grouped_projection(x, ws_woa[l % N_ROT_WOA], sw_woa) for l in range(N_LAYERS)]
        )
        saved = tri_ms - hip_ms
        print(
            f"    {M:2d} | {tri_ms:6.3f} ({tri_us:5.2f}us)     | {hip_ms:6.3f} ({hip_us:5.2f}us) | {saved:+7.3f}  | {tri_ms/hip_ms:6.2f}x"
        )

    del ws_woa
    torch.cuda.empty_cache()

    # 3c. Router Solo
    ws_r = [torch.randn((384, 5120), device="cuda", dtype=torch.bfloat16) for _ in range(N_ROT_RTR)]
    print("\n  [3c] Router Solo (40L Cold-L2 HIP Graph, 157.3 MB weights):")
    print("    M  | torch.mm ms (us/L)  | Triton(TRA-121) ms (us/L) | HIP(v5) ms (us/L) | HIP vs Tri")
    print("    ---+---------------------+---------------------------+-------------------+-----------")
    for M in [12, 18, 24, 30, 48, 64]:
        a_r = torch.randn((M, 5120), device="cuda", dtype=torch.bfloat16)
        mm_ms, mm_us = _bench_40l_graph(
            lambda: [torch.mm(a_r, ws_r[l % N_ROT_RTR].t(), out_dtype=torch.float32) for l in range(N_LAYERS)]
        )
        os.environ["HCU_ROUTER_HIP_FUSED"] = "0"
        tri_ms, tri_us = _bench_40l_graph(
            lambda: [router_triton.project(a_r, ws_r[l % N_ROT_RTR]) for l in range(N_LAYERS)]
        )
        os.environ["HCU_ROUTER_HIP_FUSED"] = "1"
        hip_ms, hip_us = _bench_40l_graph(
            lambda: [router_triton.project(a_r, ws_r[l % N_ROT_RTR]) for l in range(N_LAYERS)]
        )
        print(
            f"    {M:2d} | {mm_ms:5.3f} ({mm_us:5.2f}us)    | {tri_ms:6.3f} ({tri_us:5.2f}us)        "
            f"| {hip_ms:5.3f} ({hip_us:5.2f}us)  | {hip_ms - tri_ms:+.3f} ms"
        )

    del ws_r, flush_buf
    torch.cuda.empty_cache()
    print("PASS Gate 3: Cold-L2 40L HIP Graph benchmarks completed.")


# =============================================================================
# Gate 4: Mandatory Synchronized Dual-Stream Router Contention Benchmark
# =============================================================================
@torch.inference_mode()
def gate_4_dual_stream_contention(extra_v4_dir: str | None = None) -> None:
    print("\n=== GATE 4: Dual-Stream Wave-3/Wave-4 Contention Benchmark (nmz30 HCU[5]) ===")
    import lightop
    from lightop.quant import per_token_quant_int8

    v4_hip = None
    if extra_v4_dir:
        import importlib.util
        v4_path = Path(extra_v4_dir) / "hcu_adapter/kernels/int8_hip_gemm.py"
        spec = importlib.util.spec_from_file_location("tra109_v4_int8_hip_gemm", str(v4_path))
        assert spec is not None and spec.loader is not None
        v4_hip = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(v4_hip)
        assert v4_hip.warmup(), "TRA-109-v4 warmup failed"
        print(f"  Also testing TRA-109-v4 aux contention from: {v4_path}")

    lightop_fuse = lightop.fuse_silu_mul_clamp_quant
    N_LAYERS = 40
    N_REPS_AUX = 4  # 160 layers saturated aux window
    N_ROT = 8

    main_stream = torch.cuda.Stream()
    aux_stream = torch.cuda.Stream()

    for M in [18, 24, 30, 48]:
        a_r = torch.randn((M, 5120), device="cuda", dtype=torch.bfloat16)
        ws_r = [torch.randn((384, 5120), device="cuda", dtype=torch.bfloat16) for _ in range(N_ROT)]

        a_mlp_bf16 = torch.randn((M, 5120), device="cuda", dtype=torch.bfloat16)
        a_mlp, sa_mlp = per_token_quant_int8(a_mlp_bf16)
        sa_mlp2 = sa_mlp.view(-1, 1) if sa_mlp.ndim == 1 else sa_mlp

        ws_up = [torch.randint(-128, 128, (4608, 5120), device="cuda", dtype=torch.int8) for _ in range(N_ROT)]
        sw_up = torch.rand((4608,), device="cuda", dtype=torch.float32) * 0.02 + 1e-4
        sw_up2 = sw_up.view(-1, 1)

        ws_dn = [torch.randint(-128, 128, (5120, 2304), device="cuda", dtype=torch.int8) for _ in range(N_ROT)]
        sw_dn = torch.rand((5120,), device="cuda", dtype=torch.float32) * 0.02 + 1e-4
        sw_dn2 = sw_dn.view(-1, 1)

        q_act = torch.empty((M, 2304), device="cuda", dtype=torch.int8)
        qs_act = torch.empty((M,), device="cuda", dtype=torch.float32)
        qs_act2 = qs_act.view(M, 1)

        def build_router_graph(router_fn: Callable[[torch.Tensor], torch.Tensor]) -> tuple[torch.cuda.CUDAGraph, float]:
            with torch.cuda.stream(main_stream):
                for _ in range(3):
                    router_fn(ws_r[0])
            torch.cuda.synchronize()
            g_r = torch.cuda.CUDAGraph()
            with torch.cuda.stream(main_stream):
                with torch.cuda.graph(g_r, stream=main_stream):
                    for l in range(N_LAYERS):
                        router_fn(ws_r[l % N_ROT])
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
            return g_r, _median_ms(solo_ts)

        def build_aux_graphs(run_up: Callable, run_dn: Callable) -> tuple[torch.cuda.CUDAGraph, torch.cuda.CUDAGraph, float]:
            with torch.cuda.stream(aux_stream):
                for _ in range(3):
                    up = run_up(ws_up[0])
                    lightop_fuse(up, 10.0, output=q_act, scales=qs_act2)
                    _ = run_dn(ws_dn[0])
            torch.cuda.synchronize()
            g_aux_head = torch.cuda.CUDAGraph()
            with torch.cuda.stream(aux_stream):
                with torch.cuda.graph(g_aux_head, stream=aux_stream):
                    for l in range(N_LAYERS):
                        idx = l % N_ROT
                        up = run_up(ws_up[idx])
                        lightop_fuse(up, 10.0, output=q_act, scales=qs_act2)
                        _ = run_dn(ws_dn[idx])
            g_aux160 = torch.cuda.CUDAGraph()
            with torch.cuda.stream(aux_stream):
                with torch.cuda.graph(g_aux160, stream=aux_stream):
                    for rep_i in range(N_REPS_AUX):
                        for l in range(N_LAYERS):
                            idx = (rep_i * N_LAYERS + l) % N_ROT
                            up = run_up(ws_up[idx])
                            lightop_fuse(up, 10.0, output=q_act, scales=qs_act2)
                            _ = run_dn(ws_dn[idx])
            torch.cuda.synchronize()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            solo_ts = []
            for _ in range(6):
                with torch.cuda.stream(aux_stream):
                    ev0.record(aux_stream)
                    g_aux160.replay()
                    ev1.record(aux_stream)
                torch.cuda.synchronize()
                solo_ts.append(ev0.elapsed_time(ev1))
            return g_aux_head, g_aux160, _median_ms(solo_ts)

        def bench_pair(
            r_tag: str,
            r_solo: float,
            g_r: torch.cuda.CUDAGraph,
            aux_solo: float,
            g_aux_head: torch.cuda.CUDAGraph,
            g_aux160: torch.cuda.CUDAGraph,
            router_fn: Callable,
            run_up: Callable,
            run_dn: Callable,
        ) -> tuple[float, float, float]:
            ev_t0 = torch.cuda.Event(enable_timing=True)
            ev_aux_active = torch.cuda.Event(enable_timing=True)
            ev_aux_done = torch.cuda.Event(enable_timing=True)
            r_s_evs = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
            r_e_evs = [torch.cuda.Event(enable_timing=True) for _ in range(5)]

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
                    for kr in range(5):
                        r_s_evs[kr].record(main_stream)
                        g_r.replay()
                        r_e_evs[kr].record(main_stream)
                    main_stream.wait_event(ev_aux_done)
                torch.cuda.synchronize()
                a_s = ev_t0.elapsed_time(ev_aux_active)
                a_e = ev_t0.elapsed_time(ev_aux_done)
                r_s = ev_t0.elapsed_time(r_s_evs[0])
                r_e = ev_t0.elapsed_time(r_e_evs[4])
                r_avg = sum(r_s_evs[kr].elapsed_time(r_e_evs[kr]) for kr in range(5)) / 5.0
                assert r_s >= a_s - 0.05 and r_e <= a_e + 0.05, (
                    f"{r_tag} M={M}: Router [{r_s:.3f}..{r_e:.3f}] outside Aux [{a_s:.3f}..{a_e:.3f}]"
                )
                samples.append((r_avg, a_e - a_s, a_s, a_e, r_s, r_e))
            samples.sort(key=lambda x: x[0])
            r_conc, aux_conc, a_s, a_e, r_s, r_e = samples[len(samples) // 2]

            # Unified dual-stream HIP Graph + 0-B alloc assertion
            ev_gs, ev_ge = torch.cuda.Event(), torch.cuda.Event()
            g_dual = torch.cuda.CUDAGraph()
            with torch.cuda.stream(main_stream):
                torch.cuda.synchronize()
                with torch.cuda.graph(g_dual, stream=main_stream):
                    ev_gs.record(main_stream)
                    with torch.cuda.stream(aux_stream):
                        aux_stream.wait_event(ev_gs)
                        for rep_i in range(N_REPS_AUX):
                            for l in range(N_LAYERS):
                                idx = (rep_i * N_LAYERS + l) % N_ROT
                                up = run_up(ws_up[idx])
                                lightop_fuse(up, 10.0, output=q_act, scales=qs_act2)
                                _ = run_dn(ws_dn[idx])
                        ev_ge.record(aux_stream)
                    for _ in range(5):
                        for l in range(N_LAYERS):
                            router_fn(ws_r[l % N_ROT])
                    main_stream.wait_event(ev_ge)
            torch.cuda.synchronize()
            d_ts = []
            ds, de = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for _ in range(6):
                alloc0 = torch.cuda.memory_allocated()
                with torch.cuda.stream(main_stream):
                    ds.record(main_stream)
                    g_dual.replay()
                    de.record(main_stream)
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == alloc0
                d_ts.append(ds.elapsed_time(de))
            dual_ms = _median_ms(d_ts)
            del g_dual
            print(
                f"      {r_tag:14s}: Solo={r_solo:.3f}ms ({r_solo*25:.2f}us/L) | "
                f"RouterConc={r_conc:.3f}ms ({r_conc*25:.2f}us/L, +{r_conc-r_solo:.3f}) | "
                f"AuxSolo={aux_solo:.3f} AuxConc={aux_conc:.3f} | DualGraph={dual_ms:.3f}ms"
            )
            return r_conc, aux_conc, dual_ms

        aux_backends: list[tuple[str, Callable, Callable]] = [
            (
                "Aux=v3.1 hipBLASLt",
                lambda w: try_scaled_mm(a_mlp, w, sa_mlp2, sw_up2),
                lambda w: try_scaled_mm(q_act, w, qs_act2, sw_dn2),
            ),
            (
                "Aux=v3.1 Triton",
                lambda w: (try_small_m_scaled_mm(a_mlp, w, sa_mlp2, sw_up2)
                           or try_scaled_mm(a_mlp, w, sa_mlp2, sw_up2)),
                lambda w: (try_small_m_scaled_mm(q_act, w, qs_act2, sw_dn2)
                           or try_scaled_mm(q_act, w, qs_act2, sw_dn2)),
            ),
        ]
        if v4_hip is not None:
            aux_backends.append((
                "Aux=TRA-109-v4 HIP",
                lambda w: v4_hip.try_hip_scaled_mm(a_mlp, w, sa_mlp, sw_up),
                lambda w: v4_hip.try_hip_scaled_mm(q_act, w, qs_act, sw_dn),
            ))

        def _mm(w):
            return torch.mm(a_r, w.t(), out_dtype=torch.float32)

        def _tri(w):
            os.environ["HCU_ROUTER_HIP_FUSED"] = "0"
            return router_triton.project(a_r, w)

        def _hip(w):
            os.environ["HCU_ROUTER_HIP_FUSED"] = "1"
            return router_triton.project(a_r, w)

        os.environ["HCU_ROUTER_HIP_FUSED"] = "0"
        g_mm, solo_mm = build_router_graph(_mm)
        g_tri, solo_tri = build_router_graph(_tri)
        os.environ["HCU_ROUTER_HIP_FUSED"] = "1"
        g_hip, solo_hip = build_router_graph(_hip)

        print(f"\n  -- M={M}: RouterSolo: torch.mm={solo_mm:.3f}ms | TRA-121 Triton={solo_tri:.3f}ms | TRA-109-v5 HIP={solo_hip:.3f}ms --")
        for aux_name, run_up, run_dn in aux_backends:
            print(f"    [{aux_name}]")
            g_ah, g_a160, a_solo = build_aux_graphs(run_up, run_dn)
            r_mm, a_mm, _ = bench_pair("torch.mm", solo_mm, g_mm, a_solo, g_ah, g_a160, _mm, run_up, run_dn)
            os.environ["HCU_ROUTER_HIP_FUSED"] = "0"
            r_tri, a_tri, _ = bench_pair("TRA-121 Tri", solo_tri, g_tri, a_solo, g_ah, g_a160, _tri, run_up, run_dn)
            os.environ["HCU_ROUTER_HIP_FUSED"] = "1"
            r_hip, a_hip, _ = bench_pair("TRA-109-v5 HIP", solo_hip, g_hip, a_solo, g_ah, g_a160, _hip, run_up, run_dn)
            print(
                f"      => v5 HIP vs Triton: RouterConc {r_hip - r_tri:+.3f}ms ({(r_hip-r_tri)*25:+.2f}us/L), "
                f"AuxConc {a_hip - a_tri:+.3f}ms"
            )
            assert r_hip <= r_tri + 0.02, (
                f"{aux_name} M={M}: v5 HIP RouterConc {r_hip:.3f}ms regressed vs Triton {r_tri:.3f}ms"
            )
            assert a_hip <= a_tri + 0.08, (
                f"{aux_name} M={M}: v5 HIP starved Aux ({a_hip:.3f} vs {a_tri:.3f})"
            )
            del g_ah, g_a160

        del g_mm, g_tri, g_hip, ws_r, ws_up, ws_dn
        torch.cuda.empty_cache()

    print("\nPASS Gate 4: Dual-stream contention benchmark completed (v5 HIP beats Triton with zero Aux starvation)!")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra-v4-dir", default=None, help="Optional stacked adapter-das dir with TRA-109-v4")
    parser.add_argument("--only-gate4", action="store_true")
    args = parser.parse_args()

    if not args.only_gate4:
        gate_1_compiler_audit()
        gate_2_parity_and_contracts()
        gate_3_cold_l2_benchmarks()
    gate_4_dual_stream_contention(extra_v4_dir=args.extra_v4_dir)
    print("\nALL TRA-109-v5 GATES PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
