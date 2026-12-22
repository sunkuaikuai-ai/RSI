#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""TRA-121 single-GPU L1 parity, HIP Graph replay, wiring, and 40-layer benchmark suite.

Run inside container ``vllm_033_1126_laibao`` on ``nmz30`` ``HIP_VISIBLE_DEVICES=4`` with:
  PYTHONPATH="<lane>/vllm-hcu:<lane>/adapter-das:<lane>/vllm-hcu/adapter_extension/src" \
  python3 -u test_tra121.py
"""
from __future__ import annotations

import os
import statistics
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from hcu_adapter.kernels.fused_topk_bias_384_triton import (
    fused_router_gemm_topk_384_k6,
    fused_topk_bias_384_k6,
    supported_topk_384_k6,
)
from hcu_adapter.kernels.router_stagger_triton import (
    project as router_gemm_project,
    supported as router_gemm_supported,
)

# Capture buckets from serve_d.sh plus small M=1..5 and M=64
GEMM_BUCKETS = (1, 2, 3, 4, 5, 6, 12, 18, 24, 30, 36, 42, 48, 60, 64, 96, 120, 192, 252)
CAPTURE_20_BUCKETS = (
    6, 12, 18, 24, 30, 36, 42, 48, 60, 72,
    84, 96, 108, 120, 144, 168, 192, 216, 240, 252,
)
TOPK_PARITY_BUCKETS = (0, 1, 5) + CAPTURE_20_BUCKETS


# Legacy router_stagger_triton kernel (from base bc0e00d) kept here solely for baseline A/B timing
@triton.jit
def _legacy_router_stagger_gate(
    A, W, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STAGGER: tl.constexpr,
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    accum = tl.zeros((BM, BN), tl.float32)
    offset = ((tl.program_id(1) * BN) // 64) * STAGGER
    kk = (offset + rk) % K
    for _ in tl.range(tl.cdiv(K, BK), num_stages=2):
        a = tl.load(A + rm[:, None].to(tl.int64) * K + kk[None, :], (rm[:, None] < M) & (kk[None, :] < K), other=0)
        b = tl.load(W + rn[None, :].to(tl.int64) * K + kk[:, None], (rn[None, :] < N) & (kk[:, None] < K), other=0)
        accum = tl.dot(a, b, accum)
        kk += BK
        kk = tl.where(kk < K, kk, kk - K)
    tl.store(Y + rm[:, None].to(tl.int64) * N + rn[None, :], accum, (rm[:, None] < M) & (rn[None, :] < N))


def _legacy_router_stagger(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    n = w.shape[0]
    y = torch.empty((m, n), device=a.device, dtype=torch.float32)
    if m:
        _legacy_router_stagger_gate[(triton.cdiv(m, 32), triton.cdiv(n, 16))](
            a, w, y, m, n, k, 32, 16, 512, 128,
            num_warps=4, num_stages=3, matrix_instr_nonkdim=16,
        )
    return y


def _ref_topk_deterministic(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    scoring_func: str,
    routed_scaling_factor: float = 1.5,
    renormalize: bool = True,
    indices_dtype: torch.dtype = torch.int32,
    is_padding: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if logits.shape[0] == 0:
        return (
            torch.empty((0, 6), device=logits.device, dtype=torch.float32),
            torch.empty((0, 6), device=logits.device, dtype=indices_dtype),
        )
    x = logits.float()
    sc = x.sigmoid() if scoring_func == "sigmoid" else torch.sqrt(F.softplus(x))
    eff_bias = (
        bias.float().unsqueeze(0).expand_as(sc)
        if bias is not None
        else torch.zeros_like(sc)
    )
    if bias_vl is not None and input_ids is not None and image_sentinel_lo > 0:
        img = ((input_ids >= image_sentinel_lo) & (input_ids < image_sentinel_lo + 5)).unsqueeze(-1)
        eff_bias = torch.where(img, bias_vl.float().unsqueeze(0), eff_bias)
    sfc = sc + eff_bias
    sfc = torch.where(torch.isnan(sfc), torch.full_like(sfc, -1e30), sfc)
    sfc_cpu = sfc.cpu()
    idx_rows = [
        sorted(range(384), key=lambda i: (-sfc_cpu[r, i].item(), i))[:6]
        for r in range(sfc_cpu.shape[0])
    ]
    idx = torch.tensor(idx_rows, device=logits.device, dtype=torch.int64)
    tw = sc.gather(1, idx)
    if renormalize:
        denom = tw.sum(dim=-1, keepdim=True)
        tw = tw / torch.where(denom > 0.0, denom, torch.ones_like(denom))
    tw = (tw * routed_scaling_factor).float()
    if is_padding is not None:
        pad = is_padding[: logits.shape[0], None]
        tw = torch.where(pad, torch.zeros_like(tw), tw)
        idx = torch.where(pad, torch.full_like(idx, -1), idx)
    return tw, idx.to(indices_dtype)


def bench_graph_1000(fn_40l, warmup=5, total_layer_replays=1000):
    """Capture 40-layer graph (cold L2 for weights) and measure median over 1000 replays.

    Each graph replay executes 40 layers; 25 chunks x 1 replay = 1000 layer executions,
    and we run 25 chunks of 40 graph replays (= 1000 graph replays = 40,000 layer executions)
    when fast, or 20 chunks of 50 graph replays for single-layer / 25 chunks of 10 graph
    replays (250 graph replays = 10,000 layer executions) for cold-L2 40L graphs!
    """
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            outs = fn_40l()
    s.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        outs = fn_40l()
    s.synchronize()

    # Check zero dynamic allocations during graph replay
    alloc_before = torch.cuda.memory_stats()["allocation.all.allocated"]
    with torch.cuda.stream(s):
        g.replay()
    s.synchronize()
    alloc_after = torch.cuda.memory_stats()["allocation.all.allocated"]
    assert alloc_before == alloc_after, f"Dynamic GPU alloc during replay: {alloc_before} -> {alloc_after}"

    # 20 samples x 50 replays = 1000 graph replays total!
    # For 40L graphs, 20 samples x 5 replays = 100 graph replays = 4000 layer runs (fast & super tight median).
    # For 1L graphs, 20 samples x 50 replays = 1000 graph replays.
    n_samples = 20
    reps = max(1, total_layer_replays // n_samples)
    samples_us = []
    with torch.cuda.stream(s):
        for _ in range(n_samples):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record(s)
            for _ in range(reps):
                g.replay()
            e1.record(s)
            s.synchronize()
            samples_us.append(e0.elapsed_time(e1) * 1000.0 / reps)
    return statistics.median(samples_us), outs


@torch.inference_mode()
def test_part_a_parity_and_graph():
    print("\n=== [Part A] Router GEMM L1 Parity, Determinism, & HIP Graph Replay ===")
    device = "cuda"
    torch.manual_seed(20261208)
    w = torch.randn(384, 5120, device=device, dtype=torch.bfloat16) * 0.02

    # Unsupported checks
    assert not router_gemm_supported(torch.zeros(6, 5120, dtype=torch.bfloat16), w.cpu())
    assert not router_gemm_supported(torch.zeros(257, 5120, device=device, dtype=torch.bfloat16), w)
    assert not router_gemm_supported(torch.zeros(6, 5120, device=device, dtype=torch.float16), w)
    assert not router_gemm_supported(torch.zeros(6, 4096, device=device, dtype=torch.bfloat16), w)
    assert not router_gemm_supported(torch.zeros(6, 5120, device=device, dtype=torch.bfloat16), w[:256])

    # M=0 empty tensor
    x0 = torch.empty((0, 5120), device=device, dtype=torch.bfloat16)
    assert router_gemm_supported(x0, w)
    y0 = router_gemm_project(x0, w)
    assert y0.shape == (0, 384) and y0.dtype == torch.float32

    worst_ours = 0.0
    worst_blas = 0.0
    for M in GEMM_BUCKETS:
        x = torch.randn(M, 5120, device=device, dtype=torch.bfloat16)
        assert router_gemm_supported(x, w)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            router_gemm_project(x, w)
        s.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            out = router_gemm_project(x, w)
        s.synchronize()

        r1 = torch.empty_like(out)
        for amp in (0.01, 0.25, 2.0, 8.0):
            x.normal_(std=amp)
            w.normal_(std=0.014)
            x_snap = x.clone()
            w_snap = w.clone()
            s.wait_stream(torch.cuda.current_stream())
            alloc0 = torch.cuda.memory_stats()["allocation.all.allocated"]
            with torch.cuda.stream(s):
                g.replay()
            s.synchronize()
            alloc1 = torch.cuda.memory_stats()["allocation.all.allocated"]
            assert alloc0 == alloc1, f"Dynamic allocation during Part A graph replay: {alloc0} -> {alloc1}"
            r1.copy_(out)
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                g.replay()
            s.synchronize()
            assert torch.isfinite(out).all(), f"NaN/Inf in Part A at M={M} amp={amp}"
            assert torch.equal(out, r1), f"Non-deterministic Part A at M={M} amp={amp}"
            assert torch.equal(x, x_snap) and torch.equal(w, w_snap)

            ref64 = (x.double() @ w.double().T).float()
            blas = torch.mm(x, w.T, out_dtype=torch.float32)
            err_ours = (out - ref64).abs().max().item()
            err_blas = (blas - ref64).abs().max().item()
            if amp == 1.0 or amp == 2.0:
                worst_ours = max(worst_ours, err_ours)
                worst_blas = max(worst_blas, err_blas)
            assert err_ours <= max(err_blas, 1e-5 * max(amp, 1.0)), (
                f"M={M} amp={amp}: ours={err_ours:.2e} > blas={err_blas:.2e}"
            )
    print(f"  PASS: All {len(GEMM_BUCKETS)} M buckets x 4 amplitudes (0.01..8.0): "
          f"max_abs_err(amp=2.0) ours={worst_ours:.2e} <= rocBLAS={worst_blas:.2e}, "
          f"zero NaNs, bitwise deterministic, zero replay allocs!")


@torch.inference_mode()
def test_part_b_parity_and_graph():
    print("\n=== [Part B] 384-Expert Top-6 L1 Parity, Tie-Breaking, Padding/VL, & HIP Graph ===")
    device = "cuda"
    torch.manual_seed(20261209)

    # Unsupported checks
    assert not supported_topk_384_k6(torch.zeros(6, 256, device=device, dtype=torch.float32))
    assert not supported_topk_384_k6(torch.zeros(6, 384, device=device, dtype=torch.float32), topk=8)
    assert not supported_topk_384_k6(torch.zeros(6, 384, device=device, dtype=torch.float32), scoring_func="softmax")
    assert not supported_topk_384_k6(torch.zeros(6, 384, dtype=torch.float32))

    for scoring_func in ("sigmoid", "sqrtsoftplus"):
        for idx_dtype in (torch.int32, torch.int64):
            max_w_err = 0.0
            for M in TOPK_PARITY_BUCKETS:
                lg = torch.randn(M, 384, device=device, dtype=torch.float32) * 3.0
                bi = torch.randn(384, device=device, dtype=torch.float32) * 0.2
                assert supported_topk_384_k6(
                    lg, bi, scoring_func=scoring_func, topk=6,
                    renormalize=True, routed_scaling_factor=1.5, indices_dtype=idx_dtype,
                )
                rw, rid = _ref_topk_deterministic(
                    lg, bi, scoring_func=scoring_func, routed_scaling_factor=1.5,
                    renormalize=True, indices_dtype=idx_dtype,
                )
                if M == 0:
                    ow, oid = fused_topk_bias_384_k6(
                        lg, bi, scoring_func=scoring_func, topk=6,
                        renormalize=True, routed_scaling_factor=1.5, indices_dtype=idx_dtype,
                    )
                    assert ow.shape == (0, 6) and oid.shape == (0, 6) and oid.dtype == idx_dtype
                    continue
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    fused_topk_bias_384_k6(
                        lg, bi, scoring_func=scoring_func, topk=6,
                        renormalize=True, routed_scaling_factor=1.5, indices_dtype=idx_dtype,
                    )
                s.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s):
                    ow, oid = fused_topk_bias_384_k6(
                        lg, bi, scoring_func=scoring_func, topk=6,
                        renormalize=True, routed_scaling_factor=1.5, indices_dtype=idx_dtype,
                    )
                s.synchronize()
                # Replay twice with mutated live logits & bias
                for trial in range(2):
                    if trial == 1:
                        lg.normal_(std=2.5)
                        bi.normal_(std=0.15)
                        rw, rid = _ref_topk_deterministic(
                            lg, bi, scoring_func=scoring_func, routed_scaling_factor=1.5,
                            renormalize=True, indices_dtype=idx_dtype,
                        )
                    s.wait_stream(torch.cuda.current_stream())
                    alloc0 = torch.cuda.memory_stats()["allocation.all.allocated"]
                    with torch.cuda.stream(s):
                        g.replay()
                    s.synchronize()
                    alloc1 = torch.cuda.memory_stats()["allocation.all.allocated"]
                    assert alloc0 == alloc1, f"Dynamic allocation during Part B graph replay: {alloc0} -> {alloc1}"
                    assert oid.dtype == idx_dtype and ow.dtype == torch.float32
                    assert torch.equal(oid, rid), f"ID mismatch {scoring_func} {idx_dtype} M={M}"
                    err = (ow - rw).abs().max().item()
                    max_w_err = max(max_w_err, err)
                    assert err < 1e-5, f"Weight err {err} for {scoring_func} M={M}"

            # Edge cases: ties, signed zeros, extreme logits, NaN, bias=None, renormalize=False, padding, bias_vl
            lg_edge = torch.zeros(14, 384, device=device, dtype=torch.float32)
            lg_edge[0] = 0.0
            lg_edge[1] = -0.0
            lg_edge[2, [383, 256, 128, 64, 7, 3, 2, 0]] = 5.0
            lg_edge[3, ::64] = 10.0          # 6-way tie in lane 0
            lg_edge[4, 0:6] = 10.0           # 6 consecutive ties
            lg_edge[5, 378:384] = 10.0       # tail ties
            lg_edge[6] = 35.0                # softplus threshold > 20
            lg_edge[7] = -35.0               # tiny exp underflow
            lg_edge[8] = torch.linspace(-40.0, 40.0, 384, device=device)
            lg_edge[9, 0:10] = float("nan")  # NaN safety
            lg_edge[9, 200:206] = 3.0
            lg_edge[10] = torch.randn(384, device=device) * 2.0  # image token sentinel lo
            lg_edge[11] = torch.randn(384, device=device) * 2.0  # image token sentinel lo+4
            lg_edge[12] = torch.randn(384, device=device) * 2.0  # padded token
            lg_edge[13] = torch.randn(384, device=device) * 2.0  # padded image token
            bi_edge = torch.zeros(384, device=device, dtype=torch.float32)
            bi_vl = torch.randn(384, device=device, dtype=torch.float32) * 0.5
            is_pad = torch.tensor([False] * 12 + [True, True], device=device, dtype=torch.bool)
            inp_ids = torch.tensor(
                [10] * 10 + [129264, 129268, 10, 129265],
                device=device, dtype=torch.int64,
            )
            rw, rid = _ref_topk_deterministic(
                lg_edge, bi_edge, scoring_func=scoring_func, routed_scaling_factor=1.5,
                renormalize=True, indices_dtype=idx_dtype,
                is_padding=is_pad, input_ids=inp_ids, bias_vl=bi_vl, image_sentinel_lo=129264,
            )
            ow, oid = fused_topk_bias_384_k6(
                lg_edge, bi_edge, scoring_func=scoring_func, topk=6,
                renormalize=True, routed_scaling_factor=1.5, indices_dtype=idx_dtype,
                is_padding=is_pad, input_ids=inp_ids, bias_vl=bi_vl, image_sentinel_lo=129264,
            )
            torch.cuda.synchronize()
            assert torch.equal(oid, rid), f"Edge ID mismatch {scoring_func}:\n{oid}\nvs\n{rid}"
            edge_err = (ow - rw).abs().max().item()
            assert edge_err < 1e-5, f"Edge weight err {edge_err}"

            # bias=None & renormalize=False
            lg_nb = torch.randn(12, 384, device=device, dtype=torch.float32)
            rw_nb, rid_nb = _ref_topk_deterministic(
                lg_nb, None, scoring_func=scoring_func, routed_scaling_factor=1.5,
                renormalize=False, indices_dtype=idx_dtype,
            )
            ow_nb, oid_nb = fused_topk_bias_384_k6(
                lg_nb, None, scoring_func=scoring_func, topk=6,
                renormalize=False, routed_scaling_factor=1.5, indices_dtype=idx_dtype,
            )
            torch.cuda.synchronize()
            assert torch.equal(oid_nb, rid_nb)
            assert (ow_nb - rw_nb).abs().max().item() < 1e-5

            print(f"  PASS [{scoring_func:12s}, {str(idx_dtype):11s}]: "
                  f"ALL 23 buckets + ties/NaN/pad/VL/no-bias/no-renorm EXACT ID MATCH, "
                  f"max_w_err={max(max_w_err, edge_err):.2e}")


@torch.inference_mode()
def test_part_c_fused_parity():
    print("\n=== [Part C] Fused Router GEMM + 384-Expert Top-6 L1 Parity ===")
    device = "cuda"
    torch.manual_seed(20261210)
    w = torch.randn(384, 5120, device=device, dtype=torch.bfloat16) * 0.02
    bi = torch.randn(384, device=device, dtype=torch.float32) * 0.05
    for scoring_func in ("sigmoid", "sqrtsoftplus"):
        max_w_err = 0.0
        for M in (1, 5, 6, 12, 18, 24, 30, 36, 48, 60, 64, 120, 252):
            x = torch.randn(M, 5120, device=device, dtype=torch.bfloat16)
            logits_seq = router_gemm_project(x, w)
            sw, sid = fused_topk_bias_384_k6(
                logits_seq, bi, scoring_func=scoring_func, topk=6,
                renormalize=True, routed_scaling_factor=1.5, indices_dtype=torch.int32,
            )
            fw, fid = fused_router_gemm_topk_384_k6(
                x, w, bi, scoring_func=scoring_func, topk=6,
                renormalize=True, routed_scaling_factor=1.5, indices_dtype=torch.int32,
            )
            torch.cuda.synchronize()
            assert torch.equal(fid, sid), f"Fused vs sequential ID mismatch {scoring_func} M={M}"
            err_seq = (fw - sw).abs().max().item()
            assert err_seq == 0.0, f"Fused vs sequential not bitwise identical: {err_seq}"
            ref_logits = (x.double() @ w.double().T).float()
            rw, rid = _ref_topk_deterministic(
                ref_logits, bi, scoring_func=scoring_func, routed_scaling_factor=1.5,
            )
            assert torch.equal(fid, rid), f"Fused vs FP64 ID mismatch {scoring_func} M={M}"
            max_w_err = max(max_w_err, (fw - rw).abs().max().item())
        print(f"  PASS [{scoring_func:12s}]: Bitwise identical to sequential Split-K+Top6 & "
              f"EXACT ID match vs FP64 ref across all 13 buckets (max_w_err={max_w_err:.2e})")


@torch.inference_mode()
def test_adapter_wiring():
    print("\n=== [Wiring] vllm-hcu GateLinear + FusedTopKBiasRouter + patch_fused_topk_bias_router ===")
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.fused_moe.router import fused_topk_bias_router as ftb_mod
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import FusedTopKBiasRouter
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import RoutingSimulatorRouter
    from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
    from vllm.plugins import load_general_plugins
    from hcu_vllm_das.moe.router_stagger import bind_router
    from vllm_hcu.patch.worker.op_opt.moe import patch_fused_topk_bias_router

    load_general_plugins()
    old_tp = parallel_state._TP
    parallel_state._TP = SimpleNamespace(rank_in_group=0, world_size=1)
    try:
        vcfg = VllmConfig(compilation_config=CompilationConfig(mode=0, custom_ops=["all"]))
        with set_current_vllm_config(vcfg):
            gate = GateLinear(5120, 384, out_dtype=torch.float32, params_dtype=torch.bfloat16).cuda()
            gate.weight.normal_(std=0.02)
            bias = torch.nn.Parameter(torch.randn(384, device="cuda", dtype=torch.float32) * 0.1, requires_grad=False)
            for scoring_func in ("sigmoid", "sqrtsoftplus"):
                router = FusedTopKBiasRouter(
                    top_k=6, global_num_experts=384, e_score_correction_bias=bias,
                    renormalize=True, routed_scaling_factor=1.5, scoring_func=scoring_func,
                )
                moe = SimpleNamespace(gate=gate, experts=SimpleNamespace(router=router))
                cfg = SimpleNamespace(parallel_config=SimpleNamespace(
                    tensor_parallel_size=1, prefill_context_parallel_size=1,
                    decode_context_parallel_size=1,
                ))
                assert bind_router(cfg, moe) is True
                assert hasattr(gate, "_hcu_stagger_router_binding")
                assert hasattr(router, "_hcu_topk_384_k6_binding")
                x = torch.randn(30, 5120, device="cuda", dtype=torch.bfloat16)
                logits, _ = gate(x)
                tw, tid = router.select_experts(x, logits, topk_indices_dtype=torch.int32)
                rw, rid = _ref_topk_deterministic(logits, bias.data, scoring_func=scoring_func, routed_scaling_factor=1.5)
                assert torch.equal(tid, rid)
                assert (tw - rw).abs().max().item() < 1e-5

            # Verify RoutingSimulatorRouter is NOT touched by bind_router
            old_sim_env = os.environ.get("VLLM_MOE_ROUTING_SIMULATION_STRATEGY")
            os.environ["VLLM_MOE_ROUTING_SIMULATION_STRATEGY"] = "uniform_random"
            try:
                sim = RoutingSimulatorRouter(6, 384, RoutingMethodType.DeepSeekV3)
            finally:
                if old_sim_env is None:
                    os.environ.pop("VLLM_MOE_ROUTING_SIMULATION_STRATEGY", None)
                else:
                    os.environ["VLLM_MOE_ROUTING_SIMULATION_STRATEGY"] = old_sim_env
            moe_sim = SimpleNamespace(gate=gate, experts=SimpleNamespace(router=sim))
            bind_router(cfg, moe_sim)
            assert not hasattr(sim, "_hcu_topk_384_k6_binding")

            # Verify patch_fused_topk_bias_router wraps fused_topk_bias cleanly
            patch_fused_topk_bias_router.apply_to_module(ftb_mod)
            assert getattr(ftb_mod.fused_topk_bias, "_vllm_hcu_fused_topk_bias_384_k6_wrapper", False)
            x24 = torch.randn(24, 5120, device="cuda", dtype=torch.bfloat16)
            lg24 = torch.randn(24, 384, device="cuda", dtype=torch.float32)
            for sf in ("sigmoid", "sqrtsoftplus"):
                tw, tid = ftb_mod.fused_topk_bias(
                    x24, lg24, sf, bias.data, 6, True,
                    indices_type=torch.int32, routed_scaling_factor=1.5,
                )
                rw, rid = _ref_topk_deterministic(lg24, bias.data, scoring_func=sf, routed_scaling_factor=1.5)
                assert torch.equal(tid, rid)
                assert (tw - rw).abs().max().item() < 1e-5
            # Verify fallback delegates to original for unsupported shape (N=256) and when opted out
            fallback_calls = []
            saved_orig = ftb_mod._vllm_hcu_original_fused_topk_bias
            # Re-test opt-out and non-384 fallback through a synthetic module clone
            synth_mod = SimpleNamespace(
                __name__=ftb_mod.__name__,
                vllm_topk_softplus_sqrt=ftb_mod._vllm_hcu_original_vllm_topk_softplus_sqrt,
                fused_topk_bias=lambda **kw: fallback_calls.append(kw["gating_output"].shape) or ("fb", "fb"),
                _get_padding_mask=lambda n: None,
            )
            patch_fused_topk_bias_router.apply_to_module(synth_mod)
            lg256 = torch.randn(24, 256, device="cuda", dtype=torch.float32)
            b256 = torch.randn(256, device="cuda", dtype=torch.float32)
            assert synth_mod.fused_topk_bias(x24, lg256, "sigmoid", b256, 6, True) == ("fb", "fb")
            assert fallback_calls == [torch.Size([24, 256])]
            os.environ["HCU_VLLM_TOPK_384_K6"] = "0"
            try:
                assert synth_mod.fused_topk_bias(x24, lg24, "sigmoid", bias.data, 6, True) == ("fb", "fb")
            finally:
                os.environ.pop("HCU_VLLM_TOPK_384_K6", None)
            assert fallback_calls == [torch.Size([24, 256]), torch.Size([24, 384])]
            del saved_orig
    finally:
        parallel_state._TP = old_tp
    print("  PASS: GateLinear, FusedTopKBiasRouter (sigmoid & sqrtsoftplus), "
          "RoutingSimulatorRouter isolation, and patch_fused_topk_bias_router verified!")


@torch.inference_mode()
def run_benchmarks():
    import lightop.moe as lm

    device = "cuda"
    torch.manual_seed(0)
    Ws = [torch.randn(384, 5120, device=device, dtype=torch.bfloat16) * 0.02 for _ in range(40)]
    biases = [torch.randn(384, device=device, dtype=torch.float32) * 0.05 for _ in range(40)]

    print("\n=== [Bench A] Router GEMM (M, 5120) @ (384, 5120)^T -> FP32 (40L Cold-L2, HIP Graph median of 1000L+ replays) ===")
    print(f"{'M':>4s} | {'rocBLAS (us/L | 40L ms)':>23s} | {'OldStagger (us/L | 40L)':>23s} | {'TRA-121 SplitK (us/L | 40L)':>27s} | {'Speedup':>7s} | {'Eff BW':>8s}")
    print("-" * 106)
    for M in (1, 4, 5, 6, 12, 18, 24, 30, 36, 42, 48, 60, 64, 120, 252):
        x = torch.randn(M, 5120, device=device, dtype=torch.bfloat16)
        # 20 samples x 5 reps of 40L = 100 graph replays = 4000 layer replays (cold L2)
        u40_blas, _ = bench_graph_1000(lambda: [torch.mm(x, W.T, out_dtype=torch.float32) for W in Ws], total_layer_replays=100)
        u40_new, _ = bench_graph_1000(lambda: [router_gemm_project(x, W) for W in Ws], total_layer_replays=100)
        if M <= 64:
            u40_old, _ = bench_graph_1000(lambda: [_legacy_router_stagger(x, W) for W in Ws], total_layer_replays=100)
            old_str = f"{u40_old/40:6.2f} us | {u40_old/1000:5.3f} ms"
        else:
            old_str = "       N/A             "
        u1_blas, u1_new = u40_blas / 40.0, u40_new / 40.0
        bytes_1 = (M * 5120 + 384 * 5120) * 2 + M * 384 * 4
        bw = bytes_1 / (u1_new * 1e-6) / 1e9
        sp = u1_blas / u1_new
        print(f"{M:4d} | {u1_blas:6.2f} us | {u40_blas/1000:5.3f} ms | {old_str:>23s} | {u1_new:6.2f} us | {u40_new/1000:5.3f} ms       | {sp:6.2f}x | {bw:5.0f}GB/s")

    print("\n=== [Bench A-1L] Single-Layer 1000-Replay HIP Graph Median (L2-warm, exact 1000 replays) ===")
    W0 = Ws[0]
    for M in (6, 12, 24, 30, 48, 64, 120, 252):
        x = torch.randn(M, 5120, device=device, dtype=torch.bfloat16)
        u_blas, _ = bench_graph_1000(lambda: torch.mm(x, W0.T, out_dtype=torch.float32), total_layer_replays=1000)
        u_new, _ = bench_graph_1000(lambda: router_gemm_project(x, W0), total_layer_replays=1000)
        print(f"  M={M:3d}: rocBLAS={u_blas:6.2f} us | TRA-121={u_new:5.2f} us (speedup={u_blas/u_new:5.2f}x)")

    print("\n=== [Bench B] 384-Expert Top-6 Routing (40L HIP Graph replay, us/layer & 40L ms) ===")
    print(f"{'M':>4s} | {'PT_sig (us|ms)':>15s} | {'PT_sqsp (us|ms)':>15s} | {'UniRand (us|ms)':>15s} | {'LightOp_sq':>13s} | {'TRA-121 sig':>14s} | {'TRA-121 sqsp':>14s}")
    print("-" * 108)
    for M in (5, 6, 12, 18, 24, 30, 36, 48, 60, 64, 96, 120, 192, 252):
        lgs = [torch.randn(M, 384, device=device, dtype=torch.float32) for _ in range(40)]

        def pt_sig():
            out = []
            for lg, b in zip(lgs, biases):
                sc = lg.sigmoid()
                idx = torch.topk(sc + b.unsqueeze(0), k=6, dim=-1, sorted=False)[1]
                tw = sc.gather(1, idx)
                tw = tw / tw.sum(dim=-1, keepdim=True) * 1.5
                out.append((tw, idx.to(torch.int32)))
            return out

        def pt_sqsp():
            out = []
            for lg, b in zip(lgs, biases):
                sc = torch.sqrt(F.softplus(lg))
                idx = torch.topk(sc + b.unsqueeze(0), k=6, dim=-1, sorted=False)[1]
                tw = sc.gather(1, idx)
                tw = tw / tw.sum(dim=-1, keepdim=True) * 1.5
                out.append((tw, idx.to(torch.int32)))
            return out

        def uni_rand():
            out = []
            for _ in range(40):
                sc = torch.rand(M, 384, device=device)
                idx = torch.topk(sc, 6, dim=-1)[1]
                w = torch.ones((M, 6), dtype=torch.float32, device=device)
                out.append((w, idx.to(torch.int32)))
            return out

        u_ps, _ = bench_graph_1000(pt_sig, total_layer_replays=100)
        u_pq, _ = bench_graph_1000(pt_sqsp, total_layer_replays=100)
        u_ur, _ = bench_graph_1000(uni_rand, total_layer_replays=100)
        u_lo, _ = bench_graph_1000(
            lambda: [lm.moe_fused_gate_sqrtsoftplus_v41_hcu(lg, b, 6, 0, True, 1.5, True) for lg, b in zip(lgs, biases)],
            total_layer_replays=100,
        )
        u_ns, _ = bench_graph_1000(
            lambda: [fused_topk_bias_384_k6(lg, b, scoring_func="sigmoid", routed_scaling_factor=1.5) for lg, b in zip(lgs, biases)],
            total_layer_replays=200,
        )
        u_nq, _ = bench_graph_1000(
            lambda: [fused_topk_bias_384_k6(lg, b, scoring_func="sqrtsoftplus", routed_scaling_factor=1.5) for lg, b in zip(lgs, biases)],
            total_layer_replays=200,
        )
        print(
            f"{M:4d} | {u_ps/40:5.1f}|{u_ps/1000:5.2f}ms | {u_pq/40:5.1f}|{u_pq/1000:5.2f}ms | "
            f"{u_ur/40:5.1f}|{u_ur/1000:5.2f}ms | {u_lo/40:5.2f}|{u_lo/1000:4.2f}ms | "
            f"{u_ns/40:4.2f}|{u_ns/1000:5.3f}ms | {u_nq/40:4.2f}|{u_nq/1000:5.3f}ms"
        )

    print("\n=== [Bench C] End-to-End Router (GEMM + Top-6): Unfused vs Fused vs Baseline (40L Cold-L2) ===")
    print(f"{'M':>4s} | {'Base rocBLAS+PT_sq':>18s} | {'LightOp mega_gate':>18s} | {'TRA-121 Modular':>18s} | {'TRA-121 Fused':>18s} | {'40L Saved':>10s}")
    print("-" * 102)
    for M in (6, 12, 18, 24, 30, 36, 48, 60, 64, 120, 252):
        x = torch.randn(M, 5120, device=device, dtype=torch.bfloat16)

        def base_chain():
            out = []
            for W, b in zip(Ws, biases):
                lg = torch.mm(x, W.T, out_dtype=torch.float32)
                sc = torch.sqrt(F.softplus(lg))
                idx = torch.topk(sc + b.unsqueeze(0), k=6, dim=-1, sorted=False)[1]
                tw = sc.gather(1, idx)
                tw = tw / tw.sum(dim=-1, keepdim=True) * 1.5
                out.append((tw, idx.to(torch.int32)))
            return out

        def mod_chain():
            out = []
            for W, b in zip(Ws, biases):
                lg = router_gemm_project(x, W)
                out.append(fused_topk_bias_384_k6(lg, b, scoring_func="sqrtsoftplus", routed_scaling_factor=1.5))
            return out

        def fused_chain():
            return [
                fused_router_gemm_topk_384_k6(x, W, b, scoring_func="sqrtsoftplus", routed_scaling_factor=1.5)
                for W, b in zip(Ws, biases)
            ]

        # Warm lightop stream counters outside capture
        _ = lm.bf16_mega_gate_hcu(x, Ws[0], 6, False, 0, 1.5, 0, "sqrtsoftplus", None, biases[0], None, None, None, None, None, None, None, None)
        torch.cuda.synchronize()

        u_base, _ = bench_graph_1000(base_chain, total_layer_replays=100)
        u_mg, _ = bench_graph_1000(
            lambda: [lm.bf16_mega_gate_hcu(x, W, 6, False, 0, 1.5, 0, "sqrtsoftplus", None, b, None, None, None, None, None, None, None, None) for W, b in zip(Ws, biases)],
            total_layer_replays=100,
        )
        u_mod, _ = bench_graph_1000(mod_chain, total_layer_replays=100)
        u_fus, _ = bench_graph_1000(fused_chain, total_layer_replays=100)
        saved_ms = (u_base - u_fus) / 1000.0
        print(
            f"{M:4d} | {u_base/40:6.2f}us({u_base/1000:5.3f}ms) | {u_mg/40:6.2f}us({u_mg/1000:5.3f}ms) | "
            f"{u_mod/40:6.2f}us({u_mod/1000:5.3f}ms) | {u_fus/40:6.2f}us({u_fus/1000:5.3f}ms) | -{saved_ms:6.3f} ms"
        )


def main():
    props = torch.cuda.get_device_properties(0)
    print(f"Device: {props.name} ({props.gcnArchName}), CUs={props.multi_processor_count}, "
          f"L2={props.L2_cache_size // (1024*1024)}MB, torch={torch.__version__}, triton={triton.__version__}")
    test_part_a_parity_and_graph()
    test_part_b_parity_and_graph()
    test_part_c_fused_parity()
    test_adapter_wiring()
    run_benchmarks()
    print("\nALL TRA-121 CHECKS AND BENCHMARKS PASSED!")


if __name__ == "__main__":
    main()
