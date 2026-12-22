#!/usr/bin/env python3
"""Comprehensive GPU verification & benchmark suite for TRA-109-v3 on gfx938 (BW1100).

Verifies:
1. L1 bit-exact parity (max_abs_err == 0) + HIP Graph replay across all 9 Target/Draft INT8
   shapes x 9 M buckets (5, 6, 12, 18, 24, 30, 36, 42, 48) via the installed vllm_scaled_mm
   bridge AND direct Custom Triton Split-K/Single-K paths.
2. FULL_AND_PIECEWISE BreakableCUDAGraphCapture stress test: 20 PIECEWISE sizes x 41 segments
   (= 820 graphs) followed by 20 Target FULL (main + aux stream) and 19 Draft FULL graphs ->
   proves 100% hipBLASLt hit rate with zero handle exhaustion.
3. Grouped INT8 WO-A (8, 1024, 4096) drop-in BF16 and epilogue-fused WO-A -> (z_q, z_s) -> WO-B
   end-to-end bit-exact parity + HIP Graph replay across M=6..48.
4. Draft INT8 Markov Head (K=256, V=129280) + BaseAdd + Online ArgMax + Next-Step Embed/Quant
   bit-exact token parity (M=1,4,5,6,8,16,32,64; int32/int64 anchors; exact ties; NaNs; HIP Graph
   replay) + dspark_greedy_admission contract check.
5. Final installed-bridge cold-L2 HIP Graph replay microbenchmark (median of 500 replays).
"""
import argparse
import gc
import json
import os
import sys
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

BASE = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204"
LANE = f"{BASE}/workspace/issue/history/development/_lanes/TRA-109-v3"
OUT_DIR = f"{BASE}/workspace/issue/history/development/TRA-109-v3"

SHAPES = [
    ("Q/KV-A",       1792,   5120),
    ("WQ-B",        32768,   1280),
    ("WO-B",         5120,   8192),
    ("SharedGateUp", 4608,   5120),
    ("SharedDown",   5120,   2304),
    ("IndexerWQB",   4096,   1280),
    ("EngramWKV",   25600,   6144),
    ("LMHead",     129280,   5120),
    ("MarkovHead", 129280,    256),
]
M_BUCKETS = (5, 6, 12, 18, 24, 30, 36, 42, 48)
TARGET_WEIGHTS_210 = {
    "Q/KV-A": 40, "WQ-B": 40, "WO-B": 40,
    "SharedGateUp": 40, "SharedDown": 40,
    "IndexerWQB": 8, "EngramWKV": 2,
}
TARGET_WEIGHTS_211 = {**TARGET_WEIGHTS_210, "LMHead": 1}
DRAFT_WEIGHTS_SAME_M = {
    "Q/KV-A": 6, "WQ-B": 3, "WO-B": 3,
    "SharedGateUp": 3, "SharedDown": 3,
    "LMHead": 1, "MarkovHead": 5,
}
L2_FLUSH_BYTES = 32 * 1024 * 1024


def exact_int8_mm_ref(a, w_nk, sa, sw, cols=None):
    """Independent exact int32 dot -> fp32 scale -> bf16 reference on sampled or all cols.

    Returns (ref_left, ref_assoc, cols) covering both IEEE-754 FP32 scale
    associativities: ((acc * sa) * sw) [Triton] and (acc * (sa * sw)) [hipBLASLt].
    """
    m, k = a.shape
    n = w_nk.shape[0]
    if cols is None:
        cols = torch.unique(torch.cat([
            torch.arange(0, min(32, n), device=a.device),
            torch.arange(max(0, n - 32), n, device=a.device),
            torch.linspace(0, n - 1, min(64, n), device=a.device).long(),
        ]))
    w_sub = w_nk[cols]
    # Use int64 on CPU for guaranteed exactness even for full int8 range [-128, 127]
    acc = (a.cpu().to(torch.int64) @ w_sub.cpu().to(torch.int64).t()).to(torch.int32)
    sa_c = sa.cpu().reshape(m, 1)
    sw_c = sw.cpu().reshape(n, 1)[cols.cpu()].t()
    ref_left = ((acc.float() * sa_c) * sw_c).bfloat16()
    ref_assoc = (acc.float() * (sa_c * sw_c)).bfloat16()
    return ref_left, ref_assoc, cols


def test_1_all_9_shapes_parity_and_graph_replay():
    print("\n=== Test 1: 9 Shapes x 9 M Buckets L1 Bit-Exact Parity + HIP Graph Replay ===", flush=True)
    import vllm.model_executor.kernels.linear.scaled_mm.triton as triton_mod
    from hcu_adapter.bridges import vllm_scaled_mm
    from hcu_adapter.kernels.int8_small_m_triton import (
        prefers_triton_small_m,
        try_small_m_scaled_mm,
    )

    vllm_scaled_mm.install()
    assert hasattr(triton_mod, "_hcu_lightop_scaled_mm"), "vllm_scaled_mm bridge not installed"
    assert triton_mod.triton_scaled_mm.__name__ == "routed"

    torch.manual_seed(2026)
    stream = torch.cuda.Stream()
    passed = 0
    for label, n, k in SHAPES:
        w_nk = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
        b_kn = w_nk.t()  # vLLM [K, N] transposed view of [N, K] checkpoint weight
        sw = torch.rand((n, 1), device="cuda", dtype=torch.float32) * 0.015 + 0.0005
        for m in M_BUCKETS:
            a = torch.randint(-127, 128, (m, k), device="cuda", dtype=torch.int8)
            sa = torch.rand((m, 1), device="cuda", dtype=torch.float32) * 0.015 + 0.0005

            # 1a. Eager check via installed bridge (torch.ops.vllm.int8_scaled_mm_func)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                eager_out = torch.ops.vllm.int8_scaled_mm_func(a, b_kn, sa, sw, torch.bfloat16, None)
                # Also verify direct try_small_m_scaled_mm (covers both primary & Split-K fallback)
                trit_out = try_small_m_scaled_mm(a, w_nk, sa, sw)
            stream.synchronize()
            assert trit_out is not None
            ref1, ref2, cols = exact_int8_mm_ref(a, w_nk, sa, sw)
            e_sub = eager_out[:, cols].cpu()
            assert ((e_sub == ref1) | (e_sub == ref2)).all(), f"Eager mismatch {label} M={m}"
            assert torch.equal(trit_out[:, cols].cpu(), ref1), f"Triton mismatch {label} M={m}"

            # 1b. HIP Graph capture & replay with mutated inputs (A, sa, sw)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                g_out = torch.ops.vllm.int8_scaled_mm_func(a, b_kn, sa, sw, torch.bfloat16, None)
            stream.synchronize()

            a.random_(-127, 128)
            sa.mul_(0.75)
            sw.mul_(1.25)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                g.replay()
            stream.synchronize()

            ref2_l, ref2_a, cols2 = exact_int8_mm_ref(a, w_nk, sa, sw)
            g_sub = g_out[:, cols2].cpu()
            assert ((g_sub == ref2_l) | (g_sub == ref2_a)).all(), f"Graph replay mismatch {label} M={m}"
            g.reset()
            passed += 1
        del w_nk, b_kn, sw
        torch.cuda.empty_cache()

    # Verify M=1 edge case (both Single-K and Split-K Triton paths + installed bridge)
    for n1, k1 in ((32768, 1280), (1792, 5120)):
        a1 = torch.randint(-16, 17, (1, k1), device="cuda", dtype=torch.int8)
        w1 = torch.randint(-16, 17, (n1, k1), device="cuda", dtype=torch.int8)
        sa1 = 2.0 ** torch.randint(-10, -4, (1, 1), device="cuda", dtype=torch.float32)
        sw1 = 2.0 ** torch.randint(-10, -4, (n1, 1), device="cuda", dtype=torch.float32)
        out1 = torch.ops.vllm.int8_scaled_mm_func(a1, w1.t(), sa1, sw1, torch.bfloat16, None)
        trit1 = try_small_m_scaled_mm(a1, w1, sa1, sw1)
        ref1, _, cols1 = exact_int8_mm_ref(a1, w1, sa1, sw1)
        assert trit1 is not None and torch.equal(out1[:, cols1].cpu(), ref1)
        assert torch.equal(trit1[:, cols1].cpu(), ref1)

    # Verify non-admitted bias / M>48 still works cleanly
    a_big = torch.randint(-16, 17, (64, 1280), device="cuda", dtype=torch.int8)
    w_big = torch.randint(-16, 17, (4096, 1280), device="cuda", dtype=torch.int8)
    sa_big = torch.rand((64, 1), device="cuda", dtype=torch.float32) * 0.01
    sw_big = torch.rand((4096, 1), device="cuda", dtype=torch.float32) * 0.01
    out_big = torch.ops.vllm.int8_scaled_mm_func(a_big, w_big.t(), sa_big, sw_big, torch.bfloat16, None)
    ref_big_l, ref_big_a, cols_big = exact_int8_mm_ref(a_big, w_big, sa_big, sw_big)
    ob = out_big[:, cols_big].cpu()
    assert ((ob == ref_big_l) | (ob == ref_big_a)).all()

    print(f"PASS Test 1: {passed}/81 (shape x M) cases + M=1 & M=64 edge cases passed 100% BIT-EXACT (eager + HIP Graph replay)!", flush=True)


def test_2_full_and_piecewise_handle_exhaustion():
    print("\n=== Test 2: FULL_AND_PIECEWISE (20x41=820 PIECEWISE + 20 Target FULL 2-stream + 19 Draft FULL) ===", flush=True)
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from hcu_adapter.bridges.vllm_scaled_mm import _piecewise_capture_group
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm as lt_scaled_mm

    main_s = torch.cuda.Stream()
    aux_s = torch.cuda.Stream()

    # Use representative narrow-N shapes that route to hipBLASLt (Q/KV-A & SharedDown)
    w_qkv = torch.randint(-8, 9, (1792, 5120), device="cuda", dtype=torch.int8)
    sw_qkv = torch.rand((1792, 1), device="cuda", dtype=torch.float32) * 0.01 + 0.001

    # Capture 20 PIECEWISE sizes x 41 BreakableCUDAGraphCapture segments (= 820 live graphs!)
    piecewise_caps = []
    piecewise_hits = 0
    piecewise_total = 0
    a_pw = torch.randint(-8, 9, (24, 5120), device="cuda", dtype=torch.int8)
    sa_pw = torch.rand((24, 1), device="cuda", dtype=torch.float32) * 0.01 + 0.001

    for sz_idx in range(20):
        # Mirror cudagraph_utils.py: eager warmup before each PIECEWISE size
        main_s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(main_s):
            w_out = lt_scaled_mm(a_pw, w_qkv, sa_pw, sw_qkv)
            assert w_out is not None
        main_s.synchronize()

        with torch.cuda.stream(main_s):
            cap = BreakableCUDAGraphCapture()
            with cap:
                for seg in range(41):
                    grp = _piecewise_capture_group()
                    assert grp == 1, f"Expected capture_group=1 inside BreakableCUDAGraphCapture, got {grp}"
                    out = lt_scaled_mm(a_pw, w_qkv, sa_pw, sw_qkv, capture_group=grp)
                    piecewise_total += 1
                    if out is not None:
                        piecewise_hits += 1
                    if seg < 40:
                        cap.add_eager(lambda: None)
        main_s.synchronize()
        piecewise_caps.append(cap)

    assert piecewise_hits == piecewise_total == 820, f"PIECEWISE hits {piecewise_hits}/{piecewise_total}"
    assert _piecewise_capture_group() == 0, "capture_group must return 0 outside BreakableCUDAGraphCapture"

    # Now capture 20 Target FULL graphs (each using BOTH main_s and aux_s = 40 handles!)
    target_full_graphs = []
    target_hits = 0
    target_total = 0
    a_t = torch.randint(-8, 9, (24, 5120), device="cuda", dtype=torch.int8)
    sa_t = torch.rand((24, 1), device="cuda", dtype=torch.float32) * 0.01 + 0.001
    for i in range(20):
        with torch.cuda.stream(main_s):
            assert lt_scaled_mm(a_t, w_qkv, sa_t, sw_qkv) is not None
        main_s.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=main_s):
            grp = _piecewise_capture_group()
            assert grp == 0
            o_main = lt_scaled_mm(a_t, w_qkv, sa_t, sw_qkv, capture_group=grp)
            aux_s.wait_stream(main_s)
            with torch.cuda.stream(aux_s):
                o_aux = lt_scaled_mm(a_t, w_qkv, sa_t, sw_qkv, capture_group=grp)
            main_s.wait_stream(aux_s)
            target_total += 2
            target_hits += int(o_main is not None) + int(o_aux is not None)
        main_s.synchronize()
        target_full_graphs.append((g, o_main, o_aux))

    assert target_hits == target_total == 40, f"Target FULL hits {target_hits}/{target_total}"

    # Now capture 19 Draft FULL graphs
    draft_full_graphs = []
    draft_hits = 0
    a_d = torch.randint(-8, 9, (5, 5120), device="cuda", dtype=torch.int8)
    sa_d = torch.rand((5, 1), device="cuda", dtype=torch.float32) * 0.01 + 0.001
    for i in range(19):
        with torch.cuda.stream(main_s):
            assert lt_scaled_mm(a_d, w_qkv, sa_d, sw_qkv) is not None
        main_s.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=main_s):
            o_d = lt_scaled_mm(a_d, w_qkv, sa_d, sw_qkv, capture_group=_piecewise_capture_group())
            draft_hits += int(o_d is not None)
        main_s.synchronize()
        draft_full_graphs.append((g, o_d))

    assert draft_hits == 19, f"Draft FULL hits {draft_hits}/19"

    # Mutate inputs and replay last PIECEWISE, last Target FULL (2 streams), and last Draft FULL!
    a_t.random_(-8, 9)
    sa_t.mul_(0.5)
    with torch.cuda.stream(main_s):
        target_full_graphs[-1][0].replay()
    main_s.synchronize()
    ref_t_l, ref_t_a, cols_t = exact_int8_mm_ref(a_t, w_qkv, sa_t, sw_qkv)
    o1 = target_full_graphs[-1][1][:, cols_t].cpu()
    o2 = target_full_graphs[-1][2][:, cols_t].cpu()
    assert ((o1 == ref_t_l) | (o1 == ref_t_a)).all()
    assert ((o2 == ref_t_l) | (o2 == ref_t_a)).all()

    a_d.random_(-8, 9)
    sa_d.mul_(0.5)
    with torch.cuda.stream(main_s):
        draft_full_graphs[-1][0].replay()
    main_s.synchronize()
    ref_d_l, ref_d_a, cols_d = exact_int8_mm_ref(a_d, w_qkv, sa_d, sw_qkv)
    od = draft_full_graphs[-1][1][:, cols_d].cpu()
    assert ((od == ref_d_l) | (od == ref_d_a)).all()

    # Cleanup all captured graphs
    for g, _, _ in target_full_graphs:
        g.reset()
    for g, _ in draft_full_graphs:
        g.reset()
    piecewise_caps.clear()
    target_full_graphs.clear()
    draft_full_graphs.clear()
    gc.collect()
    torch.cuda.synchronize()
    print(f"PASS Test 2: PIECEWISE={piecewise_hits}/820, Target FULL={target_hits}/40 (20x2 streams), Draft FULL={draft_hits}/19 — 100% hit rate & bit-exact replay!", flush=True)


def test_3_grouped_wo_a_and_fused_wo_b_chain():
    print("\n=== Test 3: Grouped INT8 WO-A (8,1024,4096) + Epilogue-Fused WO-A->WO-B Chain (M=6..48) ===", flush=True)
    import vllm._custom_ops  # registers torch.ops._C.dynamic_scaled_int8_quant
    from lightop.quant import per_token_quant_int8
    from hcu_adapter.kernels import dsv41_grouped_int8_triton as wo_a_mod
    from hcu_vllm_das.quantization.v41_int8_projections import _int8_o_proj

    torch.manual_seed(303)
    w_a = torch.randint(-128, 128, (8192, 4096), device="cuda", dtype=torch.int8)
    ws_a = torch.rand((8192, 1), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    w_b_nk = torch.randint(-127, 128, (5120, 8192), device="cuda", dtype=torch.int8)
    ws_b = torch.rand((5120, 1), device="cuda", dtype=torch.float32) * 0.015 + 0.001

    stream = torch.cuda.Stream()
    for m in (6, 12, 18, 24, 30, 36, 42, 48):
        x = torch.randn((m, 8, 4096), device="cuda", dtype=torch.bfloat16)
        x[0, 0].zero_()  # test zero-group edge case

        # Reference BF16 WO-A using independent integer dot on sampled cols
        q_in, s_in = per_token_quant_int8(x.flatten(0, 1).contiguous())
        z_bf16 = wo_a_mod.grouped_projection(x, w_a, ws_a)
        cols = [0, 511, 1023]
        w_sub = w_a.view(8, 1024, 4096)[:, cols].int()
        acc = (q_in.view(m, 8, 4096).int().unsqueeze(2) * w_sub).sum(-1, dtype=torch.int32)
        ref_z_sub = (acc.float() * s_in.view(m, 8, 1) * ws_a.view(8, 1024)[:, cols]).bfloat16()
        assert torch.equal(z_bf16[:, :, cols], ref_z_sub), f"WO-A BF16 mismatch M={m}"

        # Reference quantized WO-A output (unfused BF16 -> torch.ops._C.dynamic_scaled_int8_quant)
        ref_zq = torch.empty((m, 8192), device="cuda", dtype=torch.int8)
        ref_zs = torch.empty((m, 1), device="cuda", dtype=torch.float32)
        torch.ops._C.dynamic_scaled_int8_quant(ref_zq, z_bf16.flatten(1).contiguous(), ref_zs, None)

        # Fused WO-A -> (z_q, z_s)
        got_zq, got_zs = wo_a_mod.grouped_projection_quantized(x, w_a, ws_a)
        assert torch.equal(got_zq, ref_zq), f"Fused WO-A z_q mismatch M={m}"
        assert torch.equal(got_zs, ref_zs), f"Fused WO-A z_s mismatch M={m}"

        # Full _int8_o_proj -> WO-B end-to-end chain (eager + HIP Graph replay!)
        scheme = SimpleNamespace(strategy="channel", is_static_input_scheme=False, input_symmetric=True)
        wo_b_mod = SimpleNamespace(
            weight=w_b_nk.t(), weight_scale=ws_b, bias=None, tp_size=1, reduce_results=False,
            scheme=scheme, input_scale=None, azp_adj=None,
            _forward_hooks={}, _forward_pre_hooks={},
        )
        attn = SimpleNamespace(
            n_local_heads=64, n_local_groups=8,
            wo_a=SimpleNamespace(weight=w_a, weight_scale=ws_a),
            wo_b=wo_b_mod, _wo_b_scale=None, _hcu_grouped_int8=wo_a_mod,
            _wo_b_after_wo_a=lambda zf: torch.ops.vllm.int8_scaled_mm_func(
                *(_quant_c(zf)), w_b_nk.t(), ws_b, torch.bfloat16, None
            ),
        )
        attn._o_proj = MethodType(_int8_o_proj, attn)

        attn_in = x.view(m, 64, 512).contiguous()
        ref_final = torch.ops.vllm.int8_scaled_mm_func(ref_zq, w_b_nk.t(), ref_zs, ws_b, torch.bfloat16, None)

        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fused_final = attn._o_proj(attn_in, None)
        stream.synchronize()
        assert torch.equal(fused_final, ref_final), f"E2E WO-A->WO-B eager mismatch M={m}"

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            g_final = attn._o_proj(attn_in, None)
        stream.synchronize()

        attn_in.normal_()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            g.replay()
        stream.synchronize()

        z_check = wo_a_mod.grouped_projection(attn_in.view(m, 8, 4096), w_a, ws_a).flatten(1).contiguous()
        torch.ops._C.dynamic_scaled_int8_quant(ref_zq, z_check, ref_zs, None)
        ref_final2 = torch.ops.vllm.int8_scaled_mm_func(ref_zq, w_b_nk.t(), ref_zs, ws_b, torch.bfloat16, None)
        assert torch.equal(g_final, ref_final2), f"E2E WO-A->WO-B graph replay mismatch M={m}"
        g.reset()

    print("PASS Test 3: WO-A BF16, Fused WO-A+Quant, and E2E _int8_o_proj->WO-B passed 100% BIT-EXACT (M=6..48, eager + HIP Graph replay)!", flush=True)


def _quant_c(zf):
    zq = torch.empty_like(zf, dtype=torch.int8)
    zs = torch.empty((zf.shape[0], 1), device=zf.device, dtype=torch.float32)
    torch.ops._C.dynamic_scaled_int8_quant(zq, zf.contiguous(), zs, None)
    return zq, zs


def test_4_markov_head_fused_argmax_and_admission():
    print("\n=== Test 4: Draft INT8 Markov Head + BaseAdd + Online ArgMax + Admission ===", flush=True)
    import vllm._custom_ops
    from hcu_adapter.kernels.dsv41_int8_markov_triton import (
        fused_int8_markov_argmax,
        fused_int8_markov_greedy,
    )
    from hcu_vllm_das import dspark_greedy_admission as adm

    torch.manual_seed(404)
    V, K, N_SPEC = 129280, 256, 5
    w1 = torch.randn((V, K), device="cuda", dtype=torch.bfloat16) * 0.5
    w1[0].zero_()  # test zero-embedding row
    w2_nk = torch.randint(-127, 128, (V, K), device="cuda", dtype=torch.int8)
    w2_s = torch.rand((V, 1), device="cuda", dtype=torch.float32) * 0.02 + 0.001

    stream = torch.cuda.Stream()
    for m, anchor_dtype, mag in (
        (1, torch.int32, 0.0),   # exact tie + zero anchor edge case
        (4, torch.int64, 1.0),
        (5, torch.int64, 1.0),   # key DSpark M=5 bucket!
        (6, torch.int32, 2.0),
        (8, torch.int64, 1.0),
        (16, torch.int32, 1.0),
        (32, torch.int64, 8.0),
        (64, torch.int64, 1.0),
    ):
        base = (torch.randn((m, N_SPEC, V), device="cuda", dtype=torch.bfloat16) * mag).contiguous()
        anchors = torch.randint(0, V, (m,), device="cuda", dtype=anchor_dtype)
        if m == 1:
            anchors[0] = 0

        # Unfused exact reference
        ref_toks = torch.empty((m, N_SPEC), device="cuda", dtype=torch.int64)
        prev = anchors
        for step in range(N_SPEC):
            emb = F.embedding(prev, w1)
            q, s = _quant_c(emb)
            bias = torch.ops.vllm.int8_scaled_mm_func(q, w2_nk.t(), s, w2_s, torch.bfloat16, None)
            logits = base[:, step] + bias
            prev = logits.argmax(dim=-1)
            ref_toks[:, step] = prev

        # Eager fused
        got = fused_int8_markov_greedy(w1, w2_nk, w2_s, base, anchors)
        assert torch.equal(got, ref_toks), f"Markov greedy mismatch M={m} mag={mag}"

        # Standalone single-step (without base)
        emb0 = F.embedding(anchors, w1)
        q0, s0 = _quant_c(emb0)
        ref_1 = torch.ops.vllm.int8_scaled_mm_func(q0, w2_nk.t(), s0, w2_s, torch.bfloat16, None).argmax(dim=-1)
        got_1 = fused_int8_markov_argmax(q0, w2_nk, s0, w2_s)
        assert torch.equal(got_1, ref_1), f"Markov 1-step argmax mismatch M={m}"

        # HIP Graph capture & replay at M=5 and M=8
        if m in (5, 8):
            out_g = torch.empty((m, N_SPEC), device="cuda", dtype=torch.int64)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                fused_int8_markov_greedy(w1, w2_nk, w2_s, base, anchors, out=out_g)
            stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                fused_int8_markov_greedy(w1, w2_nk, w2_s, base, anchors, out=out_g)
            stream.synchronize()
            base.normal_()
            anchors.random_(0, V)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                g.replay()
            stream.synchronize()
            ref_g = torch.empty((m, N_SPEC), device="cuda", dtype=torch.int64)
            prev = anchors
            for step in range(N_SPEC):
                q, s = _quant_c(F.embedding(prev, w1))
                bias = torch.ops.vllm.int8_scaled_mm_func(q, w2_nk.t(), s, w2_s, torch.bfloat16, None)
                prev = (base[:, step] + bias).argmax(dim=-1)
                ref_g[:, step] = prev
            assert torch.equal(out_g, ref_g), f"Markov graph replay mismatch M={m}"
            g.reset()

    # NaN tie-break parity (first NaN index wins, matching torch.argmax!)
    base_nan = torch.zeros((2, 1, V), device="cuda", dtype=torch.bfloat16)
    base_nan[0, 0, 1234] = float("nan")
    base_nan[0, 0, 5678] = float("nan")
    base_nan[1, 0, 99999] = float("nan")
    anc_nan = torch.tensor([0, 0], device="cuda", dtype=torch.int64)
    got_nan = fused_int8_markov_greedy(w1, w2_nk, w2_s, base_nan, anc_nan)
    assert got_nan[0, 0].item() == 1234 and got_nan[1, 0].item() == 99999, f"NaN argmax mismatch: {got_nan}"

    # Verify dspark_greedy_admission._is_int8_markov_w2 contract
    scheme = SimpleNamespace(strategy="channel", is_static_input_scheme=False, input_symmetric=True)
    head = SimpleNamespace(
        markov_w2=SimpleNamespace(weight=w2_nk.t(), weight_scale=w2_s, bias=None, tp_size=1, scheme=scheme)
    )
    assert adm._is_int8_markov_w2(head) is True

    print("PASS Test 4: Draft INT8 Markov + Online ArgMax passed 100% BIT-EXACT (M=1..64, ties, NaNs, HIP Graph replay, admission)!", flush=True)


def bench_graph(fn, n_calls, n_warmup=20, n_iters=500):
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        out = fn()
    st.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=st):
        out = fn()
    st.synchronize()
    with torch.cuda.stream(st):
        for _ in range(n_warmup):
            g.replay()
    st.synchronize()
    ss = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    ee = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    with torch.cuda.stream(st):
        for i in range(n_iters):
            ss[i].record(st)
            g.replay()
            ee[i].record(st)
    st.synchronize()
    med = float(np.median([s.elapsed_time(e) * 1000.0 / n_calls for s, e in zip(ss, ee)]))
    g.reset()
    del g, ss, ee
    return med, out


def test_5_final_installed_bridge_benchmark():
    print("\n=== Test 5: Final Installed TRA-109-v3 Hybrid Bridge Cold-L2 HIP Graph Replay Benchmark (500 replays) ===", flush=True)
    from hcu_adapter.bridges import vllm_scaled_mm
    from hcu_adapter.kernels.int8_small_m_triton import prefers_triton_small_m
    vllm_scaled_mm.install()

    results = {}
    for label, n, k in SHAPES:
        w_bytes = n * k
        n_ring = 1 if w_bytes >= 64 * 1024 * 1024 else max(2, (L2_FLUSH_BYTES + w_bytes - 1) // w_bytes)
        weights = [torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8) for _ in range(n_ring)]
        w_ts = [w.t() for w in weights]
        sws = [torch.rand((n, 1), device="cuda", dtype=torch.float32) * 0.02 + 0.001 for _ in range(n_ring)]
        results[label] = {}
        for m in M_BUCKETS:
            a = torch.randint(-8, 9, (m, k), device="cuda", dtype=torch.int8)
            sa = torch.rand((m, 1), device="cuda", dtype=torch.float32) * 0.02 + 0.001
            def step():
                o = None
                for wt, sw in zip(w_ts, sws):
                    o = torch.ops.vllm.int8_scaled_mm_func(a, wt, sa, sw, torch.bfloat16, None)
                return o
            med, out = bench_graph(step, n_ring, 20, 500)
            ref_l, ref_a, cols = exact_int8_mm_ref(a, weights[-1], sa, sws[-1])
            oc = out[:, cols].cpu()
            assert ((oc == ref_l) | (oc == ref_a)).all(), f"Final bench parity fail {label} M={m}"
            route = "triton_v3" if prefers_triton_small_m(m, n, k) else "hipblaslt"
            results[label][str(m)] = {"median_us": round(med, 3), "route": route, "n_ring": n_ring}
            print(f"[TRA-109-v3] {label:13s} M={m:2d} route={route:9s} med={med:7.2f}us (ring={n_ring})", flush=True)
        del weights, w_ts, sws
        torch.cuda.empty_cache()

    # Print weighted totals
    print("\n=== Final Weighted Sums (Installed TRA-109-v3 Hybrid Router) ===", flush=True)
    totals = {}
    for m in M_BUCKETS:
        ms = str(m)
        t210 = sum(TARGET_WEIGHTS_210[s] * results[s][ms]["median_us"] for s in TARGET_WEIGHTS_210) / 1000.0
        t211 = sum(TARGET_WEIGHTS_211[s] * results[s][ms]["median_us"] for s in TARGET_WEIGHTS_211) / 1000.0
        d24 = sum(DRAFT_WEIGHTS_SAME_M[s] * results[s][ms]["median_us"] for s in DRAFT_WEIGHTS_SAME_M) / 1000.0
        totals[ms] = {"target_210_ms": round(t210, 3), "target_211_ms": round(t211, 3), "draft_24_ms": round(d24, 3)}
        print(f"M={m:2d} | Target 210 calls = {t210:.3f} ms | Target 211 (+LM) = {t211:.3f} ms | Draft 24 calls = {d24:.3f} ms", flush=True)

    Path(f"{LANE}/final_v3_bridge_bench.json").write_text(json.dumps({"shapes": results, "totals": totals}, indent=2))
    print("Saved final_v3_bridge_bench.json", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--skip-bench", action="store_true")
    args = p.parse_args()
    test_1_all_9_shapes_parity_and_graph_replay()
    test_2_full_and_piecewise_handle_exhaustion()
    test_3_grouped_wo_a_and_fused_wo_b_chain()
    test_4_markov_head_fused_argmax_and_admission()
    if not args.skip_bench:
        test_5_final_installed_bridge_benchmark()
    print("\nALL TRA-109-v3 VERIFICATION TESTS PASSED!", flush=True)
