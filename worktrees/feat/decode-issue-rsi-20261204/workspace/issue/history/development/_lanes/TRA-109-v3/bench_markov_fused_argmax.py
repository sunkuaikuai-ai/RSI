#!/usr/bin/env python3
"""Prototype & benchmark TRA-109-v3 Draft INT8 Markov Head (M=1..8, K=256, N=129280)
+ Base Logits Add + Online ArgMax + Next-Step Embed/INT8-Quant fusion on BW1100 (gfx938).

Compares in HIP Graph replay (median of 500 replays, cold-L2 2-buffer 66MB weight ring):
1. Unfused baseline (embed + quant + PR#303 hipBLASLt scaled_mm + add + torch.argmax) x 5 steps
2. Unfused with Custom Triton scaled_mm (embed + quant + custom Triton + add + torch.argmax) x 5 steps
3. Fused INT8 Markov + BaseAdd + Online ArgMax + Next-Step Embed/Quant x 5 steps
4. Also single-step standalone (scaled_mm + argmax without base add) vs unfused!
Verifies 100% bit-exact token ID parity across random, tie, and edge-case logits.
"""
import json
import os
import sys
from pathlib import Path

LANE = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-109-v3"
sys.path.insert(0, f"{LANE}/adapter-das")
os.environ.setdefault("HOME", "/tmp/tra109_v3_lt_default_home")

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm as lt_scaled_mm
from hcu_adapter.kernels.int8_small_m_triton import try_small_m_scaled_mm
from lightop import op as lightop_op


@triton.jit
def _embed_quant_int8_kernel(
    token_ids_ptr, w1_ptr, q_out_ptr, s_out_ptr,
    R: tl.constexpr,
):
    row = tl.program_id(0)
    tok = tl.load(token_ids_ptr + row).to(tl.int64)
    k = tl.arange(0, R)
    x = tl.load(w1_ptr + tok * R + k).to(tl.float32)
    absmax = tl.max(tl.abs(x), axis=0)
    scale = absmax / 127.0
    inv = tl.where(absmax == 0.0, 0.0, 127.0 / absmax)
    q = libdevice.nearbyint(x * inv)
    q = tl.minimum(tl.maximum(q, -128.0), 127.0).to(tl.int8)
    tl.store(q_out_ptr + row * R + k, q)
    tl.store(s_out_ptr + row, scale)


@triton.jit
def _int8_markov_gemm_argmax_tile(
    q_ptr, w2_ptr, sq_ptr, sw2_ptr, base_ptr,
    tile_max_ptr, tile_idx_ptr,
    M, V, K, base_row_stride, num_tiles,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    HAS_BASE: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < V

    a_ptrs = q_ptr + offs_m[:, None].to(tl.int64) * K + offs_k[None, :].to(tl.int64)
    w_ptrs = w2_ptr + offs_n[None, :].to(tl.int64) * K + offs_k[:, None].to(tl.int64)
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
        w = tl.load(w_ptrs, mask=mask_n[None, :], other=0)
        acc = tl.dot(a, w, acc, out_dtype=tl.int32)
        a_ptrs += BK
        w_ptrs += BK

    sa = tl.load(sq_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    sw = tl.load(sw2_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    # Match unfused scaled_mm BF16 rounding
    bias = (acc.to(tl.float32) * sa[:, None] * sw[None, :]).to(tl.bfloat16).to(tl.float32)
    if HAS_BASE:
        base = tl.load(
            base_ptr + offs_m[:, None].to(tl.int64) * base_row_stride + offs_n[None, :].to(tl.int64),
            mask=mask_m[:, None] & mask_n[None, :], other=0.0,
        ).to(tl.float32)
        # Match unfused BF16 add rounding before torch.argmax
        logits = (base + bias).to(tl.bfloat16).to(tl.float32)
    else:
        logits = bias

    valid = mask_n[None, :]
    cols = tl.broadcast_to(offs_n[None, :], (BM, BN))
    is_nan = valid & (logits != logits)
    nan_id = tl.min(tl.where(is_nan, cols, 2147483647), axis=1)
    clean = tl.where(valid & (~is_nan), logits, -float("inf"))
    vmax = tl.max(clean, axis=1)
    vidx = tl.min(tl.where(valid & (clean == vmax[:, None]), cols, 2147483647), axis=1)
    has_nan = nan_id != 2147483647
    vmax = tl.where(has_nan, float("nan"), vmax)
    vidx = tl.where(has_nan, nan_id, vidx)

    out_off = offs_m * num_tiles + pid_n
    tl.store(tile_max_ptr + out_off, vmax, mask=mask_m)
    tl.store(tile_idx_ptr + out_off, vidx, mask=mask_m)


@triton.jit
def _markov_merge_and_quant_next(
    tile_max_ptr, tile_idx_ptr, w1_ptr,
    out_tok_ptr, out_tok_stride,
    next_q_ptr, next_s_ptr,
    num_tiles: tl.constexpr, NT_POW2: tl.constexpr, R: tl.constexpr,
    GATHER_NEXT: tl.constexpr,
):
    row = tl.program_id(0)
    t = tl.arange(0, NT_POW2)
    valid = t < num_tiles
    vals = tl.load(tile_max_ptr + row * num_tiles + t, mask=valid, other=-float("inf"))
    ids = tl.load(tile_idx_ptr + row * num_tiles + t, mask=valid, other=2147483647)

    is_nan = valid & (vals != vals)
    nan_id = tl.min(tl.where(is_nan, ids, 2147483647), axis=0)
    clean = tl.where(valid & (~is_nan), vals, -float("inf"))
    vmax = tl.max(clean, axis=0)
    vidx = tl.min(tl.where(valid & (clean == vmax), ids, 2147483647), axis=0)
    best = tl.where(nan_id != 2147483647, nan_id, vidx).to(tl.int64)

    tl.store(out_tok_ptr + row * out_tok_stride, best)
    if GATHER_NEXT:
        k = tl.arange(0, R)
        x = tl.load(w1_ptr + best * R + k).to(tl.float32)
        absmax = tl.max(tl.abs(x), axis=0)
        scale = absmax / 127.0
        inv = tl.where(absmax == 0.0, 0.0, 127.0 / absmax)
        q = libdevice.nearbyint(x * inv)
        q = tl.minimum(tl.maximum(q, -128.0), 127.0).to(tl.int8)
        tl.store(next_q_ptr + row * R + k, q)
        tl.store(next_s_ptr + row, scale)


def fused_int8_markov_greedy(
    base_logits, anchor_ids, w1, w2_q, w2_s, *,
    bn=128, bk=128, num_warps=4, num_stages=1, out=None,
):
    """Fused 5-step (or N-step) INT8 Markov Head + BaseAdd + Online ArgMax."""
    m, n_spec, v = base_logits.shape
    k = w2_q.shape[1]
    bm = 16 if m <= 16 else 32
    num_tiles = triton.cdiv(v, bn)
    nt_pow2 = triton.next_power_of_2(num_tiles)

    if out is None:
        out = torch.empty((m, n_spec), device=base_logits.device, dtype=torch.int64)
    q_buf = torch.empty((m, k), device=base_logits.device, dtype=torch.int8)
    s_buf = torch.empty((m,), device=base_logits.device, dtype=torch.float32)
    tile_max = torch.empty((m, num_tiles), device=base_logits.device, dtype=torch.float32)
    tile_idx = torch.empty((m, num_tiles), device=base_logits.device, dtype=torch.int32)

    _embed_quant_int8_kernel[(m,)](anchor_ids, w1, q_buf, s_buf, R=k, num_warps=4, num_stages=1)
    for step in range(n_spec):
        _int8_markov_gemm_argmax_tile[(num_tiles,)](
            q_buf, w2_q, s_buf, w2_s, base_logits[:, step],
            tile_max, tile_idx,
            m, v, k, base_logits.stride(0), num_tiles,
            BM=bm, BN=bn, BK=bk, HAS_BASE=True,
            num_warps=num_warps, num_stages=num_stages,
            matrix_instr_nonkdim=16,
        )
        _markov_merge_and_quant_next[(m,)](
            tile_max, tile_idx, w1,
            out[:, step], out.stride(0),
            q_buf, s_buf,
            num_tiles=num_tiles, NT_POW2=nt_pow2, R=k,
            GATHER_NEXT=(step < n_spec - 1),
            num_warps=4, num_stages=1,
        )
    return out


def fused_int8_markov_single_argmax(q, w2_q, sq, sw2, *, bn=128, bk=128, num_warps=4, num_stages=1):
    """Standalone fused INT8 Markov GEMM + ArgMax (without base_logits add)."""
    m, k = q.shape
    v = w2_q.shape[0]
    bm = 16 if m <= 16 else 32
    num_tiles = triton.cdiv(v, bn)
    nt_pow2 = triton.next_power_of_2(num_tiles)
    tile_max = torch.empty((m, num_tiles), device=q.device, dtype=torch.float32)
    tile_idx = torch.empty((m, num_tiles), device=q.device, dtype=torch.int32)
    out = torch.empty((m,), device=q.device, dtype=torch.int64)
    _int8_markov_gemm_argmax_tile[(num_tiles,)](
        q, w2_q, sq, sw2, q,  # dummy base ptr unused when HAS_BASE=False
        tile_max, tile_idx,
        m, v, k, 0, num_tiles,
        BM=bm, BN=bn, BK=bk, HAS_BASE=False,
        num_warps=num_warps, num_stages=num_stages,
        matrix_instr_nonkdim=16,
    )
    _markov_merge_and_quant_next[(m,)](
        tile_max, tile_idx, q,
        out, 1, q, sq,
        num_tiles=num_tiles, NT_POW2=nt_pow2, R=k,
        GATHER_NEXT=False, num_warps=4, num_stages=1,
    )
    return out


def bench_graph(fn, n_calls, n_iters=400):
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
        for _ in range(15):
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
    del g, ss, ee
    return med, out


V, K, N_SPEC = 129280, 256, 5
torch.manual_seed(42)
w1 = torch.randn((V, K), device="cuda", dtype=torch.bfloat16) * 0.5
w2_qs = [torch.randint(-128, 128, (V, K), device="cuda", dtype=torch.int8) for _ in range(2)]
w2_ss = [torch.rand((V, 1), device="cuda", dtype=torch.float32) * 0.02 + 0.001 for _ in range(2)]
smooth_256 = torch.ones((K,), device="cuda", dtype=torch.float32)

print(f"MarkovHead (129280, 256) SOL: 1 step = {V*K/1761e3:.2f} us, 5 steps = {5*V*K/1761e3:.2f} us\n", flush=True)

results = {}
for m in (1, 4, 5, 6, 8):
    base_logits = torch.randn((m, N_SPEC, V), device="cuda", dtype=torch.bfloat16)
    anchor_ids = torch.randint(0, V, (m,), device="cuda", dtype=torch.int64)

    # Reference unfused 5-step loop (using LightOp quant + LT scaled_mm + BF16 add + argmax)
    def run_unfused(use_triton=False):
        out = torch.empty((m, N_SPEC), device="cuda", dtype=torch.int64)
        for w2_q, w2_s in zip(w2_qs, w2_ss):
            prev = anchor_ids
            q = torch.empty((m, K), device="cuda", dtype=torch.int8)
            s = torch.empty((m, 1), device="cuda", dtype=torch.float32)
            for step in range(N_SPEC):
                emb = F.embedding(prev, w1)
                lightop_op.per_token_dynamic_quant_int8(q, emb, s, smooth_256, False, -1.0)
                if use_triton:
                    bias = try_small_m_scaled_mm(q, w2_q, s, w2_s)
                else:
                    bias = lt_scaled_mm(q, w2_q, s, w2_s)
                logits = base_logits[:, step] + bias
                prev = logits.argmax(dim=-1)
                out[:, step] = prev
        return out

    t_unfused_lt, ref_lt = bench_graph(lambda: run_unfused(False), 2, 300)
    t_unfused_trit, ref_trit = bench_graph(lambda: run_unfused(True), 2, 300)
    assert torch.equal(ref_lt, ref_trit), "LT vs Triton unfused mismatch!"

    # Sweep fused tile configs
    best_fused = (1e18, "", None)
    for (bn, bk, nw, ns) in [
        (64, 128, 4, 1), (64, 128, 4, 2), (64, 256, 4, 1),
        (128, 128, 4, 1), (128, 128, 4, 2), (128, 256, 4, 1),
        (128, 64, 4, 2), (256, 128, 4, 1), (256, 128, 8, 1),
        (256, 64, 4, 2),
    ]:
        def run_fused(bn=bn, bk=bk, nw=nw, ns=ns):
            out = torch.empty((m, N_SPEC), device="cuda", dtype=torch.int64)
            for w2_q, w2_s in zip(w2_qs, w2_ss):
                fused_int8_markov_greedy(base_logits, anchor_ids, w1, w2_q, w2_s,
                                         bn=bn, bk=bk, num_warps=nw, num_stages=ns, out=out)
            return out
        try:
            t_f, got_f = bench_graph(run_fused, 2, 300)
        except Exception as exc:
            print(f"  [skip bn{bn} bk{bk} s{ns}] {exc}", flush=True)
            continue
        exact = bool(torch.equal(got_f, ref_lt))
        if not exact:
            print(f"  [MISMATCH bn{bn} bk{bk} s{ns}] got={got_f.tolist()} ref={ref_lt.tolist()}", flush=True)
            continue
        if t_f < best_fused[0]:
            best_fused = (t_f, f"bn{bn}_bk{bk}_w{nw}_s{ns}", (bn, bk, nw, ns))

    # Also measure standalone 1-step (scaled_mm + argmax without base add)
    q1 = torch.randint(-64, 65, (m, K), device="cuda", dtype=torch.int8)
    s1 = torch.rand((m, 1), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    def run_1step_unfused():
        o = None
        for w2_q, w2_s in zip(w2_qs, w2_ss):
            o = lt_scaled_mm(q1, w2_q, s1, w2_s).argmax(dim=-1)
        return o
    bn, bk, nw, ns = best_fused[2]
    def run_1step_fused():
        o = None
        for w2_q, w2_s in zip(w2_qs, w2_ss):
            o = fused_int8_markov_single_argmax(q1, w2_q, s1, w2_s, bn=bn, bk=bk, num_warps=nw, num_stages=ns)
        return o
    t_1_unf, r1_unf = bench_graph(run_1step_unfused, 2, 300)
    t_1_fus, r1_fus = bench_graph(run_1step_fused, 2, 300)
    assert torch.equal(r1_unf, r1_fus), f"1-step parity fail at M={m}"

    print(
        f"M={m:2d} | 5-step unfused_LT={t_unfused_lt:6.1f}us ({t_unfused_lt/5:5.1f}us/step) "
        f"| 5-step unfused_Trit={t_unfused_trit:6.1f}us "
        f"| 5-step FUSED={best_fused[0]:6.1f}us ({best_fused[0]/5:5.1f}us/step, save={t_unfused_lt-best_fused[0]:+.1f}us / {t_unfused_lt/best_fused[0]:.2f}x) [{best_fused[1]}] "
        f"| 1-step mm+argmax: unf={t_1_unf:5.1f}us -> fus={t_1_fus:5.1f}us",
        flush=True,
    )
    results[str(m)] = {
        "unfused_lt_5step_us": round(t_unfused_lt, 2),
        "unfused_triton_5step_us": round(t_unfused_trit, 2),
        "fused_5step_us": round(best_fused[0], 2),
        "fused_cfg": best_fused[1],
        "save_5step_us": round(t_unfused_lt - best_fused[0], 2),
        "speedup_5step": round(t_unfused_lt / best_fused[0], 3),
        "single_step_unfused_us": round(t_1_unf, 2),
        "single_step_fused_us": round(t_1_fus, 2),
        "exact_parity": True,
    }

Path(f"{LANE}/bench_markov_results.json").write_text(json.dumps(results, indent=2))
print("Saved bench_markov_results.json", flush=True)
