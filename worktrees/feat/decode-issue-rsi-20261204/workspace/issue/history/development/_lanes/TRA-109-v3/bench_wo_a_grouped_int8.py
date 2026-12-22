#!/usr/bin/env python3
"""Benchmark & prototype TRA-109-v3 Grouped INT8 WO-A (8, 1024, 4096) at M=6..48:
1. Clean bc0e00d baseline breakdown (input quant + _grouped_int8 + WO-B input quant).
2. Fast bit-exact input quantizer tuning (num_warps=4/8/16, num_stages=1 vs lightop.quant).
3. _grouped_int8 tile / Split-K / num_stages / matrix_instr_nonkdim sweep (BF16 output).
4. Epilogue-fused WO-A -> (z_q [M, 8192] int8, z_s [M, 1] fp32) feeding WO-B directly.
All timed in cold-L2 HIP Graph replay (median of 300 replays, 2-buffer 67MB weight ring).
"""
import json
import sys
from pathlib import Path

LANE = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-109-v3"
sys.path.insert(0, f"{LANE}/adapter-das")

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from hcu_adapter.kernels.dsv41_grouped_int8_triton import grouped_projection, _quantizer
from lightop.quant import per_token_quant_int8
from lightop import op as lightop_op
import vllm._custom_ops  # registers torch.ops._C.dynamic_scaled_int8_quant


# Exact same arithmetic as lightop._per_token_quant_int8, testing warps/vectorization
@triton.jit
def _fast_in_quant_int8(x_ptr, xq_ptr, scale_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    row_id = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + row_id.to(tl.int64) * N + cols).to(tl.float32)
    absmax = tl.maximum(tl.max(tl.abs(x)), 1e-10)
    scale_x = absmax / 127
    x_q = x * (127 / absmax)
    x_q = libdevice.nearbyint(x_q).to(tl.int8)
    tl.store(xq_ptr + row_id.to(tl.int64) * N + cols, x_q)
    tl.store(scale_ptr + row_id, scale_x)


@triton.jit
def _grouped_int8_v3_sk1(
    codes, weight, row_scale, channel_scale, out, rows,
    groups: tl.constexpr, rank: tl.constexpr, width: tl.constexpr,
    bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr,
):
    m = tl.program_id(0) * bm + tl.arange(0, bm)
    n = tl.program_id(1) * bn + tl.arange(0, bn)
    group = tl.program_id(2)
    k = tl.arange(0, bk)
    mask_m = m < rows
    a = codes + (m[:, None].to(tl.int64) * groups + group) * width + k[None, :].to(tl.int64)
    b = weight + (group * rank + n[None, :].to(tl.int64)) * width + k[:, None].to(tl.int64)
    acc = tl.zeros((bm, bn), dtype=tl.int32)
    for _ in range(width // bk):
        av = tl.load(a, mask=mask_m[:, None], other=0)
        bv = tl.load(b)
        acc = tl.dot(av, bv, acc, out_dtype=tl.int32)
        a += bk
        b += bk
    xs = tl.load(row_scale + m * groups + group, mask=mask_m, other=0.0).to(tl.float32)
    ws = tl.load(channel_scale + group * rank + n).to(tl.float32)
    v = (acc.to(tl.float32) * xs[:, None] * ws[None, :]).to(tl.bfloat16)
    tl.store(out + (m[:, None].to(tl.int64) * groups + group) * rank + n[None, :].to(tl.int64),
             v, mask=mask_m[:, None])


@triton.jit
def _grouped_int8_splitk_s1(
    codes, weight, partial, rows,
    groups: tl.constexpr, rank: tl.constexpr, width: tl.constexpr,
    bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr, split_k: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    group = tl.program_id(1)
    pid_k = tl.program_id(2)
    num_n = rank // bn
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n

    k_tiles = width // bk
    t_start = (pid_k * k_tiles) // split_k
    t_end = ((pid_k + 1) * k_tiles) // split_k

    m = pid_m * bm + tl.arange(0, bm)
    n = pid_n * bn + tl.arange(0, bn)
    k = tl.arange(0, bk)
    mask_m = m < rows

    base_k = t_start * bk
    a = codes + (m[:, None].to(tl.int64) * groups + group) * width + (base_k + k[None, :]).to(tl.int64)
    b = weight + (group * rank + n[None, :].to(tl.int64)) * width + (base_k + k[:, None]).to(tl.int64)
    acc = tl.zeros((bm, bn), dtype=tl.int32)
    for _ in range(t_start, t_end):
        av = tl.load(a, mask=mask_m[:, None], other=0)
        bv = tl.load(b)
        acc = tl.dot(av, bv, acc, out_dtype=tl.int32)
        a += bk
        b += bk

    out_cols = groups * rank
    p_base = pid_k.to(tl.int64) * rows * out_cols
    p_ptrs = partial + p_base + (m[:, None].to(tl.int64) * groups + group) * rank + n[None, :].to(tl.int64)
    tl.store(p_ptrs, acc, mask=mask_m[:, None])


@triton.jit
def _grouped_int8_splitk_s2_bf16(
    partial, row_scale, channel_scale, out, rows,
    groups: tl.constexpr, rank: tl.constexpr, split_k: tl.constexpr, block_n: tl.constexpr,
):
    row = tl.program_id(0)
    pid_n = tl.program_id(1)
    group = tl.program_id(2)
    n = pid_n * block_n + tl.arange(0, block_n)
    out_cols = groups * rank
    stride_s = rows.to(tl.int64) * out_cols
    base = (row.to(tl.int64) * groups + group) * rank + n.to(tl.int64)
    acc = tl.zeros((block_n,), dtype=tl.int32)
    for s in tl.static_range(split_k):
        acc += tl.load(partial + s * stride_s + base)
    xs = tl.load(row_scale + row * groups + group).to(tl.float32)
    ws = tl.load(channel_scale + group * rank + n).to(tl.float32)
    v = (acc.to(tl.float32) * xs * ws).to(tl.bfloat16)
    tl.store(out + base, v)


@triton.jit
def _grouped_int8_splitk_s2_quant(
    partial, row_scale, channel_scale, z_q, z_s, rows,
    groups: tl.constexpr, rank: tl.constexpr, split_k: tl.constexpr,
):
    row = tl.program_id(0)
    OUT_COLS: tl.constexpr = groups * rank  # 8192
    cols = tl.arange(0, OUT_COLS)
    grp = cols // rank

    stride_s = rows.to(tl.int64) * OUT_COLS
    base = row.to(tl.int64) * OUT_COLS + cols.to(tl.int64)
    acc = tl.zeros((OUT_COLS,), dtype=tl.int32)
    for s in tl.static_range(split_k):
        acc += tl.load(partial + s * stride_s + base)
    xs = tl.load(row_scale + row * groups + grp).to(tl.float32)
    ws = tl.load(channel_scale + cols).to(tl.float32)
    v = (acc.to(tl.float32) * xs * ws).to(tl.bfloat16).to(tl.float32)
    absmax = tl.max(tl.abs(v), axis=0)
    scale = absmax / 127.0
    inv = tl.where(absmax == 0.0, 0.0, 127.0 / absmax)
    q = libdevice.nearbyint(v * inv)
    q = tl.minimum(tl.maximum(q, -128.0), 127.0).to(tl.int8)
    tl.store(z_q + base, q)
    tl.store(z_s + row, scale)


def bench_graph(fn, n_calls, n_iters=300):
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


G, R, K = 8, 1024, 4096
N_RING = 2
weights = [torch.randint(-128, 128, (G * R, K), device="cuda", dtype=torch.int8) for _ in range(N_RING)]
w_scales = [torch.rand((G * R, 1), device="cuda", dtype=torch.float32) * 0.02 + 0.001 for _ in range(N_RING)]
smooth_8192 = torch.ones((G * R,), device="cuda", dtype=torch.float32)
orig_q_kernel = _quantizer()

print(f"WO-A (8, 1024, 4096) SOL = {G*R*K / 1761e3:.2f} us/layer ({40*G*R*K/1761e6:.3f} ms / 40L)\n", flush=True)

summary = {}
for m in (6, 12, 18, 24, 30, 36, 42, 48):
    torch.manual_seed(100 + m)
    x = torch.randn((m, G, K), device="cuda", dtype=torch.bfloat16)
    x[0, 0].zero_()

    # Reference outputs
    ref_q_in, ref_s_in = per_token_quant_int8(x.reshape(m * G, K).contiguous())
    ref_z = grouped_projection(x, weights[-1], w_scales[-1])
    ref_zf = ref_z.flatten(1).contiguous()
    ref_zq = torch.empty((m, G * R), device="cuda", dtype=torch.int8)
    ref_zs = torch.empty((m, 1), device="cuda", dtype=torch.float32)
    lightop_op.per_token_dynamic_quant_int8(ref_zq, ref_zf, ref_zs, smooth_8192, False, -1.0)

    # 1. Measure input quantizer variants (in 4-call ring to amortize launch overhead!)
    def q_base():
        for _ in range(4):
            q, s = per_token_quant_int8(x.reshape(m * G, K).contiguous())
        return q, s
    t_qin_base, _ = bench_graph(q_base, 4, 200)

    best_qw = (t_qin_base, 4)
    for qw in (4, 8, 16):
        def q_fast(qw=qw):
            q = torch.empty((m * G, K), device="cuda", dtype=torch.int8)
            s = torch.empty((m * G,), device="cuda", dtype=torch.float32)
            for _ in range(4):
                _fast_in_quant_int8[(m * G,)](x, q, s, K, K, num_warps=qw, num_stages=1)
            return q, s
        t_qf, (qf, sf) = bench_graph(q_fast, 4, 200)
        assert torch.equal(qf, ref_q_in) and torch.equal(sf, ref_s_in.reshape(-1)), f"in_q mismatch qw={qw}"
        if t_qf < best_qw[0]:
            best_qw = (t_qf, qw)
    in_qw = best_qw[1]

    # 2. Measure clean bc0e00d baseline: WO-A only & WO-A + WO-B quant
    def run_base_woa():
        o = None
        for w, ws in zip(weights, w_scales):
            o = grouped_projection(x, w, ws)
        return o

    def run_base_full():
        zq = torch.empty((m, G * R), device="cuda", dtype=torch.int8)
        zs = torch.empty((m, 1), device="cuda", dtype=torch.float32)
        for w, ws in zip(weights, w_scales):
            z = grouped_projection(x, w, ws).flatten(1)
            lightop_op.per_token_dynamic_quant_int8(zq, z, zs, smooth_8192, False, -1.0)
        return zq, zs

    def run_base_full_vllm_c():
        zq = torch.empty((m, G * R), device="cuda", dtype=torch.int8)
        zs = torch.empty((m, 1), device="cuda", dtype=torch.float32)
        for w, ws in zip(weights, w_scales):
            z = grouped_projection(x, w, ws).flatten(1)
            torch.ops._C.dynamic_scaled_int8_quant(zq, z, zs, None)
        return zq, zs

    t_base_woa, _ = bench_graph(run_base_woa, N_RING, 300)
    t_base_full, _ = bench_graph(run_base_full, N_RING, 300)
    t_base_full_c, (ref_zq_c, ref_zs_c) = bench_graph(run_base_full_vllm_c, N_RING, 300)
    assert torch.equal(ref_zq, ref_zq_c) and torch.equal(ref_zs, ref_zs_c), "lightop vs vllm._C mismatch"

    # 3. Sweep _grouped_int8 BF16 output (using exact _fast_in_quant_int8!)
    bm = 16 if m <= 16 else 32 if m <= 32 else 64
    best_bf16 = (1e18, "", None)
    for (bn, bk, sk, nw, ns) in [
        (64, 256, 1, 4, 2), (64, 256, 1, 4, 1), (64, 128, 1, 4, 2), (64, 128, 1, 4, 1),
        (128, 256, 1, 4, 1), (128, 128, 1, 4, 2), (128, 128, 1, 4, 1),
        (64, 256, 2, 4, 2), (64, 256, 2, 4, 1), (64, 128, 2, 4, 2), (64, 128, 2, 4, 1),
        (64, 128, 4, 4, 2), (64, 128, 4, 4, 1),
        (128, 128, 2, 4, 1), (128, 256, 2, 4, 1), (128, 128, 4, 4, 1),
    ]:
        if sk == 1:
            g1 = (triton.cdiv(m, bm), R // bn, G)
            def fn_c(bn=bn, bk=bk, nw=nw, ns=ns, g1=g1):
                q = torch.empty((m * G, K), device="cuda", dtype=torch.int8)
                s = torch.empty((m * G,), device="cuda", dtype=torch.float32)
                out = torch.empty((m, G, R), device="cuda", dtype=torch.bfloat16)
                for w, ws in zip(weights, w_scales):
                    _fast_in_quant_int8[(m * G,)](x, q, s, K, K, num_warps=in_qw, num_stages=1)
                    _grouped_int8_v3_sk1[g1](q, w, s, ws, out, m, G, R, K, bm, bn, bk,
                                             num_warps=nw, num_stages=ns, matrix_instr_nonkdim=16)
                return out
        else:
            g1 = (triton.cdiv(m, bm) * (R // bn), G, sk)
            g2 = (m, R // 256, G)
            def fn_c(bn=bn, bk=bk, sk=sk, nw=nw, ns=ns, g1=g1, g2=g2):
                q = torch.empty((m * G, K), device="cuda", dtype=torch.int8)
                s = torch.empty((m * G,), device="cuda", dtype=torch.float32)
                partial = torch.empty((sk, m, G * R), device="cuda", dtype=torch.int32)
                out = torch.empty((m, G, R), device="cuda", dtype=torch.bfloat16)
                for w, ws in zip(weights, w_scales):
                    _fast_in_quant_int8[(m * G,)](x, q, s, K, K, num_warps=in_qw, num_stages=1)
                    _grouped_int8_splitk_s1[g1](q, w, partial, m, G, R, K, bm, bn, bk, sk,
                                                num_warps=nw, num_stages=ns, matrix_instr_nonkdim=16)
                    _grouped_int8_splitk_s2_bf16[g2](partial, s, ws, out, m, G, R, sk, 256,
                                                     num_warps=4, num_stages=1)
                return out
        try:
            t, o = bench_graph(fn_c, N_RING, 200)
        except Exception as exc:
            print(f"  [skip bf16 sk{sk} bn{bn} bk{bk} s{ns}] {exc}")
            continue
        ok = bool(torch.equal(o, ref_z))
        if ok and t < best_bf16[0]:
            best_bf16 = (t, f"sk{sk}_bm{bm}_bn{bn}_bk{bk}_w{nw}_s{ns}", (bn, bk, sk, nw, ns))

    # 4. Sweep Fused WO-A -> (z_q, z_s) directly (using exact _fast_in_quant_int8!)
    best_fused = (1e18, "", None)
    for (bn, bk, sk, nw, ns, qw) in [
        (64, 256, 1, 4, 1, 8), (64, 128, 1, 4, 1, 8), (128, 128, 1, 4, 1, 8), (128, 256, 1, 4, 1, 8),
        (64, 256, 2, 4, 1, 8), (64, 128, 2, 4, 1, 8), (128, 128, 2, 4, 1, 8), (128, 256, 2, 4, 1, 8),
        (64, 128, 4, 4, 1, 8), (128, 128, 4, 4, 1, 8), (64, 256, 2, 4, 2, 8), (64, 128, 2, 4, 2, 8),
        (64, 128, 4, 4, 2, 8), (64, 256, 1, 4, 2, 8), (128, 128, 2, 4, 1, 4), (128, 256, 2, 4, 1, 4),
    ]:
        g1 = (triton.cdiv(m, bm) * (R // bn), G, sk)
        def fn_f(bn=bn, bk=bk, sk=sk, nw=nw, ns=ns, qw=qw, g1=g1):
            q = torch.empty((m * G, K), device="cuda", dtype=torch.int8)
            s = torch.empty((m * G,), device="cuda", dtype=torch.float32)
            partial = torch.empty((sk, m, G * R), device="cuda", dtype=torch.int32)
            zq = torch.empty((m, G * R), device="cuda", dtype=torch.int8)
            zs = torch.empty((m, 1), device="cuda", dtype=torch.float32)
            for w, ws in zip(weights, w_scales):
                _fast_in_quant_int8[(m * G,)](x, q, s, K, K, num_warps=in_qw, num_stages=1)
                _grouped_int8_splitk_s1[g1](q, w, partial, m, G, R, K, bm, bn, bk, sk,
                                            num_warps=nw, num_stages=ns, matrix_instr_nonkdim=16)
                _grouped_int8_splitk_s2_quant[(m,)](partial, s, ws, zq, zs, m, G, R, sk,
                                                    num_warps=qw, num_stages=1)
            return zq, zs
        try:
            t, (zq_got, zs_got) = bench_graph(fn_f, N_RING, 200)
        except Exception:
            continue
        if torch.equal(zq_got, ref_zq) and torch.equal(zs_got, ref_zs):
            if t < best_fused[0]:
                best_fused = (t, f"sk{sk}_bm{bm}_bn{bn}_bk{bk}_w{nw}_s{ns}_qw{qw}", (bn, bk, sk, nw, ns, qw))
        else:
            qdiff = int((zq_got.int() - ref_zq.int()).abs().max().item())
            sdiff = float((zs_got - ref_zs).abs().max().item())
            print(f"  [fused parity sk{sk} bn{bn} bk{bk}] qdiff={qdiff} sdiff={sdiff:.2e}", flush=True)

    print(
        f"M={m:2d} | inQ: base={t_qin_base:4.2f}us fast(w{in_qw})={best_qw[0]:4.2f}us "
        f"| base_WOA={t_base_woa:5.2f}us -> opt_BF16={best_bf16[0]:5.2f}us ({40*(t_base_woa-best_bf16[0])/1000:+.3f}ms) [{best_bf16[1]}] "
        f"| base_full(lop={t_base_full:5.2f}us, C={t_base_full_c:5.2f}us) -> FUSED_Q={best_fused[0]:5.2f}us (save_lop={40*(t_base_full-best_fused[0])/1000:+.3f}ms, save_C={40*(t_base_full_c-best_fused[0])/1000:+.3f}ms) [{best_fused[1]}]",
        flush=True,
    )
    summary[str(m)] = {
        "in_q_base_us": round(t_qin_base, 3),
        "in_q_fast_us": round(best_qw[0], 3),
        "in_q_warps": in_qw,
        "base_woa_us": round(t_base_woa, 3),
        "opt_woa_bf16_us": round(best_bf16[0], 3),
        "opt_woa_bf16_cfg": best_bf16[1],
        "save_bf16_40L_ms": round(40.0 * (t_base_woa - best_bf16[0]) / 1000.0, 3),
        "base_full_us": round(t_base_full, 3),
        "fused_woa_quant_us": round(best_fused[0], 3),
        "fused_woa_quant_cfg": best_fused[1],
        "save_fused_40L_ms": round(40.0 * (t_base_full - best_fused[0]) / 1000.0, 3),
    }

Path(f"{LANE}/bench_wo_a_results.json").write_text(json.dumps(summary, indent=2))
print("Saved bench_wo_a_results.json", flush=True)
