#!/usr/bin/env python3
"""Quick Triton knob verification: num_stages in (0, 1, 2) and BK in (64, 128, 256)
with clean static K_DIVISIBLE constexpr (no runtime branch inside K-loop)."""
import sys
import numpy as np
import torch
import triton
import triton.language as tl

@triton.jit
def _gemm_sk1(
    a_ptr, w_ptr, sa_ptr, sw_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    K_DIV: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BN)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N

    a_ptrs = a_ptr + offs_m[:, None].to(tl.int64) * K + offs_k[None, :].to(tl.int64)
    w_ptrs = w_ptr + offs_n[None, :].to(tl.int64) * K + offs_k[:, None].to(tl.int64)
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for ki in range(0, tl.cdiv(K, BK)):
        if K_DIV:
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
            w = tl.load(w_ptrs, mask=mask_n[None, :], other=0)
        else:
            km = (ki * BK + offs_k) < K
            a = tl.load(a_ptrs, mask=mask_m[:, None] & km[None, :], other=0)
            w = tl.load(w_ptrs, mask=km[:, None] & mask_n[None, :], other=0)
        acc = tl.dot(a, w, acc, out_dtype=tl.int32)
        a_ptrs += BK
        w_ptrs += BK

    sa = tl.load(sa_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    sw = tl.load(sw_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    c = (acc.to(tl.float32) * sa[:, None] * sw[None, :]).to(tl.bfloat16)
    tl.store(out_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :].to(tl.int64),
             c, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _gemm_sk_s1(
    a_ptr, w_ptr, partial_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SPLIT_K: tl.constexpr, K_DIV: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_pid_n = tl.cdiv(N, BN)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n

    k_tiles = tl.cdiv(K, BK)
    start_tile = (pid_k * k_tiles) // SPLIT_K
    end_tile = ((pid_k + 1) * k_tiles) // SPLIT_K

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N

    base_k = start_tile * BK
    a_ptrs = a_ptr + offs_m[:, None].to(tl.int64) * K + (base_k + offs_k[None, :]).to(tl.int64)
    w_ptrs = w_ptr + offs_n[None, :].to(tl.int64) * K + (base_k + offs_k[:, None]).to(tl.int64)
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for ki in range(start_tile, end_tile):
        if K_DIV:
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
            w = tl.load(w_ptrs, mask=mask_n[None, :], other=0)
        else:
            km = (ki * BK + offs_k) < K
            a = tl.load(a_ptrs, mask=mask_m[:, None] & km[None, :], other=0)
            w = tl.load(w_ptrs, mask=km[:, None] & mask_n[None, :], other=0)
        acc = tl.dot(a, w, acc, out_dtype=tl.int32)
        a_ptrs += BK
        w_ptrs += BK

    p_base = pid_k.to(tl.int64) * M * N
    tl.store(partial_ptr + p_base + offs_m[:, None].to(tl.int64) * N + offs_n[None, :].to(tl.int64),
             acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _gemm_sk_s2(
    partial_ptr, sa_ptr, sw_ptr, out_ptr,
    M, N,
    SPLIT_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    stride_s = M.to(tl.int64) * N
    base = row.to(tl.int64) * N + offs_n.to(tl.int64)
    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(partial_ptr + s * stride_s + base, mask=mask_n, other=0)
    sa = tl.load(sa_ptr + row).to(tl.float32)
    sw = tl.load(sw_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    c = (acc.to(tl.float32) * sa * sw).to(tl.bfloat16)
    tl.store(out_ptr + base, c, mask=mask_n)


def bench(fn, n_calls, n_iters=250):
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

cases = [
    ("MarkovHead", 5, 129280, 256, [(16, bn, bk, 1, w, s) for bn in (64, 128, 256) for bk in (64, 128, 256) for w in (4,) for s in (0, 1, 2)]),
    ("MarkovHead", 24, 129280, 256, [(32, bn, bk, 1, w, s) for bn in (64, 128) for bk in (64, 128, 256) for w in (4,) for s in (0, 1, 2)]),
    ("WQ-B", 6, 32768, 1280, [(16, bn, bk, 1, 4, s) for bn in (64, 128) for bk in (128, 256) for s in (0, 1, 2)]),
    ("WQ-B", 24, 32768, 1280, [(32, bn, bk, 1, 4, s) for bn in (64, 128) for bk in (128, 256) for s in (0, 1, 2)]),
    ("WQ-B", 36, 32768, 1280, [(64, bn, bk, 1, 4, s) for bn in (64, 128) for bk in (128, 256) for s in (0, 1, 2)]),
    ("EngramWKV", 24, 25600, 6144, [(32, bn, bk, 1, 4, s) for bn in (64, 128) for bk in (128, 256) for s in (0, 1, 2)]),
    ("EngramWKV", 36, 25600, 6144, [(64, bn, bk, 1, 4, s) for bn in (64, 128) for bk in (128, 256) for s in (0, 1, 2)]),
    ("LMHead", 6, 129280, 5120, [(16, bn, bk, 1, 4, s) for bn in (64, 128) for bk in (128, 256) for s in (0, 1, 2)]),
    ("LMHead", 24, 129280, 5120, [(32, bn, bk, 1, 4, s) for bn in (64, 128) for bk in (128, 256) for s in (0, 1, 2)]),
    ("LMHead", 36, 129280, 5120, [(64, bn, bk, 1, 4, s) for bn in (64, 128) for bk in (128, 256) for s in (0, 1, 2)]),
    ("WO-B", 24, 5120, 8192, [(32, 64, bk, sk, 4, s) for bk in (128, 256) for sk in (4, 8) for s in (0, 1, 2)]),
    ("SharedGateUp", 24, 4608, 5120, [(32, 64, bk, sk, 4, s) for bk in (128, 256) for sk in (4, 8) for s in (0, 1, 2)]),
    ("IndexerWQB", 36, 4096, 1280, [(64, bn, 256, 1, 4, s) for bn in (32, 64) for s in (0, 1, 2)]),
]

for label, m, n, k, cfgs in cases:
    w_bytes = n * k
    n_ring = 1 if w_bytes >= 64 * 1024 * 1024 else max(2, (32 * 1024 * 1024 + w_bytes - 1) // w_bytes)
    weights = [torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8) for _ in range(n_ring)]
    sws = [torch.rand((n,), device="cuda", dtype=torch.float32) * 0.02 + 0.001 for _ in range(n_ring)]
    a = torch.randint(-8, 9, (m, k), device="cuda", dtype=torch.int8)
    sa = torch.rand((m,), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

    best = (1e18, None)
    all_res = []
    for (bm, bn, bk, sk, nw, ns) in cfgs:
        if sk == 1:
            g = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
            def fn(bm=bm, bn=bn, bk=bk, nw=nw, ns=ns, g=g):
                for w, sw in zip(weights, sws):
                    _gemm_sk1[g](a, w, sa, sw, out, m, n, k, BM=bm, BN=bn, BK=bk, K_DIV=(k % bk == 0),
                                 num_warps=nw, num_stages=ns, matrix_instr_nonkdim=16)
                return out
        else:
            partial = torch.empty((sk, m, n), device="cuda", dtype=torch.int32)
            g1 = (triton.cdiv(m, bm) * triton.cdiv(n, bn), sk)
            g2 = (m, triton.cdiv(n, 256))
            def fn(bm=bm, bn=bn, bk=bk, sk=sk, nw=nw, ns=ns, partial=partial, g1=g1, g2=g2):
                for w, sw in zip(weights, sws):
                    _gemm_sk_s1[g1](a, w, partial, m, n, k, BM=bm, BN=bn, BK=bk, SPLIT_K=sk, K_DIV=(k % bk == 0),
                                    num_warps=nw, num_stages=ns, matrix_instr_nonkdim=16)
                    _gemm_sk_s2[g2](partial, sa, sw, out, m, n, SPLIT_K=sk, BLOCK_N=256, num_warps=4, num_stages=1)
                return out
        try:
            t, _ = bench(fn, n_ring, 200)
        except Exception:
            continue
        tag = f"sk{sk}_bm{bm}_bn{bn}_bk{bk}_s{ns}"
        all_res.append((t, tag))
        if t < best[0]:
            best = (t, tag)
    all_res.sort()
    top3 = "  ".join(f"{tag}={t:.2f}us" for t, tag in all_res[:3])
    print(f"{label:13s} M={m:2d} (SOL={w_bytes/1761e3:5.1f}us) | {top3}", flush=True)
    del weights, sws
    torch.cuda.empty_cache()
