#!/usr/bin/env python3
"""Measure exact TRA-109-v3.1 baseline (hipBLASLt + Triton _int8_gemm_single_k) on nmz30 HCU[6]."""
import sys
from pathlib import Path

ADAPTER_DIR = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-109-v4/adapter-das"
sys.path.insert(0, ADAPTER_DIR)

import numpy as np
import torch

from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm as lt_scaled_mm
from hcu_adapter.kernels.int8_small_m_triton import prefers_triton_small_m, try_small_m_scaled_mm


def bench_graph(fn, n_calls, n_warmup=10, n_iters=60):
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fn()
    st.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=st):
        fn()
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
    return med


# Target Graph exact 210 calls (plus variants from prompt & LMHead)
SHAPES = [
    ("Q/KV-A",       1792,   5120, 40),
    ("WQ-B",        32768,   1280, 40),
    ("WO-B",         5120,   8192, 40),
    ("SharedGateUp", 4608,   5120, 40),
    ("SharedDown",   5120,   2304, 40),
    ("IndexerWQB",   4096,   1280,  8),
    ("EngramWKV",   25600,   6144,  2),
    ("Q/KV-A_2112",  2112,   5120,  0),
    ("WQ-B_16k",    16384,   1536,  0),
    ("LMHead",     129280,   5120,  0),
]

# Warmup hipBLASLt autotune for all shapes before graph capture
for label, n, k, _ in SHAPES:
    w = torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8)
    sw = torch.ones((n, 1), device="cuda", dtype=torch.float32) * 0.01
    for m in (24, 30, 48):
        a = torch.randint(-8, 9, (m, k), device="cuda", dtype=torch.int8)
        sa = torch.ones((m, 1), device="cuda", dtype=torch.float32) * 0.01
        if prefers_triton_small_m(m, n, k):
            try_small_m_scaled_mm(a, w, sa.reshape(-1), sw.reshape(-1))
        else:
            lt_scaled_mm(a, w, sa, sw, tune=True)
    del w, sw, a, sa
    torch.cuda.synchronize()
torch.cuda.empty_cache()

totals_ms = {24: 0.0, 30: 0.0, 48: 0.0}
for label, n, k, count in SHAPES:
    w_bytes = n * k
    n_ring = 1 if w_bytes >= 64 * 1024 * 1024 else max(2, (32 * 1024 * 1024 + w_bytes - 1) // w_bytes)
    weights = [torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8) for _ in range(n_ring)]
    sws = [torch.ones((n, 1), device="cuda", dtype=torch.float32) * 0.01 for _ in range(n_ring)]
    sws_1d = [s.reshape(-1) for s in sws]
    for m in (24, 30, 48):
        a = torch.randint(-8, 9, (m, k), device="cuda", dtype=torch.int8)
        sa = torch.ones((m, 1), device="cuda", dtype=torch.float32) * 0.01
        sa_1d = sa.reshape(-1)
        use_tri = prefers_triton_small_m(m, n, k)
        def step():
            for w, sw, sw1 in zip(weights, sws, sws_1d):
                if use_tri:
                    out = try_small_m_scaled_mm(a, w, sa_1d, sw1)
                else:
                    out = lt_scaled_mm(a, w, sa, sw, capture_group=1)
        t = bench_graph(step, n_ring, 8, 60)
        bw = (w_bytes / (t * 1e-6)) / 1e9
        layer_ms = t * count / 1000.0
        if count > 0:
            totals_ms[m] += layer_ms
        backend = "Triton_v3.1" if use_tri else "hipBLASLt"
        print(f"{label:13s} ({n:6d},{k:4d}) M={m:2d} [{backend:11s}]: {t:7.2f} us ({bw:6.1f} GB/s) | x{count:2d}={layer_ms:5.3f} ms", flush=True)
    del weights, sws, sws_1d
    torch.cuda.empty_cache()

print("\n=== TRA-109-v3.1 Baseline 210-call Target Graph Total ===")
for m in (24, 30, 48):
    print(f"M={m}: {totals_ms[m]:.3f} ms", flush=True)
