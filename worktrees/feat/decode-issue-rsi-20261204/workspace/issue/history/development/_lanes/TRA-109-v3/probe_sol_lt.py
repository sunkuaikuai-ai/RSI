#!/usr/bin/env python3
"""Quick SOL HBM bandwidth + hipBLASLt solution inspection on gfx938 (BW1100)."""
import ctypes
import os
import sys
import tempfile
import time
from pathlib import Path

LANE = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-109-v3"
sys.path.insert(0, f"{LANE}/adapter-das")

# Isolate HOME so we don't touch container's ~/.cache
tmp_home = tempfile.mkdtemp(prefix="tra109_v3_probe_")
os.environ["HOME"] = tmp_home

import torch
import numpy as np

print("Device:", torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0))

# 1. Measure effective HBM read/copy bandwidth
n_bytes = 256 * 1024 * 1024
src = torch.empty(n_bytes, dtype=torch.int8, device="cuda")
dst = torch.empty(n_bytes, dtype=torch.int8, device="cuda")
for _ in range(10):
    dst.copy_(src)
torch.cuda.synchronize()
s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
times = []
for _ in range(50):
    s.record()
    dst.copy_(src)
    e.record()
    e.synchronize()
    times.append(s.elapsed_time(e))
med_ms = float(np.median(times))
bw_gbs = (2 * n_bytes) / (med_ms * 1e-3) / 1e9
print(f"HBM copy 256MB: {med_ms:.4f} ms -> effective BW = {bw_gbs:.1f} GB/s")
del src, dst
torch.cuda.empty_cache()

# 2. Test int8_scaled_mm_cpp default & inspect choices via HCU_INT8_LT_DEBUG
os.environ["HCU_INT8_LT_DEBUG"] = "1"
from hcu_adapter.kernels import int8_scaled_mm_cpp as lt_mod

shapes = [
    ("Q/KV-A", 1792, 5120),
    ("WQ-B", 32768, 1280),
    ("WO-B", 5120, 8192),
    ("SharedGateUp", 4608, 5120),
    ("SharedDown", 5120, 2304),
    ("IndexerWQB", 4096, 1280),
    ("EngramWKV", 25600, 6144),
    ("LMHead", 129280, 5120),
    ("MarkovHead", 129280, 256),
]

lib = lt_mod._library()
assert lib is not None, "lib failed to load"
name_fn = lib.hcu_int8_lt_name
name_fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
name_fn.restype = ctypes.c_int

def get_name(m, n, k):
    buf = ctypes.create_string_buffer(512)
    rc = name_fn(0, m, n, k, buf, 512)
    return buf.value.decode() if rc == 1 else f"<rc={rc}>"

print("\n=== Default hipBLASLt solutions at M=24 (and M=5 for Markov) ===")
for label, n, k in shapes:
    m = 5 if label == "MarkovHead" else 24
    a = torch.randint(-8, 9, (m, k), device="cuda", dtype=torch.int8)
    w = torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8)
    sa = torch.ones((m, 1), device="cuda", dtype=torch.float32) * 0.01
    sw = torch.ones((n, 1), device="cuda", dtype=torch.float32) * 0.01
    out = lt_mod.try_scaled_mm(a, w, sa, sw, tune=False)
    torch.cuda.synchronize()
    sol = get_name(m, n, k)
    print(f"{label:14s} M={m:2d} N={n:6d} K={k:4d} ok={out is not None} default_sol={sol}")

print("\n=== Running tune=True at M=24 (and M=5 for Markov) ===")
for label, n, k in shapes:
    m = 5 if label == "MarkovHead" else 24
    a = torch.randint(-8, 9, (m, k), device="cuda", dtype=torch.int8)
    w = torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8)
    sa = torch.ones((m, 1), device="cuda", dtype=torch.float32) * 0.01
    sw = torch.ones((n, 1), device="cuda", dtype=torch.float32) * 0.01
    t0 = time.perf_counter()
    out = lt_mod.try_scaled_mm(a, w, sa, sw, tune=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    sol = get_name(m, n, k)
    print(f"{label:14s} M={m:2d} N={n:6d} K={k:4d} ok={out is not None} tune_s={dt:.2f}s tuned_sol={sol}")
