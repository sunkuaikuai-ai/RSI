#!/usr/bin/env python3
"""Baseline profiler for TRA-122-v2 on nmz30 HCU[2] (TRA-122 DeepGEMM + TRA-114-v2 mHC)."""
import os, sys, statistics
LANE = os.path.dirname(os.path.abspath(__file__))
DEV = os.path.dirname(os.path.dirname(LANE))
sys.path.insert(0, os.path.join(LANE, "deepgemm"))
sys.path.insert(0, os.path.join(LANE, "vllm-hcu", "adapter_extension", "src"))
sys.path.insert(0, os.path.join(LANE, "adapter-das"))

import torch
import deepgemm
import triton
from hcu_adapter.kernels import mhc_boundary_triton as mb
from hcu_adapter.kernels.mhc_stage2_cpp import available as s2_avail

dev = torch.device("cuda:0")

def bench_graph(fn, reps=1, warmup=5, iters=30, rounds=5):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    vals = []
    for _ in range(rounds):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(iters):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        vals.append(s.elapsed_time(e) * 1000.0 / (iters * reps))
    return statistics.median(vals)

print("=== DeepGEMM Baseline (TRA-122) on HCU[2] ===")
E, M_pad, K13, N13, K2, N2 = 48, 2048, 5120, 4608, 2304, 5120
torch.manual_seed(42)
a1 = torch.randint(-127, 127, (E, M_pad, K13), dtype=torch.int8, device=dev)
a1_s = torch.rand((E, M_pad, 1), dtype=torch.float32, device=dev) * 0.05 + 0.01
w13 = deepgemm.view_w4a8_moe_hipc_weight_n32_layout(deepgemm.pack_w4a8_moe_hipc_weight(torch.randint(-128, 127, (E, N13, K13 // 2), dtype=torch.int8, device=dev)))
w13_s = torch.rand((E, N13, 1), dtype=torch.float32, device=dev) * 0.01 + 0.001
w2 = deepgemm.view_w4a8_moe_hipc_weight_n32_layout(deepgemm.pack_w4a8_moe_hipc_weight(torch.randint(-128, 127, (E, N2, K2 // 2), dtype=torch.int8, device=dev)))
w2_s = torch.rand((E, N2, 1), dtype=torch.float32, device=dev) * 0.01 + 0.001

ws = torch.empty((E, M_pad, K2), dtype=torch.bfloat16, device=dev)
mi = torch.empty((E, M_pad, K2), dtype=torch.int8, device=dev)
ms = torch.empty((E, M_pad, 1), dtype=torch.float32, device=dev)
out = torch.empty((E, M_pad, N2), dtype=torch.bfloat16, device=dev)
ra = torch.zeros((E * M_pad,), dtype=torch.int32, device=dev)
sig = torch.zeros((E * (M_pad // 64),), dtype=torch.int32, device=dev)

gen = torch.Generator(device="cpu").manual_seed(1234)
c_u = torch.bincount(torch.randint(0, E, (180,), generator=gen), minlength=E).to(torch.int32).to(dev)
c_sk4 = c_u.clone()
for idx, val in zip([0, 7, 19, 33], [18, 20, 17, 22]):
    c_sk4[idx] = val
# Wave 3 dp0 M=24 (~45.7/48 active experts, 144 routes total)
c_m24 = torch.bincount(torch.randint(0, E, (144,), generator=gen), minlength=E).to(torch.int32).to(dev)

for name, c, hint in [
    ("uniform_3p75", c_u, 16),
    ("m24_144routes", c_m24, 16),
    ("skewed_4hot", c_sk4, 16),
    ("all16", torch.full((E,), 16, dtype=torch.int32, device=dev), 16),
    ("all24", torch.full((E,), 24, dtype=torch.int32, device=dev), 32),
]:
    t_w13_f1 = bench_graph(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_silu_clamp_quant_hipc((a1, a1_s), (w13, w13_s), mi, ms, ws, ra, c, hint, clamp_limit=10.0, mode=1))
    t_w13_f2 = bench_graph(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_silu_clamp_quant_hipc((a1, a1_s), (w13, w13_s), mi, ms, ws, ra, c, hint, clamp_limit=10.0, mode=2))
    t_w2_sbo = bench_graph(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mi, ms), (w2, w2_s), out, c, hint, enable_overlap=True, signal=sig))
    t_w2_nosbo = bench_graph(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mi, ms), (w2, w2_s), out, c, hint, enable_overlap=False))
    t_w2_1326 = bench_graph(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mi, ms), (w2, w2_s), out, c, hint, config={"MODE": 1326}, enable_overlap=True, signal=sig))
    t_e2e = bench_graph(lambda: (
        deepgemm.m_grouped_w4a8_gemm_nt_masked_silu_clamp_quant_hipc((a1, a1_s), (w13, w13_s), mi, ms, ws, ra, c, hint, clamp_limit=10.0, mode=0),
        deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mi, ms), (w2, w2_s), out, c, hint, enable_overlap=True, signal=sig),
    ))
    act_e = int((c > 0).sum().item())
    print(f"{name:14s} (act={act_e}/48): W13_4W={t_w13_f1:6.2f} W13_8W={t_w13_f2:6.2f} | W2_sbo={t_w2_sbo:6.2f} W2_nosbo={t_w2_nosbo:6.2f} W2_1326={t_w2_1326:6.2f} | E2E={t_e2e:6.2f}us ({t_e2e*0.04:.2f}ms/40L)")

print("\n=== mHC Baseline (TRA-114-v2) on HCU[2] ===")
s2_fn = s2_avail()
assert s2_fn is not None
fns = [torch.randn((24, 20480), dtype=torch.float32, device=dev) * 0.02 for _ in range(8)]
scales = [torch.randn((3,), dtype=torch.float32, device=dev) * 0.1 for _ in range(8)]
bases = [torch.randn((24,), dtype=torch.float32, device=dev) * 0.1 for _ in range(8)]
nws = [torch.randn((5120,), dtype=torch.bfloat16, device=dev) for _ in range(8)]
for f in fns:
    mb._pack_fn(f, 32)
for m in [6, 12, 24, 30, 48, 64]:
    ress = [torch.randn((m, 4, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    xas = [torch.randn((m, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    xbs = [torch.randn((m, 5120), dtype=torch.bfloat16, device=dev) for _ in range(8)]
    posts = [torch.rand((m, 4, 1), dtype=torch.float32, device=dev) for _ in range(8)]
    combs = [torch.rand((m, 4, 4), dtype=torch.float32, device=dev) * 0.25 for _ in range(8)]
    prevs = [torch.rand((m, 4), dtype=torch.float32, device=dev) * 0.25 for _ in range(8)]
    idx = [0]
    def run_ma():
        i = idx[0] & 7; idx[0] += 1
        return mb.boundary_with_norm(ress[i], fns[i], scales[i], bases[i], prevs[i], xas[i], posts[i], combs[i], x_add=xbs[i], norm_weight=nws[i], norm_eps=1e-6, emit_int8=True)
    def run_am():
        i = idx[0] & 7; idx[0] += 1
        return mb.boundary_with_norm(ress[i], fns[i], scales[i], bases[i], prevs[i], xas[i], posts[i], combs[i], x_add=None, norm_weight=nws[i], norm_eps=1e-6, emit_int8=True)
    # Also measure Stage 1 alone & Stage 2 alone on M=24
    t_ma = bench_graph(run_ma, reps=40)
    t_am = bench_graph(run_am, reps=40)
    print(f"M={m:3d}: MA={t_ma:5.2f}us AM={t_am:5.2f}us | 79-seam={(t_ma*39 + t_am*40)/1000:.3f}ms | 80-seam={(t_ma*40 + t_am*40)/1000:.3f}ms")

# Detailed Stage1 vs Stage2 breakdown on M=24
m = 24
res = torch.randn((m, 4, 5120), dtype=torch.bfloat16, device=dev)
xa = torch.randn((m, 5120), dtype=torch.bfloat16, device=dev)
xb = torch.randn((m, 5120), dtype=torch.bfloat16, device=dev)
post = torch.rand((m, 4, 1), dtype=torch.float32, device=dev)
comb = torch.rand((m, 4, 4), dtype=torch.float32, device=dev) * 0.25
prev = torch.rand((m, 4), dtype=torch.float32, device=dev) * 0.25
fn_p = mb._pack_fn(fns[0], 32)
mix = torch.empty((160, m, 24), device=dev, dtype=torch.float32)
sq = torch.empty((160, m), device=dev, dtype=torch.float32)
upd = torch.empty_like(res)
lay = torch.empty((m, 5120), device=dev, dtype=torch.bfloat16)
t_s1 = bench_graph(lambda: mb._boundary_partials_packed[(triton.cdiv(m, 16), 160)](xa, xb, res, post, comb, prev, fn_p, upd, lay, mix, sq, m, 5120, xa.stride(0), xb.stride(0), res.stride(0), HC=4, MIX=24, MIX_PAD=32, BLOCK_M=16, BLOCK_K=32, HAS_POST=True, HAS_ADD=True, HAS_COMBINE=True, num_warps=2, num_stages=1, matrix_instr_nonkdim=16, enable_fp_fusion=False), reps=40)
t_s2 = bench_graph(lambda: s2_fn(mix, sq, scales[0], bases[0], lay, nws[0], 1e-20, 1e-6, 2.0, 1e-6, 20, True), reps=40)
print(f"M=24 Stage1_triton={t_s1:.2f}us + Stage2_dual={t_s2:.2f}us = {t_s1+t_s2:.2f}us")
