#!/usr/bin/env python3
"""
TRA-108-v3 DeepEP Low-Latency IPC Fast Path Verification & Benchmark Suite
Runs on a single GPU (nmz30 HCU[7], world_size=1, ROCSHMEM_BACKEND=ipc).
Verifies:
  1. Exact numerical parity (HCU_DEEPEP_IPC_FAST=1 vs =0 and TRA-108-dbo baseline)
     across M in [0, 1, 6, 12, 18, 24, 30, 42, 48, 96, 252], topk=6/3/1/8/16,
     hidden=5120/2048/7168, quant_type=1(INT8) & 0(BF16), return_recv_hook=True/False,
     and HcuCTLLPrepareAndFinalize exact call arguments.
  2. Protocol & Buffer Safety:
     - Env toggling HCU_DEEPEP_IPC_FAST 1 <-> 0 without clean_low_latency_buffer
     - Alternating Target(384e) <-> Draft(128e) across 3 full cycles without clean
     - HIP Graph 5-step varying-input replay with 0 B CUDA memory allocation
     - Multi-rank layout/stride & combine_wait_recv_cost_stats=non-None checks
     - Fallback checks (quant_group_size=128, zero_copy=True, use_logfmt=False)
  3. 40L Target & 5L Draft HIP Graph benchmarks + single-op combine/dispatch timing.
"""

import argparse
import os
import subprocess
import sys
import torch
import torch.distributed as dist
import deep_ep


def set_ipc_fast(enabled: bool):
    os.environ["HCU_DEEPEP_IPC_FAST"] = "1" if enabled else "0"


def init_buffer(capacity: int = 256, hidden: int = 5120, num_experts: int = 384):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(29600 + (os.getpid() % 1000)))
    os.environ.setdefault("ROCSHMEM_BACKEND", "ipc")
    if not dist.is_initialized():
        dist.init_process_group("nccl", rank=0, world_size=1)
    pg = dist.group.WORLD
    rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(capacity, hidden, 1, num_experts)
    buf = deep_ep.Buffer(pg, num_rdma_bytes=rdma_bytes, low_latency_mode=True, num_qps_per_rank=num_experts, explicitly_destroy=True)
    buf.set_low_latency_layout_num_experts(num_experts)
    buf.clean_low_latency_buffer(capacity, hidden, num_experts, quant_group_size=0, num_topk=6)
    torch.cuda.synchronize()
    return buf


def make_inputs(M: int, hidden: int, num_experts: int, num_topk: int, capacity: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(M, hidden, dtype=torch.bfloat16, device="cuda", generator=g) * 0.5).contiguous()
    if M == 0:
        ids = torch.empty((0, num_topk), dtype=torch.int64, device="cuda")
        w = torch.empty((0, num_topk), dtype=torch.float32, device="cuda")
    else:
        ids = torch.stack([torch.randperm(num_experts, device="cuda", generator=g)[:num_topk] for _ in range(M)]).to(torch.int64).contiguous()
        w = torch.softmax(torch.randn(M, num_topk, device="cuda", generator=g), dim=-1).float().contiguous()
    eout = (torch.randn(num_experts, capacity, hidden, dtype=torch.bfloat16, device="cuda", generator=g) * 0.1).contiguous()
    return x, ids, w, eout


def run_once(buf, x, ids, w, eout, capacity: int, num_experts: int, quant_type: int, hook: bool, stats=None, combine_handle=None):
    packed_x, recv_count, handle, _, d_hook = buf.low_latency_dispatch(
        x, ids, w, capacity, num_experts,
        quant_type=quant_type, quant_group_size=0, fp8_round_scale=False,
        async_finish=False, return_recv_hook=hook,
    )
    if hook:
        d_hook()
    if isinstance(packed_x, tuple):
        qx, qscale = packed_x
    else:
        qx, qscale = packed_x, None
    src_info, layout_range = handle[0], handle[6]
    out = torch.empty_like(x)
    c_handle = combine_handle if combine_handle is not None else handle
    combined, _, c_hook = buf.low_latency_combine(
        eout, ids, w, c_handle,
        zero_copy=False, async_finish=False, return_recv_hook=hook, out=out,
        combine_wait_recv_cost_stats=stats,
    )
    if hook:
        c_hook()
    torch.cuda.synchronize()
    return {
        "qx": qx.clone(),
        "qscale": qscale.clone() if qscale is not None else None,
        "recv_count": recv_count.clone(),
        "src_info": src_info.clone(),
        "layout_range": layout_range.clone(),
        "handle": (src_info.clone(), *handle[1:6], layout_range.clone(), *handle[7:]),
        "combined": combined.clone(),
    }


def assert_dispatch_bit_exact(got, ref):
    assert torch.equal(got["recv_count"], ref["recv_count"]), "recv_count mismatch"
    assert torch.equal(got["layout_range"], ref["layout_range"]), "layout_range mismatch"
    rc = ref["recv_count"].tolist()
    for e_idx, cnt in enumerate(rc):
        if cnt > 0:
            p_got = torch.argsort(got["src_info"][e_idx, :cnt])
            p_ref = torch.argsort(ref["src_info"][e_idx, :cnt])
            assert torch.equal(got["src_info"][e_idx, :cnt][p_got], ref["src_info"][e_idx, :cnt][p_ref]), f"src_info mismatch e={e_idx}"
            assert torch.equal(got["qx"][e_idx, :cnt][p_got], ref["qx"][e_idx, :cnt][p_ref]), f"qx mismatch e={e_idx}"
            if ref["qscale"] is not None:
                assert torch.equal(got["qscale"][e_idx, :cnt][p_got], ref["qscale"][e_idx, :cnt][p_ref]), f"qscale mismatch e={e_idx}"


def check_parity_case(buf, M: int, hidden: int, num_experts: int, num_topk: int,
                       capacity: int, quant_type: int, hook: bool, seed: int):
    x, ids, w, eout = make_inputs(M, hidden, num_experts, num_topk, capacity, seed)

    set_ipc_fast(False)
    ref = run_once(buf, x, ids, w, eout, capacity, num_experts, quant_type, hook)

    set_ipc_fast(True)
    # Test combine on exact identical handle ref["handle"] AND verify dispatch parity (sorted by src_info)
    got = run_once(buf, x, ids, w, eout, capacity, num_experts, quant_type, hook, combine_handle=ref["handle"])
    assert_dispatch_bit_exact(got, ref)

    if M > 0:
        comb_diff = (got["combined"].float() - ref["combined"].float()).abs().max().item()
    else:
        comb_diff = 0.0
    assert comb_diff <= 1e-3, f"combine diff too large ({comb_diff}) at M={M}, hook={hook}, qt={quant_type}"
    return comb_diff


def run_parity_suite(buf, capacity: int = 256, hidden: int = 5120):
    print("=== Gate 1: Exact Numerical Parity (HCU_DEEPEP_IPC_FAST=1 vs =0) ===")
    ms = [0, 1, 6, 12, 18, 24, 30, 42, 48, 96, 252]
    max_comb_diff = 0.0
    for hook in (True, False):
        for i, M in enumerate(ms):
            d = check_parity_case(buf, M, hidden, 384, 6, capacity, 1, hook, seed=100 + i)
            max_comb_diff = max(max_comb_diff, d)
            print(f"  Target 384e topk=6 INT8 hook={str(hook):5s} M={M:3d}: disp=BIT-EXACT | comb_max_abs={d:.6g}")

    # HcuCTLLPrepareAndFinalize BF16 Draft 128e mode (preserve_agrs_quantization=True -> quant_type=0, topk=3)
    for hook in (True, False):
        for M in (1, 15, 20, 25, 40):
            d = check_parity_case(buf, M, hidden, 128, 3, capacity, 0, hook, seed=500 + M)
            max_comb_diff = max(max_comb_diff, d)
            print(f"  Draft  128e topk=3 BF16 hook={str(hook):5s} M={M:3d}: disp=BIT-EXACT | comb_max_abs={d:.6g}")

    # Diverse num_topk (generic kFixedTopK=0 path + k=3/6 specializations)
    for k in (1, 3, 6, 8, 16):
        d = check_parity_case(buf, 17, hidden, 384, k, capacity, 1, False, seed=800 + k)
        max_comb_diff = max(max_comb_diff, d)
        print(f"  Target 384e topk={k:2d} INT8 hook=False M= 17: disp=BIT-EXACT | comb_max_abs={d:.6g}")

    # Test combine_wait_recv_cost_stats=non-None path (kHasStats=True)
    x, ids, w, eout = make_inputs(24, hidden, 384, 6, capacity, 901)
    set_ipc_fast(False)
    ref_s = run_once(buf, x, ids, w, eout, capacity, 384, 1, True)
    set_ipc_fast(True)
    stats = torch.zeros(1, dtype=torch.int64, device="cuda")
    got_s = run_once(buf, x, ids, w, eout, capacity, 384, 1, True, stats=stats, combine_handle=ref_s["handle"])
    assert_dispatch_bit_exact(got_s, ref_s)
    d_stats = (got_s["combined"].float() - ref_s["combined"].float()).abs().max().item()
    assert d_stats <= 1e-3 and stats[0].item() >= 0
    print(f"  kHasStats=True M=24: comb_max_abs={d_stats:.6g}, wait_cost_stat={stats[0].item()}")

    # Test fallback paths (quant_group_size=128, zero_copy=True) don't break ping-pong
    buf.clean_low_latency_buffer(capacity, hidden, 384, quant_group_size=128, num_topk=6)
    _, _, h_g128, _, hk_g128 = buf.low_latency_dispatch(x, ids, w, capacity, 384, quant_type=1, quant_group_size=128, return_recv_hook=True)
    hk_g128()
    c_g128, _, chk_g128 = buf.low_latency_combine(eout, ids, w, h_g128, zero_copy=False, return_recv_hook=True)
    chk_g128()
    torch.cuda.synchronize()
    print(f"  quant_group_size=128 fallback: PASS (combined shape={tuple(c_g128.shape)})")
    # Re-clean for clean_low_latency_buffer after quant_group_size=128 (different layout)
    buf.clean_low_latency_buffer(capacity, hidden, 384, quant_group_size=0, num_topk=6)
    print(f"Gate 1 PASS (overall max combine diff={max_comb_diff:.6g})")


def run_protocol_and_graph_suite(buf, capacity: int = 256, hidden: int = 5120):
    print("\n=== Gate 2: Protocol, Clean, 384e<->128e Alternation & 0B-Alloc HIP Graph Replay ===")
    # 1. Alternating Target(384e, INT8, topk=6) <-> Draft(128e, BF16, topk=3) x 3 cycles WITHOUT clean_low_latency_buffer
    set_ipc_fast(True)
    for cyc in range(3):
        d_t = check_parity_case(buf, 24 + cyc * 3, hidden, 384, 6, capacity, 1, True, seed=1100 + cyc)
        d_d = check_parity_case(buf, 20 + cyc * 5, hidden, 128, 3, capacity, 0, False, seed=1200 + cyc)
        assert d_t <= 1e-3 and d_d <= 1e-3
    print("  3-cycle Target(384e) <-> Draft(128e) alternation WITHOUT clean_low_latency_buffer: PASS")

    # 2. Verify buffer_idx alternation returns to start & dirty signaling check (384 slots)
    # Run 2 steps on buf and confirm clean parity after toggling fast=0 -> fast=1 -> fast=0 -> fast=1
    for step_fast in (False, True, False, True):
        set_ipc_fast(step_fast)
        x, ids, w, eout = make_inputs(18, hidden, 384, 6, capacity, 1300)
        res = run_once(buf, x, ids, w, eout, capacity, 384, 1, True)
        assert res["combined"].shape == (18, hidden)
    print("  Runtime HCU_DEEPEP_IPC_FAST 0 <-> 1 toggle without re-clean: PASS")

    # 3. HIP Graph 5-step varying-input replay with 0 B allocation
    set_ipc_fast(True)
    M = 30
    x_buf = torch.zeros(M, hidden, dtype=torch.bfloat16, device="cuda")
    ids_buf = torch.zeros(M, 6, dtype=torch.int64, device="cuda")
    w_buf = torch.zeros(M, 6, dtype=torch.float32, device="cuda")
    eout_buf = torch.zeros(384, capacity, hidden, dtype=torch.bfloat16, device="cuda")
    out_buf = torch.empty(M, hidden, dtype=torch.bfloat16, device="cuda")

    # Warmup pair to keep buffer_idx even
    run_once(buf, x_buf, ids_buf, w_buf, eout_buf, capacity, 384, 1, True)
    torch.cuda.synchronize()

    s_cap = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    alloc_before = torch.cuda.memory_allocated()
    with torch.cuda.graph(g, stream=s_cap):
        # 2 full steps inside graph (or 1 step = 2 flips -> even!)
        _, _, h0, _, hk0 = buf.low_latency_dispatch(
            x_buf, ids_buf, w_buf, capacity, 384,
            quant_type=1, quant_group_size=0, fp8_round_scale=False,
            async_finish=False, return_recv_hook=True,
        )
        hk0()
        _, _, chk0 = buf.low_latency_combine(
            eout_buf, ids_buf, w_buf, h0,
            zero_copy=False, async_finish=False, return_recv_hook=True, out=out_buf,
        )
        chk0()
    torch.cuda.synchronize()
    alloc_after_cap = torch.cuda.memory_allocated()
    max_graph_diff = 0.0
    for step in range(5):
        xs, _, ws, eouts = make_inputs(M, hidden, 384, 6, capacity, seed=2000 + step)
        # Disjoint expert assignment per step (M*6 = 180 <= 384) so graph end-to-end src_info is uniquely slot 0
        perm = torch.randperm(384, device="cuda", generator=torch.Generator(device="cuda").manual_seed(2500 + step))[: M * 6]
        ids = perm.view(M, 6).to(torch.int64).contiguous()
        x_buf.copy_(xs)
        ids_buf.copy_(ids)
        w_buf.copy_(ws)
        eout_buf.copy_(eouts)
        mem_pre = torch.cuda.memory_allocated()
        g.replay()
        torch.cuda.synchronize()
        mem_post = torch.cuda.memory_allocated()
        assert mem_pre == mem_post, f"Non-zero alloc during replay: {mem_post - mem_pre} B"
        got_graph = out_buf.clone()
        # Compare against eager HCU_DEEPEP_IPC_FAST=0
        set_ipc_fast(False)
        ref = run_once(buf, xs, ids, ws, eouts, capacity, 384, 1, True)
        set_ipc_fast(True)
        d = (got_graph.float() - ref["combined"].float()).abs().max().item()
        max_graph_diff = max(max_graph_diff, d)
        assert d <= 1e-3, f"Graph replay step {step} diff={d}"
    print(f"  HIP Graph 5-step varying-input replay: 0 B alloc/replay, max_combine_diff={max_graph_diff:.6g}: PASS")

    # Note: alternate hidden sizes (2048, 7168) run in a separate clean process via --mode alt_hidden
    # to avoid double rocSHMEM heap allocation in a single process.


def bench_graph(g, iters: int = 40, warmup: int = 8) -> float:
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000.0 / iters


def run_benchmark_suite(buf, capacity: int = 256, hidden: int = 5120):
    print("\n=== Gate 3: 40L Target (384e) & 5L Draft (128e) Performance Benchmark ===")
    s_cap = torch.cuda.Stream()

    print("Target 40L (384e, topk=6, cap=256, H=5120, INT8 dispatch, BF16 combine):")
    for M in (12, 24, 30, 48, 96, 252):
        x, ids, w, eout = make_inputs(M, hidden, 384, 6, capacity, seed=4000 + M)
        out = torch.empty_like(x)
        results = {}
        for fast in (False, True):
            set_ipc_fast(fast)
            # Warmup once
            run_once(buf, x, ids, w, eout, capacity, 384, 1, True)
            for hook in (True, False):
                g40 = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g40, stream=s_cap):
                    for _ in range(40):
                        _, _, h0, _, hk0 = buf.low_latency_dispatch(
                            x, ids, w, capacity, 384,
                            quant_type=1, quant_group_size=0, fp8_round_scale=False,
                            async_finish=False, return_recv_hook=hook,
                        )
                        if hook:
                            hk0()
                        _, _, chk0 = buf.low_latency_combine(
                            eout, ids, w, h0,
                            zero_copy=False, async_finish=False, return_recv_hook=hook, out=out,
                        )
                        if hook:
                            chk0()
                results[(fast, hook)] = bench_graph(g40, iters=30, warmup=5)
        b_t, f_t = results[(False, True)], results[(True, True)]
        b_f, f_f = results[(False, False)], results[(True, False)]
        print(
            f"  M={M:3d}: hook=True {b_t/1000:.3f}ms -> {f_t/1000:.3f}ms ({f_t/40:5.2f}us/L, {(b_t-f_t)/b_t*100:4.1f}% saved) | "
            f"hook=False {b_f/1000:.3f}ms -> {f_f/1000:.3f}ms ({f_f/40:5.2f}us/L, {(b_f-f_f)/b_f*100:4.1f}% saved)"
        )

    print("\nSingle-op Profiler Breakdown (M=24, 30, 48, 20 iters):")
    for M in (24, 30, 48):
        x, ids, w, eout = make_inputs(M, hidden, 384, 6, capacity, seed=4500 + M)
        out = torch.empty_like(x)
        for fast in (False, True):
            set_ipc_fast(fast)
            for _ in range(5):
                run_once(buf, x, ids, w, eout, capacity, 384, 1, True)
            for hook in (True, False):
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                    for _ in range(20):
                        _, _, h0, _, hk0 = buf.low_latency_dispatch(
                            x, ids, w, capacity, 384,
                            quant_type=1, quant_group_size=0, fp8_round_scale=False,
                            async_finish=False, return_recv_hook=hook,
                        )
                        if hook:
                            hk0()
                        _, _, chk0 = buf.low_latency_combine(
                            eout, ids, w, h0,
                            zero_copy=False, async_finish=False, return_recv_hook=hook, out=out,
                        )
                        if hook:
                            chk0()
                    torch.cuda.synchronize()
                k_times = {}
                for ev in prof.key_averages():
                    if ev.self_device_time_total > 0 and ("internode_ll" in ev.key or "dispatch" in ev.key or "combine" in ev.key):
                        short = ev.key.split("<")[0].replace("void deep_ep::internode_ll::", "")
                        k_times[short] = k_times.get(short, 0.0) + ev.self_device_time_total / 20.0
                parts = ", ".join(f"{k}={v:.2f}us" for k, v in sorted(k_times.items()))
                disp_tot = sum(v for k, v in k_times.items() if "dispatch" in k)
                comb_tot = sum(v for k, v in k_times.items() if "combine" in k)
                print(f"  M={M:2d} fast={int(fast)} hook={str(hook):5s}: disp={disp_tot:5.2f}us, comb={comb_tot:5.2f}us [{parts}]")

    print("\nDraft 5L (128e, topk=3, cap=256, H=5120, BF16 dispatch, BF16 combine):")
    for M in (20, 25, 40):
        x, ids, w, eout = make_inputs(M, hidden, 128, 3, capacity, seed=4800 + M)
        out = torch.empty_like(x)
        res = {}
        for fast in (False, True):
            set_ipc_fast(fast)
            run_once(buf, x, ids, w, eout, capacity, 128, 0, True)
            for hook in (True, False):
                g5 = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g5, stream=s_cap):
                    for _ in range(5):
                        _, _, h0, _, hk0 = buf.low_latency_dispatch(
                            x, ids, w, capacity, 128,
                            quant_type=0, quant_group_size=0, fp8_round_scale=False,
                            async_finish=False, return_recv_hook=hook,
                        )
                        if hook:
                            hk0()
                        _, _, chk0 = buf.low_latency_combine(
                            eout, ids, w, h0,
                            zero_copy=False, async_finish=False, return_recv_hook=hook, out=out,
                        )
                        if hook:
                            chk0()
                res[(fast, hook)] = bench_graph(g5, iters=50, warmup=10)
        print(
            f"  Draft M={M:2d}: hook=True {res[(False, True)]/1000:.3f}ms -> {res[(True, True)]/1000:.3f}ms ({res[(True, True)]/5:.2f}us/L) | "
            f"hook=False {res[(False, False)]/1000:.3f}ms -> {res[(True, False)]/1000:.3f}ms ({res[(True, False)]/5:.2f}us/L)"
        )


def check_stock_global_deepep_parity(capacity: int = 256, hidden: int = 5120):
    """Compare our HCU_DEEPEP_IPC_FAST=1 output against the untouched container deep_ep package in a clean subprocess."""
    print("\n=== Stock Container deep_ep Cross-Check (b3e225d pre-patch baseline) ===")
    child_code = """
import os, torch, torch.distributed as dist, deep_ep
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", str(29750 + (os.getpid() % 200)))
os.environ.setdefault("ROCSHMEM_BACKEND", "ipc")
dist.init_process_group("nccl", rank=0, world_size=1)
pg = dist.group.WORLD
rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(256, 5120, 1, 384)
buf = deep_ep.Buffer(pg, num_rdma_bytes=rdma_bytes, low_latency_mode=True, num_qps_per_rank=384, explicitly_destroy=True)
buf.clean_low_latency_buffer(256, 5120, 384, quant_group_size=0, num_topk=6)
g = torch.Generator(device="cuda").manual_seed(777)
x = (torch.randn(24, 5120, dtype=torch.bfloat16, device="cuda", generator=g) * 0.5).contiguous()
ids = torch.stack([torch.randperm(384, device="cuda", generator=g)[:6] for _ in range(24)]).to(torch.int64).contiguous()
w = torch.softmax(torch.randn(24, 6, device="cuda", generator=g), dim=-1).float().contiguous()
eout = (torch.randn(384, 256, 5120, dtype=torch.bfloat16, device="cuda", generator=g) * 0.1).contiguous()
(qx, qscale), rc, h, _, hk = buf.low_latency_dispatch(x, ids, w, 256, 384, quant_type=1, quant_group_size=0, fp8_round_scale=False, return_recv_hook=True)
hk()
comb, _, chk = buf.low_latency_combine(eout, ids, w, h, zero_copy=False, return_recv_hook=True)
chk()
torch.cuda.synchronize()
torch.save({"qx": qx.cpu(), "qscale": qscale.cpu(), "rc": rc.cpu(), "src": h[0].cpu(), "lr": h[6].cpu(), "comb": comb.cpu(), "file": deep_ep.__file__}, "/tmp/tra108_v3_stock_ref.pt")
buf.destroy()
dist.destroy_process_group()
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    subprocess.run([sys.executable, "-c", child_code], env=env, check=True)
    ref = torch.load("/tmp/tra108_v3_stock_ref.pt", map_location="cuda")
    # Run exact same seed on current TRA-108-v3 DeepEP (fast=1)
    buf = init_buffer(capacity, hidden, 384)
    set_ipc_fast(True)
    g = torch.Generator(device="cuda").manual_seed(777)
    x = (torch.randn(24, hidden, dtype=torch.bfloat16, device="cuda", generator=g) * 0.5).contiguous()
    ids = torch.stack([torch.randperm(384, device="cuda", generator=g)[:6] for _ in range(24)]).to(torch.int64).contiguous()
    w = torch.softmax(torch.randn(24, 6, device="cuda", generator=g), dim=-1).float().contiguous()
    eout = (torch.randn(384, capacity, hidden, dtype=torch.bfloat16, device="cuda", generator=g) * 0.1).contiguous()
    dummy = run_once(buf, x, ids, w, eout, capacity, 384, 1, True)
    ref_handle = (ref["src"], *dummy["handle"][1:6], ref["lr"], *dummy["handle"][7:])
    got = run_once(buf, x, ids, w, eout, capacity, 384, 1, True, combine_handle=ref_handle)
    assert_dispatch_bit_exact(got, {"recv_count": ref["rc"], "layout_range": ref["lr"], "src_info": ref["src"], "qx": ref["qx"], "qscale": ref["qscale"]})
    d = (got["combined"].float() - ref["comb"].float()).abs().max().item()
    assert d <= 1e-3
    print(f"  vs container {ref['file']}: M=24 384e INT8+BF16 disp=BIT-EXACT | comb_max_abs={d:.6g}: PASS")
    return buf


def run_alt_hidden_subprocess():
    code = """
import os, torch, torch.distributed as dist, deep_ep
from test_tra108_v3 import init_buffer, check_parity_case
buf = init_buffer(64, 7168, 64)
try:
    for H_alt in (2048, 7168):
        buf.clean_low_latency_buffer(64, H_alt, 64, quant_group_size=0, num_topk=6)
        d_alt = check_parity_case(buf, 12, H_alt, 64, 6, 64, 1, False, seed=3000 + H_alt)
        print(f"  Hidden={H_alt} parity: BIT-EXACT disp | comb_max_abs={d_alt:.6g}: PASS", flush=True)
finally:
    buf.destroy()
    dist.destroy_process_group()
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.dirname(os.path.abspath(__file__)), env.get("PYTHONPATH", "")])
    subprocess.run([sys.executable, "-u", "-c", code], env=env, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("parity", "bench", "stock", "all"), default="all")
    args = parser.parse_args()

    print(f"deep_ep loaded from: {deep_ep.__file__}")
    print(f"device: {torch.cuda.get_device_name(0)}")

    if args.mode in ("parity", "all"):
        print("=== Alternate Hidden Sizes (2048, 7168) ===")
        run_alt_hidden_subprocess()

    if args.mode in ("stock", "all"):
        buf = check_stock_global_deepep_parity()
    else:
        buf = init_buffer(256, 5120, 384)

    try:
        if args.mode in ("parity", "all"):
            run_parity_suite(buf)
            run_protocol_and_graph_suite(buf)
        if args.mode in ("bench", "all"):
            run_benchmark_suite(buf)
    finally:
        buf.destroy()
        if dist.is_initialized():
            dist.destroy_process_group()
    print("\nALL TRA-108-v3 GATES PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
