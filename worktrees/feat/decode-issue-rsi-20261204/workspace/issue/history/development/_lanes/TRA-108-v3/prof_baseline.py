#!/usr/bin/env python3
import os
import torch
import torch.distributed as dist
import deep_ep

def main():
    assert torch.cuda.is_available()
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(29590 + (os.getpid() % 1000)))
    os.environ.setdefault("ROCSHMEM_BACKEND", "ipc")
    dist.init_process_group("nccl", rank=0, world_size=1)
    pg = dist.group.WORLD
    capacity = 256
    hidden = 5120
    rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(capacity, hidden, 1, 384)
    buf = deep_ep.Buffer(pg, num_rdma_bytes=rdma_bytes, low_latency_mode=True, num_qps_per_rank=384)
    buf.set_low_latency_layout_num_experts(384)
    buf.clean_low_latency_buffer(capacity, hidden, 384, quant_group_size=0, num_topk=6)
    torch.cuda.synchronize()

    s_cap = torch.cuda.Stream()

    def bench_graph(g, iters=60, warmup=10):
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

    # 1. Phase breakdown for 384e (Target): dispatch_send, dispatch_recv, dispatch_full, combine_send, combine_recv, combine_full, 40L
    print("=== Target 384e, topk=6, INT8 dispatch, BF16 combine (return_recv_hook=True) ===")
    for M in (12, 24, 30, 48, 96, 252):
        torch.manual_seed(0)
        x = torch.randn(M, hidden, dtype=torch.bfloat16, device="cuda") * 0.5
        ids = torch.stack([torch.randperm(384, device="cuda")[:6] for _ in range(M)]).to(torch.int64).contiguous()
        w = torch.softmax(torch.randn(M, 6, device="cuda"), dim=-1).float().contiguous()
        eout = torch.randn(384, capacity, hidden, dtype=torch.bfloat16, device="cuda") * 0.1
        out = torch.empty_like(x)

        # Warmup once
        _, _, h, _, hk = buf.low_latency_dispatch(x, ids, w, capacity, 384, quant_type=1, quant_group_size=0, fp8_round_scale=False, async_finish=False, return_recv_hook=True)
        hk()
        _, _, chk = buf.low_latency_combine(eout, ids, w, h, zero_copy=False, async_finish=False, return_recv_hook=True, out=out)
        chk()
        torch.cuda.synchronize()

        # Capture 2 iterations per graph so ping-pong stays even (or 1 iter of disp+comb? note disp flips once, comb flips once -> 2 flips -> even!)
        # Wait: disp_send + disp_recv = 1 flip! So 2 calls of disp_send/recv keeps buffer_idx even!
        g_dsend = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_dsend, stream=s_cap):
            for _ in range(2):
                _, _, h0, _, hk0 = buf.low_latency_dispatch(x, ids, w, capacity, 384, quant_type=1, quant_group_size=0, fp8_round_scale=False, async_finish=False, return_recv_hook=True)
                # Note: in real run recv must run before next dispatch on same buf, here 2 calls hit buf0 and buf1
        # Better: capture pair (disp_send + disp_recv) * 2, or time via torch.profiler on a 40L graph!
        g_pair = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_pair, stream=s_cap):
            for _ in range(40):
                _, _, h0, _, hk0 = buf.low_latency_dispatch(x, ids, w, capacity, 384, quant_type=1, quant_group_size=0, fp8_round_scale=False, async_finish=False, return_recv_hook=True)
                hk0()
                _, _, chk0 = buf.low_latency_combine(eout, ids, w, h0, zero_copy=False, async_finish=False, return_recv_hook=True, out=out)
                chk0()
        # Single fused (return_recv_hook=False) 40L graph
        g_pair_nohook = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_pair_nohook, stream=s_cap):
            for _ in range(40):
                _, _, h0, _, _ = buf.low_latency_dispatch(x, ids, w, capacity, 384, quant_type=1, quant_group_size=0, fp8_round_scale=False, async_finish=False, return_recv_hook=False)
                _, _, _ = buf.low_latency_combine(eout, ids, w, h0, zero_copy=False, async_finish=False, return_recv_hook=False, out=out)

        t40_hook_us = bench_graph(g_pair, iters=30, warmup=5)
        t40_nohook_us = bench_graph(g_pair_nohook, iters=30, warmup=5)
        print(f"M={M:3d}: 40L(hook=True)={t40_hook_us/1000:.3f} ms ({t40_hook_us/40:.2f} us/L) | 40L(hook=False)={t40_nohook_us/1000:.3f} ms ({t40_nohook_us/40:.2f} us/L)")

    # 2. Torch profiler kernel-by-kernel breakdown on M=24, 48 (hook=True and hook=False)
    for M in (24, 48):
        x = torch.randn(M, hidden, dtype=torch.bfloat16, device="cuda") * 0.5
        ids = torch.stack([torch.randperm(384, device="cuda")[:6] for _ in range(M)]).to(torch.int64).contiguous()
        w = torch.softmax(torch.randn(M, 6, device="cuda"), dim=-1).float().contiguous()
        eout = torch.randn(384, capacity, hidden, dtype=torch.bfloat16, device="cuda") * 0.1
        out = torch.empty_like(x)
        # Warmup
        for _ in range(5):
            _, _, h0, _, hk0 = buf.low_latency_dispatch(x, ids, w, capacity, 384, quant_type=1, quant_group_size=0, fp8_round_scale=False, async_finish=False, return_recv_hook=True)
            hk0()
            _, _, chk0 = buf.low_latency_combine(eout, ids, w, h0, zero_copy=False, async_finish=False, return_recv_hook=True, out=out)
            chk0()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(20):
                _, _, h0, _, hk0 = buf.low_latency_dispatch(x, ids, w, capacity, 384, quant_type=1, quant_group_size=0, fp8_round_scale=False, async_finish=False, return_recv_hook=True)
                hk0()
                _, _, chk0 = buf.low_latency_combine(eout, ids, w, h0, zero_copy=False, async_finish=False, return_recv_hook=True, out=out)
                chk0()
            torch.cuda.synchronize()
        print(f"\n=== Profiler (hook=True, 20 iters) M={M} ===")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=12))

        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof2:
            for _ in range(20):
                _, _, h0, _, _ = buf.low_latency_dispatch(x, ids, w, capacity, 384, quant_type=1, quant_group_size=0, fp8_round_scale=False, async_finish=False, return_recv_hook=False)
                _, _, _ = buf.low_latency_combine(eout, ids, w, h0, zero_copy=False, async_finish=False, return_recv_hook=False, out=out)
            torch.cuda.synchronize()
        print(f"\n=== Profiler (hook=False, 20 iters) M={M} ===")
        print(prof2.key_averages().table(sort_by="cuda_time_total", row_limit=12))

    # 3. Draft 5L (128e, BF16, topk=3)
    print("\n=== Draft 5L (128e, BF16, topk=3) ===")
    for M in (20, 25, 40):
        x = torch.randn(M, hidden, dtype=torch.bfloat16, device="cuda") * 0.5
        ids = torch.stack([torch.randperm(128, device="cuda")[:3] for _ in range(M)]).to(torch.int64).contiguous()
        w = torch.softmax(torch.randn(M, 3, device="cuda"), dim=-1).float().contiguous()
        out = torch.empty_like(x)
        g_d = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_d, stream=s_cap):
            for _ in range(5):
                recv, _, h0, _, hk0 = buf.low_latency_dispatch(x, ids, w, capacity, 128, quant_type=0, quant_group_size=0, fp8_round_scale=False, async_finish=False, return_recv_hook=True)
                hk0()
                _, _, chk0 = buf.low_latency_combine(recv, ids, w, h0, zero_copy=False, async_finish=False, return_recv_hook=True, out=out)
                chk0()
        t5_us = bench_graph(g_d, iters=30, warmup=5)
        print(f"Draft M={M:2d}: 5L={t5_us/1000:.3f} ms ({t5_us/5:.2f} us/L)")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
