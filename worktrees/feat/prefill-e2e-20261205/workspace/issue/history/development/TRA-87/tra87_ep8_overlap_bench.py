#!/usr/bin/env python3
"""TRA-87 Stage-1: Standalone 8-GPU EP8 Prefill DBO/TBO Overlap Benchmark on gfx938.

Measures on real DeepEP g70d2b2 intranode HT dispatch/combine + real Tensor Core GEMMs:
  - Arm A: Single batch (4096 tokens/rank = 32768 total)
  - Arm B: Two microbatches (2 x 2048 tokens/rank) serial
  - Arm C: Two microbatches (2 x 2048 tokens/rank) overlapped on (compute_stream, comm_stream)
Sweeps DeepEP SM count (48, 32, 24, 16) and 1-buffer vs 2-buffer modes.
"""
import argparse
import json
import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist
import deep_ep


WORLD = 8
WIDTH = 5120
TOPK = 6
LOCAL_EXPERTS = 52
NUM_EXPERTS = WORLD * LOCAL_EXPERTS


def make_routing(rank: int, num_tokens: int, seed_offset: int, device):
    g = torch.Generator(device="cpu").manual_seed(1234 + rank * 97 + seed_offset)
    # Uniformly distributed top-6 experts across 416 experts (realistic post-EPLB balance)
    topk_idx = torch.randint(0, NUM_EXPERTS, (num_tokens, TOPK), generator=g, dtype=torch.int64, device="cpu")
    # Ensure distinct experts per token
    base = torch.arange(TOPK, dtype=torch.int64).unsqueeze(0)
    topk_idx = (topk_idx[:, :1] + base * 67) % NUM_EXPERTS
    topk_weights = torch.full((num_tokens, TOPK), 1.0 / TOPK, dtype=torch.float32)
    return topk_idx.to(device), topk_weights.to(device)


def make_configs(num_sms: int):
    # Match production TRA-67 HT config structure: (num_sms, nvl_chunk, nvl_buf, rdma_chunk, rdma_buf)
    disp_cfg = deep_ep.Config(num_sms, 6, 256, 6, 128)
    comb_cfg = deep_ep.Config(num_sms, 4, 256, 6, 128)
    return disp_cfg, comb_cfg


def dense_block(x_bf16, w_qkv, w_out):
    # Simulates 1 layer of Attention/Linear/mHC Tensor Core compute (~3.5-4.0 ms for 4096 rows)
    h = torch.mm(x_bf16, w_qkv)
    y = torch.mm(h[:, :WIDTH], w_out)
    return y


def moe_block(recv_int8, w_up, w_down):
    # Simulates 1 layer of MoE W4A8/BF16 expert compute on received rows (~2.5-3.0 ms for 4096*6*0.8 rows)
    # Cast a slice to BF16 to keep compute realistic without OOM
    x = recv_int8.to(torch.bfloat16)
    h = torch.mm(x, w_up)
    y = torch.mm(h, w_down)
    return y


def ep_dispatch(buf, x_bf16, topk_idx, topk_weights, cfg, capacity):
    # Quantize to INT8 (sender_int8=True)
    scale = x_bf16.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5).to(torch.float32) / 127.0
    q = (x_bf16.to(torch.float32) / scale).round().clamp(-127, 127).to(torch.int8)
    per_rank, per_rdma, per_expert, mask, layout_ev = buf.get_dispatch_layout(
        topk_idx=topk_idx, num_experts=NUM_EXPERTS, async_finish=False
    )
    recv_x, recv_idx, recv_w, _, handle, ev = buf.dispatch(
        x=(q, scale),
        num_tokens_per_rank=per_rank,
        num_tokens_per_rdma_rank=per_rdma,
        is_token_in_rank=mask,
        num_tokens_per_expert=per_expert,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        expert_alignment=1,
        num_worst_tokens=capacity,
        config=cfg,
        previous_event=layout_ev,
        async_finish=False,
    )
    if ev.event is not None:
        ev.current_stream_wait()
    return recv_x[0], handle


def ep_combine(buf, y_bf16, handle, cfg):
    out, _, ev = buf.combine(
        x=y_bf16,
        handle=handle,
        config=cfg,
        async_finish=False,
    )
    if ev.event is not None:
        ev.current_stream_wait()
    return out


def run_benchmark(rank: int, args):
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(seconds=300),
    )

    T = args.tokens_per_rank  # 4096
    H = T // 2                # 2048
    cap_full = WORLD * T      # 32768 (strict upper bound: each token sent at most once per dst rank)
    cap_half = WORLD * H      # 16384

    # Preallocate weights & inputs
    torch.manual_seed(42)
    w_qkv = (torch.randn(WIDTH, WIDTH * 2, dtype=torch.bfloat16, device=device) * 0.02)
    w_out = (torch.randn(WIDTH, WIDTH, dtype=torch.bfloat16, device=device) * 0.02)
    w_up = (torch.randn(WIDTH, 2048, dtype=torch.bfloat16, device=device) * 0.02)
    w_down = (torch.randn(2048, WIDTH, dtype=torch.bfloat16, device=device) * 0.02)

    x_full = torch.randn(T, WIDTH, dtype=torch.bfloat16, device=device) * 0.1
    x_u0 = x_full[:H].contiguous()
    x_u1 = x_full[H:].contiguous()

    idx_full, w_full = make_routing(rank, T, 0, device)
    idx_u0, w_u0 = idx_full[:H].contiguous(), w_full[:H].contiguous()
    idx_u1, w_u1 = idx_full[H:].contiguous(), w_full[H:].contiguous()

    nvl_bytes = args.nvl_mb * 1024 * 1024
    buf0 = deep_ep.Buffer(
        group=dist.group.WORLD, num_nvl_bytes=nvl_bytes, num_rdma_bytes=0,
        low_latency_mode=False, num_qps_per_rank=1, explicitly_destroy=True,
    )
    buf1 = (
        deep_ep.Buffer(
            group=dist.group.WORLD, num_nvl_bytes=nvl_bytes, num_rdma_bytes=0,
            low_latency_mode=False, num_qps_per_rank=1, explicitly_destroy=True,
        )
        if args.num_buffers == 2
        else buf0
    )

    compute_stream = torch.cuda.Stream(device=device)
    comm_stream = torch.cuda.Stream(device=device)

    results = []
    for sm in args.sms:
        disp_cfg, comb_cfg = make_configs(sm)

        def run_arm_a(num_layers):
            x = x_full
            for _ in range(num_layers):
                h = dense_block(x, w_qkv, w_out)
                recv, handle = ep_dispatch(buf0, h, idx_full, w_full, disp_cfg, cap_full)
                y = moe_block(recv, w_up, w_down)
                x = ep_combine(buf0, y, handle, comb_cfg)
            return x

        def run_arm_b(num_layers):
            u0, u1 = x_u0, x_u1
            for _ in range(num_layers):
                h0 = dense_block(u0, w_qkv, w_out)
                r0, hd0 = ep_dispatch(buf0, h0, idx_u0, w_u0, disp_cfg, cap_half)
                y0 = moe_block(r0, w_up, w_down)
                u0 = ep_combine(buf0, y0, hd0, comb_cfg)

                h1 = dense_block(u1, w_qkv, w_out)
                r1, hd1 = ep_dispatch(buf1, h1, idx_u1, w_u1, disp_cfg, cap_half)
                y1 = moe_block(r1, w_up, w_down)
                u1 = ep_combine(buf1, y1, hd1, comb_cfg)
            return u0, u1

        def run_arm_c(num_layers):
            u0, u1 = x_u0, x_u1
            ev_comp_done = [torch.cuda.Event() for _ in range(4)]
            ev_comm_done = [torch.cuda.Event() for _ in range(4)]

            # Steady-state 2-microbatch overlap pipeline across num_layers
            prev_u1_combine_pending = False
            for l in range(num_layers):
                # Stage 1: compute(u0 Dense) || comm(prev u1 Combine)
                with torch.cuda.stream(compute_stream):
                    if l > 0:
                        compute_stream.wait_event(ev_comm_done[2])  # wait u0 combine from prev layer
                    h0 = dense_block(u0, w_qkv, w_out)
                    ev_comp_done[0].record(compute_stream)

                # Stage 2: comm(u0 Dispatch) || compute(u1 Dense)
                with torch.cuda.stream(comm_stream):
                    comm_stream.wait_event(ev_comp_done[0])
                    r0, hd0 = ep_dispatch(buf0, h0, idx_u0, w_u0, disp_cfg, cap_half)
                    ev_comm_done[0].record(comm_stream)

                with torch.cuda.stream(compute_stream):
                    if prev_u1_combine_pending:
                        compute_stream.wait_event(ev_comm_done[3])  # wait prev u1 combine
                    h1 = dense_block(u1, w_qkv, w_out)
                    ev_comp_done[1].record(compute_stream)

                # Stage 3: compute(u0 MoE) || comm(u1 Dispatch)
                with torch.cuda.stream(compute_stream):
                    compute_stream.wait_event(ev_comm_done[0])
                    y0 = moe_block(r0, w_up, w_down)
                    ev_comp_done[2].record(compute_stream)

                with torch.cuda.stream(comm_stream):
                    comm_stream.wait_event(ev_comp_done[1])
                    r1, hd1 = ep_dispatch(buf1, h1, idx_u1, w_u1, disp_cfg, cap_half)
                    ev_comm_done[1].record(comm_stream)

                # Stage 4: comm(u0 Combine) || compute(u1 MoE)
                with torch.cuda.stream(comm_stream):
                    comm_stream.wait_event(ev_comp_done[2])
                    u0 = ep_combine(buf0, y0, hd0, comb_cfg)
                    ev_comm_done[2].record(comm_stream)

                with torch.cuda.stream(compute_stream):
                    compute_stream.wait_event(ev_comm_done[1])
                    y1 = moe_block(r1, w_up, w_down)
                    ev_comp_done[3].record(compute_stream)

                # Launch u1 Combine on comm_stream (overlaps with next layer's u0 Dense!)
                with torch.cuda.stream(comm_stream):
                    comm_stream.wait_event(ev_comp_done[3])
                    u1 = ep_combine(buf1, y1, hd1, comb_cfg)
                    ev_comm_done[3].record(comm_stream)
                    prev_u1_combine_pending = True

            torch.cuda.synchronize(device)
            return u0, u1

        # Warmup + parity check (1 layer)
        _ = run_arm_a(2)
        b_u0, b_u1 = run_arm_b(1)
        torch.cuda.synchronize(device)
        c_u0, c_u1 = run_arm_c(1)
        max_diff_u0 = (b_u0 - c_u0).abs().max().item()
        max_diff_u1 = (b_u1 - c_u1).abs().max().item()

        # Timed runs
        def time_arm(fn):
            times = []
            for _ in range(args.repeats):
                dist.barrier()
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                fn(args.layers)
                torch.cuda.synchronize(device)
                dist.barrier()
                times.append((time.perf_counter() - t0) * 1000.0)
            times.sort()
            return times[len(times) // 2], times

        med_a, all_a = time_arm(run_arm_a)
        med_b, all_b = time_arm(run_arm_b)
        med_c, all_c = time_arm(run_arm_c)

        scale40 = 40.0 / args.layers
        row = {
            "num_buffers": args.num_buffers,
            "nvl_mb_per_buf": args.nvl_mb,
            "sm": sm,
            "layers": args.layers,
            "arm_a_ms": round(med_a, 2),
            "arm_b_ms": round(med_b, 2),
            "arm_c_ms": round(med_c, 2),
            "proj40_a_ms": round(med_a * scale40, 2),
            "proj40_b_ms": round(med_b * scale40, 2),
            "proj40_c_ms": round(med_c * scale40, 2),
            "proj40_split_tax_ms": round((med_b - med_a) * scale40, 2),
            "proj40_overlap_gain_ms": round((med_b - med_c) * scale40, 2),
            "proj40_net_gain_ms": round((med_a - med_c) * scale40, 2),
            "net_speedup_pct": round((med_a - med_c) / med_a * 100.0, 2),
            "parity_max_diff": max(max_diff_u0, max_diff_u1),
            "peak_mem_gib": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
        }
        results.append(row)
        if rank == 0:
            print(json.dumps(row), flush=True)

    if rank == 0 and args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
    buf0.destroy()
    if args.num_buffers == 2:
        buf1.destroy()
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens-per-rank", type=int, default=4096)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--num-buffers", type=int, choices=(1, 2), default=2)
    p.add_argument("--nvl-mb", type=int, default=1024)
    p.add_argument("--sms", type=int, nargs="+", default=[48, 32, 24, 16])
    p.add_argument("--out", type=str, default="")
    args = p.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    run_benchmark(rank, args)


if __name__ == "__main__":
    main()
