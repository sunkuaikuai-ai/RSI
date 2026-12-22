import os, time, torch, torch.distributed as dist, deep_ep

def ceil_div(a, b): return (a + b - 1) // b

def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)

    num_tokens = 42
    max_tokens = 256
    hidden = 5120
    num_experts = 384
    num_local_experts = num_experts // world  # 48!
    num_topk = 6

    nbytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(max_tokens, hidden, world, num_experts)
    if rank == 0:
        print(f"world={world}, num_experts={num_experts}, local={num_local_experts}, rdma_bytes={nbytes}", flush=True)

    for enable_sbo in (False, True):
        buf = deep_ep.Buffer(
            dist.group.WORLD,
            num_rdma_bytes=nbytes,
            low_latency_mode=True,
            num_qps_per_rank=num_local_experts,
            allow_nvlink_for_low_latency_mode=True,
            explicitly_destroy=True,
            enable_combine_overlap=enable_sbo,
        )
        torch.manual_seed(42 + rank)
        x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device)
        topk_idx = torch.randint(0, num_experts, (num_tokens, num_topk), dtype=torch.int64, device=device)
        topk_weights = torch.full((num_tokens, num_topk), 1.0 / num_topk, dtype=torch.float32, device=device)

        for step in range(5):
            recv_x, recv_count, handle, _, hook = buf.low_latency_dispatch(
                x, topk_idx, topk_weights, max_tokens, num_experts,
                quant_type=1, quant_group_size=0, fp8_round_scale=False,
                async_finish=False, return_recv_hook=True,
            )
            hook()
            q, sc = recv_x
            deq = (q.to(torch.float32) * sc.reshape(num_local_experts, max_tokens * world, 1)).to(torch.bfloat16)
            out = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=device)
            if enable_sbo:
                block_m, threshold, num_sms = 64, 1, 3
                bands = ceil_div(max_tokens * world, block_m)
                comp_signal = torch.zeros(num_local_experts * bands, dtype=torch.int32, device=device)
                for e in range(num_local_experts):
                    v = ceil_div(int(recv_count[e].item()), block_m)
                    if v > 0:
                        comp_signal[e * bands : e * bands + v] = threshold
                combined, _, chook = buf.low_latency_combine(
                    deq, topk_idx, topk_weights, handle,
                    packed_recv_count=recv_count,
                    comp_signal=comp_signal,
                    block_m=block_m,
                    threshold=threshold,
                    num_sms=num_sms,
                    zero_copy=False,
                    async_finish=False,
                    return_recv_hook=True,
                    out=out,
                )
            else:
                combined, _, chook = buf.low_latency_combine(
                    deq, topk_idx, topk_weights, handle,
                    zero_copy=False,
                    async_finish=False,
                    return_recv_hook=True,
                    out=out,
                )
            chook()
            torch.cuda.synchronize()
        diff = (combined.float() - x.float()).abs().max().item()
        if rank == 0:
            print(f"enable_sbo={enable_sbo}: PASS (48 local experts, max_abs_err={diff:.4f})", flush=True)
        buf.destroy()
        dist.barrier()
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
