"""Run the DeepEP legacy IPC dispatch and combine probe on eight local ranks."""

import argparse
import os
from datetime import timedelta

import torch
import torch.distributed as dist

import deep_ep
from deep_ep import deep_ep_cpp


WORLD_SIZE = 8
NUM_TOKENS = 42
MAX_TOKENS = 256
TOPK_WEIGHTS = (0.5, 0.25, 0.125, 0.0625, 0.03125, 0.03125)


def routes(rank, step, local_experts):
    token = torch.arange(NUM_TOKENS).unsqueeze(1)
    slot = torch.arange(3)
    owner = (token + slot + rank + step) % WORLD_SIZE
    tail = owner * local_experts + local_experts - 1
    tokens_per_owner = (NUM_TOKENS + WORLD_SIZE - 1) // WORLD_SIZE
    other_expert = 1 + (token // WORLD_SIZE + rank * tokens_per_owner + slot * 17 + step) % (local_experts - 2)
    other = ((owner + 3) % WORLD_SIZE) * local_experts + other_expert
    return torch.cat((tail, other), dim=1)


def make_input(rank, step, hidden, device):
    token = torch.arange(NUM_TOKENS, device=device).unsqueeze(1)
    column = torch.arange(hidden, device=device)
    amplitude = (1 + (token + rank * NUM_TOKENS + step * 7) % 120) / 16
    # INT8 per-token quantization round-trips these maximum-magnitude values.
    positive = (column + token + rank * 3 + step) % 11 < 5
    return torch.where(positive, amplitude, -amplitude).to(torch.bfloat16)


def check_handle(count, handle, all_routes, rank, local_experts, overlap, block_m):
    src_info = handle[0].cpu()
    layout = handle[6].cpu()
    assert src_info.dtype == (torch.int64 if overlap else torch.int32)
    assert src_info.shape == (local_experts, WORLD_SIZE * MAX_TOKENS)
    assert count.dtype == torch.int32 and count.shape == (local_experts,)

    # Expert 0 is empty. The last expert on each rank spans multiple signal tiles.
    assert count[0].item() == 0 and count[-1].item() > block_m
    assert (count[1:] > 0).all()
    for expert in range(local_experts):
        global_expert = rank * local_experts + expert
        expected = (all_routes == global_expert).any(dim=-1)
        assert count[expert].item() == expected.sum().item(), (rank, global_expert)
        for source in range(WORLD_SIZE):
            begin = (layout[expert, source] >> 32).item()
            size = (layout[expert, source] & 0xFFFFFFFF).item()
            assert 0 <= begin <= begin + size <= count[expert].item()
            indices = src_info[expert, begin:begin + size].to(torch.int64)
            if overlap:
                assert ((indices >> 32) == source).all(), (rank, global_expert, source)
            received = (indices & 0xFFFFFFFF).sort().values
            wanted = expected[source].nonzero().flatten()
            assert torch.equal(received, wanted), (rank, global_expert, source)


def simulate_experts(received, counts, rank, local_experts):
    quantized = isinstance(received, tuple)
    tokens, scales = received if quantized else (received, None)
    output = torch.empty_like(tokens, dtype=torch.bfloat16)
    for expert, count in enumerate(counts):
        if count == 0:
            continue
        values = tokens[expert, :count].float()
        if quantized:
            values = (values * scales[expert, :count].reshape(-1, 1)).to(torch.bfloat16).float()
        bias = (rank * local_experts + expert) / 64
        output[expert, :count] = (values + bias).to(torch.bfloat16)
    return output


def run_probe(args, rank, device, overlap):
    num_experts = args.local_experts * WORLD_SIZE
    nbytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(
        MAX_TOKENS, args.hidden, WORLD_SIZE, num_experts
    )
    if rank == 0:
        print(
            f"mode={'sbo' if overlap else 'plain'} local_experts={args.local_experts} "
            f"hidden={args.hidden} quant_type={args.quant_type} rdma_bytes={nbytes}",
            flush=True,
        )
    buf = deep_ep.Buffer(
        dist.group.WORLD,
        num_rdma_bytes=nbytes,
        low_latency_mode=True,
        num_qps_per_rank=args.local_experts,
        allow_nvlink_for_low_latency_mode=True,
        explicitly_destroy=True,
        enable_combine_overlap=overlap,
    )
    weights = torch.tensor(TOPK_WEIGHTS, dtype=torch.float32, device=device)
    topk_weights = weights.repeat(NUM_TOKENS, 1)
    for step in range(args.steps):
        all_routes = torch.stack([routes(r, step, args.local_experts) for r in range(WORLD_SIZE)])
        topk_idx = all_routes[rank].to(device)
        x = make_input(rank, step, args.hidden, device)
        received, recv_count, handle, _, recv_hook = buf.low_latency_dispatch(
            x,
            topk_idx,
            topk_weights,
            MAX_TOKENS,
            num_experts,
            quant_type=args.quant_type,
            quant_group_size=0,
            fp8_round_scale=False,
            return_recv_hook=True,
        )
        recv_hook()
        count = recv_count.cpu()
        check_handle(count, handle, all_routes, rank, args.local_experts, overlap, args.block_m)
        expert_output = simulate_experts(received, count.tolist(), rank, args.local_experts)

        overlap_args = {}
        if overlap:
            bands = (MAX_TOKENS * WORLD_SIZE + args.block_m - 1) // args.block_m
            tile_starts = torch.arange(bands, device=device) * args.block_m
            signal = (tile_starts.unsqueeze(0) < recv_count.unsqueeze(1)).to(torch.int32)
            overlap_args = dict(
                packed_recv_count=recv_count,
                comp_signal=signal.flatten(),
                block_m=args.block_m,
                threshold=1,
                num_sms=args.num_sms,
            )
        out = torch.full_like(x, float("nan"))
        combined, _, combine_hook = buf.low_latency_combine(
            expert_output,
            topk_idx,
            topk_weights,
            handle,
            zero_copy=False,
            return_recv_hook=True,
            out=out,
            **overlap_args,
        )
        combine_hook()

        expected = torch.zeros_like(x, dtype=torch.float32)
        for slot, weight in enumerate(TOPK_WEIGHTS):
            bias = topk_idx[:, slot:slot + 1].float() / 64
            expert_result = (x.float() + bias).to(torch.bfloat16)
            expected.add_(expert_result.float() * weight)
        torch.testing.assert_close(combined, expected.to(torch.bfloat16), rtol=0, atol=0)

    torch.cuda.synchronize(device)
    dist.barrier()
    buf.destroy()
    dist.barrier()
    print(f"rank={rank} overlap={overlap} steps={args.steps} PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("both", "plain", "sbo"), default="both")
    parser.add_argument("--local-experts", type=int, choices=(40, 48, 64), default=48)
    parser.add_argument("--hidden", type=int, choices=(5120, 8192), default=5120)
    parser.add_argument("--quant-type", type=int, choices=(0, 1), default=1)
    parser.add_argument("--block-m", type=int, choices=(32, 64), default=64)
    parser.add_argument("--num-sms", type=int, default=3)
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()
    if args.num_sms <= 0 or args.steps <= 0:
        parser.error("--num-sms and --steps must be positive")
    if int(os.environ.get("WORLD_SIZE", "0")) != WORLD_SIZE or int(
        os.environ.get("LOCAL_WORLD_SIZE", "0")
    ) != WORLD_SIZE:
        parser.error("use torchrun --standalone --nproc-per-node=8 on one node")
    os.environ["ROCSHMEM_BACKEND"] = "ipc"
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=3))
    rank = dist.get_rank()
    if rank == 0:
        print(f"deep_ep={deep_ep.__file__} extension={deep_ep_cpp.__file__}", flush=True)
    for overlap in (False, True):
        mode = "sbo" if overlap else "plain"
        if args.mode in ("both", mode):
            run_probe(args, rank, device, overlap)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
