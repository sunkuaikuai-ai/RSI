#!/usr/bin/env python3
"""Compare AB gather + stock combine with AA on a private single-node EP8 buffer."""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
import os
import socket
import struct

from admit_aa import NATIVE_SHA, check_loaded_provider, installed_package


WORLD, WIDTH, TOPK, EXPERTS = 8, 5120, 6, 52
NVL_BYTES = 2048 * 2**20
# g70d2b2 uses a flat slot per sender rank and original token. The fixture
# supplies BF16 rows and no top-k gradient payload.
NATIVE_SLOT_LIMIT = NVL_BYTES // (WORLD * WIDTH * 2)
DISPATCH_CONFIG = (48, 6, 256, 6, 128)
COMBINE_CONFIG = (48, 4, 256, 6, 128)
CASES = ((4096, 512), (32768, 4352))
# One column uses these directed probes. Remaining columns use a varying pattern.
# Each tuple is (destination rank, expert-local value, routing weight).
DIRECTED = (
    (),
    ((0, 1, 1), (0, 1, 2**-8), (1, -1, 1)),
    ((0, -1.5, 1), (0, 1.5, 1 + 2**-23)),
    ((0, 2**24, 1), (0, 1, 1), (0, -(2**24), 1)),
    ((0, 2**24, 1), (2, 1, 1), (6, -(2**24), 1)),
    tuple((3, slot + 1, 1) for slot in range(TOPK)),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_route(rank, token):
    if token < len(DIRECTED):
        live = {slot: (dst * EXPERTS + slot, weight)
                for slot, (dst, _, weight) in enumerate(DIRECTED[token])}
    else:
        live = {slot: (((rank * 3 + token + slot * 2) % 7) * EXPERTS
                       + (token + slot * 7) % EXPERTS,
                       ((token + slot) % 11 + 1) / 32)
                for slot in range(TOPK) if (token + slot * 3 + rank) % 8 < 5}
    return tuple(live.get(slot, (-1, 0.0)) for slot in range(TOPK))


def make_fixture(capacity, max_rows):
    sources = [[source_route(rank, token) for token in range(max_rows - rank * 13)]
               for rank in range(WORLD)]
    receive_rows = [0] * WORLD
    for source in sources:
        for route in source:
            for destination in {expert // EXPERTS for expert, _ in route if expert >= 0}:
                receive_rows[destination] += 1
    require(0 < min(receive_rows[:-1]) and max(receive_rows) < capacity and receive_rows[-1] == 0,
            f"expected empty rank 7 and receive tails within capacity: {receive_rows}")
    return sources, receive_rows


def agree(votes, key):
    require(sorted(rank for rank, *_ in votes) == list(range(WORLD)), "expected eight unique peers")
    require(all(peer_key == key for _, peer_key, _, _ in votes), "invocation keys disagree")
    errors = {rank: error for rank, _, _, error in votes if error is not None}
    require(not errors, f"preflight failed on peers {errors}")
    return "fused" if all(eligible for _, _, eligible, _ in votes) else "stock"


def exchange(dist, group, vote):
    votes = [None] * WORLD
    dist.all_gather_object(votes, vote, group=group)
    return agree(votes, vote[1])


def dispatch(torch, buffer, config, rank, capacity, sources, device):
    source_ids, source_weights = sources[rank]
    ids = source_ids.to(device)
    weights = source_weights.to(device)
    rows = ids.size(0)
    q = torch.zeros((rows, WIDTH), dtype=torch.int8, device=device)
    scale = torch.ones((rows, 1), dtype=torch.float32, device=device)
    per_rank, per_rdma, per_expert, mask, layout_event = buffer.get_dispatch_layout(
        topk_idx=ids, num_experts=WORLD * EXPERTS, async_finish=False,
    )
    received, routes, weights, _, handle, event = buffer.dispatch(
        x=(q, scale), num_tokens_per_rank=per_rank, num_tokens_per_rdma_rank=per_rdma,
        is_token_in_rank=mask, num_tokens_per_expert=per_expert, topk_idx=ids,
        topk_weights=weights, expert_alignment=1, num_worst_tokens=capacity,
        config=config, previous_event=layout_event, async_finish=False,
    )
    if event.event is not None:
        event.current_stream_wait()
    return received, routes, weights, handle


def validate_dispatch(torch, rank, capacity, sources, received, routes, weights, handle, device):
    require(isinstance(handle, tuple) and len(handle) == 6, "expected fresh six-element handle")
    prefix, send_channels, recv_channels, src_idx, send_mask, head = handle
    rows = sources[rank][0].size(0)
    tensors = (
        ("rank_prefix", prefix, (WORLD, WORLD), torch.int32),
        ("send_channel_prefix", send_channels, (WORLD, 24), torch.int32),
        ("recv_channel_prefix", recv_channels, (WORLD, 24), torch.int32),
        ("src_idx", src_idx, (capacity,), torch.int32),
        ("send_mask", send_mask, (rows, WORLD), torch.bool),
        ("send_head", head, (rows, WORLD), torch.int32),
        ("local_ids", routes, (capacity, TOPK), torch.int64),
        ("weights", weights, (capacity, TOPK), torch.float32),
        ("received_int8", received[0], (capacity, WIDTH), torch.int8),
        ("received_scale", received[1], (capacity, 1), torch.float32),
    )
    for name, tensor, shape, dtype in tensors:
        require(tensor.shape == shape and tensor.dtype == dtype and tensor.device == device
                and tensor.is_contiguous(), f"expected {name} contiguous {shape} {dtype} on {device}, "
                f"got {tuple(tensor.shape)} {tensor.dtype} on {tensor.device} strides {tensor.stride()}")

    local = sources[rank][0]
    expected_mask = torch.stack([((local >= peer * EXPERTS) & (local < (peer + 1) * EXPERTS))
                                 .any(dim=1) for peer in range(WORLD)], dim=1)
    require(torch.equal(send_mask.cpu(), expected_mask), "handle sender mask disagrees with routes")
    require(torch.equal(head.cpu() >= 0, expected_mask), "initial send_head sign mask disagrees")

    routes_cpu = routes.cpu()
    weights_cpu = weights.cpu()
    stops = prefix[:, rank].cpu().tolist()
    start = 0
    for source_rank, (ids, router_weights) in enumerate(sources):
        hit = (ids >= rank * EXPERTS) & (ids < (rank + 1) * EXPERTS)
        expected_tokens = hit.any(dim=1).nonzero().flatten()
        stop = stops[source_rank]
        require(stop == start + expected_tokens.numel() and stop <= capacity,
                "rank prefix disagrees with deterministic routing")
        tokens = src_idx[start:stop].cpu().long()
        require(torch.equal(tokens.sort().values, expected_tokens), "invalid live src_idx mapping")
        expected_ids = torch.where(hit[tokens], ids[tokens] - rank * EXPERTS, -1)
        require(torch.equal(routes_cpu[start:stop], expected_ids), "local slot order or IDs differ")
        require(torch.equal(weights_cpu[start:stop][expected_ids >= 0],
                            router_weights[tokens][expected_ids >= 0]), "valid routing weights differ")
        start = stop
    require(bool((routes_cpu[start:] == -1).all()), "unused receive tail contains live routes")
    return routes_cpu, stops, expected_mask


def scatter(torch, scatter_fixed_int8, received, routes, routes_cpu, capacity, alignment, device):
    valid_cpu = routes_cpu >= 0
    counts = torch.bincount(routes_cpu[valid_cpu], minlength=EXPERTS).to(device, torch.int32)
    aligned = (capacity * TOPK + EXPERTS * (alignment - 1) + alignment - 1) // alignment * alignment
    scratch = torch.empty((aligned, WIDTH), dtype=torch.int8, device=device)
    scales = torch.empty((aligned, 1), dtype=torch.float32, device=device)
    starts = torch.empty_like(counts)
    indices = torch.empty((aligned,), dtype=torch.int32, device=device)
    inverse = torch.full_like(routes, aligned - 1, dtype=torch.int32)
    scatter_fixed_int8(*received, routes, counts, starts, scratch, scales, indices, inverse, alignment)
    rows, slots = valid_cpu.nonzero(as_tuple=True)
    positions = inverse.cpu()[rows, slots].long()
    require(bool(((positions >= 0) & (positions < aligned - 1)).all())
            and positions.unique().numel() == positions.numel(), "invalid fixed scatter inverse")
    return inverse, aligned, rows, slots, positions


def fill_down(torch, down, rank, src_idx, stops, local_routes, scatter_rows, slots, positions):
    # The inverse is freshly scattered and can change between arms. Values depend
    # only on the route's source token and expert identity.
    device = down.device
    down.fill_(29)  # In-range poisoned row for masked slots and scatter padding.
    sources = torch.repeat_interleave(torch.arange(WORLD), torch.tensor(stops).diff(prepend=torch.tensor([0])))
    source = sources[scatter_rows].to(device)
    token = src_idx[scatter_rows.to(device)].long()
    expert = local_routes[scatter_rows, slots].to(device)
    col = torch.arange(WIDTH, device=device)
    numeric = torch.zeros((len(DIRECTED), TOPK), dtype=torch.float32)
    for row, entry in enumerate(DIRECTED):
        for slot, (dst, value, _) in enumerate(entry):
            if dst == rank:
                numeric[row, slot] = value
    numeric = numeric.to(device)
    slots, positions = slots.to(device), positions.to(device)
    for start in range(0, positions.numel(), 1024):
        span = slice(start, start + 1024)
        seed = source[span] * 13 + token[span] * 23 + expert[span] * 31
        values = (((seed[:, None] + col * 7) % 127 - 63) / 32).to(torch.bfloat16)
        token_ids = token[span]
        values[:, 0] = torch.where(token_ids < len(DIRECTED),
                                   numeric[token_ids.clamp_max(len(DIRECTED) - 1), slots[span]],
                                   values[:, 0].float()).to(torch.bfloat16)
        down.index_copy_(0, positions[span], values)


def receipt(rank, **fields):
    print(json.dumps({"rank": rank, **fields}), flush=True)


def run_arm(torch, dist, control, buffer, configs, ops, case, rank, sequence, arm,
            mode, sources, device, alignment, max_slots):
    capacity, _ = case
    key = (os.environ["TORCHELASTIC_RUN_ID"], "private-ep8", capacity, sequence, arm, mode)
    wants_fused = arm == "fused" or (arm == "one-peer-reject" and rank != WORLD - 1)
    error = None
    try:
        received, routes, weights, handle = dispatch(torch, buffer, configs[0], rank, capacity, sources, device)
        routes_cpu, stops, mask = validate_dispatch(torch, rank, capacity, sources, received,
                                                    routes, weights, handle, device)
        require(handle[5].size(0) <= max_slots, "sender rows exceed verified native slot limit")
        inverse, aligned, rows, slots, positions = scatter(torch, ops[0], received, routes,
                                                           routes_cpu, capacity, alignment, device)
        weights = torch.where(routes >= 0, weights, float("nan"))
        down = torch.empty((aligned, WIDTH), dtype=torch.bfloat16, device=device)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    selected = exchange(dist, control, (rank, key, wants_fused, error))
    require(selected == ("fused" if arm == "fused" else "stock"), "unexpected collective selection")
    receipt(rank, phase="enter_combine", key=key, selected=selected, source_rows=handle[5].size(0),
            live_receive_rows=stops[-1], recv_prefix=stops, receive_capacity=capacity, aligned_rows=aligned,
            routes_stride=routes.stride(), inverse_stride=inverse.stride(), down_stride=down.stride())

    consumer = torch.cuda.current_stream(device)
    producer = torch.cuda.Stream(device=device) if mode == "explicit" else consumer
    if mode == "explicit":
        producer.wait_stream(consumer)
        down.record_stream(producer)
    with torch.cuda.stream(producer):
        fill_down(torch, down, rank, handle[3], stops, routes_cpu, rows, slots, positions)
        if selected == "stock":
            gathered = torch.empty((capacity, WIDTH), dtype=torch.bfloat16, device=device)
            require(ops[1](down, routes, weights, inverse, gathered), "retained AB gather rejected fixture")
        previous = buffer.capture() if mode == "explicit" else None

    kwargs = dict(handle=handle, topk_weights=None, bias=None, config=configs[1],
                  previous_event=previous, async_finish=mode != "sync", allocate_on_comm_stream=False)
    if selected == "fused":
        combined, combined_weights, event = buffer.combine_gather(
            x=down, gather_index=inverse, gather_topk_ids=routes, gather_weights=weights,
            out=None, out_topk_weights=None, **kwargs,
        )
    else:
        combined, combined_weights, event = buffer.combine(x=gathered, **kwargs)

    shape = (handle[5].size(0), WIDTH)
    require(combined.shape == shape and combined.dtype == torch.bfloat16 and combined.device == device
            and combined_weights is None, "unexpected combine return")
    require((event.event is not None) == (mode != "sync"), "unexpected completion event")
    if event.event is not None:
        event.current_stream_wait()
    output = torch.empty_like(combined)
    output.copy_(combined, non_blocking=True)
    down.fill_(-17)  # Reuse on the owning stream after the returned-event wait.
    if selected == "stock":
        gathered.fill_(-23)
    del down, combined, inverse, weights, routes
    churn = torch.empty((aligned, WIDTH), dtype=torch.bfloat16, device=device)
    churn.fill_(13)
    require(torch.equal(handle[5].cpu() >= 0, mask), "combine altered send_head contributor signs")
    require(bool((output[0].view(torch.int16).cpu() == 0).all()), "unrouted token contains stale data")
    result = output.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    directed_column0 = [f"{struct.unpack_from('<H', result, token * WIDTH * 2)[0]:04x}"
                        for token in range(len(DIRECTED))]
    receipt(rank, phase="complete", key=key, shape=shape, bf16_sha256=sha256(result).hexdigest(),
            directed_column0=directed_column0)
    return result


def compare_bytes(baseline, candidate):
    if baseline != candidate:
        require(len(baseline) == len(candidate), "output byte counts differ")
        offset = next(i for i, (a, b) in enumerate(zip(baseline, candidate)) if a != b) // 2
        token, column = divmod(offset, WIDTH)
        a = struct.unpack_from("<H", baseline, offset * 2)[0]
        b = struct.unpack_from("<H", candidate, offset * 2)[0]
        raise ValueError(f"token {token} column {column}: stock {a:04x}, comparison {b:04x}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-slot-limit", type=int, default=NATIVE_SLOT_LIMIT,
                        help="verified sender-row limit for the exact target native 2 GiB configuration")
    parser.add_argument("--alignment", type=int, choices=(128, 256), required=True,
                        help="active fixed sender INT8 segment alignment in the selected stack")
    args = parser.parse_args()
    require(os.environ.get("WORLD_SIZE") == os.environ.get("LOCAL_WORLD_SIZE") == str(WORLD),
            "launch eight local ranks on an isolated node")
    require(all(os.environ.get(name) == "0" for name in ("DEEP_EP_NORMAL_MNVL", "ROCSHMEM_IPC_MNVL")),
            "set DEEP_EP_NORMAL_MNVL=0 and ROCSHMEM_IPC_MNVL=0 for legacy NVL")
    require(max(rows for _, rows in CASES) <= args.native_slot_limit <= NATIVE_SLOT_LIMIT,
            "slot limit must cover the largest sender and fit the exact native buffer layout")
    fixtures = [make_fixture(*case) for case in CASES]
    package, _ = installed_package()

    import deep_ep
    import torch
    import torch.distributed as dist

    check_loaded_provider(package, deep_ep)
    require(torch.__version__.split("+")[0] == "2.13.0" and torch.version.hip is not None,
            "archived wheel requires the Torch 2.13.0 ROCm stack")
    from hcu_vllm_das.moe.ct_w4a8_fixed_int8_scatter import scatter_fixed_int8
    from hcu_vllm_das.moe.ct_w4a8_runtime import _try_fixed_ht_gather_5120

    rank = int(os.environ["RANK"])
    require(rank == int(os.environ["LOCAL_RANK"]) and torch.cuda.device_count() == WORLD,
            "expected one distinct local device per EP rank")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    require(props.gcnArchName.split(":")[0] == "gfx938" and props.multi_processor_count == 64,
            "expected AB's gfx938 64-CU device")
    dist.init_process_group("gloo", timeout=timedelta(seconds=90))
    control = dist.new_group(backend="gloo", timeout=timedelta(seconds=90))
    configs = tuple(deep_ep.Config(*config) for config in (DISPATCH_CONFIG, COMBINE_CONFIG))
    startup = (socket.gethostname(), os.environ["TORCHELASTIC_RUN_ID"], NATIVE_SHA,
               NVL_BYTES, DISPATCH_CONFIG, COMBINE_CONFIG, args.native_slot_limit, args.alignment)
    error = None if all(cfg.get_nvl_buffer_size_hint(WIDTH * 2, WORLD) <= NVL_BYTES
                        for cfg in configs) else "stock config exceeds configured buffer"
    exchange(dist, control, (rank, startup, False, error))
    buffer = deep_ep.Buffer(group=dist.group.WORLD, num_nvl_bytes=NVL_BYTES, num_rdma_bytes=0,
                            low_latency_mode=False, num_qps_per_rank=1, explicitly_destroy=True)
    error = None if (type(buffer.runtime) is deep_ep.deep_ep_cpp.Buffer
                     and buffer.runtime.get_num_rdma_ranks() == 1) else "incompatible intranode runtime"
    exchange(dist, control, (rank, startup + ("buffer",), False, error))
    receipt(rank, phase="provider", identity=startup, torch=torch.__version__)
    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        for case, (fixture, receive_rows) in zip(CASES, fixtures):
            sources = []
            for routes in fixture:
                ids, weights = zip(*(zip(*row) for row in routes))
                sources.append((torch.tensor(ids, dtype=torch.int64), torch.tensor(weights, dtype=torch.float32)))
            receipt(rank, phase="fixture", case=case, expected_receive_rows=receive_rows)
            for sequence, mode in enumerate(("sync", "implicit", "explicit")):
                baseline = None
                for arm in ("stock", "fused", "stock-after", "one-peer-reject"):
                    error = None
                    try:
                        result = run_arm(torch, dist, control, buffer, configs,
                                         (scatter_fixed_int8, _try_fixed_ht_gather_5120), case,
                                         rank, sequence, arm, mode, sources, device, args.alignment,
                                         args.native_slot_limit)
                        if baseline is None:
                            baseline = result
                        else:
                            compare_bytes(baseline, result)
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                    exchange(dist, control, (rank, (startup, case, mode, arm, "compare"), False, error))
    exchange(dist, control, (rank, startup + ("complete",), False, None))
    buffer.destroy()
    dist.destroy_process_group(control)
    dist.destroy_process_group()
    receipt(rank, phase="synthetic_provider_parity_pass", cases=CASES)


if __name__ == "__main__":
    main()
