import os
from types import SimpleNamespace

import torch
import torch.distributed as dist

from hcu_adapter.kernels import pcp_fork
from hcu_vllm_das import pcp_q_rope
from hcu_vllm_das.dsa_prefill_pages import PrefillPages, prefill_pages_scope
from hcu_vllm_das.v41_pcp_layer_split import HcuV41PcpAttention
from vllm.platforms import current_platform


@torch.inference_mode()
def run(rank):
    current_platform.import_kernels()
    device = torch.device("cuda", rank)
    starts = [144064, 28544, 9856, 26368, 98304, 25965, 30336]
    counts = [37, 146, 254, 713, 1040, 9608, 20970]
    positions = []
    for start, count in zip(starts, counts, strict=True):
        width = (count + 15) // 16
        for index in (rank, 15 - rank):
            positions.extend(range(start + index * width, start + min(count, (index + 1) * width)))
    actual = len(positions)
    rows = 4102
    short = [3, 3, 3, 4, 6, 6, 6, 6][rank]
    pos = torch.tensor(positions + [0] * (rows - actual), device=device, dtype=torch.long)
    slots = torch.arange(rows, device=device, dtype=torch.long) + rows * rank
    slots[actual:] = -1
    generator = torch.Generator(device=device).manual_seed(137 + rank)
    source = torch.randn(rows, 64, 512, device=device, dtype=torch.bfloat16, generator=generator)
    kv = torch.randn(rows, 512, device=device, dtype=torch.bfloat16, generator=generator)
    angles = torch.randn(144102, 32, device=device, generator=generator)
    table = torch.cat((angles.cos(), angles.sin()), dim=1)
    cache = torch.zeros((rows * 8 + 63) // 64, 64, 584, device=device, dtype=torch.uint8)
    prefix = "layer.swa_cache"
    layer = HcuV41PcpAttention.__new__(HcuV41PcpAttention)
    torch.nn.Module.__init__(layer)
    layer.use_pcp = True
    layer._initialize_q_rope = None
    layer._prepare_q_rope = pcp_q_rope.initialize(table)
    assert hasattr(layer._prepare_q_rope, "short_extend")
    layer.kv_mxfp8 = False
    layer.kv_cache_torch_dtype = torch.uint8
    layer.n_local_heads = layer.padded_heads = 64
    layer.rope_head_dim, layer.eps = 64, 1e-6
    layer.rotary_emb = SimpleNamespace(is_neox_style=False, cos_sin_cache=table)
    layer.swa_cache_layer = SimpleNamespace(prefix=prefix, kv_cache=cache)
    all_slots = torch.empty(rows * 8, device=device, dtype=torch.long)
    all_pos = torch.empty_like(all_slots)
    dist.all_gather_into_tensor(all_slots, slots)
    dist.all_gather_into_tensor(all_pos, pos)
    metadata = {prefix: SimpleNamespace(
        num_decode_tokens=short, num_prefill_tokens=actual-short, block_size=64,
        slot_mapping=slots, cache_slot_mapping=all_slots, cache_positions=all_pos)}
    pages = PrefillPages({prefix: ()}, {}, transport_only=True)
    pages.swa_history_by_prefix[prefix] = None
    stream = torch.cuda.Stream(device=device)
    gathered = torch.empty(rows * 8, 512, device=device, dtype=kv.dtype)

    def measure():
        query = source.clone()
        cache.zero_()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            dist.all_gather_into_tensor(gathered, kv)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        pending = pcp_fork._pending_pcp_kv.set((layer, kv, gathered, stream))
        try:
            with prefill_pages_scope(pages):
                result = layer._fused_qnorm_rope_kv_insert(query, kv, pos, metadata)
            assert pcp_fork._pending_pcp_kv.get() is None
        finally:
            pcp_fork._pending_pcp_kv.reset(pending)
        torch.cuda.synchronize()
        return result, result is query, torch.cuda.max_memory_allocated() - base

    provider = layer._prepare_q_rope
    layer._prepare_q_rope = lambda *args: provider(*args)
    native, reused, old_peak = measure()
    assert reused and old_peak > 0
    expected_cache = cache.clone()
    layer._prepare_q_rope = provider
    candidate, reused, new_peak = measure()
    assert reused and new_peak == 0 and new_peak < old_peak
    assert torch.equal(cache, expected_cache)
    differences = torch.count_nonzero(native.view(torch.int16) != candidate.view(torch.int16)).item()
    assert differences == 0, differences
    for turn in range(dist.get_world_size()):
        if turn == rank:
            print(f"PASS rank={rank} actual={actual} short={short} KV_equal=True Q_diff={differences} "
                  f"old_peak={old_peak} new_peak={new_peak}", flush=True)
        dist.barrier()


if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    try:
        run(rank)
    finally:
        dist.destroy_process_group()
