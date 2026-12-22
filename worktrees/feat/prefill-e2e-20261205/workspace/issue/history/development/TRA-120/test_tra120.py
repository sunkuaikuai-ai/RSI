"""CPU/Gloo PCP8 replay. Run with both visibility masks explicitly empty."""
import hashlib
import inspect
import os
import socket
import subprocess
import sys
import types
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

assert os.environ.get("HIP_VISIBLE_DEVICES") == os.environ.get("CUDA_VISIBLE_DEVICES") == ""
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

OUT = Path(__file__).resolve().parent
LANE = OUT.parent / "_lanes_20261210" / "TRA-120"
REPO = LANE / "vllm-hcu"
SRC = REPO / "adapter_extension/src"
sys.path[:0] = [str(SRC), str(LANE / "adapter-das"), str(REPO)]
from hcu_vllm_das import dsa_cache_layer_split as cache_transport
from hcu_vllm_das import v41_engram as candidate
from hcu_vllm_das.dsa_prefill_pages import PrefillPages, prefill_pages_scope
from vllm.models.deepseek_v41.amd import dspark, model
from hcu_adapter.kernels import pcp_dspark

FILE = "adapter_extension/src/hcu_vllm_das/v41_engram.py"
BASE = "f201e578738e91df54327605083b72c86379ef74"
raw = subprocess.check_output(["git", "-c", f"safe.directory={REPO}", "-C", str(REPO),
                               "show", f"{BASE}:{FILE}"])
reference = types.ModuleType("hcu_vllm_das.tra120_base")
reference.__package__ = "hcu_vllm_das"
exec(compile(raw, f"{BASE}:{FILE}", "exec"), reference.__dict__)
assert Path(candidate.__file__).resolve() == REPO / FILE
WORLD, HEADS, DIM = 8, 24, 2
# Real query counts, dispatched Engram rows, common descriptor (None = count exchange).
CASES = [
    ("prefill-6656", [832]*8, [832]*8, 832),
    ("async-continuation-32768", [4096]*8, [4096]*8, 4096),
    ("mixed-prefill-decode", [0, 3, 1, 0, 5, 0, 2, 4], [0, 3, 1, 0, 5, 0, 2, 4], None),
    ("replay-padded", [0, 3, 1, 0, 5, 0, 2, 4], [8]*8, 8),
    ("draft-only", [1]*8, [1]*8, None),
    ("async-next-target", [0, 1, 2, 7, 4, 0, 3, 2], [0, 1, 2, 7, 4, 0, 3, 2], 8),
    ("one-query", [1]+[0]*7, [1]+[0]*7, None),
    ("all-empty", [0]*8, [0]*8, None),
    ("empty-descriptor", [0]*8, [0]*8, 0),
    ("retry-after-empty", [2]*8, [2]*8, None),
]


class Group:
    world_size = WORLD

    def __init__(self, rank):
        self.rank_in_group = rank
        self.device_group = dist.group.WORLD
        self.calls = []

    def all_gather(self, value, dim):
        assert value.device.type == "cpu" and value.is_contiguous() and dim == 0
        self.calls.append(("AG", str(value.dtype), tuple(value.shape)))
        result = value.new_empty((WORLD * value.shape[0], *value.shape[1:]))
        dist.all_gather_single(result, value)
        return result


    def broadcast(self, wire, src):
        self.calls.append(("BC", str(wire.dtype), tuple(wire.shape)))
        dist.broadcast(wire, src=src)


class Table:
    n_hash_cols, part_n_hash_cols, dim, tp_size = HEADS, HEADS // WORLD, DIM, 1
    _hcu_pcp_size = WORLD

    def __init__(self, rank):
        self._hcu_pcp_rank = rank
        self.ids = None

    def lookup(self, ids, out):
        # Retain all int32 bits, including DEAD_ID. The table double writes a
        # deterministic shard so the real embed/all_to_all path can run.
        self.ids = ids.clone()
        shard = ids[:, self._hcu_pcp_rank * 3:(self._hcu_pcp_rank + 1) * 3]
        out.copy_(shard.remainder(127).unsqueeze(-1).expand_as(out))


def new_layer(module, rank, column):
    layer = object.__new__(module.HcuV41PcpEngram)
    torch.nn.Module.__init__(layer)
    layer.layer_hash_index = column
    layer.embed_tokens = Table(rank)
    layer.staged_rows = torch.empty(4096 * WORLD, 3, DIM, dtype=torch.bfloat16)
    layer.embed_tokens.dp_size = 1
    layer._prefetch_stream = layer._prefetch_done = layer._hcu_prepared = None
    return layer


class Hashes:
    def ensure_cache(self):
        return True

    def __call__(self, *args):
        return self.value


class Backbone:
    # Execute the installed Core forward, including its real ordered layer loop.
    forward = model.DeepseekV4Model.forward
    use_mega_moe = use_sequence_parallel = engram_dp_shared_memory = False
    start_layer, end_layer, decoder_replay_start = 0, 15, 15
    engram_swa_prefix = "target.swa"

    def __init__(self, module, rank):
        self.engram_hash = Hashes()
        self.layers = [NS(engram=None) for _ in range(self.end_layer)]
        self.pair = [new_layer(module, rank, i) for i in (1, 0)]
        self.layers[1].engram, self.layers[14].engram = self.pair
        self.decoder_replay_layers = None
        self.visit_shared_pages = None

    def _run_layers(self, indices, hidden, positions, ids, pre, post, mix,
                    residual, hashes, mask, num_tokens):
        self.results = []
        for layer in self.pair:
            prepared = layer._hcu_prepared
            lookup = layer.embed_tokens.ids
            embedding = layer.embed(hashes[:, layer.layer_hash_index])
            self.results.append((prepared, lookup, embedding))
            assert layer._hcu_prepared is None
            if layer is self.pair[0] and self.visit_shared_pages is not None:
                self.visit_shared_pages()
        return hidden, None, None, None, None, [], None, False


def make_ids(rank, rows, live, step):
    ids = torch.arange(rows * 2 * HEADS, dtype=torch.int32).view(rows, 2, HEADS)
    ids = ids + rank * 1_000_000 + step * 100_000
    ids[live:] = -1
    ids[::3, :, ::5] = -1
    return ids


def compare(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def run_step(backbone, group, real, rows, desc, step, replay):
    rank = group.rank_in_group
    group.calls.clear()
    for layer in backbone.pair:
        layer.embed_tokens.ids = None
    # Build the actual adapter's DSpark CR2 fields. Physically padded slots
    # keep each peer on the same collective even when its query length is 0.
    extent = max(rows)
    q = torch.tensor([0, 0, real[rank] // 2, real[rank]], dtype=torch.int32)
    positions = torch.arange(extent, dtype=torch.long) + step * 17
    slots = (rank * 2 + torch.arange(extent) % 2) * 8 + positions % 8
    slots[real[rank]:] = -1
    md = NS(slot_mapping=slots, query_start_loc=q)
    builder = NS(device="cpu", capacity=8, vllm_config=NS(scheduler_config=NS(max_num_seqs=2)))
    pcp_dspark.HcuPcpDSparkCompressorMetadataBuilder._link_pcp_chunks(
        builder, md, 3, positions)
    ring_calls = list(group.calls)
    ring = (md.gather_tokens, md.ring_write_slots, md.prev_row_indices)
    group.calls.clear()
    backbone.engram_hash.value = make_ids(rank, rows[rank], real[rank], step)
    # Give Core a replay callback after the real Engram preparations/consumers.
    backbone.decoder_replay_layers = (lambda h, pos, ids, pre, *args: (h, pre)) if replay else None
    input_ids = torch.zeros(rows[rank], dtype=torch.int32)
    prefix, index = "model.layers.14.attn", "model.layers.14.attn.indexer.k_cache"
    page_ids = torch.tensor([1, 4], dtype=torch.int64)
    pages = PrefillPages({prefix: page_ids, index: page_ids},
                         {prefix: (2, False), index: (2, False)})
    def visit_shared_pages():
        storage = torch.zeros(256, dtype=torch.uint8)
        cache = storage[:24].view(6, 4)
        for source, value, owner in ((prefix, 12, 0), (prefix, 12, 0), (index, 45, 3),
                                     (prefix, 12, 0)):
            if rank == owner:
                cache[page_ids] = value
            cache_transport.broadcast_kv_source_cache(source, owner, cache)
            assert (cache[page_ids] == value).all()
            assert not cache[[0, 2, 3, 5]].any()
    backbone.visit_shared_pages = visit_shared_pages if replay else None
    with prefill_pages_scope(pages if desc is not None else None):
        backbone.forward(input_ids, positions[:rows[rank]], None, inputs_embeds=input_ids,
                         lookback_token_ids=input_ids)
    return ring_calls, ring, list(group.calls), backbone.results


def worker(rank, port):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}",
                            rank=rank, world_size=WORLD, timeout=timedelta(seconds=100))
    group = Group(rank)
    native_exchange = dist.all_to_all_single

    def exchange(dst, src, *, group):
        pg.calls.append(("A2A", str(src.dtype), tuple(src.shape)))
        return native_exchange(dst, src, group=group)

    pg = group
    cm = NS(query_start_loc=None, slot_mapping=None, block_table=None)
    ctx = NS(attn_metadata={"target.swa": cm}, batch_descriptor=None)
    totals = [0, 0]
    try:
        with ExitStack() as stack:
            for mod in (candidate, reference):
                stack.enter_context(patch.object(mod, "get_pcp_group", return_value=group))
                stack.enter_context(patch.object(mod, "get_forward_context", return_value=ctx))
            stack.enter_context(patch.object(pcp_dspark.compressor, "get_pcp_group", return_value=group))
            stack.enter_context(patch.object(model, "get_pp_group",
                                            return_value=NS(is_first_rank=True, is_last_rank=False)))
            stack.enter_context(patch.object(model, "is_forward_context_available", return_value=True))
            stack.enter_context(patch.object(model, "get_forward_context", return_value=ctx))
            stack.enter_context(patch.object(model, "image_sentinel_mask", lambda x: x.bool()))
            stack.enter_context(patch.object(reference.native, "get_engram_dp_group", return_value=None))
            stack.enter_context(patch.object(dist, "all_to_all_single", exchange))
            prefixes = ["model.layers.14.attn", "model.layers.14.attn.indexer.k_cache"]
            stack.enter_context(patch.object(cache_transport, "_transport_regions",
                                            {p: (32, 224, 6) for p in prefixes}))
            stack.enter_context(patch.object(cache_transport, "get_pcp_group", return_value=group))
            stack.enter_context(patch.object(cache_transport, "get_forward_context", return_value=ctx))
            stack.enter_context(patch.object(torch.cuda, "is_current_stream_capturing", return_value=False))
            ctx.attn_metadata.update(dict.fromkeys(prefixes))
            base = Backbone(reference, rank)
            off, on = Backbone(candidate, rank), Backbone(candidate, rank)
            with patch.dict(os.environ, VLLM_HCU_PCP_PACK_ENGRAM_HASHES="0"):
                candidate.bind_packed_engram(off)
            with patch.dict(os.environ):
                os.environ.pop("VLLM_HCU_PCP_PACK_ENGRAM_HASHES", None)
                candidate.bind_packed_engram(on)
            assert "forward" not in off.__dict__ and "forward" in on.__dict__
            for step, (name, real, rows, desc) in enumerate(CASES):
                ctx.batch_descriptor = None if desc is None else NS(num_tokens=desc)
                args = (group, real, rows, desc, step, "replay" in name)
                if name == "draft-only":
                    group.calls.clear()
                    draft = NS(use_sequence_parallel=False, hc_mult=2,
                               layers=[lambda hidden, *unused: (hidden, None, None, None, None)])
                    tokens = torch.arange(5)
                    embeds = tokens.float()[:, None]
                    with patch.object(dspark, "mhc_post_torch", lambda h, *args: h), patch.object(
                            dspark.DeepseekV4DecoderLayer, "_hc_collapse", lambda h, pre: h[:, 0]):
                        result = dspark.DSparkDeepseekV4Model.forward(draft, tokens, tokens, embeds)
                    compare(result, embeds)
                    assert not group.calls and candidate._preparing_pair.get() is None
                    if rank == 0:
                        print("PASS native draft forward between target steps: no target gathers", flush=True)
                    continue
                if name == "retry-after-empty":
                    # Fail between prepare calls. The next real forward must use fresh IDs.
                    with patch.object(on.pair[1], "prepare_embeddings", side_effect=ValueError("injected")):
                        try:
                            run_step(on, *args)
                        except ValueError as error:
                            assert str(error) == "injected"
                        else:
                            raise AssertionError("fault was not injected")
                    assert candidate._preparing_pair.get() is None
                    if rank == 0:
                        print("PASS pending IDs released after interrupted target preparation", flush=True)
                outputs = [run_step(model_, *args) for model_ in (base, off, on)]
                assert outputs[0][0] == outputs[1][0] == outputs[2][0]
                calls, _, baseline, expected = outputs[0]
                assert baseline == outputs[1][2]
                slot = max(rows) if desc is None else desc
                single = ([("AG", "torch.int64", (1,))] if desc is None else [])
                payload = [("AG", "torch.int32", (slot, HEADS))] if slot else []
                combined = [("AG", "torch.int32", (slot, HEADS * 2))] if slot else []
                heads = [("A2A", "torch.bfloat16", (WORLD * slot, 3, DIM))] * 2 if slot else []
                if "replay" in name:
                    heads[1:1] = [("BC", "torch.uint8", (8,))] * 3
                assert baseline == (single + payload) * 2 + heads
                assert outputs[2][2] == single + combined + heads
                for j in (1, 2):
                    for x, y in zip(outputs[0][1], outputs[j][1]):
                        compare(x, y)
                    for layer, (a, b) in enumerate(zip(expected, outputs[j][3])):
                        assert a[0] == b[0] == (rows[rank], slot)
                        compare(a[2], b[2])
                        if slot:
                            oracle = torch.cat([make_ids(r, slot, real[r], step)[:, 1-layer]
                                                for r in range(WORLD)])
                            compare(b[1], oracle)
                            compare(a[1], b[1])
                        else:
                            assert a[1] is b[1] is None
                before, after = len(baseline)-len(heads), len(outputs[2][2])-len(heads)
                totals[0] += before
                totals[1] += after
                if rank == 0:
                    print(f"PASS {name}: Engram AG {before}->{after}, ring AG {len(calls)}, "
                          f"head A2A {sum(x[0] == 'A2A' for x in heads)}, "
                          f"cache BC {sum(x[0] == 'BC' for x in heads)}", flush=True)
            assert candidate._preparing_pair.get() is None
            assert not torch.cuda.is_initialized()
            dist.barrier()
            if rank == 0:
                print(f"PASS all 8 ranks: target AG {totals[0]}->{totals[1]}, "
                      "raw ID bytes / states / staged embeddings / CR2 fields identical", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    print(f"HIP_VISIBLE_DEVICES={os.environ['HIP_VISIBLE_DEVICES']!r} CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']!r} backend=gloo")
    print(f"torch={torch.__version__} base={BASE} plugin={candidate.__file__}", flush=True)
    print("Core forward SHA256", hashlib.sha256(inspect.getsource(Backbone.forward).encode()).hexdigest(),
          flush=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.start_processes(worker, args=(port,), nprocs=WORLD, start_method="fork")
