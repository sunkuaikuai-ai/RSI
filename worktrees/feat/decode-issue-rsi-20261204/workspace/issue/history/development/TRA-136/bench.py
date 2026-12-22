"""Cold weight rotation, HIP graph timings in ms for the whole layer sequence."""
import argparse
import statistics

import torch

from hcu_adapter.kernels import dsv41_grouped_int8_triton as wo
from hcu_adapter.kernels import mhc_boundary_triton as mhc


def measure(calls):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for f in calls:
            f()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for f in calls:
                f()
        for _ in range(4):
            graph.replay()
        stream.synchronize()
        samples = []
        before = torch.cuda.memory_stats()['allocation.all.allocated']
        for _ in range(5):
            a, b = torch.cuda.Event(True), torch.cuda.Event(True)
            a.record()
            for _ in range(10):
                graph.replay()
            b.record()
            b.synchronize()
            samples.append(a.elapsed_time(b) / 10)
        assert before == torch.cuda.memory_stats()['allocation.all.allocated']
    return round(statistics.median(samples), 6), [round(s, 5) for s in samples]


def rand(*shape, bf=False):
    return torch.randn(shape, device='cuda', dtype=torch.bfloat16 if bf else torch.float32)


def mhc_call(m, add, candidate=False, checkpoint=None):
    res, fn = rand(m, 4, 5120, bf=True), rand(24, 20480) * .02
    scale, base, prev = rand(3) * .1, rand(24) * .1, rand(m, 4) * .25
    xa, xb, norm = rand(m, 5120, bf=True), rand(m, 5120, bf=True), rand(5120, bf=True)
    post, comb = rand(m, 4, 1) * .25, rand(m, 4, 4) * .25
    if checkpoint is not None:
        fn, scale, base, norm = checkpoint
    if candidate:
        from mhc_probe import prepare
        return prepare(res, fn, scale, base, prev, xa, xb if add else None, post, comb, norm, True)
    mhc._pack_fn(fn)
    return lambda: mhc.boundary_with_norm(res, fn, scale, base, prev, xa + xb if add else xa,
                                         post, comb, norm_weight=norm, emit_int8=True)


def wo_call(m, candidate=False, checkpoint=None):
    x = rand(m, 8, 4096, bf=True)
    if checkpoint is None:
        w = torch.randint(-127,128,(8192,4096),device='cuda',dtype=torch.int8)
        s = rand(8192,1)*.02
    else:
        w,s=checkpoint
    if candidate:
        from wo_probe import prepare
        return prepare(x, w, s)
    return lambda: wo.grouped_projection_quantized(x, w, s)


def qkv_call(m, candidate=False):
    from hcu_vllm_das import qkv_split as qk
    from types import SimpleNamespace
    from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention as Attention
    owner = object.__new__(Attention)
    torch.nn.Module.__init__(owner)
    owner.use_pcp = owner.kv_mxfp8 = False
    owner.n_local_heads = owner.padded_heads = 64
    owner.eps = 1e-6
    cache = torch.zeros(4, 64, 584, device='cuda', dtype=torch.uint8)
    owner.swa_cache_layer = SimpleNamespace(prefix='draft', kv_cache=cache)
    owner.rotary_emb = SimpleNamespace(cos_sin_cache=rand(256, 64))
    slots = torch.arange(m, device='cuda')
    metadata = {'draft': SimpleNamespace(block_size=64, slot_mapping=slots)}
    q, kv = rand(m, 64, 512, bf=True), rand(m, 512, bf=True)
    if candidate:
        assert qk.bind_dspark_qkv(SimpleNamespace(layers=[SimpleNamespace(attn=owner)])) == 1
        assert qk.try_attention_split(owner, q, kv, slots, metadata) is not None
    return lambda: owner._fused_qnorm_rope_kv_insert(q, kv, slots, metadata)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('tracks', nargs='+', choices=['A','B','C1'])
    parser.add_argument('--candidate', action='store_true')
    args = parser.parse_args()
    torch.manual_seed(136)
    assert torch.cuda.device_count() == 1
    for track in args.tracks:
        if track == 'A':
            assert mhc.stage2_lightop_available() is not None
        for m in ((5,6,12,18,24,30,48) if track != 'A' else (12,18,24,30,48)):
            # Create weights outside inference mode to preserve version counters.
            if track == 'A':
                calls = [mhc_call(m, bool(i % 2), args.candidate) for i in range(79)]
            elif track == 'B':
                calls = [wo_call(m, args.candidate) for i in range(40)]
            else:
                calls = [qkv_call(m, args.candidate) for i in range(3)]
            with torch.inference_mode():
                print(track, 'M', m, 'ms', measure(calls), flush=True)
            del calls
