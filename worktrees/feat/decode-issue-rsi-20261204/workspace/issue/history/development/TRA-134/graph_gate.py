"""Check capture on a reserved graph pool, replay, and the actual eager dispatch."""
import argparse
from collections import Counter
from contextlib import ExitStack
import importlib
import json
from unittest.mock import patch
import torch
from bench import flash_args, fm, index_layer, op, select_topk, stage_decode_pages
from l1 import oracle, base_adapter


def counters():
    s = torch.cuda.memory_stats()
    return {k: s[k] for k in ('segment.all.allocated', 'num_device_alloc',
                              'allocation.all.allocated')}


def delta(before):
    return {k: v - before[k] for k, v in counters().items()}


def gate(run, label, bs, names):
    stream = torch.cuda.Stream()
    assert stream != torch.cuda.default_stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    stream.synchronize()
    pool = torch.cuda.graph_pool_handle()
    reserve = torch.cuda.CUDAGraph()
    with torch.cuda.graph(reserve, stream=stream, pool=pool):
        run()
    graph = torch.cuda.CUDAGraph()
    before = counters()
    with torch.cuda.graph(graph, stream=stream, pool=pool):
        run()
    capture = delta(before)
    assert capture['num_device_alloc'] == capture['segment.all.allocated'] == 0, capture
    before = counters()
    with torch.cuda.stream(stream):
        for _ in range(5):
            graph.replay()
    stream.synchronize()
    replay = delta(before)
    assert not any(replay.values()), replay
    print(json.dumps(dict(track=label, bs=bs, stream=stream.cuda_stream,
                          capture=capture, replay=replay)), flush=True)
    if names:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            with torch.cuda.stream(stream):
                run()
            stream.synchronize()
        counts = Counter(e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)
        print(json.dumps(dict(track=label, eager_kernels=counts)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('variant', choices=['base', 'opt'])
    ap.add_argument('--profile-only', action='store_true', help='emit eager calls for HIP runtime tracing')
    args = ap.parse_args()
    base = args.variant == 'base'
    fa = oracle('flashmla') if base else fm
    lo = oracle('lightop') if base else op
    stager = base_adapter('fp4_staging_triton').stage_decode_pages if base else stage_decode_pages
    selector = base_adapter('indexer_topk_lightop').select_topk if base else select_topk
    with ExitStack() as ctx:
        if base:
            ctx.enter_context(patch.object(importlib.import_module('lightop.fuse_topk_transform'), 'op', lo))
        for bs in ([4] if args.profile_only else [2, 3, 4, 5, 8]):
            torch.manual_seed(13400+bs)
            a = flash_args(bs)
            b, _ = index_layer(bs, 131072, 32)
            calls = [('A', lambda: fa.sparse_decode_fwd(*a)), ('B',lambda: b(lo,selector,stager))]
            for track, run in calls:
                if args.profile_only:
                    for _ in range(3):
                        run()
                    torch.cuda.synchronize()
                else:
                    gate(run, track, bs, bs == 4)


if __name__ == '__main__':
    main()
