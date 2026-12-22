"""Force L2 eviction before each measured graph, keeping it outside the HIP events."""
import argparse
from contextlib import ExitStack, nullcontext
import importlib
import json
from statistics import median
from unittest.mock import patch
import torch
from bench import flash_args, fm, index_layer, op, select_topk, stage_decode_pages
from l1 import oracle, base_adapter
from graph_gate import counters, delta


def main():
    p = argparse.ArgumentParser()
    p.add_argument('variant', choices=['base', 'opt'])
    p.add_argument('--trace-alloc', action='store_true')
    args = p.parse_args()
    base = args.variant == 'base'
    props = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and props.multi_processor_count == 64
    l2 = getattr(props, 'L2_cache_size', getattr(props, 'l2_cache_size', 0))
    scrub = torch.zeros(max(256 << 20, 4 * l2), device='cuda', dtype=torch.uint8)
    a_api = oracle('flashmla') if base else fm
    b_api = oracle('lightop') if base else op
    stage = base_adapter('fp4_staging_triton').stage_decode_pages if base else stage_decode_pages
    topk = base_adapter('indexer_topk_lightop').select_topk if base else select_topk
    with ExitStack() as ctx:
        trace = None
        if args.trace_alloc:
            from hip_alloc_trace import AllocationTrace
            trace = AllocationTrace()
            ctx.callback(trace.close)
        if base:
            ctx.enter_context(patch.object(importlib.import_module('lightop.fuse_topk_transform'),'op', b_api))
        for bs in (2,3,4,5,8):
            for track in ('A','B'):
                torch.manual_seed(13400+bs)
                if track == 'A':
                    layers = [flash_args(bs) for _ in range(40)]
                    assert len({t.data_ptr() for layer in layers for t in (layer[1],layer[7])}) == 80
                    def run():
                        for a in layers:
                            a_api.sparse_decode_fwd(*a)
                else:
                    layers = [index_layer(bs,131072,32 if i<3 else 64)[0] for i in range(8)]
                    def run():
                        for f in layers:
                            f(b_api,topk,stage)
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
                g = torch.cuda.CUDAGraph()
                before = counters()
                with trace.window(track, bs, 'capture') if trace else nullcontext():
                    with torch.cuda.graph(g, stream=stream, pool=pool):
                        run()
                cap_stats = delta(before)
                assert cap_stats['segment.all.allocated'] == cap_stats['num_device_alloc'] == 0, cap_stats
                before = counters()
                with (trace.window(track, bs, 'replay') if trace else nullcontext()), torch.cuda.stream(stream):
                    for _ in range(3):
                        g.replay()
                    stream.synchronize()
                    samples = []
                    for _ in range(9):
                        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                        scrub.bitwise_not_()
                        start.record()
                        g.replay()
                        end.record()
                        end.synchronize()
                        samples.append(start.elapsed_time(end))
                replay_stats = delta(before)
                assert not any(replay_stats.values()), replay_stats
                print(json.dumps(dict(track=track,bs=bs,median_ms=median(samples),
                                      samples_ms=samples,evict_bytes=scrub.numel(),
                                      reported_L2_bytes=l2,stream=stream.cuda_stream,
                                      capture=cap_stats,replay=replay_stats)),flush=True)
                del layers, g, reserve
                torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
