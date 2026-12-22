"""Cold independent-layer device replay benchmark. Run using remote.sh gpu."""
import argparse
import json
from pathlib import Path
from statistics import median
import torch
import flash_mla.cuda as fm
from lightop import op
from hcu_adapter.kernels.indexer_topk_lightop import select_topk
from hcu_adapter.kernels.fp4_staging_triton import stage_decode_pages

D = 'cuda'
I = dict(device=D, dtype=torch.int32)


def kv_bank(pages):
    p = torch.empty((pages, 64 * 584), device=D, dtype=torch.uint8)
    data = p[:, :64 * 576].view(pages, 64, 576)
    data[..., :448] = torch.randn((pages, 64, 448), device=D).to(torch.float8_e4m3fn).view(torch.uint8)
    data[..., 448:] = torch.randn((pages, 64, 64), device=D).bfloat16().view(torch.uint8)
    p[:, 64 * 576:].random_(125, 130)
    return p.view(pages, 64, 1, 584)


def selectors(bs, width, slots, fraction):
    result = []
    for _ in range(bs):
        perm = torch.randperm(slots, **I)
        n = int(width * fraction)
        rows = []
        for j in range(6):
            ids = torch.cat((perm[:n], perm[n+j*(width-n):n+(j+1)*(width-n)]))
            rows.append(ids[torch.randperm(width, device=D)])
        result.append(torch.stack(rows))
    return torch.stack(result)


def flash_args(bs, overlap=.9, pages=128):
    q = torch.randn((bs, 6, 64, 512), device=D).bfloat16()
    main = selectors(bs, 128, pages*64, overlap)
    extra = selectors(bs, 512, pages*64, overlap)
    return [q, kv_bank(pages), main, torch.full((bs,), 128, **I),
            torch.randn(64, device=D), None, None, kv_bank(pages), extra,
            torch.full((bs,), 512, **I), 512, 512**-.5]


def index_layer(bs, width, records):
    m = bs * 6
    pages = (width + 63) // 64
    src_pages = (pages*64 + records-1)//records
    q = torch.randint(256, (m, 1, 32, 64), device=D, dtype=torch.uint8)
    sf = torch.randint(124, 130, (m,1,32,4), device=D, dtype=torch.uint8).view(torch.int32).squeeze(-1)
    w = torch.randn(m, 32, device=D)
    lens = width - torch.arange(m, **I).remainder(6).neg() - 5
    starts = torch.zeros_like(lens)
    src = torch.randint(256, (bs*src_pages, records*68), device=D, dtype=torch.uint8)
    src[:, records*64:].random_(124, 130)
    src = src.view(-1, records, 68)
    table = torch.randperm(bs*src_pages, **I).reshape(bs, src_pages)
    repeated = table.repeat_interleave(6, dim=0)
    if records != 64:
        pool = torch.empty((bs, pages, 4352), device=D, dtype=torch.uint8)
        out_table = torch.empty((bs,pages), **I)
    out = torch.full((m,width), -9876., device=D)

    def run(api=op, selector=select_topk, stager=stage_decode_pages):
        if records != 64:
            assert stager(src, table, lens[5::6].contiguous(), pool, out_table, live_only=True)
            kv, bt = pool.view(-1,64,1,68), out_table.repeat_interleave(6, dim=0)
        else:
            kv, bt = src.unsqueeze(2), repeated
        meta = api.get_paged_mqa_logits_fp4_metadata(lens, 64, 64, 6)
        scores = api.paged_mqa_logits_fp4(q,sf,kv,w,lens,bt,meta,width,64,out,6)
        ids = selector(scores, starts, lens, 512, valid_lengths=lens)
        assert ids is not None
        return scores, ids
    return run, lens


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    stream.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        result = fn()
    return g, stream, result


def measure(fn, repeats=5, iters=5, profile=False):
    g, stream, result = capture(fn)
    with torch.cuda.stream(stream):
        for _ in range(3):
            g.replay()
        stream.synchronize()
        times = []
        alloc = torch.cuda.memory_stats()
        for _ in range(repeats):
            beg, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            beg.record()
            for _ in range(iters):
                g.replay()
            end.record()
            end.synchronize()
            times.append(beg.elapsed_time(end)/iters)
        after = torch.cuda.memory_stats()
        keys = ('allocation.all.allocated', 'segment.all.allocated', 'num_device_alloc')
        delta = {k: after[k]-alloc[k] for k in keys if k in after}
        assert not any(delta.values()), delta
        names = {}
        if profile:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                g.replay()
                stream.synchronize()
            names = {e.key: e.count for e in prof.key_averages() if e.device_time_total}
    return dict(median_ms=median(times), samples_ms=times, replay_alloc=delta, kernels=names)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--track', choices=['A','B','both'], default='both')
    p.add_argument('--bs', nargs='+', type=int, default=[2,3,4,5,8])
    p.add_argument('--width', type=int, default=131072)
    p.add_argument('--profile', action='store_true')
    args = p.parse_args()
    assert fm.TRA134_FLASHMLA and op.TRA134_LIGHTOP
    props = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and props.multi_processor_count == 64 and props.gcnArchName.startswith('gfx938')
    for bs in args.bs:
        for track in ('A','B'):
            if args.track not in (track,'both'):
                continue
            torch.manual_seed(13400+bs)
            if track == 'A':
                layers = [flash_args(bs) for _ in range(40)]
                def run():
                    for a in layers:
                        fm.sparse_decode_fwd(*a)
            else:
                layers = [index_layer(bs, args.width, 32 if l<3 else 64)[0] for l in range(8)]
                def run():
                    for stage in layers:
                        stage()
            print(json.dumps(dict(track=track, bs=bs, width=args.width,
                                  **measure(run, profile=args.profile and bs==4))), flush=True)
            del layers
            torch.cuda.empty_cache()

if __name__ == '__main__':
    main()
