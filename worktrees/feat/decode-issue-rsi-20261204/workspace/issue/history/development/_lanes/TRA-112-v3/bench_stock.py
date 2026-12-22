#!/usr/bin/env python3
"""Reproduce stock FlashMLA (MODEL1 H64 K128+K512) and FP4 Indexer + Top-512 on HCU[7] inside HIP Graph replay."""
import os
import statistics
import time
import torch
import flash_mla
import lightop
from lightop.attention.mqa import paged_mqa_logits_fp4, get_paged_mqa_logits_fp4_metadata
from lightop.fuse_topk_transform import topk_transform_512, topk_transform_ragged_v2
from hcu_adapter.kernels.indexer_topk_lightop import select_topk

device = torch.device("cuda:0")
props = torch.cuda.get_device_properties(device)
print(f"Device: {props.name} arch={props.gcnArchName} CUs={props.multi_processor_count} L2={props.L2_cache_size//1024//1024}MB")


def bench_graph(fn, warmup=10, iters=200, repeats=5):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            g.replay()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e) * 1000.0 / iters)
    return statistics.median(times), times


def profile_once(fn, label):
    # Warmup
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
    ) as prof:
        fn()
    torch.cuda.synchronize()
    print(f"--- Profiler breakdown: {label} ---")
    for evt in prof.key_averages():
        if evt.device_time_total > 0:
            print(f"  {evt.key[:110]:110s} count={evt.count:3d} self={evt.self_device_time_total:8.2f}us")


def bench_flashmla():
    print("\n================ STOCK FLASHMLA MODEL1 H64 (K_main=128 + K_extra=512, 584B) ================")
    num_blocks = 4096
    page_size = 64
    # 584B per token: 448 fp8 + 64 bf16 (128B) + 8 scale bytes
    # Packed layout per page: 64*576 payload bytes followed by 64*8 scale bytes = 37376 bytes (16B aligned)
    kv_main = torch.randint(0, 127, (num_blocks, page_size, 1, 584), dtype=torch.uint8, device=device)
    kv_extra = torch.randint(0, 127, (num_blocks, page_size, 1, 584), dtype=torch.uint8, device=device)
    # Set reasonable e8m0 scales (127 = 1.0) at the scale region of each page
    kv_main_flat = kv_main.view(num_blocks, page_size * 584)
    kv_main_flat[:, page_size * 576:] = 127
    kv_extra_flat = kv_extra.view(num_blocks, page_size * 584)
    kv_extra_flat[:, page_size * 576:] = 127

    attn_sink = torch.randn(64, dtype=torch.float32, device=device)
    sm_scale = 512 ** -0.5

    for bs in [1, 4, 5, 6, 8]:
        M = bs * 6
        q = torch.randn(M, 1, 64, 512, dtype=torch.bfloat16, device=device) * 0.1
        # Simulate realistic overlapping indices per request (each request has ~80% overlap across its 6 tokens)
        main_ids = torch.empty(M, 1, 128, dtype=torch.int32, device=device)
        extra_ids = torch.empty(M, 1, 512, dtype=torch.int32, device=device)
        for r in range(bs):
            base_swa = r * 512 + 128
            for t in range(6):
                main_ids[r * 6 + t, 0] = torch.arange(base_swa + t - 128, base_swa + t, dtype=torch.int32, device=device)
            # Base pool of 640 random tokens per request, each token picks 512 from it (~80% overlap)
            pool = torch.randperm(num_blocks * page_size, device=device, dtype=torch.int32)[:640]
            for t in range(6):
                perm = torch.randperm(640, device=device)[:512]
                extra_ids[r * 6 + t, 0] = pool[perm]
        main_lens = torch.full((M,), 128, dtype=torch.int32, device=device)
        extra_lens = torch.full((M,), 512, dtype=torch.int32, device=device)

        # 1. SplitKV (default)
        os.environ["FLASH_MLA_SPARSE_DECODE_DISABLE_SPLITKV"] = "0"
        meta = flash_mla.get_mla_metadata()[0]
        # Pre-populate metadata once (as in serving / graph replay)
        flash_mla.flash_mla_with_kvcache(
            q=q, k_cache=kv_main, block_table=None, cache_seqlens=None,
            head_dim_v=512, tile_scheduler_metadata=meta, softmax_scale=sm_scale,
            causal=False, is_fp8_kvcache=True, indices=main_ids,
            topk_length=main_lens, attn_sink=attn_sink,
            extra_k_cache=kv_extra, extra_indices_in_kvcache=extra_ids,
            extra_topk_length=extra_lens,
        )

        def run_split():
            return flash_mla.flash_mla_with_kvcache(
                q=q, k_cache=kv_main, block_table=None, cache_seqlens=None,
                head_dim_v=512, tile_scheduler_metadata=meta, softmax_scale=sm_scale,
                causal=False, is_fp8_kvcache=True, indices=main_ids,
                topk_length=main_lens, attn_sink=attn_sink,
                extra_k_cache=kv_extra, extra_indices_in_kvcache=extra_ids,
                extra_topk_length=extra_lens,
            )

        med_split, _ = bench_graph(run_split)

        # 2. No-splitKV (DISABLE_SPLITKV=1)
        os.environ["FLASH_MLA_SPARSE_DECODE_DISABLE_SPLITKV"] = "1"
        meta_nosplit = flash_mla.get_mla_metadata()[0]
        flash_mla.flash_mla_with_kvcache(
            q=q, k_cache=kv_main, block_table=None, cache_seqlens=None,
            head_dim_v=512, tile_scheduler_metadata=meta_nosplit, softmax_scale=sm_scale,
            causal=False, is_fp8_kvcache=True, indices=main_ids,
            topk_length=main_lens, attn_sink=attn_sink,
            extra_k_cache=kv_extra, extra_indices_in_kvcache=extra_ids,
            extra_topk_length=extra_lens,
        )

        def run_nosplit():
            return flash_mla.flash_mla_with_kvcache(
                q=q, k_cache=kv_main, block_table=None, cache_seqlens=None,
                head_dim_v=512, tile_scheduler_metadata=meta_nosplit, softmax_scale=sm_scale,
                causal=False, is_fp8_kvcache=True, indices=main_ids,
                topk_length=main_lens, attn_sink=attn_sink,
                extra_k_cache=kv_extra, extra_indices_in_kvcache=extra_ids,
                extra_topk_length=extra_lens,
            )

        med_nosplit, _ = bench_graph(run_nosplit)
        os.environ["FLASH_MLA_SPARSE_DECODE_DISABLE_SPLITKV"] = "0"

        print(f"bs={bs} (M={M:2d}): splitKV={med_split:7.2f} us (40L={med_split*40/1000:.3f} ms) | no-split={med_nosplit:7.2f} us (40L={med_nosplit*40/1000:.3f} ms)")
        if bs == 5:
            profile_once(run_split, "FlashMLA splitKV bs=5 M=30")
            os.environ["FLASH_MLA_SPARSE_DECODE_DISABLE_SPLITKV"] = "1"
            profile_once(run_nosplit, "FlashMLA no-split bs=5 M=30")
            os.environ["FLASH_MLA_SPARSE_DECODE_DISABLE_SPLITKV"] = "0"


def bench_fp4_indexer():
    print("\n================ STOCK FP4 INDEXER + TOP-512 (H=32, 128K context, s_q=6) ================")
    ctx = 131072
    max_width = 131072
    pages_per_req = ctx // 64
    max_bs = 8
    total_pages = max_bs * pages_per_req
    kv = torch.randint(0, 255, (total_pages, 64, 1, 68), dtype=torch.uint8, device=device)
    # Set realistic scales (120..130, span <= 11 so FP8 fast path activates!)
    kv_flat = kv.view(total_pages, 64 * 68)
    kv_flat[:, 64 * 64:] = torch.randint(122, 130, (total_pages, 64 * 4), dtype=torch.uint8, device=device)

    for bs in [1, 4, 5, 6, 8]:
        M = bs * 6
        q = torch.randint(0, 255, (M, 1, 32, 64), dtype=torch.uint8, device=device)
        # Pack 4 scales in [123, 129] into each int32
        sf_bytes = torch.randint(123, 130, (M, 1, 32, 4), dtype=torch.uint8, device=device)
        q_sf = sf_bytes.view(torch.int32).squeeze(-1).contiguous()
        weights = torch.randn(M, 32, dtype=torch.float32, device=device) * 0.1
        # Causal monotone lengths per request: ctx-5, ctx-4, ..., ctx
        lens_list = []
        bt = torch.empty(M, pages_per_req, dtype=torch.int32, device=device)
        for r in range(bs):
            req_pages = torch.arange(r * pages_per_req, (r + 1) * pages_per_req, dtype=torch.int32, device=device)
            for t in range(6):
                lens_list.append(ctx - 5 + t)
                bt[r * 6 + t] = req_pages
        lengths = torch.tensor(lens_list, dtype=torch.int32, device=device)
        starts = torch.zeros_like(lengths)
        out_logits = torch.empty((M, max_width), dtype=torch.float32, device=device)
        out_page_idx = torch.empty((M, 512), dtype=torch.int32, device=device)
        out_raw_idx = torch.empty((M, 512), dtype=torch.int32, device=device)
        sms = props.multi_processor_count

        def run_fp4():
            sched = get_paged_mqa_logits_fp4_metadata(lengths, 64, sms, 6)
            return paged_mqa_logits_fp4(q, q_sf, kv, weights, lengths, bt, sched, max_width, 64, out_logits, 6)

        def run_topk_stock():
            return select_topk(out_logits, starts, lengths, 512, valid_lengths=lengths)

        def run_topk_direct_512():
            topk_transform_512(out_logits, lengths, bt, out_page_idx, 64, out_raw_idx)
            return out_raw_idx

        med_fp4, _ = bench_graph(run_fp4)
        # Populate logits once for topk bench
        run_fp4()
        torch.cuda.synchronize()
        med_topk_stock, _ = bench_graph(run_topk_stock)
        med_topk_512, _ = bench_graph(run_topk_direct_512)

        print(f"bs={bs} (M={M:2d}): fp4_logits={med_fp4:7.2f} us (8L={med_fp4*8/1000:.3f} ms) | select_topk={med_topk_stock:7.2f} us (8L={med_topk_stock*8/1000:.3f} ms) | topk_transform_512={med_topk_512:7.2f} us (8L={med_topk_512*8/1000:.3f} ms)")
        if bs == 5:
            profile_once(run_fp4, "FP4 Indexer bs=5 M=30 128K")
            profile_once(run_topk_stock, "select_topk (stock) bs=5 M=30 128K")
            profile_once(run_topk_direct_512, "topk_transform_512 bs=5 M=30 128K")


if __name__ == "__main__":
    bench_flashmla()
    bench_fp4_indexer()
