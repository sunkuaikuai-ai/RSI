#!/usr/bin/env python3
"""Parity + HIP Graph latency sweep for FlashMLA MODEL1 H64 (stock vs HeadShare GROUPS=4 vs GROUPS=2)."""
import os
import sys
import statistics
import torch

LANE = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-112-v3"
sys.path.insert(0, f"{LANE}/build_flashmla")
import flashmla_tra112_v3 as fm

device = torch.device("cuda:0")


def bench_graph(fn, warmup=10, iters=300, repeats=5):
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
    return statistics.median(times)


def main():
    torch.manual_seed(42)
    num_blocks = 4096
    page_size = 64
    kv_main = torch.randint(0, 127, (num_blocks, page_size, 1, 584), dtype=torch.uint8, device=device)
    kv_extra = torch.randint(0, 127, (num_blocks, page_size, 1, 584), dtype=torch.uint8, device=device)
    kv_main.view(num_blocks, page_size * 584)[:, page_size * 576:] = torch.randint(123, 130, (num_blocks, page_size * 8), dtype=torch.uint8, device=device)
    kv_extra.view(num_blocks, page_size * 584)[:, page_size * 576:] = torch.randint(123, 130, (num_blocks, page_size * 8), dtype=torch.uint8, device=device)
    # Make BF16 RoPE finite (avoid NaN/Inf bit patterns in random bytes)
    kv_main_bf16 = kv_main.view(num_blocks, page_size * 584)[:, :page_size * 576].reshape(num_blocks, page_size, 576)
    kv_main_bf16[:, :, 448:] = (torch.randn(num_blocks, page_size, 64, dtype=torch.bfloat16, device=device) * 0.25).view(torch.uint8)
    kv_extra_bf16 = kv_extra.view(num_blocks, page_size * 584)[:, :page_size * 576].reshape(num_blocks, page_size, 576)
    kv_extra_bf16[:, :, 448:] = (torch.randn(num_blocks, page_size, 64, dtype=torch.bfloat16, device=device) * 0.25).view(torch.uint8)

    attn_sink = torch.randn(64, dtype=torch.float32, device=device) * 0.5
    sm_scale = 512 ** -0.5

    for bs in [1, 4, 5, 6, 8]:
        M = bs * 6
        q = torch.randn(M, 1, 64, 512, dtype=torch.bfloat16, device=device) * 0.2
        main_ids = torch.empty(M, 1, 128, dtype=torch.int32, device=device)
        extra_ids = torch.empty(M, 1, 512, dtype=torch.int32, device=device)
        for r in range(bs):
            base_swa = r * 512 + 128
            for t in range(6):
                main_ids[r * 6 + t, 0] = torch.arange(base_swa + t - 128, base_swa + t, dtype=torch.int32, device=device)
            pool = torch.randperm(num_blocks * page_size, device=device, dtype=torch.int32)[:640]
            for t in range(6):
                extra_ids[r * 6 + t, 0] = pool[torch.randperm(640, device=device)[:512]]
        main_lens = torch.full((M,), 128, dtype=torch.int32, device=device)
        extra_lens = torch.full((M,), 512, dtype=torch.int32, device=device)
        # Add an edge case row with partial length when testing parity
        main_lens_edge = main_lens.clone()
        extra_lens_edge = extra_lens.clone()
        main_lens_edge[0] = 73
        extra_lens_edge[0] = 300
        if M > 1:
            main_lens_edge[1] = 0
            extra_lens_edge[1] = 0

        # Stock baseline (splitKV)
        os.environ["FLASH_MLA_MODEL1_OPT"] = "0"
        os.environ["FLASH_MLA_SPARSE_DECODE_DISABLE_SPLITKV"] = "0"
        os.environ.pop("FLASH_MLA_MODEL1_SPLITS", None)
        ref_out, ref_lse, meta, nsplits = fm.sparse_decode_fwd(
            q, kv_main, main_ids, main_lens, attn_sink, None, None,
            kv_extra, extra_ids, extra_lens, 512, sm_scale
        )
        ref_edge_out, ref_edge_lse, _, _ = fm.sparse_decode_fwd(
            q, kv_main, main_ids, main_lens_edge, attn_sink, None, None,
            kv_extra, extra_ids, extra_lens_edge, 512, sm_scale
        )
        t_stock = bench_graph(lambda: fm.sparse_decode_fwd(
            q, kv_main, main_ids, main_lens, attn_sink, meta, nsplits,
            kv_extra, extra_ids, extra_lens, 512, sm_scale
        ))

        results = []
        for label, mode, splits in [
            ("G4_auto", "1", None),
            ("G4_s1", "1", "1"),
            ("G4_s2", "1", "2"),
            ("G2_auto", "2", None),
            ("G2_s1", "2", "1"),
            ("G2_s2", "2", "2"),
        ]:
            os.environ["FLASH_MLA_MODEL1_OPT"] = mode
            if splits is None:
                os.environ.pop("FLASH_MLA_MODEL1_SPLITS", None)
            else:
                os.environ["FLASH_MLA_MODEL1_SPLITS"] = splits
            out, lse, _, _ = fm.sparse_decode_fwd(
                q, kv_main, main_ids, main_lens, attn_sink, meta, nsplits,
                kv_extra, extra_ids, extra_lens, 512, sm_scale
            )
            edge_out, edge_lse, _, _ = fm.sparse_decode_fwd(
                q, kv_main, main_ids, main_lens_edge, attn_sink, None, None,
                kv_extra, extra_ids, extra_lens_edge, 512, sm_scale
            )
            max_diff = (out.float() - ref_out.float()).abs().max().item()
            lse_diff = (lse - ref_lse).abs().max().item()
            # Check edge case (excluding row 1 which is empty -> output 0, lse inf)
            edge_live = (main_lens_edge + extra_lens_edge) > 0
            edge_diff = (edge_out[edge_live].float() - ref_edge_out[edge_live].float()).abs().max().item()
            empty_ok = (edge_out[~edge_live] == 0).all().item() if (~edge_live).any() else True
            t_cand = bench_graph(lambda: fm.sparse_decode_fwd(
                q, kv_main, main_ids, main_lens, attn_sink, meta, nsplits,
                kv_extra, extra_ids, extra_lens, 512, sm_scale
            ))
            results.append(f"{label}={t_cand:6.2f}us({t_stock/t_cand:.2f}x,d={max_diff:.1e},ed={edge_diff:.1e},emp={empty_ok})")

        print(f"bs={bs} M={M:2d} | stock={t_stock:6.2f}us | " + " | ".join(results), flush=True)


if __name__ == "__main__":
    main()
