#!/usr/bin/env python3
"""Parity + HIP Graph benchmark for LightOp FP4 Indexer: stock vs R=6 (LDS interleaved) vs R=3 (VGPR interleaved)."""
import os
import sys
import statistics
import torch

LANE = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-112-v3"
sys.path.insert(0, f"{LANE}/build_lightop")
import lightop_tra112_v3 as lo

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


def profile_once(fn, label):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
    torch.cuda.synchronize()
    print(f"  [prof {label}]", " | ".join(
        f"{e.key.split('(')[0].split(' ')[-1][:55]}={e.self_device_time_total:.1f}us"
        for e in prof.key_averages() if e.device_time_total > 0
    ), flush=True)


def make_fp4_inputs(bs, ctx_len, heads=32, scale_mode="realistic"):
    M = bs * 6
    num_pages_per_req = (ctx_len + 63) // 64
    total_pages = bs * num_pages_per_req + 64
    q = torch.randint(0, 256, (M, 1, heads, 64), dtype=torch.uint8, device=device)
    if scale_mode == "common":
        sf_bytes = torch.full((M, 1, heads, 4), 127, dtype=torch.uint8, device=device)
        k_sf = torch.full((total_pages, 64, 4), 127, dtype=torch.uint8, device=device)
    elif scale_mode == "realistic":
        sf_bytes = torch.randint(124, 130, (M, 1, heads, 4), dtype=torch.uint8, device=device)
        k_sf = torch.randint(124, 130, (total_pages, 64, 4), dtype=torch.uint8, device=device)
    elif scale_mode == "edge_finite":
        # Wide spans (>11 -> triggers BF16 fallback) + subnormals (0, 1) + high valid scales (180), NO FP32 inf/NaN
        sf_bytes = torch.randint(110, 142, (M, 1, heads, 4), dtype=torch.uint8, device=device)
        sf_bytes[0, 0, 0, 0] = 0
        sf_bytes[1, 0, 1, 1] = 1
        sf_bytes[2, 0, 2, 2] = 175
        k_sf = torch.randint(110, 142, (total_pages, 64, 4), dtype=torch.uint8, device=device)
        k_sf[0, 0, 0] = 0
        k_sf[1, 5, 2] = 1
        k_sf[2, 17, 3] = 175
    else:
        # Adversarial edge including 253/254/255 (tests exact NaN/Inf/bit matching!)
        sf_bytes = torch.randint(120, 136, (M, 1, heads, 4), dtype=torch.uint8, device=device)
        sf_bytes[0, 0, 0, 0] = 0
        sf_bytes[1, 0, 1, 1] = 255
        sf_bytes[2, 0, 2, 2] = 1
        sf_bytes[3, 0, 3, 3] = 253
        k_sf = torch.randint(118, 136, (total_pages, 64, 4), dtype=torch.uint8, device=device)
        k_sf[0, 0, 0] = 255
        k_sf[1, 5, 2] = 1
        k_sf[2, 17, 3] = 254
    q_sf = sf_bytes.view(torch.int32).squeeze(-1).contiguous()
    kv = torch.empty((total_pages, 64 * 68), dtype=torch.uint8, device=device)
    kv[:, :64 * 64] = torch.randint(0, 256, (total_pages, 64 * 64), dtype=torch.uint8, device=device)
    kv[:, 64 * 64:] = k_sf.view(total_pages, 256)
    kv = kv.view(total_pages, 64, 1, 68)
    weights = (torch.randn(M, heads, dtype=torch.float32, device=device) * 0.25).contiguous()
    context_lens = torch.empty(M, dtype=torch.int32, device=device)
    block_table = torch.empty((M, num_pages_per_req), dtype=torch.int32, device=device)
    for r in range(bs):
        pages = torch.arange(r * num_pages_per_req, (r + 1) * num_pages_per_req, dtype=torch.int32, device=device)
        for t in range(6):
            context_lens[r * 6 + t] = max(1, ctx_len - (5 - t))
            block_table[r * 6 + t] = pages
    return q, q_sf, kv, weights, context_lens, block_table


def check_parity(out_opt, out_ref):
    nan_opt = torch.isnan(out_opt)
    nan_ref = torch.isnan(out_ref)
    nan_eq = torch.equal(nan_opt, nan_ref)
    fin_mask = (~nan_opt) & (~nan_ref)
    if fin_mask.any():
        fin_diff = (out_opt[fin_mask] - out_ref[fin_mask]).abs()
        max_abs = fin_diff.max().item()
    else:
        max_abs = 0.0
    bit_eq = torch.equal(out_opt.view(torch.int32)[fin_mask], out_ref.view(torch.int32)[fin_mask]) and nan_eq
    return max_abs, bit_eq, nan_eq, int(nan_ref.sum().item())


def test_mode(name, scale_mode, ctx_len=131072, bss=(1, 4, 5, 6, 8), heads=32):
    print(f"\n================ FP4 INDEXER: {name} (H={heads}, ctx={ctx_len}) ================", flush=True)
    torch.manual_seed(42)
    for bs in bss:
        M = bs * 6
        q, q_sf, kv, weights, context_lens, block_table = make_fp4_inputs(bs, ctx_len, heads, scale_mode)
        out_ref = torch.full((M, ctx_len), -12345.0, dtype=torch.float32, device=device)
        os.environ["LIGHTOP_FP4_REQ6"] = "0"
        meta_ref = lo.get_paged_mqa_logits_fp4_metadata(context_lens, 64, 64, 6)
        lo.paged_mqa_logits_fp4(q, q_sf, kv, weights, context_lens, block_table, meta_ref, ctx_len, 64, out_ref, 6)
        t_ref = bench_graph(lambda: (
            lo.get_paged_mqa_logits_fp4_metadata(context_lens, 64, 64, 6),
            lo.paged_mqa_logits_fp4(q, q_sf, kv, weights, context_lens, block_table, meta_ref, ctx_len, 64, out_ref, 6)
        ))

        parts = [f"bs={bs} M={M:2d} | stock={t_ref:6.2f}us"]
        for mode_env, label in (("2", "R6_LDS"), ("3", "R3_REG")):
            os.environ["LIGHTOP_FP4_REQ6"] = mode_env
            out_opt = torch.full((M, ctx_len), -12345.0, dtype=torch.float32, device=device)
            meta_opt = lo.get_paged_mqa_logits_fp4_metadata(context_lens, 64, 64, 6)
            lo.paged_mqa_logits_fp4(q, q_sf, kv, weights, context_lens, block_table, meta_opt, ctx_len, 64, out_opt, 6)
            max_abs, bit_eq, nan_eq, n_nan = check_parity(out_opt, out_ref)
            if ctx_len <= 8192:
                out_grid = torch.full((M, ctx_len), -12345.0, dtype=torch.float32, device=device)
                lo.paged_mqa_logits_fp4(q, q_sf, kv, weights, context_lens, block_table, None, ctx_len, 64, out_grid, 6)
                g_abs, g_bit, g_nan, _ = check_parity(out_grid, out_ref)
            else:
                g_abs, g_bit = 0.0, True
            t_opt = bench_graph(lambda: (
                lo.get_paged_mqa_logits_fp4_metadata(context_lens, 64, 64, 6),
                lo.paged_mqa_logits_fp4(q, q_sf, kv, weights, context_lens, block_table, meta_opt, ctx_len, 64, out_opt, 6)
            ))
            save_8l = (t_ref - t_opt) * 8 / 1000.0
            parts.append(f"{label}={t_opt:6.2f}us ({t_ref/t_opt:.2f}x, -{save_8l:.2f}ms/8L, abs={max_abs:.1e}, eq={bit_eq and g_bit}, nan={n_nan})")
        print(" | ".join(parts), flush=True)

        if bs == 5 and ctx_len == 131072:
            for mode_env, label in (("0", "stock"), ("2", "R6_LDS"), ("3", "R3_REG")):
                os.environ["LIGHTOP_FP4_REQ6"] = mode_env
                m_ = lo.get_paged_mqa_logits_fp4_metadata(context_lens, 64, 64, 6)
                o_ = torch.empty((M, ctx_len), dtype=torch.float32, device=device)
                profile_once(lambda: (
                    lo.get_paged_mqa_logits_fp4_metadata(context_lens, 64, 64, 6),
                    lo.paged_mqa_logits_fp4(q, q_sf, kv, weights, context_lens, block_table, m_, ctx_len, 64, o_, 6)
                ), f"{name} {label}")


if __name__ == "__main__":
    test_mode("Realistic Quantizer Scales (mixed FP8)", "realistic", 131072, (1, 4, 5, 6, 8), 32)
    test_mode("Common K Scales (0-offset FP8)", "common", 131072, (1, 4, 5, 6, 8), 32)
    test_mode("Edge Finite Scales (BF16 fallback + subnormals)", "edge_finite", 4096, (1, 2, 5), 32)
    test_mode("Edge NaN/Inf Scales (0/1/253/254/255)", "edge_nan", 4096, (1, 2, 5), 32)
    test_mode("H=16 Realistic Scales", "realistic", 4096, (1, 5), 16)
