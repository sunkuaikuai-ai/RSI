#!/usr/bin/env python3
"""Parity + HIP Graph benchmark for FlashMLA MODEL1 H64 v2: Stock vs HS64 (4-way parallel slice) vs Sq6SharedKv (12x KV reuse)."""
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


def make_fp8_kv(num_blocks, page_size):
    # Realistic MODEL1 584B packed cache: [num_blocks, page_size, 1, 584]
    # Per page: first page_size*576 bytes = [page_size, 576] (448 fp8e4m3 + 64 bf16),
    # followed by page_size*8 scale bytes (e8m0 around 125..128 = 0.25..2.0).
    kv = torch.empty((num_blocks, page_size, 1, 584), dtype=torch.uint8, device=device)
    flat = kv.view(num_blocks, page_size * 584)
    data = flat[:, :page_size * 576].reshape(num_blocks, page_size, 576)
    nope_f = (torch.randn(num_blocks, page_size, 448, device=device) * 0.5).clamp(-3.0, 3.0)
    data[:, :, :448] = nope_f.to(torch.float8_e4m3fn).view(torch.uint8)
    rope_b = (torch.randn(num_blocks, page_size, 64, device=device) * 0.5).to(torch.bfloat16)
    data[:, :, 448:] = rope_b.view(torch.uint8)
    scales = flat[:, page_size * 576:].reshape(num_blocks, page_size, 8)
    scales[:, :, :7] = torch.randint(125, 129, (num_blocks, page_size, 7), dtype=torch.uint8, device=device)
    scales[:, :, 7] = 0
    return kv


def profile_once(fn, label):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
    torch.cuda.synchronize()
    print(f"  [prof {label}]", " | ".join(
        f"{e.key.split('(')[0].split(' ')[-1][:45]}={e.self_device_time_total:.1f}us"
        for e in prof.key_averages() if e.device_time_total > 0
    ), flush=True)


def run_suite(pattern_name, overlap_mode):
    print(f"\n================ PATTERN: {pattern_name} ================", flush=True)
    torch.manual_seed(123)
    num_blocks = 4096
    page_size = 64
    kv_main = make_fp8_kv(num_blocks, page_size)
    kv_extra = make_fp8_kv(num_blocks, page_size)
    attn_sink = torch.randn(64, dtype=torch.float32, device=device) * 0.5
    sm_scale = 512 ** -0.5

    for bs in [1, 4, 5, 6, 8]:
        M = bs * 6
        q = (torch.randn(M, 1, 64, 512, device=device) * 0.3).to(torch.bfloat16)
        main_ids = torch.empty(M, 1, 128, dtype=torch.int32, device=device)
        extra_ids = torch.empty(M, 1, 512, dtype=torch.int32, device=device)
        for r in range(bs):
            base_swa = r * 512 + 128
            if overlap_mode == "shared100":
                swa0 = torch.arange(base_swa - 128, base_swa, dtype=torch.int32, device=device)
                ext0 = torch.randperm(num_blocks * page_size, device=device, dtype=torch.int32)[:512]
                for t in range(6):
                    main_ids[r * 6 + t, 0] = swa0
                    extra_ids[r * 6 + t, 0] = ext0
            elif overlap_mode == "overlap85":
                pool = torch.randperm(num_blocks * page_size, device=device, dtype=torch.int32)[:600]
                for t in range(6):
                    main_ids[r * 6 + t, 0] = torch.arange(base_swa + t - 128, base_swa + t, dtype=torch.int32, device=device)
                    extra_ids[r * 6 + t, 0] = pool[torch.randperm(600, device=device)[:512]]
            else:
                # Adversarial: disjoint + duplicates + partial lengths
                for t in range(6):
                    ids_m = torch.randint(0, num_blocks * page_size, (128,), dtype=torch.int32, device=device)
                    ids_m[5] = ids_m[0]  # intentional duplicate!
                    main_ids[r * 6 + t, 0] = ids_m
                    ids_e = torch.randint(0, num_blocks * page_size, (512,), dtype=torch.int32, device=device)
                    ids_e[17] = ids_e[3]  # intentional duplicate!
                    extra_ids[r * 6 + t, 0] = ids_e

        main_lens = torch.full((M,), 128, dtype=torch.int32, device=device)
        extra_lens = torch.full((M,), 512, dtype=torch.int32, device=device)
        if overlap_mode == "adversarial":
            main_lens[0] = 73
            extra_lens[0] = 311
            main_lens[1] = 0
            extra_lens[1] = 0

        # Stock splitKV baseline
        os.environ["FLASH_MLA_MODEL1_OPT"] = "0"
        os.environ["FLASH_MLA_SPARSE_DECODE_DISABLE_SPLITKV"] = "0"
        os.environ.pop("FLASH_MLA_MODEL1_SPLITS", None)
        ref_out, ref_lse, meta, nsplits = fm.sparse_decode_fwd(
            q, kv_main, main_ids, main_lens, attn_sink, None, None,
            kv_extra, extra_ids, extra_lens, 512, sm_scale
        )
        t_stock = bench_graph(lambda: fm.sparse_decode_fwd(
            q, kv_main, main_ids, main_lens, attn_sink, meta, nsplits,
            kv_extra, extra_ids, extra_lens, 512, sm_scale
        ))

        live = (main_lens + extra_lens) > 0
        out_parts = []
        for label, mode, splits in [
            ("G1P_s1", "2", "1"),
            ("G1P_s2", "2", "2"),
            ("G1P_auto", "2", None),
            ("Hs8P_s1", "1", "1"),
            ("Hs8P_s2", "1", "2"),
            ("Hs8P_auto", "1", None),
            ("Hs8NP_s1", "5", "1"),
            ("Sq3P_s1", "3", "1"),
            ("Sq3P_s2", "3", "2"),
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
            max_abs = (out[live].float() - ref_out[live].float()).abs().max().item()
            lse_diff = (lse[live] - ref_lse[live]).abs().max().item()
            emp_ok = (out[~live] == 0).all().item() if (~live).any() else True
            t_c = bench_graph(lambda: fm.sparse_decode_fwd(
                q, kv_main, main_ids, main_lens, attn_sink, meta, nsplits,
                kv_extra, extra_ids, extra_lens, 512, sm_scale
            ))
            out_parts.append(f"{label}={t_c:5.1f}us({t_stock/t_c:.2f}x,abs={max_abs:.1e},ok={emp_ok})")
            if bs == 5 and label in ("G1P_s1", "Hs8P_s1", "Hs8NP_s1"):
                profile_once(lambda: fm.sparse_decode_fwd(
                    q, kv_main, main_ids, main_lens, attn_sink, meta, nsplits,
                    kv_extra, extra_ids, extra_lens, 512, sm_scale
                ), f"{pattern_name} bs=5 {label}")

        # Also test direct zero-union s_q=6 (stride_indices_s_q == 0) when shared100!
        if overlap_mode == "shared100":
            q_sq6 = q.view(bs, 6, 64, 512)
            mi_sq6 = main_ids.view(bs, 6, 128)[:, :1, :].expand(bs, 6, 128)
            ei_sq6 = extra_ids.view(bs, 6, 512)[:, :1, :].expand(bs, 6, 512)
            ml_sq6 = main_lens.view(bs, 6)[:, 0].contiguous()
            el_sq6 = extra_lens.view(bs, 6)[:, 0].contiguous()
            for label, mode, splits in [("Sq3P_0u_s1", "3", "1"), ("Sq3P_0u_s2", "3", "2"), ("Sq2P_0u_s1", "4", "1")]:
                os.environ["FLASH_MLA_MODEL1_OPT"] = mode
                os.environ["FLASH_MLA_MODEL1_SPLITS"] = splits
                out_z, lse_z, _, _ = fm.sparse_decode_fwd(
                    q_sq6, kv_main, mi_sq6, ml_sq6, attn_sink, None, None,
                    kv_extra, ei_sq6, el_sq6, 512, sm_scale
                )
                max_abs = (out_z.reshape(M, 1, 64, 512).float() - ref_out.float()).abs().max().item()
                t_z = bench_graph(lambda: fm.sparse_decode_fwd(
                    q_sq6, kv_main, mi_sq6, ml_sq6, attn_sink, None, None,
                    kv_extra, ei_sq6, el_sq6, 512, sm_scale
                ))
                out_parts.append(f"{label}={t_z:5.1f}us({t_stock/t_z:.2f}x,abs={max_abs:.1e})")

        print(f"bs={bs} M={M:2d} | stock={t_stock:6.2f}us | " + " | ".join(out_parts), flush=True)


if __name__ == "__main__":
    run_suite("85% Overlap (DSpark real serving)", "overlap85")
    run_suite("100% Shared Indices (s_q=6 broadcast)", "shared100")
    run_suite("Adversarial (disjoint + dups + empty)", "adversarial")
