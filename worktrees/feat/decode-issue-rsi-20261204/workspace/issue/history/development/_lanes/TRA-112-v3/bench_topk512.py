#!/usr/bin/env python3
"""Parity + HIP Graph benchmark for Multi-CTA Vectorized Top-512 + Fused Native Output."""
import os
import sys
import types
import statistics
import torch

LANE = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-112-v3"
sys.path.insert(0, f"{LANE}/build_lightop")
sys.path.insert(0, f"{LANE}/adapter-das")
for k in list(sys.modules):
    if k == "hcu_adapter" or k.startswith("hcu_adapter."):
        del sys.modules[k]
import lightop_tra112_v3 as lo

# Monkeypatch lightop.fuse_topk_transform so adapter-das imports our isolated build cleanly
fake_lightop = types.ModuleType("lightop")
fake_ftt = types.ModuleType("lightop.fuse_topk_transform")
fake_ftt.topk_transform_ragged_v2 = lambda scores, seq_lens, *, out_offsets, out_indices, row_starts=None: (
    lo.topk_transform_ragged_v2_interface(scores, seq_lens, out_indices, out_offsets, row_starts)
)
def _fused_native(scores, starts, ends, *, valid_lengths=None, out_indices=None):
    if out_indices is None:
        out_indices = torch.empty((scores.shape[0], 512), dtype=torch.int32, device=scores.device)
    lo.topk_512_native_fused_interface(scores, starts, ends, valid_lengths, out_indices)
    return out_indices
def _fused_cands(scores, *, valid_lengths=None, out_indices=None):
    if out_indices is None:
        out_indices = torch.empty((scores.shape[0], 512), dtype=torch.int32, device=scores.device)
    lo.topk_512_native_candidates_interface(scores, valid_lengths, out_indices)
    return out_indices
fake_ftt.topk_512_native_fused = _fused_native
fake_ftt.topk_512_native_candidates = _fused_cands
fake_lightop.fuse_topk_transform = fake_ftt
sys.modules["lightop"] = fake_lightop
sys.modules["lightop.fuse_topk_transform"] = fake_ftt

from hcu_adapter.kernels.indexer_topk_lightop import select_topk, select_indexpool_groups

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
        f"{e.key.split('(')[0].split(' ')[-1][:48]}={e.self_device_time_total:.1f}us"
        for e in prof.key_averages() if e.device_time_total > 0
    ), flush=True)


def make_fp4_realistic_logits(M, ctx_len):
    # Realistic FP4 indexer output: sparse ReLU-summed logits (~30% zeros, ~70% positive skewed)
    x = torch.randn((M, ctx_len), dtype=torch.float32, device=device) * 4.0 + 1.0
    x = torch.relu(x)
    # Add occasional strong peaks (attention sinks / topical tokens)
    peaks = torch.randint(0, ctx_len, (M, 64), device=device)
    x.scatter_(1, peaks, torch.rand((M, 64), device=device) * 40.0 + 15.0)
    return x.contiguous()


def verify_adversarial():
    print("\n================ ADVERSARIAL PARITY TESTS (EXACT BIT-FOR-BIT) ================", flush=True)
    torch.manual_seed(123)
    cases = []

    # 1. Gaussian + negative + -inf + NaN + +-0 + +min_subnormal
    M, W = 12, 131072
    g = torch.randn((M, W), dtype=torch.float32, device=device)
    g[0, :500] = 0.0
    g[0, 500:1000] = -0.0
    g[1, 10:25] = float("nan")
    g[2, 100:50000] = float("-inf")
    g[3, :] = 0.0  # giant 100% zero plateau!
    g[4, :] = -3.14159  # giant constant negative plateau!
    g[5, :] = float("-inf")  # all -inf!
    g[6, :200] = 5.0; g[6, 200:] = 1.0  # 200 gt + 130872 exact ties!
    g[7, :] = torch.uint32 if False else 0.0
    # +min_subnormal vs +-0.0
    g[7, :300] = -0.0
    g[7, 300:600] = 0.0
    g[7, 600:900] = torch.tensor([1], dtype=torch.int32).view(torch.float32).item()
    # Heavy skewed tail (3000 elements > top sample)
    g[8, :] = -10.0
    g[8, 1000:4500] = torch.linspace(1.0, 2.0, 3500, device=device)
    # Exact tie on 512th element
    g[9, :] = -1.0
    g[9, 0:400] = 10.0
    g[9, 400:2000] = 5.0
    # Unaligned start (non-16B-aligned row_ptr via odd stride!)
    starts = torch.zeros(M, dtype=torch.int32, device=device)
    ends = torch.tensor([W, W, W, W, W, W, W, W, W, W, 512, 173], dtype=torch.int32, device=device)
    starts[11] = 10
    ends[11] = 183  # end - start = 173 <= 512
    valid_lens = torch.tensor([W, W, W, W, W, W, W, W, W, W, 512, 183], dtype=torch.int32, device=device)
    cases.append(("mixed_adversarial_128K", g, starts, ends, valid_lens))

    # 2. Short rows: n = 0, 1, 7, 511, 512, 513, 4095, 4096, 4097
    ns = [0, 1, 7, 511, 512, 513, 4095, 4096, 4097]
    s_short = torch.randn((len(ns), 5000), dtype=torch.float32, device=device)
    st_s = torch.zeros(len(ns), dtype=torch.int32, device=device)
    en_s = torch.tensor(ns, dtype=torch.int32, device=device)
    cases.append(("short_boundary_rows", s_short, st_s, en_s, en_s))

    # 3. Non-16B-aligned score stride (e.g. width=10001, stride=10001)
    s_un = torch.randn((6, 10001), dtype=torch.float32, device=device)
    st_u = torch.zeros(6, dtype=torch.int32, device=device)
    en_u = torch.full((6,), 10001, dtype=torch.int32, device=device)
    cases.append(("unaligned_stride_10001", s_un, st_u, en_u, en_u))

    # 4. valid_lengths = None (global width 16384)
    s_gl = torch.randn((6, 16384), dtype=torch.float32, device=device)
    st_g = torch.zeros(6, dtype=torch.int32, device=device)
    en_g = torch.full((6,), 16384, dtype=torch.int32, device=device)
    cases.append(("global_valid_lengths_None", s_gl, st_g, en_g, None))

    for name, logits, st, en, vl in cases:
        os.environ["LIGHTOP_FAST_TOPK512"] = "0"
        ref = select_topk(logits, st, en, 512, valid_lengths=vl)
        os.environ["LIGHTOP_FAST_TOPK512"] = "1"
        opt = select_topk(logits, st, en, 512, valid_lengths=vl)
        eq = torch.equal(ref, opt)
        n_diff = int((ref != opt).sum().item())
        print(f"  select_topk [{name:28s}]: bit_exact={eq} diffs={n_diff}", flush=True)
        if not eq:
            for r in range(ref.shape[0]):
                if not torch.equal(ref[r], opt[r]):
                    print(f"    row {r}: ref[:8]={ref[r,:8].tolist()} opt[:8]={opt[r,:8].tolist()} ref[-4:]={ref[r,-4:].tolist()} opt[-4:]={opt[r,-4:].tolist()}", flush=True)
        assert eq, f"Parity failed on {name}!"

        # Also test topk_transform_ragged_v2_interface directly (no NaNs for ragged v2 stock contract)
        if vl is not None and name != "mixed_adversarial_128K":
            offs = torch.arange(logits.shape[0], dtype=torch.int32, device=device) * 1000
            out_r = torch.empty((logits.shape[0], 512), dtype=torch.int32, device=device)
            out_o = torch.empty((logits.shape[0], 512), dtype=torch.int32, device=device)
            os.environ["LIGHTOP_FAST_TOPK512"] = "0"
            lo.topk_transform_ragged_v2_interface(logits, vl, out_r, offs, None)
            os.environ["LIGHTOP_FAST_TOPK512"] = "1"
            lo.topk_transform_ragged_v2_interface(logits, vl, out_o, offs, None)
            sr = torch.sort(out_r, dim=1).values
            so = torch.sort(out_o, dim=1).values
            req = torch.equal(sr, so)
            print(f"  ragged_v2   [{name:28s}]: set_exact={req}", flush=True)
            assert req, f"ragged_v2 failed on {name}!"

    # Also test topk_transform_512 (physical pages)
    M_p, W_p = 18, 131072
    sc_p = make_fp4_realistic_logits(M_p, W_p)
    lens_p = torch.full((M_p,), W_p, dtype=torch.int32, device=device)
    pt_p = torch.arange(M_p * (W_p // 64), dtype=torch.int32, device=device).view(M_p, W_p // 64)
    op_r = torch.empty((M_p, 512), dtype=torch.int32, device=device)
    op_o = torch.empty((M_p, 512), dtype=torch.int32, device=device)
    raw_r = torch.empty((M_p, 512), dtype=torch.int32, device=device)
    raw_o = torch.empty((M_p, 512), dtype=torch.int32, device=device)
    os.environ["LIGHTOP_FAST_TOPK512"] = "0"
    lo.topk_transform_512(sc_p, lens_p, pt_p, op_r, 64, raw_r)
    os.environ["LIGHTOP_FAST_TOPK512"] = "1"
    lo.topk_transform_512(sc_p, lens_p, pt_p, op_o, 64, raw_o)
    peq = torch.equal(torch.sort(op_r, dim=1).values, torch.sort(op_o, dim=1).values) and \
          torch.equal(torch.sort(raw_r, dim=1).values, torch.sort(raw_o, dim=1).values)
    print(f"  topk_transform_512 (physical pages 128K): set_exact={peq}", flush=True)
    assert peq

    # Also test select_indexpool_groups (Top-511)
    os.environ["LIGHTOP_FAST_TOPK512"] = "0"
    ip_r = select_indexpool_groups(sc_p, lens_p, 511)
    os.environ["LIGHTOP_FAST_TOPK512"] = "1"
    ip_o = select_indexpool_groups(sc_p, lens_p, 511)
    ipeq = torch.equal(ip_r, ip_o)
    print(f"  select_indexpool_groups (Top-511 128K):   bit_exact={ipeq}", flush=True)
    assert ipeq


def bench_suite():
    print("\n================ HIP GRAPH BENCHMARK: select_topk (128K, s_q=6) ================", flush=True)
    torch.manual_seed(42)
    ctx_len = 131072
    for dist_name, gen_fn in (
        ("Realistic FP4 ReLU+peaks", make_fp4_realistic_logits),
        ("Gaussian N(0,1)", lambda M, W: torch.randn((M, W), dtype=torch.float32, device=device)),
    ):
        print(f"\n--- Distribution: {dist_name} ---", flush=True)
        for bs in (1, 4, 5, 6, 8):
            M = bs * 6
            logits = gen_fn(M, ctx_len)
            starts = torch.zeros(M, dtype=torch.int32, device=device)
            ends = torch.tensor([ctx_len - (5 - (i % 6)) for i in range(M)], dtype=torch.int32, device=device)

            os.environ["LIGHTOP_FAST_TOPK512"] = "0"
            ref = select_topk(logits, starts, ends, 512, valid_lengths=ends)
            t_ref = bench_graph(lambda: select_topk(logits, starts, ends, 512, valid_lengths=ends))

            os.environ["LIGHTOP_FAST_TOPK512"] = "1"
            opt = select_topk(logits, starts, ends, 512, valid_lengths=ends)
            eq = torch.equal(ref, opt)
            t_opt = bench_graph(lambda: select_topk(logits, starts, ends, 512, valid_lengths=ends))

            # Also bench standalone topk_transform_ragged_v2 (comparing kernel vs kernel)
            offs = torch.zeros(M, dtype=torch.int32, device=device)
            idx_out = torch.empty((M, 512), dtype=torch.int32, device=device)
            os.environ["LIGHTOP_FAST_TOPK512"] = "0"
            t_rag_ref = bench_graph(lambda: lo.topk_transform_ragged_v2_interface(logits, ends, idx_out, offs, None))
            os.environ["LIGHTOP_FAST_TOPK512"] = "1"
            t_rag_opt = bench_graph(lambda: lo.topk_transform_ragged_v2_interface(logits, ends, idx_out, offs, None))

            save_8l = (t_ref - t_opt) * 8 / 1000.0
            print(
                f"bs={bs} M={M:2d} | select_topk: {t_ref:6.2f} -> {t_opt:5.2f}us ({t_ref/t_opt:5.2f}x, -{save_8l:.2f}ms/8L) "
                f"| ragged_v2: {t_rag_ref:6.2f} -> {t_rag_opt:5.2f}us ({t_rag_ref/t_rag_opt:4.2f}x) | exact={eq}",
                flush=True
            )
            assert eq
            if bs == 5 and dist_name.startswith("Realistic"):
                os.environ["LIGHTOP_FAST_TOPK512"] = "0"
                profile_once(lambda: select_topk(logits, starts, ends, 512, valid_lengths=ends), "stock select_topk")
                os.environ["LIGHTOP_FAST_TOPK512"] = "1"
                profile_once(lambda: select_topk(logits, starts, ends, 512, valid_lengths=ends), "fused select_topk")


if __name__ == "__main__":
    verify_adversarial()
    bench_suite()
